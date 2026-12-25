"""typo_corrector.py — 錯別字容錯：同音字／近音字／形近字＋英文拼錯，用語境挑出原意。

跟 typo_augment.py 的分工：typo_augment 是「訓練時故意加噪」，讓模型見過帶錯字的
輸入；這支是「推論前先把錯字改回來」，兩邊一起用。typo_augment 的替換原本是從字表
隨機抽字，現在可以改用這裡的 confusable()——注音／拼音輸入法打錯通常是同音字，
手寫／OCR 錯通常是形近字，隨機字跟真實錯字的分佈差很多。

怎麼判斷（noisy channel，經典拼字糾正做法，不是神經網路）：
  對每個漢字列出候選：同音（拼音去聲調相同）、近音（zh/z、ch/c、sh/s、n/l、
  in/ing、en/eng、an/ang、f/h 這些常混的音）、形近字（手寫／OCR 常錯的字組）。
  每個候選把它放回句子裡，用「語境分數」重新打分：
    語境分數 = 斷詞詞典的最大機率切分分數（fine_segmenter.dp_segment）
             + λ × 字雙連（bigram）分數
  比原字高出「通道成本」（同音最便宜、近音／形近貴一些）才換。所以「因該」會變
  「應該」（換了之後能接成高頻詞），但「銀行」的「銀」不會被換成「因」。

英文：不在字彙裡的字，找編輯距離 1 的候選（刪／插／換／相鄰對調，鍵盤相鄰鍵的
替換比較便宜），挑語料裡最常見的。

已知限制（老實說）：
  - 只處理「一個字錯成另一個字」，漏字、多字、整個詞打錯成別的詞不處理
  - 專有名詞（人名、品牌）如果剛好有同音高頻詞，可能被改錯，所以門檻設得保守，
    寧可少改；correct() 會回傳每一處改了什麼，呼叫端可以自己決定要不要採用
  - 形近字表是手工整理的常見錯字組，不是完整字形資料庫
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from fine_segmenter import CJK_RUN_RE, Segmenter, _S2T, canonical, canonical_char, is_cjk

try:  # 讀音字典（不是 AI 模型），pip install pypinyin
    from pypinyin import Style, pinyin as _pinyin
except ImportError:
    _pinyin = None

# 手寫、OCR、倉頡／字形輸入常見的形近字組（繁簡混寫，載入時統一正規化）
GLYPH_GROUPS = [
    "己已巳", "未末", "戊戌戍戎", "人入八", "日曰", "土士", "大太犬丈", "天夭夫",
    "王玉主", "木本术禾", "刀力刃", "干千于", "午牛", "白自百", "目且旦", "田由甲申",
    "免兔", "鳥烏", "析折拆", "侯候", "撥潑", "辨辯辦瓣", "檢撿驗險", "復複覆",
    "即既", "壁璧避", "墓幕暮慕募", "晴睛請清精情", "治冶", "狀壯", "准淮",
    "微徵", "崇祟", "輸輪論倫", "侍待持特", "惑感", "貧貪", "籃藍", "練煉",
    "綠緣", "間問聞閒", "社杜", "休体", "住往注柱", "坐座", "場湯腸", "爪瓜",
    "毫豪", "季李", "汽氣", "渴喝竭", "撤撒徹", "偏篇編騙遍", "峰蜂鋒", "銷消削",
    "揚楊陽", "傅博搏", "狼浪娘郎", "幹乾", "師帥", "裁栽載", "拔拔", "密蜜",
    "績積蹟", "賠陪培", "棵顆裸", "既概慨", "喝渴", "拆折", "胡湖糊蝴", "苦若",
    "尤龙", "今令", "兵乒乓", "形型刑", "式試拭", "坊防訪紡", "徒徙", "愉偷輸",
    "籍藉", "暑署", "盲肓", "瞇咪", "派脈", "特持", "鍛鍜", "燥躁澡噪",
]

# 近音：把容易混的聲母／韻母折成同一個鍵
_FUZZY_INITIALS = [("zh", "z"), ("ch", "c"), ("sh", "s"), ("l", "n"), ("r", "l"), ("h", "f")]
_FUZZY_FINALS = [("ing", "in"), ("eng", "en"), ("ang", "an"), ("iang", "ian"), ("uang", "uan")]

_QWERTY_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_KEY_NEIGHBORS: dict[str, set[str]] = {}
for _r, _row in enumerate(_QWERTY_ROWS):
    for _i, _ch in enumerate(_row):
        _KEY_NEIGHBORS[_ch] = {_row[j] for j in (_i - 1, _i + 1) if 0 <= j < len(_row)}

# 通道成本 = PRIOR（「這個字本來就是對的」的先驗，真實文字裡錯字很少）＋各類型的額外成本。
# 數值是在 SIGHAN 訓練句（不是測試句）上用網格搜尋挑的，見 ErrorLog 2026-12-25：
# 第一版只用 1.5~4 的成本，乾淨句子有 44~70% 被亂改。
PRIOR = 6.0
REPEAT_COST = 3.0
COST = {"homophone": 0.0, "homophone+glyph": -0.5, "near_homophone": 2.0, "glyph": 1.5}
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def fuzzy_key(py: str) -> str:
    for a, b in _FUZZY_INITIALS:
        if py.startswith(a):
            py = b + py[len(a):]
            break
    for a, b in _FUZZY_FINALS:
        if py.endswith(a):
            py = py[: -len(a)] + b
            break
    return py


def readings(ch: str) -> list[str]:
    """只取最常用的讀音。多音字的冷門讀音（例如「宁」的 zhù）會帶進一大堆
    根本不會混淆的候選字，實測是誤改的主要來源之一。"""
    if _pinyin is None or not is_cjk(ch):
        return []
    return [_pinyin(ch, style=Style.NORMAL)[0][0]]


@dataclass
class Correction:
    text: str
    edits: list[dict] = field(default_factory=list)


class TypoCorrector:
    def __init__(self, segmenter: Segmenter, char_counts: Counter, bigrams: Counter,
                 english: Counter, lam: float = 0.5, threshold: float = 0.0, min_char_count: int = 5,
                 mu: float = 0.5, prior: float = PRIOR, rarity: float = 0.25):
        self.seg = segmenter
        self.char_counts = char_counts
        self.bigrams = bigrams
        self.english = english
        self.lam = lam      # 字雙連分數的權重
        self.mu = mu        # 斷詞詞典分數的權重
        self.prior = prior
        # 輸入法會先列常用字，所以「把常用字誤打成冷僻字」比反過來少見：原字越冷僻、
        # 候選越常見，越不該換（香港新聞的「深水埗」「屋邨」第一版全被改成「埠」「村」）
        self.rarity = rarity
        self.threshold = threshold
        self.min_char_count = min_char_count
        self._V = max(len(char_counts), 1)
        self._build_indexes()

    # --- 建索引 ---------------------------------------------------------------

    def _build_indexes(self) -> None:
        self._exact: dict[str, list[str]] = {}
        self._fuzzy: dict[str, list[str]] = {}
        self._readings: dict[str, list[str]] = {}
        vocab = [c for c, n in self.char_counts.most_common() if n >= self.min_char_count and is_cjk(c)]
        for ch in vocab:  # most_common 順序 → 每個清單已經照頻率排好
            rs = readings(ch)
            self._readings[ch] = rs
            for py in rs:
                self._exact.setdefault(py, []).append(ch)
                fk = fuzzy_key(py)
                lst = self._fuzzy.setdefault(fk, [])
                if ch not in lst:
                    lst.append(ch)
        self._glyph: dict[str, set[str]] = {}
        for group in GLYPH_GROUPS:
            members = {canonical_char(c) for c in group}
            for m in members:
                self._glyph.setdefault(m, set()).update(members - {m})

    def confusable(self, ch: str, limit: int = 30, near_limit: int = 15) -> list[tuple[str, str]]:
        """ch 可能被打錯成／錯自哪些字，回傳 [(canonical 字, 類型)]，常見字在前。"""
        c = canonical_char(ch)
        rs = self._readings.get(c) or readings(c)
        exact: list[str] = []
        for py in rs:
            exact += [x for x in self._exact.get(py, ()) if x != c and x not in exact]
        fuzzy: list[str] = []
        for py in rs:
            fuzzy += [x for x in self._fuzzy.get(fuzzy_key(py), ())
                      if x != c and x not in exact and x not in fuzzy]
        glyph = self._glyph.get(c, set())
        out: list[tuple[str, str]] = []
        for x in exact[:limit]:
            out.append((x, "homophone+glyph" if x in glyph else "homophone"))
        # 近音字另外給名額：第一版跟同音字共用 30 個名額，「yin」這種同音字很多的音
        # 會把名額用光，「因該→應該」（yin/ying）的「應」根本進不了候選（破壞測試抓到的）
        for x in fuzzy[:near_limit]:
            out.append((x, "near_homophone"))
        seen = {x for x, _ in out}
        for x in sorted(glyph - seen, key=lambda g: -self.char_counts.get(g, 0)):
            if self.char_counts.get(x, 0) >= self.min_char_count:
                out.append((x, "glyph"))
        return out

    def confusion_fn(self, limit: int = 12):
        """給 typo_augment.inject_typos(confusion=...) 用：回傳跟原字同一種寫法
        （繁或簡）的易混字。"""
        cache: dict[str, list[str]] = {}

        def fn(ch: str) -> list[str]:
            if ch not in cache:
                simplified = canonical_char(ch) == ch and (_S2T is None or _S2T.convert(ch) != ch)
                cands = [self._to_surface(c, simplified) for c, _ in self.confusable(ch, limit)]
                cache[ch] = [c for c in dict.fromkeys(cands) if c != ch][:limit]
            return cache[ch]
        return fn

    # --- 打分 -----------------------------------------------------------------

    def _bigram_logp(self, s: str) -> float:
        lp = 0.0
        for a, b in zip(s, s[1:]):
            lp += math.log((self.bigrams.get(a + b, 0) + 0.1) / (self.char_counts.get(a, 0) + 0.1 * self._V))
        return lp

    def context_score(self, s: str) -> float:
        return self.mu * self.seg.score(s) + self.lam * self._bigram_logp(s)

    @staticmethod
    def _looks_simplified(text: str) -> bool:
        cjk = [c for c in text if is_cjk(c)]
        if not cjk or _S2T is None:
            return False
        trad = sum(_S2T.convert(c) != c for c in cjk)   # 這些字有繁體寫法 → 原文用的是簡體
        simp = sum(canonical_char(c) != c for c in cjk)  # 這些字轉簡體會變 → 原文用的是繁體
        return trad > simp

    def _to_surface(self, canon_ch: str, simplified: bool) -> str:
        if simplified or _S2T is None:
            return canon_ch
        t = _S2T.convert(canon_ch)
        return t if len(t) == 1 else canon_ch

    # --- 對外介面 -------------------------------------------------------------

    def correct(self, text: str, window: int = 3, max_edits: int | None = None,
                passes: int = 2) -> Correction:
        """passes：改完一輪再看一輪——相鄰兩個字都打錯時（「號號雪習」），第一輪
        只改得動語境比較清楚的那個，改完後旁邊的字才有正確語境可用。"""
        result = self._correct_once(text, window, max_edits)
        for _ in range(passes - 1):
            if not result.edits or (max_edits is not None and len(result.edits) >= max_edits):
                break
            again = self._correct_once(result.text, window,
                                       None if max_edits is None else max_edits - len(result.edits))
            if not again.edits:
                break
            result = Correction(again.text, result.edits + again.edits)
        return result

    def _correct_once(self, text: str, window: int = 3, max_edits: int | None = None) -> Correction:
        surface = list(text)
        canon = list(canonical(text))
        simplified = self._looks_simplified(text)
        repeated = Counter(c for c in canon if is_cjk(c))
        edits: list[dict] = []
        for i, ch in enumerate(canon):
            # 語料裡幾乎沒出現過的字（「龘」「爩」）不會是輸入法不小心選到的，一律不動
            if not is_cjk(ch) or self.char_counts.get(ch, 0) < self.min_char_count:
                continue
            a, b = max(0, i - window), min(len(canon), i + window + 1)
            # 視窗只看連續漢字，標點後面的字不算語境
            while a < i and not is_cjk(canon[a]):
                a += 1
            j = i
            while j < b and is_cjk(canon[j]):
                j += 1
            b = j
            if b - a < 2:
                continue
            ctx = canon[a:b]
            base = self.context_score("".join(ctx))
            best = None
            n_orig = self.char_counts.get(ch, 0)
            # 同一段文字裡重複出現的字（人名、地名）多半是故意的，加重保護
            protect = REPEAT_COST if repeated[ch] >= 2 else 0.0
            for cand, kind in self.confusable(ch):
                ctx[i - a] = cand
                rare = self.rarity * max(0.0, math.log((self.char_counts.get(cand, 0) + 1) / (n_orig + 1)))
                gain = (self.context_score("".join(ctx)) - base - self.prior - COST[kind]
                        - rare - protect)
                if gain > self.threshold and (best is None or gain > best[0]):
                    best = (gain, cand, kind)
            ctx[i - a] = ch
            if best:
                gain, cand, kind = best
                new = self._to_surface(cand, simplified)
                edits.append({"start": i, "end": i + 1, "old": surface[i], "new": new,
                              "reason": kind, "gain": round(gain, 2)})
                canon[i] = cand
                surface[i] = new
                if max_edits is not None and len(edits) >= max_edits:
                    break
        out = "".join(surface)
        out, en_edits = self._correct_english(out)
        return Correction(out, edits + en_edits)

    def _correct_english(self, text: str) -> tuple[str, list[dict]]:
        import re
        if not self.english:
            return text, []
        edits: list[dict] = []
        pieces, last = [], 0
        for m in re.finditer(r"[A-Za-z]+", text):
            w = m.group()
            lw = w.lower()
            pieces.append(text[last:m.start()])
            last = m.end()
            if len(lw) < 4 or self.english.get(lw, 0) > 0 or (w.isupper() and len(w) <= 5):
                pieces.append(w)
                continue
            best = None
            for cand, cost in self._edits1(lw):
                n = self.english.get(cand, 0)
                if n >= 3:
                    sc = math.log(n) - cost
                    if best is None or sc > best[0]:
                        best = (sc, cand)
            if best is None:
                pieces.append(w)
                continue
            fixed = best[1]
            if w[0].isupper():
                fixed = fixed.upper() if w.isupper() else fixed.capitalize()
            edits.append({"start": m.start(), "end": m.end(), "old": w, "new": fixed, "reason": "english_edit"})
            pieces.append(fixed)
        pieces.append(text[last:])
        return "".join(pieces), edits

    @staticmethod
    def _edits1(w: str):
        for i in range(len(w)):
            yield w[:i] + w[i + 1:], 1.5
        for i in range(len(w) - 1):
            yield w[:i] + w[i + 1] + w[i] + w[i + 2:], 1.0
        for i in range(len(w)):
            for c in _ALPHABET:
                if c != w[i]:
                    yield w[:i] + c + w[i + 1:], 0.8 if c in _KEY_NEIGHBORS.get(w[i], ()) else 2.0
        for i in range(len(w) + 1):
            for c in _ALPHABET:
                yield w[:i] + c + w[i:], 1.5

    # --- 訓練 / 存讀 ------------------------------------------------------------

    @classmethod
    def train(cls, segmenter: Segmenter, texts, min_bigram: int = 2, **kw) -> "TypoCorrector":
        import re
        chars: Counter = Counter()
        bigrams: Counter = Counter()
        english: Counter = Counter()
        for t in texts:
            for run in CJK_RUN_RE.findall(t):
                c = canonical(run)
                chars.update(c)
                bigrams.update(c[k:k + 2] for k in range(len(c) - 1))
            english.update(w.lower() for w in re.findall(r"[A-Za-z]{2,}", t))
        bigrams = Counter({k: v for k, v in bigrams.items() if v >= min_bigram})
        english = Counter({k: v for k, v in english.items() if v >= 2})
        return cls(segmenter, chars, bigrams, english, **kw)

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "typo_stats.json").write_text(json.dumps({
            "lam": self.lam, "mu": self.mu, "prior": self.prior, "rarity": self.rarity, "threshold": self.threshold,
            "min_char_count": self.min_char_count,
            "chars": dict(self.char_counts.most_common()), "bigrams": dict(self.bigrams.most_common()),
            "english": dict(self.english.most_common()),
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path, segmenter: Segmenter | None = None) -> "TypoCorrector":
        out_dir = Path(out_dir)
        d = json.loads((out_dir / "typo_stats.json").read_text(encoding="utf-8"))
        seg = segmenter or Segmenter.load(out_dir)
        return cls(seg, Counter(d["chars"]), Counter(d["bigrams"]), Counter(d["english"]),
                   lam=d.get("lam", 0.5), mu=d.get("mu", 0.5), prior=d.get("prior", PRIOR),
                   rarity=d.get("rarity", 0.25),
                   threshold=d.get("threshold", 0.0), min_char_count=d.get("min_char_count", 5))

    @staticmethod
    def available(out_dir: Path) -> bool:
        out_dir = Path(out_dir)
        return (out_dir / "typo_stats.json").exists() and (out_dir / "lexicon.json").exists()
