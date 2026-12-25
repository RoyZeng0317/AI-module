"""fine_segmenter.py — 自建的中文（繁／簡）＋英文細粒度斷詞器。

為什麼不用 jieba：jieba 的詞典與 HMM 都是別人訓練好的、以簡體為主，而且只給一層
切法。這支是本專案自己的實作（Rule 06），從資料學出來，提供三層顆粒度：

  word   一般斷詞（例：「人工智慧 的 應用」）
  fine   長詞再拆成詞典裡的子詞（例：「人工智慧」→「人工 / 智慧」），給
         transformer 用：子詞在別的長詞裡也會出現（「人工」「智慧型手機」），
         模型比較容易把意思接起來
  char   逐字

模型是什麼：
  1. 詞典＋詞頻（Lexicon）：從「已斷好詞」的語料（SIGHAN 2005 bakeoff，AS／CityU
     是繁體、MSR／PKU 是簡體，見 segmentation_data.py）數出來，也可以用
     discover() 從純文字語料自己找新詞（凝固度 PMI ＋ 左右鄰字資訊熵，經典的
     無監督新詞發現）。
  2. 字標註模型（BMES 平均感知器，_Perceptron）：逐字判斷是詞的開頭/中間/結尾/
     單字詞，特徵是前後字、字雙連、以及「這個位置在詞典裡能不能接成詞」。這層
     負責詞典沒收的新詞（人名、地名、新名詞）。沒訓練時退回純詞典最大機率切分。

繁簡怎麼共用：所有統計都在「正規化字」上做——全形轉半形、繁體逐字轉簡體
（opencc，一字對一字，所以位置不會跑掉），輸出時一律切回使用者原本的字。所以
用繁體語料學到的詞，簡體輸入也認得，反之亦然。

錯字容錯在 typo_corrector.py（同音／近音／形近字＋語境打分），共用這裡的詞典。

Usage:
    python segmentation_data.py --download && python segmentation_data.py --build
    python fine_segmenter.py --model tranning/segmenter_runs --segment "人工智慧的應用越來越廣泛"
    python fine_segmenter.py --model tranning/segmenter_runs --evaluate <gold.utf8>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:  # 字元對照表（不是 AI 模型），pip install opencc-python-reimplemented
    from opencc import OpenCC
    _T2S = OpenCC("t2s")
    _S2T = OpenCC("s2t")
except ImportError:  # 沒裝也能跑，只是繁簡詞典不能互通
    _T2S = _S2T = None

# 用跳脫碼寫範圍，不要直接打字：第一版把 U+F900「豈」（相容字）打成一般的「豈」
# U+8C48，結果範圍變成 U+8C48–U+FAFF，把韓文、彝文、私用區全部當成漢字（破壞測試抓到的）
CJK_CLASS = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f"
CJK_RE = re.compile(f"[{CJK_CLASS}]")
CJK_RUN_RE = re.compile(f"[{CJK_CLASS}]+")
# 斷詞前先把文字切成「區塊」：漢字串、英文字串、數字串、其他單一字元（含空白）。
_LATIN_CLASS = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0300-\u036f"  # 含 é ï 等拉丁擴充與組合附加符號
_KANA_CLASS = "\u3041-\u309f\u30a0-\u30ff\u31f0-\u31ff"
_HANGUL_CLASS = "\uac00-\ud7af\u1100-\u11ff\u3130-\u318f"
_CHUNK_RE = re.compile(f"[{CJK_CLASS}]+|[{_LATIN_CLASS}]+|[0-9]+(?:\\.[0-9]+)?|[{_KANA_CLASS}]+|[{_HANGUL_CLASS}]+|.",
                       re.DOTALL)
# 英文字串再細拆：camelCase、全大寫縮寫（HTTPServer → HTTP Server）
_LATIN_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")

DEFAULT_MAX_WORD_LEN = 8
# 常跟別的詞黏在一起、但本身就是獨立詞的高頻字（正規化後的簡體）
_FUNCTION_CHARS = set("的了是在不和与及或也都就很最更还又被把从对向於于为以而之其这那个名些每各该本")
TAGS = "BMES"


@lru_cache(maxsize=65536)
def canonical_char(ch: str) -> str:
    """一個字 → 統計用的正規化字（長度永遠是 1，保證位置對得上原文）。"""
    norm = unicodedata.normalize("NFKC", ch)
    if len(norm) != 1:
        norm = ch
    if _T2S is not None and CJK_RE.match(norm):
        simp = _T2S.convert(norm)
        if len(simp) == 1:
            norm = simp
    low = norm.lower()
    # 「İ」(U+0130).lower() 會變成兩個字元，一樣要守住「一字對一字」，不然位置會跑掉
    return low if len(low) == 1 else norm


def canonical(text: str) -> str:
    return "".join(canonical_char(c) for c in text)


def is_cjk(ch: str) -> bool:
    return bool(CJK_RE.match(ch))


@dataclass
class Token:
    text: str
    start: int
    end: int
    kind: str  # "cjk" | "latin" | "digit" | "space" | "punct"
    children: list["Token"] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {"text": self.text, "start": self.start, "end": self.end, "kind": self.kind}
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d


def _kind(chunk: str) -> str:
    if is_cjk(chunk[0]):
        return "cjk"
    if chunk[0].isalpha() and re.match(f"[{_LATIN_CLASS}]", chunk[0]):
        return "latin"
    if re.match(f"[{_KANA_CLASS}{_HANGUL_CLASS}]", chunk[0]):
        return "other_script"
    if chunk[0].isdigit():
        return "digit"
    if chunk.isspace():
        return "space"
    return "punct"


# --- 平均感知器 BMES 標註 ------------------------------------------------------

class _Perceptron:
    """字標註用的平均感知器（Collins 2002）。權重是 dict[特徵][標籤]，純 Python，
    CPU 幾分鐘就能訓練完幾百萬字，推論也不需要 GPU。"""

    def __init__(self):
        self.weights: dict[str, dict[str, float]] = {}
        self._totals: dict[tuple[str, str], float] = defaultdict(float)
        self._stamps: dict[tuple[str, str], int] = defaultdict(int)
        self._step = 0

    def score(self, feats: list[str]) -> dict[str, float]:
        s = dict.fromkeys(TAGS, 0.0)
        for f in feats:
            w = self.weights.get(f)
            if w:
                for t, v in w.items():
                    s[t] += v
        return s

    def update(self, gold: str, guess: str, feats: list[str]) -> None:
        self._step += 1
        if gold == guess:
            return
        for f in feats:
            w = self.weights.setdefault(f, {})
            for t, delta in ((gold, 1.0), (guess, -1.0)):
                key = (f, t)
                self._totals[key] += (self._step - self._stamps[key]) * w.get(t, 0.0)
                self._stamps[key] = self._step
                w[t] = w.get(t, 0.0) + delta

    def average(self) -> None:
        for f, w in self.weights.items():
            for t in list(w):
                key = (f, t)
                total = self._totals[key] + (self._step - self._stamps[key]) * w[t]
                avg = round(total / max(self._step, 1), 4)
                if avg:
                    w[t] = avg
                else:
                    del w[t]
        self.weights = {f: w for f, w in self.weights.items() if w}
        self._totals.clear()
        self._stamps.clear()


# 合法的標籤轉移（B 後面只能 M/E，M 後面只能 M/E……），解碼用 Viterbi 保證輸出合法。
_ALLOWED = {"B": "ME", "M": "ME", "E": "BS", "S": "BS"}
_START = "BS"


class Segmenter:
    def __init__(self, word_counts: Counter | None = None, max_word_len: int = DEFAULT_MAX_WORD_LEN):
        self.word_counts: Counter = Counter(word_counts or {})
        self.char_counts: Counter = Counter()
        self.max_word_len = max_word_len
        self.tagger: _Perceptron | None = None
        self.use_lex_features = True
        self.source_dir: Path | None = None  # load() 時記下來，BPETokenizer.save() 會整包複製
        self._refresh()

    # --- 詞典 -----------------------------------------------------------------

    def _refresh(self) -> None:
        self.char_counts = Counter()
        for w, c in self.word_counts.items():
            for ch in w:
                self.char_counts[ch] += c
        self.total = max(sum(self.word_counts.values()), 1)
        self._log_total = math.log(self.total)
        self._prefixes = {w[:i] for w in self.word_counts for i in range(1, len(w) + 1)}

    def add_segmented(self, lines, weight: int = 1) -> int:
        """加入「已用空白斷好詞」的語料（SIGHAN 格式），回傳加入的詞數。"""
        n = 0
        for line in lines:
            for w in line.split():
                if len(w) <= self.max_word_len and any(is_cjk(c) for c in w):
                    self.word_counts[canonical(w)] += weight
                    n += 1
        self._refresh()
        return n

    def add_words(self, words: dict[str, int]) -> None:
        for w, c in words.items():
            if 1 <= len(w) <= self.max_word_len:
                self.word_counts[canonical(w)] += c
        self._refresh()

    def discover(self, texts, min_freq: int = 10, max_n: int = 5, min_pmi: float = 3.0,
                 min_entropy: float = 1.2, add_weight: float = 1.0) -> dict[str, int]:
        """無監督新詞發現：在純文字裡找「內部黏得緊（PMI 高）、外面接什麼都可以
        （左右鄰字熵高）」的字串，加進詞典。回傳新發現（原本詞典沒有）的詞。"""
        runs = [canonical(r) for t in texts for r in CJK_RUN_RE.findall(t)]
        counts: Counter = Counter()
        for r in runs:
            counts.update(r)
        n_chars = max(sum(counts.values()), 1)
        frequent = {g for g, c in counts.items() if c >= min_freq}
        for n in range(2, max_n + 1):  # apriori：前後兩個 n-1 子串都夠常見才數
            level: Counter = Counter()
            for r in runs:
                for i in range(len(r) - n + 1):
                    g = r[i:i + n]
                    if g[:-1] in frequent and g[1:] in frequent:
                        level[g] += 1
            kept = {g: c for g, c in level.items() if c >= min_freq}
            counts.update(kept)
            frequent |= set(kept)
        cands = {g for g in frequent if len(g) >= 2}
        left: dict[str, Counter] = defaultdict(Counter)
        right: dict[str, Counter] = defaultdict(Counter)
        for r in runs:
            padded = "^" + r + "$"
            for n in range(2, max_n + 1):
                for i in range(1, len(padded) - n):
                    g = padded[i:i + n]
                    if g in cands:
                        left[g][padded[i - 1]] += 1
                        right[g][padded[i + n]] += 1

        def entropy(c: Counter) -> float:
            tot = sum(c.values())
            return -sum(v / tot * math.log(v / tot) for v in c.values()) if tot else 0.0

        def compositional(g: str) -> bool:
            # 「可以用來」「西方世界」這種是兩個已知詞拼起來的片語，不是新詞——細顆粒
            # 斷詞要的是最小的意義單位，片語收進詞典反而會讓切法變粗
            for k in range(1, len(g)):
                a, b = g[:k], g[k:]
                if a in self.word_counts and b in self.word_counts:
                    if (len(a) >= 2 and len(b) >= 2) or a in _FUNCTION_CHARS or b in _FUNCTION_CHARS:
                        return True
            return False

        found: dict[str, int] = {}
        for g in cands:
            if g in self.word_counts or compositional(g):
                continue
            p = counts[g] / n_chars
            pmi = min(math.log(p / ((counts[g[:k]] / n_chars) * (counts[g[k:]] / n_chars)))
                      for k in range(1, len(g)))
            if pmi < min_pmi or min(entropy(left[g]), entropy(right[g])) < min_entropy:
                continue
            if g not in self.word_counts:
                found[g] = max(1, int(counts[g] * add_weight))
        for g, c in found.items():
            self.word_counts[g] += c
        self._refresh()
        return found

    def word_logp(self, w: str) -> float | None:
        c = self.word_counts.get(w)
        return math.log(c) - self._log_total if c else None

    def _unknown_char_logp(self, ch: str) -> float:
        # 沒當過單字詞的字：用它在詞裡出現的次數打個大折扣，從沒見過的字更低。
        return math.log(self.char_counts.get(ch, 0) * 0.01 + 0.1) - self._log_total - 6.0

    # --- 純詞典最大機率切分（也拿來算 typo_corrector 的語境分數） ---------------

    def dp_segment(self, s: str, forbid: str | None = None) -> tuple[float, list[tuple[int, int]]]:
        """s 必須已經是 canonical。回傳 (log 機率, [(start, end), ...])。
        forbid：不准把整串當成一個詞（細拆長詞時用）。"""
        n = len(s)
        best = [(-math.inf, -1)] * (n + 1)
        best[0] = (0.0, -1)
        for j in range(1, n + 1):
            for i in range(max(0, j - self.max_word_len), j):
                if best[i][0] == -math.inf:
                    continue
                w = s[i:j]
                if forbid is not None and i == 0 and j == n and w == forbid:
                    continue
                lp = self.word_logp(w)
                if lp is None:
                    if j - i > 1:
                        continue
                    lp = self._unknown_char_logp(w)
                cand = best[i][0] + lp
                if cand > best[j][0]:
                    best[j] = (cand, i)
        spans, j = [], n
        while j > 0:
            i = best[j][1]
            spans.append((i, j))
            j = i
        return best[n][0], spans[::-1]

    def score(self, s: str) -> float:
        return self.dp_segment(s)[0]

    # --- 字標註模型 -------------------------------------------------------------

    def _lex_feats(self, s: str, i: int) -> list[str]:
        """這個位置在詞典裡能當幾字詞的開頭／結尾／中間（最長那個）。"""
        begin = end = mid = 0
        n = len(s)
        for L in range(2, self.max_word_len + 1):
            if i + L <= n and s[i:i + L] in self.word_counts:
                begin = L
            if i - L + 1 >= 0 and s[i - L + 1:i + 1] in self.word_counts:
                end = L
            if not mid:
                for k in range(1, L - 1):
                    a = i - k
                    if a >= 0 and a + L <= n and s[a:a + L] in self.word_counts:
                        mid = L
                        break
        single = 1 if s[i] in self.word_counts else 0
        return [f"lb{min(begin, 5)}", f"le{min(end, 5)}", f"lm{min(mid, 5)}", f"ls{single}",
                f"lbe{min(begin, 5)}_{min(end, 5)}"]

    @staticmethod
    def _ctype(ch: str) -> str:
        if ch in "^$":
            return ch
        if is_cjk(ch):
            return "C"
        if ch.isdigit() or ch in "零〇○一二三四五六七八九十百千萬万億亿兩两":
            return "D"
        if ch.isalpha():
            return "L"
        return "P"

    def _features(self, s: str, i: int) -> list[str]:
        p = "^^" + s + "$$"
        j = i + 2
        c = p[j - 2:j + 3]
        feats = ["b", "c0" + c[2], "c-1" + c[1], "c1" + c[3], "c-2" + c[0], "c2" + c[4],
                 "c-1c0" + c[1:3], "c0c1" + c[2:4], "c-1c1" + c[1] + c[3],
                 "c-2c-1" + c[0:2], "c1c2" + c[3:5],
                 "t" + "".join(self._ctype(x) for x in c[1:4])]
        if self.use_lex_features:
            feats.extend(self._lex_feats(s, i))
        return feats

    def _viterbi(self, s: str) -> str:
        n = len(s)
        if n == 0:
            return ""
        emis = [self.tagger.score(self._features(s, i)) for i in range(n)]
        dp = [{t: (emis[0][t] if t in _START else -math.inf, "") for t in TAGS}]
        for i in range(1, n):
            row = {}
            for t in TAGS:
                best = (-math.inf, "")
                for pt, (sc, _) in dp[-1].items():
                    if t in _ALLOWED[pt] and sc > best[0]:
                        best = (sc, pt)
                row[t] = (best[0] + emis[i][t], best[1])
            dp.append(row)
        last = max((t for t in "ES"), key=lambda t: dp[-1][t][0])
        tags = [last]
        for i in range(n - 1, 0, -1):
            tags.append(dp[i][tags[-1]][1])
        return "".join(reversed(tags))

    @staticmethod
    def _words_to_tags(words: list[str]) -> str:
        return "".join("S" if len(w) == 1 else "B" + "M" * (len(w) - 2) + "E" for w in words)

    def train_tagger(self, segmented_lines: list[str], epochs: int = 3, seed: int = 0,
                     verbose: bool = True) -> None:
        """在 SIGHAN 格式（空白分隔）的句子上訓練 BMES 感知器。訓練時「詞典特徵」
        用的是整份詞典——包含這句自己的詞，所以模型會過度相信詞典；用
        `segmentation_data.build()` 時是拿「別份語料的詞典」來訓練，避免這個偏差。"""
        import random
        rng = random.Random(seed)
        sents = []
        for line in segmented_lines:
            words = [canonical(w) for w in line.split()]
            if words:
                sents.append(("".join(words), self._words_to_tags(words)))
        self.tagger = _Perceptron()
        for ep in range(epochs):
            rng.shuffle(sents)
            correct = total = 0
            for s, gold in sents:
                for i, gt in enumerate(gold):
                    feats = self._features(s, i)
                    sc = self.tagger.score(feats)
                    allowed = _START if i == 0 else _ALLOWED[gold[i - 1]]
                    guess = max(allowed, key=lambda t: sc[t])
                    self.tagger.update(gt, guess, feats)
                    correct += guess == gt
                    total += 1
            if verbose:
                print(f"[segmenter] tagger epoch {ep + 1}/{epochs}  train tag acc={correct / max(total, 1):.4f}",
                      flush=True)
        self.tagger.average()

    # --- 對外介面 ---------------------------------------------------------------

    def _segment_cjk(self, canon: str) -> list[tuple[int, int]]:
        if self.tagger is None:
            return self.dp_segment(canon)[1]
        tags = self._viterbi(canon)
        spans, start = [], 0
        for i, t in enumerate(tags):
            if t in "ES":
                spans.append((start, i + 1))
                start = i + 1
        return spans

    def _fine_spans(self, canon: str) -> list[tuple[int, int]] | None:
        """把一個詞拆成「都在詞典裡、且每段至少兩字」的子詞；拆不乾淨就回 None
        （例如「學習」拆成「學／習」只是逐字，不算細拆）。"""
        if len(canon) < 3:
            return None
        if len(canon) <= 4:
            # 短詞直接比所有「切一刀」的方式，挑「最冷門那段」最常見的切法（maximin）。
            # 最大機率切分會偏好拆出高頻單字：「高鐵票」→「高／鐵票」、「中英文字」→
            # 「中／英文字」；maximin 會選「高鐵／票」「中英／文字」
            best, best_sc = None, -math.inf
            for k in range(1, len(canon)):
                a, b = canon[:k], canon[k:]
                la, lb = self.word_logp(a), self.word_logp(b)
                if la is None or lb is None:
                    continue
                if len(a) == 1 and len(b) == 1:
                    continue
                sc = min(la, lb) + (1.0 if len(a) >= 2 and len(b) >= 2 else 0.0)
                if sc > best_sc:
                    best, best_sc = [(0, k), (k, len(canon))], sc
            if best is not None:
                return best
        _, spans = self.dp_segment(canon, forbid=canon)
        if len(spans) < 2:
            return None
        pieces = [canon[a:b] for a, b in spans]
        multi = sum(len(p) >= 2 and p in self.word_counts for p in pieces)
        singles_ok = all(len(p) >= 2 and p in self.word_counts or len(p) == 1 for p in pieces)
        if multi == 0 or not singles_ok or sum(len(p) == 1 for p in pieces) > 1:
            return None
        return spans

    def tree(self, text: str) -> list[Token]:
        """完整的多層結果：每個詞的 children 是細拆的子詞（沒有就空）。"""
        tokens: list[Token] = []
        # 用正規化後的字串找區塊（全形數字「４５０」、全形英文「ＡＩ」才會跟半形一樣
        # 被當成一整串），再切回原文；canonical() 保證長度不變
        canon_text = canonical(text)
        for m in _CHUNK_RE.finditer(canon_text):
            base = m.start()
            chunk = text[base:m.end()]
            kind = _kind(m.group())
            if kind == "cjk":
                canon = m.group()
                for a, b in self._segment_cjk(canon):
                    tok = Token(chunk[a:b], base + a, base + b, "cjk")
                    fine = self._fine_spans(canon[a:b])
                    if fine:
                        tok.children = [Token(chunk[a + x:a + y], base + a + x, base + a + y, "cjk")
                                        for x, y in fine]
                    tokens.append(tok)
            elif kind == "latin":
                tok = Token(chunk, base, m.end(), "latin")
                parts = list(_LATIN_SPLIT_RE.finditer(unicodedata.normalize("NFKC", chunk))) \
                    if len(unicodedata.normalize("NFKC", chunk)) == len(chunk) else []
                # 只有拆出來的片段剛好拼回原字串才拆（naïve 這種帶非 ASCII 字母的字，
                # camelCase 規則會把 ï 吃掉——破壞測試抓到的）
                if len(parts) > 1 and "".join(p.group() for p in parts) == unicodedata.normalize("NFKC", chunk):
                    tok.children = [Token(chunk[p.start():p.end()], base + p.start(), base + p.end(), "latin")
                                    for p in parts]
                tokens.append(tok)
            else:
                tokens.append(Token(chunk, base, m.end(), kind))
        return tokens

    def segment(self, text: str, granularity: str = "word", keep_space: bool = False) -> list[str]:
        if granularity not in ("word", "fine", "char"):
            raise ValueError("granularity 必須是 word / fine / char")
        out: list[str] = []
        for tok in self.tree(text):
            if tok.kind == "space" and not keep_space:
                continue
            if granularity == "char" and tok.kind == "cjk":
                out.extend(tok.text)
            elif granularity == "fine" and tok.children:
                out.extend(c.text for c in tok.children)
            else:
                out.append(tok.text)
        return out

    def pretokenize(self, text: str) -> list[str]:
        """給 BPETokenizer 用：細顆粒的片段，接起來一定等於原文（含空白）。"""
        return self.segment(text, granularity="fine", keep_space=True)

    # --- 存讀 -------------------------------------------------------------------

    def save(self, out_dir: Path, min_count: int = 1) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        words = {w: c for w, c in self.word_counts.most_common() if c >= min_count}
        (out_dir / "lexicon.json").write_text(json.dumps(
            {"max_word_len": self.max_word_len, "words": words}, ensure_ascii=False), encoding="utf-8")
        if self.tagger is not None:
            (out_dir / "tagger.json").write_text(json.dumps(self.tagger.weights, ensure_ascii=False),
                                                 encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path) -> "Segmenter":
        out_dir = Path(out_dir)
        data = json.loads((out_dir / "lexicon.json").read_text(encoding="utf-8"))
        seg = cls(Counter(data["words"]), data.get("max_word_len", DEFAULT_MAX_WORD_LEN))
        seg.source_dir = out_dir
        tagger_path = out_dir / "tagger.json"
        if tagger_path.exists():
            seg.tagger = _Perceptron()
            seg.tagger.weights = json.loads(tagger_path.read_text(encoding="utf-8"))
        return seg


# --- 評估 ---------------------------------------------------------------------

def evaluate(seg: Segmenter, gold_lines: list[str]) -> dict:
    """SIGHAN 標準的詞級 precision / recall / F1（以字元區間比對）。"""
    tp = n_pred = n_gold = 0
    oov_hit = oov_total = 0
    for line in gold_lines:
        words = line.split()
        if not words:
            continue
        text = "".join(words)
        gold, pos = set(), 0
        for w in words:
            gold.add((pos, pos + len(w)))
            pos += len(w)
        pred, pos = set(), 0
        for w in seg.segment(text):
            pred.add((pos, pos + len(w)))
            pos += len(w)
        tp += len(gold & pred)
        n_pred += len(pred)
        n_gold += len(gold)
        pos = 0
        for w in words:
            if canonical(w) not in seg.word_counts:
                oov_total += 1
                oov_hit += (pos, pos + len(w)) in pred
            pos += len(w)
    p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4),
            "oov_recall": round(oov_hit / max(oov_total, 1), 4), "oov_words": oov_total}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "segmenter_runs")
    parser.add_argument("--segment", nargs="+", help="要斷詞的句子")
    parser.add_argument("--granularity", choices=("word", "fine", "char"), default="fine")
    parser.add_argument("--tree", action="store_true", help="輸出完整多層 JSON")
    parser.add_argument("--evaluate", type=Path, nargs="+", help="SIGHAN gold 檔（空白分隔）")
    args = parser.parse_args()

    seg = Segmenter.load(args.model)
    for sent in args.segment or []:
        if args.tree:
            print(json.dumps([t.to_dict() for t in seg.tree(sent)], ensure_ascii=False, indent=1))
        else:
            print(" / ".join(seg.segment(sent, args.granularity)))
    for path in args.evaluate or []:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        print(path.name, evaluate(seg, lines))


if __name__ == "__main__":
    main()
