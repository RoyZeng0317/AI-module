"""segmentation_data.py — 下載斷詞訓練資料、訓練 fine_segmenter + typo_corrector。

資料來源（網路公開資料）：SIGHAN 2005 第二屆國際中文斷詞評測（icwb2-data），
GitHub 鏡像 yuikns/icwb2-data。四份人工斷好詞的語料：
  as     中研院平衡語料（繁體，台灣用語，約 545 萬詞）
  cityu  香港城市大學（繁體，約 146 萬詞）
  msr    微軟亞洲研究院（簡體，約 237 萬詞）
  pku    北京大學（簡體，約 110 萬詞）
這份資料是給研究用的，本專案是私人非商業使用。原始檔不進版控（約 75MB），
放在 data/segmentation/icwb2/，用 --download 重新抓。

訓練流程（build）：
  1. 四份語料的詞全部進詞典（繁簡在正規化後共用）
  2. 可選：從純文字語料（預設 data/corpus_zh_starter.txt，維基百科）無監督找新詞
  3. 字標註感知器：拿 AS（部分）＋ CityU 的句子訓練。「詞典特徵」用交叉的方式算：
     訓練某一半句子時，詞典扣掉那一半自己的詞——不然模型會學到「詞典說是詞就
     一定是詞」，碰到詞典沒有的新詞就不會切
  4. 錯字糾正器（typo_corrector）的字雙連統計用同一批語料＋純文字語料

Usage:
    python segmentation_data.py --download
    python segmentation_data.py --build --out tranning/segmenter_runs
    python segmentation_data.py --evaluate --out tranning/segmenter_runs
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fine_segmenter import Segmenter, canonical, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "segmentation" / "icwb2"
DEFAULT_OUT = Path(__file__).resolve().parent / "segmenter_runs"
DEFAULT_RAW_CORPUS = ROOT / "data" / "corpus_zh_starter.txt"
_BASE_URL = "https://raw.githubusercontent.com/yuikns/icwb2-data/master/"
FILES = {
    "as_training": "training/as_training.utf8",
    "cityu_training": "training/cityu_training.utf8",
    "msr_training": "training/msr_training.utf8",
    "pku_training": "training/pku_training.utf8",
    "as_test": "gold/as_testing_gold.utf8",
    "cityu_test": "gold/cityu_test_gold.utf8",
    "msr_test": "gold/msr_test_gold.utf8",
    "pku_test": "gold/pku_test_gold.utf8",
}


def download(data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rel in FILES.items():
        dest = data_dir / f"{name}.utf8"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"已存在 {dest.name}")
            continue
        print(f"下載 {rel} ...", flush=True)
        with urllib.request.urlopen(_BASE_URL + rel, timeout=120) as r:
            dest.write_bytes(r.read())


def read_lines(path: Path) -> list[str]:
    return [l for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def _word_counter(lines: list[str], max_len: int) -> Counter:
    c: Counter = Counter()
    for line in lines:
        for w in line.split():
            if len(w) <= max_len:
                c[canonical(w)] += 1
    return c


def split_dev(lines: list[str], n: int, seed: int, dev_path: Path) -> list[str]:
    """固定抽 n 句當驗證集寫到 dev_path，回傳剩下的訓練句。同一個 seed 每次抽到的都一樣。"""
    if n <= 0:
        return lines
    idx = list(range(len(lines)))
    random.Random(f"dev-{seed}-{dev_path.stem}").shuffle(idx)
    dev_idx = set(idx[:n])
    dev_path.write_text("\n".join(lines[i] for i in sorted(dev_idx)) + "\n", encoding="utf-8")
    return [l for i, l in enumerate(lines) if i not in dev_idx]


_STRIP_RE = None


def sentence_key(line: str) -> str:
    """重複句比對用的鍵：去空白（斷詞標記）、繁簡與全半形統一，再去掉標點與數字——
    「同一句話只差標點或數字」也算重複。"""
    global _STRIP_RE
    import re
    if _STRIP_RE is None:
        from fine_segmenter import CJK_CLASS
        _STRIP_RE = re.compile(f"[^{CJK_CLASS}A-Za-z]")
    return _STRIP_RE.sub("", canonical("".join(line.split())))


def check_leakage(data_dir: Path = DATA_DIR, min_len: int = 6, split: str = "test") -> dict:
    """訓練檔 vs 測試檔（或 dev）的重複句檢查。兩種：
      exact     去掉空白後一模一樣
      normalized 繁簡、全半形、標點、數字都忽略後一樣
    min_len：正規化後少於這麼多字的短句（「謝謝」「是的」）不算洩漏，自然語言本來就會重複。
    回傳每份語料的統計和重複句清單，leaked_keys 給 evaluate 排除用。"""
    report = {}
    train_all_exact: Counter = Counter()
    train_all_norm: Counter = Counter()
    for n in ("as", "cityu", "msr", "pku"):
        p = data_dir / f"{n}_training.utf8"
        if p.exists():
            for l in read_lines(p):
                train_all_exact["".join(l.split())] += 1
                train_all_norm[sentence_key(l)] += 1
    if split == "dev":
        # dev 是從訓練檔切出來的：先把 dev 句本身從計數扣掉一次，剩下的才是「訓練裡另外
        # 還有一份一樣的句子」
        for n in ("as", "cityu", "msr", "pku"):
            p = data_dir / f"{n}_dev.utf8"
            if p.exists():
                for l in read_lines(p):
                    train_all_exact["".join(l.split())] -= 1
                    train_all_norm[sentence_key(l)] -= 1
    for n in ("as", "cityu", "msr", "pku"):
        p = data_dir / f"{n}_{split}.utf8"
        if not p.exists():
            continue
        lines = read_lines(p)
        exact = norm = 0
        examples, leaked = [], []
        for l in lines:
            raw, key = "".join(l.split()), sentence_key(l)
            if len(key) < min_len:
                continue
            if train_all_exact[raw] > 0:
                exact += 1
                leaked.append(key)
                if len(examples) < 5:
                    examples.append(raw[:40])
            elif train_all_norm[key] > 0:
                norm += 1
                leaked.append(key)
        report[n] = {"sentences": len(lines), "exact_dup": exact, "normalized_dup": norm,
                     "dup_ratio": round((exact + norm) / max(len(lines), 1), 4),
                     "examples": examples, "leaked_keys": leaked}
        print(f"[leakage] {n}_{split}: {len(lines)} 句，完全重複 {exact}，正規化後重複 {norm}"
              f"（{report[n]['dup_ratio']:.2%}） 例：{examples[:3]}", flush=True)
    return report


def build(out_dir: Path = DEFAULT_OUT, data_dir: Path = DATA_DIR, raw_corpus: Path | None = DEFAULT_RAW_CORPUS,
          tagger_chars: int = 4_000_000, epochs: int = 3, seed: int = 0,
          prune: float = 0.05, dev_lines: int = 2000) -> Segmenter:
    t0 = time.time()
    corpora = {n: read_lines(data_dir / f"{n}_training.utf8") for n in ("as", "cityu", "msr", "pku")}
    # 驗證集：從每份訓練檔固定抽 dev_lines 句，完全不參與詞典、標註器、錯字統計，
    # 只拿來挑版本／調參。測試集只在最後量一次（2026-12-25 改：之前是看測試分數挑版本）
    corpora = {n: split_dev(lines, dev_lines, seed, data_dir / f"{n}_dev.utf8")
               for n, lines in corpora.items()}
    seg = Segmenter()
    for n, lines in corpora.items():
        seg.add_segmented(lines)
        print(f"[build] {n}: {len(lines)} 句，詞典累計 {len(seg.word_counts)} 詞", flush=True)

    raw_texts: list[str] = []
    if raw_corpus is not None and Path(raw_corpus).exists():
        raw_texts = Path(raw_corpus).read_text(encoding="utf-8").splitlines()
        found = seg.discover(raw_texts)
        print(f"[build] 從 {Path(raw_corpus).name} 新發現 {len(found)} 詞，例如 "
              f"{list(found)[:15]}", flush=True)

    # 標註器訓練句：CityU 全部 + AS 抽樣，總字數控制在 tagger_chars 內
    rng = random.Random(seed)
    as_lines = corpora["as"][:]
    rng.shuffle(as_lines)
    train_sents = list(corpora["cityu"])
    n_chars = sum(len(l) for l in train_sents)
    for l in as_lines:
        if n_chars >= tagger_chars:
            break
        train_sents.append(l)
        n_chars += len(l)
    rng.shuffle(train_sents)
    # 詞典特徵：訓練時把「訓練句自己的詞」從詞典扣掉（jackknife），不然模型會學到
    # 「詞典說是詞就一定是詞」。第一版拆成兩半各訓練一個再平均權重，AS 測試 F1 反而
    # 比單一模型低 1.5 個百分點（兩邊的詞典特徵分佈不同，平均後互相抵消），改成單一模型。
    full_counts = Counter(seg.word_counts)
    seg.word_counts = full_counts - _word_counter(train_sents, seg.max_word_len)
    seg._refresh()
    print(f"[build] 標註器：{len(train_sents)} 句、{n_chars} 字，訓練用詞典 {len(seg.word_counts)} 詞", flush=True)
    seg.train_tagger(train_sents, epochs=epochs, seed=seed)
    seg.tagger.weights = {f: {t: round(v, 2) for t, v in tw.items() if abs(v) >= prune}
                          for f, tw in seg.tagger.weights.items()}
    seg.tagger.weights = {f: tw for f, tw in seg.tagger.weights.items() if tw}
    seg.word_counts = full_counts
    seg._refresh()
    seg.save(out_dir)

    from typo_corrector import TypoCorrector
    texts = ["".join(l.split()) for lines in corpora.values() for l in lines] + raw_texts
    corrector = TypoCorrector.train(seg, texts)
    corrector.save(out_dir)
    meta = {"sources": [n for n in FILES if n.endswith("_training")], "raw_corpus": str(raw_corpus) if raw_texts else None,
            "tagger_chars": n_chars, "epochs": epochs, "dev_lines_per_corpus": dev_lines, "seconds": round(time.time() - t0, 1),
            "lexicon_words": len(seg.word_counts), "tagger_features": len(seg.tagger.weights)}
    (Path(out_dir) / "build_info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] 完成：{meta}", flush=True)
    return seg


def run_evaluation(out_dir: Path = DEFAULT_OUT, data_dir: Path = DATA_DIR, split: str = "test",
                   exclude_leaked: bool = True) -> dict:
    """split="dev" 挑版本用；"test" 只在最後量一次。exclude_leaked：另外算一份
    「排除跟訓練檔重複的句子」的分數。"""
    seg = Segmenter.load(out_dir)
    leaks = check_leakage(data_dir, split=split) if exclude_leaked else {}
    results = {}
    for name in ("as", "cityu", "msr", "pku"):
        path = data_dir / f"{name}_{split}.utf8"
        if not path.exists():
            continue
        lines = read_lines(path)
        results[name] = evaluate(seg, lines)
        if name in leaks and leaks[name]["leaked_keys"]:
            bad = set(leaks[name]["leaked_keys"])
            clean = [l for l in lines if sentence_key(l) not in bad]
            results[name]["f1_without_dups"] = evaluate(seg, clean)["f1"]
            results[name]["sentences_without_dups"] = len(clean)
        print(f"{name}_{split}", results[name], flush=True)
    return results


def evaluate_typos(out_dir: Path = DEFAULT_OUT, data_dir: Path = DATA_DIR, n_sents: int = 1000,
                   seed: int = 0, names=("as", "cityu", "msr"), split: str = "test") -> dict:
    """錯字容錯評估：在 SIGHAN 測試句上每句隨機換掉一個字（同音 70%、近音 15%、
    形近 15%，跟真實輸入法錯字的比例大致相近），量三件事：
      fixed            被改回原句的比例
      false_alarm      乾淨句子被亂改的比例（越低越好）
      seg_f1_*         帶錯字的句子斷詞 F1：不糾正 vs 先糾正
    注意：造錯字跟糾錯用的是同一套易混字表，對「表外的錯字」會偏樂觀。"""
    from typo_corrector import TypoCorrector
    rng = random.Random(seed)
    seg = Segmenter.load(out_dir)
    corr = TypoCorrector.load(out_dir, seg)
    report = {}
    for name in names:
        path = data_dir / f"{name}_{split}.utf8"
        if not path.exists():
            continue
        lines = [l for l in read_lines(path) if 8 <= len("".join(l.split())) <= 60]
        rng.shuffle(lines)
        lines = lines[:n_sents]
        fixed = alarms = n = 0
        noisy_gold, fixed_gold = [], []
        t0 = time.time()
        for line in lines:
            words = line.split()
            clean = "".join(words)
            alarms += corr.correct(clean).text != clean
            pos = [i for i, c in enumerate(clean) if "一" <= c <= "鿿"]
            if not pos:
                continue
            i = rng.choice(pos)
            cands = corr.confusable(clean[i])
            kind = rng.choices(["homophone", "near_homophone", "glyph"], [0.7, 0.15, 0.15])[0]
            pool = [c for c, k in cands if kind in k] or [c for c, _ in cands]
            if not pool:
                continue
            simplified = corr._looks_simplified(clean)
            bad = corr._to_surface(rng.choice(pool[:10]), simplified)
            noisy = clean[:i] + bad + clean[i + 1:]
            out = corr.correct(noisy).text
            fixed += out == clean
            n += 1
            # 錯字是一字換一字，詞界不變，所以直接拿 gold 的詞界比對
            noisy_gold.append((noisy, line))
            fixed_gold.append((out, line))
        def seg_f1(pairs):
            tp = n_pred = n_gold = 0
            for text, gold_line in pairs:
                gold, k = set(), 0
                for w in gold_line.split():
                    gold.add((k, k + len(w)))
                    k += len(w)
                pred, k = set(), 0
                for w in seg.segment(text):
                    pred.add((k, k + len(w)))
                    k += len(w)
                tp += len(gold & pred)
                n_pred += len(pred)
                n_gold += len(gold)
            p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
            return round(2 * p * r / max(p + r, 1e-9), 4)
        clean_pairs = [("".join(l.split()), l) for _, l in noisy_gold]
        report[name] = {"sentences": n, "fixed": round(fixed / max(n, 1), 4),
                        "false_alarm": round(alarms / max(len(lines), 1), 4),
                        "seg_f1_clean": seg_f1(clean_pairs), "seg_f1_noisy": seg_f1(noisy_gold),
                        "seg_f1_noisy_corrected": seg_f1(fixed_gold),
                        "seconds": round(time.time() - t0, 1)}
        print(name, report[name], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--evaluate-typos", action="store_true", help="錯字容錯評估（見 evaluate_typos）")
    parser.add_argument("--typo-sents", type=int, default=1000)
    parser.add_argument("--split", choices=("dev", "test"), default="dev",
                        help="評估用哪一份：dev 挑版本／調參用（預設），test 只在最後量一次")
    parser.add_argument("--check-leakage", action="store_true", help="訓練檔 vs dev/test 重複句檢查")
    parser.add_argument("--dev-lines", type=int, default=2000, help="每份訓練檔切出幾句當驗證集")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--raw-corpus", type=Path, default=DEFAULT_RAW_CORPUS,
                        help="無監督新詞發現與錯字語境統計用的純文字語料；給不存在的路徑就略過")
    parser.add_argument("--tagger-chars", type=int, default=4_000_000)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.download:
        download(args.data_dir)
    if args.build:
        build(args.out, args.data_dir, args.raw_corpus, args.tagger_chars, args.epochs,
              dev_lines=args.dev_lines)
    if args.check_leakage:
        check_leakage(args.data_dir, split=args.split)
    if args.evaluate:
        run_evaluation(args.out, args.data_dir, split=args.split)
    if args.evaluate_typos:
        evaluate_typos(args.out, args.data_dir, args.typo_sents, split=args.split)


if __name__ == "__main__":
    main()
