"""Stratified train/validation/test dataset splitter.

Expects a directory of images arranged one subfolder per class (the
torchvision ImageFolder layout) — this is the layout the road-sign
recognition dataset (CLAUDE.md to-do #4) will use:

    dataset/
        stop_sign/
            a.jpg
            b.jpg
        speed_limit_50/
            c.jpg
            ...

Splits each class independently (stratified) so every split ends up with a
representative mix of classes even when some classes are rare — important
for a road-sign dataset where common signs vastly outnumber rare ones.
Output layout:

    output/
        train/<class>/...
        val/<class>/...
        test/<class>/...

Usage:
    python data_split.py --source dataset --output output
    python data_split.py --source dataset --output output --train 0.7 --val 0.15 --test 0.15 --seed 42
    # 同一張原圖有多個版本／裁圖時一定要分組，否則會洩漏（regex 的第 1 個括號是組名）
    python data_split.py --source data/pcb_crops --output data/pcb_split --group-regex "^(.+?)__"
"""

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

from leakage_check import regex_group_key

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_classes(source: Path) -> list:
    return sorted(p for p in source.iterdir() if p.is_dir())


def split_files(files: list, train: float, val: float, test: float, seed: int) -> dict:
    assert abs(train + val + test - 1.0) < 1e-6, "train+val+test must sum to 1.0"
    shuffled = files[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = round(n * train)
    n_val = round(n * val)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def assign_groups(keys: list, ratios: dict, seed: int = 42) -> list:
    """為每筆資料決定要放哪一份，同一個 key（同一張原圖、同一句話…）一定在同一份，避免資料洩漏。

    keys 與資料一一對應；ratios 例如 {"train": 0.8, "val": 0.2}。回傳每筆的份名。
    以組為單位，實際比例只能盡量接近；組數比份數少時無法公平評估，直接報錯。
    """
    ratios = {name: ratio for name, ratio in ratios.items() if ratio > 0}
    sizes = Counter(keys)
    if len(sizes) < len(ratios):
        raise ValueError(f"只有 {len(sizes)} 組不同來源的資料，分不成 {len(ratios)} 份（{'、'.join(ratios)}）")
    groups = sorted(sizes, key=str)
    random.Random(seed).shuffle(groups)
    # 大致由大到小放，比例比較準；加一點亂數，換 seed 才會換到不同的組
    rng = random.Random(seed)
    groups.sort(key=lambda g: -sizes[g] * rng.uniform(0.3, 1))
    total, placed, where = sum(ratios.values()), Counter(), {}
    for position, group in enumerate(groups):
        empty = [name for name in ratios if not placed[name]]
        # 剩下的組只夠每份空的各拿一組時，先補空的
        options = empty if len(groups) - position <= len(empty) else ratios
        name = max(options, key=lambda n: ratios[n] / total * len(keys) - placed[n])
        where[group] = name
        placed[name] += sizes[group]
    return [where[key] for key in keys]


def _split_grouped(classes: list, ratios: dict, seed: int, group_regex: str) -> dict:
    """{類別資料夾: {份名: [檔案]}}。所有類別一起分組：同一塊板子的不同瑕疵也不能分到兩邊。"""
    items = [(c, p) for c in classes for p in sorted(c.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    keys = [regex_group_key(p, group_regex) for _, p in items]
    missing = [p.name for (_, p), key in zip(items, keys) if key is None]
    if missing:
        raise ValueError(f"有 {len(missing)} 個檔名不符合 --group-regex，例如 {missing[0]}")
    parts = {c: {name: [] for name in ratios} for c in classes}
    for (c, p), name in zip(items, assign_groups(keys, ratios, seed)):
        parts[c][name].append(p)
    return parts


def split_dataset(source: Path, output: Path, train: float = 0.7, val: float = 0.15,
                   test: float = 0.15, seed: int = 42, move: bool = False,
                   group_regex: str | None = None) -> dict:
    """Split every class subfolder under `source` into train/val/test under
    `output`, using the same ratios per class (stratified). Returns a
    {class_name: {split_name: file_count}} summary.
    """
    classes = list_classes(source)
    if not classes:
        raise ValueError(f"No class subfolders found under {source}")

    old = next((p for name in ("train", "val", "test") for p in (output / name).rglob("*")
                if p.suffix.lower() in IMAGE_EXTS), None)
    if old:
        raise FileExistsError(f"{output} 已經有切分好的圖片（{old.name} 等）。混進舊的切分會造成資料洩漏，"
                              "請換一個輸出資料夾，或先自行清空")

    ratios = {"train": train, "val": val, "test": test}
    assert abs(sum(ratios.values()) - 1.0) < 1e-6, "train+val+test must sum to 1.0"
    grouped = _split_grouped(classes, ratios, seed, group_regex) if group_regex else None

    summary = {}
    for class_dir in classes:
        files = [p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        if not files:
            continue
        parts = grouped[class_dir] if grouped else split_files(files, train, val, test, seed)
        summary[class_dir.name] = {}
        for split_name, split_files_ in parts.items():
            dest_dir = output / split_name / class_dir.name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for f in split_files_:
                dest = dest_dir / f.name
                (shutil.move if move else shutil.copy2)(str(f), str(dest))
            summary[class_dir.name][split_name] = len(split_files_)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Stratified train/val/test dataset splitter")
    parser.add_argument("--source", required=True, help="dataset root, one subfolder per class")
    parser.add_argument("--output", required=True, help="where to write train/val/test folders")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--move", action="store_true", help="move files instead of copying")
    parser.add_argument("--group-regex", help="檔名中第 1 個括號相同的圖片放在同一份，避免資料洩漏")
    args = parser.parse_args()

    summary = split_dataset(Path(args.source), Path(args.output), args.train, args.val,
                             args.test, args.seed, args.move, args.group_regex)
    total = {"train": 0, "val": 0, "test": 0}
    for cls, counts in summary.items():
        print(f"{cls}: {counts}")
        for k, v in counts.items():
            total[k] += v
    print(f"TOTAL: {total}")


if __name__ == "__main__":
    main()
