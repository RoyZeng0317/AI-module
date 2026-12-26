"""手寫辨識訓練資料：下載公開資料集、把單字圖拼成文字行，統一輸出 manifest。

manifest 跟 OCR.py 同格式，多一個 source 欄位（驗證時分開統計錯誤率）：
    [{"image": "train/000001.png", "text": "...", "source": "iam"}, ...]

資料來源（只下載資料，不使用任何別人訓練好的模型）：

| 名稱  | 內容                       | 取得方式 |
|-------|----------------------------|----------|
| iam   | 英文手寫行，約 1 萬行      | --download iam（huggingface.co/datasets/Teklia/IAM-line） |
| casia | 簡體中文手寫行，約 5.2 萬行 | --download casia（huggingface.co/datasets/Teklia/CASIA-HWDB2-line） |
| 繁體  | 繁體中文單字圖             | 自行下載解壓 github.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset，再用 --synth --chars-dir 拼成文字行 |
| HWDB1 | 簡體單字 .gnt              | 自行下載後用 --synth --gnt-dir |

授權：IAM 官方條款限非商業研究使用；上面兩個 Hugging Face 頁面雖然標示 MIT，
仍請以原始資料庫的條款為準。本專案為私人非商業使用。

用法：
    python tranning/handwriting_data.py --download iam casia --out data/handwriting
    python tranning/handwriting_data.py --synth 20000 --chars-dir <繁體單字資料夾> \
        --corpus data/corpus_zh_starter.txt --out data/handwriting/tc
    # 沒有任何手寫資料時，先用字型檔產生練習資料（字型不是手寫，不能代表手寫準確度）
    python tranning/handwriting_data.py --synth 2000 --font C:/Windows/Fonts/kaiu.ttf \
        --corpus data/corpus_zh_starter.txt --out data/handwriting/font
"""

import argparse
import io
import json
import random
import re
import struct
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from train_utils import positive_int, run_cli

HF_DATASETS = {"iam": "Teklia/IAM-line", "casia": "Teklia/CASIA-HWDB2-line"}
SPLITS = {"train": "train", "validation": "val", "test": "test"}
STORE_HEIGHT = 96
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def write_manifest(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{path}：{len(records)} 行")


# ---------------------------------------------------------------- 下載

def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=60)


def _fetch(url: str, target: Path) -> Path:
    """下載到 .part 再改名，中斷後不會留下看起來完整的壞檔。"""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with _get(url) as response, part.open("wb") as f:
        expected, size = response.headers.get("Content-Length"), 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            size += len(chunk)
    if expected and size != int(expected):
        part.unlink()
        raise OSError(f"下載不完整（{size}/{expected} bytes）：{url}")
    part.replace(target)
    return target


def _rows(files):
    import pyarrow.parquet as pq

    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(64, columns=["image", "text"]):
            yield from batch.to_pylist()


def import_parquet(files, out: Path, split: str, source: str, limit: int | None = None) -> list[dict]:
    """把含 image/text 欄位的 parquet 轉成 PNG + manifest。files 可以是產生器，夠 limit 行就不再往下要。"""
    records, skipped = [], 0
    (out / split).mkdir(parents=True, exist_ok=True)
    for row in _rows(files):
        text = clean_text(row["text"] or "")
        if not text:
            skipped += 1
            continue
        name = f"{split}/{len(records):06d}.png"
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
        if image.height > STORE_HEIGHT:       # 訓練只用到 64，存 96 就夠，省硬碟也加快讀取
            image = image.resize((max(1, round(image.width * STORE_HEIGHT / image.height)), STORE_HEIGHT),
                                 Image.Resampling.BILINEAR)
        image.save(out / name, compress_level=1)
        records.append({"image": name, "text": text, "source": source})
        if len(records) == limit:
            break
    if skipped:
        print(f"略過 {skipped} 筆沒有文字的資料")
    write_manifest(out / f"{split}.json", records)
    return records


def download(name: str, out: Path, limit: int | None = None) -> None:
    base = f"https://huggingface.co/api/datasets/{HF_DATASETS[name]}/parquet/default"
    for remote, split in SPLITS.items():
        with _get(f"{base}/{remote}") as response:
            urls = json.load(response)

        def files():
            for i, url in enumerate(urls):
                print(f"下載 {name} {split} {i + 1}/{len(urls)}", flush=True)
                yield _fetch(url, out / name / "raw" / f"{split}-{i}.parquet")

        import_parquet(files(), out / name, split, name, limit)


# ---------------------------------------------------------------- 單字圖來源

def read_gnt(path: Path):
    """逐一讀出 CASIA HWDB1.x 的 (字, 灰階圖)。每筆：uint32 長度、2 bytes GBK、uint16 寬、uint16 高、點陣。"""
    with Path(path).open("rb") as f:
        while header := f.read(10):
            if len(header) < 10:
                raise ValueError(f"{path} 檔案不完整")
            size, tag, w, h = struct.unpack("<I2sHH", header)
            pixels = f.read(w * h)
            if size != 10 + w * h or len(pixels) != w * h:
                raise ValueError(f"{path} 不是有效的 .gnt 檔")
            char = tag.rstrip(b"\0").decode("gbk", errors="ignore")
            if len(char) == 1:
                yield char, np.frombuffer(pixels, np.uint8).reshape(h, w)


def _char_of(path: Path) -> str | None:
    """支援 `字_編號.png` 與 `字/任意檔名.png` 兩種放法。"""
    for candidate in (path.stem.split("_")[0], path.parent.name):
        candidate = unicodedata.normalize("NFC", candidate)
        if len(candidate) == 1 and not candidate.isascii():
            return candidate
    return None


class CharBank:
    """每個字有多張手寫樣本。每個字最後 10% 的樣本只給驗證集，避免同一張圖兩邊都出現。"""

    def __init__(self, chars_dir: Path | None = None, gnt_dir: Path | None = None):
        samples = defaultdict(list)
        if chars_dir:
            for path in sorted(Path(chars_dir).rglob("*")):
                if path.suffix.lower() in IMAGE_SUFFIXES and (char := _char_of(path)):
                    samples[char].append(path)
        if gnt_dir:
            for path in sorted(Path(gnt_dir).rglob("*.gnt")):
                for char, image in read_gnt(path):
                    samples[char].append(image)
        if not samples:
            raise ValueError("找不到任何單字圖，檔名應為「字_編號.png」或放在以該字命名的資料夾")
        self.samples = {"train": {}, "val": {}}
        for char, items in samples.items():
            held = max(1, len(items) // 10) if len(items) > 1 else 0
            self.samples["train"][char] = items[:len(items) - held]
            if held:
                self.samples["val"][char] = items[-held:]

    def __call__(self, char: str, size: int, split: str, rng: random.Random) -> Image.Image | None:
        items = self.samples[split].get(char)
        if not items:
            return None
        item = rng.choice(items)
        image = Image.fromarray(item) if isinstance(item, np.ndarray) else Image.open(item).convert("L")
        scale = size / max(image.size)
        return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                            Image.Resampling.BILINEAR)


class FontBank:
    def __init__(self, font: Path):
        self.path, self.fonts = str(font), {}
        self.missing = self._draw("\U0010ffff", 40)   # 字型缺字時畫出來的方框

    def _draw(self, char, size):
        font = self.fonts.setdefault(size, ImageFont.truetype(self.path, size))
        image = Image.new("L", (max(1, round(font.getlength(char))), round(size * 1.25)), 255)
        ImageDraw.Draw(image).text((0, 0), char, font=font, fill=0)
        return image

    def __call__(self, char, size, split, rng):
        if self._draw(char, 40).tobytes() == self.missing.tobytes():
            return None
        return self._draw(char, size).rotate(rng.uniform(-4, 4), Image.Resampling.BILINEAR, fillcolor=255)


class MixedBank:
    """多個字型輪流用，每個字隨機挑一個有這個字的字型，避免只記得一種字體。"""

    def __init__(self, banks: list):
        self.banks = banks

    def __call__(self, char, size, split, rng):
        for bank in rng.sample(self.banks, len(self.banks)):
            if (glyph := bank(char, size, split, rng)) is not None:
                return glyph
        return None


# ---------------------------------------------------------------- 拼成文字行

def render_line(text: str, bank, split: str, rng: random.Random, height: int = 96) -> tuple[Image.Image, str] | None:
    """逐字貼上，大小、高低、字距都隨機。缺圖的字從標註一併拿掉，圖和文字永遠一致。"""
    canvas = np.full((height, (len(text) + 2) * height), 255, np.uint8)
    x, kept = rng.randint(4, 20), []
    base = rng.uniform(0.62, 0.78) * height
    for char in text:
        if char == " ":
            x += round(base * 0.35)
            kept.append(char)
            continue
        glyph = bank(char, round(base * rng.uniform(0.9, 1.1)), split, rng)
        if glyph is None:
            continue
        pixels = np.asarray(glyph)[:height]
        h, w = pixels.shape
        y = min(max(0, (height - h) // 2 + rng.randint(-4, 4)), height - h)
        region = canvas[y:y + h, x:x + w]
        np.minimum(region, pixels[:, :region.shape[1]], out=region)
        x += w + rng.randint(-2, 6)
        kept.append(char)
    label = clean_text("".join(kept))
    rows = np.flatnonzero((canvas < 128).any(1))
    if not label or not len(rows):
        return None
    # 上下只留一點邊，跟 swin_handwriting.segment_lines 切出來的行一致；
    # 留白比例不同的話，模型在整頁照片上看到的字會比訓練時大，準確度會掉
    pad = max(3, round((rows[-1] - rows[0]) * 0.12))
    return Image.fromarray(canvas[max(0, rows[0] - pad):rows[-1] + 1 + pad, :x + 10]), label


def corpus_lines(corpus: Path, min_len: int = 6, max_len: int = 26) -> list[str]:
    """把語料切成一行長度的片段，保留標點與中英混排。"""
    raw = Path(corpus).read_text(encoding="utf-8-sig")
    # 也可以直接給訓練用的 manifest，拿裡面的句子來合成
    paragraphs = [row["text"] for row in json.loads(raw)] if Path(corpus).suffix == ".json" else raw.splitlines()
    lines = []
    for paragraph in paragraphs:
        text = clean_text(paragraph)
        start = 0
        while len(text) - start >= min_len:
            size = min_len + (start * 7 + len(text)) % (max_len - min_len + 1)
            if piece := text[start:start + size].strip():
                lines.append(piece)
            start += size
    if len(lines) < 10:
        raise ValueError(f"{corpus} 的內容太少，至少要能切出 10 行")
    return lines


def synthesize(bank, corpora: list[Path], out: Path, count: int, source: str, seed: int = 0,
               min_len: int = 6, max_len: int = 26) -> None:
    lines = [line for corpus in corpora for line in corpus_lines(corpus, min_len, max_len)]
    random.Random(seed).shuffle(lines)
    lines = list(dict.fromkeys(lines))      # 重複的句子只留一次，驗證集才不會跟訓練集相同
    if len(lines) < 10:
        raise ValueError(f"語料去掉重複後只剩 {len(lines)} 種句子，內容太少，至少要 10 種")
    trained = set()
    cut = len(lines) * 9 // 10        # 驗證集的句子取自語料後 10%，不跟訓練集重複
    for split, pool, n in (("train", lines[:cut], count), ("val", lines[cut:], max(1, count // 10))):
        rng = random.Random(f"{seed}-{split}")
        (out / split).mkdir(parents=True, exist_ok=True)
        records, tries = [], 0
        while len(records) < n and tries < n * 20:
            tries += 1
            result = render_line(rng.choice(pool), bank, split, rng)
            # 字型缺字會被拿掉，不同句子可能因此變成一樣，所以要用最後的文字再比一次
            if result is None or (split == "val" and result[1] in trained):
                continue
            name = f"{split}/{len(records):06d}.png"
            result[0].save(out / name)
            records.append({"image": name, "text": result[1], "source": source})
        if split == "train":
            trained = {r["text"] for r in records}
        if len(records) < n:
            print(f"警告：{split} 只產生 {len(records)}/{n} 行，單字圖涵蓋的字太少")
        write_manifest(out / f"{split}.json", records)


def main():
    parser = argparse.ArgumentParser(description="下載／合成手寫辨識訓練資料")
    parser.add_argument("--download", nargs="+", choices=HF_DATASETS)
    parser.add_argument("--limit", type=positive_int, help="每個 split 最多匯入幾行（先小量試跑用）")
    parser.add_argument("--synth", type=positive_int, metavar="N", help="合成 N 行訓練資料（另加 10%% 驗證）")
    parser.add_argument("--chars-dir", type=Path)
    parser.add_argument("--gnt-dir", type=Path)
    parser.add_argument("--font", type=Path, nargs="+", help="可以給多個字型檔，隨機混用")
    parser.add_argument("--corpus", type=Path, nargs="+", help="文字檔，或訓練用的 manifest（.json）")
    parser.add_argument("--min-len", type=positive_int, default=6, help="合成的每行最少幾個字")
    parser.add_argument("--max-len", type=positive_int, default=26, help="合成的每行最多幾個字")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.download and not args.synth:
        parser.error("請指定 --download 或 --synth")
    for name in args.download or []:
        download(name, args.out, args.limit)
    if args.synth:
        if not args.corpus or not (args.font or args.chars_dir or args.gnt_dir):
            parser.error("--synth 需要 --corpus，以及 --chars-dir、--gnt-dir 或 --font 其中之一")
        if args.font:
            bank, source = MixedBank([FontBank(f) for f in args.font]), "font"
        else:
            bank, source = CharBank(args.chars_dir, args.gnt_dir), "chars"
        if args.min_len > args.max_len:
            parser.error("--min-len 不能大於 --max-len")
        synthesize(bank, args.corpus, args.out, args.synth, source, min_len=args.min_len, max_len=args.max_len)


if __name__ == "__main__":
    run_cli(main)
