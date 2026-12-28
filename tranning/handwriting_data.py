"""手寫辨識訓練資料：下載公開資料集、把單字圖拼成文字行，統一輸出 manifest。

manifest 跟 OCR.py 同格式，多一個 source 欄位（驗證時分開統計錯誤率）：
    [{"image": "train/000001.png", "text": "...", "source": "iam"}, ...]

資料來源（只下載資料，不使用任何別人訓練好的模型）：

| 名稱  | 內容                       | 取得方式 |
|-------|----------------------------|----------|
| iam   | 英文手寫行，約 1 萬行      | --download iam（huggingface.co/datasets/Teklia/IAM-line） |
| casia | 簡體中文手寫行，約 5.2 萬行 | --download casia（huggingface.co/datasets/Teklia/CASIA-HWDB2-line） |
| tc    | 繁體單字圖，約 1.3 萬字、68 萬張 | --download tc（github.com/chenkenanalytic/handwritting_data_all，約 1.1GB，需要 git） |
| hwdb1 | 單字圖 .gnt，約 290 人、含標點與英數 | --download hwdb1（huggingface.co/datasets/OrkaZeta/HWDB1，約 2.4GB） |
| mathwriting | 單行算式（真人手寫筆跡），含 α μ Ω √ = | --download mathwriting（Google MathWriting 2024，約 3.1GB） |

目前找不到公開的繁體手寫「整行」資料，所以繁體的行是用 --synth 把單字圖拼起來的。
同一作者另有 50x50 的常用字版（AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset），
縮得太小，筆畫多的字常糊成一團，所以不用。hwdb1 標註是簡體，但繁簡同形的字（我、的、是…）約有一半，拿來補真實掃描的筆跡。

授權：IAM、CASIA（casia、hwdb1）限非商業研究使用，Hugging Face 頁面標示不同時以原始
資料庫為準；mathwriting 為 CC BY-NC-SA 4.0；tc 為 CC BY-NC-SA 4.0，由 AI . FREE Team 改作自 STUST EECS_Chinese MNIST。
本專案為私人非商業使用。

用法：
    python tranning/handwriting_data.py --download iam casia --out data/handwriting
    python tranning/handwriting_data.py --download tc hwdb1 --out data/handwriting
    python tranning/handwriting_data.py --synth 20000 --min-count 10 --corpus data/corpus_zh_starter.txt \
        --chars-dir data/handwriting/tc_chars --gnt-dir data/handwriting/hwdb1 --out data/handwriting/tc
    # 沒有任何手寫資料時，先用字型檔產生練習資料（字型不是手寫，不能代表手寫準確度）
    python tranning/handwriting_data.py --synth 2000 --font C:/Windows/Fonts/kaiu.ttf \
        --corpus data/corpus_zh_starter.txt --out data/handwriting/font
"""

import argparse
import io
import json
import random
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
import unicodedata
import urllib.request
import zipfile
import zlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from train_utils import open_image, positive_int, run_cli

HF_DATASETS = {"iam": "Teklia/IAM-line", "casia": "Teklia/CASIA-HWDB2-line"}
TC_REPO = "https://github.com/chenkenanalytic/handwritting_data_all"
HWDB1_URL = "https://huggingface.co/datasets/OrkaZeta/HWDB1/resolve/main/{}.zip"
# HWDB1 跟 casia（HWDB2）是同一批人寫的。照官方的分法，訓練的人只用來訓練、測試的人只用來驗證與測試，
# 兩種資料一起訓練時，同一個人才不會兩邊都出現
MATH_URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"
MATH_SPLITS = {"train": "train", "valid": "val", "test": "test"}      # synthetic/ 是拼的、symbols/ 是從 train 剪的，都不用
HWDB1_PARTS = {"Gnt1.0TrainPart1": "train", "Gnt1.1TrainPart1": "train", "Gnt1.1Test": "test"}
SPLITS = {"train": "train", "validation": "val", "test": "test"}
STORE_HEIGHT = 96
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


# casia 的標註一律用半形標點；手寫看不出全形半形，合成資料也統一成半形，同一個樣子才不會有兩種答案
HALF_WIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}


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


def download_tc(out: Path) -> None:
    """繁體單字圖。接回一個 zip 直接讀，不解壓成 68 萬個小檔。"""
    target = out / "tc_chars" / "all_data.zip"
    if target.exists():
        print(f"{target} 已存在，略過下載")
        return
    if not shutil.which("git"):
        raise OSError("下載繁體單字圖需要 git，請先安裝 Git for Windows")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with tempfile.TemporaryDirectory(dir=target.parent, ignore_cleanup_errors=True) as clone:
        print("下載繁體單字圖（約 1.1GB）", flush=True)
        if subprocess.run(["git", "clone", "--quiet", "--depth", "1", TC_REPO, clone]).returncode:
            raise OSError("下載失敗，請確認網路與硬碟空間（過程需要約 4GB）後再試一次")
        pieces = sorted(Path(clone).glob("all_data.zip.*"))
        with part.open("wb") as whole:
            for piece in pieces:
                with piece.open("rb") as f:
                    shutil.copyfileobj(f, whole, 1 << 20)
    if not zipfile.is_zipfile(part):
        part.unlink()
        raise OSError("下載的繁體單字圖不完整，請再試一次")
    part.replace(target)


def download_hwdb1(out: Path) -> None:
    target = out / "hwdb1"
    for part, group in HWDB1_PARTS.items():
        print(f"下載 {part}（0.5～1GB）", flush=True)
        archive = _fetch(HWDB1_URL.format(part), target / f"{part}.zip")
        if not zipfile.is_zipfile(archive):
            archive.unlink()
            raise OSError(f"下載的 {part} 不是 zip，網站可能暫時有問題，請稍後再試一次")
        (target / group).mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                path = target / group / Path(info.filename).name
                if path.suffix == ".gnt" and not (path.exists() and path.stat().st_size == info.file_size):
                    path.write_bytes(z.read(info))


# ---------------------------------------------------------------- 算式（MathWriting）
# 只收讀得成一行字的符號；沒列在這裡的（分數、矩陣、戴帽子的字母…）整行不要，不能只拿掉那個符號，否則圖文不符
MATH_SYMBOLS = dict(zip(
    r"""\alpha \beta \gamma \delta \epsilon \varepsilon \theta \lambda \mu \pi \rho \sigma \tau \phi \varphi \omega
    \eta \psi \Delta \Omega \Phi \Sigma \times \div \pm \cdot \le \ge \leq \geq \ne \neq \approx \equiv \rightarrow
    \longrightarrow \to \Rightarrow \infty \partial \int \sum \in \prime \{ \} \% \# \& \| \circ \angle \sim""".split(),
    "α β γ δ ε ε θ λ μ π ρ σ τ φ φ ω η ψ Δ Ω Φ Σ × ÷ ± · ≤ ≥ ≤ ≥ ≠ ≠ ≈ ≡ → → → ⇒ ∞ ∂ ∫ ∑ ∈ ' { } % # & | ° ∠ ~".split()))
MATH_PLAIN = set("0123456789+-=<>()[]/|,.;:!*' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
MATH_LIMITS = re.compile(r"(\\sum|\\int|lim|max|min|sup|inf)[_^]")          # 上下限寫在符號的上面或下面，不是一行


def linear_math(latex: str) -> str | None:
    """單行算式的 LaTeX 轉成一般文字，例如 \\alpha=\\sqrt{LC} -> α=√(LC)、10^{4} -> 10^4；不是單行就回傳 None。

    次方與下標用 ^、_ 標出來：直接接在後面的話，10 的 4 次方會變成 104，意思就錯了。
    """
    if MATH_LIMITS.search(latex):
        return None
    tokens = re.findall(r"\\[A-Za-z]+|\\.|\S", latex)
    at = 0

    def group() -> str | None:
        """一個 {...} 或單獨一個符號。"""
        nonlocal at
        if at >= len(tokens) or tokens[at] != "{":
            return sequence(1)
        at += 1
        inner = sequence()
        if at >= len(tokens) or inner is None:
            return None
        at += 1
        return inner

    def sequence(count: int | None = None) -> str | None:
        nonlocal at
        out = ""
        while at < len(tokens) and tokens[at] != "}" and count != 0:
            token = tokens[at]
            at += 1
            if token in ("^", "_", "\\sqrt"):
                if token == "\\sqrt" and at < len(tokens) and tokens[at] == "[":
                    return None                                    # 開三次方以上，小數字寫在根號左上角
                inner = group()
                if not inner or (token != "\\sqrt" and (re.search(r"[\^_√]", inner) or len(inner) > 6)):
                    return None                                    # 次方裡還有次方，或次方太長
                if token == "^" and set(inner) == {"'"}:
                    out += inner
                else:
                    simple = len(inner) == 1 or re.fullmatch(r"[\d.]+", inner)
                    out += {"\\sqrt": "√"}.get(token, token) + (inner if simple else f"({inner})")
            elif token in MATH_SYMBOLS:
                out += MATH_SYMBOLS[token]
            elif token in MATH_PLAIN:
                out += token
            elif token == "{":
                at -= 1
                inner = group()
                if inner is None or re.search(r"[\^_]", inner):    # {2^{7}}^{9} 會變成分不出層次的 2^7^9
                    return None
                out += inner
            else:
                return None
            count = None if count is None else count - 1
        return out

    text = sequence()
    return None if not text or at < len(tokens) else text.replace("···", "...")


def render_ink(strokes: list[np.ndarray], rng: random.Random) -> np.ndarray | None:
    """把筆跡座標畫成跟掃描文字行一樣的灰階圖：高 96、白底深色筆畫，四周留一點空白。"""
    points = np.concatenate(strokes)
    low, size = points.min(0), np.ptp(points, 0)
    if size.max() <= 0:
        return None
    margin = rng.randint(4, 12)
    # 很扁的算式（例如 a--b）不要放大到筆畫塞滿整行
    scale = (STORE_HEIGHT - 2 * margin) / max(size[1], size[0] / 20, 1e-6)
    width = max(8, round(size[0] * scale) + 2 * margin)
    top = (STORE_HEIGHT - size[1] * scale) / 2
    canvas = np.full((STORE_HEIGHT, width), 255, np.uint8)
    pen, ink = rng.randint(2, 5), rng.randint(0, 90)
    for stroke in strokes:
        path = np.round(((stroke - low) * scale + (margin, top)) * 16).astype(np.int32)
        cv2.polylines(canvas, [path.reshape(-1, 1, 2)], False, ink, pen, cv2.LINE_AA, shift=4)
    return canvas


def _read_ink(data: bytes) -> tuple[str | None, list[np.ndarray]]:
    """回傳（文字, 筆跡）；不是單行算式時文字是 None，筆跡也不用讀。"""
    root, name = ET.fromstring(data), "{http://www.w3.org/2003/InkML}"
    latex = next((a.text for a in root.iter(f"{name}annotation") if a.get("type") == "normalizedLabel"), None)
    text = linear_math(latex or "")
    if text is None:
        return None, []
    return text, [np.array([p.split()[:2] for p in t.text.split(",")], np.float64)
                  for t in root.iter(f"{name}trace") if t.text and t.text.strip()]


def import_mathwriting(archive: Path, out: Path, limit: int | None = None) -> None:
    """直接從 .tgz 逐筆讀，不解壓成 65 萬個小檔。沿用官方分法，同一條算式不會同時在訓練與測試。"""
    records, total = {split: [] for split in MATH_SPLITS.values()}, Counter()
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            split = MATH_SPLITS.get(Path(item.name).parent.name)
            if split is None or not item.name.endswith(".inkml") or (limit and len(records[split]) >= limit):
                continue
            total[split] += 1
            text, strokes = _read_ink(tar.extractfile(item).read())
            if not text or len(text) < 2 or not strokes:
                continue
            image = render_ink(strokes, random.Random(Path(item.name).stem))
            if image is None:
                continue
            name = f"{split}/{len(records[split]):06d}.png"
            (out / split).mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(out / name, compress_level=1)
            records[split].append({"image": name, "text": text, "source": "math"})
    held = {r["text"] for split in ("val", "test") for r in records[split]}
    # 官方是用 LaTeX 分的，轉成一般文字後可能變成同一條，再比一次
    kept = [r for r in records["train"] if r["text"] not in held]
    print(f"移除 {len(records['train']) - len(kept)} 條跟驗證／測試相同的訓練算式")
    records["train"] = kept
    for split, rows in records.items():
        if not rows:
            raise ValueError(f"{archive} 的 {split} 沒有任何單行算式，檔案可能不完整")
        print(f"{split}：{total[split]} 條算式裡，{len(rows)} 條是單行")
        write_manifest(out / f"{split}.json", rows)


def download_mathwriting(out: Path, limit: int | None = None) -> None:
    print("下載 MathWriting（約 3.1GB）", flush=True)
    import_mathwriting(_fetch(MATH_URL, out / "mathwriting" / "raw" / "mathwriting-2024.tgz"), out / "mathwriting", limit)


# ---------------------------------------------------------------- 單字圖來源

def _gnt_records(path: Path):
    """逐一讀出 (字, 點陣位置, 寬, 高)。每筆：uint32 長度、2 bytes GBK、uint16 寬、uint16 高、點陣。"""
    path = Path(path)
    end = path.stat().st_size
    with path.open("rb") as f:
        while header := f.read(10):
            if len(header) < 10:
                raise ValueError(f"{path} 檔案不完整")
            size, tag, w, h = struct.unpack("<I2sHH", header)
            offset = f.tell()
            if size != 10 + w * h or not w * h or offset + w * h > end:
                raise ValueError(f"{path} 不是有效的 .gnt 檔")
            f.seek(w * h, 1)
            char = tag.rstrip(b"\0").decode("gbk", errors="ignore")
            if len(char) == 1:
                yield char, offset, w, h


def _gnt_pixels(path: Path, offset: int, w: int, h: int) -> np.ndarray:
    return np.fromfile(path, np.uint8, w * h, offset=offset).reshape(h, w)


def read_gnt(path: Path):
    """逐一讀出 CASIA HWDB1.x 的 (字, 灰階圖)。"""
    for char, *place in _gnt_records(path):
        yield char, _gnt_pixels(path, *place)


def _char_of(path: Path) -> str | None:
    """支援 `字_編號.png` 與 `字/任意檔名.png` 兩種放法。"""
    for candidate in (path.stem.split("_")[0], path.parent.name):
        candidate = unicodedata.normalize("NFC", candidate)
        if len(candidate) == 1 and not candidate.isascii():
            return candidate
    return None


def _zip_name(info: zipfile.ZipInfo) -> str:
    """沒標 UTF-8 的檔名，zipfile 會當成 cp437，這裡改回 Big5。

    要用 orig_filename：Windows 上 filename 的反斜線會被換掉，而「許、功、蓋」的 Big5 第二個位元組就是反斜線。
    """
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.orig_filename.encode("cp437", errors="replace")
    for encoding in ("utf-8", "cp950", "big5hkscs"):     # macOS 壓的 zip 是 UTF-8 但沒有標示
        try:
            name = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        # 「羅、議、蘇」的 Big5 碰巧也是合法的 UTF-8，會變成 ù 這類歐洲字母，要排除
        if encoding != "utf-8" or not any("\x7f" < c < "\u2e80" for c in name):
            return name
    return ""


def _char_images(folder: Path):
    """資料夾裡的單字圖，zip 不必先解壓。逐一給出 (字, 檔名, 內容的雜湊, 開檔用的參數)。"""
    folder = Path(folder)
    for path in [folder] if folder.is_file() else sorted(folder.rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            if char := _char_of(path):
                data = path.read_bytes()
                yield char, path.name, (zlib.crc32(data), len(data)), (path,)
        elif path.suffix.lower() == ".zip":
            if not zipfile.is_zipfile(path):
                raise ValueError(f"{path} 不是完整的 zip，可能沒下載完，請刪除後重新下載")
            archive = zipfile.ZipFile(path)
            for info in archive.infolist():
                member = Path(_zip_name(info))
                if member.suffix.lower() in IMAGE_SUFFIXES and (char := _char_of(member)):
                    yield char, member.name, (info.CRC, info.file_size), (archive, info)


def _held_out(items: list) -> dict[str, list]:
    """最後 10% 給測試、再前 10% 給驗證，各至少一個。"""
    held = max(1, len(items) // 10)
    if len(items) < 3:
        return {"train": items[:1], "val": items[1:], "test": []}
    return {"train": items[:-2 * held], "val": items[-2 * held:-held], "test": items[-held:]}


def _is_han(char: str) -> bool:
    return "\u3400" <= char <= "\u9fff"


def _bracket(char: str, size: int, rng: random.Random) -> Image.Image:
    """「」在公開的手寫資料裡沒有，畫兩筆代替。"""
    w, h = max(4, round(size * rng.uniform(0.25, 0.4))), max(6, round(size * rng.uniform(0.4, 0.6)))
    image = Image.new("L", (w, size), 255)

    def near(x, y):
        return (min(w - 1, max(0, x + rng.randint(-2, 2))), min(size - 1, max(0, y + rng.randint(-2, 2))))

    points = [(w - 2, 2), (2, 2), (2, h)] if char == "「" else [(w - 2, size - h), (w - 2, size - 3), (2, size - 3)]
    ImageDraw.Draw(image).line([near(*p) for p in points], fill=rng.randint(0, 60), width=rng.randint(2, 4))
    return image


class CharBank:
    """每個字有多張手寫樣本，train／val／test 用不同的樣本。

    .gnt 一個檔案是一個人寫的，所以按人分。圖片資料夾不知道是誰寫的，只能按樣本分，
    而且先去掉完全相同的圖：繁體資料集有約 9% 的圖是另一張的複本，不去掉就會兩邊都出現。
    """

    TOP, BOTTOM = set("“”‘’\"'^`"), set(",.、。_abcdefhiklmnorstuvwxz")

    def __init__(self, chars_dir: Path | None = None, gnt_dir: Path | None = None):
        self.samples = {split: defaultdict(list) for split in ("train", "val", "test")}
        self.typical = {}       # 每個人平常寫多大，標點才能維持比漢字小
        if chars_dir:
            self._add_images(Path(chars_dir))
        if gnt_dir:
            self._add_writers(sorted(Path(gnt_dir).rglob("*.gnt")))
        if not self.samples["train"]:
            raise ValueError("找不到任何單字圖，檔名應為「字_編號.png」或放在以該字命名的資料夾")

    def _add_images(self, folder: Path) -> None:
        images, copies = defaultdict(dict), 0
        for char, name, key, place in _char_images(folder):
            copies += key in images[char]
            images[char].setdefault(key, (name, place))
        if copies:
            print(f"單字圖有 {copies} 張是重複的，已略過")
        for char, unique in images.items():
            # 編號相近的可能是同一個人，照編號排好再整段切開
            ordered = sorted(unique.values(), key=lambda item: [int(n) for n in re.findall(r"\d+", item[0])])
            for split, items in _held_out([place for _, place in ordered]).items():
                self.samples[split][char] += items

    def _add_writers(self, files: list[Path]) -> None:
        if len(files) < 3:
            raise ValueError("--gnt-dir 至少要有 3 個 .gnt 檔（一個檔案是一個人），才能依寫字的人分開訓練與測試")
        official = [path for path in files if path.parent.name == "test"]
        if len(official) >= 2 and len(official) < len(files):
            groups = {"train": [path for path in files if path not in set(official)],
                      "val": official[::2], "test": official[1::2]}
        else:
            groups = _held_out(files)
        for split, writers in groups.items():
            for path in writers:
                records = list(_gnt_records(path))
                self.typical[path] = float(np.median([max(w, h) for c, _, w, h in records if _is_han(c)] or [80]))
                for char, *place in records:
                    self.samples[split][char].append((path, *place))

    def __call__(self, char: str, size: int, split: str, rng: random.Random) -> Image.Image | None:
        if char in "「」":
            return _bracket(char, size, rng)
        items = self.samples[split].get(char)
        if not items:
            return None
        item = rng.choice(items)
        if len(item) < 4:
            image = open_image(io.BytesIO(item[0].read(item[1])) if len(item) == 2 else item[0]).convert("L")
            ink = image.point(lambda v: 255 * (v < 128))
            if not (box := ink.getbbox()):      # 空白圖：丟掉，換同一個字的另一張
                items.remove(item)
                return self(char, size, split, rng)
            image = image.crop(box)     # 有人寫很小，四周大片留白
            dark = ImageStat.Stat(ink.crop(box)).mean[0] / 255
            if max(image.size) > size * 1.5 and dark < 0.25:
                # 細線直接縮小會淡到看不見，先隨機加粗，順便模擬不同粗細的筆
                width = rng.choice((3, 5, 7) if dark < 0.11 else (3, 5) if dark < 0.15 else (3,))   # 筆畫多就別糊掉
                image = Image.fromarray(cv2.erode(np.asarray(ImageOps.expand(image, 3, 255)),
                                                  np.ones((width, width), np.uint8)))
            scale = size / max(image.size)
        else:
            image = Image.fromarray(_gnt_pixels(*item))
            scale = min(size / self.typical[item[0]], size * 1.1 / max(image.size))
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.BILINEAR)
        if image.height < size and char in self.TOP | self.BOTTOM:
            cell = Image.new("L", (image.width, size), 255)
            cell.paste(image, (0, 0 if char in self.TOP else size - image.height))
            return cell
        return image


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
    try:
        raw = Path(corpus).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{corpus} 不是 UTF-8 編碼，請用記事本「另存新檔」，編碼選 UTF-8") from None
    # 也可以直接給訓練用的 manifest，拿裡面的句子來合成
    paragraphs = [row["text"] for row in json.loads(raw)] if Path(corpus).suffix == ".json" else raw.splitlines()
    lines = []
    for paragraph in paragraphs:
        text = clean_text(paragraph).translate(HALF_WIDTH)
        if re.search(r"[\\{}|]|==", text):       # 維基的公式與標題語法，不是會手寫的句子
            continue
        start = 0
        while len(text) - start >= min_len:
            size = min_len + (start * 7 + len(text)) % (max_len - min_len + 1)
            if piece := text[start:start + size].strip():
                lines.append(piece)
            start += size
    if len(lines) < 10:
        raise ValueError(f"{corpus} 的內容太少，至少要能切出 10 行")
    return lines


def _rare_lines(records: list[dict], bank, wanted: set[str], min_count: int, rng: random.Random) -> list[str]:
    """語料有用到、但在訓練集出現不到 min_count 次的漢字，隨機湊成短行補足，否則少見字幾乎學不到。"""
    counts = Counter(c for r in records for c in r["text"])
    banks = bank.banks if isinstance(bank, MixedBank) else [bank]
    chars = sorted({c for b in banks if isinstance(b, CharBank) for c in b.samples["train"]
                    if c in wanted and _is_han(c)})
    short = [c for c in chars for _ in range(min_count - counts[c])]
    rng.shuffle(short)
    return ["".join(short[i:i + 10]) for i in range(0, len(short), 10)]


def synthesize(bank, corpora: list[Path], out: Path, count: int, source: str, seed: int = 0,
               min_len: int = 6, max_len: int = 26, min_count: int = 0) -> None:
    lines = [line for corpus in corpora for line in corpus_lines(corpus, min_len, max_len)]
    random.Random(seed).shuffle(lines)
    lines = list(dict.fromkeys(lines))      # 重複的句子只留一次，驗證集才不會跟訓練集相同
    if len(lines) < 10:
        raise ValueError(f"語料去掉重複後只剩 {len(lines)} 種句子，內容太少，至少要 10 種")
    used, dropped = set(), Counter()
    held = len(lines) // 10        # 驗證與測試的句子各取語料的 10%，不跟訓練集重複
    small = max(1, count // 10)
    for split, pool, n in (("train", lines[:-2 * held], count), ("val", lines[-2 * held:-held], small),
                           ("test", lines[-held:], small)):
        rng = random.Random(f"{seed}-{split}")
        (out / split).mkdir(parents=True, exist_ok=True)
        records, tries = [], 0

        def add(text):
            result = render_line(text, bank, split, rng)
            # 缺字會被拿掉，不同句子可能因此變成一樣，所以要用最後的文字再比一次
            if result is None or (split != "train" and result[1] in used):
                return
            dropped.update(Counter(text.replace(" ", "")) - Counter(result[1]))
            name = f"{split}/{len(records):06d}.png"
            result[0].save(out / name)
            records.append({"image": name, "text": result[1], "source": source})

        while len(records) < n and tries < n * 20:
            tries += 1
            add(rng.choice(pool))
        if not records and split != "test":
            raise ValueError(f"{split} 一行都沒有產生：語料裡的字，單字圖或字型幾乎都沒有")
        if len(records) < n:
            print(f"警告：{split} 只產生 {len(records)}/{n} 行，單字圖涵蓋的字太少")
        if split == "train" and min_count:
            for text in _rare_lines(records, bank, set("".join(lines)), min_count, rng):
                add(text)
        used |= {r["text"] for r in records}
        write_manifest(out / f"{split}.json", records)
    if dropped:
        print(f"有 {sum(dropped.values())} 個字沒有單字圖，已從圖和標註一起拿掉，最多的是："
              + " ".join(c for c, _ in dropped.most_common(15)))


def main():
    parser = argparse.ArgumentParser(description="下載／合成手寫辨識訓練資料")
    parser.add_argument("--download", nargs="+", choices=[*HF_DATASETS, "tc", "hwdb1", "mathwriting"])
    parser.add_argument("--limit", type=positive_int, help="每個 split 最多匯入幾行（先小量試跑用）")
    parser.add_argument("--synth", type=positive_int, metavar="N", help="合成 N 行訓練資料（另加 10%% 驗證、10%% 測試）")
    parser.add_argument("--chars-dir", type=Path, help="單字圖資料夾，裡面可以是圖檔或 zip")
    parser.add_argument("--gnt-dir", type=Path, help="CASIA HWDB1 的 .gnt 資料夾，可以跟 --chars-dir 一起給")
    parser.add_argument("--font", type=Path, nargs="+", help="可以給多個字型檔，隨機混用")
    parser.add_argument("--corpus", type=Path, nargs="+", help="文字檔，或訓練用的 manifest（.json）")
    parser.add_argument("--min-len", type=positive_int, default=6, help="合成的每行最少幾個字")
    parser.add_argument("--max-len", type=positive_int, default=26, help="合成的每行最多幾個字")
    parser.add_argument("--min-count", type=positive_int, default=0,
                        help="語料用到的每個漢字，在訓練集至少出現幾次（少見字會另外湊成短行）")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.download and not args.synth:
        parser.error("請指定 --download 或 --synth")
    for name in args.download or []:
        if name in HF_DATASETS:
            download(name, args.out, args.limit)
        elif name == "mathwriting":
            download_mathwriting(args.out, args.limit)
        else:
            {"tc": download_tc, "hwdb1": download_hwdb1}[name](args.out)
    if args.synth:
        if not args.corpus or not (args.font or args.chars_dir or args.gnt_dir):
            parser.error("--synth 需要 --corpus，以及 --chars-dir、--gnt-dir 或 --font 其中之一")
        if args.font and (args.chars_dir or args.gnt_dir):
            parser.error("--font 不能跟 --chars-dir／--gnt-dir 一起用，請分成兩次，輸出到不同資料夾")
        if args.font:
            bank, source = MixedBank([FontBank(f) for f in args.font]), "font"
        else:
            # 兩種來源分開放，同一個字各有一半機會；否則張數多的來源會蓋過另一個
            bank, source = MixedBank([CharBank(**{name: folder}) for name, folder in
                                      (("chars_dir", args.chars_dir), ("gnt_dir", args.gnt_dir)) if folder]), "chars"
        if args.min_len > args.max_len:
            parser.error("--min-len 不能大於 --max-len")
        synthesize(bank, args.corpus, args.out, args.synth, source, min_len=args.min_len, max_len=args.max_len,
                   min_count=args.min_count)


if __name__ == "__main__":
    run_cli(main)
