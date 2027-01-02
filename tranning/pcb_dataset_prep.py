r"""公開 PCB 缺陷資料集（Pascal VOC XML 標註，如 PKU-Market-PCB：missing_hole/mouse_bite/open_circuit/
short/spur/spurious_copper）→ 兩種輸出格式都支援，資料集由使用者自行下載（不替你連外抓）：

  1. 分類（原有）：把每個標註框裁成一張小圖，存到 <out>/<類別>/，接 data_split.py → image_classifier_bnn.py。
         python pcb_dataset_prep.py --images <圖片資料夾> --annotations <XML資料夾> --out data/pcb_crops
         python data_split.py --source data/pcb_crops --output data/pcb_split --group-regex "^(.+?)__"
         python image_classifier_bnn.py --data-dir data/pcb_split --out-dir tranning/pcb_classifier_runs

  2. YOLO 偵測（新增）：VOC 框直接轉成 YOLO 格式（不裁圖，保留完整畫面＋座標），接 pcb_defect_train.py。
         python pcb_dataset_prep.py --images <圖片資料夾> --annotations <XML資料夾> --yolo-out data/pcb_yolo
         python pcb_defect_train.py --data data/pcb_yolo/data.yaml

  3. PKU 擴增版（{train,valid,test}/{images,labels}，txt 標註）：原本的切分會洩漏，合併後以板子為單位重切。
         python pcb_dataset_prep.py --pku-dir "data/pcb/archive/PKU-Market-PCB(Data enhanced version)" --yolo-out data/pcb_yolo --val-ratio 0.15 --test-ratio 0.15

同一塊板子的照片只會出現在 train、val、test 其中一份（板號由檔名判斷，其他命名用 --group-regex）。
兩種模式互不影響，也不動舊的合成色塊資料（data/dataset/、image_classifier_runs/）。
"""
import argparse, re, shutil, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from data_split import assign_groups
from image_io import imread, imwrite
from leakage_check import regex_group_key

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
PCB_CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
# PKU 檔名：板號_瑕疵_編號（擴增版後面再加 _N），例如 01_missing_hole_01_3
BOARD_REGEX = rf"(?i)(?:^|_)(\d{{2}})_(?:{'|'.join(PCB_CLASSES)})(?:_|$)"


def _groups(stems: list, group_regex: str | None) -> list:
    """同一塊板子的所有照片、擴增版算同一組；切分時不能拆開，否則驗證分數會虛高。"""
    keys = [regex_group_key(Path(f"{stem}.jpg"), group_regex or BOARD_REGEX) for stem in stems]
    missing = [stem for stem, key in zip(stems, keys) if key is None]
    if missing and group_regex:
        raise ValueError(f"有 {len(missing)} 個檔名不符合 --group-regex，例如 {missing[0]}")
    if missing:
        print(f"注意：{len(missing)} 個檔名看不出板號（例如 {missing[0]}），只能各自當成一組。"
              "同一塊板子若有多張照片，請用 --group-regex 指定，否則驗證分數可能偏高")
    return [key or stem for stem, key in zip(stems, keys)]


def _size(path: Path) -> tuple:
    """看圖時的寬高：手機直拍的照片會用 EXIF 標記轉向，標註工具、cv2 與 YOLO 都是看轉正後的圖。"""
    with Image.open(path) as img:
        w, h = img.size
        return (h, w) if img.getexif().get(274, 1) >= 5 else (w, h)


def _parse_annotations(images: Path, annotations: Path):
    """讀所有找得到對應圖片的 VOC XML，回傳 [(stem, 圖片路徑, w, h, [(name, x1, y1, x2, y2), ...]), ...]。"""
    files = {p.stem: p for p in images.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    parsed = []
    for xml in sorted(annotations.rglob("*.xml")):
        img_path = files.get(xml.stem)
        if img_path is None:
            continue
        try:
            w, h = _size(img_path)
        except OSError:
            continue
        objs = []
        for obj in ET.parse(xml).getroot().iter("object"):
            name, box = obj.findtext("name", "").strip(), obj.find("bndbox")
            if not name or box is None:
                continue
            x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            objs.append((name, x1, y1, x2, y2))
        parsed.append((xml.stem, img_path, w, h, objs))
    return parsed


def _parse_pku(root: Path):
    """讀 PKU 擴增版（{train,valid,test}/{images,labels}，標註為 txt），格式同 _parse_annotations()。

    原本的切分不能用：valid、test 的每張圖都是 train 裡某張原圖的擴增版。這裡把三份合在一起重切。
    三份有同名但內容不同的檔案，所以輸出檔名前面加上原本的資料夾名。
    瑕疵種類以檔名為準（每張圖只有一種瑕疵），並確認它與標註編號一一對應。
    """
    parsed, ids, rows = [], defaultdict(set), []
    for split in ("train", "valid", "val", "test"):
        # 只看 images 這一層：train/images/train1 是整批重複的圖
        for path in sorted((root / split / "images").glob("*")):
            label = root / split / "labels" / f"{path.stem}.txt"
            if path.suffix.lower() not in IMAGE_EXTS or not label.exists():
                continue
            name = re.search(rf"(?i)({'|'.join(sorted(PCB_CLASSES, key=len, reverse=True))})", path.stem)
            if name is None:
                raise ValueError(f"{path} 的檔名看不出瑕疵種類")
            values = [[float(v) for v in line.split()] for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            if any(len(v) != 5 for v in values):
                raise ValueError(f"{label} 每行應該有 5 個數字")
            rows.append((f"{split}_{path.stem}", path, name[1].lower(), values))
    if not rows:
        raise ValueError(f"{root} 底下找不到 train/valid/test 的 images 與 labels")
    boxes = [v for *_, values in rows for v in values]
    normalized = all(0 <= x <= 1 for v in boxes for x in v[1:])      # 編號 cx cy w h；否則是 x1 y1 x2 y2 編號
    for stem, path, name, values in rows:
        w, h = _size(path)
        objs = []
        for v in values:
            ids[name].add(int(v[0] if normalized else v[4]))
            if normalized:
                _, cx, cy, bw, bh = v
                objs.append((name, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            else:
                x1, y1, x2, y2 = v[:4]
                if not (0 <= x1 < x2 <= w + 1 and 0 <= y1 < y2 <= h + 1):
                    raise ValueError(f"{path} 的標註框 {v[:4]} 超出圖片 {w}x{h}，標註格式可能不同")
                objs.append((name, x1, y1, min(x2, w), min(y2, h)))
        parsed.append((stem, path, w, h, objs))
    if any(len(i) != 1 for i in ids.values()) or len(set.union(*ids.values())) != len(ids):
        raise ValueError(f"檔名的瑕疵種類與標註編號對不起來：{dict(ids)}")
    return parsed


def prep(images: Path, annotations: Path, out: Path, pad: int = 8, min_size: int = 8,
         group_regex: str | None = None) -> dict:
    """回傳 {類別: 裁出張數}。找不到對應圖片／框太小的標註直接略過。
    檔名為 <板號>__<原檔名>_<第幾個框>.jpg，讓 data_split.py 用 --group-regex "^(.+?)__" 分組。"""
    counts = {}
    parsed = _parse_annotations(images, annotations)
    for group, (stem, path, w, h, objs) in zip(_groups([p[0] for p in parsed], group_regex), parsed):
        img = imread(path)
        if img is None:
            continue
        for i, (name, x1f, y1f, x2f, y2f) in enumerate(objs):
            x1, y1, x2, y2 = (max(int(x1f) - pad, 0), max(int(y1f) - pad, 0),
                               min(int(x2f) + pad, w), min(int(y2f) + pad, h))
            if x2 - x1 < min_size or y2 - y1 < min_size:
                continue
            (out / name).mkdir(parents=True, exist_ok=True)
            imwrite(out / name / f"{group}__{stem}_{i}.jpg", img[y1:y2, x1:x2])
            counts[name] = counts.get(name, 0) + 1
    return counts


def prep_yolo(images: Path, annotations: Path, out: Path, classes: list = None,
              val_ratio: float = 0.2, seed: int = 0, test_ratio: float = 0.0,
              group_regex: str | None = None) -> dict:
    """VOC XML 標註 → YOLO 格式。說明見 write_yolo()。"""
    parsed = [p for p in _parse_annotations(images, annotations) if p[4]]
    return write_yolo(parsed, out, classes, val_ratio, seed, test_ratio, group_regex)


def write_yolo(parsed: list, out: Path, classes: list = None, val_ratio: float = 0.2, seed: int = 0,
               test_ratio: float = 0.0, group_regex: str | None = None) -> dict:
    """輸出 <out>/images,labels/{train,val,test} + data.yaml，不裁圖、保留完整畫面，以板子為單位切分。
    classes 未指定時，用實際出現過的類別名稱排序當 label id；回傳 {類別: 標註框數}。"""
    if not parsed:
        return {}
    if any((out / kind).exists() for kind in ("images", "labels")):
        raise FileExistsError(f"{out} 已經有轉好的資料。舊的切分混進來會再次洩漏，請換一個輸出資料夾")
    names = classes or sorted({name for *_, objs in parsed for name, *_ in objs})
    index = {n: i for i, n in enumerate(names)}
    groups = _groups([p[0] for p in parsed], group_regex)
    ratios = {"train": 1 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    parts = assign_groups(groups, ratios, seed)

    counts = {}
    for split, (stem, path, w, h, objs) in zip(parts, parsed):
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, img_dir / f"{stem}{path.suffix.lower()}")
        lines = []
        for name, x1, y1, x2, y2 in objs:
            if name not in index:
                continue
            cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{index[name]} {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f}")
            counts[name] = counts.get(name, 0) + 1
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    used = Counter(parts)
    for split in used:
        boards = sorted({g for g, part in zip(groups, parts) if part == split})
        print(f"{split}: {used[split]} 張，{len(boards)} 組" + (f"（{'、'.join(boards)}）" if len(boards) <= 12 else ""))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n" +
        "".join(f"{split}: images/{split}\n" for split in ("train", "val", "test") if split in used) + "names:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8"
    )
    return counts


def main():
    ap = argparse.ArgumentParser(description="PCB VOC 標註 → 分類資料夾 / YOLO 偵測資料集")
    ap.add_argument("--images", type=Path)
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--pku-dir", type=Path, help="PKU 擴增版資料夾，合併後重新切分（搭配 --yolo-out）")
    ap.add_argument("--out", type=Path, default=Path("data/pcb_crops"), help="分類模式輸出資料夾")
    ap.add_argument("--pad", type=int, default=8, help="分類模式：框外多留的像素")
    ap.add_argument("--yolo-out", type=Path, help="改成 YOLO 偵測格式輸出，給了這個就不跑分類模式")
    ap.add_argument("--classes", nargs="+", help="YOLO 模式的類別順序（未指定 = 自動偵測並排序）")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="YOLO 模式的驗證集比例")
    ap.add_argument("--test-ratio", type=float, default=0.0, help="YOLO 模式的測試集比例")
    ap.add_argument("--group-regex", help="檔名中第 1 個括號相同的圖片算同一塊板子（預設認 PKU 的板號）")
    ap.add_argument("--seed", type=int, default=0, help="YOLO 模式切 train/val 的隨機種子")
    a = ap.parse_args()
    if min(a.val_ratio, a.test_ratio) < 0 or a.val_ratio + a.test_ratio >= 1:
        ap.error("--val-ratio 與 --test-ratio 不能是負數，加起來要小於 1")
    if a.pku_dir:
        if not a.yolo_out:
            ap.error("--pku-dir 需要搭配 --yolo-out")
        counts = write_yolo(_parse_pku(a.pku_dir), a.yolo_out, [c.lower() for c in a.classes or PCB_CLASSES], a.val_ratio, a.seed,
                            a.test_ratio, a.group_regex)
    elif not (a.images and a.annotations):
        ap.error("請給 --images 與 --annotations，或 --pku-dir")
    elif a.yolo_out:
        counts = prep_yolo(a.images, a.annotations, a.yolo_out, a.classes, a.val_ratio, a.seed,
                           a.test_ratio, a.group_regex)
    else:
        counts = prep(a.images, a.annotations, a.out, a.pad, group_regex=a.group_regex)
    print("\n".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "沒有轉出任何標註，請檢查資料夾與檔名是否對應")


if __name__ == "__main__":
    from train_utils import run_cli
    run_cli(main)
