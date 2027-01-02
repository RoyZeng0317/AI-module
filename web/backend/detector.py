"""YOLO object-detection wrapper. Loads the model once (lazily, on first
call) and exposes a single function so it can be exercised directly —
without FastAPI or a browser — in tests.
"""

import io
import logging
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))   # 單獨匯入 web.backend.detector 時也找得到同層模組
import logging_setup
from photo_labels import GENERIC, NAMES, PARTS, SAME_AS_COCO
from scene_labels import SCENES

# 2026-09-10: yolo11n.pt -> yolo26n.pt（Ultralytics 2026-01 發布，nano 版本
# 2.4M 參數/5.5MB，比 yolo11n 再快 43% CPU 推論，邊緣裝置導向，同一顆
# ultralytics 套件、同樣的 .predict()/results.boxes API，純換權重檔不用
# 改呼叫方式；已用已安裝的 ultralytics 8.4.90 實測 YOLO("yolo26n.pt") 能
# 正常下載、推論、回傳跟 yolo11n 一樣形狀的 Boxes）。
MODEL_NAME = "yolo26n.pt"  # nano: fastest CPU inference, downloaded on first use
# 單張照片沒有即時串流的速度壓力，用大一點的同系列模型換準確度。
# 2026-12-25 在 COCO val2017（訓練時沒看過的照片）實測的差距見 ErrorLog。
PHOTO_MODEL = "yolo26m.pt"
# 上面兩個只認得 COCO 的 80 種東西，照片再加一個認得約 600 種（Open Images V7）的，補上
# 青蛙、茶壺、鋼琴這類認不出來的東西。實測見 Agent/ErrorLog/2026-12-26-影像辨識沒有結果.md。
WIDE_MODEL = "yolov8m-oiv7.pt"
# 東西占滿整張照片時（洗衣機、口琴、蝸牛……）框選模型常認不出來，再問一次「整張照片像什麼」
# （ImageNet 1,000 種）。它一定會選一個答案，所以夠有把握才採用。
SCENE_MODEL = "yolo26m-cls.pt"
SCENE_CONF = 0.7
MAX_PIXELS = 50_000_000     # 展開後約 150 MB


def _device() -> str:
    # Ultralytics does NOT auto-move the model to the GPU just because CUDA
    # is available — .predict() stays on CPU unless told otherwise, which
    # left an RTX 4060 sitting idle while inference ran on CPU. Pick the GPU
    # when there is one; CPU-only deploy targets (e.g. Render.com) still get
    # a plain CPU run since torch.cuda.is_available() is False there.
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=4)
def _model(weights: str = MODEL_NAME):
    from ultralytics import YOLO
    logging_setup.adopt("ultralytics")
    return YOLO(weights)


def load_image(source: str | Path | bytes) -> np.ndarray | None:
    """讀圖檔（路徑或檔案內容）成 BGR，讀不出來回傳 None。cv2.imread() 在
    Windows 讀不到含中文的路徑，所以一律自己讀位元組再解碼；手機照片的
    EXIF 旋轉方向由 imdecode 處理。"""
    try:
        data = source if isinstance(source, bytes) else Path(source).read_bytes()
    except OSError:
        return None
    if not data:
        return None
    try:
        # 先只看檔頭的尺寸：幾十 KB 的檔案也可能展開成好幾 GB，會讓整個後端當掉
        with Image.open(io.BytesIO(data)) as header:
            pixels, is_jpeg = header.width * header.height, header.format in ("JPEG", "MPO")
    except Exception:                  # Pillow 不認得或直接拒絕的檔案
        return None
    flag = cv2.IMREAD_COLOR
    if pixels > MAX_PIXELS:
        # 手機兩億像素的照片是正常的；JPEG 解碼時可以直接縮小，偵測用不到那麼大。框的座標以縮小後的寬高為準
        if not is_jpeg or pixels > 64 * MAX_PIXELS:
            return None
        flag = next(f for shrink, f in ((4, cv2.IMREAD_REDUCED_COLOR_2), (16, cv2.IMREAD_REDUCED_COLOR_4),
                                        (64, cv2.IMREAD_REDUCED_COLOR_8)) if pixels <= shrink * MAX_PIXELS)
    try:
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    except cv2.error:                       # 例如宣稱尺寸大到離譜的壞檔
        return None


def detect_photo(image: np.ndarray, conf: float = 0.35) -> list[dict]:
    """單張照片用的 detect()：較準的 PHOTO_MODEL，加上認得更多東西的 WIDE_MODEL 與
    看整張照片的 SCENE_MODEL。第一次使用都要下載，沒網路或載入失敗時用剩下的，不讓辨識整個停擺。"""
    log = logging.getLogger(__name__)
    try:
        found = detect(image, conf=conf, weights=PHOTO_MODEL)
    except Exception as exc:                # ultralytics 的下載／載入錯誤沒有共同型別
        log.warning("%s 無法使用，改用 %s：%s", PHOTO_MODEL, MODEL_NAME, exc)
        found = detect(image, conf=conf)
    for weights, more in ((WIDE_MODEL, lambda: detect(image, conf=conf, weights=WIDE_MODEL)),
                          (SCENE_MODEL, lambda: whole_photo(image, max(conf, SCENE_CONF), {d["name"] for d in found}))):
        try:
            found = merge(found, more())
        except Exception as exc:
            log.warning("%s 無法使用，能認得的東西會變少：%s", weights, exc)
    return found


def whole_photo(image: np.ndarray, conf: float = SCENE_CONF, known: set[str] = frozenset()) -> list[dict]:
    """整張照片最像什麼；沒有把握或已經在 known（框選出來的名稱）裡時回傳空的。框就是整張照片，畫面不用另外處理。"""
    best = _model(SCENE_MODEL).predict(image, device=_device(), verbose=False)[0]
    name, confidence = SCENES[best.probs.top1], round(float(best.probs.top1conf), 4)
    if confidence < conf or name == "-" or name in known:
        return []
    height, width = image.shape[:2]
    return [{"label": best.names[best.probs.top1].replace("_", " "), "name": f"{name}（整張照片）", "confidence": confidence,
             "box": [0.0, 0.0, float(width), float(height)]}]


def _overlap(a: list[float], b: list[float]) -> tuple[float, float]:
    """兩個框的 (IoU, a 有多少比例在 b 裡面)。"""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0, 0.0
    both = width * height
    area_a, area_b = ((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return both / (area_a + area_b - both), both / area_a


def merge(found: list[dict], wide: list[dict]) -> list[dict]:
    """把其他模型的結果併進 PHOTO_MODEL 的結果。同一個位置只留一個答案：
    同一種東西不重複，不同答案留信心較高的（原本就很有把握的也留著）；籠統的說法與零件最後才補。"""
    kept, vague = list(found), {*PARTS, *GENERIC}
    wide = [{**d, "label": SAME_AS_COCO[d["label"]], "name": NAMES[SAME_AS_COCO[d["label"]]]}
            if d["label"] in SAME_AS_COCO else d for d in wide]
    for new in sorted(wide, key=lambda d: (d["label"] in vague, -d["confidence"])):
        same_place = []
        for old in kept:
            iou, inside = _overlap(new["box"], old["box"])
            if iou > 0.7 or (iou > 0.45 and new["label"] == old["label"]) or (new["label"] in PARTS and inside > 0.7):
                same_place.append(old)
        if any(old["label"] == new["label"] or new["label"] in vague or old["confidence"] >= new["confidence"]
               for old in same_place):
            continue
        # 人不被取代：穿球衣的人占滿照片時，「球衣」和「人」都對
        kept = [old for old in kept if old not in same_place or old["label"] == "person" or old["confidence"] >= SCENE_CONF]
        kept.append(new)
    return sorted(kept, key=lambda d: d["confidence"], reverse=True)


def detect(image: np.ndarray, conf: float = 0.35, weights: str = MODEL_NAME) -> list[dict]:
    """Run object detection on a BGR image (as read by cv2 / cv2.imdecode).

    `weights` defaults to the COCO-pretrained nano model but can point at a
    fine-tuned local checkpoint (e.g. a circuit-component detector) instead.

    Returns a list of {label, name (Chinese), confidence, box: [x1, y1, x2, y2]},
    sorted by confidence descending.
    """
    results = _model(weights).predict(image, conf=conf, device=_device(), verbose=False)[0]
    names = results.names

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "label": names[cls_id],
            "name": NAMES.get(names[cls_id], names[cls_id]),
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],
        })
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections
