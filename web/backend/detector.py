"""YOLO object-detection wrapper. Loads the model once (lazily, on first
call) and exposes a single function so it can be exercised directly —
without FastAPI or a browser — in tests.
"""

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# 2026-09-10: yolo11n.pt -> yolo26n.pt（Ultralytics 2026-01 發布，nano 版本
# 2.4M 參數/5.5MB，比 yolo11n 再快 43% CPU 推論，邊緣裝置導向，同一顆
# ultralytics 套件、同樣的 .predict()/results.boxes API，純換權重檔不用
# 改呼叫方式；已用已安裝的 ultralytics 8.4.90 實測 YOLO("yolo26n.pt") 能
# 正常下載、推論、回傳跟 yolo11n 一樣形狀的 Boxes）。
MODEL_NAME = "yolo26n.pt"  # nano: fastest CPU inference, downloaded on first use
# 單張照片沒有即時串流的速度壓力，用大一點的同系列模型換準確度。
# 2026-12-25 在 COCO val2017（訓練時沒看過的照片）實測的差距見 ErrorLog。
PHOTO_MODEL = "yolo26m.pt"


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
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:                       # 例如宣稱尺寸大到離譜的壞檔
        return None


def detect_photo(image: np.ndarray, conf: float = 0.35) -> list[dict]:
    """單張照片用的 detect()：較準的 PHOTO_MODEL；它第一次使用要下載，沒網路
    或載入失敗時退回 MODEL_NAME，不讓辨識整個停擺。"""
    try:
        return detect(image, conf=conf, weights=PHOTO_MODEL)
    except Exception as exc:                # ultralytics 的下載／載入錯誤沒有共同型別
        logging.getLogger(__name__).warning("%s 無法使用，改用 %s：%s", PHOTO_MODEL, MODEL_NAME, exc)
        return detect(image, conf=conf)


def detect(image: np.ndarray, conf: float = 0.35, weights: str = MODEL_NAME) -> list[dict]:
    """Run object detection on a BGR image (as read by cv2 / cv2.imdecode).

    `weights` defaults to the COCO-pretrained nano model but can point at a
    fine-tuned local checkpoint (e.g. a circuit-component detector) instead.

    Returns a list of {label, confidence, box: [x1, y1, x2, y2]}, sorted by
    confidence descending.
    """
    results = _model(weights).predict(image, conf=conf, device=_device(), verbose=False)[0]
    names = results.names

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "label": names[cls_id],
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],
        })
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections
