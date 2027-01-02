"""讀寫圖片。Windows 的 cv2.imread()／cv2.imwrite() 遇到中文路徑會失敗而且不報錯，所以改由 Python 讀寫檔案。"""
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """跟 cv2.imread() 一樣，讀不到或不是圖片時回傳 None。"""
    try:
        data = np.frombuffer(Path(path).read_bytes(), np.uint8)
        return cv2.imdecode(data, flags) if data.size else None
    except (OSError, cv2.error):
        return None


def imwrite(path, image) -> None:
    """存不成會直接報錯，不像 cv2.imwrite() 只回傳 False。"""
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise OSError(f"無法儲存圖片：{path}")
    Path(path).write_bytes(data.tobytes())
