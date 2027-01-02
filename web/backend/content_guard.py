"""管理員帳號的影像內容規則：女性成人內容一律阻擋（使用者 2026-12-25 決定）。

用現成的 NudeNet（套件內附 320n 模型，本機 CPU 執行，不連雲端），是 Rule 06 的
顯式例外。只有管理員登入時才會檢查，沒登入的人行為不變。

- 女性胸部、下體裸露：阻擋。
- 臀部、肛門裸露：模型不分男女，畫面中同時有女性特徵才阻擋。
- 男性腹肌、赤膊：一般身材展示，不算成人內容。

模型會漏判也會誤判，而且無法判斷年齡。
"""

from functools import lru_cache

import numpy as np

BLOCKED_MESSAGE = "已阻擋：偵測到女性成人內容"
UNAVAILABLE_MESSAGE = "內容檢查無法執行，影像未處理（請先執行 pip install onnxruntime，再執行 pip install --no-deps nudenet；不加 --no-deps 會蓋掉 OpenCV）"

_ALWAYS = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED"}
_IF_FEMALE = {"BUTTOCKS_EXPOSED", "ANUS_EXPOSED"}


@lru_cache(maxsize=1)
def _detector():
    from nudenet import NudeDetector
    return NudeDetector()


def is_blocked(labels: set[str]) -> bool:
    if labels & _ALWAYS:
        return True
    return bool(labels & _IF_FEMALE) and any("FEMALE" in label for label in labels)


def block_reason(image: np.ndarray) -> str | None:
    """image 是 cv2 讀出來的 BGR 影像；可以處理時回傳 None，否則回傳要顯示的原因。

    檢查本身失敗時也不放行，否則缺套件就等於規則失效。
    """
    try:
        # nudenet 3.4.2 對三通道影像多交換了一次紅藍，直接給 BGR 會讓模型看到
        # 顏色相反的畫面（實測把穿西裝的男性誤判成女性裸露），所以先轉成 RGB。
        # 門檻沿用 NudeNet 自己的（約 0.25），寧可多擋。
        labels = {item["class"] for item in _detector().detect(image[..., ::-1].copy())}
    except Exception:
        return UNAVAILABLE_MESSAGE
    return BLOCKED_MESSAGE if is_blocked(labels) else None
