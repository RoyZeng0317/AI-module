"""找文字：用真的瀏覽器截圖（testdata/browser.png，WenQuanYi／DejaVu 字型）與現畫的圖測。"""
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from lib.screen_control.vision import TextFinder, _fonts, find_input_box  # noqa: E402

FINDER = TextFinder()
SHOT = Path(__file__).with_name("testdata") / "browser.png"
needs_wqy = pytest.mark.skipif(not any("wqy" in f for f in _fonts(True)), reason="截圖用的字型沒安裝")


@pytest.fixture(scope="module")
def shot():
    return cv2.imread(str(SHOT), cv2.IMREAD_GRAYSCALE)


@needs_wqy
@pytest.mark.parametrize("text,center,partial", [
    ("登入", (24, 50), False), ("登出", (76, 50), False), ("刪除檔案", (226, 51), False), ("搜尋", (98, 168), False),
    ("使用者名稱", (37, 168), False), ("cancel", (143, 127), False), ("Settings", (317, 128), False), ("除檔", (226, 51), True),
])
def test_finds_real_browser_text(shot, text, center, partial):
    found = FINDER.find(shot, text)
    assert len(found) == 1 and found[0].partial is partial
    assert np.hypot(found[0].center[0] - center[0], found[0].center[1] - center[1]) < 5


@needs_wqy
@pytest.mark.parametrize("text", ["付款", "送出", "登錄", "設定", "OK", "ok", "Set", "Delete", "是", "否"])
def test_absent_text_is_not_invented(shot, text):
    assert FINDER.find(shot, text) == []


@needs_wqy
def test_placeholder_and_label_lead_to_the_input(shot):
    for text in ("搜尋", "使用者名稱"):
        x, y, w, h = find_input_box(shot, FINDER.find(shot, text)[0])
        assert abs(x - 80) < 5 and abs(y - 156) < 5 and w > 190
    assert find_input_box(shot, FINDER.find(shot, "登入")[0]) is None  # 旁邊的按鈕不是輸入框


def test_blank_and_tiny_images():
    assert FINDER.find(np.full((300, 300), 255, np.uint8), "登入") == []
    assert FINDER.find(np.zeros((8, 8), np.uint8), "登入") == []
