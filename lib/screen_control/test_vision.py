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
    assert len(found) == 1 and not found[0].doubtful and found[0].partial is partial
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


@pytest.mark.parametrize("shown,wanted", [
    ("方案8", "方案3"), ("NT$500", "NT$600"), ("刪除 3 個", "刪除 8 個"), ("report_v5", "report_v6"), ("未讀", "末讀"), ("太陽", "大陽"),
    ("登入", "登人"), ("退貨", "退貸"), ("啟用", "啟甩"), ("開啟", "關啟"), ("下載", "下戴"), ("己讀", "已讀"), ("土地", "士地"), ("arn", "am"), ("排字", "排序"), ("订车", "订单"), ("modem", "modern"), ("下一頁", "上一頁"), ("關閉", "開閉"),
])
def test_one_different_character_is_a_different_label(shown, wanted):
    from PIL import Image, ImageDraw, ImageFont
    if not _fonts(True):
        pytest.skip("沒有中文字型")
    for font in _fonts(True)[:2]:
        for size in (13, 16, 20):
            image = Image.new("L", (300, 90), 240)
            ImageDraw.Draw(image).text((60.4, 30), shown, font=ImageFont.truetype(font, size), fill=20)
            gray = np.asarray(image)
            assert all(m.doubtful for m in FINDER.find(gray, wanted)), (font, size)  # 找不到，或承認不確定
            assert len(FINDER.find(gray, shown)) == 1, (font, size)


def test_underlined_link_is_a_complete_label():
    from PIL import Image, ImageDraw, ImageFont
    if not _fonts(True):
        pytest.skip("沒有中文字型")
    image = Image.new("L", (300, 90), 255)
    draw, font = ImageDraw.Draw(image), ImageFont.truetype(_fonts(True)[0], 16)
    draw.text((60, 30), "另開分頁", font=font, fill=60)
    bottom = 30 + font.getmetrics()[0] + 1
    draw.line((60, bottom, 60 + font.getlength("另開分頁"), bottom), fill=60)
    gray = np.asarray(image)
    found = FINDER.find(gray, "另開分頁")
    assert len(found) == 1 and not found[0].partial
    assert FINDER.find(gray, "另閉分頁") == []


def test_blank_and_tiny_images():
    assert FINDER.find(np.full((300, 300), 255, np.uint8), "登入") == []
    assert FINDER.find(np.zeros((8, 8), np.uint8), "登入") == []
