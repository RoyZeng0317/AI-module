"""寫程式生圖的測試：直接檢查畫出來的像素，並嘗試弄壞解析與執行檢查。"""
import pytest
from PIL import Image

from tranning.imagegen import code_draw as cd
from tranning.imagegen.shapes_score import infer

HEAD = "from PIL import Image, ImageDraw\nimage = Image.new('RGB', (8, 8), 'white')\n"
SAVE = "image.save('drawing.png')\n"


def _objects(prompt):
    return [(o["color"], o["shape"], o["count"]) for o in cd.parse(prompt)["objects"]]


@pytest.mark.parametrize("prompt,expected", [
    ("紅色圓形", [("紅", "圓形", 1)]),
    ("三個綠色三角形", [("綠", "三角形", 3)]),
    ("兩朵粉紅色的花和一隻貓", [("粉紅", "花", 2), ("橙", "貓", 1)]),
    ("three big red stars and a blue square", [("紅", "星星", 3), ("藍", "正方形", 1)]),
    ("橢圓形", [("藍", "橢圓形", 1)]),
    ("画三颗绿色的星星", [("綠", "星星", 3)]),
    ("紅色和藍色的圓形", [("紅", "圓形", 1), ("藍", "圓形", 1)]),
    ("一個紅色和兩個藍色的圓形", [("紅", "圓形", 1), ("藍", "圓形", 2)]),
    ("畫一個圓形，顏色是紅色", [("紅", "圓形", 1)]),
    ("左右各一棵樹", [("綠", "樹", 1)] * 2),
    ("四個角落各一顆星星", [("黃", "星星", 1)] * 4),
    ("星星和月亮各三個", [("黃", "星星", 3), ("黃", "月亮", 3)]),
    ("樹在房子的左邊，花在房子的右邊", [("紅", "房子", 1), ("綠", "樹", 1), ("粉紅", "花", 1)]),
    ("貓和愛心，愛心在右上角", [("橙", "貓", 1), ("紅", "愛心", 1)]),
    ("圓形和方形，方形是紅色的", [("藍", "圓形", 1), ("紅", "正方形", 1)]),
    ("a circle and a square, the square is red", [("藍", "圓形", 1), ("紅", "正方形", 1)]),
    ("一個圓形和一個方形，圓形在方形左邊", [("藍", "正方形", 1), ("藍", "圓形", 1)]),
    ("紅色圓形，藍色圓形", [("紅", "圓形", 1), ("藍", "圓形", 1)]),
    ("畫十二個圓", [("藍", "圓形", 12)]),
    ("twelve stars", [("黃", "星星", 12)]),
    ("a couple of hearts", [("紅", "愛心", 2)]),
    ("一個金黃色的星星", [("金", "星星", 1)]),
    ("圓圓的月亮", [("黃", "月亮", 1)]),
])
def test_parse(prompt, expected):
    assert _objects(prompt) == expected


@pytest.mark.parametrize("prompt", [
    "", "   ", "不要紅色圓形", "a circle without color", "藍色背景", "一台車", "13個圓形", "0個圓形", "十五個圓形",
    "紅色藍色圓形", "圓形正方形", "紅" * 501, "7個圓形，7個正方形", "白色背景，白色圓形", "左邊圓形，左邊星星", "畫一百顆星星", "many hearts",
    "畫-3個圓", "畫2.5個圓", "畫第2個圓", "100x100 的正方形", "三圓形", "一朵紫色的花，花蕊是黃色的",
    "紅色和藍色的三個圓形", "彩色背景，圓形", "紅色圓形在紅色正方形裡面",
    "圓形在兩個正方形上面", "三個紅色和藍色的圓形", "一大一小兩個圓形", "圓形別用紅色",
    "綠色草地上有三朵花",
])
def test_unclear_prompts_are_refused(prompt):
    with pytest.raises(cd.PromptError):
        cd.write_code(prompt)


def test_unknown_words_are_reported():
    assert cd.write_code("畫一隻戴帽子的貓")[1] == ["沒看懂、已略過：戴帽子"]
    assert cd.write_code("請幫我畫一個比較大的紅色圓形")[1] == []
    assert cd.write_code("I want a red circle please")[1] == []


@pytest.mark.parametrize("prompt,background", [
    ("畫一個紅色圓形，背景黃色", "黃"), ("一個黑色背景的愛心", "黑"), ("three yellow stars on a black background", "黑"),
    ("黑色的夜空中有一個月亮和三顆星星", "黑"), ("天空是藍色的，有一朵白雲", "藍"), ("夜空，月亮", "深藍"),
    ("白雲", "天藍"), ("黑夜中的星星", "深藍"), ("藍天白雲", "天藍"), ("藍藍的天空上有白雲", "藍"),
    ("黑底白色星星", "黑"), ("a white star on black", "黑"), ("a blue sky with two white clouds", "藍"), ("白色圓形", "天藍"), ("紅色圓形", "白"),
])
def test_background(prompt, background):
    assert cd.parse(prompt)["background"] == background


def test_white_background_change_is_reported():
    assert cd.parse("白雲")["notes"] and not cd.parse("藍色背景，白雲")["notes"]


def test_prompt_text_never_enters_the_program():
    code, _ = cd.write_code("紅色圓形 import os '''\" os.system('x')")
    assert "os" not in code
    cd.check_code(code)


@pytest.mark.parametrize("prompt,axis,sign", [
    ("紅色圓形在藍色正方形上面", 1, -1), ("紅色圓形在藍色正方形下面", 1, 1),
    ("a red circle to the left of a blue square", 0, -1), ("紅色圓形在藍色正方形的右邊", 0, 1),
    ("藍色正方形上面有一個紅色圓形", 1, -1), ("藍色正方形左邊的紅色圓形", 0, -1),
])
def test_relative_position(tmp_path, prompt, axis, sign):
    image = Image.open(cd.draw(prompt, tmp_path / "x")[0]).convert("RGB")
    centre = {}
    for name in ("紅", "藍"):
        spots = [(x, y) for x in range(0, 512, 4) for y in range(0, 512, 4) if image.getpixel((x, y)) == cd.COLORS[name]]
        centre[name] = sum(p[axis] for p in spots) / len(spots)
    assert (centre["紅"] - centre["藍"]) * sign > 50


def _centres(prompt):
    return {o["shape"]: [(x, y) for x, y, _ in spots] for o, spots in cd._layout(cd.parse(prompt)["objects"])}


def test_several_relations_share_one_anchor():
    for prompt in ("樹在房子的左邊，花在房子的右邊", "房子左邊有一棵樹，右邊有一朵花"):
        c = _centres(prompt)
        assert c["樹"][0][0] < c["房子"][0][0] < c["花"][0][0] and c["樹"][0][1] == c["花"][0][1]
    c = _centres("紅色圓形上面有藍色星星和黃色月亮")
    assert c["星星"][0][1] == c["月亮"][0][1] < c["圓形"][0][1]
    c = _centres("圓形上面有星星，星星上面有月亮")
    assert c["月亮"][0][1] < c["星星"][0][1] < c["圓形"][0][1]
    c = _centres("房子上方有兩朵雲")
    assert len(c["雲"]) == 2 and max(y for _, y in c["雲"]) < c["房子"][0][1]
    c = _centres("a blue square with a red circle on top")
    assert c["圓形"][0][1] < c["正方形"][0][1] and c["圓形"][0][0] == c["正方形"][0][0]


def test_things_on_both_sides():
    for prompt, side, middle in (("房子左右各一朵花", "花", "房子"), ("太陽左右兩邊各有一棵樹", "樹", "太陽"),
                                 ("畫兩棵樹，中間有一棟房子", "樹", "房子")):
        parsed = cd._layout(cd.parse(prompt)["objects"])
        xs = sorted(x for o, spots in parsed if o["shape"] == side for x, _, _ in spots)
        mid = [x for o, spots in parsed if o["shape"] == middle for x, _, _ in spots]
        assert len(xs) == 2 and len(mid) == 1 and xs[0] < mid[0] < xs[1]


def test_two_canvas_places_in_one_clause():
    c = _centres("左邊一個圓形右邊一個正方形")
    assert c["圓形"][0][0] < 400 and c["正方形"][0][0] > 624


def test_every_shape_and_colour_draws_inside_the_canvas(tmp_path):
    for i, shape in enumerate(cd.SHAPES):
        color = [c for c in cd.COLORS if c != "白"][i % 13]
        image = Image.open(cd.draw(f"大的{color}色{shape}", tmp_path / str(i))[0]).convert("RGB")
        assert len(image.getcolors(1 << 20)) > 1
        border = [image.getpixel(p) for k in range(512) for p in ((k, 0), (k, 511), (0, k), (511, k))]
        assert set(border) == {(255, 255, 255)}, shape


def test_shapes_pass_the_projects_strict_scorer(tmp_path):
    names = {"紅": "red", "藍": "blue", "綠": "green", "黃": "yellow"}
    for color, english in names.items():
        for shape, target in (("圓形", "circle"), ("正方形", "square"), ("三角形", "triangle")):
            path = tmp_path / f"{english}_{target}.png"
            Image.open(cd.draw(f"{color}色{shape}", tmp_path / path.stem)[0]).resize((64, 64), Image.Resampling.NEAREST).save(path)
            result = infer(path)
            assert (result["color"], result["shape"]) == (english, target), result


@pytest.mark.parametrize("bad", [
    "import os\n", "from os import system\n", "from PIL import ImageGrab\n", "import math as m\n",
    "open('x', 'w')\n", "eval('1')\n", "__import__('os')\n", "().__class__\n", "Image.open('/etc/passwd')\n",
    "image.save('../x.png')\n", "image.save('drawing.png', 'JPEG')\n", "s = image.save\n",
    "def f():\n    pass\n", "while True:\n    pass\n", "x = lambda: 1\n", "x = 2 ** 9\n", "x = 99999\n",
    "Image.new('RGB', (9999, 9999))\n", "n = 4096\nImage.new('RGB', (n * n, n))\n", "image.size = 3\n",
    "print(f'{image}')\n", "x = (\n", "\0",
])
def test_unsafe_code_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        cd.run_code(HEAD + bad + SAVE, tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_running_problems_are_reported(tmp_path):
    with pytest.raises(ValueError, match="save"):
        cd.run_code(HEAD, tmp_path / "a")
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        cd.run_code(HEAD + "x = 1 / 0\n" + SAVE, tmp_path / "b")
    slow = "for a in range(4096):\n    for b in range(4096):\n        for c in range(4096):\n            x = a\n"
    with pytest.raises(RuntimeError, match="超過"):
        cd.run_code(HEAD + slow + SAVE, tmp_path / "c", timeout=1)
    assert cd.run_code(HEAD + SAVE, tmp_path / "d").is_file()
    with pytest.raises(FileExistsError):
        cd.run_code(HEAD + SAVE, tmp_path / "d")
