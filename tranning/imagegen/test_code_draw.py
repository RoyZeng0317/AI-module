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
    ("雲", [("灰", "雲", 1)]),  # 白雲在白底會看不見
])
def test_parse(prompt, expected):
    assert _objects(prompt) == expected


@pytest.mark.parametrize("prompt", [
    "", "   ", "不要紅色圓形", "a circle without color", "藍色背景", "一台車", "13個圓形", "0個圓形", "十五個圓形",
    "紅色藍色圓形", "圓形正方形", "紅" * 501, "7個圓形，7個正方形", "白色圓形", "紅色圓形在紅色正方形裡面",
    "兩個圓形在正方形上面",
])
def test_unclear_prompts_are_refused(prompt):
    with pytest.raises(cd.PromptError):
        cd.write_code(prompt)


def test_unknown_words_are_reported():
    assert cd.write_code("畫一隻戴帽子的貓")[1] == ["戴帽子"]


def test_prompt_text_never_enters_the_program():
    code, _ = cd.write_code("紅色圓形 import os '''\" os.system('x')")
    assert "os" not in code
    cd.check_code(code)


@pytest.mark.parametrize("prompt,axis,sign", [
    ("紅色圓形在藍色正方形上面", 1, -1), ("紅色圓形在藍色正方形下面", 1, 1),
    ("a red circle to the left of a blue square", 0, -1), ("紅色圓形在藍色正方形的右邊", 0, 1),
])
def test_relative_position(tmp_path, prompt, axis, sign):
    image = Image.open(cd.draw(prompt, tmp_path / "x")[0]).convert("RGB")
    centre = {}
    for name in ("紅", "藍"):
        spots = [(x, y) for x in range(0, 512, 4) for y in range(0, 512, 4) if image.getpixel((x, y)) == cd.COLORS[name]]
        centre[name] = sum(p[axis] for p in spots) / len(spots)
    assert (centre["紅"] - centre["藍"]) * sign > 50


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
