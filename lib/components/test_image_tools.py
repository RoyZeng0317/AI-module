"""/image 接線測試；畫圖本身的測試在 tranning/imagegen/。"""
from pathlib import Path

import pytest
from PIL import Image

from lib.components import image_tools
from tranning.imagegen import code_draw, direct_draw

HERE = Path(__file__).parent


def test_usage_and_unreadable_prompt():
    assert image_tools.run_image("  ") == (image_tools.USAGE, None)
    assert image_tools.run_image("model") == (image_tools.USAGE, None)
    text, path = image_tools.run_image("一台車")
    assert text.startswith("生圖失敗") and path is None


def test_code_mode_makes_a_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(code_draw, "OUTPUT_DIR", tmp_path)
    for arg in ("紅色圓形", "code 紅色圓形"):
        text, path = image_tools.run_image(arg)
        assert Image.open(path).size == (512, 512) and str(path.with_name("drawing.py")) in text


def test_untrained_model_never_falls_back_to_code(tmp_path, monkeypatch):
    monkeypatch.setattr(direct_draw, "is_trained", lambda: False)
    monkeypatch.setattr(code_draw, "draw", lambda *_: 1 / 0)
    text, path = image_tools.run_image("model 紅色圓形")
    assert "還沒有訓練" in text and path is None


@pytest.mark.parametrize("prompt, wanted", [
    ("藍色星形", "藍色星形"), ("畫一個藍色星形", "藍色星形"), ("請幫我畫一顆蓝色的星星。", "藍色星形"),
    ("粉紅色心形", "粉色愛心"), ("白色背景，紅色圓形", "紅色圓形"), ("紅色圓形，白底", "紅色圓形"),
    ("黑色三角形", "黑色三角形"), ("draw a Gray hexagon", "灰色六邊形"), ("a red star", "紅色星形"), ("十字", "十字"),
    ("綠方塊", "綠色正方形"), ("可以幫我畫一下紅色圓型嗎？", "紅色圓形"), ("給我一個藍色五角星，謝謝", "藍色星形"),
    ("紅心", "紅色愛心"), ("红色方块", "紅色正方形"), ("白色背景上的紅色十字架", "紅色十字"), ("背景是白色的紅色圓形", "紅色圓形"),
    ("can you draw the red circle on a white background?", "紅色圓形"), ("a picture of a green-colored heart shape", "綠色愛心")])
def test_model_prompt_understands_everyday_wording(prompt, wanted):
    assert image_tools.model_prompt(prompt) == wanted


@pytest.mark.parametrize("prompt", [
    "藍色", "三個紅色圓形", "藍色背景紅色圓形", "左上角紅色圓形", "大的紅色圓形", "紅色圓形和藍色星形", "紅色圓形藍色星形",
    "紅色圓形圓形", "深藍色圓形", "紅色的貓", "不要紅色圓形", "白色圓形", "紅色橢圓形", "!!!",
    "紅色空心圓", "紅色圓形在中心", "藍色星空", "綠色六芒星", "紅色長方形", "紅色圓形，黑色背景", "兩顆紅色愛心",
    "red circle on black background", "red circle on white square", "big red circle", "淺藍色圓形", "紅色圓形外框"])
def test_model_prompt_refuses_what_the_model_never_learned(prompt):
    with pytest.raises(ValueError, match="目前只會"):
        image_tools.model_prompt(prompt)


def test_trained_model_draws_a_new_picture_every_time(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(direct_draw, "is_trained", lambda: True)
    monkeypatch.setattr(direct_draw, "generate", lambda prompts, save_to, seed, device: calls.append((prompts, seed)) or ["a.png"])
    for _ in range(2):
        assert image_tools.run_image("model 畫一個藍色的星星") == ("已由直接生圖模型畫好「藍色星形」：a.png", "a.png")
    assert calls[0][0] == ["藍色星形"] and calls[0][1] != calls[1][1]
    assert image_tools.run_image("model　紅色圓形")[1] == image_tools.run_image("Model：紅色圓形")[1] == "a.png"  # 全形空白、冒號
    assert "目前只會" in image_tools.run_image("model 紅色的貓")[0]


def test_gui_and_cli_register_image():
    for name in ("command.py", "cli.py"):
        source = (HERE / name).read_text(encoding="utf-8")
        assert '"image"' in source and "run_image" in source and '["code", "model"]' in source
