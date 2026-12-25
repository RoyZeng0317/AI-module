"""/image 接線測試；畫圖本身的測試在 tranning/imagegen/。"""
from pathlib import Path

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


def test_gui_and_cli_register_image():
    for name in ("command.py", "cli.py"):
        source = (HERE / name).read_text(encoding="utf-8")
        assert '"image"' in source and "run_image" in source and '["code", "model"]' in source
