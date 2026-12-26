"""/data split 拆分圖片資料夾：後端把專案根目錄放在匯入路徑前面，根目錄若有跟 tranning/ 同名的
檔案就會被誤用（以前根目錄的練習檔 data_split.py 讓這個指令失敗）。"""
import numpy as np
from PIL import Image

import web.backend.app as backend

ROOT = backend.PROJECT_ROOT_DIR


def test_root_scripts_do_not_hide_training_modules():
    assert not {p.name for p in ROOT.glob("*.py")} & {p.name for p in (ROOT / "tranning").glob("*.py")}


def test_image_folder_can_be_split_from_the_web(tmp_path, monkeypatch):
    import data_analysis
    monkeypatch.setattr(data_analysis, "ROOT", tmp_path)
    monkeypatch.setattr(data_analysis, "DEFAULT_OUT", tmp_path / "out")
    for name in ("cat", "dog"):
        (tmp_path / "imgs" / name).mkdir(parents=True)
        for i in range(10):
            pixels = np.random.default_rng(i + 100 * (name == "dog")).integers(0, 255, (16, 16, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / "imgs" / name / f"{i}.png")
    kind, text = backend._run_local_command(f"/data split {tmp_path / 'imgs'}")
    assert kind == "reply"
    assert len(list((tmp_path / "out").rglob("*.png"))) == 20, text
