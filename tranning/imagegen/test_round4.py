"""第四輪流程的工程測試：微型設定，不代表生圖品質。"""
import json

import pytest
import torch
from torchvision.transforms.functional import to_pil_image

from tranning.imagegen import direct_draw
from tranning.imagegen import round3 as r3
from tranning.imagegen import round4 as r4

TINY = {"dim": 16, "layers": 1, "heads": 2}


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("r3")
    data = r3.build(folder / "data", variants=1, figures=10)
    direct_draw.train(data / "tokenizer.json", data / "val.json", folder / "stage1_16", 1, 0, device="cpu",
                      codebook_size=16, code_dim=8, channels=8, max_text=16)
    return folder


def test_redraw_is_new_each_epoch_and_never_teaches_held_out_pairs(source):
    redraw = r4.make_redraw(source / "data/val.json", variants=20, figures=30)
    (a, words), (b, _), (again, _) = redraw(2), redraw(3), redraw(2)
    assert a.shape == b.shape == (64 * 20 + 30, 3, 64, 64) and not torch.equal(a, b) and torch.equal(a, again)
    held = {c + s for split in ("dev", "test") for c, s in r3.combos(split)}
    assert not set(words) & held and set(r3.COLORS) | set(r3.SHAPES) <= set(words)
    pairs = set(r3.combos("train"))
    seen = [r3.judge(to_pil_image(image)) for image in a[:64 * 20]]
    assert all((s["color"], s["shape"]) in pairs for s in seen)


def test_redraw_skips_validation_pictures(tmp_path):
    image = r3.draw_shape("紅色", "正方形", 10, 10, 30)
    image.save(tmp_path / "v.png")
    (tmp_path / "val.json").write_text(json.dumps([{"image": "v.png", "caption": "紅色正方形"}]), encoding="utf-8")
    calls, real = [], r3.draw_shape

    def fixed_first(color, shape, *box):  # 第一次故意畫出驗證用的那張
        calls.append(1)
        return image if len(calls) == 1 else real(color, shape, *box)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(r3, "draw_shape", fixed_first)
        images, _ = r4.make_redraw(tmp_path / "val.json", variants=1, figures=0)(1)
    assert len(images) == 64 and len(calls) == 65


@pytest.mark.parametrize("grid", [False, True])
def test_stepwise_painting_matches_the_training_view(grid):
    cfg = {**direct_draw.DEFAULTS, **TINY, "codebook_size": 16, "max_text": 4, "grid_pos": grid}
    torch.manual_seed(0)
    painter = direct_draw.PromptPainter(cfg, 6).eval()
    text = torch.tensor([[2, 3, 0, 0]])
    ids = painter.paint(text, [1], temperature=0, guidance=1.0)
    assert torch.equal(painter(text, ids).argmax(-1), ids)


def test_run_trains_picks_settings_scores_and_resumes(source, tmp_path, monkeypatch):
    options = dict(source=source, stage1="stage1_16", epochs=2, variants=1, figures=10, device="cpu",
                   settings=r4.SETTINGS[:2], pick_seeds=(1,), final_seeds=(2,), **TINY)
    report = r4.run(tmp_path / "r", **options)
    assert len(report["tried"]) == 2 and report["train"]["count"] == 64 and "test" not in report
    summary = json.loads((tmp_path / "r/stage2_2/run_summary.json").read_text(encoding="utf-8"))
    assert summary["painter"]["epochs_run"] == 2
    used = {r["caption"] for r in json.loads((source / "data/val_taught.json").read_text(encoding="utf-8"))}
    assert used == {c + s for c, s in r3.combos("train")} and "dev" not in report["tried"][0]
    monkeypatch.setattr(direct_draw, "train", lambda *a, **k: pytest.fail("不該重新訓練"))
    monkeypatch.setattr(r3, "PASS_RATE", 0)
    assert r4.run(tmp_path / "r", **options)["test"]["count"] == 8


def test_missing_round3_is_explained(tmp_path):
    with pytest.raises(ValueError, match="第三輪"):
        r4.run(tmp_path / "r", source=tmp_path / "none")


def test_training_resumes_after_a_shutdown(source, tmp_path):
    """第 3 輪畫教材時關機；接續後只跑剩下的輪數，學習率也接得上。"""
    data = source / "data"
    redraw, epochs = r4.make_redraw(data / "val.json", variants=1, figures=10), []

    def tracked(epoch, stop=None):
        if epoch == stop:
            raise KeyboardInterrupt
        epochs.append(epoch)
        return redraw(epoch)

    def start(hook, out="m", lr=6e-4):
        return direct_draw.train(data / "painter.json", data / "val.json", tmp_path / out, 0, 4, 32, lr, device="cpu",
                                 tokenizer_from=source / "stage1_16", redraw=hook, max_text=16, **TINY)["painter"]

    with pytest.raises(KeyboardInterrupt):
        start(lambda e: tracked(e, 3))
    progress = tmp_path / "m/painter_progress.pt"
    assert epochs == [2] and progress.exists()
    backup = progress.read_bytes()
    result = start(tracked)
    assert epochs == [2, 3, 4] and [h["epoch"] for h in result["history"]] == [1, 2, 3, 4]
    assert result["best_val"] == min(h["val_loss"] for h in result["history"]) and not progress.exists()

    for content, lr in ((b"broken", 6e-4), (backup, 1e-3)):  # 壞掉的進度檔、改過設定：都從頭訓練
        (tmp_path / "m/config.json").unlink()
        progress.write_bytes(content)
        epochs.clear()
        start(tracked, lr=lr)
        assert epochs == [2, 3, 4]


def test_shutdown_after_the_last_epoch_loses_nothing(source, tmp_path, monkeypatch):
    data = source / "data"
    common = dict(device="cpu", codebook_size=16, code_dim=8, channels=8, max_text=16, **TINY)
    start = lambda: direct_draw.train(data / "painter.json", data / "val.json", tmp_path / "m", 1, 1, **common)
    real = direct_draw.json.dumps

    def shutdown(value, *args, **kwargs):  # 訓練完、寫入摘要之前關機
        if isinstance(value, dict) and "codes_used" in value:
            raise KeyboardInterrupt
        return real(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(direct_draw.json, "dumps", shutdown)
        with pytest.raises(KeyboardInterrupt):
            start()
    weights = (tmp_path / "m/painter.pt").read_bytes()
    start()
    assert (tmp_path / "m/painter.pt").read_bytes() == weights and (tmp_path / "m/config.json").exists()
    assert not list((tmp_path / "m").glob("*_progress.pt"))
