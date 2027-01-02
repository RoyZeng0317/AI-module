"""直接生圖的工程測試：只證明流程與防呆正確，不代表真實生圖品質。"""
import json

import pytest
import torch
from PIL import Image

from tranning.imagegen import direct_draw as dd

TINY = {"image_size": 16, "downsample": 4, "codebook_size": 16, "code_dim": 8, "channels": 16, "max_text": 8,
        "dim": 32, "layers": 2, "heads": 2, "dropout": 0.0}
COLORS = {"紅色": (220, 40, 40), "藍色": (40, 80, 220)}


def _manifest(folder):
    folder.mkdir()
    rows = []
    for i, (caption, color) in enumerate(list(COLORS.items()) * 8):
        Image.new("RGB", (16, 16), color).save(folder / f"{i}.png")
        rows.append({"image": f"{i}.png", "caption": caption})
    path = folder / "m.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("direct")
    manifest = _manifest(root / "data")
    summary = dd.train(manifest, manifest, root / "run", tokenizer_epochs=60, painter_epochs=40, batch_size=8,
                       lr=3e-3, patience=60, device="cpu", **TINY)
    return root, manifest, summary


def test_prompt_controls_the_colour(trained):
    root, _, summary = trained
    assert summary["codes_used"] >= 2
    red, blue = dd.generate(["紅色", "藍色"], root / "run", root / "out", device="cpu")
    r, b = (torch.tensor(list(Image.open(p).resize((1, 1), Image.Resampling.BOX).getpixel((0, 0)))) for p in (red, blue))
    assert r[0] > r[2] + 60 and b[2] > b[0] + 60
    record = json.loads((root / "out" / "samples.json").read_text(encoding="utf-8"))
    assert [s["prompt"] for s in record["samples"]] == ["紅色", "藍色"]


def test_same_seed_repeats_and_batch_does_not_matter(trained):
    root, _, _ = trained
    alone = dd.generate(["藍色"], root / "run", root / "a", seed=7, device="cpu")[0]
    batch = dd.generate(["紅色", "藍色"], root / "run", root / "b", seed=7, device="cpu")[1]
    assert alone.read_bytes() == batch.read_bytes()


def test_cached_painting_matches_full_forward():
    torch.manual_seed(0)
    painter = dd.PromptPainter(TINY, 10).eval()
    text = torch.randint(2, 10, (2, TINY["max_text"]))
    ids = painter.paint(text, [0, 0], temperature=0, guidance=1.0)
    assert torch.equal(painter(text, ids).argmax(-1), ids)


def test_tokenizer_trains_under_mixed_precision():
    """RTX 4060 上會用 bfloat16；CPU 也能重現同樣的型別問題。"""
    tokenizer = dd.ImageTokenizer(TINY).train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = tokenizer.loss(torch.rand(4, 3, 16, 16))
    loss.backward()
    assert torch.isfinite(loss) and tokenizer.codebook.weight.dtype == torch.float32


def test_painter_cannot_see_future_tokens():
    painter = dd.PromptPainter(TINY, 10).eval()
    text, ids = torch.zeros(1, TINY["max_text"], dtype=torch.long), torch.zeros(1, 16, dtype=torch.long)
    changed = ids.clone()
    changed[0, 8:] = 5
    a, b = painter(text, ids), painter(text, changed)
    assert torch.allclose(a[:, :9], b[:, :9], atol=1e-5) and not torch.allclose(a[:, 9:], b[:, 9:])


def test_bad_prompts_are_refused(trained):
    run = trained[0] / "run"
    for prompts in ([], [" "], ["綠貓"], ["紅" * 9]):
        with pytest.raises(ValueError):
            dd.generate(prompts, run, device="cpu")


def test_untrained_or_interrupted_run_is_not_loaded(tmp_path):
    with pytest.raises(FileNotFoundError):
        dd.generate(["紅色"], tmp_path)
    (tmp_path / "tokenizer.pt").write_bytes(b"x")
    assert not dd.is_trained(tmp_path)


def test_first_stage_can_be_checked_then_reused(trained, tmp_path):
    _, manifest, _ = trained
    first = dd.train(manifest, manifest, tmp_path / "s1", tokenizer_epochs=2, painter_epochs=0, device="cpu", **TINY)
    assert "painter" not in first and not dd.is_trained(tmp_path / "s1")
    rows = json.loads(dd.reconstruct(tmp_path / "s1", manifest, tmp_path / "r", limit=4, device="cpu").read_text(encoding="utf-8"))
    assert len(rows) == 4 and all((tmp_path / "r" / r["image"]).is_file() for r in rows)
    dd.train(manifest, manifest, tmp_path / "s2", painter_epochs=1, device="cpu", tokenizer_from=tmp_path / "s1",
             **{k: TINY[k] for k in ("max_text", "dim", "layers", "heads")})
    assert (tmp_path / "s1/tokenizer.pt").read_bytes() == (tmp_path / "s2/tokenizer.pt").read_bytes()
    assert dd.is_trained(tmp_path / "s2")


def test_training_refuses_bad_input(trained, tmp_path):
    root, manifest, _ = trained
    with pytest.raises(FileExistsError):
        dd.train(manifest, manifest, root / "run", **TINY)
    with pytest.raises(ValueError, match="downsample"):
        dd.train(manifest, manifest, tmp_path / "x", **{**TINY, "downsample": 3})
    with pytest.raises(ValueError, match="max_text"):
        dd.train(manifest, manifest, tmp_path / "x", **{**TINY, "max_text": 1})
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        dd.train(empty, manifest, tmp_path / "x", **TINY)
    assert not (tmp_path / "x").exists()
