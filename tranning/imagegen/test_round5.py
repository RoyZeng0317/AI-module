"""第五輪流程的工程測試：微型設定，不代表生圖品質。"""
from collections import Counter

import pytest
import torch
from torchvision.transforms.functional import to_pil_image

from tranning.imagegen import direct_draw
from tranning.imagegen import round3 as r3
from tranning.imagegen import round4 as r4
from tranning.imagegen import round5 as r5
from tranning.imagegen.test_round4 import TINY, source  # noqa: F401（fixture）


def test_weak_shapes_get_more_pictures_but_the_total_stays_the_same(source):
    assert 64 * r5.VARIANTS + r5.FIGURES == 64 * 150 + 4000
    images, words = r4.make_redraw(source / "data/val.json", 20, 0, shape_weights=r5.SHAPE_WEIGHTS)(1)
    assert len(images) == len(words) == 64 * 20
    seen = Counter(r3.judge(to_pil_image(image))["shape"] for image in images)
    assert seen["星形"] > seen["愛心"] > seen["正方形"] > seen["圓形"] > 0
    plain, _ = r4.make_redraw(source / "data/val.json", 20, 0)(1)
    even = Counter(r3.judge(to_pil_image(image))["shape"] for image in plain)
    assert set(even.values()) == {160}


def test_run_continues_from_round_4_with_more_held_out_seeds(source, tmp_path):
    options = dict(source=source, stage1="stage1_16", epochs=1, variants=1, figures=10, device="cpu",
                   settings=r4.SETTINGS[:1], pick_seeds=(1,), final_seeds=(2,), **TINY)
    r4.run(tmp_path / "r4", **options)
    before = tmp_path / "r4/stage2_1"
    report = r5.run(tmp_path / "r5", before, held_seeds=(2, 3), **options, lr=0.0)  # 學習率 0：權重應該原封不動
    assert report["train"]["count"] == 64 and report["dev"]["count"] == 16
    old, new = (torch.load(p / "painter.pt", weights_only=True) for p in (before, tmp_path / "r5/stage2_1"))
    assert all(torch.equal(old[k], new[k]) for k in old)


def test_unusable_starting_models_are_refused(source, tmp_path):
    with pytest.raises(ValueError, match="第四輪"):
        r5.run(tmp_path / "r", tmp_path / "none")
    data = source / "data"
    common = dict(device="cpu", max_text=16, **TINY)
    direct_draw.train(data / "painter.json", data / "val.json", tmp_path / "a", 0, 1, tokenizer_from=source / "stage1_16", **common)
    (tmp_path / "a/tokenizer.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="第一階段"):
        direct_draw.train(data / "painter.json", data / "val.json", tmp_path / "b", 0, 1,
                          tokenizer_from=source / "stage1_16", painter_from=tmp_path / "a", **common)
