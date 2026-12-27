"""第六輪流程的工程測試：微型設定，不代表生圖品質。"""
import json
from collections import Counter

import pytest
import torch
from torchvision.transforms.functional import pil_to_tensor, to_pil_image

from tranning.imagegen import direct_draw
from tranning.imagegen import round3 as r3
from tranning.imagegen import round4 as r4
from tranning.imagegen import round6 as r6
from tranning.imagegen.test_round4 import TINY, source  # noqa: F401（fixture）


def test_splitting_and_tinting_gives_back_every_picture():
    pairs = [(c, s) for c in r3.COLORS for s in r3.SHAPES]
    images = torch.stack([pil_to_tensor(r3.draw_shape(c, s, 9, 7, 33)) for c, s in pairs])
    ink, colors = direct_draw.split_colors(images)
    assert [tuple(c) for c in colors.tolist()] == [r3.COLORS[c] for c, _ in pairs]
    for j in range(len(r3.SHAPES)):  # 同一形狀不管什麼顏色，拆出來都一樣
        assert all(torch.equal(ink[j], ink[k]) for k in range(j, len(pairs), len(r3.SHAPES)))
    back = (direct_draw.tint(ink.float() / 255, colors) * 255).round()
    assert (back - images.float()).abs().max() <= 1


def test_splitting_refuses_what_it_cannot_represent():
    two = r3.draw_shape("紅色", "圓形", 5, 5, 25)
    two.paste((40, 90, 220), (40, 40, 60, 60))
    with pytest.raises(ValueError, match="多色"):
        direct_draw.split_colors(pil_to_tensor(two)[None])
    with pytest.raises(ValueError, match="空白"):
        direct_draw.split_colors(torch.full((1, 3, 64, 64), 255, dtype=torch.uint8))


def test_colour_words_decide_the_colour_even_for_untaught_pairs(source):
    _, words = r4.make_redraw(source / "data/val.json", 10, 40)(1)
    names = list(r3.COLORS)
    vocab = direct_draw.build_vocab(words)
    encode = lambda texts: direct_draw.encode_text(texts, vocab, 16)
    generator = torch.Generator().manual_seed(0)
    target = torch.tensor([names.index(w[:2]) if w[:2] in names else
                           int(torch.randint(10, (1,), generator=generator)) for w in words])
    picker = direct_draw.ColorPicker(len(vocab) + 2, 10)
    picker.fit(encode(words), target)
    everything = [(c, s) for c in names for s in r3.SHAPES]
    sure = (picker(encode([c + s for c, s in everything])) / 0.25).softmax(1)
    assert sure[range(80), [names.index(c) for c, _ in everything]].min() > .99
    assert {c for c, i in vocab.items() if i in picker.color_ids()} == {name[0] for name in names}
    for seed in range(5):
        picked = picker.pick(encode([c + s for c, s in everything]), [seed] * 80)
        assert [names[i] for i in picked] == [c for c, _ in everything]
    free = Counter(int(picker.pick(encode(["星形"]), [seed])) for seed in range(60))
    assert len(free) >= 4  # 沒說顏色時不會永遠同一色


def test_run_trains_from_round_5_and_every_picture_has_one_colour(source, tmp_path):
    options = dict(source=source, stage1="stage1_16", epochs=1, variants=1, figures=10, device="cpu",
                   settings=r4.SETTINGS[:1], pick_seeds=(1,), final_seeds=(2,), **TINY)
    r4.run(tmp_path / "r5", **options)
    report = r6.run(tmp_path / "r6", tmp_path / "r5/stage2_1", held_seeds=(2, 3), **options)
    assert report["train"]["count"] == 64 and report["dev"]["count"] == 16
    model = tmp_path / "r6/stage2_1"
    images = [pil_to_tensor(r3.Image.open(p)).float() for p in
              direct_draw.generate(["藍色星形", "紅色圓形"], model, tmp_path / "g", device="cpu")]
    for image in images:  # 微型教材學不準顏色，但每個像素都只能在白色到同一種顏色之間
        errors = []
        for rgb in r3.COLORS.values():
            depth, full = 255 - image, 255 - torch.tensor(rgb).float()[:, None, None]
            alpha = (depth * full).sum(0) / full.square().sum()
            errors.append((depth - alpha * full).abs().max())
        assert min(errors) <= 2
    assert to_pil_image(images[0].byte()).size == (64, 64)


def test_shape_is_identical_whatever_the_colour(source, tmp_path):
    """同一形狀換顏色輪廓完全相同。"""
    data = source / "data"
    rows = json.loads((data / "tokenizer.json").read_text(encoding="utf-8"))  # 這份的說明都是完整的「顏色＋形狀」
    (data / "colour_words.json").write_text(json.dumps(rows * 5, ensure_ascii=False), encoding="utf-8")
    direct_draw.train(data / "colour_words.json", data / "colour_words.json", tmp_path / "m", 0, 1, device="cpu",
                      tokenizer_from=source / "stage1_16", max_text=16, split_color=True, **TINY)
    config = json.loads((tmp_path / "m/config.json").read_text(encoding="utf-8"))
    assert {c for c, i in config["vocab"].items() if i in config["color_ids"]} == {name[0] for name in r3.COLORS}
    masks = []
    for color in ("紅色", "藍色", "黑色"):
        path = direct_draw.generate([color + "星形"], tmp_path / "m", tmp_path / color, device="cpu", seed=5)[0]
        image, full = pil_to_tensor(r3.Image.open(path)).float(), 255 - torch.tensor(r3.COLORS[color]).float()
        masks.append(((255 - image) * full[:, None, None]).sum(0) / full.square().sum())
    assert all((mask - masks[0]).abs().max() < .02 for mask in masks)


def test_missing_round_5_is_explained(tmp_path):
    with pytest.raises(ValueError, match="第五輪"):
        r6.run(tmp_path / "r", tmp_path / "none")
