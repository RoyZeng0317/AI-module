"""vision_models.py：形狀、可訓練、熱度圖，以及 image_classifier_bnn 的新架構與 strong 配方能跑完。

只驗證管線，不代表準確率（準確率見 Agent/ErrorLog/2026-12-29-影像與文字進階模型.md）。
"""

import json

import numpy as np
import pytest
import torch
from PIL import Image

import vision_models as vm


def test_shift_moves_pixels_and_fills_zero():
    x = torch.arange(16.).view(1, 1, 4, 4)
    out = vm._shift(x, 1, -1)
    assert out[0, 0, 0].tolist() == [0, 0, 0, 0]          # 往下移，第一列空出來
    assert out[0, 0, 1, :3].tolist() == [1, 2, 3]          # 往左移一格
    assert out[0, 0, 1, 3] == 0


@pytest.mark.parametrize("spt,locality", [(True, True), (False, False)])
def test_vit_shapes_and_backward(spt, locality):
    model = vm.SmallViT(5, image_size=32, patch=4, dim=48, depth=2, heads=3, spt=spt, locality=locality)
    logits = model(torch.randn(3, 3, 32, 32))
    assert logits.shape == (3, 5)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_lsa_never_attends_to_itself():
    attn = vm.LocalitySelfAttention(12, 3, 0.0, locality=True)
    attn.keep_attention = True
    attn(torch.randn(2, 5, 12))
    assert torch.all(attn.last_attention.diagonal(dim1=-2, dim2=-1) == 0)
    assert torch.allclose(attn.last_attention.sum(-1), torch.ones(2, 3, 5))


def test_vit_rejects_bad_sizes():
    with pytest.raises(ValueError):
        vm.SmallViT(2, image_size=30, patch=4)
    model = vm.SmallViT(2, image_size=32, patch=4, dim=48, depth=1, heads=3)
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 64, 64))


def test_resnet_se_starts_near_identity_and_trains():
    model = vm.ResNetSE(4, widths=(8, 16), blocks=1)
    x = torch.randn(4, 3, 16, 16)
    assert model(x).shape == (4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    y = torch.tensor([0, 1, 2, 3])
    first = torch.nn.functional.cross_entropy(model(x), y).item()
    for _ in range(30):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    assert torch.nn.functional.cross_entropy(model(x), y).item() < first


def test_gradcam_and_rollout_are_normalised_maps():
    cnn = vm.ResNetSE(3, widths=(8, 16), blocks=1)
    heat, target = vm.gradcam(cnn, torch.randn(1, 3, 24, 24))
    assert heat.shape == (24, 24) and 0 <= target < 3
    assert float(heat.min()) >= 0 and float(heat.max()) <= 1 + 1e-6
    vit = vm.SmallViT(3, image_size=32, patch=8, dim=48, depth=2, heads=3)
    roll = vm.attention_rollout(vit, torch.randn(1, 3, 32, 32))
    assert roll.shape == (32, 32) and abs(float(roll.max()) - 1) < 1e-5
    assert vit.blocks[0].attn.last_attention is not None and not vit.blocks[0].attn.keep_attention


def _two_class_split(root, n=8, size=32):
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for name, base in (("bright", 200), ("dark", 40)):
            folder = root / split / name
            folder.mkdir(parents=True)
            for i in range(n):
                arr = np.clip(base + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(folder / f"{split}_{name}_{i}.png")


@pytest.mark.parametrize("arch", ["resnet_se", "vit"])
def test_classifier_strong_recipe_end_to_end(tmp_path, arch):
    import image_classifier_bnn as clf

    _two_class_split(tmp_path / "data")
    out = tmp_path / arch
    clf._loaded_models.clear()
    _, classes, history = clf.train(tmp_path / "data", out, 4, 4, 1e-3, 5, 32, False, 0.3, 0.05,
                                    device="cpu", check_leakage=False, architecture=arch, recipe="strong", seed=0)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["architecture"] == arch and config["recipe"] == "strong"
    assert len(history) == 4 and all(np.isfinite(h["val_loss"]) for h in history)
    sample = next((tmp_path / "data" / "val" / "dark").glob("*.png"))
    label, confidence, entropy = clf.classify_image(sample, out, mc_samples=3, tta=True)
    assert label in classes and 0 <= confidence <= 1 and entropy >= 0
    report = clf.evaluate(tmp_path / "data" / "test", out, tta=True)
    assert report["n"] == 16 and set(report["per_class"]) == set(classes)
    assert clf.export_heatmap(sample, out).exists()


def test_mix_batch_keeps_shapes_and_label_ratio():
    import image_classifier_bnn as clf

    images = torch.rand(6, 3, 16, 16)
    labels = torch.arange(6)
    for _ in range(20):
        mixed, a, b, lam = clf.mix_batch(images, labels, 0.8, 1.0, 1.0)
        assert mixed.shape == images.shape and 0 <= lam <= 1
        assert torch.equal(a, labels) and sorted(b.tolist()) == labels.tolist()
    same = clf.mix_batch(images, labels, 0.8, 1.0, 0.0)
    assert same[0] is images and same[3] == 1.0


def test_ema_tracks_weights():
    import image_classifier_bnn as clf

    model = torch.nn.Linear(2, 1)
    ema = clf.ModelEMA(model, 0.9)
    with torch.no_grad():
        model.weight.fill_(1.0)
    for _ in range(200):
        ema.update(model)
    assert torch.allclose(ema.module.weight, torch.ones_like(model.weight), atol=1e-3)


def test_old_feature_cnn_checkpoint_still_loads(tmp_path):
    import image_classifier_bnn as clf

    out = tmp_path / "old"
    out.mkdir()
    model = clf.FeatureCNN(2, 0.3)
    torch.save(model.state_dict(), out / "best_model.pt")
    (out / "classes.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"image_size": 32, "dropout": 0.3, "architecture": "feature_cnn"}), encoding="utf-8")
    clf._loaded_models.clear()
    loaded = clf._load(out)
    assert isinstance(loaded[0], clf.FeatureCNN)


def test_plain_vit_has_fixed_temperature_and_default_patch_divides():
    import image_classifier_bnn as clf
    plain = clf.build_model(3, architecture="vit_plain", image_size=32)
    assert not any("log_scale" in n for n, _ in plain.named_parameters())
    lsa = clf.build_model(3, architecture="vit", image_size=32)
    assert any("log_scale" in n for n, _ in lsa.named_parameters())
    for size in (28, 32, 50, 96, 100, 150, 224):
        assert size % vm.default_patch(size) == 0
        clf.build_model(2, architecture="vit", image_size=size)


def test_strong_recipe_skips_decay_for_cls_and_pos(monkeypatch):
    import image_classifier_bnn as clf
    seen = {}
    real = torch.optim.AdamW

    def spy(params, **kw):
        seen["groups"] = list(params)
        return real(seen["groups"], **kw)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    model = vm.SmallViT(2, image_size=16, patch=4, dim=24, depth=1, heads=2)
    data = torch.utils.data.TensorDataset(torch.randn(8, 3, 16, 16), torch.randint(0, 2, (8,)))
    loader = torch.utils.data.DataLoader(data, batch_size=4)
    clf._fit(model, loader, loader, 1, 1e-3, 0.05, 5, "cpu", recipe=clf.RECIPES["strong"])
    no_decay = {id(p) for p in seen["groups"][1]["params"]}
    assert id(model.cls) in no_decay and id(model.pos) in no_decay
