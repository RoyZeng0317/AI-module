"""Swin 骨幹：形狀、補白遮罩與視窗平移的正確性（不涉及準確度）。"""

import pytest
import torch

from swin_transformer import SwinBackbone, SwinBlock, SwinConfig, window_partition, window_reverse

SMALL = dict(embed_dim=16, depths=(2, 2), num_heads=(2, 4))


def test_window_partition_is_reversible():
    x = torch.rand(2, 8, 12, 3)
    assert torch.equal(window_reverse(window_partition(x, (4, 6)), (4, 6), 8, 12), x)


@pytest.mark.parametrize("stem", ["patch", "conv"])
def test_pyramid_shapes_for_sizes_that_do_not_divide_evenly(stem):
    model = SwinBackbone(SwinConfig(stem=stem, embed_dim=16, depths=(1, 1, 1, 1), num_heads=(1, 2, 4, 8)))
    shapes = [tuple(f.shape) for f in model(torch.rand(1, 3, 97, 130))]
    assert shapes == [(1, 16, 25, 33), (1, 32, 13, 17), (1, 64, 7, 9), (1, 128, 4, 5)]


@pytest.mark.parametrize("stem", ["patch", "conv"])
@pytest.mark.parametrize("width", [1, 5, 32, 33, 130, 200])
def test_padding_never_changes_the_result(width, stem):
    cfg = SwinConfig(in_channels=1, stem=stem, windows=((4, 8), (2, 16)), merges=((2, 1),), **SMALL)
    model = SwinBackbone(cfg).eval()
    x = torch.zeros(2, 1, 16, 200)
    x[1, :, :, :width] = torch.rand(1, 16, width)
    steps = -(-width // 4)
    batched = model(x, torch.tensor([200, width]))[-1][1:, :, :, :steps]
    alone = model(x[1:, :, :, :width], torch.tensor([width]))[-1]
    assert torch.allclose(batched, alone, atol=1e-5)


def line_model(stem):
    return SwinBackbone(SwinConfig(in_channels=1, stem=stem, embed_dim=16, depths=(2,), num_heads=(2,),
                                   windows=((4, 8),), merges=()))


@pytest.mark.parametrize("stem", ["deep", "resdense"])
@pytest.mark.parametrize("width", [1, 5, 33, 130, 200])
def test_deep_stem_shrinks_height_and_ignores_padding(width, stem):
    model = line_model(stem)
    for m in model.modules():        # 新加的層從 0 開始，不打開就測不到它們會不會讓補白滲進來
        if isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.ones_(m.weight)
    model.eval()
    x = torch.zeros(2, 1, 64, 200)
    x[1, :, :, :width] = torch.rand(1, 64, width)
    steps = -(-width // 4)
    batched = model(x, torch.tensor([200, width]))[-1]
    assert batched.shape == (2, 16, 4, 50)
    alone = model(x[1:, :, :, :width], torch.tensor([width]))[-1]
    assert torch.allclose(batched[1:, :, :, :steps], alone, atol=1e-5)


def test_residual_and_dense_layers_start_as_identity_and_then_learn():
    deep, grown = line_model("deep"), line_model("resdense")
    missing = grown.load_state_dict(deep.state_dict(), strict=False)
    assert not missing.unexpected_keys
    assert {k.split(".")[1] for k in missing.missing_keys} == {"residual", "dense"}
    x = torch.rand(2, 1, 64, 80)
    assert torch.allclose(deep.eval()(x)[-1], grown.eval()(x)[-1], atol=1e-6)

    grown.train()
    optimizer = torch.optim.SGD(grown.parameters(), lr=0.1)
    for _ in range(2):              # 第一步先打開倍率，第二步起裡面的卷積才有梯度
        optimizer.zero_grad()
        grown(x)[-1].square().mean().backward()
        optimizer.step()
    for name, p in grown.patch_embed.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_shift_connects_neighbouring_windows_but_not_opposite_edges():
    def influence(shifted):
        torch.manual_seed(0)
        block = SwinBlock(8, (1, 4), 2, shifted, 2, 0, 0).eval()
        x = torch.rand(1, 1, 12, 8, requires_grad=True)
        block(x, torch.ones(1, 1, 12, dtype=torch.bool))[0, 0, 4].sum().backward()
        return set(x.grad[0, 0].abs().sum(-1).nonzero().flatten().tolist())

    assert influence(False) == {4, 5, 6, 7}
    assert influence(True) == {2, 3, 4, 5}
    torch.manual_seed(0)
    block = SwinBlock(8, (1, 4), 2, True, 2, 0, 0).eval()
    x = torch.rand(1, 1, 12, 8, requires_grad=True)
    block(x, torch.ones(1, 1, 12, dtype=torch.bool))[0, 0, 0].sum().backward()
    assert set(x.grad[0, 0].abs().sum(-1).nonzero().flatten().tolist()) == {0, 1}      # 不會看到最右邊


def test_grad_checkpoint_gives_identical_gradients():
    grads = []
    for flag in (False, True):
        torch.manual_seed(0)
        model = SwinBackbone(SwinConfig(windows=((4, 4),) * 2, merges=((2, 2),), drop_path=0, grad_checkpoint=flag, **SMALL))
        model(torch.ones(1, 3, 32, 32))[-1].square().sum().backward()
        grads.append(model.patch_embed.weight.grad)
    assert torch.allclose(*grads)


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        SwinConfig(embed_dim=10, num_heads=(3, 6, 12, 24))
    with pytest.raises(ValueError):
        SwinConfig(depths=(2, 2))
    with pytest.raises(ValueError, match="stem"):
        SwinConfig(stem="cnn")
    with pytest.raises(ValueError, match="patch_size"):
        SwinConfig(stem="conv", patch_size=2)
