"""Swin 偵測：資料讀取、目標分配、解碼與訓練流程（小型合成圖，不代表真實準確度）。"""

import numpy as np
import pytest
import torch
import yaml
from PIL import Image, ImageDraw

import swin_detect as sd


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 8), ("val", 4)):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        for i in range(n):
            image = Image.new("RGB", (120, 80), "white")
            x, y = rng.integers(5, 60), rng.integers(5, 30)
            ImageDraw.Draw(image).rectangle([x, y, x + 40, y + 40], fill="red")
            image.save(tmp_path / "images" / split / f"{i}.png")
            (tmp_path / "labels" / split / f"{i}.txt").write_text(f"0 {(x + 20) / 120} {(y + 20) / 80} {40 / 120} 0.5\n", encoding="utf-8")
    path = tmp_path / "data.yaml"
    path.write_text(yaml.dump({"path": "C:/Users/someone/else", "train": "images/train", "val": "images/val",
                               "names": {0: "box", 1: "other"}}), encoding="utf-8")
    return path


@pytest.mark.parametrize("stem", ["patch", "conv"])
def test_train_save_and_detect(dataset, tmp_path, stem):
    history = sd.train(dataset, tmp_path / "out", stem=stem, img_size=64, epochs=1, batch_size=4, device="cpu")
    assert np.isfinite(history[0]["train_loss"])
    found = sd.detect(tmp_path / "images/val/0.png", tmp_path / "out", conf=0.0)
    assert found and all(0 <= d["box"][0] <= d["box"][2] <= 120 and 0 <= d["box"][1] <= d["box"][3] <= 80 for d in found)


def grid():
    points, levels = [], []
    for i, s in enumerate(sd.STRIDES):
        n = 256 // s
        ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        points.append((torch.stack([xs, ys], -1).reshape(-1, 2) + 0.5) * s)
        levels.append(torch.full((n * n,), i))
    return torch.cat(points), torch.cat(levels)


def test_every_object_gets_a_target_even_tiny_ones():
    boxes = torch.tensor([[10.0, 10, 12, 11], [50, 50, 130, 120], [0, 0, 256, 256]])
    target, _ = sd.assign_targets(*grid(), boxes, torch.tensor([0, 1, 2]))
    assert {0, 1, 2} <= set(target.tolist())


def test_image_without_objects_has_finite_loss():
    model = sd.SwinDetector(2, sd.SwinConfig(**sd.PRESETS["tiny"]))
    loss = sd.detection_loss(model(torch.zeros(1, 3, 64, 64)), [torch.zeros(0, 4)], [torch.zeros(0, dtype=torch.long)])
    loss.backward()
    assert torch.isfinite(loss)


def test_perfect_and_duplicate_predictions_map():
    box = torch.tensor([[0.0, 0, 10, 10]])
    truth = [(box, torch.tensor([0]))]
    perfect = {"boxes": box, "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}
    assert sd.mean_ap50([perfect], truth, 2) == 1.0
    wrong_first = {"boxes": torch.cat([box + 50, box]), "scores": torch.tensor([0.9, 0.5]), "labels": torch.tensor([0, 0])}
    assert sd.mean_ap50([wrong_first], truth, 2) == 0.5
    nothing = {"boxes": box[:0], "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)}
    assert sd.mean_ap50([nothing], truth, 2) == 0.0


@pytest.mark.parametrize("line", ["0 0.5 0.5", "7 0.5 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1", "abc"])
def test_broken_labels_are_reported_with_file_name(dataset, line):
    label = dataset.parent / "labels/train/3.txt"
    label.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="3.txt"):
        sd.train(dataset, dataset.parent / "out", img_size=64, epochs=1, device="cpu")


def test_missing_checkpoint_and_bad_size(dataset, tmp_path):
    with pytest.raises(FileNotFoundError, match="--train"):
        sd.detect("x.png", tmp_path / "none")
    with pytest.raises(ValueError, match="32"):
        sd.train(dataset, tmp_path, img_size=100)


def test_same_object_is_not_reported_as_two_classes(tmp_path, monkeypatch):
    Image.new("RGB", (64, 64)).save(tmp_path / "a.png")
    model = sd.SwinDetector(2, sd.SwinConfig(**sd.PRESETS["tiny"])).eval()
    boxes = torch.tensor([[0.0, 0, 30, 30], [0, 0, 30, 30], [20, 20, 60, 60]])
    monkeypatch.setattr(sd, "decode", lambda *a: [{"boxes": boxes, "scores": torch.tensor([0.5, 0.9, 0.6]),
                                                   "labels": torch.tensor([0, 1, 0])}])
    found = sd.detect(tmp_path / "a.png", loaded=(model, ["a", "b"], 64))
    assert [(d["label"], d["confidence"]) for d in found] == [("b", 0.9), ("a", 0.6)]


def test_object_smaller_than_one_grid_cell_can_be_learned():
    """(8,8)~(11,11) 裡沒有任何格點（最近的是 (12,12)），框仍要能學到、分數也不能被壓到 0。"""
    torch.manual_seed(0)
    model = sd.SwinDetector(1, sd.SwinConfig(**sd.PRESETS["tiny"]))
    image = torch.ones(1, 3, 64, 64)
    image[:, :, 8:11, 8:11] = -1
    box, label = [torch.tensor([[8.0, 8, 11, 11]])], [torch.tensor([0])]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(80):
        optimizer.zero_grad()
        sd.detection_loss(model(image), box, label).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    found = sd.decode(model.eval()(image), conf=0.3)[0]
    assert len(found["boxes"]) and sd.box_iou(found["boxes"][:1], box[0]).item() > 0.5


def test_yolo_dataset_variants(dataset, tmp_path):
    """清單、.txt、沒有 images 資料夾、記事本 BOM 都是常見放法。"""
    label = tmp_path / "labels/train/0.txt"
    label.write_text(label.read_text(encoding="utf-8"), encoding="utf-8-sig")
    (tmp_path / "list.txt").write_text("images/val/0.png\nimages/val/1.png\n", encoding="utf-8-sig")
    assert len(sd.list_images(tmp_path, ["images/train", "list.txt"])) == 10
    assert len(sd.read_labels(tmp_path / "images/train/0.png", 2)) == 1
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "a.txt").write_text("1 0.5 0.5 0.2 0.2", encoding="utf-8")
    assert sd.read_labels(flat / "a.png", 2)[0, 0] == 1
    (tmp_path / "list.txt").write_text("gone.png", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="gone.png"):
        sd.list_images(tmp_path, "list.txt")
    (tmp_path / "bad.yaml").write_text("train: images/train\nnames: [a]", encoding="utf-8")
    with pytest.raises(ValueError, match="val"):
        sd.read_data_yaml(tmp_path / "bad.yaml")


def test_existing_detector_is_never_overwritten_silently(dataset, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out/best_model.pt").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="--overwrite"):
        sd.train(dataset, tmp_path / "out", img_size=64, epochs=1, device="cpu")
    assert (tmp_path / "out/best_model.pt").read_bytes() == b"x"


def test_transparent_16_bit_and_truncated_images(tmp_path):
    Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    assert np.array(sd.open_image(tmp_path / "clear.png").convert("RGB")).min() == 255
    Image.fromarray(np.linspace(0, 60000, 1600).reshape(40, 40).astype(np.uint16)).save(tmp_path / "deep.png")
    assert np.array(sd.open_image(tmp_path / "deep.png").convert("RGB")).std() > 50
    Image.effect_noise((200, 200), 50).save(tmp_path / "whole.jpg")
    (tmp_path / "cut.jpg").write_bytes((tmp_path / "whole.jpg").read_bytes()[:3000])
    with pytest.raises(ValueError, match="不完整"):
        sd.open_image(tmp_path / "cut.jpg")
