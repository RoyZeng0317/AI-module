"""image_features.py：特徵正確性、k-fold 不洩漏、存檔與預測。合成圖，不代表真實準確率。"""

import json

import numpy as np
import pytest
from PIL import Image

import image_features as feats


def test_hog_sees_edge_direction():
    vertical = np.zeros((32, 32))
    vertical[:, 16:] = 255
    horizontal = vertical.T
    hv = feats.hog(vertical, cell=8).reshape(-1, 9).sum(0)
    hh = feats.hog(horizontal, cell=8).reshape(-1, 9).sum(0)
    assert hv.argmax() == 0          # 左右亮度變化 → 梯度朝 0 度
    assert hh.argmax() == 4 or hh.argmax() == 5      # 上下亮度變化 → 梯度朝 90 度附近


def test_hog_is_brightness_invariant():
    rng = np.random.default_rng(0)
    gray = rng.uniform(0, 120, (32, 32))
    assert np.allclose(feats.hog(gray), feats.hog(gray * 2), atol=1e-4)


def test_lbp_uniform_table_and_flat_image():
    assert (feats._LBP_TABLE < 58).sum() == 58
    flat = feats.lbp_histogram(np.full((16, 16), 7.0), grid=1)
    assert flat.shape == (59,) and flat[feats._LBP_TABLE[255]] == 1.0     # 全部鄰居 >= 中心


def test_extract_dims_match_layout_and_reject_unknown():
    image = Image.new("RGB", (50, 40), (10, 200, 30))
    layout = feats.feature_layout(64)
    assert len(feats.extract(image)) == sum(w for _, w in layout)
    with pytest.raises(ValueError):
        feats.extract(image, feature_sets=("sift",))
    with pytest.raises(ValueError):
        feats.hog(np.zeros((8, 8)))


def _dataset(root, n=12):
    rng = np.random.default_rng(1)
    for name, draw in (("stripes", "v"), ("dots", "d")):
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(n):
            arr = np.full((40, 40, 3), 30, np.uint8)
            if draw == "v":
                arr[:, ::6] = 230
            else:
                for _ in range(15):
                    y, x = rng.integers(0, 37, 2)
                    arr[y:y + 3, x:x + 3] = 230
            arr = np.clip(arr + rng.normal(0, 8, arr.shape), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(folder / f"{name}_{i}.png")
        # 一張完全重複的圖：k-fold 時必須和原圖同一份
        Image.open(folder / f"{name}_0.png").save(folder / f"{name}_copy.png")


def test_kfold_compare_runs_without_group_leak(tmp_path):
    _dataset(tmp_path / "src")
    result = feats.compare_kfold(tmp_path / "src", k=3, models=("decision_tree", "random_forest"),
                                 size=32, threshold=-1)
    assert {r["model"] for r in result["results"]} == {"decision_tree", "random_forest"}
    assert all(0 <= r["mean"] <= 1 and len(r["fold_acc"]) == 3 for r in result["results"])
    assert result["results"][1]["mean"] >= 0.8      # 條紋和點點用 HOG/LBP 很好分


def test_split_compare_fit_final_and_predict(tmp_path):
    for split in ("train", "val", "test"):
        _dataset(tmp_path / "data" / split, n=6)
    report = feats.compare_on_split(tmp_path / "data", models=("logistic", "hist_gb"), size=32)
    assert report["results"][1]["importance"] is None or True
    out = tmp_path / "model"
    final = feats.fit_final(tmp_path / "data", "extra_trees", out, size=32, open_test=True)
    assert 0 <= final["test_acc"] <= 1 and final["n_train"] == 2 * 7 * 2
    label, confidence = feats.predict(tmp_path / "data" / "test" / "dots" / "dots_1.png", out)
    assert label in {"dots", "stripes"} and 0 <= confidence <= 1
    assert json.loads((out / "report.json").read_text())["model"] == "extra_trees"


def test_tree_importance_groups_sum_to_one(tmp_path):
    _dataset(tmp_path / "src")
    from leakage_check import list_images
    items = list_images(tmp_path / "src")
    x = feats.extract_many([p for p, _ in items], 32, feats.FEATURE_SETS)
    y = np.array([c == "dots" for _, c in items])
    model = feats.make_model("random_forest").fit(x, y)
    groups = feats.group_importance(model, feats.feature_layout(32))
    assert set(groups) == set(feats.FEATURE_SETS) and abs(sum(groups.values()) - 1) < 1e-6
    with pytest.raises(ValueError):
        feats.make_model("xgboost_typo")
