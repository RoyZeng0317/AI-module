"""同一來源的資料不能同時出現在訓練與驗證（資料洩漏）。"""
import json
import sys

import pytest
from PIL import Image

import pcb_dataset_prep as pcb
import region_refer
import typo_augment
from data_split import assign_groups, split_dataset


def test_groups_stay_together_and_every_part_gets_data():
    keys = [f"g{i % 10}" for i in range(200)]
    parts = assign_groups(keys, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    assert len(set(zip(keys, parts))) == 10
    assert parts.count("train") == 140 and set(parts) == {"train", "val", "test"}
    assert parts == assign_groups(keys, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    assert set(assign_groups(["big"] * 98 + ["a", "b"], {"train": 0.8, "val": 0.1, "test": 0.1})) == {"train", "val", "test"}
    with pytest.raises(ValueError, match="分不成"):
        assign_groups(["same"] * 50, {"train": 0.8, "val": 0.2})


def test_another_seed_holds_out_other_groups():
    sizes = [1200, 1199, 600, 499, 245, 240, 239, 238, 237, 128]
    keys = [i for i, n in enumerate(sizes) for _ in range(n)]
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    held = set()
    for seed in range(20):
        parts = assign_groups(keys, ratios, seed)
        assert 0.5 < parts.count("train") / len(keys) < 0.85
        held.add(frozenset(k for k, p in zip(keys, parts) if p == "val"))
    assert len(held) > 5


def test_rotated_phone_photo_keeps_correct_boxes(tmp_path):
    photo = Image.new("RGB", (200, 100))          # 直拍：看起來是 100x200
    exif = photo.getexif()
    exif[274] = 6
    for i in range(2):
        photo.save(tmp_path / f"p{i}.jpg", exif=exif)
        (tmp_path / f"p{i}.xml").write_text("<annotation><object><name>short</name><bndbox><xmin>10</xmin><ymin>150</ymin>"
                                            "<xmax>90</xmax><ymax>190</ymax></bndbox></object></annotation>", encoding="utf-8")
    pcb.prep_yolo(tmp_path, tmp_path, tmp_path / "out", val_ratio=0.5)
    label = next((tmp_path / "out" / "labels").rglob("*.txt")).read_text(encoding="utf-8")
    assert [float(v) for v in label.split()] == pytest.approx([0, 0.5, 0.85, 0.8, 0.2])
    assert pcb.prep(tmp_path, tmp_path, tmp_path / "crops") == {"short": 2}


def _pku(root, normalized=False):
    """每塊板子一張原圖＋擴增版；valid/test 放擴增版，而且跟 train 有同名檔案，和真實資料集一樣。"""
    for split in ("train", "valid", "test"):
        for kind in ("images", "labels"):
            (root / split / kind).mkdir(parents=True)
    for board in ("01", "04", "05", "06", "07", "08"):
        for k, name in enumerate(("Missing_hole", "Spurious_copper", "Spur")):
            for split, suffix in (("train", ""), ("train", "_1"), ("train", "_2"), ("valid", "_1"), ("test", "_1")):
                stem = f"{board}_{name}_01{suffix}"
                Image.new("RGB", (100, 80)).save(root / split / "images" / f"{stem}.jpg")
                line = f"{k} 0.2 0.25 0.2 0.25" if normalized else f"10 10 30 30 {k}"
                (root / split / "labels" / f"{stem}.txt").write_text(line, encoding="utf-8")
    (root / "train" / "images" / "train1").mkdir()
    Image.new("RGB", (100, 80)).save(root / "train" / "images" / "train1" / "01_Spur_01.jpg")


@pytest.mark.parametrize("normalized", [False, True])
def test_pku_is_resplit_by_board(tmp_path, monkeypatch, normalized):
    _pku(tmp_path / "pku", normalized)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--pku-dir", str(tmp_path / "pku"), "--yolo-out", str(out),
                                      "--val-ratio", "0.17", "--test-ratio", "0.17"])
    pcb.main()
    boards = {s: {p.stem.split("_")[1] for p in (out / "images" / s).iterdir()} for s in ("train", "val", "test")}
    assert all(boards.values()) and sum(map(len, boards.values())) == 6
    files = list((out / "images").rglob("*.jpg"))
    assert len(files) == 6 * 3 * 5              # 同名檔案沒有互相覆蓋，重複的 train1 沒有算進來
    for path in (out / "labels").rglob("*_Spurious_copper_*.txt"):
        assert [float(v) for v in path.read_text(encoding="utf-8").split()] == pytest.approx([5, 0.2, 0.25, 0.2, 0.25])
    with pytest.raises(FileExistsError):
        pcb.main()


def test_pku_rejects_labels_that_disagree_with_filenames(tmp_path):
    _pku(tmp_path)
    (tmp_path / "train" / "labels" / "01_Spur_01.txt").write_text("10 10 30 30 0", encoding="utf-8")
    with pytest.raises(ValueError, match="對不起來"):
        pcb._parse_pku(tmp_path)


def test_grouped_image_split_is_shared_by_all_classes(tmp_path):
    for name in ("short", "spur"):
        (tmp_path / "in" / name).mkdir(parents=True)
        for board in range(8):
            for i in range(5):
                (tmp_path / "in" / name / f"{board}__x_{i}.jpg").write_bytes(b"x")
    split_dataset(tmp_path / "in", tmp_path / "out", 0.5, 0.25, 0.25, group_regex="^(.+?)__")
    where = {(p.stem.split("__")[0], p.parts[-3]) for p in (tmp_path / "out").rglob("*.jpg")}
    assert len(where) == 8 and len({s for _, s in where}) == 3
    with pytest.raises(FileExistsError):          # 再切一次會跟舊的混在一起
        split_dataset(tmp_path / "in", tmp_path / "out", 0.5, 0.25, 0.25, group_regex="^(.+?)__")
    with pytest.raises(ValueError, match="不符合"):
        split_dataset(tmp_path / "in", tmp_path / "out2", 0.5, 0.25, 0.25, group_regex="board(.+)")


def test_typos_are_added_after_splitting(tmp_path, monkeypatch):
    rows = [{"prompt": f"問題編號{i}怎麼處理比較好", "reply": f"回答{i}"} for i in range(40)]
    source = tmp_path / "pairs.json"
    # 已經擴增過的資料：同一個回答配好幾種打錯的問題
    source.write_text(json.dumps(typo_augment.augment_pairs(rows, 2, 0.2), ensure_ascii=False), encoding="utf-8")
    before = source.read_bytes()
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(source), "--out", str(source), "--val-ratio", "0.25"])
    typo_augment.main()
    train, val = (json.loads((tmp_path / f"pairs_{n}.json").read_text(encoding="utf-8")) for n in ("train", "val"))
    assert len({r["reply"] for r in val}) == 10 and not {r["reply"] for r in train} & {r["reply"] for r in val}
    assert source.read_bytes() == before        # 原始資料沒被改掉
    assert all(r in json.loads(before) for r in val)


def test_same_sentence_with_other_punctuation_stays_together():
    rows = [{"prompt": p, "reply": str(i)} for i, p in enumerate(
        ["Ok, got it.", "ok got it", "好嗎？", "好嗎?", "？", "！", "a", "b", "c", "d"])]
    for seed in range(10):
        train, val = typo_augment.split_pairs(rows, 0.3, seed)
        assert len(train) + len(val) == 10
        for i in (0, 2):
            assert (rows[i] in val) == (rows[i + 1] in val)


def test_region_refer_keeps_a_scene_in_one_part(tmp_path, monkeypatch):
    data = region_refer.make_synthetic(tmp_path, n=20)
    pairs = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    assert len({p["scene"] for p in pairs}) == 20
    seen = {}
    real = region_refer.assign_groups

    def spy(keys, *args, **kwargs):
        seen["keys"], seen["parts"] = keys, real(keys, *args, **kwargs)
        return seen["parts"]

    class Stop(Exception):
        pass

    class Encoder:
        def to(self, device):
            return self

    def stop(*args):
        raise Stop

    monkeypatch.setattr(region_refer, "load_encoder", lambda d: (Encoder(), None, 8, "cpu"))
    monkeypatch.setattr(region_refer, "assign_groups", spy)
    monkeypatch.setattr(region_refer, "embed_texts", stop)
    with pytest.raises(Stop):
        region_refer.train(tmp_path, device="cpu")
    assert len(set(zip(seen["keys"], seen["parts"]))) == 20 and set(seen["parts"]) == {"train", "val"}

    for p in pairs:
        p.pop("scene")
    data.write_text("\n".join(json.dumps(p) for p in pairs), encoding="utf-8")
    with pytest.raises(ValueError, match="scene"):
        region_refer.train(tmp_path, device="cpu")
