"""手寫資料匯入與合成：用假資料，不連網路。"""

import io
import json
import random
import struct

import numpy as np
import pytest
from PIL import Image

import handwriting_data as hd


def png(value=0):
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), (value,) * 3).save(buffer, "PNG")
    return buffer.getvalue()


def gnt_record(char, w=6, h=5):
    return struct.pack("<I2sHH", 10 + w * h, char.encode("gbk"), w, h) + bytes(range(w * h))


def test_gnt_roundtrip_and_truncated_file(tmp_path):
    path = tmp_path / "a.gnt"
    path.write_bytes(gnt_record("你") + gnt_record("好"))
    items = list(hd.read_gnt(path))
    assert [c for c, _ in items] == ["你", "好"] and items[0][1].shape == (5, 6)
    path.write_bytes(gnt_record("你")[:-3])
    with pytest.raises(ValueError, match="gnt"):
        list(hd.read_gnt(path))


def test_import_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [{"image": {"bytes": png(), "path": None}, "text": t} for t in ("  hello \n world ", "", "你好")]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "x.parquet")
    records = hd.import_parquet([tmp_path / "x.parquet"], tmp_path / "out", "train", "iam")
    assert [r["text"] for r in records] == ["hello world", "你好"]
    assert json.loads((tmp_path / "out/train.json").read_text(encoding="utf-8")) == records
    assert (tmp_path / "out" / records[1]["image"]).exists()

    def files():
        yield tmp_path / "x.parquet"
        raise AssertionError("已經夠 limit 行，不該再下載下一個檔案")

    assert len(hd.import_parquet(files(), tmp_path / "few", "train", "iam", limit=2)) == 2


def test_interrupted_download_leaves_no_file(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        headers = {"Content-Length": "100"}

    monkeypatch.setattr(hd, "_get", lambda url: Response(b"short"))
    with pytest.raises(OSError, match="不完整"):
        hd._fetch("https://example.invalid/x", tmp_path / "x.parquet")
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def chars(tmp_path):
    folder = tmp_path / "chars"
    (folder / "字").mkdir(parents=True)
    for i in range(4):
        Image.new("L", (30, 30), i * 10).save(folder / f"我_{i}.png")
        Image.new("L", (30, 30), i * 10).save(folder / "字" / f"{i}.png")
    Image.new("L", (30, 30)).save(folder / "readme_1.png")
    return folder


def test_char_bank_splits_samples_and_ignores_other_files(chars):
    bank = hd.CharBank(chars)
    assert set(bank.samples["train"]) == {"我", "字"}
    assert not set(bank.samples["train"]["我"]) & set(bank.samples["val"]["我"])
    with pytest.raises(ValueError):
        hd.CharBank(chars.parent / "missing")


def test_missing_glyphs_are_removed_from_the_label_too(chars):
    image, label = hd.render_line("我X字缺", hd.CharBank(chars), "train", random.Random(0))
    assert label == "我字"
    pixels = np.asarray(image)
    rows = np.flatnonzero((pixels < 128).any(1))
    assert len(rows) / len(pixels) > 0.7      # 上下留白要跟整頁切行的結果一致
    assert hd.render_line("缺", hd.CharBank(chars), "train", random.Random(0)) is None


def test_synthesize_and_short_corpus(chars, tmp_path):
    corpus = tmp_path / "c.txt"
    texts = ["".join("我字"[n >> i & 1] for i in range(8)) for n in range(256)]
    corpus.write_text("\n".join(texts), encoding="utf-8")
    hd.synthesize(hd.CharBank(chars), [corpus], tmp_path / "out", 10, "chars")
    assert len(json.loads((tmp_path / "out/train.json").read_text(encoding="utf-8"))) == 10
    train, val = ({r["text"] for r in json.loads((tmp_path / f"out/{s}.json").read_text(encoding="utf-8"))}
                  for s in ("train", "val"))
    assert not train & val
    # manifest 也能當語料，並且可以限制成很短的字詞
    hd.synthesize(hd.MixedBank([hd.CharBank(chars)]), [tmp_path / "out/train.json"], tmp_path / "short", 10, "chars",
                  min_len=1, max_len=3)
    short = json.loads((tmp_path / "short/train.json").read_text(encoding="utf-8"))
    assert short and max(len(r["text"]) for r in short) <= 3
    corpus.write_text("我的字寫得很好看\n" * 30, encoding="utf-8")
    with pytest.raises(ValueError, match="太少"):
        hd.synthesize(hd.CharBank(chars), [corpus], tmp_path / "same", 10, "chars")
    corpus.write_text("短", encoding="utf-8")
    with pytest.raises(ValueError, match="太少"):
        hd.synthesize(hd.CharBank(chars), [corpus], tmp_path / "out2", 10, "chars")
