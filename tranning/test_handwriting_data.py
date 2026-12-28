"""手寫資料匯入與合成：用假資料，不連網路。"""

import io
import json
import random
import struct
import tarfile
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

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
    train, val, test = ({r["text"] for r in json.loads((tmp_path / f"out/{s}.json").read_text(encoding="utf-8"))}
                        for s in ("train", "val", "test"))
    assert val and test and not (train & val or train & test or val & test)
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


@pytest.mark.parametrize("sep", ["/", "\\"])
def test_big5_names_in_zip(sep):
    # 「許功蓋」的第二個位元組是反斜線；Windows 的 zipfile 會把 filename 裡的反斜線換掉
    for char in "許功蓋我羅議蘇":
        info = zipfile.ZipInfo(f"data/1/{char}_0.png".encode("cp950").decode("cp437"))
        info.filename = info.filename.replace("\\", sep)
        assert hd._zip_name(info) == f"data/1/{char}_0.png"
    mac = zipfile.ZipInfo("字/我_0.png".encode().decode("cp437"))
    assert hd._zip_name(mac) == "字/我_0.png"


def test_copies_never_reach_two_splits(tmp_path):
    folder = tmp_path / "chars"
    folder.mkdir()
    for i in range(30):         # 每張圖有 3 份一樣的
        Image.new("L", (30, 30), i // 3).save(folder / f"我_{i}.png")
    with zipfile.ZipFile(folder / "more.zip", "w") as z:
        for i in range(10):
            z.write(folder / f"我_{i}.png", f"x/好_{i}.png")
    bank = hd.CharBank(folder)
    content = {split: [Image.open(p).getpixel((0, 0)) for p, in items["我"]] for split, items in bank.samples.items()}
    assert sorted(sum(content.values(), [])) == list(range(10))
    assert content["val"] == [8] and content["test"] == [9]
    assert sum(len(items["好"]) for items in bank.samples.values()) == 4
    assert bank("好", 40, "train", random.Random(0)) is not None


def test_gnt_is_split_by_writer_and_punctuation_stays_small(tmp_path):
    for writer in range(10):
        ink = [struct.pack("<I2sHH", 10 + w * h, c.encode("gbk"), w, h) + bytes(w * h)
               for c, w, h in (("我", 60, 60), ("好", 50, 60), (",", 9, 12), ("”", 12, 9))]
        (tmp_path / f"{writer:03d}.gnt").write_bytes(b"".join(ink))
    bank = hd.CharBank(gnt_dir=tmp_path)
    writers = {split: {item[0].name for item in items["我"]} for split, items in bank.samples.items()}
    assert writers["val"] == {"008.gnt"} and writers["test"] == {"009.gnt"} and len(writers["train"]) == 8
    comma, quote = (np.asarray(bank(c, 60, "train", random.Random(0))) for c in ",”")
    assert comma.shape == (60, 9) and (comma[:48] == 255).all()         # 在底部，沒有被放大成一個字
    assert quote.shape == (60, 12) and (quote[9:] == 255).all()
    for path in list(tmp_path.glob("*.gnt"))[2:]:
        path.unlink()
    with pytest.raises(ValueError, match="至少要有 3 個"):
        hd.CharBank(gnt_dir=tmp_path)


def test_official_test_writers_never_train_and_copies_in_zip_and_folder_match(tmp_path):
    for group, writers in (("train", range(5)), ("test", range(5, 9))):
        (tmp_path / group).mkdir()
        for writer in writers:
            (tmp_path / group / f"{writer}.gnt").write_bytes(gnt_record("我"))
    samples = hd.CharBank(gnt_dir=tmp_path).samples
    writers = {split: {item[0].stem for item in items["我"]} for split, items in samples.items()}
    assert writers == {"train": set("01234"), "val": {"5", "7"}, "test": {"6", "8"}}

    folder = tmp_path / "chars"
    folder.mkdir()
    for i in range(10):
        Image.new("L", (30, 30), i).save(folder / f"我_{i}.png")
    with zipfile.ZipFile(folder / "all.zip", "w") as z:
        for i in range(10):
            z.write(folder / f"我_{i}.png", f"我_{i}.png")
    assert sum(len(items["我"]) for items in hd.CharBank(folder).samples.values()) == 10


def test_transparent_background_is_paper(tmp_path):
    image = Image.new("RGBA", (40, 40))
    ImageDraw.Draw(image).line((5, 5, 35, 35), fill=(0, 0, 0, 255), width=3)
    image.save(tmp_path / "我_0.png")
    assert np.asarray(hd.CharBank(tmp_path)("我", 60, "train", random.Random(0))).mean() > 150


def test_broken_hwdb1_download_is_not_kept(tmp_path, monkeypatch):
    def fetch(url, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"<html>")
        return target

    monkeypatch.setattr(hd, "_fetch", fetch)
    with pytest.raises(OSError, match="不是 zip"):
        hd.download_hwdb1(tmp_path)
    assert not list(tmp_path.rglob("*.zip"))


def test_thin_strokes_stay_visible_and_blank_images_are_skipped(tmp_path):
    thin = Image.new("L", (300, 300), 255)
    ImageDraw.Draw(thin).line((60, 60, 240, 240), fill=0)
    thin.save(tmp_path / "我_0.png")
    Image.new("L", (300, 300), 255).save(tmp_path / "空_0.png")
    Image.new("L", (300, 300), 255).save(tmp_path / "馬_0.png")
    for i in range(1, 12):
        thin.rotate(i).point(lambda v: 255 * (v > 0)).save(tmp_path / f"馬_{i}.png")
    bank = hd.CharBank(tmp_path)
    assert np.asarray(bank("我", 60, "train", random.Random(0))).min() < 100
    assert all(bank("馬", 60, "train", random.Random(i)) is not None for i in range(30))
    assert bank("空", 60, "train", random.Random(0)) is None
    assert hd.render_line("空我", bank, "train", random.Random(0))[1] == "我"


def test_rare_characters_are_topped_up_and_punctuation_is_half_width(tmp_path):
    folder = tmp_path / "chars"
    folder.mkdir()
    for char in "甲乙丙丁戊己庚辛罕無":
        for i in range(3):
            Image.new("L", (30, 30), i).save(folder / f"{char}_{i}.png")
    corpus = tmp_path / "c.txt"
    rng = random.Random(0)
    lines = ["".join(rng.choices("甲乙丙丁戊己庚辛", k=8)) for _ in range(300)] + ["甲乙罕丙丁戊己庚"]
    corpus.write_text("\n".join([*lines, r"{\displaystyle 甲乙丙丁}", "== 甲乙丙丁戊己 =="]), encoding="utf-8")
    assert not any(set("{=") & set(line) for line in hd.corpus_lines(corpus))
    hd.synthesize(hd.MixedBank([hd.CharBank(folder)]), [corpus], tmp_path / "out", 20, "chars", min_count=5)
    text = "".join(r["text"] for r in json.loads((tmp_path / "out/train.json").read_text(encoding="utf-8")))
    assert text.count("罕") >= 5 and "無" not in text        # 語料沒用到的字不補
    corpus.write_text("\n".join(f"第{i}句，你好（嗎）？「好」" for i in range(20)), encoding="utf-8")
    assert "第0句,你好(嗎)?「好」" in "".join(hd.corpus_lines(corpus))


def test_command_accepts_either_source_and_explains_broken_files(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join("".join(random.Random(i).choices("我好", k=9)) for i in range(200)), encoding="utf-8")

    def run(*options):
        monkeypatch.setattr("sys.argv", ["x", "--synth", "10", "--corpus", str(corpus), "--out", str(tmp_path / "out"),
                                         *map(str, options)])
        hd.main()

    for writer in range(3):
        (tmp_path / f"{writer}.gnt").write_bytes(b"".join(
            struct.pack("<I2sHH", 3610, c.encode("gbk"), 60, 60) + bytes(3600) for c in "我好"))
    run("--gnt-dir", tmp_path)
    assert json.loads((tmp_path / "out/test.json").read_text(encoding="utf-8"))
    (tmp_path / "bad.zip").write_bytes(b"PK")
    with pytest.raises(ValueError, match="不是完整的 zip"):
        run("--chars-dir", tmp_path / "bad.zip")
    with pytest.raises(SystemExit):
        run("--gnt-dir", tmp_path, "--font", "x.ttf")
    (tmp_path / "big5.txt").write_bytes("我好".encode("big5") * 20)
    with pytest.raises(ValueError, match="big5.txt 不是 UTF-8"):
        hd.corpus_lines(tmp_path / "big5.txt")
    with pytest.raises(ValueError, match="一行都沒有"):
        hd.synthesize(lambda *args: None, [corpus], tmp_path / "none", 5, "chars")


# ---------------------------------------------------------------- 算式
@pytest.mark.parametrize("latex, text", [
    (r"\alpha=\sqrt{LC}", "α=√(LC)"), (r"10^{4}", "10^4"), (r"x^{-1}", "x^(-1)"), (r"\sqrt{2}", "√2"),
    (r"\omega_{0}\le5\mu F", "ω_0≤5μF"), (r"R=200\Omega", "R=200Ω"), (r"f^{\prime}(x)", "f'(x)"),
    (r"1,\cdot\cdot\cdot,n", "1,...,n"), (r"{a}+b", "a+b"), (r"x^2y", "x^2y"),
])
def test_single_row_math_becomes_plain_text(latex, text):
    assert hd.linear_math(latex) == text


@pytest.mark.parametrize("latex", [
    r"\frac{1}{2}", r"\sum_{i}x", r"lim_{x}y", r"\hat{x}", r"e^{x^{2}}", r"{2^{7}}^{9}", r"\sqrt[3]{x}", r"a\unknown", "", "x^", "x^{2",
    r"\sqrt", "{a", "a}b", r"x_{abcdefgh}", r"\begin{matrix}a\end{matrix}",
])
def test_math_that_is_not_one_row_is_dropped(latex):
    assert hd.linear_math(latex) is None


def ink(latex, *strokes):
    traces = "".join(f"<trace>{s}</trace>" for s in strokes)
    label = latex.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="label">?</annotation>'
            f'<annotation type="normalizedLabel">{label}</annotation>{traces}</ink>').encode()


def test_mathwriting_is_split_drawn_and_kept_apart(tmp_path):
    line, dot = "0 0 0,50 40 1,100 0 2", "120 20 5"
    files = {"train/a": ink("x=1", line, dot), "train/b": ink(r"\le2", line), "train/c": ink(r"\frac{1}{2}", line),
             "train/d": ink(r"y\rightarrow z", line), "train/e": ink("a<b", dot), "valid/f": ink(r"y\to z", line),
             "test/g": ink("a<b", line), "symbols/h": ink("ab", line), "synthetic/i": ink("ab", line)}
    with tarfile.open(tmp_path / "m.tgz", "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"mathwriting-2024/{name}.inkml")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    hd.import_mathwriting(tmp_path / "m.tgz", tmp_path / "out")
    texts = {}
    for split in ("train", "val", "test"):
        rows = json.loads((tmp_path / "out" / f"{split}.json").read_text(encoding="utf-8"))
        texts[split] = [r["text"] for r in rows]
        for r in rows:
            image = np.array(Image.open(tmp_path / "out" / r["image"]))
            assert image.shape[0] == 96 and image.min() < 100 and (image[:, [0, -1]] == 255).all()
    # d 跟驗證集是同一條（寫法不同的箭頭），e 只有一個點畫不出字
    assert texts == {"train": ["x=1", "≤2"], "val": ["y→z"], "test": ["a<b"]}
