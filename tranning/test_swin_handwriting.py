"""手寫辨識：切行、CTC 解碼、訓練／接續流程（合成圖，不代表手寫準確度）。"""

import json

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

import swin_handwriting as sh

RNG = np.random.default_rng(0)


def page(rows=4, height=36, gap=30):
    """每行是一排像字的空心方框，第三行只有一條短橫（模擬「一」）。"""
    image = np.full((rows * (height + gap) + 80, 700), 255, np.uint8)
    for r in range(rows):
        y = 40 + r * (height + gap)
        if r == 2:
            cv2.line(image, (60, y + height // 2), (60 + height, y + height // 2), 0, 3)
            continue
        for x in range(60, 560, height + 8):
            cv2.rectangle(image, (x, y), (x + height - 4, y + height), 0, 3)
            cv2.line(image, (x, y + height // 2), (x + height - 4, y + height // 2), 0, 2)
    return image


def ruled():
    image = page()
    image[20::33] = image[21::33] = 120      # 有些橫線直接穿過字的中間
    image[:, 30::90] = 120
    return image


@pytest.mark.parametrize("make", [
    page, ruled,
    lambda: 255 - page(),
    lambda: (255 - (255 - page()) * 0.2).astype(np.uint8),
    lambda: (page() * np.linspace(0.35, 1, 700)).astype(np.uint8),
    lambda: np.clip(page() * 0.8 + RNG.normal(0, 15, page().shape), 0, 255).astype(np.uint8),
    lambda: sh._rotate(page(), 6, 255),
    lambda: cv2.resize(page(), None, fx=6, fy=6),
], ids=["clean", "grid-paper", "white-on-black", "faint", "shadow", "noise", "rotated", "12mp"])
def test_segment_lines_finds_every_line_in_order(make):
    _, boxes = sh.segment_lines(make())
    assert len(boxes) == 4
    assert [b[1] for b in boxes] == sorted(b[1] for b in boxes)


def test_descenders_do_not_become_a_line_of_their_own():
    image = page(rows=2, gap=70)
    for x in range(80, 500, 90):          # 像 g、y 的尾巴：離本行有一段距離的短筆畫
        image[92:100, x:x + 8] = 0
    assert len(sh.segment_lines(image)[1]) == 2


def test_lines_joined_by_touching_strokes_are_split():
    image = page(rows=2, gap=12)
    image[70:95, 100:103] = 0           # 一筆長豎把兩行連起來
    assert len(sh.segment_lines(image)[1]) == 2


@pytest.mark.parametrize("image", [
    np.full((400, 300), 255, np.uint8), np.zeros((400, 300), np.uint8),
    np.clip(RNG.normal(230, 6, (400, 300)), 0, 255).astype(np.uint8),
], ids=["white", "black", "noisy"])
def test_blank_page_has_no_lines(image):
    assert sh.segment_lines(image)[1] == []


def test_join_lines_for_chinese_and_english():
    assert sh.join_lines(["今天天氣", "很好", "", "hello wor-", "ld again", "ok"]) == "今天天氣很好hello world again ok"


def test_decode_collapses_repeats_and_lists_alternatives():
    ids = [1, 1, 0, 1, 2, 0]
    probs = torch.full((6, 4), 0.05)
    for t, i in enumerate(ids):
        probs[t, i] = 0.8
    probs[4, 3] = 0.15
    chars = sh.decode((probs / probs.sum(1, keepdim=True)).log(), ["a", "b", "c"])
    assert "".join(c["char"] for c in chars) == "aab"
    assert chars[2]["alternatives"][0][0] == "c"
    assert all(option[0] != c["char"] for c in chars for option in c["alternatives"])


def test_needed_steps_counts_repeats():
    assert sh.needed_steps("hello") == 6 and sh.needed_steps("媽媽") == 3


def test_long_line_is_not_squeezed_when_reading():
    line = np.full((40, 3000), 255, np.uint8)
    assert sh.normalize_line(line).shape == (64, sh.MAX_WIDTH)
    assert sh.normalize_line(line, sh.READ_MAX_WIDTH).shape == (64, 4800)


def test_transparent_png_is_read_as_white_paper(tmp_path):
    image = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    image.putpixel((10, 10), (0, 0, 0, 255))
    image.save(tmp_path / "a.png")
    gray = sh.load_gray(tmp_path / "a.png")
    assert gray[0, 0] == 255 and gray[10, 10] == 0


@pytest.fixture
def manifest(tmp_path):
    def write(name, texts, width=200):
        rows = []
        for i, text in enumerate(texts):
            image = np.full((40, width), 255, np.uint8)
            for k, char in enumerate(text):
                cv2.circle(image, (15 + k * 25, 20), 5 + ord(char) % 7, 0, 2)
            Image.fromarray(image).save(tmp_path / f"{name}{i}.png")
            rows.append({"image": f"{name}{i}.png", "text": text, "source": name})
        (tmp_path / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return tmp_path / f"{name}.json"
    return write


OPTIONS = dict(preset="tiny", batch_size=4, budget=4000, device="cpu")


@pytest.mark.parametrize("stem", ["patch", "conv"])
def test_train_resume_init_and_read(manifest, tmp_path, monkeypatch, stem):
    first, val = manifest("zh", ["你好", "我們", "你們"]), manifest("en", ["ab", "你x"])
    out = tmp_path / "out"

    real_save, calls = sh._save, []

    def crash_after_first_epoch(path, data):
        real_save(path, data)
        calls.append(path.name)
        if path.name == "last.pt" and calls.count("last.pt") == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(sh, "_save", crash_after_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        sh.train([first], [val], out, epochs=2, mix=1.0, stem=stem, **OPTIONS)
    history = sh.train([], [], out, resume=True, device="cpu")
    assert [h["epoch"] for h in history] == [1, 2]
    assert history[0]["by_source"].keys() == {"en"}
    assert sh.load(out, "cpu")[0].backbone.cfg.stem == stem      # 接續後仍是同一種前端

    monkeypatch.setattr(sh, "_save", real_save)
    second = manifest("more", ["好x", "abc"])
    sh.train([second], [val], tmp_path / "out2", epochs=1, init_from=out / "best_model.pt", stem=stem, **OPTIONS)
    with pytest.raises(ValueError, match="架構不同"):
        sh.train([second], [val], tmp_path / "out3", epochs=1, init_from=out / "best_model.pt",
                 stem="conv" if stem == "patch" else "patch", **OPTIONS)

    result = sh.read_page(page(), tmp_path / "out2", device="cpu")
    assert set(result) == {"text", "lines"}
    assert sh.read_page(np.full((200, 200), 255, np.uint8), tmp_path / "out2", device="cpu") == {"text": "", "lines": []}


def test_init_from_keeps_known_characters_when_charset_changes(tmp_path):
    cfg = sh.SwinConfig(**sh.PRESETS["tiny"], **sh.LINE_LAYOUT)
    old, new = sh.SwinLineRecognizer(2, cfg), sh.SwinLineRecognizer(3, cfg)
    torch.save({"model": old.state_dict(), "config": sh.asdict(cfg), "charset": ["b", "c"]}, tmp_path / "m.pt")
    sh.load_partial(new, ["a", "b", "c"], tmp_path / "m.pt")
    assert torch.equal(new.head.weight[2], old.head.weight[1]) and torch.equal(new.head.weight[0], old.head.weight[0])


def test_unusable_training_data_is_reported(manifest, tmp_path):
    ok = manifest("ok", ["ab"])
    with pytest.raises(ValueError, match="沒有可以訓練"):
        sh.train([manifest("long", ["a" * 200])], [ok], tmp_path / "o", epochs=1, **OPTIONS)
    with pytest.raises(ValueError, match="沒有文字"):
        sh.load_manifests([manifest("empty", [""])])
    (tmp_path / "none.json").write_text("[]")
    with pytest.raises(ValueError, match="空的"):
        sh.load_manifests([tmp_path / "none.json"])
    with pytest.raises(FileNotFoundError, match="--train"):
        sh.load(tmp_path / "nothing")


def test_batches_respect_budget_and_cover_everything():
    records = [{"width": int(w)} for w in RNG.integers(20, 1600, 300)]
    batches = list(sh.WidthBatches(records, 16, 6000, True, mix=0.5))
    assert sorted(i for b in batches for i, _ in b) == list(range(300))
    for batch in batches:
        widths = [records[i]["width"] + (16 + records[j]["width"] if j is not None else 0) for i, j in batch]
        assert max(widths) <= sh.MAX_WIDTH and max(widths) * len(batch) <= 6000


def test_seen_text_finds_same_passage_with_different_line_breaks():
    seen = sh.SeenText(["读书时间少，对上级规定的读书不很认同", "The quick brown fox jumps over the lazy dog"])
    assert "工作忙，读书时间少，对上级规定的" in seen
    assert "quick BROWN fox  jumps over the hill" in seen
    assert "规定的读书" in seen                      # 短行比對整行內容
    assert "今天的天气非常好我们去看书" not in seen
    assert "the quick brown cat" not in seen
    assert "abc" not in sh.SeenText([])


def test_training_drops_lines_that_appear_in_val_or_test(manifest, tmp_path, capsys):
    folder = tmp_path / "test.json"
    train = manifest("zh", ["你好", "A b", "我們"])
    val = manifest("val", ["你 好", "天"])
    folder.write_text(json.dumps([{"image": "none.png", "text": "ab"}]), encoding="utf-8")
    history = sh.train([train], [val], tmp_path / "out", epochs=1, **OPTIONS)
    assert "移除 2/3 行" in capsys.readouterr().out
    assert json.loads((tmp_path / "out/train_texts.json").read_text(encoding="utf-8")) == ["我們"]
    assert history[0]["by_seen"]["val"]["unseen"]["lines"] == 2 and "seen" not in history[0]["by_seen"]["val"]
    with pytest.raises(ValueError, match="沒有資料可以訓練"):
        sh.train([val], [val], tmp_path / "out2", epochs=1, **OPTIONS)


def test_seen_and_unseen_errors_add_up(manifest):
    records = sh.load_manifests([manifest("mix", ["你好", "天地人"])])
    model = sh.SwinLineRecognizer(2, sh.SwinConfig(**sh.PRESETS["tiny"], **sh.LINE_LAYOUT))
    result = sh.evaluate(model, records, ["你", "好"], 2, 4000, "cpu", sh.SeenText(["你好"]))
    groups = result["by_seen"]["mix"]
    assert groups["seen"]["lines"] == groups["unseen"]["lines"] == 1
    assert result["by_source"]["mix"] == pytest.approx((groups["seen"]["cer"] * 2 + groups["unseen"]["cer"] * 3) / 5)
    assert "沒看過" in sh.describe(result)
