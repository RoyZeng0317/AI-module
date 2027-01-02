"""手寫辨識：切行、CTC 解碼、訓練／接續流程（合成圖，不代表手寫準確度）。"""

import json
from dataclasses import asdict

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


def test_resdense_starts_from_a_deep_model_without_losing_anything(manifest, tmp_path):
    first, val = manifest("zh", ["你好", "我們"]), manifest("en", ["ab"])
    sh.train([first], [val], tmp_path / "deep", epochs=1, stem="deep", **OPTIONS)
    old, charset = sh.load(tmp_path / "deep", "cpu")[:2]
    new = sh.SwinLineRecognizer(len(charset) + 1, sh.model_config("tiny", "resdense"))
    sh.load_partial(new, [*charset, "Ω"], tmp_path / "deep" / "best_model.pt")
    x, widths = torch.rand(1, 1, 64, 120), torch.tensor([120])
    old_logits, new_logits = (m.eval().head(m.neck(m.backbone(x, widths)[-1].flatten(1, 2).transpose(1, 2)))
                              for m in (old, new))
    assert torch.allclose(old_logits, new_logits[..., :-1], atol=1e-5)
    with pytest.raises(ValueError, match="架構不同"):        # 反過來會丟掉學過的層
        torch.save({**torch.load(tmp_path / "deep" / "best_model.pt"), "config": asdict(new.backbone.cfg)}, tmp_path / "r.pt")
        sh.load_partial(old, charset, tmp_path / "r.pt")


@pytest.mark.parametrize("stem", ["patch", "conv", "deep", "resdense"])
def test_train_resume_init_and_read(manifest, tmp_path, monkeypatch, stem):
    first, val = manifest("zh", ["你好", "我們", "你們"]), manifest("en", ["ab", "你x"])
    out = tmp_path / "out"

    real_save, calls = sh._save, []

    def crash_after_first_epoch(path, data):
        real_save(path, data)
        if path.name == "last.pt" and data["history"] and not calls:
            calls.append(path.name)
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
    assert set(result) == {"text", "rotation", "confidence", "lines"}
    assert sh.read_page(np.full((200, 200), 255, np.uint8), tmp_path / "out2", device="cpu") ["text"] == ""


@pytest.mark.parametrize("stop", ["mid-epoch", "validation"])
def test_shutdown_inside_an_epoch_only_loses_the_last_steps(manifest, tmp_path, monkeypatch, capsys, stop):
    first, val = manifest("zh", ["你好", "我們", "你們", "好我", "們你", "們好"]), manifest("en", ["ab"])
    out, options = tmp_path / "out", {**OPTIONS, "batch_size": 1, "mix": 0.0}
    real_save, real_evaluate, steps = sh._save, sh.evaluate, []

    def shutdown(*args):
        raise KeyboardInterrupt

    def save(path, data):
        real_save(path, data)
        steps.append(data.get("step"))
        if stop == "mid-epoch" and steps == [1, 2]:
            shutdown()

    monkeypatch.setattr(sh, "_save", save)
    if stop == "validation":
        monkeypatch.setattr(sh, "evaluate", shutdown)
    with pytest.raises(KeyboardInterrupt):
        sh.train([first], [val], out, epochs=2, save_every=0, **options)
    monkeypatch.setattr(sh, "evaluate", real_evaluate)
    before = steps[-1]
    steps.clear()
    history = sh.train([], [], out, resume=True, device="cpu", save_every=0)
    assert [h["epoch"] for h in history] == [1, 2] and all(h["train_loss"] > 0 for h in history)
    assert f"第 {before} 步接續" in capsys.readouterr().out
    assert before == (2 if stop == "mid-epoch" else 6)
    assert steps[:7 - before] == [*range(before + 1, 7), 6]          # 只跑剩下的步數，沒有從頭來
    assert torch.load(out / "last.pt", weights_only=True)["scheduler"]["last_epoch"] == 12


def test_init_from_keeps_known_characters_when_charset_changes(tmp_path):
    cfg = sh.SwinConfig(**sh.PRESETS["tiny"], **sh.LINE_LAYOUT)
    old, new = sh.SwinLineRecognizer(2, cfg), sh.SwinLineRecognizer(3, cfg)
    cfg = sh.replace(cfg, grad_checkpoint=True)          # 只是省顯存的選項，不該擋下續訓
    torch.save({"model": old.state_dict(), "config": sh.asdict(cfg), "charset": ["b", "c"]}, tmp_path / "m.pt")
    sh.load_partial(new, ["a", "b", "c"], tmp_path / "m.pt")
    assert torch.equal(new.head.weight[2], old.head.weight[1]) and torch.equal(new.head.weight[0], old.head.weight[0])


def test_unusable_training_data_is_reported(manifest, tmp_path):
    ok = manifest("ok", ["ab"])
    with pytest.raises(ValueError, match="沒有可以訓練"):
        sh.train([manifest("long", ["a" * 200])], [ok], tmp_path / "o", epochs=1, **OPTIONS)
    with pytest.raises(ValueError, match="沒有文字"):
        sh.load_manifests([manifest("empty", [""])])
    (tmp_path / "none.json").write_text("[]", encoding="utf-8")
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


def on_desk(angle=0, desk=50, margin=0.4):
    sheet = page()
    pad = [(int(n * margin),) * 2 for n in sheet.shape]
    return sh._rotate(np.pad(sheet, pad, constant_values=desk), angle, desk)


@pytest.mark.parametrize("make", [
    on_desk, lambda: on_desk(12), lambda: on_desk(-8, 140),
    lambda: (page() * 0.42).astype(np.uint8), lambda: (page() * 0.2).astype(np.uint8),
    lambda: sh._rotate(page(), 22, 255),
], ids=["dark-desk", "desk-tilted", "light-desk", "underexposed", "very-dark", "tilt-22"])
def test_real_life_photos_still_give_four_lines(make):
    assert len(sh.segment_lines(make())[1]) == 4


def test_paper_is_not_cropped_by_a_shadow():
    shadow = page()
    shadow[:, :300] //= 2
    assert sh.find_paper(shadow).shape == shadow.shape


def test_brighter_patch_never_hides_the_rest_of_the_page():
    sheet = (page() * 0.7).astype(np.uint8)
    sheet = np.pad(sheet, ((60, 60), (60, 60)), constant_values=178)
    expected = len(sh.segment_lines(sheet)[1])
    sun = sheet.copy()
    sun[60:180, 60:560] = np.clip(sun[60:180, 60:560] * 1.4, 0, 255)
    note = np.vstack([sheet, np.full((260, sheet.shape[1]), 178, np.uint8)])
    note[-240:-20, 250:600] = 250
    cv2.putText(note, "NOTE", (290, note.shape[0] - 100), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 6)
    assert sh.find_paper(sun).shape == sun.shape and sh.find_paper(note).shape == note.shape
    assert expected == 4 and len(sh.segment_lines(note)[1]) == 5


@pytest.mark.parametrize("paper", [150, 170, 190])
def test_blank_stickers_on_a_dim_page_do_not_hide_the_text(paper):
    sheet = np.pad((page() * (paper / 255)).astype(np.uint8), ((60, 300), (60, 300)), constant_values=paper)
    for x in (100, 450, 750):
        sheet[-260:-120, x:x + 180] = 255
    gray, boxes = sh.segment_lines(sheet)
    assert gray.shape == sheet.shape and len([b for b in boxes if b[1] < sheet.shape[0] - 270]) == 4


@pytest.mark.parametrize("margin", [60, 150, 250])
def test_blackboard_with_a_light_wall_around_it(margin):
    board = np.pad(255 - page(), ((60, 60), (60, 60)), constant_values=0)
    photo = np.pad(np.maximum(board, 40), margin, constant_values=215)
    noise = np.random.default_rng(0).normal(0, 3, photo.shape)
    assert len(sh.segment_lines((photo + noise).clip(0, 255).astype(np.uint8))[1]) == 4


def test_filled_shape_is_not_shredded_and_uneven_light_is_not_writing():
    sheet = np.pad(page(), ((60, 600), (60, 60)), constant_values=245)
    cv2.ellipse(sheet, (sheet.shape[1] // 2, sheet.shape[0] - 300), (300, 200), 0, 0, 360, 20, -1)
    assert 4 <= len(sh.segment_lines(sheet)[1]) <= 5      # 4 行字，圖案最多算一塊
    light = np.linspace(245, 130, 1100)[None].repeat(1300, 0)
    noise = np.random.default_rng(0).normal(0, 3, light.shape)
    for blank in (light, light[:, ::-1]):
        assert sh.segment_lines((blank + noise).clip(0, 255).astype(np.uint8))[1] == []


@pytest.mark.parametrize("axis", [0, 1])
def test_two_sheets_in_one_photo_are_both_read(axis):
    sheet = np.pad(page(rows=2), 80, constant_values=50)
    assert len(sh.segment_lines(np.concatenate([sheet, sheet], axis))[1]) == 4


def test_desk_seams_and_wood_grain_do_not_hide_the_page():
    photo = np.full((900, 1300), 110, np.uint8)
    photo[:, 60:68] = 40
    grain = np.clip(110 + 25 * np.sin(np.arange(900) / 4)[:, None] + RNG.normal(0, 4, (900, 1300)), 0, 255)
    for background in (photo, grain.astype(np.uint8)):
        sheet = page()
        background[200:200 + sheet.shape[0], 300:300 + sheet.shape[1]] = sheet
        assert len(sh.segment_lines(background)[1]) == 4


def test_small_note_beside_the_page_is_kept():
    photo = np.full((1000, 1300), 60, np.uint8)
    sheet = page()
    photo[100:100 + sheet.shape[0], 60:60 + sheet.shape[1]] = sheet
    photo[500:640, 950:1200] = 255
    cv2.putText(photo, "NOTE", (985, 590), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
    assert len(sh.segment_lines(photo)[1]) == 5


def test_word_list_is_read_row_by_row():
    image = np.full((420, 900), 255, np.uint8)
    for row in range(5):
        for x in (60, 100, 140, 600, 640):
            cv2.rectangle(image, (x, 40 + row * 70), (x + 30, 76 + row * 70), 0, 3)
    assert len(sh.segment_lines(image)[1]) == 5


def test_two_columns_are_read_left_then_right_but_word_gaps_are_not_columns():
    half = page(rows=4)[:, 40:580]
    two = np.hstack([half, np.full((half.shape[0], 80), 255, np.uint8), half])
    middle = two.shape[1] // 2
    assert [box[0] > middle for box in sh.segment_lines(two)[1]] == [False] * 4 + [True] * 4
    one = page()
    one[40:76, 280:360] = 255                   # 只有第一行中間有大空隙
    assert len(sh.segment_lines(one)[1]) == 4


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_low_confidence_page_is_retried_in_other_directions(monkeypatch, turns):
    upright = page()

    def fake(gray, *_):
        good = gray.shape == upright.shape and np.array_equal(gray, upright)
        return {"text": "ok", "rotation": 0, "confidence": 0.95 if good else 0.5, "lines": [1]}

    monkeypatch.setattr(sh, "load", lambda *a: (None, None))
    monkeypatch.setattr(sh, "_read", fake)
    result = sh.read_page(np.rot90(upright, turns).copy())
    assert result["confidence"] == 0.95 and result["rotation"] == (4 - turns) % 4 * 90


def test_sixteen_bit_scan_is_not_blank(tmp_path):
    Image.fromarray(page().astype(np.uint16) * 150 + 10000).save(tmp_path / "scan.png")
    assert len(sh.segment_lines(sh.load_gray(tmp_path / "scan.png"))[1]) == 4


def test_existing_model_is_never_overwritten_silently(manifest, tmp_path, capsys):
    data, val, out = manifest("a", ["你好", "我們"]), manifest("v", ["天"]), tmp_path / "out"
    sh.train([data], [val], out, epochs=1, **OPTIONS)
    before = (out / "best_model.pt").read_bytes()
    with pytest.raises(FileExistsError, match="--resume"):
        sh.train([data], [val], out, epochs=1, **OPTIONS)
    assert (out / "best_model.pt").read_bytes() == before
    assert len(sh.train([], [], out, resume=True, device="cpu")) == 1
    assert "已經跑完 1 輪" in capsys.readouterr().out
    sh.train([data], [val], out, epochs=1, overwrite=True, **OPTIONS)
    with pytest.raises(FileNotFoundError, match="沒有可以接續"):
        sh.train([], [], tmp_path / "none", resume=True)


def test_manifest_with_bom_and_wrong_keys(manifest, tmp_path):
    path = manifest("a", ["你好"])
    path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert sh.load_manifests([path])[0]["text"] == "你好"
    path.write_text('[{"img": "a", "label": "b"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="格式不對"):
        sh.load_manifests([path])


def test_cp950_console_and_readable_errors(manifest, tmp_path):
    import os
    import subprocess
    import sys
    env = {**os.environ, "PYTHONIOENCODING": "cp950"}
    command = [sys.executable, str(sh.Path(sh.__file__))]
    paths = ["--train", manifest("a", ["这个汉语", "识别"]), "--val", manifest("v", ["们"])]
    out = ["--out-dir", tmp_path / "out"]
    run = subprocess.run([*command, *paths, *out, "--epochs", "1", "--preset", "tiny"], env=env, capture_output=True)
    assert run.returncode == 0, run.stderr.decode("cp950")
    (tmp_path / "bad.png").write_text("not an image", encoding="utf-8")
    run = subprocess.run([*command, "--read", tmp_path / "bad.png", *out], env=env, capture_output=True)
    message = run.stderr.decode("cp950")
    assert run.returncode == 1 and "不是能讀取的圖片" in message and "Traceback" not in message


def test_gpu_load_rests_between_steps():
    from train_utils import GpuLimit
    import time
    limit = GpuLimit("cpu", memory=0.5, load=0.5)
    start = time.monotonic()
    time.sleep(0.1)
    limit.rest()
    assert time.monotonic() - start >= 0.19


def test_gpu_memory_limit_leaves_room_for_cuda_itself(monkeypatch):
    from types import SimpleNamespace
    from train_utils import GpuLimit
    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=8 * 2 ** 30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d: calls.append((f, d)))
    GpuLimit("cuda", memory=0.5)
    GpuLimit("cuda:1", memory=0.5)
    assert calls == [(0.4375, 0), (0.4375, 1)]


def test_cpu_limit_in_a_separate_process():
    import os
    import subprocess
    import sys
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("Windows 另外在實機確認")
    code = "import os, train_utils as t; n = t.limit_cpu(0.01); print(n, len(os.sched_getaffinity(0)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=os.path.dirname(os.path.abspath(__file__))).stdout
    assert out.splitlines()[-1] == "1 1"
