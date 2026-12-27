"""用合成資料驗證找文字行的流程；真實照片的準確度見 to_do_list.md #55。"""

import json
import math

import cv2
import numpy as np
import pytest
import torch

import swin_handwriting as sh
import text_lines as tl


def written(width=900, height=60):
    """一行像字的筆畫：不規則的直線與橫線，中間有空格。"""
    image = np.full((height, width), 255, np.uint8)
    rng = np.random.default_rng(width)
    for x in range(4, width - 40, 34):
        if (x // 34) % 6 == 5:
            continue
        for _ in range(4):
            a, b = rng.integers(3, 24, 2), rng.integers(3, height - 3, 2)
            cv2.line(image, (x + int(a[0]), int(b[0])), (x + int(a[1]), int(b[1])), 0, 3)
        cv2.line(image, (x + 3, 3), (x + 3, height - 4), 0, 3)
    return image


@pytest.fixture
def source(tmp_path):
    records = []
    for i in range(6):
        name = f"{i}.png"
        cv2.imwrite(str(tmp_path / name), written(500 + 60 * i))
        records.append({"image": name, "text": "x"})
    path = tmp_path / "lines.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def slanted(angles=(1, 4, 7), height=60, shape=(900, 1200)):
    """每行斜度都不同的頁面，回傳 (頁面, 每行中線的 (左端, 右端))。"""
    page, ends = np.full(shape, 255, np.uint8), []
    ink = written(900, height)
    for number, angle in enumerate(angles):
        slope, y = math.tan(math.radians(-angle)), 250 + number * 200
        matrix = np.float32([[1, 0, 120], [slope, 1, y - height / 2]])
        np.minimum(page, cv2.warpAffine(ink, matrix, shape[::-1], borderValue=255), out=page)
        ends.append(((120, y), (1020, y + slope * 900)))
    return page, ends


def line_between(start, end, height=60.0):
    xs = np.linspace(start[0], end[0], 50)
    return tl.Line(xs, np.interp(xs, (start[0], end[0]), (start[1], end[1])), height)


def test_pages_are_reproducible_and_answers_sit_on_the_writing(source):
    data = tl.Handwriting([source])
    first, second = tl.PageMaker(data, 5)(512, 400), tl.PageMaker(data, 5)(512, 400)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    ink, band = tl.PageMaker(data, 3)._content(700, 500)
    assert band.any() and (ink[band > 0] > 100).mean() > 3 * (ink[band == 0] > 100).mean()


def test_every_kind_of_page_can_be_made(source):
    data = tl.Handwriting([source])
    for char in "0123456789+-=×√()RLCV":
        data.glyphs[char] = [np.full((30, 20), 200, np.uint8)]
    for seed in range(60):
        photo, band = tl.PageMaker(data, seed)(320, 256)
        assert photo.shape == band.shape == (320, 256) and photo.dtype == np.uint8


def test_training_runs_saves_and_loads(source, tmp_path):
    out = tmp_path / "out"
    history = tl.train([source], [source], out, steps=2, batch_size=1, workers=0, val_pages=2, every=1, device="cpu")
    assert len(history) == 2 and (out / "best_model.pt").stat().st_size < 3_000_000
    tl.train([source], [source], out, steps=1, batch_size=1, workers=0, val_pages=1, device="cpu",
             init_from=out / "best_model.pt")
    model = tl.load(out, "cpu")
    assert tl.predict(model, np.zeros((333, 217), np.uint8)).shape == (167, 109)
    assert tl.load(tmp_path / "nothing") is None


def test_lines_with_different_slopes_are_found_from_the_mask(monkeypatch):
    page, ends = slanted()

    def answer(_, gray):
        mask = np.zeros(gray.shape, np.uint8)
        scale = gray.shape[1] / page.shape[1]
        for start, end in ends:
            cv2.line(mask, *(tuple(round(v * scale) for v in p) for p in (start, end)), 1, round(30 * scale))
        return cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST).astype(np.float32)

    monkeypatch.setattr(tl, "predict", answer)
    lines = tl.find_lines(None, page)
    assert [round(-math.degrees(math.atan(l.slope))) for l in lines] == [1, 4, 7]
    assert all(50 < l.height < 72 for l in lines)


def test_cropped_line_is_level_tight_and_without_its_neighbours():
    page, ends = slanted((7, 7))
    page[:] = (page * np.linspace(0.45, 1, page.shape[1])).astype(np.uint8)       # 一側有陰影
    crop = tl.crop_line(page, line_between(*ends[0]))
    rows = np.flatnonzero((crop < 128).any(1))
    assert 58 <= rows[-1] - rows[0] + 1 <= 66             # 斜 7 度的一行直接用長方形裁會高出一倍以上
    assert abs(crop.shape[1] - 900) < 60 and crop[:, -1].min() > 240
    straight = written(900, 60)
    assert abs((crop < 128).mean() * crop.size / (straight < 128).sum() - 1) < 0.2


@pytest.mark.parametrize("covered", [0.3, 0.6, 0.8])
def test_shadow_across_a_line_is_not_mistaken_for_a_blackboard(covered):
    page, ends = slanted((0,))
    line = line_between(*ends[0])
    plain = tl.crop_line(page, line)
    edge = int(120 + 900 * covered)
    photo = page * 0.8
    photo[:, :edge] *= 0.55
    for image, name in ((photo, "紙"), (255 - photo, "黑板")):
        crop = tl.crop_line(image.astype(np.uint8), line)
        assert crop is not None and abs((crop < 128).sum() / (plain < 128).sum() - 1) < 0.2, name


def test_light_writing_on_dark_and_ruled_paper():
    page, ends = slanted((0,))
    line = line_between(*ends[0])
    plain = tl.crop_line(page, line)
    assert np.abs(tl.crop_line(255 - page, line).astype(int) - plain).mean() < 12
    page[::35] = np.minimum(page[::35], 170)
    ruled = tl.crop_line(page, line)
    assert abs(ruled.shape[0] - plain.shape[0]) <= 6 and np.median(ruled) == 255


@pytest.mark.parametrize("fill", [255, 120, 0])
def test_empty_line_gives_nothing(fill):
    assert tl.crop_line(np.full((300, 600), fill, np.uint8), line_between((50, 150), (500, 150))) is None


def test_line_at_the_edge_of_the_photo_does_not_crash():
    page, _ = slanted((0,))
    for y in (0, page.shape[0] - 1):
        tl.crop_line(page, line_between((-20, y), (page.shape[1] + 20, y)))


def test_broken_line_is_joined_but_far_words_are_not():
    parts = [line_between((0, 100), (300, 90)), line_between((340, 89), (700, 77))]
    assert len(tl._join(parts)) == 1
    assert len(tl._join([line_between((0, 100), (300, 90)), line_between((600, 80), (900, 70))])) == 2
    assert len(tl._join([line_between((0, 100), (300, 100)), line_between((310, 160), (700, 160))])) == 2


def test_reading_order():
    def at(x1, x2, y):
        return line_between((x1, y), (x2, y), 40.0)

    columns = [at(x, x + 400, y) for y in (100, 200, 300) for x in (0, 500)]
    assert [l.left > 450 for l in tl.reading_order(columns)] == [False] * 3 + [True] * 3
    words = [at(x, x + 120, y) for y in (300, 100, 200) for x in (500, 0)]
    assert [(round(l.left), round(l.ys[0])) for l in tl.reading_order(words)] \
        == [(x, y) for y in (100, 200, 300) for x in (0, 500)]
    uneven = [at(0, 120, y) for y in (100, 200, 300)] + [at(500, 620, y) for y in (145, 270, 355)]
    assert [l.left > 450 for l in tl.reading_order(uneven)] == [False] * 3 + [True] * 3


def test_title_and_page_number_across_two_columns():
    def at(x1, x2, y):
        return line_between((x1, y), (x2, y), 40.0)

    lines = [at(100, 900, 20), at(450, 520, 600)] + [at(x, x + 430, y) for y in (100, 200, 300) for x in (0, 500)]
    order = tl.reading_order(lines[::-1])
    assert order[0] is lines[0] and order[-1] is lines[1]
    assert [l.left > 450 for l in order[1:-1]] == [False] * 3 + [True] * 3


@pytest.mark.parametrize("angle", [0, 1, 2, 4])
def test_notebook_rules_are_erased_even_when_the_writing_is_not_parallel(angle):
    page, ends = slanted((angle,))
    plain = tl.crop_line(page, line_between(*ends[0]))
    for y in range(20, page.shape[0], 70):
        page[y:y + 2] = np.minimum(page[y:y + 2], 120)
    ruled = tl.crop_line(page, line_between(*ends[0]))
    assert abs(ruled.shape[0] - plain.shape[0]) <= 8 and abs(ruled.shape[1] - plain.shape[1]) <= 12
    assert (ruled < 128).sum() < 1.15 * (plain < 128).sum()


def test_fraction_bar_and_long_strokes_are_kept():
    page = np.full((300, 700), 255, np.uint8)
    cv2.line(page, (100, 150), (600, 150), 0, 4)
    page[100:140, 200:560:40] = page[165:200, 200:560:40] = 0
    assert (tl.crop_line(page, line_between((100, 150), (600, 150), 100.0)) < 128).mean(1).max() > 0.7


def test_dot_above_a_letter_is_kept_but_the_line_above_is_not():
    page, ends = slanted((0,))
    line = line_between(*ends[0])
    y = round(line.middle[1])
    before = tl.crop_line(page, line)
    cv2.circle(page, (400, y - 40), 5, 0, -1)                       # 筆畫上方的一點
    cv2.rectangle(page, (600, y - 62), (680, y - 44), 0, 3)         # 上一行垂下來的筆畫
    after = tl.crop_line(page, line)
    assert 8 <= after.shape[0] - before.shape[0] <= 20


def test_one_long_tail_does_not_shrink_the_whole_line():
    page, ends = slanted((0,))
    line = line_between(*ends[0])
    y = round(line.middle[1])
    before = tl.crop_line(page, line).shape[0]
    cv2.line(page, (900, y), (900, y + 64), 0, 4)
    assert tl.crop_line(page, line).shape[0] <= before + 18


def test_desk_beside_the_writing_is_not_read():
    page, ends = slanted((0,))
    page[:, :100] = 60
    crop = tl.crop_line(page, line_between(*ends[0]))
    assert abs(crop.shape[1] - 900) < 60


def test_close_up_replaces_fragments_but_not_real_lines(monkeypatch):
    big, small = line_between((100, 500), (900, 500), 300.0), line_between((100, 450), (300, 450), 60.0)
    full = [line_between((100, y), (900, y), 60.0) for y in (420, 560)]
    monkeypatch.setattr(tl, "_find_at", lambda m, g, side, t: [big] if side < 500 else [small])
    assert tl.find_lines(None, np.zeros((1000, 1000), np.uint8)) == [big]
    monkeypatch.setattr(tl, "_find_at", lambda m, g, side, t: [big] if side < 500 else list(full))
    assert tl.find_lines(None, np.zeros((1000, 1000), np.uint8)) == full


def test_two_tight_lines_seen_as_one_are_split_but_a_tall_equation_is_not(monkeypatch):
    page = np.full((900, 1100), 255, np.uint8)
    ink = written(900, 60)
    for y in (50, 150, 250, 350, 450, 516):
        page[y:y + 60, 100:1000] = ink
    normal = [line_between((100, y + 30), (1000, y + 30)) for y in (50, 150, 250, 350)]
    merged = line_between((100, 513), (1000, 513), 126.0)
    flat = line_between((100, 700), (1000, 700), 12.0)
    monkeypatch.setattr(tl, "_find_at", lambda m, g, side, t: [] if side < 500 else normal + [merged, flat])
    lines = tl.find_lines(None, page)
    assert [round(l.middle[1], -1) for l in lines] == [80, 180, 280, 380, 480, 550]
    assert all(50 < l.height < 72 for l in lines)
    page[450:900] = 255
    cv2.line(page, (100, 513), (1000, 513), 0, 4)                   # 分數：中間是一條橫線
    page[455:500, 300:500:40] = page[525:570, 300:500:40] = 0
    assert len(tl.find_lines(None, page)) == 5


def test_read_page_uses_the_line_model_and_falls_back_to_rules(monkeypatch):
    page, ends = slanted()
    monkeypatch.setattr(tl, "load", lambda *a, **k: "model")
    monkeypatch.setattr(tl, "find_lines", lambda *a: [line_between(*e) for e in ends])
    crops = sh._crops(page, False, "cpu")
    assert len(crops) == 3 and all(crop.shape[0] < 85 for _, crop in crops)
    monkeypatch.setattr(tl, "load", lambda *a, **k: None)
    assert sh._crops(page, False, "cpu")
    assert len(sh._crops(page, True, "cpu")) == 1


def test_trained_model_ignores_desk_shadow_and_drawing():
    """附在專案裡的模型：紙貼到照片上緣、放在木桌上、有陰影、每行斜度不同，中間夾一張電路圖。"""
    model = tl.load(device="cpu")
    if model is None:
        pytest.skip("還沒有訓練好的切行模型")
    height, width = 1500, 2000
    rng = np.random.default_rng(0)
    grain = cv2.resize(rng.normal(0, 1, (300, 8)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    photo = 110 + 25 * grain
    paper = np.full((height, width), 225, np.float32)
    texts = ["Subject: RLC", "Find the roots of the equation", "the transient behavior of the", "and critically damped"]
    for number, (text, y) in enumerate(zip(texts, (150, 330, 510, 1250))):
        ink = np.zeros((height, width), np.uint8)
        cv2.putText(ink, text, (320, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.6, 255, 5, cv2.LINE_AA)
        turn = cv2.getRotationMatrix2D((320, y), 1 + number * 1.5, 1)
        paper[cv2.warpAffine(ink, turn, (width, height)) > 100] = 40
    cv2.rectangle(paper, (600, 720), (1200, 1050), 40, 5)
    cv2.circle(paper, (600, 880), 60, 40, 5)
    paper[:, 1100:] *= 0.6
    inside = cv2.fillPoly(np.zeros((height, width), np.uint8), [np.int32([[200, -10], [1800, -10], [1850, 1400], [150, 1430]])], 1) > 0
    photo[inside] = paper[inside]
    lines = tl.find_lines(model, (photo + rng.normal(0, 3, photo.shape)).clip(0, 255).astype(np.uint8))
    assert len(lines) == 4 and all(l.middle[1] < 620 or l.middle[1] > 1080 for l in lines)
