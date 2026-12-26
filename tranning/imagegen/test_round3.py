"""第三輪流程的工程測試：微型設定，只證明流程、切分與評分正確，不代表生圖品質。"""
import json
import subprocess
import sys

import pytest
from PIL import Image, ImageFilter

from tranning.imagegen import direct_draw
from tranning.imagegen import round3 as r3

TINY = {"code_dim": 8, "channels": 8, "dim": 16, "layers": 1, "heads": 2}


def test_split_keeps_every_colour_and_shape_in_training():
    train, dev, test = (set(r3.combos(s)) for s in ("train", "dev", "test"))
    assert (len(train), len(dev), len(test)) == (64, 8, 8) and not (train & dev or train & test or dev & test)
    assert {c for c, _ in train} == set(r3.COLORS) and {s for _, s in train} == set(r3.SHAPES)


def test_judge_recognises_every_ideal_picture():
    for size in (22, 31, 44):
        images = [r3.draw_shape(c, s, 6, 9, size) for c in r3.COLORS for s in r3.SHAPES]
        result = r3.score(images, [(c, s) for c in r3.COLORS for s in r3.SHAPES])
        assert result["correct"] == 80, [d for d in result["details"] if not d["ok"]]


def test_judge_is_stable_over_positions_and_accepts_soft_edges():
    for shape in r3.SHAPES:
        for size in range(22, 45, 3):
            for x, y in ((4, 4), (5, 8), (58 - size, 59 - size)):
                hard = r3.draw_shape("藍色", shape, x, y, size)
                assert r3.judge(hard)["shape"] == shape, (shape, size, x, y)
                assert r3.judge(hard.filter(ImageFilter.GaussianBlur(.5)))["shape"] == shape, (shape, size, x, y)


def test_judge_refuses_bad_pictures():
    good = r3.draw_shape("紅色", "圓形", 10, 10, 40)
    half = good.copy()
    half.paste((40, 90, 220), (10, 30, 50, 50))
    bitten = good.copy()
    bitten.paste("white", (10, 10, 30, 30))
    squashed = Image.new("RGB", (64, 64), "white")
    squashed.paste(good.resize((64, 32)), (0, 10))
    holed, dirty = r3.draw_shape("紅色", "正方形", 10, 10, 38), good.copy()
    holed.paste("white", (24, 24, 35, 35))
    dirty.paste((225, 225, 225), (0, 0, 64, 8))
    for bad in (holed, dirty, Image.new("RGB", (64, 64), "white"), half, bitten, squashed, good.filter(ImageFilter.GaussianBlur(5))):
        assert r3.judge(bad)["reason"]
    assert r3.score([good], [("藍色", "圓形")])["correct"] == 0


def test_held_out_names_never_reach_training(tmp_path):
    data = r3.build(tmp_path / "d", variants=3, figures=20)
    held = {c + s for split in ("dev", "test") for c, s in r3.combos(split)}
    tests = {c + s for c, s in r3.combos("test")}
    captions = {n: {r["caption"] for r in json.loads((data / f"{n}.json").read_text(encoding="utf-8"))}
                for n in ("tokenizer", "painter", "val")}
    assert not captions["tokenizer"] & held and not captions["painter"] & held and not captions["val"] & tests
    images = {n: {r["image"] for r in json.loads((data / f"{n}.json").read_text(encoding="utf-8"))} for n in captions}
    assert not images["val"] & images["tokenizer"]
    r3.build(tmp_path / "d", variants=3, figures=20)  # 重跑不會重做
    with pytest.raises(ValueError):
        r3.build(tmp_path / "d", variants=4, figures=20)


def test_run_stops_at_the_gate_then_resumes(tmp_path, monkeypatch):
    options = dict(variants=1, figures=10, tokenizer_epochs=1, painter_epochs=1, codebook_size=16, device="cpu", **TINY)
    report = r3.run(tmp_path / "r", **options)
    assert "第一階段沒有通過" in report["message"] and not (tmp_path / "r/stage2_16_1_1").exists()

    calls, real = [], direct_draw.train
    monkeypatch.setattr(direct_draw, "train", lambda *a, **k: calls.append(1) or real(*a, **k))
    report = r3.run(tmp_path / "r", stage1_pass=0, **options)
    assert len(calls) == 1 and report["train"]["count"] == 192 and report["dev"]["count"] == 24
    assert "test" not in report and (tmp_path / "r/result_16_1_1/dev.png").is_file()

    monkeypatch.setattr(r3, "PASS_RATE", 0)
    report = r3.run(tmp_path / "r", stage1_pass=0, **options)
    assert len(calls) == 1 and report["test"]["count"] == 24

    r3.run(tmp_path / "r", stage1_pass=0, **{**options, "painter_epochs": 2})  # 改輪數只重練第二階段
    assert len(calls) == 2


def test_pace_rests_in_proportion_to_the_work(tmp_path, monkeypatch):
    rests = []
    monkeypatch.setattr(direct_draw.time, "sleep", rests.append)
    data = r3.build(tmp_path / "d", variants=1, figures=10)
    common = dict(tokenizer_epochs=1, painter_epochs=0, device="cpu", codebook_size=16, max_text=16, **TINY)
    direct_draw.train(data / "tokenizer.json", data / "val.json", tmp_path / "slow", pace=.5, **common)
    assert rests and min(rests) > 0
    count = len(rests)
    direct_draw.train(data / "tokenizer.json", data / "val.json", tmp_path / "fast", **common)
    assert len(rests) == count
    with pytest.raises(ValueError):
        direct_draw.train(data / "tokenizer.json", data / "val.json", tmp_path / "bad", pace=0, **common)


def test_gpu_limit_caps_memory_and_refuses_a_busy_card(monkeypatch):
    import torch
    gb, caps = 2 ** 30, []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", caps.append)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (7 * gb, 8 * gb))
    r3.limit_gpu(3.5)
    assert caps == [3.5 / 8]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2 * gb, 8 * gb))
    with pytest.raises(ValueError, match="其他訓練"):
        r3.limit_gpu(3.5)


def test_cpu_limit_is_enforced_by_the_system():
    """在另一個程序測，免得把測試程序自己也綁住。滿載 1 秒，用掉的 CPU 時間不能超過一顆核心。"""
    code = """
import threading, time, hashlib
from tranning.imagegen.round3 import limit_cpu
cores, total = limit_cpu(1)
end = time.monotonic() + 1
def burn():
    block = bytes(1 << 20)
    while time.monotonic() < end: hashlib.sha256(block).digest()
workers = [threading.Thread(target=burn) for _ in range(8)]
wall, used = time.monotonic(), time.process_time()
[w.start() for w in workers]; [w.join() for w in workers]
print(cores, (time.process_time() - used) / (time.monotonic() - wall))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=r3.ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "1" and float(out[1]) < 1.2
