"""直接生圖第三輪：10 種顏色 × 8 種形狀，一行指令跑完教材、訓練、驗收與評分。

前兩輪只有 8 種固定搭配，模型把形狀和顏色綁在一起記，沒教過的搭配全部畫錯。這一輪有 80 種搭配，
其中 8 種（dev）與另外 8 種（test）完全不教，用來驗收模型會不會自由組合。

在專案根目錄執行（需要 NVIDIA GPU）：
    python -m tranning.imagegen.round3

步驟：教材 → 第一階段 → 驗收第一階段（沒過就停） → 第二階段 → 生圖評分。
中斷後再執行同一行指令，已完成的步驟會略過，訓練到一半的從最後存檔的那一輪接續。
結果在 tranning/imagegen/direct_runs/round3/result_*/：report.json、train.png、dev.png（與 test.png）。
改了設定（圖塊數、訓練輪數）會用新的資料夾，不會拿舊的模型或舊的圖充數。
dev 通過後才會開 test，避免用 test 反覆調整。
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = Path(__file__).resolve().parent / "direct_runs" / "round3"
SIZE = 64
COLORS = {"紅色": (220, 40, 40), "橙色": (245, 140, 30), "黃色": (250, 225, 50), "綠色": (40, 160, 70),
          "藍色": (40, 90, 220), "紫色": (140, 60, 190), "粉色": (250, 150, 195), "棕色": (125, 75, 40),
          "灰色": (145, 145, 145), "黑色": (25, 25, 25)}
SHAPES = ("圓形", "正方形", "三角形", "菱形", "星形", "愛心", "十字", "六邊形")
PASS_RATE = .8  # 沿用前兩輪的門檻


def split_of(color_index, shape_index):
    """每種形狀各留一種顏色給 dev、一種給 test；所有顏色與形狀都仍會在 train 出現。"""
    if color_index == shape_index:
        return "dev"
    return "test" if color_index == (shape_index + 5) % 10 else "train"


def combos(split):
    return [(c, s) for i, c in enumerate(COLORS) for j, s in enumerate(SHAPES) if split_of(i, j) == split]


def shape_points(shape, x, y, size):
    """多邊形頂點；圓形與愛心用足夠多的點表示。外框是 (x, y) 起、邊長 size 的正方形。"""
    def ring(count, radius=lambda k: 1, turn=-90):
        return [(radius(k) * math.cos(math.radians(turn + 360 * k / count)),
                 radius(k) * math.sin(math.radians(turn + 360 * k / count))) for k in range(count)]

    points = {
        "圓形": lambda: ring(90), "正方形": lambda: [(-1, -1), (1, -1), (1, 1), (-1, 1)],
        "三角形": lambda: [(0, -1), (1, 1), (-1, 1)], "菱形": lambda: ring(4), "六邊形": lambda: ring(6, turn=0),
        "星形": lambda: ring(10, lambda k: 1 if k % 2 == 0 else .42),
        "愛心": lambda: [(math.sin(t) ** 3, -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t)
                                             - math.cos(4 * t)) / 16) for t in (math.tau * k / 90 for k in range(90))],
        "十字": lambda: [(-.35, -1), (.35, -1), (.35, -.35), (1, -.35), (1, .35), (.35, .35), (.35, 1), (-.35, 1),
                        (-.35, .35), (-1, .35), (-1, -.35), (-.35, -.35)],
    }[shape]()
    xs, ys = zip(*points)  # 撐滿外框，評分時才能用外框對齊
    return [(x + (px - min(xs)) / (max(xs) - min(xs)) * size, y + (py - min(ys)) / (max(ys) - min(ys)) * size)
            for px, py in points]


def _snap(points):
    """四捨五入到像素。不用 round()：它遇到 .5 會看奇偶數，同一個形狀換位置就會變形。"""
    return [(math.floor(a + .5 + 1e-6), math.floor(b + .5 + 1e-6)) for a, b in points]


def draw_shape(color, shape, x, y, size):
    image = Image.new("RGB", (SIZE, SIZE), "white")
    ImageDraw.Draw(image).polygon(_snap(shape_points(shape, x, y, size)), fill=COLORS[color])
    return image


def draw_figure(rng, index):
    """隨機的單色圖案：只練習顏色與邊緣，不屬於八種形狀。"""
    color = list(COLORS)[index % len(COLORS)]
    image = Image.new("RGB", (SIZE, SIZE), "white")
    points = [(rng.randint(5, 58), rng.randint(5, 58)) for _ in range(rng.randint(3, 6))]
    cx, cy = (sum(p[k] for p in points) / len(points) for k in (0, 1))
    if index // len(COLORS) % 3 == 0:
        (x0, y0), (x1, y1) = points[:2]
        box = (min(x0, x1), min(y0, y1), max(x0, x1, min(x0, x1) + 8), max(y0, y1, min(y0, y1) + 8))
        ImageDraw.Draw(image).ellipse(box, fill=COLORS[color])
    else:
        ImageDraw.Draw(image).polygon(sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx)), fill=COLORS[color])
    return image, color


def build(folder, variants=150, figures=4000, seed=2026):
    """寫出 tokenizer.json（第一階段）、painter.json（第二階段）、val.json（挑選與驗收用）。"""
    folder = Path(folder)
    done = folder / "done.json"
    settings = {"variants": variants, "figures": figures, "seed": seed, "version": 1}
    if done.exists():
        if json.loads(done.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"{folder} 已有不同設定的教材，請換一個 --run-dir")
        return folder
    rng = random.Random(seed)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rows = {"tokenizer": [], "painter": [], "val": []}
    held_out_val = max(1, variants // 15)

    def save(image, name):
        image.save(folder / "images" / name)
        return f"images/{name}"

    for i, color in enumerate(COLORS):
        for j, shape in enumerate(SHAPES):
            split = split_of(i, j)
            if split == "test":
                continue  # test 連圖都不產生
            seen, count = set(), held_out_val + (variants if split == "train" else 0)
            while len(seen) < count:
                size = rng.randint(22, 44)
                box = (rng.randint(4, 59 - size), rng.randint(4, 59 - size), size)
                if box in seen:
                    continue
                seen.add(box)
                path = save(draw_shape(color, shape, *box), f"{split}_{i}_{j}_{len(seen):04d}.png")
                if len(seen) <= held_out_val:  # 位置大小沒教過的圖，用來挑最好的一輪
                    rows["val"].append({"image": path, "caption": color + shape})
                    continue
                rows["tokenizer"].append({"image": path, "caption": color + shape})
                # 有時只說顏色、有時只說形狀，讓兩者分開學
                rows["painter"].append({"image": path, "caption": rng.choices([color + shape, color, shape], [6, 2, 2])[0]})
    for index in range(figures):
        image, color = draw_figure(rng, index)
        path = save(image, f"figure_{index:05d}.png")
        rows["tokenizer"].append({"image": path, "caption": color + "圖案"})
        rows["painter"].append({"image": path, "caption": color + "圖案"})
    for name, entries in rows.items():
        (folder / f"{name}.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    done.write_text(json.dumps(settings), encoding="utf-8")
    return folder


# ── 評分 ─────────────────────────────────────────────────────────────────────

def _mask(shape, width, height):
    """跟教材用同一種畫法畫出標準輪廓，尖角被像素截掉的程度才會一致。"""
    image = Image.new("L", (width, height))
    points = [(a * (width - 1), b * (height - 1)) for a, b in shape_points(shape, 0, 0, 1)]
    ImageDraw.Draw(image).polygon(_snap(points), fill=1)
    return np.asarray(image, dtype=bool)


def _spread(mask, grow):
    """遮罩往外長一格（grow）或往內縮一格；圖片邊界外當成白色。"""
    kind = ImageFilter.MaxFilter(3) if grow else ImageFilter.MinFilter(3)
    padded = Image.fromarray(np.pad(mask, 1).astype(np.uint8) * 255)
    return np.asarray(padded.filter(kind))[1:-1, 1:-1] > 0


def judge(image):
    """只看像素判斷顏色與形狀；空白、混色、模糊、破洞或不像任何形狀都回傳原因。

    邊緣一格的柔和過渡是正常的，所以輪廓取「比較接近圖形顏色而不是白色」的像素，
    顏色純度只看往內縮一格的部分；輪廓一格以外則必須是乾淨的白底。
    """
    pixels = np.asarray(image.convert("RGB"), dtype=float)
    fail = lambda reason: {"color": None, "shape": None, "reason": reason}
    stained = pixels.min(axis=2) < 235
    if stained.sum() < 100:
        return fail("空白或太小")
    distance = np.stack([np.linalg.norm(pixels - c, axis=2) for c in COLORS.values()])
    nearest = np.bincount(distance[:, stained].argmin(axis=0), minlength=len(COLORS)).argmax()
    front = distance[nearest] < np.linalg.norm(pixels - 255, axis=2)
    core = _spread(front, grow=False)
    if core.sum() < 60:
        return fail("空白或太小")
    same = (distance.argmin(axis=0) == nearest) & (distance[nearest] <= 45)
    if same[core].mean() < .95 or (stained & ~_spread(front, grow=True)).sum() > .05 * front.sum():
        return fail("混色或模糊")
    ys, xs = np.where(front)
    crop = front[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = crop.shape
    if not .87 <= width / height <= 1.15:
        return fail("長寬不對")
    ideals = {shape: _mask(shape, width, height) for shape in SHAPES}
    overlap = {shape: (crop & m).sum() / (crop | m).sum() for shape, m in ideals.items()}
    best = max(overlap, key=overlap.get)
    if overlap[best] < .88:
        return fail(f"輪廓不準（最像{best}，重疊 {overlap[best]:.2f}）")
    inside = _spread(ideals[best], grow=False)
    if (inside & ~crop).sum() > .03 * inside.sum():
        return fail("圖形裡有破洞或缺角")
    return {"color": list(COLORS)[nearest], "shape": best, "reason": None}


def score(images, targets):
    details, correct = [], 0
    for image, (color, shape) in zip(images, targets):
        result = judge(image)
        ok = result["color"] == color and result["shape"] == shape
        correct += ok
        details.append({"target": color + shape, "ok": bool(ok), **result})
    return {"correct": correct, "count": len(details), "rate": round(correct / len(details), 4), "details": details}


# ── 執行 ─────────────────────────────────────────────────────────────────────

def _contact_sheet(paths, path):
    columns, cell = 12, 72
    sheet = Image.new("RGB", (columns * cell, math.ceil(len(paths) / columns) * cell), "gray")
    for k, image_path in enumerate(paths):
        with Image.open(image_path) as image:
            sheet.paste(image.convert("RGB"), (k % columns * cell + 4, k // columns * cell + 4))
    sheet.save(path)


def evaluate_model(model_dir, split, out_dir, seeds=(201, 202, 203), device=None, **sampling):
    from tranning.imagegen import direct_draw
    targets, paths = combos(split), []
    for seed in seeds:
        folder = Path(out_dir) / f"{split}_{seed}"
        paths += direct_draw.generate([c + s for c, s in targets], model_dir, folder, seed=seed, device=device, **sampling)
    all_targets = targets * len(seeds)
    _contact_sheet(paths, Path(out_dir) / f"{split}.png")
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return score(images, all_targets)


def run(run_dir=RUN_DIR, variants=150, figures=4000, tokenizer_epochs=15, painter_epochs=20, batch_size=32,
        codebook_size=2048, stage1_pass=.95, device=None, pace=1.0, **model):
    from tranning.imagegen import direct_draw
    run_dir = Path(run_dir)
    print("[1/4] 準備教材", flush=True)
    data = build(run_dir / "data", variants, figures)
    first = f"{codebook_size}_{tokenizer_epochs}"  # 設定寫進資料夾名稱：改設定就重練，不會誤用舊結果
    both = f"{first}_{painter_epochs}"
    stage1, stage2, result = run_dir / f"stage1_{first}", run_dir / f"stage2_{both}", run_dir / f"result_{both}"
    result.mkdir(parents=True, exist_ok=True)
    report = {"codebook_size": codebook_size, "tokenizer_epochs": tokenizer_epochs, "painter_epochs": painter_epochs}

    def finish(message):
        report["message"] = message
        (result / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(message, flush=True)
        return report

    if (stage1 / "tokenizer.json").exists():
        print("[2/4] 第一階段已完成，略過", flush=True)
    else:
        print("[2/4] 訓練第一階段（把圖片變成圖塊編號）", flush=True)
        direct_draw.train(data / "tokenizer.json", data / "val.json", stage1, tokenizer_epochs, 0, batch_size, 1e-3,
                          patience=tokenizer_epochs, device=device, codebook_size=codebook_size, max_text=16, pace=pace,
                          **model)
    rows = json.loads(direct_draw.reconstruct(stage1, data / "val.json", result / "stage1", device=device)
                      .read_text(encoding="utf-8"))
    images = []
    for row in rows:
        with Image.open(result / "stage1" / row["image"]) as image:
            images.append(image.convert("RGB"))
    report["stage1"] = score(images, [(r["prompt"][:2], r["prompt"][2:]) for r in rows])
    print(f"      真圖還原：{report['stage1']['correct']}/{report['stage1']['count']}", flush=True)
    if report["stage1"]["rate"] < stage1_pass:
        return finish(f"第一階段沒有通過（需要 {stage1_pass:.0%}），已停止，沒有訓練第二階段。"
                      f"可以改用 --codebook-size {codebook_size * 2} 再執行一次。")

    if (stage2 / "config.json").exists():
        print("[3/4] 第二階段已完成，略過", flush=True)
    else:
        print("[3/4] 訓練第二階段（看文字作畫）", flush=True)
        direct_draw.train(data / "painter.json", data / "val.json", stage2, 0, painter_epochs, batch_size, 6e-4,
                          patience=painter_epochs, device=device, tokenizer_from=stage1, max_text=16, pace=pace, **model)

    print("[4/4] 生圖並評分", flush=True)
    for split, name in (("train", "教過的搭配"), ("dev", "沒教過的搭配")):
        report[split] = evaluate_model(stage2, split, result, device=device)
        print(f"      {name}：{report[split]['correct']}/{report[split]['count']}", flush=True)
    if min(report["train"]["rate"], report["dev"]["rate"]) < PASS_RATE:
        return finish(f"還沒有達標（兩項都要 {PASS_RATE:.0%}），test 沒有打開。請把 {result} 裡的 report.json、"
                      "train.png、dev.png 交給 Claude。")
    report["test"] = evaluate_model(stage2, "test", result, device=device)
    print(f"      最後驗收：{report['test']['correct']}/{report['test']['count']}", flush=True)
    return finish(("通過驗收。" if report["test"]["rate"] >= PASS_RATE else "最後驗收沒有通過。")
                  + f"請把 {result} 裡的 report.json 與三張 .png 交給 Claude。")


def limit_cpu(cores=0):
    """只准這個程序使用部分 CPU 核心，並降低優先權；教材、訓練、評分全程都有效。

    綁定核心由作業系統強制執行，任何函式庫開再多執行緒也超不過。預設四分之一，留空間給其他程式。
    必須在 import torch 之前呼叫，執行緒數的環境變數才會生效。回傳 (使用核心數, 全部核心數)。
    """
    total = os.cpu_count() or 1
    cores = min(cores or max(1, total // 4), total)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(cores)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        process = kernel.GetCurrentProcess()
        # 用編號最後面的核心，避開系統與前景程式常用的前幾顆
        if not kernel.SetProcessAffinityMask(process, ((1 << cores) - 1) << (total - cores)):
            raise OSError(f"無法限制 CPU 核心（Windows 錯誤 {ctypes.get_last_error()}），已停止以免佔滿 CPU")
        kernel.SetPriorityClass(process, 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-cores:])
        os.nice(5)
    return cores, total


def limit_gpu(vram_gb):
    """限制 PyTorch 能用的顯存；CUDA 本身另外約需 0.5GB，所以預設 3.5 合計約為 8GB 的一半。"""
    import torch
    free, total = torch.cuda.mem_get_info()
    if free < vram_gb * 2 ** 30:
        raise ValueError(f"顯示卡目前只剩 {free / 2 ** 30:.1f}GB 可用，可能有其他訓練正在跑；請等它結束再執行")
    torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb * 2 ** 30 / total))


def add_limits(parser):
    parser.add_argument("--batch-size", type=int, default=32, help="顯示記憶體不足時改成 16")
    parser.add_argument("--vram-gb", type=float, default=3.5, help="顯存上限（GB），預設約用 8GB 卡的一半")
    parser.add_argument("--pace", type=float, default=.6, help="顯示卡工作時間比例；調低更安靜但更慢，1 為全速")
    parser.add_argument("--cpu-cores", type=int, default=0, help="最多使用幾個 CPU 邏輯核心，預設四分之一")
    parser.add_argument("--allow-cpu", action="store_true", help="沒有 GPU 也執行（會非常慢）")


def run_limited(parser, args, work):
    """套用 CPU／顯存限制後執行 work()，常見錯誤改成看得懂的訊息。"""
    if not 0 < args.pace <= 1 or args.vram_gb <= 0:
        parser.error("--pace 必須大於 0、不超過 1，--vram-gb 必須大於 0")
    if args.cpu_cores < 0:
        parser.error("--cpu-cores 不能是負數")
    try:
        cores, total = limit_cpu(args.cpu_cores)
    except OSError as exc:
        parser.exit(1, f"錯誤：{exc}\n")
    print(f"CPU 最多使用 {cores}/{total} 個邏輯核心", flush=True)
    try:
        import torch
    except ImportError:
        parser.exit(1, "錯誤：這個 Python 沒有安裝 torch，請先啟動專案的 .venv\n")
    torch.set_num_threads(cores)
    if torch.cuda.is_available():
        print(f"使用 GPU：{torch.cuda.get_device_name()}", flush=True)
    elif not args.allow_cpu:
        parser.exit(1, "錯誤：找不到可用的 NVIDIA GPU。請確認裝的是 CUDA 版的 torch；"
                       "真的要用 CPU 請加 --allow-cpu\n")
    try:
        if torch.cuda.is_available():
            limit_gpu(args.vram_gb)
        work()
        if torch.cuda.is_available():
            print(f"最多同時保留顯存：{torch.cuda.max_memory_reserved() / 2 ** 30:.1f}GB", flush=True)
    except torch.cuda.OutOfMemoryError:
        parser.exit(1, f"錯誤：超過顯存上限 {args.vram_gb}GB。請加上 --batch-size {max(1, args.batch_size // 2)} 再執行一次\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"錯誤：{exc}\n")
    except KeyboardInterrupt:
        parser.exit(1, "\n已中斷。再執行同一行指令就會從沒做完的步驟繼續\n")


def main():
    parser = argparse.ArgumentParser(description="直接生圖第三輪：一行指令完成訓練與評分")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--codebook-size", type=int, default=2048)
    parser.add_argument("--tokenizer-epochs", type=int, default=15)
    parser.add_argument("--painter-epochs", type=int, default=20)
    add_limits(parser)
    args = parser.parse_args()
    run_limited(parser, args, lambda: run(
        args.run_dir, tokenizer_epochs=args.tokenizer_epochs, painter_epochs=args.painter_epochs,
        batch_size=args.batch_size, codebook_size=args.codebook_size, pace=args.pace))


if __name__ == "__main__":
    main()
