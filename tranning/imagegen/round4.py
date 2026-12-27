"""直接生圖第四輪：沿用第三輪通過的第一階段，只重新訓練第二階段（看文字作畫）。

第三輪多數圖看得出顏色和形狀，但畫不準，沒教過的搭配會混色。這一輪改了：
- 位置與大小每輪重新隨機（第三輪每種搭配固定 150 張，重複看 20 次）
- 只說顏色、只說形狀的比例由 40% 提高到 60%，讓兩者分開學
- 圖塊位置分成「第幾列、第幾行」來學，並在訓練時混入少量錯誤前文，讓模型學會把畫歪的拉回來

需要第三輪的 direct_runs/round3（教材與第一階段）。在專案根目錄執行：
    python -m tranning.imagegen.round4

挑選模型與生圖設定只看教過的搭配，成績用另一組全新的 seed；兩項都達標才會打開 test。
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from tranning.imagegen import round3 as r3

RUN_DIR = Path(__file__).resolve().parent / "direct_runs" / "round4"
CAPTION_WEIGHTS = (4, 3, 3)  # 顏色＋形狀、只說顏色、只說形狀
SETTINGS = [{"temperature": t, "top_k": 8, "guidance": g} for t, g in
            ((.85, 1.5), (.7, 1.5), (1.0, 1.5), (.85, 1.0), (.7, 1.0), (.5, 1.0))]
PICK_SEEDS, FINAL_SEEDS = (201, 202, 203), (401, 402, 403, 404, 405)


def make_redraw(val_manifest, variants=150, figures=4000, seed=4, shape_weights=None):
    """回傳 redraw(輪數)：每輪都是新畫的圖，且不會畫出驗證用的那幾張。

    shape_weights（形狀 -> 倍數）只改變各形狀的比例，總張數不變。
    """
    from torchvision.transforms.functional import pil_to_tensor
    import torch
    val_manifest = Path(val_manifest)
    reserved = set()
    for row in json.loads(val_manifest.read_text(encoding="utf-8")):
        with Image.open(val_manifest.parent / row["image"]) as image:
            reserved.add(image.convert("RGB").tobytes())

    pairs = r3.combos("train")
    weights = [(shape_weights or {}).get(shape, 1) for _, shape in pairs]
    # 依累計比例取整數，加總剛好等於 variants * 搭配數
    edges = [round(variants * len(pairs) * sum(weights[:i]) / sum(weights)) for i in range(len(pairs) + 1)]
    counts = [b - a for a, b in zip(edges, edges[1:])]

    def redraw(epoch):
        rng = random.Random(f"{seed}-{epoch}")
        images, captions = [], []
        for (color, shape), count in zip(pairs, counts):
            made = 0
            while made < count:
                size = rng.randint(22, 44)
                image = r3.draw_shape(color, shape, rng.randint(4, 59 - size), rng.randint(4, 59 - size), size)
                if image.tobytes() in reserved:
                    continue
                made += 1
                images.append(pil_to_tensor(image))
                captions.append(rng.choices([color + shape, color, shape], CAPTION_WEIGHTS)[0])
        for index in range(figures):
            image, color = r3.draw_figure(rng, index)
            images.append(pil_to_tensor(image))
            captions.append(color + "圖案")
        return torch.stack(images), captions

    return redraw


def run(run_dir=RUN_DIR, source=r3.RUN_DIR, stage1="stage1_2048_15", epochs=80, variants=150, figures=4000,
        batch_size=32, pace=1.0, device=None, settings=SETTINGS, pick_seeds=PICK_SEEDS, final_seeds=FINAL_SEEDS,
        held_seeds=None, lr=6e-4, painter_from=None, shape_weights=None, **model):
    """held_seeds：沒教過的搭配（dev、test）用的 seed，不給就跟 final_seeds 相同。"""
    from tranning.imagegen import direct_draw
    run_dir, data, stage1 = Path(run_dir), Path(source) / "data", Path(source) / stage1
    for needed in (data / "done.json", stage1 / "tokenizer.json"):
        if not needed.exists():
            raise ValueError(f"找不到第三輪的檔案：{needed}。請先執行 python -m tranning.imagegen.round3")
    stage2, result = run_dir / f"stage2_{epochs}", run_dir / f"result_{epochs}"
    result.mkdir(parents=True, exist_ok=True)

    if (stage2 / "config.json").exists():
        print("[1/3] 第二階段已完成，略過", flush=True)
    else:
        print("[1/3] 訓練第二階段（看文字作畫，每輪都是新畫的圖）", flush=True)
        redraw = make_redraw(data / "val.json", variants, figures, shape_weights=shape_weights)
        # 挑最好的一輪只看教過的搭配；沒教過的搭配完全不參與挑選，成績才可信
        taught = {c + s for c, s in r3.combos("train")}
        rows = json.loads((data / "val.json").read_text(encoding="utf-8"))
        val = data / "val_taught.json"
        val.write_text(json.dumps([r for r in rows if r["caption"] in taught], ensure_ascii=False), encoding="utf-8")
        direct_draw.train(data / "painter.json", val, stage2, 0, epochs, batch_size, lr,
                          patience=epochs, device=device, tokenizer_from=stage1, pace=pace, redraw=redraw,
                          painter_from=painter_from,
                          **{"max_text": 16, "grid_pos": True, "token_noise": .05, **model})

    print("[2/3] 挑選生圖設定", flush=True)
    tried = []
    for index, setting in enumerate(settings):
        tried.append({**setting, "train": r3.evaluate_model(stage2, "train", result / f"pick_{index}", pick_seeds,
                                                            device, **setting)["rate"]})
        print(f"      {tried[-1]}", flush=True)
    best = max(range(len(settings)), key=lambda i: tried[i]["train"])
    report = {"epochs": epochs, "tried": tried, "setting": settings[best]}

    print("[3/3] 用全新的 seed 評分", flush=True)
    for split, name in (("train", "教過的搭配"), ("dev", "沒教過的搭配"), ("test", "最後驗收")):
        if split == "test" and min(report["train"]["rate"], report["dev"]["rate"]) < r3.PASS_RATE:
            break
        seeds = final_seeds if split == "train" else held_seeds or final_seeds
        report[split] = r3.evaluate_model(stage2, split, result, seeds, device, **settings[best])
        print(f"      {name}：{report[split]['correct']}/{report[split]['count']}", flush=True)
    if "test" not in report:
        report["message"] = f"還沒有達標（兩項都要 {r3.PASS_RATE:.0%}），test 沒有打開。"
    else:
        report["message"] = "通過驗收。" if report["test"]["rate"] >= r3.PASS_RATE else "最後驗收沒有通過。"
    (result / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{report['message']}結果在 {result}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="直接生圖第四輪：沿用第三輪的第一階段，重新訓練第二階段")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--source", type=Path, default=r3.RUN_DIR, help="第三輪的資料夾")
    parser.add_argument("--epochs", type=int, default=80)
    r3.add_limits(parser)
    args = parser.parse_args()
    r3.run_limited(parser, args, lambda: run(args.run_dir, args.source, epochs=args.epochs,
                                             batch_size=args.batch_size, pace=args.pace))


if __name__ == "__main__":
    main()
