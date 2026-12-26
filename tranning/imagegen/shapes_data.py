"""Deterministic teaching images, never model output. No training is performed."""
import argparse, hashlib, json, math, random
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
COLORS = {"red": (220, 40, 40), "blue": (40, 80, 220), "green": (40, 170, 65), "yellow": (235, 195, 30)}
ZH = {"red": "紅色", "blue": "藍色", "green": "綠色", "yellow": "黃色", "circle": "圓形", "square": "正方形", "triangle": "三角形"}
HELD = {"dev": {"red_triangle", "blue_square"}, "test": {"green_circle", "yellow_triangle"}}

def caption(color, shape):
    return f"{ZH[color]}{ZH[shape]}"

def build(output, variants=30, seed=42):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must stay inside this project")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty dataset")
    if variants < 1 or variants > 500:
        raise ValueError("variants must be between 1 and 500")
    rng, rows, hashes = random.Random(seed), {s: [] for s in ("train", "dev", "test")}, set()
    output.mkdir(parents=True, exist_ok=True)
    for color in COLORS:
        for shape in ("circle", "square", "triangle"):
            combo = f"{color}_{shape}"
            split = next((s for s, groups in HELD.items() if combo in groups), "train")
            for index in range(variants):
                while True:
                    size, x, y = rng.randint(24, 40), rng.randint(8, 15), rng.randint(8, 15)
                    im = Image.new("RGB", (64, 64), "white")
                    draw, box = ImageDraw.Draw(im), (x, y, x + size, y + size)
                    if shape == "circle": draw.ellipse(box, fill=COLORS[color])
                    elif shape == "square": draw.rectangle(box, fill=COLORS[color])
                    else: draw.polygon([(x + size // 2, y), (x, y + size), (x + size, y + size)], fill=COLORS[color])
                    digest = hashlib.sha256(im.tobytes()).hexdigest()
                    if digest not in hashes: break
                hashes.add(digest)
                relative = f"images/{split}/{combo}_{index:03d}.png"
                dest = output / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                im.save(dest)
                rows[split].append({"image": relative, "caption": caption(color, shape), "color": color, "shape": shape,
                                    "split": split, "combo": combo, "pixel_sha256": digest,
                                    "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                                    "source": "PIL synthetic teaching image", "box": list(box)})
    for split, entries in rows.items():
        (output / f"{split}.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    spec = {"version": 1, "seed": seed, "size": 64, "variants_per_combo": variants,
            "counts": {s: len(r) for s, r in rows.items()}, "unique_pixel_hashes": len(hashes),
            "combinations": {s: sorted({e['combo'] for e in r}) for s, r in rows.items()},
            "source": "Algorithmically synthesized teaching images, NOT model generations",
            "test_policy": "Do not train on test; first real model evaluation is sealed after reporting",
            "manifests_sha256": {s: hashlib.sha256((output / f'{s}.json').read_bytes()).hexdigest() for s in rows}}
    (output / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec

def build_painter_captions(dataset, seed=11):
    """第二階段（看文字作畫）用的 painter_train.json，讓模型把「顏色」和「形狀」分開學。

    只用整句說明時，模型只看過 8 種固定搭配，容易把「正方形」記成「紅色」。這裡把 train 的說明
    隨機改成：六成整句、兩成只有顏色、兩成只有形狀；隨機圖形只標顏色（例如「紅色圖形」）。
    dev／test 的組合（例如「紅色三角形」）仍然不會以文字出現。
    """
    dataset, rng, rows = Path(dataset).resolve(), random.Random(seed), []
    for r in json.loads((dataset / "train.json").read_text(encoding="utf-8")):
        text = rng.choices([r["caption"], ZH[r["color"]], ZH[r["shape"]]], [6, 2, 2])[0]
        rows.append({"image": r["image"], "caption": text})
    for index, path in enumerate(sorted((dataset / "images/figures").glob("*.png"))):
        rows.append({"image": path.relative_to(dataset).as_posix(), "caption": ZH[list(COLORS)[index % 4]] + "圖形"})
    with (dataset / "painter_train.json").open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)
    return len(rows)


def add_random_figures(dataset, count=2400, seed=7):
    """第一階段（圖塊編碼）專用教材：四種顏色、任意大小角度的單一圖形，加上原本的 train。

    這些圖沒有形狀標籤，用來學「怎麼把邊緣畫準」；其中會有任意形狀的紅色三角形等圖，但不會標出
    dev／test 的組合名稱。輸出 tokenizer_train.json。
    """
    dataset, rng = Path(dataset).resolve(), random.Random(seed)
    target = dataset / "tokenizer_train.json"
    if target.exists():
        raise FileExistsError("tokenizer_train.json already exists")
    rows = [{"image": r["image"], "caption": r["caption"]} for r in json.loads((dataset / "train.json").read_text(encoding="utf-8"))]
    (dataset / "images/figures").mkdir(parents=True, exist_ok=True)
    for index in range(count):
        im = Image.new("RGB", (64, 64), "white")
        draw, fill = ImageDraw.Draw(im), COLORS[list(COLORS)[index % 4]]
        kind = index // 4 % 3
        if kind == 0:
            w, h = rng.randint(12, 44), rng.randint(12, 44)
            x, y = rng.randint(4, 59 - w), rng.randint(4, 59 - h)
            draw.ellipse((x, y, x + w, y + h), fill=fill)
        else:  # 任意三角形或四邊形，依角度排序避免邊線交叉
            points = [(rng.randint(5, 58), rng.randint(5, 58)) for _ in range(2 + kind)]
            cx, cy = (sum(p[k] for p in points) / len(points) for k in (0, 1))
            draw.polygon(sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx)), fill=fill)
        relative = f"images/figures/{index:05d}.png"
        im.save(dataset / relative)
        rows.append({"image": relative, "caption": "圖形"})
    target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variants", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-figures", type=int, default=0, metavar="N",
                        help="對已存在的教材加入 N 張隨機圖形，供圖塊編碼訓練")
    args = parser.parse_args()
    if args.random_figures:
        print("tokenizer_train.json:", add_random_figures(args.output, args.random_figures))
        print("painter_train.json:", build_painter_captions(args.output))
        raise SystemExit
    print(json.dumps(build(args.output, args.variants, args.seed), ensure_ascii=False, indent=2))
