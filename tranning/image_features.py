"""傳統影像特徵＋決策樹家族：不用神經網路的影像分類，也可當 CNN／ViT 的對照組。

特徵抓取（全部自己用 NumPy 寫，不靠預訓練模型）：
  - HOG（Histogram of Oriented Gradients，Dalal & Triggs 2005）：每個小格子裡「邊緣朝哪個方向」的統計，
    再以 2×2 格子為一組做正規化，所以對亮度變化不敏感。抓的是形狀與輪廓。
  - LBP（Local Binary Pattern，uniform 版）：每個像素和周圍 8 個鄰居比亮暗，得到 0～255 的紋理碼，
    只保留「最多兩次明暗轉換」的 58 種＋其他 1 種。抓的是紋理（毛、布、磚牆…）。
  - HSV 顏色直方圖：色相 × 飽和度 × 亮度的分佈。抓的是顏色。
  - 原本 lib/Image/img_capture_feature.py 的 Sobel 邊緣強度格子也一併保留（grid）。

分類器（scikit-learn，從零訓練）：決策樹、隨機森林、Extra Trees、梯度提升（HistGradientBoosting）、
邏輯斯迴歸（線性基準）、RBF 核 SVM。全部包在 Pipeline 裡，標準化只用訓練那一份的統計量，
所以 k-fold 時驗證集的資訊不會漏進訓練。

資料洩漏：k-fold 直接用 kfold.make_folds()，近似重複的圖片（dHash）整組放在同一份。

用法：
    # 已經分好 train/val(/test) 的資料夾：在 train 上訓練、val 上比較所有分類器
    python image_features.py --data-dir data/dataset --models all
    # 未分割（每類一個子資料夾）：分層＋分組 k-fold
    python image_features.py --source data/dataset/train --kfold 5 --models random_forest hist_gb
    # 選好分類器後，用 train＋val 訓練最終版本，最後只打開 test 一次
    python image_features.py --data-dir data/dataset --models hist_gb --save --test
    python image_features.py --predict photo.jpg
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from kfold import fold_split, make_folds
from leakage_check import DEFAULT_THRESHOLD, check_split_leakage, list_images
from train_utils import open_image

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "image_feature_runs"
FEATURE_SETS = ("hog", "lbp", "color", "grid")


# --- 特徵抓取 -------------------------------------------------------------------

def _gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return gx, gy


def hog(gray: np.ndarray, cell: int = 8, bins: int = 9, block: int = 2) -> np.ndarray:
    """無號方向（0～180 度）HOG，雙線性分配到相鄰兩個方向格，L2-Hys 區塊正規化。"""
    gx, gy = _gradients(gray.astype(np.float32))
    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180
    cy, cx = gray.shape[0] // cell, gray.shape[1] // cell
    if cy < block or cx < block:
        raise ValueError(f"圖片 {gray.shape} 太小，HOG 至少要 {cell * block}×{cell * block}")
    magnitude, angle = magnitude[:cy * cell, :cx * cell], angle[:cy * cell, :cx * cell]
    position = angle / (180 / bins)
    low = np.floor(position).astype(int) % bins
    high = (low + 1) % bins
    weight_high = position - np.floor(position)
    hist = np.zeros((cy, cx, bins), np.float32)
    rows = np.repeat(np.arange(cy * cell) // cell, cx * cell).reshape(cy * cell, cx * cell)
    cols = np.tile(np.arange(cx * cell) // cell, (cy * cell, 1))
    np.add.at(hist, (rows, cols, low), magnitude * (1 - weight_high))
    np.add.at(hist, (rows, cols, high), magnitude * weight_high)
    blocks = []
    for y in range(cy - block + 1):
        for x in range(cx - block + 1):
            v = hist[y:y + block, x:x + block].ravel()
            v = v / np.sqrt((v ** 2).sum() + 1e-6)
            v = np.minimum(v, 0.2)                      # L2-Hys：截掉特別強的邊緣，再正規化一次
            blocks.append(v / np.sqrt((v ** 2).sum() + 1e-6))
    return np.concatenate(blocks)


def _uniform_lbp_table() -> np.ndarray:
    table = np.full(256, 58, np.int64)                  # 非 uniform 的碼全部歸到第 59 格
    index = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            table[code], index = index, index + 1
    return table


_LBP_TABLE = _uniform_lbp_table()


def lbp_histogram(gray: np.ndarray, grid: int = 2) -> np.ndarray:
    """uniform LBP（8 鄰居、半徑 1），整張圖切成 grid×grid 區塊，各自做 59 格直方圖。"""
    g = gray.astype(np.float32)
    center = g[1:-1, 1:-1]
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    code = np.zeros(center.shape, np.int64)
    h, w = g.shape
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        code |= (neighbour >= center).astype(np.int64) << bit
    code = _LBP_TABLE[code]
    out = []
    for rows in np.array_split(code, grid, axis=0):
        for part in np.array_split(rows, grid, axis=1):
            hist = np.bincount(part.ravel(), minlength=59).astype(np.float32)
            out.append(hist / max(1.0, hist.sum()))
    return np.concatenate(out)


def color_histogram(rgb: np.ndarray, bins=(8, 4, 4)) -> np.ndarray:
    hsv = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV"), dtype=np.float32) / 256
    hist, _ = np.histogramdd(hsv.reshape(-1, 3), bins=bins, range=((0, 1),) * 3)
    hist = hist.ravel().astype(np.float32)
    return hist / max(1.0, hist.sum())


def edge_grid(gray: np.ndarray, cells: int = 8) -> np.ndarray:
    """img_capture_feature.py 的做法：灰階與邊緣強度各切 cells×cells 格取平均。"""
    gx, gy = _gradients(gray.astype(np.float32))
    mag = np.hypot(gx, gy)
    if min(gray.shape) < cells:
        raise ValueError(f"圖片 {gray.shape} 小於 {cells}×{cells}，無法切格子")
    def pooled(a):
        return np.array([p.mean() for r in np.array_split(a, cells, 0) for p in np.array_split(r, cells, 1)])
    return np.concatenate([pooled(gray) / 255, pooled(mag) / 255]).astype(np.float32)


def extract(image: Image.Image, size: int = 64, feature_sets=FEATURE_SETS) -> np.ndarray:
    unknown = set(feature_sets) - set(FEATURE_SETS)
    if unknown or not feature_sets:
        raise ValueError(f"特徵只能是 {FEATURE_SETS}，收到 {feature_sets}")
    rgb = np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
    gray = _gray(rgb)
    parts = {"hog": lambda: hog(gray, cell=max(4, size // 8)), "lbp": lambda: lbp_histogram(gray),
             "color": lambda: color_histogram(rgb), "grid": lambda: edge_grid(gray)}
    return np.concatenate([parts[name]() for name in feature_sets]).astype(np.float32)


def feature_layout(size: int = 64, feature_sets=FEATURE_SETS) -> list[tuple[str, int]]:
    """每一組特徵佔幾維，用來把樹模型的重要度加總回「HOG／LBP／顏色／格子」。"""
    blank = Image.new("RGB", (size, size))
    return [(name, len(extract(blank, size, (name,)))) for name in feature_sets]


def extract_many(paths: list[Path], size: int, feature_sets) -> np.ndarray:
    # open_image：轉正 EXIF 方向、透明背景當白紙、16 位元圖依比例轉 8 位元
    return np.stack([extract(open_image(path), size, feature_sets) for path in paths])


# --- 分類器 ---------------------------------------------------------------------

def make_model(name: str, seed: int = 42):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    models = {
        # 單棵樹：限制深度與葉子大小，不然會把訓練資料背起來
        "decision_tree": lambda: DecisionTreeClassifier(max_depth=14, min_samples_leaf=3, random_state=seed),
        # 隨機森林：很多棵樹，各自只看部分資料與部分特徵，再投票
        "random_forest": lambda: RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                                                        n_jobs=-1, random_state=seed),
        # Extra Trees：切點也隨機，變異更小、更快
        "extra_trees": lambda: ExtraTreesClassifier(n_estimators=400, max_features="sqrt", n_jobs=-1,
                                                    random_state=seed),
        # 梯度提升：一棵接一棵修正前面的錯（XGBoost／LightGBM 同一類），驗證集不再進步就停
        # 只有資料夠多（>1 萬筆）時才切出內部驗證集提早停；少量資料切不出每類都有的驗證集
        "hist_gb": lambda: HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, max_leaf_nodes=31,
                                                          l2_regularization=1.0, early_stopping="auto",
                                                          n_iter_no_change=20, random_state=seed),
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC(C=5.0, gamma="scale", probability=True,
                                                               random_state=seed)),
    }
    if name not in models:
        raise ValueError(f"分類器只能是 {tuple(models)}，收到 {name}")
    return models[name]()


MODEL_NAMES = ("decision_tree", "random_forest", "extra_trees", "hist_gb", "logistic", "svm_rbf")


def group_importance(model, layout) -> dict | None:
    """樹模型的特徵重要度，依特徵組加總。沒有 feature_importances_ 的模型回傳 None。"""
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return None
    out, start = {}, 0
    for name, width in layout:
        out[name] = float(values[start:start + width].sum())
        start += width
    return out


def _score(model, x, y) -> float:
    return float((model.predict(x) == y).mean())


def _fit_each(models, fit, seed):
    """逐一訓練；某個分類器失敗時記下原因、繼續下一個，不讓前面的結果白跑。"""
    for name in models:
        try:
            yield name, fit(name), None
        except ValueError as error:
            print(f"{name:14s} 失敗：{error}", flush=True)
            yield name, None, str(error)


def _need_two_classes(y, where: str):
    if len(set(y.tolist())) < 2:
        raise ValueError(f"{where} 只有一個類別，分類器沒有東西可以分")


def _warn_leakage(data_dir: Path) -> int:
    try:
        report = check_split_leakage(data_dir)
    except (OSError, ValueError) as error:
        print(f"⚠️ 資料洩漏檢查略過：{error}")
        return 0
    if report["leak_count"]:
        print(f"⚠️ train/val/test 之間有 {report['leak_count']} 處重複或近似重複的圖片，分數會偏高；"
              f"詳情：python leakage_check.py --data-dir {data_dir}", flush=True)
    return report["leak_count"]


# --- 流程 -----------------------------------------------------------------------

def _load_split(folder: Path, classes: list[str] | None = None):
    items = list_images(folder)
    if not items:
        raise ValueError(f"{folder} 底下沒有類別資料夾或圖片")
    found = sorted({c for _, c in items})
    classes = classes or found
    if set(found) - set(classes):
        raise ValueError(f"{folder} 有訓練時沒看過的類別：{sorted(set(found) - set(classes))}")
    return [p for p, _ in items], np.array([classes.index(c) for _, c in items]), classes


def compare_on_split(data_dir: Path, models=MODEL_NAMES, size: int = 64, feature_sets=FEATURE_SETS,
                     seed: int = 42) -> dict:
    """train/ 訓練、val/ 比較；test/ 不碰。"""
    data_dir = Path(data_dir)
    leaks = _warn_leakage(data_dir)
    train_paths, y_train, classes = _load_split(data_dir / "train")
    _need_two_classes(y_train, "train/")
    val_paths, y_val, _ = _load_split(data_dir / "val", classes)
    t = time.monotonic()
    x_train = extract_many(train_paths, size, feature_sets)
    x_val = extract_many(val_paths, size, feature_sets)
    print(f"特徵：{x_train.shape[1]} 維，抓取 {len(train_paths) + len(val_paths)} 張花 {time.monotonic() - t:.0f} 秒",
          flush=True)
    layout = feature_layout(size, feature_sets)
    results = []
    for name, model, error in _fit_each(models, lambda n: (time.monotonic(), make_model(n, seed).fit(x_train, y_train)),
                                        seed):
        if error:
            results.append({"model": name, "error": error})
            continue
        started, model = model
        row = {"model": name, "train_acc": _score(model, x_train, y_train), "val_acc": _score(model, x_val, y_val),
               "seconds": round(time.monotonic() - started, 1), "importance": group_importance(model, layout)}
        results.append(row)
        print(f"{name:14s} train={row['train_acc']:.3f}  val={row['val_acc']:.3f}  ({row['seconds']}s)", flush=True)
    return {"classes": classes, "dims": int(x_train.shape[1]), "leaks": leaks, "results": results}


def compare_kfold(source: Path, k: int = 5, models=MODEL_NAMES, size: int = 64, feature_sets=FEATURE_SETS,
                  seed: int = 42, threshold: int = DEFAULT_THRESHOLD, group_regex: str | None = None) -> dict:
    """分層＋分組 k-fold：近似重複的圖片整組在同一份，每份的模型都從頭訓練。"""
    folds = make_folds(Path(source), k, seed, threshold, group_regex)
    for w in folds["warnings"]:
        print(f"⚠️ {w}")
    classes = folds["classes"]
    paths = [Path(it["path"]) for it in folds["items"]]
    x = extract_many(paths, size, feature_sets)
    index = {str(p): i for i, p in enumerate(paths)}
    y = np.array([classes.index(it["label"]) for it in folds["items"]])
    _need_two_classes(y, str(source))
    results = []
    for name in models:
        scores = []
        try:
            for fold in range(k):
                train_items, val_items = fold_split(folds, fold)
                tr = [index[it["path"]] for it in train_items]
                va = [index[it["path"]] for it in val_items]
                if {folds["items"][i]["group"] for i in tr} & {folds["items"][i]["group"] for i in va}:
                    raise RuntimeError(f"fold {fold} 的群組跨到 train/val")
                scores.append(_score(make_model(name, seed).fit(x[tr], y[tr]), x[va], y[va]))
        except ValueError as error:
            print(f"{name:14s} 失敗：{error}", flush=True)
            results.append({"model": name, "error": str(error)})
            continue
        row = {"model": name, "fold_acc": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}
        results.append(row)
        print(f"{name:14s} {row['mean']:.3f} ± {row['std']:.3f}  {[round(s, 3) for s in scores]}", flush=True)
    return {"k": k, "classes": classes, "results": results, "warnings": folds["warnings"]}


def fit_final(data_dir: Path, model_name: str, out_dir: Path = DEFAULT_OUT_DIR, size: int = 64,
              feature_sets=FEATURE_SETS, seed: int = 42, open_test: bool = False) -> dict:
    """train＋val 一起訓練最終模型並存檔；open_test=True 才量 test/（只該做一次）。"""
    import joblib

    data_dir = Path(data_dir)
    leaks = _warn_leakage(data_dir)
    paths, y, classes = _load_split(data_dir / "train")
    if (data_dir / "val").is_dir():
        val_paths, y_val, _ = _load_split(data_dir / "val", classes)
        paths, y = paths + val_paths, np.concatenate([y, y_val])
    _need_two_classes(y, "train/＋val/")
    model = make_model(model_name, seed).fit(extract_many(paths, size, feature_sets), y)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": classes, "size": size, "features": list(feature_sets),
                 "name": model_name}, out_dir / "model.joblib")
    report = {"model": model_name, "n_train": len(paths), "leaks": leaks}
    if open_test:
        test_paths, y_test, _ = _load_split(data_dir / "test", classes)
        report["test_acc"] = _score(model, extract_many(test_paths, size, feature_sets), y_test)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def predict(image_path: Path, out_dir: Path = DEFAULT_OUT_DIR) -> tuple[str, float]:
    import joblib

    path = Path(out_dir) / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，請先用 --save 訓練")
    saved = joblib.load(path)
    x = extract(open_image(image_path), saved["size"], saved["features"])[None]
    label = int(saved["model"].predict(x)[0])            # 和量準確率時用同一個判斷（SVM 的機率可能和它不同）
    probs = saved["model"].predict_proba(x)[0]
    return saved["classes"][label], float(probs[label])


def main():
    parser = argparse.ArgumentParser(description="HOG／LBP／顏色特徵＋決策樹家族的影像分類")
    parser.add_argument("--data-dir", type=Path, help="已分割的資料夾（train/ val/ [test/]）")
    parser.add_argument("--source", type=Path, help="未分割的資料夾（每類一個子資料夾），搭配 --kfold")
    parser.add_argument("--kfold", type=int, metavar="K")
    parser.add_argument("--models", nargs="+", default=["all"], help=f"all 或 {' '.join(MODEL_NAMES)}")
    parser.add_argument("--features", nargs="+", default=list(FEATURE_SETS), choices=FEATURE_SETS)
    parser.add_argument("--size", type=int, default=64, help="抓特徵前縮放成 size×size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--leak-threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--group-regex")
    parser.add_argument("--save", action="store_true", help="用 train＋val 訓練最終模型（--models 只能一個）")
    parser.add_argument("--test", action="store_true", help="搭配 --save：量 test/，只該做一次")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--json", type=Path, help="另存比較結果")
    args = parser.parse_args()
    models = MODEL_NAMES if args.models == ["all"] else tuple(args.models)
    unknown = [m for m in models if m not in MODEL_NAMES]
    if unknown:
        parser.error(f"不認得的分類器 {unknown}；可用：all {' '.join(MODEL_NAMES)}")

    if args.predict:
        label, confidence = predict(args.predict, args.out_dir)
        print(f"predicted: {label}  confidence={confidence:.3f}")
        return
    if args.save:
        if not args.data_dir or len(models) != 1:
            parser.error("--save 需要 --data-dir，且 --models 只能指定一個")
        print(json.dumps(fit_final(args.data_dir, models[0], args.out_dir, args.size, args.features, args.seed,
                                   args.test), ensure_ascii=False, indent=2))
        return
    if args.test:
        parser.error("--test 要搭配 --save")
    if args.kfold:
        if not args.source:
            parser.error("--kfold 需要 --source（未分割的資料夾）")
        result = compare_kfold(args.source, args.kfold, models, args.size, args.features, args.seed,
                               args.leak_threshold, args.group_regex)
    elif args.data_dir:
        result = compare_on_split(args.data_dir, models, args.size, args.features, args.seed)
    else:
        parser.error("請給 --data-dir、--source --kfold 或 --predict")
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if all("error" in r for r in result["results"]):
        raise ValueError("所有分類器都失敗了，見上面的原因")


if __name__ == "__main__":
    from train_utils import run_cli
    run_cli(main)
