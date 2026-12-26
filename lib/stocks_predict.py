"""用過去 30 個交易日的價量，預測下一個交易日的收盤價會不會上漲。

需要的套件：pip install tensorflow pandas openpyxl
    python lib/stocks_predict.py                    # 訓練、回測、預測 6116
    python lib/stocks_predict.py --stock 2330       # 換一檔股票（data/Stocks Info/ 裡有的都可以）
    python lib/stocks_predict.py --predict          # 用上次訓練好的模型直接預測，不重新訓練

股價沒有還原除權息：超過漲跌幅上限的分割、減資會排除，但小於 10% 的除息仍會被當成下跌。
僅供學習，不是投資建議。
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "Stocks Info"
OUT_DIR = BASE_DIR / "lib" / "stocks_runs"

WINDOW = 30
FEATURES = ["漲跌幅", "收盤／當日均價", "收盤／5日均價", "收盤／20日均價", "成交值／20日均值"]
WARMUP = 19          # 20 日均線需要先有 19 天
PRICE_LIMIT = 0.1005  # 台股漲跌幅上限 10%，超過的一定是分割、減資或除權息，不是真的漲跌
LEVERAGED_LIMIT = 0.2005  # 國內兩倍槓桿 ETF（代號結尾是 L，例如 00631L）的上限是 20%
VAL_START, TEST_START = "2023-01-01", "2025-01-01"


def find_file(code, data_dir=DATA_DIR):
    """同一檔股票有多份時，用檔名結束日期最新的那份。"""
    files = sorted(Path(data_dir).glob(f"{code}-*.xlsx"), key=lambda p: p.stem.split("-")[-1])
    if not files:
        codes = sorted({p.name.split("-")[0] for p in Path(data_dir).glob("[!~]*-*.xlsx")})
        raise SystemExit(f"找不到股票 {code} 的資料，目前有：{'、'.join(codes) or '（沒有任何檔案）'}")
    return files[-1]


def read_prices(path):
    # 檔案裡的「N 日均價」「近 N 月最高／最低」是還原股價，會把日後的除權息、減資回頭算進過去，
    # 拿來當特徵等於偷看未來，所以只讀當天的原始數字，均線自己算。
    names = {"日期": "date", "未調整收盤價(元)": "close", "當日成交量": "volume", "當日成交值": "value"}
    try:
        data = pd.read_excel(path, header=1, usecols=list(names)).rename(columns=names)
    except ValueError as error:
        raise SystemExit(f"{Path(path).name} 的欄位不符，需要：{'、'.join(names)}（{error}）")
    data["date"] = pd.to_datetime(data["date"].astype(str), errors="coerce")
    for name in ("close", "volume", "value"):
        text = data[name].astype(str).str.replace(",", "")
        data[name] = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad = data.isna().any(axis=1) | (data["close"] <= 0) | (data["volume"] < 0) | (data["value"] < 0)
    if bad.any():
        # 直接刪掉會讓前後兩天被當成連續兩天，所以停下來請使用者修正。標題佔兩列，所以加 3。
        raise SystemExit(f"{Path(path).name} 第 {bad.idxmax() + 3} 列有缺漏或不合理的數字")
    if data["date"].duplicated().any():
        raise SystemExit(f"{Path(path).name} 有重複的日期")
    data = data.sort_values("date")   # 有的檔案由新到舊，有的由舊到新
    # 停牌日沒有成交，收盤價只是沿用前一天
    data = data[(data["volume"] > 0) & (data["value"] > 0)]
    return data.reset_index(drop=True)


def price_limit(code):
    return LEVERAGED_LIMIT if code.upper().endswith("L") else PRICE_LIMIT


def make_samples(data, limit=PRICE_LIMIT):
    """回傳 x、y、答案日期、答案是否可用；最後一筆的答案是還沒發生的下一個交易日。"""
    if len(data) < WARMUP + WINDOW:
        raise SystemExit(f"至少需要 {WARMUP + WINDOW} 個交易日，只有 {len(data)} 個")
    change = data["close"].pct_change().fillna(0)
    event = change.abs() > limit
    change = change.mask(event, 0)
    price = (1 + change).cumprod()    # 去掉分割、減資造成的假漲跌
    average = data["value"] / data["volume"]
    table = np.column_stack([
        change,
        data["close"] / average - 1,
        price / price.rolling(5).mean() - 1,
        price / price.rolling(20).mean() - 1,
        np.log(data["value"] / data["value"].rolling(20).mean()),
    ])[WARMUP:]
    x = np.lib.stride_tricks.sliding_window_view(table, WINDOW, axis=0).transpose(0, 2, 1)
    first = WARMUP + WINDOW           # 第一個答案所在的列
    y = (change[first:] > 0).to_numpy(int)
    return x.astype("float32"), y, data["date"][first:].to_numpy(), ~event[first:].to_numpy()


def build_model(train_x):
    from tensorflow.keras import Sequential, layers
    normalize = layers.Normalization()
    normalize.adapt(train_x)          # 平均與標準差只看訓練資料
    model = Sequential([
        layers.Input(shape=(WINDOW, len(FEATURES))),
        normalize,
        layers.LSTM(64, return_sequences=True),
        layers.LSTM(32),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def limit_cpu():
    """只用四分之一的 CPU 執行緒，訓練時電腦不會吵也不會卡。要在 TensorFlow 開始計算前呼叫。"""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(max(1, (os.cpu_count() or 4) // 4))
    tf.config.threading.set_inter_op_parallelism_threads(1)


def split_by_date(dates):
    """依時間先後切成訓練、驗證、測試，不能隨機打散，否則會用未來預測過去。"""
    is_train = dates < np.datetime64(VAL_START)
    is_test = dates >= np.datetime64(TEST_START)
    return is_train, ~is_train & ~is_test, is_test


def backtest(x, y, dates, epochs=40, verbose=2):
    """用驗證集決定訓練幾輪，再用沒看過的測試期間評分。"""
    from tensorflow.keras.callbacks import EarlyStopping
    is_train, is_val, is_test = split_by_date(dates)
    if not (is_train.any() and is_val.any() and is_test.any()):
        raise SystemExit(f"資料太短，需要從 {VAL_START} 之前涵蓋到 {TEST_START} 之後")
    model = build_model(x[is_train])
    stopper = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = model.fit(x[is_train], y[is_train], validation_data=(x[is_val], y[is_val]),
                        epochs=epochs, batch_size=128, callbacks=[stopper], verbose=verbose)
    chance = model.predict(x[is_test], verbose=0)[:, 0]
    return int(np.argmin(history.history["val_loss"])) + 1, score(y[is_train], y[is_test], chance)


def score(train_y, test_y, chance):
    """和「永遠猜訓練期間比較常見的那一邊」比較，贏不了它就等於沒有預測能力。"""
    guess = int(train_y.mean() > 0.5)
    correct, baseline = (chance >= 0.5) == test_y, test_y == guess
    difference = correct.astype(float) - baseline
    said_up = chance >= 0.5
    return {
        "days": len(test_y),
        "accuracy": float(correct.mean()),
        "baseline": float(baseline.mean()),
        "baseline_guess": "上漲" if guess else "未上漲",
        "margin": float(1.96 * difference.std() / np.sqrt(len(test_y))),   # 95% 誤差範圍
        "said_up": int(said_up.sum()),
        "said_up_correct": int(test_y[said_up].sum()),
    }


def print_score(result):
    gap = result["accuracy"] - result["baseline"]
    print(f"\n回測（{TEST_START} 之後，{result['days']} 個交易日，訓練時沒看過）")
    print(f"  模型準確率 {result['accuracy']:.1%}，永遠猜{result['baseline_guess']} {result['baseline']:.1%}，"
          f"差距 {gap * 100:+.1f} 個百分點（誤差範圍 ±{result['margin'] * 100:.1f}）")
    print(f"  模型說會漲 {result['said_up']} 天，真的漲 {result['said_up_correct']} 天")
    if gap > result["margin"]:
        print("  結論：這段期間比固定猜法好")
    elif gap < -result["margin"]:
        print("  結論：比固定猜法差，不要相信這個模型")
    elif result["margin"] == 0:
        print("  結論：模型每天都猜同一邊，等於固定猜法，沒有預測能力")
    else:
        print("  結論：和固定猜法分不出高下，還不能說它會預測")


def print_prediction(code, data, model, result):
    x = make_samples(data, price_limit(code))[0]
    chance = float(model.predict(x[-1:], verbose=0)[0, 0])
    print(f"\n{code} 資料到 {data['date'].iloc[-1]:%Y-%m-%d}，收盤 {data['close'].iloc[-1]:g} 元")
    print(f"下一個交易日預測：{'上漲' if chance >= 0.5 else '未上漲（下跌或平盤）'}")
    print(f"模型分數 {chance:.3f}（0.5 以上算上漲；這不是實際的上漲機率）")
    if result["accuracy"] - result["baseline"] <= result["margin"]:
        print("注意：回測沒有贏過固定猜法，這個預測不能當作依據。")
    print("僅供學習，不是投資建議。")
    return chance


def train(code, epochs=40, seed=0, data_dir=DATA_DIR, out_dir=OUT_DIR, verbose=2):
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    data = read_prices(find_file(code, data_dir))
    x, y, dates, usable = make_samples(data, price_limit(code))
    known_x, known_y = x[:-1][usable], y[usable]
    best, result = backtest(known_x, known_y, dates[usable], epochs, verbose)
    print_score(result)

    # 回測完，用全部資料以同樣輪數重新訓練，預測時才學得到最近的走勢
    print(f"\n用全部資料重新訓練 {best} 輪，供預測使用（上面的準確率是重新訓練前量的）…")
    model = build_model(known_x)
    model.fit(known_x, known_y, epochs=best, batch_size=128, verbose=0)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / f"{code}.keras")
    info = {"epochs": best, "trained_to": f"{data['date'].iloc[-1]:%Y-%m-%d}", "backtest": result}
    (out_dir / f"{code}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return print_prediction(code, data, model, result)


def predict(code, data_dir=DATA_DIR, out_dir=OUT_DIR):
    from tensorflow import keras
    path = Path(out_dir) / f"{code}.keras"
    if not path.exists():
        raise SystemExit(f"還沒訓練過 {code}，請先執行：python lib/stocks_predict.py --stock {code}")
    data = read_prices(find_file(code, data_dir))
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        trained_to, result = info["trained_to"], info["backtest"]
        model = keras.models.load_model(path)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"{code} 的模型檔損壞，請重新訓練：python lib/stocks_predict.py --stock {code}"
                         f"（{type(error).__name__}）")
    print(f"使用訓練到 {trained_to} 的模型")
    print_score(result)
    return print_prediction(code, data, model, result)


def main():
    parser = argparse.ArgumentParser(description="預測下一個交易日會不會上漲（僅供學習，不是投資建議）")
    parser.add_argument("--stock", default="6116", help="股票代號，預設 6116")
    parser.add_argument("--predict", action="store_true", help="用上次訓練好的模型，不重新訓練")
    parser.add_argument("--epochs", type=int, default=40, help="最多訓練幾輪，沒進步會提早停")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.stock.isalnum():
        parser.error("--stock 只能是股票代號，例如 6116")
    args.stock = args.stock.upper()   # 00631l 也能用
    if args.epochs < 1:
        parser.error("--epochs 至少要 1")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("--seed 不能是負數或超過 2**32")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    limit_cpu()
    if args.predict:
        predict(args.stock)
    else:
        train(args.stock, args.epochs, args.seed)


if __name__ == "__main__":
    main()
