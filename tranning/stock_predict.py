"""以近 5 日報酬率預測下一筆收盤是否上漲。"""
import zipfile, numpy as np, xml.etree.ElementTree as ET
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / 'data' / 'Stocks Info'


def read_prices(path):
    # 兩份原始 Excel 的 A 欄為日期，L 欄為未調整收盤價。
    with zipfile.ZipFile(path) as book:
        strings = [''.join(i.itertext()) for i in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        rows = ET.fromstring(book.read('xl/worksheets/sheet1.xml')).find('{*}sheetData')
    if strings[int(rows[1][11][0].text)] != '未調整收盤價(元)':
        raise ValueError('請確認 L 欄')
    prices = []
    for row in rows[2:]:
        if not row[11].get('r').startswith('L') or row[11].get('t') == 's':
            raise ValueError(row.get('r'))
        prices.append((strings[int(row[0][0].text)], float(row[11][0].text)))
    dates, close = map(np.array, zip(*sorted(prices)))
    if len(set(dates)) != len(dates) or not np.all(np.isfinite(close) & (close > 0)):
        raise ValueError(path)
    return dates, close


def samples(close):
    returns = np.diff(close) / close[:-1]
    x = np.lib.stride_tricks.sliding_window_view(returns, 5)
    return x, (returns[5:] > 0).astype(int)


def run(path):
    dates, close = read_prices(path)
    x, y = samples(close)
    # 最後一組尚無答案，保留給 predict。其餘依目標日期切分。
    split = np.searchsorted(dates[6:], '2025/01/01')
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(x[:split], y[:split])
    test = y[split:]
    pred = model.predict(x[split:-1])
    baseline = int(y[:split].mean() > 0.5)
    labels = ['未上漲', '上漲']
    print(path.stem[:4], dates[0], dates[-1], close[-1])
    print(dates[split+6], len(test), f'準確率 {(pred == test).mean():.2%}',
          f'固定猜{labels[baseline]} {(test == baseline).mean():.2%}')
    print('下一交易日', labels[model.predict(x[-1:])[0]],
          f'上漲分數 {model.predict_proba(x[-1:])[0, 1]:.2%}')


if __name__ == '__main__':
    for code in ('2409', '6116'):
        run(DATA / f'{code}-20090105-20260929.xlsx')
