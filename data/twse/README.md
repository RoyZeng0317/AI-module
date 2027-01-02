# 證交所每日行情資料庫

`twse.db`（SQLite）不在 GitHub，由 [tranning/twse_db.py](../../tranning/twse_db.py) 產生。只用 Python 內建套件，不用另外安裝。

```powershell
.\.venv\Scripts\python.exe tranning/twse_db.py update              # 第一次抓近五年；之後只補新的日子
.\.venv\Scripts\python.exe tranning/twse_db.py return 2330         # 近一年報酬
.\.venv\Scripts\python.exe tranning/twse_db.py turnover --days 20  # 近 20 個交易日成交值排行；--kind ETF、--top 50
.\.venv\Scripts\python.exe tranning/twse_db.py volatility          # 近 250 個交易日波動率排行；--lowest 由低到高
.\.venv\Scripts\python.exe tranning/twse_db.py check               # 檢查缺漏與漏掉的還原事件
```

檔案約 236MB。第一次要 1.5 到 2 小時，因為證交所會擋太快的查詢。可以隨時中斷，重跑同一行會接續。當天的行情在 17:30 以後才抓。

## 資料表

| 名稱 | 內容 |
|---|---|
| `prices` | 原始開高低收、成交股數、筆數、金額、漲跌，不改寫 |
| `adjusted` | 還原後的開高低收，以及 `raw_close`、`factor`。成交股數沒有還原 |
| `securities` | 名稱、種類、第一天與最後一天、下市日。包含已下市的股票 |
| `suspensions` | 停牌區間、天數與原因。`stop` 是空的代表還沒恢復 |
| `trading_days` | 交易日、大盤成交值與加權指數 |
| `events` | 除權息、減資、變更面額、ETF 分割的前收盤價與參考價 |

## 處理方式

- **還原**：往前還原，最新價格不變。係數是證交所公布的「參考價 ÷ 事件前收盤價」，所以現金股利、配股、現金增資、減資、分割都包含在內。有新的除權息時只重算係數。
- **停牌與無成交**：收盤價留空，不拿前一天的價格補。報酬與波動率用前一個有收盤價的日子計算。
- **缺漏**：交易日以證交所的行事曆為準。每天的個股成交值加總要和市場總計相符才存檔，所以不會留下半份資料。
- **驗證**：證交所的漲跌是和參考價比。`check` 用它反推，找出事件表沒有、但價格基準改變的日子。證交所的減資表漏了華冠（8101）2024-11-19 那次，已查證後寫在 `EXTRA_EVENTS`。

## 限制

- 只有上市證券（含 ETF、特別股、存託憑證、ETN、REIT），沒有上櫃、興櫃、權證與債券。從上櫃轉上市的股票只有上市後的資料。
- 現金增資的還原假設股東有參加認購，所以折價增資多的股票，報酬會比 Yahoo 的還原股價高。
- 改組換代號（例如併入金控）後是新的代號，兩段不會接起來。

## 直接用 SQL 查

```sql
-- 台積電近一年還原報酬（%）
SELECT (last.close / first.close - 1) * 100
FROM (SELECT close FROM adjusted WHERE code = '2330' AND close IS NOT NULL ORDER BY day DESC LIMIT 1) last,
     (SELECT close FROM adjusted WHERE code = '2330' AND close IS NOT NULL
        AND day <= (SELECT date(max(day), '-1 year') FROM prices) ORDER BY day DESC LIMIT 1) first;

-- 最新一天的股票成交值排行（億）
SELECT p.code, s.name, p.value / 1e8 FROM prices p JOIN securities s USING (code)
WHERE p.day = (SELECT max(day) FROM prices) AND s.kind = '股票' ORDER BY p.value DESC LIMIT 20;

-- 目前還在停牌的股票
SELECT x.*, s.name FROM suspensions x JOIN securities s USING (code) WHERE x.stop IS NULL AND s.kind = '股票';
```
