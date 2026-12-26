# 網頁 `/data split` 拆分圖片資料夾失敗（2026-12-26）

- 錯了什麼：根目錄的葡萄酒決策樹練習 `data_split.py` 跟 `tranning/data_split.py` 同名。後端先找根目錄，載入練習檔，
  接著因為沒有 `wine.csv` 而失敗。CSV、JSON 等表格的拆分不受影響。
- 改了什麼：練習檔改名為 `wine_decision_tree.py`，內容沒有改（Roy 同意）。
- 怎麼測的：`web/backend/tests/test_data_split_command.py` 從網頁指令拆分圖片資料夾，改回舊檔名會失敗。
- 建議：根目錄新增練習檔時，不要用 `tranning/` 已有的檔名；測試會檢查。
