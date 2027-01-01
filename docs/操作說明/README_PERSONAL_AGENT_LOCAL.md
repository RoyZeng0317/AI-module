# AI-module 本機私人助理 v0.2

在 AI-module 的根目錄開 PowerShell：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_personal_agent.ps1
```

- 不用模型：`新增待辦 明天 19:00 複習電路學`。
- 請本機 Gemma 判讀：`請理解：幫我記一筆待辦，明天 19:00 複習電路學`。
- 確認預覽的任務與日期正確，才輸入顯示的「確認 + 代碼」。可用「取消 + 代碼」撤回，代碼只能使用一次，有效 15 分鐘。
- `待辦`、`今天行程`、`準備清單`讀取的是本機待辦，**不是 Google Calendar**。

## 控制方式

使用 Python 驗證本機 Gemma 的輸出，模型不能操作鍵鼠、叫任意命令或替你輸入確認碼。真正有副作用的動作（新增／完成本機待辦）先預覽、再由本人核准。超出範圍的要求不執行；這個入口沒有寄信、刪檔、發布、付款或自動上傳的能力。

模型透過 llama.cpp CLI 的離線模式直接讀取你原本下載的 Gemma 權重；不啟動 HTTP 服務，不用 API Key。啟動器在原本的下載資料夾找 GGUF；如果移動權重，先設 `$env:AI_MODULE_DESK_GEMMA_GGUF` 為完整檔案路徑。只用固定指令時不啟動模型。資料在 `lib/agent_cor/_local_state`，被 Git 忽略；SQLite 未加密，不要拿來存密碼或金鑰。

## Duet / Muse

Claude Duet 已透過桌面介面，用虛構規格提供三項驗收建議；沒有傳私人檔案或帳密。三項已納入測試。Muse 是可選的雲端協作者，未登入、未送資料。助理內「協作範本」只顯示一份虛構文字，不會自動送出。

## 開啟電路工作台

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_circuit_workbench.ps1
```

瀏覽器開 http://127.0.0.1:8097/circuit 。電路工作台另用本機 Web 介面，不呼叫雲端模型。
若希望與既有 Web 聊天使用同埠，先設 `$env:AI_MODULE_CIRCUIT='1'`，再用原本 `start_web_gemma.ps1`，網址為 http://127.0.0.1:8080/circuit 。

## 測試

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v lib.agent_cor.test_personal_agent
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider web/backend/tests/test_circuit_workbench.py
```

## 離線行事曆準備清單

把你選擇的 `.ics` 檔放進 `lib/agent_cor/_local_state/calendar_inbox`，進助理輸入 `讀取行事曆 我的行程.ics`。不修改檔案、不呼叫 Gemma、不連 Google，不讀描述、附件或連結。預覽未來 14 天最多 25 項；只支援 UTC、台灣時區和全天事件，重複行程及其他時區會提示略過，請回原日曆查看。

## 瀏覽器入口

`powershell -NoProfile -ExecutionPolicy Bypass -File .\start_web_personal_agent.ps1 -Port 8093` 開 `http://127.0.0.1:8093/assistant`。同一站可切到 `/circuit`。網頁只連本機，模型仍用離線程式，不接外部模型 API。專案原本的聊天介面與此站使用不同埠，避免舊頁面腳本接觸私人待辦。
