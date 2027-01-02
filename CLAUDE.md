# CLAUDE.md

給接手這個專案的 AI（Claude Code、Codex 等）的工作說明。專案是什麼、怎麼部署、目前有哪些限制，見 [README.MD](README.MD)；這份只寫規則、慣例、指令和不要踩的坑。

> 程式與這份文件不一致時，以程式為準，並把文件改對。最後核對：2027-01-02。

## 目錄(超連結)
01. [To do list](to_do_list.md)
02. [Error Log](ErrorLog.md)
03. [檔案總大綱](檔案總大綱.md)：找檔案先看這份；搬動或新增資料夾時一起更新
04. [訓練與工具指令](docs/操作說明/訓練與工具指令.md)：所有訓練、下載資料、評估的指令
05. [架構與技術債](docs/架構與技術債.md)：架構圖、資料流、依嚴重程度排序的技術債

## 接手先做的五件事

1. 讀完下面的 Rules 與「不要踩的坑」。
2. 看目前分支：`git status`、`git fetch origin`，開發都在 `feature`。
3. 要改哪個功能，先搜尋 [to_do_list.md](to_do_list.md) 和 [Agent/ErrorLog/](Agent/ErrorLog/) 裡那個功能的報告。這兩處很長，用關鍵字找，不要整份讀。
4. 確認模型檔在不在。`tranning/gpt_chat_runs/` 等權重不在 GitHub，缺檔不是程式錯誤，見 [README 部署步驟](README.MD#部署步驟)。
5. 改之前先跑那一塊的測試，記下原本就失敗的項目。

## Rules
01. 不可離開與本專案其他的資料夾內容，本專案資料夾為: "C:\Users\roy\Documents\GitHub\AI-module" 以外的內容進行任意修改，除非我本人同意授權後才可以進行
02. 我會使用繁體中文與英文進行交流討論，當我輸入中文就用中文回應，英文就用英文回應，不可以問 A 答 B ，以免 token 用量的浪費
03. 有任何錯誤就輸出到 error log 當中，紀錄錯誤點好讓我可以檢查修正
04. 我會給予修正日誌，當修正好的結果確認功能沒問題後會讓你寫入到修正日誌當中，以後未來有遇到相似的問題可以快速排查
05. 不可以觸碰到 .env 檔案，這個由我自行手動進行輸入
06. 整個專案全部禁用其他 AI 模型或是 API ，而是我要自行設計 AI 模型，不管需要多高的算力等問題，要求就是可以在 RTX 4060 8G 為上限的算力能力進行處理，目前都是屬於私人使用，不考量對外公布等任何因素問題
07. 已變更 to do list 與 error log 的紀錄，變更於目錄(超連結)當中，可以看到有 markdown 檔案
## 需求
01. [x] 指令需要加上: /model, /init, /memory 等，並且需要選項框顯示，一樣與 home_screen.py GUI 一樣可以 tab 快速鍵入 — 見 to_do_list.md #17
02. [x] 角色的部分我要求能夠另外在/character的指令部分進入這個功能(另外的 GUI 介面，不是與 home_screen.py 同一個 GUI) — 見 to_do_list.md #17
03. [x] 一般情況下都是以一般的 AI 模型進行對話 — /model 預設值、/character 未選角色時都是 sinco 一般模型，維持這個預設行為
04. [x] 對於餵養的模型學習(machine learning)部分要的是使用一般的檔案，如音訊檔案、影片檔案、文字檔案等，我手頭上沒有足夠的 json 檔案可以給予模型進行訓練，所以 train_gui.py 需要改正適用檔案格式 — 見 to_do_list.md #17（tranning/dataset_import.py）

## 指令規則（由需求 #01/#02 落實為固定規範）
01. `/model`、`/memory`、`/init` 是真正的 Python 端指令（會改變狀態/寫檔），不是 app/command/*.md 那種「讀出來塞給模型當提示詞」的指令；新增這類指令時要沿用這個區分，不要混在一起
02. 指令的引數選項（例如 `/model` 的 auto/sinco/code/nvidia）要能在輸入「/指令 」之後跳出選項框、用 Tab／上下鍵操作，跟指令名稱自動完成同一套機制（`lib/components/command.py` 的 `ARG_SUGGESTIONS`；CLI 前端對應 `lib/components/cli.py` 的 `_arg_suggestions()`）
03. `/character` 永遠開獨立的 Toplevel 視窗（`lib/components/character_browser.py`），不可以把角色清單改成塞進桌面 GUI 聊天視窗本身的分頁或面板

## Rule 06 的例外

預設用自己訓練的模型。以下是 Roy 逐項同意的例外，**不可以自行再增加**，新例外要先問：

| 例外 | 位置 | 範圍 |
|---|---|---|
| NVIDIA 雲端模型 | `lib/NVIDIA.py` | 唯一的雲端 AI。只有手動切換 `/model nvidia` 才呼叫；`auto`、`sinco`、`code` 不碰外部 AI |
| YOLO 預訓練權重 | `web/backend/detector.py`、`lib/yolo/` | 物件辨識與微調 |
| NudeNet | `web/backend/content_guard.py` | 只在管理員辨識影像時檢查內容 |
| 語音回覆 | `lib/TaiwanTTS.py`、`lib/KokoroTTS.py` | 離線、CPU，自己執行 `--download` 後才啟用。預設是台灣口音（聯發科 vits-mr）加上 Roy 選的音色 `sine`，不要改回公開模型的原音；沒下載才退回 Kokoro（大陸口音）。都從 `TaiwanTTS.reply_stream()` 呼叫。語音辨識仍是自己訓練的 |
| 本機 Gemma | `lib/llm/`、`lib/agent_cor/`、`web/backend/gemma_web.py` | 只由 `start_*.ps1` 啟動 |
| BGE 中文向量 | `tranning/prepare_contextual_model.py` | 詞義辨識 |
| Kronos（K 線預測） | `tranning/kronos_backtest.py` | 只用來回測（2027-01-02 Roy 指定），自己執行 `--download` 後才能跑。結果沒有操作價值，不要接到股票預測或聊天 |
| IndexTTS2、SDXL、LTX-Video | `lib/IndexTTS2.py`、`lib/SDXL.py`、`lib/LTXVideo.py` | 只有後端與測試，沒接到指令 |

天氣、搜尋、股價這類公開資料不是 AI，可以使用。

Rule 06 寫「不考量對外公布」，但 Roy 在 2027-01-01 決定另外做對外公開版。公開版的待辦還沒完成，**不可以自行公開或部署**。

## 分支與提交

- GitHub 只用 `main`、`develop`、`hotfix`、`release`、`feature` 五個分支，不要推送其他分支（例如 `claude/...`）。
- 開發在 `feature`，完成後開 PR 到 `develop`；通過後經 `release` 到 `main`。緊急修正從 `main` 進 `hotfix`，修好合併回 `main` 與 `develop`。
- 多項工作共用 `feature`：推送前先抓最新版並合併，不可強制推送，不可刪除這五個分支。
- 專案是公開的。不要提交帳號、金鑰、對話、Roy 的照片或錄音。
- 合併 PR、刪除分支、公開部署都要 Roy 同意。

## 做事的流程

1. **功能完成後三步驗證**：完整跑一次，主動把它弄壞，再回報做了什麼、遇到什麼錯、怎麼修。
2. 用使用者的角度找問題，並請另一個模型獨立測試。
3. 同一個問題修到第五次就停下來寫錯誤報告（錯了什麼、改了什麼、建議），存成 `Agent/ErrorLog/YYYY-MM-DD-主題.md`。
4. 做完更新 `to_do_list.md` 對應項目；`ErrorLog.md` 放摘要與報告連結。
5. 搬動檔案時，同時搜尋程式、測試、`.ps1`、`package.json` 和文件裡的舊路徑。

回報要誠實：測試通過、loss 下降都不等於模型學會了。沒驗證的就寫沒驗證。

### 訓練規則

- **每次訓練都要先問 Roy**，同意一次只算一次。產生資料、跑測試、幾分鐘內的小驗證不用。
- 顯存用約一半（4GB），一次只跑一個訓練，整台 CPU 低於 50%，保持安靜。語音與手寫加 `--gpu-memory 0.5 --gpu-load 0.6`，其他腳本先看 `--help`；共用工具是 `tranning/train_utils.py` 的 `GpuLimit`、`limit_cpu`。
- 電腦隨時可能關機，訓練要能中途存檔並接續。
- 輸出到新資料夾，不要直接蓋掉正式權重。驗收通過才換上。
- 測試集只在最後打開一次，挑版本只能用驗證集。相同或近似的資料不可以跨 train、val、test。
- 股市 2025 年後的資料、情緒的 `data/empathy/eval.json`、CIFAR-10 test 都已經看過，不要再拿來挑參數。

## 架構重點

五個介面（桌面 GUI、CLI、網頁、電腦版、手機版）都只是殼，對話邏輯只有 `tranning/chats.py` 的 `smart_reply_traced()`。**不要在任何介面另外寫一套回答邏輯。** 回答的先後順序見 [README 架構](README.MD#架構)，調整順序前要注意：

- 危機檢查永遠最先，任何模式都不能跳過。
- 情緒在上網之前，避免把難過的話拿去搜尋。
- `public=True`（使用者版）不讀路徑與網址、不執行指令、不存訓練資料。新增工具時要處理這個參數。

| 要改什麼 | 主要檔案 | 慣例 |
|---|---|---|
| 桌面 GUI | `lib/main.py`、`lib/GUI.py`、`lib/components/conversation.py` | 模型在背景執行緒跑，不要卡住 Tk 主迴圈 |
| 斜線指令 | `lib/components/command.py`（GUI）、`cli.py`（CLI）、`web/backend/local_commands.py` 的 `_run_local_command()`（網頁） | 三邊各自登記。`app/command/*.md` 只放給模型的提示詞 |
| 8080 網頁 | `web/admin/frontend/src/components/` | `action.py` 是入口，內容在 `ui_*.py`（新增檔案要同時登記到 `index.html` 與 `app.py` 的 `PUBLIC_FILES`），`script.js` 只放每秒重畫的動畫，外觀跟 `desktop/` 一致。自動唸回覆用 `/api/voice/speak` 的 `part` 一段一段拿 |
| 後端路由 | `web/backend/app.py` | 耗時工作用 `_run_on()`；會耗用量的走 `_start_charge()` |
| 帳號與權限 | `accounts.py`（使用者）、`admin_gui.py`（管理員） | 前端藏起來不夠，後端也要擋 |
| App 新功能 | 後端路由＋`desktop/Core/Feature.cs`＋`mobile/app/lib/core/features.dart` | `/api/features` 自動列出路由，按鈕跟著解鎖 |
| 手機即時問答 | `mobile/packages/live_qa`、`live_api.py`、`live_vision.py` | 畫面問題只用 YOLO 結果與規則回答，不交給看不到畫面的聊天模型 |
| 情緒與危機 | `tranning/empathy.py`、`empathy_model.py` | 新情境加在 `_SCENE_ROWS`；用「聽起來」這類推測語氣，一次只問一題；沒開口問就不給建議；改專線號碼前先查官方資料 |
| 照片辨識 | `web/backend/detector.py` | 即時畫面 `detect()`，單張照片 `detect_photo()` |
| 生圖 | `tranning/imagegen/` | 不用擴散模型。`/image` 是程式畫圖，`/image model` 是自訓模型，做不到就說明，不互相頂替 |
| 電腦操作 | `lib/screen_control/` | 每個動作都要經過 `safety.py` 的 `check_step()`；不接網頁後端 |
| 股市 | `lib/stocks_predict.py`、`tranning/stock_models.py`、`stock_daily.py`（八檔）；`market_data.py`、`market_models.py`（全市場） | 兩套分開，不要互相改動；八檔的每日紀錄要記到 2027-01-30，期間不要改 |

**程式放哪裡**：模型與訓練放 `tranning/`，`lib/` 只放介面與功能殼。`lib/Image/img.py` 是 Roy 指定的例外。其他位置見 [檔案總大綱](檔案總大綱.md#6-新檔案要放哪裡)。

### 使用者版與管理員版

同一份程式，登入後由後端用 `admin_gui.is_admin()` 決定。

- 一般使用者看不到信心度、連線、模型與錯誤原文；給他們的錯誤不可以有檔案路徑或指令。
- 開發用的畫面，網頁用 `_is_admin()`、手機用 `app.simple` 包起來。
- 管理員沒有用量上限。
- 管理員辨識影像時，女性成人內容一律阻擋，男性赤膊不算成人內容。檢查失敗時不放行。未成年或未經同意的私密影像一律不做。

## 程式慣例

- 回覆、註解、文件用繁體中文。程式寫短、寫清楚，不加用不到的彈性。
- 新函式要標型別；FastAPI 路由不標回傳型別，因為 FastAPI 會拿它改寫回應。
- 每支訓練腳本都有對應的 `test_*.py`，用合成的小資料確認流程。
- 讀寫文字檔一律加 `encoding="utf-8"`；輸出 JSON 用 `ensure_ascii=False`。
- 讀圖：後端用 `detector.load_image()`，其他地方用 `tranning/image_io.py` 的 `imread()`、`imwrite()`。`cv2.imread()` 在 Windows 讀不到中文路徑。
- JSON 紀錄檔用 `lib/components/json_store.py` 讀寫，權重用 `train_utils.save_torch()` 存，避免中途關機留下壞檔。
- 「今天、現在」用 `tranning/local_time.py`，不要直接用主機時間；雲端主機常是 UTC，會差一天。
- 給網頁顯示的文字都當成不可信，用 `textContent`，規則見 [web/SECURITY.md](web/SECURITY.md)。
- 不確定的事不要編造：查不到、沒訓練、做不到都直接說明。

## 常用指令

在專案根目錄執行。Roy 的 PowerShell 常停在別的 conda 環境，**給他的指令一律寫完整的 `.\.venv\Scripts\python.exe`**，安裝套件用 `-m pip`。

```powershell
.\install\install.ps1                                                # 安裝（沒有 NVIDIA 顯示卡加 -Cpu）
.\.venv\Scripts\python.exe web/backend/admin_gui.py --set-password   # 第一次設定管理員
.\.venv\Scripts\python.exe web/backend/app.py                        # 後端與網頁 http://localhost:8080
.\.venv\Scripts\python.exe web/backend/accounts.py --list            # 使用者帳號；--reset 帳號 可重設密碼
.\.venv\Scripts\python.exe -m lib.main                               # 桌面 GUI
.\.venv\Scripts\python.exe lib/components/cli.py                     # 終端機 CLI；--character 角色名
tailscale serve --bg 8080                                            # 讓手機連得到
```

`npm start`、`npm run gui`、`npm run cli` 是上面的簡寫，目前只在 Roy 的電腦上，`package.json` 還沒提交這些設定。

```bash
# 原生 App
dotnet run --project desktop
cd mobile/app && flutter run

# 股市（台股早上 8:25–9:00 最準；連假後加 --day YYYY-MM-DD）
python tranning/market_models.py --stock 2603 台指期 7203.T AAPL
python tranning/market_models.py --scan 台股
python lib/stocks_predict.py --stock 0050
python tranning/stock_daily.py --show
# 證交所五年日資料庫（還原、停牌、增量更新，見 data/twse/README.md）
python tranning/twse_db.py update
# Kronos 回測（需要 pip install torch einops huggingface_hub safetensors tqdm）；中斷後重跑同一行會接續
python tranning/kronos_backtest.py --download
python tranning/kronos_backtest.py

# 不用訓練就能試的功能
python -m tranning.imagegen.code_draw "天藍色背景，左上角黃色太陽，中間房子"
python tranning/circuit_ic_generator.py --ic mega2560 --out output/mega.kicad_sch --check
python tranning/data_analysis.py analyze data/mental.csv
python tranning/leakage_check.py --data-dir data/dataset
python -m lib.screen_control --preview "點擊 登入"     # 只找位置，不動滑鼠
```

訓練、下載資料、評估的完整指令在 [訓練與工具指令](docs/操作說明/訓練與工具指令.md)。

### 測試

各部分分開跑，改哪裡先跑哪裡：

```bash
python -m pytest web/backend/tests                     # 後端，約 20 秒
python -m pytest lib/components                        # 指令、CLI；需要 tkinter
python -m pytest lib/screen_control                    # 約 100 秒，用假桌面，不會動滑鼠
python -m pytest lib/test_stocks_predict.py lib/test_stocks_news.py
python -m pytest tranning/test_chats.py                # tranning/ 約 2,000 項，先跑相關的檔案
cd shape-vision && python -m pytest                    # 一定要在那個資料夾裡跑
python -m pytest web/image_processing                  # 和 AI-module-Pilot/pilot 一樣，要單獨跑
dotnet test desktop/tests
cd mobile/app && flutter analyze && flutter test
cd mobile/packages/live_qa && flutter analyze && flutter test
python web/admin/frontend/src/components/test_xss_browser.py   # 改過網頁畫面後手動跑，pytest 不會跑到
```

根目錄的 `conftest.py` 會把 pytest 暫存檔放在 `.pytest_tmp/`，跑完自動刪除。`lib/Image/AI_Human_Image_Editor` 的測試要單獨跑，並先設 `PYTHONPATH=src`。

目前已知失敗的項目列在 [README 已知限制](README.MD#已知限制)，不是你改壞的。修好後請更新那張表。

## 不要踩的坑

**環境**
- `.venv`、conda、`uv` 是不同環境。不要用 `uv sync` 管理 `.venv`，會動到手動調整過的套件。
- 不要在 Roy 的 `.venv` 直接 `pip install nudenet`，它會蓋掉現有的 OpenCV。
- 缺一個套件會讓整個測試資料夾在載入階段失敗。`tranning/` 需要 `beautifulsoup4`、`pymupdf`；CLI 需要 `prompt_toolkit`；完整跑完還要 `transformers`、`tkinter`。
- PowerShell 會把 `<` 當成運算子，給 Roy 的指令不要留角括號。

**Git 與檔案**
- `.pt`、`.task`、`.msi` 走 Git LFS。雲端環境可能推不上 LFS，小的權重可以比照 `.gitattributes` 的例外直接放進 git，大的留在本機並寫進 `.gitignore`。
- `node_modules/` 有約 9,500 個檔案被提交進來。搜尋時排除它，也不要一起改。
- 對 `memory/memory.json`、`memory/usage.json` 做 `git rm` 會在 Roy 更新時刪掉他的紀錄，要先問他。
- Roy 電腦上的 `.worktrees/`、`.claude/worktrees/` 放著訓練資料與權重，不要刪。
- `git diff` 顯示整個檔案都變了，通常只是換行符號，不要為此提交。
- `封存/` 與舊報告裡的路徑可能過期。例如 `data/pairs.json` 現在是 `data/dialogue/pairs.json`，`app/components/` 現在是 `lib/components/`。

**後端**
- `lib/components/` 和 `web/backend/` 各有一份 `conversation_store.py`，內容不同。`app.py` 開頭的 `sys.path` 順序不能調換。
- 在 `async` 路由直接跑模型會讓整個後端停住。讀寫 JSON 紀錄檔則要留在事件迴圈，避免互相覆寫。
- 不要把使用者文字直接交給 sympy 的 `parse_expr`，它內部是 `eval`。之前因此能在伺服器執行任意程式，現在靠白名單擋住。
- 不要用 IP 分辨使用者，經過 Tailscale 或代理時大家都一樣。
- `web/frontend/` 是 Firebase 的舊版頁面，不是 8080 的畫面。
- 模組載入時的全域狀態會被所有使用者共用，例如「上一題」要依帳號分開記。

**模型與資料**
- 聊天的 GRU（`chat_runs/`）已不是預設，預設是 `gpt_chat_runs/` 的 Transformer；程式碼請求仍用 `code_runs/`。兩者不能混在一起訓練。
- `transformer_chat.py` 的 `--arch modern` 與舊架構的權重不相容，載入都要走 `gpt_from_config()`。
- NudeNet 3.4.2 要傳 RGB，不是 cv2 的 BGR。
- 手寫切行不要再加亮度或擦筆畫的規則，已經修滿五次，改用自訓的 `text_lines.py`。
- 生圖評分每批要用不重疊的 seed，第六輪模型同一個 seed 換顏色會畫出相同形狀。

**股市**
- 美股日期必須早於台股日期，否則是偷看答案。準確率突然變得很高，先懷疑資料洩漏。
- Excel 的「N 日均價」「近 N 月最高／最低」含未來資訊，不可當特徵；分割、減資、停牌日要排除。
- Yahoo 把期貨的一天算到紐約半夜，匯率某天的收盤價其實是前一晚的價格，偶爾還會漏掉最後一天的收盤價。
- 新聞與同業股價試過沒有幫助，不要放進預測模型。
- 證交所會擋太快的查詢（回 307 或一頁 HTML），間隔至少 3 秒並等久一點重試；不要同時開兩個程式抓。
- 期交所網站要求真人驗證，不要繞過，改用 FinMind。
