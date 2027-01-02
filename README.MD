# AI-module（Sinco）

自己設計、自己訓練的個人 AI 助理。能聊天、讀懂情緒、查網路、辨識影像與手寫、聽說中文、畫簡單圖形、預測股市漲跌、操作電腦。所有模型都以一張 RTX 4060 8GB 能訓練為上限，推論在自己的電腦上執行。

這份文件給第一次接觸專案的人和 AI 看。要動手改程式前，再讀 [CLAUDE.md](CLAUDE.md)（規則、慣例、不要踩的坑）。

- [快速開始](#快速開始)
- [架構](#架構)
- [功能與目前程度](#功能與目前程度)
- [資料來源](#資料來源)
- [部署步驟](#部署步驟)
- [測試](#測試)
- [已知限制](#已知限制)
- [文件地圖](#文件地圖)

> 最後核對：2027-01-02，以 `feature` 分支為準。安裝、啟動與測試在乾淨的 Linux（Python 3.13、CPU）實際跑過；Windows 安裝腳本、App 建置與標「未驗證」的項目這次沒有重跑。

## 快速開始

需要 Python 3.10 以上、Git 與 [Git LFS](https://git-lfs.com)。完整步驟見 [部署步驟](#部署步驟)。

```powershell
git lfs install
git clone https://github.com/RoyZeng0317/AI-module.git
cd AI-module
.\install\install.ps1                                                 # 建立 .venv 並安裝套件；沒有 NVIDIA 顯示卡加 -Cpu
.\.venv\Scripts\python.exe web/backend/admin_gui.py --set-password    # 第一次要設定管理員帳號
.\.venv\Scripts\python.exe web/backend/app.py                         # 開 http://localhost:8080
```

⚠️ **剛下載的專案還不能自由聊天。** 聊天主模型 `tranning/gpt_chat_runs/`（`model.pt` 約 70MB）不在 GitHub 上，要從 Roy 的電腦複製或重新訓練。少了它，打招呼、情緒回應、查天氣等仍可用，其他問題會回「Sinco 暫時沒辦法處理」（管理員會看到「Transformer 模型尚未訓練」）。

## 架構

```
 桌面 GUI        終端機 CLI       網頁 :8080      電腦版 App       手機版 App
 lib/main.py     lib/components/  web/admin/      desktop/         mobile/app/
 (Tkinter)       cli.py           (PyScript)      (C# Avalonia)    (Flutter)
     │                │               └───────┬───────┴────────────────┘
     │ 直接匯入        │ 直接匯入               │ HTTP / WebSocket，要登入
     │                │               web/backend/app.py（FastAPI）
     └────────────────┴───────────────────────┤
                                              ▼
                     tranning/chats.py  smart_reply_traced()
                          唯一的對話邏輯，依序嘗試下面各步
```

五個介面只負責畫面，回答都來自 `smart_reply_traced()`。一句話會依序經過：

| 順序 | 步驟 | 程式 | 方式 |
|---|---|---|---|
| 1 | 空白訊息檢查、**危機關懷**（任何模式都最先） | `empathy.py` | 自訓模型＋規則 |
| 2 | 固定工具：電學公式、找圖、時間、天氣、股市、影片、出題解題、明確的「搜尋 X」 | `tools.py` 的 `route_reply()` | 規則＋公開資料 |
| 3 | 分析或拆分資料檔（公開版停用） | `data_analysis.py` | 程式計算 |
| 4 | 管理員選了 `/model nvidia` 才走 | `lib/NVIDIA.py` | 外部雲端 |
| 5 | 程式碼請求：先找現成範例，找不到才生成 | `code_retrieval.py`、`code_runs/` | 檢索＋自訓 GRU |
| 6 | 情緒與需求 | `empathy.py`、`empathy_model.py` | 自訓模型＋人工寫的句子 |
| 7 | 需要事實的問題自動上網 | `search_intent.py`、`web_answer.py` | 自訓分類器＋摘句 |
| 8 | 選了角色時用角色卡回答 | `persona_chat.py` | 檢索＋改寫 |
| 9 | 一般聊天：先比對審核過的句型，再交給模型 | `chat_quality.py`、`transformer_chat.py` | 自訓 Transformer |

程式沒有寫資料夾的都在 `tranning/`。完整的架構圖與資料流見 [架構與技術債](docs/架構與技術債.md)。

### 網頁後端

`web/backend/app.py` 同時提供網頁畫面與 API。同一個網址、同一份程式，登入後由後端決定看到哪一版：

- **使用者版**：自己註冊帳號（`accounts.py`，存在 `memory/accounts.db`）。看不到信心度、模型選擇、連線狀態與錯誤原文，24 小時上限 20,000 字、每則 4,000 字、每分鐘 20 次。
- **管理員版**：帳號在後端電腦用 `admin_gui.py --set-password` 設定，有全部功能，沒有用量上限。

| 路由 | 用途 |
|---|---|
| `/api/account/*`、`/api/admin/*` | 註冊登入；管理員登入、背景、使用量 |
| `/api/chat`、`/api/conversations*` | 聊天與對話紀錄 |
| `/api/detect`、`/ws/detect` | 單張照片、即時畫面的物件偵測 |
| `/api/live/*`、`/ws/live` | 手機即時影像問答（`live_api.py`、`live_vision.py`） |
| `/api/voice/transcribe`、`/api/voice/speak` | 語音轉文字、文字轉語音（沒有模型時回 503） |
| `/api/features` | 列出這台伺服器有哪些功能，兩個 App 靠它決定按鈕要不要鎖住 |

聊天、看圖、檔案處理各有一條專用執行緒，依序執行，不會同時搶顯示卡。

### 資料夾

| 資料夾 | 內容 |
|---|---|
| `tranning/` | 所有模型、訓練程式、測試與權重（`*_runs/`）。資料夾名稱就是這樣拼，不要改 |
| `lib/` | 桌面 GUI、CLI、電腦操作、股票預測、外部模型例外 |
| `web/` | `backend/` 後端、`admin/frontend/` 8080 網頁、`frontend/` Firebase 舊版靜態頁 |
| `desktop/`、`mobile/` | 電腦版與手機版 App |
| `data/` | 訓練資料 |
| `memory/` | 執行時的記憶、帳號、用量，不要手動搬 |
| `Agent/ErrorLog/` | 每項功能的測試與錯誤報告 |

完整的檔案位置見 [檔案總大綱.md](檔案總大綱.md)。

## 功能與目前程度

數字都來自專案內的報告。沒有列數字的代表還沒量過，不代表準確。

| 功能 | 使用方式 | 目前程度 |
|---|---|---|
| 一般聊天 | 各介面直接輸入 | **未達標**，不在教材裡的問題常答非所問（2026-10-28 Roy 確認） |
| 情緒與需求 | 直接說 | 盲測 300 題：情緒 66%、需求 75%；隱晦的危機說法 40 題抓到 31 題，**不能當安全網** |
| 上網查資料 | 問事實問題或「搜尋 X」 | 該上網的 60 題有 58 題會查；只摘句，不統整也不判斷真假 |
| 語音辨識 | `/voice`、麥克風按鈕 | 測試錄音字錯誤率 28%，多半是同音字選錯；真實麥克風還沒驗收 |
| 語音回覆 | 同上；網頁會自動唸出回覆，可以關閉 | 現成的離線模型，台灣口音，加上 sinco 的音色「共鳴」。沒下載時退回 Kokoro（中國大陸口音） |
| 物件辨識 | 影像辨識頁、`/see` | 現成 YOLO，約一半的物品特寫仍會認錯；不讀字、不認人 |
| 手寫辨識 | `swin_handwriting.py --read` | 測試錯誤率：英文 8.5%、簡體 4.1%、單行算式 11%；一張真人照片 27%。沒有接進介面 |
| 生圖 | `/image <描述>`（GUI、CLI） | 規則式程式畫圖，可用；`/image model` 只會在白底畫一個單色圖形，通過率約 96% |
| 股市漲跌預測 | 聊天直接問，或下方指令 | 2025 年後每天都猜：台指期 75%、台股個股 60%、日股個股 58%、美股個股 51%（等於丟銅板）。**不是投資建議** |
| 電腦操作 | `/control`（GUI、CLI）、電腦版 App | 固定句型，靠比對螢幕文字；還沒在 Windows 驗收 |
| 模型的 Linux 電腦 | `/cloud`（GUI、CLI），需要 Docker | 同上 |
| 電路圖 | `tranning/circuit_ic_generator.py` | 可產生 ATmega328P、ATmega2560、ESP32、Pi 5 的最小系統 KiCad 原理圖，規則檢查 0 錯誤 |

## 資料來源

### 執行時連線的公開資料

| 用途 | 來源 |
|---|---|
| 天氣 | wttr.in |
| 搜尋與百科 | DuckDuckGo、Bing RSS、維基百科；有設 `SERPER_API_KEY` 時改用 Serper |
| 圖片、影片 | 360 圖片、Bing 圖片、YouTube 搜尋頁 |
| 大盤即時報價 | 證交所 `mis.twse.com.tw` |
| 股價與指數 | Yahoo Finance；美股備用來源是 Hugging Face `defeatbeta/yahoo-finance-data` |
| 上市股票五年日資料庫 | 臺灣證券交易所官網（每日行情、除權息、減資、分割、暫停交易），見 [說明](data/twse/README.md) |
| 台指期（含夜盤） | FinMind `TaiwanFuturesDaily`，次數上限用完會回 402 |
| 股票新聞 | Google News RSS，只看標題 |
| 連線國別 | 專案內附的 DB-IP Lite 資料庫 |

### 訓練資料

「不在 GitHub」的資料要用該程式的 `--download` 或匯入工具重新取得。

| 用途 | 來源 | 授權或限制 | 在 GitHub？ |
|---|---|---|---|
| 聊天問答 `data/dialogue/pairs.json`（742 筆）、程式碼 `data/technical/code_pairs.json`（118 筆） | 自己編寫與審核 | 專案所有 | 是 |
| 多輪對話 `data/context_dialogues_v2/` | `context_dialogues_v2.py` 產生 | 專案所有 | 是 |
| 中文語料 `data/corpus_zh_starter.txt` | 中文維基百科 440 篇（`build_corpus.py`） | CC BY-SA | 是 |
| 情緒 | PsyQA、SMP2020、Multi-Emotion Dialogue、EmpatheticDialogues、GoEmotions、LCCC、百科問答，加上自編句子 | **部分限研究或非商業** | 只有自編與評估題 |
| 上網判斷 | DRCD、SQuAD、NQ-open、WebQA、百科問答、LCCC、GoEmotions | CC BY-SA、Apache 2.0、MIT，見 [說明](data/web_search/README.md) | 只有評估題 |
| 斷詞 | SIGHAN 2005 icwb2（中研院、香港城大、微軟、北大） | 研究用 | 否 |
| 語音辨識 | Common Voice 25 zh-TW 台灣口音 | CC0 | 否 |
| 手寫 | IAM、CASIA-HWDB、繁體單字圖、Google MathWriting | **非商業**（IAM、CASIA 限研究；後兩者 CC BY-NC-SA 4.0） | 否 |
| 股票 | `data/Stocks Info/` 的 Excel（Roy 提供）、`data/stock_lists/universe.csv`（7,052 檔清單） | 資料商條款未確認 | 是 |
| 物品標註 `data/object_detection/` | Roy 拍攝與標註 | 專案所有 | 是 |
| 影像分類練習 `data/dataset/` | 程式合成的色塊，不是真實照片 | 專案所有 | 是 |
| 生圖教材 `data/imagegen_shapes/` | 程式產生 | 專案所有 | v1 是 |
| 電學題庫 `data/basic_electricity/`、`data/electricity_open/` | Roy 提供的教材與自編題，見各資料夾說明 | 原始附件不公開 | 只有整理後的題目 |

`data/mental_statements_raw.csv` 的出處沒有紀錄，用它訓練或公開前要先查清楚。

### 不是自己訓練的模型

專案原則是全部自己訓練。下面是 Roy 同意的例外：

| 模型 | 用途 | 何時啟用 |
|---|---|---|
| YOLO11、YOLO26、YOLOv8 OIV7（Ultralytics，AGPL-3.0） | 物件辨識 | 預設使用，照片模型第一次使用時下載約 120MB |
| NudeNet | 管理員影像內容檢查 | 管理員辨識影像時 |
| 聯發科 vits-mr（Apache 2.0），讀音用小麥注音詞庫（MIT） | 語音回覆，台灣口音 | 自己執行下載後 |
| Kokoro v1.1-zh（Apache 2.0） | 語音回覆的備用聲音，中國大陸口音 | 自己執行下載後，而且沒有上面的台灣口音時 |
| NVIDIA 雲端模型 | `/model nvidia` | 手動切換，會把訊息傳到外部 |
| Gemma 3 4B | `/model gemma`、離線個人助理 | 用 `start_web_gemma.ps1` 等腳本啟動時 |
| BGE small zh | 詞義辨識實驗 | 自己執行下載後 |
| Kronos（K 線預測） | 只做過台股回測，結果沒有操作價值，沒有接到任何功能，見 [報告](Agent/ErrorLog/2027-01-02-Kronos回測.md) | 自己執行下載後 |
| IndexTTS2、SDXL、LTX-Video | 語音、生圖、影片 | 只有後端程式，沒有接到指令 |

## 部署步驟

| 情況 | 用哪一種 |
|---|---|
| 正式上線，或要換一台主機 | [A. Docker](#a-docker正式環境) |
| 在自己的 Windows 電腦上開發，或要用顯示卡 | [B. 直接安裝](#1-安裝後端windows) |

目前實際使用的是 B，自己的電腦當伺服器。[公開給外人使用之前](#公開給外人使用之前)還有事情要處理。

### A. Docker（正式環境）

需要 [Docker Desktop](https://www.docker.com/products/docker-desktop/)（Linux 裝 Docker Engine 與 Compose）、Git LFS、約 15GB 硬碟空間與 4GB 記憶體。容器版只用 CPU。

```bash
git lfs pull                                     # 沒下載模型檔時，建置會停下來提醒
cp .env.example .env                             # 選用；Windows 用 Copy-Item .env.example .env
docker compose up -d --build --wait              # 第一次要下載套件與模型，之後很快
docker compose exec backend python web/backend/admin_gui.py --set-password    # 第一次設定管理員
docker compose exec backend python lib/TaiwanTTS.py --download                # 選用：語音回覆，約 145MB
python web/backend/check_deploy.py http://localhost:8080                      # 主要功能各試一次
```

打開 `http://localhost:8080`。一般聊天需要 `tranning/gpt_chat_runs/`，它不在 GitHub，也不會放進映像檔；放在原本的位置就會自動掛載，放別處時在 `.env` 設 `SINCO_CHAT_MODEL`。

| 要做的事 | 指令 |
|---|---|
| 看狀態、看紀錄 | `docker compose ps`、`docker compose logs -f` |
| 更新到新版 | `git pull`、`git lfs pull`、`docker compose up -d --build --wait` |
| 退回舊版 | `git checkout 舊的版本`，再執行 `docker compose up -d --build --wait` |
| 停止 | `docker compose down`。**不要加 `-v`**，那會刪除所有帳號與對話 |
| 備份帳號、對話、用量 | 先 `docker compose stop`，再 `docker compose cp backend:/app/memory ./memory-backup`，最後 `docker compose start` |
| 還原備份 | 先 `docker compose stop`，再 `docker compose cp ./memory-backup/. backend:/app/memory`、`docker compose run --rm --user root --cap-add ALL backend chown -R sinco:sinco /app/memory`（少了這步會無法寫入），最後 `docker compose start` |

容器版的資料和 B 的 `memory/` 是分開的。`.env` 的每一項都寫在 [.env.example](.env.example)。在容器裡用 `/learn approve` 核准的教材，重建容器後會消失，請在原本的專案核准。

**健康檢查**：`/api/health` 代表程式還活著；`/api/health/ready` 會檢查資料夾能不能寫入、帳號資料庫、網頁檔案，有問題回 503。兩個都不用登入。Docker 每 30 秒檢查一次，`docker compose ps` 會顯示 `healthy` 或 `unhealthy`；程式當掉會自動重啟，`unhealthy` 只會標示，不會重啟。

**紀錄**：每筆一行，格式統一為「時間 等級 來源 [請求編號] 內容」。同一個請求的編號相同，也會在回應標頭 `X-Request-ID`。不記訊息內容與網址參數。`LOG_LEVEL` 調整詳細程度，`LOG_FORMAT=json` 改成給收集工具讀的格式。

```
2027-01-02T20:20:13+08:00 INFO sinco.access [d0da2df569a8] POST /api/chat 200 294ms 172.31.250.1
```

**對外連線**：預設只有這台電腦連得到。對外要有 HTTPS，做法見 [第 3 節](#3-讓手機或外面連得到)的 Tailscale，或放在 Caddy、Nginx 這類反向代理後面（要轉送 WebSocket，並帶上 `X-Forwarded-Proto`）。不要把 `SINCO_BIND` 設成 `0.0.0.0` 直接對外，密碼會沒有加密。

**自動檢查**：PR 會跑全部 Python 測試、建置映像檔、真的啟動並各功能試一次（[backend.yml](.github/workflows/backend.yml)）。合併到 `main` 或 `release` 後可以自動把映像檔放到 GitHub Container Registry，預設關閉：在 GitHub 的 Settings → Secrets and variables → Actions → Variables 新增 `PUBLISH_IMAGE`，值填 `true`。專案是公開的，映像檔也可能是公開的，開啟前先確認 [公開前待辦](#公開給外人使用之前)。還沒有固定的主機，所以不會自動部署。

### 1. 安裝後端（Windows）

1. 安裝 Python 3.10 以上與 Git LFS，依 [快速開始](#快速開始) 下載專案。
2. 執行 `.\install\install.ps1`。它會建立 `.venv`，安裝 CUDA 版 PyTorch、`web/backend/requirements.txt` 與桌面版需要的套件。PowerShell 不准執行腳本時用
   `powershell -ExecutionPolicy Bypass -File .\install\install.ps1`。
3. 補上腳本沒有安裝、特定功能才需要的套件：

   | 功能 | 指令（前面加 `.\.venv\Scripts\python.exe -m`） |
   |---|---|
   | 下載語音回覆的聲音（約 145MB） | 直接執行 `.\.venv\Scripts\python.exe lib/TaiwanTTS.py --download` |
   | 電腦操作 | `pip install -r lib/screen_control/requirements.txt` |
   | 文件檢索（RAG） | `pip install chromadb` |

4. 確認 LFS 檔案真的下載了：`git lfs pull`。`.pt` 檔只有一百多個位元組就是沒下載到。
5. 補上不在 GitHub 的檔案，需要哪個功能才補哪個：

   | 檔案 | 少了會怎樣 | 取得方式 |
   |---|---|---|
   | `tranning/gpt_chat_runs/` | 一般聊天不能用 | 從 Roy 的電腦複製，或依 [訓練指令](docs/操作說明/訓練與工具指令.md) 重練 |
   | `tranning/swin_handwriting_runs/` | 手寫辨識不能用 | 同上 |
   | `tranning/imagegen/direct_runs/default/` | `/image model` 不能用 | 同上 |
   | `tranning/segmenter_runs/` | 細粒度斷詞不能用 | `segmentation_data.py --download`、`--build`，CPU 約 8 分鐘 |
   | `lib/.env` | `/model nvidia` 不能用 | 由 Roy 自己填寫 `NVIDIA_API_KEY` |

### 2. 啟動與登入

```powershell
.\.venv\Scripts\python.exe web/backend/admin_gui.py --set-password   # 只需要一次
.\.venv\Scripts\python.exe web/backend/app.py
```

- 打開 `http://localhost:8080`，用管理員帳號登入。沒登入不能使用，後端重開後管理員要重新登入。
- 網頁的執行環境（PyScript）從網路載入，第一次打開需要能上網。
- 使用者忘記密碼：`web/backend/accounts.py --reset 帳號`；列出帳號用 `--list`。

Linux、macOS 沒有安裝腳本，手動建立環境即可：

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision -r web/backend/requirements.txt pymupdf prompt_toolkit rich
.venv/bin/python web/backend/app.py
```

### 3. 讓手機或外面連得到

後端只接受本機連線。建議用 Tailscale，連線有加密：電腦和手機都登入後，在電腦執行 `tailscale serve --bg 8080`，再把它顯示的 `https://….ts.net` 網址填進 App 的「設定」。

要掛在子路徑（例如 `/AI-Module`）時，啟動前設定環境變數 `MOUNT_PREFIX=/AI-Module`。

| 環境變數 | 作用 |
|---|---|
| `PORT` | 後端連接埠，預設 8080 |
| `HOST` | 要聽哪個位址，預設 `localhost`，只有這台電腦連得到 |
| `LOG_LEVEL`、`LOG_FORMAT` | 紀錄的詳細程度與格式，見 [A. Docker](#a-docker正式環境) |
| `MOUNT_PREFIX` | 掛在反向代理子路徑時的前綴 |
| `SERPER_API_KEY` | 改用 Serper 搜尋（選用） |
| `SINCO_VOICE` | Kokoro 聲音編號，只在退回 Kokoro 時有作用 |
| `AI_MODULE_CIRCUIT=1` | 在後端開啟 `/circuit` 電路工作台 |

### 4. 電腦版與手機版 App

GitHub 的 **Actions → Native apps → 最新一次 → Artifacts** 有現成的 `sinco-windows`（exe）與 `sinco-android`（APK）。從原始碼建置：

```bash
dotnet run --project desktop                          # 需要 .NET 10 SDK
cd mobile/app && flutter run --release                # 需要 Flutter 3.50 以上
flutter build apk --release --dart-define=SINCO_SERVER=https://你的網址    # 給外人用的公開版
```

iPhone 需要 Mac、Xcode 與 Apple ID。細節見 [desktop/README.md](desktop/README.md)、[mobile/app/README.md](mobile/app/README.md)。

### 5. 其他部署方式

| 方式 | 狀態 |
|---|---|
| Render（`web/render.yaml`） | 用同一個 Dockerfile，還沒部署過。免費方案只有 512MB 記憶體，實測使用時約 1.2 到 1.5GB，不夠用；容器重啟後帳號也會消失，要另外加硬碟 |
| Firebase Hosting（`web/firebase.json`） | 只放 `web/frontend/` 的舊版靜態頁，不是現在的 8080 網頁；安全標頭改過後還沒重新部署 |
| Raspberry Pi | 只有 [文件](docs/deployment/前端部屬scp.md)，沒有執行過，其中的前端路徑也已過期 |
| Windows 安裝檔（`install/build_msi.ps1`） | 安裝桌面版，需要 WiX 5。現有的 `install.msi` 可能落後目前程式（未驗證） |

### 上線流程

`feature`（開發）→ `develop`（整合測試）→ `release`（上線前測試）→ `main`（正式）。緊急修正從 `main` 進 `hotfix`，修好後合併回 `main` 與 `develop`。只使用這五個分支，GitHub 上沒有自動部署；PR 會自動檢查後端、`lib/`、`tranning/`、`desktop/` 與 `mobile/`。

## 測試

```powershell
.\.venv\Scripts\python.exe -m pytest web/backend/tests
```

各部分要分開跑，完整清單見 [CLAUDE.md](CLAUDE.md#測試)。2027-01-02 在沒有顯示卡的 Linux 上的結果，標「健檢」的數字取自 [健檢報告](Agent/ErrorLog/2027-01-02-專案深度健檢.md)：

| 範圍 | 結果 |
|---|---|
| `web/backend/tests` | 333 項通過 |
| `web/image_processing` | 17 項通過 |
| `lib/`（介面、電腦操作、股票、影像） | 597 項通過、1 項略過（健檢；略過的那項需要只在本機的權重） |
| `tranning/` | 2,088 項通過、6 項略過（健檢） |
| `shape-vision`、`materials_recongizion` | 22 項通過 |
| `desktop`、`mobile` | 這次沒有執行，由 GitHub Actions 檢查 |

測試多半用合成資料確認流程跑得完，**通過不代表模型準確**。

## 已知限制

### 目前壞掉的地方

| 問題 | 影響 |
|---|---|
| `/api/your-endpoint` 沒有作用 | 留下來的範例程式，不影響使用 |
| `檔案總大綱.md` 提到的 `data_cloud.py`、`W_MSA.py`、`SW-MSA.py` | 只在 Roy 的電腦上，還沒提交 |

### 模型能力

- 聊天模型約 1,700 萬個參數、問答教材只有 742 筆，沒有通用語言模型的理解與推理能力。
- 危機判斷會漏掉隱晦的說法，不能取代真人協助。
- 股市預測只有漲跌方向。依有把握的訊號買賣，在回測中扣成本前就幾乎不賺。沒有台灣投信基金；美股與美國掛牌期貨沒有預測力。
- 手寫不支援直書、分數與矩陣。真人書寫的整行繁體還沒驗收，因為找不到公開資料。
- 即時影像問答只認得 80 種物品，不讀字。

### 系統

- 一張顯示卡一次只回答一個人，其他人排隊，最多排 20 件；電腦關機服務就停止。
- 上傳上限：每個請求 45MB、照片 40MB。
- 沒有網路時，股票問題要等約 20 秒才回覆。
- 其他已知風險（部分訓練程式仍直接覆寫權重檔等）見 [健檢報告](Agent/ErrorLog/2027-01-02-專案深度健檢.md)第 3 節。
- 網頁沒有 `/image`、`/control`、`/cloud`。`/control` 刻意不接，避免別人遠端操作電腦。
- Windows 上的電腦操作、真實麥克風、iPhone 等還沒有完整驗收。
- 期交所網站從 2027-01-01 起要求真人驗證，所以台指期改用 FinMind。

### 公開給外人使用之前

還不能直接對外開放。完整清單見 [使用者版報告](Agent/ErrorLog/2027-01-01-使用者版.md)，最重要的是：

- YOLO 是 AGPL-3.0，部分訓練資料限非商業，提供服務前要先確認授權。
- 註冊沒有驗證碼；沒有隱私權政策與使用條款。
- 成人內容檢查只對管理員執行，也沒有未成年影像的偵測。
- **GitHub 專案是公開的**，`memory/memory.json`、`memory/usage.json` 也在上面。

## 文件地圖

| 想知道 | 看這裡 |
|---|---|
| 架構圖、資料流、技術債清單 | [docs/架構與技術債.md](docs/架構與技術債.md) |
| 規則、慣例、常用指令、不要踩的坑 | [CLAUDE.md](CLAUDE.md) |
| 檔案在哪裡、新檔案放哪裡 | [檔案總大綱.md](檔案總大綱.md) |
| 所有訓練與資料工具指令 | [docs/操作說明/訓練與工具指令.md](docs/操作說明/訓練與工具指令.md) |
| 每項功能做到哪裡 | [to_do_list.md](to_do_list.md) |
| 以前遇過的錯誤 | [ErrorLog.md](ErrorLog.md)、[Agent/ErrorLog/](Agent/ErrorLog/) |
| 網頁安全 | [web/SECURITY.md](web/SECURITY.md) |
| 電腦操作 | [lib/screen_control/README.md](lib/screen_control/README.md) |
| 2027-01-02 以前的 README | [docs/README_舊版紀錄.md](docs/README_舊版紀錄.md) |

## 授權

專有軟體，保留所有權利，見 [LICENSE](LICENSE)。第三方套件、資料集與模型依各自的授權。
