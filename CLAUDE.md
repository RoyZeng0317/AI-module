# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## AI-module.
## 目錄(超連結)
01. [To do list](to_do_list.md)
02. [Error Log](ErrorLog.md)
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

## 架構總覽

三個前端（桌面 GUI / 終端機 CLI / 網頁 API）都只是殼，實際的對話邏輯只有一份，在
`tranning/chats.py` 的 `smart_reply()` / `smart_reply_traced()`：

- **桌面 GUI**：入口是 `lib/main.py`（Tk 主視窗，暗色主題、圓角輸入膠囊，外觀刻意
  仿照 Claude.ai 但配色/命名仍待去除品牌字樣，見待辦），透過 `lib/components/conversation.py`
  的 `Conversation` 類別在背景執行緒呼叫 `smart_reply_traced()`，避免卡住 Tk 主迴圈；
  `lib/components/command.py` 的 `CommandPalette` 負責斜線指令自動完成與 `/model`、
  `/memory`、`/init`、`/character`、`/learn` 這幾個「真指令」；`lib/components/camera.py`、
  `character_browser.py` 各自開獨立視窗
- **終端機 CLI**：`lib/components/cli.py`，外觀仿 Claude Code CLI（橫幅、斜線指令、
  「思考中」狀態列），後端跟桌面版共用同一個 `smart_reply_traced()`，不新增任何模型
  或路由邏輯
- **網頁**：`web/backend/app.py`（FastAPI），`/api/chat` 接 `smart_reply`、`/api/detect`
  丟 YOLOv8/11 做攝影機物件偵測；`web/frontend/` 是純靜態 demo 頁面。
  8080 的畫面在 `web/admin/frontend/src/components/`，外觀要跟 `desktop/` 一致：`action.py` 產生內容，
  `script.js` 只放每秒重畫的動畫
- **原生電腦版**：`desktop/`（C# / Avalonia，.NET 10），透過 HTTP 連 `web/backend/app.py`，可以一鍵啟動
  後端；電腦操作則是直接執行 `python -m lib.screen_control --json`。見 [desktop/README.md](desktop/README.md)
- **原生手機版**：`mobile/app/`（Flutter，Android 與 iOS），一樣連 `web/backend/app.py`。見
  [mobile/app/README.md](mobile/app/README.md)。兩個 App 的功能按鈕靠 `GET /api/features` 自動解鎖：
  新功能只要加後端路由，再到 `desktop/Core/Feature.cs`、`mobile/app/lib/core/features.dart` 填畫面
- **手機即時影像問答**：`mobile/packages/live_qa`（Flutter 套件，匯出 `LiveQaScreen`）連到
  `web/backend/live_api.py` 的 `/ws/live`；畫面問題由 `live_vision.py` 用 YOLO 結果與規則回答，
  不可以改交給看不到畫面的聊天模型，其餘問題才走 `smart_reply_traced()`
- **共用小工具**：`lib/components/function.py`（純函式，讀檔/去 Markdown 標籤，故意
  不依賴 Tkinter，command.py 跟 conversation.py 都從這裡 import）、
  `lib/components/memory_store.py`（`/memory` 指令的 JSON 持久記憶，存在 `memory/memory.json`，
  跟 `app/command/*.md` 那種「整份讀出來塞給模型當提示詞」是不同機制）、
  `lib/components/project_init.py`（`/init` 指令：deterministic 檔案樹掃描寫 CLAUDE.md，
  不是模型生成——sinco 目前的 seq2seq 還沒有讀懂任意程式碼庫的能力）

**指令內容 vs 指令邏輯是分開兩個資料夾**：`app/command/*.md` 只放「讀出來當提示詞」的
指令內容（`rules.md`、`BugFix.md`、`Architecture.md`…），指令的 UI/執行邏輯（自動完成、
`/model` 等真指令）在 `lib/components/`。

**外部 API 是 Rule 06 的顯式例外，不是預設路徑**：`lib/NVIDIA.py` 提供 `/model nvidia`
手動切換用的 NVIDIA 雲端模型（需要環境變數 `NVIDIA_API_KEY`，讀取 `lib/.env`），只有
使用者手動選擇該模式才會被呼叫；預設（`auto`/`sinco`/`code`）三種模式完全不碰外部 API。

**`lib/img.py` 是「訓練邏輯留在 tranning/、lib/ 只放前端殼」這條既定分工的刻意例外**
（2026-09-12 你明確選擇直接寫進 lib/img.py，不是誤放）：文字生圖／修圖的 CVAE 訓練與
推論程式碼都直接寫在 `lib/img.py`，重用 `tranning/imagegen/draw.py` 的 `Encoder`/
`Decoder`/`vae_loss`（動態 `sys.path.insert` 後 `import draw`，跟 `lib/components/
conversation.py` import `chats`/`speech_to_text` 同一套慣例），沒有另外搬進
`tranning/imagegen/`。之後如果新增其他「訓練邏輯」性質的檔案，預設仍照舊規矩放
`tranning/`，除非你再次明確要求例外。

**圖片／影片生成也是同一類顯式例外**（2026-10-17 決定）：使用者想要 Image 2.0
（OpenAI ChatGPT Images 2.0／xAI Grok Imagine Image 2.0）與 Seedance（ByteDance
Seed 團隊）那種效果——`tranning/imagegen/draw.py` 是從零訓練的卷積 VAE，架構上
不支援文字提示詞；影片生成這塊專案目前完全沒有架構（能力是 0，不是「不夠好」）。
`lib/SDXL.py` 提供 `/image sdxl`（Stability AI 的 SDXL，CreativeML Open RAIL++-M
授權，個人/研究使用）、`lib/LTXVideo.py` 提供 `/video ltxvideo`（Lightricks 的
LTX-Video 0.9，程式碼 Apache 2.0、權重另有 LTX 社群授權，年營收低於 1000 萬美元
組織可免費商業使用——這個專案是私人非商業使用）。兩者都透過 Hugging Face
`diffusers` 函式庫本機載入（不是打 API），第一次呼叫會自動下載權重到
`lib/sdxl_checkpoints/`／`lib/ltxvideo_checkpoints/`（已排除版控），`enable_model_
cpu_offload()` 預設開啟以配合 8GB VRAM 預算。**跟 IndexTTS2 一樣，這次只完成
後端模組跟測試，`/image`、`/video` 指令本身的 UI 層還沒接，是刻意分開的下一步。**

**生圖標準是「直接生圖」，不是躁點（擴散）生圖**（2026-12-25 決定）：`/image <描述>`（GUI、CLI）
預設寫一支 Pillow 程式再執行（`tranning/imagegen/code_draw.py`，規則式、不需訓練）；
`/image model <描述>` 用自訓的直接生圖模型（`tranning/imagegen/direct_draw.py`：VQ 圖塊編碼＋
GPT 逐塊產生，沒有加躁／去躁步驟），未訓練時只說明、不拿程式畫圖頂替。`lib/SDXL.py` 是擴散模型，
保留但不接到 `/image`。通過驗收的權重才放 `tranning/imagegen/direct_runs/default/`。第六輪已通過
（96%），只會在白底上畫一個單色圖形，其他要求由 `lib/components/image_tools.py` 的 `model_prompt()` 說明後拒絕。

**語音回覆的 Kokoro 也是顯式例外**（2026-12-25 使用者要求回應要有聲音、從零製作成本太高）：
`lib/KokoroTTS.py` 用 sherpa-onnx 在 CPU 離線執行 Kokoro v1.1-zh（Apache 2.0、103 種聲音），
使用者自己執行 `--download` 後才會啟用。語音辨識仍是自己從零訓練的。網頁／原生 App 用
`POST /api/voice/transcribe`、`POST /api/voice/speak`（沒有模型時回 503）。

**使用者版與管理員版**（2027-01-01）：同一份程式，登入後由後端決定（`accounts.py`、`admin_gui.is_admin()`）。一般使用者看不到
信心度、連線、模型、錯誤原文；新增開發用的畫面或路由時，畫面要用 `_is_admin()`（網頁）或 `app.simple`（手機）包起來，後端也要擋。
給使用者的錯誤不可以出現檔案路徑或指令。手機加 `--dart-define=SINCO_SERVER=https://…` 建置就是公開版。

**會算很久的工作不要直接寫在 async 路由裡**（`web/backend/app.py`）：否則算完之前整個後端都停住。用
`_run_on()` 交給專用執行緒：聊天模型 `_ANSWERING`、看圖 `_LOOKING`、`/data` 等檔案處理 `_FILES`，同類工作依序做，
不會同時搶顯示卡。讀寫 JSON 紀錄檔則留在事件迴圈，才不會互相覆寫。

**照片與即時畫面用不同大小的 YOLO**（`web/backend/detector.py`）：即時串流用 `detect()`
（yolo26n），單張照片用 `detect_photo()`（yolo26m＋約 600 種的 yolov8m-oiv7＋看整張照片的
yolo26m-cls，中文名稱在 `photo_labels.py`、`scene_labels.py`；下載失敗就用剩下的模型）；讀圖一律用
`load_image()`，`cv2.imread()` 在 Windows 讀不到中文路徑。

**即時畫面電腦操作**（2026-12-25）：`lib/screen_control/`，`/control` 看著螢幕操作滑鼠鍵盤（比照
ChatGPT 的 Skydive），`/cloud` 是模型自己的 Linux 電腦（Docker）。看畫面與拆指令都是自製的比對規則，
沒有用任何模型。兩者都在子程序執行；`/control` 刻意不接網頁後端，否則遠端的人就能操作這台電腦。
安全規則集中在 `safety.py`，新增動作時一定要經過 `check_step()`。說明見 `lib/screen_control/README.md`。

### sinco 核心模型（`tranning/`）

字元級 seq2seq（GRU encoder + Luong attention GRU decoder），兩個獨立 checkpoint 不能混
訓練：`tranning/chat_runs/`（`data/pairs.json`，日常對話）、`tranning/code_runs/`（
`data/code_pairs.json`，程式碼片段請求）。`smart_reply()` 依訊息內容判斷走即時查詢
（`tranning/tools.py`：天氣/DuckDuckGo，純資料 API 不是 AI）→ 程式碼模型 → 聊天模型。
其餘 `tranning/*.py`（`transformer_chat.py`、`character_model.py`、`RNN.py`、`CNN.py`、
`OCR.py`、`speech_to_text.py`、`road_sign_train.py`…）是同一顆「全部自己從零訓練」原則
下的各種模型/骨架，多數還在等真實資料集（見 to_do_list.md 逐項狀態）。`tranning/imagegen/
draw.py` 是無條件式生圖 VAE（給圖片資料夾學畫類似風格，不吃文字）；`lib/img.py`（見上
一節的分工例外）在它的架構上加文字條件，做文字生圖與修圖兩個骨架，同樣還在等真實
圖片資料集（見 to_do_list.md #31）。`lib/img.py` 的第三個功能「模糊變清晰」
（`DeblurNet`／`train_deblur()`／`deblur()`）不用 `draw.py` 的 Encoder/Decoder（那個
128 維 latent 瓶頸會把銳化任務需要的細節壓沒），改用有 skip connection 的小型 U-Net，
且**不需要另外準備配對資料集**——給任何一個清晰圖片資料夾，訓練時自動隨機高斯模糊
合成模糊/清晰配對；也可以另外給 `[{"blurry":...,"sharp":...}]` manifest 用真實模糊照片
（見 to_do_list.md #32）。

### 情緒與需求（`tranning/empathy.py`，2026-12-27）

`smart_reply_traced()` 的順序：危機檢查（任何模式都最先）→ 即時查詢 → 程式碼 → **情緒與需求** → 上網 → 聊天模型。
`empathy_model.py` 是從零訓練的小型 Transformer，只給分數；`empathy.py` 用規則處理否定、引用、別人的事、
前幾輪的話題，再依「情緒 × 情境 × 需求」組出人工寫好的句子。新增情境改 `_SCENE_ROWS`。回覆要用推測語氣
（「聽起來」），一次只問一個問題；使用者不想談就不追問，沒開口問就不給建議。危機判斷寧可多問，
專線號碼改動前要先查官方資料。接續的短句由 `_next()` 連同前文判斷，不要單獨呼叫 `read()`。已知限制（隱晦的危機、罐頭感）見 `Agent/ErrorLog/2026-12-27-情緒與需求判斷.md`。語音、影像之後把文字或分數交給 `empathy.respond()`。

### 目錄現況（⚠️ 與 README.MD 描述不同步，以此為準）

`app/components/` 已整個搬到 `lib/components/`、`app/components/main.py` 搬到並改名為
`lib/main.py`（這次搬移尚未 commit，git status 會顯示 `app/components/*` 為 deleted、
`lib/` 為 untracked）。`app/` 現在只剩：`app/install/install_check.py`（環境檢查，
PyInstaller 打包成 exe）與 `app/command/*.md`（指令提示詞內容）。README.MD 裡「桌面
GUI 入口是 `app/command/home_screen.py`」等描述已經過期，实际入口是 `lib/main.py`。

## 常用指令

```bash
# 訓練 sinco 聊天/程式碼模型
python tranning/chats.py --data data/pairs.json --epochs 1500
python tranning/chats.py --data data/code_pairs.json --out-dir tranning/code_runs \
    --hidden-size 256 --max-len 210 --teacher-forcing-ratio 0.9 --epochs 6000
python tranning/chats.py --chat   # 互動測試

# 啟動桌面 GUI（在專案根目錄執行，讓 lib.components.* 這種絕對匯入找得到）
python -m lib.main

# 原生 App（見 desktop/README.md、mobile/app/README.md）
dotnet run --project desktop
dotnet test desktop/tests
cd mobile/app && flutter run        # 測試用 flutter test

# 啟動終端機 CLI
python lib/components/cli.py
python lib/components/cli.py --character 周柯宇

# 文字生圖／修圖骨架（尚無真實資料集，見 to_do_list.md #31）
python lib/img.py --train-t2i captions.json --epochs 100
python lib/img.py --train-edit edits.json --epochs 100
python lib/img.py --generate "a red circle" "a blue square"
python lib/img.py --edit before.png "make it blue"

# 不用躁點的生圖（見 to_do_list.md #66）；訓練依 #43 需逐次核准
python -m tranning.imagegen.code_draw "天藍色背景，左上角黃色太陽，中間房子"
python -m tranning.imagegen.code_draw --run my_drawing.py
python -m tranning.imagegen.direct_draw --train data/imagegen_shapes/v1/train.json --val data/imagegen_shapes/v1/dev.json --out-dir tranning/imagegen/direct_runs/pilot_v1
python -m tranning.imagegen.direct_draw --generate "紅色圓形" --out-dir tranning/imagegen/direct_runs/pilot_v1

# 直接生圖第三輪：教材、訓練、驗收一行完成，中斷後重跑同一行會接續（需要 GPU）
python -m tranning.imagegen.round3
python -m tranning.imagegen.round4   # 第四輪：沿用第三輪的第一階段，只重練第二階段
python -m tranning.imagegen.round5   # 第五輪：從第四輪繼續練，加強星形、十字、愛心、正方形
python -m tranning.imagegen.round6   # 第六輪：形狀和顏色分開學（split_color，只適用白底單色圖形）

# 模糊變清晰（只需要一個清晰圖片資料夾，自動合成模糊配對，見 to_do_list.md #32）
python lib/img.py --train-deblur path/to/sharp_photos/ --epochs 100
python lib/img.py --deblur blurry.jpg

# 影像處理練習（純 for 迴圈，無 NumPy／OpenCV，見 lib/opencv2/IMAGE_PROCESSING.md）
python lib/opencv2/binarization.py --threshold 128    # 固定門檻 + Otsu 二值化

# 語音對話（音節辨識 + 音節拼接合成，見 to_do_list.md #53；需要 pip install pypinyin opencc-python-reimplemented sounddevice）
python tranning/speech_to_text.py --train-manifest <資料夾>/train.json --val-manifest <資料夾>/val.json
python tranning/speech_to_text.py --recognize clip.wav
python tranning/syllable_lm.py --build --extra-text <資料夾>/train.json   # 重建音節→漢字語言模型
python tranning/aishell_import.py --aishell-dir <data_aishell> --to-traditional   # AISHELL-1 轉 manifest
python tranning/syllable_tts.py --record        # 錄自己的音節（--coverage 查還缺哪些）
python tranning/syllable_tts.py --say "你好"
python lib/components/cli.py                   # 進去後輸入 /voice 開始語音對話
# 訓練資料：Common Voice 25 台灣口音（CC0，8 萬句），說話者與句子都不跨 train/val/test
python tranning/commonvoice_tw_import.py --parquet cv/validated-*.parquet --out-dir tranning/commonvoice_tw
python tranning/speech_to_text.py --train-manifest tranning/commonvoice_tw/train.json --val-manifest tranning/commonvoice_tw/val.json --schedule onecycle --epochs 20 --batch-size 32 --amp --resume
python tranning/speech_to_text.py --evaluate tranning/commonvoice_tw/test.json [--noise-snr 10]
# 回覆的聲音：自己錄的音節夠唸整句就優先用，否則用現成的離線語音 Kokoro（下載一次約 410MB）
pip install sherpa-onnx && python lib/KokoroTTS.py --download

# YOLO 偵測訓練（yolo_custom.py 通用骨架、circuit_diagram_train.py/pcb_defect_train.py/
# road_sign_yolo_train.py/materials_yolo_train.py 各自領域，--detach 背景訓練 + --status 查進度）
python tranning/yolo_custom.py --make-data tranning/yolo_data --n 200
python tranning/yolo_custom.py --train tranning/yolo_data/data.yaml --epochs 30
python tranning/pcb_dataset_prep.py --images <圖片資料夾> --annotations <XML資料夾> --yolo-out data/pcb_yolo
python tranning/pcb_defect_train.py --data data/pcb_yolo/data.yaml --detach
python tranning/road_sign_yolo_train.py --dataset-dir <資料夾> --classes stop yield no-entry
python tranning/materials_yolo_train.py --data <data.yaml>

# Swin Transformer（從零訓練，見 to_do_list.md #55）：物件偵測＋中英手寫段落辨識
python tranning/swin_detect.py --train tranning/yolo_data/data.yaml --img-size 320 --epochs 50
python tranning/swin_detect.py --detect photo.jpg
python tranning/handwriting_data.py --download iam casia --out data/handwriting      # 需要 pip install pyarrow；先加 --limit 500 試跑
python tranning/handwriting_data.py --download tc hwdb1 --out data/handwriting      # 繁體單字圖＋CASIA 單字，約 3.5GB，需要 git
python tranning/handwriting_data.py --synth 20000 --min-count 10 --chars-dir data/handwriting/tc_chars --gnt-dir data/handwriting/hwdb1 --corpus data/corpus_zh_starter.txt --out data/handwriting/tc   # 約 10 分鐘
python tranning/swin_handwriting.py --train data/handwriting/iam/train.json data/handwriting/casia/train.json data/handwriting/tc/train.json --val data/handwriting/iam/val.json data/handwriting/casia/val.json data/handwriting/tc/val.json
# 資料少時（尤其中文字多）先用字型合成短字詞預訓練，再用 --init-from 接真實手寫
python tranning/handwriting_data.py --synth 20000 --font C:/Windows/Fonts/kaiu.ttf C:/Windows/Fonts/msjh.ttc --corpus data/handwriting/iam/train.json data/handwriting/casia/train.json --min-len 1 --max-len 8 --out data/handwriting/short
# 單行算式（真人手寫，約 3.1GB）；次方寫成 ^、下標寫成 _，不支援分數
python tranning/handwriting_data.py --download mathwriting --out data/handwriting
# 預設架構是 CNN 前段（含 ResNet、DenseNet 層）＋Swin（--stem resdense）；沒有這兩種層的是 --stem deep，可用 --init-from 接續成 resdense；原版 Swin（--stem patch）資料少時學不起來，見 ErrorLog 2026-12-26
python tranning/swin_handwriting.py --resume          # 中斷後接續
# 顯示卡只用約一半顯存、放慢步調降低噪音（--resume 時也要再加）：--gpu-memory 0.5 --gpu-load 0.6；CPU 預設最多用四成核心（--cpu 0.4）
python tranning/swin_handwriting.py --read page.jpg   # 讀整頁；--json 附每個字的信心與候選字
python tranning/text_lines.py --show page.jpg --save boxes.png   # 只看文字行找得對不對；這個小模型（約 2MB）附在專案裡

# 影像分類 data leakage 檢查與分層＋分組 k-fold（見 to_do_list.md #52）
# 路徑請直接寫實際資料夾，不要保留角括號（PowerShell 會把 < 當運算子報錯，見 ErrorLog 2026-11-11）
# 洩漏檢查：給「已分割」資料夾，底下是 train/ val/ (test/)，各自再分類別子資料夾
python tranning/leakage_check.py --data-dir data/dataset
# k-fold：給「未分割」資料夾，底下直接是類別子資料夾（class_a/ class_b/ ...）
python tranning/kfold.py --source data/dataset/train --k 5
python tranning/image_classifier_bnn.py --data-dir data/dataset/train --kfold 5 --epochs 30 --out-dir tranning/image_classifier_kfold_runs

# 進階影像分類（見 to_do_list.md #68）：--arch feature_cnn|resnet_se|vit|vit_plain，--recipe basic|medium|strong
python tranning/image_classifier_bnn.py --data-dir data/dataset --arch resnet_se --recipe medium --epochs 60 --out-dir tranning/image_classifier_resnet_runs
python tranning/image_classifier_bnn.py --evaluate data/dataset/val --tta --out-dir tranning/image_classifier_resnet_runs   # 有 test/ 時改量 test，只量一次
python tranning/image_classifier_bnn.py --heatmap photo.jpg --out-dir tranning/image_classifier_resnet_runs   # Grad-CAM／ViT 注意力
# 傳統特徵（HOG、LBP、顏色）＋決策樹／隨機森林／梯度提升／SVM，k-fold 用分組避免洩漏
python tranning/image_features.py --source data/dataset/train --kfold 5 --models all
python tranning/image_features.py --data-dir data/dataset --models hist_gb --save --test
# 文字：新式 Transformer（RoPE、RMSNorm、SwiGLU、GQA、QK-norm、KV 快取）；舊 checkpoint 照常載入
python tranning/transformer_chat.py pretrain --corpus data/corpus_zh_starter.txt --arch modern --n-kv-head 2
python tranning/compare_gpt_arch.py --corpus data/corpus_zh_starter.txt --device cuda --steps 3000

# Transformer 多輪上下文 v2（見 to_do_list.md #50）：產生資料 → 訓練（需核准）→ 驗收
python tranning/context_dialogues_v2.py --out-dir data/context_dialogues_v2 --tokenizer-dir tranning/gpt_chat_runs
python tranning/context_training.py --train data/context_dialogues_v2/train.json --val data/context_dialogues_v2/val.json --source-dir tranning/gpt_chat_runs --out-dir tranning/gpt_context_runs/v3 --replay data/context_dialogues_v2/replay.json --replay-repeat 2 --epochs 8 --lr 1e-4 --freeze-layers 2
python tranning/context_validate.py --model-dir tranning/gpt_context_runs/v3 --baseline-dir tranning/gpt_chat_runs

# 資料分析／拆分／k-fold（見 to_do_list.md #53；GUI/CLI/網頁也可用 /data analyze|split|kfold）
python tranning/data_analysis.py analyze data/mental.csv --save-report
python tranning/data_analysis.py split data/mental.csv --target score --ratios 0.7 0.15 0.15
python tranning/data_analysis.py kfold data/mental.csv --target score --k 5

# 細粒度斷詞＋錯字容錯（見 to_do_list.md #54；語料約 75MB 不進版控，模型約 34MB 也不進版控）
python tranning/segmentation_data.py --download          # SIGHAN 2005 icwb2（AS/CityU 繁、MSR/PKU 簡）
python tranning/segmentation_data.py --build             # CPU 約 8 分鐘 → tranning/segmenter_runs/
python tranning/segmentation_data.py --check-leakage --split test   # 訓練檔 vs 測試檔重複句
python tranning/segmentation_data.py --evaluate --evaluate-typos   # 預設量驗證集（挑版本用）
python tranning/segmentation_data.py --evaluate --split test       # 測試集，最後只量一次
python tranning/fine_segmenter.py --segment "人工智慧的應用越來越廣泛" --granularity fine
python tranning/transformer_chat.py pretrain --corpus data/corpus_zh_starter.txt --segmenter-dir tranning/segmenter_runs

# 上網能力（見 to_do_list.md #60）：判斷要不要查 → 搜尋 → 讀網頁挑句子
python tranning/search_intent_data.py --download --train   # 約 95MB 資料，CPU 約 1 分鐘；需要 pandas pyarrow opencc-python-reimplemented
python tranning/search_intent_data.py --evaluate           # 列出判斷錯的驗收題

# 情緒與需求判斷（見 to_do_list.md #67；資料約 185MB，不進版控；需要 pandas pyarrow opencc-python-reimplemented）
python tranning/empathy_data.py --download
python tranning/empathy_data.py --pretrain --minutes 130   # CPU，--threads 限制核心數；可中斷後接續
python tranning/empathy_data.py --train --epochs 3 && python tranning/empathy_data.py --train --epochs 3 --seed 1 --out-dir tranning/empathy_runs/second   # 每份約 17 分鐘
python tranning/empathy_data.py --evaluate                 # 最後一次盲測題的成績，不要拿來挑版本

# 區域指稱模型（YOLO 候選框 + 自訓視覺/文字對比學習，見 to_do_list 區域指稱相關條目）
python tranning/region_refer.py --make-data tranning/region_refer_data --n 300
python tranning/region_refer.py --train tranning/region_refer_data --epochs 30
python tranning/region_refer.py --refer photo.jpg "左邊的紅色圓形" --yolo-weights <YOLO權重>

# 即時畫面電腦操作與模型的 Linux 電腦（見 lib/screen_control/README.md）
pip install -r lib/screen_control/requirements.txt
python -m lib.screen_control.demo_window            # 練習視窗
python -m lib.screen_control --preview "點擊 登入"   # 只找位置，不動滑鼠鍵盤
python -m lib.screen_control.cloud_computer start   # 需要 Docker

# 手機即時影像問答（Flutter，見 mobile/packages/live_qa/README.md；後端就是 web/backend/app.py）
cd mobile/packages/live_qa && flutter analyze && flutter test

# 跑測試（各元件分開跑，彼此 requirements 不共用；沒有集中的 pytest.ini/conftest.py）
pytest tranning/
pytest lib/components/
pytest lib/screen_control/
pytest lib/test_img.py
pytest web/backend/tests/
pytest shape-vision/tests/

# 股票漲跌預測（自己的價量＋前一晚美股，ExtraTrees，見 to_do_list.md #64；需要 pip install scikit-learn pandas openpyxl）
python lib/stocks_predict.py --stock 0050     # 每次重新訓練、回測、預測，約 5 秒；第一次會下載美股資料
python lib/stocks_predict.py --stock all      # 全部股票；美股日期必須早於台股日期，否則就是偷看答案
# 上面會順便整理網路新聞的偏多／偏空理由與連結（--no-news 關掉）；新聞回測沒有預測力，不要放進預測模型，見 #64
python lib/stocks_news.py --stock 2330 --days 7   # 只看新聞
# 四個進階模型（Logistic Regression、XGBoost、LSTM、GRU 再合成一個，見 #64；需要 pip install xgboost torch）
python tranning/stock_models.py --train           # CPU 約 15–30 分鐘，可中斷後接續；存到 lib/stocks_runs/models/，之後上面兩行也會一起顯示
python tranning/stock_models.py --stock 2330      # 交易日早上 8:25–9:00 執行最準（用到日韓開盤價）；連假後第一天加 --day 2027-01-04
# 每天事先記下預測、之後對答案（目標：有把握的日子九成對，同時寫出佔幾成日子）；交易日 8:25–9:00 執行，--show 只看成績
python tranning/stock_daily.py --models <模型資料夾>
# 全台股（上市、上櫃、興櫃、ETF、台指期）、日股、美股、美國基金、期貨（見 #69）：模型附在 tranning/market_runs/，不用 Excel 也不用自己訓練；需要 pip install xgboost
python tranning/market_models.py --stock 2603 台指期 7203.T AAPL VFIAX ES=F   # 台股早上 8:25–9:00 最準；日股代號加 .T；連假後加 --day 2027-01-04
python tranning/market_models.py --scan 台股       # 整個市場，結果存 CSV；也可以 日股、美股、期貨。--list 半導體 查代號
python tranning/market_models.py --train 台股      # 重新下載並訓練（約 10–20 分鐘），可中斷後接續；平常不需要
# 2025 年之後是測試期間，已經看過，不要拿來挑參數；改做法只看 2019–2024 的驗證

# MCU 最小系統原理圖（ATmega328P / ATmega2560 / ESP32 / Raspberry Pi 5 排針，無重疊排版，見 to_do_list.md #52）
python tranning/circuit_ic_generator.py --ic mega2560 --out output/mega.kicad_sch --check --render output/mega.png
python tranning/circuit_rule_check.py output/mega.kicad_sch      # ERC + overlapping_symbols 重疊檢查

# 網頁版管理員（自訂背景／使用量，見 to_do_list.md #55）：先設定密碼，再啟動後端並點側邊欄「管理員」
python web/backend/admin_gui.py --set-password   # 設定帳號與密碼；--set-username 只改帳號
python web/backend/accounts.py --list            # 使用者帳號；忘記密碼用 --reset 帳號
python web/backend/app.py

# 打包安裝前置檢查 exe
pyinstaller --onefile --console --name install_check app/install/install_check.py
```

已知環境缺口（見 ErrorLog.md 第 8-10 條）：缺套件會讓整個目錄在 pytest collect 階段
就失敗，不是單一測試失敗——`tranning/` 需要 `beautifulsoup4`、`fitz`(PyMuPDF)；
`lib/components/` 的 `cli.py`/`test_cli.py` 需要 `prompt_toolkit`。另外專案沒有集中
`requirements.txt`，依元件分別 `pip install`（`torch`、`web/backend/requirements.txt`、
`shape-vision/requirements.txt`）。

**兩份 Python 環境並存（見 ErrorLog.md 第 11 條）**：`pytest` 用專案的 `.venv`；GUI
過去曾用另一個 conda/micromamba 環境（`cuda` env）手動啟動測試，兩邊安裝的套件不完全
一致，是已知現況，換成統一環境前不要假設兩邊套件相同。

## 專案規則

- 私人自建 AI 專案，禁止呼叫其他雲端 LLM API、禁止使用其他人已訓練好的模型（Rule 06），
  另有一個內容檢查用的例外：`web/backend/content_guard.py` 的 NudeNet（本機執行，只在網頁版管理員
  登入時檢查影像，見 to_do_list.md #55）。其餘五個顯式例外都是手動切換或自行下載才會生效（見上）：
  `/model nvidia`（外部雲端 API）、`lib/KokoroTTS.py`（語音回覆）、
  `/voice indextts2`、`/image sdxl`、`/video ltxvideo`（皆為本機開源權重模型，
  私人非商業使用）
- 每支訓練腳本都有對應 `test_*.py`，用合成假資料驗證訓練管線本身能跑完、不代表真實
  準確度
- `shape-vision/` 是獨立子專案（純古典影像處理，Canny 邊緣→輪廓→凸包→多邊形分類+
  霍夫圓檢測），跟 sinco 模型無關，有自己的 README/requirements/tests
- 完整規則、待辦清單、每次修正的除錯脈絡見 [to_do_list.md](to_do_list.md) 與
  [ErrorLog.md](ErrorLog.md)——遇到相似問題先查那裡

## 檔案索引（樹狀，2026-09-21 掃描；不含 .venv/.git/__pycache__）

```
AI-module/
├── .venv/                          # Python 虛擬環境（不列內容）
├── .vscode/settings.json           # VSCode 設定
├── Agent/                          # Agent 工作紀錄
│   ├── ErrorFinished/              # 已修好的錯誤紀錄 (ErrorLog.md、2026-08-13-*.md)
│   ├── ErrorLog/                   # 每日錯誤紀錄 (2026-08-13/24/27/28.md)
│   └── Index/                      # 2026-08-13-Project Advise.md
├── Rule/Basic.md                   # 基本規則
├── app/
│   ├── command/                    # 「讀出來當提示詞」的指令內容 (.md)
│   │   ├── AI_Assistant.md  Agent_Workflow.md  Architecture.md  BugFix.md
│   │   ├── CodeReview.md  PR.md  Security.md  git_workfkow.md
│   │   └── memorize.md  release.md  rules.md  system.md  task.md
│   ├── components/.cli_history     # CLI 輸入歷史
│   └── install/                    # install.msi、install_check.exe、install_check.py (環境檢查)
├── baisc/                          # Python 基礎學習練習 (ch1 / ch2 / ch9/temp)
├── check_GUI/check_errors_gui.py   # 錯誤檢查 GUI
├── data/                           # 訓練資料
│   ├── pairs.json  code_pairs.json  technical_pairs.json  schmitt_trigger_pairs.json
│   ├── pairs_*_draft.json          # 草稿資料 (context / emotion / negation_contrast)
│   ├── pairs_imported_train/val.json  character*.json  auto_learn_candidates.json
│   ├── corpus_*.txt                # 語料 (code_fullstack / code_html_css / zh_starter)
│   ├── mental.csv  mental.xlsx     # 情緒資料
│   └── dataset/{train,val}/class_a~d/   # 影像分類資料 (共 2400 張，不列)
├── install/install.ps1             # 安裝腳本
├── lib/                            # 前端殼（GUI / CLI / 影像）
│   ├── main.py                     # 桌面 GUI 入口 (python -m lib.main)
│   ├── GUI.py  img.py  img_analyize.py  AI_formula.py  basic.py
│   ├── NVIDIA.py  nvidia_api.py    # /model nvidia 用 (Rule 06 例外)
│   ├── faces_encoding.dat  logits, temperature and softmax.py
│   ├── test_NVIDIA.py  test_RAG.py  test_img.py
│   ├── components/                 # GUI / CLI 元件
│   │   ├── cli.py  command.py  conversation.py  gui.py  function.py
│   │   ├── camera.py  character_browser.py  markdown_view.py  schemdraw.py
│   │   ├── memory_store.py  conversation_store.py  session_store.py
│   │   ├── project_init.py  pcb_inspection.py  see_image.py
│   │   ├── test_*.py               # 對應上列各模組的測試
│   │   └── prompt/                 # prompt.py  prompt_traits.py  prompt_voice.py
│   ├── CVZone/                     # hand_track.py  pose.py
│   ├── RAG/                        # RAG.py  RAG_ex.py  README.md
│   ├── model/modules.py
│   ├── yolo/Instant Image Reconginizion.py
│   └── opencv2/                    # check_mouth  dnn  image  img_convert  img_to_gray  img_write  簽到 (.py) + 範例圖片
├── machine_migration/              # 換機備份 (MIGRATION_MANIFEST.md、checksums_sha256.txt、git_info.txt、requirements_freeze.txt)
├── materials_recongizion/          # 電子元件辨識 (capacitor.py、resistor.py、main.py、detect_and_read.py + test_*)
├── memory/                         # memory.json (/memory 指令)、usage.json
├── output/                         # 輸出 (三星ring2新聞消息.md、Music-Player/front/action.md)
├── shape-vision/                   # 獨立子專案：古典影像形狀辨識
│   ├── main.py  README.md  requirements.txt
│   ├── shape_vision/               # __init__  camera  gui  pipeline
│   └── tests/test_pipeline.py
├── tranning/                       # sinco 模型訓練
│   ├── swin_transformer.py  swin_detect.py  swin_handwriting.py  handwriting_data.py  text_lines.py   # Swin 骨幹／偵測／手寫辨識／資料／找文字行（#55）
│   ├── market_data.py  market_models.py  market_runs/   # 全台股／日股／美股／基金／期貨預測（#69）
│   ├── chats.py                    # seq2seq 聊天/程式碼模型 + smart_reply()
│   ├── transformer_chat.py  character_model.py  reward_model.py  embedding_model.py
│   ├── train_gui.py  train_utils.py  train_grpo.py  prompt_gui.py  bpe_tokenizer.py
│   ├── tools.py  auto_learn.py  typo_augment.py  agent_workflow.py  terminal_exec.py
│   ├── build_corpus.py  build_code_corpus.py  code_retrieval.py  code_snippet_import.py
│   ├── dataset_import.py  data_split.py  filter_manifest.py  package_checkpoint.py
│   ├── pcb_dataset_prep.py  kicad_dataset_convert.py  bayesian_utils.py
│   ├── yolo_custom.py  yolo_train_utils.py  pcb_defect_train.py  road_sign_yolo_train.py
│   ├── materials_yolo_train.py  region_refer.py
│   ├── CNN.py  OCR.py  RNN.py  RNN.md  image_analysis.py  image_classifier_bnn.py  road_sign_train.py
│   ├── cv_inference_check.py  inference_check.py
│   ├── speech_to_text.py  pinyin_units.py  syllable_lm.py  syllable_tts.py   # 語音辨識／合成（#53）
│   ├── voice_clone.py  prepare_audio.py  label_clips.py  align_lyrics.py
│   ├── download_commonvoice.py  aishell_import.py  diagnose_stt.py
│   ├── schmitt_trigger_train.py  circuit_diagram_train.py  circuit_kicad_to_schemdraw.py
│   ├── circuit_rule_check.py  circuit_schemdraw_render.py
│   ├── calculus_generator.py  calculus_solver.py  logic_reasoning_generator.py  word_problem_generator.py
│   ├── kernel_method.py  machine_learning.py  neural_network.py
│   ├── data.csv  sft_agent_data.jsonl  kernel_svm_model.pkl  linear_regression_model.pkl
│   ├── gpt_finetune_runs_log.txt  image_classifier_initial_run.log(.err)
│   ├── test_*.py                   # 每支訓練腳本對應的測試
│   ├── chat_runs/  code_runs/      # sinco 兩顆 checkpoint (config/history/vocab/encoder.pt/decoder.pt/progress.json)
│   ├── characters/                 # 周柯宇.json、character_chat_runs/、character_runs/
│   ├── MentalHealth/               # action.py  Overfitting.py  build_mental_health_data.py  emotion_runs/ ...
│   ├── image_classifier_runs/  schmitt_chat_runs/  schmitt_pretrain_runs/   # 各模型 checkpoint
│   ├── imagegen/                   # draw.py  test_draw.py  draw_runs/  demo_images/ (56 張，不列)
│   ├── data/                       # English.md、Quartus 教學、microcontroller_code_gen.py、reward_pairs.jsonl、schmitt_trigger_*
│   └── math/martix.py
├── typings/                        # js.pyi  pyscript.pyi  pyodide/{__init__,ffi}.pyi
├── web/
│   ├── backend/                    # FastAPI：app.py  detector.py  *_store.py  requirements.txt  .env  tests/
│   ├── frontend/src/components/    # 靜態 demo 頁 (index.html  script.js  style.css  python.py  google-auth-init.js)
│   ├── admin/frontend/             # 管理頁 (package.json  script.js  視覺電路圖.py  data/basic_data.sql  src/components/*)
│   └── Dockerfile  firebase.json  render.yaml  .dockerignore  .gitignore
├── 猜拳/                           # main.py  test_main.py  models/{labels.txt,model.tflite}
├── CLAUDE.md  README.MD  ErrorLog.md  to_do_list.md  UserPersonality.md   # 規則與紀錄
├── yolo11n.pt  yolo26n.pt  face_landmarker.task  pose_landmarker.task     # 預訓練權重
├── example_text_generation.py  package.json  pyrightconfig.json  前端部屬scp.md
└── 人工智慧模型-Sinco研發報告.docx  result.png  torch_install.log  .csv
```
