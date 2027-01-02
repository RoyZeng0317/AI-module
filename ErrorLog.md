# Error Log

## 2026-12-26：管理員登入只有密碼、沒有帳號

- **錯了什麼**：管理員登入只驗證密碼，沒有帳號。
- **改了什麼**：登入改成帳號＋密碼，錯誤訊息一律是「帳號或密碼錯誤」。帳號在後端電腦用 `python web/backend/admin_gui.py --set-username` 設定，密碼不變；改帳號或密碼後，先前的登入會失效。
- **銜接舊密碼**：還沒設定帳號的 `memory/admin_auth.json` 仍可只用密碼登入（畫面會提醒），設定帳號後兩者都要對。帳號欄位損壞時會關閉登入，不會退回只驗證密碼。
- **密碼檔**：只存 scrypt 雜湊與隨機鹽；`.gitignore` 的 `memory/admin_*` 已排除，git 歷史也沒有這個檔案。

## 2026-12-26：管理員也被使用上限擋住

- **錯了什麼**：每分鐘 20 次與 24 小時 20,000 字的限制沒有判斷管理員身分，登入後一樣會收到 429；`/api/chat` 和 `/ws/live` 都是。
- **改了什麼**：兩處共用 `app.py` 的 `_start_charge()`，登入的管理員不檢查上限；用量改記在「管理員」名下，不算進來源 IP，否則同一台電腦或同一個反向代理後面的一般使用者會被管理員的用量擋住。
- **驗證**：瀏覽器實測同一個 IP，一般使用者超過上限被擋，管理員登入後連續問 25 次都有回答；登出或偽造 cookie 會恢復限制。登入嘗試次數的限制沒有改。

## 2026-12-26：網頁後端 9 項測試失敗——安全標頭沒接上、中文來源連結壞掉

完整報告（錯了什麼、改了什麼、建議）見 [Agent/ErrorLog/2026-12-26-網頁安全標頭與連結.md](Agent/ErrorLog/2026-12-26-網頁安全標頭與連結.md)。重點：標頭從來沒有接到 `app.py`，不是合併遺失；過程中另外修好物件標籤的 XSS 漏洞。

## 2026-12-25：手機即時影像問答——測試與修正

完整報告（錯了什麼、改了什麼、建議）見 [Agent/ErrorLog/2026-12-25-mobile-live-qa.md](Agent/ErrorLog/2026-12-25-mobile-live-qa.md)。重點：看不到畫面的聊天模型會收到「這上面寫什麼」這類問題，問句解析已重寫；尚未在真的手機上測試。

## 2026-12-25（續）：斷詞評估的資料洩漏修正——驗證集挑版本＋重複句檢查

使用者問各功能訓練有沒有用 k-fold 避免 data leakage。檢查結果：斷詞器、錯字糾正器、transformer 都是固定分割、沒有用 k-fold；測試句沒有進訓練，但有兩個漏洞：(1) 第 2、3 版斷詞器是看**測試集**分數挑的，測試集等於參與了選模型；(2) 沒檢查 SIGHAN 訓練檔與測試檔之間有沒有重複句。

修正（`tranning/segmentation_data.py`）：
- `split_dev()`：每份訓練檔固定抽 2000 句寫到 `data/segmentation/icwb2/<語料>_dev.utf8`，完全不進詞典、標註器、錯字統計。`--evaluate`／`--evaluate-typos` 預設改量 dev，`--split test` 才量測試集。
- `check_leakage()`／`--check-leakage`：比對「去空白後完全相同」與「繁簡、全半形、標點、數字都忽略後相同」兩種重複，正規化後少於 6 字的短句不算。`--evaluate` 會另外報 `f1_without_dups`。
- 重複句結果：測試集 AS 40 句（0.28%）、CityU 0、MSR 18（0.45%）、PKU 17（0.87%），多半是「（新華社記者某某攝）」「值得注意的是，」這類固定句。驗證集裡 AS 有 3.8% 在訓練檔別處另有一份（AS 語料本身有重複句）。

重新挑版本：候選 A（標註器 400 萬字）、候選 B（650 萬字）都重訓，**只看驗證集**挑，標準是 AS＋CityU 驗證集 F1 平均：A 0.941、B 0.951，選 B。測試集只量一次：AS 0.925（排除重複 0.925）、CityU 0.927、MSR 0.841、PKU 0.882；錯字改回 AS 64%／CityU 62%／MSR 75%，誤改 3.4%／7.2%／4.8%。跟先前看測試集挑出來的數字（AS 0.924／CityU 0.929）幾乎一樣，表示先前的偏差很小，0.93 的目標仍未達到。驗證集 F1（0.95）高於測試集，因為驗證句和訓練句同一批來源，測試集是不同時期的新聞，所以對外報告以測試集為準。

仍保留的限制：錯字糾正的成本參數（PRIOR=6 等）是先前在訓練句上調的，那些句子也在錯字統計裡，沒有重調；造錯字與糾錯共用同一套易混字表，修正率對表外錯字偏樂觀。transformer 本身這次沒動，微調照舊是依 prompt 分組切驗證集、沒有 k-fold。

## 2026-12-26：上網能力不足

60 題自然問法只有 1 題會去查網路，修正後 58 題；五輪修正、真實網路測試結果、未解決項目與建議見 [完整報告](Agent/ErrorLog/2026-12-26-網路搜尋能力.md)。

同日第二次修正：「玉山有多高」引用到新中橫公路與北玉山，而且只附一個連結。原因是計分只看主題詞出現次數，以及拿到第一份百科摘要就停手；已修，見同一份報告的第二部分。

## 2026-12-25：網頁版管理員自訂介面——三步測試紀錄

**做了什麼**：新增 `web/backend/admin_gui.py`（密碼登入、背景設定、使用量總覽）與 `action.py` 的管理員彈窗。原本 `web/admin/` 只是資料夾名稱，任何連得上的人都看到同一份介面，所以先補上登入；反向代理轉進來的來源也是 127.0.0.1，不能用「本機連線」當成管理員。

**第一步：整個跑起來**。啟動真正的 FastAPI 後端，用 Chromium 載入真正的 PyScript／Pyodide 頁面，走完登入、換色、上傳圖片、看使用量、重新整理、登出，以及手機寬度。模型回覆用固定文字代替，資料寫在暫存資料夾。

**第二步：破壞測試，看到的錯誤與修法**：
1. 400M 像素的「圖片炸彈」回覆成「無法讀取圖片」：Pillow 在讀檔頭時就丟 `DecompressionBombError`，被當成一般壞檔。改成 413「圖片尺寸太大」。
2. 其他項目正常擋下：偽造 cookie、登出後重用舊 cookie、改密碼後的舊登入、連續猜密碼（每分鐘 5 次）、CSS 注入、太亮的顏色、SVG／GIF／截斷圖片、超過 10MB、設定檔與密碼檔損壞、連點多個顏色、使用途中登入過期。

**管理員影像內容規則（NudeNet）**：檢查失敗（沒裝套件、模型出錯）時一律不放行，避免規則無聲失效。用真的 NudeNet 模型測試時，把穿西裝的男性誤判成女性裸露：nudenet 3.4.2 對三通道影像多交換一次紅藍，直接給 cv2 的 BGR 影像等於顏色顛倒。改成先轉 RGB 再送進去後，手邊 5 張人物畫面都沒有誤擋（張數很少，不代表整體誤判率）；阻擋路徑用模擬的辨識結果測試，沒有用真實成人圖片量過準確度。

**原本就存在、這次沒有改的失敗**（在 main 上同樣失敗，共 9 項）：
- `test_xss_security.py` 8 項：`security_headers.py` 沒有掛進 `app.py`，`firebase.json` 也沒有 headers 設定，SECURITY.md 描述的安全標頭實際上沒有送出。
- `test_frontend_chat.py` 1 項：測試沒有載入 `source_link`。

## 2026-12-25：細粒度斷詞＋錯字容錯（取代 jieba 的方向）——三步測試紀錄

**做了什麼**：新增 `tranning/fine_segmenter.py`（詞典＋BMES 平均感知器，word／fine／char 三層顆粒度，繁簡逐字正規化共用統計）、`tranning/typo_corrector.py`（同音／近音／形近字＋英文編輯距離，用斷詞分數＋字雙連當語境）、`tranning/segmentation_data.py`（下載 SIGHAN 2005 icwb2 四份人工斷詞語料、訓練、評估）。接進 transformer：`bpe_tokenizer.py` 可選 `segmenter=`（BPE 只在詞內合併）、`transformer_chat.py pretrain --segmenter-dir`、finetune 的錯字噪聲改用真實易混字、`reply()` 推論前先糾錯。全部預設關閉，舊 checkpoint 行為不變。

**第一步：整個跑起來**。下載約 1000 萬詞語料，CPU 訓練斷詞器約 7.5 分鐘；用 300KB 維基語料＋742 筆對話跑 pretrain→finetune→帶錯字 reply（CPU 小模型，只驗證流程，回答品質不代表任何東西）。斷詞器與錯字統計會整包複製進 checkpoint 的 `segmenter/`。

**目標與結果（SIGHAN 測試集，依使用者規則三次未達標即停）**：
- 斷詞 F1 目標 0.93。第 1 版 AS 0.890／CityU 0.926；第 2 版（修全形數字、單一 jackknife 模型）AS 0.911／CityU 0.938；第 3 版（標註器多用 AS 語料，650 萬字）AS 0.924／CityU 0.929／MSR 0.841／PKU 0.881。**未達標**，採用第 3 版。MSR／PKU 偏低主要是斷詞標準不同（例如 PKU 把「第一」拆開），不全是錯誤。
- 錯字（每句換一個字：同音 70%／近音 15%／形近 15%）目標：改回率 ≥60%、乾淨句誤改 ≤5%。第 1 版改回 20~33%、誤改 44~70%；第 2 版（在訓練句上網格搜尋成本）AS 66%/4.2%、CityU 63%/12%；第 3 版（冷僻字保護、重複字保護）AS 64%/3.4%、CityU 62%/7.4%、MSR 75%/5.0%。**CityU（香港粵語新聞）誤改未達標**。斷詞 F1：帶錯字 0.865 → 糾正後 0.912（乾淨 0.928）。造錯字與糾錯用同一套易混字表，數字對表外錯字偏樂觀。

**第二步：破壞測試，看到的錯誤與修法**：
1. 漢字範圍寫錯：「豈」打成 U+8C48 而不是相容字 U+F900，範圍變成 U+8C48–U+FAFF，韓文、私用區都被當漢字。改用跳脫碼 `CJK_CLASS`，另把假名、韓文各自成一塊。已加回歸測試。
2. 冷僻字被亂改：「鬱龘靐齉爩」被改成「鬱達並齉與」（沒見過的字斷詞分數很低，換成常用字就加分）。語料出現少於 5 次的字一律不動。
3. 帶重音的英文被吃字：「naïve」camelCase 拆分把 ï 丟掉，`pretokenize` 拼不回原文。改成拆出來拼得回原字串才拆，拉丁擴充字母也算英文。
4. 近音字進不了候選：「因該→應該」（yin/ying）沒改，因為同音字把 30 個候選名額用光。近音另給 15 個名額。**但修好候選後「因該」仍未被改**（近音成本 2.0＋先驗 6.0 大於語境增益 7.25），因已用完三次調參，保留為待辦。
5. 錯字統計檔壞掉（截斷 JSON）會讓 `reply()` 整個丟例外。改成只停用糾錯並印警告。
6. 細拆偏好高頻單字：「高鐵票」→「高／鐵票」、「中英文字」→「中／英文字」。四字以內改用 maximin 挑切法，變成「高鐵／票」「中英／文字」。
其他破壞項目正常：空字串、純空白、emoji、程式碼、網址、2 萬字長文（約 9 秒，主要花在糾錯）、全形、連字、NUL／零寬字元、擴充 B 區漢字；`pretokenize` 接回去都等於原文。

**測試**：`test_fine_segmenter.py` 18 項＋`test_bpe_tokenizer.py`＋`test_transformer_chat.py` 通過。`test_context_format.py::test_context_training_tiny_cpu_and_overlap_rejected`、`test_context_v2.py::test_make_dataset_has_no_unk_and_refuses_overwrite` 失敗，改動前就失敗（缺檔 FileNotFoundError），與本次無關。

**還沒做**：真實 4060 上用 `--segmenter-dir` 重跑 pretrain／finetune 並跟現有 `gpt_chat_runs` 比回答；粵語用字的誤改；多字連錯（「窩門因該號號雪習」只改得動「學」）；漏字、多字。

## 2026-12-17：VoiceRecorder 錄音接近靜音

使用者回報錄音異常。預設輸入為 Realtek 立體聲混音，原程式沒有指定麥克風。既有 zh/voice_001.wav 長度 5 秒，16-bit 峰值只有 6，通過了原先的全零檢查。已加入輸入裝置選單和低音量檢查。

使用者確認已能正常錄音，中文 100 題錄製完畢。核對中文訓練集 80 筆、驗證集 10 筆、測試集 10 筆，皆為 16 kHz、16-bit、單聲道、5 秒 WAV，通過低音量檢查，無完全重複檔案。

## 2026-12-03：QLoRA 環境使用 CPU 版 PyTorch

使用者在 `yolo_track` 安裝 `bitsandbytes 0.50.2` 成功後啟動 QLoRA，程式因 `torch.cuda.is_available()` 為 False 停止。使用者環境回報 `torch 2.14.0+cpu`、`torch.version.cuda is None`、CUDA 裝置數 0；同一台主機的 `nvidia-smi` 可見 RTX 4060。原因是該 conda 環境安裝 CPU-only PyTorch，不是 GPU 缺席或 bitsandbytes 安裝失敗。

`tranning/qlora.py` 已加上 CPU-only PyTorch 的明確錯誤提示；`tranning/QLORA.md` 補上 PyTorch 2.14.0 CUDA 13.2 wheel 安裝命令。2026-12-04 使用者回報已更新為 `torch 2.14.0+cu132`、CUDA 13.2、`torch.cuda.is_available() == True`，裝置為 NVIDIA GeForce RTX 4060，因此原本的 CPU-only 環境問題已排除。QLoRA 訓練尚未重跑，bitsandbytes 4-bit 載入及訓練流程仍待驗證。

## 2026-10-28：卷積／直方圖練習的公式與顯示紀錄

使用者要求for迴圈影像卷積、禁用NumPy，並確認均衡化採獨立Lenna練習。初次只擷取Word一般文字時Filter2空白，核對OMML後確認為1/25乘5×5全1，沒有猜核。來源512×512、灰階參考850×846，保留來源尺寸，不將灰階轉換或尺寸差異當卷積結果。Filter1保留原係數，Sobel保留負值；原始JSON與clipped/minmax顯示分離，避免8位元圖片掩蓋運算值。

均衡化依原練習Y/Cb/Cr公式與CDF-min查表，以純迴圈實作；常數圖不除以0。手算與實際圖結果通過20項測試及獨立審查，Y範圍34–224展開為0–255，尚待使用者驗收視覺效果。測試初版Pillow getdata出現棄用警示，已換getpixel；無產品計算錯誤或NumPy使用。來源只讀與合成輸入位元組保持有驗證；未取得實圖執行前SHA，故不宣稱實際前後hash一致。未修改CNN-MNIST、未執行訓練、未改原始圖片或練習文件。證據見team-run/image-processing/REVIEW.md、BUILD_CONVOLUTION.md、BUILD_HISTOGRAM.md。

## 2026-10-28：開放式電學首輪訓練完成但生成品質未達標

使用者核准後，v2資料以lr1e-5、batch2、22電學＋22重播、凍結embedding與前7層，實際完成3 epochs／66更新；最佳epoch3 train_loss3.7697、dev_loss5.4044。每epoch都有train/dev loss落差警示，保留不擅自調參。候選保存於tranning/gpt_electricity_open_runs/pilot_v1，正式基底未覆蓋或切換。

獨立核對14個tensor僅最後block與ln_f變動、全部finite。原始GPT同問題／seed／解碼比較：dev基底0/10、候選0/10；候選首次test0/10；已見train抽樣也0/5，100Ω20V及節點／網目回歸仍偏題。這輪並未達到解題目標，不能以loss下降視為成功。四筆一般chat逐字相同，但不足以保證全能力保留。全部原始回答先落地再讀鍵，未經公式工具，test已開封不得再當新盲測。保留候選、不晉升、不自行追加訓練；下一輪依#43另行確認。

訓後審查腳本初次read_text未指定UTF-8遇cp950解碼失敗，改encoding='utf-8'後完成，非訓練異常。證據見data/electricity_open/PILOT_V1_RESULT.md、output/electricity-open/pilot_v1_evaluation及team-run/electricity-open/PILOT_V1_REVIEW.md。此為未達標試驗紀錄，不寫已驗收成功日誌。

## 2026-10-28：基本電學開放題被回答成情緒陪伴

使用者回報「你會解基本電學嗎？」及100歐姆／20V求電流得到偏題文字。一般聊天仍呼叫正式 `gpt_chat_runs`，先前只做題庫準備，沒有更新權重；結構式輸出檢查無法保證語意相關。新增共用本機歐姆定律與明示固定電路的節點／網目教學，明確標示非模型生成；另備生成式監督微調候選資料與受控入口，並保留原始GPT盲答，沒有正式訓練或切換模型。

審查修正：初版regex的 `\\b?` 造成PatternError；初版忽略SI大小寫把MA當mA，並對交流題套直流公式，現已拒絕不支援前綴與交流／阻抗範圍。訓練準備初版以zip對應題目與鍵、未排除重播保留題、best_epoch僅文字，改為id配對、過濾與實際紀錄。數值初稿過於集中，保留草稿，正式候選v2改為多種電流與單位結果。v2生成時原始碼hash與當時首答一致；後續程式加固造成現碼hash不同，保留歷史指紋、不倒填，Reviewer已逐題重現42題與目標一致。

獨立驗證103項測試與1000組精確KCL／KVL／映射驗算通過；42題preflight無UNK、最長205 tokens。全22筆train首答已持久化，test未作答。742筆原聊天資料以六個情緒詞命中115筆僅為關鍵詞統計，不能推論偏題全由情緒資料比例造成。正式權重、原訓練程式與既有四選一草稿指紋未變。證據見team-run/electricity-open/BUILD_A.md、BUILD_B.md、REVIEW.md；待使用者實際操作及逐輪核准訓練，未寫入已驗收修正日誌。

探索指令另遇PowerShell內Get-Command找不到sinco（工具程序與使用者終端環境不同）、rg將Windows萬用字元路徑視為非法；未修改使用者profile或別名，未宣稱已驗證sinco入口指向。建議用專案Python直接啟動來源CLI來確認本輪程式。

一次合跑既有隨機測試將答案18與題幹180的子字串重疊誤判為洩漏；未改既有測試以遷就功能，後續獨立103項測試通過。此既有測試的隨機／子字串判定限制保留紀錄。

## 2026-10-27：電學選項判別訓練器已實作、未執行訓練

新增 `tranning/electricity_finetune.py` 與 `test_electricity_finetune.py`（依 data/basic_electricity/PILOT_PROPOSAL.md）：只更新最後 block＋ln_f、四選項 cross-entropy、不讀 test 鍵、需明確 `--approved`、輸出新目錄。6 項工程測試以微型 GPT 通過；雲端環境無正式 gpt_chat_runs，未做任何真實訓練，仍待使用者逐次核准（#43）。環境備註：pytest 暫存目錄在專案外會觸發 inside_project 檢查，需 `--basetemp` 指到專案內；缺 torch 時 GPTAdapter 缺 checkpoint 測試會失敗。

## 2026-10-27：基本電學先作答、再核對的資料準備

43檔只讀盤點後僅24題可可靠核對為初始無圖MCQ，106/108掃描卷、圖題／承上、OMML缺失、官方4送分及不可靠試算表公式均未冒充標準題。試算表電荷常數1.602e-22與同表1.602e-19矛盾，保留原檔隔離，未重算公式或執行附件Python。研究時小數誤切題號與一次不完整Unicode正則PatternError已停止；正式題號切分避開小數選項，使用完整原頁及官方表核對。一次查找不存在context模組的rg錯誤已改讀實際context_format.py，未動該檔。

早期審查指出correct_option空值／多字元、衝突重複只留第一筆、重排選項未同群及devfeedback風險，已在正式產檔前修正。資料v1為18train／3dev／3test；推論不讀keys，原始作答先fsync，再由獨立評分步驟讀鍵；列舉／矛盾不給分，非MCQ待人工，feedback限train且無正解。61項工程測試通過。

直接正式GPT首答train9＋dev3共12題，UNK0／無截斷，全12偏題且無合法末行，分數0/12；三筆一般聊天原文另存，test未用。這是現有模型能力缺口，不以工具代答或把格式修正當物理推理。既有GRPO子字串reward與全組零分無有效相對信號，不直接套用。6份受保護檔hash相同，沒有optimizer更新。證據見team-run/basic-electricity/BUILD_LOG.md與output/basic-electricity；待使用者確認下一輪，未寫已驗收成功日誌。

## 2026-10-26：圖片搜尋誤入聊天與中文網址百分比碼

最終獨立審查：英文圖片搜尋處理紀錄已改依輸入語言顯示；Reviewer重跑六組測試160項全部通過、零略過，先前Tk初始化略過未在此輪重現。詳見team-run/image-search/REVIEW.md。

使用者輸入「你尋找有關周柯宇的圖片」時，既有路由只支援「辨識圖片＋路徑／網址」，沒有圖片搜尋分支，因而落入舊聊天模型並回覆無關文字。新增共用網路圖片搜尋、現有 characters.pt 目標篩選與獨立圖片預覽；未知姓名、零匹配、缺模型或推論失敗的搜尋候選均標明未確認，沒有重訓。既有維基及搜尋來源網址另以可讀中文標籤顯示，點擊仍用原始網址，保留 %2F／%26 與簽名。

探測 Bing 頁面曾有圖片資料，後續只回 script；DuckDuckGo 驗證頁、Baidu antiFlag、Yahoo500均未繞過。改採實測成功的360公開圖片JSON優先、Bing備援；部分第三方圖片403會略過。第一次探測輸出遇 Windows cp950 UnicodeEncodeError，後續探測設定 PYTHONIOENCODING=utf-8；產品CLI原有UTF-8設定保留。一次讀取不存在的 image_renderer.py 索引路徑失敗，確認既有檔案實為 detection_overlay.py，未建立錯誤路徑或修改該檔。

新增Tk連結測試首次以錯誤的Text.tag_bind查詢簽名造成TypeError，已顯式傳None修正並重跑；反覆建立Tk root仍會偶發既有初始化skip。相關測試159 passed／1 skipped；兩項新增GUI渲染測試通過。真實網路共用路由31.7秒取得三張候選、YOLO目標匹配0張且明示未確認；真Tk三分頁預覽開關煙測通過。權重SHA前後相同，不將工程測試當人物身份準確率驗收。證據見team-run/image-search/BUILD_LOG.md、PROBE.md、LIVE_REPLY.md；尚待使用者實際操作確認，不寫入已驗收修正日誌。

獨立審查PASS，指出新增英文圖片搜尋trace仍為中文的小項；已依輸入語言切換簡單英文trace並加斷言，最後同六組測試仍159 passed／1 skipped（既有Tk初始化），沒有其他範圍變更。

## 2026-10-26：人物單圖入口補上Tkinter結果主視窗

上一版img_character_predict.py僅選圖對話框與終端機姓名輸出，未滿足使用者要Tkinter顯示圖片結果的要求。已改預設開啟主視窗，含匯入、門檻、重新辨識、等比例預覽、繁體中文框／名稱／分數與無結果提示；--no-gui保留文字模式。推論在worker，queue由主Tk處理，關閉等待worker，錯誤移除舊圖避免誤讀。共享renderer只新增可選空結果文字，物品預設不變，MNIST未改。

9項測試通過；另用真characters.pt及白色合成圖完成Tk預覽／無人物結果／關閉煙測，模型SHA不變。未重訓或使用實體鏡頭，未將介面測試當人物身份準確率驗收。說明同步lib/yolo/CHARACTERS.md與team-run/character-detection/IMAGE_GUI_BUILD.md。


## 2026-10-26：獨立人物圖片匯入預測入口

依使用者要求新增tranning/img_character_predict.py，沿用img_mnist_predict.py的路徑／參數、prepare_image、get_model、main與CLI區段，原MNIST程式未修改。不指定圖片時開啟選圖，亦支援圖片路徑或test_img_dir設定；只讀characters.pt，彩色BGR與EXIF／透明底處理，不套MNIST灰階，不訓練或改權重。8項新測試通過，含中文路徑、色彩、唯讀來源、模型名稱輸出、無框／取消、非法門檻與空權重；另以白色合成圖載入真實characters.pt執行，模型SHA未變。此為管線驗證，不代表人物身份準確率驗收。


## 2026-10-26：人物已訓練但best與固定門檻造成漏判

人物資料確實獨立在data/character_detection，136張中84已儲存標註；本次run d15bd93e0eed427d84a9ae9e0f74e6a7用54train／30val、5類，原characters.pt已非空且可載入。以使用者標註為真值、同類IoU>=.5配對，best在conf.35 TP5 FP0 FN26；last在conf.25 TP24 FP1 FN7，.15 TP25 FP3 FN6。這是現有val診斷，不是身份驗證保證，先前僅說輸出圖片還需訓練不適用本次實況。

已備份原characters.pt並用本run last.pt發布，SHA256與來源一致；物品資料及物品腳本權重未改。人物視窗加入best／last發布選擇（依本輪驗證預設last）、發布後清模型快取；共用標註視窗加入可設定偵測門檻，預設.25，避免寫死.35。外部更新後須重啟人物視窗，並按使用自訂模型偵測。52張未完成標註影像未刪除，也未移到物品目錄。

35項回歸通過；新增快取／門檻測試時第二次Tk建立出現invalid command name tcl_findLibrary，屬本機已見的Tk初始化現象，未改專案外安裝，另單項新程序複驗。沒有操作實體相機或再訓練。比較數據保存於output/character-detection-diagnosis/checkpoint_thresholds.json，說明同步lib/yolo/CHARACTERS.md。


## 2026-10-26：人物模型characters.pt為空檔，建立獨立資料與訓練入口

使用者要求人物特徵另存獨立.pt。實際檔案tranning/yolo_runs/custom/weights/characters.pt為0bytes，不能作為已訓練權重或訓練起點。本次保留空檔，新增lib/yolo/character_labeler.py，人物資料data/character_detection與run目錄tranning/character_detection_runs獨立；成功訓練後才備份並發布characters.pt，不改物品資料及攝影機模型路徑。35項相關測試通過，含真Tk隔離與假checkpoint檔案發布契約；沒有執行真實人物訓練或身份驗證，不能宣稱辨識品質及未知人拒絕已實作。操作見lib/yolo/CHARACTERS.md。


## 2026-10-26：最新YOLO best.pt分數過低，改用經比較的last.pt及可調門檻

使用者回報疑似門檻過高。最新602e...權重best.pt在訓練快照train+val的179個真值框上，conf=.25/.15/.10均0個預測；抽查最高分僅.0103～.0184。同run last.pt則conf=.25 TP127 FP10 FN52；.15 TP155 FP38 FN24；.10 TP164 FP67 FN15，皆以同類IoU>=.5配對。這些是訓練快照診斷，不是獨立準確率。mAP排序成績好不保證在固定門檻有足夠分數，不能只憑best檔名與類別齊全就切換；前回只確認能載入後切換不完整。

已切換同run last.pt、預設conf=.15，加入--conf與即時-/+調整，畫面顯示目前門檻；更低門檻會增加誤報，不能當品質修復。最新args使用yolo26n、batch128，85張每epoch僅1批，和先前較佳yolo11n/batch4不同，也是後續訓練需檢查因素，不能由此單獨證明所有漏判原因。未重訓、未變更標註或操作實體鏡頭。比較數據留在output/object-detection-diagnosis/threshold_88.json及threshold_88_last.json。


## 2026-10-26：88張物品資料重訓後即時腳本仍使用50張舊權重

使用者回報訓練後部分物品仍不顯示。工作區已88張、15類，最新602e16d7b6a548b9b322fec81c7e9b22訓練快照有錢包／睡眠耳機／零錢分類器，但攝影機仍指定expanded_50_transfer11（13類且無這三類）。已僅將即時腳本權重路徑改為最新best.pt，保留conf=.25及其他設定；須重啟才能載入。睡眠耳機只有2個train框、剪刀3個、存錢筒4個，鉛筆無train框，val仍只有直尺／耳機／立可帶／鑰匙各1框，因此不能宣稱換權重就能保證每類辨識。未重訓或操作實體鏡頭，亦未將人物身份辨識當成已完成功能。


## 2026-10-26：YOLO啟動時cv2匯入被中斷

使用者執行即時腳本在第一行import cv2出現KeyboardInterrupt，尚未載入YOLO或best.pt。使用同一專案.venv獨立測試：OpenCV5.0.0正常匯入，耗時0.144秒、exit0，未重現卡住。KeyboardInterrupt代表程序收到中斷訊號，不能據此判定套件損壞或模型錯誤，亦不能僅憑trace斷言是使用者按Ctrl+C。環境同時安裝opencv-python與opencv-contrib-python5.0.0.93，暫未證實與本次中斷有因果關係，未卸載或修改套件、程式、模型。建議重新執行；若再次停住再紀錄等待時間與獨立匯入結果。


## 2026-10-26：Transformer多輪串接完成，語意微調未達標

新建共用dialogue_v1、有限history預算／完整輪裁切、回答loss mask及動態padding，GUI/CLI/Web補history與隔離、/resume clear清history、/clear仍只清畫面。新checkpoint的repetition penalty只作用於生成片段；legacy維持舊格式與澄清，不切換未達標候選。資料1356train／200val／200test，val/test各152unique，原先136為估算錯誤已訂正。

初始manifest以LF字串算hash，Windowswrite_text寫成CRLF造成byteshash不符，資料本身沒被更改；已修read_bytes，保留原logical content_sha256，補實際落盤hash測試。先前評估程序在評估器更新前已import，code版本不一致的val報告只保留歷史，最終用凍結評估器全部重跑。原test實際byteshashb0f77dba42577f92866025e60bd849f1e824a66ad8a369ec505347df837d4f12不變。

兩次真實有界GPU微調：pilot_v1最佳epoch2；pilot_v2新增2048本地詞表跨度複述練習，解除凍結、lr5e-5、epoch4早停，最佳epoch1。最終test去重macro14.71%，只有姓名32.35%／物品26.47%有進展，偏好與格式0%；單輪回歸20/20跌至3/20，故不換正式gpt_chat_runs。訓練loss下降不等於理解，沒有用regex/runtime固定答案掩蓋。詳見team-run/transformer-context/EXPERIMENT.md與output/transformer-context原始報告，語意仍待改善，不寫修正成功紀錄。

初次前端測試112pass1fail為角色測試patch指到舊module，改為實際lib.components.character_browser後通過；未改角色實作。獨立工程回歸223項通過，後續新增hash／課程／REPL／legacy保護測試另通過。曾因同時代理數限制無法喚醒規劃代理，後續補強由主代理記錄決策並獨立審查，未改門檻或外部呼叫。


## Transformer本地上下文與指令遵守檢查（待修正）

使用者主要回報不記得上下文／不遵守要求。唯讀檢查確認GUI雖保存並傳遞history至smart_reply_traced，一般分支卻只呼叫transformer_chat.reply(message)，reply只編碼當句+SEP，未收到前輪；本地分支亦未自動讀取memory_store。SFT採單輪prompt/reply，尚無一致多輪角色格式。真實正式權重固定seed抽樣出現姓名答成sinco、單字限制未遵守、機器學習問題答非所問，目前output_issue未捕捉。主模型17,465,088參數／8層／6頭／384維／8000BPE／512tokens；主history最佳epoch26，訓練與驗證有落差，但程式會恢復最佳權重，不能誤稱model.pt是最後epoch。詳細[現況報告](output/transformer-audit/STATUS.md)、[獨立檢查](output/transformer-audit/REVIEW.md)與原始樣本已保存。此回合未改推論／訓練程式或權重，未重訓，不記為修正完成。


## 2026-10-25：使用者確認YOLO物品辨識改善

使用者回饋「這次的準確率很高了」，已依確認寫入[修正成功紀錄](Agent/ErrorLog/Success/2026-10-25-YOLO物品標記與小資料訓練修正.md)，包含原因、最後設定、實測比較、剩餘限制及下次排查順序。此為目前使用情境的正向確認，不代表已測得所有類別泛化準確率。整理時發現舊索引提到的Agent/ErrorFinished目錄已不存在，改依實際Agent/ErrorLog/Success目錄新增，沒有刪除歷史紀錄。


## 2026-10-23：img_nmist.py 資料載入參數名稱錯誤

- 錯誤：`image_dataset_from_directory()` 不接受 `img_size`，執行時產生 `TypeError`。
- 修正：`lib/img_nmist.py` 改用 `image_size=(img_h, img_w)`；保留既有的 `validation_split=0.2` 與訓練設定。
- oneDNN 訊息是運算後端提示，並非此次中斷原因。
- 接續檢查發現資料夾名稱拼成 `MNIST_Traning`，實際為 `MNIST_Training`，已一併修正。

> **2026-09-14 補記**：`to_do_list.md`／Claude memory 裡多處引用「ErrorLog #22」
> 「ErrorLog #23」「ErrorLog #29」，代表根目錄這份 `ErrorLog.md` 過去確實累積到
> 至少 29 號。但今天要新增紀錄時發現**這個檔案在磁碟上完全不存在**：`git log --all`
> 對它唯一的紀錄是 2026-08-17 commit `3d232f4`「刪除」（當時改成
> `Agent/ErrorLog/YYYY-MM-DD.md` 分日期檔案），但 memory 顯示 2026-09-10 那次
> 對話確實有寫入過「entry 22」——代表這份檔案後來被重建過，但那次重建從未被
> `git add`，之後不知道在什麼情況下又整份消失，也沒有留下任何 git 紀錄可查。
> **結論：1~29 號的完整內容目前已經遺失**，只能從 `to_do_list.md`（#21/#22/#23/#27/#29
> 一帶）跟 Claude memory 裡的摘要片段拼湊大概內容，原始細節找不回來了。這份檔案
> 從第 30 號重新開始記錄；建議之後每次修改都順手 `git add ErrorLog.md`，避免
> 未追蹤檔案再度整份遺失。

## 30. sinco 一般聊天（Transformer 分支）對英文輸入給出不合理的短回覆

**回報**：2026-09-14，使用者用英文跟 sinco 對話：
- 「hello, how are you?」→ 回「I'm thanking」
- 「what are you doing now?」→ 回「I'm!」

兩則回覆都文法不通、答非所問，使用者判定為「模型回應不合理」。

**現況確認**：一般聊天分支目前預設呼叫 `tranning/transformer_chat.py` 的
`reply()`（`chats.py` 的 `smart_reply_traced()` 自 2026-09-10 起改成呼叫這支，
GRU `chat_runs` 不再是預設路徑，見 to_do_list.md #27）。

**根因分析**（未實際重訓，純檢查現有 checkpoint／資料）：
1. `data/pairs.json`（609 筆）裡確實有 `"how are you" -> "I'm good, thanks for
   asking"` 這筆一模一樣的訓練資料，但沒有任何一筆涵蓋
   「what are you doing now」這類問法——英文語料本來就比中文語料稀疏。
2. `tranning/gpt_chat_runs/history.json` 最後一個 epoch（41）：
   `train_loss = 0.247`、`val_loss = 2.156`，兩者差距非常大，是典型的
   **過擬合**——8 層／384 維的 Transformer 對只有 609 筆的 finetune 資料集來說
   偏大，模型記得住見過的句子，但對「幾乎一樣但不完全一樣」（如 "how are you"
   實際上有練過，卻仍生成走樣的 "I'm thanking"）或完全沒見過的英文問法
   （"what are you doing now"）就很容易生成不連貫的短句。
3. 生成本身是取樣（`temperature=0.7`／`top_k=30`／`top_p=0.85`，非貪婪解碼），
   在分布外（out-of-distribution）輸入上取樣容易放大不連貫程度，跟
   ErrorLog #22（同一顆 checkpoint 對「我今天心情不好」有 37.5% 機率把負面
   情緒誤判成正面）是同一個「17M 參數模型的容量天花板」問題的另一種病徵，
   不是新的獨立 bug。

**尚未修正**。可能的修法（都需要 GPU 訓練時間，依
`feedback_no_unattended_long_training` 記憶規則，要先跟使用者確認要採哪個
方向、什麼時候做，不會自己擅自開一輪重訓）：
- 補更多英文日常對話的 pairs（尤其是閒聊類問法的變體），再重新 finetune；
- 降低模型容量或加強正則化（更高 weight decay／更早 early stop）減少過擬合；
- 純調整解碼參數（比照 2026-09-10 那次靠 `repetition_penalty` 不重訓就改善
  重複迴圈的做法）——但這次的病徵是「短且無意義」而非「重複迴圈」，不確定
  單靠調參能不能解決，需要先用同樣的測試句實際比較。

**相關**：ErrorLog #22（同顆 checkpoint 的負面情緒誤判，37.5% 機率）、
to_do_list.md #27（Transformer 分支整段訓練與上線過程）。

## 31. `web/backend/app.py` 的 sys.path 順序讓 `import conversation_store` 一直載到桌面版那份

**發現於**：2026-09-14，實作 to_do_list.md #36（對話紀錄依 Google 帳號分開）
時，替 `web/backend/conversation_store.py` 加上必填的 `owner` 參數後，
`pytest web/backend/tests/test_app.py` 直接炸出
`AttributeError: 'str' object has no attribute 'exists'`，traceback 指向
`lib\components\conversation_store.py:66`——不是我改的那支檔案。

**根因**：`app.py` 開頭依序
`sys.path.insert(0, BACKEND_DIR)` → `TRAINING_DIR` → `FRONTEND_DIR` →
`COMPONENTS_DIR`，每次 `insert(0, ...)` 都會把新路徑推到最前面，結果最後
`sys.path[0]` 是 `COMPONENTS_DIR`（`lib/components/`）。這個資料夾底下也有一支
同名的 `conversation_store.py`（桌面 GUI/CLI 版，函式簽名是
`create_conversation(path=None)`，沒有 `owner` 參數），Python 找模組時
`COMPONENTS_DIR` 排在 `BACKEND_DIR` 前面，`import conversation_store as
convo_store` 這幾年來實際上一直載到桌面版那份，`web/backend/
conversation_store.py` 形同沒被用到。過去兩份檔案的 API 一直保持同步
（docstring 裡也明講「改一邊要記得同步改另一邊」），所以行為看起來完全正常，
沒人發現真正被 import 進來的是哪一支。

**影響範圍**：只有這次新增的「對話紀錄依 Google 帳號隔離」功能會踩到——舊的
兩份 API 只要維持完全同步，這個 shadowing 不會造成任何可觀察的行為差異；
但這次刻意只在 `web/backend/conversation_store.py` 加 `owner` 欄位（桌面版
沒有 Google 登入概念，不需要），兩份 API 第一次真的產生分歧，才讓這個
排序問題浮出水面。

**修正**：把 `sys.path.insert(0, str(BACKEND_DIR))` 移到四行的最後一行執行，
讓 `BACKEND_DIR` 排在 `sys.path[0]`，`import conversation_store` 真的載到
這支後端自己維護的檔案。已確認 `web/backend`、`lib/components`、`tranning/`
三個資料夾之間沒有其他同名 `.py` 檔案會被這個排序調整意外影響到。
`pytest web/backend/`（41 項）、`pytest lib/components/
test_conversation_store.py`（14 項）都全過。

**相關**：to_do_list.md #36。

## 32. 長時間訓練跟著 VSCode 關閉一起中斷，中途沒有 checkpoint 可以續跑

**回報**：2026-09-14，`tranning/code_runs`（`chats.py --data code_pairs.json`）的訓練跑到一半，使用者不慎關掉 VSCode。

**確認**：
- `tasklist` / `Get-CimInstance Win32_Process` 查無任何 `chats.py` 相關 python 行程仍在執行（僅剩兩個跟本專案無關的 `AutoPush\lib\GUI.py` 行程）。
- `tranning/code_runs/progress.json` 停在 `"epoch": 2488, "epochs": 3000, "percent": 82.9, "done": false`，最後寫入時間 21:04:13，跟發現當下（21:05:24）只差約 1 分鐘，確認是被砍掉當下、不是訓練自己跑完收尾。
- 但 `encoder.pt`/`decoder.pt` 最後寫入時間是 18:40:58，比 `progress.json` 停下的時間早了 2 小時 24 分——`chats.py` 目前只有在**整個訓練跑完**時才寫一次模型權重，`progress.json`/`history.json` 才是逐 epoch 更新。等於這 2488 個 epoch（約 2.4 小時）的訓練成果完全沒有 checkpoint 可續跑，只能整個重來。

**根因（兩個疊加）**：
1. 訓練行程掛在 VSCode/Claude Code 這次工作階段底下執行，VSCode 關閉時子行程被一併終止，沒有用能獨立於編輯器存活的方式（背景服務／`nohup`＋`disown`／獨立視窗）啟動。
2. `chats.py`／`transformer_chat.py` 的權重存檔時機只在訓練全部結束時寫一次，沒有像 `progress.json` 一樣逐 epoch（或每隔 N epoch／每隔固定時間）存一次中途 checkpoint。

**原則（往後所有長時間訓練都要遵守，不只這次）**：
1. 啟動任何預期跑超過幾分鐘的訓練前，先跟使用者確認要不要現在跑、要用什麼方式背景執行——沿用既有 `feedback_no_unattended_long_training` 記憶規則，不擅自開跑。
2. 訓練腳本要能中途存 checkpoint（例如每隔 N epoch 存一次權重，取代「全部跑完才存一次」），這樣中斷後才能從最近的 checkpoint 續跑而不是整個重來。**這項程式碼修改本身還沒做**，列入 to_do_list.md #37 待辦。
3. 在確認第 2 點修好之前，任何長時間訓練都要明確告知使用者「中途中斷=整段重來」這個風險，並提醒不要在訓練跑著的時候關閉 VSCode／編輯器視窗。

**現況**：本次 `code_runs` 訓練需要從頭重跑（無中途 checkpoint 可續），使用者選擇明天再繼續，這次先不重啟。

**相關**：`feedback_no_unattended_long_training` 記憶規則、to_do_list.md #37。

## 33. 網頁前端英文對話中途被回覆成不相關的中文短句

**回報**：2026-09-16，使用者在網頁前端（web/frontend 或 web/admin）跟 sinco 對話：
- 「how are you?」→ 回「I'm good, thanks for asking」（正常）
- 接著「ok, got it.」→ 回「可以幫你看」（答非所問，且語言從英文突然跳成中文）

**確認**：`web/backend/app.py:510-549` 的 `/api/chat` 直接把使用者原文丟給
`smart_reply_traced()`，沒有任何語言偵測／過濾。一般聊天分支會走到
`tranning/chats.py:687` 呼叫 `tranning/transformer_chat.py` 的 `reply()`；
這支是純自迴歸取樣（`transformer_chat.py:624-643`，
`temperature=0.7`／`top_k=30`／`top_p=0.85`／`repetition_penalty=1.3`），
聊天分支**沒有**像 `sinco-code` 分支那樣對 `data/pairs.json` 做相似度檢索
（`code_retrieval.retrieve()` 只用在 `chats.py:658-668` 的程式碼分支），
所以「可以幫你看」不是比對錯到不相關的訓練資料，是模型對分布外輸入直接
生成出來的。

**根因**：`data/pairs.json`（609 筆）裡只有約 31 筆（≈5%）是英文提問，且
沒有任何一筆接近「ok」「got it」這種簡短應答；`pretrain()` 用的
`data/corpus_zh_starter.txt`（zh-wiki 語料）幾乎 100% 是中文。模型整體
token 統計嚴重偏中文，遇到訓練時完全沒見過的英文簡短句型，取樣時就會
偏向高機率的中文字詞組合，生成出一句語法通順但完全不相關的中文——跟
ErrorLog #30（同一顆 17M 參數 checkpoint 對分布外英文輸入生成不連貫短句）
是同一個容量天花板問題，這次多了「連語言都會跳掉」這個新病徵，之前沒記錄過。

**尚未修正**。修法方向與 #30 相同（補英文日常對話 pairs 再重訓／調整解碼
參數／降低模型容量或加強正則化），是否要現在動手、選哪個方向，需要先問
使用者，不擅自開訓練（`feedback_no_unattended_long_training` 記憶規則）。

**相關**：ErrorLog #30（同顆 checkpoint 對分布外英文輸入的病徵）、
to_do_list.md #27。

## 34. lib/opencv2/dnn.py 攝影機物件偵測只顯示最後一幀、縮排錯誤

**症狀（程式碼審視發現，尚未實機執行）**：`imshow`／`waitKey(0)` 寫在 `while` 迴圈外，只會顯示最後一幀；`net = cv2.dnn.readNet(...)` 與 `VideoCapture(0)` 縮排在 `with open(...)` 區塊內；沒有 `cap.release()`；設定檔副檔名寫成 `protext.txt`（Caffe 設定檔應為 `prototxt`）。

**修正（2026-09-21）**：`imshow` 移進迴圈並用 `waitKey(1)`，按 q／ESC 離開；縮排修正；補 `release()`；模型路徑改為相對腳本所在的 `lib/opencv2/models/`，缺檔時明確丟 `FileNotFoundError`；類別名稱改 `splitlines()`，索引越界不再 IndexError；移除每幀 `print`。

**尚未驗證**：`lib/opencv2/models/` 內沒有 `MobileNetSSD_deploy.caffemodel`／`.prototxt.txt`／`MobileNetSSD_labels.txt`，需使用者自行放入後實機測試。副檔名 `protext`→`prototxt` 是推測，若使用者檔案本來就叫 `protext` 需改回。MobileNetSSD 為現成預訓練模型，與 Rule 06 有衝突，是否保留待使用者決定。

## 35. sinco 一般聊天模型過擬合追蹤：finetune 已早停、pretrain v2 中途停在 17/25 epoch 無行程可查

**回報**：2026-09-29，`Agent/ErrorLog/2026-09-29.md` 記錄使用者要求對「一般聊天大量口吃／過擬合」做深度研究。這題本身已經是 to_do_list.md #42／#43 正在追的問題，本次只做現況診斷（`AskUserQuestion` 問過使用者，這輪範圍限定聊天模型、只診斷不訓練）。

**確認**：
1. `tranning/gpt_chat_runs_v2/history.json`（#42 的 finetune，`patience=10`）：`val_loss` 在 epoch 7 見底（3.8526），之後緩慢爬升到 epoch 17 的 3.9823，`train_loss` 同期從 2.447 一路壓到 1.112——是教科書等級的過擬合曲線；紀錄停在 epoch 17（7+10=17，`patience` 剛好打滿），檔案最後寫入時間 2026-09-22，判斷已依 early stop 自然結束，不是被中斷。
2. `tranning/gpt_pretrain_runs_v2/history.json`（#43-5，已套用「語料含 `pairs.json` 口語內容」的 BPE 修法）：`val_loss` 在 epoch 11 見底（4.4209），epoch 17 回升到 4.4808，`train_loss` 同期仍持續下降（3.52→3.01），同一種過擬合訊號在 pretrain 階段也已出現。
3. `history.json`／`model.pt` 最後寫入 2026-09-28 21:35:11，`checkpoint/` 底下最新一筆是 epoch 15（21:30:46）；`tasklist`／`Get-CimInstance Win32_Process` 查無任何跟本專案相關的 python 行程（僅兩個 `AutoPush\lib\GUI.py`，無關）。代表這個原本規劃跑 25 epoch 的 pretrain，在 epoch 17 之後、離目標還差 8 epoch 時就沒有再繼續，且發現當下（2026-09-29）已經超過 24 小時沒有動靜——研判是行程中途被中止（跟 ErrorLog #32 同一種「訓練行程跟編輯器/終端機一起被關掉」模式），不是正常跑完。好消息是這次有 `checkpoint_every=5` 安全網（#42 補的功能），只丟失 epoch 15→17 這 2 epoch 的進度，能從 `checkpoint/` 續跑，不用整個重來。

**根因**：跟 to_do_list.md #43 第 301 行已下的診斷一致——8 層／384 維／約 1746 萬參數的 Transformer，相對 `data/pairs.json` 目前 742 筆的資料量仍然偏大，不管是 finetune 還是（這次已擴充語料的）pretrain 階段，都在總 epoch 數還沒跑完前 `val_loss` 就見底反彈。目前的診斷是資料量仍是主要瓶頸，架構是否要縮小，依 #43 既定順序（資料量→斷詞→embedding→架構）要等前面步驟都試過才輪到。

**尚未修正**。這次只診斷、不訓練（使用者本輪明確選擇）。待使用者決定的選項：
- pretrain v2 要不要從 `checkpoint/`（epoch 15）續跑到 25 epoch，還是就此用 epoch 11 附近的權重當 pretrain 基底往下走 finetune；
- finetune（`gpt_chat_runs_v2`）已經因為 `patience` 自然早停，其 val_loss 最低點（epoch 7，3.8526）本身也還沒優於舊版 `gpt_chat_runs` 的最終數字（ErrorLog #30：`val_loss=2.156`），需要先用同一批測試句實測比較才能判斷是否真的優於舊版，不能只看數字；
- 是否要現在就啟動任何一段訓練，依 `feedback_no_unattended_long_training` 規則，個別詢問。

**相關**：to_do_list.md #42／#43、ErrorLog #30／#32／#33、memory `feedback_no_unattended_long_training`、`feedback_training_checkpoint_and_detach`。

**2026-09-30 修正（程式碼部分）**：`transformer_chat.py` 的 `finetune()` 新增凍結 embedding/底層 block、label smoothing、prompt 錯字擴增、pretrain 語料 rehearsal 四個抗過擬合機制（CLI 預設開前三項），細節見 to_do_list.md #44。**真實訓練尚未執行**，效果待用 `gpt_chat_runs_v4` 實測驗證後才能標記為已修正。

## 36. `git push` 一直失敗：`RPC failed; HTTP 500` / `unexpected disconnect while reading sideband packet`

**回報**：2026-09-29，使用者要求把本地領先 origin/main 的 commit push 上 GitHub，push 直接失敗。

**根因**：待推送的 3 個 commit（`模型訓練PCB`、`資料訓練擴增與報告編寫已知錯誤`、`股票預測數據資料集`）裡，前兩個一次性新增了約 **7.3GB** 的內容：
- `data/pcb/archive/PKU-Market-PCB(...)` 原始資料集（見 `project_pcb_defect_dataset_found` 記憶），數千張圖片，每張約 5-6MB；
- 6 份幾乎完全相同的 `model.pt` checkpoint（`gpt_chat_runs_v2`、`gpt_chat_runs_v3`、`gpt_pretrain_runs_v2` 各自的頂層與 `checkpoint/` 子目錄下各一份，每份約 72MB）。

`.gitignore` 本來就有排除舊版 `tranning/gpt_chat_runs/`、`tranning/gpt_pretrain_runs/` 整個目錄（可重新產生/太大），但改版後新增的 `_v2`／`_v3` 目錄名稱沒有同步補上規則，才會被意外整包 commit 進去。單次 push 7GB+ 遠超過 GitHub HTTPS 服務穩定處理的範圍，才會回 HTTP 500。

**修正過程**（依使用者要求：最多 5 次修正）：
1. `git config http.postBuffer 1048576000` + `http.version HTTP/1.1` 後重試 → 失敗，仍是同樣錯誤。
2. 單純重試（排除暫時性問題）→ 失敗，確認不是網路瞬斷。
3. 用 `git diff-tree`／`git cat-file --batch-check` 精確定位是哪個 commit、哪些檔案造成 7.3GB，向使用者說明兩條可行路線（從 commit 中移除大檔案 / 改用 Git LFS / 先不處理只記錄），使用者選擇「從尚未推送的 commit 中移除大檔案」。
4. 先建立備份分支 `backup-before-cleanup-20260929`（指向重寫前的原始 3 個 commit），再用 `git filter-branch --index-filter 'git rm -r --cached --ignore-unmatch ...' -- origin/main..HEAD` 只重寫這 3 個本地尚未推送的 commit，把 `data/pcb/archive` 與 6 份 `model.pt` 從歷史中移除（origin 上沒有這些 commit，重寫不影響任何共享歷史）。
   - **副作用**：`filter-branch` 重寫後會用新 HEAD 覆蓋工作目錄，導致這些大檔案連硬碟上的實體檔案都被砍掉，不只是取消追蹤——不是預期行為，發現後立刻用 `git checkout backup-before-cleanup-20260929 -- <paths>` 把檔案救回硬碟（再 `git reset` 取消暫存，維持未追蹤狀態），沒有實際遺失資料，但這是這次操作裡最大的風險點，下次做同類 `filter-branch` 清理前應該先預期這個副作用。
   - 在 `.gitignore` 補上 6 個 `model.pt` 精確路徑與 `data/pcb/archive/` 整個目錄，避免以後又不小心重新加回版控。
5. 重新 `git push origin main` → 待推送內容降到約 18MB，push 成功（`e5fa380a..73071297`）。

**已修正**。備份分支 `backup-before-cleanup-20260929` 目前仍保留在本地（未刪除），供之後需要回頭核對原始歷史時使用；它只存在本機，不會被 push 上 GitHub。

**相關**：`project_pcb_defect_dataset_found`（PCB 資料集來源）、`project_transformer_chat_retrain_v2` / `project_nlp_strengthen_plan`（`gpt_chat_runs_v2`／`gpt_pretrain_runs_v2` 這兩顆 checkpoint 的訓練脈絡）。

## 37. /character 選了角色，回覆卻還是 sinco 本人（角色性格完全沒生效）

**回報**：2026-09-30，使用者回報「人物的學習模擬個性不夠接近一般人類的回答，要能夠依使用者描述的性格進行對話」。

**根因**（查程式碼確認，不是推測）：2026-09-10 把 `chats.smart_reply_traced()` 的一般聊天分支從 GRU 換成 `transformer_chat.reply(message)` 時，這一行**沒有帶 `out_dir`**——GUI（`conversation.py`）／CLI（`cli.py`）／網頁（`web/backend/app.py`）切換角色時改的是 `out_dir=character_chat_runs`，但一般聊天分支完全不看它。結果從 9/10 起：選了「周柯宇」，聊天視窗標籤顯示周柯宇，實際回覆卻是 sinco 一般模型；角色卡的描述、氣質分數、你寫的對話範例一個都沒被用到。另外兩個既有限制讓問題更明顯：(a) 舊的 `character_chat_runs` 是 GRU 死記 21 句（loss 0.0006），沒背過的問法本來就答不好；(b) 所有角色共用同一顆 checkpoint，新角色只寫描述完全沒有作用。

**修正**：新增 `tranning/persona_chat.py`，`smart_reply_traced()` 新增 `character` 參數，GUI／CLI／網頁三個前端都把目前角色名字傳進去。角色回覆流程：你寫的角色範例（相似度比對，會先拿掉角色名字/暱稱）→ 沒有範例時讓 sinco 產生 6 個候選、依性格打分挑一個再改寫成角色語氣（拿掉 AI/sinco 身分句、只留口語一兩句、依性格補語尾/稱呼/表情，高冷型則反過來精簡）→ 模型沒訓練時用依性格寫好的備用短句。性格來源 = 角色卡滑桿分數 + 從自由描述文字抓到的性格關鍵字，所以只寫描述的新角色也能用。詳見 to_do_list.md #45。

**已修正（程式碼）**，`pytest tranning/test_persona_chat.py`（13 項）、`test_chats.py`、`lib/components/test_cli.py`、`web/backend/tests/` 全過。尚待你在 GUI 實際用 `/character` 切換角色聊幾句確認體感。



## 2026-10-18：灰階分類器特徵層未從自己的資料學習

檢查發現 `image_classifier_bnn.py` 原本使用外部 ImageNet 預訓練 MobileNetV2，且預設凍結 features；單純加灰階前處理不能讓卷積特徵層學習。新訓練改用自建 FeatureCNN，全卷積層可訓練，config 記錄架構；舊 checkpoint 保留讀取分支但禁止下載權重。新增橫線／直線合成測試，驗證三階段卷積梯度非零、權重更新及 loss 下降；含既有分類流程共 7 項測試通過。尚未執行真實資料重訓，待使用者驗證實際效果，未登記為功能驗收完成。


## 2026-10-18：特徵輸出範例圖片路徑不存在

使用者直接執行 `--features "圖片路徑.jpg"`，因該文字是佔位範例而非實際檔案，Pillow 拋出 FileNotFoundError。文件改提供專案現有驗證圖片範例；export_features 先檢查圖片是否存在，再載入模型，CLI 將路徑與圖片格式錯誤顯示為參數提示，不再輸出整段 traceback。圖片路徑相對於執行時目錄，並非 checkpoint 目錄。保留模型及原圖。


## 2026-10-18：一般問答偏題、搜尋污染與前端狀態

使用者案例為「你懂得股票投資嗎」「什麼是交叉商損失」「名詞解釋什麼是RAG」。直接既有Transformer推論已重現偏成程式邏輯／英文文法（team-run/BASELINE.json）。一般分支未使用多輪歷史，且過寬路由讓故事進程式、能力問答進行情。加入保守雙語規則與有限輸出檢查，仍不代表模型語意能力提升。

獨立審查抓到「台股／天氣的意思是什麼」仍誤進即時工具，已改定義意圖優先並加反例；英文禮貌搜尋不再被能力gate略過。公開DDG回202驗證頁，Bing RSS能取得索引但RAG實際回政治人物內容，因此加入明顯詞面不符過濾。此次測試新增的錯誤候選（id 6ebce3ff）已移除，保留既有候選及pairs。RAG／交叉熵精確本機詞條附原始論文／官方文件，明示日期、非即時／非生成，不宣稱搜尋或泛化成功。

前端原本裸來源URL不可點、hidden指令選單被display:flex覆蓋而留下14px空白條，已修格式與CSS；新增IME、防重送及錯誤復原。第一次連結測試發現trim分號會破壞HTML entity，已保留分號。整合測試最初引用錯誤測試路徑而未跑，改正後執行；測試stub有未await coroutine警告，非瀏覽器實測失敗，另有既有套件deprecation警告。

重要未完成項：真實24筆離線驗收顯示自然中英文未見題仍不通順／偏題，記錄於team-run/chat_eval_offline.jsonl。未進行長時間訓練或替換權重，正常人類／母語品質不視為完成，見to_do_list #46。此處記錄問題與工程處置，尚待使用者實際驗收。

補充：既有HTTP測試曾寫入真實usage.json的testclient測試帳；已增加autouse暫存用量fixture並還原該測試帳原始紀錄，保留其他使用者用量。20項HTTP測試重驗通過。

## 2026-10-18：聊天版型重整的瀏覽器驗證問題

重整實際 admin PyScript 前端時，手機規則 `.btn-export-md span` 同時隱藏文字與包住 SVG 的 span，使匯出按鈕外觀變成空白。改以 `.export-label` 限定文字標籤，並補充按鈕 ARIA 名稱及最小點擊區，待使用者驗收整體介面。

瀏覽器驗證腳本首次等待「後端已連線」可見而逾時；該狀態已收在預設關閉的系統狀態 details 中，文字存在但不可見。檢查條件改等待節點存在。此為測試條件與新布局不符，非 API 連線失敗。瀏覽器測試使用實際 PyScript DOM 與模擬 API，未代表真實模型、相機或通知服務驗收。

## 2026-10-18：時區與 Unicode 練習的 Windows 測試編碼

CLI 子程序 smoke test 首次以 UTF-8 解碼系統預設編碼的輸出，發生 UnicodeDecodeError。測試呼叫改用 Python `-X utf8` 後，emoji、結合字及 200 碼位限制檢查通過。從專案根合跑 `web/backend/tests/test_frontend_chat.py` 與 `web/admin/frontend/src/components/test_render_markdown.py`，共 8 項通過；後者 mock 排程出現 4 個 coroutine 未 await 警告。單跑前者則是 4 項通過、無警告；兩者範圍不同，不代表使用者驗收完成。

## 2026-10-19：瀏覽器時區別名的測試斷言

四時區驗證時，Chromium 的 Intl API 將輸入 Asia/Kathmandu 回報為別名 Asia/Katmandu；原測試要求字串完全一致而失敗。測試改接受該別名，UTC+05:45 檢查保留，四時區重跑通過。產品維持顯示瀏覽器真實回傳值，未將別名當成位置證據。

## 2026-10-19：本機 IP 國別資料下載需要來源標頭

初次透過 urllib 下載 DB-IP 公開 Country Lite MMDB 壓縮包時 HTTP 403；供應商公開下載頁可正常讀取，確認相同官方連結後，為下載請求加入明示 AI-module User-Agent 與下載頁 Referer 即成功。已解壓並用 maxminddb 讀取資料庫，114.114.114.114→CN、1.9.1.1→MY、168.95.1.1→TW；來源與 SHA256 記於 team-run/region-signals/database-download.json。此為資料庫讀取 smoke，不代表已驗證真實使用者所在地或風控準確率。

補充（本輪開發過程）：初次套用內部評估 hook 的 patch 曾命中通知處理區段，已移除該誤置區塊並改置 /api/chat；目前搜尋 assessment 僅在聊天流程，50 項規則／HTTP／前端回歸通過。此記錄為開發問題與驗證，不代表使用者已驗收。
測試開發補充：初版測試曾有括號語法錯誤，另因 app.py 採裸 import region_signals，mock 若套用 package import 副本不會影響實際API；已修語法並改對 app 模組所持參照做 mock，最終50項通過。

## 2026-10-19：OpenCV 讀圖與 Request.client 的可空型別

`lib/img_convert_gray.py` 的 cv2.imread 可能回傳 None，直接傳進 cvtColor 造成型別警告及執行錯誤；讀圖後加入 None 檢查，失敗時顯示路徑／格式提示。保留原有註解與其他範例內容。

`web/backend/app.py` 的 _resolve_client_id 原先直接讀取 request.client.host，client=None 會 AttributeError。首次驗證仍重現該行，重新核對並套用後，統一轉呼叫既有 _client_ip，缺來源時回 unknown。新增缺來源／正常來源兩項回歸，後端25項通過；讀圖失敗防護與實際BGR轉RGB smoke通過，未開啟攝影機。本環境未安裝Pyright，未宣稱完成靜態檢查器重跑；尚待使用者IDE確認。保留兩項既有第三方deprecation警告。

## 2026-10-19：安裝檔超過 GitHub 單檔上限，導致 push 失敗

使用者回報 `app/install/install.msi`（161,636,352 bytes，約154.15 MiB）超過普通Git的100 MiB限制，分批push不能繞過單檔限制。將origin/main以外的6筆未推送提交轉為Git LFS，加入.gitattributes；本機原始歷史另保留於backup-before-lfs-20261019，不推送此備份分支，不強制覆寫遠端歷史。遷移後執行git lfs checkout還原本機實體安裝檔，SHA256與遷移前相同，並檢查待推送普通blob已無超限檔案。

處理時發現LFS遷移也更新了指向同一tip的本機備份ref，已將備份明確恢復至原提交1abc5f64842812ea0185fbcdf89a8899b7bde0aa。一次Git物件檢查遇到PowerShell環境CP950解碼錯誤，改用bytes擷取與UTF-8解碼後檢查成功。大檔先透過LFS上傳，再依可fast-forward的提交分批推送；遠端是否同步以推送後核對為準。


## 2026-10-19：MNIST 舊版匯入路徑與未完成語法

`lib/pytensorflow/main.py` 的 `from tensorflow.examples.tutorials.mnist` 缺少同一陳述式內的 `import ...`，下一行 `import input_data` 會被視為另一個頂層模組匯入；檔尾另有未完成的 `def de`。舊教學 MNIST input_data 不能直接套用現行 tf.keras 資料集介面，應改用 `tf.keras.datasets.mnist.load_data()`。實查專案 .venv 未安裝 tensorflow／keras；尚未安裝套件、下載 MNIST 或修改使用者未完成的範例程式，只記錄診斷。


## 2026-10-19：MNIST 函式參數作用域及新舊 TensorFlow 介面混用

`lib/pytensorflow/main.py` 的 conv2d() 只有空 return，後續 tf.layers.conv2d 未縮排而落在模組層，input_layer／filters 超出函式參數作用域；另殘留未匯入的 input_data、one_host 拼字及 pool_size=[2,25]。沿用原四個函式改為 tf.keras.layers，MNIST 僅透過 keras 載入一次，保留舊教學55,000訓練／5,000驗證、4,000測試及flatten／one-hot格式。Dropout需在訓練時傳training=True，CNN使用前需將flatten影像reshape為(N,28,28,1)。語法與return作用域檢查通過；.venv仍未安裝TensorFlow，未宣稱通過真實TensorFlow推論或資料下載。初次patch因檔案空行上下文不符而未套用，重新讀取後以較小範圍修正，未修改其他筆記。

## 2026-10-19：MNIST 輸入與展平變數名稱不一致

lib/pytensorflow/main.py 定義 x_input 卻使用 input_x，定義 flat 卻使用 flat_0，造成未定義名稱。統一為 x_input 與 flat_0，並以 tf.keras.Input、Reshape、Flatten 取代混入的 TF1 placeholder 與 reshape，沿用前處理的 0~1 資料，避免重複除以 255。Keras 標籤由後續訓練傳入，不建立 y_output placeholder。語法及名稱檢查通過；專案 .venv 未安裝 TensorFlow，未執行真實模型、資料下載或訓練。

## 2026-10-19：MNIST 損失函數使用未定義 y_output 與 TF1 介面

lib/pytensorflow/main.py 已改為 Keras Input，新增的 TF1 損失／優化器／指標仍引用已移除的 y_output，另有 softmax_cross_entopy、lavels 拼字錯誤。改用 Keras Model.compile、CategoricalCrossentropy(from_logits=True)、Adam(learning_rate=0.000095)、CategoricalAccuracy；真實 one-hot 標籤由後續 fit 的 y_train 傳入。輸出 logits 移除 ReLU；Dropout 改 training=None，讓 Keras 依訓練／推論階段控制。語法及設定靜態檢查通過，.venv 未安裝 TensorFlow，未執行訓練或宣稱實際準確率。


## 2026-10-20：照片方向與灰階修圖示範的能力邊界及執行紀錄

既有影像分類／CVAE 不代表已具備任意照片的方向推理或文字語意修改。本次新增獨立示範 `tranning/photo_edit.py`、`lib/photo_edit_demo.py`，有限精確指令可立即執行；方向 CNN 與灰階文字殘差 CNN 從零訓練。沒有方向權重時不自動旋轉，低信心時保持方向；灰階外另存原色度，不宣稱能由灰階恢復原始色彩。真實方向泛化、視角理解、任意文字物件修改仍未驗收，列入 to_do_list.md #47。

執行中發現／處理：
- 根 README 的首次 apply_patch 因上下文不吻合而未套用（沒有修改檔案），改用 UTF-8 追加獨立章節，保留既有內容。
- 檢查時發現手動指定角度仍先讀方向 checkpoint，會受無效權重路徑阻擋；改為手動角度優先分支。
- 純添加標記原先仍做 YCbCr 往返，可能改動未修改位置的 RGB；調整為沒有亮度操作時直接複製原圖。
- 工具擷取 Python 終端輸出時曾出現中文字碼顯示不符；UTF-8 原始檔與 JSON 正常，驗證程序設定 PYTHONIOENCODING=utf-8，未讀寫 .env。

整合驗證：`.venv/Scripts/python.exe -m pytest tranning/test_photo_edit.py -q --basetemp=team-run/photo-edit/integration-tmp`：4 passed。另有企鵝實拍逐步輸出與一次 epoch 合成 smoke；測試／合成權重僅證明管線可跑，不能作真實準確率或功能驗收完成的依據。獨立審查結果另見 `team-run/photo-edit/REVIEW.md`。


照片示範獨立審查補充：發現預設指令添加圓形固定於 (40,40)，使寬或高不超過 40 的合法照片失敗。核心與 CLI 改共用不含座標的亮度／銳化預設，保留顯式圓形操作；新增 1×1、12×30 的 CLI 回歸驗證與越界座標拒絕測試。最終整合測試 6 passed（3.95s）。建置補充文件時另有一次工具 JavaScript 字串包裝 SyntaxError，shell 未執行、檔案未改，重試完成。

另產出 `output/photo_rotation_example/` 實拍人工旋轉案例，輸入逆時針 90°，指定校正 270°；獨立逐像素比較確認校正圖等於原始照片。此為人工指定角度的流程示範，並非模型自動判斷成果。一次 epoch 合成方向 smoke 驗證準確率為 0.25，權重只用於管線測試，不能投入正式照片方向判斷。


## 2026-10-20：電路圖邊緣處理示範

使用者新增 `lib/img_edge.py` 練習檔以 `cv2.imread()` 讀 BGR，卻使用 COLOR_RGB2GRAY，且 Canny 迴圈未存圖；本次沿用其架構修正為 COLOR_BGR2GRAY、high 拼字與實際輸出，加入 photo／circuit CLI。核心新增共用 extract_edges：電路 Canny 使用3×3輕微去噪，另外對原灰階作 Otsu 反向二值化保留線寬，不用閉運算／膨脹以免隨意接線。電路預設不做亮度／銳化。既有 KiCad 範例渲染有近似符號與重疊標籤，不作清晰教學例，另外用 schemdraw 產生 RC 圖；未修改原 KiCad、SVG 或渲染器。

驗證 `.venv/Scripts/python.exe -m pytest tranning/test_photo_edit.py -q --basetemp=team-run/photo-edit/circuit-test-tmp`：8 passed。新增細線、單像素間隙、預設電路不改色、門檻檢查、練習 CLI 三圖輸出與拒絕覆寫。實際跑 RC 圖兩種 CLI 並檢視 preview。此為影像前處理，尚無元件或導線連接理解，黑底圖與強陰影掃描尚待前處理，不登記為完整功能驗收。首次檔案搜尋有 rg 無匹配回傳1，非 Python 或測試失敗。


## 2026-10-20：麵包板實拍不能沿用白底墨線假設

使用者要求支援杜邦線、電阻等麵包板實拍，既有 circuit Otsu 僅適用白底深線，不能當作實拍元件遮罩；灰階也無法保留線色及色環供後續辨識。新增 breadboard 模式保留彩圖，雙邊保邊去噪與 Canny，額外保存非語意 HSV 彩色區域及邊緣疊圖，不自動補線、不輸出元件／導通判定。尚待使用者確認後續層級與自有照片。

尋找官方實拍時 SparkFun 教學頁由 web 工具取得403；Adafruit教學頁的 urllib存取也回HTTP403，未持續繞過限制，改採搜尋結果所列 Adafruit公開CDN產品圖，成功保存為 output/breadboard_example/source.jpg 並記錄來源與SHA256。照片已目視確認為含麵包板、杜邦接頭線、電阻、LED及開發板的實拍，不是原理圖。此照片僅本機處理示範，未用於模型訓練。

驗證 `.venv/Scripts/python.exe -m pytest tranning/test_photo_edit.py -q --basetemp=team-run/photo-edit/breadboard-test-tmp`：10 passed。兩入口實拍執行完成；目視檢查 preview，原色保留、邊緣與彩色區域可見。新增斷言：預設原彩圖像素與來源相同、黑線未出現在飽和遮罩但保留於原圖、RGB色序正確、沒有誤產生原理圖墨線遮罩；報告明確註明元件／連接not_implemented。仍未驗證多種類／多角度真實電路辨識率。

麵包板共用前處理獨立審查通過（BREADBOARD_REVIEW.md）；再次獨立驗證十項測試、小尺寸、無效參數與不覆寫，實拍兩入口原色逐像素相同且來源SHA256不變。此審查不代表完整元件或接線能力通過驗收。


## 2026-10-20：地區封禁需求盤點

讀取前端註解所指 web/backend/auth.py 時確認該檔不存在；實際 app.py 以來源 IP 識別，不能當成穩定帳戶身分。另一靜態前端已有公開 Google Client ID，但實際後端提供 admin/frontend，未接帳戶驗證。region_signals.py 為 observe_only，尚無已定義文字封禁門檻或低誤判率資料。本次先記錄規格、隱私草案與模型差距時間表，待使用者確認身份來源、介面與文字門檻後才實作封禁；未觸碰 .env，未宣稱修復或上線完成。


## 2026-10-20：自有接線資料匯入與標註缺口

正確來源為Downloads/電路資料集，先前使用者誤傳的專題測試結果排除。新工具lib/breadboard_dataset.py／tranning/breadboard_dataset.py唯讀整理照片影片，實跑加--hash-videos產生15來源（8照片7影片）、29資產（8原照21抽幀）、errors0與全來源SHA256，原檔不搬移不覆寫。大影片僅有界抽樣，時間是index/FPS估計，不是PTS；尚無元件、腳序或接線真值。端點／連線／孔列模板的空白是未知，不能當斷路或負例。watch技能的預設setup會讀寫專案外設定及.env、可啟動外部模型，與使用者規則衝突，因此僅依本機抽幀方法以cv2/PIL處理，不執行設定與轉錄。

新增工具測試3 passed（合成MJPG實際寫入解碼，無skip），舊影像測試待整合複驗；真實3近拍已以原解析度處理。未發生新程式／解碼錯誤，沒有啟動正式訓練或聲稱接線辨識完成。使用者已一次收到預期電路與三腳元件資料補問，等待期間完成資料前置，不捏造標註。


資料整理獨立審查補充：原本來源stat/SHA256在單檔try外，模擬PermissionError會整批中止且無manifest；縮圖重讀來源失效亦可能丟失紀錄。已將stat/hash納入逐檔錯誤處理並繼續其他來源，manifest在縮圖前先落地，縮圖逐張失敗改佔位並記error。公開函式原本接受3.5／True作抽樣數，改為真正int且排除bool、範圍1..32，非法值不建輸出。加入來源拒讀／另一張成功、縮圖失效與型別回歸後，新增工具7項＋既有影像10項共17 passed（3.95s）。先前審查一度使用不存在的lib/test_img_analyize.py導致pytest無測試可跑，隨即改正測試路徑；屬操作錯誤，非程式失敗。既有真實15來源／29資產／0錯誤輸出與空模板未更改。


## 2026-10-24：MNIST 自訂測試圖片路徑

lib/img_nmist.py 的 test_img_dir 原為 Path(__file__)，指向程式本身，且下方單張預測另行寫死 Test_data/5.jpg，未使用該變數。已將預測路徑接至 test_img_dir，並依邊框底色將小畫家白底黑字反轉為 MNIST 黑底白字；模型內已有 Rescaling(1/255)，不再對輸入重複正規化。新增空白／極低對比圖片拒絕，輸出類別與 softmax 機率。未執行 30 epochs 正式訓練或評估使用者手寫圖片準確度。


## 2026-10-24：獨立 MNIST 數字輸出入口

依使用者澄清新增 tranning/img_mnist_predict.py，不再修改 lib/img_nmist.py（保留使用者後續更新的 mnist_test/p1.png 路徑）。新入口使用同一圖片路徑，無圖表、無機率陣列，只向 stdout 印一個數字；找不到快取模型時從本機 MNIST 訓練 5 輪並保存於 tranning/mnist_runs/digit.keras。已以合成資料跑過一輪訓練、模型保存／載入、黑白底前處理、空白拒絕與單數字輸出，並以 SHA256 確認原檔未變；未執行真實 60000 張完整訓練，未宣稱使用者圖片辨識準確。檢查時 Keras 提示 Dataset 自行洗牌，因此 fit 明確設 shuffle=False。TensorFlow 仍可能將底層環境訊息寫入 stderr，與數字 stdout 分開。


## 2026-10-24：小畫家細筆畫縮圖後誤判為 1

檢查真實 p1/p2/p3 圖片與現存 digit.keras：原前處理縮成 28x28 後，圖片最高亮度僅 51～61，筆畫近乎消失；模型抽查 MNIST 0/1/3/7 可辨識，三張使用者圖片卻皆誤判 1。此外 model_path 存在即載入，修改 epochs 不會重訓。僅修改獨立 tranning/img_mnist_predict.py：稀疏筆畫先依原尺寸加粗、補黑邊後縮圖，並新增 --retrain 明確重新訓練。保留使用者 p3.png 與 epochs=30 設定，未修改原課本檔、圖片或已訓練模型。三張真實圖片已實測 p1=7、p2=7、p3=2；main 標準輸出精確為 2 換行，模型 SHA256 不變。此結果不代表所有手寫字體準確度。

## 2026-10-25：物品標註工具測試清理與中文字型下載

新增標註工具首次測試出現 `_tkinter.TclError: can't invoke "winfo" command: application has been destroyed`：測試在 `app.close()` 銷毀 Tk 後又查詢視窗。已將測試清理改為安全處理重複 destroy；屬測試清理錯誤，未刪除或修改使用者影像。

檢查已安裝 Ultralytics 8.4.90 原始碼發現 `check_det_dataset()` 即使 `plots=False`，仍因中文類別呼叫中文字型下載檢查。新物品微調入口只在 `model.train()` 範圍暫停該字型檢查、保留資料驗證，結束或例外均還原；畫面中文由 Tk 顯示。未修改套件檔，升級套件後需重新確認相容性。驗證與限制見 [建置紀錄](team-run/object-labeling/BUILD_LOG.md)；尚未正式訓練或驗證實體攝影機，不作使用者驗收紀錄。

獨立審查首次整組測試為 25 passed／1 failed，第三個 Tk 建構瞬時找不到 `ttk/notebook.tcl`，發生在 `tk.Tk()`；單項重跑通過，再完整重跑為 26 passed（2.61s）。未修改專案外 Python 安裝；保留此環境現象供重現追查。審查判定與獨立多類座標／負例檢查見 [審查紀錄](team-run/object-labeling/REVIEW.md)。

## 2026-10-25：YOLO 即時畫面唯讀導致 FPS 繪字失敗

使用者載入自訂 best.pt 後，`lib/yolo/Instant Image Reconginizion.py` 在 `cv2.putText()` 出現 `img marked as output argument, but provided NumPy array marked as readonly`。直接原因為 `results[0].plot()` 回傳唯讀影像，OpenCV 5.0.0 拒絕原地寫入；不是權重路徑錯誤。改為 `plot().copy()` 取得可寫副本，並將 FPS 繪製移至 imshow 之前，保留使用者 best.pt 路徑與原有註解。

以真實 cv2.putText 重現唯讀陣列錯誤，再用假 YOLO／攝影機執行整支腳本，確認複製後可繪字、顯示前已有 FPS、來源影像未修改、按 q 後釋放鏡頭。未占用實體攝影機或驗證辨識精度；待使用者實機確認，不寫入已驗收修正日誌。

## 2026-10-25：自訂物品權重沒有偵測框與繁體中文繪製

檢查 ff12324270144ba8833cc34af3a25f3f/best.pt，模型類別確有橡皮擦等13個繁體中文名稱。其訓練快照只有11張訓練圖，每個已出現類別各1個框；類別1與11沒有訓練框。驗證只有1張圖、2個框（直尺與耳機）。以真實權重在GPU抽查2張訓練圖與1張驗證圖，conf=0.001下最高分別約0.001226、0.004405、0.001295，全部低於即時程式0.35門檻；這解釋抽查時沒有框，不能以降低門檻或畫人工真值假裝辨識正確。

新增 lib/yolo/detection_overlay.py，使用本機Windows微軟正黑體以Pillow繪製模型預測框與繁體中文名稱；即時程式改呼叫此函式，沒有預測框時明確顯示中文提示。合成預測驗證中文繪製、框線、唯讀來源不變及可寫輸出，輸出示意在 output/object-detection-diagnosis/chinese-label-check.png；不是模型真實辨識成果。未重訓或操作實體鏡頭。下一步需要補各類多樣照片及獨立驗證資料，既有模型品質尚未通過驗收。

## 2026-10-25：新增標註與重訓後攝影機仍載入舊模型

使用者已提供30張工作區影像，29張已儲存：train 27張／57框，val 2張／4框，另1張未確認；新模型 f68b9a8872ae4be897db2c5fc417cf4c 使用這份快照、batch4、epochs50。但即時腳本仍指向舊的 ff12324270144ba8833cc34af3a25f3f（11張train），已僅更新權重路徑為新模型。新權重GPU抽查2張train、2張val，最高分別0.2109、0.0636、0.0233、0.1645，均未達0.35；不能宣稱換路徑就能準確辨識。未改門檻、未重訓或操作實體鏡頭；先前只依舊資料提出增加照片的建議不完整，應先核對實際模型與資料快照。

## 2026-10-25：物品標註工作區刪除功能

依使用者要求移除1張尚未確認、沒有框且非背景負例的照片（e6a144232ad8f861e8e768fabcaafdb0561130d0e9e2c3cf31978c104aa5beca）；工作區30→29張，原圖副本及原annotations.json保留在data/object_detection/trash內，已確認備份存在。新增「刪除未標註照片」「刪除類別」「更名類別」，類別刪除同步調整ID並讓受影響照片待重新確認，更名保留框；既有匯出與模型不變。30項相關測試通過，未操作實體鏡頭或重訓。操作文件首次套用patch因預期文字不是完整行而失敗，無修改發生，改以標題定位後成功。詳見team-run/object-labeling/DELETE_CHANGES.md；未宣告使用者驗收完成。

## 2026-10-25：小資料訓練更新不足與50張加強比較

舊模型即使conf反覆降低仍誤判／漏判。確認27train每epoch7批，batch4與預設nbs64配合會約16批累積更新、warmup至少100步；先前50epochs有效更新少，少樣本多類與強增強也是因素，不能只歸因單一參數。使用者期間擴充為50張且全部儲存，另建48train102框／2val4框快照；舊模型在此快照conf.25 IoU.5僅TP1 FP1 FN101。

完成有界YOLO26更新設定比較及最後本地YOLO11凍結特徵150epoch實驗；最終best在同快照train TP101 FP21 FN1、val TP4 FP1 FN0。訓練圖指標不等於泛化精度，驗證只有4框且無橡皮擦。使用者截圖回放best能找橡皮擦82.01%／直尺42.12%，單顆橡皮擦70.76%，仍漏指甲剪。選expanded_50_transfer11/weights/best.pt，保留舊模型，GUI/CLI同步較佳配方、加入缺類警告；即時conf改為評估用.25並印實際模型路徑。詳見team-run/object-labeling/TRAINING_COMPARISON.md及output/object-detection-diagnosis原始報告，尚未做實體鏡頭驗收，不記為完整物品辨識已修好。

測試中有瞬時Tk缺listbox.tcl／notebook.tcl，單項及完整33項重跑通過，不修改專案外安裝。根代理真權重GPU搭配假鏡頭執行整支即時腳本，中文繪製、可寫陣列與q釋放通過。臨時接觸表腳本首次因PIL.ImageOps未匯入失敗，改為按圖片數預先配置畫布後成功；完成程序後一次輪詢回報Unknown process id，已由結果檔確認正常結束。更新攝影機patch因使用者同期將conf從.15改.05而比對失敗，重讀後僅更新模型與驗證門檻，其餘修改保留。

## 2026-10-24：GitHub 專案快取清理

使用者明確授權清理 C:\Users\roy\Documents\GitHub 內所有專案。盤點排除 Git、虛擬環境、依賴、建置輸出、模型、資料集與 .env，僅處理 __pycache__、.pytest_cache、.mypy_cache、.ruff_cache 與個別 pyc/pyo/系統縮圖快取；每個目標確認位於授權目錄內、無路徑連結、未被 Git 追蹤。永久刪除命令遭自動安全審核以 blocked by policy 拒絕，未執行；改採可復原的 Windows 資源回收筒。

共 11 個專案、70 個快取項目、553 個檔案、7459395 bytes（7.11 MiB）已移至資源回收筒，0 失敗，逐項確認原位置不再存在。詳細盤點、驗證名單與結果在 output/cleanup-audit/。沒有清空資源回收筒，因此不宣稱已釋放磁碟空間；既有模型與成果檔保留。
# 2026-10-26 字詞語意：預訓練資源下載受限

- 獨立審查找到詞 span 將字面 `[MASK]` 等控制 token 當一般詞的問題（M1）；已同步在保留與完整 token offsets 排除控制 special IDs，保留一般未知字 UNK，並新增純控制／混合範圍測試。詳見 `team-run/word-sense/REVIEW.md`，本輪未因此修改模型權重。
- 回歸測試使用專案內已建立的父目錄後完成：原 Transformer／embedding 20 passed；第一次指定的 basetemp 父路徑未存在曾引發 WinError3，已建立父目錄解決。

- 測試環境另遇預設 `AppData/Local/Temp/pytest-of-roy` 與舊 `.pytest_cache` 的 `WinError 5` 權限問題，15 項既有回歸測試在 fixture 建立時受阻，非模型斷言失敗。改用專案內專用 `--basetemp output/word-sense-tests/...` 並 `-p no:cacheprovider`，不修改專案外權限或檔案；新測試也採此方式。

- 嘗試以專案 `.venv` 的 `huggingface_hub.snapshot_download` 將 `BAAI/bge-small-zh-v1.5` 存入專案 `models/`，HF_HOME 亦限本專案。
- 連線在 repo_info 階段遭執行環境拒絕：`httpx.ConnectError: [WinError 10013]`，後續為 `LocalEntryNotFoundError`，未完成權重下載。
- 保留離線載入入口與可由使用者執行的明確下載指令；不繞過網路限制，不將隨機測試模型宣稱為預訓練模型，也不宣稱真實消歧品質已驗證。


## 2026-10-26：字詞語意資料建置工具問題
資料Builder首次用PowerShell管線傳送含中文Python程式，系統編碼將文字轉成問號；已改為UTF-8原始檔build_fixtures.py重建六個word_sense JSON，新增span、無問號與SFT對齊測試。首次rg對tranning/gpt*路徑在Windows回報os error123，改明確檔名。三個新測試通過；pytest cache因WinError183無法建立，僅快取警告，不更改專案外環境。未執行模型訓練。

## 2026-11-27：物件特徵分類器將資料夾誤當單張影像

使用者將 `images/train` 資料夾傳給只支援單張圖片的 `--predict`，Pillow `Image.open()` 因收到資料夾而回報 `FileNotFoundError`。已調整為辨識 YOLO `images/train`／`images/val` 資料夾，讀取同一匯出快照的 `labels/<split>`，按標註框裁切後逐物件分類、輸出灰階與梯度熱力圖並計算物件分類準確率；同時檢查資料集類別名稱順序需與模型一致。單張圖片仍可用 `--box x1,y1,x2,y2`，座標必須是實際整數，不可照抄佔位字。語法檢查通過，未執行新訓練或資料夾推論。使用者原訓練輸出為驗證集 4 個物件、50%，樣本很少；其後指定 `images/train` 是訓練資料，不可當獨立驗證結果，應改用 `images/val`。

同日依使用者指定仿照 `MNIST_5Fold.py` 格式重整：使用五個 seed、每個 seed 五折，按圖片分組防止同一圖片的多個框跨折；輸出 fold_history.csv、summary.txt、report.html，並以全 train 資料另訓最終模型、保留原 YOLO val 作獨立評估。決策樹沒有 epoch/loss 曲線，因此報告採每折 accuracy、macro precision/recall/F1。只做語法檢查，未啟動 25 次交叉驗證；val 目前僅 2 張影像，4 框結果須謹慎解讀。

同日型別檢查器指出 `cv2.normalize(..., None, ...)` 的 dst 參數不接受 None。已改成先以 `np.empty_like(heatmap)` 建立輸出陣列，再傳入 normalize；未改熱力圖演算法，未執行完整影像推論。

## 2026-12-01：人物熱力圖無法讀取含中文路徑的圖片

使用者以 `people_heatmap.py` 載入含繁體中文檔名的 PNG 時，OpenCV `cv2.imread()` 將路徑字元轉碼錯誤，回報無法讀取圖片。改用 `Path.read_bytes()` 搭配 `np.frombuffer()`／`cv2.imdecode()` 載入；輸出改由Matplotlib儲存，避免中文路徑經OpenCV檔案API。另依既有型別修正慣例，為 `cv2.normalize()` 預先建立輸出矩陣。尚未執行程式或影像推論，需由使用者重跑確認。

## 2026-12-05：繁中語音辨識 pilot 評估

使用者授權以專案 Common Voice 繁中資料做一輪隔離式本機訓練。資料盤點為 train 6,654 筆、val 740 筆，音檔全數存在。沿用 `speech_ctc_pilot.py` 修正 CTC 長度／補零對齊的獨立訓練入口，抽取 2,048 筆訓練、完整 740 筆驗證，限制 1,500 updates／600 秒，GPU CUDA 執行；實際 1,500 updates、約 195 秒、峰值顯存 679 MB。新權重只寫到 `tranning/speech_pilot_runs/cv_2048_v2/`，正式 `speech_runs/` 三個基底檔 SHA256 前後相同。

以完整 740 筆驗證集重算原始 greedy CER：基底 checkpoint 0.9599，pilot 0.9374；CTC val loss 6.8261 降至 6.0719，但仍有 64 種驗證字不在字表，不能視為可用語音輸入或接入 GUI。此 val 集每輪都用來觀察訓練，且資料沒有 speaker_id／未見說話者切分，所以不是獨立 test；沒有宣稱泛化能力通過。訓練指令的程序回報 exit code 1，但同時輸出 `ok:true`、status=`completed`，紀錄檔無 traceback，基底權重雜湊也一致；原因尚未釐清，需視為程序退出碼異常，不影響已保存 pilot 的狀態與評估結果。

資料檢查時另有一次 PowerShell CP950 輸出編碼錯誤（`UnicodeEncodeError`，嘗試列印完整 Unicode 字元表）；只讀命令在輸出階段停止，沒有改動資料或權重，後續評估改只輸出數字與 ASCII JSON。

## 2026-12-09：VS Code 無法解析 `tensorflow.keras.utils`

專案 `.venv`（TensorFlow 2.22.0-rc0）與 Anaconda（2.21.0）皆實測可匯入 `to_categorical` 並得到 `(2, 2)`。`.vscode/settings.json` 指定的 `yolo_track` 預設直譯器路徑已不存在，應在 VS Code 確認目前選用的直譯器。另在 `lib/MNIST/mnist_learning.py` 發現未寫完的 `tf.get_logging().`，會造成語法錯誤。此次只記錄診斷。

同日使用者指定 `lib/MNIST/mnist_learning.py` 後，改從 `keras.utils` 直接匯入，並將已補齊但 API 名稱錯誤的 `tf.get_logging()` 修正為 `tf.get_logger()`。以專案 `.venv` 執行檔案並呼叫 `to_categorical([0, 1])` 成功。VS Code 目前選取的直譯器仍需在編輯器確認。

## 2026-12-13 灰階顯示
lib/Image/img_convert_gray.py 原本只做 BGR 轉 RGB，且根目錄缺少 example.png。改用專案企鵝照片或 --input，直接轉灰階。已測試灰階值點選、像素總數及純黑圖無角點情況，未驗證物件分類。

## 2026-12-16 EMNIST ByClass 下載遭拒
`examples/vision/CNN-MNIST_Classification.py` 在 yolo-env 以 keras.utils.get_file 下載 NIST gzip.zip 時收到 HTTP 403，尚未開始訓練。相同網址加上 User-Agent 後回傳 HTTP 200。oneDNN 訊息與這次下載失敗無關。

- 2026-12-18 股票資料讀取：.venv 缺 openpyxl，改用 zipfile 與 ElementTree 讀取兩份既有 XLSX。終端 CP950 無法顯示 XML 的 BOM，檢查時使用 Python -X utf8。

## 2026-10-25：`lib/yolo/Instant Image Reconginizion.py` 顯示的標籤不是自己訓練的類別

**現象**：即時辨識畫面出現的是 person/car 等 COCO 標籤，不是 `tranning/yolo_data/data.yaml` 的 circle／square／triangle。

**原因**：
1. 程式寫死載入 `yolo26n.pt`（COCO 80 類預訓練權重），而不是訓練好的 `tranning/yolo_runs/custom/weights/best.pt`，所以標籤永遠是 COCO 的。
2. 權重路徑是相對路徑，從 `lib/yolo/` 執行時找不到根目錄的檔案。
3. `conf=0.15` 門檻太低，容易出現錯誤標籤；FPS 文字在 `imshow` 之後才畫，畫面看不到。
4. 另外發現 `runs/detect/train/weights/best.pt` 是拿 custom 權重再用 `coco8.yaml` 訓練 100 epochs，類別被改回 COCO 80 類，三種形狀的標籤已經不在裡面，不能拿來當形狀辨識用。

**修正**：預設改用 custom `best.pt`，路徑以專案根目錄解析；從 `data.yaml` 讀標籤並與模型內建標籤比對（類別數不同會警告）；`conf` 預設 0.5，可用 `--weights`／`--data`／`--source`／`--conf` 調整；終端機同步印出偵測到的標籤。找不到 custom 權重時退回 `yolo26n.pt` 並提示。

**驗證**：雲端環境沒有攝影機，以 `--source tranning/yolo_data/images/val/0.jpg` 測試，偵測結果為 4 個 triangle（信心 0.93～1.00），與標註檔 `labels/val/0.txt`（4 個 class 2）一致。實體攝影機尚待使用者在本機確認。

## 2026-10-27：`lib/img_convert_gray.py` 灰階→特徵→上色，初版切區域方法失敗

**需求**：圖片轉灰階 → 找特徵 → 依特徵區域上色，並輸出文字分析報告（使用者選「依特徵區域上色」＋「文字分析報告」）。原檔只寫到一半，且開頭多餘地開了攝影機、import fastapi。

**初版錯誤**：用固定門檻 Canny(50,150) 邊緣 + 外輪廓切區域。
1. 合成圖（紅圓/綠方/藍三角，深灰背景）轉灰階後，紅=69、藍=26 跟背景 40 太接近，邊緣抓不到，只找到綠方塊，測試失敗。
2. 真實照片（koala.jpg）邊緣太多，膨脹後全部連成一個佔 90% 的大區域，報告沒有意義。
3. 照片裡凹凸不平的色塊被 `approxPolyDP` 硬套成三角形/5 邊形。

**修正**：區域改用「k-means 灰階分層（4 層）＋ 每層連通區域」切出；Canny 改依亮度中位數自動門檻，只用來算紋理；碰到 3 個以上邊界的大區域標為「背景」；形狀判斷前先檢查實心度（面積/凸包 ≥ 0.9），不夠實心判為「不規則」。

**驗證**：`pytest lib/test_img_convert_gray.py` 2 項通過（合成圖三種形狀與顏色都正確辨識，original 模式能把灰階還原成對的顏色）；`koala.jpg`、`penguins.jpg` 實際跑過，企鵝的白肚、黑翅膀、藍色海面能分開並還原大致顏色。限制：灰階亮度相同但顏色不同的區域會被分在同一層（灰階本身就失去顏色資訊）。

## 2026-10-27：電路原理圖零件重疊，且在 KiCad 中接到錯的腳位

**回報**：設計 ESP32、Arduino Mega 2560、Pi 5 這類較複雜電路時，原理圖（.kicad_sch）出現零件重疊。

**原因（三個）**：
1. `tranning/circuit_ic_generator.py` 把去耦電容、電源符號、上拉電阻直接貼在 IC 腳尖。腳距只有 2.54mm，零件和文字都比這大，腳越多疊越嚴重；而且只支援 ATmega328P。
2. `circuit_rule_check.transform_point()` 少了 y 軸翻轉：KiCad 零件庫座標 y 向上、原理圖 y 向下。專案的產生器與檢查器彼此一致所以測試都過，但用真實 KiCad（7.0.11 kicad-cli）匯出網路表：328P 的 VCC 接到 GND 網路（短路）、+5V 接到第 8 腳 GND、重置上拉接到 PB0、晶振接到 PD3。整張圖還放在座標 (0,0)，大部分在圖框外；零件庫沒有圖形，KiCad 只看得到文字。原本「對照真實檔案」的測試剛好用上下對稱的電阻，看不出錯誤。
3. 檢查器只做電氣規則，不檢查重疊，重疊的圖也顯示 no ERC findings。

**修正**：
- `transform_point` 改為 sheet = inst + (x cos a − y sin a, −(x sin a + y cos a))。用 KiCad 官方範例 ecc83-pp（42/42）與 pic_programmer（182/182，含 90/180/270 度與鏡像）驗證每支腳都落在導線、接點或標籤上；舊公式有 16/182 對不上。新增回歸測試（pic_programmer 的 RV1 可變電阻，中間腳不對稱）。
- 產生器重寫：IC 腳位只拉短線接電源符號（朝外旋轉）或網路標籤；去耦電容、重置、晶振改成獨立區塊，先量好每個區塊（零件＋文字）的範圍再分欄排列，產生前自我檢查重疊；圖移到紙內並自動選 A4/A3/A2；零件庫補圖形、腳位方向；KiCad 會把零件旋轉角度加到文字角度上（以 kicad-cli SVG 實驗確認），所以電阻電容改成直立定義不旋轉，旋轉的電源符號文字角度設 90；相鄰腳位若是電源符號，標籤引線自動拉長避開。
- 新增腳位資料：ESP32-WROOM-32（38 腳，SD0–SD3/CMD/CLK 標為 NC）、ATmega2560 TQFP-100、Raspberry Pi 5 40-pin 排針（5V/3V3 為供電輸出）。IC 方框依腳位名稱長度加寬。
- 檢查器：同名電源符號／標籤視為同一網路（KiCad 行為）；新增 `overlapping_symbols`；POWER/RESET 腳名規則補上 3V3、EN。渲染器：畫出標籤、電源符號方向與網名、IC 腳位名稱，側邊判斷改用 KiCad 記錄的腳位方向（原本把 ATmega2560 上下段的腳誤判成頂邊/底邊）。
- 產生器自我檢查曾抓到晶振「16MHz」與負載電容「22pF」文字重疊 0.8mm，已將晶振文字移到上方；各區塊共用 #PWR 編號計數器，修正重複編號。

**施密特觸發器（同一個 y 軸錯誤）**：`tranning/data/schmitt_trigger_gen.py` 的模板在 KiCad 中運放 IN+/IN−、V+/V− 對調（電源反接），且電源符號腳位沒有名稱，KiCad 不認得 GND/VCC。只修改附加的零件庫（腳位 y 翻轉、電阻兩腳對調、補電源腳名），模型輸出的電路主體與 `schmitt_trigger_pairs.json` 不變，以 KiCad 網路表確認 6 種拓樸接線正確。模板本身的重疊（運放本體為 0 大小）需要重新設計並重訓模型，尚未處理。

**驗證**：tranning/ 相關測試 65 項通過（含 kicad-cli 真實網路表測試）；四種電路 ERC 0 件，KiCad 網路表逐腳核對正確；圖檔與 .kicad_sch 在 output/circuit_minimal_systems/。使用者回報的 output/circuit_edges_source.png 不在 repo 中，由哪支程式產生尚未確認。

## 2026-10-27～28：施密特觸發器模板重設計與重訓，發現中文提示全部變成 `<unk>`

**模板重設計**：舊模板的運算放大器本體大小為 0（五支 2.54mm 的腳全部交會在中心），所以電源符號、電阻都疊在它身上，走線斜穿過它；而且 KiCad 會把 IN+/IN−、V+/V− 對調。新模板改用接近 KiCad LM358 尺寸的符號並補上圖形，所有腳位座標都由 `transform_point` 計算，走線只用水平和垂直，回授電阻繞到放大器上方或下方，電源符號的編號隱藏、網路名稱顯示在外側。uuid 改由 `wrap_kicad()` 補上，不再由模型產生（每個電路少約 90 tokens，最長的範例從 1039 降到 973，符合 1024 的上限）。`validate_pairs()` 現在連重疊警告也會擋下。檢查器的 IC 本體範圍改用「腳尖往內推一個腳長」來計算，接在 V+/V− 上的電源符號才不會被誤判成重疊。

**第 1 次重訓失敗，原因有三**：
1. **中文提示全部變成 `<unk>`（原本就存在的錯誤）**：分詞器只用預訓練語料建立，而語料裡只有電路檔，沒有提示文字。結果「反相放大器／同相放大器／史密特觸發」加上相同的 R1/R2，編碼出來完全一樣，模型不可能分得出這三種電路。逐字檢查的結果是 36/54，失敗的全部是電路種類搞混。舊模型的分詞器也有同樣問題，所以舊紀錄的「54/54」應該不正確。修正方式：把提示文字放進預訓練語料，並新增測試確認沒有任何提示被編成 `<unk>`。
2. **驗證資料只剩中文**：第一次修正時，提示被接在語料最後面；但預訓練是拿語料尾端當驗證資料，於是驗證資料全是沒看過的中文，val_loss 約 5，提前停止會挑到還沒訓練好的那一輪。修正方式：改成把提示放在語料最前面。
3. **學習率降到接近 0**：ReduceLROnPlateau 把學習率一路往下調，第 230 輪和第 250 輪存下的模型 md5 完全相同，也就是訓練實際上已經停住。

**其他**：`design()` 原本最多只產生 900 tokens，比最長的模板（947 tokens）還短，會被截斷；已改成可用完整的上下文長度。用 `pkill -f` 停止訓練時，比對字串同時命中了執行指令的 shell 自己，導致 shell 也被殺掉（exit 144）；之後改用 `ps` 找出 Python 的 pid 再 kill。訓練到第 145 輪時遇到環境重啟，從第 140 輪的 checkpoint 接續訓練。

**結果**：第 3 次訓練（預訓練最佳在第 30 輪，val 1.81；微調先跑 140 輪，再從 checkpoint 接續 40 輪，val_loss 0.00087）。在 `design()` 的實際取樣設定下（重複懲罰 1.3、溫度 0.2、top-k 5、top-p 0.9）做逐字檢查：**54/54 每一步都會選中模板上的正確 token，重現機率 1.0**。模型目前已達到目標，所以提前停止訓練，採用這個 checkpoint。逐字檢查的速度約每個提示 1 秒；在 CPU 上逐字實際產生一個電路，要好幾分鐘到 30 分鐘。

## 2026-10-29：語音辨識只會輸出「路」——每段音訊只用了前 1.6 秒

**現象**：用 Common Voice 訓練的舊版 `speech_to_text.py`（字元級 CRNN+CTC），不管輸入什麼都輸出同一個字「路」（`diagnose_stt.py` 可重現）。

**原因（四個）**：
1. `max_frames=200`、hop 128 樣本＝每幀 8ms，**每段音訊只保留前 1.6 秒**；Common Voice 一句約 4～5 秒，模型要從句子開頭 1.6 秒輸出整句文字，聲音和文字根本對不起來，CTC 只好學「永遠輸出最常見的字」。
2. 輸出類別是 3000+ 個漢字，很多字同音，從聲音分辨不出來，需要的錄音量遠超過手上的資料。
3. 線性頻譜沒有正規化，麥克風、音量不同就像不同的聲音。
4. 短句補零的部分也算進 CTC 的輸入長度，模型被要求把靜音也當成語音。

**修正**：改成 80 維 log-mel＋每段正規化；整段音訊不裁切（太長的整段跳過），依長度分批，CTC 用真實長度；輸出改成約 400 個無聲調拼音音節，再由 `syllable_lm.py`（從專案語料數出來的音節→漢字統計模型）選字。舊的 `charset.json` 檢查點已不相容，載入時會提示要重訓。

**建語言模型時另外遇到的問題**：
- pypinyin 的詞組表是簡體，「銀行」的繁體寫法查不到詞組，「行」被唸成 xing → 先用 OpenCC 繁轉簡（只在字數不變時採用）再查讀音，銀行→hang、行走→xing 都正確。
- 每個音節只考慮前 12 個候選字時，「zhi」的候選裡沒有「智」→ 候選數改成 40。
- 小語料測試時 bigram 被「出現少於 2 次就刪掉」的規則刪光 → `train()` 加上 `min_bigram` 參數，測試用 1。

**驗證**：測試流程通過（合成音調資料，只代表訓練流程能跑完，不代表辨識準確度）；語言模型在 200 句聊天提問上，給正確音節時 171/200 整句正確、字錯誤率 2%。真實辨識準確度要等使用者在自己電腦上用語音資料訓練後才知道。



## 2026-11-11：leakage_check／k-fold 指令在 PowerShell 報「'<' 運算子保留供未來使用」
- 現象：照回覆／CLAUDE.md 範例執行 `python tranning/leakage_check.py --data-dir <data_split.py 輸出>` 與 `image_classifier_bnn.py --data-dir <data_unsplit> --kfold 5`，PowerShell 在解析階段就報 `RedirectionNotSupported`，Python 沒有被執行。
- 原因：範例裡的 `<...>` 是「請換成實際路徑」的佔位符，PowerShell 會把 `<` 當成重新導向運算子。另外文件沒說清楚兩個指令要的資料夾結構不同。
- 修正：CLAUDE.md 範例改成專案內真實存在的路徑（`data/dataset`、`data/dataset/train`）並註明資料夾結構：leakage_check 吃已分割（train/val/test → 類別），k-fold 吃未分割（直接是類別資料夾）。


## 2026-11-17：資料拆分功能開發中發現的問題（都已修正）
- 拆分 `data/mental.csv` 時出現 23 處跨 split 洩漏。原因是檔案有 45 列完全重複，第一版拆分以「單列」為單位。修正：沒給 `--group` 時，特徵相同的列自動視為同組；k-fold 也一樣。修正後洩漏 0 處。
- 報告檔名只用檔名主幹，`context_dialogues_v2/train.json` 會存成籠統的 `train_analyze_report.md`，不同資料夾的同名檔會互相覆蓋。修正：檔名加上上層資料夾名。
- 第一版測試把報告寫進真正的 `output/` 資料夾。修正：測試改寫到暫存資料夾。
- 雲端環境的 Python 沒有 tkinter，`lib/components/test_command.py` 在收集階段就失敗（不是這次改壞的）；GUI 接線改用讀原始碼的測試確認，仍需要在本機實際開 GUI 驗證。


## 2026-12-25：Swin 偵測與手寫辨識的三步驗證（to-do #55）

**01 跑起來**（雲端 4 核 CPU，都是小資料，不代表真實準確度）
- 偵測：`tranning/yolo_data` 合成形狀 200 張、13 輪，val mAP50 = 0.988。修正極小物件後重訓 13 輪為 0.965（單次結果，學習率排程不同，不能直接比較）。
- 手寫：40 個字的印刷字型練習資料（繁中＋英文）。第 1 次因 CPU 太慢，1 輪後停掉（CER 0.962）；第 2 次改短句，9 輪到 0.099；第 3 次用修正後的程式與新裁切方式重做資料，12 輪到 0.133，整頁測試 CER 0.10。三次用完，依規則停止。
- 真實資料：IAM＋CASIA 各 40 行跑完「下載→訓練→評估」1 輪，只確認流程，CER 1.0（完全還沒學會）。

**02 破壞、看到的錯誤、03 怎麼修**

| 怎麼破壞 | 看到什麼 | 原因與修正 |
|---|---|---|
| 同一張圖換一批補白寬度 | 輸出不同（最大差 1.96，部分是當時測試圖的補白區有雜訊） | 視窗要不要平移取決於補白後的寬度；改成寬度一律平移，差異降到 1e-6 |
| 只有「一」的一行 | 整行消失 | 太矮被當碎片丟掉；夠寬的橫筆自成一行 |
| 方格紙 | 多出假的行 | 先擦橫線會把直線切短而認不出；改成一起找出來再擦 |
| 橫線穿過字 | 一行變兩行，CER 1.27 | 擦線時切斷筆畫；比格線深的像素保留，重測 0.12 |
| 淡鉛筆字 | 被當成白紙 | 固定門檻改成跟紙張雜訊比較 |
| 行距很小、筆畫相連 | 全部黏成一行 | 行高改用筆畫連通塊高度估計 |
| 整頁讀取 | CER 0.38，比單行驗證的 0.225 差 | 訓練圖上下留白比切行結果多；合成行改成貼邊裁切，重訓後 0.10（訓練輪數也較多） |
| 48 字的長行 | 被水平壓扁而認錯 | 推論寬度上限由 1600 放寬到 8000 |
| 真實英文手寫 | g、y 的尾巴變成獨立一行 | 要有夠寬的連續橫筆才能自成一行。真實手寫拼成的 60 頁由 54 頁正確變 56 頁，剩下的多半是 CASIA 行圖夾帶鄰行殘筆 |
| 同一物件 | 同時標成 circle 和 triangle | 幾乎完全重疊的框只留信心最高的 |
| 比一格（8 像素）還小的物件（PR 審查指出） | 3 像素的物件怎麼訓練都框不到 | 框只能包住格點，格點落在物件外就表示不出來；改成預測中心偏移＋寬高。只改這樣仍會發散（GIoU 在框過大時沒有梯度），再加上相對大小的誤差，IoU 由接近 0 變 0.89 |
| 匯入 IAM | 1 萬行佔 1.2GB，`--limit` 仍下載全部檔案 | 縮到高 96 再存；夠了就不再下載 |
| 訓練中 `kill -9` | 無錯誤 | `--resume` 從下一輪接續，CER 0.225 → 0.122 |
| 空白頁、全黑、貓照片 | 無錯誤，回傳空文字，沒有亂編 | 不需修 |
| 壞檔、不存在、太小的圖、標註錯誤 | 明確的錯誤訊息 | 不需修 |

**還沒修好**：上下顛倒的照片（CER 0.81）、行與行真的重疊、偵測在全白圖上的低信心誤報（0.40；重訓後的模型沒再出現，但沒有針對它做修正）。


## 2026-12-26：手寫資料的文字洩漏（to-do #55）
- **看到什麼**：CASIA 驗證／測試集約 34% 的行，文字與訓練集某一行完全相同（圖片不同）。IAM 只有 0／3 行。先前 40 字練習資料的驗證集 240 行也有 123 行重複：看過的 CER 0.102、沒看過的 0.156，所以前面記的 0.133 偏樂觀。
- **怎麼修**：`train()` 自動移除整行相同的訓練資料（CASIA 33,401 → 24,500 行，IAM 6,482 → 6,475 行），並分開回報看過／沒看過的錯誤率。
- **還剩什麼**：CASIA 移除後仍有 94% 的行跟訓練集共用連續 10 字（同一篇文章、換行不同），這是資料集本身的性質，只能靠「沒看過」那一欄判斷。
- **過程中的錯誤**：新變數 `seen` 被訓練迴圈裡同名的計數器覆蓋，評估時 TypeError；計數器改名為 `count`。

## 2026-12-26：Swin 手寫辨識與偵測的使用者角度檢查（to-do #55）
- 由另一個模型測試 5 輪、修正 5 次（已達上限）。錯誤、修正、未解決項目與建議：[完整報告](<Agent/ErrorLog/2026-12-26-Swin手寫辨識與影像偵測.md>)

## 2026-12-26：`--gpu-memory` 在顯示卡上一啟動就報錯（to-do #55）
- **看到什麼**：RTX 4060 上加 `--gpu-memory 0.5` 立即失敗；雲端沒有顯示卡，測試沒抓到。
- **原因**：`set_per_process_memory_fraction()` 不接受沒有編號的 `"cuda"`。
- **怎麼修**：改傳顯示卡編號，並加上模擬顯示卡的測試。修正後實測訓練占用約 1.7GB。

## 2026-12-26：語音對話與照片辨識
- 語音辨識從未正式訓練、選字模型的準確度被高估、檔案搬家後仍讀舊路徑、英文與數字唸錯、照片用太小的偵測模型。
- 原因、修正、前後數據與建議：[Agent/ErrorLog/2026-12-26-語音對話與照片辨識.md](Agent/ErrorLog/2026-12-26-語音對話與照片辨識.md)

## 2026-12-25：即時畫面電腦操作（/control、/cloud）開發中發現的問題
- 共 27 項由另一個模型獨立測出，另有數項自己測出，錯誤、修正與建議見 [測試報告](Agent/ErrorLog/Success/2026-12-25-即時畫面電腦操作測試報告.md)。
- 最值得記住的兩點：文字比對不能只看相似度門檻（方案3 會配到方案8），要跟相似字比；使用者同意的是「那一顆按鈕」，畫面變了就要重新問。

## 2026-12-26：三處訓練資料洩漏（使用者核准修正）
- **看到什麼**：①PKU PCB 擴增版的 valid、test 各 366 張，全部是 train 裡某張原圖的擴增版；`pcb_dataset_prep.py` 也是逐張隨機切。②`typo_augment.py --val-ratio` 先加錯字再切分。③`region_refer.py` 同一張畫面的裁圖會分到兩邊。
- **怎麼修**：`data_split.assign_groups()` 讓同一來源永遠在同一份。PCB 依板號切，並新增 `--pku-dir` 把三份合併重切；錯字改成先切分再擴增，驗證集不加錯字；區域指稱以整張畫面切分，舊資料缺 `scene` 會要求重新產生。`data_split.py` 新增 `--group-regex`。
- **另一個模型測出、已修**：換 `--seed` 切分結果不變；重複切到同一資料夾會混入舊切分（改成直接停止）；手機直拍照片的框位置錯（改動時引入）；GUI 沒有分組欄位；只差標點或全半形的句子會分到兩邊。
- **影響**：修正前用這些切分得到的驗證分數偏高，不能跟修正後的分數比較。

## 2026-12-26：手寫試跑學不起來，錯誤率一直是 100%（to-do #55）
- **看到什麼**：RTX 4060 上約 1,860 行真實手寫，19 輪（約 5,000 步）loss 停在 5.4、輸出全是空白。改用 20,000 行合成短字詞，8 輪也只降到 94%。
- **怎麼找**：同一份 4,000 行合成英文短字詞、CPU 各跑 5～7 分鐘。一般 CNN＋LSTM：約 740 步 CER 0.03；原版 Swin（patch）與淺層卷積（conv）：約 420 步仍是 1.0；CNN＋BatchNorm 前段＋Swin 後段：約 340 步 0.08。前段改用 GroupNorm 則較慢（0.30）。
- **原因**：不是資料或顯存，是模型前段太弱。從零訓練時，CTC 要先看得懂筆畫才對得齊字，否則一直輸出空白。先前 40 個印刷字的練習資料太簡單，沒有測出來。
- **怎麼修**：新增並預設 `--stem deep`。
- **修正後結果**：同一批真實手寫跑 28 輪，驗證錯誤率 49.9% → 18.8%（英文 14.3%、中文 26.2%）。中途電腦重新開機，用 `--resume` 從第 27 輪接續，沒有損壞。
- **學到什麼**：新模型在正式訓練前，要先跟一個簡單的對照模型用同一份資料比較學習速度。

## 2026-12-26：訓練讓電腦 CPU 到 96%（to-do #55）
- **看到什麼**：手寫訓練期間整台電腦 CPU 到 96%。先前只限制了顯示卡，沒有限制 CPU。
- **怎麼修**：訓練中的程序先直接限制可用核心與優先權；程式新增 `--cpu`（預設 0.4），啟動時就限制核心、執行緒與優先權。
- **修正後結果**：整台 CPU 平均 80% → 28%；重新開機後那段 63 次取樣有 1 次到 51.3%，其餘都低於 50%。這是在執行中的程序上手動套用的結果，`--cpu` 選項還沒在 Windows 實測。

## 2026-12-26：準備繁體手寫資料時發現的問題（to-do #55）
- **重複圖造成洩漏**：繁體單字圖有 6.2 萬張（約 9%）是另一張的複本，照原本的分法會同時出現在訓練與驗證。改成先去重再分。
- **50x50 的常用字版看不清楚**：筆畫多的字糊成一團，還有空白圖。改用同作者 300x300 的完整版，細線先加粗再縮小。
- **同一個人寫的字兩邊都有**：HWDB1 單字與 CASIA 文字行是同一批人寫的。改成照官方分法，測試組的人只用來驗證與測試。
- **標點全形半形不一致**：CASIA 標註用半形、維基語料用全形，手寫看起來卻一樣，模型會有兩種答案。合成資料統一成半形。
- **只給 `--gnt-dir` 會失敗**：程式先去建立空的圖片來源就報錯；自己測試時發現並修正。
- **另一個模型測出並已修正**：zip 與解壓後的同一張圖沒有視為重複、壞掉的下載會一直留著、透明背景變成全黑、macOS 壓的 zip 讀不到、Big5 語料的錯誤看不懂、缺字被拿掉卻沒有提示。
- **修正時又弄壞一次**：為了讀 macOS 的 zip 先試 UTF-8，結果「羅、議、蘇」等字的 Big5 碰巧也是合法 UTF-8，整個字從資料裡消失。靠新加的「缺字提示」發現並修正，已加測試。
- **關機會浪費整輪**：完整資料一輪約 30 分鐘，原本只在每輪結束存檔。改成每 5 分鐘存一次，`--resume` 從那一步接續。
- **Windows 注意**：「許、功、蓋」的 Big5 編碼含反斜線，Windows 的 zipfile 會把檔名改壞，所以改讀 `orig_filename`。這點只用模擬測過，還沒在 Windows 實測。

## 2026-12-27：自己的手寫照片只對三四成（to-do #55）
- **看到什麼**：整頁錯誤率 65.5%，測試集卻只有 9.3%。
- **原因**：木桌、陰影、每行斜度不同讓規則切行失敗；算式符號幾乎不在訓練資料裡。
- **怎麼修**：改用自訓的小模型找文字行（`tranning/text_lines.py`），再逐行拉平裁緊。整頁 65.5% → 34.7%，英文 46.9% → 11.1%；算式仍有 51.5%，要另外訓練。
- **學到的事**：裁切時把背景塗成純白，跟訓練時的紙不一樣，簡體錯誤率會加倍。完整紀錄見 [報告](Agent/ErrorLog/2026-12-27-手寫照片切行.md)。

## 2026-12-28：補算式資料與 ResNet／DenseNet 層（to-do #55）
- **算式幾乎全錯**：舊模型的 5 萬多行訓練資料裡「=」只有約 10 個，也沒有 α、μ、Ω、√。補上真人手寫的單行算式後，算式測試錯誤率 67.6% → 11.1%。
- **同一條算式兩邊都有**：官方分法另外有依寫字的人分，所以約 1.3 萬條訓練算式的內容跟驗證／測試相同，匯入時已移除。
- **加新層不打亂舊模型**：ResNet、DenseNet 區塊的倍率從 0 開始，剛加入時輸出跟原模型完全相同，可以直接沿用舊權重。
- **電腦睡眠後訓練又停 45 分鐘**：降噪用的休息時間把睡眠也算成運算時間。修正：每次最多休息 2 秒。
- **結果有分不出層次的寫法**：`{2^{7}}^{9}` 會變成 `2^7^9`，這種算式整行不收。

## 2026-12-25：直接生圖（非擴散）與寫程式生圖

**做了什麼**：新增 `code_draw.py`、`direct_draw.py`、`/image`。直接生圖模型修正五次後，看過的組合嚴格評分 9/24、沒看過 0/6，仍未達標。完整的錯誤、修正與建議見 [測試報告](Agent/ErrorLog/2026-12-25-直接生圖測試報告.md)。

**嘗試弄壞**：2 萬句隨機拼湊的描述沒有非預期錯誤，圓形與矩形座標沒有超出畫布；23 種危險或不合規的程式（讀檔、匯入 os、改存檔路徑、超大圖片、無限迴圈等）全部被拒絕；另測執行逾時、除以零、覆蓋舊作品、沒學過的字、訓練中斷的資料夾。

**發現的錯誤與修正**：
- 指定位置與未指定位置的圖形會疊在一起。修正：未指定的依序放到空位，並縮小半徑。
- 「左邊三個大的圓形」逐個夾回畫布時會互相重疊。修正：整組一起移動。
- 白雲畫在白底上看不見。修正：沒指定背景時改用天藍色背景；使用者指定同色則請他換顏色。
- 三角形太扁，被專案原有的嚴格評分器拒絕。修正：改成等寬等高，四色三形共 12 種全部通過。
- `/data` 的登記測試固定讀 `ARG_SUGGESTIONS` 最後一項，新增 `image` 後失敗。修正：`image` 放在 `data` 前面。

**限制**：`check_code()` 用來擋寫錯或亂寫的程式，不是能防惡意攻擊的沙盒。

## 2027-01-02：自動測試偶爾失敗，找到兩個原本就有的錯誤（PR 52）
- **聲音克隆偶爾出錯**：模型第一格就說「結束」時，只有一格無法還原成聲音，`clone_voice()` 直接報錯。修正：至少產生兩格。
- **人物圖片視窗停在「辨識中…」**：同一個程式開著另一個 Tk 視窗時，圖片會建立在別的視窗上，畫不出來。修正：`ImageTk.PhotoImage` 指定 `master`。
- 兩個都先寫出會失敗的測試，再修到通過。
