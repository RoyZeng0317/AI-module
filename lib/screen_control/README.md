# 即時畫面電腦操作（`/control`）與模型自己的 Linux 電腦（`/cloud`）

行為比照 ChatGPT 的 Skydive：持續看著畫面（約每秒 15 張）、自己移動滑鼠打字、畫面變了就重新找目標，你隨時可以拿回控制權。不使用任何雲端 AI 或訓練好的模型。

## 安裝與使用

```powershell
.\.venv\Scripts\python.exe -m pip install -r lib/screen_control/requirements.txt
python -m lib.screen_control.demo_window                 # 練習視窗，按什麼都沒有後果
```

在 CLI 或桌面 GUI：

```
/control preview 點擊 登入                 只找位置，不動滑鼠鍵盤（建議先用這個）
/control 點擊 檔案，然後點擊 另存新檔
/control 在 搜尋 輸入 "RTX 4060"，按 Enter
/control 等待 下載完成 出現，點擊 第2個 開啟
```

動作：點擊／雙擊／右鍵、在…輸入…、輸入、按（按鍵組合）、往上／往下捲動 N、等待 N 秒、等待…出現、開啟〈程式〉。也接受 click／type…into／press／scroll／wait for／open。

## 停止與安全

- 連按兩下 Esc、按畫面上方的「停止」都會立刻停。你一動滑鼠（Windows 上包含打字）它就暫停，問你要不要繼續。
- 會先問你：在看不出是哪種欄位的地方打字、刪除、傳送、購買、安裝、確定、Enter、空白鍵、Delete、開啟程式，以及只認得標籤一部分的時候；會在目標四周畫框。120 秒沒回答當作不同意。
- 一律不做：密碼／信用卡欄位、終端機、登錄編輯程式、密碼管理程式、Win+R。指令裡只要有一步被禁止，整句都不執行。
- 風險按鈕靠關鍵字判斷，不可能列完；不確定的畫面請盯著它做。
- 你同意之後如果目標換了位置而且周圍內容不同，會再問一次。
- 有多個相同標籤時不猜，請你說「第2個」。步驟只來自你打的指令，畫面上的文字不會變成指令。
- 不接網頁後端，避免遠端的人操作你的電腦。畫面只在記憶體裡處理，不存檔。

## 它怎麼「看」

`vision.py` 用系統字型把要找的字畫出來，在畫面上比對，再逐字核對，每個字都要比長得像的其他字更吻合（「末」和「未」、「3」和「8」）。Windows 上若裝了 `uiautomation`，會先問作業系統視窗裡有哪些按鈕，並能認出密碼欄；沒裝時，沒指名欄位的打字都會先問你。

**限制**：指令是固定句型，不能丟一個目標讓它自己規劃；看不懂圖示和圖片；特殊字型、藝術字或很小／很大的字（12～32 像素以外）可能找不到。

## 模型自己的 Linux 電腦（`/cloud`）

需要 Docker（Windows 用 Docker Desktop）。第一次開機會建置，下載約 1.3 GB、占用約 4 GB。

```
/cloud start                      開機，顯示觀看畫面的網址與密碼
/cloud open https://example.com   開網頁並讀出文字
/cloud do 點擊 登入                操作它的滑鼠鍵盤，寫法與安全規則同 /control
/cloud cancel                     中止正在進行的 do，不關機
/cloud read | shot | status | stop | reset
```

容器沒有掛載你的任何資料夾，權限全部拿掉、記憶體上限 2 GB，觀看畫面只開在 127.0.0.1 並要密碼。它有網路，也連得到你的區域網路。下載的檔案留在容器裡，關機就消失，也不會傳到你的電腦。瀏覽器自己的按鈕是英文（例如對話框的 OK／Cancel）。Chromium 在容器內以 `--no-sandbox` 執行，隔離靠容器本身。

要放到真正的雲端主機：在那台裝好 Docker，本機設定 `DOCKER_HOST=ssh://帳號@主機` 後用同一套指令；看畫面要先開通道 `ssh -L 6080:127.0.0.1:6080 帳號@主機`。

其他程式：`from lib.screen_control.cloud_computer import open_and_read`。

## 給其他前端的 JSON 介面

`python -m lib.screen_control --json [--preview] -- "<要做的事>"`，每行一個 JSON：

| 方向 | 內容 |
|---|---|
| 輸出 | `plan`(steps)、`step`(index, text, state=start/done, note)、`confirm`(id, message, target=[x,y,w,h] 或 null)、`confirm_result`(id, allowed)、`warning`(message)，最後一行是 `done` 或 `error`(ok, message) |
| 輸入 | `{"type":"confirm","id":1,"allow":true}`、`{"type":"stop"}`；關閉 stdin 等於停止 |

## 測試

`pytest lib/screen_control lib/components/test_control_tools.py` 用假桌面，不會動到你的滑鼠。
