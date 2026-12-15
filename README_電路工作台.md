# AI-module 電路工作台 · 2026-12-11
尚未寫入你的 Windows 工作樹，也沒有推送 GitHub 或公開部署。本包是可測的本機增量，對照公開基準 b488b168。

## 最快看電路
1. 將 ZIP 解壓縮（不要直接在 ZIP 裡開檔）。
2. 在 `examples/kicad` 找各案例的 `.kicad_pro`，從該專案開同名原理圖；保留同資料夾裡的 `sym-lib-table` 和 `AI_Module.kicad_sym`。模型畫的 KiCad 是可編輯原理圖，不是 PCB 檔。
3. 固定範例皆已用 KiCad 10.0.8 CLI 匯出 XML 網表逐腳核對，並對隨附專案跑 ERC。其他 KiCad 版本、Windows GUI、實體電路與 SPICE 未測。這個符號庫用腳號和網路標籤，未指定 PCB footprint。

## 本機工作台：不會覆蓋專案現有程式
把這些新檔按相對路徑放進 AI-module：
- 根目錄：`start_circuit_workbench.ps1`
- `web/backend/`：`circuit_catalog.py`、`circuit_kicad.py`、`circuit_workbench.py`、`circuit_workbench.html`

在專案根目錄開 PowerShell：
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_circuit_workbench.ps1
```
開 `http://127.0.0.1:8097/circuit`。它沿用專案 Python、FastAPI、Uvicorn；不載入模型也能選擇範例。切換範例後仍須按「檢查並繪製」。指定 160 Hz 低通的範例會得到 10 kΩ、100 nF、約 159.15 Hz。瀏覽器可匯出 SVG、JSON、KiCad 原理圖，另有「下載 KiCad 完整專案」ZIP。建議選 ZIP，以保留對應符號庫與庫表；只下載原理圖仍保有嵌入符號，但其他環境 ERC 可能提示找不到外部庫。

## 接既有本機 Gemma
工作台按「產生給本機模型的提示詞」，將提示詞貼到原本的本機 Gemma Web 對話（選 /model gemma）。把模型回的 JSON 貼回工作台、切換「模型的 JSON 規格」，再按「檢查並繪製」。
此版沒有一鍵呼叫 Gemma 或雲端金鑰：工作台只接受白名單的拓撲與欄位，不執行模型給的程式，也不讓它任意改晶片接線。RC 和分壓可輸入數值；其餘皆以原廠腳位固定的參考設計，不支援依文字任意更換腳位、料號或電源。

## 選用：掛到現有 AI-module Web 後端
先把上述四個 backend 檔放定位，再將 `integration/enable_circuit_workbench.patch` 放進專案相同位置。先檢查再套用，檢查失敗不要強行覆寫本機檔案：
```powershell
git apply --check .\integration\enable_circuit_workbench.patch
if ($LASTEXITCODE -eq 0) { git apply .\integration\enable_circuit_workbench.patch }
$env:AI_MODULE_CIRCUIT='1'
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_web_gemma.ps1
```
套用無誤時可開 `http://127.0.0.1:8080/circuit`，若原本用別的連接埠，沿用原埠。補丁僅加路由、不改聊天、不碰 .env；僅本機啟用。這個補丁未在你的 Windows 最新工作樹套用驗證，遇到上下文已變更時改用上面的獨立工作台。

## 重跑測試
- `python -m pytest -q web/backend/tests/test_circuit_workbench.py`（測試需要 pytest 與 httpx）。
- `python verify_circuits.py` （重寫 examples 下產出，另需 KiCad CLI；用 `KICAD_CLI` 自訂執行檔）。
- `examples/validation/summary.json` 逐一列出網表與 ERC。沒有模型權重、使用者資料或金鑰。
