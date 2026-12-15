# AI-module Web：本機 Gemma 3（RTX 4060）
在 AI-module 根目錄用 PowerShell 啟動：
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_web_gemma.ps1
```
瀏覽器開 http://127.0.0.1:8080/，輸入 `/model gemma`，再正常發訊息。
Gemma 第一次回覆才載入模型。停止後端按 Ctrl+C。若 8080 已使用，在命令尾加 `-Port 8081`。
若之前的安裝包不在 Downloads，使用 `-GemmaHome "完整路徑\.ai-module-llm"`。手邊已裝的 GGUF 與 Vulkan 引擎直接重用，不複製、不重下載。
`/model auto` 切回原路徑。原模型與角色功能不替換；Gemma 模式不載入原專案的角色模型，會依現有 Web 對話記錄提供有限前文。
Gemma 只由明確開啟的本機後端提供，不走雲端、不允許跨站網頁觸發；已存在的 Web 記錄規則不變，不等於從不落盤。
`lib/llm/` 是推論程式，並未加入權重、引擎、API Key、或修改 .env。
若同時開著舊的獨立文字版，請先輸入 /exit，避免同一張顯卡載兩份模型。