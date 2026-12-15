# AI-module 工程助理試用版

這是獨立目錄，可放進 AI-module 的 `pilot/`；不更動既有 Web、桌面、模型權重或訓練資料。只提供三種確定性公式和瀏覽器本機筆記，不是通用聊天模型，也不會呼叫任何外部模型。計算數值會送給你所連線的服務；筆記不會送出。

## 立即執行

在解壓縮後的 `pilot/` 目錄（Python 3.12）：

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

macOS/Linux 用 `.venv/bin/python` 代替上面的 Python 命令。開啟 http://127.0.0.1:8000。預設只綁本機。如果瀏覽器停用本機儲存，筆記將無法保存。

## 部署到自己的 Render 帳號

把這個目錄各檔放到只包含 pilot 的 Git repo 根目錄，或在 **Web Service** 的 Root Directory 填 `pilot`（不要把舊服務一併部署）。Web Service 的 build/start/health check 可照 `render.yaml`；如果使用 Blueprint，需讓它指向此 YAML。這是無外部模型、無後端帳號的公開公式試用版，不是邀請制聊天服務。進階版先做登入、帳號隔離、請求限額與金額上限後再接外部模型。[Render 免費方案](https://render.com/docs/free)閒置約 15 分鐘會休眠，請在建立時核對限制；不必為此版本購買付費服務。

部署前核對上傳內容不含研究資料、模型權重、舊 Web 目錄或密鑰；先用測試網址驗證首頁、`/healthz`、三種計算與筆記是否可用。現時未部署到 Render，沒有對外網址，也沒有使用帳號或開通付費服務。

參考：[Render FastAPI](https://render.com/docs/deploy-fastapi) · [健康檢查](https://render.com/docs/health-checks)
