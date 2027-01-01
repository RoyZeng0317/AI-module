# Sinco 電腦版

C#（.NET 10）加 [Avalonia](https://avaloniaui.net) 寫的原生視窗程式。

後端需要登入：第一次先設定管理員帳號（`python web/backend/admin_gui.py --set-password`），再到 App 的「設定」登入。

## 開啟

直接下載：GitHub 的 **Actions → Native apps → 最新一次 → Artifacts → `sinco-windows`**，解壓縮後把 `Sinco.exe` 放在
AI-module 資料夾裡（放別的地方也可以，第一次到「設定」選專案資料夾），按兩下就能開，不用裝 .NET。

從原始碼執行（需要 [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0)）：

```powershell
dotnet run --project desktop
```

首頁按「啟動 Sinco」會用專案的 `.venv` 執行 `web/backend/app.py`；關掉視窗時，只會關閉自己啟動的那一個。

## 為什麼選 C#

- 模型在 Python 後端執行，視窗只負責畫面和 HTTP，用 C++ 不會讓回答變快。
- C# 自動管理記憶體，動畫、非同步連線、JSON 都內建，同樣的畫面程式碼少很多，也比較不容易當掉。
- Avalonia 自己用 Skia（GPU）繪圖，外觀與動畫可以完全自訂，Windows、Linux、macOS 都能跑。

## 結構

| 資料夾 | 內容 |
|---|---|
| `Core/` | 不碰畫面的邏輯：連線（`SincoApi`）、狀態與設定（`AppState`）、對話（`ChatSession`）、啟動後端（`LocalServer`）、電腦操作（`ScreenControl`）、語音（`VoiceSession`、錄音播放 `Audio`） |
| `Controls/` | 自己畫的元件：Sinco 球、跟著滑鼠發光的方塊、辨識框 |
| `Views/` | 各頁畫面 |
| `tests/` | `dotnet test desktop/tests`，用假的後端測邏輯與畫面 |

加新功能：在 `Views/` 寫畫面、`MainWindow.Go` 加一行、`Core/Feature.cs` 填上頁面名稱和需要的後端路由。

快捷鍵：`Ctrl+1`～`Ctrl+6` 換頁、`Ctrl+N` 新對話、影像辨識頁 `Ctrl+V` 貼上圖片。
