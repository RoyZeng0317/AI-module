# live_qa：手機即時影像問答

把鏡頭對準東西，用說的、打字或點畫面上的框來發問，答案會顯示並朗讀。Android、iPhone 與瀏覽器共用同一份 Dart 程式。

```dart
import 'package:live_qa/live_qa.dart';

LiveQaScreen(server: Uri.parse('https://你的伺服器/AI-Module/'))
```

顏色與字型跟著 App 的 `Theme` 走（用 `material_ui` 套件的 `Theme`）。

## 後端

`python web/backend/app.py` 就會提供需要的路由，都接在 `server` 後面：

| 路由 | 用途 |
|---|---|
| `ws/live` | 送 JPEG 畫面（2 MB、2000 px 以內）與 `{"type":"ask","text":…,"target":[x1,y1,x2,y2]}`；收 `scene`、`answer`、`error` |
| `api/live/status` | `{"speech_ready": bool}`，語音辨識模型是否訓練好 |
| `api/live/listen` | 送 15 秒以內的 16kHz 單聲道 16-bit WAV，回傳 `{"text": …}` |

手機要用 **https** 連線（例如 `tailscale serve --bg 8080`）；瀏覽器在 http 下不給用相機。

## 嵌入的 App 要宣告的權限

- Android `AndroidManifest.xml`：`CAMERA`、`RECORD_AUDIO`、`INTERNET`，以及 `<queries><intent><action android:name="android.intent.action.TTS_SERVICE"/></intent></queries>`
- iOS `Info.plist`：`NSCameraUsageDescription`、`NSMicrophoneUsageDescription`

## 能回答什麼

有什麼、有幾個、在哪裡、什麼顏色，限 YOLO 認得的 80 種物品。人物身分、性別年齡、文字、動作會直接說答不出來。跟畫面無關的問題交給 sinco 聊天模型。

- 語音輸入用伺服器上自己訓練的模型；還沒訓練好時，麥克風鈕會改開鍵盤。
- 朗讀只用手機內建的離線聲音，需要連網的聲音會跳過。
- 畫面與錄音只在記憶體裡處理，不存檔。

## 開發

```bash
flutter analyze && flutter test
cd example && flutter create --platforms=android,ios . && flutter run --dart-define=SERVER=https://你的伺服器/
```

後端會拒絕其他網站的連線，所以瀏覽器試用時，網頁要跟後端放在同一個網址下。
