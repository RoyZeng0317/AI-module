# Sinco 手機版

Flutter（Dart）寫的 App，Android 與 iPhone 共用同一份程式。模型仍在你的電腦上執行，手機透過網路連過去。

## 連到電腦

後端預設只接受本機連線，手機要連得到有兩種方式：

1. **Tailscale（建議）**：在家、在外面都能用，而且連線有加密。電腦和手機都登入 Tailscale 後，在電腦執行
   `tailscale serve --bg 8080`，再把它顯示的 `https://….ts.net` 網址填進 App 的「設定」。
2. **同一個 Wi-Fi**：在 `web/backend` 執行 `python -m uvicorn app:app --host 0.0.0.0 --port 8080`，App 填
   `電腦的 IP:8080`。
   ⚠️ 這樣連線沒有加密，帳號密碼可能被同一個網路裡的人看到，只在自己家裡使用。

連上後到「設定」登入，帳號密碼和網頁版相同；管理員登入才有全部功能。

## 對外公開的版本

```bash
flutter build apk --release --dart-define=SINCO_SERVER=https://你的網址
```

打開就是登入畫面，沒有網址設定、信心度、模型選擇。兩種版本是同一個 App，安裝後會互相取代。

## 安裝到手機

- **Android**：GitHub 的 **Actions → Native apps → 最新一次 → Artifacts → `sinco-android`**，把裡面的 APK 傳到手機安裝。
- **iPhone**：Apple 規定要用自己的帳號簽章，所以需要一台 Mac 和 Xcode：`flutter build ios` 之後用 Xcode 打開
  `ios/Runner.xcworkspace`，選自己的 Apple ID，接上手機按執行。免費帳號簽的 App 7 天後要重裝一次。

從原始碼執行（Flutter 3.50 以上）：

```bash
cd mobile/app
flutter run
flutter test
```

## 語音對話

伺服器有 `/api/voice/transcribe` 時解鎖。說完會先把聽到的字放進輸入框，改好再送出；想省一步就打開「聽完直接送出」。
伺服器還沒有語音模型時，畫面會說明缺什麼，仍然可以打字。程式在 `lib/core/voice_controller.dart`（流程）、
`lib/core/audio.dart`（麥克風與喇叭）、`lib/pages/voice.dart`（畫面）。

## 加新功能

在 `lib/core/features.dart` 對應的功能填上 `page`（收到伺服器網址和目前的對話，回傳畫面；關閉時回傳分頁編號就會切過去）和 `route`（需要的後端路由）。伺服器的
`GET /api/features` 沒列出那個路由時，按鈕會自動鎖住。相機、麥克風、相簿、區域網路的權限說明都已經宣告好。

介面使用 `package:material_ui`（Flutter 3.50 起 Material 元件的新位置），功能套件也要用同一個，主題顏色才會一致。
