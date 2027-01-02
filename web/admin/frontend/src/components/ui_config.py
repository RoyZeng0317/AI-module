"""網頁設定：後端網址、更新間隔、PayPal 公開參數，以及整個頁面共用的狀態。

_state 與 _dom 由各模組共用同一個字典，只改內容，不要重新指定。
"""
from pyscript import window
from js import URL as _JsURL
from typing import Any


# ═══════════════════════════════════════════════════════════════
# 設定
# ═══════════════════════════════════════════════════════════════
# 留空字串代表「後端跟這個頁面同網域」——這時 API 路徑一律用**沒有開頭斜線
# 的相對路徑**（"api/health" 而不是 "/api/health"），瀏覽器會自動相對於
# 目前頁面的網址去解析。這樣不管這個頁面本身是掛在網域根目錄（本機直接
# python app.py、Render.com）還是掛在子路徑下（Tailscale Serve 的
# `--set-path=/AI-Module`，見 前端部屬scp.md），都不用改這支檔案——後端
# `web/backend/app.py` 用同一套 MOUNT_PREFIX 環境變數掛同一個前綴，兩邊
# 路徑會自動對齊。只有後端跟前端不同主機時才需要把 BACKEND_URL 填成完整
# 網址（此時就一定是網域根目錄，不會有子路徑問題）。
BACKEND_URL = ""


def _api_url(path: str) -> str:
    if BACKEND_URL:
        return f"{BACKEND_URL}/{path}"
    return path

HEALTH_URL = _api_url("api/health")
CHAT_URL = _api_url("api/chat")
GPU_INFO_URL = _api_url("api/gpu_info")
CONVERSATIONS_URL = _api_url("api/conversations")
NOTIFY_URL = _api_url("api/notifications")
USAGE_URL = _api_url("api/usage")
DETECT_URL = _api_url("api/detect")
COMMANDS_URL = _api_url("api/commands")
SPEAK_URL = _api_url("api/voice/speak")
ADMIN_URL = _api_url("api/admin")
ACCOUNT_URL = _api_url("api/account")
DETECT_INTERVAL_MS = 500
CAPTURE_WIDTH = 640
PHOTO_MAX_SIDE = 1280
REFRESH_INTERVAL_MS = 60000

# PayPal 訂閱按鈕：client-id/plan_id 本來就是要嵌進前端頁面原始碼讓瀏覽器
# 讀取的公開參數（PayPal 官方按鈕產生器給的就是這種寫法），不是 .env 那種
# 密鑰，所以直接寫在這裡；只做畫面顯示，onApprove 目前只 alert 訂閱 ID，
# 沒有呼叫任何後端驗證或寫入會員狀態。
PAYPAL_CLIENT_ID = "BAA828nDkdN5Y0G6ycLfME3lKXaabP1Vnwaq517jj9sh2SWAw2PwZ18uvBbCwEs2xgh6iMIQpuJI0vRQeI"
PAYPAL_PLAN_ID = "P-04G02444S95683939NLPYFPI"
PAYPAL_CONTAINER_ID = f"paypal-button-container-{PAYPAL_PLAN_ID}"


def _detect_ws_url() -> str:
    """算出 /ws/detect 的 ws(s) 網址。

    原本借 `new URL("ws/detect", 目前頁面網址)` 做相對路徑解析，但這個
    建構子要求「base」必須是瀏覽器判定為可以當 base 的絕對網址——只要目前
    頁面不是用一般 http(s) 網址「導覽」進來的（例如某些預覽/沙盒環境把頁面
    塞進 `about:srcdoc` 的 iframe），`window.location.href` 就會是不能當
    base 的網址，建構子會直接丟出
    `TypeError: Failed to construct 'URL': Invalid base URL`，讓整支
    action.py 在載入階段就當掉。改成直接用 `window.location` 的
    protocol/host/pathname 自己拼字串，不經過會失敗的相對路徑解析，
    對一般 http(s) 頁面行為完全相同（照樣會自動帶上子路徑前綴，例如
    Tailscale Serve 的 /AI-Module/），但不會在奇怪的頁面情境下整個炸掉。
    """
    if BACKEND_URL:
        parsed = _JsURL.new(BACKEND_URL)
        scheme = str(parsed.protocol).rstrip(":")
        host = str(parsed.host)
        prefix = str(parsed.pathname)
    else:
        loc = window.location
        scheme = str(loc.protocol).rstrip(":")
        host = str(loc.host)
        path = str(loc.pathname)
        prefix = path.rsplit("/", 1)[0] + "/" if "/" in path else "/"
    if not prefix.endswith("/"):
        prefix += "/"
    ws_scheme = "wss" if scheme == "https" else "ws"
    return f"{ws_scheme}://{host}{prefix}ws/detect"

DETECT_WS_URL = _detect_ws_url()

# ═══════════════════════════════════════════════════════════════
# 全域狀態
# ═══════════════════════════════════════════════════════════════
_state: dict[str, Any] = {
    # 登入後由後端決定："admin" 看到全部功能，"user" 是對外公開的使用者版，None 是還沒登入。
    "role": None,
    "name": "",
    "stream": None,
    "loop_handle": None,
    "in_flight": False,
    # "auto"／"sinco" 是同一套 /model 選項（見 CLAUDE.md 需求 #03：/model
    # 預設值維持一般模型的自動判斷），跟後端 ChatRequest.force_mode 的預設值
    # 一致——這兩個欄位以前只是裝飾用的下拉選單，現在才真的隨每則訊息送給
    # /api/chat（見 send_chat()），所以預設值要跟後端對齊，不能沿用舊的
    # "sinco" 常駐強制模式。
    "current_model": "auto",
    "persona": "sinco",
    "commands": None,  # GET /api/commands 抓回來的指令清單，見 _load_commands()
    "ws": None,
    "ws_ready": False,
    "last_send_ts": None,
    "page": None,  # 目前頁面，見 go()
    "online": None,  # None＝還在連線；True／False＝後端有沒有回應
    "thinking": False,  # 正在等 Sinco 回答
    "auto_speak": True,  # 瀏覽器禁止儲存設定時才用這個值，見 _auto_speak()
    "pending_reply": None,  # 等回答時的（對話 id、等待中的泡泡）
    "photo": None,  # 影像辨識頁目前的照片（JPEG Blob）
    "photo_job": 0,  # 換照片時加一，晚到的舊結果就不會蓋掉新照片
    "conversation_id": None,
    "open_menu": None,
    "open_menu_id": None,
    "cmd_menu_options": [],
    "cmd_menu_index": -1,
    "cmd_menu_kind": None,  # "name"（指令名稱清單）或 "arg"（引數建議清單）
}

# DOM 引用（build_ui 時填入）
_dom: dict[str, Any] = {}
