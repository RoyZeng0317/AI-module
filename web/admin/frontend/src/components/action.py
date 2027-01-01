"""PyScript 按鈕功能列 + 完整前端 UI。

在瀏覽器中由 PyScript (Pyodide) 執行，建構整個頁面的 DOM，
包含頂部功能列、物件偵測區塊、對話區塊，並透過 fetch 呼叫後端 API。
"""

from pyscript import document, window
from js import console, WebSocket, Object, Blob
from js import URL as _JsURL
from pyodide.ffi import create_once_callable, create_proxy, to_js
import asyncio
import json as _json
import re as _re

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


def _api_url(path):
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


def _detect_ws_url():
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
# SVG 圖示：Material Design Icons 7.4.47（Apache 2.0，https://pictogrammers.com），
# 跟電腦版 desktop/Assets/Icons.axaml 同一套
# ═══════════════════════════════════════════════════════════════
ICONS = {
    name: f'<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="{path}"/></svg>'
    for name, path in {
        "home": "M8.11,1.75C9.3,1.25 10.62,1 12,1C18.08,1 23,5.92 23,12C23,18.08 18.08,23 12,23C5.92,23 1,18.08 1,12C1,10.62 1.25,9.3 1.72,8.08C2.24,8.61 2.83,8.96 3.45,9.18C3.16,10.07 3,11 3,12A9,9 0 0,0 12,21A9,9 0 0,0 21,12A9,9 0 0,0 12,3C11,3 10.07,3.16 9.18,3.45C8.96,2.83 8.61,2.24 8.11,1.75M4.93,2.93C6.03,2.93 6.93,3.82 6.93,4.93A2,2 0 0,1 4.93,6.93C3.82,6.93 2.93,6.03 2.93,4.93C2.93,3.82 3.82,2.93 4.93,2.93M12,7A5,5 0 0,1 17,12A5,5 0 0,1 12,17A5,5 0 0,1 7,12A5,5 0 0,1 12,7Z",
        "chat": "M17,12V3A1,1 0 0,0 16,2H3A1,1 0 0,0 2,3V17L6,13H16A1,1 0 0,0 17,12M21,6H19V15H6V17A1,1 0 0,0 7,18H18L22,22V7A1,1 0 0,0 21,6Z",
        "vision": "M15.5,2C18,2 20,4 20,6.5C20,7.38 19.75,8.21 19.31,8.9L22.39,12L21,13.39L17.88,10.32C17.19,10.75 16.37,11 15.5,11C13,11 11,9 11,6.5C11,4 13,2 15.5,2M15.5,4A2.5,2.5 0 0,0 13,6.5A2.5,2.5 0 0,0 15.5,9A2.5,2.5 0 0,0 18,6.5A2.5,2.5 0 0,0 15.5,4M7.5,14.5L4,19H18L13.5,13L10,17.5L7.5,14.5M20,20A2,2 0 0,1 18,22H4A2,2 0 0,1 2,20V6A2,2 0 0,1 4,4H9.5C9.18,4.77 9,5.61 9,6.5A6.5,6.5 0 0,0 15.5,13C16.18,13 16.84,12.89 17.46,12.7L20,15.24V20Z",
        "image": "M18 15V18H15V20H18V23H20V20H23V18H20V15H18M13.3 21H5C3.9 21 3 20.1 3 19V5C3 3.9 3.9 3 5 3H19C20.1 3 21 3.9 21 5V13.3C20.4 13.1 19.7 13 19 13C17.9 13 16.8 13.3 15.9 13.9L14.5 12L11 16.5L8.5 13.5L5 18H13.1C13 18.3 13 18.7 13 19C13 19.7 13.1 20.4 13.3 21Z",
        "settings": "M8 13C6.14 13 4.59 14.28 4.14 16H2V18H4.14C4.59 19.72 6.14 21 8 21S11.41 19.72 11.86 18H22V16H11.86C11.41 14.28 9.86 13 8 13M8 19C6.9 19 6 18.1 6 17C6 15.9 6.9 15 8 15S10 15.9 10 17C10 18.1 9.1 19 8 19M19.86 6C19.41 4.28 17.86 3 16 3S12.59 4.28 12.14 6H2V8H12.14C12.59 9.72 14.14 11 16 11S19.41 9.72 19.86 8H22V6H19.86M16 9C14.9 9 14 8.1 14 7C14 5.9 14.9 5 16 5S18 5.9 18 7C18 8.1 17.1 9 16 9Z",
        "send": "M13,20H11V8L5.5,13.5L4.08,12.08L12,4.16L19.92,12.08L18.5,13.5L13,8V20Z",
        "open": "M5,17.59L15.59,7H9V5H19V15H17V8.41L6.41,19L5,17.59Z",
        "plus": "M19,13H13V19H11V13H5V11H11V5H13V11H19V13Z",
        "edit": "M14.06,9L15,9.94L5.92,19H5V18.08L14.06,9M17.66,3C17.41,3 17.15,3.1 16.96,3.29L15.13,5.12L18.88,8.87L20.71,7.04C21.1,6.65 21.1,6 20.71,5.63L18.37,3.29C18.17,3.09 17.92,3 17.66,3M14.06,6.19L3,17.25V21H6.75L17.81,9.94L14.06,6.19Z",
        "clear": "M9,3V4H4V6H5V19A2,2 0 0,0 7,21H17A2,2 0 0,0 19,19V6H20V4H15V3H9M7,6H17V19H7V6M9,8V17H11V8H9M13,8V17H15V8H13Z",
        "copy": "M19,21H8V7H19M19,5H8A2,2 0 0,0 6,7V21A2,2 0 0,0 8,23H19A2,2 0 0,0 21,21V7A2,2 0 0,0 19,5M16,1H4A2,2 0 0,0 2,3V17H4V3H16V1Z",
        "speak": "M14,3.23V5.29C16.89,6.15 19,8.83 19,12C19,15.17 16.89,17.84 14,18.7V20.77C18,19.86 21,16.28 21,12C21,7.72 18,4.14 14,3.23M16.5,12C16.5,10.23 15.5,8.71 14,7.97V16C15.5,15.29 16.5,13.76 16.5,12M3,9V15H7L12,20V4L7,9H3Z",
        "mute": "M12,4L9.91,6.09L12,8.18M4.27,3L3,4.27L7.73,9H3V15H7L12,20V13.27L16.25,17.53C15.58,18.04 14.83,18.46 14,18.7V20.77C15.38,20.45 16.63,19.82 17.68,18.96L19.73,21L21,19.73L12,10.73M19,12C19,12.94 18.8,13.82 18.46,14.64L19.97,16.15C20.62,14.91 21,13.5 21,12C21,7.72 18,4.14 14,3.23V5.29C16.89,6.15 19,8.83 19,12M16.5,12C16.5,10.23 15.5,8.71 14,7.97V10.18L16.45,12.63C16.5,12.43 16.5,12.21 16.5,12Z",
        "stop": "M18,18H6V6H18V18Z",
        "download": "M2 12H4V17H20V12H22V17C22 18.11 21.11 19 20 19H4C2.9 19 2 18.11 2 17V12M12 15L17.55 9.54L16.13 8.13L13 11.25V2H11V11.25L7.88 8.13L6.46 9.55L12 15Z",
        "bell": "M21,19V20H3V19L5,17V11C5,7.9 7.03,5.17 10,4.29C10,4.19 10,4.1 10,4A2,2 0 0,1 12,2A2,2 0 0,1 14,4C14,4.1 14,4.19 14,4.29C16.97,5.17 19,7.9 19,11V17L21,19M14,21A2,2 0 0,1 12,23A2,2 0 0,1 10,21",
        "close": "M19,6.41L17.59,5L12,10.59L6.41,5L5,6.41L10.59,12L5,17.59L6.41,19L12,13.41L17.59,19L19,17.59L13.41,12L19,6.41Z",
        "model": "M6,4H18V5H21V7H18V9H21V11H18V13H21V15H18V17H21V19H18V20H6V19H3V17H6V15H3V13H6V11H3V9H6V7H3V5H6V4M11,15V18H12V15H11M13,15V18H14V15H13M15,15V18H16V15H15Z",
        "refresh": "M17.65,6.35C16.2,4.9 14.21,4 12,4A8,8 0 0,0 4,12A8,8 0 0,0 12,20C15.73,20 18.84,17.45 19.73,14H17.65C16.83,16.33 14.61,18 12,18A6,6 0 0,1 6,12A6,6 0 0,1 12,6C13.66,6 15.14,6.69 16.22,7.78L13,11H20V4L17.65,6.35Z",
        "camera": "M4,4H7L9,2H15L17,4H20A2,2 0 0,1 22,6V18A2,2 0 0,1 20,20H4A2,2 0 0,1 2,18V6A2,2 0 0,1 4,4M12,7A5,5 0 0,0 7,12A5,5 0 0,0 12,17A5,5 0 0,0 17,12A5,5 0 0,0 12,7M12,9A3,3 0 0,1 15,12A3,3 0 0,1 12,15A3,3 0 0,1 9,12A3,3 0 0,1 12,9Z",
        "cameraOff": "M1.2,4.47L2.5,3.2L20,20.72L18.73,22L16.73,20H4A2,2 0 0,1 2,18V6C2,5.78 2.04,5.57 2.1,5.37L1.2,4.47M7,4L9,2H15L17,4H20A2,2 0 0,1 22,6V18C22,18.6 21.74,19.13 21.32,19.5L16.33,14.5C16.76,13.77 17,12.91 17,12A5,5 0 0,0 12,7C11.09,7 10.23,7.24 9.5,7.67L5.82,4H7M7,12A5,5 0 0,0 12,17C12.5,17 13.03,16.92 13.5,16.77L11.72,15C10.29,14.85 9.15,13.71 9,12.28L7.23,10.5C7.08,10.97 7,11.5 7,12M12,9A3,3 0 0,1 15,12C15,12.35 14.94,12.69 14.83,13L11,9.17C11.31,9.06 11.65,9 12,9Z",
        "character": "M8.11,19.45C5.94,18.65 4.22,16.78 3.71,14.35L2.05,6.54C1.81,5.46 2.5,4.4 3.58,4.17L13.35,2.1L13.38,2.09C14.45,1.88 15.5,2.57 15.72,3.63L16.07,5.3L20.42,6.23H20.45C21.5,6.47 22.18,7.53 21.96,8.59L20.3,16.41C19.5,20.18 15.78,22.6 12,21.79C10.42,21.46 9.08,20.61 8.11,19.45V19.45M20,8.18L10.23,6.1L8.57,13.92V13.95C8,16.63 9.73,19.27 12.42,19.84C15.11,20.41 17.77,18.69 18.34,16L20,8.18M16,16.5C15.37,17.57 14.11,18.16 12.83,17.89C11.56,17.62 10.65,16.57 10.5,15.34L16,16.5M8.47,5.17L4,6.13L5.66,13.94L5.67,13.97C5.82,14.68 6.12,15.32 6.53,15.87C6.43,15.1 6.45,14.3 6.62,13.5L7.05,11.5C6.6,11.42 6.21,11.17 6,10.81C6.06,10.2 6.56,9.66 7.25,9.5C7.33,9.5 7.4,9.5 7.5,9.5L8.28,5.69C8.32,5.5 8.38,5.33 8.47,5.17M15.03,12.23C15.35,11.7 16.03,11.42 16.72,11.57C17.41,11.71 17.91,12.24 18,12.86C17.67,13.38 17,13.66 16.3,13.5C15.61,13.37 15.11,12.84 15.03,12.23M10.15,11.19C10.47,10.66 11.14,10.38 11.83,10.53C12.5,10.67 13.03,11.21 13.11,11.82C12.78,12.34 12.11,12.63 11.42,12.5C10.73,12.33 10.23,11.8 10.15,11.19M11.97,4.43L13.93,4.85L13.77,4.05L11.97,4.43Z",
        "memory": "M21.33,12.91C21.42,14.46 20.71,15.95 19.44,16.86L20.21,18.35C20.44,18.8 20.47,19.33 20.27,19.8C20.08,20.27 19.69,20.64 19.21,20.8L18.42,21.05C18.25,21.11 18.06,21.14 17.88,21.14C17.37,21.14 16.89,20.91 16.56,20.5L14.44,18C13.55,17.85 12.71,17.47 12,16.9C11.5,17.05 11,17.13 10.5,17.13C9.62,17.13 8.74,16.86 8,16.34C7.47,16.5 6.93,16.57 6.38,16.56C5.59,16.57 4.81,16.41 4.08,16.11C2.65,15.47 1.7,14.07 1.65,12.5C1.57,11.78 1.69,11.05 2,10.39C1.71,9.64 1.68,8.82 1.93,8.06C2.3,7.11 3,6.32 3.87,5.82C4.45,4.13 6.08,3 7.87,3.12C9.47,1.62 11.92,1.46 13.7,2.75C14.12,2.64 14.56,2.58 15,2.58C16.36,2.55 17.65,3.15 18.5,4.22C20.54,4.75 22,6.57 22.08,8.69C22.13,9.8 21.83,10.89 21.22,11.82C21.29,12.18 21.33,12.54 21.33,12.91M16.33,11.5C16.9,11.57 17.35,12 17.35,12.57A1,1 0 0,1 16.35,13.57H15.72C15.4,14.47 14.84,15.26 14.1,15.86C14.35,15.95 14.61,16 14.87,16.07C20,16 19.4,12.87 19.4,12.82C19.34,11.39 18.14,10.27 16.71,10.33A1,1 0 0,1 15.71,9.33A1,1 0 0,1 16.71,8.33C17.94,8.36 19.12,8.82 20.04,9.63C20.09,9.34 20.12,9.04 20.12,8.74C20.06,7.5 19.5,6.42 17.25,6.21C16,3.25 12.85,4.89 12.85,5.81V5.81C12.82,6.04 13.06,6.53 13.1,6.56A1,1 0 0,1 14.1,7.56C14.1,8.11 13.65,8.56 13.1,8.56V8.56C12.57,8.54 12.07,8.34 11.67,8C11.19,8.31 10.64,8.5 10.07,8.56V8.56C9.5,8.61 9.03,8.21 9,7.66C8.92,7.1 9.33,6.61 9.88,6.56C10.04,6.54 10.82,6.42 10.82,5.79V5.79C10.82,5.13 11.07,4.5 11.5,4C10.58,3.75 9.59,4.08 8.59,5.29C6.75,5 6,5.25 5.45,7.2C4.5,7.67 4,8 3.78,9C4.86,8.78 5.97,8.87 7,9.25C7.5,9.44 7.78,10 7.59,10.54C7.4,11.06 6.82,11.32 6.3,11.13C5.57,10.81 4.75,10.79 4,11.07C3.68,11.34 3.68,11.9 3.68,12.34C3.68,13.08 4.05,13.77 4.68,14.17C5.21,14.44 5.8,14.58 6.39,14.57C6.24,14.31 6.11,14.04 6,13.76C5.81,13.22 6.1,12.63 6.64,12.44C7.18,12.25 7.77,12.54 7.96,13.08C8.36,14.22 9.38,15 10.58,15.13C11.95,15.06 13.17,14.25 13.77,13C14,11.62 15.11,11.5 16.33,11.5M18.33,18.97L17.71,17.67L17,17.83L18,19.08L18.33,18.97M13.68,10.36C13.7,9.83 13.3,9.38 12.77,9.33C12.06,9.29 11.37,9.53 10.84,10C10.27,10.58 9.97,11.38 10,12.19A1,1 0 0,0 11,13.19C11.57,13.19 12,12.74 12,12.19C12,11.92 12.07,11.65 12.23,11.43C12.35,11.33 12.5,11.28 12.66,11.28C13.21,11.31 13.68,10.9 13.68,10.36Z",
        "learn": "M12,3L1,9L12,15L21,10.09V17H23V9M5,13.18V17.18L12,21L19,17.18V13.18L12,17L5,13.18Z",
        "membership": "M12,1L9,9L1,12L9,15L12,23L15,15L23,12L15,9L12,1Z",
        "account": "M12,4A4,4 0 0,1 16,8A4,4 0 0,1 12,12A4,4 0 0,1 8,8A4,4 0 0,1 12,4M12,14C16.42,14 20,15.79 20,18V20H4V18C4,15.79 7.58,14 12,14Z",
        "admin": "M10,17L6,13L7.41,11.59L10,14.17L16.59,7.58L18,9M12,1L3,5V11C3,16.55 6.84,21.74 12,23C17.16,21.74 21,16.55 21,11V5L12,1Z",
        "dots": "M12,16A2,2 0 0,1 14,18A2,2 0 0,1 12,20A2,2 0 0,1 10,18A2,2 0 0,1 12,16M12,10A2,2 0 0,1 14,12A2,2 0 0,1 12,14A2,2 0 0,1 10,12A2,2 0 0,1 12,10M12,4A2,2 0 0,1 14,6A2,2 0 0,1 12,8A2,2 0 0,1 10,6A2,2 0 0,1 12,4Z",
        "menu": "M3,6H21V8H3V6M3,11H21V13H3V11M3,16H21V18H3V16Z",
    }.items()
}

# ═══════════════════════════════════════════════════════════════
# DOM 輔助函式
# ═══════════════════════════════════════════════════════════════

def el(tag, cls=None, text=None, html=None, **attrs):
    """建立 DOM 元素並回傳。"""
    elem = document.createElement(tag)
    if cls:
        elem.className = cls
    if text:
        elem.textContent = text
    if html:
        elem.innerHTML = html
    for k, v in attrs.items():
        elem.setAttribute(k.replace("_", "-"), str(v))
    return elem


def svg_span(html_str, cls=None):
    """把一段 SVG innerHTML 字串包成一個真正的 DOM 節點再回傳。

    appendChild() 需要的是 Node，不是字串——瀏覽器 DOM API 沒有隱式字串轉
    Node 這種東西，直接把字串塞進 appendChild() 會丟 TypeError。之前幾個
    呼叫點（見下面 _build_action_bar/_build_camera_card/_build_chat_card）
    是直接 `parent.appendChild(ICONS[...].replace(...))`，第一次執行到就
    整個 build_ui() 中斷在那一行，shell 永遠沒被 append 進 #root，畫面上
    只剩下 body 的 CSS 背景——這支函式就是修正這個問題用的。
    """
    return el("span", cls=cls, html=html_str)


def icon_button(icon_key, label, on_click=None, btn_id=None, cls="nav-item", **extra_attrs):
    """建立帶圖示的側邊欄按鈕（導覽項目／頁尾動作共用同一個結構）。"""
    btn = el("button", cls=cls, html=f'{ICONS.get(icon_key, "")}<span>{_escape(label)}</span>')
    if btn_id:
        btn.id = btn_id
    for k, v in extra_attrs.items():
        btn.setAttribute(k.replace("_", "-"), str(v))
    if on_click:
        btn.addEventListener("click", create_proxy(on_click))
    return btn


# ═══════════════════════════════════════════════════════════════
# API 呼叫
# ═══════════════════════════════════════════════════════════════

class ApiError(Exception):
    """後端說明了原因；訊息可以直接顯示給使用者看。"""


def _is_admin():
    return _state["role"] == "admin"


def _why(exc):
    """錯誤原因。使用者版只顯示看得懂、能處理的說明；技術細節留在瀏覽器主控台。"""
    if _is_admin() or isinstance(exc, ApiError):
        return str(exc)
    console.error(str(exc))
    return "Sinco 暫時沒有回應，請稍後再試一次"


async def _api(method, url, body=None):
    opts = {"method": method}
    if body is not None:
        opts["headers"] = {"Content-Type": "application/json"}
        opts["body"] = _json.dumps(body)
    return await _read_api(await window.fetch(url, _js_opts(opts)))


async def _read_api(resp):
    # resp.json() 回傳的是包著 JS 物件的 JsProxy，不是 Python dict——JsProxy 沒有 .get()。
    # .to_py() 遞迴轉成真正的 Python dict/list，呼叫端的 .get()/["key"] 才會如預期運作。
    try:
        data = (await resp.json()).to_py()
    except Exception:
        data = {}  # 反向代理的錯誤頁不是 JSON
    if resp.ok:
        return data
    if resp.status == 401 and _state["role"]:
        window.location.reload()  # 登入過期：重新整理就會回到登入畫面
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, str):
        raise ApiError(detail)
    raise Exception(f"HTTP {resp.status}")


async def api_get(url):
    return await _api("GET", url)


async def api_post(url, body):
    return await _api("POST", url, body)


async def api_patch(url, body):
    return await _api("PATCH", url, body)


async def api_delete(url):
    return await _api("DELETE", url)


def _js_opts(opts):
    # pyodide 呼叫 JS 函式時，Python dict 引數預設會轉成 JS Map，不是一般
    # 的 plain object——fetch() 的 RequestInit 是用 `.method`/`.headers`/
    # `.body` 這種一般物件屬性讀設定，Map 沒有這些屬性，讀不到就靜靜地
    # 全部當沒帶，實際送出的請求永遠是預設的 GET、沒有 body。這裡 explicit
    # 用 to_js(..., dict_converter=Object.fromEntries) 轉成真正的 plain
    # object，fetch() 才吃得到 method/headers/body（連同巢狀的 headers
    # dict 一起遞迴轉換）。之前 api_post()/api_delete() 沒轉、直接把
    # Python dict 傳給 window.fetch()，送出去的其實一直都是 GET
    # ——包括原本 /api/chat 的送出訊息，不是這次新增對話紀錄功能才有的問題。
    return to_js(opts, dict_converter=Object.fromEntries)


# ═══════════════════════════════════════════════════════════════
# 極簡 Markdown → HTML
# ═══════════════════════════════════════════════════════════════

_ESCAPE_MAP = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}


def _escape(s):
    for ch, ent in _ESCAPE_MAP.items():
        s = s.replace(ch, ent)
    return s


def _trim_bare_url(url, before):
    """裸網址後面常緊接標點或包在引號、括號裡；回傳真正屬於網址的部分。"""
    for quote, closing in (("&quot;", "&quot;"), ("&#39;", "&#39;"), ("&lt;", "&gt;")):
        if before.endswith(quote):
            url = url.partition(closing)[0]
    # 維基百科常見 Foo_(bar)：右括號只有多出來的才不算網址。只數一次括號，超長內容也不會卡住。
    end, extra = len(url), url.count(")") - url.count("(")
    while end and (url[end - 1] in ".,:!?*" or (url[end - 1] == ")" and extra > 0)):
        extra -= url[end - 1] == ")"
        end -= 1
    return url[:end]


def _inline(line):
    # 一次辨識程式碼、Markdown 連結與裸網址，先換成佔位字元再套粗體／斜體，最後放回：
    # 產生的 HTML 屬性不會被 Markdown 改寫，**[連結](網址)** 這種外層格式也能正常顯示。
    def _format(text):
        text = _re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: f"<strong>{m[1] or m[2]}</strong>", text)
        return _re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", lambda m: f"<em>{m[1]}</em>", text)

    def _link(url, text):
        return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{text}</a>'

    h = _escape(_re.sub("[\ue000\ue001]", "", line))
    pieces = []

    def _hold(html):
        pieces.append(html)
        return f"\ue000{len(pieces) - 1}\ue001"

    def _replace(match):
        code, label, bracketed, plain, bare = match.groups()
        if code is not None:
            return _hold(f'<code class="md-code-inline">{code}</code>')
        if bare:
            url = _trim_bare_url(bare, h[max(0, match.start() - 6):match.start()])
            return _hold(_link(url, url)) + bare[len(url):]
        # 還原 markdown_label() 的跳脫；轉成 HTML 數字實體，才不會又被當成粗體或斜體。
        label = _re.sub(r"\\([\\\[\]*_`])", lambda m: f"&#{ord(m[1])};", label)
        label = label.replace("&amp;lt;", "&lt;").replace("&amp;gt;", "&gt;")
        return _hold(_link(bracketed or plain, _format(label)))

    # tranning/url_display.py 的中文網址寫成 [標籤](<網址>)，標籤裡的 []*_` 前面有反斜線；
    # 這裡的 h 已經跳脫過，所以角括號長成 &lt; &gt;。標籤限制長度，一長串 [ 才不會拖慢畫面。
    pattern = (r"`([^`]+)`"
               r"|\[((?:\\.|[^\[\]\\\n]){1,500})\]\((?:&lt;(https?://\S+?)&gt;|(https?://(?:\([^\s<>()]*\)|[^\s<>()])+))\)"
               r"|(?<![\w:/])(https?://[^\s<>，。、；：！？（）「」『』【】《》]+)")
    text = _format(_re.sub(pattern, _replace, h))
    return _re.sub("\ue000(\\d+)\ue001", lambda m: pieces[int(m[1])], text)


_TABLE_ROW_RE = _re.compile(r"^\s*\|(.*)\|\s*$")
_TABLE_SEP_CELL_RE = _re.compile(r"^:?-+:?$")


def _split_table_row(line):
    m = _TABLE_ROW_RE.match(line)
    if not m:
        return []
    inner = m.group(1)
    return [cell.strip() for cell in inner.split("|")]


def _is_table_separator(line):
    if not _TABLE_ROW_RE.match(line):
        return False
    cells = _split_table_row(line)
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells)


def _render_table(header, rows):
    thead = "".join(f"<th>{_inline(c)}</th>" for c in header)
    body = []
    for row in rows:
        cells = "".join(f"<td>{_inline(row[i] if i < len(row) else '')}</td>" for i in range(len(header)))
        body.append(f"<tr>{cells}</tr>")
    return (
        '<div class="md-table-wrap"><table class="md-table"><thead><tr>' + thead
        + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def render_markdown(text):
    lines = text.split("\n")
    n_lines = len(lines)
    out = []
    in_code = False
    code_buf = []
    in_list = False

    i = 0
    while i < n_lines:
        line = lines[i]

        if line.strip().startswith("```"):
            if in_code:
                out.append(f'<pre class="md-code-block"><code>{_escape(chr(10).join(code_buf))}</code></pre>')
                code_buf = []
                in_code = False
            else:
                if in_list:
                    out.append("</ul>")
                    in_list = False
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if _TABLE_ROW_RE.match(line) and i + 1 < n_lines and _is_table_separator(lines[i + 1]):
            if in_list:
                out.append("</ul>")
                in_list = False
            header = _split_table_row(line)
            i += 2
            rows = []
            while i < n_lines and _TABLE_ROW_RE.match(lines[i]):
                rows.append(_split_table_row(lines[i]))
                i += 1
            out.append(_render_table(header, rows))
            continue

        # h1~h3 縮到 h3~h5、h4~h6 全部封頂在 h6（HTML 標題最深只到 h6）——
        # data/pairs.json 裡從 md-chat 匯入的真實回覆偶爾會有四級以上標題，
        # 沒有這行封頂，"####" 這種寫法會因為規則式只到 h3 而完全不吃、原封
        # 不動地當成一般段落文字露出來。
        m = _re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if in_list:
                out.append("</ul>")
                in_list = False
            lvl = min(len(m[1]) + 2, 6)
            out.append(f'<h{lvl} class="md-heading">{_inline(m[2])}</h{lvl}>')
            i += 1
            continue

        m = _re.match(r"^\s*[-*+]\s+(.*)", line)
        if m:
            if not in_list:
                out.append('<ul class="md-list">')
                in_list = True
            out.append(f"<li>{_inline(m[1])}</li>")
            i += 1
            continue

        if in_list:
            out.append("</ul>")
            in_list = False

        if line.strip() == "":
            out.append("<br>")
        else:
            out.append(f'<p class="md-p">{_inline(line)}</p>')
        i += 1

    if in_code and code_buf:
        out.append(f'<pre class="md-code-block"><code>{_escape(chr(10).join(code_buf))}</code></pre>')
    if in_list:
        out.append("</ul>")

    return "\n".join(out)


# ═══════════════════════════════════════════════════════════════
# 全域狀態
# ═══════════════════════════════════════════════════════════════
_state = {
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
_dom = {}


# ═══════════════════════════════════════════════════════════════
# 頁面切換與提示
# ═══════════════════════════════════════════════════════════════

def go(page):
    """切換頁面。網址的 # 跟著變，瀏覽器的上一頁／重新整理才會回到同一頁。"""
    _close_mobile_sidebar()
    if page not in _dom["pages"]:
        page = "home"
    if _state["page"] == page:
        return
    leaving, _state["page"] = _state["page"], page
    if leaving == "vision" and _state["stream"]:
        stop_camera()  # 離開影像辨識就關相機，避免鏡頭在看不到的情況下繼續佔用
    if leaving == "chat":
        stop_speaking()  # 停止按鈕在對話頁，離開後就按不到了
    if str(window.location.hash) != f"#{page}" and (leaving or page != "home"):
        window.location.hash = page
    for name, view in _dom["pages"].items():
        view.hidden = name != page
        if name == page:
            _dom["nav"][name].setAttribute("aria-current", "page")
            _dom["nav_marker"].style.transform = f"translateY({_dom['nav'][name].offsetTop}px)"
        else:
            _dom["nav"][name].removeAttribute("aria-current")
    if page == "chat":
        # 隱藏時捲動沒有作用，顯示後才捲到最新一則
        if _dom["chat_empty"] is None:
            _dom["chat_log"].scrollTop = _dom["chat_log"].scrollHeight
        if not window.matchMedia("(hover: none)").matches:
            _dom["chat_input"].focus()
    elif page == "home":
        asyncio.ensure_future(refresh_home())


def _on_hash_change(_event=None):
    go(str(window.location.hash).lstrip("#") or "home")


def toast(text):
    """畫面下方短暫出現的提示。"""
    box = _dom["toast"]
    box.textContent = text
    box.classList.add("is-open")
    window.clearTimeout(_state.get("toast_timer"))
    _state["toast_timer"] = window.setTimeout(_dom["toast_close"], 4000)


def _sync_mood():
    """所有 Sinco 角色的表情：離線睡著、等回答時思考。"""
    mood = ("asleep" if _state["online"] is False
            else "thinking" if _state["thinking"] or _state["online"] is None else "idle")
    orbs = document.querySelectorAll("sinco-orb")
    for i in range(orbs.length):
        orbs.item(i).setAttribute("mood", mood)


# ═══════════════════════════════════════════════════════════════
# 連線狀態
# ═══════════════════════════════════════════════════════════════

async def check_health(quiet=False):
    """quiet：定時檢查用，結果沒變就不讓畫面閃一下「連線中」。"""
    pill, text = _dom["status_pill"], _dom["status_text"]
    if not quiet:
        pill.setAttribute("data-state", "checking")
        text.textContent = "連線中…"
    before = _state["online"]
    try:
        await api_get(HEALTH_URL)
        _state["online"] = True
        pill.setAttribute("data-state", "ok")
        text.textContent = "已連線"
    except Exception as exc:
        _state["online"] = False
        pill.setAttribute("data-state", "down")
        text.textContent = "連不上後端，按一下重試"
        console.error(f"Health check failed: {exc}")
    _sync_mood()
    _render_greeting()
    if _state["online"] and before is not True:
        await refresh_home()
        if before is False and _state["conversation_id"] is None:
            # 開頁時後端還沒啟動：連上之後補做當時失敗的初始化
            asyncio.ensure_future(_load_commands())
            _start_conversations()


# ═══════════════════════════════════════════════════════════════
# 首頁：問候、使用狀況、通知
# ═══════════════════════════════════════════════════════════════

def _render_greeting():
    online = _state["online"]
    hour = window.Date.new().getHours()
    hello = "還沒睡？" if hour < 5 else "早安，" if hour < 11 else "午安，" if hour < 18 else "晚安，"
    _dom["greeting"].textContent = (f"{hello}想做什麼？" if online else "正在叫醒 Sinco…" if online is None else "Sinco 還在睡")
    asleep = "連不上後端。請確認 web/backend/app.py 正在執行。" if _is_admin() else "休息一下，醒來後這裡會自己更新"
    _dom["greeting_hint"].textContent = (asleep if online is False
                                         else "可以直接問，或從下面挑一個功能")
    _dom["home_ask"].hidden = online is False
    _dom["home_retry"].hidden = online is not False
    _dom["home_status"].hidden = online is False


async def refresh_home():
    if _state["online"] and _state["page"] == "home":
        await asyncio.gather(_refresh_usage(), _refresh_notices(), *([_refresh_gpu()] if _is_admin() else []))


def _set_meter(name, label, value, ratio=None):
    meter = _dom["meters"][name]
    meter["label"].textContent = label
    meter["value"].textContent = value
    meter["bar"].hidden = ratio is None
    if ratio is not None:
        meter["fill"].style.transform = f"scaleX({min(max(ratio, 0), 1):.3f})"


async def _refresh_usage():
    try:
        usage = await api_get(USAGE_URL)
    except Exception as exc:
        _set_meter("usage", "對話額度", "查詢失敗" if _is_admin() else "稍後更新")
        console.error(f"usage failed: {exc}")
        return
    used, limit = usage["chars_used"], usage["char_limit"]
    if usage["unlimited"]:
        _set_meter("usage", "對話額度", "管理員無上限")
    else:
        _set_meter("usage", "對話額度", f"還能聊 {max(0, limit - used):,} 字（每 {usage['window_hours']} 小時）",
                   used / limit if limit else 1)


async def _refresh_gpu():
    """顯卡資訊由後端 gpu_info.py 查詢；瀏覽器摸不到主機顯卡。"""
    try:
        gpu = await api_get(GPU_INFO_URL)
    except Exception as exc:
        _set_meter("gpu", "運算裝置", "查詢失敗")
        console.error(f"GPU info check failed: {exc}")
        return
    if not gpu.get("available"):
        _set_meter("gpu", "運算裝置", "目前用 CPU")
        return
    total, used, temp = gpu.get("total_memory_mb"), gpu.get("used_memory_mb") or 0, gpu.get("temperature_c")
    parts = [f"{used / 1024:.1f} / {total / 1024:.1f} GB"] if total else []
    if temp is not None:
        parts.append(f"{temp:.0f}°C")
    _set_meter("gpu", gpu.get("name") or "GPU", " · ".join(parts), used / total if total else None)


def _ago(iso):
    """ISO 時間轉成「幾分鐘前」；看不懂的格式就不顯示。"""
    minutes = (window.Date.now() - window.Date.parse(iso)) / 60000
    if minutes != minutes:
        return ""
    if minutes < 1:
        return "剛剛"
    if minutes < 60:
        return f"{int(minutes)} 分鐘前"
    if minutes < 1440:
        return f"{int(minutes / 60)} 小時前"
    return f"{int(minutes / 1440)} 天前"


def _seen_notices(mark=None):
    """使用者版的已讀時間記在這台裝置上；後端那份已讀是全站共用的，只有管理員能改。"""
    try:
        if mark:
            window.localStorage.setItem("sinco-notices-seen", mark)
        return str(window.localStorage.getItem("sinco-notices-seen") or "")
    except Exception:  # 瀏覽器禁止儲存
        return mark or ""


def _render_notices(notices):
    box = _dom["notices"]
    box.textContent = ""
    _dom["notices_read"].hidden = all(n["read"] for n in notices)
    if not notices:
        box.appendChild(el("p", cls="dim", text="目前沒有通知"))
    for notice in notices[:4]:
        row = el("div", cls="notice" if notice["read"] else "notice is-unread")
        row.appendChild(el("span", text=notice["message"]))
        row.appendChild(el("small", text=_ago(notice["created_at"])))
        box.appendChild(row)


async def _refresh_notices(mark_read=False):
    try:
        if mark_read and _is_admin():
            await api_post(f"{NOTIFY_URL}/mark_all_read", {})
        notices = await api_get(NOTIFY_URL)
        if not _is_admin():
            seen = _seen_notices(notices[0]["created_at"] if mark_read and notices else None)
            notices = [{**notice, "read": notice["created_at"] <= seen} for notice in notices]
        _render_notices(notices)
    except Exception as exc:
        console.error(f"notifications failed: {exc}")
        if mark_read:
            toast(f"沒有標成已讀：{_why(exc)}")


async def ask_from_home(text):
    """從首頁問的是新問題，不接在上一段對話後面；目前對話還是空的就直接用。"""
    if _state.get("chat_busy"):
        toast("Sinco 還在回答上一題，請先等一下")
        return
    _dom["home_input"].value = ""
    go("chat")
    try:
        await _state["conversations_ready"]
        if not text.startswith("/") and (_state["conversation_id"] is None or _dom.get("chat_empty") is None):
            await new_conversation()
    except Exception as exc:
        _dom["chat_input"].value = text
        toast(f"沒有送出：{_why(exc)}")
        return
    await send_chat(text)


async def _refresh_all():
    """定時更新；分頁在背景時不打擾伺服器。"""
    if document.hidden:
        return
    await check_health(quiet=True)
    await refresh_home()


# ═══════════════════════════════════════════════════════════════
# 相機偵測
# ═══════════════════════════════════════════════════════════════

def start_camera():
    video = _dom["video"]
    overlay = _dom["overlay"]
    stage_empty = _dom["stage_empty"]
    toggle_btn = _dom["toggle_btn"]
    results_el = _dom["results"]

    async def _go():
        try:
            # 跟 _js_opts() 同一個坑：pyodide 把 Python dict 轉成 JS Map，
            # getUserMedia() 是用 constraints.video/constraints.audio 這種
            # 一般物件屬性讀設定，Map 沒有這些屬性，讀出來全部是 undefined，
            # 瀏覽器就會丟 "At least one of audio and video must be
            # requested"——不是使用者真的沒開視訊權限，是這個型別轉換問題。
            stream = await window.navigator.mediaDevices.getUserMedia(_js_opts({
                "video": True, "audio": False,
            }))
        except Exception as exc:
            results_el.textContent = f"相機錯誤：{exc}" if _is_admin() else "打不開相機，請確認有允許這個網頁使用相機"
            return

        if _state["page"] != "vision" or _state["stream"]:
            # 等使用者允許相機的期間已經離開這一頁，或按了兩次：這一份不要用
            for track in stream.getTracks():
                track.stop()
            return
        _clear_photo()
        _state["stream"] = stream
        video.srcObject = stream
        await video.play()
        if _state["stream"] is not stream:
            return  # 畫面還沒開始就離開了，stop_camera() 已經收拾好
        overlay.width = video.videoWidth
        overlay.height = video.videoHeight
        stage_empty.style.display = "none"
        _dom["stage"].classList.add("is-live")
        toggle_btn.innerHTML = f'{ICONS["cameraOff"]}<span>關閉相機</span>'
        toggle_btn.classList.add("is-active")
        _dom["snap_btn"].hidden = False
        results_el.textContent = "準備中…"

        _state["ws_retries"] = 0
        _open_detect_socket(_dom["conf_slider"].value)

        # setInterval 是瀏覽器全域，pyscript 沒有把它塞進頂層命名空間，裸寫
        # `setInterval(...)` 會是 NameError；跟下面 stop_camera() 的
        # window.clearInterval(...) 對齊，一律走 window.。callback
        # capture_and_send 是 async function，JS 的 setInterval 直接呼叫
        # 它只會拿到一個「還沒開始跑」的 coroutine（呼叫 async function
        # 本身不會執行函式內容，要交給事件迴圈排程才會真的跑），所以包一層
        # asyncio.ensure_future() 才能讓它真的執行。
        # 這個 lambda 本身也要用 create_proxy() 包起來——傳給 setInterval 的
        # callback 會被重複呼叫很多次（每 500ms 一次），pyodide 只有在函式
        # 呼叫「當下同步結束前」才保證裸 Python callable 轉成的 borrowed
        # proxy 還活著；setInterval() 這個外層呼叫一返回，那個 borrowed
        # proxy 就被銷毀，之後每次計時器真正觸發都會撞上
        # 「This borrowed proxy was automatically destroyed at the end of a
        # function call」——偵測畫面看起來連上了（顯示「偵測中…」），實際上
        # capture_and_send() 從來沒有真的被呼叫過，物件偵測結果永遠不會更新。
        _state["loop_handle"] = window.setInterval(
            create_proxy(lambda: asyncio.ensure_future(capture_and_send())), DETECT_INTERVAL_MS
        )

    # _go() 是 async function：直接呼叫只會產生一個 coroutine 物件、不會
    # 執行任何內容（跟上面 setInterval 的 callback 是同一個道理）。這裡
    # 呼叫 start_camera() 的是同步的 toggle_camera()（再上一層是
    # addEventListener 的同步 lambda），沒有人會去 await 這個 coroutine，
    # 原本寫法會讓「開啟相機」按鈕點了完全沒反應（相機權限視窗都不會跳出來）
    # ——asyncio.ensure_future() 明確把它排進事件迴圈執行。
    asyncio.ensure_future(_go())


def _open_detect_socket(conf):
    """開一條 /ws/detect 連線，相機開著就一直用同一條連線送畫面、收偵測
    結果，取代原本「每一格畫面都重新 fetch 一次 /api/detect」的作法。

    conf 只在連線當下帶一次（見 _detect_ws_url() 的註解），中途拉動信心值
    滑桿不會立即生效，要關掉相機再重開才會用新的值——這是刻意的取捨，
    避免要另外設計一套「同一條連線裡混雜二進位畫面跟文字設定訊息」的協定。
    """
    _state["in_flight"] = False
    ws = WebSocket.new(f"{DETECT_WS_URL}?conf={conf}")
    ws.binaryType = "arraybuffer"

    def _on_open(_evt):
        _state["ws_ready"] = True
        _dom["results"].textContent = "正在看…"

    def _on_message(evt):
        if _state["stream"] is None:
            return  # 相機關掉後才到的結果
        _state["in_flight"] = False
        _state["ws_retries"] = 0
        try:
            data = _json.loads(str(evt.data))
        except Exception as exc:
            console.error(f"detect ws parse error: {exc}")
            return

        import time
        t0 = _state.get("last_send_ts")
        if t0 is not None and _is_admin():
            _dom["latency"].textContent = f"{round(time.time() * 1000 - t0)} ms"

        overlay = _dom["overlay"]
        _draw_detections(data, overlay.getContext("2d"), overlay, _dom["results"])

    def _on_close(_evt):
        if _state["ws"] is not None and _state["ws"] is not ws:
            return  # 已經換成新的連線（例如調整信心值）
        _state["ws_ready"] = False
        _state["ws"] = None
        _state["in_flight"] = False
        if _state["stream"] is None:        # 使用者自己關掉相機
            return
        # 相機還開著但連線斷了（網路不穩、後端重開）：自己接回去，不然畫面會停在舊的框
        _state["ws_retries"] = retries = _state.get("ws_retries", 0) + 1
        if retries > 5:
            _dom["results"].textContent = "連線一直斷掉，請關閉相機再開一次"
            return
        _dom["results"].textContent = "連線中斷，正在重新連線…"
        window.setTimeout(create_once_callable(
            lambda: _open_detect_socket(_dom["conf_slider"].value) if _state["stream"] and _state["ws"] is None else None),
            1000 * retries)

    def _on_error(_evt):
        console.error("detect ws error")
        _dom["results"].textContent = "偵測連線發生錯誤" if _is_admin() else "畫面中斷了，請關閉相機再開一次"

    ws.addEventListener("open", create_proxy(_on_open))
    ws.addEventListener("message", create_proxy(_on_message))
    ws.addEventListener("close", create_proxy(_on_close))
    ws.addEventListener("error", create_proxy(_on_error))

    _state["ws"] = ws
    _state["ws_ready"] = False


def stop_camera():
    handle = _state.get("loop_handle")
    if handle is not None:
        window.clearInterval(handle)
        _state["loop_handle"] = None

    ws = _state.get("ws")
    if ws is not None:
        ws.close()
        _state["ws"] = None
        _state["ws_ready"] = False

    stream = _state.get("stream")
    if stream is not None:
        for track in stream.getTracks():
            track.stop()
        _state["stream"] = None

    _dom["overlay"].getContext("2d").clearRect(0, 0, _dom["overlay"].width, _dom["overlay"].height)
    _dom["stage_empty"].style.display = "flex"
    _dom["stage"].classList.remove("is-live")
    _dom["toggle_btn"].innerHTML = f'{ICONS["camera"]}<span>開啟相機</span>'
    _dom["toggle_btn"].classList.remove("is-active")
    _dom["snap_btn"].hidden = True
    _dom["results"].textContent = ""
    _dom["latency"].textContent = ""


def toggle_camera():
    if _state["stream"]:
        stop_camera()
    else:
        start_camera()


async def _canvas_jpeg(canvas, quality):
    """把 canvas 編成 JPEG Blob。

    toBlob() 是 callback API，要包成 Promise（pyodide 建構 JS 物件用 `.new(...)`）。
    resolve 會在 executor 返回之後才被呼叫，一般借用代理那時已經銷毀，所以用
    create_once_callable() 讓它活到被呼叫一次為止。"""
    from js import Promise

    return await Promise.new(
        lambda resolve, _reject: canvas.toBlob(create_once_callable(resolve), "image/jpeg", quality))


async def snap_photo():
    """把相機目前這一格當成照片辨識：即時偵測求快，只認得 80 種東西，照片認得比較多。"""
    video = _dom["video"]
    if not _state["stream"] or not video.videoWidth:
        return
    canvas = document.createElement("canvas")
    canvas.width, canvas.height = video.videoWidth, video.videoHeight
    canvas.getContext("2d").drawImage(video, 0, 0)
    await open_photo(await _canvas_jpeg(canvas, 0.92))


async def capture_and_send():
    ws = _state.get("ws")
    if ws is None or not _state["ws_ready"] or _state["in_flight"]:
        return
    video = _dom["video"]
    if not video.videoWidth:
        return

    _state["in_flight"] = True
    try:
        cap_canvas = document.createElement("canvas")
        cap_ctx = cap_canvas.getContext("2d")
        scale = CAPTURE_WIDTH / video.videoWidth
        cap_canvas.width = CAPTURE_WIDTH
        cap_canvas.height = round(video.videoHeight * scale)
        cap_ctx.drawImage(video, 0, 0, cap_canvas.width, cap_canvas.height)

        buf = await (await _canvas_jpeg(cap_canvas, 0.7)).arrayBuffer()

        import time
        _state["last_send_ts"] = time.time() * 1000
        ws.send(buf)
    except Exception as exc:
        _state["in_flight"] = False
        _dom["results"].textContent = f"偵測錯誤：{_why(exc)}"


def _draw_detections(data, ctx, overlay, results_el):
    ctx.clearRect(0, 0, overlay.width, overlay.height)
    if data.get("error"):
        results_el.textContent = "讀不出這張圖片，請換一張" if data["error"] == "could not decode image" else data["error"]
        return
    if not data.get("width") or not data.get("height"):
        return

    sx = overlay.width / data["width"]
    sy = overlay.height / data["height"]
    # 照片的畫布比較大，字和框線跟著放大，縮到畫面上才看得清楚。
    size = max(14, round(overlay.width / 55))
    ctx.lineWidth = max(2, size / 7)
    ctx.font = f"600 {size}px system-ui, sans-serif"
    ctx.textBaseline = "top"

    counts = {}
    for det in data.get("detections", []):
        label = det.get("name") or det["label"]
        counts[label] = counts.get(label, 0) + 1
        x1, y1, x2, y2 = det["box"]
        x, y = x1 * sx, y1 * sy
        w, h = (x2 - x1) * sx, (y2 - y1) * sy

        ctx.strokeStyle = "#84c9f2"
        ctx.strokeRect(x, y, w, h)
        tag = f'{label} {det["confidence"] * 100:.0f}%' if _is_admin() else label
        tw = ctx.measureText(tag).width
        top = max(0, y - size - 6)
        ctx.fillStyle = "#84c9f2"
        ctx.fillRect(x, top, tw + 10, size + 6)
        ctx.fillStyle = "#0c1713"
        ctx.fillText(tag, x + 5, top + 3)

    results_el.innerHTML = ""
    for lbl, n in counts.items():
        chip = el("span", cls="chip", html=f'<span class="dot"></span>{_escape(str(lbl))} × {_escape(str(n))}')
        results_el.appendChild(chip)
    if not counts:
        tip = "，或把信心門檻調低再試。" if _is_admin() else "再試。"
        results_el.textContent = (f"沒有認出畫面裡的東西。換一張清楚、主體大一點的照片{tip}"
                                  if _state["photo"] is not None else "沒有偵測到物件")


def _clear_photo():
    _state["photo"] = None
    _state["photo_job"] += 1
    _dom["stage"].classList.remove("has-photo")
    _dom["results"].textContent = ""
    overlay = _dom["overlay"]
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height)
    _dom["stage_empty"].style.display = "flex"


async def open_photo(file):
    """顯示使用者選的、拖進來的或貼上的圖片，並開始辨識。"""
    if not str(file.type).startswith("image/"):
        toast("這不是圖片檔")
        return
    try:
        bitmap = await window.createImageBitmap(file)
    except Exception:
        toast("讀不出這張圖片，請換成 JPG、PNG 或 WebP")
        return
    if _state["stream"]:
        stop_camera()
    _clear_photo()
    job = _state["photo_job"]
    # 縮到 PHOTO_MAX_SIDE 再上傳：辨識模型本來就會縮圖，手機原圖直接傳只是比較慢。
    scale = min(1, PHOTO_MAX_SIDE / max(bitmap.width, bitmap.height))
    photo, overlay = _dom["photo"], _dom["overlay"]
    for canvas in (photo, overlay):
        canvas.width, canvas.height = max(1, round(bitmap.width * scale)), max(1, round(bitmap.height * scale))
    ctx = photo.getContext("2d")
    ctx.fillStyle = "#fff"  # JPEG 沒有透明，去背圖改用白底
    ctx.fillRect(0, 0, photo.width, photo.height)
    ctx.drawImage(bitmap, 0, 0, photo.width, photo.height)
    bitmap.close()
    _dom["stage"].classList.add("has-photo")
    _dom["stage_empty"].style.display = "none"
    blob = await _canvas_jpeg(photo, 0.92)
    if job == _state["photo_job"]:
        _state["photo"] = blob
        await detect_photo()


async def detect_photo():
    _state["photo_job"] += 1
    job, blob, stage = _state["photo_job"], _state["photo"], _dom["stage"]
    form = window.FormData.new()
    form.append("frame", blob, "photo.jpg")
    _dom["results"].textContent = "辨識中…（第一次使用要下載模型，會比較久）" if _is_admin() else "正在看這張照片…"
    stage.classList.add("is-busy")
    try:
        resp = await window.fetch(f"{DETECT_URL}?conf={_dom['conf_slider'].value}", _js_opts({"method": "POST", "body": form}))
        data = await _read_api(resp)
        if job == _state["photo_job"]:
            overlay = _dom["overlay"]
            _draw_detections(data, overlay.getContext("2d"), overlay, _dom["results"])
    except Exception as exc:
        if job == _state["photo_job"]:
            _dom["results"].textContent = f"辨識失敗：{_why(exc)}"
    finally:
        if job == _state["photo_job"] or _state["photo"] is None:
            stage.classList.remove("is-busy")


def _on_conf_change(event):
    """放開滑桿後用新的信心值重新辨識。"""
    if _state["photo"] is not None:
        asyncio.ensure_future(detect_photo())
    elif _state["stream"] and _state["ws"] is not None:
        _state["ws"].close()
        _open_detect_socket(event.target.value)


# ═══════════════════════════════════════════════════════════════
# 對話
# ═══════════════════════════════════════════════════════════════

def _copy_markdown(raw_text, btn):
    """把一則回覆的原始 Markdown 文字（沒經過 render_markdown() 轉成 HTML
    的版本）複製到剪貼簿，按鈕短暫顯示 ✓ 當作回饋。"""
    async def _go():
        try:
            await window.navigator.clipboard.writeText(raw_text)
        except Exception as exc:
            console.error(f"複製 Markdown 失敗：{exc}")
            return
        original_html = btn.innerHTML
        btn.textContent = "✓"
        await asyncio.sleep(1.2)
        btn.innerHTML = original_html
    asyncio.ensure_future(_go())


# ═══════════════════════════════════════════════════════════════
# 把回覆唸出來：後端一次合成一小段，邊播邊準備下一段，不用等整篇合成完才有聲音
# ═══════════════════════════════════════════════════════════════
_SILENCE = "data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA=="
_voice = {"audio": None, "task": None, "ended": None, "unlocked": False, "warned": False}


def _auto_speak():
    """要不要自動唸出新的回覆；沒選過時預設會唸。"""
    try:
        return str(window.localStorage.getItem("sinco-speak") or "1") == "1"
    except Exception:  # 瀏覽器禁止儲存
        return _state["auto_speak"]


def _on_speak_toggle(_event):
    on = not _auto_speak()
    _state["auto_speak"] = on
    try:
        window.localStorage.setItem("sinco-speak", "1" if on else "0")
    except Exception as exc:
        console.error(f"save speak setting failed: {exc}")
    if not on:
        stop_speaking()
    _voice["warned"] = False
    _sync_speak_toggle()


def _sync_speak_toggle():
    on = _auto_speak()
    button = _dom["speak_toggle"]
    button.innerHTML = f'{ICONS["speak" if on else "mute"]}<span>{"唸出回覆" if on else "不唸出聲"}</span>'
    button.setAttribute("aria-pressed", "true" if on else "false")
    button.setAttribute("aria-label", "自動唸出回覆")


def _voice_audio():
    if _voice["audio"] is None:
        audio = document.createElement("audio")

        def _finished(event):
            ended = _voice["ended"]
            if ended and not ended.done():
                ended.set_result(event.type == "ended")

        finished = create_proxy(_finished)
        audio.addEventListener("ended", finished)
        audio.addEventListener("error", finished)
        _voice["audio"] = audio
    return _voice["audio"]


def _unlock_audio(_event=None):
    """手機瀏覽器只准「點擊當下」播放過的播放器出聲；回覆要等幾秒才來，所以先播一段無聲的。"""
    if _voice["unlocked"] or _voice["task"]:
        return
    audio = _voice_audio()
    audio.src = _SILENCE
    playing = audio.play()

    async def _check():
        try:
            await playing
            _voice["unlocked"] = True
        except Exception:
            pass  # 下一次點擊再試

    asyncio.ensure_future(_check())


def stop_speaking():
    task, _voice["task"] = _voice["task"], None
    if task:
        task.cancel()


def speak(text, button, auto=False):
    """唸出一則回覆；正在唸的會先停下來。"""
    stop_speaking()
    if text.strip():
        _voice["task"] = asyncio.ensure_future(_speak(text[:20000], button, auto))


def _mark_speaking(button, on):
    button.classList.toggle("is-speaking", on)
    button.innerHTML = ICONS["stop" if on else "speak"]
    button.title = "停止" if on else "唸出來"
    button.setAttribute("aria-label", button.title)


class NothingToSay(ApiError):
    """整則回覆都是表情符號之類的，沒有字可以唸。"""


async def _fetch_speech(text, part, signal):
    """第 part 段的聲音網址，以及總共有幾段。"""
    resp = await window.fetch(SPEAK_URL, _js_opts({
        "method": "POST", "headers": {"Content-Type": "application/json"},
        "body": _json.dumps({"text": text, "part": part}), "signal": signal}))
    if resp.status == 400:
        raise NothingToSay("這則回覆沒有可以唸的內容")
    if not resp.ok:
        await _read_api(resp)
    return _JsURL.createObjectURL(await resp.blob()), int(resp.headers.get("X-Voice-Parts") or 1)


async def _speak(text, button, auto):
    me = asyncio.current_task()
    audio, abort = _voice_audio(), window.AbortController.new()
    part, url, upcoming = 0, None, asyncio.ensure_future(_fetch_speech(text, 0, abort.signal))
    _mark_speaking(button, True)
    try:
        while upcoming:
            # shield：按停止時只取消這支函式。直接取消還沒結束的瀏覽器請求，Pyodide 會丟 InvalidStateError
            url, total = await asyncio.shield(upcoming)
            part += 1
            upcoming = asyncio.ensure_future(_fetch_speech(text, part, abort.signal)) if part < total else None
            _voice["ended"] = asyncio.get_running_loop().create_future()
            audio.src = url
            try:
                await asyncio.shield(asyncio.ensure_future(audio.play()))
            except Exception as exc:
                console.error(f"play speech failed: {exc}")
                toast("瀏覽器擋住了聲音，按回覆旁的喇叭就能聽")
                return
            if not await _voice["ended"]:
                raise ApiError("聲音播放到一半中斷了")
            _JsURL.revokeObjectURL(url)
            url = None
    except NothingToSay as exc:
        if not auto:
            toast(str(exc))
    except Exception as exc:
        console.error(f"speak failed: {exc}")
        if not (auto and _voice["warned"]):  # 自動唸的時候，同樣的問題不用每則回覆都講一次
            toast(f"沒辦法唸出來：{_why(exc)}")
        _voice["warned"] = _voice["warned"] or auto
    finally:
        abort.abort()
        if upcoming:
            upcoming.add_done_callback(_drop_speech)
        if url:
            audio.pause()
            _JsURL.revokeObjectURL(url)
        _mark_speaking(button, False)
        if _voice["task"] is me:
            _voice["task"] = None


def _drop_speech(future):
    """沒用到的下一段：釋放記憶體；被取消的請求不算錯誤。"""
    if not future.cancelled() and not future.exception():
        _JsURL.revokeObjectURL(future.result()[0])


def _build_message_element(role, content):
    """組出一則訊息的 DOM，結構對齊 default.html 的
    `.message.{role}-message > .message-bubble`（外層負責左右靠齊，
    內層才是真正的氣泡/文字），不是自創的 `.chat-message` 扁平結構。
    `_append_chat()`（送出當下即時附加一則）跟 `_render_messages()`
    （切換對話時整批重繪歷史訊息）共用這支，兩邊的氣泡樣式才不會走鐘。

    助理回覆的原始 Markdown 文字存在 `bubble` 的 `data-raw-md` 屬性上（不是
    直接綁死在複製按鈕的 closure 裡）——`send_chat()` 收到真正的回覆後會
    直接更新這個屬性，複製按鈕的 handler 每次點擊當下才讀取，這樣「先建立
    pending 泡泡、之後才填入真正內容」的情境也能複製到最新文字，不會停留在
    建立當下的 "…" 佔位字。
    """
    wrapper = el("div", cls=f"message {role}-message")
    bubble = el("div", cls="message-bubble")
    if role == "assistant":
        bubble.innerHTML = render_markdown(content)
        bubble.setAttribute("data-raw-md", content)
        wrapper.appendChild(bubble)
        copy_btn = el("button", cls="msg-copy-btn", title="複製", html=ICONS["copy"])
        copy_btn.setAttribute("type", "button")

        def _on_copy(_e, b=bubble, btn=copy_btn):
            _copy_markdown(b.getAttribute("data-raw-md") or "", btn)

        copy_btn.addEventListener("click", create_proxy(_on_copy))
        speak_btn = el("button", cls="msg-copy-btn msg-speak-btn", type="button")
        _mark_speaking(speak_btn, False)

        def _on_speak(_e, b=bubble, btn=speak_btn):
            if btn.classList.contains("is-speaking"):
                stop_speaking()
            elif not b.classList.contains("is-pending"):
                speak(b.getAttribute("data-raw-md") or "", btn)

        speak_btn.addEventListener("click", create_proxy(_on_speak))
        actions = el("div", cls="msg-actions")
        actions.appendChild(speak_btn)
        actions.appendChild(copy_btn)
        wrapper.appendChild(actions)
    else:
        bubble.textContent = content
        wrapper.appendChild(bubble)
    return wrapper, bubble


def _append_chat(role, content, pending=False):
    chat_log = _dom["chat_log"]
    chat_empty = _dom.get("chat_empty")
    if chat_empty is not None:
        chat_empty.remove()
        _dom["chat_empty"] = None

    _dom["chat_panel"].classList.remove("is-empty")
    wrapper, bubble = _build_message_element(role, content)
    if pending:
        bubble.classList.add("is-pending")
    chat_log.appendChild(wrapper)
    chat_log.scrollTop = chat_log.scrollHeight
    return bubble


def _render_messages(messages):
    """切換/新增/清除對話時，整批重繪 chat_log——取代掉目前畫面上顯示的
    那一批訊息，不是附加。"""
    stop_speaking()
    chat_log = _dom["chat_log"]
    chat_log.innerHTML = ""
    _dom["chat_panel"].classList.toggle("is-empty", not bool(messages))
    if not messages:
        empty = _build_chat_empty()
        chat_log.appendChild(empty)
        _dom["chat_empty"] = empty
        return
    _dom["chat_empty"] = None
    for msg in messages:
        wrapper, _bubble = _build_message_element(msg["role"], msg["content"])
        chat_log.appendChild(wrapper)
    chat_log.scrollTop = chat_log.scrollHeight


async def send_chat(text):
    if _state.get("chat_busy"):
        return
    stop_speaking()
    _state["chat_busy"] = True
    _dom["chat_send"].disabled = True
    _dom["input_status"].textContent = "正在處理訊息…"
    _dom["chat_log"].setAttribute("aria-busy", "true")
    try:
        await _send_chat_once(text)
    except Exception as exc:
        _append_chat("assistant", f"訊息未送出：{_why(exc)}")
        _dom["chat_input"].value = text
    finally:
        _state["chat_busy"] = False
        _dom["chat_send"].disabled = False
        _dom["input_status"].textContent = "Enter 送出 · Shift + Enter 換行"
        _dom["chat_log"].setAttribute("aria-busy", "false")


def _append_trace(bubble, trace):
    if not isinstance(trace, (dict, str)) or not trace:
        return
    details = el("details", cls="reply-trace")
    if isinstance(trace, dict) and trace.get("type") == "local_gemma_usage":
        details.appendChild(el("summary", text="查看本輪 Token 用量"))

        def count(key):
            value = trace.get(key)
            return f"{value:,}" if type(value) is int and value >= 0 else "未提供"

        seconds = trace.get("seconds")
        elapsed = f"{seconds:.2f} 秒" if type(seconds) in (int, float) and seconds >= 0 else "未提供"
        speed = trace.get("tokens_per_second")
        rate = f"{speed:.1f} token/s" if type(speed) in (int, float) and speed > 0 else "未提供"
        lines = [
            trace.get("model", "Gemma"),
            f"輸入 Token（含系統提示與保留的前文）：{count('prompt_tokens')}",
            f"輸出 Token（引擎計數）：{count('completion_tokens')}",
            f"總 Token：{count('total_tokens')}",
            f"思考 Token（僅限引擎單獨回報）：{count('reasoning_tokens')}",
            f"本機請求耗時：{elapsed}",
            f"生成速度（引擎回報）：{rate}",
        ]
        details.appendChild(el("pre", text="\n".join(lines)))
    else:
        details.appendChild(el("summary", text="查看回答處理紀錄"))
        details.appendChild(el("pre", text=trace if isinstance(trace, str) else _json.dumps(trace, ensure_ascii=False, indent=2)))
    bubble.parentNode.appendChild(details)


async def _send_chat_once(text):
    text = text.strip()
    if not text:
        return
    _close_command_menu()

    if text.startswith("/"):
        name, _, arg = text[1:].partition(" ")
        name, arg = name.strip().lower(), arg.strip()
        if name in (_FRONTEND_ONLY_COMMANDS if _is_admin() else _PUBLIC_COMMANDS):
            _dom["chat_input"].value = ""
            _dom["chat_input"].style.height = "auto"
            handled, reply = await _run_frontend_command(name, arg)
            if handled:
                if reply is not None:
                    _append_chat("user", text)
                    _append_chat("assistant", reply)
                _dom["chat_input"].focus()
                return

    if _state.get("conversation_id") is None:
        # 保底：正常流程下 _init_conversations() 已經在頁面載入時建好/選好
        # 一筆對話，只有初始化失敗或發生競態時才會落到這裡，避免送出按鈕
        # 因為沒有 conversation_id 而整個沒反應。
        await new_conversation()
    conversation_id = _state.get("conversation_id")

    _dom["chat_input"].value = ""
    _dom["chat_input"].style.height = "auto"
    _dom["chat_send"].disabled = True
    _append_chat("user", text)
    pending = _append_chat("assistant", "…", pending=True)
    _state["thinking"] = True
    _state["pending_reply"] = (conversation_id, pending)
    _sync_mood()

    try:
        data = await api_post(CHAT_URL, {
            "message": text,
            "conversation_id": conversation_id,
            "force_mode": _state["current_model"],
            "persona": _state["persona"],
            "client_timezone": _client_timezone(),
        })
        pending.innerHTML = render_markdown(data["reply"])
        pending.setAttribute("data-raw-md", data["reply"])
        pending.classList.remove("is-pending")
        pending.classList.add("is-fresh")
        _append_trace(pending, data.get("trace"))
        if pending.isConnected:
            _dom["chat_log"].scrollTop = _dom["chat_log"].scrollHeight
        elif _state["conversation_id"] == conversation_id:
            # 等待時切走又切回來，畫面是舊的；重新載入才看得到這則回答
            _state["conversation_id"] = None
            await switch_conversation(conversation_id)
        if _auto_speak() and pending.isConnected and _state["page"] == "chat":
            speak(data["reply"], pending.parentNode.querySelector(".msg-speak-btn"), auto=True)
        await refresh_history_list()
        asyncio.ensure_future(refresh_admin_usage())
    except Exception as exc:
        pending.textContent = f"錯誤：{exc}" if _is_admin() else _why(exc)
        pending.setAttribute("data-raw-md", pending.textContent)
        pending.classList.remove("is-pending")
        if not pending.isConnected:
            toast(f"「{text[:20]}」沒有得到回答：{_why(exc)}")  # 已經切到別的對話，不動那邊的草稿
        elif not _dom["chat_input"].value:
            _dom["chat_input"].value = text
    finally:
        _state["thinking"] = False
        _state["pending_reply"] = None
        _sync_mood()
        _dom["chat_send"].disabled = False
        # 等待時使用者可能已經在別處打字（例如重新命名對話），不搶走焦點
        if document.activeElement == document.body or _dom["chat_panel"].contains(document.activeElement):
            _dom["chat_input"].focus()


# ═══════════════════════════════════════════════════════════════
# 對話紀錄（側邊欄清單，對齊 default.html 的 .history-list/.chat-item，
# 但接了真正的後端存檔——不是寫死的假資料）
# ═══════════════════════════════════════════════════════════════

async def fetch_conversations():
    return await api_get(CONVERSATIONS_URL)


async def refresh_history_list():
    """重新抓一次清單、重繪側邊欄，並把目前對話的標題同步回標題列——
    第一則訊息送出後後端會自動幫對話取標題（見 conversation_store.py 的
    append_message()），這裡是唯一需要把新標題套回畫面的地方。"""
    try:
        conversations = await fetch_conversations()
    except Exception as exc:
        console.error(f"list conversations failed: {exc}")
        return
    _render_history_list(conversations)
    current_id = _state.get("conversation_id")
    for conv in conversations:
        if conv["id"] == current_id:
            _dom["chat_title"].textContent = conv["title"]
            break


async def switch_conversation(conversation_id):
    if _state.get("conversation_id") == conversation_id:
        _close_mobile_sidebar()
        return
    try:
        conv = await api_get(f"{CONVERSATIONS_URL}/{conversation_id}")
    except Exception as exc:
        console.error(f"load conversation failed: {exc}")
        toast(f"打不開這段對話：{_why(exc)}")
        return
    _state["conversation_id"] = conversation_id
    _disarm_clear()  # 確認清除只對按下去的那則對話有效
    _render_messages(conv["messages"])
    waiting = _state["pending_reply"]
    if waiting and waiting[0] == conversation_id and conv["messages"] and conv["messages"][-1]["role"] == "user":
        # 切走再切回來，答案還沒好：把原本等待中的泡泡放回去
        _dom["chat_log"].appendChild(waiting[1].closest(".message"))
        _dom["chat_log"].scrollTop = _dom["chat_log"].scrollHeight
    _close_mobile_sidebar()
    await refresh_history_list()


async def new_conversation():
    conv = await api_post(CONVERSATIONS_URL, {})
    _state["conversation_id"] = conv["id"]
    _disarm_clear()
    _render_messages([])
    _close_mobile_sidebar()
    await refresh_history_list()


async def delete_conversation_item(conversation_id):
    try:
        await api_delete(f"{CONVERSATIONS_URL}/{conversation_id}")
    except Exception as exc:
        console.error(f"delete conversation failed: {exc}")
        toast(f"沒有刪除：{_why(exc)}")
        return
    if _state.get("conversation_id") != conversation_id:
        await refresh_history_list()
        return
    # 刪掉的剛好是目前開著的對話：換去清單裡最新的一筆，清單也空了才
    # 建一筆新的——不能讓畫面停在一個已經不存在的 conversation_id 上。
    _state["conversation_id"] = None
    remaining = await fetch_conversations()
    if remaining:
        await switch_conversation(remaining[0]["id"])
    else:
        await new_conversation()


async def rename_conversation_item(conversation_id, title):
    try:
        await api_patch(f"{CONVERSATIONS_URL}/{conversation_id}", {"title": title})
    except Exception as exc:
        console.error(f"rename conversation failed: {exc}")
        toast(f"沒有改名：{_why(exc)}")
        return
    await refresh_history_list()


def _close_open_menu():
    """關掉目前開著的 chat-item 下拉選單（重新命名／刪除），沒有開著的話
    就什麼都不做——document 層級的關閉監聽器跟每次開新選單前都會呼叫這支，
    所以要能在「本來就沒開」的情況下安全地重複呼叫。"""
    menu = _state.get("open_menu")
    if menu is not None:
        menu.remove()
    _state["open_menu"] = None
    _state["open_menu_id"] = None


def _start_rename(title_el, conversation_id, current_title):
    """把標題 <span> 換成一個輸入框，Enter/失焦送出、Esc 取消。

    `settled` 是為了擋掉「Enter/Esc 換掉輸入框」跟「換掉輸入框造成瀏覽器
    自動觸發 blur」疊在一起的重複送出——兩個事件都可能呼叫到 _finish()，
    沒有這個旗標會在使用者按 Enter 時多打一次沒必要的 rename API。"""
    settled = {"done": False}
    _state["renaming"] = True  # 期間不重繪清單，否則輸入到一半的字會被當成完成
    input_el = el("input", cls="chat-item-rename-input")
    input_el.value = current_title
    input_el.setAttribute("maxlength", "60")
    title_el.replaceWith(input_el)
    input_el.focus()
    input_el.select()

    def _finish(commit):
        if settled["done"]:
            return
        settled["done"] = True
        _state["renaming"] = False
        new_title = input_el.value.strip()
        display_title = new_title if (commit and new_title) else current_title
        restored = el("span", cls="chat-item-title", text=display_title)
        input_el.replaceWith(restored)
        if commit and new_title and new_title != current_title:
            asyncio.ensure_future(rename_conversation_item(conversation_id, new_title))
        else:
            asyncio.ensure_future(refresh_history_list())

    def _on_keydown(e):
        e.stopPropagation()
        if e.isComposing or e.keyCode == 229:
            return  # 注音選字的 Enter 不是送出
        if e.key == "Enter":
            e.preventDefault()
            _finish(True)
        elif e.key == "Escape":
            e.preventDefault()
            _finish(False)

    input_el.addEventListener("keydown", create_proxy(_on_keydown))
    input_el.addEventListener("blur", create_proxy(lambda _e: _finish(True)))
    input_el.addEventListener("click", create_proxy(lambda e: e.stopPropagation()))


def _open_item_menu(item, title_el, conversation_id, current_title, anchor_btn):
    _close_open_menu()

    menu = el("div", cls="chat-item-menu")
    rename_btn = el("button", cls="chat-item-menu-item", html=f'{ICONS["edit"]}<span>重新命名</span>')
    delete_btn = el("button", cls="chat-item-menu-item danger", html=f'{ICONS["clear"]}<span>刪除對話</span>')

    def _on_rename(e):
        e.stopPropagation()
        _close_open_menu()
        _start_rename(title_el, conversation_id, current_title)

    def _on_delete(e):
        e.stopPropagation()
        _close_open_menu()
        asyncio.ensure_future(delete_conversation_item(conversation_id))

    rename_btn.addEventListener("click", create_proxy(_on_rename))
    delete_btn.addEventListener("click", create_proxy(_on_delete))
    menu.appendChild(rename_btn)
    menu.appendChild(delete_btn)

    item.appendChild(menu)
    # 選單釘在被點的「更多選項」按鈕旁邊（貼著側邊欄右緣往右彈出），不是整個
    # 視窗右下角——之前 CSS 寫死 bottom/right 會讓選單跟點的是哪個對話項目
    # 完全無關。position:fixed 不受 .sidebar 的 overflow-y:auto 裁切影響，
    # 所以座標用 getBoundingClientRect() 現算即可。
    rect = anchor_btn.getBoundingClientRect()
    left, top = rect.right + 6, rect.top
    if left + menu.offsetWidth > window.innerWidth - 8:  # 手機右邊放不下，改放在按鈕下方
        left, top = rect.right - menu.offsetWidth, rect.bottom + 6
    menu.style.left = f"{max(8, left)}px"
    menu.style.top = f"{max(8, min(top, window.innerHeight - menu.offsetHeight - 8))}px"
    rename_btn.focus()
    _state["open_menu"] = menu
    _state["open_menu_id"] = conversation_id


def _render_history_list(conversations):
    # 每次重繪都先關掉舊選單——舊選單掛在舊的 DOM 節點上，innerHTML = ""
    # 會把它一起清空，_state 裡的參照卻還留著、後續 _close_open_menu()
    # 會去 remove() 一個早就不在文件裡的節點。
    _close_open_menu()
    if _state.get("renaming"):
        return
    history_list = _dom["history_list"]
    history_list.innerHTML = ""
    if not conversations:
        history_list.appendChild(el("div", cls="history-empty", text="還沒有任何對話"))
        return

    current_id = _state.get("conversation_id")
    for conv in conversations:
        item = el("div", cls="chat-item", data_chat_id=conv["id"], tabindex="0", role="button")
        if conv["id"] == current_id:
            item.classList.add("active")

        item.appendChild(svg_span(ICONS["chat"], cls="chat-item-icon"))
        title_el = el("span", cls="chat-item-title", text=conv["title"])
        item.appendChild(title_el)

        more_btn = el("button", cls="chat-item-more", title="更多選項", html=ICONS["dots"])

        def _make_switch_handler(cid):
            def _handler(_e):
                go("chat")
                asyncio.ensure_future(switch_conversation(cid))
            return _handler

        def _make_more_handler(it, t_el, cid, title, btn):
            def _handler(e):
                e.stopPropagation()
                if _state.get("open_menu_id") == cid:
                    _close_open_menu()
                else:
                    _open_item_menu(it, t_el, cid, title, btn)
            return _handler

        item.addEventListener("click", create_proxy(_make_switch_handler(conv["id"])))
        item.addEventListener("keydown", create_proxy(
            lambda e, row=item: row.click() if e.key == "Enter" and e.target == row else None))
        more_btn.addEventListener(
            "click", create_proxy(_make_more_handler(item, title_el, conv["id"], conv["title"], more_btn))
        )
        item.appendChild(more_btn)

        history_list.appendChild(item)


async def _init_conversations():
    try:
        conversations = await fetch_conversations()
        if conversations:
            await switch_conversation(conversations[0]["id"])
        else:
            await new_conversation()
    except Exception as exc:
        console.error(f"init conversations failed: {exc}")


def _start_conversations():
    _state["conversations_ready"] = asyncio.ensure_future(_init_conversations())


def _on_clear_click(_event):
    """清除會刪掉伺服器上的訊息，所以要按兩次。"""
    button = _dom["clear_btn"]
    if button.classList.contains("is-armed"):
        _disarm_clear()
        asyncio.ensure_future(clear_chat())
        return
    button.classList.add("is-armed")
    button.lastElementChild.textContent = "再按一次清除"
    window.setTimeout(_dom["clear_disarm"], 3000)


def _disarm_clear(*_args):
    _dom["clear_btn"].classList.remove("is-armed")
    _dom["clear_btn"].lastElementChild.textContent = "清除"


async def clear_chat():
    conversation_id = _state.get("conversation_id")
    if conversation_id is None:
        return
    try:
        await api_post(f"{CONVERSATIONS_URL}/{conversation_id}/clear", {})
    except Exception as exc:
        console.error(f"clear conversation failed: {exc}")
        toast(f"沒有清除：{_why(exc)}")
        return
    _render_messages([])
    await refresh_history_list()


# ═══════════════════════════════════════════════════════════════
# 匯出 Markdown（直接讀目前畫面上的 chat_log DOM，不是重新呼叫後端 API——
# 沒登入、conversation_id 是 None 時一樣能匯出當下畫面看到的對話）
# ═══════════════════════════════════════════════════════════════

def _download_text_file(filename, text):
    blob = Blob.new(to_js([text]), _js_opts({"type": "text/markdown;charset=utf-8"}))
    url = _JsURL.createObjectURL(blob)
    anchor = el("a")
    anchor.href = url
    anchor.setAttribute("download", filename)
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    _JsURL.revokeObjectURL(url)


def _build_markdown_from_chat_log():
    """使用者訊息讀 bubble.textContent，助理回覆讀 bubble 的 "data-raw-md"
    屬性（_build_message_element() 設定的原始 Markdown，不是 render_markdown()
    轉出來的 HTML）——這樣匯出的檔案裡程式碼區塊/表格語法才不會被拆散。"""
    chat_log = _dom["chat_log"]
    title = _dom["chat_title"].textContent or "對話"
    lines = [f"# {title}", ""]
    children = chat_log.children
    for i in range(children.length):
        node = children.item(i)
        cls = str(node.className)
        if "user-message" in cls:
            role_label = "使用者"
        elif "assistant-message" in cls:
            role_label = "AI"
        else:
            continue
        bubble = node.querySelector(".message-bubble")
        if bubble is None:
            continue
        raw = bubble.getAttribute("data-raw-md")
        text = raw if raw else str(bubble.textContent)
        lines.append(f"### {role_label}")
        lines.append("")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def export_conversation_markdown():
    chat_log = _dom.get("chat_log")
    if chat_log is None or chat_log.querySelector(".message") is None:
        return
    title = _dom["chat_title"].textContent or "對話"
    _download_text_file(f"{title}.md", _build_markdown_from_chat_log())


# ═══════════════════════════════════════════════════════════════
# 斜線指令——比照 lib/components/cli.py 的指令集（CLAUDE.md「指令規則」）。
# /model、/character、/clear、/chat、/conversations、/help 這幾個不需要模型
# 或伺服器端檔案就能完成，直接在這個分頁裡處理、完全不打 /api/chat：
# /model、/character 只是切換這個分頁自己保存的 _state（跟 CLI 的
# state["force_mode"]／state["persona"] 同一個構想，只是活在瀏覽器分頁裡，
# 之後每則訊息隨 send_chat() 一起送給後端，見下面）；/clear、/chat、
# /conversations 都已經有現成的函式可以直接呼叫。其餘（/open、/preview、
# /memory、/learn、/resume、app/command/*.md 提示詞指令）沒有前端能自己
# 生出來的資料（伺服器端檔案、跨端共用的 session.json），維持送到後端
# （見 web/backend/app.py 的 _run_local_command()）。
# ═══════════════════════════════════════════════════════════════

_FRONTEND_ONLY_COMMANDS = {"model", "character", "clear", "chat", "conversations", "help"}
_PUBLIC_COMMANDS = {"clear", "chat", "help"}


def _model_modes():
    return ((_state.get("commands") or {}).get("model_modes")) or ["auto", "sinco", "code", "nvidia"]


def _model_labels():
    return ((_state.get("commands") or {}).get("model_labels")) or {}


def _character_names():
    return (((_state.get("commands") or {}).get("arg_suggestions")) or {}).get("character") or []


async def _load_commands():
    """開頁就先抓一次 /api/commands，快取進 _state["commands"]——斜線指令
    自動完成（見下面 _cmd_menu_options_for()）跟 /model、/character、/help
    都要用到這份清單，不用每打一個字就打一次 API。"""
    try:
        _state["commands"] = await api_get(COMMANDS_URL)
    except Exception as exc:
        console.error(f"load commands failed: {exc}")


def _set_model(mode):
    _state["current_model"] = mode
    header_model = _dom.get("header_model")
    if header_model:
        header_model.lastElementChild.textContent = mode
    badge = _dom.get("model_badge")
    if badge:
        badge.textContent = mode
    select = _dom.get("model_select")
    if select:
        select.value = mode


def _run_model_command(arg):
    modes = _model_modes()
    labels = _model_labels()
    if not arg:
        current = _state["current_model"]
        options = "\n".join(f"- {m}：{labels.get(m, m)}" for m in modes)
        return f"目前模式：{current}（{labels.get(current, current)}）\n{options}"
    mode = arg.lower()
    if mode not in modes:
        return f"未知模式：{arg}（可用：{'、'.join(modes)}）"
    _set_model(mode)
    return f"已切換模式：{mode}（{labels.get(mode, mode)}）"


def _run_character_command(arg):
    name = arg.strip()
    if not name:
        current = _state["persona"]
        names = _character_names()
        text = f"目前人格：{current}"
        if names:
            text += f"\n可用角色：{'、'.join(names)}（用 /character <名稱> 切換，/character sinco 切回預設）"
        return text
    if name.lower() in ("sinco", "default", "reset"):
        _state["persona"] = "sinco"
        return "已切換回預設人格：sinco"
    names = _character_names()
    matched = next((n for n in names if n.lower() == name.lower()), None) \
        or next((n for n in names if name.lower() in n.lower()), None)
    if matched is None:
        if names:
            return f"找不到角色「{name}」。可用角色：{'、'.join(names)}"
        return f"找不到角色「{name}」。tranning/characters/ 底下還沒有任何角色卡（用 character_model.py --build 建立）。"
    _state["persona"] = matched
    return f"已切換人格：{matched}"


def _run_clear_command():
    """比照 CLI 的 /clear：只清掉目前畫面上顯示的內容，不會動到後端存的
    對話紀錄（跟側邊欄「清除對話」按鈕的 clear_chat() 不是同一件事，那個
    會真的清空/覆寫伺服器端的訊息）。"""
    _render_messages([])
    return None


async def _run_chat_command():
    export_conversation_markdown()
    return "已下載目前對話為 Markdown 檔案。"


async def _run_conversations_command(arg):
    sub, _, rest = arg.partition(" ")
    sub, rest = sub.strip().lower(), rest.strip()

    if sub in ("", "list"):
        conversations = await fetch_conversations()
        if not conversations:
            return "目前沒有任何對話紀錄"
        current_id = _state.get("conversation_id")
        lines = ["目前的對話紀錄（桌面 GUI／CLI／網頁共用）"]
        for conv in conversations:
            mark = "→" if conv["id"] == current_id else " "
            lines.append(f"{mark} [{conv['id']}] {conv['title']}（最後更新於 {conv['updated_at']}）")
        return "\n".join(lines)

    if sub == "new":
        await new_conversation()
        return f"已建立新對話 [{_state['conversation_id']}]"

    if sub == "open":
        if not rest:
            return "用法：/conversations open <id>（從 /conversations list 取得 id）"
        conversations = await fetch_conversations()
        if not any(c["id"] == rest for c in conversations):
            return f"找不到對話 id：{rest}"
        await switch_conversation(rest)
        return None  # switch_conversation() 已經把整批訊息畫出來了，不用再多印一則確認

    return (
        "用法：\n"
        "/conversations             列出所有對話紀錄\n"
        "/conversations new         建立新對話\n"
        "/conversations open <id>   切換到指定對話"
    )


def _run_help_command():
    if not _is_admin():
        return ("直接打字問我就可以，例如天氣、股市、名詞解釋、數學題，或寫一段程式。\n\n"
                "- /clear　清空目前畫面\n- /chat　把這段對話存成檔案\n- /help　顯示這個說明")
    all_commands = (_state.get("commands") or {}).get("commands") or []
    known_backend = {"open", "preview", "memory", "learn", "resume"}
    extra = sorted(set(all_commands) - _FRONTEND_ONLY_COMMANDS - known_backend)
    lines = [
        "內建指令",
        "/help             顯示這個說明",
        "/clear            清除目前畫面上的對話（不會刪除已存的對話紀錄）",
        "/open <路徑>      讀取伺服器上的檔案內容並送給模型",
        "/preview <路徑>   直接把檔案當 markdown 渲染出來看，不會送進模型",
        f"/model <模式>     切換 {'/'.join(_model_modes())}（不帶模式＝查看目前模式）",
        "/character <名稱> 切換角色人格（不帶名稱＝查看目前人格與可選清單）",
        "/memory           編輯持久記憶（list/add/del，輸入 /memory 查看完整用法）",
        "/learn            管理待審核的學習候選（list/approve/reject）",
        "/resume <clear>   還原重開機/關機前記錄下的對話（不帶引數＝重播；clear＝清除紀錄）",
        "/chat             把目前畫面上的對話下載成 Markdown 檔案",
        "/conversations <list|new|open <id>>  多筆對話紀錄，跟桌面 GUI／CLI 共用",
    ]
    if extra:
        lines.append("")
        lines.append("提示詞指令（app/command/*.md）")
        lines.extend(f"/{name}" for name in extra)
    lines.append("")
    lines.append(f"目前人格：{_state['persona']} ｜ 目前模式：{_state['current_model']}")
    return "\n".join(lines)


async def _run_frontend_command(name, arg):
    """name 是前端可以獨立處理的指令就回傳 (True, 回覆文字或 None)，不是
    就回傳 (False, None) 交給 send_chat() 照原本流程打 /api/chat。"""
    if name == "model":
        return True, _run_model_command(arg)
    if name == "character":
        return True, _run_character_command(arg)
    if name == "clear":
        return True, _run_clear_command()
    if name == "chat":
        return True, await _run_chat_command()
    if name == "conversations":
        return True, await _run_conversations_command(arg)
    if name == "help":
        return True, _run_help_command()
    return False, None


# ── 打 "/" 跳出的自動完成選單：Tab／上下鍵操作，跟 lib/components/cli.py 的
#    SlashCommandCompleter、lib/components/command.py 的 CommandPalette 同一
#    套構想（CLAUDE.md「指令規則」#02）──

def _cmd_menu_options_for(text):
    """text 是目前輸入框內容（已確認以 "/" 開頭）。回傳 (kind, options)：
    kind="name" 時 options 是指令名稱候選；kind="arg" 時是引數候選；都沒有
    建議就回傳 (None, [])。"""
    commands = _state.get("commands") or {}
    body = text[1:]
    if " " in body:
        name, _, partial_arg = body.partition(" ")
        options = (commands.get("arg_suggestions") or {}).get(name.strip().lower())
        if not options:
            return None, []
        return "arg", [o for o in options if o.lower().startswith(partial_arg.lower())]
    query = body.lower()
    options = [c for c in (commands.get("commands") or []) if c.lower().startswith(query)]
    return "name", options


def _close_command_menu():
    menu = _dom.get("cmd_menu")
    if menu is not None:
        menu.hidden = True
        menu.innerHTML = ""
    _state["cmd_menu_options"] = []
    _state["cmd_menu_index"] = -1
    _state["cmd_menu_kind"] = None


def _highlight_command_menu_item(index):
    menu = _dom.get("cmd_menu")
    if menu is None:
        return
    children = menu.children
    for i in range(children.length):
        children.item(i).classList.toggle("active", i == index)
    _state["cmd_menu_index"] = index


def _apply_command_menu_selection(index):
    options = _state.get("cmd_menu_options") or []
    if not (0 <= index < len(options)):
        return
    kind = _state.get("cmd_menu_kind")
    option = options[index]
    chat_input = _dom["chat_input"]
    if kind == "name":
        chat_input.value = f"/{option} "
    else:
        name, _, _partial = chat_input.value[1:].partition(" ")
        chat_input.value = f"/{name} {option}"
    chat_input.focus()
    # .value 改完遊標預設留在原位置、不會自動跳到字串結尾，不補這行會讓
    # 使用者接著打字時內容插在字串中間。
    length = len(chat_input.value)
    chat_input.setSelectionRange(length, length)
    if kind == "name":
        # 選完指令名稱只是打完「/指令 」，緊接著再跳一次選單看該指令的引數
        # 建議（例如 /model → 跳出 auto/sinco/code/nvidia）。
        _update_command_menu()
    else:
        # 選完引數已經是一句完整的指令，準備好給使用者直接按 Enter 送出，
        # 不用再跳選單。
        _close_command_menu()


def _make_command_pick_handler(index):
    def _handler(e):
        e.preventDefault()
        _apply_command_menu_selection(index)
    return _handler


def _render_command_menu(kind, options):
    menu = _dom.get("cmd_menu")
    if menu is None:
        return
    menu.innerHTML = ""
    for i, option in enumerate(options):
        item = el("button", cls="chat-item-menu-item cmd-menu-item")
        item.setAttribute("type", "button")
        if kind == "name":
            item.innerHTML = f"<span>/{_escape(str(option))}</span>"
        else:
            item.innerHTML = f'<span>{_escape(str(option))}</span><span class="cmd-menu-hint">引數</span>'
        if i == 0:
            item.classList.add("active")
        # mousedown（不是 click）先攔下：chat_input 的 blur 會在 click 事件
        # 觸發前先關掉選單，用 mousedown + preventDefault 讓輸入框不會先失焦。
        item.addEventListener("mousedown", create_proxy(_make_command_pick_handler(i)))
        menu.appendChild(item)
    menu.hidden = False
    _state["cmd_menu_options"] = options
    _state["cmd_menu_index"] = 0
    _state["cmd_menu_kind"] = kind


def _update_command_menu():
    text = _dom["chat_input"].value
    if not text.startswith("/") or "\n" in text:
        _close_command_menu()
        return
    kind, options = _cmd_menu_options_for(text)
    if not options:
        _close_command_menu()
        return
    _render_command_menu(kind, options)


def _move_command_menu_selection(delta):
    options = _state.get("cmd_menu_options") or []
    if not options:
        return
    index = (_state.get("cmd_menu_index", 0) + delta) % len(options)
    _highlight_command_menu_item(index)


# ═══════════════════════════════════════════════════════════════
# 功能列按鈕處理
# ═══════════════════════════════════════════════════════════════

def _on_model_change(event):
    _set_model(event.target.value)


def _on_character_click():
    """有角色卡就直接跳出清單讓人選，沒有的話說明目前狀態。"""
    go("chat")
    if _character_names():
        _dom["chat_input"].value = "/character "
        _dom["chat_input"].focus()
        _update_command_menu()
    else:
        _append_chat("assistant", _run_character_command(""))


async def _on_memory_click():
    go("chat")
    try:
        data = await api_post(CHAT_URL, {"message": "/memory"})
        _append_chat("assistant", data.get("reply", "記憶功能暫無回覆。"))
    except Exception as exc:
        _append_chat("assistant", f"記憶查詢失敗：{exc}")


async def _on_learn_click():
    go("chat")
    try:
        data = await api_post(CHAT_URL, {"message": "/learn"})
        _append_chat("assistant", data.get("reply", "學習功能需要搭配資料集使用。"))
    except Exception as exc:
        _append_chat("assistant", f"學習功能呼叫失敗：{exc}")


# ═══════════════════════════════════════════════════════════════
# 建構 UI
# ═══════════════════════════════════════════════════════════════

def _client_timezone():
    """只附加裝置時區，無法取得時不影響聊天。"""
    try:
        return str(window.Intl.DateTimeFormat.new().resolvedOptions().timeZone)
    except Exception:
        return None


def _build_sidebar():
    """左側邊欄：品牌、頁面導覽、對話紀錄、工具、連線狀態。"""
    aside = el("aside", cls="sidebar")

    brand = el("div", cls="sidebar-brand")
    brand.appendChild(el("sinco-orb", mood="thinking"))
    brand.appendChild(el("h1", text="Sinco"))
    aside.appendChild(brand)

    # ── 導覽：前三項是頁面（目前頁面後面有一塊會滑動的底色），後兩項是彈窗 ──
    nav = el("nav", cls="nav-section", aria_label="主要功能")
    marker = el("div", cls="nav-marker")
    nav.appendChild(marker)
    _dom["nav_marker"], _dom["nav"] = marker, {}
    for page, label, icon in (("home", "首頁", "home"), ("chat", "對話", "chat"), ("vision", "影像辨識", "vision")):
        _dom["nav"][page] = icon_button(icon, label, on_click=lambda _e, name=page: go(name))
        nav.appendChild(_dom["nav"][page])
    nav.appendChild(icon_button("settings", "設定", on_click=lambda _: toggle_settings_modal(), btn_id="settingsBtn"))
    if _is_admin():
        nav.appendChild(icon_button("admin", "管理員", on_click=lambda _: toggle_admin_modal(), btn_id="adminBtn"))
    aside.appendChild(nav)

    # ── 對話紀錄（conversation_store.py 的真實存檔） ──
    history_section = el("div", cls="history-section")

    async def _new_chat():
        go("chat")
        try:
            await new_conversation()
        except Exception as exc:
            toast(f"無法新增對話：{_why(exc)}")

    history_section.appendChild(icon_button(
        "plus", "新對話", on_click=lambda _: asyncio.ensure_future(_new_chat()), cls="btn-gel", btn_id="btnNewChat"))
    history_section.appendChild(el("span", cls="section-label", text="最近的對話"))
    history_list = el("div", cls="history-list", id="historyList")
    history_list.addEventListener("scroll", create_proxy(lambda _e: _close_open_menu()))
    _dom["history_list"] = history_list
    history_section.appendChild(history_list)
    aside.appendChild(history_section)

    # ── 使用量小工具：只有管理員登入且開啟顯示時才會出現（見 _apply_admin_gui()） ──
    usage_widget = el("button", cls="usage-widget", id="usageWidget", type="button", title="開啟管理員介面")
    usage_widget.hidden = True
    usage_widget.addEventListener("click", create_proxy(lambda _: toggle_admin_modal()))
    _dom["usage_widget"] = usage_widget

    tools = el("details", cls="tools-section")
    tools.appendChild(el("summary", text="工具與個人化"))
    for icon, label, action, btn_id in (
        ("character", "角色", _on_character_click, None),
        ("memory", "記憶", lambda: asyncio.ensure_future(_on_memory_click()), None),
        ("learn", "學習", lambda: asyncio.ensure_future(_on_learn_click()), None),
        ("membership", "會員訂閱", toggle_membership_modal, None),
        ("bell", "發送通知", toggle_notify_composer, "notifyComposerBtn"),
    ):
        tools.appendChild(icon_button(icon, label, on_click=lambda _e, run=action: run(), btn_id=btn_id))

    footer = el("div", cls="sidebar-footer")
    if _is_admin():
        footer.appendChild(tools)
        footer.appendChild(usage_widget)
    else:
        footer.appendChild(icon_button("account", _state["name"], on_click=lambda _: toggle_settings_modal(), btn_id="accountBtn",
                                       title="我的帳號"))
    pill = el("button", cls="status-pill", id="statusPill", type="button", title="點一下重新檢查連線", data_state="checking")
    pill.appendChild(el("span", cls="status-dot"))
    status_text = el("span", id="statusText", text="連線中…", role="status")
    pill.appendChild(status_text)
    pill.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(check_health())))
    _dom["status_pill"], _dom["status_text"] = pill, status_text
    if _is_admin():
        footer.appendChild(pill)
    credit = el("div", cls="sidebar-credit", text="© Author: Roy Zeng · ")
    credit.appendChild(el("a", text="IP Geolocation by DB-IP", href="https://db-ip.com", target="_blank", rel="noopener noreferrer"))
    footer.appendChild(credit)
    aside.appendChild(footer)

    return aside


def _set_box(box, is_open, focus=None):
    """開關彈窗。開著時後面的畫面不能操作，鍵盤也不會跑到後面；關閉後回到原本的按鈕。"""
    if is_open:
        _state["box_opener"] = document.activeElement
    box.classList.toggle("is-open", is_open)
    _dom["shell"].inert = is_open
    if is_open:
        (focus or box.querySelector(".overlay-close")).focus()
    elif _state.get("box_opener"):
        _state["box_opener"].focus()


def _close_on_backdrop(box):
    """點在遮罩背景（不是點在面板內容）就關閉。"""
    def _handler(e):
        if e.target == box:
            _set_box(box, False)
    return _handler


def _toggle_box(box, focus=None):
    _set_box(box, not box.classList.contains("is-open"), focus)


def toggle_settings_modal():
    _toggle_box(_dom["settings_modal"], _dom["model_select"] if _is_admin() else None)


def toggle_notify_composer():
    _toggle_box(_dom["notify_composer"], _dom["notify_composer_input"])


def _render_paypal_button():
    """實際畫出 PayPal 按鈕——只做一次，重複開關彈窗不會重複 render。"""
    if _state.get("paypal_rendered"):
        return
    _state["paypal_rendered"] = True

    def _create_subscription(_data, actions):
        return actions.subscription.create(to_js(
            {"plan_id": PAYPAL_PLAN_ID}, dict_converter=Object.fromEntries
        ))

    def _on_approve(data, _actions):
        window.alert(str(data.subscriptionID))

    opts = to_js({
        "style": {"shape": "pill", "color": "gold", "layout": "vertical", "label": "subscribe"},
        "createSubscription": create_proxy(_create_subscription),
        "onApprove": create_proxy(_on_approve),
    }, dict_converter=Object.fromEntries)
    window.paypal.Buttons(opts).render(f"#{PAYPAL_CONTAINER_ID}")


def _load_paypal_sdk():
    """PayPal SDK 不在 index.html 裡預先載入，第一次打開會員彈窗才動態插入
    <script> 標籤——沒訂閱功能的人完全不會多載這段第三方 JS。"""
    if _state.get("paypal_sdk_loading"):
        return
    _state["paypal_sdk_loading"] = True
    script = document.createElement("script")
    script.src = f"https://www.paypal.com/sdk/js?client-id={PAYPAL_CLIENT_ID}&vault=true&intent=subscription"
    script.setAttribute("data-sdk-integration-source", "button-factory")
    script.addEventListener("load", create_proxy(lambda _evt: _render_paypal_button()))
    document.head.appendChild(script)


def toggle_membership_modal():
    box = _dom["membership_modal"]
    _toggle_box(box)
    if not box.classList.contains("is-open"):
        return
    if window.paypal:
        _render_paypal_button()
    else:
        _load_paypal_sdk()


async def _send_notification():
    text_input = _dom["notify_composer_input"]
    status = _dom["notify_composer_status"]
    text = text_input.value.strip()
    if not text:
        return
    send_btn = _dom["notify_composer_send"]
    send_btn.disabled = True
    try:
        await api_post(NOTIFY_URL, {"message": text})
        text_input.value = ""
        status.textContent = "已發送"
    except Exception as exc:
        status.textContent = f"發送失敗：{exc}"
    finally:
        send_btn.disabled = False


def _build_tile(tint, icon, title, note, on_click):
    tile = el("button", cls=f"tile tile-{tint} rise", type="button", html=ICONS[icon])
    tile.appendChild(svg_span(ICONS["open"], cls="tile-corner"))
    tile.appendChild(el("strong", text=title))
    tile.appendChild(el("span", cls="dim", text=note))
    tile.addEventListener("click", create_proxy(lambda _: on_click()))
    return tile


def _build_meter(name):
    row = el("div", cls="meter")
    label, value = el("span"), el("span", cls="dim")
    bar, fill = el("div", cls="meter-bar"), el("i")
    bar.hidden = True
    bar.appendChild(fill)
    for node in (label, value, bar):
        row.appendChild(node)
    _dom["meters"][name] = {"label": label, "value": value, "bar": bar, "fill": fill}
    return row


def _build_home_page():
    """首頁：問候與輸入框、功能方塊、使用狀況與通知；排版跟電腦版 HomeView 一致。"""
    page = el("section", cls="page home-page", aria_label="首頁")

    hero = el("div", cls="hero")
    intro = el("div", cls="hero-text rise")
    _dom["greeting"] = el("h2", text="正在叫醒 Sinco…")
    _dom["greeting_hint"] = el("p", cls="dim")
    intro.appendChild(_dom["greeting"])
    intro.appendChild(_dom["greeting_hint"])

    form = el("form", cls="ask-box", id="homeForm")
    field = el("input", id="homeInput", type="text", placeholder="直接問 Sinco…", aria_label="直接問 Sinco", autocomplete="off")
    form.appendChild(field)
    form.appendChild(el("button", cls="btn-send", type="submit", aria_label="送出", html=ICONS["send"]))

    def _on_submit(event):
        event.preventDefault()
        text = field.value.strip()
        if text:
            asyncio.ensure_future(ask_from_home(text))

    form.addEventListener("submit", create_proxy(_on_submit))
    intro.appendChild(form)
    retry = icon_button("refresh", "重新連線" if _is_admin() else "再試一次", on_click=lambda _: asyncio.ensure_future(check_health()), cls="btn-gel")
    retry.hidden = True
    intro.appendChild(retry)
    _dom.update(home_ask=form, home_input=field, home_retry=retry)
    hero.appendChild(intro)
    hero.appendChild(el("sinco-orb", mood="thinking"))
    page.appendChild(hero)

    tiles = el("div", cls="tiles")
    tiles.appendChild(_build_tile("mint", "chat", "對話", "問問題、聊天、寫程式", lambda: go("chat")))
    tiles.appendChild(_build_tile("amber", "vision", "影像辨識", "拖一張圖進來，或打開相機", lambda: go("vision")))
    if _is_admin():
        tiles.appendChild(_build_tile("sky", "memory", "記憶", "看看 Sinco 記得你什麼", lambda: asyncio.ensure_future(_on_memory_click())))
        tiles.appendChild(_build_tile("coral", "character", "角色", "換一個人格聊天", _on_character_click))
    page.appendChild(tiles)

    status = el("div", cls="home-status")
    usage = el("section", cls="card rise")
    usage.appendChild(el("h3", text="使用狀況"))
    _dom["meters"] = {}
    usage.appendChild(_build_meter("usage"))
    gpu_meter = _build_meter("gpu")
    if _is_admin():
        usage.appendChild(gpu_meter)
    _set_meter("usage", "對話額度", "查詢中…")
    _set_meter("gpu", "運算裝置", "查詢中…")
    status.appendChild(usage)
    notices = el("section", cls="card rise")
    head = el("div", cls="card-head")
    head.appendChild(el("h3", text="通知"))
    read = el("button", cls="btn-soft", type="button", text="全部已讀")
    read.hidden = True
    read.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(_refresh_notices(mark_read=True))))
    head.appendChild(read)
    notices.appendChild(head)
    notice_list = el("div", cls="notices")
    notices.appendChild(notice_list)
    status.appendChild(notices)
    page.appendChild(status)
    _dom.update(notices=notice_list, notices_read=read, home_status=status)
    return page


def _build_vision_page():
    """影像辨識：照片（選檔、拖放、貼上）走 POST /api/detect，相機走 /ws/detect 即時串流。"""
    page = el("section", cls="page vision-page", aria_label="影像辨識")
    head = el("div", cls="page-head rise")
    head.appendChild(el("h2", text="影像辨識"))
    head.appendChild(el("p", cls="dim", text="拖一張圖進來、按 Ctrl+V 貼上、選一個檔案，或打開相機"))
    page.appendChild(head)

    grid = el("div", cls="vision-grid rise")
    stage = el("div", id="stage")
    video = el("video", id="video", autoplay="", playsinline="", muted="")
    overlay = el("canvas", id="overlay")
    stage_empty = el("div", cls="stage-empty", id="stageEmpty", html=ICONS["image"])
    stage_empty.appendChild(el("strong", text="把圖片放到這裡"))
    for node in (video, el("canvas", id="photo"), overlay, stage_empty):
        stage.appendChild(node)
    grid.appendChild(stage)

    side = el("div", cls="vision-side")
    picker = el("input", id="photoFile", type="file", accept="image/*")
    picker.hidden = True

    def _on_pick(_event):
        file = picker.files.item(0)
        if file is not None:
            asyncio.ensure_future(open_photo(file))
        picker.value = ""  # 清掉才能重選同一個檔案

    picker.addEventListener("change", create_proxy(_on_pick))
    side.appendChild(picker)
    side.appendChild(icon_button("image", "選擇圖片", on_click=lambda _: picker.click(), cls="btn-gel"))
    toggle_btn = icon_button("camera", "開啟相機", on_click=lambda _: toggle_camera(), cls="btn-soft", btn_id="toggleBtn")
    side.appendChild(toggle_btn)
    snap_btn = icon_button("image", "拍下來仔細辨識", on_click=lambda _: asyncio.ensure_future(snap_photo()), cls="btn-soft",
                           btn_id="snapBtn")
    snap_btn.hidden = True
    side.appendChild(snap_btn)

    slider = el("input", id="confSlider", type="range", min="0.1", max="0.9", step="0.05", value="0.25" if _is_admin() else "0.35")
    conf_val = el("span", cls="val", text="0.25")
    slider.addEventListener("input", create_proxy(lambda e: setattr(conf_val, "textContent", e.target.value)))
    slider.addEventListener("change", create_proxy(_on_conf_change))
    conf_row = el("label", cls="slider-field")
    conf_row.appendChild(el("span", text="信心門檻"))
    conf_row.appendChild(slider)
    conf_row.appendChild(conf_val)
    if _is_admin():  # 使用者版用固定門檻，不用自己調
        side.appendChild(conf_row)

    result_head = el("div", cls="card-head")
    result_head.appendChild(el("h3", text="辨識結果"))
    latency = el("span", cls="dim", id="latency")
    result_head.appendChild(latency)
    side.appendChild(result_head)
    results = el("div", id="results", aria_live="polite")
    side.appendChild(results)
    grid.appendChild(side)
    page.appendChild(grid)

    def _on_drag(event):
        event.preventDefault()  # 沒擋掉的話，瀏覽器會直接打開那張圖、離開這個頁面
        stage.classList.toggle("is-drop", event.type == "dragover")

    def _on_drop(event):
        _on_drag(event)
        file = event.dataTransfer.files.item(0) if event.dataTransfer else None
        if file is not None:
            asyncio.ensure_future(open_photo(file))

    page.addEventListener("dragover", create_proxy(_on_drag))
    page.addEventListener("dragleave", create_proxy(_on_drag))
    page.addEventListener("drop", create_proxy(_on_drop))

    def _on_paste(event):
        files = event.clipboardData.files if event.clipboardData else None
        if _state["page"] == "vision" and files is not None and files.length:
            event.preventDefault()
            asyncio.ensure_future(open_photo(files.item(0)))

    document.addEventListener("paste", create_proxy(_on_paste))
    _dom.update(stage=stage, video=video, overlay=overlay, stage_empty=stage_empty, toggle_btn=toggle_btn, snap_btn=snap_btn,
                photo=stage.querySelector("#photo"), results=results, latency=latency, conf_slider=slider)
    return page


def _account_form(fields, submit, on_submit, danger=False):
    """一組欄位加一個送出鈕；失敗的原因顯示在按鈕下面。"""
    form, inputs = el("form", cls="settings-field"), []
    for label, options in fields:
        wrap = el("label", cls="account-field")
        wrap.appendChild(el("span", cls="section-label", text=label))
        field = el("input", cls="admin-input", **options)
        wrap.appendChild(field)
        form.appendChild(wrap)
        inputs.append(field)
    button = el("button", cls="btn-soft is-armed" if danger else "btn-gel", type="submit", text=submit)
    status = el("p", cls="admin-status", role="status")
    form.appendChild(button)
    form.appendChild(status)

    async def _run():
        button.disabled = True
        status.classList.remove("is-error")
        status.textContent = "請稍候…"
        try:
            status.textContent = await on_submit(*(field.value for field in inputs)) or ""
        except Exception as exc:
            status.textContent = _why(exc)
            status.classList.add("is-error")
        finally:
            button.disabled = False

    def _on_submit(event):
        event.preventDefault()
        if not button.disabled:
            asyncio.ensure_future(_run())

    form.addEventListener("submit", create_proxy(_on_submit))
    return form, inputs


def _password_field(label, autocomplete):
    return label, {"type": "password", "autocomplete": autocomplete, "maxlength": "256", "required": ""}


async def _logout():
    try:
        await api_post(f"{ACCOUNT_URL}/logout", {})
    except Exception as exc:
        toast(f"沒有登出：{_why(exc)}")
        return
    window.location.reload()


def _build_account_section():
    """使用者版設定裡的「我的帳號」：登出、改密碼、刪除帳號。"""
    section = el("div", cls="settings-field")
    section.appendChild(el("span", cls="section-label", text="我的帳號"))
    row = el("div", cls="card-head")
    row.appendChild(el("strong", cls="account-name", text=_state["name"]))
    row.appendChild(icon_button("account", "登出", on_click=lambda _: asyncio.ensure_future(_logout()), cls="btn-soft", btn_id="logoutBtn", type="button"))
    section.appendChild(row)

    async def _change(old, new):
        await api_post(f"{ACCOUNT_URL}/password", {"password": old, "new_password": new})
        for field in change_inputs:
            field.value = ""
        return "已更換密碼，其他裝置要重新登入"

    async def _delete(password):
        await api_post(f"{ACCOUNT_URL}/delete", {"password": password})
        window.location.reload()

    change, change_inputs = _account_form([_password_field("目前的密碼", "current-password"), _password_field("新密碼（至少 8 個字）", "new-password")],
                                          "更換密碼", _change)
    delete, _inputs = _account_form([_password_field("輸入密碼確認", "current-password")], "永久刪除我的帳號", _delete, danger=True)
    delete.prepend(el("p", cls="usage-note", text="帳號和所有對話都會刪除，不能復原。"))
    for title, form in (("更換密碼", change), ("刪除帳號", delete)):
        box = el("details", cls="account-more")
        box.appendChild(el("summary", text=title))
        box.appendChild(form)
        section.appendChild(box)
    return section


def _build_settings_modal():
    """設定彈窗：模型與動態效果。"""
    box = el("div", cls="box", id="settingsModal")

    panel = el("div", cls="overlay-panel")

    head = el("div", cls="overlay-head")
    head.appendChild(svg_span(ICONS["settings"]))
    ht = el("div")
    ht.appendChild(el("h2", text="設定"))
    ht.appendChild(el("p", text="模型與動態效果" if _is_admin() else "帳號與動態效果"))
    head.appendChild(ht)
    close_btn = el("button", cls="overlay-close", title="關閉", html=ICONS["close"])
    close_btn.addEventListener("click", create_proxy(lambda _: toggle_settings_modal()))
    head.appendChild(close_btn)
    panel.appendChild(head)

    body = el("div", cls="overlay-body")

    model_section = el("div", cls="settings-field")
    model_section.appendChild(el("span", cls="section-label", text="模型"))
    model_wrap = el("div", cls="model-select")
    model_wrap.appendChild(svg_span(ICONS["model"]))
    select = el("select", id="modelSelect")
    for val in _model_modes():
        opt = el("option", value=val, text=val)
        if val == _state["current_model"]:
            opt.selected = True
        select.appendChild(opt)
    select.addEventListener("change", create_proxy(_on_model_change))
    model_wrap.appendChild(select)
    _dom["model_select"] = select
    badge = el("span", cls="model-badge", id="modelBadge", text=_state["current_model"])
    model_wrap.appendChild(badge)
    _dom["model_badge"] = badge
    model_section.appendChild(model_wrap)
    body.appendChild(model_section if _is_admin() else _build_account_section())

    motion_section = el("div", cls="settings-field")
    motion_section.appendChild(el("span", cls="section-label", text="動態效果"))
    motion_label = el("label", cls="admin-check")
    calm = el("input", id="calmToggle", type="checkbox")
    calm.checked = document.documentElement.classList.contains("calm")

    def _on_calm(event):
        on = bool(event.target.checked)
        document.documentElement.classList.toggle("calm", on)
        try:
            window.localStorage.setItem("sinco-calm", "1" if on else "0")
        except Exception as exc:  # 瀏覽器禁止儲存時，只在這次生效
            console.error(f"save motion setting failed: {exc}")

    calm.addEventListener("change", create_proxy(_on_calm))
    motion_label.appendChild(calm)
    motion_label.appendChild(el("span", text="減少動態效果（角色停止動作，比較省電）"))
    motion_section.appendChild(motion_label)
    body.appendChild(motion_section)

    panel.appendChild(body)
    box.appendChild(panel)
    box.addEventListener("click", create_proxy(_close_on_backdrop(box)))

    _dom["settings_modal"] = box
    return box


def _build_notify_composer_modal():
    """發送通知彈窗：輸入訊息後 POST /api/notifications，使用者端
    python.py 的通知面板會輪詢到並顯示（見該檔案 _build_notify_panel()）。
    """
    box = el("div", cls="box", id="notifyComposerBox")

    panel = el("div", cls="overlay-panel")

    head = el("div", cls="overlay-head")
    head.appendChild(svg_span(ICONS["bell"]))
    ht = el("div")
    ht.appendChild(el("h2", text="發送通知"))
    ht.appendChild(el("p", text="訊息會顯示在使用者前端的通知面板"))
    head.appendChild(ht)
    close_btn = el("button", cls="overlay-close", title="關閉", html=ICONS["close"])
    close_btn.addEventListener("click", create_proxy(lambda _: toggle_notify_composer()))
    head.appendChild(close_btn)
    panel.appendChild(head)

    body = el("div", cls="overlay-body")

    field = el("div", cls="settings-field")
    text_input = el("textarea", cls="notify-composer-input", id="notifyComposerInput")
    text_input.setAttribute("rows", "3")
    text_input.setAttribute("placeholder", "輸入要發送的通知內容…")
    _dom["notify_composer_input"] = text_input
    field.appendChild(text_input)
    body.appendChild(field)

    send_btn = el("button", cls="btn-gel", text="發送")
    send_btn.setAttribute("type", "button")
    send_btn.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(_send_notification())))
    _dom["notify_composer_send"] = send_btn
    body.appendChild(send_btn)

    status = el("span", cls="notify-composer-status")
    _dom["notify_composer_status"] = status
    body.appendChild(status)

    panel.appendChild(body)
    box.appendChild(panel)
    box.addEventListener("click", create_proxy(_close_on_backdrop(box)))

    _dom["notify_composer"] = box
    return box


def _build_membership_modal():
    """會員訂閱彈窗：只放 PayPal 訂閱按鈕，不接後端——目前範圍只是「放上去
    顯示」，onApprove 之後要不要驗證訂閱/解鎖用量上限是後續另一個任務。"""
    box = el("div", cls="box", id="membershipModal")

    panel = el("div", cls="overlay-panel")

    head = el("div", cls="overlay-head")
    head.appendChild(svg_span(ICONS["membership"]))
    ht = el("div")
    ht.appendChild(el("h2", text="會員訂閱"))
    ht.appendChild(el("p", text="訂閱 AI 會員方案"))
    head.appendChild(ht)
    close_btn = el("button", cls="overlay-close", title="關閉", html=ICONS["close"])
    close_btn.addEventListener("click", create_proxy(lambda _: toggle_membership_modal()))
    head.appendChild(close_btn)
    panel.appendChild(head)

    body = el("div", cls="overlay-body")
    body.appendChild(el("div", id=PAYPAL_CONTAINER_ID))
    panel.appendChild(body)
    box.appendChild(panel)
    box.addEventListener("click", create_proxy(_close_on_backdrop(box)))

    _dom["membership_modal"] = box
    return box


# ═══════════════════════════════════════════════════════════════
# 管理員：自訂背景與使用量顯示
#
# 權限由後端 web/backend/admin_gui.py 判斷（HttpOnly cookie），這裡只負責畫面；
# 登入走共用的登入畫面（見 _build_login()）。背景只套用在管理員自己登入的瀏覽器，其他人看到的介面不變。
# ═══════════════════════════════════════════════════════════════
ADMIN_USAGE_INTERVAL_MS = 60000
ADMIN_COLORS = (
    ("墨綠", "#151918"), ("深藍", "#141c2b"), ("深紫", "#211a2e"),
    ("酒紅", "#2b181c"), ("咖啡", "#2a211a"), ("純黑", "#000000"),
)


class AdminLoginRequired(Exception):
    """登入過期或尚未登入。"""


async def _admin_api(method, path, body=None, raw=None):
    opts = {"method": method}
    if raw is not None:
        opts["body"] = raw
    elif body is not None:
        opts["headers"] = {"Content-Type": "application/json"}
        opts["body"] = _json.dumps(body)
    resp = await window.fetch(f"{ADMIN_URL}/{path}", _js_opts(opts))
    try:
        data = (await resp.json()).to_py()
    except Exception:
        data = {}  # 反向代理的錯誤頁不是 JSON
    if resp.ok:
        return data
    detail = data.get("detail") if isinstance(data, dict) else None
    message = detail if isinstance(detail, str) else f"HTTP {resp.status}"
    if resp.status == 401:
        raise AdminLoginRequired(message)
    raise Exception(message)


def _admin_status(text, error=False):
    status = _dom["admin_status"]
    status.textContent = text
    status.classList.toggle("is-error", error)


def _admin_background_css(gui):
    """回傳 .main 的 inline background；空字串代表回到 style.css 的預設背景。"""
    if gui["background"] == "color":
        return gui["color"]
    if gui["background"] == "image":
        shade = f"rgba(0,0,0,{gui['dim'] / 100})"
        url = f"{ADMIN_URL}/background?v={gui['image_version']}"
        return f'linear-gradient({shade},{shade}), url("{url}") center / cover no-repeat'
    return ""


def _apply_admin_gui(gui):
    """把設定反映到背景、使用量小工具與彈窗裡的控制項；gui=None 代表未登入。"""
    _state["admin_gui"] = gui
    logged_in = gui is not None
    _dom["admin_panel"].hidden = not logged_in
    if logged_in and "username" in gui:
        _dom["admin_account"].textContent = (
            f"目前帳號：{gui['username']}" if gui["username"]
            else "還沒有設定帳號，目前只用密碼登入。請在後端電腦執行：python web/backend/admin_gui.py --set-username")
    _dom["usage_widget"].hidden = not (logged_in and gui["show_usage"])
    _dom["main"].style.background = _admin_background_css(gui) if logged_in else ""
    if not logged_in:
        # 登出後不把使用量資料留在頁面上。
        _dom["usage_widget"].textContent = ""
        _dom["admin_usage"].textContent = ""
        return
    has_image = gui["image_version"] > 0
    for mode, button in _dom["admin_modes"].items():
        button.setAttribute("aria-pressed", str(mode == gui["background"]).lower())
    _dom["admin_color_row"].hidden = gui["background"] != "color"
    _dom["admin_image_row"].hidden = gui["background"] != "image"
    _dom["admin_remove_image"].hidden = not has_image
    _dom["admin_color"].value = gui["color"]
    for color, button in _dom["admin_swatches"].items():
        button.setAttribute("aria-pressed", str(color == gui["color"].lower()).lower())
    _dom["admin_dim"].value = str(gui["dim"])
    _dom["admin_dim_value"].textContent = f"{gui['dim']}%"
    _dom["admin_show_usage"].checked = gui["show_usage"]


async def _admin_run(action, done=""):
    """執行一個管理操作（依序，不重疊）；失敗時顯示原因，並把畫面還原成伺服器上的設定。"""
    lock = _state.setdefault("admin_lock", asyncio.Lock())
    async with lock:
        _admin_status("處理中…")
        try:
            gui = await action()
            _apply_admin_gui(gui)
            _admin_status(done)
        except AdminLoginRequired as exc:
            _apply_admin_gui(None)
            _admin_status(str(exc), error=True)
            window.location.reload()
            return
        except Exception as exc:
            _apply_admin_gui(_state.get("admin_gui"))
            _admin_status(f"失敗：{exc}", error=True)
            return
    if gui is not None:
        await refresh_admin_usage()
    await refresh_home()  # 登入、登出會改變首頁顯示的額度


def _admin_save(**changes):
    async def _action():
        # 在輪到自己執行時才取目前設定，連續操作不會用舊值蓋掉前一個變更。
        current = _state["admin_gui"]
        if current is None:
            raise AdminLoginRequired("需要管理員登入")
        body = {key: current[key] for key in ("background", "color", "dim", "show_usage")}
        return await _admin_api("PUT", "gui", {**body, **changes})

    asyncio.ensure_future(_admin_run(_action, "已儲存"))


def _admin_choose_mode(mode):
    gui = _state.get("admin_gui")
    if gui is None:
        return
    if mode == "image" and not gui["image_version"]:
        _dom["admin_file"].click()  # 還沒有圖片，直接請使用者選一張
        return
    _admin_save(background=mode)


def _on_admin_file(event):
    file = event.target.files.item(0)
    if file is None:
        return

    async def _action():
        try:
            return await _admin_api("PUT", "background", raw=file)
        finally:
            _dom["admin_file"].value = ""  # 清掉才能重選同一個檔案

    asyncio.ensure_future(_admin_run(_action, "已更換背景圖片"))


def _on_admin_dim_input(event):
    """拖動時只在本機預覽，放開才儲存。"""
    gui = _state.get("admin_gui")
    if gui is None:
        return
    dim = int(event.target.value)
    _dom["admin_dim_value"].textContent = f"{dim}%"
    _dom["main"].style.background = _admin_background_css({**gui, "dim": dim})


async def _load_admin_gui():
    session = await _admin_api("GET", "session")
    return {**await _admin_api("GET", "gui"), "username": session.get("username")}


async def _init_admin():
    try:
        _apply_admin_gui(await _load_admin_gui())
        await refresh_admin_usage()
    except Exception as exc:
        console.error(f"admin init failed: {exc}")


async def refresh_admin_usage():
    if _state.get("admin_gui") is None:
        return
    try:
        usage = await _admin_api("GET", "usage")
    except AdminLoginRequired as exc:
        _apply_admin_gui(None)
        _admin_status(str(exc), error=True)
        window.location.reload()
        return
    except Exception as exc:
        console.error(f"admin usage failed: {exc}")
        return
    if _state.get("admin_gui") is not None:  # 等待期間可能已登出
        _render_admin_usage(usage)


def _render_admin_usage(usage):
    widget = _dom["usage_widget"]
    widget.textContent = ""
    widget.appendChild(el("span", text=f"{usage['window_hours']} 小時使用量"))
    widget.appendChild(el("strong", text=f"{usage['total_chars']:,} 字"))
    widget.appendChild(el("span", text=f"{usage['total_requests']:,} 次對話"))

    box = _dom["admin_usage"]
    box.textContent = ""
    tiles = el("div", cls="usage-tiles")
    for label, value in (
        ("總字數", usage["total_chars"]), ("對話次數", usage["total_requests"]), ("使用者", len(usage["clients"])),
    ):
        tile = el("div", cls="usage-tile")
        tile.appendChild(el("span", text=label))
        tile.appendChild(el("strong", text=f"{value:,}"))
        tiles.appendChild(tile)
    box.appendChild(tiles)
    box.appendChild(el("p", cls="usage-note",
                       text=f"管理員：無上限。一般使用者上限：{usage['window_hours']} 小時 {usage['char_limit']:,} 字"))
    if not usage["clients"]:
        box.appendChild(el("p", cls="usage-note", text=f"最近 {usage['window_hours']} 小時沒有使用紀錄"))
        return

    # 每小時字數：單一數列，不需要圖例；滑過或用鍵盤聚焦會顯示該小時數字。
    hours = usage["hours"]
    peak = max(hours)
    readout = el("div", cls="usage-note", text=f"每小時字數（最高 {peak:,} 字）", aria_live="polite")
    chart = el("div", cls="usage-chart")
    for index, chars in enumerate(hours):
        ago = len(hours) - 1 - index
        label = f"{'最近 1 小時' if ago == 0 else f'{ago}～{ago + 1} 小時前'}：{chars:,} 字"
        column = el("div", cls="usage-column", role="img", tabindex="0", aria_label=label)
        bar = el("i")
        bar.style.height = f"{chars / peak * 100 if peak else 0:.1f}%"
        column.appendChild(bar)

        def _show(_e, text=label):
            readout.textContent = text

        proxy = create_proxy(_show)
        _state.setdefault("admin_proxies", []).append(proxy)
        column.addEventListener("pointerenter", proxy)
        column.addEventListener("focus", proxy)
        chart.appendChild(column)
    # 每次重畫都會換掉長條，舊的 callback 要釋放，頁面開整天才不會一直累積。
    for proxy in _state["admin_proxies"][:-len(hours)]:
        proxy.destroy()
    del _state["admin_proxies"][:-len(hours)]
    box.appendChild(readout)
    box.appendChild(chart)
    axis = el("div", cls="usage-axis")
    axis.appendChild(el("span", text=f"{len(hours)} 小時前"))
    axis.appendChild(el("span", text="現在"))
    box.appendChild(axis)

    wrap = el("div", cls="usage-table-wrap")
    table = el("table", cls="usage-table")
    head = el("tr")
    for text in ("使用者", "字數", "次數", "占上限"):
        head.appendChild(el("th", text=text, scope="col"))
    table.appendChild(head)
    for client in usage["clients"]:
        row = el("tr")
        share = "無上限" if client["unlimited"] else f"{client['chars'] / usage['char_limit'] * 100:.0f}%"
        for text in (client["name"], f"{client['chars']:,}", f"{client['requests']:,}", share):
            row.appendChild(el("td", text=text))
        table.appendChild(row)
    wrap.appendChild(table)
    box.appendChild(wrap)


def toggle_admin_modal():
    box = _dom["admin_modal"]
    _toggle_box(box)
    if box.classList.contains("is-open"):
        asyncio.ensure_future(refresh_admin_usage())


def _build_admin_background():
    section = el("div", cls="settings-field")
    section.appendChild(el("span", cls="section-label", text="背景"))

    modes = el("div", cls="admin-row", role="group", aria_label="背景類型")
    _dom["admin_modes"] = {}
    for mode, label in (("default", "預設"), ("color", "純色"), ("image", "圖片")):
        button = el("button", cls="btn-soft admin-choice", type="button", text=label, data_mode=mode)
        button.addEventListener("click", create_proxy(lambda _e, value=mode: _admin_choose_mode(value)))
        _dom["admin_modes"][mode] = button
        modes.appendChild(button)
    section.appendChild(modes)

    color_row = el("div", cls="admin-row")
    _dom["admin_swatches"] = {}
    for name, color in ADMIN_COLORS:
        swatch = el("button", cls="admin-swatch", type="button", title=name, aria_label=name)
        swatch.style.background = color
        swatch.addEventListener("click", create_proxy(lambda _e, value=color: _admin_save(color=value)))
        _dom["admin_swatches"][color] = swatch
        color_row.appendChild(swatch)
    picker = el("input", id="adminColor", type="color", title="自訂顏色", aria_label="自訂顏色")
    picker.addEventListener("change", create_proxy(lambda e: _admin_save(color=str(e.target.value))))
    color_row.appendChild(picker)
    _dom["admin_color"] = picker
    _dom["admin_color_row"] = color_row
    section.appendChild(color_row)

    image_row = el("div", cls="admin-image-options")
    dim_row = el("div", cls="slider-field")
    dim_row.appendChild(el("label", text="遮罩深度", **{"for": "adminDim"}))
    dim = el("input", id="adminDim", type="range", min="60", max="95", step="5")
    dim.addEventListener("input", create_proxy(_on_admin_dim_input))
    dim.addEventListener("change", create_proxy(lambda e: _admin_save(dim=int(e.target.value))))
    dim_row.appendChild(dim)
    dim_value = el("span", cls="val")
    dim_row.appendChild(dim_value)
    image_row.appendChild(dim_row)
    buttons = el("div", cls="admin-row")
    change = el("button", cls="btn-soft", type="button", text="更換圖片")
    change.addEventListener("click", create_proxy(lambda _e: _dom["admin_file"].click()))
    buttons.appendChild(change)
    remove = el("button", cls="btn-soft", type="button", text="移除圖片")
    remove.addEventListener("click", create_proxy(lambda _e: asyncio.ensure_future(
        _admin_run(lambda: _admin_api("DELETE", "background"), "已移除背景圖片"))))
    buttons.appendChild(remove)
    image_row.appendChild(buttons)
    section.appendChild(image_row)
    _dom.update(admin_dim=dim, admin_dim_value=dim_value, admin_image_row=image_row, admin_remove_image=remove)

    file_input = el("input", id="adminFile", type="file", accept="image/jpeg,image/png,image/webp")
    file_input.hidden = True
    file_input.addEventListener("change", create_proxy(_on_admin_file))
    section.appendChild(file_input)
    _dom["admin_file"] = file_input
    return section


def _build_admin_modal():
    """管理員彈窗：改背景、看使用量、登出。"""
    box = el("div", cls="box", id="adminModal")
    panel = el("div", cls="overlay-panel", role="dialog", aria_modal="true", aria_label="管理員")

    head = el("div", cls="overlay-head")
    head.appendChild(svg_span(ICONS["admin"]))
    title = el("div")
    title.appendChild(el("h2", text="管理員"))
    title.appendChild(el("p", text="自訂背景與使用量，只有管理員看得到"))
    head.appendChild(title)
    close_btn = el("button", cls="overlay-close", type="button", title="關閉", aria_label="關閉", html=ICONS["close"])
    close_btn.addEventListener("click", create_proxy(lambda _: toggle_admin_modal()))
    head.appendChild(close_btn)
    panel.appendChild(head)

    body = el("div", cls="overlay-body")
    content = el("div")
    content.appendChild(_build_admin_background())
    usage_section = el("div", cls="settings-field")
    usage_section.appendChild(el("span", cls="section-label", text="使用量"))
    toggle_label = el("label", cls="admin-check")
    show_usage = el("input", id="adminShowUsage", type="checkbox")
    show_usage.addEventListener("change", create_proxy(lambda e: _admin_save(show_usage=bool(e.target.checked))))
    toggle_label.appendChild(show_usage)
    toggle_label.appendChild(el("span", text="在側邊欄顯示使用量"))
    usage_section.appendChild(toggle_label)
    usage_box = el("div", id="adminUsage")
    usage_section.appendChild(usage_box)
    content.appendChild(usage_section)
    account = el("p", cls="usage-note", id="adminAccount")
    content.appendChild(account)
    logout = el("button", cls="btn-soft admin-logout", type="button", text="登出")
    logout.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(_logout())))
    content.appendChild(logout)
    content.hidden = True
    body.appendChild(content)

    status = el("p", cls="admin-status", role="status")
    body.appendChild(status)
    panel.appendChild(body)
    box.appendChild(panel)
    box.addEventListener("click", create_proxy(_close_on_backdrop(box)))
    _dom.update(admin_modal=box, admin_panel=content, admin_status=status, admin_account=account,
                admin_show_usage=show_usage, admin_usage=usage_box)
    return box


def _build_chat_empty():
    empty = el("div", cls="chat-empty", id="chatEmpty")
    # 切到新對話時 Sinco 的狀態可能正在變，直接沿用側邊欄那一顆的表情
    logo = document.querySelector(".sidebar-brand sinco-orb")
    empty.appendChild(el("sinco-orb", mood=logo.getAttribute("mood") if logo else "thinking"))
    empty.appendChild(el("h2", text="從哪裡開始？"))
    prompts = el("div", cls="starter-prompts")
    for question in ("你懂得股票投資嗎？", "什麼是交叉熵損失？", "名詞解釋什麼是 RAG"):
        button = el("button", cls="btn-soft", type="button", text=question)

        def _choose(_e, value=question):
            _dom["chat_input"].value = value
            _dom["chat_input"].focus()

        button.addEventListener("click", create_proxy(_choose))
        prompts.appendChild(button)
    empty.appendChild(prompts)
    return empty


def _sync_sidebar_accessibility(_e=None):
    mobile = window.matchMedia("(max-width: 760px)").matches
    classes = _dom["shell"].classList
    expanded = classes.contains("sidebar-open") if mobile else not classes.contains("sidebar-collapsed")
    _dom["sidebar_toggle"].setAttribute("aria-expanded", str(expanded).lower())


def _close_mobile_sidebar(_e=None):
    _dom["shell"].classList.remove("sidebar-open")
    _sync_sidebar_accessibility()


def _toggle_sidebar(_e=None):
    mobile = window.matchMedia("(max-width: 760px)").matches
    state = "sidebar-open" if mobile else "sidebar-collapsed"
    active = not _dom["shell"].classList.contains(state)
    _dom["shell"].classList.toggle(state, active)
    _sync_sidebar_accessibility()


def _build_chat_card():
    """對話頁：標題與動作、訊息、輸入框。"""
    panel = el("section", cls="page chat-panel is-empty", aria_label="對話")
    _dom["chat_panel"] = panel

    header = el("header", cls="chat-header")
    _dom["chat_title"] = el("h2", text="對話")
    header.appendChild(_dom["chat_title"])
    clear_btn = icon_button("clear", "清除", on_click=_on_clear_click, cls="btn-soft", btn_id="clearChatBtn",
                            type="button", title="清除這則對話的所有訊息")
    _dom["clear_btn"], _dom["clear_disarm"] = clear_btn, create_proxy(_disarm_clear)
    header.appendChild(clear_btn)
    header.appendChild(icon_button("download", "匯出", on_click=lambda _: export_conversation_markdown(), cls="btn-soft",
                                   btn_id="exportMdBtn", type="button", title="匯出成 Markdown 檔案", aria_label="匯出 Markdown"))
    panel.appendChild(header)

    workspace = el("div", cls="chat-workspace")
    panel.appendChild(workspace)
    chat_log = el("div", cls="chat-messages", id="chatLog")
    chat_log.setAttribute("role", "log")
    chat_log.setAttribute("aria-label", "對話訊息")
    chat_log.setAttribute("aria-live", "polite")
    chat_empty = _build_chat_empty()
    chat_log.appendChild(chat_empty)
    _dom["chat_log"] = chat_log
    _dom["chat_empty"] = chat_empty
    workspace.appendChild(chat_log)

    footer = el("footer", cls="chat-input-container")

    # 斜線指令自動完成選單，貼在輸入框正上方（CSS 見 .cmd-menu），預設隱藏
    # ——跟 lib/components/cli.py 的 SlashCommandCompleter 同一套構想，見上面
    # 「斜線指令」那個區塊的 _update_command_menu() 等函式。
    cmd_menu = el("div", cls="chat-item-menu cmd-menu", id="cmdMenu")
    cmd_menu.hidden = True
    _dom["cmd_menu"] = cmd_menu
    footer.appendChild(cmd_menu)

    form = el("form", id="chatForm")

    chat_input = el("textarea", id="chatInput")
    chat_input.setAttribute("placeholder", "問 Sinco，或輸入 / 看指令" if _is_admin() else "問 Sinco 任何問題")
    chat_input.setAttribute("rows", "1")
    chat_input.setAttribute("aria-label", "輸入訊息")
    _dom["chat_input"] = chat_input

    def _autosize(_evt=None):
        # textarea 高度要先重置成 auto 才能讓 scrollHeight 反映「內容縮短
        # 後」該有的高度，不然只會單調往上長、刪字時高度不會跟著縮回去。
        chat_input.style.height = "auto"
        chat_input.style.height = f"{min(chat_input.scrollHeight, 160)}px"
        _update_command_menu()

    def _submit_current():
        text = chat_input.value.strip()
        if text:
            asyncio.ensure_future(send_chat(text))

    def _on_keydown(e):
        if e.isComposing or e.keyCode == 229:
            return
        menu_open = not cmd_menu.hidden
        if menu_open:
            if e.key == "ArrowDown":
                e.preventDefault()
                _move_command_menu_selection(1)
                return
            if e.key == "ArrowUp":
                e.preventDefault()
                _move_command_menu_selection(-1)
                return
            if e.key in ("Tab", "Enter") and not e.shiftKey:
                e.preventDefault()
                _apply_command_menu_selection(_state.get("cmd_menu_index", 0))
                return
            if e.key == "Escape":
                e.preventDefault()
                _close_command_menu()
                return
        # Enter 送出、Shift+Enter 換行，對齊 default.html 輸入框的提示文字；
        # 換行是 textarea 預設行為，只有「送出」這個情境需要攔截。
        if e.key == "Enter" and not e.shiftKey:
            e.preventDefault()
            _submit_current()

    def _on_blur(_e):
        # 延遲關閉：選單項目的選取是掛在 mousedown（見 _render_command_menu()
        # 的說明），這裡照理不會搶在它前面關掉選單，多留一點緩衝純粹保險。
        async def _delayed_close():
            await asyncio.sleep(0.15)
            if not chat_input.matches(":focus"):  # 這段時間又點回輸入框就不關
                _close_command_menu()
        asyncio.ensure_future(_delayed_close())

    chat_input.addEventListener("input", create_proxy(_autosize))
    chat_input.addEventListener("keydown", create_proxy(_on_keydown))
    chat_input.addEventListener("blur", create_proxy(_on_blur))
    form.appendChild(chat_input)

    input_footer = el("div", cls="input-footer")

    model_entry = icon_button("model", _state["current_model"], on_click=lambda _: toggle_settings_modal(),
                              cls="btn-soft", btn_id="headerModelBtn", type="button", title="選擇模型")
    _dom["header_model"] = model_entry
    if _is_admin():
        input_footer.appendChild(model_entry)

    _dom["speak_toggle"] = icon_button("speak", "唸出回覆", on_click=_on_speak_toggle, cls="btn-soft", btn_id="speakToggle",
                                       type="button", title="有新的回覆時自動唸出來")
    _sync_speak_toggle()
    input_footer.appendChild(_dom["speak_toggle"])

    send_btn = el("button", cls="btn-send", id="chatSend", html=ICONS["send"])
    send_btn.setAttribute("type", "submit")
    send_btn.setAttribute("aria-label", "送出訊息")
    _dom["chat_send"] = send_btn
    input_footer.appendChild(send_btn)
    form.appendChild(input_footer)

    # 用同步 handler 呼叫 e.preventDefault()（事件觸發當下就要同步呼叫），
    # 實際的非同步工作交給 asyncio.ensure_future() 明確排程——跟這個檔案
    # 其餘事件處理的寫法一致，不依賴「傳一個 async function 給
    # addEventListener 會被自動排程」這種容易因 pyodide 版本而異的隱式行為。
    def _on_submit(e):
        e.preventDefault()
        _submit_current()

    form.addEventListener("submit", create_proxy(_on_submit))
    footer.appendChild(form)
    status = el("div", cls="input-status", id="inputStatus", text="Enter 送出 · Shift + Enter 換行", role="status")
    _dom["input_status"] = status
    footer.appendChild(status)
    footer.appendChild(el("small", cls="welcome-note", text="Sinco 的回答可能有誤，請核對重要資訊與來源。"))
    workspace.appendChild(footer)

    return panel


def build_ui():
    root = document.getElementById("root")
    root.innerHTML = ""

    shell = el("div", cls="app-shell")
    _dom["shell"] = shell
    sidebar = _build_sidebar()
    sidebar.id = "sidebar"
    shell.appendChild(sidebar)
    backdrop = el("button", cls="sidebar-backdrop", type="button", aria_label="關閉功能選單")
    backdrop.addEventListener("click", create_proxy(_close_mobile_sidebar))

    def _on_escape(event):
        if event.key != "Escape":
            return
        _close_open_menu()
        opened = document.querySelector(".box.is-open")
        if opened:
            _set_box(opened, False)
        else:
            _close_mobile_sidebar()

    document.addEventListener("keydown", create_proxy(_on_escape))
    shell.appendChild(backdrop)

    main = el("main", cls="main")
    _dom["main"] = main
    menu_btn = el("button", cls="sidebar-toggle", id="sidebarToggle", html=ICONS["menu"], type="button",
                  aria_label="展開或收合功能選單", aria_controls="sidebar")
    menu_btn.addEventListener("click", create_proxy(_toggle_sidebar))
    _dom["sidebar_toggle"] = menu_btn
    main.appendChild(menu_btn)
    _dom["pages"] = {"home": _build_home_page(), "chat": _build_chat_card(), "vision": _build_vision_page()}
    for page in _dom["pages"].values():
        page.hidden = True
        main.appendChild(page)
    shell.appendChild(main)

    root.appendChild(shell)
    window.matchMedia("(max-width: 760px)").addEventListener("change", create_proxy(_sync_sidebar_accessibility))
    _sync_sidebar_accessibility()
    root.appendChild(_build_settings_modal())
    if _is_admin():
        root.appendChild(_build_notify_composer_modal())
        root.appendChild(_build_membership_modal())
        root.appendChild(_build_admin_modal())

    toast_box = el("div", cls="toast", role="status")
    _dom["toast"] = toast_box
    _dom["toast_close"] = create_proxy(lambda *_: toast_box.classList.remove("is-open"))
    root.appendChild(toast_box)

    _render_greeting()
    _on_hash_change()
    window.addEventListener("hashchange", create_proxy(_on_hash_change))


# ═══════════════════════════════════════════════════════════════
# 登入與啟動
# ═══════════════════════════════════════════════════════════════

def _build_login(register=False, name=""):
    """登入／註冊畫面。管理員也從這裡登入，登入後看到哪一版由後端決定。"""
    root = document.getElementById("root")
    root.innerHTML = ""
    page = el("main", cls="boot-screen login-screen")
    page.appendChild(el("sinco-orb", mood="idle"))
    page.appendChild(el("h1", text="Sinco"))
    page.appendChild(el("p", text="建立帳號，開始和 Sinco 聊天" if register else "登入後繼續和 Sinco 聊天"))

    async def _enter(username, password):
        _state["name"] = username
        await api_post(f"{ACCOUNT_URL}/{'register' if register else 'login'}", {"username": username, "password": password})
        window.location.reload()
        return "登入成功"

    form, inputs = _account_form(
        [("帳號", {"type": "text", "id": "loginName", "autocomplete": "username", "autocapitalize": "none", "spellcheck": "false", "maxlength": "64"}),
         _password_field("密碼（至少 8 個字）" if register else "密碼", "new-password" if register else "current-password")],
        "建立帳號" if register else "登入", _enter)
    form.classList.add("card")
    inputs[0].value = name
    page.appendChild(form)
    switch = el("button", cls="btn-soft", type="button", id="loginSwitch", text="已經有帳號，直接登入" if register else "還沒有帳號？建立一個")
    switch.addEventListener("click", create_proxy(lambda _: _build_login(not register, inputs[0].value)))
    page.appendChild(switch)
    root.appendChild(page)
    inputs[0].focus()


async def _boot():
    """先問後端這個人是誰，再決定要畫登入畫面、使用者版還是管理員版。"""
    while True:
        try:
            session = await api_get(f"{ACCOUNT_URL}/session")
            break
        except Exception as exc:
            console.error(f"session failed: {exc}")
            title = document.querySelector(".boot-screen strong")
            note = document.querySelector(".boot-screen p")
            title.textContent, note.textContent = "Sinco 還在睡", "休息一下，醒來後這裡會自己更新"
            document.querySelector(".boot-screen sinco-orb").setAttribute("mood", "asleep")
            await asyncio.sleep(5)
    _state.update(role=session["role"], name=session["name"] or "")
    if not _state["role"]:
        _build_login()
        return
    build_ui()
    document.addEventListener("click", create_proxy(lambda _e: _close_open_menu()))
    for event in ("click", "keydown"):
        document.addEventListener(event, create_proxy(_unlock_audio))
    asyncio.ensure_future(_load_commands())
    _start_conversations()
    asyncio.ensure_future(check_health())
    if _is_admin():
        asyncio.ensure_future(_init_admin())
        window.setInterval(create_proxy(lambda: asyncio.ensure_future(refresh_admin_usage())), ADMIN_USAGE_INTERVAL_MS)
    window.setInterval(create_proxy(lambda: asyncio.ensure_future(_refresh_all())), REFRESH_INTERVAL_MS)


asyncio.ensure_future(_boot())
