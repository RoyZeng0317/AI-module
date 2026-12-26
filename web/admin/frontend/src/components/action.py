"""PyScript 按鈕功能列 + 完整前端 UI。

在瀏覽器中由 PyScript (Pyodide) 執行，建構整個頁面的 DOM，
包含頂部功能列、物件偵測區塊、對話區塊，並透過 fetch 呼叫後端 API。
"""

from pyscript import document, window
from js import console, WebSocket, Object, Blob
from js import URL as _JsURL
from pyodide.ffi import create_proxy, to_js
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
COMMANDS_URL = _api_url("api/commands")
ADMIN_URL = _api_url("api/admin")
DETECT_INTERVAL_MS = 500
CAPTURE_WIDTH = 640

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
# SVG 圖示
# ═══════════════════════════════════════════════════════════════
ICONS = {
    "logo": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 8a2 2 0 0 1 2-2h1.5l1-1.5h7l1 1.5H18a2 2 0 0 1 2 2v9'
        'a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2Z"/>'
        '<circle cx="12" cy="13" r="3.3"/></svg>'
    ),
    "camera": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 8a2 2 0 0 1 2-2h1.5l1-1.5h7l1 1.5H18a2 2 0 0 1 2 2v9'
        'a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2Z"/>'
        '<circle cx="12" cy="13" r="3.3"/></svg>'
    ),
    "cameraOff": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3l18 18"/>'
        '<path d="M9.5 4.5H15l1 1.5H18a2 2 0 0 1 2 2v9c0 .4-.09.77-.25 1.1"/>'
        '<path d="M4 8a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h11c.5 0 .95-.15 1.33-.4"/>'
        '<circle cx="12" cy="13" r="3.3"/></svg>'
    ),
    "chat": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 5h16v11H8l-4 4Z"/></svg>'
    ),
    "send": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 2 11 13"/>'
        '<path d="M22 2 15 22l-4-9-9-4Z"/></svg>'
    ),
    "model": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<path d="M9 9h6v6H9z"/>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3"/>'
        '<path d="M1 9h3M1 15h3M20 9h3M20 15h3"/></svg>'
    ),
    "character": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="8" r="4"/>'
        '<path d="M4 21v-1a6 6 0 0 1 12 0v1"/></svg>'
    ),
    "memory": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v6c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 11v6c0 1.66 4 3 9 3s9-1.34 9-3v-6"/></svg>'
    ),
    "learn": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
        '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>'
    ),
    "membership": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l2.5 5 5.5.8-4 4 1 5.4L12 15.8 6.9 18.2l1-5.4-4-4 5.5-.8Z"/></svg>'
    ),
    "clear": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 6h18"/>'
        '<path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/>'
        '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>'
    ),
    "dots": (
        '<svg viewBox="0 0 24 24" fill="currentColor" stroke="none">'
        '<circle cx="12" cy="5" r="1.8"/>'
        '<circle cx="12" cy="12" r="1.8"/>'
        '<circle cx="12" cy="19" r="1.8"/></svg>'
    ),
    "edit": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 20h9"/>'
        '<path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>'
    ),
    "settings": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="3.3"/>'
        '<path d="M19.4 13.5a1.7 1.7 0 0 0 .34 1.87l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
        'a1.7 1.7 0 0 0-1.87-.34 1.7 1.7 0 0 0-1.04 1.56V19.6a2 2 0 1 1-4 0v-.09'
        'a1.7 1.7 0 0 0-1.11-1.56 1.7 1.7 0 0 0-1.87.34l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06'
        'a1.7 1.7 0 0 0 .34-1.87 1.7 1.7 0 0 0-1.56-1.04H4.4a2 2 0 1 1 0-4h.09'
        'a1.7 1.7 0 0 0 1.56-1.11 1.7 1.7 0 0 0-.34-1.87l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06'
        'a1.7 1.7 0 0 0 1.87.34H10.5a1.7 1.7 0 0 0 1.04-1.56V4.4a2 2 0 1 1 4 0v.09'
        'a1.7 1.7 0 0 0 1.04 1.56 1.7 1.7 0 0 0 1.87-.34l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06'
        'a1.7 1.7 0 0 0-.34 1.87V10.5a1.7 1.7 0 0 0 1.56 1.04h.09a2 2 0 1 1 0 4h-.09'
        'a1.7 1.7 0 0 0-1.56 1.04Z"/></svg>'
    ),
    "close": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M5 5l14 14M19 5L5 19"/></svg>'
    ),
    "bell": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 8a6 6 0 0 1 12 0c0 3.5 1 5.5 2 7H4c1-1.5 2-3.5 2-7Z"/>'
        '<path d="M10 19a2 2 0 0 0 4 0"/></svg>'
    ),
    "download": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M4 19h16"/></svg>'
    ),
    "copy": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="9" y="9" width="11" height="11" rx="1.5"/>'
        '<path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>'
    ),
    "admin": (
        '<svg viewBox="0 0 24 24" fill="none" stroke-width="1.8"'
        ' stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l8 3v6c0 4.5-3.2 7.8-8 9-4.8-1.2-8-4.5-8-9V6Z"/>'
        '<path d="M9 12l2 2 4-4"/></svg>'
    ),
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

async def api_get(url):
    resp = await window.fetch(url, _js_opts({}))
    # resp.json() 回傳的是包著 JS 物件的 JsProxy，不是 Python dict——JsProxy
    # 沒有 .get()（除非包的是 JS Map），呼叫 data.get(...) 會直接
    # AttributeError: get。.to_py() 遞迴轉成真正的 Python dict/list，下面
    # 跟其他呼叫端的 .get()/["key"] 才會如預期運作。
    data = (await resp.json()).to_py()
    if not resp.ok:
        raise Exception(data.get("detail", f"HTTP {resp.status}"))
    return data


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


async def api_post(url, body):
    resp = await window.fetch(url, _js_opts({
        "method": "POST",
        "headers": {"Content-Type": "application/json"},
        "body": _json.dumps(body),
    }))
    data = (await resp.json()).to_py()
    if not resp.ok:
        raise Exception(data.get("detail", f"HTTP {resp.status}"))
    return data


async def api_patch(url, body):
    resp = await window.fetch(url, _js_opts({
        "method": "PATCH",
        "headers": {"Content-Type": "application/json"},
        "body": _json.dumps(body),
    }))
    data = (await resp.json()).to_py()
    if not resp.ok:
        raise Exception(data.get("detail", f"HTTP {resp.status}"))
    return data


async def api_delete(url):
    resp = await window.fetch(url, _js_opts({"method": "DELETE"}))
    data = (await resp.json()).to_py()
    if not resp.ok:
        raise Exception(data.get("detail", f"HTTP {resp.status}"))
    return data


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
# 健康檢查
# ═══════════════════════════════════════════════════════════════

async def check_health():
    pill = _dom["status_pill"]
    text = _dom["status_text"]
    pill.setAttribute("data-state", "checking")
    text.textContent = "連線中…"
    try:
        await api_get(HEALTH_URL)
        pill.setAttribute("data-state", "ok")
        text.textContent = "後端已連線"
    except Exception as exc:
        pill.setAttribute("data-state", "down")
        text.textContent = "無法連線後端"
        console.error(f"Health check failed: {exc}")


# ═══════════════════════════════════════════════════════════════
# 顯卡資訊
# ═══════════════════════════════════════════════════════════════

async def check_gpu():
    """查詢後端主機的顯卡資訊並顯示成一顆跟連線狀態一樣樣式的小藥丸。

    真正的查詢邏輯在後端 gpu_info.py（torch.cuda + nvidia-smi）——瀏覽器端
    的 PyScript/Pyodide 是 WASM 沙盒，本來就摸不到主機顯卡，這裡只負責
    fetch 結果、排版成文字。
    """
    pill = _dom["gpu_pill"]
    text = _dom["gpu_text"]
    pill.setAttribute("data-state", "checking")
    text.textContent = "顯卡查詢中…"
    try:
        data = await api_get(GPU_INFO_URL)
        if data.get("available"):
            parts = [data.get("name") or "GPU"]
            total_mb = data.get("total_memory_mb")
            if total_mb:
                used_gb = (data.get("used_memory_mb") or 0) / 1024
                total_gb = total_mb / 1024
                parts.append(f"{used_gb:.1f}/{total_gb:.1f} GB")
            temp = data.get("temperature_c")
            if temp is not None:
                parts.append(f"{temp:.0f}°C")
            pill.setAttribute("data-state", "ok")
            text.textContent = " · ".join(parts)
        else:
            pill.setAttribute("data-state", "down")
            text.textContent = "無可用顯卡（CPU 模式）"
    except Exception as exc:
        pill.setAttribute("data-state", "down")
        text.textContent = "顯卡查詢失敗"
        console.error(f"GPU info check failed: {exc}")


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
            results_el.textContent = f"相機錯誤：{exc}"
            return

        _state["stream"] = stream
        video.srcObject = stream
        await video.play()
        overlay.width = video.videoWidth
        overlay.height = video.videoHeight
        stage_empty.style.display = "none"
        toggle_btn.innerHTML = f'{ICONS["cameraOff"]}<span>關閉相機</span>'
        toggle_btn.classList.add("is-active")
        results_el.textContent = "連線中…"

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
    ws = WebSocket.new(f"{DETECT_WS_URL}?conf={conf}")
    ws.binaryType = "arraybuffer"

    def _on_open(_evt):
        _state["ws_ready"] = True
        _dom["results"].textContent = "偵測中…"

    def _on_message(evt):
        _state["in_flight"] = False
        try:
            data = _json.loads(str(evt.data))
        except Exception as exc:
            console.error(f"detect ws parse error: {exc}")
            return

        import time
        t0 = _state.get("last_send_ts")
        if t0 is not None:
            _dom["latency"].textContent = f"{round(time.time() * 1000 - t0)} ms"

        overlay = _dom["overlay"]
        _draw_detections(data, overlay.getContext("2d"), overlay, _dom["results"])

    def _on_close(_evt):
        _state["ws_ready"] = False
        _state["ws"] = None
        _state["in_flight"] = False

    def _on_error(_evt):
        console.error("detect ws error")
        _dom["results"].textContent = "偵測連線發生錯誤"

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
    _dom["toggle_btn"].innerHTML = f'{ICONS["camera"]}<span>開啟相機</span>'
    _dom["toggle_btn"].classList.remove("is-active")
    _dom["results"].textContent = ""
    _dom["latency"].textContent = ""


def toggle_camera():
    if _state["stream"]:
        stop_camera()
    else:
        start_camera()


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

        # `new Promise(...)` 是 JS 語法，不是合法的 Python——pyodide 執行的
        # 是真正的 CPython，`new` 不是關鍵字，這裡會直接 SyntaxError，整支
        # action.py 連編譯都過不了，build_ui() 根本沒機會被呼叫到（畫面上
        # 只剩下 body 的 CSS 背景，看起來就是完全沒有 JS/Python 錯誤那樣）。
        # pyodide 呼叫 JS 建構子的慣例是 `<JS 類別>.new(...)`，Promise 也
        # 一樣。`blob.arrayBuffer()` 本身回傳的就是真正的 JS Promise（不是
        # callback-based API），pyodide 的 JsProxy 對 Promise 原生支援
        # `await`，不需要再包一層 Promise.new()。
        # toBlob() 是非同步 callback API，resolve/reject 要留到「稍後」瀏覽器
        # 編碼完成才會被呼叫；但 pyodide 對這種借用代理（borrowed proxy）
        # 預設只在當次同步呼叫（Promise.new 的 executor）結束前有效，一返回
        # 就會被自動銷毀，等 toBlob 真正非同步呼叫 resolve 時就會撞上
        # 「This borrowed proxy was automatically destroyed at the end of a
        # function call」。用 create_once_callable() 包住 resolve，讓它的
        # 生命週期改成「被呼叫一次之後才銷毀」，不受這次同步呼叫範圍限制。
        from js import Promise
        from pyodide.ffi import create_once_callable

        def _executor(resolve, reject):
            cap_canvas.toBlob(create_once_callable(resolve), "image/jpeg", 0.7)

        blob = await Promise.new(_executor)
        buf = await blob.arrayBuffer()

        import time
        _state["last_send_ts"] = time.time() * 1000
        ws.send(buf)
    except Exception as exc:
        _state["in_flight"] = False
        _dom["results"].textContent = f"偵測錯誤：{exc}"


def _draw_detections(data, ctx, overlay, results_el):
    ctx.clearRect(0, 0, overlay.width, overlay.height)
    if data.get("error"):
        results_el.textContent = data["error"]
        return
    if not data.get("width") or not data.get("height"):
        return

    sx = overlay.width / data["width"]
    sy = overlay.height / data["height"]
    ctx.lineWidth = 2
    ctx.font = "14px system-ui, sans-serif"
    ctx.textBaseline = "top"

    counts = {}
    for det in data.get("detections", []):
        label = det["label"]
        counts[label] = counts.get(label, 0) + 1
        x1, y1, x2, y2 = det["box"]
        x, y = x1 * sx, y1 * sy
        w, h = (x2 - x1) * sx, (y2 - y1) * sy

        ctx.strokeStyle = "#5b8cff"
        ctx.strokeRect(x, y, w, h)
        tag = f'{label} {det["confidence"] * 100:.0f}%'
        tw = ctx.measureText(tag).width
        ctx.fillStyle = "#5b8cff"
        ctx.fillRect(x, max(0, y - 18), tw + 8, 18)
        ctx.fillStyle = "#0b0d12"
        ctx.fillText(tag, x + 4, max(0, y - 18) + 2)

    results_el.innerHTML = ""
    for lbl, n in counts.items():
        chip = el("span", cls="chip", html=f'<span class="dot"></span>{_escape(str(lbl))} × {_escape(str(n))}')
        results_el.appendChild(chip)
    if not counts:
        results_el.textContent = "沒有偵測到物件"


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
        btn.innerHTML = "✓"
        await asyncio.sleep(1.2)
        btn.innerHTML = original_html
    asyncio.ensure_future(_go())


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
        copy_btn = el("button", cls="msg-copy-btn", title="複製 Markdown 原始碼", html=ICONS["copy"])
        copy_btn.setAttribute("type", "button")

        def _on_copy(_e, b=bubble, btn=copy_btn):
            _copy_markdown(b.getAttribute("data-raw-md") or "", btn)

        copy_btn.addEventListener("click", create_proxy(_on_copy))
        wrapper.appendChild(copy_btn)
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
    _state["chat_busy"] = True
    _dom["chat_send"].disabled = True
    _dom["input_status"].textContent = "正在處理訊息…"
    _dom["chat_log"].setAttribute("aria-busy", "true")
    try:
        await _send_chat_once(text)
    except Exception as exc:
        _append_chat("assistant", f"訊息未送出：{exc}。請稍後重試。")
        _dom["chat_input"].value = text
    finally:
        _state["chat_busy"] = False
        _dom["chat_send"].disabled = False
        _dom["input_status"].textContent = "Enter 送出 · Shift + Enter 換行"
        _dom["chat_log"].setAttribute("aria-busy", "false")
        _dom["chat_input"].focus()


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
        if name in _FRONTEND_ONLY_COMMANDS:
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
        _append_trace(pending, data.get("trace"))
        await refresh_history_list()
        asyncio.ensure_future(refresh_admin_usage())
    except Exception as exc:
        pending.textContent = f"錯誤：{exc}"
        pending.setAttribute("data-raw-md", pending.textContent)
        pending.classList.remove("is-pending")
        _dom["chat_input"].value = text
    finally:
        _dom["chat_send"].disabled = False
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
        return
    _state["conversation_id"] = conversation_id
    _render_messages(conv["messages"])
    _close_mobile_sidebar()
    await refresh_history_list()


async def new_conversation():
    conv = await api_post(CONVERSATIONS_URL, {})
    _state["conversation_id"] = conv["id"]
    _render_messages([])
    _close_mobile_sidebar()
    await refresh_history_list()


async def delete_conversation_item(conversation_id):
    try:
        await api_delete(f"{CONVERSATIONS_URL}/{conversation_id}")
    except Exception as exc:
        console.error(f"delete conversation failed: {exc}")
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
        new_title = input_el.value.strip()
        display_title = new_title if (commit and new_title) else current_title
        restored = el("span", cls="chat-item-title", text=display_title)
        input_el.replaceWith(restored)
        if commit and new_title and new_title != current_title:
            asyncio.ensure_future(rename_conversation_item(conversation_id, new_title))

    def _on_keydown(e):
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
    menu.style.top = f"{rect.top}px"
    menu.style.left = f"{rect.right + 6}px"
    _state["open_menu"] = menu
    _state["open_menu_id"] = conversation_id


def _render_history_list(conversations):
    # 每次重繪都先關掉舊選單——舊選單掛在舊的 DOM 節點上，innerHTML = ""
    # 會把它一起清空，_state 裡的參照卻還留著、後續 _close_open_menu()
    # 會去 remove() 一個早就不在文件裡的節點。
    _close_open_menu()
    history_list = _dom["history_list"]
    history_list.innerHTML = ""
    if not conversations:
        history_list.appendChild(el("div", cls="history-empty", text="還沒有任何對話"))
        return

    current_id = _state.get("conversation_id")
    for conv in conversations:
        item = el("div", cls="chat-item", data_chat_id=conv["id"])
        if conv["id"] == current_id:
            item.classList.add("active")

        item.appendChild(svg_span(ICONS["chat"], cls="chat-item-icon"))
        title_el = el("span", cls="chat-item-title", text=conv["title"])
        item.appendChild(title_el)

        more_btn = el("button", cls="chat-item-more", title="更多選項", html=ICONS["dots"])

        def _make_switch_handler(cid):
            return lambda _e: asyncio.ensure_future(switch_conversation(cid))

        def _make_more_handler(it, t_el, cid, title, btn):
            def _handler(e):
                e.stopPropagation()
                if _state.get("open_menu_id") == cid:
                    _close_open_menu()
                else:
                    _open_item_menu(it, t_el, cid, title, btn)
            return _handler

        item.addEventListener("click", create_proxy(_make_switch_handler(conv["id"])))
        more_btn.addEventListener(
            "click", create_proxy(_make_more_handler(item, title_el, conv["id"], conv["title"], more_btn))
        )
        item.appendChild(more_btn)

        history_list.appendChild(item)


async def _init_conversations():
    try:
        conversations = await fetch_conversations()
    except Exception as exc:
        console.error(f"init conversations failed: {exc}")
        return
    if conversations:
        await switch_conversation(conversations[0]["id"])
    else:
        await new_conversation()


async def clear_chat():
    conversation_id = _state.get("conversation_id")
    if conversation_id is None:
        return
    try:
        await api_post(f"{CONVERSATIONS_URL}/{conversation_id}/clear", {})
    except Exception as exc:
        console.error(f"clear conversation failed: {exc}")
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
        header_model.innerHTML = ICONS["model"] + "<span>" + _escape(mode) + " ▾</span>"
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
    _append_chat("assistant", _run_character_command(""))


async def _on_memory_click():
    try:
        data = await api_post(CHAT_URL, {"message": "/memory"})
        _append_chat("assistant", data.get("reply", "記憶功能暫無回覆。"))
    except Exception as exc:
        _append_chat("assistant", f"記憶查詢失敗：{exc}")


async def _on_learn_click():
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
    """左側邊欄：品牌 + 連線狀態 + 模型切換 + 功能導覽 + 相機控制 + 頁尾。

    原本這些全部擠在同一條水平 action-bar 裡（見版本歷史），按鈕一多就
    在窄螢幕上擠成一團、文字標籤還要靠 CSS 隱藏才塞得下。改成直向的
    側邊欄清單後，每個功能一行、圖示+文字永遠都在，佈局思路對齊
    Claude.ai 那種「側邊欄放導覽、主區塊放內容」的分法。
    """
    aside = el("aside", cls="sidebar")

    # ── 品牌 ──
    brand = el("div", cls="sidebar-brand")
    brand.appendChild(el("div", cls="brand-mark", html=ICONS["logo"]))
    bt = el("div", cls="brand-text")
    bt.appendChild(el("h1", text="Sinco"))
    bt.appendChild(el("span", text="你的個人 AI 工作空間"))
    brand.appendChild(bt)
    aside.appendChild(brand)

    # ── 對話紀錄：對齊 default.html 的 .history-list/.chat-item，
    #    但接了 conversation_store.py 的真實存檔，不是寫死的假資料 ──
    history_section = el("div", cls="sidebar-section history-section")

    new_chat_btn = el("button", cls="btn-new-chat", id="btnNewChat")
    new_chat_btn.appendChild(svg_span(ICONS["chat"].replace(
        'viewBox', 'style="width:15px;height:15px;stroke:currentColor;flex-shrink:0" viewBox'
    )))
    new_chat_btn.appendChild(el("span", text="新增對話"))
    new_chat_btn.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(new_conversation())))
    _dom["new_chat_btn"] = new_chat_btn
    history_section.appendChild(new_chat_btn)

    history_list = el("div", cls="history-list", id="historyList")
    _dom["history_list"] = history_list
    history_section.appendChild(el("span", cls="section-label", text="最近的對話"))
    history_section.appendChild(history_list)

    aside.appendChild(history_section)

    # ── 彈性空間：把下面「連線狀態／功能」跟頁尾一起推到底部，貼著頁尾上方 ──
    aside.appendChild(el("div", cls="sidebar-spacer"))

    # ── 連線狀態 ──
    status_section = el("details", cls="sidebar-section connection-details")
    status_section.appendChild(el("summary", text="系統狀態"))

    pill = el("div", cls="status-pill", id="statusPill")
    pill.setAttribute("data-state", "checking")
    pill.setAttribute("title", "點一下重新檢查連線")
    pill.appendChild(el("span", cls="status-dot"))
    status_text = el("span", id="statusText", text="連線中…")
    pill.appendChild(status_text)
    pill.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(check_health())))
    _dom["status_pill"] = pill
    _dom["status_text"] = status_text
    status_section.appendChild(pill)

    gpu_pill = el("div", cls="status-pill", id="gpuPill")
    gpu_pill.setAttribute("data-state", "checking")
    gpu_pill.setAttribute("title", "點一下重新查詢顯卡資訊")
    gpu_pill.appendChild(el("span", cls="status-dot"))
    gpu_text = el("span", id="gpuText", text="顯卡查詢中…")
    gpu_pill.appendChild(gpu_text)
    gpu_pill.addEventListener("click", create_proxy(lambda _: asyncio.ensure_future(check_gpu())))
    _dom["gpu_pill"] = gpu_pill
    _dom["gpu_text"] = gpu_text
    status_section.appendChild(gpu_pill)

    aside.appendChild(status_section)

    # ── 功能導覽：角色／記憶／學習 ──
    tools_section = el("details", cls="sidebar-section nav-section")
    tools_section.appendChild(el("summary", text="工具與個人化"))
    tools_section.appendChild(icon_button("character", "角色", on_click=lambda _: _on_character_click()))
    tools_section.appendChild(icon_button("memory", "記憶", on_click=lambda _: asyncio.ensure_future(_on_memory_click())))
    tools_section.appendChild(icon_button("learn", "學習", on_click=lambda _: asyncio.ensure_future(_on_learn_click())))
    tools_section.appendChild(icon_button("membership", "會員訂閱", on_click=lambda _: toggle_membership_modal()))
    aside.appendChild(tools_section)

    # ── 使用量小工具：只有管理員登入且開啟顯示時才會出現（見 _apply_admin_gui()） ──
    usage_widget = el("button", cls="usage-widget", id="usageWidget", type="button", title="開啟管理員介面")
    usage_widget.hidden = True
    usage_widget.addEventListener("click", create_proxy(lambda _: toggle_admin_modal()))
    _dom["usage_widget"] = usage_widget
    aside.appendChild(usage_widget)

    # ── 頁尾：清除對話 + 設定（模型／物件偵測信心值彙整到設定彈窗）+ 版權 ──
    footer = el("div", cls="sidebar-footer")

    footer.appendChild(icon_button(
        "clear", "清除對話", on_click=lambda _: asyncio.ensure_future(clear_chat()), cls="footer-action"
    ))
    footer.appendChild(icon_button(
        "settings", "設定", on_click=lambda _: toggle_settings_modal(), cls="footer-action", btn_id="settingsBtn"
    ))
    footer.appendChild(icon_button(
        "bell", "發送通知", on_click=lambda _: toggle_notify_composer(), cls="footer-action", btn_id="notifyComposerBtn"
    ))
    footer.appendChild(icon_button(
        "admin", "管理員", on_click=lambda _: toggle_admin_modal(), cls="footer-action", btn_id="adminBtn"
    ))
    footer.appendChild(el("div", cls="sidebar-credit", text="© Author: Roy Zeng"))
    footer.appendChild(el("a", cls="sidebar-credit", text="IP Geolocation by DB-IP", href="https://db-ip.com"))

    aside.appendChild(footer)

    return aside


def _close_on_backdrop(box):
    """點在遮罩背景（不是點在面板內容）就關閉——共用給偵測/設定兩個彈窗。"""
    def _handler(e):
        if e.target == box:
            box.classList.remove("is-open")
    return _handler


def toggle_detect_overlay():
    box = _dom["detect_overlay"]
    if box.classList.contains("is-open"):
        close_detect_overlay()
    else:
        box.classList.add("is-open")
        cam_btn = _dom.get("cam_toggle_btn")
        if cam_btn:
            cam_btn.classList.add("is-active")


def close_detect_overlay():
    _dom["detect_overlay"].classList.remove("is-open")
    cam_btn = _dom.get("cam_toggle_btn")
    if cam_btn:
        cam_btn.classList.remove("is-active")
    # 關掉物件偵測介面時順便關相機，避免鏡頭在畫面看不到的情況下繼續佔用。
    if _state["stream"]:
        stop_camera()


def toggle_settings_modal():
    box = _dom["settings_modal"]
    if box.classList.contains("is-open"):
        box.classList.remove("is-open")
    else:
        box.classList.add("is-open")


def toggle_notify_composer():
    box = _dom["notify_composer"]
    if box.classList.contains("is-open"):
        box.classList.remove("is-open")
    else:
        box.classList.add("is-open")
        _dom["notify_composer_input"].focus()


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
    if box.classList.contains("is-open"):
        box.classList.remove("is-open")
        return
    box.classList.add("is-open")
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


def _build_detect_overlay():
    """物件偵測獨立介面：借用 index.html 既有的 `<div class="box" id="box">`
    當彈窗容器，不再跟對話面板並排塞在同一個 main-grid 裡——點側邊欄/輸入框
    旁的相機圖示才會浮現，再點一次或點背景/✕關閉（見 toggle_detect_overlay()）。
    """
    box = document.getElementById("box")
    box.innerHTML = ""

    panel = el("div", cls="overlay-panel")

    head = el("div", cls="overlay-head")
    head.appendChild(svg_span(ICONS["camera"].replace('viewBox', 'style="width:18px;height:18px;stroke:var(--accent);flex-shrink:0" viewBox')))
    ht = el("div")
    ht.appendChild(el("h2", text="物件偵測"))
    ht.appendChild(el("p", text="即時攝影機影像 + YOLO 偵測"))
    head.appendChild(ht)
    close_btn = el("button", cls="overlay-close", title="關閉", html=ICONS["close"])
    close_btn.addEventListener("click", create_proxy(lambda _: close_detect_overlay()))
    head.appendChild(close_btn)
    panel.appendChild(head)

    body = el("div", cls="overlay-body")

    controls = el("div", cls="overlay-controls")
    toggle_btn = icon_button("camera", "開啟相機", on_click=lambda _: toggle_camera(), cls="btn-camera-toggle")
    toggle_btn.id = "toggleBtn"
    _dom["toggle_btn"] = toggle_btn
    controls.appendChild(toggle_btn)
    latency = el("span", id="latency")
    _dom["latency"] = latency
    controls.appendChild(latency)
    body.appendChild(controls)

    stage = el("div", id="stage")
    video = el("video", id="video")
    video.setAttribute("autoplay", "")
    video.setAttribute("playsinline", "")
    video.setAttribute("muted", "")
    overlay_canvas = el("canvas", id="overlay")
    stage_empty = el("div", cls="stage-empty", id="stageEmpty")
    stage_empty.appendChild(svg_span(ICONS["cameraOff"].replace('viewBox', 'style="width:34px;height:34px;stroke:var(--text-faint)" viewBox')))
    stage_empty.appendChild(el("span", text="相機尚未開啟"))
    stage.appendChild(video)
    stage.appendChild(overlay_canvas)
    stage.appendChild(stage_empty)
    body.appendChild(stage)

    _dom["video"] = video
    _dom["overlay"] = overlay_canvas
    _dom["stage_empty"] = stage_empty

    results = el("div", id="results")
    _dom["results"] = results
    body.appendChild(results)

    panel.appendChild(body)
    box.appendChild(panel)
    box.addEventListener("click", create_proxy(_close_on_backdrop(box)))

    _dom["detect_overlay"] = box


def _build_settings_modal():
    """設定彈窗：彙整原本分散在側邊欄的模型選擇跟物件偵測信心值滑桿，
    側邊欄只留一顆「設定」圖示當入口（見 _build_sidebar()）。"""
    box = el("div", cls="box", id="settingsModal")

    panel = el("div", cls="overlay-panel")

    head = el("div", cls="overlay-head")
    head.appendChild(svg_span(ICONS["settings"].replace('viewBox', 'style="width:18px;height:18px;stroke:var(--accent);flex-shrink:0" viewBox')))
    ht = el("div")
    ht.appendChild(el("h2", text="設定"))
    ht.appendChild(el("p", text="模型與物件偵測參數"))
    head.appendChild(ht)
    close_btn = el("button", cls="overlay-close", title="關閉", html=ICONS["close"])
    close_btn.addEventListener("click", create_proxy(lambda _: toggle_settings_modal()))
    head.appendChild(close_btn)
    panel.appendChild(head)

    body = el("div", cls="overlay-body")

    model_section = el("div", cls="settings-field")
    model_section.appendChild(el("span", cls="section-label", text="模型"))
    model_wrap = el("div", cls="model-select")
    model_wrap.appendChild(svg_span(ICONS["model"].replace('viewBox', 'style="width:15px;height:15px;stroke:var(--accent);flex-shrink:0" viewBox')))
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
    body.appendChild(model_section)

    slider_section = el("div", cls="settings-field")
    slider_section.appendChild(el("span", cls="section-label", text="物件偵測信心值"))
    slider_field = el("div", cls="slider-field")
    slider = el("input", id="confSlider")
    slider.setAttribute("type", "range")
    slider.setAttribute("min", "0.1")
    slider.setAttribute("max", "0.9")
    slider.setAttribute("step", "0.05")
    slider.setAttribute("value", "0.35")
    conf_val = el("span", cls="val", id="confValue", text="0.35")
    slider.addEventListener("input", create_proxy(lambda e: setattr(conf_val, "textContent", e.target.value)))
    slider_field.appendChild(slider)
    slider_field.appendChild(conf_val)
    _dom["conf_slider"] = slider
    slider_section.appendChild(slider_field)
    body.appendChild(slider_section)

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
    head.appendChild(svg_span(ICONS["bell"].replace('viewBox', 'style="width:18px;height:18px;stroke:var(--accent);flex-shrink:0" viewBox')))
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

    send_btn = el("button", cls="btn-camera-toggle", text="發送")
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
    head.appendChild(svg_span(ICONS["membership"].replace('viewBox', 'style="width:18px;height:18px;stroke:var(--accent);flex-shrink:0" viewBox')))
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
# 登入與權限都由後端 web/backend/admin_gui.py 判斷（HttpOnly cookie），這裡
# 只負責畫面。背景只套用在管理員自己登入的瀏覽器，其他人看到的介面不變。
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
    _dom["admin_login"].hidden = logged_in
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
            return
        except Exception as exc:
            _apply_admin_gui(_state.get("admin_gui"))
            _admin_status(f"失敗：{exc}", error=True)
            return
    if gui is not None:
        await refresh_admin_usage()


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


def _on_admin_login(event):
    event.preventDefault()
    field = _dom["admin_password"]
    username, password, field.value = _dom["admin_username"].value, field.value, ""

    async def _action():
        await _admin_api("POST", "login", {"username": username, "password": password})
        return await _load_admin_gui()

    asyncio.ensure_future(_admin_run(_action))


def _on_admin_logout(_event):
    async def _action():
        await _admin_api("POST", "logout")
        return None

    asyncio.ensure_future(_admin_run(_action, "已登出"))


async def _init_admin():
    """頁面載入時沿用還有效的登入；沒登入的人不會看到任何變化。"""
    try:
        session = await _admin_api("GET", "session")
        if session["authenticated"]:
            _apply_admin_gui(await _load_admin_gui())
            await refresh_admin_usage()
        elif not session["configured"]:
            _admin_status("尚未設定管理員帳號與密碼。請在後端電腦執行：python web/backend/admin_gui.py --set-password")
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
    for text in ("使用者（IP）", "字數", "次數", "占上限"):
        head.appendChild(el("th", text=text, scope="col"))
    table.appendChild(head)
    for client in usage["clients"]:
        row = el("tr")
        share = "無上限" if client["unlimited"] else f"{client['chars'] / usage['char_limit'] * 100:.0f}%"
        for text in (client["id"], f"{client['chars']:,}", f"{client['requests']:,}", share):
            row.appendChild(el("td", text=text))
        table.appendChild(row)
    wrap.appendChild(table)
    box.appendChild(wrap)


def toggle_admin_modal():
    box = _dom["admin_modal"]
    if box.classList.contains("is-open"):
        box.classList.remove("is-open")
        return
    box.classList.add("is-open")
    if _state.get("admin_gui") is None:
        _dom["admin_username"].focus()
    else:
        asyncio.ensure_future(refresh_admin_usage())


def _build_admin_login():
    form = el("form", cls="settings-field")
    form.appendChild(el("label", cls="section-label", text="管理員帳號", **{"for": "adminUsername"}))
    # 不設 required：還沒設定帳號的舊密碼檔只驗證密碼，帳號可以留空。
    username = el("input", cls="admin-input", id="adminUsername", type="text", autocomplete="username",
                  autocapitalize="none", spellcheck="false", maxlength="64")
    form.appendChild(username)
    form.appendChild(el("label", cls="section-label", text="管理員密碼", **{"for": "adminPassword"}))
    password = el("input", cls="admin-input", id="adminPassword", type="password",
                  autocomplete="current-password", maxlength="256", required="")
    form.appendChild(password)
    form.appendChild(el("button", cls="btn-camera-toggle", type="submit", text="登入"))
    form.addEventListener("submit", create_proxy(_on_admin_login))
    _dom["admin_username"] = username
    _dom["admin_password"] = password
    return form


def _build_admin_background():
    section = el("div", cls="settings-field")
    section.appendChild(el("span", cls="section-label", text="背景"))

    modes = el("div", cls="admin-row", role="group", aria_label="背景類型")
    _dom["admin_modes"] = {}
    for mode, label in (("default", "預設"), ("color", "純色"), ("image", "圖片")):
        button = el("button", cls="btn-camera-toggle admin-choice", type="button", text=label, data_mode=mode)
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
    change = el("button", cls="btn-camera-toggle", type="button", text="更換圖片")
    change.addEventListener("click", create_proxy(lambda _e: _dom["admin_file"].click()))
    buttons.appendChild(change)
    remove = el("button", cls="btn-camera-toggle", type="button", text="移除圖片")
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
    """管理員彈窗：未登入只有密碼欄；登入後可改背景、看使用量。"""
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
    login = _build_admin_login()
    body.appendChild(login)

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
    logout = el("button", cls="btn-camera-toggle admin-logout", type="button", text="登出")
    logout.addEventListener("click", create_proxy(_on_admin_logout))
    content.appendChild(logout)
    content.hidden = True
    body.appendChild(content)

    status = el("p", cls="admin-status", role="status")
    body.appendChild(status)
    panel.appendChild(body)
    box.appendChild(panel)
    box.addEventListener("click", create_proxy(_close_on_backdrop(box)))
    _dom.update(admin_modal=box, admin_login=login, admin_panel=content, admin_status=status, admin_account=account,
                admin_show_usage=show_usage, admin_usage=usage_box)
    return box


def _build_chat_empty():
    empty = el("div", cls="chat-empty", id="chatEmpty")
    empty.appendChild(el("span", cls="welcome-eyebrow", text="SINCO / 個人 AI 工作空間"))
    empty.appendChild(el("h2", text="從一個好奇的問題開始"))
    empty.appendChild(el("p", text="討論概念、釐清問題，或輸入「搜尋」查詢網頁資料。"))
    prompts = el("div", cls="starter-prompts")
    for label, question in (("投資入門", "你懂得股票投資嗎？"), ("理解模型", "什麼是交叉熵損失？"), ("名詞解釋", "名詞解釋什麼是 RAG")):
        button = el("button", cls="starter-prompt", type="button")
        button.appendChild(el("small", text=label))
        button.appendChild(el("span", text=question))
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
    """對話面板：結構/命名對齊 default.html 的
    `.chat-header` / `.chat-messages` / `.chat-input-container` /
    `#chat-form`（textarea + 右下角送出鍵），取代原本借用 Claude.ai
    卡片外框的 `.card card-chat` 版型——這支才是真正在跑的前端
    （index.html 載入 action.py），default.html 本身只是示範用的
    靜態樣式參考，沒有接任何 JS/後端邏輯。
    """
    panel = el("section", cls="chat-panel is-empty")
    _dom["chat_panel"] = panel

    header = el("header", cls="chat-header")
    menu_btn = el("button", cls="sidebar-toggle", id="sidebarToggle", text="☰", type="button", aria_label="展開或收合功能選單", aria_controls="sidebar", aria_expanded=str(not window.matchMedia("(max-width: 760px)").matches).lower())
    menu_btn.addEventListener("click", create_proxy(_toggle_sidebar))
    _dom["sidebar_toggle"] = menu_btn
    header.appendChild(menu_btn)
    model_entry = icon_button("model", "Sinco ▾", on_click=lambda _: toggle_settings_modal(), cls="header-model", btn_id="headerModelBtn")
    model_entry.innerHTML = ICONS["model"] + "<span>" + _escape(_state["current_model"]) + " ▾</span>"
    header.appendChild(model_entry)
    _dom["header_model"] = model_entry
    title_info = el("div", cls="chat-title-info")
    title_el = el("h2", text="對話")
    _dom["chat_title"] = title_el
    title_info.appendChild(title_el)

    header.appendChild(title_info)

    export_btn = el("button", cls="btn-export-md", id="exportMdBtn", title="把目前這則對話匯出成 Markdown 檔案")
    export_btn.setAttribute("type", "button")
    export_btn.setAttribute("aria-label", "匯出 Markdown")
    export_btn.appendChild(svg_span(ICONS["download"]))
    export_btn.appendChild(el("span", cls="export-label", text="匯出 Markdown"))
    export_btn.addEventListener("click", create_proxy(lambda _: export_conversation_markdown()))
    header.appendChild(export_btn)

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
    chat_input.setAttribute("placeholder", "傳送訊息給 Sinco…")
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
            _close_command_menu()
        asyncio.ensure_future(_delayed_close())

    chat_input.addEventListener("input", create_proxy(_autosize))
    chat_input.addEventListener("keydown", create_proxy(_on_keydown))
    chat_input.addEventListener("blur", create_proxy(_on_blur))
    form.appendChild(chat_input)

    input_footer = el("div", cls="input-footer")

    cam_btn = el("button", cls="btn-cam", id="camToggleBtn", title="物件偵測", html=ICONS["camera"])
    cam_btn.setAttribute("type", "button")
    cam_btn.addEventListener("click", create_proxy(lambda e: toggle_detect_overlay()))
    _dom["cam_toggle_btn"] = cam_btn
    input_footer.appendChild(cam_btn)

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
    status = el("div", cls="input-status", id="inputStatus", text="Enter 送出 · Shift + Enter 換行 · / 指令", role="status")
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
    document.addEventListener("keydown", create_proxy(lambda e: _close_mobile_sidebar(e) if e.key == "Escape" else None))
    shell.appendChild(backdrop)

    main = el("main", cls="main")
    _dom["main"] = main
    grid = el("div", cls="main-grid")
    grid.appendChild(_build_chat_card())
    main.appendChild(grid)
    shell.appendChild(main)

    root.appendChild(shell)
    window.matchMedia("(max-width: 760px)").addEventListener("change", create_proxy(_sync_sidebar_accessibility))
    _sync_sidebar_accessibility()
    root.appendChild(_build_settings_modal())
    root.appendChild(_build_notify_composer_modal())
    root.appendChild(_build_membership_modal())
    root.appendChild(_build_admin_modal())

    # 物件偵測介面掛在 index.html 既有的 `<div class="box" id="box">` 上，
    # 不是 #root 底下——build_ui() 每次重繪 #root 都不會動到它。
    _build_detect_overlay()


# ═══════════════════════════════════════════════════════════════
# 初始化
# ═══════════════════════════════════════════════════════════════
build_ui()
document.addEventListener("click", create_proxy(lambda _e: _close_open_menu()))
asyncio.ensure_future(_load_commands())
asyncio.ensure_future(_init_conversations())
asyncio.ensure_future(check_health())
asyncio.ensure_future(check_gpu())
asyncio.ensure_future(_init_admin())
window.setInterval(create_proxy(lambda: asyncio.ensure_future(refresh_admin_usage())), ADMIN_USAGE_INTERVAL_MS)
