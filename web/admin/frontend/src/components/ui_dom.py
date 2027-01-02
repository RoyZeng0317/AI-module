"""建立元素與彈窗開關等 DOM 小工具，以及呼叫後端 API。"""
from pyscript import document, window
from js import console, Object
from pyodide.ffi import create_proxy, to_js
import json as _json
from collections.abc import Callable
from typing import Any
from ui_config import ACCOUNT_URL, _dom, _state
from ui_icons import ICONS
from ui_markdown import _escape


def el(tag: str, cls: str | None = None, text: str | None = None, html: str | None = None, **attrs: Any) -> Any:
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


def svg_span(html_str: str, cls: str | None = None) -> Any:
    """把一段 SVG innerHTML 字串包成一個真正的 DOM 節點再回傳。

    appendChild() 需要的是 Node，不是字串——瀏覽器 DOM API 沒有隱式字串轉
    Node 這種東西，直接把字串塞進 appendChild() 會丟 TypeError。之前幾個
    呼叫點（見下面 _build_action_bar/_build_camera_card/_build_chat_card）
    是直接 `parent.appendChild(ICONS[...].replace(...))`，第一次執行到就
    整個 build_ui() 中斷在那一行，shell 永遠沒被 append 進 #root，畫面上
    只剩下 body 的 CSS 背景——這支函式就是修正這個問題用的。
    """
    return el("span", cls=cls, html=html_str)


def icon_button(icon_key: str, label: str, on_click: Callable[..., Any] | None = None,
                btn_id: str | None = None, cls: str = "nav-item", **extra_attrs: Any) -> Any:
    """建立帶圖示的側邊欄按鈕（導覽項目／頁尾動作共用同一個結構）。"""
    btn = el("button", cls=cls, html=f'{ICONS.get(icon_key, "")}<span>{_escape(label)}</span>')
    if btn_id:
        btn.id = btn_id
    for k, v in extra_attrs.items():
        btn.setAttribute(k.replace("_", "-"), str(v))
    if on_click:
        btn.addEventListener("click", create_proxy(on_click))
    return btn


class ApiError(Exception):
    """後端說明了原因；訊息可以直接顯示給使用者看。"""


def _is_admin() -> bool:
    return _state["role"] == "admin"


def _why(exc: Exception) -> str:
    """錯誤原因。使用者版只顯示看得懂、能處理的說明；技術細節留在瀏覽器主控台。"""
    if _is_admin() or isinstance(exc, ApiError):
        return str(exc)
    console.error(str(exc))
    return "Sinco 暫時沒有回應，請稍後再試一次"


async def _api(method: str, url: str, body: Any = None) -> Any:
    opts: dict[str, Any] = {"method": method}
    if body is not None:
        opts["headers"] = {"Content-Type": "application/json"}
        opts["body"] = _json.dumps(body)
    return await _read_api(await window.fetch(url, _js_opts(opts)))


async def _read_api(resp: Any) -> Any:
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


async def api_get(url: str) -> Any:
    return await _api("GET", url)


async def api_post(url: str, body: Any) -> Any:
    return await _api("POST", url, body)


async def api_patch(url: str, body: Any) -> Any:
    return await _api("PATCH", url, body)


async def api_delete(url: str) -> Any:
    return await _api("DELETE", url)


def _js_opts(opts: dict) -> Any:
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


def toast(text: str) -> None:
    """畫面下方短暫出現的提示。"""
    box = _dom["toast"]
    box.textContent = text
    box.classList.add("is-open")
    window.clearTimeout(_state.get("toast_timer"))
    _state["toast_timer"] = window.setTimeout(_dom["toast_close"], 4000)


def _sync_mood() -> None:
    """所有 Sinco 角色的表情：離線睡著、等回答時思考。"""
    mood = ("asleep" if _state["online"] is False
            else "thinking" if _state["thinking"] or _state["online"] is None else "idle")
    orbs = document.querySelectorAll("sinco-orb")
    for i in range(orbs.length):
        orbs.item(i).setAttribute("mood", mood)


def _set_box(box: Any, is_open: bool, focus: Any = None) -> None:
    """開關彈窗。開著時後面的畫面不能操作，鍵盤也不會跑到後面；關閉後回到原本的按鈕。"""
    if is_open:
        _state["box_opener"] = document.activeElement
    box.classList.toggle("is-open", is_open)
    _dom["shell"].inert = is_open
    if is_open:
        (focus or box.querySelector(".overlay-close")).focus()
    elif _state.get("box_opener"):
        _state["box_opener"].focus()


def _close_on_backdrop(box: Any) -> Callable[[Any], None]:
    """點在遮罩背景（不是點在面板內容）就關閉。"""
    def _handler(e: Any) -> None:
        if e.target == box:
            _set_box(box, False)
    return _handler


def _toggle_box(box: Any, focus: Any = None) -> None:
    _set_box(box, not box.classList.contains("is-open"), focus)


def toggle_settings_modal() -> None:
    _toggle_box(_dom["settings_modal"], _dom["model_select"] if _is_admin() else None)


def toggle_notify_composer() -> None:
    _toggle_box(_dom["notify_composer"], _dom["notify_composer_input"])


async def _logout() -> None:
    try:
        await api_post(f"{ACCOUNT_URL}/logout", {})
    except Exception as exc:
        toast(f"沒有登出：{_why(exc)}")
        return
    window.location.reload()
