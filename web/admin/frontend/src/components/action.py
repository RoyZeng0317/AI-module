"""8080 網頁的進入點，在瀏覽器中由 PyScript（Pyodide）執行：登入、組出整個頁面、啟動定時更新。

各部分在同資料夾的 ui_*.py。新增檔案時 index.html 的 files 與後端 app.py 的 PUBLIC_FILES 都要加。
匯入只能由上往下：ui_config → ui_icons、ui_markdown → ui_dom → ui_vision、ui_messages → ui_pages
→ ui_history → ui_commands、ui_admin → ui_chat → ui_panels → action。
"""

from pyscript import document, window
from js import console
from pyodide.ffi import create_proxy
import asyncio
from typing import Any
from ui_config import ACCOUNT_URL, REFRESH_INTERVAL_MS, _dom, _state
from ui_icons import ICONS
from ui_dom import _is_admin, _set_box, api_get, api_post, el
from ui_vision import _build_vision_page
from ui_messages import _unlock_audio
from ui_pages import (
    _close_mobile_sidebar, _on_hash_change, _render_greeting, _sync_sidebar_accessibility,
    _toggle_sidebar,
)
from ui_history import _close_open_menu, _start_conversations
from ui_commands import _load_commands
from ui_chat import _build_chat_card
from ui_admin import ADMIN_USAGE_INTERVAL_MS, _build_admin_modal, _init_admin, refresh_admin_usage
from ui_panels import (
    _account_form, _build_home_page, _build_membership_modal, _build_notify_composer_modal,
    _build_settings_modal, _build_sidebar, _password_field, _refresh_all, check_health,
)


def build_ui() -> None:
    root = document.getElementById("root")
    root.innerHTML = ""

    shell = el("div", cls="app-shell")
    _dom["shell"] = shell
    sidebar = _build_sidebar()
    sidebar.id = "sidebar"
    shell.appendChild(sidebar)
    backdrop = el("button", cls="sidebar-backdrop", type="button", aria_label="關閉功能選單")
    backdrop.addEventListener("click", create_proxy(_close_mobile_sidebar))

    def _on_escape(event: Any) -> None:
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

def _build_login(register: bool = False, name: str = "") -> None:
    """登入／註冊畫面。管理員也從這裡登入，登入後看到哪一版由後端決定。"""
    root = document.getElementById("root")
    root.innerHTML = ""
    page = el("main", cls="boot-screen login-screen")
    page.appendChild(el("sinco-orb", mood="idle"))
    page.appendChild(el("h1", text="Sinco"))
    page.appendChild(el("p", text="建立帳號，開始和 Sinco 聊天" if register else "登入後繼續和 Sinco 聊天"))

    async def _enter(username: str, password: str) -> str:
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


async def _boot() -> None:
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
