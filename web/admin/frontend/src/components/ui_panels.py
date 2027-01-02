"""側邊欄、首頁、設定、通知與會員方案的畫面，以及登入表單。"""
from pyscript import document, window
from js import console, Object
from pyodide.ffi import create_proxy, to_js
import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from ui_config import (
    ACCOUNT_URL, HEALTH_URL, NOTIFY_URL, PAYPAL_CLIENT_ID, PAYPAL_CONTAINER_ID, PAYPAL_PLAN_ID, _dom,
    _state,
)
from ui_icons import ICONS
from ui_dom import (
    _close_on_backdrop, _is_admin, _logout, _sync_mood, _toggle_box, _why, api_get, api_post, el,
    icon_button, svg_span, toast, toggle_notify_composer, toggle_settings_modal,
)
from ui_pages import _refresh_notices, _render_greeting, _set_meter, go, refresh_home
from ui_history import _close_open_menu, _start_conversations, new_conversation
from ui_commands import _load_commands, _model_modes, _on_character_click, _on_model_change
from ui_chat import _on_learn_click, _on_memory_click, send_chat
from ui_admin import toggle_admin_modal


async def check_health(quiet: bool = False) -> None:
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


async def ask_from_home(text: str) -> None:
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


async def _refresh_all() -> None:
    """定時更新；分頁在背景時不打擾伺服器。"""
    if document.hidden:
        return
    await check_health(quiet=True)
    await refresh_home()


def _build_sidebar() -> Any:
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

    async def _new_chat() -> None:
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


def _render_paypal_button() -> None:
    """實際畫出 PayPal 按鈕——只做一次，重複開關彈窗不會重複 render。"""
    if _state.get("paypal_rendered"):
        return
    _state["paypal_rendered"] = True

    def _create_subscription(_data: Any, actions: Any) -> Any:
        return actions.subscription.create(to_js(
            {"plan_id": PAYPAL_PLAN_ID}, dict_converter=Object.fromEntries
        ))

    def _on_approve(data: Any, _actions: Any) -> None:
        window.alert(str(data.subscriptionID))

    opts = to_js({
        "style": {"shape": "pill", "color": "gold", "layout": "vertical", "label": "subscribe"},
        "createSubscription": create_proxy(_create_subscription),
        "onApprove": create_proxy(_on_approve),
    }, dict_converter=Object.fromEntries)
    window.paypal.Buttons(opts).render(f"#{PAYPAL_CONTAINER_ID}")


def _load_paypal_sdk() -> None:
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


def toggle_membership_modal() -> None:
    box = _dom["membership_modal"]
    _toggle_box(box)
    if not box.classList.contains("is-open"):
        return
    if window.paypal:
        _render_paypal_button()
    else:
        _load_paypal_sdk()


async def _send_notification() -> None:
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


def _build_tile(tint: str, icon: str, title: str, note: str, on_click: Callable[..., Any]) -> Any:
    tile = el("button", cls=f"tile tile-{tint} rise", type="button", html=ICONS[icon])
    tile.appendChild(svg_span(ICONS["open"], cls="tile-corner"))
    tile.appendChild(el("strong", text=title))
    tile.appendChild(el("span", cls="dim", text=note))
    tile.addEventListener("click", create_proxy(lambda _: on_click()))
    return tile


def _build_meter(name: str) -> Any:
    row = el("div", cls="meter")
    label, value = el("span"), el("span", cls="dim")
    bar, fill = el("div", cls="meter-bar"), el("i")
    bar.hidden = True
    bar.appendChild(fill)
    for node in (label, value, bar):
        row.appendChild(node)
    _dom["meters"][name] = {"label": label, "value": value, "bar": bar, "fill": fill}
    return row


def _build_home_page() -> Any:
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

    def _on_submit(event: Any) -> None:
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


def _account_form(fields: list[tuple[str, dict]], submit: str, on_submit: Callable[..., Awaitable[str | None]],
                  danger: bool = False) -> tuple[Any, list]:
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

    async def _run() -> None:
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

    def _on_submit(event: Any) -> None:
        event.preventDefault()
        if not button.disabled:
            asyncio.ensure_future(_run())

    form.addEventListener("submit", create_proxy(_on_submit))
    return form, inputs


def _password_field(label: str, autocomplete: str) -> tuple[str, dict[str, str]]:
    return label, {"type": "password", "autocomplete": autocomplete, "maxlength": "256", "required": ""}


def _build_account_section() -> Any:
    """使用者版設定裡的「我的帳號」：登出、改密碼、刪除帳號。"""
    section = el("div", cls="settings-field")
    section.appendChild(el("span", cls="section-label", text="我的帳號"))
    row = el("div", cls="card-head")
    row.appendChild(el("strong", cls="account-name", text=_state["name"]))
    row.appendChild(icon_button("account", "登出", on_click=lambda _: asyncio.ensure_future(_logout()), cls="btn-soft", btn_id="logoutBtn", type="button"))
    section.appendChild(row)

    async def _change(old: str, new: str) -> str:
        await api_post(f"{ACCOUNT_URL}/password", {"password": old, "new_password": new})
        for field in change_inputs:
            field.value = ""
        return "已更換密碼，其他裝置要重新登入"

    async def _delete(password: str) -> None:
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


def _build_settings_modal() -> Any:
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

    def _on_calm(event: Any) -> None:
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


def _build_notify_composer_modal() -> Any:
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


def _build_membership_modal() -> Any:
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
