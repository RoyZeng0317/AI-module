"""管理員：自訂背景與使用量。"""
from pyscript import window
from js import console
from pyodide.ffi import create_proxy
import asyncio
import json as _json
from collections.abc import Awaitable, Callable
from typing import Any
from ui_config import ADMIN_URL, _dom, _state
from ui_icons import ICONS
from ui_dom import _close_on_backdrop, _js_opts, _logout, _toggle_box, el, svg_span
from ui_pages import refresh_home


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


async def _admin_api(method: str, path: str, body: Any = None, raw: Any = None) -> dict:
    opts: dict[str, Any] = {"method": method}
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


def _admin_status(text: str, error: bool = False) -> None:
    status = _dom["admin_status"]
    status.textContent = text
    status.classList.toggle("is-error", error)


def _admin_background_css(gui: dict) -> str:
    """回傳 .main 的 inline background；空字串代表回到 style.css 的預設背景。"""
    if gui["background"] == "color":
        return gui["color"]
    if gui["background"] == "image":
        shade = f"rgba(0,0,0,{gui['dim'] / 100})"
        url = f"{ADMIN_URL}/background?v={gui['image_version']}"
        return f'linear-gradient({shade},{shade}), url("{url}") center / cover no-repeat'
    return ""


def _apply_admin_gui(gui: dict | None) -> None:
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


async def _admin_run(action: Callable[[], Awaitable[dict]], done: str = "") -> None:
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


def _admin_save(**changes: Any) -> None:
    async def _action() -> dict:
        # 在輪到自己執行時才取目前設定，連續操作不會用舊值蓋掉前一個變更。
        current = _state["admin_gui"]
        if current is None:
            raise AdminLoginRequired("需要管理員登入")
        body = {key: current[key] for key in ("background", "color", "dim", "show_usage")}
        return await _admin_api("PUT", "gui", {**body, **changes})

    asyncio.ensure_future(_admin_run(_action, "已儲存"))


def _admin_choose_mode(mode: str) -> None:
    gui = _state.get("admin_gui")
    if gui is None:
        return
    if mode == "image" and not gui["image_version"]:
        _dom["admin_file"].click()  # 還沒有圖片，直接請使用者選一張
        return
    _admin_save(background=mode)


def _on_admin_file(event: Any) -> None:
    file = event.target.files.item(0)
    if file is None:
        return

    async def _action() -> dict:
        try:
            return await _admin_api("PUT", "background", raw=file)
        finally:
            _dom["admin_file"].value = ""  # 清掉才能重選同一個檔案

    asyncio.ensure_future(_admin_run(_action, "已更換背景圖片"))


def _on_admin_dim_input(event: Any) -> None:
    """拖動時只在本機預覽，放開才儲存。"""
    gui = _state.get("admin_gui")
    if gui is None:
        return
    dim = int(event.target.value)
    _dom["admin_dim_value"].textContent = f"{dim}%"
    _dom["main"].style.background = _admin_background_css({**gui, "dim": dim})


async def _load_admin_gui() -> dict:
    session = await _admin_api("GET", "session")
    return {**await _admin_api("GET", "gui"), "username": session.get("username")}


async def _init_admin() -> None:
    try:
        _apply_admin_gui(await _load_admin_gui())
        await refresh_admin_usage()
    except Exception as exc:
        console.error(f"admin init failed: {exc}")


async def refresh_admin_usage() -> None:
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


def _render_admin_usage(usage: dict) -> None:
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

        def _show(_e: Any, text: str = label) -> None:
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


def toggle_admin_modal() -> None:
    box = _dom["admin_modal"]
    _toggle_box(box)
    if box.classList.contains("is-open"):
        asyncio.ensure_future(refresh_admin_usage())


def _build_admin_background() -> Any:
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


def _build_admin_modal() -> Any:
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
