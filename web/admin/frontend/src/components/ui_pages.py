"""切換頁面、首頁的問候與使用狀況、通知。"""
from pyscript import window
from js import console
import asyncio
from typing import Any
from ui_config import GPU_INFO_URL, NOTIFY_URL, USAGE_URL, _dom, _state
from ui_dom import _is_admin, _why, api_get, api_post, el, toast
from ui_vision import stop_camera
from ui_messages import stop_speaking


def go(page: str) -> None:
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


def _on_hash_change(_event: Any = None) -> None:
    go(str(window.location.hash).lstrip("#") or "home")


def _render_greeting() -> None:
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


async def refresh_home() -> None:
    if _state["online"] and _state["page"] == "home":
        await asyncio.gather(_refresh_usage(), _refresh_notices(), *([_refresh_gpu()] if _is_admin() else []))


def _set_meter(name: str, label: str, value: str, ratio: float | None = None) -> None:
    meter = _dom["meters"][name]
    meter["label"].textContent = label
    meter["value"].textContent = value
    meter["bar"].hidden = ratio is None
    if ratio is not None:
        meter["fill"].style.transform = f"scaleX({min(max(ratio, 0), 1):.3f})"


async def _refresh_usage() -> None:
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


async def _refresh_gpu() -> None:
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


def _ago(iso: str) -> str:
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


def _seen_notices(mark: str | None = None) -> str:
    """使用者版的已讀時間記在這台裝置上；後端那份已讀是全站共用的，只有管理員能改。"""
    try:
        if mark:
            window.localStorage.setItem("sinco-notices-seen", mark)
        return str(window.localStorage.getItem("sinco-notices-seen") or "")
    except Exception:  # 瀏覽器禁止儲存
        return mark or ""


def _render_notices(notices: list[dict]) -> None:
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


async def _refresh_notices(mark_read: bool = False) -> None:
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


def _sync_sidebar_accessibility(_e: Any = None) -> None:
    mobile = window.matchMedia("(max-width: 760px)").matches
    classes = _dom["shell"].classList
    expanded = classes.contains("sidebar-open") if mobile else not classes.contains("sidebar-collapsed")
    _dom["sidebar_toggle"].setAttribute("aria-expanded", str(expanded).lower())


def _close_mobile_sidebar(_e: Any = None) -> None:
    _dom["shell"].classList.remove("sidebar-open")
    _sync_sidebar_accessibility()


def _toggle_sidebar(_e: Any = None) -> None:
    mobile = window.matchMedia("(max-width: 760px)").matches
    state = "sidebar-open" if mobile else "sidebar-collapsed"
    active = not _dom["shell"].classList.contains(state)
    _dom["shell"].classList.toggle(state, active)
    _sync_sidebar_accessibility()
