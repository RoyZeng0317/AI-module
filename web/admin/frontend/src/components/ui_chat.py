"""送出訊息，以及對話頁的畫面。"""
from pyscript import document, window
from pyodide.ffi import create_proxy
import asyncio
from typing import Any
from ui_config import CHAT_URL, _dom, _state
from ui_icons import ICONS
from ui_markdown import render_markdown
from ui_dom import _is_admin, _sync_mood, _why, api_post, el, icon_button, toast, toggle_settings_modal
from ui_messages import (
    _append_chat, _append_trace, _auto_speak, _build_chat_empty, _on_speak_toggle, _sync_speak_toggle,
    speak, stop_speaking,
)
from ui_pages import go
from ui_history import (
    _disarm_clear, _on_clear_click, export_conversation_markdown, new_conversation, refresh_history_list,
    switch_conversation,
)
from ui_commands import (
    _FRONTEND_ONLY_COMMANDS, _PUBLIC_COMMANDS, _apply_command_menu_selection, _close_command_menu,
    _move_command_menu_selection, _run_frontend_command, _update_command_menu,
)
from ui_admin import refresh_admin_usage


async def send_chat(text: str) -> None:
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


async def _send_chat_once(text: str) -> None:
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


async def _on_memory_click() -> None:
    go("chat")
    try:
        data = await api_post(CHAT_URL, {"message": "/memory"})
        _append_chat("assistant", data.get("reply", "記憶功能暫無回覆。"))
    except Exception as exc:
        _append_chat("assistant", f"記憶查詢失敗：{exc}")


async def _on_learn_click() -> None:
    go("chat")
    try:
        data = await api_post(CHAT_URL, {"message": "/learn"})
        _append_chat("assistant", data.get("reply", "學習功能需要搭配資料集使用。"))
    except Exception as exc:
        _append_chat("assistant", f"學習功能呼叫失敗：{exc}")


def _client_timezone() -> str | None:
    """只附加裝置時區，無法取得時不影響聊天。"""
    try:
        return str(window.Intl.DateTimeFormat.new().resolvedOptions().timeZone)
    except Exception:
        return None


def _build_chat_card() -> Any:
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

    def _autosize(_evt: Any = None) -> None:
        # textarea 高度要先重置成 auto 才能讓 scrollHeight 反映「內容縮短
        # 後」該有的高度，不然只會單調往上長、刪字時高度不會跟著縮回去。
        chat_input.style.height = "auto"
        chat_input.style.height = f"{min(chat_input.scrollHeight, 160)}px"
        _update_command_menu()

    def _submit_current() -> None:
        text = chat_input.value.strip()
        if text:
            asyncio.ensure_future(send_chat(text))

    def _on_keydown(e: Any) -> None:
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

    def _on_blur(_e: Any) -> None:
        # 延遲關閉：選單項目的選取是掛在 mousedown（見 _render_command_menu()
        # 的說明），這裡照理不會搶在它前面關掉選單，多留一點緩衝純粹保險。
        async def _delayed_close() -> None:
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
    def _on_submit(e: Any) -> None:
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
