"""聊天輸入框的斜線指令與自動完成選單。

斜線指令——比照 lib/components/cli.py 的指令集（CLAUDE.md「指令規則」）。
/model、/character、/clear、/chat、/conversations、/help 這幾個不需要模型
或伺服器端檔案就能完成，直接在這個分頁裡處理、完全不打 /api/chat：
/model、/character 只是切換這個分頁自己保存的 _state（跟 CLI 的
state["force_mode"]／state["persona"] 同一個構想，只是活在瀏覽器分頁裡，
之後每則訊息隨 send_chat() 一起送給後端，見下面）；/clear、/chat、
/conversations 都已經有現成的函式可以直接呼叫。其餘（/open、/preview、
/memory、/learn、/resume、app/command/*.md 提示詞指令）沒有前端能自己
生出來的資料（伺服器端檔案、跨端共用的 session.json），維持送到後端
（見 web/backend/app.py 的 _run_local_command()）。

打 "/" 跳出的選單用 Tab／上下鍵操作，跟 lib/components/cli.py 的 SlashCommandCompleter、
lib/components/command.py 的 CommandPalette 同一套構想（CLAUDE.md「指令規則」#02）。
"""
from js import console
from pyodide.ffi import create_proxy
from collections.abc import Callable
from typing import Any
from ui_config import COMMANDS_URL, _dom, _state
from ui_markdown import _escape
from ui_dom import _is_admin, api_get, el
from ui_messages import _append_chat, _render_messages
from ui_pages import go
from ui_history import (
    export_conversation_markdown, fetch_conversations, new_conversation, switch_conversation,
)


_FRONTEND_ONLY_COMMANDS = {"model", "character", "clear", "chat", "conversations", "help"}
_PUBLIC_COMMANDS = {"clear", "chat", "help"}


def _model_modes() -> list[str]:
    return ((_state.get("commands") or {}).get("model_modes")) or ["auto", "sinco", "code", "nvidia"]


def _model_labels() -> dict[str, str]:
    return ((_state.get("commands") or {}).get("model_labels")) or {}


def _character_names() -> list[str]:
    return (((_state.get("commands") or {}).get("arg_suggestions")) or {}).get("character") or []


async def _load_commands() -> None:
    """開頁就先抓一次 /api/commands，快取進 _state["commands"]——斜線指令
    自動完成（見下面 _cmd_menu_options_for()）跟 /model、/character、/help
    都要用到這份清單，不用每打一個字就打一次 API。"""
    try:
        _state["commands"] = await api_get(COMMANDS_URL)
    except Exception as exc:
        console.error(f"load commands failed: {exc}")


def _set_model(mode: str) -> None:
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


def _run_model_command(arg: str) -> str:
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


def _run_character_command(arg: str) -> str:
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


def _run_clear_command() -> None:
    """比照 CLI 的 /clear：只清掉目前畫面上顯示的內容，不會動到後端存的
    對話紀錄（跟側邊欄「清除對話」按鈕的 clear_chat() 不是同一件事，那個
    會真的清空/覆寫伺服器端的訊息）。"""
    _render_messages([])
    return None


async def _run_chat_command() -> str:
    export_conversation_markdown()
    return "已下載目前對話為 Markdown 檔案。"


async def _run_conversations_command(arg: str) -> str | None:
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


def _run_help_command() -> str:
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


async def _run_frontend_command(name: str, arg: str) -> tuple[bool, str | None]:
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


def _cmd_menu_options_for(text: str) -> tuple[str | None, list[str]]:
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


def _close_command_menu() -> None:
    menu = _dom.get("cmd_menu")
    if menu is not None:
        menu.hidden = True
        menu.innerHTML = ""
    _state["cmd_menu_options"] = []
    _state["cmd_menu_index"] = -1
    _state["cmd_menu_kind"] = None


def _highlight_command_menu_item(index: int) -> None:
    menu = _dom.get("cmd_menu")
    if menu is None:
        return
    children = menu.children
    for i in range(children.length):
        children.item(i).classList.toggle("active", i == index)
    _state["cmd_menu_index"] = index


def _apply_command_menu_selection(index: int) -> None:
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


def _make_command_pick_handler(index: int) -> Callable[[Any], None]:
    def _handler(e: Any) -> None:
        e.preventDefault()
        _apply_command_menu_selection(index)
    return _handler


def _render_command_menu(kind: str | None, options: list[str]) -> None:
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


def _update_command_menu() -> None:
    text = _dom["chat_input"].value
    if not text.startswith("/") or "\n" in text:
        _close_command_menu()
        return
    kind, options = _cmd_menu_options_for(text)
    if not options:
        _close_command_menu()
        return
    _render_command_menu(kind, options)


def _move_command_menu_selection(delta: int) -> None:
    options = _state.get("cmd_menu_options") or []
    if not options:
        return
    index = (_state.get("cmd_menu_index", 0) + delta) % len(options)
    _highlight_command_menu_item(index)


def _on_model_change(event: Any) -> None:
    _set_model(event.target.value)


def _on_character_click() -> None:
    """有角色卡就直接跳出清單讓人選，沒有的話說明目前狀態。"""
    go("chat")
    if _character_names():
        _dom["chat_input"].value = "/character "
        _dom["chat_input"].focus()
        _update_command_menu()
    else:
        _append_chat("assistant", _run_character_command(""))
