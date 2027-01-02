"""側邊欄的對話紀錄：列出、切換、改名、刪除，以及匯出 Markdown。

清單接後端存檔。匯出則直接讀畫面上的 chat_log，所以還沒有對話編號時也能匯出當下看到的內容。
"""
from pyscript import document, window
from js import console, Blob
from js import URL as _JsURL
from pyodide.ffi import create_proxy, to_js
import asyncio
from collections.abc import Callable
from typing import Any
from ui_config import CONVERSATIONS_URL, _dom, _state
from ui_icons import ICONS
from ui_dom import _js_opts, _why, api_delete, api_get, api_patch, api_post, el, svg_span, toast
from ui_messages import _render_messages
from ui_pages import _close_mobile_sidebar, go


async def fetch_conversations() -> list[dict]:
    return await api_get(CONVERSATIONS_URL)


async def refresh_history_list() -> None:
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


async def switch_conversation(conversation_id: str) -> None:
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


async def new_conversation() -> None:
    conv = await api_post(CONVERSATIONS_URL, {})
    _state["conversation_id"] = conv["id"]
    _disarm_clear()
    _render_messages([])
    _close_mobile_sidebar()
    await refresh_history_list()


async def delete_conversation_item(conversation_id: str) -> None:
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


async def rename_conversation_item(conversation_id: str, title: str) -> None:
    try:
        await api_patch(f"{CONVERSATIONS_URL}/{conversation_id}", {"title": title})
    except Exception as exc:
        console.error(f"rename conversation failed: {exc}")
        toast(f"沒有改名：{_why(exc)}")
        return
    await refresh_history_list()


def _close_open_menu() -> None:
    """關掉目前開著的 chat-item 下拉選單（重新命名／刪除），沒有開著的話
    就什麼都不做——document 層級的關閉監聽器跟每次開新選單前都會呼叫這支，
    所以要能在「本來就沒開」的情況下安全地重複呼叫。"""
    menu = _state.get("open_menu")
    if menu is not None:
        menu.remove()
    _state["open_menu"] = None
    _state["open_menu_id"] = None


def _start_rename(title_el: Any, conversation_id: str, current_title: str) -> None:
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

    def _finish(commit: bool) -> None:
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

    def _on_keydown(e: Any) -> None:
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


def _open_item_menu(item: Any, title_el: Any, conversation_id: str, current_title: str, anchor_btn: Any) -> None:
    _close_open_menu()

    menu = el("div", cls="chat-item-menu")
    rename_btn = el("button", cls="chat-item-menu-item", html=f'{ICONS["edit"]}<span>重新命名</span>')
    delete_btn = el("button", cls="chat-item-menu-item danger", html=f'{ICONS["clear"]}<span>刪除對話</span>')

    def _on_rename(e: Any) -> None:
        e.stopPropagation()
        _close_open_menu()
        _start_rename(title_el, conversation_id, current_title)

    def _on_delete(e: Any) -> None:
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


def _render_history_list(conversations: list[dict]) -> None:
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

        def _make_switch_handler(cid: str) -> Callable[[Any], None]:
            def _handler(_e: Any) -> None:
                go("chat")
                asyncio.ensure_future(switch_conversation(cid))
            return _handler

        def _make_more_handler(it: Any, t_el: Any, cid: str, title: str, btn: Any) -> Callable[[Any], None]:
            def _handler(e: Any) -> None:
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


async def _init_conversations() -> None:
    try:
        conversations = await fetch_conversations()
        if conversations:
            await switch_conversation(conversations[0]["id"])
        else:
            await new_conversation()
    except Exception as exc:
        console.error(f"init conversations failed: {exc}")


def _start_conversations() -> None:
    _state["conversations_ready"] = asyncio.ensure_future(_init_conversations())


def _on_clear_click(_event: Any) -> None:
    """清除會刪掉伺服器上的訊息，所以要按兩次。"""
    button = _dom["clear_btn"]
    if button.classList.contains("is-armed"):
        _disarm_clear()
        asyncio.ensure_future(clear_chat())
        return
    button.classList.add("is-armed")
    button.lastElementChild.textContent = "再按一次清除"
    window.setTimeout(_dom["clear_disarm"], 3000)


def _disarm_clear(*_args: Any) -> None:
    _dom["clear_btn"].classList.remove("is-armed")
    _dom["clear_btn"].lastElementChild.textContent = "清除"


async def clear_chat() -> None:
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


def _download_text_file(filename: str, text: str) -> None:
    blob = Blob.new(to_js([text]), _js_opts({"type": "text/markdown;charset=utf-8"}))
    url = _JsURL.createObjectURL(blob)
    anchor = el("a")
    anchor.href = url
    anchor.setAttribute("download", filename)
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    _JsURL.revokeObjectURL(url)


def _build_markdown_from_chat_log() -> str:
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


def export_conversation_markdown() -> None:
    chat_log = _dom.get("chat_log")
    if chat_log is None or chat_log.querySelector(".message") is None:
        return
    title = _dom["chat_title"].textContent or "對話"
    _download_text_file(f"{title}.md", _build_markdown_from_chat_log())
