"""對話泡泡：顯示訊息、複製，以及把回覆唸出來。"""
from pyscript import document, window
from js import console
from js import URL as _JsURL
from pyodide.ffi import create_proxy
import asyncio
import json as _json
from typing import Any
from ui_config import SPEAK_URL, _dom, _state
from ui_icons import ICONS
from ui_markdown import render_markdown
from ui_dom import ApiError, _js_opts, _read_api, _why, el, toast


def _copy_markdown(raw_text: str, btn: Any) -> None:
    """把一則回覆的原始 Markdown 文字（沒經過 render_markdown() 轉成 HTML
    的版本）複製到剪貼簿，按鈕短暫顯示 ✓ 當作回饋。"""
    async def _go() -> None:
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
_voice: dict[str, Any] = {"audio": None, "task": None, "ended": None, "unlocked": False, "warned": False}


def _auto_speak() -> bool:
    """要不要自動唸出新的回覆；沒選過時預設會唸。"""
    try:
        return str(window.localStorage.getItem("sinco-speak") or "1") == "1"
    except Exception:  # 瀏覽器禁止儲存
        return _state["auto_speak"]


def _on_speak_toggle(_event: Any) -> None:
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


def _sync_speak_toggle() -> None:
    on = _auto_speak()
    button = _dom["speak_toggle"]
    button.innerHTML = f'{ICONS["speak" if on else "mute"]}<span>{"唸出回覆" if on else "不唸出聲"}</span>'
    button.setAttribute("aria-pressed", "true" if on else "false")
    button.setAttribute("aria-label", "自動唸出回覆")


def _voice_audio() -> Any:
    if _voice["audio"] is None:
        audio = document.createElement("audio")

        def _finished(event: Any) -> None:
            ended = _voice["ended"]
            if ended and not ended.done():
                ended.set_result(event.type == "ended")

        finished = create_proxy(_finished)
        audio.addEventListener("ended", finished)
        audio.addEventListener("error", finished)
        _voice["audio"] = audio
    return _voice["audio"]


def _unlock_audio(_event: Any = None) -> None:
    """手機瀏覽器只准「點擊當下」播放過的播放器出聲；回覆要等幾秒才來，所以先播一段無聲的。"""
    if _voice["unlocked"] or _voice["task"]:
        return
    audio = _voice_audio()
    audio.src = _SILENCE
    playing = audio.play()

    async def _check() -> None:
        try:
            await playing
            _voice["unlocked"] = True
        except Exception:
            pass  # 下一次點擊再試

    asyncio.ensure_future(_check())


def stop_speaking() -> None:
    task, _voice["task"] = _voice["task"], None
    if task:
        task.cancel()


def speak(text: str, button: Any, auto: bool = False) -> None:
    """唸出一則回覆；正在唸的會先停下來。"""
    stop_speaking()
    if text.strip():
        _voice["task"] = asyncio.ensure_future(_speak(text[:20000], button, auto))


def _mark_speaking(button: Any, on: bool) -> None:
    button.classList.toggle("is-speaking", on)
    button.innerHTML = ICONS["stop" if on else "speak"]
    button.title = "停止" if on else "唸出來"
    button.setAttribute("aria-label", button.title)


class NothingToSay(ApiError):
    """整則回覆都是表情符號之類的，沒有字可以唸。"""


async def _fetch_speech(text: str, part: int, signal: Any) -> tuple[str, int]:
    """第 part 段的聲音網址，以及總共有幾段。"""
    resp = await window.fetch(SPEAK_URL, _js_opts({
        "method": "POST", "headers": {"Content-Type": "application/json"},
        "body": _json.dumps({"text": text, "part": part}), "signal": signal}))
    if resp.status == 400:
        raise NothingToSay("這則回覆沒有可以唸的內容")
    if not resp.ok:
        await _read_api(resp)
    return _JsURL.createObjectURL(await resp.blob()), int(resp.headers.get("X-Voice-Parts") or 1)


async def _speak(text: str, button: Any, auto: bool) -> None:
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


def _drop_speech(future: asyncio.Future) -> None:
    """沒用到的下一段：釋放記憶體；被取消的請求不算錯誤。"""
    if not future.cancelled() and not future.exception():
        _JsURL.revokeObjectURL(future.result()[0])


def _build_message_element(role: str, content: str) -> tuple[Any, Any]:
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

        def _on_copy(_e: Any, b: Any = bubble, btn: Any = copy_btn) -> None:
            _copy_markdown(b.getAttribute("data-raw-md") or "", btn)

        copy_btn.addEventListener("click", create_proxy(_on_copy))
        speak_btn = el("button", cls="msg-copy-btn msg-speak-btn", type="button")
        _mark_speaking(speak_btn, False)

        def _on_speak(_e: Any, b: Any = bubble, btn: Any = speak_btn) -> None:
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


def _append_chat(role: str, content: str, pending: bool = False) -> Any:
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


def _render_messages(messages: list[dict]) -> None:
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


def _append_trace(bubble: Any, trace: dict) -> None:
    if not isinstance(trace, (dict, str)) or not trace:
        return
    details = el("details", cls="reply-trace")
    if isinstance(trace, dict) and trace.get("type") == "local_gemma_usage":
        details.appendChild(el("summary", text="查看本輪 Token 用量"))

        def count(key: str) -> str:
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


def _build_chat_empty() -> Any:
    empty = el("div", cls="chat-empty", id="chatEmpty")
    # 切到新對話時 Sinco 的狀態可能正在變，直接沿用側邊欄那一顆的表情
    logo = document.querySelector(".sidebar-brand sinco-orb")
    empty.appendChild(el("sinco-orb", mood=logo.getAttribute("mood") if logo else "thinking"))
    empty.appendChild(el("h2", text="從哪裡開始？"))
    prompts = el("div", cls="starter-prompts")
    for question in ("你懂得股票投資嗎？", "什麼是交叉熵損失？", "名詞解釋什麼是 RAG"):
        button = el("button", cls="btn-soft", type="button", text=question)

        def _choose(_e: Any, value: str = question) -> None:
            _dom["chat_input"].value = value
            _dom["chat_input"].focus()

        button.addEventListener("click", create_proxy(_choose))
        prompts.appendChild(button)
    empty.appendChild(prompts)
    return empty
