"""不經過模型的斜線指令：/memory、/learn、/resume、/see、/data、/open、/preview，以及給前端自動完成用的清單。

這些指令會讀這台電腦的檔案，權限與排隊由 app.py 的 _handle_local_command() 檢查，不要在別處直接呼叫。
"""
import json
from pathlib import Path
import auto_learn
import content_guard
import session_store
from detector import load_image
from function import read_as_chat_content
from memory_store import CATEGORIES as MEMORY_CATEGORIES
from memory_store import add_memory, delete_memory, format_memories, list_memories

# 斜線指令比照 lib/components/cli.py：角色卡跟共用 checkpoint 目錄、
# app/command/*.md 提示詞指令的來源路徑跟 CLI/GUI 完全一樣。
CHARACTERS_DIR = Path(__file__).resolve().parents[2] / "tranning" / "characters"
CHARACTER_CHAT_DIR = CHARACTERS_DIR / "character_chat_runs"
COMMAND_DIR = Path(__file__).resolve().parents[2] / "app" / "command"
# /model 的合法值，跟 CLI（cli.py 的 MODEL_MODES／MODEL_LABELS）同一套選項。
MODEL_MODES = ["auto", "sinco", "code", "nvidia"]
MODEL_LABELS = {
    "auto": "自動判斷（預設，程式碼問句自動轉去 code 模型）",
    "sinco": "一般聊天模型（強制，即使問句看起來像程式碼）",
    "code": "程式碼模型（強制，即使問句看起來不像程式碼）",
    "nvidia": "NVIDIA 雲端模型（外部 API，非本專案自訓練，需自行設定環境變數 NVIDIA_API_KEY）",
}

_BUILTIN_SLASH_COMMANDS = {
    "help", "clear", "open", "preview", "character", "memory", "model", "resume", "chat", "conversations", "learn",
}


def _character_names() -> list[str]:
    """人物卡的 name 清單，來自 character_model.py --build 產生的
    tranning/characters/*.json——跟 cli.py 的 _character_names() 讀的是同一批
    檔案。"""
    if not CHARACTERS_DIR.exists():
        return []
    names = []
    for path in CHARACTERS_DIR.glob("*.json"):
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if card.get("name"):
            names.append(card["name"])
    return sorted(names)


def _markdown_commands() -> list[str]:
    if not COMMAND_DIR.exists():
        return []
    return sorted(p.stem for p in COMMAND_DIR.glob("*.md"))


def _slash_commands() -> list[str]:
    return sorted(_BUILTIN_SLASH_COMMANDS | set(_markdown_commands()))


def _arg_suggestions(name: str) -> list[str] | None:
    if name == "character":
        return _character_names()
    if name == "memory":
        return ["list", "add", "del"]
    if name == "learn":
        return ["list", "approve", "reject"]
    if name == "model":
        return MODEL_MODES
    if name == "resume":
        return ["clear"]
    if name == "conversations":
        return ["list", "new", "open"]
    return None


# /memory、/learn 是跟桌面 GUI（command.py 的 CommandPalette._run_memory/
# _run_learn）、CLI（cli.py 的 run_memory/run_learn）同一套本機、非模型指令，
# 邏輯搬過來這裡沿用同一份 memory_store.py / auto_learn.py 存檔。在這之前
# /api/chat 沒有攔截任何 "/" 開頭的訊息，導致 action.py 側邊欄「記憶」「學習」
# 按鈕送出的 "/memory"、"/learn" 字串被當成一般句子直接餵給 smart_reply()，
# 讓還沒訓練好、字元級的 sinco 模型輸出「ho onco he he he he he」這類無意義
# 重複字元（診斷依據：使用者回報按下「記憶」按鈕出現這段亂碼）。
def _run_memory_command(arg: str) -> str:
    sub, _, rest = arg.partition(" ")
    sub, rest = sub.strip().lower(), rest.strip()

    if sub in ("", "list"):
        category = rest.lower() or None
        if category and category not in MEMORY_CATEGORIES:
            return f"未知分類：{category}（可用：{', '.join(MEMORY_CATEGORIES)}）"
        return format_memories(list_memories(category))

    if sub == "add":
        category, _, text = rest.partition(" ")
        try:
            entry = add_memory(category, text)
        except ValueError as exc:
            return str(exc)
        return f"已新增記憶 [{entry['id']}]：{entry['text']}"

    if sub in ("del", "delete"):
        if delete_memory(rest):
            return f"已刪除記憶 [{rest}]"
        return f"找不到記憶 id：{rest}"

    return (
        "用法：\n"
        "  /memory                    列出全部記憶\n"
        "  /memory list <分類>        列出指定分類\n"
        f"  /memory add <分類> <內容>  新增（分類：{', '.join(MEMORY_CATEGORIES)}）\n"
        "  /memory del <id>           刪除"
    )


def _run_learn_command(arg: str) -> str:
    sub, _, rest = arg.partition(" ")
    sub, rest = sub.strip().lower(), rest.strip()

    if sub in ("", "list"):
        return auto_learn.format_candidates(auto_learn.list_candidates())

    if sub == "approve":
        if auto_learn.approve_candidate(rest):
            return f"已核准並寫入 data/dialogue/pairs.json：[{rest}]（尚未重訓，記得之後手動執行 chats.py）"
        return f"找不到候選 id：{rest}"

    if sub == "reject":
        if auto_learn.reject_candidate(rest):
            return f"已捨棄候選：[{rest}]"
        return f"找不到候選 id：{rest}"

    return (
        "用法：\n"
        "  /learn                 列出目前待審核的候選學習內容\n"
        "  /learn approve <id>    核准並寫入 data/dialogue/pairs.json\n"
        "  /learn reject <id>     捨棄候選"
    )


def _run_resume_command(arg: str) -> str:
    """/resume [clear]：跟 lib/components/cli.py 的 run_resume() 讀寫同一份
    memory/session.json（不分 GUI／CLI／web，見上面 import session_store 的
    說明）。只是「唸出來給你看」，不會重新送進 smart_reply_traced()，所以
    這裡不呼叫任何模型，也不會另外寫回 session_store（純檢視動作）。"""
    sub = arg.strip().lower()
    if sub in ("clear", "reset"):
        session_store.clear_session()
        return "已清除記錄下的對話（下次聊出新內容後，主旨會依新內容重新產生）"

    entries = session_store.load_session()
    if not entries:
        return "目前沒有記錄下的對話（還沒聊過，或紀錄已被清除）"

    subject = session_store.session_subject(entries)
    lines = [f"還原對話紀錄（共 {len(entries)} 輪，主旨：{subject}，最後更新於 {entries[-1]['created_at']}）", ""]
    for entry in entries:
        lines.append(f"你：{entry['user']}")
        lines.append(f"{entry['persona']}：{entry['reply']}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _run_local_command(message: str, admin: bool = False) -> tuple[str, str] | None:
    """回傳 ("reply", 文字) 代表這個指令有自己的固定回覆，不經過模型；回傳
    ("ask", 文字) 代表要把「文字」這個替換過的內容送進 smart_reply_traced()
    當成問句（/open、app/command/*.md 提示詞指令）；回傳 None 代表不是本機
    指令，維持原本直接把使用者輸入送給模型的行為。

    /model、/character、/clear、/chat、/conversations、/help 這幾個 CLI
    也有的斜線指令，web 版刻意留在前端（action.py）直接處理、不會送到這裡：
    它們要嘛只是切換前端自己保存的 state（模式／人格，隨 ChatRequest.force_mode
    /persona 帶來即可，不需要往返這支函式），要嘛已經有現成的前端函式可以
    直接呼叫（清空畫面、匯出 Markdown、切換/新增對話紀錄），不需要打
    /api/chat。萬一還是有人直接呼叫 API 送這幾個名字上來，下面最後那個
    「未知指令」分支會接住，不會被誤送進模型當一般句子。
    """
    if not message.startswith("/"):
        return None
    name, _, arg = message[1:].partition(" ")
    name, arg = name.strip().lower(), arg.strip()

    if name == "memory":
        return "reply", _run_memory_command(arg)
    if name == "learn":
        return "reply", _run_learn_command(arg)
    if name == "resume":
        return "reply", _run_resume_command(arg)

    if name == "see":
        from lib.components.see_image import see_image
        if admin:
            # 路徑解析與讀圖方式跟 see_image() 一致；讀不到時交給它回報原因。
            image = load_image(Path(arg.strip().strip('"')).expanduser()) if arg else None
            reason = content_guard.block_reason(image) if image is not None else None
            if reason:
                return "reply", reason
        return "reply", see_image(arg)

    if name == "data":
        from lib.components.data_tools import run_data
        return "reply", run_data(arg)

    if name == "open":
        if not arg:
            return "reply", "用法：/open <伺服器上的檔案路徑>"
        path = Path(arg).expanduser()
        if not path.is_file():
            return "reply", f"找不到檔案：{path}"
        return "ask", read_as_chat_content(path)

    if name == "preview":
        if not arg:
            return "reply", "用法：/preview <伺服器上的檔案路徑>"
        path = Path(arg).expanduser()
        if not path.is_file():
            return "reply", f"找不到檔案：{path}"
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return "reply", f"讀取失敗：{exc}"
        return "reply", f"--- {path.name} ---\n\n{text}"

    md_path = COMMAND_DIR / f"{name}.md"
    if md_path.exists():
        return "ask", read_as_chat_content(md_path)

    if name in _BUILTIN_SLASH_COMMANDS:
        return "reply", f"/{name} 由前端介面直接處理，不會呼叫後端（如果你是直接呼叫 API，請改用前端畫面操作）"

    return "reply", f"未知指令：/{name}（輸入 /help 查看可用指令）"
