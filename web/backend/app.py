"""FastAPI backend: serves the static frontend and a YOLO object-detection
endpoint that the browser posts webcam frames to.

Run:
    cd backend && python app.py
    # or: uvicorn app:app --reload --port 8000   (from inside backend/)
Then open http://localhost:8080/
"""

import asyncio, io, json, os, re, sys, tempfile, time, wave
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from contextvars import copy_context
from pathlib import Path
from weakref import WeakValueDictionary

BACKEND_DIR = Path(__file__).resolve().parent
# 真正會被瀏覽器執行的 PyScript 前端（index.html/style.css/action.py，以及
# 純 Python 的 gpu_info.py）在 admin/frontend/src/components/ 底下——
# web/frontend/src/components/ 是另一份給 Firebase 靜態網頁託管用的
# （見 web/firebase.json 的 "public": "frontend/src/components"），
# 不是這支後端要服務的對象，兩者不能混用。
FRONTEND_DIR = BACKEND_DIR.parent / "admin" / "frontend" / "src" / "components"
TRAINING_DIR = BACKEND_DIR.parent.parent / "tranning"
PROJECT_ROOT_DIR = BACKEND_DIR.parent.parent
# 斜線指令比照 lib/components/cli.py：角色卡跟共用 checkpoint 目錄、
# app/command/*.md 提示詞指令的來源路徑跟 CLI/GUI 完全一樣。
CHARACTERS_DIR = TRAINING_DIR / "characters"
CHARACTER_CHAT_DIR = CHARACTERS_DIR / "character_chat_runs"
COMMAND_DIR = PROJECT_ROOT_DIR / "app" / "command"
DEFAULT_PERSONA = "sinco"
# /model 的合法值，跟 CLI（cli.py 的 MODEL_MODES／MODEL_LABELS）同一套選項。
MODEL_MODES = ["auto", "sinco", "code", "nvidia"]
MODEL_LABELS = {
    "auto": "自動判斷（預設，程式碼問句自動轉去 code 模型）",
    "sinco": "一般聊天模型（強制，即使問句看起來像程式碼）",
    "code": "程式碼模型（強制，即使問句看起來不像程式碼）",
    "nvidia": "NVIDIA 雲端模型（外部 API，非本專案自訓練，需自行設定環境變數 NVIDIA_API_KEY）",
}
# /model nvidia 帶多輪上下文時最多回溯幾輪，跟 CLI 的 RESUME_HISTORY_CAP
# 同一個數字。
RESUME_HISTORY_CAP = 20
# memory_store.py：/memory 指令共用的持久記憶儲存（見下方 chat_endpoint 對
# "/memory"、"/learn" 的本機攔截），跟桌面 GUI（command.py）、CLI（cli.py）
# 用的是同一支模組、同一份 memory/memory.json，不是各端各自一份。
COMPONENTS_DIR = BACKEND_DIR.parent.parent / "lib" / "components"

sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(FRONTEND_DIR))
sys.path.insert(0, str(COMPONENTS_DIR))
# BACKEND_DIR 最後插入、排在 sys.path[0]——COMPONENTS_DIR 底下也有一支
# conversation_store.py（桌面 GUI/CLI 版，沒有 owner 欄位），插入順序原本
# 讓它排在 BACKEND_DIR 前面，導致 `import conversation_store` 一直載到
# lib/components 那份、不是這支後端自己維護的 web/backend/conversation_store.py
# （這兩份 API 過去刻意保持同步所以沒被發現）。這次新增對話紀錄的 owner
# 隔離只加在 web/backend 這份，必須先修好這個排序，不然新功能會直接呼叫
# 到沒有 owner 參數的舊函式而整個炸掉（TypeError）。
sys.path.insert(0, str(BACKEND_DIR))

import logging
from typing import Optional

import cv2
import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.requests import HTTPConnection
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(PROJECT_ROOT_DIR))
import gemma_web

import accounts
import admin_gui
import auto_learn
import content_guard
import conversation_store as convo_store
import live_api
import logging_setup
import notify_store
# session_store.py 沒有 web 專屬的 schema 差異（不像 conversation_store.py
# 多了 owner 欄位），直接吃 lib/components 那份共用檔案——/resume、/chat
# 兩個指令讀寫的是跟桌面 GUI／CLI 同一份 memory/session.json，不分來源，
# 這是使用者明確選擇的行為（比照 CLI）。
import session_store
import usage_store
import region_signals
from security_headers import PYSCRIPT_CSP, BodyLimitMiddleware, SecurityHeadersMiddleware, security_headers
from chats import DEFAULT_OUT_DIR, smart_reply_traced
import tools
from detector import detect, detect_photo, load_image
from function import read_as_chat_content
from gpu_info import get_gpu_info
from memory_store import CATEGORIES as MEMORY_CATEGORIES
from memory_store import add_memory, delete_memory, format_memories, list_memories

# Only these files are served. frontend/src/ (.env, component sources beyond
# these three) and frontend/data/ (basic_data.sql) must never be reachable
# over HTTP.
PUBLIC_FILES = {
    "index.html", "style.css", "action.py", "script.js",
    # action.py 拆出來的模組，index.html 的 files 也要列
    "ui_admin.py", "ui_chat.py", "ui_commands.py", "ui_config.py",
    "ui_dom.py", "ui_history.py", "ui_icons.py", "ui_markdown.py",
    "ui_messages.py", "ui_pages.py", "ui_panels.py", "ui_vision.py",
}

# 部署到子路徑後面（例如 Tailscale Serve 的 `--set-path=/AI-Module`）時，
# 反向代理原樣把完整路徑轉過來，後端這邊的路由也要掛在同一個前綴下才會對得
# 上；同域部署（Render.com、本機 localhost:8000 直接開）維持空字串跑在根目
# 錄，行為跟改之前完全一樣。用環境變數帶入，不寫死在程式碼裡，才能同一份
# app.py 同時給 Render 跟 Pi5 兩種部署方式用。
MOUNT_PREFIX = os.environ.get("MOUNT_PREFIX", "").rstrip("/")


# ═══════════════════════════════════════════════════════════════
# 使用者版與管理員版：同一個網址、同一份程式，登入的管理員看到全部功能，其他人一律是使用者版。
# 只在畫面上藏起來擋不住直接呼叫 API 的人，所以讀檔、記憶、選模型這些都在這裡擋。
# ═══════════════════════════════════════════════════════════════
PUBLIC_COMMANDS = ["chat", "clear", "help"]
PUBLIC_ERROR = "Sinco 暫時沒辦法處理，請稍後再試一次"
_log = logging.getLogger("sinco")
# 程式回覆裡「請執行 python xxx.py」這類給開發者看的說明
_DEV_HINT = re.compile(r"執行\s*`?python3? (?:-m )?(?:tranning|lib|web)[/.]")
# 連線失敗時附在後面的程式錯誤原文，例如「（URLError）」「：^TWII URLError: <urlopen error …>；SPY …」
_RAW_NETWORK_ERROR = re.compile(r"（[^（）\n]*\b(?:URL|HTTP|Connect|Connection|Timeout|SSL|OS)\w*Error\b[^（）\n]*）"
                                r"|(?<=無法下載外部市場的資料)：[^\n]*")
_NOT_TRAINED = ("模型尚未訓練", "Transformer 模型尚未訓練")


def _public_reply(reply: str) -> str:
    """使用者版的回答：拿掉給開發者看的說明；模型根本沒準備好就當成暫時不能用。"""
    if reply.startswith(_NOT_TRAINED):
        raise HTTPException(status_code=503, detail=reply)
    reply = _RAW_NETWORK_ERROR.sub("", reply)
    if not _DEV_HINT.search(reply):
        return reply
    kept = "\n".join(line for line in reply.split("\n") if not _DEV_HINT.search(line)).strip()
    return kept or "目前沒有這項資料，請換個方式問，或稍後再試。"


class ChatRequest(BaseModel):
    message: str
    client_timezone: Optional[str] = Field(default=None, max_length=128)
    # 沒帶 conversation_id 時維持原本無狀態行為（不寫入任何存檔）——只有
    # action.py 側邊欄「對話紀錄」這條新流程才會帶 id 進來，直接呼叫這支
    # API 的舊用法/其他呼叫端不會被逼著配合這個新功能。
    conversation_id: Optional[str] = None
    # /model、/character 選完之後由前端記住（跟 CLI 的 state["force_mode"]／
    # state["persona"] 是同一個構想，只是狀態放在瀏覽器分頁裡，不是後端某個
    # process），之後每次送訊息都帶著這兩個欄位，後端純粹照著用，不另外維護
    # per-client 的伺服器端狀態。預設值＝沒選過時的原本行為，完全不變。
    force_mode: str = "auto"
    persona: str = DEFAULT_PERSONA


class ConversationRenameRequest(BaseModel):
    title: str


class NotificationCreateRequest(BaseModel):
    message: str


def _resolve_client_id(request: HTTPConnection) -> str:
    """呼叫端是誰；對話紀錄、頻率與用量限制共用同一個 key。沒登入就不能用。

    使用者用帳號分開，才不會在同一個反向代理後面看到別人的對話。管理員的對話沿用來源 IP，
    以前存下來的紀錄才找得到。
    """
    if admin_gui.is_admin(request):
        return _client_ip(request)
    user = accounts.current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="請先登入")
    return accounts.client_id(user[0])


def _require_login(request: Request) -> None:
    _resolve_client_id(request)


def _require_admin(request: Request) -> None:
    """已登入的一般使用者回 403：App 看到 401 會當成登入過期而登出。"""
    if not admin_gui.is_admin(request) and accounts.current_user(request) is not None:
        raise HTTPException(status_code=403, detail="這個功能只有管理員能用")
    admin_gui.require_admin(request)


def _logged_in(connection: HTTPConnection) -> bool:
    return admin_gui.is_admin(connection) or accounts.current_user(connection) is not None


# 單一使用者一段時間內能送出的聊天請求數量上限。key 優先用 Google 帳號識別
# （見 _resolve_client_id），沒登入才退回來源 IP。狀態存在記憶體裡（重啟就重
# 置），跟這個專案「單機/私人用」的規模相符，不需要 Redis 之類的外部儲存。
CHAT_RATE_LIMIT = 20
MAX_MESSAGE_CHARS = 4000      # 用量上限是送出之後才扣，沒有這行的話最後一則可以貼上任意長度
CHAT_RATE_WINDOW_SEC = 60
MAX_BODY_BYTES = 45 * 1024 * 1024   # 所有路由的總上限；各路由另有更小的限制
_chat_request_log: dict[str, list[float]] = defaultdict(list)

def _client_ip(request: HTTPConnection) -> str:
    """request.client 的型別是 Address | None --不是純粹型別檢查器吹毛求疵,
    某些 ASGI 情境(例如測試用的 TestClient、某些反向代理設定) 下真的會是
    None。沒有真實來源位址時退回 "unknow"，讓 rate limit/用量統計照樣用
    一個固定 key 累加，不會直接丟 AttributeError。"""
    return request.client.host if request.client is not None else "unknown"

def _check_chat_rate_limit(client_ip: str, limit: int | None = None) -> None:
    now = time.time()
    log = _chat_request_log[client_ip]
    log[:] = [t for t in log if now - t < CHAT_RATE_WINDOW_SEC]
    if len(log) >= (CHAT_RATE_LIMIT if limit is None else limit):
        raise HTTPException(
            status_code=429,
            detail=f"請求過於頻繁，請 {CHAT_RATE_WINDOW_SEC} 秒後再試",
        )
    log.append(now)


def _start_charge(connection: HTTPConnection) -> str:
    """檢查頻率與字數上限，回傳這次用量要記在誰名下。

    登入的管理員沒有上限。用量另外記在管理員名下，不能算進來源 IP：
    同一台電腦或同一個反向代理後面的一般使用者會因此被擋。
    """
    if admin_gui.is_admin(connection):
        return usage_store.ADMIN_CLIENT_ID
    client_id = _resolve_client_id(connection)
    _check_chat_rate_limit(client_id)
    if usage_store.get_usage(client_id) >= usage_store.USAGE_CHAR_LIMIT:
        window_hours = usage_store.USAGE_WINDOW_SEC // 3600
        raise HTTPException(
            status_code=429,
            detail=f"已達 {window_hours} 小時內的字數使用上限（{usage_store.USAGE_CHAR_LIMIT} 字），請稍後再試",
        )
    return client_id


# ═══════════════════════════════════════════════════════════════
# 聊天模型與影像辨識不能直接在 async 路由裡跑：算完之前整個後端都停住，切換頁面、
# 讀對話紀錄、其他裝置全都要等。聊天、看圖、檔案處理各給一條專用執行緒，同類工作依序做，兩個問題不會
# 同時搶顯示卡，YOLO 也不會被兩條執行緒同時使用；排隊中的請求不占用共用執行緒池。
# ═══════════════════════════════════════════════════════════════
_ANSWERING = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sinco-answer")
_LOOKING = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sinco-look")
_speaking_turn = asyncio.Lock()   # 合成只用 CPU，一次一段，好幾個人同時聽也不會吃滿
_FILES = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sinco-files")   # /data 不可同時寫進同一個輸出資料夾


MAX_WAITING = 20          # 排在這之後的人要等好幾分鐘，不如直接請他晚點再試，也避免照片堆在記憶體裡
_waiting: Counter = Counter()


async def _run_on(worker: ThreadPoolExecutor, func, *args, **kwargs):
    if _waiting[worker] >= MAX_WAITING:
        raise HTTPException(status_code=429, detail="現在使用的人太多，請稍後再試")
    _waiting[worker] += 1
    try:
        return await asyncio.get_running_loop().run_in_executor(
            worker, lambda run=copy_context().run: run(func, *args, **kwargs))      # 帶著請求編號，紀錄才對得起來
    finally:
        _waiting[worker] -= 1


# 同一個對話一次只回答一題：第二題要等第一題的回覆存好，紀錄才不會變成「問、問、答、答」。
_conversation_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


# ═══════════════════════════════════════════════════════════════
# 斜線指令自動完成——跟 lib/components/cli.py 的 SlashCommandCompleter／
# _slash_commands()／_arg_suggestions() 同一套構想：這裡只負責「有哪些指令、
# 每個指令可以建議什麼引數值」這份清單資料本身（給前端 GET /api/commands
# 抓去畫 Tab／上下鍵選單），實際「打完指令會發生什麼事」分成兩邊——
# /model、/character、/clear、/chat、/conversations、/help 這幾個不需要模型
# 或伺服器端檔案的，前端 action.py 直接處理（不送到後端）；/open、/preview、
# /memory、/learn、/resume 跟 app/command/*.md 提示詞指令才會真的打
# /api/chat（見下面 _run_local_command()）。
# ═══════════════════════════════════════════════════════════════

router = APIRouter(prefix=MOUNT_PREFIX)

@router.post("/api/your-endpoint")
async def process_img(frame: UploadFile = File(...)):
    data = await frame.read()
    img_file = ""   # 根據選選擇的圖片檔案
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"Error:": "無法讀取到圖片影像"}

    width = int(img.shape[1] * 0.8)
    height = int(img.shape[0] * 0.5)
    resized_img = cv2.resize(img, (width, height))
    gary_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

    ok, encoded = cv2.imencode(".png", gary_img)
    if not ok:
        return {"error": "圖片無法進行解碼"}
    return Response(content=encoded.tobytes(), media_type="image/png")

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


@asynccontextmanager
async def _lifespan(_app):
    logging_setup.configure()              # 用 uvicorn app:app 啟動時不會經過檔案最下面
    for name, problem in _readiness().items():
        if problem:
            _log.error("還不能正常服務（%s）：%s", name, problem)
    if not (TRAINING_DIR / "gpt_chat_runs" / "model.pt").is_file():
        _log.warning("沒有聊天主模型 tranning/gpt_chat_runs，一般聊天會回 503，取得方式見 README")
    if admin_gui.admin_name() is None and not admin_gui.has_password_only():
        _log.warning("還沒設定管理員，請執行 python web/backend/admin_gui.py --set-password")
    try:
        yield
    finally:
        await run_in_threadpool(gemma_web.close)


# 不開放 /docs、/openapi.json：那是給開發者看的，會列出全部 API。
app = FastAPI(title="Sinco", lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.state.region_assessments = deque(maxlen=200)
router = APIRouter(prefix=MOUNT_PREFIX)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(BodyLimitMiddleware, limit=MAX_BODY_BYTES)
# 安全標頭（說明見 web/SECURITY.md）：越晚加入越外層，靜態檔、JSON、404、轉址都會帶到。
app.add_middleware(SecurityHeadersMiddleware, policy=PYSCRIPT_CSP)
app.add_middleware(logging_setup.RequestLogMiddleware, quiet_prefix=f"{MOUNT_PREFIX}/api/health")


# Starlette's default handler for an uncaught exception returns plain text
# ("Internal Server Error"), not JSON. script.js always calls res.json() on
# API responses, so a plain-text 500 makes fetch throw a confusing
# "Unexpected token 'I'..." (or, if the connection drops mid-crash,
# "Unexpected end of JSON input") instead of a readable error. Force every
# uncaught error on /api/* to still be valid JSON.
@app.exception_handler(Exception)
async def json_error_handler(request: Request, exc: Exception):
    # 未處理的例外在 middleware 之外回應，標頭要自己補。
    # 例外內容可能有檔案路徑，只給管理員看；完整錯誤照樣會印在後端視窗。
    detail = f"{type(exc).__name__}: {exc}" if admin_gui.is_admin(request) else PUBLIC_ERROR
    return JSONResponse(status_code=500, content={"detail": detail},
                        headers={**security_headers(PYSCRIPT_CSP), "X-Request-ID": logging_setup.request_id.get()})


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    """503 這類說明寫的是缺哪個模型、要執行什麼指令，使用者看不懂也處理不了。"""
    detail = exc.detail
    if exc.status_code >= 500 and not admin_gui.is_admin(request) and not request.url.path.startswith(f"{MOUNT_PREFIX}/api/admin/"):
        _log.warning("%s %s：%s", exc.status_code, request.url.path, detail)
        detail = PUBLIC_ERROR
    return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=exc.headers)


# ═══════════════════════════════════════════════════════════════
# 語音：原生 App／手機端把錄音丟上來轉文字、把回覆轉成聲音。辨識跟桌面版、CLI
# 用的是同一顆 speech_to_text.py，合成是本機的 lib/TaiwanTTS.py，都不連雲端。
# 模型沒訓練／沒下載時回 503 和原因，前端可以據此把麥克風按鈕停用。
# ═══════════════════════════════════════════════════════════════
MAX_PHOTO_BYTES = 40 * 1024 * 1024       # 手機兩億像素的 JPEG 約 30 MB
MAX_VOICE_BYTES = 10 * 1024 * 1024        # 16kHz 單聲道約 5 分鐘
MAX_VOICE_SECONDS = 60                    # 檔案小不代表錄音短：取樣率寫很低的檔案，重新取樣後會吃光記憶體
MAX_SPEAK_CHARS = 2000
MAX_PART_CHARS = 20000                    # 分段拿時每次只合成一小段，文章可以比較長
SPEAK_RATE_LIMIT = 30                     # 一篇回覆要拿好幾段，跟聊天分開算，才不會聽完就不能發問


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_PART_CHARS)
    voice: Optional[str] = None           # 不給就是台灣口音；"0"～"102" 是 Kokoro 的聲音編號
    part: Optional[int] = Field(default=None, ge=0)   # 只要第幾段（0 起算），總段數在回應標頭 X-Voice-Parts；不給就是整篇


def _transcribe(data: bytes) -> str:
    import speech_to_text as stt
    try:
        with wave.open(io.BytesIO(data)) as wf:
            rate, seconds = wf.getframerate(), wf.getnframes() / wf.getframerate()
        if not 8000 <= rate <= 192000:
            raise HTTPException(status_code=400, detail="錄音的取樣率要在 8000 到 192000 之間")
        if seconds > MAX_VOICE_SECONDS:
            raise HTTPException(status_code=413, detail=f"錄音太長，一次最多 {MAX_VOICE_SECONDS} 秒")
        waveform = stt.load_waveform(io.BytesIO(data))
    except (wave.Error, EOFError, ValueError, ZeroDivisionError) as exc:
        raise HTTPException(status_code=400, detail="只支援 16-bit PCM 的 WAV 音檔") from exc
    if stt._load(stt.DEFAULT_OUT_DIR) is None:
        raise HTTPException(status_code=503, detail="語音辨識模型尚未訓練")
    return stt.recognize_waveform(waveform)


def _synthesize(text: str, voice: int | None) -> list:
    from lib import TaiwanTTS
    try:
        return list(TaiwanTTS.reply_stream(text, voice))
    except RuntimeError as exc:           # 沒裝套件或沒下載聲音
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _wav_bytes(pieces: list) -> bytes:
    samples = np.concatenate([p for p, _ in pieces])
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(pieces[0][1])
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return out.getvalue()


@router.post("/api/voice/transcribe")
async def voice_transcribe_endpoint(request: Request, audio: UploadFile = File(...)):
    _check_chat_rate_limit(_resolve_client_id(request))
    data = await audio.read(MAX_VOICE_BYTES + 1)
    if len(data) > MAX_VOICE_BYTES:
        raise HTTPException(status_code=413, detail="錄音太長，請分段說")
    return {"text": await run_in_threadpool(_transcribe, data)}


@router.post("/api/voice/speak")
async def voice_speak_endpoint(payload: SpeakRequest, request: Request):
    from lib import KokoroTTS
    _check_chat_rate_limit(f"speak:{_resolve_client_id(request)}", SPEAK_RATE_LIMIT)
    if payload.part is None and len(payload.text) > MAX_SPEAK_CHARS:
        raise HTTPException(status_code=422, detail=f"一次最多唸 {MAX_SPEAK_CHARS} 字")
    if payload.voice is not None and not (payload.voice.isascii() and payload.voice.isdigit()):
        raise HTTPException(status_code=400, detail="voice 必須是聲音編號，例如 3")
    voice = int(payload.voice) if payload.voice is not None else None
    parts = KokoroTTS.parts(payload.text)
    wanted = parts if payload.part is None else parts[payload.part:payload.part + 1]
    pieces = []
    for part in wanted:                   # 一段一段排隊，長文章才不會讓其他人等它整篇唸完
        async with _speaking_turn:
            if await request.is_disconnected():
                return Response(status_code=499)   # 排隊時對方已經按停止，不用再算
            pieces += await run_in_threadpool(_synthesize, part, voice)
    if not pieces:
        raise HTTPException(status_code=400, detail="這段文字沒有可以唸的內容")
    return Response(content=await run_in_threadpool(_wav_bytes, pieces), media_type="audio/wav",
                    headers={"X-Voice-Parts": str(len(parts))})


@router.get("/api/health")
async def health():
    """程式還活著；三個 App 與網頁用這個判斷連不連得到。"""
    return {"status": "ok"}


def _readiness() -> dict[str, str | None]:
    """各項必要條件的問題，沒問題是 None。少了選用的模型不算：那些功能各自會回 503。"""
    def storage():
        convo_store.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=convo_store.MEMORY_DIR) as file:
            file.write(b"ok")

    def database():
        with closing(accounts._connect()) as db:
            db.execute("SELECT 1 FROM users LIMIT 1")

    def frontend():
        for name in PUBLIC_FILES:
            (FRONTEND_DIR / name).stat()

    problems = {}
    for check in (storage, database, frontend):
        try:
            check()
            problems[check.__name__] = None
        except Exception as exc:                 # 不論什麼原因，都代表現在不能服務
            problems[check.__name__] = f"{type(exc).__name__}: {exc}"
    return problems


@router.get("/api/health/ready")
def health_ready():
    """能不能正常服務，給 Docker、Render 與監控用；有問題回 503。不用登入，所以只說哪一項壞了，原因寫在紀錄裡。"""
    problems = _readiness()
    for name, problem in problems.items():
        if problem:
            _log.error("健康檢查沒通過（%s）：%s", name, problem)
    ready = not any(problems.values())
    return JSONResponse(status_code=200 if ready else 503, headers={"Cache-Control": "no-store"}, content={
        "status": "ready" if ready else "not_ready",
        "checks": {name: "error" if problem else "ok" for name, problem in problems.items()}})


@router.get("/api/features")
async def features_endpoint(request: Request):
    """給原生 App（desktop/、mobile/app/）判斷這台伺服器有哪些功能：App 每個
    功能按鈕各自宣告需要的路由，這裡沒列出就鎖住。新增路由會自動出現，不用
    另外登記。路徑不含 MOUNT_PREFIX。"""
    paths = {getattr(route, "path", "") for route in router.routes}
    paths = {path.removeprefix(MOUNT_PREFIX) for path in paths}
    if not admin_gui.is_admin(request):
        paths = {path for path in paths if path != "/api/gpu_info" and not path.startswith("/api/admin/")}
    return {"api_version": 1, "routes": sorted(p for p in paths if p.startswith(("/api/", "/ws/")))}


@router.get("/api/gpu_info", dependencies=[Depends(_require_admin)])
async def gpu_info_endpoint():
    return await run_in_threadpool(get_gpu_info)


@router.get("/api/commands")
async def commands_endpoint(request: Request):
    """前端斜線指令自動完成的資料來源（打 "/" 跳清單、打「/指令 」後再跳
    引數選項），一次抓齊，不用每敲一個字就打一次 API。"""
    if not admin_gui.is_admin(request):
        return {"commands": PUBLIC_COMMANDS, "arg_suggestions": {}, "model_modes": ["auto"], "model_labels": {"auto": "自動"}}
    commands = _slash_commands()
    return {
        "commands": commands,
        "arg_suggestions": {
            name: [*MODEL_MODES, gemma_web.MODE] if name == "model" and gemma_web.allowed(request)
            else _arg_suggestions(name)
            for name in commands if _arg_suggestions(name)
        },
        "model_modes": [*MODEL_MODES, gemma_web.MODE] if gemma_web.allowed(request) else MODEL_MODES,
        "model_labels": {**MODEL_LABELS, gemma_web.MODE: gemma_web.LABEL} if gemma_web.allowed(request) else MODEL_LABELS,
    }


def _detect_payload(connection, data: bytes, conf: float, find) -> dict:
    """/api/detect 與 /ws/detect 共用：管理員的畫面先過內容規則，再用 find 做物件偵測。"""
    image = load_image(data)
    if image is None:
        return {"detections": [], "width": 0, "height": 0, "error": "could not decode image"}
    h, w = image.shape[:2]
    reason = content_guard.block_reason(image) if admin_gui.is_admin(connection) else None
    if reason:
        return {"detections": [], "width": w, "height": h, "error": reason}
    return {"detections": find(image, conf=conf), "width": w, "height": h}


@router.post("/api/detect", dependencies=[Depends(_require_login)])
async def detect_frame(request: Request, frame: UploadFile = File(...), conf: float = Query(0.25, ge=0, le=1)):
    """單張照片用較準、認得較多東西的 detect_photo()；即時畫面要快，用 detect()。"""
    data = await frame.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(status_code=413, detail=f"照片太大（上限 {MAX_PHOTO_BYTES // 1024 // 1024} MB）")
    return await _run_on(_LOOKING, _detect_payload, request, data, conf, detect_photo)


@router.websocket("/ws/detect")
async def detect_stream(ws: WebSocket, conf: float = Query(0.35, ge=0, le=1)):
    # action.py 開一條連線就一直用（相機開著就不斷），取代原本 /api/detect
    # 每一格畫面都重開一次 HTTP 連線的做法——部署到 Pi5 這種效能較弱的裝置
    # 上，省掉的 TCP/TLS handshake 開銷對即時串流的延遲影響會比較明顯。
    if not _logged_in(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()
            try:
                result = await _run_on(_LOOKING, _detect_payload, ws, data, conf, detect)
            except Exception as exc:
                # 一格出錯不要斷線：畫面會停住，使用者也不知道為什麼
                _log.warning("即時偵測失敗：%s: %s", type(exc).__name__, exc)
                result = {"detections": [], "width": 0, "height": 0,
                          "error": exc.detail if isinstance(exc, HTTPException) and exc.status_code < 500 else PUBLIC_ERROR}
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass


@router.get("/api/conversations")
async def list_conversations_endpoint(request: Request):
    return convo_store.list_conversations(_resolve_client_id(request))


@router.post("/api/conversations")
async def create_conversation_endpoint(request: Request):
    return convo_store.create_conversation(_resolve_client_id(request))


@router.get("/api/conversations/{conversation_id}")
async def get_conversation_endpoint(conversation_id: str, request: Request):
    conv = convo_store.get_conversation(conversation_id, _resolve_client_id(request))
    if conv is None:
        raise HTTPException(status_code=404, detail="這段對話已經不存在，請開一段新的對話")
    return conv


@router.patch("/api/conversations/{conversation_id}")
async def rename_conversation_endpoint(conversation_id: str, payload: ConversationRenameRequest, request: Request):
    conv = convo_store.rename_conversation(conversation_id, payload.title, _resolve_client_id(request))
    if conv is None:
        raise HTTPException(status_code=404, detail="這段對話已經不存在，請開一段新的對話")
    return conv


@router.post("/api/conversations/{conversation_id}/clear")
async def clear_conversation_endpoint(conversation_id: str, request: Request):
    conv = convo_store.clear_messages(conversation_id, _resolve_client_id(request))
    if conv is None:
        raise HTTPException(status_code=404, detail="這段對話已經不存在，請開一段新的對話")
    return conv


@router.delete("/api/conversations/{conversation_id}")
async def delete_conversation_endpoint(conversation_id: str, request: Request):
    if not convo_store.delete_conversation(conversation_id, _resolve_client_id(request)):
        raise HTTPException(status_code=404, detail="這段對話已經不存在，請開一段新的對話")
    return {"status": "deleted"}


# 通知：action.py（admin 端）的「發送通知」彈窗呼叫 POST 寫入一筆，
# python.py（使用者端）的通知面板輪詢 GET 讀出來顯示。
@router.get("/api/notifications", dependencies=[Depends(_require_login)])
async def list_notifications_endpoint():
    return notify_store.list_notifications()


@router.post("/api/notifications", dependencies=[Depends(_require_admin)])
async def create_notification_endpoint(payload: NotificationCreateRequest):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    return notify_store.create_notification(payload.message.strip())


# 已讀狀態全站共用一份，所以只有管理員能改；使用者版的已讀記在自己的裝置上。
@router.post("/api/notifications/mark_all_read", dependencies=[Depends(_require_admin)])
async def mark_all_notifications_read_endpoint():
    return notify_store.mark_all_read()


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


async def _handle_local_command(message: str, admin: bool) -> tuple[str, str] | None:
    """會花時間的本機指令（看圖、資料分析、讀檔）移到執行緒；其他只讀寫小檔案，留在
    事件迴圈依序執行，紀錄檔才不會被兩個請求同時改寫。

    這些指令會讀這台電腦的檔案、記憶和對話紀錄，只有管理員能用。"""
    if not admin and message.startswith("/"):
        return "reply", "沒有這個指令。輸入 /help 可以看到能用的指令。"
    name = message[1:].partition(" ")[0].strip().lower() if message.startswith("/") else ""
    if name == "see":
        return await _run_on(_LOOKING, _run_local_command, message, admin=admin)
    if name in ("data", "open", "preview"):
        return await _run_on(_FILES, _run_local_command, message, admin=admin)
    return _run_local_command(message, admin=admin)


def _build_chat_history(conversation_id: str | None, client_id: str) -> list[tuple[str, str]]:
    """本地Transformer與明確選用的NVIDIA模式共用此歷史快照，
    history直接從這個對話已經存下來的訊息現算，不用
    像 CLI 那樣另外在記憶體維護一份 state["history"]——重新整理分頁、換一台
    裝置都還讀得到同一份，且 CLI 那份的建立時機（process 存活期間）在瀏覽器
    分頁這種隨時可能重整的環境下不夠可靠。"""
    if conversation_id is None:
        return []
    conv = convo_store.get_conversation(conversation_id, client_id)
    if conv is None:
        return []
    messages = conv["messages"]
    pairs, pending = [], None
    for message in messages:
        if message["role"] == "user":
            pending = message["content"]
        elif message["role"] == "assistant" and pending is not None:
            pairs.append((pending, message["content"]))
            pending = None
    return pairs[-RESUME_HISTORY_CAP:]


# 保留舊介面供既有呼叫與測試；本地Transformer也使用同一權限隔離的歷史快照。
_build_nvidia_history = _build_chat_history


@router.post("/api/chat")
async def chat_endpoint(payload: ChatRequest, request: Request):
    client_id = _resolve_client_id(request)
    usage_id = _start_charge(request)

    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    if len(payload.message) > MAX_MESSAGE_CHARS and not admin_gui.is_admin(request):
        raise HTTPException(status_code=413, detail=f"一次最多 {MAX_MESSAGE_CHARS} 個字，請分段傳送")

    use_gemma = payload.force_mode == gemma_web.MODE
    if use_gemma:
        if not (admin_gui.is_admin(request) and gemma_web.allowed(request)):
            raise HTTPException(status_code=403, detail="Gemma 只能由本機 Web 啟動器開啟。")
        if len(payload.message.strip()) > gemma_web.MAX_INPUT or "\x00" in payload.message:
            raise HTTPException(status_code=400, detail=f"Gemma 每次可輸入 1 到 {gemma_web.MAX_INPUT} 個字，不可含空字元。")

    # 不採信body國別/IP或X-Forwarded-For；代理來源由ASGI部署設定決定。
    assessment = region_signals.assess_region(payload.message, payload.client_timezone, _client_ip(request))
    request.state.region_assessment = assessment
    app.state.region_assessments.append(assessment)

    if payload.conversation_id is None:
        return await _answer_chat(payload, request, client_id, usage_id, use_gemma)
    async with _conversation_locks.setdefault(payload.conversation_id, asyncio.Lock()):
        return await _answer_chat(payload, request, client_id, usage_id, use_gemma)


# 「出一題」之後的「解題」「批改」要記得剛才那一題；tools.py 只記一題，多人同時使用時要分開記。
_quizzes: dict[str, dict] = {}


def _answer(owner: str, message: str, **options) -> tuple[str, str]:
    """在 _ANSWERING 執行緒裡依序執行，所以換上這個人的題目時不會影響別人。"""
    tools._last_quiz_problem = _quizzes.pop(owner, None)
    try:
        return smart_reply_traced(message, **options)
    finally:
        if tools._last_quiz_problem is not None:
            _quizzes[owner] = tools._last_quiz_problem
            if len(_quizzes) > 1000:
                del _quizzes[next(iter(_quizzes))]


async def _answer_chat(payload: ChatRequest, request: Request, client_id: str, usage_id: str, use_gemma: bool) -> dict:
    conversation_id = payload.conversation_id
    if conversation_id is not None:
        # 帶 conversation_id 上來就代表呼叫端要把這則訊息存進紀錄，必須先驗證
        # 這筆對話真的屬於目前這個呼叫端（用 IP 識別），不能讓別的呼叫端對
        # 別人的對話寫入訊息。沒帶 conversation_id 的舊式無狀態呼叫不受影響。
        if convo_store.get_conversation(conversation_id, client_id) is None:
            raise HTTPException(status_code=404, detail="這段對話已經不存在，請開一段新的對話")

    if conversation_id is not None and not use_gemma:
        # 上一次問到一半失敗時，問題已經存進紀錄了；App 按「再試一次」不要再存一份。
        previous = convo_store.get_conversation(conversation_id, client_id)["messages"][-1:]
        if not previous or (previous[0]["role"], previous[0]["content"]) != ("user", payload.message):
            convo_store.append_message(conversation_id, "user", payload.message)

    admin = admin_gui.is_admin(request)
    persona = (payload.persona.strip() if admin else "") or DEFAULT_PERSONA
    force_mode = gemma_web.MODE if use_gemma else "auto" if not admin else (
        payload.force_mode if payload.force_mode in MODEL_MODES else "auto")
    # 目前只有一個共用的 character_chat_runs（見 CLAUDE.md to-do #14），還沒
    # 做到「一個角色各自獨立聊天 checkpoint」——跟 cli.py 的 switch_character()
    # 同一個現況，sinco/預設人格才用 chat_runs，其餘角色一律共用同一個目錄。
    out_dir = DEFAULT_OUT_DIR if persona.lower() in ("sinco", "default", "reset") else CHARACTER_CHAT_DIR

    trace = "本機指令處理"
    outcome = await _handle_local_command(payload.message.strip(), admin=admin)
    if outcome is not None and outcome[0] == "reply":
        reply = outcome[1]
    else:
        model_message = outcome[1] if outcome is not None else payload.message
        if use_gemma:
            history = _build_chat_history(conversation_id, client_id)
            try:
                result = await run_in_threadpool(gemma_web.reply, model_message, history)
            except (gemma_web.LocalError, ValueError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            reply = result.text
            trace = gemma_web.usage_trace(result)
        else:
            history = _build_chat_history(conversation_id, client_id) if conversation_id and force_mode in ("auto", "sinco", "nvidia") else None
            trace, reply = await _run_on(_ANSWERING, _answer, client_id, model_message, out_dir=out_dir,
                                         force_mode=force_mode, history=history,
                                         character=None if out_dir == DEFAULT_OUT_DIR else persona,
                                         **({} if admin else {"public": True}))
            if not admin:
                reply = _public_reply(reply)
        # /open、app/command/*.md 提示詞指令這兩種才會真的問模型，比照 CLI
        # 的 ask_model()：只有「真的問過模型」的這一輪才落地到 session.json，
        # /memory、/learn、/resume 這種純本機指令不記錄（跟 CLI 行為一致，
        # 避免 /resume 重播畫面混進一堆指令雜訊）。
        # 那份紀錄是你自己的桌面版、CLI 共用的，其他人的對話不能混進去。
        if admin:
            session_store.record_turn(model_message, reply, persona=persona, mode=force_mode)

    # 用量算輸入+輸出的字元總和，比較貼近實際運算量——sinco 是字元級模型，
    # 沒有 subword/BPE token 這種單位（見 usage_store.py 開頭說明）。
    # 網址不算：一則新聞的連結就有幾百字，問七、八次股票就會用完一天的量。
    usage_store.add_usage(usage_id, len(payload.message) + len(re.sub(r"(\]\(<?)https?://[^\s)>]*", r"\1", reply)))

    if conversation_id is not None:
        if use_gemma:
            convo_store.append_message(conversation_id, "user", payload.message)
            convo_store.append_message(conversation_id, "assistant", reply)
        else:
            # 回答期間對話可能被清空或刪除，這時不要留下一則沒有問題的回答。
            current = convo_store.get_conversation(conversation_id, client_id)
            if current and current["messages"][-1:] and current["messages"][-1]["role"] == "user":
                convo_store.append_message(conversation_id, "assistant", reply)

    return {"reply": reply, "conversation_id": conversation_id, "trace": trace if admin else ""}


# 手機即時影像問答（/ws/live、/api/live/*）；接在通用靜態檔案路由之前。
# 用 lambda 包起來，測試替換 detect／smart_reply_traced 時才會生效；跟上面的路由共用同一條執行緒。
live_api.register(
    router,
    detect=lambda image: _run_on(_LOOKING, detect, image),
    chat=lambda text, history, connection: _run_on(
        _ANSWERING, _answer, _resolve_client_id(connection), text, history=history or None,
        **({} if admin_gui.is_admin(connection) else {"public": True})),
    logged_in=_logged_in,
    is_admin=lambda connection: admin_gui.is_admin(connection),
    clean=_public_reply,
    public_error=PUBLIC_ERROR,
    # 即時影像問答跟 /api/chat 共用同一份頻率限制與用量上限
    start_charge=_start_charge,
    add_usage=lambda usage_id, chars: usage_store.add_usage(usage_id, chars),
)


@router.get("/api/usage")
async def usage_endpoint(request: Request):
    """查詢呼叫端目前的用量 vs 上限，用來確認 rate limit／用量上限有沒有生效
    （例如手動測試，或之後接進 admin 端畫面）。"""
    admin = admin_gui.is_admin(request)
    return {
        "chars_used": usage_store.get_usage(usage_store.ADMIN_CLIENT_ID if admin else _resolve_client_id(request)),
        "unlimited": admin,
        "char_limit": usage_store.USAGE_CHAR_LIMIT,
        "window_hours": usage_store.USAGE_WINDOW_SEC // 3600,
    }


# 使用者註冊與登入（/api/account/*）
router.include_router(accounts.router)

# 管理員登入、自訂背景、使用量總覽（/api/admin/*）
admin_gui.register(router)


# 手機瀏覽器（例如三星瀏覽器）沒有桌面 DevTools 的「Disable cache」選項，
# 改完 action.py/index.html 之後使用者很難手動清快取，所以直接在回應加上
# no-cache：瀏覽器每次都要跟伺服器確認檔案有沒有變過（ETag/Last-Modified
# 條件式請求）才能用快取版本，不會再吃到修正前的舊版程式碼。
_NO_CACHE_HEADERS = {"Cache-Control": "no-cache"}


@router.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html", headers=_NO_CACHE_HEADERS)


# 電路工作台僅在本機明確開啟；接在通用靜態檔案路由之前。
if os.environ.get("AI_MODULE_CIRCUIT") == "1":
    from circuit_workbench import register as register_circuit
    register_circuit(router)


@router.get("/{filename}")
async def public_file(filename: str):
    if filename not in PUBLIC_FILES:
        raise HTTPException(status_code=404)
    return FileResponse(FRONTEND_DIR / filename, headers=_NO_CACHE_HEADERS)


app.include_router(router)

if MOUNT_PREFIX:
    # 直接用 Pi5 的區網 IP/hostname 打根目錄（沒有經過 tailscale serve 的
    # /AI-Module 前綴）方便測試時還能導到正確位置，不會只看到 404。
    @app.get("/")
    async def _root_redirect():
        return RedirectResponse(url=f"{MOUNT_PREFIX}/")


if __name__ == "__main__":
    import uvicorn
    logging_setup.configure()
    # Cloud Run (and most container platforms) inject the port to listen on
    # via $PORT; default to 8000 for local dev where it's unset.
    # 平常只讓這台電腦連得到；容器裡要設 HOST=0.0.0.0，外面才連得進來（見 web/Dockerfile）。
    uvicorn.run(app, host=os.environ.get("HOST") or "localhost", port=int(os.environ.get("PORT") or 8080),
                log_config=None, access_log=False)       # 紀錄格式由 logging_setup.py 決定
