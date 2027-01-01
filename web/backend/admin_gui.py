"""管理員專屬：登入、自訂背景、使用量總覽。

為什麼需要密碼：`web/admin/` 只是資料夾名稱，後端原本對所有連得上的人都送出
同一份介面，沒有任何「管理員」身分。也不能用「來自 127.0.0.1」判斷，因為
Tailscale Serve 這類反向代理轉進來的連線，來源一樣是 127.0.0.1。

第一次使用先在跑後端的電腦設定帳號與密碼（密碼只存 scrypt 雜湊，不碰 .env）：
    python web/backend/admin_gui.py --set-password
只想設定或更換帳號、密碼不變：
    python web/backend/admin_gui.py --set-username
沒設定密碼時，所有管理功能一律關閉（fail closed）。加入帳號之前就設定好密碼的，
在設定帳號之前仍可只用密碼登入，不會被鎖在外面。

登入狀態存在記憶體，後端重啟或改密碼後要重新登入。
"""

import hashlib
import hmac
import io
import json
import os
import secrets
import tempfile
import threading
import time
import unicodedata
import warnings
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StrictBool, StrictInt
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection

import content_guard
import usage_store

MEMORY_DIR = Path(__file__).resolve().parents[2] / "memory"
AUTH_PATH = MEMORY_DIR / "admin_auth.json"
SETTINGS_PATH = MEMORY_DIR / "admin_gui.json"
BACKGROUND_PATH = MEMORY_DIR / "admin_background.jpg"

COOKIE_NAME = "sinco_admin"
SESSION_SEC = 12 * 60 * 60
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_LEN = 256
MAX_USERNAME_LEN = 64
LOGIN_LIMIT = 5
LOGIN_WINDOW_SEC = 60

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_SIDE = 2560
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")

# 介面文字固定是淺色（style.css 的 --ink），太亮的背景會讓字看不見。
TEXT_COLOR = "#eaf3ed"
MIN_CONTRAST = 4.5
# 60% 黑色遮罩時，就算圖片全白，文字對比仍有 4.5 以上。
MIN_DIM = 60
MAX_DIM = 95

DEFAULT_SETTINGS = {
    "background": "default",
    "color": "#151918",
    "dim": 75,
    "show_usage": True,
    "image_version": 0,  # 0 代表還沒上傳過圖片
}

_lock = threading.Lock()
_sessions: dict[str, tuple[float, tuple]] = {}  # token → (到期時間, 登入當時的帳號密碼設定)
_login_attempts: list[float] = []


# ── 檔案 ──────────────────────────────────────────────────────

def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_atomic(path: Path, data: bytes) -> None:
    """先寫暫存檔再換名，寫到一半當機也不會留下壞檔。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_json(path: Path, data: dict) -> None:
    _write_atomic(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))


# ── 帳號密碼與登入狀態 ────────────────────────────────────────────

def hash_password(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1).hex()


def normal_username(username: str) -> str:
    """全半形、大小寫、前後空白都不影響登入，手機鍵盤自動大寫也能通過。"""
    return unicodedata.normalize("NFKC", username).strip().casefold()


def _checked_username(username: str) -> str:
    username = username.strip()
    if not normal_username(username) or len(username) > MAX_USERNAME_LEN or not username.isprintable():
        raise ValueError(f"帳號長度需為 1 到 {MAX_USERNAME_LEN} 個字元，且不能含有控制字元")
    return username


def set_username(username: str) -> None:
    """設定或更換帳號，密碼不變。"""
    credentials = _credentials()
    if credentials is None:
        raise ValueError("尚未設定密碼，請先執行 --set-password")
    salt, digest, _ = credentials
    _write_json(AUTH_PATH, {"username": _checked_username(username), "salt": salt.hex(), "hash": digest})


def set_password(username: str, password: str) -> None:
    username = _checked_username(username)
    if not MIN_PASSWORD_LEN <= len(password) <= MAX_PASSWORD_LEN:
        raise ValueError(f"密碼長度需為 {MIN_PASSWORD_LEN} 到 {MAX_PASSWORD_LEN} 個字元")
    salt = secrets.token_bytes(16)
    _write_json(AUTH_PATH, {"username": username, "salt": salt.hex(), "hash": hash_password(password, salt)})


def _credentials() -> tuple[bytes, str, str | None] | None:
    """(鹽, 密碼雜湊, 帳號)；帳號是 None 代表檔案是加入帳號之前建立的，只有密碼。"""
    data = _read_json(AUTH_PATH)
    try:
        salt, digest = bytes.fromhex(data["salt"]), data["hash"]
        username = _checked_username(data["username"]) if "username" in data else None
        if len(salt) == 16 and len(bytes.fromhex(digest)) == 64:
            return salt, digest, username
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def admin_name() -> str | None:
    """管理員的帳號；還沒設定就是 None。"""
    credentials = _credentials()
    return credentials[2] if credentials else None


def has_password_only() -> bool:
    """加入帳號之前設定的舊檔，帳號留空也能登入。"""
    return _credentials() is not None and admin_name() is None


def is_https(request: HTTPConnection) -> bool:
    return "https" in (request.url.scheme, request.headers.get("x-forwarded-proto"))


def is_admin(request: HTTPConnection) -> bool:
    token = request.cookies.get(COOKIE_NAME)
    credentials = _credentials()
    if not token or credentials is None:
        return False
    with _lock:
        session = _sessions.get(token)
        if session is None:
            return False
        expires, used = session
        if time.time() >= expires or used != credentials:
            del _sessions[token]
            return False
    return True


def require_admin(request: Request) -> None:
    if not is_admin(request):
        raise HTTPException(status_code=401, detail="需要管理員登入")


def _count_login_attempt() -> None:
    """全站共用一個計數：反向代理後面所有人的來源 IP 都相同，分 IP 沒有意義。
    驗證密碼之前就先計數，同時送出大量請求也繞不過去。"""
    now = time.time()
    with _lock:
        _login_attempts[:] = [t for t in _login_attempts if now - t < LOGIN_WINDOW_SEC]
        if len(_login_attempts) >= LOGIN_LIMIT:
            raise HTTPException(status_code=429, detail=f"登入嘗試太多次，請 {LOGIN_WINDOW_SEC} 秒後再試")
        _login_attempts.append(now)


# ── 介面設定 ──────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str = Field(default="", max_length=MAX_USERNAME_LEN)
    password: str = Field(max_length=MAX_PASSWORD_LEN)


class GuiSettings(BaseModel):
    background: Literal["default", "color", "image"]
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    dim: StrictInt = Field(ge=MIN_DIM, le=MAX_DIM)
    show_usage: StrictBool


def _luminance(color: str) -> float:
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first: str, second: str) -> float:
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def load_settings() -> dict:
    """設定檔不存在、壞掉或欄位不合法時退回預設，不讓介面整個打不開。"""
    data = _read_json(SETTINGS_PATH)
    try:
        settings = GuiSettings(**{key: data[key] for key in GuiSettings.model_fields}).model_dump()
    except (KeyError, ValueError):
        settings = {key: DEFAULT_SETTINGS[key] for key in GuiSettings.model_fields}
    version = data.get("image_version")
    has_image = type(version) is int and version > 0 and BACKGROUND_PATH.is_file()
    settings["image_version"] = version if has_image else 0
    if settings["background"] == "image" and not has_image:
        settings["background"] = "default"
    return settings


def _convert_image(data: bytes) -> bytes:
    """重新編碼成 JPEG：只留下像素，去掉 EXIF（含拍照地點）與夾帶內容。"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=IMAGE_FORMATS) as image:
                # open() 只讀檔頭，先擋尺寸再解碼，避免小檔案解開後吃光記憶體。
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="圖片尺寸太大（上限 4000 萬像素）")
                image = ImageOps.exif_transpose(image)
                image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
                output = io.BytesIO()
                image.convert("RGB").save(output, "JPEG", quality=88)
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:  # 尺寸誇張到 Pillow 自己在 open() 就拒絕
        raise HTTPException(status_code=413, detail="圖片尺寸太大（上限 4000 萬像素）") from exc
    except Exception as exc:  # Pillow 對壞檔會丟出多種例外
        raise HTTPException(status_code=400, detail="無法讀取圖片，請使用 JPG、PNG 或 WebP") from exc
    return output.getvalue()


# ── 路由 ──────────────────────────────────────────────────────

def no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


public = APIRouter(prefix="/api/admin", dependencies=[Depends(no_store)])
private = APIRouter(prefix="/api/admin", dependencies=[Depends(require_admin), Depends(no_store)])


@public.get("/session")
def session_endpoint(request: Request):
    credentials = _credentials()
    result = {"authenticated": is_admin(request), "configured": credentials is not None}
    if result["authenticated"] and credentials:
        result["username"] = credentials[2]  # 帳號只給已登入的人看
    return result


@public.post("/login")
def login_endpoint(payload: LoginRequest, request: Request, response: Response):
    credentials = _credentials()
    if credentials is None:
        raise HTTPException(
            status_code=503,
            detail="尚未設定管理員帳號與密碼，請在後端電腦執行 python web/backend/admin_gui.py --set-password",
        )
    _count_login_attempt()
    salt, digest, username = credentials
    # 帳號錯也照樣算密碼雜湊，而且訊息相同，看不出錯的是哪一個。
    password_ok = hmac.compare_digest(hash_password(payload.password, salt), digest)
    username_ok = username is None or hmac.compare_digest(
        *(normal_username(name).encode("utf-8") for name in (payload.username, username)))
    if not (password_ok and username_ok):
        raise HTTPException(status_code=401, detail="帳號或密碼錯誤")
    token, now = secrets.token_urlsafe(32), time.time()
    with _lock:
        _login_attempts.clear()
        for old in [t for t, (expires, _) in _sessions.items() if now >= expires]:
            del _sessions[old]
        _sessions[token] = (now + SESSION_SEC, credentials)
    response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SEC, httponly=True, samesite="strict", secure=is_https(request))
    return {"authenticated": True}


@public.post("/logout")
def logout_endpoint(request: Request, response: Response):
    with _lock:
        _sessions.pop(request.cookies.get(COOKIE_NAME, ""), None)
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="strict")
    return {"authenticated": False}


@private.get("/gui")
def get_gui_endpoint():
    with _lock:
        return load_settings()


@private.put("/gui")
def put_gui_endpoint(payload: GuiSettings):
    if payload.background == "color" and contrast(payload.color, TEXT_COLOR) < MIN_CONTRAST:
        raise HTTPException(status_code=400, detail="這個顏色太亮，淺色文字會看不清楚，請選深一點的顏色")
    with _lock:
        version = load_settings()["image_version"]
        if payload.background == "image" and not version:
            raise HTTPException(status_code=400, detail="請先上傳背景圖片")
        _write_json(SETTINGS_PATH, {**payload.model_dump(), "image_version": version})
        return load_settings()


@private.get("/background")
def get_background_endpoint():
    # 一次讀進記憶體，讀取途中換圖也不會送出半新半舊的內容。
    try:
        data = BACKGROUND_PATH.read_bytes()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="尚未上傳背景圖片") from exc
    return Response(data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@private.put("/background")
async def put_background_endpoint(request: Request):
    """請求內容就是圖片本身；邊收邊計大小，不先把超大檔案整個讀進來。"""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"圖片太大（上限 {MAX_IMAGE_BYTES // 1024 // 1024} MB）")

    def _store() -> dict:
        jpeg = _convert_image(bytes(data))
        reason = content_guard.block_reason(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
        if reason:
            raise HTTPException(status_code=400, detail=reason)
        with _lock:
            settings = load_settings()
            _write_atomic(BACKGROUND_PATH, jpeg)
            # 用時間當版本，刪掉再上傳也不會重複，瀏覽器不會顯示舊圖。
            settings.update(background="image", image_version=time.time_ns() // 1_000_000)
            _write_json(SETTINGS_PATH, settings)
            return load_settings()

    return await run_in_threadpool(_store)


@private.delete("/background")
def delete_background_endpoint():
    with _lock:
        settings = load_settings()
        if settings["background"] == "image":
            settings["background"] = "default"
        settings["image_version"] = 0
        _write_json(SETTINGS_PATH, settings)
        BACKGROUND_PATH.unlink(missing_ok=True)
        return load_settings()


@private.get("/usage")
async def usage_endpoint():
    # 刻意用 async：和 /api/chat 的寫入同在事件迴圈，不會讀到寫一半的檔案。
    import accounts
    usage, names = usage_store.summarize(), accounts.names()
    for client in usage["clients"]:
        client["name"] = names.get(client["id"], client["id"])
    return usage


def register(router: APIRouter) -> None:
    router.include_router(public)
    router.include_router(private)


if __name__ == "__main__":
    import argparse
    import getpass

    parser = argparse.ArgumentParser(description="設定網頁版管理員帳號與密碼")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--set-password", action="store_true", help="設定帳號與密碼")
    action.add_argument("--set-username", action="store_true", help="只設定或更換帳號，密碼不變")
    args = parser.parse_args()
    saved = _credentials()
    current = saved[2] if saved else None
    try:
        if args.set_username:
            if saved is None:
                raise ValueError("尚未設定密碼，請先執行 --set-password")
            set_username(input("新的管理員帳號："))
        else:
            hint = f"（直接按 Enter 沿用「{current}」）" if current else ""
            name = _checked_username(input(f"管理員帳號{hint}：") or current or "")
            first = getpass.getpass(f"新的管理員密碼（至少 {MIN_PASSWORD_LEN} 個字元，輸入時不會顯示）：")
            if first != getpass.getpass("再輸入一次："):
                raise ValueError("兩次輸入不同，沒有變更")
            set_password(name, first)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("已儲存；先前的登入會全部失效，請用新的帳號密碼登入")
