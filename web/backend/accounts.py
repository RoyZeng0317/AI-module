"""使用者版的帳號：註冊、登入、改密碼、刪除帳號。

自己的帳號系統，不經過 Google 或其他外部服務。資料放在 memory/accounts.db（不進版控）：
密碼只存 scrypt 雜湊，登入憑證也只存雜湊，檔案外流時不能直接拿來登入。

同一個登入畫面也給管理員用：帳號是管理員的帳號時，改用 admin_gui.py 的密碼與登入狀態。

在後端電腦上管理帳號（沒有收集 email，所以忘記密碼要由這裡重設）：
    python web/backend/accounts.py --list
    python web/backend/accounts.py --reset 帳號
"""

import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection

import admin_gui
import conversation_store
import usage_store

DB_PATH = admin_gui.MEMORY_DIR / "accounts.db"
COOKIE_NAME = "sinco_user"
SESSION_SEC = 30 * 24 * 60 * 60
MIN_NAME_LEN, MAX_NAME_LEN = 2, 24

# 反向代理後面所有人的來源 IP 都一樣，所以不能分 IP 擋：同一個帳號試密碼的次數分開算，
# 註冊與登入的總次數另外設上限，避免有人用大量請求把電腦的 CPU 吃光。
LOGIN_LIMIT, LOGIN_WINDOW_SEC = 5, 60
TOTAL_LIMIT, TOTAL_WINDOW_SEC = 120, 60
REGISTER_LIMIT, REGISTER_WINDOW_SEC = 60, 60 * 60

_lock = threading.Lock()
_attempts: dict[str, list[float]] = defaultdict(list)


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE,
            salt BLOB NOT NULL, hash TEXT NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires REAL NOT NULL);
    """)
    return db


def _limit(key: str, limit: int, window: int) -> None:
    now = time.time()
    with _lock:
        for old in [k for k, times in _attempts.items() if not times or now - times[-1] > REGISTER_WINDOW_SEC]:
            del _attempts[old]
        times = _attempts[key]
        times[:] = [t for t in times if now - t < window]
        if len(times) >= limit:
            raise HTTPException(status_code=429, detail="嘗試太多次，請稍後再試")
        times.append(now)


def _checked_name(name: str) -> str:
    name = name.strip()
    if not MIN_NAME_LEN <= len(name) <= MAX_NAME_LEN or not name.isprintable() or not admin_gui.normal_username(name):
        raise HTTPException(status_code=400, detail=f"帳號要有 {MIN_NAME_LEN} 到 {MAX_NAME_LEN} 個字")
    return name


def _check_password(password: str) -> None:
    if not admin_gui.MIN_PASSWORD_LEN <= len(password) <= admin_gui.MAX_PASSWORD_LEN:
        raise HTTPException(status_code=400, detail=f"密碼至少要 {admin_gui.MIN_PASSWORD_LEN} 個字")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def current_user(connection: HTTPConnection) -> tuple[int, str] | None:
    """(編號, 帳號)；沒登入或登入過期是 None。"""
    token = connection.cookies.get(COOKIE_NAME)
    if not token:
        return None
    with closing(_connect()) as db:
        return db.execute("SELECT u.id, u.name FROM sessions s JOIN users u ON u.id = s.user_id "
                          "WHERE s.token_hash = ? AND s.expires > ?", (_token_hash(token), time.time())).fetchone()


def client_id(user_id: int) -> str:
    """對話紀錄與用量記在這個名稱下。"""
    return f"user:{user_id}"


def names() -> dict[str, str]:
    """用量名稱對應的帳號，給管理員的使用量總覽顯示。"""
    with closing(_connect()) as db:
        return {client_id(user_id): name for user_id, name in db.execute("SELECT id, name FROM users")}


def _start_session(user_id: int, request: Request, response: Response) -> None:
    token, now = secrets.token_urlsafe(32), time.time()
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM sessions WHERE expires <= ?", (now,))
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_token_hash(token), user_id, now + SESSION_SEC))
    response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SEC, httponly=True, samesite="strict",
                        secure=admin_gui.is_https(request))


def _verify(user_id: int, password: str) -> None:
    _limit(f"password:{user_id}", LOGIN_LIMIT, LOGIN_WINDOW_SEC)
    with closing(_connect()) as db:
        row = db.execute("SELECT salt, hash FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None or not hmac.compare_digest(admin_gui.hash_password(password, row[0]), row[1]):
        raise HTTPException(status_code=403, detail="密碼不對")


def set_password(user_id: int, password: str) -> None:
    """換密碼並登出所有裝置。"""
    salt = secrets.token_bytes(16)
    with closing(_connect()) as db, db:
        db.execute("UPDATE users SET salt = ?, hash = ? WHERE id = ?", (salt, admin_gui.hash_password(password, salt), user_id))
        db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


# ── 路由 ──────────────────────────────────────────────────────

class Credentials(BaseModel):
    username: str = Field(max_length=admin_gui.MAX_USERNAME_LEN)
    password: str = Field(max_length=admin_gui.MAX_PASSWORD_LEN)


class PasswordChange(BaseModel):
    password: str = Field(max_length=admin_gui.MAX_PASSWORD_LEN)
    new_password: str = Field(max_length=admin_gui.MAX_PASSWORD_LEN)


class PasswordOnly(BaseModel):
    password: str = Field(max_length=admin_gui.MAX_PASSWORD_LEN)


def _require_user(request: Request) -> tuple[int, str]:
    user = current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="請先登入")
    return user


router = APIRouter(prefix="/api/account", dependencies=[Depends(admin_gui.no_store)])


@router.get("/session")
def session_endpoint(request: Request):
    """畫面依這個決定顯示登入、使用者版或管理員版。"""
    if admin_gui.is_admin(request):
        return {"role": "admin", "name": admin_gui.admin_name() or "管理員"}
    user = current_user(request)
    return {"role": "user", "name": user[1]} if user else {"role": None, "name": None}


@router.post("/register")
def register_endpoint(payload: Credentials, request: Request, response: Response):
    name = _checked_name(payload.username)
    _check_password(payload.password)
    _limit("total", TOTAL_LIMIT, TOTAL_WINDOW_SEC)
    _limit("register", REGISTER_LIMIT, REGISTER_WINDOW_SEC)
    key, salt = admin_gui.normal_username(name), secrets.token_bytes(16)
    if key == admin_gui.normal_username(admin_gui.admin_name() or "管理員"):
        raise HTTPException(status_code=409, detail="這個帳號已經有人用了，請換一個")
    digest = admin_gui.hash_password(payload.password, salt)
    try:
        with closing(_connect()) as db, db:
            user_id = db.execute("INSERT INTO users (name, name_key, salt, hash, created) VALUES (?, ?, ?, ?, ?)",
                                 (name, key, salt, digest, time.time())).lastrowid
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="這個帳號已經有人用了，請換一個") from exc
    _start_session(user_id, request, response)
    return {"role": "user", "name": name}


@router.post("/login")
def login_endpoint(payload: Credentials, request: Request, response: Response):
    key, admin = admin_gui.normal_username(payload.username), admin_gui.admin_name()
    if not key and not admin_gui.has_password_only():
        raise HTTPException(status_code=400, detail="請輸入帳號")
    if key == admin_gui.normal_username(admin or ""):
        admin_gui.login_endpoint(admin_gui.LoginRequest(**payload.model_dump()), request, response)
        return {"role": "admin", "name": admin or "管理員"}
    _limit("total", TOTAL_LIMIT, TOTAL_WINDOW_SEC)
    _limit(f"login:{key}", LOGIN_LIMIT, LOGIN_WINDOW_SEC)
    with closing(_connect()) as db:
        row = db.execute("SELECT id, name, salt, hash FROM users WHERE name_key = ?", (key,)).fetchone()
    # 沒有這個帳號也照樣算一次雜湊，而且訊息相同，看不出錯的是哪一個。
    digest = admin_gui.hash_password(payload.password, row[2] if row else b"0" * 16)
    if row is None or not hmac.compare_digest(digest, row[3]):
        raise HTTPException(status_code=401, detail="帳號或密碼不對")
    with _lock:
        _attempts.pop(f"login:{key}", None)
    _start_session(row[0], request, response)
    return {"role": "user", "name": row[1]}


@router.post("/logout")
def logout_endpoint(request: Request, response: Response):
    if token := request.cookies.get(COOKIE_NAME):
        with closing(_connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="strict")
    admin_gui.logout_endpoint(request, response)
    return {"role": None, "name": None}


@router.post("/password")
def password_endpoint(payload: PasswordChange, request: Request, response: Response):
    user_id, name = _require_user(request)
    _verify(user_id, payload.password)
    _check_password(payload.new_password)
    set_password(user_id, payload.new_password)
    _start_session(user_id, request, response)  # 其他裝置登出，這一台留著
    return {"role": "user", "name": name}


@router.post("/delete")
async def delete_endpoint(payload: PasswordOnly, request: Request, response: Response):
    """刪除帳號，連同對話紀錄與用量。JSON 紀錄檔留在事件迴圈處理，才不會跟其他寫入互相覆蓋。"""
    user_id, _ = await run_in_threadpool(_require_user, request)
    await run_in_threadpool(_verify, user_id, payload.password)

    def _delete():
        with closing(_connect()) as db, db:
            db.execute("DELETE FROM users WHERE id = ?", (user_id,))

    await run_in_threadpool(_delete)  # 先刪帳號，登入立刻失效，不會再寫入新的對話
    conversation_store.delete_all(client_id(user_id))
    usage_store.forget(client_id(user_id))
    response.delete_cookie(COOKIE_NAME, httponly=True, samesite="strict")
    return {"role": None, "name": None}


if __name__ == "__main__":
    import argparse
    import getpass

    parser = argparse.ArgumentParser(description="管理使用者版的帳號")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="列出所有帳號")
    action.add_argument("--reset", metavar="帳號", help="重設某個帳號的密碼")
    args = parser.parse_args()
    with closing(_connect()) as connection:
        rows = connection.execute("SELECT id, name, name_key, created FROM users ORDER BY id").fetchall()
    if args.list:
        for _, account, _, created in rows:
            print(f"{account}　{time.strftime('%Y-%m-%d', time.localtime(created))} 註冊")
        print(f"共 {len(rows)} 個帳號")
    else:
        found = next((row[0] for row in rows if row[2] == admin_gui.normal_username(args.reset)), None)
        if found is None:
            raise SystemExit("找不到這個帳號，用 --list 看有哪些")
        first = getpass.getpass("新的密碼（輸入時不會顯示）：")
        if first != getpass.getpass("再輸入一次："):
            raise SystemExit("兩次輸入不同，沒有變更")
        try:
            _check_password(first)
        except HTTPException as error:
            raise SystemExit(error.detail) from error
        set_password(found, first)
        print("已重設；這個帳號在所有裝置上都要重新登入")
