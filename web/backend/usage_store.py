"""usage_store.py — 字元用量的持久化紀錄與上限判斷。key 由 app.py 的
_resolve_client_id() 決定：有 Google 登入就用帳號識別（"google:<uid>"），
沒有就退回來源 IP，跟 app.py 既有的 _check_chat_rate_limit() 是同一套身分
判斷邏輯，但兩者擋的事情不同：那邊擋「短時間內連續轟炸」（60 秒內幾次請求），
這裡擋「一段時間內累計用掉太多字」（24 小時內幾個字）。

寫法比照 conversation_store.py / notify_store.py：同一份 JSON 檔、
_resolve_path() 讓測試可以指定暫存路徑而不動到真正的使用者資料。

存檔格式：{ip: [{"ts": epoch_seconds, "chars": int}, ...]}——每個 IP 一份
時間序列，讀取時只加總還在時間窗內的筆數；寫入時順便把窗外的舊紀錄丟掉，
檔案不會無限長大。

sinco 是字元級模型（見 CLAUDE.md），這裡算的「用量」就是字元數（使用者
訊息 + 模型回覆的字數相加），不是 subword/BPE token——這個專案沒有那種
分詞器，字元數是最貼近實際運算量的量測方式。
"""

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))   # 單獨執行時也找得到 lib
from lib.components.json_store import load_json, save_json  # noqa: E402

MEMORY_DIR = Path(__file__).resolve().parents[2] / "memory"
USAGE_PATH = MEMORY_DIR / "usage.json"

USAGE_WINDOW_SEC = 24 * 60 * 60
USAGE_CHAR_LIMIT = 20000
ADMIN_CLIENT_ID = "管理員"  # 登入的管理員沒有上限，用量記在這個名稱下


def _resolve_path(path: Path | None) -> Path:
    return path if path is not None else USAGE_PATH


def _load(path: Path | None = None) -> dict:
    path = _resolve_path(path)
    return load_json(path, dict)


def _save(data: dict, path: Path | None = None) -> None:
    path = _resolve_path(path)
    save_json(data, path, indent=None)


def _prune(entries: list[dict], now: float) -> list[dict]:
    return [e for e in entries if now - e["ts"] < USAGE_WINDOW_SEC]


def get_usage(client_id: str, path: Path | None = None) -> int:
    """回傳 client_id 在時間窗內已累計的字元數。"""
    now = time.time()
    entries = _prune(_load(path).get(client_id, []), now)
    return sum(e["chars"] for e in entries)


def add_usage(client_id: str, chars: int, path: Path | None = None) -> int:
    """記錄一次用量，回傳記錄後的累計字元數。"""
    now = time.time()
    data = _load(path)
    # 順便清掉所有人過期的紀錄，否則只來過一次的人會永遠留在檔案裡
    data = {who: kept for who, old in data.items() if (kept := _prune(old, now))}
    entries = data.setdefault(client_id, [])
    entries.append({"ts": now, "chars": chars})
    _save(data, path)
    return sum(e["chars"] for e in entries)


def forget(client_id: str, path: Path | None = None) -> None:
    """刪除帳號時，連同用量紀錄一起移除。"""
    data = _load(path)
    if data.pop(client_id, None) is not None:
        _save(data, path)


def summarize(path: Path | None = None) -> dict:
    """全部使用者在時間窗內的用量總覽（管理員畫面用）。

    hours 固定 24 格、由舊到新，最後一格是最近一小時。
    """
    now = time.time()
    hours = [0] * (USAGE_WINDOW_SEC // 3600)
    clients = []
    for client_id, entries in _load(path).items():
        # 時鐘往回調過的紀錄 ts 會大於 now，歸到最近一小時，總和才對得上。
        entries = _prune(entries, now)
        if not entries:
            continue
        for entry in entries:
            hours[-1 - int(max(0, now - entry["ts"]) // 3600)] += entry["chars"]
        clients.append({
            "id": client_id,
            "chars": sum(e["chars"] for e in entries),
            "requests": len(entries),
            "last_used": max(e["ts"] for e in entries),
            "unlimited": client_id == ADMIN_CLIENT_ID,
        })
    clients.sort(key=lambda c: c["chars"], reverse=True)
    return {
        "total_chars": sum(c["chars"] for c in clients),
        "total_requests": sum(c["requests"] for c in clients),
        "char_limit": USAGE_CHAR_LIMIT,
        "window_hours": len(hours),
        "hours": hours,
        "clients": clients,
    }
