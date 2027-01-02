"""後端統一的紀錄格式：自己的程式、uvicorn、第三方套件都輸出成同一種樣子，一筆一行。

    2027-01-02T17:40:12+08:00 INFO sinco.access [3f9c2a71b0de] GET /api/usage 200 4ms 127.0.0.1

- LOG_LEVEL：DEBUG、INFO（預設）、WARNING、ERROR
- LOG_FORMAT：text（預設，給人看）、json（給收集紀錄的工具）

中括號裡是請求編號，同一個請求的紀錄都相同，也會放在回應標頭 X-Request-ID。
只記網址路徑，不記查詢字串、訊息內容與登入憑證。
"""

import json
import logging
import os
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import datetime

access_log = logging.getLogger("sinco.access")
request_id: ContextVar[str] = ContextVar("request_id", default="-")

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
FORMATS = ("text", "json")
# 網址與錯誤訊息裡的換行、終端機控制碼要轉成看得見的文字，才不能偽造出另一筆紀錄
_CONTROL = {code: f"\\x{code:02x}" for code in (*range(32), *range(127, 160))} | {9: "\\t", 10: "\\n", 13: "\\r"}


def _time(record: logging.LogRecord) -> str:
    return datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="seconds")


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = (f"{_time(record)} {record.levelname} {record.name} [{request_id.get()}] "
                f"{record.getMessage().translate(_CONTROL)}")
        return f"{line}\n{self.formatException(record.exc_info)}" if record.exc_info else line


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": _time(record), "level": record.levelname, "logger": record.name,
                 "request_id": request_id.get(), "message": record.getMessage(), **getattr(record, "fields", {})}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


_handler = logging.StreamHandler(sys.stderr)


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = os.environ.get(name, "").strip() or default
    found = next((choice for choice in allowed if choice.lower() == value.lower()), None)
    if found is None:
        raise SystemExit(f"{name} 只能是 {'、'.join(allowed)}，現在是「{value}」")
    return found


def adopt(name: str) -> None:
    """第三方套件自己裝了輸出方式時，改成跟大家一樣。"""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.propagate = True


def configure() -> None:
    """啟動時呼叫；重複呼叫不會讓同一筆紀錄印兩次。"""
    level = _choice("LOG_LEVEL", "INFO", LEVELS)
    _handler.setFormatter(JsonFormatter() if _choice("LOG_FORMAT", "text", FORMATS) == "json" else TextFormatter())
    root = logging.getLogger()
    if _handler not in root.handlers:
        root.addHandler(_handler)
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error"):
        adopt(name)
    # 請求紀錄由下面的 RequestLogMiddleware 寫，uvicorn 自己的那份關掉
    logging.getLogger("uvicorn.access").disabled = True
    # 這些套件在 DEBUG 會印出網址、標頭等細節，只在出問題時才需要知道
    for name in ("httpx", "httpcore", "urllib3", "PIL", "multipart", "python_multipart", "matplotlib"):
        logging.getLogger(name).setLevel(max(logging.getLevelName(level), logging.WARNING))
    logging.captureWarnings(True)


class RequestLogMiddleware:
    """每個請求結束時記一行：方法、路徑、狀態、花多久、來源。放在最外層。"""

    def __init__(self, app, quiet_prefix: str = "/api/health"):
        self.app, self.quiet_prefix = app, quiet_prefix

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        # 不用 reset：每個請求有自己的 context，而 uvicorn 印錯誤原文是在這裡結束之後，也要帶到編號
        request_id.set(uuid.uuid4().hex[:12])
        started, status = time.perf_counter(), 0

        async def logged_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []),
                                                  (b"x-request-id", request_id.get().encode())]}
            elif message["type"] == "websocket.accept":
                status = 101
            elif message["type"] == "websocket.close" and not status:
                status = 403                       # 還沒接受就關閉，瀏覽器收到的是 403
            await send(message)

        try:
            await self.app(scope, receive, logged_send)
        except BaseException as exc:
            # 已經開始回應後才出錯，或是對方中途離開，狀態維持已送出的那個
            status = status or (500 if isinstance(exc, Exception) else 499)
            raise
        finally:
            self._log(scope, status, (time.perf_counter() - started) * 1000)

    def _log(self, scope, status: int, milliseconds: float) -> None:
        method = scope.get("method", "WS")
        client = (scope.get("client") or ("unknown",))[0]
        quiet = scope["path"].startswith(self.quiet_prefix) and status < 400
        level = logging.DEBUG if quiet else logging.ERROR if status >= 500 else logging.INFO
        access_log.log(level, "%s %s %s %.0fms %s", method, scope["path"], status, milliseconds, client,
                       extra={"fields": {"method": method, "path": scope["path"], "status": status,
                                         "duration_ms": round(milliseconds, 1), "client": client}})
