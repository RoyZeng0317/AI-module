"""A separate localhost origin for the offline personal desk."""
from __future__ import annotations

from html import escape
import ipaddress
import os
from pathlib import Path
import re
import secrets
import sqlite3
import sys
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from lib.agent_cor.personal_agent import Desk
from lib.agent_cor.offline_intent import configured_runner

HTML_FILE=Path(__file__).with_name("personal_agent_web.html")
SECURITY_HEADERS={
    "Cache-Control":"no-store",
    "X-Content-Type-Options":"nosniff",
    "X-Frame-Options":"DENY",
    "Referrer-Policy":"no-referrer",
    "Content-Security-Policy":"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
}
COMMANDS={"tasks":"待辦","today":"今天行程","prep":"準備清單","help":"說明"}

def verify_peer(request, write=False):
    headers=request.headers
    try:
        host=headers.get("host","").lower()
        url=urlsplit("//"+host)
        peer=ipaddress.ip_address(request.client.host)
        if not peer.is_loopback or url.path or url.query or url.fragment or url.username or url.password:
            raise ValueError
    except (ValueError, AttributeError):
        raise HTTPException(404) from None
    expected_host=os.environ.get("AI_MODULE_DESK_TAIL_HOST","").strip().lower()
    owner=os.environ.get("AI_MODULE_DESK_TAIL_OWNER","").strip().casefold()
    claimed=headers.get("tailscale-user-login","")
    forwarded=headers.get("x-forwarded-host","").strip().lower()
    proto=headers.get("x-forwarded-proto","")
    proxy=bool(claimed or any(k=="forwarded" or k.startswith("x-forwarded-") or k=="x-real-ip" for k in headers))
    is_tail=bool(expected_host and owner and proxy)
    if is_tail:
        if proto!="https" or (host!=expected_host and forwarded!=expected_host):
            raise HTTPException(404)
        if forwarded and forwarded!=expected_host:
            raise HTTPException(404)
        if not claimed or not secrets.compare_digest(claimed.strip().casefold().encode(),owner.encode()):
            raise HTTPException(403)
        expected="https://"+expected_host
    else:
        if proxy or url.hostname not in ("127.0.0.1","localhost","::1"):
            raise HTTPException(404)
        expected="http://"+host
    origin=headers.get("origin")
    if (origin and origin.lower()!=expected) or (write and (not origin or origin.lower()!=expected)):
        raise HTTPException(403)
    if headers.get("sec-fetch-site") in ("cross-site","same-site"):
        raise HTTPException(403)

def default_desk():
    return Desk(interpret=configured_runner(ROOT))

def create_app(desk_factory=default_desk):
    app=FastAPI(title="AI-module 本機私人助理",docs_url=None,redoc_url=None,openapi_url=None)
    csrf=secrets.token_urlsafe(32)
    inference=BoundedSemaphore(1)
    frame=HTML_FILE.read_text(encoding="utf-8")

    def page(result="",style="empty",last=""):
        approval=""
        m=re.search(r"\n15 分鐘內輸入「確認 ([0-9a-f]{8})」",result)
        if m and result.startswith("預覽，尚未變更待辦："):
            code=m[1]
            approval=f'''<form class="decide" method="post">
              <input type="hidden" name="csrf" value="{csrf}">
              <input type="hidden" name="ticket" value="{code}">
              <button class="primary" type="submit" name="action" value="confirm">確認寫入</button>
              <button type="submit" name="action" value="cancel">取消</button>
            </form>'''
            style="proposal"
        local=frame.replace("{{CSRF}}",csrf).replace("{{STYLE}}",style).replace("{{APPROVAL}}",approval)
        local=re.sub(r"\{\{(LAST|RESULT)\}\}",lambda m: escape(last if m[1]=="LAST" else
                  result or "還沒有結果。可先點「今天待辦」，或在左側輸入需求。",quote=True),local)
        return HTMLResponse(local,headers=SECURITY_HEADERS)

    @app.get("/")
    @app.get("/assistant")
    def index(request:Request):
        verify_peer(request)
        return page()

    @app.post("/")
    @app.post("/assistant")
    async def execute(request:Request):
        verify_peer(request,write=True)
        if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/x-www-form-urlencoded":
            raise HTTPException(415)
        chunks=bytearray()
        async for piece in request.stream():
            chunks.extend(piece)
            if len(chunks)>8192:
                raise HTTPException(413)
        try:
            fields=parse_qs(chunks.decode("utf-8"),strict_parsing=True,keep_blank_values=True,
                            max_num_fields=8,errors="strict")
            if any(len(v)!=1 for v in fields.values()): raise ValueError
        except (ValueError,UnicodeError):
            raise HTTPException(400) from None
        val=lambda k:fields.get(k,[""])[0]
        if not secrets.compare_digest(val("csrf").encode("utf-8"),csrf.encode("ascii")):
            raise HTTPException(403)
        last=""
        action=val("action")
        if action=="ask":
            last=val("request")[:500]
            if len(val("request"))>500: return page("請縮到 500 字以內，未執行。","error",last)
            user_input=last.strip()
        elif action in COMMANDS:
            user_input=COMMANDS[action]
        elif action in ("confirm","cancel") and re.fullmatch(r"[0-9a-f]{8}",val("ticket")):
            user_input=("確認 " if action=="confirm" else "取消 ")+val("ticket")
        else:
            raise HTTPException(400)
        if not user_input:
            return page("請先輸入需求。","error",last)
        is_model=bool(re.match(r"請理解[：:\s]+",user_input))
        if is_model and not inference.acquire(blocking=False):
            return page("本機模型正在處理另一筆需求，稍後再試。","error",last)

        def work():
            try:
                desk=desk_factory()
                try:
                    return page(desk.handle(user_input),"result",last)
                finally:
                    desk.close()
            except ValueError as exc:
                return page(f"未執行：{exc}","error",last)
            except (OSError,sqlite3.Error):
                return page("暫時無法讀寫本機助理資料。請確認資料夾可存取後再試。","error",last)
        try:
            return await run_in_threadpool(work)
        finally:
            if is_model: inference.release()
    from circuit_workbench import register as register_circuit
    router=APIRouter()
    register_circuit(router, gate=verify_peer, desk_nav=True)
    app.include_router(router)
    return app

app=create_app()
