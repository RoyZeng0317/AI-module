"""手機即時影像問答的 HTTP／WebSocket 端點，前端是 mobile/packages/live_qa。

鏡頭畫面經 /ws/live 一格一格送進來做 YOLO 偵測，同一條連線也送問題、
收答案。畫面問題由 live_vision.py 依偵測結果回答；其他問題交給 sinco 聊天模型。
影像與錄音只在記憶體裡處理，不寫入硬碟，也不送到外部服務。
"""

import asyncio
import io
import json
import time
import wave
from typing import Callable
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from PIL import Image
from starlette.concurrency import run_in_threadpool

import live_vision

MAX_FRAME_BYTES = 2_000_000
MAX_FRAME_SIDE = 2000
MAX_QUESTION_CHARS = 200
MAX_AUDIO_BYTES = 1_000_000  # 16kHz 16-bit 單聲道約 31 秒
MAX_AUDIO_SEC = 15
CHAT_HISTORY_TURNS = 6


def decode_frame(data: bytes) -> np.ndarray | None:
    """解碼一格 JPEG。先看檔頭的尺寸，避免很小的檔案展開成巨大影像。"""
    if len(data) > MAX_FRAME_BYTES or not data.startswith(b"\xff\xd8"):
        return None
    try:
        with Image.open(io.BytesIO(data)) as header:
            if max(header.size) > MAX_FRAME_SIDE or min(header.size) < 16:
                return None
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def parse_target(value) -> tuple | None:
    """使用者點選的框 [x1, y1, x2, y2]，0..1 比例座標；沒點就是 None，格式不對丟 ValueError。"""
    if value is None:
        return None
    box = tuple(float(v) for v in value)
    if len(box) != 4 or not all(0 <= v <= 1 for v in box):
        raise ValueError
    return box


def same_origin(ws: WebSocket) -> bool:
    """瀏覽器不會用 CORS 擋 WebSocket，別的網站可以從使用者的瀏覽器連進來，所以自己比對。"""
    origin = ws.headers.get("origin")
    if origin is None:  # 不是瀏覽器
        return True
    allowed = {ws.headers.get("host"), ws.headers.get("x-forwarded-host")}
    return urlsplit(origin).netloc in allowed


def admin_block_reason(connection, image: np.ndarray) -> str | None:
    """沿用網頁版管理員的影像內容規則（content_guard.py，PR 11）。

    那兩支模組還沒合併進來時沒有管理員身分，規則自然不適用；合併後自動生效。
    """
    try:
        import admin_gui
        import content_guard
    except ModuleNotFoundError as exc:
        if exc.name in ("admin_gui", "content_guard"):
            return None
        raise
    return content_guard.block_reason(image) if admin_gui.is_admin(connection) else None


def speech_ready() -> bool:
    import speech_to_text
    return speech_to_text._load(speech_to_text.DEFAULT_OUT_DIR) is not None


def transcribe(data: bytes) -> str:
    import speech_to_text
    try:
        with wave.open(io.BytesIO(data)) as wav:
            shape = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
            pcm = wav.readframes(wav.getnframes())
        if shape != (1, 2, speech_to_text.SAMPLE_RATE):
            raise ValueError
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if not 0.2 <= len(waveform) / speech_to_text.SAMPLE_RATE <= MAX_AUDIO_SEC:
            raise ValueError
    except (wave.Error, EOFError, ValueError) as exc:
        raise HTTPException(400, f"請錄 {MAX_AUDIO_SEC} 秒以內的 16kHz 單聲道 16-bit WAV") from exc
    return speech_to_text.recognize_waveform(waveform)


def register(router: APIRouter, detect: Callable, chat: Callable, start_charge: Callable, add_usage: Callable,
             logged_in: Callable, is_admin: Callable, clean: Callable, public_error: str) -> None:
    """detect(image) -> list、chat(text, history, connection) -> (trace, reply)，兩個都要 await；
    start_charge(connection) 檢查上限並回傳用量名稱，超過時丟 HTTPException；add_usage(名稱, chars) 累加用量。
    不是管理員時，回答先經過 clean()，也不附處理過程，出錯只說 public_error。"""

    @router.get("/api/live/status")
    async def status():
        return {"speech_ready": await run_in_threadpool(speech_ready)}

    @router.post("/api/live/listen")
    async def listen(request: Request):
        if not logged_in(request):
            raise HTTPException(401, "請先登入")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_AUDIO_BYTES:
                raise HTTPException(413, "錄音太長")
        if not await run_in_threadpool(speech_ready):
            raise HTTPException(503, "語音辨識模型尚未訓練，請改用手機鍵盤的麥克風輸入")
        start_charge(request)
        return {"text": await run_in_threadpool(transcribe, bytes(data))}

    @router.websocket("/ws/live")
    async def live(ws: WebSocket):
        if not same_origin(ws) or not logged_in(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        admin = is_admin(ws)
        memory = live_vision.SceneMemory()
        history: list[tuple[str, str]] = []
        blocked: str | None = None
        asking: asyncio.Task | None = None

        async def look(image):
            reason = await run_in_threadpool(admin_block_reason, ws, image)
            return reason, [] if reason else await detect(image)

        async def reply_to(text: str, target: tuple | None) -> None:
            try:
                question = live_vision.parse(text)
                if question.kind == "chat":
                    usage_id = start_charge(ws)
                    add_usage(usage_id, len(text))
                    trace, reply = await chat(text, list(history), ws)
                    if not admin:
                        reply = clean(reply)
                    add_usage(usage_id, len(reply))
                    history.append((text, reply))
                    del history[:-CHAT_HISTORY_TURNS]
                elif blocked:
                    trace, reply = "影像內容規則", blocked
                else:
                    trace = "畫面偵測結果（YOLO＋規則計算，非語言模型生成）"
                    reply = live_vision.answer(question, memory.scene(time.monotonic()), target)
                message = {"type": "answer", "text": reply, "trace": trace if admin else "", "lang": "zh" if question.zh else "en"}
            except HTTPException as exc:
                message = {"type": "error", "text": str(exc.detail) if admin or exc.status_code < 500 else public_error}
            except Exception as exc:
                message = {"type": "error", "text": f"回答失敗：{type(exc).__name__}" if admin else public_error}
            await ws.send_json(message)

        try:
            while True:
                event = await ws.receive()
                if event["type"] == "websocket.disconnect":
                    break
                if event.get("bytes") is not None:
                    image = await run_in_threadpool(decode_frame, event["bytes"])
                    if image is None:
                        await ws.send_json({"type": "scene", "detections": [], "error": "無法讀取這格畫面"})
                        continue
                    try:
                        blocked, detections = await look(image)
                    except Exception as exc:
                        await ws.send_json({"type": "scene", "detections": [],
                                            "error": f"偵測失敗：{type(exc).__name__}" if admin else public_error})
                        continue
                    if blocked:
                        memory.clear()
                    else:
                        memory.add(image, detections, time.monotonic())
                    h, w = image.shape[:2]
                    await ws.send_json({"type": "scene", "detections": [
                        {**d, **live_vision.display_name(d["label"])} for d in detections],
                        "width": w, "height": h, "error": blocked})
                    continue
                try:
                    payload = json.loads(event.get("text") or "")
                    text = payload["text"].strip() if payload["type"] == "ask" else ""
                    target = parse_target(payload.get("target"))
                except (ValueError, KeyError, TypeError, AttributeError):
                    text = ""
                if not text or len(text) > MAX_QUESTION_CHARS:
                    await ws.send_json({"type": "error", "text": f"問題請輸入 1 到 {MAX_QUESTION_CHARS} 個字"})
                elif asking and not asking.done():
                    await ws.send_json({"type": "error", "text": "上一個問題還在回答，請稍等"})
                else:
                    # 聊天模型可能要幾秒，另開 task 才不會讓鏡頭畫面停住
                    asking = asyncio.create_task(reply_to(text, target))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if asking:
                asking.cancel()
