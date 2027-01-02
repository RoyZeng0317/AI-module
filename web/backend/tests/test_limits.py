"""大小與排隊上限：一個過大的請求不可以拖垮整個後端。"""
import asyncio
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as backend
import detector

client = TestClient(backend.app)


def _encode(shape, ext=".jpg"):
    return cv2.imencode(ext, np.full((*shape, 3), 200, np.uint8))[1].tobytes()


def test_normal_photo_keeps_its_size():
    assert detector.load_image(_encode((300, 400))).shape == (300, 400, 3)


def test_huge_jpeg_is_shrunk_while_decoding(monkeypatch):
    monkeypatch.setattr(detector, "MAX_PIXELS", 10_000)
    assert detector.load_image(_encode((200, 200))).shape == (100, 100, 3)      # 4 倍 → 縮一半
    assert detector.load_image(_encode((400, 400))).shape == (100, 100, 3)      # 16 倍 → 縮成四分之一


@pytest.mark.parametrize("shape, ext", [((200, 200), ".png"), ((900, 900), ".jpg")])
def test_picture_that_cannot_be_shrunk_is_refused(monkeypatch, shape, ext):
    monkeypatch.setattr(detector, "MAX_PIXELS", 10_000)
    assert detector.load_image(_encode(shape, ext)) is None


def test_tiny_file_claiming_to_be_gigantic_is_refused():
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("1", (30_000, 30_000)).save(buffer, "PNG")     # 檔案約 100 KB，展開要 2.7 GB
    assert len(buffer.getvalue()) < 1_000_000
    assert detector.load_image(buffer.getvalue()) is None


@pytest.mark.parametrize("data", [b"", b"not a picture", b"\xff\xd8\xff"])
def test_broken_bytes(data):
    assert detector.load_image(data) is None


def test_detect_refuses_a_file_over_the_limit(as_user, monkeypatch):
    monkeypatch.setattr(backend, "MAX_PHOTO_BYTES", 100)
    r = client.post("/api/detect", files={"frame": ("a.jpg", b"x" * 101)})
    assert r.status_code == 413


def test_body_limit_with_and_without_declared_length():
    big = backend.MAX_BODY_BYTES + 1
    assert client.post("/api/account/login", content=b"", headers={"content-length": str(big)}).status_code == 413
    chunk = b"x" * (1024 * 1024)
    r = client.post("/api/account/login", content=(chunk for _ in range(big // len(chunk) + 2)),
                    headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_live_detection_survives_one_bad_frame(as_user, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("CUDA out of memory at C:/secret/path")
    monkeypatch.setattr(backend, "_detect_payload", broken)
    with client.websocket_connect("/ws/detect") as ws:
        for _ in range(2):
            ws.send_bytes(b"frame")
            answer = ws.receive_json()
            assert answer["detections"] == [] and answer["error"] == backend.PUBLIC_ERROR


def test_queue_is_capped_and_recovers(monkeypatch):
    monkeypatch.setattr(backend, "MAX_WAITING", 1)
    worker = ThreadPoolExecutor(max_workers=1)

    async def scenario():
        first = asyncio.create_task(backend._run_on(worker, __import__("time").sleep, 0.2))
        await asyncio.sleep(0.05)
        with pytest.raises(HTTPException) as busy:
            await backend._run_on(worker, int)
        assert busy.value.status_code == 429
        await first
        assert await backend._run_on(worker, int) == 0
    asyncio.run(scenario())


def test_long_message_is_refused_for_users_but_not_admins(monkeypatch):
    monkeypatch.setattr(backend.usage_store, "add_usage", lambda *a: None)
    monkeypatch.setattr(backend.accounts, "current_user", lambda connection: (1, "小明"))
    monkeypatch.setattr(backend, "smart_reply_traced", lambda *a, **k: ("trace", "好"))
    body = {"message": "字" * (backend.MAX_MESSAGE_CHARS + 1)}
    monkeypatch.setattr(backend.admin_gui, "is_admin", lambda connection: False)
    assert client.post("/api/chat", json=body).status_code == 413
    monkeypatch.setattr(backend.admin_gui, "is_admin", lambda connection: True)
    assert client.post("/api/chat", json=body).status_code != 413


def test_see_checks_admin_pictures_even_with_a_chinese_path(tmp_path, monkeypatch):
    path = tmp_path / "照片.jpg"
    path.write_bytes(_encode((50, 50)))
    # Windows 的 cv2.imread 讀不到中文路徑，以前會因此跳過內容檢查
    monkeypatch.setattr(cv2, "imread", lambda *a: None)
    monkeypatch.setattr(backend.content_guard, "block_reason", lambda image: "不可以")
    assert backend._run_local_command(f"/see {path}", admin=True) == ("reply", "不可以")
