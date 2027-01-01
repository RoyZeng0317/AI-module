"""Sinco 在算回答或看圖時，後端其他功能要照常回應；用假模型卡住再放行，不靠計時。"""
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import web.backend.app as backend

pytestmark = pytest.mark.usefixtures("as_admin")

WAIT = 10                                  # 只是保險：正常時每一步都立刻完成
PNG = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()


class Held:
    """假模型：被呼叫後停住，直到測試放行。"""

    def __init__(self, result):
        self.result, self.calls, self.running, self.most = result, [], 0, 0
        self.started, self.release = threading.Event(), threading.Event()
        self.guard = threading.Lock()

    def __call__(self, message, *_, **kwargs):
        with self.guard:
            self.calls.append((message, kwargs.get("history")))
            self.running += 1
            self.most = max(self.most, self.running)
        self.started.set()
        released = self.release.wait(WAIT)
        with self.guard:
            self.running -= 1
        assert released, "其他請求被卡住，沒有人來得及放行"
        return self.result(message) if callable(self.result) else self.result


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(backend.convo_store, "CONVERSATIONS_PATH", tmp_path / "conversations.json")
    monkeypatch.setattr(backend.session_store, "SESSION_PATH", tmp_path / "session.json")
    monkeypatch.setattr(backend.usage_store, "USAGE_PATH", tmp_path / "usage.json")
    monkeypatch.setattr(backend, "_chat_request_log", defaultdict(list))
    # 用 with 才會像真的伺服器一樣，所有請求共用同一個事件迴圈。
    with TestClient(backend.app) as shared:
        yield shared


@pytest.fixture
def model(monkeypatch):
    held = Held(lambda message: ("t", f"回覆 {message}"))
    monkeypatch.setattr(backend, "smart_reply_traced", held)
    yield held
    held.release.set()


@pytest.fixture
def pool():
    with ThreadPoolExecutor(8) as workers:
        yield workers


def _ask(client, message, conversation=None):
    return client.post("/api/chat", json={"message": message, "conversation_id": conversation})


def _stored(client, conversation):
    return [m["content"] for m in client.get(f"/api/conversations/{conversation}").json()["messages"]]


def test_other_pages_work_while_answering(client, model, pool):
    conversation = client.post("/api/conversations").json()["id"]
    answer = pool.submit(_ask, client, "你好", conversation)
    assert model.started.wait(WAIT)
    assert client.get("/api/health").status_code == 200
    assert _stored(client, conversation) == ["你好"]
    assert _ask(client, "/memory").status_code == 200
    assert not answer.done()
    model.release.set()
    assert answer.result(WAIT).json()["reply"] == "回覆 你好"
    assert _stored(client, conversation) == ["你好", "回覆 你好"]


@pytest.mark.parametrize("stream", [False, True])
def test_other_pages_work_while_detecting(client, monkeypatch, pool, stream):
    held = Held([])
    monkeypatch.setattr(backend, "detect" if stream else "detect_photo", held)

    def look():
        if not stream:
            return client.post("/api/detect", files={"frame": ("a.png", PNG)}).json()
        with client.websocket_connect("/ws/detect") as ws:
            ws.send_bytes(PNG)
            return ws.receive_json()

    looking = pool.submit(look)
    assert held.started.wait(WAIT)
    assert client.get("/api/health").status_code == 200
    held.release.set()
    assert looking.result(WAIT) == {"detections": [], "width": 8, "height": 8}


def test_empty_frame_is_reported(client):
    empty = client.post("/api/detect", files={"frame": ("a.png", b"")})
    assert empty.json()["error"] == "could not decode image"


def test_live_question_is_dropped_when_the_phone_leaves(client, model, pool):
    answer = pool.submit(_ask, client, "網頁的問題")
    assert model.started.wait(WAIT)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "ask", "text": "你好"}))
        ws.send_text(json.dumps({"type": "ask", "text": "再問"}))
        assert "還在回答" in ws.receive_json()["text"]      # 第一題已經在排隊
    model.release.set()
    answer.result(WAIT)
    assert _ask(client, "下一題").status_code == 200
    assert [message for message, _ in model.calls] == ["網頁的問題", "下一題"]


def test_only_one_answer_runs_at_a_time(client, model, pool):
    answers = [pool.submit(_ask, client, f"問題{i}") for i in range(4)]
    assert model.started.wait(WAIT)
    model.release.set()
    assert {a.result(WAIT).json()["reply"] for a in answers} == {f"回覆 問題{i}" for i in range(4)}
    assert model.most == 1


def test_same_conversation_keeps_question_and_answer_together(client, model, pool):
    conversation = client.post("/api/conversations").json()["id"]
    first = pool.submit(_ask, client, "第一題", conversation)
    assert model.started.wait(WAIT)
    second = pool.submit(_ask, client, "第二題", conversation)
    model.release.set()
    assert first.result(WAIT).status_code == second.result(WAIT).status_code == 200
    assert _stored(client, conversation) == ["第一題", "回覆 第一題", "第二題", "回覆 第二題"]
    assert model.calls[1] == ("第二題", [("第一題", "回覆 第一題")])


@pytest.mark.parametrize("action", ["clear", "delete"])
def test_conversation_removed_while_answering(client, model, pool, action):
    conversation = client.post("/api/conversations").json()["id"]
    answer = pool.submit(_ask, client, "你好", conversation)
    assert model.started.wait(WAIT)
    if action == "clear":
        client.post(f"/api/conversations/{conversation}/clear")
    else:
        client.delete(f"/api/conversations/{conversation}")
    model.release.set()
    assert answer.result(WAIT).status_code == 200
    if action == "clear":
        assert _stored(client, conversation) == []
    else:
        assert client.get(f"/api/conversations/{conversation}").status_code == 404


def test_failed_answer_does_not_block_the_next_one(client, monkeypatch):
    conversation = client.post("/api/conversations").json()["id"]

    def broken(*_, **__):
        raise RuntimeError("壞了")
    monkeypatch.setattr(backend, "smart_reply_traced", broken)
    with pytest.raises(RuntimeError):
        _ask(client, "你好", conversation)
    monkeypatch.setattr(backend, "smart_reply_traced", lambda *_, **__: ("t", "好了"))
    assert _ask(client, "你好", conversation).json()["reply"] == "好了"
    assert _stored(client, conversation) == ["你好", "好了"]
