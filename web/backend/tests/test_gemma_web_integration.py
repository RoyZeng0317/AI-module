from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import app as backend
from lib.llm.local import Conversation, Reply, read_usage
import pytest

pytestmark = pytest.mark.usefixtures("as_admin")


def local_client():
    return TestClient(backend.app, base_url="http://127.0.0.1:8080",
                      client=("127.0.0.1", 55555))


def test_model_menu_opt_in(monkeypatch):
    monkeypatch.delenv("AI_MODULE_GEMMA_WEB", raising=False)
    c = local_client()
    assert "gemma" not in c.get("/api/commands").json()["model_modes"]
    assert c.post("/api/chat", json={"message":"你好", "force_mode":"gemma"}).status_code == 403
    monkeypatch.setenv("AI_MODULE_GEMMA_WEB", "1")
    modes = c.get("/api/commands").json()
    assert "gemma" in modes["model_modes"]
    assert "gemma" in modes["arg_suggestions"]["model"]
    assert c.post("/api/chat", headers={"Origin":"https://example.org"}, json={
        "message":"你好", "force_mode":"gemma"}).status_code == 403


def test_gemma_uses_existing_history_without_other_model(monkeypatch):
    monkeypatch.setenv("AI_MODULE_GEMMA_WEB", "1")
    monkeypatch.setattr(backend.usage_store, "get_usage", lambda *_:0)
    monkeypatch.setattr(backend.usage_store, "add_usage", lambda *_:None)
    monkeypatch.setattr(backend, "_check_chat_rate_limit", lambda *_:None)
    seen = []
    monkeypatch.setattr(backend, "_build_chat_history", lambda *_:[("原本九點","知道了")])
    monkeypatch.setattr(backend.convo_store, "get_conversation", lambda *_:{"messages":[]})
    monkeypatch.setattr(backend.convo_store, "append_message", lambda *args:seen.append(args))
    monkeypatch.setattr(backend.gemma_web, "reply",
                        lambda message, hist: Reply(f"{hist[0][0]}改{message}", .4567, tokens=8,
                                                    prompt_tokens=103, total_tokens=111))
    def other(*_, **__):
        raise AssertionError("unexpected inference engine")
    monkeypatch.setattr(backend, "smart_reply_traced", other)
    monkeypatch.setattr(backend.session_store, "record_turn", lambda *_, **__:None)
    r = local_client().post("/api/chat", json={"message":"七點", "force_mode":"gemma", "conversation_id":"demo"})
    assert r.status_code == 200, r.text
    assert r.json()["reply"] == "原本九點改七點"
    trace = r.json()["trace"]
    assert trace == {"type":"local_gemma_usage", "model":backend.gemma_web.LABEL,
                     "prompt_tokens":103, "completion_tokens":8, "total_tokens":111,
                     "reasoning_tokens":None, "seconds":.457, "tokens_per_second":None}
    assert [m[1] for m in seen] == ["user", "assistant"]


def test_token_counts_missing_or_explicit_zero():
    assert read_usage({}) == dict(tokens=None, prompt_tokens=None, total_tokens=None,
                                 reasoning_tokens=None, tokens_per_second=None)
    source = {"usage":{"prompt_tokens":True, "completion_tokens":11, "total_tokens":"26",
                       "completion_tokens_details":{"reasoning_tokens":0}},
              "timings":{"predicted_per_second":8.75}}
    assert read_usage(source) == dict(tokens=11, prompt_tokens=None, total_tokens=None,
                                      reasoning_tokens=0, tokens_per_second=8.75)
    source["usage"]["completion_tokens_details"]["reasoning_tokens"] = 3
    assert read_usage(source)["reasoning_tokens"] == 3


def test_normalization_and_model_free_guard_preserve_usage():
    reply = Reply("台湾", .33, tokens=4, prompt_tokens=22, total_tokens=26, reasoning_tokens=1)
    chat = Conversation(lambda _: reply, convert=lambda _: "臺灣")
    guard = chat.send("我剛剛說什麼？")
    assert not guard.model_invoked and guard.reasoning_tokens is None
    assert "沒有呼叫模型" in backend.gemma_web.usage_trace(guard)
    assert chat.send("您好") == Reply("臺灣", .33, tokens=4, prompt_tokens=22,
                                     total_tokens=26, reasoning_tokens=1)


def test_other_model_trace_unchanged(monkeypatch):
    monkeypatch.setattr(backend.usage_store, "get_usage", lambda *_:0)
    monkeypatch.setattr(backend.usage_store, "add_usage", lambda *_:None)
    monkeypatch.setattr(backend, "_check_chat_rate_limit", lambda *_:None)
    monkeypatch.setattr(backend.session_store, "record_turn", lambda *_, **__:None)
    monkeypatch.setattr(backend, "smart_reply_traced", lambda *_, **__:("old trace", "old reply"))
    r = local_client().post("/api/chat", json={"message":"測試", "force_mode":"sinco"})
    assert r.status_code == 200
    assert r.json()["reply"] == "old reply" and r.json()["trace"] == "old trace"
