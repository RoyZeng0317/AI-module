"""使用者版：要登入才能用、看不到別人的資料，也碰不到管理員的功能。"""
import io
import json
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web.backend import app as backend

import chats
import calculus_solver
import tools

ADMIN = {"username": "Roy管理", "password": "管理員的密碼 1"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for module, name in ((backend.admin_gui, "AUTH_PATH"), (backend.usage_store, "USAGE_PATH"), (backend.convo_store, "CONVERSATIONS_PATH"),
                         (backend.session_store, "SESSION_PATH"), (backend.notify_store, "NOTIFICATIONS_PATH")):
        monkeypatch.setattr(module, name, tmp_path / f"{name}.json")
    backend.admin_gui._sessions.clear()
    backend.admin_gui._login_attempts.clear()
    backend._chat_request_log.clear()
    backend.admin_gui.set_password(**ADMIN)


def visitor():
    return TestClient(backend.app, raise_server_exceptions=False)


def member(name="小明", password="password-1"):
    client = visitor()
    assert client.post("/api/account/register", json={"username": name, "password": password}).status_code == 200
    return client


def say(client, message, **extra):
    with patch.object(backend, "smart_reply_traced", return_value=("處理過程", "回答")) as model:
        return client.post("/api/chat", json={"message": message, **extra}), model


def test_nothing_works_before_login():
    client = visitor()
    for method, path in [("GET", "/api/conversations"), ("POST", "/api/conversations"), ("GET", "/api/conversations/x"), ("GET", "/api/usage"),
                         ("GET", "/api/notifications"), ("GET", "/api/gpu_info"), ("POST", "/api/live/listen")]:
        assert client.request(method, path).status_code == 401, path
    response, model = say(client, "你好")
    assert response.status_code == 401 and not model.called
    assert client.post("/api/detect", files={"frame": b"x"}).status_code == 401
    assert client.post("/api/voice/speak", json={"text": "你好"}).status_code == 401
    for path in ("/ws/detect", "/ws/live"):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(path):
            pass
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_register_login_logout():
    client = member("小明")
    assert client.get("/api/account/session").json() == {"role": "user", "name": "小明"}
    assert "sinco_user" in client.cookies
    assert client.post("/api/account/logout").status_code == 200
    assert client.get("/api/account/session").json()["role"] is None
    assert client.post("/api/account/login", json={"username": " 小明 ", "password": "password-1"}).json()["role"] == "user"


def test_logout_really_ends_the_session():
    client = member()
    token = client.cookies["sinco_user"]
    client.post("/api/account/logout")
    stolen = visitor()
    stolen.cookies.set("sinco_user", token)
    assert stolen.get("/api/conversations").status_code == 401


@pytest.mark.parametrize("name,password,status", [
    ("a", "password-1", 400), ("   ", "password-1", 400), ("x" * 25, "password-1", 400), ("a\nb", "password-1", 400), ("ok", "short", 400),
    ("ok", "x" * 257, 422), ("Roy管理", "password-1", 409), ("ｒｏｙ管理", "password-1", 409), ("'; DROP TABLE users; --", "password-1", 200)])
def test_odd_registrations(name, password, status):
    assert visitor().post("/api/account/register", json={"username": name, "password": password}).status_code == status
    member("之後的人")


def test_same_name_cannot_be_taken_twice():
    member("Alice")
    assert visitor().post("/api/account/register", json={"username": "ＡＬＩＣＥ", "password": "password-2"}).status_code == 409


def test_wrong_password_and_unknown_name_look_the_same_and_are_limited():
    member("小明")
    wrong = visitor().post("/api/account/login", json={"username": "小明", "password": "not-this-one"})
    unknown = visitor().post("/api/account/login", json={"username": "沒有這個人", "password": "not-this-one"})
    assert (wrong.status_code, wrong.json()) == (unknown.status_code, unknown.json()) == (401, {"detail": "帳號或密碼不對"})
    codes = [visitor().post("/api/account/login", json={"username": "小明", "password": "not-this-one"}).status_code for _ in range(6)]
    assert codes[-1] == 429
    member("別人不受影響")


def test_secrets_are_not_stored_in_the_clear():
    client = member("小明", "my-secret-pass")
    data = backend.accounts.DB_PATH.read_bytes()
    assert b"my-secret-pass" not in data and client.cookies["sinco_user"].encode() not in data


def test_expired_session(monkeypatch):
    client = member()
    now = time.time()
    monkeypatch.setattr(backend.accounts.time, "time", lambda: now + backend.accounts.SESSION_SEC + 1)
    assert client.get("/api/account/session").json()["role"] is None


def test_people_cannot_see_each_others_conversations():
    first, second = member("小明"), member("小華")
    chat = first.post("/api/conversations").json()["id"]
    say(first, "我的祕密", conversation_id=chat)
    assert second.get("/api/conversations").json() == []
    assert second.get(f"/api/conversations/{chat}").status_code == 404
    assert second.delete(f"/api/conversations/{chat}").status_code == 404
    assert say(second, "你好", conversation_id=chat)[0].status_code == 404
    assert first.get("/api/usage").json()["chars_used"] > 0 == second.get("/api/usage").json()["chars_used"]


def test_change_password_signs_out_other_devices():
    first = member()
    other = visitor()
    other.post("/api/account/login", json={"username": "小明", "password": "password-1"})
    assert first.post("/api/account/password", json={"password": "wrong-one", "new_password": "password-2"}).status_code == 403
    assert first.post("/api/account/password", json={"password": "password-1", "new_password": "password-2"}).status_code == 200
    assert first.get("/api/conversations").status_code == 200 and other.get("/api/conversations").status_code == 401


def test_delete_account_removes_everything():
    client, other = member("小明"), member("小華")
    for person in (client, other):
        say(person, "你好", conversation_id=person.post("/api/conversations").json()["id"])
    assert client.post("/api/account/delete", json={"password": "wrong-one"}).status_code == 403
    assert client.post("/api/account/delete", json={"password": "password-1"}).status_code == 200
    assert client.get("/api/conversations").status_code == 401
    assert [c["owner"] for c in backend.convo_store._load()] == ["user:2"] == list(backend.usage_store._load())
    assert member("小明").get("/api/conversations").json() == []


def test_public_replies_hide_how_it_works(tmp_path):
    response, model = say(member(), "你好", force_mode="nvidia", persona="周柯宇")
    assert response.json() == {"reply": "回答", "conversation_id": None, "trace": ""}
    assert model.call_args.kwargs["force_mode"] == "auto" and model.call_args.kwargs["public"] is True
    assert model.call_args.kwargs["character"] is None
    assert backend.session_store.load_session() == []


@pytest.mark.parametrize("command", ["/open {}", "/preview {}", "/see {}", "/data analyze {}", "/memory", "/memory add user x", "/learn", "/resume", "/rules",
                                     "/RULES", " /preview {}"])
def test_commands_that_touch_this_computer_are_admin_only(tmp_path, command):
    secret = tmp_path / "secret.txt"
    secret.write_text("不能外流", encoding="utf-8")
    response, model = say(member(), command.format(secret))
    assert "沒有這個指令" in response.json()["reply"] and not model.called


def test_admin_functions_refuse_members():
    client = member()
    assert client.get("/api/gpu_info").status_code == 403
    assert client.post("/api/notifications", json={"message": "假通知"}).status_code == 403
    assert client.post("/api/notifications/mark_all_read").status_code == 403
    assert client.get("/api/admin/usage").status_code == 401
    assert client.get("/api/commands").json() == {"commands": ["chat", "clear", "help"], "arg_suggestions": {}, "model_modes": ["auto"],
                                                 "model_labels": {"auto": "自動"}}
    assert not [r for r in client.get("/api/features").json()["routes"] if "admin" in r or "gpu" in r]


def test_technical_errors_stay_on_the_server():
    client = member()
    with patch.object(backend, "smart_reply_traced", side_effect=RuntimeError("C:\\Users\\roy\\secret")):
        response = client.post("/api/chat", json={"message": "你好"})
    assert (response.status_code, response.json()["detail"]) == (500, backend.PUBLIC_ERROR)
    with patch.object(backend, "smart_reply_traced", return_value=("t", chats._NOT_TRAINED_MESSAGE)):
        response = client.post("/api/chat", json={"message": "你好"})
    assert (response.status_code, response.json()["detail"]) == (503, backend.PUBLIC_ERROR)
    with patch.object(backend, "smart_reply_traced", return_value=("t", "台積電\n執行 python tranning/stock_models.py --train 之後就會顯示。\n僅供參考")):
        assert client.post("/api/chat", json={"message": "你好"}).json()["reply"] == "台積電\n僅供參考"


def test_same_login_opens_the_admin_edition():
    client = visitor()
    assert client.post("/api/account/login", json=ADMIN).json() == {"role": "admin", "name": "Roy管理"}
    response, model = say(client, "你好", force_mode="code")
    assert response.json()["trace"] == "處理過程" and model.call_args.kwargs["force_mode"] == "code"
    assert "memory" in client.get("/api/commands").json()["commands"]
    member("小華").get("/api/usage")
    say(member("小美"), "你好")
    assert "小美" in [c["name"] for c in client.get("/api/admin/usage").json()["clients"]]
    client.post("/api/account/logout")
    assert client.get("/api/commands").json()["commands"] == backend.PUBLIC_COMMANDS and client.get("/api/usage").status_code == 401


def test_live_camera_questions_hide_details(as_user):
    with patch.object(backend, "smart_reply_traced", side_effect=RuntimeError("secret")), visitor().websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "ask", "text": "你好"}))
        assert ws.receive_json() == {"type": "error", "text": backend.PUBLIC_ERROR}


def test_public_chat_cannot_reach_this_computer(tmp_path):
    for message in ("執行 git status", "pip list", f"分析 {tmp_path}/a.csv"):
        with patch.object(tools.terminal_exec, "run_command") as run:
            tools.route_reply(message, public=True)
        assert not run.called
    with patch.object(tools, "recognize_image") as look:
        for source in ("/etc/a.png", "http://127.0.0.1:8080/a.png"):
            assert "影像辨識" in tools.route_reply(f"辨識圖片 {source}", public=True)[1]
    assert not look.called


@pytest.mark.parametrize("text", ["__import__('os').getpid()*x", "open('a').read()", "x.func", "().__class__", "lambda: x", "9^9^9^9*x", "x^99999999", "print(x)",
                                  "x" + "+x" * 500])
def test_math_questions_never_run_code(text):
    assert calculus_solver.parse_and_solve(f"{text} 的微分") is None


def test_math_questions_still_work():
    for text in ("3x^2+5x", "2x sin(x)", "(x^2+1)^3", "1.5x^2", "x e^x", "sqrt(x)/x"):
        assert calculus_solver.parse_and_solve(f"{text} 的微分")


def test_quiz_is_not_shared_between_people():
    first, second = TestClient(backend.app), TestClient(backend.app)
    for client, name in ((first, "出題的人"), (second, "另一個人")):
        assert client.post("/api/account/register", json={"username": name, "password": "password-1"}).status_code == 200
    def ask(client, text):
        return client.post("/api/chat", json={"message": text}).json()["reply"]
    assert "題目" in ask(first, "出一題微積分")
    other = ask(second, "解題")
    assert "答案" not in other
    assert "答案" in ask(first, "解題")


def test_network_error_details_are_removed():
    reply = backend._public_reply("2330 的新聞查不到（URLError），請稍後再試。\n"
                                     "^TWII：無法下載外部市場的資料：^TWII URLError: <urlopen error x>；SPY URLError: y")
    assert reply == "2330 的新聞查不到，請稍後再試。\n^TWII：無法下載外部市場的資料"
    code = "TypeError: unsupported operand 代表型別不合（例如字串加數字）"
    assert backend._public_reply(code) == code
