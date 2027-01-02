"""上線需要的部分：健康檢查、紀錄格式、請求編號。"""
import json
import logging
import sys

import pytest
from fastapi.testclient import TestClient

import logging_setup
from web.backend import app as backend

client = TestClient(backend.app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _own_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(backend.convo_store, "MEMORY_DIR", tmp_path)
    monkeypatch.setattr(backend.usage_store, "USAGE_PATH", tmp_path / "usage.json")


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    root.setLevel(level)
    root.handlers[:] = handlers
    logging.captureWarnings(False)


def _record(message, *args, **fields):
    record = logging.LogRecord("sinco", logging.INFO, __file__, 1, message, args, None)
    if fields:
        record.fields = fields
    return record


def test_health_needs_no_login():
    assert client.get("/api/health").json() == {"status": "ok"}
    ready = client.get("/api/health/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "checks": {"storage": "ok", "database": "ok", "frontend": "ok"}}


def test_not_ready_when_data_cannot_be_saved(tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "不是資料夾"
    blocker.write_text("x")
    monkeypatch.setattr(backend.convo_store, "MEMORY_DIR", blocker)
    monkeypatch.setattr(backend.accounts, "DB_PATH", blocker / "accounts.db")
    response = client.get("/api/health/ready")
    assert response.status_code == 503
    assert response.json()["checks"] == {"storage": "error", "database": "error", "frontend": "ok"}
    assert str(blocker) not in response.text        # 沒登入的人看不到伺服器路徑
    assert str(blocker) in caplog.text              # 原因在紀錄裡
    assert client.get("/api/health").status_code == 200


def test_read_only_account_database_is_not_ready(monkeypatch):
    """從備份還原後忘了改檔案擁有者：讀得到、寫不進去，沒有人能登入。"""
    import sqlite3
    path = backend.accounts.DB_PATH
    backend.accounts._connect().close()
    monkeypatch.setattr(backend.accounts, "_connect", lambda: sqlite3.connect(f"file:{path}?mode=ro", uri=True))
    assert client.get("/api/health/ready").json()["checks"]["database"] == "error"


def test_damaged_account_database_is_not_ready(monkeypatch):
    backend.accounts.DB_PATH.write_bytes(b"this is not a database" * 100)
    assert client.get("/api/health/ready").json()["checks"]["database"] == "error"


def test_every_request_is_logged_once_with_its_id(caplog):
    with caplog.at_level(logging.DEBUG, "sinco.access"):
        response = client.get("/api/usage?token=secret")
    (record,) = [r for r in caplog.records if r.name == "sinco.access"]
    assert record.fields["status"] == 401 and record.fields["path"] == "/api/usage"
    assert "secret" not in record.getMessage()
    assert len(response.headers["X-Request-ID"]) == 12


def test_health_checks_do_not_fill_the_log(caplog):
    with caplog.at_level(logging.DEBUG, "sinco.access"):
        client.get("/api/health")
    assert [r.levelno for r in caplog.records if r.name == "sinco.access"] == [logging.DEBUG]


def test_crash_is_logged_and_reply_carries_the_id(monkeypatch, caplog):
    def broken(_client):
        raise RuntimeError("壞掉了")
    monkeypatch.setattr(backend.convo_store, "list_conversations", broken)
    monkeypatch.setattr(backend, "_resolve_client_id", lambda request: "user:1")
    with caplog.at_level(logging.INFO, "sinco.access"):
        response = client.get("/api/conversations")
    assert response.status_code == 500 and len(response.headers["X-Request-ID"]) == 12
    assert [(r.levelname, r.fields["status"]) for r in caplog.records if r.name == "sinco.access"] == [("ERROR", 500)]


def test_worker_threads_keep_the_request_id(as_user, monkeypatch):
    seen = []
    monkeypatch.setattr(backend, "smart_reply_traced",
                        lambda *args, **kwargs: (seen.append(logging_setup.request_id.get()), "ok"))
    response = client.post("/api/chat", json={"message": "你好"})
    assert seen == [response.headers["X-Request-ID"]]


def test_text_format_is_one_line_even_with_hostile_input():
    line = logging_setup.TextFormatter().format(_record("GET %s", "/a\n2027-01-01 INFO 假的紀錄\x1b[31m"))
    assert "\n" not in line and "\x1b" not in line and "\\n" in line


def test_json_format_has_fields_and_exception():
    try:
        raise ValueError("中文\n第二行")
    except ValueError:
        record = _record("失敗", status=500)
        record.exc_info = sys.exc_info()
    line = logging_setup.JsonFormatter().format(record)
    entry = json.loads(line)
    assert "\n" not in line
    assert entry["status"] == 500 and entry["level"] == "INFO" and "ValueError: 中文" in entry["exception"]


def test_configure_twice_prints_once(restore_logging, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "warning")
    logging_setup.configure()
    logging_setup.configure()
    root = logging.getLogger()
    assert root.handlers.count(logging_setup._handler) == 1 and root.level == logging.WARNING


@pytest.mark.parametrize("name", ["LOG_LEVEL", "LOG_FORMAT"])
def test_wrong_setting_stops_with_a_reason(restore_logging, monkeypatch, name):
    monkeypatch.setenv(name, "隨便")
    with pytest.raises(SystemExit, match=name):
        logging_setup.configure()


@pytest.mark.parametrize("prefix", ["", "/AI-Module"])
def test_container_healthcheck_follows_the_real_answer(monkeypatch, capsys, prefix):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import healthcheck
    answers = [200, 503]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(answers.pop(0) if self.path == f"{prefix}/api/health/ready" else 404)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("PORT", str(server.server_port))
    monkeypatch.setenv("MOUNT_PREFIX", prefix)
    try:
        assert [healthcheck.main(), healthcheck.main()] == [0, 1]
    finally:
        server.shutdown()
        server.server_close()
    assert healthcheck.main() == 1               # 後端沒開
