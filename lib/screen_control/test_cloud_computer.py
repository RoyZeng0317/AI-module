"""模型的 Linux 電腦：不需要 Docker 的部分。真的開機測試見 README「測試」。"""
import subprocess

import pytest

from lib.screen_control import cloud_computer as cloud


@pytest.mark.parametrize("given,expected", [
    ("example.com", "https://example.com"), ("http://a.b/c?d=e", "http://a.b/c?d=e"), ("localhost:8000/x", "https://localhost:8000/x"),
])
def test_urls_accepted(given, expected):
    assert cloud.check_url(given) == expected


@pytest.mark.parametrize("url", ["file:///etc/passwd", "javascript:alert(1)", "chrome://settings", "data:text/html,x", "https://", "a b"])
def test_urls_rejected(url):
    with pytest.raises(cloud.CloudError):
        cloud.check_url(url)


def fake_docker(monkeypatch, code, out=b"", err=b""):
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, code, out, err)
    monkeypatch.setattr(cloud, "_docker", run)
    return calls


def test_messages_when_not_ready(monkeypatch):
    monkeypatch.setattr(cloud.shutil, "which", lambda name: None)
    assert "Docker Desktop" in cloud.run_cloud("start")
    fake_docker(monkeypatch, 1, err=b"Error: No such container: x")
    assert cloud.run_cloud("status") == "關機中"
    assert "還沒開機" in cloud.run_cloud("open example.com")
    fake_docker(monkeypatch, 1, err=b"Cannot connect to the Docker daemon")
    assert "連不到 Docker" in cloud.run_cloud("status")


def test_usage_for_unknown_or_incomplete():
    for arg in ("", "help", "open", "do", "fly"):
        assert cloud.run_cloud(arg) == cloud.USAGE


def test_browser_error_is_reported(monkeypatch):
    monkeypatch.setattr(cloud, "_require_running", lambda: None)
    fake_docker(monkeypatch, 1, out='{"ok": false, "error": "打不開"}'.encode())
    assert cloud.run_cloud("open example.com") == "打不開"
    fake_docker(monkeypatch, 1, out=b"", err=b"boom")
    assert "boom" in cloud.run_cloud("read")
