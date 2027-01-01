"""共用的身分：沒登入的人什麼都不能用，所以測試要先說明自己是誰。"""
import pytest

from web.backend import app as backend


@pytest.fixture(autouse=True)
def _own_accounts(tmp_path, monkeypatch):
    """測試不能動到真正的帳號資料。"""
    monkeypatch.setattr(backend.accounts, "DB_PATH", tmp_path / "accounts.db")
    backend.accounts._attempts.clear()


@pytest.fixture
def as_admin(monkeypatch):
    monkeypatch.setattr(backend.admin_gui, "is_admin", lambda connection: True)


@pytest.fixture
def as_user(monkeypatch):
    monkeypatch.setattr(backend.admin_gui, "is_admin", lambda connection: False)
    monkeypatch.setattr(backend.accounts, "current_user", lambda connection: (1, "小明"))
