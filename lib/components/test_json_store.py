"""json_store.py：斷電、壞檔、被其他程式佔用時，紀錄都不可以無聲消失。"""
import json
import os

import pytest

from lib.components import conversation_store, json_store, memory_store, session_store
from lib.components.json_store import load_json, save_json


def _broken(folder):
    return [p for p in folder.iterdir() if ".broken-" in p.name]


def test_missing_and_empty_files_are_empty(tmp_path):
    (tmp_path / "empty.json").write_text(" \n", encoding="utf-8")
    assert load_json(tmp_path / "none.json") == []
    assert load_json(tmp_path / "none.json", dict) == {}
    assert load_json(tmp_path / "empty.json") == []
    assert not _broken(tmp_path)


def test_round_trip_keeps_chinese_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "新資料夾" / "a.json"
    save_json([{"字": "你好"}], path)
    assert load_json(path) == [{"字": "你好"}]
    assert "你好" in path.read_text(encoding="utf-8")
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]


@pytest.mark.parametrize("raw", [
    b'[{"text": "abc"',                          # 寫到一半
    '[{"text": "你好"}]'.encode()[:-5],           # 中文字被切斷，不是合法的 UTF-8
    b'{"not": "a list"}',
    b"\x00" * 64,                                # 斷電後常見：整個檔案變成 0
])
def test_damaged_file_is_kept_aside(tmp_path, raw):
    path = tmp_path / "a.json"
    path.write_bytes(raw)
    assert load_json(path) == []
    assert _broken(tmp_path)[0].read_bytes() == raw


def test_bom_from_notepad_is_accepted(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("[1]", encoding="utf-8-sig")
    assert load_json(path) == [1]


def test_interrupted_save_keeps_old_content(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    save_json([1], path)

    def power_cut(*_):
        raise OSError("disk full")

    monkeypatch.setattr(json_store.os, "fsync", power_cut)
    with pytest.raises(OSError):
        save_json([1, 2], path)
    assert load_json(path) == [1]
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_unserializable_data_does_not_touch_the_file(tmp_path):
    path = tmp_path / "a.json"
    save_json([1], path)
    with pytest.raises(TypeError):
        save_json([object()], path)
    assert load_json(path) == [1]


def test_locked_file_is_retried_then_reported_not_treated_as_empty(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    save_json([1], path)
    monkeypatch.setattr(json_store.time, "sleep", lambda s: None)
    real, calls = os.replace, []

    def busy_twice(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in use")
        real(src, dst)

    monkeypatch.setattr(json_store.os, "replace", busy_twice)
    save_json([2], path)
    assert load_json(path) == [2]

    def always_busy(*_):
        raise PermissionError("in use")

    monkeypatch.setattr(json_store.Path, "read_bytes", always_busy)
    with pytest.raises(PermissionError):
        load_json(path)


def test_stores_do_not_erase_a_damaged_history(tmp_path):
    for name, write in [
        ("memory", lambda p: memory_store.add_memory("project", "新的", path=p)),
        ("session", lambda p: session_store.record_turn("問", "答", path=p)),
        ("conversations", lambda p: conversation_store.create_conversation(path=p)),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "a.json"
        old = json.dumps([{"id": "1", "text": "很重要"}], ensure_ascii=False).encode()[:-4]
        path.write_bytes(old)
        write(path)
        assert len(load_json(path)) == 1
        assert _broken(folder)[0].read_bytes() == old
