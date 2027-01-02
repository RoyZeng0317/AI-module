"""用量紀錄：24 小時外的要清掉，不然檔案只會越來越大。"""
import json
import time

from web.backend import usage_store


def test_add_usage_drops_everyones_expired_entries(tmp_path):
    path = tmp_path / "usage.json"
    now = time.time()
    path.write_text(json.dumps({
        "很久沒來": [{"ts": now - 90000, "chars": 5}],
        "還在用": [{"ts": now - 90000, "chars": 7}, {"ts": now - 60, "chars": 3}],
    }), encoding="utf-8")
    assert usage_store.add_usage("新的人", 10, path=path) == 10
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved) == {"還在用", "新的人"}
    assert usage_store.get_usage("還在用", path=path) == 3


def test_usage_counts_only_last_24_hours(tmp_path):
    path = tmp_path / "usage.json"
    now = time.time()
    path.write_text(json.dumps({"a": [{"ts": now - 86401, "chars": 5}, {"ts": now - 86000, "chars": 2}]}), encoding="utf-8")
    assert usage_store.get_usage("a", path=path) == 2
    assert usage_store.add_usage("a", 1, path=path) == 3
    usage_store.forget("a", path=path)
    assert usage_store.get_usage("a", path=path) == 0
