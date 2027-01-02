"""json_store.py — 所有 JSON 紀錄檔（對話、記憶、用量、通知、候選學習內容）共用的讀寫。

為什麼不直接 write_text()：寫到一半斷電或關機，檔案會只剩半截；下次讀不出來就當成
「沒有資料」，再存一次，全部紀錄就真的不見了。這裡的做法：
- 寫入：先寫到旁邊的暫存檔、確定落到磁碟，再一次換過去，不會出現半截的檔案。
- 讀取：內容壞掉時，先把壞檔改名成 `檔名.broken-時間` 留著，再當成空的。
- 讀不到（權限、被其他程式佔用）就直接報錯，不可以當成空的，否則下一次存檔會蓋掉原本的資料。
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)
_WINDOWS_RETRIES = 20      # Windows 上檔案正被防毒或另一個程式開著時，改名會暫時失敗


def _retry(action):
    for attempt in range(_WINDOWS_RETRIES):
        try:
            return action()
        except PermissionError:
            if attempt == _WINDOWS_RETRIES - 1:
                raise
            time.sleep(0.02)


def load_json(path: Path, kind: type = list):
    """讀出 kind（list 或 dict）；檔案不存在回傳空的，壞掉的檔案先留一份再回傳空的。"""
    path = Path(path)
    try:
        raw = _retry(path.read_bytes)
    except FileNotFoundError:
        return kind()
    if not raw.strip():
        return kind()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
        if isinstance(data, kind):
            return data
        reason = f"內容不是 {kind.__name__}"
    except ValueError as exc:      # JSONDecodeError 與 UnicodeDecodeError 都是 ValueError
        reason = str(exc)
    broken = path.with_name(f"{path.name}.broken-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}")
    _retry(lambda: os.replace(path, broken))
    log.error("%s 讀不出來（%s），已改名為 %s 保留，從空白重新開始", path.name, reason, broken.name)
    return kind()


def save_json(data, path: Path, indent: int | None = 2) -> None:
    """整份寫好才換過去；中途失敗時原本的檔案不會變。"""
    path = Path(path)
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        _retry(lambda: os.replace(temp, path))
    finally:
        temp.unlink(missing_ok=True)
