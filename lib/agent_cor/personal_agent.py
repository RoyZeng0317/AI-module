"""Offline personal assistant. No network, shell, model-directed tool execution, or cloud credentials."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re
import secrets
import sqlite3
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
TZ = dt.timezone(dt.timedelta(hours=8), "Taipei")
ACTION_TTL = dt.timedelta(minutes=15)
CLOUD_EXAMPLE = """請獨立審查一個虛構 Windows 本機私人助理規格，繁體中文簡答。
助理沒有網路或任意命令權限。讀本機待辦不需核准；新增或完成待辦先顯示草稿，再由本人輸入短時效核准碼。預約、寄信、刪檔及公開發布均不做；資料只進專案內 SQLite。
請列出 3 個驗收案例，每項含輸入、預期行為、不能觸發的動作。請不要操作電腦、登入服務、連結帳號、寄信或上傳資料。這是一個純文字審查。"""
HELP = """本機私人助理（台灣時間、不連網）
  待辦 / 今天行程 / 準備清單
  新增待辦 明天 19:00 複習電路學
  新增待辦 2026-12-30 13:00 電路學期末考
  完成待辦 1
  確認 <代碼> / 取消 <代碼>
  請理解：幫我記下明晚七點複習電路學
  讀取行事曆 我的行程.ics
  協作範本（只顯示預寫的虛構範本，不傳送）
  說明 / 離開
新增與完成先預覽；改動本機資料前會要求確認。"""

def now_taipei():
    return dt.datetime.now(TZ)

def clean_title(value):
    value = value.strip()
    if not 1 <= len(value) <= 160 or any(unicodedata.category(c).startswith("C") for c in value):
        raise ValueError("標題需為 1–160 個字且不能含控制字元。")
    return value

def add_spec(text, today):
    match = re.fullmatch(r"(?:(今天|明天|後天|\d{4}-\d{2}-\d{2})\s+(?:(\d{1,2}:\d{2})\s+)?)?(.+)", text)
    if not match:
        raise ValueError("請輸入待辦標題。")
    date, time, title = match.groups()
    if not date and re.match(r"\d{1,4}[-/]\d", title):
        raise ValueError("日期請填 YYYY-MM-DD，後面再加待辦標題。")
    when = None
    if date:
        days = {"今天": 0, "明天": 1, "後天": 2}
        try:
            d = today + dt.timedelta(days=days[date]) if date in days else dt.date.fromisoformat(date)
            if time:
                h, m = map(int, time.split(":"))
                when = dt.datetime.combine(d, dt.time(h, m), TZ).isoformat()
            else:
                when = d.isoformat()
        except ValueError as exc:
            raise ValueError("日期或時間無效，請先修正。") from exc
    return {"title": clean_title(title), "when": when}

def display_when(value):
    return value[:16].replace("T", " ") if value else "未定日期"

class Desk:
    def __init__(self, db=None, clock=now_taipei, interpret=None):
        self.clock = clock
        self.interpret = interpret
        if db is None:
            parent = ROOT / "lib" / "agent_cor" / "_local_state"
            if not parent.resolve().is_relative_to(ROOT):
                raise ValueError("助理資料夾指到專案之外，已停止。")
            parent.mkdir(exist_ok=True)
            db = parent / "desk.sqlite3"
            if db.is_symlink():
                raise ValueError("助理資料檔不可為連結。")
        self.cx = sqlite3.connect(db, timeout=5, isolation_level=None)
        self.cx.row_factory = sqlite3.Row
        self.cx.executescript("""
            CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, title TEXT NOT NULL,
                        scheduled TEXT, done INTEGER NOT NULL DEFAULT 0 CHECK(done IN(0,1)));
            CREATE TABLE IF NOT EXISTS proposals(code TEXT PRIMARY KEY, op TEXT NOT NULL,
                        payload TEXT NOT NULL, expires TEXT NOT NULL);
        """)

    def close(self):
        self.cx.close()

    def propose(self, op, payload, summary):
        code = secrets.token_hex(4)
        now = self.clock()
        self.cx.execute("DELETE FROM proposals WHERE expires <= ?", (now.isoformat(),))
        self.cx.execute("INSERT INTO proposals VALUES (?,?,?,?)",
                        (code, op, json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                         (now + ACTION_TTL).isoformat()))
        return f"預覽，尚未變更待辦：{summary}\n15 分鐘內輸入「確認 {code}」；不做就輸入「取消 {code}」。"

    def decide(self, verb, code):
        self.cx.execute("BEGIN IMMEDIATE")
        try:
            row = self.cx.execute("SELECT * FROM proposals WHERE code=?", (code,)).fetchone()
            self.cx.execute("DELETE FROM proposals WHERE code=?", (code,))
            if not row or row["expires"] <= self.clock().isoformat():
                out = "找不到有效提案（已過期、已處理或代碼不符）。"
            elif verb == "取消":
                out = "已取消，沒有變更待辦。"
            else:
                p = json.loads(row["payload"])
                if row["op"] == "add":
                    c = self.cx.execute("INSERT INTO tasks(title,scheduled) VALUES(?,?)",
                                        (clean_title(p["title"]), p["when"]))
                    out = f"已新增待辦 #{c.lastrowid}：{p['title']}｜{display_when(p['when'])}。"
                elif row["op"] == "done":
                    c = self.cx.execute("UPDATE tasks SET done=1 WHERE id=? AND done=0", (p["id"],))
                    out = f"已完成待辦 #{p['id']}。" if c.rowcount == 1 else "此待辦已完成或不存在。"
                else:
                    raise ValueError("不支援的提案動作。")
            self.cx.commit()
            return out
        except Exception:
            self.cx.rollback()
            raise

    def list(self, day=None, limit=30):
        like = day.isoformat() if day else None
        rows = self.cx.execute("""SELECT * FROM tasks WHERE done=0
            AND (? IS NULL OR substr(scheduled,1,10)=?)
            ORDER BY (scheduled IS NULL),scheduled,id LIMIT ?""", (like, like, limit)).fetchall()
        if not rows:
            return ("今天" if day else "目前") + "沒有未完成的本機待辦。"
        return "\n".join(f"#{r['id']} {display_when(r['scheduled'])}｜{r['title']}" for r in rows)

    def handle(self, text):
        request = text.strip()
        if len(request) > 500 or any(unicodedata.category(c).startswith("C") for c in request):
            raise ValueError("每次只接收一條指令，且最多 500 字。")
        if request in ("說明", "help", "?"): return HELP
        if request == "協作範本": return CLOUD_EXAMPLE
        if request in ("待辦", "列出待辦", "查看待辦"): return self.list()
        if request in ("今天行程", "查看今天行程"): return self.list(self.clock().date())
        if request == "準備清單":
            return "目前優先處理的待辦（依日期排序）：\n" + self.list(limit=5)
        if m := re.fullmatch(r"請理解[：:\s]+(.+)", request):
            if not self.interpret:
                return "這個 PowerShell 尚未配置本機 Gemma；固定待辦指令仍可使用。"
            routed = self.interpret(m.group(1))
            if routed is None:
                return "模型沒有提出能安全驗證的待辦操作；未執行。"
            k, value = routed
            if k == "add":
                p = add_spec(value, self.clock().date())
                return self.propose("add", p, f"Gemma 建議新增「{p['title']}」｜{display_when(p['when'])}")
            if k == "list": return self.list()
            if k == "today": return self.list(self.clock().date())
            if k == "prepare": return "未完成優先項目：\n" + self.list(limit=5)
            return "這個需求超出本機待辦範圍；未執行。"
        if m := re.fullmatch(r"讀取行事曆[：:\s]+(.+)", request):
            from lib.agent_cor.calendar_ics import calendar_prep
            return calendar_prep(ROOT/"lib"/"agent_cor"/"_local_state"/"calendar_inbox", m.group(1), self.clock().date())
        if m := re.fullmatch(r"新增待辦[：:\s]+(.+)", request):
            p = add_spec(m.group(1), self.clock().date())
            return self.propose("add", p, f"新增「{p['title']}」｜{display_when(p['when'])}")
        if m := re.fullmatch(r"完成待辦\s+#?([1-9][0-9]{0,8})", request):
            task_id = int(m.group(1))
            task = self.cx.execute("SELECT * FROM tasks WHERE id=? AND done=0", (task_id,)).fetchone()
            if not task: return "找不到這個未完成待辦。"
            return self.propose("done", {"id":task_id}, f"完成 #{task_id}「{task['title']}」")
        if m := re.fullmatch(r"(確認|取消)\s+([0-9a-f]{8})", request):
            return self.decide(*m.groups())
        return "這項操作未授權或未支援，沒有執行。輸入「說明」查看可用指令。"

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(description="AI-module offline personal assistant")
    p.add_argument("--request")
    args = p.parse_args(argv)
    if args.request == "說明":
        print(HELP)
        return 0
    try:
        from lib.agent_cor.offline_intent import configured_runner
        desk = Desk(interpret=configured_runner(ROOT))
        try:
            if args.request is not None:
                print(desk.handle(args.request))
            else:
                print(HELP)
                while True:
                    try:
                        line = input("\n你 > ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if line in ("離開", "exit", "quit"): break
                    if line:
                        try:
                            print(desk.handle(line))
                        except ValueError as exc:
                            print(f"未執行：{exc}")
        finally:
            desk.close()
    except (ValueError, sqlite3.Error, OSError) as exc:
        print(f"助理未能完成：{exc}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
