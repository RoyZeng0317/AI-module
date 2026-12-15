"""Read a user-selected, local ICS export without following links/attachments."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
import re

TZ=timezone(timedelta(hours=8),"Taipei")
MAX_BYTES=2*1024*1024

def unfold(text):
    lines=[]
    for l in text.splitlines():
        if l.startswith((" ","\t")) and lines: lines[-1]+=l[1:]
        else: lines.append(l)
    return lines

def event_time(raw,tzid):
    if re.fullmatch(r"\d{8}",raw):
        return datetime.strptime(raw,"%Y%m%d").date(), None
    if raw.endswith("Z"):
        native=datetime.strptime(raw,"%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    else:
        if tzid not in ("","Asia/Taipei","UTC","Etc/UTC"):
            raise ValueError("unsupported timezone")
        native=datetime.strptime(raw,"%Y%m%dT%H%M%S").replace(
            tzinfo=timezone.utc if tzid in ("UTC","Etc/UTC") else TZ)
    local=native.astimezone(TZ)
    return local.date(),local.strftime("%H:%M")

def keep_text(raw):
    chars={"n":" ","N":" ",",":",",";":";","\\":"\\"}
    raw=re.sub(r"\\([nN,;\\])",lambda m:chars[m.group(1)],raw)
    return " ".join("".join(c if c.isprintable() else " " for c in raw).split())[:120]

def parse(text,today):
    results=[]; skipped=0; event=None; depth=0
    lines=unfold(text)
    if not lines or lines[0].strip().upper()!="BEGIN:VCALENDAR":
        raise ValueError("不是有效的 .ics 行事曆匯出檔。")
    for l in lines[1:]:
        u=l.upper().strip()
        if u=="BEGIN:VEVENT":
            event={};depth=0
        elif u=="END:VEVENT" and event is not None:
            if "RRULE" in event or "RDATE" in event or "RECURRENCE-ID" in event:
                skipped+=1
            elif event.get("STATUS",("",""))[0]!="CANCELLED":
                try:
                    raw,tz=event["DTSTART"]
                    d,t=event_time(raw,tz)
                    if today <= d <= today+timedelta(days=13):
                        results.append((d,t or "",keep_text(event.get("SUMMARY",("未命名行程",""))[0])))
                except (KeyError, ValueError):
                    skipped+=1
            event=None
        elif event is not None:
            if u.startswith("BEGIN:"):
                depth+=1;continue
            if u.startswith("END:"):
                depth=max(0,depth-1);continue
            if depth or ":" not in l: continue
            key,_,value=l.partition(":")
            name,_,p=key.partition(";")
            if name.upper() not in {"SUMMARY","DTSTART","STATUS","RRULE","RDATE","RECURRENCE-ID"}:
                continue
            tz=re.search(r'(?:^|;)TZID="?([^";]+)',p,re.I)
            event[name.upper()]=(value,tz.group(1) if tz else "")
    return sorted(results),skipped

def hint(label):
    t=label.lower()
    if any(k in t for k in ("考試","測驗","期末","exam","test")):
        return "先核對考試範圍和地點，再排限時練習。"
    if any(k in t for k in ("還書","return the book","library")):
        return "確認書放進包裡，出門前核對圖書館開放時間。"
    if any(k in t for k in ("蝕刻","pcb","電路板")):
        return "核對板圖方向、1:1 列印與所需物料。"
    if any(k in t for k in ("申請","減免","補助","截止","deadline")):
        return "對照官方截止時間與應備文件；送件後確認狀態。"
    return "確認要帶的資料、地點與交通時間。"

def calendar_prep(folder, filename, today):
    if not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,100}\.ics',filename,re.I) or PureWindowsPath(filename).name!=filename:
        raise ValueError("只接受待匯入資料夾內的 .ics 檔名，不接受路徑。")
    real=folder.resolve()
    p=folder/filename
    if p.is_symlink() or p.resolve().parent != real:
        raise ValueError("不讀取連到資料夾以外的檔案。")
    if not p.is_file():
        raise ValueError("檔案不存在；請先把你的 .ics 放進 calendar_inbox。")
    with p.open("rb") as f:
        data=f.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES:
        raise ValueError("此版讀取上限 2 MiB；請匯出較小日期區間的檔案。")
    try:
        items,n=parse(data.decode("utf-8-sig"),today)
    except UnicodeError as exc:
        raise ValueError("只接受 UTF-8 的 .ics。") from exc
    rows=[f"{d.isoformat()} {time or '全天'}｜{label}\n  準備：{hint(label)}" for d,time,label in items[:25]]
    if not rows: rows=["這份匯出檔中沒有可判讀的未來 14 天行程。"]
    if len(items)>25: rows.append(f"另有 {len(items)-25} 項，未在此清單展開。")
    if n: rows.append(f"略過 {n} 個週期、特殊時區或格式不支援的行程；請回原日曆確認。")
    return "\n".join(rows)
