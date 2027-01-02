"""「現在幾點、今天幾號」要用使用者的時間，不是伺服器的時間。

在自己的電腦上就是這台電腦的時區。雲端主機通常設成 UTC，台灣早上 8 點以前它還是「昨天」，
所以時區是 UTC 時改用台灣時間（沒有夏令時間，固定 +8，不需要另外安裝時區資料）。
"""
from datetime import datetime, timedelta, timezone

TAIWAN = timezone(timedelta(hours=8), "Asia/Taipei")


def local_now(now: datetime | None = None) -> datetime:
    """now 只給測試用；回傳一定帶時區。"""
    now = (now or datetime.now(timezone.utc)).astimezone()
    return now.astimezone(TAIWAN) if not now.utcoffset() else now


def today():
    """不帶時區的今天零點，和每日股價表的日期比較用。"""
    return local_now().replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
