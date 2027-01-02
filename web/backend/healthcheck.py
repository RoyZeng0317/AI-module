"""容器的健康檢查：後端能正常服務時結束碼是 0。

    python web/backend/healthcheck.py
"""

import os
import sys
import urllib.error
import urllib.request


def main() -> int:
    url = (f"http://127.0.0.1:{os.environ.get('PORT') or 8080}"
           f"{os.environ.get('MOUNT_PREFIX', '').rstrip('/')}/api/health/ready")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))    # 連自己，不經過代理伺服器
    try:
        with opener.open(url, timeout=8) as response:
            print(response.read().decode())
            return 0
    except urllib.error.HTTPError as exc:
        print(exc.read().decode(errors="replace"), file=sys.stderr)
    except OSError as exc:
        print(f"連不到後端：{exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
