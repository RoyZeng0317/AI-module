"""上線後的快速檢查：用一個臨時帳號把主要功能各用一次，最後刪除帳號。

    python web/backend/check_deploy.py http://localhost:8080
"""

import http.cookiejar
import json
import secrets
import sys
import time
import urllib.error
import urllib.request


def main(base: str) -> int:
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    failed = []

    def call(name, path, body=None, kind="application/json", expect=200, check=lambda reply: True):
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        request = urllib.request.Request(base + path, data, {"Content-Type": kind} if data else {})
        started = time.time()
        try:
            with opener.open(request, timeout=120) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        except OSError as exc:
            status, raw = 0, str(exc).encode()
        try:
            good = status == expect and check(raw)
        except (ValueError, KeyError, TypeError):
            good = False
        print(f"{'通過' if good else '失敗'}　{name}（{status}，{time.time() - started:.1f} 秒）")
        if not good:
            failed.append(name)
            print("　　" + raw[:300].decode(errors="replace"))
        return good

    user = {"username": f"test-{secrets.token_hex(6)}", "password": secrets.token_urlsafe(16)}
    call("可以正常服務", "/api/health/ready")
    call("首頁", "/", check=lambda raw: b"<html" in raw.lower())
    call("沒登入不能用", "/api/usage", expect=401)
    if call("註冊", "/api/account/register", user):
        call("聊天", "/api/chat", {"message": "你好"}, check=lambda raw: json.loads(raw)["reply"])
        call("情緒回應", "/api/chat", {"message": "我今天好累"}, check=lambda raw: json.loads(raw)["reply"])
        call("照片辨識", "/api/detect", *_photo(), check=lambda raw: "error" not in json.loads(raw))
        call("一般使用者不能用管理員功能", "/api/gpu_info", expect=403)
        call("刪除帳號", "/api/account/delete", {"password": user["password"]})
    print("全部通過" if not failed else f"{len(failed)} 項失敗：{'、'.join(failed)}")
    return 1 if failed else 0


def _photo() -> tuple[bytes, str]:
    """一張 64×64 的灰色 PNG；只確認模型載入得了、能算完。"""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress((b"\0" + b"\x80" * 64) * 64)) + chunk(b"IEND", b""))
    body = (b'--sinco\r\nContent-Disposition: form-data; name="frame"; filename="a.png"\r\n'
            b"Content-Type: image/png\r\n\r\n" + png + b"\r\n--sinco--\r\n")
    return body, "multipart/form-data; boundary=sinco"


if __name__ == "__main__":
    sys.exit(main((sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")))
