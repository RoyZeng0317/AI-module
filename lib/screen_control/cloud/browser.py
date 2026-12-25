"""在容器裡跑：透過 Chromium 的除錯介面開網頁、讀文字、列分頁。輸出一行 JSON。

    python3 -m lib.screen_control.cloud.browser open https://example.com
    python3 -m lib.screen_control.cloud.browser read
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import urllib.request

MAX_TEXT = 20000
LOAD_TIMEOUT = 25.0
_ERROR_PAGE = "chrome-error://"


class Page:
    def __init__(self):
        import websocket
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        targets = json.load(opener.open("http://127.0.0.1:9222/json/list", timeout=5))
        pages = [t for t in targets if t["type"] == "page"]  # 最近使用的分頁排最前面
        if not pages:
            raise RuntimeError("瀏覽器沒有開著的分頁")
        self._ws = websocket.create_connection(pages[0]["webSocketDebuggerUrl"], timeout=10,
                                               suppress_origin=True, http_no_proxy=["127.0.0.1"])
        self._ids = itertools.count(1)

    def call(self, method: str, **params):
        number = next(self._ids)
        self._ws.send(json.dumps({"id": number, "method": method, "params": params}))
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            message = json.loads(self._ws.recv())
            if message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(message["error"].get("message", "瀏覽器錯誤"))
                return message["result"]
        raise RuntimeError("瀏覽器沒有回應")

    def value(self, expression: str):
        return self.call("Runtime.evaluate", expression=expression, returnByValue=True)["result"].get("value")

    def open(self, url: str):
        result = self.call("Page.navigate", url=url)
        if result.get("errorText"):
            raise RuntimeError(f"打不開 {url}：{result['errorText']}")
        self.call("Page.bringToFront")
        # 等載入完、而且文字量不再增加（很多網頁載完才用程式補內容）
        deadline, last, same = time.monotonic() + LOAD_TIMEOUT, -1, 0
        while time.monotonic() < deadline and same < 3:
            time.sleep(0.4)
            size = self.value("document.readyState === 'loading' ? -1 : (document.body?.innerText.length ?? 0)")
            same = same + 1 if size == last and size is not None and size >= 0 else 0
            last = size

    def read(self) -> dict:
        info = self.value("({url: location.href, title: document.title, text: document.body?.innerText ?? ''})")
        if not info or info["url"].startswith(_ERROR_PAGE):
            raise RuntimeError("這一頁沒有載入成功")
        text = info["text"].strip()
        return {**info, "text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


def main(argv) -> int:
    try:
        page = Page()
        if argv[0] == "open":
            page.open(argv[1])
        result = {"ok": True, **page.read()}
    except Exception as exc:
        result = {"ok": False, "error": str(exc) or type(exc).__name__}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
