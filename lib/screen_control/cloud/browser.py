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


def _devtools(path: str, method: str = "GET") -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request(f"http://127.0.0.1:9222/json/{path}", method=method), timeout=5).read()


def _page_for_open() -> "Page":
    try:
        return Page()
    except TimeoutError:  # 分頁被對話框卡住：開新分頁，再關掉卡住的那個
        stuck = json.loads(_devtools("list"))[0]["id"]
        _devtools("new?about:blank", "PUT")
        _devtools(f"close/{stuck}")
        time.sleep(0.5)
        return Page()


class Page:
    def __init__(self):
        import websocket
        targets = json.loads(_devtools("list"))
        pages = [t for t in targets if t["type"] == "page"]  # 最近使用的分頁排最前面
        if not pages:
            raise RuntimeError("瀏覽器沒有開著的分頁")
        self._ws = websocket.create_connection(pages[0]["webSocketDebuggerUrl"], timeout=10,
                                               suppress_origin=True, http_no_proxy=["127.0.0.1"])
        self._ids = itertools.count(1)
        self.dialogs: list[str] = []
        self.call("Page.enable", _timeout=5)

    def call(self, method: str, _timeout: float = 10, **params):
        number = next(self._ids)
        self._ws.send(json.dumps({"id": number, "method": method, "params": params}))
        deadline = time.monotonic() + _timeout
        self._ws.settimeout(_timeout)
        while time.monotonic() < deadline:
            try:
                message = json.loads(self._ws.recv())
            except Exception as exc:  # websocket-client 的逾時不是內建 TimeoutError
                raise TimeoutError(str(exc)) if "timed out" in str(exc).lower() else exc
            if message.get("method") == "Page.javascriptDialogOpening":
                # 對話框會卡住整個網頁。alert 只有確定可按；confirm／prompt 一律按取消，不替使用者答應任何事
                dialog = message["params"]
                self.dialogs.append(dialog["message"][:300])
                self._ws.send(json.dumps({"id": next(self._ids), "method": "Page.handleJavaScriptDialog",
                                          "params": {"accept": dialog["type"] in ("alert", "beforeunload")}}))
            if message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(message["error"].get("message", "瀏覽器錯誤"))
                return message["result"]
        raise TimeoutError

    def value(self, expression: str):
        return self.call("Runtime.evaluate", expression=expression, returnByValue=True)["result"].get("value")

    def open(self, url: str):
        try:
            result = self.call("Page.navigate", _timeout=LOAD_TIMEOUT, url=url)
        except TimeoutError:
            raise RuntimeError(f"{url} 超過 {LOAD_TIMEOUT:.0f} 秒還沒有回應，可以晚一點用 /cloud read 再看")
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
        return {**info, "text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT, "dialogs": self.dialogs}


def main(argv) -> int:
    try:
        page = _page_for_open() if argv[0] == "open" else Page()
        if argv[0] == "open":
            page.open(argv[1])
        result = {"ok": True, **page.read()}
    except Exception as exc:
        slow = isinstance(exc, TimeoutError)
        result = {"ok": False, "error": "網頁沒有回應，可能正開著對話框或還在載入。請用 /cloud shot 看畫面，再用 /cloud do 點擊對話框上的按鈕（按鈕是英文：OK／Cancel）" if slow else str(exc) or type(exc).__name__}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
