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


def _new_tab() -> "Page":
    return Page(json.loads(_devtools("new?about:blank", "PUT")))


def _open(url: str) -> "Page":
    try:
        page = Page()
    except TimeoutError:  # 分頁被對話框卡住：改用新分頁，原本的留著，裡面可能有還沒存的內容
        page = _new_tab()
    try:
        page.open(url)
    except _Unsaved:
        dialogs = page.dialogs
        page = _new_tab()
        page.open(url)
        page.dialogs = [*dialogs, *page.dialogs]
    return page


class _Unsaved(Exception):
    """目前的網頁有還沒存的內容，不肯離開。"""


class Page:
    def __init__(self, target: dict | None = None):
        import websocket
        if target is None:
            pages = [t for t in json.loads(_devtools("list")) if t["type"] == "page"]  # 最近使用的分頁排最前面
            if not pages:
                raise RuntimeError("瀏覽器沒有開著的分頁")
            target = pages[0]
        self._ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=10,
                                               suppress_origin=True, http_no_proxy=["127.0.0.1"])
        self._ids = itertools.count(1)
        self.dialogs: list[str] = []
        self._unsaved = False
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
                # 對話框會卡住整個網頁。alert 只有確定可按；其他一律按取消，不替使用者答應任何事
                dialog = message["params"]
                if dialog["type"] == "beforeunload":
                    self._unsaved = True
                    self.dialogs.append("原本的網頁有還沒存的內容，已留在原分頁，改用新分頁開啟")
                else:
                    self.dialogs.append(dialog["message"][:300])
                self._ws.send(json.dumps({"id": next(self._ids), "method": "Page.handleJavaScriptDialog",
                                          "params": {"accept": dialog["type"] == "alert"}}))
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
        if self._unsaved:
            raise _Unsaved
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
        page = _open(argv[1]) if argv[0] == "open" else Page()
        result = {"ok": True, **page.read()}
    except Exception as exc:
        slow = isinstance(exc, TimeoutError)
        result = {"ok": False, "error": "網頁沒有回應，可能正開著對話框或還在載入。請用 /cloud shot 看畫面，再用 /cloud do 點擊對話框上的按鈕（按鈕是英文：OK／Cancel）" if slow else str(exc) or type(exc).__name__}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
