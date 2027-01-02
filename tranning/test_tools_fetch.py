"""外部資料來源的異常情況：還沒開盤、編碼沒寫在標頭、詞條名稱有符號、圖片過大。"""
import io

import pytest

import tools
import web_answer


class Reply:
    status_code = 200
    is_redirect = False
    url = "https://example.com/"

    def __init__(self, data=None, body=b"", headers=None):
        self.data, self.body, self.headers = data, body, headers or {"Content-Type": "text/html"}
        self.raw = self
        self._stream = io.BytesIO(body)

    def read1(self, size, decode_content=True):
        return self._stream.read(size)

    @property
    def content(self):
        return getattr(self, "_content", self.body)

    def raise_for_status(self):
        pass

    def json(self):
        return self.data

    def iter_content(self, size):
        while chunk := self._stream.read(size):
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def quote(**row):
    return Reply({"msgArray": [{"y": "40000.00", "d": "20270104", "n": "發行量加權股價指數", **row}]})


def test_taiex_before_first_trade_reports_previous_close(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: quote(z="-"))
    text = tools.get_taiex()
    assert "還沒有最新成交價" in text and "40000.00" in text and "%" not in text


@pytest.mark.parametrize("row", [{"z": "abc"}, {"z": None}, {}, {"z": "1", "y": "-"}])
def test_taiex_bad_fields_are_an_error(monkeypatch, row):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: quote(**row))
    with pytest.raises(ValueError):
        tools.get_taiex()


def test_chinese_page_without_charset_header_is_readable(monkeypatch):
    """requests 在標頭沒寫編碼時當成 ISO-8859-1，中文會變亂碼。"""
    words = "玉山是臺灣最高的山，海拔三千九百五十二公尺。" * 20
    for encoding in ("utf-8", "big5"):
        page = f'<html><head><meta charset="{encoding}"></head><body><p>{words}</p></body></html>'.encode(encoding)
        monkeypatch.setattr(web_answer, "_public_url", lambda url: True)
        monkeypatch.setattr(web_answer.requests, "get", lambda *a, **kw: Reply(body=page))
        assert tools.fetch_page_text("https://example.com/", max_chars=50) == words[:50]


def test_page_reader_refuses_local_network(monkeypatch):
    monkeypatch.setattr(web_answer.requests, "get", lambda *a, **kw: pytest.fail("不應該連線"))
    assert tools.fetch_page_text("http://127.0.0.1:8080/api/admin") is None
    assert tools.fetch_page_text("http://192.168.1.1/") is None


@pytest.mark.parametrize("name, path", [("AC/DC", "AC%2FDC"), ("C#", "C%23"), ("這是什麼?", "%E9%80%99%E6%98%AF%E4%BB%80%E9%BA%BC%3F")])
def test_wikipedia_title_is_escaped(monkeypatch, name, path):
    asked = []
    monkeypatch.setattr(tools.requests, "get", lambda url, **kw: asked.append(url) or Reply({"extract": "摘要"}))
    assert "摘要" in tools.wikipedia_search(name)
    assert asked[0].endswith(f"/summary/{path}")


def test_oversized_image_download_stops(monkeypatch):
    monkeypatch.setattr(tools, "MAX_IMAGE_BYTES", 100_000)
    reply = Reply(body=b"x" * 1_000_000)
    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: reply)
    image, error = tools._load_image_bgr("https://example.com/a.jpg")
    assert image is None and "太大" in error
    assert reply._stream.tell() < 300_000      # 有提早停，不是全部下載完才檢查
