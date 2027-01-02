"""Browser-independent regression checks for PyScript chat state handling."""
from __future__ import annotations  # 只取出部分函式執行，型別註記不需要載入
import ast, asyncio
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "admin/frontend/src/components/action.py"


class Node:
    def __init__(self):
        self.disabled = False
        self.textContent = ""
        self.value = ""
        self.attrs = {}

    def setAttribute(self, key, value):
        self.attrs[key] = value

    def focus(self):
        pass


def load_functions(*names):
    tree = ast.parse(_renderers().read_source(SOURCE))
    selected = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names], type_ignores=[])
    namespace = {}
    exec(compile(selected, str(SOURCE), "exec", annotations.compiler_flag), namespace)
    return namespace


def test_send_prevents_duplicate_requests_and_resets_after_initialization_failure():
    async def scenario():
        ns = load_functions("send_chat")
        ns["_why"] = str
        started, release = asyncio.Event(), asyncio.Event()
        calls, errors = [], []

        async def fail(text):
            calls.append(text)
            started.set()
            await release.wait()
            raise RuntimeError("offline")

        dom = {key: Node() for key in ("chat_send", "input_status", "chat_log", "chat_input")}
        ns.update(_state={}, _dom=dom, stop_speaking=lambda: None, _send_chat_once=fail, _append_chat=lambda *args: errors.append(args))
        task = asyncio.create_task(ns["send_chat"]("hello"))
        await started.wait()
        await ns["send_chat"]("duplicate")
        assert calls == ["hello"] and dom["chat_send"].disabled
        release.set()
        await task
        assert not ns["_state"]["chat_busy"] and not dom["chat_send"].disabled
        assert dom["chat_input"].value == "hello"
        assert dom["chat_log"].attrs["aria-busy"] == "false"
        assert "offline" in errors[0][1]

    asyncio.run(scenario())


def test_markdown_links_escape_html_and_exclude_script_urls():
    import re
    ns = load_functions("_escape", "_trim_bare_url", "_inline")
    ns.update(_re=re, _ESCAPE_MAP={"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})
    assert 'rel="noopener noreferrer"' in ns["_inline"]("[來源](https://example.com)")
    assert "<a " not in ns["_inline"]("[來源](javascript:alert(1))")
    assert "<script>" not in ns["_inline"]("<script>alert(1)</script>")


def _source_link():
    """真正的 url_display.source_link()（只用標準庫），不另外寫假的。"""
    import importlib.util
    path = SOURCE.parents[5] / "tranning/url_display.py"
    spec = importlib.util.spec_from_file_location("url_display_for_web_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.source_link


def _renderers():
    import importlib.util
    spec = importlib.util.spec_from_file_location("xss_fixtures_for_test", SOURCE.with_name("xss_fixtures.py"))
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    return fixtures


def test_chinese_source_links_are_clickable():
    source_link = _source_link()
    url = "https://zh.wikipedia.org/wiki/%E7%8E%89%E5%B1%B1_(%E5%8F%B0%E7%81%A3)?a=1&b=2"
    fixtures = _renderers()
    for path in fixtures.SOURCES[:2]:  # 管理端與使用者端
        inline = fixtures.load_renderer(path)["_inline"]
        html = inline("來源：" + source_link(url))
        assert html == ('來源：<a href="https://zh.wikipedia.org/wiki/%E7%8E%89%E5%B1%B1_(%E5%8F%B0%E7%81%A3)?a=1&amp;b=2"'
                        ' target="_blank" rel="noopener noreferrer">'
                        'https://zh.wikipedia.org/wiki/玉山&#95;(台灣)?a=1&amp;b=2</a>')
        assert ">&#91;快訊&#93; &#42;A&#42; &lt;b&gt;</a>" in inline(source_link(url, "[快訊] *A* <b>"))
        for hostile in ("[x](<javascript:alert(1)>)", "[x](<data:text/html,1>)"):
            assert "<a " not in inline(hostile)
        assert 'onmouseover="' not in inline('[x](<https://e.com/"onmouseover="alert(1)>)')


def test_every_wikipedia_source_is_one_link_to_the_exact_page():
    """Roy 回報的例子：整段要是一個連結，網址前後不能多出 ]( 或 >。"""
    name = "%E7%A5%9E%E7%B6%93%E8%AA%9E%E8%A8%80%E8%A6%8F%E5%8A%83"
    fixtures = _renderers()
    for path in fixtures.SOURCES[:2]:
        render = fixtures.load_renderer(path)["render_markdown"]
        for variant in ("zh-tw", "wiki"):
            url = f"https://zh.wikipedia.org/{variant}/{name}"
            html = render("【神經語言規劃】\n內文。\n" + _source_link()(url))
            assert html.count("<a ") == 1 and f'<a href="{url}"' in html
            assert f">https://zh.wikipedia.org/{variant}/神經語言規劃</a>" in html
            assert "](" not in html and "&gt;" not in html


def test_links_next_to_punctuation_and_formatting():
    link = '<a href="{0}" target="_blank" rel="noopener noreferrer">{1}</a>'.format
    e = "https://e.com"
    cases = {
        f"**重點 {e}**": f"<strong>重點 {link(e, e)}</strong>",
        f"**[a]({e})**": f"<strong>{link(e, 'a')}</strong>",
        f'"{e}/a"': f"&quot;{link(e + '/a', e + '/a')}&quot;",
        f"<{e}>": f"&lt;{link(e, e)}&gt;",
        f"{e}/Foo_(bar)": link(e + "/Foo_(bar)", e + "/Foo_(bar)"),
        f"({e}/a)": f"({link(e + '/a', e + '/a')})",
        f"[w]({e}/a_(b))": link(e + "/a_(b)", "w"),
        f"看 {e}/a。然後繼續": f"看 {link(e + '/a', e + '/a')}。然後繼續",
        f"`{e}` *斜*": f'<code class="md-code-inline">{e}</code> <em>斜</em>',
        "\ue0000\ue001 x": "0 x",  # 使用者輸入的佔位字元不會被當成自己的
    }
    fixtures = _renderers()
    for path in fixtures.SOURCES[:2]:
        inline = fixtures.load_renderer(path)["_inline"]
        assert {text: inline(text) for text in cases} == cases


def test_long_bracket_runs_do_not_freeze_the_page():
    import time
    fixtures = _renderers()
    for path in fixtures.SOURCES[:2]:
        inline = fixtures.load_renderer(path)["_inline"]
        start = time.perf_counter()
        for text in ("[" * 20000, "[a" * 10000, "[\\" * 10000, "[a](<https://x" * 2000,
                     "https://e.com/" + ")" * 160000):
            inline(text)
        assert time.perf_counter() - start < 5  # 修正前光是一長串 [ 就要 7 秒


def test_labels_cannot_inject_html_in_any_frontend(monkeypatch):
    monkeypatch.setattr("sys.argv", ["pytest"])  # fixtures() 會把第一個參數當成重播檔案
    cases = _renderers().fixtures()["cases"]
    assert len(cases) > 100
    bad = [case["name"] for case in cases
           if any(tag in case["html"].lower() for tag in ("<img", "<script", "<svg onload"))]
    assert bad == []


def test_search_source_bare_url_is_clickable_without_nested_anchors():
    import re
    ns = load_functions("_escape", "_trim_bare_url", "_inline")
    ns.update(_re=re, _ESCAPE_MAP={"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})
    tools_source = SOURCE.parents[5] / "tranning/tools.py"
    tree = ast.parse(tools_source.read_text(encoding="utf-8"))
    helper = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_with_source"], type_ignores=[])
    exec(compile(helper, str(tools_source), "exec", annotations.compiler_flag), ns)
    ns["source_link"] = _source_link()
    text = ns["_with_source"]("搜尋摘要", "https://example.com/search?q=RAG&lang=zh")
    rendered = "\n".join(ns["_inline"](line) for line in text.splitlines())
    assert 'href="https://example.com/search?q=RAG&amp;lang=zh"' in rendered
    assert rendered.count("<a ") == 1 and 'rel="noopener noreferrer"' in rendered
    assert ns["_inline"]("[來源](https://example.com)").count("<a ") == 1
    assert "<a " not in ns["_inline"]("javascript:https://example.com")
    hostile = ns["_inline"]('https://example.com/?q=" onclick="alert(1)')
    assert 'href="https://example.com/?q=&quot;"' in hostile
    assert ' onclick="' not in hostile


def test_hidden_command_menu_has_author_style_override():
    import re
    css = SOURCE.with_name("style.css").read_text(encoding="utf-8")
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important\s*;", css)


def test_every_page_module_is_loaded_and_served():
    """ui_*.py 漏列在 index.html 或後端白名單時，整個網頁會打不開。"""
    import json
    import re
    import app as backend
    page = SOURCE.with_name("index.html").read_text(encoding="utf-8")
    files = json.loads(re.search(r"config='(.*?)'", page).group(1))["files"]
    modules = {path.name for path in SOURCE.parent.glob("ui_*.py")}
    assert set(files) == modules and all(target == f"./{name}" for name, target in files.items())
    assert modules <= backend.PUBLIC_FILES


def test_every_icon_used_by_the_page_exists():
    """圖示名稱打錯時 icon_button() 只會默默不畫，畫面上才看得出來。"""
    import re
    source = _renderers().read_source(SOURCE)
    icons = _renderers().load_renderer(SOURCE)["ICONS"]
    used = set(re.findall(r'ICONS\["(\w+)"\]', source)) | set(re.findall(r'icon_button\(\s*"(\w+)"', source))
    assert len(used) > 15 and used <= set(icons)
    assert all(svg.startswith("<svg ") and 'd="M' in svg for svg in icons.values())
