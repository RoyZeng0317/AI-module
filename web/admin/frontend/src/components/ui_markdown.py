"""極簡 Markdown → HTML。輸入一律先跳脫，規則見 web/SECURITY.md。"""
import re as _re


_ESCAPE_MAP = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}


def _escape(s: str) -> str:
    for ch, ent in _ESCAPE_MAP.items():
        s = s.replace(ch, ent)
    return s


def _trim_bare_url(url: str, before: str) -> str:
    """裸網址後面常緊接標點或包在引號、括號裡；回傳真正屬於網址的部分。"""
    for quote, closing in (("&quot;", "&quot;"), ("&#39;", "&#39;"), ("&lt;", "&gt;")):
        if before.endswith(quote):
            url = url.partition(closing)[0]
    # 維基百科常見 Foo_(bar)：右括號只有多出來的才不算網址。只數一次括號，超長內容也不會卡住。
    end, extra = len(url), url.count(")") - url.count("(")
    while end and (url[end - 1] in ".,:!?*" or (url[end - 1] == ")" and extra > 0)):
        extra -= url[end - 1] == ")"
        end -= 1
    return url[:end]


def _inline(line: str) -> str:
    # 一次辨識程式碼、Markdown 連結與裸網址，先換成佔位字元再套粗體／斜體，最後放回：
    # 產生的 HTML 屬性不會被 Markdown 改寫，**[連結](網址)** 這種外層格式也能正常顯示。
    def _format(text: str) -> str:
        text = _re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: f"<strong>{m[1] or m[2]}</strong>", text)
        return _re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", lambda m: f"<em>{m[1]}</em>", text)

    def _link(url: str, text: str) -> str:
        return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{text}</a>'

    h = _escape(_re.sub("[\ue000\ue001]", "", line))
    pieces = []

    def _hold(html: str) -> str:
        pieces.append(html)
        return f"\ue000{len(pieces) - 1}\ue001"

    def _replace(match: _re.Match[str]) -> str:
        code, label, bracketed, plain, bare = match.groups()
        if code is not None:
            return _hold(f'<code class="md-code-inline">{code}</code>')
        if bare:
            url = _trim_bare_url(bare, h[max(0, match.start() - 6):match.start()])
            return _hold(_link(url, url)) + bare[len(url):]
        # 還原 markdown_label() 的跳脫；轉成 HTML 數字實體，才不會又被當成粗體或斜體。
        label = _re.sub(r"\\([\\\[\]*_`])", lambda m: f"&#{ord(m[1])};", label)
        label = label.replace("&amp;lt;", "&lt;").replace("&amp;gt;", "&gt;")
        return _hold(_link(bracketed or plain, _format(label)))

    # tranning/url_display.py 的中文網址寫成 [標籤](<網址>)，標籤裡的 []*_` 前面有反斜線；
    # 這裡的 h 已經跳脫過，所以角括號長成 &lt; &gt;。標籤限制長度，一長串 [ 才不會拖慢畫面。
    pattern = (r"`([^`]+)`"
               r"|\[((?:\\.|[^\[\]\\\n]){1,500})\]\((?:&lt;(https?://\S+?)&gt;|(https?://(?:\([^\s<>()]*\)|[^\s<>()])+))\)"
               r"|(?<![\w:/])(https?://[^\s<>，。、；：！？（）「」『』【】《》]+)")
    text = _format(_re.sub(pattern, _replace, h))
    return _re.sub("\ue000(\\d+)\ue001", lambda m: pieces[int(m[1])], text)

_TABLE_ROW_RE = _re.compile(r"^\s*\|(.*)\|\s*$")
_TABLE_SEP_CELL_RE = _re.compile(r"^:?-+:?$")


def _split_table_row(line: str) -> list[str]:
    m = _TABLE_ROW_RE.match(line)
    if not m:
        return []
    inner = m.group(1)
    return [cell.strip() for cell in inner.split("|")]


def _is_table_separator(line: str) -> bool:
    if not _TABLE_ROW_RE.match(line):
        return False
    cells = _split_table_row(line)
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells)


def _render_table(header: list[str], rows: list[list[str]]) -> str:
    thead = "".join(f"<th>{_inline(c)}</th>" for c in header)
    body = []
    for row in rows:
        cells = "".join(f"<td>{_inline(row[i] if i < len(row) else '')}</td>" for i in range(len(header)))
        body.append(f"<tr>{cells}</tr>")
    return (
        '<div class="md-table-wrap"><table class="md-table"><thead><tr>' + thead
        + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def render_markdown(text: str) -> str:
    lines = text.split("\n")
    n_lines = len(lines)
    out = []
    in_code = False
    code_buf = []
    in_list = False

    i = 0
    while i < n_lines:
        line = lines[i]

        if line.strip().startswith("```"):
            if in_code:
                out.append(f'<pre class="md-code-block"><code>{_escape(chr(10).join(code_buf))}</code></pre>')
                code_buf = []
                in_code = False
            else:
                if in_list:
                    out.append("</ul>")
                    in_list = False
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if _TABLE_ROW_RE.match(line) and i + 1 < n_lines and _is_table_separator(lines[i + 1]):
            if in_list:
                out.append("</ul>")
                in_list = False
            header = _split_table_row(line)
            i += 2
            rows = []
            while i < n_lines and _TABLE_ROW_RE.match(lines[i]):
                rows.append(_split_table_row(lines[i]))
                i += 1
            out.append(_render_table(header, rows))
            continue

        # h1~h3 縮到 h3~h5、h4~h6 全部封頂在 h6（HTML 標題最深只到 h6）——
        # data/pairs.json 裡從 md-chat 匯入的真實回覆偶爾會有四級以上標題，
        # 沒有這行封頂，"####" 這種寫法會因為規則式只到 h3 而完全不吃、原封
        # 不動地當成一般段落文字露出來。
        m = _re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if in_list:
                out.append("</ul>")
                in_list = False
            lvl = min(len(m[1]) + 2, 6)
            out.append(f'<h{lvl} class="md-heading">{_inline(m[2])}</h{lvl}>')
            i += 1
            continue

        m = _re.match(r"^\s*[-*+]\s+(.*)", line)
        if m:
            if not in_list:
                out.append('<ul class="md-list">')
                in_list = True
            out.append(f"<li>{_inline(m[1])}</li>")
            i += 1
            continue

        if in_list:
            out.append("</ul>")
            in_list = False

        if line.strip() == "":
            out.append("<br>")
        else:
            out.append(f'<p class="md-p">{_inline(line)}</p>')
        i += 1

    if in_code and code_buf:
        out.append(f'<pre class="md-code-block"><code>{_escape(chr(10).join(code_buf))}</code></pre>')
    if in_list:
        out.append("</ul>")

    return "\n".join(out)
