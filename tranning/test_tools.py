"""Tests for tools.route_reply()'s calculus routing (quiz / reveal-last /
free-form solve) and the implicit "do you know about X" web-lookup fallback.

Weather/existing-search routing isn't covered here (those need a real
network call, same reason chats.py/test_chats.py never exercises them
either) — the calculus tests are pure local computation
(calculus_generator.py / calculus_solver.py) and need no network. The new
knowledge-question fallback tests below DO need web_search() to return
something, so they monkeypatch tools.web_search() instead of hitting
DuckDuckGo for real — same reasoning as tools.py's own docstring: the
network call itself isn't sinco's logic, the routing decision is.

route_reply() caches the most recently posed quiz question in a module-level
global (tools._last_quiz_problem, shared by the calculus / math word
problem / logic reasoning quiz domains — see test_tools_math_logic.py for
the latter two) — see tools.py's comment on why a plain global is enough
for this single-user desktop app. Because it's module-level state shared
across tests, every test that depends on it starting empty resets it
explicitly first, rather than relying on test execution order.
"""

import json

import pytest

import tools
from tools import _calculus_topic_if_requested, _is_solve_last_request, route_reply


@pytest.fixture(autouse=True)
def no_extra_sources(monkeypatch):
    """補充相關網頁會連網；那一段由 test_web_answer.py 測。"""
    monkeypatch.setattr(tools.web_answer, "add_sources", lambda text, *a, **kw: text)


def _reset_last_problem():
    tools._last_quiz_problem = None


def test_generic_calculus_request_detected_as_random_topic():
    assert _calculus_topic_if_requested("出一題微積分") == "random"


def test_specific_subtopic_keywords_detected():
    assert _calculus_topic_if_requested("出一題微分") == "derivative"
    assert _calculus_topic_if_requested("出一題導數") == "derivative"
    assert _calculus_topic_if_requested("出一題積分") == "integral"
    assert _calculus_topic_if_requested("出一題極限") == "limit"
    assert _calculus_topic_if_requested("give me a problem on derivative") == "derivative"
    assert _calculus_topic_if_requested("quiz me on integral") == "integral"


def test_specific_subtopic_inside_generic_phrase_overrides_random():
    # "積分" is a literal substring of "微積分" — the specific mention should
    # still win over treating this as a generic "pick any topic" request.
    assert _calculus_topic_if_requested("出一題微積分裡的積分題") == "integral"


def test_no_request_hint_returns_none_even_with_topic_word():
    assert _calculus_topic_if_requested("我今天要交微積分作業") is None
    assert _calculus_topic_if_requested("微積分") is None


def test_no_topic_word_returns_none_even_with_request_hint():
    assert _calculus_topic_if_requested("考我英文單字") is None


def test_is_solve_last_request_exact_match_only():
    assert _is_solve_last_request("解題")
    assert _is_solve_last_request("解題！")
    assert _is_solve_last_request("Show Answer")
    assert not _is_solve_last_request("幫我解 3x^2 的微分")  # contains "解" but isn't a bare reveal request


def test_route_reply_quiz_request_returns_question_only_and_stores_state():
    _reset_last_problem()
    result = route_reply("出一題微分")
    assert result is not None
    reason, reply = result
    assert "出題請求" in reason
    assert "sinco 微積分出題" in reply
    assert "題目" in reply
    assert tools._last_quiz_problem is not None
    assert tools._last_quiz_problem["topic"] == "derivative"
    # two-step flow: the actual worked answer/steps are not revealed yet
    assert tools._last_quiz_problem["answer"] not in reply
    for step in tools._last_quiz_problem["steps"]:
        assert step not in reply


def test_route_reply_solve_last_reveals_stored_problem():
    _reset_last_problem()
    route_reply("出一題積分")  # pose a question, storing it
    reason, reply = route_reply("解題")
    assert "解題」請求" in reason
    assert "答案" in reply
    assert "詳解" in reply


def test_route_reply_solve_last_without_prior_quiz_returns_friendly_message():
    _reset_last_problem()
    reason, reply = route_reply("解題")
    assert "沒有已出的題目" in reason
    assert "出一題微積分" in reply


def test_route_reply_calculus_quiz_does_not_fall_through_to_search():
    _reset_last_problem()
    reason, _reply = route_reply("出一題微積分")
    assert "搜尋" not in reason


def test_route_reply_plain_calculus_mention_falls_back_to_none():
    _reset_last_problem()
    assert route_reply("我今天要交微積分作業") is None


def test_route_reply_freeform_solve_derivative():
    _reset_last_problem()
    reason, reply = route_reply("3x^2+5x 的微分")
    assert "自由輸入" in reason
    assert "sinco 解題" in reply
    assert "答案" in reply
    assert tools._last_quiz_problem["topic"] == "derivative"


def test_route_reply_freeform_solve_integral():
    _reset_last_problem()
    reason, reply = route_reply("∫ x^2 dx")
    assert "自由輸入" in reason
    assert "積分" in reply


def test_route_reply_freeform_solve_limit():
    _reset_last_problem()
    reason, reply = route_reply("lim(x->0) sin(x)/x")
    assert "自由輸入" in reason
    assert "= 1" in reply


# ---------------------------------------------------------------------------
# 隱含知識詢問句型的網路查詢備援（"你會微積分嗎" 這類，CLAUDE.md to-do）
# ---------------------------------------------------------------------------

def _write_pairs(tmp_path, prompts: list[str]):
    path = tmp_path / "pairs.json"
    path.write_text(
        json.dumps([{"prompt": p, "reply": "已訓練過的固定回覆"} for p in prompts], ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_knowledge_question_fallback_fires_for_you_know_x_pattern(tmp_path, monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, ["hi"]))
    saved = {}
    monkeypatch.setattr(tools.auto_learn, "save_candidate", lambda **kw: saved.update(kw))
    monkeypatch.setattr(tools, "web_search", lambda subject: f"{subject} 是數學的一個分支。")

    reason, reply = route_reply("什麼是微積分")

    assert "微積分" in reason
    assert "微積分 是數學的一個分支。" == reply
    assert saved == {"prompt": "什麼是微積分", "reply": reply, "topic": "微積分", "source": "duckduckgo"}


def test_knowledge_question_fallback_fires_for_what_is_x_pattern(tmp_path, monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, ["hi"]))
    monkeypatch.setattr(tools.auto_learn, "save_candidate", lambda **kw: None)
    monkeypatch.setattr(tools, "web_search", lambda subject: f"{subject} 的說明")

    reason, reply = route_reply("什麼是牛頓第二運動定律")

    assert "牛頓第二運動定律" in reason
    assert reply == "牛頓第二運動定律 的說明"


def test_knowledge_question_fallback_skips_messages_matching_trained_prompt(tmp_path, monkeypatch):
    # "你會說英文嗎" 已經是 data/pairs.json 裡固定訓練過的一筆（回覆
    # "Sure, no problem!"），句型跟 "你會 X 嗎" 一模一樣，不該被這裡的規則
    # 搶走去查「說英文」——這是新規則跟既有訓練資料最容易撞在一起的案例。
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, ["你會說英文嗎"]))
    called = []
    monkeypatch.setattr(tools, "web_search", lambda subject: called.append(subject) or "不該被呼叫")

    assert route_reply("你會說英文嗎") is None
    assert called == []


def test_knowledge_question_fallback_returns_none_without_apology_when_nothing_found(tmp_path, monkeypatch):
    # 跟明講要搜尋的 _SEARCH_PATTERNS 不同：這裡是猜測性的，找不到就安靜地
    # 退回一般聊天模型，不回一句「抱歉沒找到」。DuckDuckGo、中文維基百科、
    # Google（general_web_search，見 tools.py 的 SERPER_API_KEY 說明）三層
    # 都要模擬成查無結果，不然 _lookup() 真的會打去對應的網路端點——尤其是
    # general_web_search()：一旦 lib/.env 真的設定了 SERPER_API_KEY（跟這支
    # 測試無關的環境狀態），不模擬它就會變成打真實 Google 搜尋，讓這個「三層
    # 都查無結果」的測試變得不確定（結果依賴當下網路查得到查不到）。
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, []))
    monkeypatch.setattr(tools, "web_search", lambda subject: None)
    monkeypatch.setattr(tools, "wikipedia_search", lambda subject, **kw: None)
    monkeypatch.setattr(tools, "general_web_search", lambda subject, **kw: None)

    assert route_reply("你懂量子力學嗎") is None


def test_lookup_falls_back_to_wikipedia_when_duckduckgo_has_nothing(monkeypatch):
    # 這是修「你會微積分嗎」實際查不到資料那個案例的核心：DuckDuckGo 對中文
    # 詞條常常查無結果（實測「微積分」「台北101」都是），中文維基百科查得到。
    monkeypatch.setattr(tools, "web_search", lambda subject: None)
    monkeypatch.setattr(tools, "wikipedia_search", lambda subject, **kw: f"{subject} 是數學的一個分支。")

    result, source = tools._lookup("微積分")

    assert source == "wikipedia"
    assert result == "微積分 是數學的一個分支。"


def test_knowledge_question_fallback_uses_wikipedia_and_records_its_source(tmp_path, monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, ["hi"]))
    monkeypatch.setattr(tools, "web_search", lambda subject: None)
    monkeypatch.setattr(tools, "wikipedia_search", lambda subject, **kw: f"{subject} 是數學的一個分支。")
    saved = {}
    monkeypatch.setattr(tools.auto_learn, "save_candidate", lambda **kw: saved.update(kw))

    reason, reply = route_reply("什麼是微積分")

    assert "中文維基百科" in reason
    assert reply == "微積分 是數學的一個分支。"
    assert saved["source"] == "wikipedia"


def test_knowledge_question_fallback_excludes_self_reference_subject(tmp_path, monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, []))
    called = []
    monkeypatch.setattr(tools, "web_search", lambda subject: called.append(subject) or "不該被呼叫")

    assert route_reply("你懂你嗎") is None
    assert called == []


# ---------------------------------------------------------------------------
# 圖片辨識路由（"辨識圖片 <路徑或網址>"，延伸現有 YOLO 偵測器到任意圖片）
# ---------------------------------------------------------------------------

def test_image_source_detected_for_each_prefix():
    from tools import _image_source_if_requested
    assert _image_source_if_requested("辨識圖片 C:/photos/cat.jpg") == "C:/photos/cat.jpg"
    assert _image_source_if_requested("辨識圖像：https://example.com/a.png") == "https://example.com/a.png"
    assert _image_source_if_requested("識別圖片 a.jpg") == "a.jpg"
    assert _image_source_if_requested("看看這張圖片 a.jpg") == "a.jpg"
    assert _image_source_if_requested("recognize image https://example.com/x.jpg") == \
        "https://example.com/x.jpg"


def test_image_source_returns_none_without_prefix():
    from tools import _image_source_if_requested
    assert _image_source_if_requested("這是一張圖片") is None
    assert _image_source_if_requested("我喜歡圖片") is None


# ---------------------------------------------------------------------------
# 終端機指令白名單執行（terminal_exec.py，route_reply() 新分支）
# ---------------------------------------------------------------------------

def test_detect_command_matches_literal_and_alias():
    assert tools.terminal_exec.detect_command("git status") == "git status"
    assert tools.terminal_exec.detect_command("執行 git 狀態") == "git status"
    assert tools.terminal_exec.detect_command("跑一下 dir") == "dir"


def test_detect_command_requires_exec_hint_for_non_exact_mentions():
    # 有別名字（"git 狀態"）出現，但沒有執行意圖詞、也不是完全等於別名本身
    # -> 不該當成指令執行請求
    assert tools.terminal_exec.detect_command("我朋友在講 git 狀態的事情") is None


def test_looks_like_execution_request_true_without_whitelist_match():
    assert tools.terminal_exec.looks_like_execution_request("執行 rm -rf /")
    assert tools.terminal_exec.detect_command("執行 rm -rf /") is None


def test_run_command_success_with_safe_whitelist_entry():
    returncode, stdout, stderr = tools.terminal_exec.run_command("python --version")
    assert returncode == 0
    assert "python" in stdout.lower()


def test_run_command_handles_timeout(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise tools.terminal_exec.subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(tools.terminal_exec.subprocess, "run", raise_timeout)
    returncode, _stdout, stderr = tools.terminal_exec.run_command("whoami")
    assert returncode is None
    assert "逾時" in stderr


def test_run_command_handles_oserror(monkeypatch):
    def raise_oserror(*args, **kwargs):
        raise OSError("boom")

    monkeypatch.setattr(tools.terminal_exec.subprocess, "run", raise_oserror)
    returncode, _stdout, stderr = tools.terminal_exec.run_command("whoami")
    assert returncode is None
    assert "boom" in stderr


def test_route_reply_fires_whitelisted_command(monkeypatch):
    monkeypatch.setattr(tools.terminal_exec, "run_command", lambda key: (0, "clean\n", ""))
    reason, reply = route_reply("執行 git status")
    assert "git status" in reason
    assert "clean" in reply


def test_route_reply_refuses_non_whitelisted_command(monkeypatch):
    called = []

    def must_not_run(*args, **kwargs):
        called.append(args)
        raise AssertionError("不該真的執行未列入白名單的指令")

    monkeypatch.setattr(tools.terminal_exec.subprocess, "run", must_not_run)
    reason, reply = route_reply("執行 rm -rf /")
    assert "白名單" in reply
    assert called == []


def test_image_source_returns_none_without_path_after_prefix():
    from tools import _image_source_if_requested
    assert _image_source_if_requested("辨識圖片") is None
    assert _image_source_if_requested("辨識圖片   ") is None


def test_route_reply_fires_image_recognition(monkeypatch):
    _reset_last_problem()
    called = []
    monkeypatch.setattr(tools, "recognize_image", lambda source, **kw: called.append(source) or "偵測到 1 個物件：貓（信心度 90%）")

    reason, reply = route_reply("辨識圖片 C:/photos/cat.jpg")

    assert "圖片辨識" in reason
    assert reply == "偵測到 1 個物件：貓（信心度 90%）"
    assert called == ["C:/photos/cat.jpg"]


# ---------------------------------------------------------------------------
# 口語連接詞前綴（"那你知道 X 嗎"）不該讓 _SEARCH_PATTERNS/_KNOWLEDGE_QUESTION_
# PATTERNS 的 ^ 錨定失效——實測回報："你知道token嗎" 能正確觸發搜尋，但多了
# 開頭一個「那」字的「那你知道張凌赫嗎」卻比對不到、掉回死記聊天模型亂答。
# ---------------------------------------------------------------------------

def test_strip_leading_filler_removes_common_conversational_prefixes():
    assert tools._strip_leading_filler("那你知道張凌赫嗎") == "你知道張凌赫嗎"
    assert tools._strip_leading_filler("欸那你認識他嗎") == "你認識他嗎"
    assert tools._strip_leading_filler("請問你知道台北101嗎") == "你知道台北101嗎"
    assert tools._strip_leading_filler("你知道token嗎") == "你知道token嗎"


def test_route_reply_search_pattern_fires_with_leading_filler_prefix(monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_lookup", lambda subject, **kw: (f"{subject} 是一位演員。", "duckduckgo"))

    reason, reply = route_reply("那你知道張凌赫嗎?")

    assert "張凌赫" in reason
    assert reply == "張凌赫 是一位演員。"


def test_route_reply_knowledge_fallback_fires_with_leading_filler_prefix(tmp_path, monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_PAIRS_PATH", _write_pairs(tmp_path, ["hi"]))
    monkeypatch.setattr(tools, "web_search", lambda subject: f"{subject} 是數學的一個分支。")

    reason, reply = route_reply("那什麼是微積分")

    assert "微積分" in reason


# ---------------------------------------------------------------------------
# "你知道 X 嗎" 的 "嗎" 是必填字——實測回報："你知道三星最新款的手機與手錶?"
# 這種用西式問號結尾、沒有「嗎」的問法完全比對不到 _SEARCH_PATTERNS，整句掉
# 回死記式聊天模型硬答一句亂碼（"我是 AI, PI的 P P P AI P AI"）。
# ---------------------------------------------------------------------------

def test_route_reply_search_pattern_fires_without_trailing_ma(monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "_lookup", lambda subject, **kw: (f"{subject} 相關資料。", "duckduckgo"))

    reason, reply = route_reply("你知道三星最新款的手機與手錶?")

    assert "三星最新款的手機與手錶" in reason
    assert reply == "三星最新款的手機與手錶 相關資料。"


def test_recognize_image_reports_missing_local_file():
    assert "找不到圖片檔案" in tools.recognize_image("C:/definitely/not/a/real/path/nope.jpg")


def test_recognize_image_reports_download_failure(monkeypatch):
    class _FakeSession:
        def get(self, *a, **kw):
            raise tools.requests.RequestException("boom")

    monkeypatch.setattr(tools.requests, "get", _FakeSession().get)
    assert "下載失敗" in tools.recognize_image("https://example.com/nope.jpg")


# ---------------------------------------------------------------------------
# web_search() 的歧義詞展開（DuckDuckGo 對有歧義的詞回傳空 AbstractText +
# 自己就先截斷成 "..." 的 RelatedTopics 預覽，見 CLAUDE.md — "Tokenization"
# 這個真實案例：AbstractText 是空字串，RelatedTopics 給的是「referred to...」
# 這種斷尾預覽，FirstURL 帶著消歧義後的完整詞條名）
# ---------------------------------------------------------------------------

def test_web_search_returns_abstract_text_directly_when_present(monkeypatch):
    calls = []

    def fake_fetch(query):
        calls.append(query)
        return {"AbstractText": "完整說明。", "RelatedTopics": []}

    monkeypatch.setattr(tools, "_fetch_abstract", fake_fetch)
    assert tools.web_search("已知詞") == "完整說明。"
    assert calls == ["已知詞"]


def test_web_search_expands_truncated_related_topic_via_first_url(monkeypatch):
    calls = []

    def fake_fetch(query):
        calls.append(query)
        if query == "Tokenization":
            return {
                "AbstractText": "",
                "RelatedTopics": [
                    {
                        "FirstURL": "https://duckduckgo.com/Tokenization_(data_security)",
                        "Text": "Tokenization (data security) The process of substituting...",
                    }
                ],
            }
        assert query == "Tokenization (data security)"
        return {"AbstractText": "完整的 Tokenization 說明，沒有被截斷。"}

    monkeypatch.setattr(tools, "_fetch_abstract", fake_fetch)
    result = tools.web_search("Tokenization")
    assert result.splitlines()[0] == "完整的 Tokenization 說明，沒有被截斷。"
    assert calls == ["Tokenization", "Tokenization (data security)"]


def test_web_search_falls_back_to_truncated_text_when_expansion_fails(monkeypatch):
    def fake_fetch(query):
        if query == "Tokenization":
            return {
                "AbstractText": "",
                "RelatedTopics": [
                    {
                        "FirstURL": "https://duckduckgo.com/Tokenization_(data_security)",
                        "Text": "Tokenization (data security) The process of substituting...",
                    }
                ],
            }
        return {"AbstractText": ""}  # 消歧義後重查依然沒有結果

    monkeypatch.setattr(tools, "_fetch_abstract", fake_fetch)
    result = tools.web_search("Tokenization")
    assert result.splitlines()[0] == "Tokenization (data security) The process of substituting..."


def test_web_search_returns_related_topic_text_unchanged_when_not_truncated(monkeypatch):
    def fake_fetch(query):
        return {
            "AbstractText": "",
            "RelatedTopics": [{"FirstURL": "https://duckduckgo.com/Foo", "Text": "完整的一句話，沒有省略號"}],
        }

    monkeypatch.setattr(tools, "_fetch_abstract", fake_fetch)
    assert tools.web_search("foo").splitlines()[0] == "完整的一句話，沒有省略號"


# ---------------------------------------------------------------------------
# 影片搜尋（"找...的影片"/"搜尋影片 X"/"search video X"）——實測 YouTube 搜尋
# 結果頁沒有像百度百科那樣被反爬蟲擋下來，直接解析內嵌的 ytInitialData JSON。
# 這裡的測試不打真實網路（同 web_search 的測試慣例），用假的 HTML/JSON 驗證
# 解析邏輯本身。
# ---------------------------------------------------------------------------

def test_video_query_detected_with_prefix_and_suffix_phrasing():
    assert tools._video_query_if_requested("找台灣夜市的影片") == "台灣夜市"
    assert tools._video_query_if_requested("搜尋影片 貓咪") == "貓咪"
    assert tools._video_query_if_requested("search video python tutorial") == "python tutorial"


def test_video_query_returns_none_without_both_hint_and_keyword():
    # 只有「影片/video」關鍵字，沒有找/搜尋類請求動詞 -> 不該誤觸發
    assert tools._video_query_if_requested("這部影片很好看") is None
    # 只有請求動詞，沒有影片/視頻/video/youtube 關鍵字 -> 不該誤觸發
    assert tools._video_query_if_requested("幫我找一下資料") is None
    # "電影" 不包含 "影片" 這個完整關鍵字，不該誤觸發
    assert tools._video_query_if_requested("我剛看了一部很好看的電影") is None


def _fake_youtube_html(videos: list[dict]) -> str:
    data = {"contents": {"videoRenderers": [{"videoRenderer": v} for v in videos]}}
    return f"<html><script>var ytInitialData = {json.dumps(data)};</script></html>"


def test_youtube_search_formats_title_channel_duration_views_and_link(monkeypatch):
    video = {
        "videoId": "abc123",
        "title": {"runs": [{"text": "測試影片標題"}]},
        "ownerText": {"runs": [{"text": "測試頻道"}]},
        "lengthText": {"simpleText": "10:30"},
        "viewCountText": {"simpleText": "觀看次數：1,000次"},
        "detailedMetadataSnippets": [{"snippetText": {"runs": [{"text": "這是"}, {"text": "重點摘要"}]}}],
    }

    class _FakeResp:
        status_code = 200
        text = _fake_youtube_html([video])

        def raise_for_status(self):
            pass

    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: _FakeResp())

    result = tools.youtube_search("測試查詢")

    assert "測試影片標題" in result
    assert "測試頻道" in result
    assert "10:30" in result
    assert "1,000次" in result
    assert "https://www.youtube.com/watch?v=abc123" in result
    assert "這是重點摘要" in result


def test_youtube_search_returns_none_when_no_videos_found(monkeypatch):
    class _FakeResp:
        status_code = 200
        text = _fake_youtube_html([])

        def raise_for_status(self):
            pass

    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: _FakeResp())
    assert tools.youtube_search("查無結果的查詢") is None


def test_youtube_search_returns_none_on_request_failure(monkeypatch):
    def raise_error(*a, **kw):
        raise tools.requests.RequestException("boom")

    monkeypatch.setattr(tools.requests, "get", raise_error)
    assert tools.youtube_search("任何查詢") is None


def test_route_reply_fires_video_search(monkeypatch):
    _reset_last_problem()
    called = []
    monkeypatch.setattr(tools, "youtube_search", lambda query, **kw: called.append(query) or "《影片》\n連結：...")

    reason, reply = route_reply("找貓咪的影片")

    assert "貓咪" in reason
    assert reply == "《影片》\n連結：..."
    assert called == ["貓咪"]


def test_route_reply_video_search_reports_no_results_without_apology_confusion(monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "youtube_search", lambda query, **kw: None)

    reason, reply = route_reply("搜尋影片 xyzxyzxyz不存在的東西")

    assert "影片搜尋" in reason
    assert "沒有找到" in reply


# ---------------------------------------------------------------------------
# 台股加權指數（TAIEX）—— 資料源是 TWSE 自己的 mis.twse.com.tw 即時行情 API，
# 回應格式是真實 API 打過一次拿到的樣本（見 tools.py get_taiex() 註解）。
# ---------------------------------------------------------------------------

def _fake_taiex_response(z="39933.30", y="40039.18", d="20260730", n="發行量加權股價指數"):
    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"msgArray": [{"z": z, "y": y, "d": d, "n": n}]}

    return _FakeResp()


def test_get_taiex_formats_index_change_and_percentage(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: _fake_taiex_response())

    result = tools.get_taiex()

    assert "發行量加權股價指數" in result
    assert "2026/07/30" in result
    assert "39933.30" in result
    assert "-105.88" in result  # 39933.30 - 40039.18
    assert "-0.26%" in result


def test_get_taiex_formats_positive_change_with_leading_plus_sign(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: _fake_taiex_response(z="40100.00", y="40000.00"))

    result = tools.get_taiex()

    assert "+100.00" in result
    assert "+0.25%" in result


def test_get_taiex_raises_when_no_rows_returned(monkeypatch):
    class _EmptyResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"msgArray": []}

    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: _EmptyResp())

    try:
        tools.get_taiex()
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_get_taiex_raises_when_price_fields_are_not_numeric(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **kw: _fake_taiex_response(z="-", y="-"))

    try:
        tools.get_taiex()
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_route_reply_fires_stock_query(monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "get_taiex", lambda: "發行量加權股價指數（2026/07/30）：39933.30 點，較前一交易日 -105.88 點（-0.26%）")

    reason, reply = route_reply("台股表現怎麼樣?")

    assert "台股" in reason
    assert "39933.30" in reply


def test_route_reply_stock_query_reports_failure_without_crashing(monkeypatch):
    _reset_last_problem()

    def raise_error():
        raise tools.requests.RequestException("boom")

    monkeypatch.setattr(tools, "get_taiex", raise_error)

    reason, reply = route_reply("大盤現在幾點?")

    assert "大盤" in reason
    assert "暫時失敗" in reply


# ---------------------------------------------------------------------------
# 依提問語言（繁體中文／美式英文）輸出——_detect_lang() 是粗略啟發式（含中
# 文字就當中文，否則含英文字母就當英文），route_reply() 用它決定天氣/圖片/
# 影片/搜尋這些 sinco 自己組的固定字串要用哪個語言版本。
# ---------------------------------------------------------------------------

def test_detect_lang_classifies_chinese_english_and_mixed_input():
    assert tools._detect_lang("台北天氣") == "zh"
    assert tools._detect_lang("weather in Taipei") == "en"
    assert tools._detect_lang("Taipei 天氣") == "zh"  # 混雜輸入：含中文字一律當中文
    assert tools._detect_lang("123") == "zh"  # 兩者都沒有 -> 預設中文


def test_route_reply_weather_replies_in_chinese_for_chinese_question(monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "get_weather", lambda location, lang="zh": f"[{lang}] +27°C")

    reason, reply = route_reply("台北天氣")

    assert reply == "台北 目前天氣：[zh] +27°C"


# 注意：_WEATHER_KEYWORD 目前只認中文「天氣」（不像圖片/影片/搜尋句型已經有
# 對應的英文觸發詞），純英文的天氣提問（"weather in Taipei"）現況根本不會
# 被判定成天氣請求，所以沒有對應的英文天氣輸出測試——那是觸發句型要不要擴充
# 英文關鍵字的另一個獨立問題，不在這次「依提問語言輸出既有可觸發路由」的
# 範圍內。上面 get_weather()/route_reply() 天氣分支已經照 lang 分流，一旦
# 之後真的加了英文觸發詞，輸出就會自動接上，不需要再改一次。


def test_route_reply_video_search_not_found_uses_english_message_for_english_question(monkeypatch):
    _reset_last_problem()
    monkeypatch.setattr(tools, "youtube_search", lambda query, **kw: None)

    reason, reply = route_reply("search video xyzxyzxyz nothing here")

    assert "no videos found" in reply.lower()


def test_route_reply_search_not_found_uses_english_message_for_english_question(monkeypatch):
    monkeypatch.setattr(tools, "_lookup", lambda subject, **kw: (None, "duckduckgo"))

    reason, reply = route_reply("search: xyzxyzxyz nothing here")

    assert "reliable web results" in reply.lower()


def test_route_reply_image_recognition_reports_missing_file_in_english():
    _reset_last_problem()
    reason, reply = route_reply("recognize image C:/definitely/not/a/real/path/nope.jpg")

    assert "not found" in reply.lower()


def test_general_web_search_puts_link_on_its_own_line(monkeypatch):
    # 連結必須獨立成一行、不跟標題/摘要或括號擠在同一行——括號夾住 URL 時，
    # 部分終端機/GUI 的自動連結偵測會把括號一併算進網址或在括號處提前截斷，
    # 點開就只拿到部分網址。這裡驗證 general_web_search() 真的把連結拆到自己
    # 的一行，且那一行只有網址本身。
    monkeypatch.setenv("SERPER_API_KEY", "fake-key")

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"organic": [{"title": "標題", "snippet": "摘要", "link": "https://example.com/page"}]}

    monkeypatch.setattr(tools.requests, "post", lambda *a, **kw: _FakeResp())

    result = tools.general_web_search("標題")

    lines = result.split("\n")
    assert "https://example.com/page" in lines
    link_line = lines[lines.index("https://example.com/page")]
    assert link_line == "https://example.com/page"  # 該行只有網址，沒有括號或其他文字


def test_stock_outlook_question_uses_the_stock_module(monkeypatch):
    monkeypatch.syspath_prepend(str(tools._LIB_DIR))
    stocks_news = pytest.importorskip("stocks_news")
    monkeypatch.setattr(stocks_news, "answer", lambda message, show_link: "整理好的新聞 " + show_link("https://a.tw/1"))
    reason, reply = tools.route_reply("台積電可能走向")
    assert "新聞" in reason and reply == "整理好的新聞 [開啟新聞](<https://a.tw/1>)"
    assert tools.route_reply("不要上網，台積電可能走向") is None


def test_windows_console_output_is_decoded_with_the_console_code_page(monkeypatch):
    seen = {}

    def fake_run(argv, **options):
        seen[argv[0]] = options["encoding"]
        return tools.terminal_exec.subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(tools.terminal_exec.os, "name", "nt")
    monkeypatch.setattr(tools.terminal_exec.subprocess, "run", fake_run)
    for key in ("dir", "git status"):
        tools.terminal_exec.run_command(key)
    assert seen == {"cmd": "oem", "git": "utf-8"}
