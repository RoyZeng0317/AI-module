"""判斷訊息是不是「出題」「解題」「批改」，以及是哪個主題。只做文字比對，不出題也不記上一題。"""
import calculus_generator
import english_writing
import logic_reasoning_generator
import word_problem_generator


# --- quiz: "出一題..." request verbs shared by calculus / math word problem
# / logic reasoning topic detectors below — needs BOTH one of these verbs
# AND a subject-matter keyword, same two-part shape as the weather/search
# patterns above (a bare mention of "微積分"/"數學"/"邏輯" with no request
# verb, e.g. "我要交微積分作業", should NOT fire).
_QUIZ_REQUEST_HINTS = (
    "出一題", "出題", "來一題", "考我", "給我一題", "出个题",
    "quiz me", "give me a problem", "practice",
)
# checked in this order: specific subtopic keywords first, generic "微積分"
# last — "積分" is a literal substring of "微積分" (微/積/分), so if the
# generic phrase were stripped out of the message *after* checking "積分"
# instead of before, "出一題微積分" (no explicit subtopic) would always be
# misread as an integral-only request instead of "pick any of the three".
_CALCULUS_TOPIC_KEYWORDS = (
    ("導數", "derivative"), ("求導", "derivative"), ("differentiate", "derivative"),
    ("極限", "limit"), ("limit", "limit"),
    ("微分", "derivative"), ("derivative", "derivative"),
    ("積分", "integral"), ("integral", "integral"), ("integrate", "integral"),
)

# 數學應用題：同 calculus 的「先查子主題關鍵字，再查通用詞」順序與理由
_MATH_WORD_PROBLEM_TOPIC_KEYWORDS = (
    ("單位換算", "unit_conversion"), ("換算", "unit_conversion"), ("unit conversion", "unit_conversion"),
    ("比例", "ratio"), ("百分比", "ratio"), ("折扣", "ratio"), ("打折", "ratio"), ("單價", "ratio"),
    ("percentage", "ratio"), ("ratio", "ratio"), ("discount", "ratio"),
    ("加減乘除", "arithmetic"), ("四則運算", "arithmetic"), ("加減法", "arithmetic"), ("乘除法", "arithmetic"),
    ("arithmetic", "arithmetic"),
)
_MATH_WORD_PROBLEM_GENERIC_HINTS = ("應用題", "數學題", "數學", "math problem", "math")

# 邏輯推理：同上，子主題優先於通用詞
_LOGIC_TOPIC_KEYWORDS = (
    ("空間", "spatial"), ("方位", "spatial"), ("spatial", "spatial"),
    ("演繹", "deduction"), ("三段論", "deduction"), ("deduction", "deduction"),
    ("比較", "comparison"), ("排序", "comparison"), ("comparison", "comparison"),
)
_LOGIC_GENERIC_HINTS = ("邏輯", "推理", "logic", "reasoning")

# 英文寫作：同上，子主題優先於通用詞。通用詞刻意只放「英文寫作」/「英文」
# （不是「文法」/「作文」這些具體子主題關鍵字本身），否則先把「英文」從
# 「英文文法」裡挖掉會連子主題關鍵字一起清空，永遠比對不到 grammar/vocabulary
# ——跟 calculus 先處理「微積分」整體再比對「積分」子字串是同一種順序考量。
_ENGLISH_WRITING_TOPIC_KEYWORDS = (
    ("倒裝", "grammar"), ("假設語氣", "grammar"), ("分詞構句", "grammar"), ("關係子句", "grammar"),
    ("分裂句", "grammar"), ("強調句", "grammar"), ("文法", "grammar"),
    ("inversion", "grammar"), ("subjunctive", "grammar"), ("participle", "grammar"),
    ("relative clause", "grammar"), ("cleft", "grammar"), ("grammar", "grammar"),
    ("學術詞彙", "vocabulary"), ("搭配詞", "vocabulary"), ("慣用語", "vocabulary"), ("詞彙", "vocabulary"),
    ("collocation", "vocabulary"), ("idiom", "vocabulary"), ("vocabulary", "vocabulary"),
    ("作文", "essay"), ("寫作", "essay"), ("essay", "essay"), ("writing", "essay"),
)
_ENGLISH_WRITING_GENERIC_HINTS = ("英文寫作", "英文", "english writing", "english")

# --- calculus / math / logic / english_writing: reveal the previously posed
# quiz ("解題") ---------------------------------------------------------
_SOLVE_LAST_HINTS = {
    "解題", "解答案", "公佈答案", "看答案", "揭曉答案", "解答",
    "show answer", "reveal answer", "solve it",
}

# --- english_writing only: grade the user's OWN submitted answer ("批改") --
# 跟 "解題"（公佈 sinco 自己的參考答案）不同，這裡是使用者自己打出答案，
# 交給 english_writing.check_answer() 做規則式（非模型）批改。最長的前綴
# 排最前面比對，避免「批改」這個最短前綴搶先吃掉「批改我的答案」這種更長
# 的句子（跟 _video_query_if_requested() 處理 hint 詞的長度排序是同一個
# 理由）。
_WRITING_CHECK_PREFIXES = (
    "批改我的答案", "批改我的作文", "批改：", "批改:", "批改",
    "check my writing", "check my answer", "grade my answer",
)


def _writing_submission_if_requested(message: str) -> str | None:
    """None unless `message` starts with a "批改"/"check my answer" prefix —
    returns the submitted answer text after the prefix (colon/space
    stripped), or "" if the prefix matched with nothing after it (caller
    asks the user to include their answer rather than silently treating an
    empty submission as wrong).
    """
    text = message.strip()
    lower = text.lower()
    for prefix in sorted(_WRITING_CHECK_PREFIXES, key=len, reverse=True):
        if lower.startswith(prefix.lower()):
            return text[len(prefix):].strip(" :：\n")
    return None


def _calculus_topic_if_requested(message: str) -> str | None:
    """None unless the message both (a) reads as a "quiz me" request and
    (b) names a calculus topic — returns "derivative"/"integral"/"limit"
    for an explicit subtopic, or "random" for a generic "微積分"/"calculus"
    mention with no subtopic (calculus_generator.generate_problem() then
    picks one at call time).
    """
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text.replace("微積分", "").replace("calculus", "")
    mentioned_generic = remaining != text
    for keyword, topic in _CALCULUS_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _math_word_problem_topic_if_requested(message: str) -> str | None:
    """Same shape as _calculus_topic_if_requested() but for
    word_problem_generator.py's topics ("arithmetic"/"unit_conversion"/
    "ratio"/"random")."""
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text
    for generic in _MATH_WORD_PROBLEM_GENERIC_HINTS:
        remaining = remaining.replace(generic, "")
    mentioned_generic = remaining != text
    for keyword, topic in _MATH_WORD_PROBLEM_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _quiz_domain_label(topic: str) -> str:
    """Map a generated problem's "topic" key back to which of the four
    generator modules produced it, for building a heading that actually
    names the right subject (format_question()/format_problem() default to
    calculus-flavoured wording — see calculus_generator.py's docstring on
    those two functions — which is wrong for the other three domains)."""
    if topic in calculus_generator.GENERATORS:
        return "微積分"
    if topic in word_problem_generator.GENERATORS:
        return "數學應用題"
    if topic in logic_reasoning_generator.GENERATORS:
        return "邏輯推理"
    if topic in english_writing.GENERATORS:
        return "英文寫作"
    return "題目"  # should be unreachable — every generator's topic is one of the above


def _english_writing_topic_if_requested(message: str) -> str | None:
    """Same shape as _calculus_topic_if_requested() but for
    english_writing.py's topics ("grammar"/"vocabulary"/"essay"/"random")."""
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text
    for generic in _ENGLISH_WRITING_GENERIC_HINTS:
        remaining = remaining.replace(generic, "")
    mentioned_generic = remaining != text
    for keyword, topic in _ENGLISH_WRITING_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _logic_topic_if_requested(message: str) -> str | None:
    """Same shape as _calculus_topic_if_requested() but for
    logic_reasoning_generator.py's topics ("spatial"/"deduction"/
    "comparison"/"random")."""
    text = message.strip().lower()
    if not any(hint in text for hint in _QUIZ_REQUEST_HINTS):
        return None

    remaining = text
    for generic in _LOGIC_GENERIC_HINTS:
        remaining = remaining.replace(generic, "")
    mentioned_generic = remaining != text
    for keyword, topic in _LOGIC_TOPIC_KEYWORDS:
        if keyword in remaining:
            return topic
    return "random" if mentioned_generic else None


def _is_solve_last_request(message: str) -> bool:
    normalized = message.strip().strip("。！？!?").lower()
    return normalized in {h.lower() for h in _SOLVE_LAST_HINTS}
