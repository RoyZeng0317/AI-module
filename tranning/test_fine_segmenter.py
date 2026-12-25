"""Tests for fine_segmenter.py / typo_corrector.py / BPE 斷詞前處理。

用手寫的小語料驗證流程與邊界行為，不代表真實準確率（真實數字見
segmentation_data.py --evaluate 在 SIGHAN 2005 測試集上的結果）。
"""

import random

import pytest

from bpe_tokenizer import BPETokenizer
from fine_segmenter import Segmenter, canonical, evaluate

GOLD = [
    "人工 智慧 的 應用 越來越 廣泛",
    "我 今天 去 台北 車站",
    "機器 學習 是 人工 智慧 的 一 部分",
    "人工智慧 研究 很 有趣",
    "我們 應該 好好 學習",
    "他 應該 去 銀行",
    "再見 了 朋友",
    "今天 天氣 很 好",
] * 20


def _seg(tagger: bool = False) -> Segmenter:
    seg = Segmenter()
    seg.add_segmented(GOLD)
    if tagger:
        seg.train_tagger(GOLD, epochs=3, verbose=False)
    return seg


def test_canonical_keeps_length_and_merges_scripts():
    for text in ["人工智慧的應用", "人工智能的应用", "ＡＢＣ１２３，", "😀表情", ""]:
        assert len(canonical(text)) == len(text)
    assert canonical("應用") == canonical("应用")
    assert canonical("ＡＢＣ") == "abc"
    assert len(canonical("İ期未考試")) == 5  # 回歸：İ.lower() 是兩個字元


def test_segment_traditional_and_simplified_same_cut():
    seg = _seg()
    assert seg.segment("人工智慧的應用") == ["人工智慧", "的", "應用"]
    assert seg.segment("人工智慧的应用") == ["人工智慧", "的", "应用"]  # 繁簡混寫也行


def test_fine_granularity_splits_long_words():
    seg = _seg()
    assert seg.segment("人工智慧", "fine") == ["人工", "智慧"]
    assert seg.segment("人工智慧", "char") == list("人工智慧")
    tree = seg.tree("人工智慧")
    assert [c.text for c in tree[0].children] == ["人工", "智慧"]


def test_pretokenize_always_reconstructs_text():
    seg = _seg(tagger=True)
    rng = random.Random(0)
    alphabet = list("人工智慧的應用學習我今天 abcXYZ123，。!?\n\t😀龘") + ["HTTPServer", "camelCase"]
    for _ in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        assert "".join(seg.pretokenize(text)) == text


def test_other_scripts_are_not_cjk():
    # 回歸：第一版漢字範圍寫錯（U+8C48–U+FAFF），韓文被當成漢字丟進斷詞器
    from fine_segmenter import is_cjk
    assert not is_cjk("안") and not is_cjk("こ") and not is_cjk("\ue000")
    assert is_cjk("中") and is_cjk("𠀀") and is_cjk("\uf900")
    seg = _seg()
    toks = seg.tree("안녕하세요 こんにちは")
    assert [t.text for t in toks if t.kind != "space"] == ["안녕하세요", "こんにちは"]


def test_accented_latin_kept_whole():
    seg = _seg()
    assert seg.segment("café naïve") == ["café", "naïve"]
    assert "".join(seg.pretokenize("e\u0301 naïve")) == "e\u0301 naïve"


def test_english_camel_case_children():
    seg = _seg()
    tok = [t for t in seg.tree("use HTTPServer now") if t.kind == "latin"][1]
    assert [c.text for c in tok.children] == ["HTTP", "Server"]


def test_tagger_learns_and_handles_oov():
    seg = _seg(tagger=True)
    assert evaluate(seg, GOLD[:8])["f1"] > 0.9
    # 沒看過的字也要能切、不能丟字
    out = seg.segment("龘龘人工智慧")
    assert "".join(out) == "龘龘人工智慧"


def test_save_load_roundtrip(tmp_path):
    seg = _seg(tagger=True)
    seg.save(tmp_path)
    again = Segmenter.load(tmp_path)
    s = "我們應該好好學習人工智慧"
    assert again.segment(s, "fine") == seg.segment(s, "fine")


def test_discover_finds_cohesive_new_word():
    seg = Segmenter()
    seg.add_segmented(["我 喜歡 吃 東西", "他 喜歡 看 書"])
    # 「比特幣」左右接的字都不一樣（自由度高）、三個字總是一起出現（凝固度高）
    before = ["我買", "他賣", "你看", "大家說", "老師講", "學生問"]
    after = ["很好", "不錯", "真棒", "可以", "來了"]
    texts = [f"{a}比特幣{b}" for a in before for b in after] * 3
    found = seg.discover(texts, min_freq=5, min_entropy=1.0, min_pmi=1.0)  # 小語料 PMI 偏低
    assert "币很" not in found and "比特" not in found  # 左右自由度不夠的片段不收
    assert "比特币" in found  # 正規化成簡體存


def test_bpe_with_segmenter_roundtrip_and_no_cross_word_merge(tmp_path):
    seg = _seg()
    texts = ["人工智慧的應用越來越廣泛", "我今天去台北車站", "人工智慧研究很有趣"] * 30
    plain = BPETokenizer.train(texts, vocab_size=200, verbose=False)
    wordy = BPETokenizer.train(texts, vocab_size=200, verbose=False, segmenter=seg)
    assert any("的" in t and len(t) > 1 for t in plain.vocab)  # 原本會學到跨詞合併
    assert not any(t.endswith("的") and len(t) > 1 for t in wordy.vocab)
    text = "人工智慧的應用很有趣"
    assert wordy.decode(wordy.encode(text)) == text
    wordy.save(tmp_path)
    again = BPETokenizer.load(tmp_path)
    assert again.segmenter is not None
    assert again.encode(text) == wordy.encode(text)


def test_plain_save_removes_stale_segmenter(tmp_path):
    texts = ["人工智慧的應用很有趣"] * 30
    BPETokenizer.train(texts, vocab_size=80, verbose=False, segmenter=_seg()).save(tmp_path)
    assert (tmp_path / "segmenter").exists()
    plain = BPETokenizer.train(texts, vocab_size=80, verbose=False)
    plain.save(tmp_path)
    again = BPETokenizer.load(tmp_path)
    assert again.segmenter is None and again.encode("人工智慧") == plain.encode("人工智慧")


def test_bpe_without_segmenter_unchanged(tmp_path):
    texts = ["我是 sinco,一個自建的聊天模型"] * 5
    tok = BPETokenizer.train(texts, vocab_size=80, verbose=False)
    tok.save(tmp_path)
    assert not (tmp_path / "segmenter").exists()
    assert BPETokenizer.load(tmp_path).segmenter is None


# --- typo_corrector --------------------------------------------------------------

pytest.importorskip("pypinyin")


def _corrector():
    from typo_corrector import TypoCorrector
    seg = _seg()
    texts = ["".join(l.split()) for l in GOLD] + ["因為天氣很好所以應該出去", "銀行在車站旁邊"] * 10
    return TypoCorrector.train(seg, texts + ["machine learning is great learning"] * 5)


def test_corrects_homophone_typo():
    c = _corrector()
    out = c.correct("我們因該好好學習")
    assert out.text == "我們應該好好學習"
    assert out.edits[0]["old"] == "因" and out.edits[0]["new"] == "應"


def test_keeps_correct_text_and_script():
    c = _corrector()
    for s in ["他應該去銀行", "人工智慧的應用越來越廣泛", "", "123 abc", "。。。"]:
        assert c.correct(s).text == s
    # 簡體輸入改出來也要是簡體
    assert c.correct("我们因该好好学习").text == "我们应该好好学习"


def test_rare_characters_never_replaced():
    c = _corrector()
    assert c.correct("龘靐好好學習").text == "龘靐好好學習"


def test_english_typo():
    c = _corrector()
    assert c.correct("machine lerning").text == "machine learning"
    assert c.correct("Lerning").text == "Learning"


def test_confusion_fn_feeds_typo_augment():
    from typo_augment import inject_typos
    c = _corrector()
    fn = c.confusion_fn()
    assert "因" in fn("應")
    rng = random.Random(1)
    noisy = {inject_typos("我們應該好好學習", 0.5, rng, ["龘"], confusion=fn) for _ in range(50)}
    assert any("因" in n for n in noisy)


def test_save_load_corrector(tmp_path):
    from typo_corrector import TypoCorrector
    c = _corrector()
    c.seg.save(tmp_path)
    c.save(tmp_path)
    assert TypoCorrector.available(tmp_path)
    again = TypoCorrector.load(tmp_path)
    assert again.correct("我們因該好好學習").text == "我們應該好好學習"


# --- 資料洩漏檢查與驗證集 ------------------------------------------------------------

def test_split_dev_is_disjoint_and_deterministic(tmp_path):
    from segmentation_data import split_dev
    lines = [f"句子 {i}" for i in range(100)]
    train = split_dev(lines, 10, 0, tmp_path / "as_dev.utf8")
    dev = (tmp_path / "as_dev.utf8").read_text(encoding="utf-8").split("\n")[:-1]
    assert len(dev) == 10 and len(train) == 90 and not set(dev) & set(train)
    assert split_dev(lines, 10, 0, tmp_path / "as_dev.utf8") == train


def test_check_leakage_finds_exact_and_normalized(tmp_path):
    from segmentation_data import check_leakage, sentence_key
    assert sentence_key("今天 天氣 很 好 ， 2026") == sentence_key("今天天氣很好!")
    assert sentence_key("今天天氣很好") == sentence_key("今天天气很好")  # 繁簡一樣
    (tmp_path / "as_training.utf8").write_text("今天 天氣 很 好 。\n我 喜歡 學習 人工 智慧\n", encoding="utf-8")
    (tmp_path / "as_test.utf8").write_text(
        "今天 天氣 很 好 。\n我 喜歡 學習 人工 智慧 ！\n完全 不 一樣 的 句子 喔\n是的\n", encoding="utf-8")
    r = check_leakage(tmp_path, split="test")["as"]
    assert r["exact_dup"] == 1 and r["normalized_dup"] == 1  # 「是的」太短不算


def test_check_leakage_dev_ignores_its_own_copy(tmp_path):
    from segmentation_data import check_leakage
    (tmp_path / "as_training.utf8").write_text("我 喜歡 學習 人工 智慧\n今天 天氣 很 好 喔\n今天 天氣 很 好 喔\n",
                                               encoding="utf-8")
    (tmp_path / "as_dev.utf8").write_text("我 喜歡 學習 人工 智慧\n今天 天氣 很 好 喔\n", encoding="utf-8")
    r = check_leakage(tmp_path, split="dev")["as"]
    assert r["exact_dup"] == 1  # 只有出現兩次的那句算重複


def test_check_leakage_test_ignores_sentences_only_in_dev(tmp_path):
    from segmentation_data import check_leakage
    (tmp_path / "as_training.utf8").write_text("我 喜歡 學習 人工 智慧\n今天 天氣 很 好 喔\n", encoding="utf-8")
    (tmp_path / "as_dev.utf8").write_text("我 喜歡 學習 人工 智慧\n", encoding="utf-8")
    (tmp_path / "as_test.utf8").write_text("我 喜歡 學習 人工 智慧\n今天 天氣 很 好 喔\n", encoding="utf-8")
    r = check_leakage(tmp_path, split="test")["as"]
    assert r["exact_dup"] == 1  # 只出現在 dev（沒拿去訓練）的那句不算洩漏
