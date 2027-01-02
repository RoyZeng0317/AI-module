"""台灣口音語音的文字處理：用很小的假詞庫與假模型，不需要下載權重。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import KokoroTTS, TaiwanTTS as tts  # noqa: E402

pytest.importorskip("pypinyin")
ort = pytest.importorskip("onnxruntime")

TOKENS = "_,.!?→↑↓ sˈaɪnkoʊləɹjɛtʃ⁼iŋʰpuw`xɑmɥb"


class FakeSession:
    def __init__(self, *args, **kwargs):
        self.asked = []

    def run(self, _, inputs):
        self.asked.append(inputs)
        return [np.full((1, 1, 50 * inputs["x"].shape[1]), 0.01, np.float32)]


@pytest.fixture
def voice(tmp_path, monkeypatch):
    for name in tts.FILES:
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "tokens.txt").write_text("\n".join(f"{t} {i}" for i, t in enumerate(dict.fromkeys(TOKENS))), encoding="utf-8")
    (tmp_path / "lexicon.txt").write_text("hello h ɛ l o ʊ\nsinco s ɪ ŋ\ngosling g o s *\n垃圾 l a →\n", encoding="utf-8")
    (tmp_path / "BPMFMappings.txt").write_text(
        "垃圾 ㄌㄜˋ ㄙㄜˋ\n研究 ㄧㄢˊ ㄐㄧㄡˋ\n星期 ㄒㄧㄥ ㄑㄧˊ\n朋友 ㄆㄥˊ ㄧㄡ˙\n朋友 ㄆㄥˊ ㄧㄡˇ\n孩子 ㄏㄞˊ ㄗ˙\n孩子 ㄏㄞˊ ㄗˇ\n", encoding="utf-8")
    (tmp_path / "BPMFBase.txt").write_text("期 ㄑㄧˊ qi2 fu6 big5\n", encoding="utf-8")
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(tts, "DEFAULT_CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(tts, "_voice", None)
    return tts._get_voice()


@pytest.mark.parametrize("text,said", [
    ("垃圾", "ㄌㄜˋ ㄙㄜˋ"), ("研究", "ㄧㄢˊ ㄐㄧㄡˋ"), ("星期", "ㄒㄧㄥ ㄑㄧˊ"), ("期", "ㄑㄧˊ"),
    ("朋友", "ㄆㄥˊ ㄧㄡˇ"), ("孩子", "ㄏㄞˊ ㄗ˙"), ("暴露", "ㄅㄠˋ ㄌㄨˋ"),
    ("不是", "ㄅㄨˊ ㄕˋ"), ("不好", "ㄅㄨˋ ㄏㄠˇ"), ("一起", "ㄧˋ ㄑㄧˇ"), ("一九二五", "ㄧ ㄐㄧㄡˇ ㄦˋ ㄨˇ")])
def test_taiwanese_readings(voice, text, said):
    assert " ".join(sum(voice.read(text), [])) == said


def test_sinco_is_sine_plus_co(voice):
    for name in ("sinco", "Sinco", "SINCO"):
        assert voice.sounds(f"我是{name}。").endswith("sˈaɪnkoʊ.")


def test_every_syllable_can_be_said():
    for initial in tts._INITIALS:
        for final in tts._FINALS:
            if final or initial in "ㄓㄔㄕㄖㄗㄘㄙ":
                assert tts._sounds(initial + final + "ˋ").endswith("↓")


def test_stream_has_normal_volume_and_skips_silence(voice):
    pieces = list(tts.stream("你好。\n😀\n垃圾！"))
    assert len(pieces) == 2 and all(rate == tts.SAMPLE_RATE for _, rate in pieces)
    assert all(abs(np.sqrt(np.mean(w ** 2)) - 0.09) < 0.01 for w, _ in pieces)
    assert list(tts.stream("😀")) == [] and list(tts.stream("")) == []


def test_reply_prefers_taiwanese_then_kokoro(voice, monkeypatch, tmp_path):
    monkeypatch.setattr(KokoroTTS, "stream", lambda text, voice: ["kokoro", voice])
    assert len(list(tts.reply_stream("你好"))) == 1
    assert tts.reply_stream("你好", 58) == ["kokoro", 58]
    monkeypatch.setattr(tts, "DEFAULT_CHECKPOINT_DIR", tmp_path / "none")
    monkeypatch.setattr(KokoroTTS, "is_ready", lambda: True)
    assert tts.reply_stream("你好") == ["kokoro", None]
    monkeypatch.setattr(KokoroTTS, "is_ready", lambda: False)
    with pytest.raises(RuntimeError, match="TaiwanTTS.py --download"):
        tts.reply_stream("你好")


@pytest.mark.parametrize("style", tts.STYLES)
def test_styles_move_the_pitch_but_keep_the_sound_whole(style):
    pitch = tts.STYLES[style][0]
    wave = np.sin(2 * np.pi * 400 * np.arange(tts.SAMPLE_RATE) / tts.SAMPLE_RATE)
    out = tts._shape(wave, *[v for i, v in enumerate(tts.STYLES[style]) if i != 1])
    assert abs(len(out) - len(wave) / pitch) < 2 and np.isfinite(out).all()
    peak = np.argmax(np.abs(np.fft.rfft(out))) * tts.SAMPLE_RATE / len(out)
    assert abs(peak - 400 * pitch) < 4


def test_styles_say_the_same_words(voice):
    for style in tts.STYLES:
        assert len(list(tts.stream("垃圾。", style=style))) == 1
    asked = voice.session.asked
    assert all((a["x"] == asked[0]["x"]).all() for a in asked)
