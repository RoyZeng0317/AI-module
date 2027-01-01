"""Tests for syllable_tts.py with synthetic "recordings" (sine tones with
silence around them) -- checks the cutting/gluing logic, not voice quality."""

import sys
import threading

import numpy as np
import pytest

import syllable_tts as tts
from pinyin_units import read_numbers
from speech_to_text import SAMPLE_RATE


def _clip(freq: float, seconds: float = 0.3, silence: float = 0.2) -> np.ndarray:
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    gap = np.zeros(int(SAMPLE_RATE * silence), dtype=np.float32)
    return np.concatenate([gap, (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32), gap])


def _voice_dir(tmp_path, names):
    d = tmp_path / "voice"
    for i, name in enumerate(names):
        tts.save_wav(_clip(200 + 50 * i), d / f"{name}.wav")
    return d


def test_recording_list_covers_every_base_syllable_first():
    order = tts.recording_list(["你好", "你好嗎", "好的"])
    bases = [tts.strip_tone(s) for s in order]
    first_pass = bases[: len(set(bases))]
    assert len(set(first_pass)) == len(first_pass)      # one tone per syllable before any second tone
    assert order[0] == "hao3"                          # most frequent first


def test_synthesize_trims_glues_and_pauses(tmp_path):
    d = _voice_dir(tmp_path, ["ni3", "hao3"])
    wave_ = tts.synthesize("你好", d)
    # two 0.3 s syllables, silence trimmed, crossfaded, 50 ms pad each side
    expected = 2 * 0.3 * SAMPLE_RATE - tts.CROSSFADE + 0.1 * SAMPLE_RATE
    assert abs(len(wave_) - expected) < 0.03 * SAMPLE_RATE
    with_pause = tts.synthesize("你，好", d)
    assert len(with_pause) > len(wave_) + 0.2 * SAMPLE_RATE


def test_missing_tone_falls_back_and_missing_syllable_is_reported(tmp_path):
    d = _voice_dir(tmp_path, ["hao3"])
    voice = tts.SyllableVoice(d)
    assert voice.lookup("hao4") is voice.units["hao3"]
    _, missing = voice.synthesize("你好")
    assert missing == ["ni3"]


def test_coverage_and_placeholder(tmp_path):
    assert tts.synthesize("你好", tmp_path / "empty") == tts.NOT_RECORDED
    d = _voice_dir(tmp_path, ["ni3"])
    cov = tts.coverage(["你好"], d)
    assert cov["exact"] == 0.5 and cov["missing"] == ["hao3"]


def test_import_dir_only_takes_syllable_named_wavs(tmp_path):
    src = tmp_path / "src"
    tts.save_wav(_clip(300), src / "Ni3.wav")
    tts.save_wav(_clip(300), src / "hello.wav")
    assert tts.import_dir(src, tmp_path / "voice") == ["ni3"]
    # the cached voice reloads when new recordings appear
    assert not isinstance(tts.synthesize("你", tmp_path / "voice"), str)


# --- which voice speaks, and playback (no audio device: sounddevice is faked) ---

class _FakeKokoro:
    @staticmethod
    def stream(text):
        return iter([(np.zeros(2400, dtype=np.float32), 24000)])


class _FakeSpeaker:
    """Stands in for sounddevice; records what was written to the speaker."""

    def __init__(self):
        self.written, self.rates = [], []

    def OutputStream(self, samplerate, channels, dtype):
        self.rates.append(samplerate)
        return self

    def write(self, block):
        self.written.append(len(block))

    def start(self): ...
    def stop(self): ...
    def abort(self): ...
    def close(self): ...


def test_own_voice_first_then_kokoro_then_hint(tmp_path, monkeypatch):
    d = _voice_dir(tmp_path, ["ni3", "hao3"])
    monkeypatch.setattr(tts, "_kokoro", lambda: _FakeKokoro)
    assert tts._reply_pieces("你好", d, "auto")[0][1] == SAMPLE_RATE         # own recordings can say it all
    assert next(iter(tts._reply_pieces("你好嗎", d, "auto")))[1] == 24000     # one syllable missing
    assert next(iter(tts._reply_pieces("你好 GUI", d, "auto")))[1] == 24000   # recordings skip English
    monkeypatch.setattr(tts, "_kokoro", lambda: None)
    assert tts._reply_pieces("你好嗎", d, "auto")[0][1] == SAMPLE_RATE       # better with gaps than mute
    assert "KokoroTTS.py --download" in tts._reply_pieces("你好", tmp_path / "none", "auto")


def test_play_stream_plays_every_piece_in_order(monkeypatch):
    speaker = _FakeSpeaker()
    monkeypatch.setitem(sys.modules, "sounddevice", speaker)
    tts.play_stream((np.zeros(n, dtype=np.float32), 16000) for n in (1600, 2000, 800))
    assert sum(speaker.written) == 4400 and speaker.rates == [16000]


def test_play_stream_stops_quickly_and_reports_synthesis_errors(monkeypatch):
    speaker = _FakeSpeaker()
    monkeypatch.setitem(sys.modules, "sounddevice", speaker)
    stop = threading.Event()
    speaker.write = lambda block: stop.set()
    endless = ((np.zeros(16000, dtype=np.float32), 16000) for _ in iter(int, 1))
    tts.play_stream(endless, stop)                                     # returns although there is always more

    def broken():
        yield np.zeros(160, dtype=np.float32), 16000
        raise RuntimeError("no model")
    with pytest.raises(RuntimeError, match="no model"):
        tts.play_stream(broken())


@pytest.mark.parametrize("written,said", [
    ("電話0912345678", "電話零九一二三四五六七八"), ("1,250元", "一千二百五十元"), ("1,2,3", "一,二,三"),
    ("14:30開會", "十四點三十分開會"), ("9:05", "九點零五分"), ("8:00", "八點"), ("20%的人", "百分之二十的人"),
    ("-5°C", "零下五度"), ("攝氏-5°C", "攝氏零下五度"), ("氣溫18.5°C", "氣溫十八點五度"), ("2026年12月25日", "二零二六年十二月二十五日"),
    ("2個人", "兩個人"), ("12個", "十二個"), ("3-5天", "三-五天"), ("A-2", "A-二"), ("沒有數字", "沒有數字"),
    ("打 1925 或 1995", "打 一九二五 或 一九九五"), ("1925 安心專線", "一九二五 安心專線"), ("1925 和 1995 都有人接聽", "一九二五 和 一九九五 都有人接聽"),
    ("請打119", "請打一一九"), ("打 110 個包", "打 一百一十 個包"), ("100、110、120", "一百、一百一十、一百二十")])
def test_numbers_are_read_the_way_people_say_them(written, said):
    assert read_numbers(written) == said
