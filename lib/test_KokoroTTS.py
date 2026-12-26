"""KokoroTTS.py 的文字整理與錯誤處理；不下載、不載入真的權重。"""

import types

import numpy as np
import pytest

from lib import KokoroTTS as kokoro

KNOWN = {"python", "yolo", "hello", "don't", "voice", "over"}


def test_speakable_drops_what_should_not_be_read_aloud():
    text = kokoro.speakable("# 標題\n- **重點** 見 [說明](https://a.b/c) 和 https://x.y/z?q=1 😀\n```py\nprint(1)\n```好")
    assert "http" not in text and "print" not in text and "😀" not in text and "*" not in text and "#" not in text
    assert "重點" in text and "說明" in text and text.endswith("好")
    assert "程式碼請看畫面" in kokoro.speakable("```沒有結尾")


@pytest.mark.parametrize("word,spoken", [
    ("Python", "python"), ("GUI", "g u i"), ("YOLO", "yolo"), ("VoiceOver", "voice over"),
    ("sinco", kokoro._SAY_AS["sinco"]), ("xqz", "x q z"), ("don't", "don't")])
def test_unknown_english_becomes_something_pronounceable(word, spoken):
    assert kokoro._spell_english(f"用{word}寫", KNOWN).split() == ["用", *spoken.split(), "寫"]


def test_chunks_are_short_and_lose_nothing():
    text = "你好。" + "很長的一句話，" * 30 + "結束！" + "字" * 200
    parts = kokoro.chunks(text)
    assert max(map(len, parts)) <= kokoro.MAX_CHUNK
    assert "".join(parts) == text
    assert kokoro.chunks("。。。 \n") == []
    assert kokoro.chunks("版本 3.5 好用") == ["版本 3.5 好用"]


def test_missing_weights_say_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setattr(kokoro, "_model", None)
    monkeypatch.setitem(__import__("sys").modules, "sherpa_onnx", types.SimpleNamespace())
    assert not kokoro.is_ready(tmp_path)
    with pytest.raises(RuntimeError, match="--download"):
        list(kokoro.stream("你好", checkpoint_dir=tmp_path))


def test_stream_yields_per_sentence_and_survives_a_bad_voice_number(monkeypatch):
    calls = []

    class Model:
        num_speakers = 5

        def generate(self, text, sid, speed):
            calls.append(sid)
            return types.SimpleNamespace(samples=[0.0] * 10, sample_rate=24000)
    monkeypatch.setattr(kokoro, "_get_model", lambda d: Model())
    monkeypatch.setattr(kokoro, "_english", KNOWN)
    out = list(kokoro.stream("你好。再見。", voice=999))
    assert len(out) == 2 and out[0][0].dtype == np.float32 and calls == [kokoro.DEFAULT_VOICE] * 2
    monkeypatch.setenv("SINCO_VOICE", "abc")
    assert kokoro._default_voice() == kokoro.DEFAULT_VOICE


class _Response:
    def __init__(self, body):
        self.body = body

    def read(self, *a):
        body, self.body = self.body, b""
        return body

    def __enter__(self):
        return self

    def __exit__(self, *a): ...


def test_download_refuses_paths_outside_and_truncated_files(tmp_path, monkeypatch):
    listing = b'{"siblings": [{"rfilename": "%s", "size": 5}]}'
    monkeypatch.setattr(kokoro.urllib.request, "urlretrieve", lambda url, p: p.write_bytes(b"abc"))
    for name, message in ((b"../evil", "路徑"), (b"model.onnx", "不完整")):
        monkeypatch.setattr(kokoro.urllib.request, "urlopen", lambda url, n=name: _Response(listing % n))
        with pytest.raises(RuntimeError, match=message):
            kokoro.download(tmp_path / "k")
    assert not (tmp_path / "k" / "model.onnx").exists() and not (tmp_path / "evil").exists()
