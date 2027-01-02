"""語音路由：用假的辨識／合成模型，只驗證 HTTP 介面本身。"""

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lib import TaiwanTTS
from web.backend import app as app_module      # 也把 tranning/ 加進 sys.path

import speech_to_text as stt  # noqa: E402

pytestmark = pytest.mark.usefixtures("as_admin")

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    app_module._chat_request_log.clear()


def _wav(rate=16000, channels=1, seconds=0.5) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(np.zeros(int(rate * seconds) * channels, np.int16).tobytes())
    return out.getvalue()


def _post(data: bytes):
    return client.post("/api/voice/transcribe", files={"audio": ("a.wav", data, "audio/wav")})


def test_transcribe_resamples_and_returns_text(monkeypatch):
    heard = []
    monkeypatch.setattr(stt, "_load", lambda d: object())
    monkeypatch.setattr(stt, "recognize_waveform", lambda w: heard.append(len(w)) or "你好")
    r = _post(_wav(rate=48000, channels=2))
    assert r.status_code == 200 and r.json() == {"text": "你好"}
    assert heard == [8000]                       # 0.5 秒、16kHz、單聲道


def test_transcribe_without_model_is_503(monkeypatch):
    monkeypatch.setattr(stt, "_load", lambda d: None)
    r = _post(_wav())
    assert r.status_code == 503 and "尚未訓練" in r.json()["detail"]


@pytest.mark.parametrize("data", [b"", b"not audio", _wav()[:20]])
def test_transcribe_rejects_broken_files(data):
    assert _post(data).status_code == 400


def test_transcribe_rejects_huge_upload(monkeypatch):
    monkeypatch.setattr(app_module, "MAX_VOICE_BYTES", 100)
    assert _post(_wav()).status_code == 413


def test_speak_returns_one_wav(monkeypatch):
    asked = []
    monkeypatch.setattr(TaiwanTTS, "reply_stream", lambda text, voice: asked.append((text, voice)) or iter(
        [(np.zeros(2400, np.float32), 24000), (np.ones(2400, np.float32), 24000)]))
    r = client.post("/api/voice/speak", json={"text": "你好", "voice": "58"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(r.content)) as wf:
        assert (wf.getframerate(), wf.getnframes()) == (24000, 4800)
    assert asked == [("你好", 58)]


def test_speak_errors(monkeypatch):
    def missing(text, voice):
        raise RuntimeError("Kokoro 語音尚未下載")
        yield
    monkeypatch.setattr(TaiwanTTS, "reply_stream", missing)
    assert client.post("/api/voice/speak", json={"text": "你好"}).status_code == 503
    assert client.post("/api/voice/speak", json={"text": "你好", "voice": "x"}).status_code == 400
    assert client.post("/api/voice/speak", json={"text": ""}).status_code == 422
    monkeypatch.setattr(TaiwanTTS, "reply_stream", lambda text, voice: iter([]))
    assert client.post("/api/voice/speak", json={"text": "😀"}).status_code == 400


def test_voice_routes_share_the_rate_limit(monkeypatch):
    monkeypatch.setattr(app_module, "CHAT_RATE_LIMIT", 1)
    monkeypatch.setattr(stt, "_load", lambda d: None)
    assert [_post(_wav()).status_code for _ in range(2)] == [503, 429]


def test_transcribe_rejects_long_or_odd_recordings_before_resampling(monkeypatch):
    monkeypatch.setattr(stt, "load_waveform", lambda f: pytest.fail("must be rejected first"))
    assert _post(_wav(rate=8000, seconds=61)).status_code == 413
    assert _post(_wav(rate=1, seconds=20000)).status_code == 400      # 40KB，重新取樣後是 3 億個樣本


def test_speak_in_parts(monkeypatch):
    asked = []
    monkeypatch.setattr(TaiwanTTS, "reply_stream", lambda text, voice: asked.append(text) or iter([(np.zeros(2400, np.float32), 24000)]))
    text = "第一句。" + "後面還有很多很多話要說。" * 40
    total = int(client.post("/api/voice/speak", json={"text": text, "part": 0}).headers["x-voice-parts"])
    assert len(asked[0]) <= 20 and total > 2              # 第一段很短，很快就能開始播
    for part in range(1, total):
        assert client.post("/api/voice/speak", json={"text": text, "part": part}).status_code == 200
    assert "".join(asked).replace("\n", "") == text       # 一個字都沒有漏掉或重複
    assert client.post("/api/voice/speak", json={"text": text, "part": total}).status_code == 400
    assert client.post("/api/voice/speak", json={"text": text, "part": -1}).status_code == 422


def test_only_parts_may_be_long(monkeypatch):
    monkeypatch.setattr(TaiwanTTS, "reply_stream", lambda text, voice: iter([(np.zeros(240, np.float32), 24000)]))
    assert client.post("/api/voice/speak", json={"text": "好。" * 1500}).status_code == 422
    assert client.post("/api/voice/speak", json={"text": "好。" * 1500, "part": 3}).status_code == 200


def test_listening_does_not_use_up_the_chat_limit(monkeypatch):
    monkeypatch.setattr(TaiwanTTS, "reply_stream", lambda text, voice: iter([(np.zeros(240, np.float32), 24000)]))
    monkeypatch.setattr(app_module, "CHAT_RATE_LIMIT", 1)
    monkeypatch.setattr(app_module, "SPEAK_RATE_LIMIT", 2)
    monkeypatch.setattr(stt, "_load", lambda d: None)
    assert [client.post("/api/voice/speak", json={"text": "你好"}).status_code for _ in range(3)] == [200, 200, 429]
    assert _post(_wav()).status_code == 503                # 聊天那邊的次數沒有被用掉


def test_missing_voice_is_explained_to_the_admin_only(monkeypatch):
    def missing(text, voice):
        raise RuntimeError("Kokoro 語音尚未下載，請執行 `python lib/KokoroTTS.py --download`。")
        yield
    monkeypatch.setattr(TaiwanTTS, "reply_stream", missing)
    ask = lambda: client.post("/api/voice/speak", json={"text": "你好"}).json()["detail"]
    assert "--download" in ask()
    monkeypatch.setattr(app_module.admin_gui, "is_admin", lambda connection: False)
    monkeypatch.setattr(app_module.accounts, "current_user", lambda connection: (1, "小明"))
    assert ask() == app_module.PUBLIC_ERROR
