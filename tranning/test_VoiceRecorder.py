from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

pytest.importorskip("sounddevice", reason="沒有安裝 sounddevice 或 PortAudio", exc_type=(ImportError, OSError))
import VoiceRecorder as vr  # noqa: E402
from VoiceTTS import features  # noqa: E402


def test_prompts_and_split():
    for lang, prompts in vr.QUESTIONS.items():
        assert len(set(prompts)) == len(prompts) == 100
        assert all(p.strip() for p in prompts)
        paths = [vr.destination(vr.DATA, lang, n) for n in range(1, 101)]
        assert len(set(paths)) == 100
        assert Counter(p.parent.parent.name for p in paths) == {
            "languages": 80, "languages_val": 10, "languages_test": 10}


@pytest.mark.parametrize("peak", [0, 6])
def test_silence(monkeypatch, peak):
    monkeypatch.setattr(vr.sd, "rec", lambda n, **kw: np.full(n, peak, dtype="int16"))
    with pytest.raises(ValueError, match="靜音"):
        vr.capture(7)


def test_inputs(monkeypatch):
    monkeypatch.setattr(vr.sd, "query_hostapis", lambda: [{"name": "MME"}])
    monkeypatch.setattr(vr.sd, "query_devices", lambda: [
        dict(name=name, hostapi=0, max_input_channels=1)
        for name in ("立體聲混音", "Stereo Mix", "Microsoft 音效對應表 - Input", "Mic")])
    assert vr.inputs() == {"Mic  [MME #3]": 3}


def test_quiet_existing_file():
    with TemporaryDirectory(dir=vr.DATA.parent) as folder:
        path = vr.destination(Path(folder), "zh", 1)
        vr.save_wav(path, np.full(80000, 6, dtype="int16"))
        assert not vr.completed(path)
        assert path.exists()


def test_record_review_save_resume(monkeypatch):
    tone = (10000 * np.sin(np.arange(80000) * 0.1)).astype("int16")
    played = []

    def record(n, samplerate, channels, dtype, blocking, device):
        assert device == 7
        assert (n, samplerate, channels, dtype, blocking) == (80000, 16000, 1, "int16", True)
        return tone[:, None]

    monkeypatch.setattr(vr.sd, "rec", record)
    monkeypatch.setattr(vr, "inputs", lambda: {"Mic": 7})
    monkeypatch.setattr(vr.sd, "play", lambda data, rate, blocking: played.append(data.ravel()))
    monkeypatch.setattr(vr.messagebox, "askyesno", lambda *args: False)
    root = vr.tk.Tk()
    root.withdraw()
    with TemporaryDirectory(dir=vr.DATA.parent) as folder:
        app = vr.Recorder(root, Path(folder))
        app.source.current(0)

        def click(button):
            button.invoke()
            deadline = vr.time.monotonic() + 3
            while app.busy:
                assert vr.time.monotonic() < deadline
                root.update()
                vr.time.sleep(0.01)

        try:
            path = app.path
            click(app.record)
            click(app.play)
            assert not path.exists()
            click(app.save)
            assert app.index == 1
            with vr.wave.open(str(path)) as wav:
                assert wav.getparams()[:4] == (1, 2, 16000, 80000)
            assert features(path).shape[0] == 128
            click(app.prev)
            click(app.play)
            assert len(played) == 2 and all(np.array_equal(p, tone) for p in played)
            old = path.read_bytes()
            tone[:] = 100
            click(app.record)
            click(app.save)
            assert path.read_bytes() == old
            monkeypatch.setattr(vr.messagebox, "askyesno", lambda *args: True)
            click(app.save)
            assert path.read_bytes() != old
            click(app.languages[1])
            assert app.index == 0 and app.lang == "en"
            click(app.languages[0])
            assert app.index == 1 and app.saved == {0}
        finally:
            app.pool.shutdown()
            root.destroy()
