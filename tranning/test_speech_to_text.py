"""Pipeline smoke test for speech_to_text.py (syllable CTC recognizer).

Does NOT claim any recognition accuracy -- there is no real speech dataset
in this repo. It only proves the training loop (WAV loading, log-mel
features, syllable targets, length-bucketed batches, CTC loss with real
lengths, early stopping, checkpoint + units/config output) and the
recognize() entry points run end-to-end, using tiny synthetic tone clips:
each Chinese label gets its own fixed tone pattern (one tone per syllable),
so the mapping is deterministic but is not real speech.
"""

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

import speech_to_text as stt
from speech_to_text import (SAMPLE_RATE, add_noise, beam_search, lm_decode, load_waveform, pooled_beams, recognize, recognize_waveform, remove_fillers,
                            subsampled_length, train, trim_silence, waveform_to_logmel)

TEXTS = ["你好", "謝謝", "再見"]
TONES = {"你好": (220.0, 330.0), "謝謝": (440.0, 440.0), "再見": (550.0, 660.0)}


def _make_tone(text: str, seconds_per_syllable: float = 0.3) -> np.ndarray:
    t = np.linspace(0, seconds_per_syllable, int(SAMPLE_RATE * seconds_per_syllable), endpoint=False)
    return np.concatenate([0.5 * np.sin(2 * np.pi * f * t) for f in TONES[text]]).astype(np.float32)


def _write_wav(path: Path, waveform: np.ndarray):
    pcm = (waveform * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _make_manifest(audio_dir: Path, prefix: str, repeats: int) -> list[dict]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for k, text in enumerate(TEXTS):
        for i in range(repeats):
            name = f"{prefix}_{k}_{i}.wav"
            _write_wav(audio_dir / name, _make_tone(text))
            records.append({"audio": name, "text": text})
    return records


def test_logmel_keeps_the_whole_clip():
    # the old model cropped every clip to its first 1.6 s; features must now cover all of it
    feats = waveform_to_logmel(np.zeros(SAMPLE_RATE * 5, dtype=np.float32))
    assert feats.shape[1] == 80
    assert feats.shape[0] >= 5 * 100 - 2              # one frame per 10 ms
    assert subsampled_length(feats.shape[0]) >= 120   # ~40 ms per output frame


def test_training_and_recognize_run_end_to_end(tmp_path):
    audio_dir = tmp_path / "audio"
    train_records = _make_manifest(audio_dir, "train", repeats=6)
    val_records = _make_manifest(audio_dir, "val", repeats=2)
    # a clip longer than max_seconds is skipped, not cropped
    _write_wav(audio_dir / "long.wav", np.zeros(SAMPLE_RATE * 3, dtype=np.float32))
    train_records.append({"audio": "long.wav", "text": "很長的句子"})

    train_manifest = tmp_path / "train.json"
    val_manifest = tmp_path / "val.json"
    train_manifest.write_text(json.dumps(train_records, ensure_ascii=False), encoding="utf-8")
    val_manifest.write_text(json.dumps(val_records, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "runs"
    model, units, history = train(
        train_manifest=train_manifest, val_manifest=val_manifest, audio_root=audio_dir,
        out_dir=out_dir, epochs=2, batch_size=4, lr=1e-3, patience=5,
        max_seconds=2.0, hidden_size=32, num_layers=1, dropout=0.1, weight_decay=1e-4, device="cpu",
    )

    assert set(units) == {"ni", "hao", "xie", "zai", "jian"}   # toneless syllables, not characters
    assert len(history) == 2
    assert (out_dir / "best_model.pt").exists()
    assert json.loads((out_dir / "units.json").read_text(encoding="utf-8")) == units
    assert json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["kind"] == "syllable_ctc"
    assert all(h["val_ser"] >= 0.0 for h in history)

    result = recognize(audio_dir / "train_0_0.wav", out_dir=out_dir)
    assert isinstance(result, str) and "尚未訓練" not in result

    live_result = recognize_waveform(_make_tone(TEXTS[0]), out_dir=out_dir, lm_dir=tmp_path / "no_lm")
    assert isinstance(live_result, str)


def test_recognize_without_checkpoint_returns_placeholder(tmp_path):
    message = recognize_waveform(np.zeros(SAMPLE_RATE, dtype=np.float32), out_dir=tmp_path / "no_checkpoint_here")
    assert "尚未訓練" in message


def test_remove_fillers_strips_standalone_chinese_interjections():
    assert remove_fillers("嗯我覺得啊這樣可以") == "我覺得這樣可以"
    assert remove_fillers("呃就是那個東西") == "就是那個東西"


def test_remove_fillers_strips_repeated_filler_runs():
    assert remove_fillers("嗯嗯嗯你說得對") == "你說得對"


def test_remove_fillers_strips_english_filler_words():
    assert remove_fillers("um I think uh this works") == "I think this works"


def test_remove_fillers_leaves_clean_text_unchanged():
    assert remove_fillers("我覺得這樣可以") == "我覺得這樣可以"
    assert remove_fillers("this works fine") == "this works fine"


def _log(rows):
    return np.log(np.array(rows, dtype=np.float64) + 1e-12)


def test_beam_search_sums_paths_that_greedy_misses():
    # greedy picks blank, blank (0.36), but "a" can be spelled three ways: 0.24 + 0.24 + 0.16 = 0.64
    beams = beam_search(_log([[0.6, 0.4], [0.6, 0.4]]))
    assert beams[0][0] == (1,)
    assert np.exp(beams[0][1]) == pytest.approx(0.64)


def test_beam_search_needs_a_blank_between_repeated_syllables():
    together = dict(beam_search(_log([[0.0, 1.0], [0.0, 1.0]])))
    assert max(together, key=together.get) == (1,)
    apart = dict(beam_search(_log([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])))
    assert max(apart, key=apart.get) == (1, 1)


def test_language_model_settles_a_near_tie():
    class LM:
        def decode_scored(self, sylls):
            return "/".join(sylls), {"ni hao": -1.0}.get(" ".join(sylls), -20.0)
    # the sound slightly prefers "li hao", the language model knows "ni hao"
    log_probs = _log([[0.0, 0.45, 0.55, 0.0], [0.05, 0.0, 0.0, 0.95]])
    assert lm_decode(log_probs, {1: "ni", 2: "li", 3: "hao"}, LM())[1] == ["ni", "hao"]


def test_trim_silence_keeps_the_sentence_only():
    speech = _make_tone("你好")
    room = add_noise(np.zeros(SAMPLE_RATE * 2, dtype=np.float32) + 1e-4, snr_db=0, seed=1)
    clip = np.concatenate([room, speech, room])
    assert len(speech) <= len(trim_silence(clip)) <= len(speech) + 0.5 * SAMPLE_RATE
    assert trim_silence(np.zeros(SAMPLE_RATE, dtype=np.float32)).size == 0
    assert trim_silence(np.zeros(3, dtype=np.float32)).size == 0


def test_add_noise_has_the_requested_level():
    tone = _make_tone("你好")
    noise = add_noise(tone, snr_db=10, color=1.0, seed=0) - tone
    assert 10 * np.log10(np.mean(tone ** 2) / np.mean(noise ** 2)) == pytest.approx(10, abs=0.1)


@pytest.fixture
def tiny_model(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(_make_manifest(tmp_path, "t", repeats=2)), encoding="utf-8")
    args = dict(train_manifest=manifest, val_manifest=manifest, audio_root=None, out_dir=tmp_path / "runs",
                batch_size=4, hidden_size=16, num_layers=1, device="cpu")
    return args


def test_unusable_recordings_give_empty_text_not_a_crash(tiny_model):
    train(epochs=1, **tiny_model)
    for bad in ([], [0.0] * 50, np.zeros(SAMPLE_RATE), np.full(SAMPLE_RATE, np.nan), np.full(SAMPLE_RATE, 0.5)):
        assert recognize_waveform(np.array(bad, dtype=np.float32), out_dir=tiny_model["out_dir"]) == ""


def test_interrupted_training_resumes(tiny_model, monkeypatch):
    # stop after the first of three epochs the way a crash would
    real, saves = stt.EarlyStopper.step, []

    def crash_in_second_epoch(self, *a):
        saves.append(1)
        if len(saves) == 2:
            raise KeyboardInterrupt
        return real(self, *a)
    monkeypatch.setattr(stt.EarlyStopper, "step", crash_in_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        train(epochs=3, schedule="onecycle", **tiny_model)
    assert (tiny_model["out_dir"] / "best_model.pt").exists()          # usable even now
    monkeypatch.setattr(stt.EarlyStopper, "step", real)
    _, _, history = train(epochs=3, schedule="onecycle", resume=True, **tiny_model)
    assert [h["epoch"] for h in history] == [1, 2, 3]


def test_load_waveform_accepts_an_uploaded_file(tmp_path):
    _write_wav(tmp_path / "a.wav", _make_tone("你好"))
    from_path = load_waveform(tmp_path / "a.wav")
    np.testing.assert_array_equal(load_waveform(io.BytesIO((tmp_path / "a.wav").read_bytes())), from_path)


def test_second_model_outvotes_a_mishearing():
    """Unit 1 is right. The first model slightly prefers 2, the second 3."""
    first = np.log(np.array([[0.02, 0.44, 0.49, 0.05], [0.94, 0.02, 0.02, 0.02]], dtype=np.float32))
    second = np.log(np.array([[0.94, 0.02, 0.02, 0.02], [0.02, 0.44, 0.05, 0.49]], dtype=np.float32))
    assert beam_search(first)[0][0] == (2,) and beam_search(second)[0][0] == (3,)
    assert max(pooled_beams(first, second), key=lambda b: b[1])[0] == (1,)


def test_second_checkpoint_is_used_when_present(tiny_model, monkeypatch):
    import shutil
    train(epochs=1, **tiny_model)
    out_dir = tiny_model["out_dir"]
    second = out_dir / stt.SECOND_MODEL
    second.mkdir(exist_ok=True)
    for name in ("best_model.pt", "units.json", "config.json"):
        shutil.copy(out_dir / name, second / name)
    heard, original = [], stt.lm_decode
    monkeypatch.setattr(stt, "MIN_CONFIDENCE", 0.0)
    monkeypatch.setattr(stt, "lm_decode", lambda *a, second=None, **k: heard.append(second is not None) or original(*a, second=second, **k))
    recognize_waveform(_make_tone("你好"), out_dir)
    assert heard == [True]


def test_gpu_load_rests_between_steps(tiny_model, monkeypatch):
    rests = []
    monkeypatch.setattr(stt.time, "sleep", rests.append)
    train(epochs=1, gpu_load=0.5, **tiny_model)
    assert rests and all(r > 0 for r in rests)
    with pytest.raises(ValueError):
        train(epochs=1, gpu_load=0, **tiny_model)


def test_resuming_a_run_that_tracked_the_loss(tiny_model):
    train(epochs=2, **tiny_model)
    path = tiny_model["out_dir"] / "training_state.pt"
    state = stt.torch.load(path)
    del state["best_ser"]
    state["best_loss"], state["bad_epochs"] = -1.0, 7          # a loss nothing could beat if it were compared with SER
    for h, loss, ser in zip(state["history"], (1.0, 2.0), (5.0, 0.1)):
        h.update(val_loss=loss, val_ser=ser)
    stt.torch.save(state, path)
    train(epochs=3, resume=True, **tiny_model)
    state = stt.torch.load(path)
    assert state["best_ser"] == state["history"][-1]["val_ser"] < 5.0 and state["bad_epochs"] == 0
