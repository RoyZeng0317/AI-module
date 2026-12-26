"""commonvoice_tw_import.py: the split must not leak speakers or sentences."""

import io

import numpy as np
import pytest

from commonvoice_tw_import import _sentence_key, import_parquet, split_records


def _records(n_speakers=40, per=30, sentences=300):
    rng = np.random.default_rng(0)
    return [{"audio": f"clips/{s}_{i}.wav", "speaker": f"s{s}", "text": f"句子{rng.integers(sentences)}。"}
            for s in range(n_speakers) for i in range(per)]


def test_no_speaker_or_sentence_is_shared():
    splits = split_records(_records(), n_val=40, n_test=40, per_speaker=10)
    assert all(len(splits[s]) >= 40 for s in ("val", "test")) and splits["train"]
    for key in (lambda r: r["speaker"], lambda r: _sentence_key(r["text"])):
        seen = {name: {key(r) for r in rows} for name, rows in splits.items()}
        assert not seen["train"] & seen["val"] and not seen["train"] & seen["test"] and not seen["val"] & seen["test"]
    assert split_records(_records(), n_val=40, n_test=40, per_speaker=10) == splits


def test_punctuation_does_not_make_a_new_sentence():
    assert _sentence_key("你好，嗎？") == _sentence_key("你好嗎")


def test_import_writes_16k_wavs_and_skips_damaged_or_mismatched_clips(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    sf = pytest.importorskip("soundfile")
    from speech_to_text import load_waveform

    rows = []
    for i in range(12):
        audio = io.BytesIO()
        sf.write(audio, np.zeros(32000, dtype=np.float32), 32000, format="WAV")
        rows.append({"audio": {"bytes": b"broken" if i == 0 else audio.getvalue()}, "path": f"c{i}.mp3",
                     "sentence": f"第{i}句", "client_id": f"p{i}", "duration_ms": 99000 if i == 1 else 1000,
                     "alignment_score": 0.1 if i == 2 else None})
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "x.parquet")
    splits = import_parquet([tmp_path / "x.parquet"], tmp_path / "out", workers=1, n_val=2, n_test=2)
    names = {r["audio"] for rows_ in splits.values() for r in rows_}
    assert names == {f"clips/c{i}.wav" for i in range(3, 12)}
    assert len(load_waveform(tmp_path / "out" / "clips" / "c5.wav")) == 16000
