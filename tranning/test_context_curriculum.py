import hashlib, json
from pathlib import Path

import pytest

from context_curriculum import make_curriculum
from context_dialogues import make_dataset

ROOT = Path(__file__).resolve().parents[1]
# 正式模型的 tokenizer 不進版控；沒有它時用版控裡的同款測試版
TOKENIZER = next(p for p in (ROOT / "tranning/gpt_chat_runs", ROOT / "tranning/gpt_context_runs/pilot_v2")
                 if (p / "bpe_vocab.json").exists())


def test_curriculum_reproducible_and_preserves_source(tmp_path):
    source = ROOT / "data/context_dialogues/train.json"
    before = source.read_bytes()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    report = make_curriculum(source, a, TOKENIZER, count=12)
    make_curriculum(source, b, TOKENIZER, count=12)
    assert a.read_bytes() == b.read_bytes()
    assert source.read_bytes() == before
    assert report["output_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    rows = json.loads(a.read_text(encoding="utf-8"))
    assert len(rows) == len(json.loads(before)) + 12
    assert all(row["task"] == "span_copy" for row in rows[-12:])
    with pytest.raises(ValueError):
        make_curriculum(source, a, TOKENIZER, count=12)


def test_dataset_hash_is_actual_written_bytes(tmp_path):
    folder = tmp_path / "dataset"
    manifest = make_dataset(folder, tokenizer_dir=TOKENIZER)
    for name, entry in manifest["files"].items():
        assert entry["sha256"] == hashlib.sha256((folder / name).read_bytes()).hexdigest()
