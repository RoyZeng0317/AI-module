"""Common Voice 25 zh-TW (Taiwan accent, CC0) parquet files -> WAV clips +
train/val/test manifests for speech_to_text.py.

Source: https://huggingface.co/datasets/JacobLinCool/common_voice_25_zh-TW_taiwan_accent
80,556 validated clips / 1,736 speakers, about ten times the ~7,400 clips the
2026-12 pilots were trained on. Only recordings and transcripts are used, no
pretrained model (Rule 06).

The split is what makes the reported error rate honest. Common Voice has many
people reading the SAME sentence, so a random split lets the model memorise
sentences it is later tested on. Here val and test use speakers AND sentences
that never occur in train:

  1. whole speakers are assigned to val / test (at most --per-speaker clips
     each, so one prolific reader cannot dominate the score);
  2. every train clip whose sentence also occurs in val or test is dropped.

Usage:
    # download data/validated-0000{0..4}-of-00005.parquet (about 1.9 GB) first
    python commonvoice_tw_import.py --parquet cv/validated-*.parquet --out-dir commonvoice_tw
    python speech_to_text.py --train-manifest commonvoice_tw/train.json --val-manifest commonvoice_tw/val.json
"""

import argparse
import glob
import hashlib
import io
import json
import random
import re
import wave
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
COLUMNS = ["path", "sentence", "client_id", "duration_ms", "alignment_score"]


def _sentence_key(text: str) -> str:
    """Same words with different punctuation/spacing count as one sentence."""
    return re.sub(r"[\W_]+", "", text)


def split_records(records: list[dict], n_val: int = 1000, n_test: int = 1000, per_speaker: int = 25,
                  seed: int = 42) -> dict[str, list[dict]]:
    """Speaker- and sentence-disjoint train/val/test (see module docstring)."""
    by_speaker = defaultdict(list)
    for r in records:
        by_speaker[r["speaker"]].append(r)
    rng = random.Random(seed)
    speakers = sorted(by_speaker)
    rng.shuffle(speakers)
    out = {"train": [], "val": [], "test": []}
    held_out: dict[str, str] = {}                  # sentence -> the split that owns it
    for speaker in speakers:
        clips = by_speaker[speaker]
        target = next((s for s, n in (("test", n_test), ("val", n_val)) if len(out[s]) < n), "train")
        if target == "train":
            out["train"].extend(clips)
            continue
        fresh = [r for r in clips if held_out.get(_sentence_key(r["text"]), target) == target]
        for r in rng.sample(fresh, min(per_speaker, len(fresh))):
            held_out[_sentence_key(r["text"])] = target
            out[target].append(r)
    out["train"] = [r for r in out["train"] if _sentence_key(r["text"]) not in held_out]
    return out


def _write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def _convert_group(job: tuple[str, int, str, set]) -> list[str]:
    """Decode one parquet row group; returns the clip names written."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    parquet, group, clip_dir, wanted = job
    done = []
    table = pq.ParquetFile(parquet).read_row_group(group, columns=["path", "audio"])
    for row in table.to_pylist():
        name = Path(row["path"]).stem
        if name not in wanted:
            continue
        target = Path(clip_dir) / f"{name}.wav"
        if not target.exists():
            try:
                samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            except Exception as exc:                # one damaged clip must not stop the import
                print(f"skipped {name}: {exc}", flush=True)
                continue
            samples = samples.mean(axis=1)
            if rate != SAMPLE_RATE:
                g = int(np.gcd(rate, SAMPLE_RATE))
                samples = resample_poly(samples, SAMPLE_RATE // g, rate // g)
            _write_wav(target, samples)
        done.append(name)
    return done


def import_parquet(parquets: list[Path], out_dir: Path, max_seconds: float = 12.0, min_alignment: float = 0.5,
                   workers: int = 4, **split_args) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    records = []
    for p in parquets:
        for r in pq.read_table(p, columns=COLUMNS).to_pylist():
            score = r["alignment_score"]
            if r["duration_ms"] > max_seconds * 1000 or (score is not None and score < min_alignment):
                continue                            # too long, or the reader said something else
            records.append({"audio": f"clips/{Path(r['path']).stem}.wav", "text": r["sentence"].strip(),
                            "speaker": hashlib.sha1(r["client_id"].encode()).hexdigest()[:12]})
    splits = split_records(records, **split_args)
    clip_dir = Path(out_dir) / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    wanted = {Path(r["audio"]).stem for s in splits.values() for r in s}
    jobs = [(str(p), g, str(clip_dir), wanted) for p in parquets for g in range(pq.ParquetFile(p).num_row_groups)]
    written = set()
    with ProcessPoolExecutor(workers) as pool:
        for names in pool.map(_convert_group, jobs):
            written.update(names)
    for name, rows in splits.items():
        splits[name] = rows = [r for r in rows if Path(r["audio"]).stem in written]
        (Path(out_dir) / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}: {len(rows)} clips, {len({r['speaker'] for r in rows})} speakers, "
              f"{len({_sentence_key(r['text']) for r in rows})} different sentences")
    return splits


def main():
    ap = argparse.ArgumentParser(description="Common Voice zh-TW parquet -> WAV + speaker/sentence-disjoint manifests")
    ap.add_argument("--parquet", nargs="+", required=True, help="parquet files (wildcards are expanded)")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "commonvoice_tw")
    ap.add_argument("--max-seconds", type=float, default=12.0)
    ap.add_argument("--min-alignment", type=float, default=0.5, help="drop clips whose audio does not match the text")
    ap.add_argument("--per-speaker", type=int, default=25, help="most val/test clips taken from one speaker")
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    # PowerShell does not expand wildcards itself
    files = sorted({Path(f) for pattern in args.parquet for f in glob.glob(pattern)})
    if not files:
        ap.error("no parquet file matches --parquet")
    import_parquet(files, args.out_dir, args.max_seconds, args.min_alignment, args.workers,
                   per_speaker=args.per_speaker, n_val=args.n_val, n_test=args.n_test)


if __name__ == "__main__":
    main()
