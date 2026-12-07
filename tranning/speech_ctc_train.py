"""Train a local character CTC speech recognizer from Common Voice manifests."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import speech_ctc_pilot as ctc  # noqa: E402
import speech_to_text as stt  # noqa: E402
from OCR import BLANK, CRNN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(__file__).resolve().parent / "speech_scratch_runs" / "cv_full_20261205"


def run(args):
    out = ctc.safe_path(args.out_dir)
    if out.exists():
        raise ctc.PilotError(f"output directory already exists: {out}")
    train_path, val_path = ctc.safe_path(args.train_manifest, True), ctc.safe_path(args.val_manifest, True)
    root = ctc.safe_path(args.audio_root or train_path.parent, True)
    records = ctc.load_manifest(train_path)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    test_count = max(1, round(len(records) * args.test_fraction))
    test_records, train_records = records[:test_count], records[test_count:]

    charset = {char: i + 1 for i, char in enumerate(sorted({c for row in train_records for c in row["text"]}))}
    idx_to_char = {i: c for c, i in charset.items()}
    train, train_ex, _ = ctc.prepare(train_records, root, charset, args.max_audio_seconds, "train", "reject")
    val, val_ex, val_unknown = ctc.prepare(ctc.load_manifest(val_path), root, charset,
                                           args.max_audio_seconds, "validation", "score_only")
    test, test_ex, test_unknown = ctc.prepare(test_records, root, charset, args.max_audio_seconds,
                                              "test", "score_only")
    if not train or not val or not test:
        raise ctc.PilotError("train, validation and test splits must each contain usable clips")

    out.mkdir(parents=True)
    for name, rows in (("train.json", train), ("test.json", test)):
        (out / name).write_text(json.dumps([{"audio": r["audio"], "text": r["text"]} for r in rows],
                                           ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "charset.json").write_text(json.dumps(charset, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"hidden_size": args.hidden_size, "max_frames": 200,
                                                 "variable_length": True}, indent=2), encoding="utf-8")
    data = {"seed": args.seed, "test_fraction": args.test_fraction,
            "train": len(train), "validation": len(val), "test": len(test),
            "excluded": {"train": train_ex, "validation": val_ex, "test": test_ex},
            "unknown_validation_chars": val_unknown, "unknown_test_chars": test_unknown,
            "manifest_sha256": {"train": ctc.sha256(train_path), "validation": ctc.sha256(val_path)},
            "note": "clip-level split; Common Voice manifests have no speaker_id"}
    ctc.write_json(out / "data_manifest.json", data)
    log_path = out / "train.log"
    start, updates, best_loss, stale, history = time.monotonic(), 0, float("inf"), 0, []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85)
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    model = CRNN(len(charset) + 1, stt.FREQ_BINS, args.hidden_size, args.dropout).to(device)
    loss_fn = nn.CTCLoss(blank=BLANK, reduction="sum", zero_infinity=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    def log(message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    status = {"status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "config": config, "splits": data, "device": device, "updates": 0}
    ctc.write_json(out / "status.json", status)
    log(f"device={device}, train={len(train)}, validation={len(val)}, held_out_test={len(test)}")

    def evaluate(items):
        return ctc.evaluate(model, items, device, loss_fn, idx_to_char, args.batch_size)

    stop_reason = "max_epochs"
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            rng.shuffle(train)
            train_loss, chars = 0.0, 0
            for batch in ctc.batches(train, args.batch_size, False):
                if updates >= args.max_updates or time.monotonic() - start >= args.max_seconds:
                    stop_reason = "max_updates" if updates >= args.max_updates else "max_seconds"
                    break
                batch = [dict(item, spec=stt._spec_augment(item["spec"])) for item in batch]
                optimizer.zero_grad(set_to_none=True)
                loss, n, _, _ = ctc.ctc_sum(model, batch, device, loss_fn)
                loss = loss / n
                if not torch.isfinite(loss):
                    raise ctc.StopTraining(f"non-finite loss at update {updates + 1}")
                loss.backward()
                grad = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(grad):
                    raise ctc.StopTraining(f"non-finite gradient at update {updates + 1}")
                optimizer.step()
                updates += 1
                train_loss += loss.item() * n
                chars += n

            val_loss, val_cer, _ = evaluate(val)
            scheduler.step(val_loss)
            entry = {"epoch": epoch, "updates": updates, "train_loss": train_loss / max(1, chars),
                     "val_loss": val_loss, "val_cer": val_cer, "seconds": round(time.monotonic() - start, 1)}
            history.append(entry)
            ctc.write_json(out / "history.json", history)
            log(str(entry))
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
                torch.save(model.state_dict(), out / "best_model.pt")
            else:
                stale += 1
            if stale >= args.patience:
                stop_reason = "early_stopping"
                break
            if updates >= args.max_updates or time.monotonic() - start >= args.max_seconds:
                stop_reason = "max_updates" if updates >= args.max_updates else "max_seconds"
                break

        if not (out / "best_model.pt").exists():
            raise ctc.StopTraining("no finite validation checkpoint was produced")
        model.load_state_dict(torch.load(out / "best_model.pt", map_location=device, weights_only=True))
        test_loss, test_cer, outputs = evaluate(test)
        ctc.write_json(out / "test_results.json", {"test_loss": test_loss, "test_cer": test_cer,
                                                     "items": len(test), "outputs": outputs,
                                                     "note": "held-out clips; no speaker_id grouping available"})
        status.update(status="completed", stop_reason=stop_reason, updates=updates, epochs=len(history),
                      best_val_loss=best_loss, test_loss=test_loss, test_cer=test_cer,
                      train_seconds=round(time.monotonic() - start, 1))
    except Exception as exc:
        status.update(status="stopped" if isinstance(exc, ctc.StopTraining) else "failed",
                      reason=f"{type(exc).__name__}: {exc}", updates=updates)
        raise
    finally:
        if torch.cuda.is_available():
            status["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        status["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        ctc.write_json(out / "status.json", status)
    print(json.dumps({k: status.get(k) for k in ("status", "stop_reason", "updates", "test_cer", "test_loss")},
                     ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description="Train a from-scratch local CTC speech model")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--max-audio-seconds", type=float, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-updates", type=int, default=15000)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.test_fraction < 0.5 or not 1 <= args.max_seconds <= 1800:
        parser.error("test fraction must be between 0 and 0.5; training time is limited to 30 minutes")
    try:
        run(args)
    except (ctc.PilotError, ctc.StopTraining) as exc:
        parser.exit(2, f"training stopped: {exc}\n")


if __name__ == "__main__":
    main()
