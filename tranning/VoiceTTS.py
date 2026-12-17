"""本機語種辨識。每段 16-bit PCM WAV 使用一種語言，取前 5 秒。
資料範例：data/languages/zh/a.wav、data/languages/en/b.wav。
python tranning/VoiceTTS.py --pretrain data/languages/zh --val data/languages_val/zh --epochs 20
python tranning/VoiceTTS.py --train data/languages --encoder tranning/language_runs/zh_encoder.pt
python tranning/VoiceTTS.py --predict sample.wav
"""
import argparse, json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from speech_to_text import SAMPLE_RATE, FREQ_BINS, load_waveform, waveform_to_spectrogram

DEFAULT_MODEL = Path(__file__).with_name("language_runs") / "model.pt"
DEFAULT_ENCODER = DEFAULT_MODEL.with_name("zh_encoder.pt")


def features(path):
    samples = load_waveform(path)[:5 * SAMPLE_RATE]
    if not samples.any():
        raise ValueError(f"{path} 為空或靜音")
    return waveform_to_spectrogram(samples)


def encoder():
    return nn.Sequential(
        nn.Conv1d(FREQ_BINS, 64, 5, padding=2), nn.ReLU(),
        nn.Conv1d(64, 64, 5, dilation=2, padding=4), nn.ReLU(),
    )


def pretrain(root, val, output, epochs):
    if root.resolve() == val.resolve() or epochs < 1:
        raise ValueError("訓練與驗證目錄須分開，epochs 必須為正整數")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    def batches(folder, shuffle):
        specs = [features(p) for p in sorted(folder.glob("*.wav"))]
        if not specs:
            raise ValueError(f"{folder} 沒有 WAV")
        size = 8 if len({s.shape for s in specs}) == 1 else 1
        return DataLoader(specs, batch_size=size, shuffle=shuffle)

    training, validation = batches(root, True), batches(val, False)
    net = nn.Sequential(encoder(), nn.Conv1d(64, 64, 5, padding=2),
                        nn.ReLU(), nn.Conv1d(64, FREQ_BINS, 5, padding=2)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

    def run(loader, update):
        net.train(update)
        total = 0
        with torch.set_grad_enabled(update):
            for batch in loader:
                x = batch.to(device)
                loss = nn.functional.mse_loss(net(x), x)
                if update:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += loss.item() * len(batch)
        return total / len(loader.dataset)

    output.parent.mkdir(parents=True, exist_ok=True)
    history = {"train_count": len(training.dataset), "val_count": len(validation.dataset),
               "device": device, "initial_val": run(validation, False), "epochs": []}
    best = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss, val_loss = run(training, True), run(validation, False)
        history["epochs"].append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"Epoch {epoch}/{epochs} train={train_loss:.7f} val={val_loss:.7f}")
        if val_loss < best:
            best = val_loss
            history["best_epoch"] = epoch
            torch.save({"encoder": net[0].state_dict(), "epoch": epoch, "val": best}, output)
    output.with_suffix(".json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def classifier(count, encoder_path=None):
    base = encoder()
    if encoder_path:
        checkpoint = torch.load(encoder_path, map_location="cpu", weights_only=True)
        base.load_state_dict(checkpoint["encoder"])
    # 維持既有分類權重的層編號。
    return nn.Sequential(*base, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, count))


def train(root: Path, model_path: Path, epochs: int, encoder_path=None):
    files = sorted(root.glob("*/*.wav"))
    labels = sorted({p.parent.name for p in files})
    if len(labels) < 2 or epochs < 1:
        raise ValueError("至少需要兩個含 WAV 的語種資料夾，且 epochs 必須為正整數")
    if encoder_path and encoder_path.resolve() == model_path.resolve():
        raise ValueError("分類模型不能覆寫預訓練權重")
    model = classifier(len(labels), encoder_path)
    optimizer = torch.optim.Adam([
        {"params": model[:4].parameters(), "lr": 0.0001 if encoder_path else 0.001},
        {"params": model[4:].parameters(), "lr": 0.001},
    ])
    # 逐檔載入，保留不同錄音長度。
    for epoch in range(epochs):
        total = 0
        for index in DataLoader(range(len(files)), shuffle=True, batch_size=None):
            path = files[index]
            target = torch.tensor([labels.index(path.parent.name)])
            loss = nn.functional.cross_entropy(model(features(path).unsqueeze(0)), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}/{epochs} loss={total / len(files):.4f}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"labels": labels, "weights": model.state_dict()}, model_path)


@torch.inference_mode()
def predict(path: Path, model_path: Path = DEFAULT_MODEL) -> str:
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到語種模型 {model_path}，請先用 --train 訓練")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    model = classifier(len(labels))
    model.load_state_dict(checkpoint["weights"])
    scores = model.eval()(features(path).unsqueeze(0))
    return labels[scores.argmax().item()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pretrain", type=Path, help="單一語種 WAV 目錄")
    parser.add_argument("--val", type=Path, help="獨立的預訓練驗證目錄")
    parser.add_argument("--encoder", type=Path, help="預訓練輸出或微調時載入的編碼器")
    action.add_argument("--train", type=Path, help="每個語種一個子資料夾")
    action.add_argument("--predict", type=Path, help="待辨識的 WAV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.pretrain:
        if not args.val:
            parser.error("--pretrain 需要 --val")
        pretrain(args.pretrain, args.val, args.encoder or DEFAULT_ENCODER, args.epochs)
    elif args.train:
        train(args.train, args.model, args.epochs, args.encoder)
    else:
        print(predict(args.predict, args.model))


if __name__ == "__main__":
    main()
