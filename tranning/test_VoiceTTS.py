"""合成音只驗證管線，不代表真實語種準確率。"""
import wave
import numpy as np
import pytest
from VoiceTTS import features, predict, train


def tone(path, hz):
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        samples = np.sin(2 * np.pi * hz * np.arange(1600) / 8000)
        wav.writeframes((samples * 16000).astype("<i2").tobytes())


def test_language_pipeline(tmp_path):
    model = tmp_path / "lang.pt"
    tone(tmp_path / "zh/a.wav", 220)
    with pytest.raises(ValueError, match="兩個"):
        train(tmp_path, model, 1)
    tone(tmp_path / "en/b.wav", 440)
    train(tmp_path, model, 1)
    tone(tmp_path / "new.wav", 330)
    assert predict(tmp_path / "new.wav", model) in {"zh", "en"}


def test_silence_and_missing_model(tmp_path):
    path = tmp_path / "silent.wav"
    tone(path, 0)
    with pytest.raises(ValueError, match="靜音"):
        features(path)
    with pytest.raises(FileNotFoundError, match="語種模型"):
        predict(path, tmp_path / "missing.pt")


def test_transfer(tmp_path):
    import json, torch
    from VoiceTTS import pretrain, classifier
    root, val = tmp_path / "train", tmp_path / "val"
    root.mkdir()
    tone(root / "zh/a.wav", 220)
    tone(val / "b.wav", 330)
    weights, model = tmp_path / "encoder.pt", tmp_path / "model.pt"
    with pytest.raises(ValueError, match="分開"):
        pretrain(val, val, weights, 1)
    pretrain(root / "zh", val, weights, 2)
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    history = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["val"] == min(row["val"] for row in history["epochs"])
    net = classifier(2, weights)
    for name, tensor in saved["encoder"].items():
        assert torch.equal(net.state_dict()[name], tensor)
    tone(root / "en/a.wav", 440)
    before = weights.read_bytes()
    train(root, model, 1, weights)
    assert weights.read_bytes() == before
    assert predict(val / "b.wav", model) in {"zh", "en"}
