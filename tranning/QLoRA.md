# QLoRA

`qlora.py` 微調本專案自建 GPT：Transformer block 的 Linear 權重以 bitsandbytes NF4 4-bit 儲存，啟用 double quantization，底模保持凍結，只訓練 LoRA adapter。它不下載或呼叫外部 AI 模型/API。

## 環境需求

- NVIDIA CUDA GPU；目前不支援 CPU 訓練。
- 目前 Python 環境需安裝 CUDA 版 PyTorch 與相容的 bitsandbytes。你的 `yolo_track` 目前是 `torch 2.14.0+cpu`，Windows RTX 4060 可改裝官方 CUDA 13.2 wheel：

```powershell
python -m pip install --upgrade torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install bitsandbytes
```

bitsandbytes 的安裝支援會依 Windows 版本、PyTorch 與 CUDA 組合而異；請先查看[官方安裝說明](https://huggingface.co/docs/bitsandbytes/installation)。

## 訓練

```powershell
python tranning/qlora.py train --data data/pairs.json --pretrain-dir tranning/gpt_pretrain_runs --out-dir tranning/gpt_qlora_runs --epochs 30
```

訓練會沿用 LoRA 的 Windows RAM 程序保護，並將 CUDA VRAM 配置上限固定在 50%。預設 batch size 為 2。

輸出目錄包含 `qlora_adapter.pt`、`qlora_config.json` 與 `history.json`。Adapter 需搭配原本的底模目錄使用。

## 對話

```powershell
python tranning/qlora.py chat --pretrain-dir tranning/gpt_pretrain_runs --adapter-dir tranning/gpt_qlora_runs
```
