"""LoRA 管線 smoke test：只驗證機制正確（初始等價、只訓練 adapter、合併後輸出一致、
存取 adapter、能被 transformer_chat.reply 載入），不代表回覆品質。"""

import json

import torch

from lora import (
    LoRALinear, apply_lora, finetune_lora, load_adapter, lora_state_dict, merge_adapter_to_checkpoint,
    merge_lora, _load_base,
)
from transformer_chat import GPT, pretrain, reply

_KW = dict(batch_size=4, block_size=24, n_layer=2, n_embd=16, n_head=2, vocab_size=80)


def _pairs():
    return [{"prompt": "hello", "reply": "hi there"}, {"prompt": "bye", "reply": "goodbye"},
            {"prompt": "name", "reply": "i am sinco"}, {"prompt": "how are you", "reply": "fine"}] * 5


def _tiny():
    torch.manual_seed(0)
    return GPT(80, 24, 2, 16, 2, 0.0).eval()


def test_lora_starts_identical_and_freezes_base():
    model = _tiny()
    x = torch.randint(1, 80, (2, 10))
    before, _ = model(x)
    names = apply_lora(model, r=4)
    model.eval()
    after, _ = model(x)
    assert len(names) == 8  # 2 層 x (qkv, proj, net.0, net.2)
    assert torch.allclose(before, after, atol=1e-6)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)


def test_merge_matches_unmerged_output():
    model = _tiny()
    apply_lora(model, r=4)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            torch.nn.init.normal_(m.lora_B, std=0.1)
    x = torch.randint(1, 80, (2, 10))
    model.eval()
    unmerged, _ = model(x)
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    merged, _ = model(x)
    assert torch.allclose(unmerged, merged, atol=1e-5)


def test_adapter_roundtrip(tmp_path):
    from lora import save_adapter
    a = _tiny()
    apply_lora(a, r=4, alpha=8)
    for m in a.modules():
        if isinstance(m, LoRALinear):
            torch.nn.init.normal_(m.lora_B, std=0.1)
    save_adapter(a, tmp_path, 4, 8, ("attn.qkv", "attn.proj", "mlp.net.0", "mlp.net.2"))
    assert all("lora_" in k for k in lora_state_dict(a))

    b = _tiny()  # 同 seed => 相同底模
    load_adapter(b, tmp_path)
    x = torch.randint(1, 80, (2, 10))
    a.eval(), b.eval()
    assert torch.allclose(a(x)[0], b(x)[0], atol=1e-6)


def test_finetune_lora_end_to_end(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("sinco 是一個從零打造的聊天模型。hello world, sinco is small. " * 20, encoding="utf-8")
    pre = tmp_path / "pre"
    pretrain(corpus, out_dir=pre, epochs=1, device="cpu", gpu_mem_fraction=None, **_KW)
    data = tmp_path / "pairs.json"
    data.write_text(json.dumps(_pairs()), encoding="utf-8")

    out = tmp_path / "lora"
    base_before = torch.load(pre / "model.pt")
    finetune_lora(data, pre, out, epochs=2, batch_size=4, rank=4, device="cpu", gpu_mem_fraction=None)

    assert (out / "lora_adapter.pt").is_file() and (out / "lora_config.json").is_file()
    assert (out / "model.pt").is_file() and (out / "config.json").is_file()
    # 底模檔案沒被動到
    base_after = torch.load(pre / "model.pt")
    assert all(torch.equal(base_before[k], base_after[k]) for k in base_before)
    # 合併後 checkpoint 能被既有推論路徑載入
    assert isinstance(reply("hello", out_dir=out, max_new_tokens=5, device="cpu"), str)

    # 事後 merge 與訓練時 merge 的權重一致
    merged = merge_adapter_to_checkpoint(pre, out, tmp_path / "merged", device="cpu")
    a, b = torch.load(out / "model.pt"), torch.load(merged / "model.pt")
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
