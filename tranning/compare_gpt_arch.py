"""同一份語料、同樣的步數與參數量，比較 GPT-2 式（gpt2）與新式（modern）Transformer 的驗證損失。

兩個模型共用同一個 BPE 斷詞器、同一批訓練片段（同一個亂數種子），驗證用語料最後 10%（不重疊），
所以差別只來自架構。數字是 next-token cross-entropy（越低越好）與 perplexity。

    python tranning/compare_gpt_arch.py --corpus data/corpus_zh_starter.txt --chars 2000000 --steps 1500
    python tranning/compare_gpt_arch.py --corpus data/corpus_zh_starter.txt --device cuda --steps 3000 --n-embd 384 --n-layer 6

注意：只比「同樣步數下誰學得快」，不是完整訓練後的最終品質。
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from bpe_tokenizer import BPETokenizer
from transformer_chat import GPT


def batches(ids: torch.Tensor, block: int, batch: int, steps: int, seed: int):
    rng = random.Random(seed)
    for _ in range(steps):
        starts = [rng.randrange(0, len(ids) - block - 1) for _ in range(batch)]
        x = torch.stack([ids[s:s + block] for s in starts])
        y = torch.stack([ids[s + 1:s + block + 1] for s in starts])
        yield x, y


@torch.no_grad()
def val_loss(model, ids: torch.Tensor, block: int, device: str, limit: int = 64) -> float:
    model.eval()
    losses = []
    for i in range(0, min(len(ids) - block - 1, limit * block), block):
        x = ids[i:i + block][None].to(device)
        y = ids[i + 1:i + block + 1][None].to(device)
        losses.append(model(x, y)[1].item())
    model.train()
    return sum(losses) / len(losses)


def run(arch: str, vocab: int, train_ids, val_ids, args) -> dict:
    torch.manual_seed(args.seed)
    model = GPT(vocab, args.block, args.n_layer, args.n_embd, args.n_head, 0.0, arch=arch,
                n_kv_head=args.n_kv_head if arch == "modern" else None).to(args.device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    warmup = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    curve, start = [], time.monotonic()
    for step, (x, y) in enumerate(batches(train_ids, args.block, args.batch, args.steps, args.seed), 1):
        loss = model(x.to(args.device), y.to(args.device))[1]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            v = val_loss(model, val_ids, args.block, args.device)
            curve.append({"step": step, "train": round(loss.item(), 4), "val": round(v, 4)})
            print(f"[{arch}] step {step}  train={loss.item():.3f}  val={v:.3f}  ppl={math.exp(v):.1f}", flush=True)
    seconds = time.monotonic() - start
    # 產生速度：新式有 KV cache，每多一個字只算一個位置
    prompt = val_ids[:32][None].to(args.device)
    import transformer_model
    eos, transformer_model.EOS = transformer_model.EOS, -1      # 不讓 EOS 提早停，兩邊都剛好產生 64 個
    try:
        t = time.monotonic()
        model.generate(prompt, 64, top_k=None, top_p=None, repetition_penalty=1.0)
        gen = time.monotonic() - t
    finally:
        transformer_model.EOS = eos
    return {"arch": arch, "params": params, "final_val": curve[-1]["val"], "ppl": math.exp(curve[-1]["val"]),
            "train_seconds": round(seconds, 1), "generate_64_tokens_seconds": round(gen, 3), "curve": curve}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--chars", type=int, default=2_000_000, help="只用語料前面這麼多字（加快）")
    p.add_argument("--vocab-size", type=int, default=3000)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=192)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-kv-head", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    text = args.corpus.read_text(encoding="utf-8")[:args.chars]
    cut = int(len(text) * 0.9)
    tokenizer = BPETokenizer.train([text[:cut]], vocab_size=args.vocab_size)     # 斷詞器只看訓練那段
    train_ids = torch.tensor(tokenizer.encode(text[:cut]))
    val_ids = torch.tensor(tokenizer.encode(text[cut:]))
    print(f"訓練 {len(train_ids):,} 個 token、驗證 {len(val_ids):,} 個；隨機猜的損失 = {math.log(tokenizer.vocab_size):.2f}")
    results = [run(arch, tokenizer.vocab_size, train_ids, val_ids, args) for arch in ("gpt2", "modern")]
    for r in results:
        print(f"{r['arch']:7s} 參數 {r['params']:,}  驗證損失 {r['final_val']:.3f}（ppl {r['ppl']:.1f}）  "
              f"訓練 {r['train_seconds']}s  產生 64 字 {r['generate_64_tokens_seconds']}s")
    if args.json:
        args.json.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "results": results},
                                        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
