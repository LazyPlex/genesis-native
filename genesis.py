"""Genesis Native: randomly initialized decoder-only language model."""
import argparse
import math
import hashlib
import json
import time
import os
import struct
from tokenizer import BPETokenizer
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class ByteTokenizer:
    # Reversible UTF-8 bytes; 256 byte IDs plus BOS/EOS.
    vocab_size = 258
    bos, eos = 256, 257

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, tokens):
        return bytes(t for t in tokens if 0 <= t < 256).decode("utf-8", errors="replace")

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, c))
        return x + self.ff(self.norm2(x))

class Genesis(nn.Module):
    def __init__(self, context=128, width=128, heads=4, layers=4, vocab_size=258):
        super().__init__()
        if min(context, width, heads, layers) < 1 or width % heads or vocab_size < 258:
            raise ValueError("Invalid architecture")
        self.config = dict(context=context, width=width, heads=heads, layers=layers, vocab_size=vocab_size)
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.apply(self._init)
        self.head.weight = self.tokens.weight

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        t = ids.shape[1]
        if not 0 < t <= self.config["context"]:
            raise ValueError("Input exceeds context or is empty")
        x = self.tokens(ids) + self.positions(torch.arange(t, device=ids.device))
        return self.head(self.norm(self.blocks(x)))

    @torch.no_grad()
    def generate(self, ids, count=100, temperature=0.8, top_k=40):
        if temperature <= 0 or top_k < 1:
            raise ValueError("temperature and top_k must be positive")
        self.eval()
        for _ in range(count):
            logits = self(ids[:, -self.config["context"]:])[:, -1] / temperature
            values, indices = torch.topk(logits, min(top_k, logits.shape[-1]))
            chosen = torch.multinomial(values.softmax(dim=-1), 1)
            token = indices.gather(-1, chosen)
            ids = torch.cat((ids, token), dim=1)
            if ids.shape[0] == 1 and token.item() == ByteTokenizer.eos:
                break
        return ids

def batch(data, context, size, device, rng):
    starts = torch.randint(len(data) - context, (size,), generator=rng)
    offsets = starts[:, None] + torch.arange(context + 1)[None, :]
    sequence = data[offsets].to(device)
    return sequence[:, :-1], sequence[:, 1:]

@torch.no_grad()
def evaluate(model, data, size, device, seed, batches=8):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(batches):
        x, y = batch(data, model.config["context"], size, device, rng)
        losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    return sum(losses) / len(losses)

def fingerprint(ids):
    return hashlib.sha256(b''.join(struct.pack('<I', i) for i in ids)).hexdigest()

def save_checkpoint(path, payload):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out)

def train(args):
    if min(args.steps, args.batch, args.context, args.eval_every, args.save_every) < 1:
        raise ValueError("Training settings must be positive")
    torch.manual_seed(args.seed)
    tok = BPETokenizer.from_spec(json.loads(Path(args.tokenizer).read_text(encoding="utf-8"))) if getattr(args, "tokenizer", None) else ByteTokenizer()
    tokenizer_spec = tok.spec() if isinstance(tok, BPETokenizer) else {"kind": "byte"}
    # Separate files preferred; fallback is a contiguous 90/10 split.
    raw = Path(args.data).read_text(encoding="utf-8")
    if args.validation:
        train_ids = tok.encode(raw)
        val_ids = tok.encode(Path(args.validation).read_text(encoding="utf-8"))
    else:
        ids = tok.encode(raw)
        cut = int(len(ids) * 0.9)
        train_ids, val_ids = ids[:cut], ids[cut:]
    train_data, val_data = (torch.tensor(x, dtype=torch.long) for x in (train_ids, val_ids))
    if min(len(train_data), len(val_data)) <= args.context:
        raise ValueError("Both datasets need more tokens than context")
    device = torch.device(args.device)
    model = Genesis(args.context, args.width, args.heads, args.layers, tok.vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed)
    signature = dict(train=fingerprint(train_ids), validation=fingerprint(val_ids),
                     batch=args.batch, seed=args.seed, lr=args.lr, tokenizer=tokenizer_spec)
    start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt.get("signature") != signature or ckpt["config"] != model.config:
            raise ValueError("Checkpoint architecture, dataset or training settings differ")
        model.load_state_dict(ckpt["weights"])
        opt.load_state_dict(ckpt["optimizer"])
        rng.set_state(ckpt["batch_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        start = ckpt["step"]
    if start >= args.steps:
        raise ValueError("--steps must exceed checkpoint step")
    started = time.monotonic()
    initial = evaluate(model, val_data, args.batch, device, args.seed + 1)
    print(json.dumps({"step": start, "val_loss": initial, "event": "baseline"}), flush=True)
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    for step in range(start + 1, args.steps + 1):
        model.train()
        x, y = batch(train_data, args.context, args.batch, device, rng)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, val_data, args.batch, device, args.seed + 1)
            metrics = {"step": step, "train_loss": loss.item(), "val_loss": val,
                       "perplexity": math.exp(min(val, 80)), "tokens_seen": step * args.batch * args.context,
                       "session_seconds": time.monotonic() - started}
            print(json.dumps(metrics), flush=True)
            if args.metrics:
                path = Path(args.metrics)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(metrics) + "\n")
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.output, {"config": model.config, "weights": model.state_dict(),
                "optimizer": opt.state_dict(), "batch_rng": rng.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "signature": signature, "tokenizer": tokenizer_spec, "step": step})
    print("saved:", args.output)


def sample(args):
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    spec = ckpt.get("tokenizer", {"kind": "byte"})
    tok = BPETokenizer.from_spec(spec) if spec["kind"] == "bpe" else ByteTokenizer()
    model = Genesis(**ckpt["config"]).to(args.device)
    model.load_state_dict(ckpt["weights"])
    ids = torch.tensor([tok.encode(args.prompt) or [tok.bos]], device=args.device)
    result = model.generate(ids, args.tokens, args.temperature, args.top_k)
    print(tok.decode(result[0].tolist()))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--validation")
    p.add_argument("--output", default="checkpoints/genesis.pt")
    p.add_argument("--resume")
    p.add_argument("--tokenizer", help="Optional BPE tokenizer JSON trained only on training data")
    p.add_argument("--metrics")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--device", default="cpu")
    for name, default in [("context",128),("width",128),("heads",4),("layers",4),("steps",200),("batch",8),("seed",42),("eval-every",50)]:
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=3e-4)
    p = sub.add_parser("sample")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    (train if args.command == "train" else sample)(args)

if __name__ == "__main__":
    main()
