"""Small deterministic byte-pair tokenizer; no pretrained tokenizer assets."""
import argparse
from collections import Counter
import json
from pathlib import Path

def merge_pair(ids, pair, new):
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i+1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

class BPETokenizer:
    bos, eos = 256, 257

    def __init__(self, merges=()):
        self.merges = [tuple(p) for p in merges]
        self.pieces = {i: bytes([i]) for i in range(256)}
        for i, pair in enumerate(self.merges, 258):
            if len(pair) != 2 or any(t not in self.pieces for t in pair):
                raise ValueError("Invalid merge order or special token in merge")
            self.pieces[i] = self.pieces[pair[0]] + self.pieces[pair[1]]
        self.vocab_size = 258 + len(self.merges)

    @classmethod
    def fit(cls, text, vocab_size=512):
        if not 258 <= vocab_size <= 8192:
            raise ValueError("Prototype supports vocabulary sizes from 258 to 8192")
        ids = list(text.encode("utf-8"))
        merges = []
        for new in range(258, vocab_size):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, freq = min(counts.items(), key=lambda x: (-x[1], x[0]))
            if freq < 2:
                break
            merges.append(pair)
            ids = merge_pair(ids, pair, new)
        return cls(merges)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for new, pair in enumerate(self.merges, 258):
            ids = merge_pair(ids, pair, new)
        return ids

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids if i not in (self.bos, self.eos)).decode("utf-8", errors="replace")

    def spec(self):
        return {"kind": "bpe", "merges": [list(p) for p in self.merges]}

    @classmethod
    def from_spec(cls, spec):
        if spec.get("kind") != "bpe":
            raise ValueError("Invalid tokenizer specification")
        return cls(spec["merges"])

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--vocab-size", type=int, default=512)
    args = p.parse_args()
    text = Path(args.train).read_text(encoding="utf-8")
    tok = BPETokenizer.fit(text, args.vocab_size)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tok.spec()), encoding="utf-8")
    print(json.dumps({"vocab_size": tok.vocab_size, "training_bytes": len(text.encode("utf-8")), "training_tokens": len(tok.encode(text))}))
