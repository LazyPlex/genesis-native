"""Small original synthetic experiment; not evidence of general language ability."""
import argparse
import json
from pathlib import Path
import torch
from genesis import train

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="data/smoke")
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    # Different values and strings in each split; deliberately narrow grammar.
    def corpus(start, end):
        return "".join(f"Record {i}. Twice {i} equals {2*i}. The record is complete.\n" for i in range(start, end))
    training, validation = root / "train.txt", root / "validation.txt"
    training.write_text(corpus(1, 200), encoding="utf-8")
    validation.write_text(corpus(200, 230), encoding="utf-8")
    metrics = root / "metrics.jsonl"
    if metrics.exists():
        raise FileExistsError("Choose a new output directory to avoid mixing runs")
    train(argparse.Namespace(data=str(training), validation=str(validation), output=str(root / "genesis.pt"),
          device="cpu", context=64, width=64, heads=4, layers=2, steps=args.steps,
          batch=8, seed=42, eval_every=max(1,args.steps//5), save_every=max(1,args.steps//5),
          lr=0.001, resume=None, metrics=str(metrics)))
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    print(json.dumps({"scope":"synthetic next-byte prediction only", "final":rows[-1]}, indent=2))

if __name__ == "__main__":
    main()
