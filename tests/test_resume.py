import argparse
import tempfile
import unittest
from pathlib import Path
import torch
from genesis import train

class TestResume(unittest.TestCase):
    def test_resume_matches_uninterrupted_cpu(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, val = root / "train.txt", root / "val.txt"
            data.write_text("a small training corpus. " * 20, encoding="utf-8")
            val.write_text("an independent test phrase. " * 10, encoding="utf-8")
            def run(name, steps, resume=None):
                out = root / name
                train(argparse.Namespace(data=str(data), validation=str(val), output=str(out),
                      device="cpu", context=8, width=16, heads=2, layers=1, steps=steps,
                      batch=2, seed=123, eval_every=2, save_every=2, lr=0.001,
                      resume=str(resume) if resume else None, metrics=None))
                return out
            full = run("full.pt", 4)
            split = run("split.pt", 2)
            resumed = run("resumed.pt", 4, split)
            a = torch.load(full, weights_only=True)
            b = torch.load(resumed, weights_only=True)
            for key in a["weights"]:
                torch.testing.assert_close(a["weights"][key], b["weights"][key], rtol=0, atol=0)
