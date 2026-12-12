import json
import tempfile
import unittest
from pathlib import Path
from prepare_data import prepare

class TestData(unittest.TestCase):
    def test_split_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "source.jsonl"
            docs = [{"text": t, "source": "original", "license": "CC0-1.0"} for t in ["alpha beta", "alpha   beta", "gamma delta", "epsilon"]]
            src.write_text("\n".join(map(json.dumps, docs)), encoding="utf-8")
            a = prepare(src, root / "a", {"CC0-1.0"})
            b = prepare(src, root / "b", {"CC0-1.0"})
            self.assertEqual(a, b)
            self.assertEqual(a["duplicates_removed"], 1)
            self.assertTrue(a["splits"]["train"]["documents"])
            self.assertTrue(a["splits"]["validation"]["documents"])
            self.assertFalse({r["sha256"] for r in a["splits"]["train"]["documents"]} &
                             {r["sha256"] for r in a["splits"]["validation"]["documents"]})
            with self.assertRaises(ValueError):
                prepare(src, root / "bad", {"MIT"})
