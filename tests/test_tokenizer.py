import unittest
from tokenizer import BPETokenizer

class TestBPE(unittest.TestCase):
    def test_determinism_and_roundtrip(self):
        corpus = "hello hello hello नमस्ते नमस्ते " * 20
        a = BPETokenizer.fit(corpus, 300)
        b = BPETokenizer.fit(corpus, 300)
        self.assertEqual(a.spec(), b.spec())
        self.assertLess(len(a.encode(corpus)), len(corpus.encode("utf-8")))
        restored = BPETokenizer.from_spec(a.spec())
        for s in [corpus, "Unseen 🌍 text", "", "नमस्ते"]:
            self.assertEqual(restored.decode(restored.encode(s)), s)
