import unittest
import torch
from genesis import Genesis, ByteTokenizer
from torch.nn import functional as F

class TestGenesis(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = Genesis(context=16, width=32, heads=4, layers=2)

    def test_tokenizer(self):
        s = "Hello, नमस्ते 🌍"
        t = ByteTokenizer()
        self.assertEqual(t.decode(t.encode(s)), s)

    def test_causality(self):
        a = torch.tensor([[1, 2, 3, 4]])
        b = torch.tensor([[1, 2, 8, 9]])
        torch.testing.assert_close(self.model(a)[:, :2], self.model(b)[:, :2])

    def test_training(self):
        x = torch.tensor([[1, 2, 3, 4]])
        y = torch.tensor([[2, 3, 4, 5]])
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.005)
        def loss():
            return F.cross_entropy(self.model(x).flatten(0, 1), y.flatten())
        before = loss().item()
        for _ in range(20):
            opt.zero_grad()
            loss().backward()
            opt.step()
        self.assertLess(loss().item(), before)

    def test_generate(self):
        ids = torch.tensor([[1, 2]])
        out = self.model.generate(ids, count=3)
        self.assertTrue(torch.equal(out[:, :2], ids))
        self.assertGreater(out.shape[1], 2)

if __name__ == "__main__":
    unittest.main()
