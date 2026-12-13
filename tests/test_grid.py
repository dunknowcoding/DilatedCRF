"""Check the fixed training grid and the variable-size inference adapter."""
import unittest

import torch

from utils.network import CONFIG, dialated_crf


class GridTest(unittest.TestCase):
    @torch.no_grad()
    def test_resize(self):
        torch.set_num_threads(1)
        model = dialated_crf().eval()
        x = torch.randn(1, CONFIG["NUM_CLS"], 37, 51)
        with self.assertRaisesRegex(ValueError, "forward_resized"):
            model(x)
        out = model.forward_resized(x)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        fixed = torch.randn(1, CONFIG["NUM_CLS"], *CONFIG["SIZE"])
        torch.manual_seed(10)
        expected = model(fixed)
        torch.manual_seed(10)
        torch.testing.assert_close(model.forward_resized(fixed), expected)
