"""Regression checks for opt-in shape adaptation and legacy grid behavior."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from examples.train_resized import main
from utils.dataLoader import SuctionGrasping
from utils.network import CONFIG, dialated_crf
from utils.validate import Metrics


class ResizedTest(unittest.TestCase):
    def test_two_stage_gradient_flow(self):
        with patch.dict(CONFIG, SIZE=(64, 64)), torch.random.fork_rng(devices=[]):
            main()

    def test_fixed_batch_equivalence(self):
        with patch.dict(CONFIG, SIZE=(64, 64)), torch.random.fork_rng(devices=[]):
            torch.manual_seed(18)
            crf = dialated_crf(scale=0.5).train()
            x = torch.randn(2, 3, 64, 64, requires_grad=True)
            torch.manual_seed(32)
            expected = crf(x)
            grad, = torch.autograd.grad(expected.square().mean(), x)
            torch.manual_seed(32)
            actual = torch.stack(crf.forward_ragged(list(x)))
            other, = torch.autograd.grad(actual.square().mean(), x)
            torch.testing.assert_close(expected, actual)
            torch.testing.assert_close(grad, other)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                crf.forward_ragged([])

    def test_loader_guards(self):
        with TemporaryDirectory() as tmp:
            images, masks = Path(tmp) / "images", Path(tmp) / "masks"
            images.mkdir()
            masks.mkdir()
            for n in (32, 48):
                Image.new("RGB", (n, n)).save(images / f"{n}.png")
                Image.new("L", (n, n), 128).save(masks / f"{n}.png")
            with self.assertRaisesRegex(ValueError, "--resize-grid"):
                SuctionGrasping(images, masks)
            pairs = SuctionGrasping(images, masks, native_size=True)
            self.assertEqual(sum(y.numel() for x, y in pairs), 32**2 + 48**2)
            Image.new("L", (31, 32)).save(masks / "32.png")
            with self.assertRaisesRegex(ValueError, "annotation"):
                SuctionGrasping(images, masks, native_size=True)

    def test_native_metric_area(self):
        mask = np.full((3, 5), 2)
        pred = mask.copy()
        pred[1, 1] = 0
        self.assertAlmostEqual(Metrics(pred, mask).ACC(), 14 / 15)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            Metrics(pred, mask[:-1])
