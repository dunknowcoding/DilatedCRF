"""Exercise the public training script with disposable data and checkpoints."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch


class TrainingCLI(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = Path(__file__).resolve().parents[1]
        shutil.copy(source / "DialatedCRF.py", self.root)
        shutil.copytree(source / "utils", self.root / "utils",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.configure("EPOCHS=1, SIZE=(64,64), BATCHSIZE=2, SAVE_MODEL=1, "
                       "SHOW_LOSS=1, PIN_MEMORY=False, SHUFFLE=False")
        for split, names in (("train", ["a", "b"]), ("test", ["c"])):
            folder = self.root / "pairs" / split
            for part in ("output", "annotations"):
                (folder / part).mkdir(parents=True)
            for name in names:
                image = Image.new("RGB", (64, 64), "red")
                image.paste("green", (0, 0, 32, 64))
                image.save(folder / "output" / (name + ".png"))
                mask = Image.new("L", (64, 64), 128)
                if split == "test":
                    mask.paste(255, (0, 0, 32, 64))
                mask.save(folder / "annotations" / (name + ".png"))

    def configure(self, settings):
        with (self.root / "utils/configuration.py").open("a") as config:
            config.write(f"\nCONFIG.update({settings})\n")

    def cli(self, *args, observe=False):
        command = [sys.executable, "-B"]
        if observe:
            # Observe the real forward pass without changing its inputs or logits.
            command += ["-c", """
import runpy, sys, torch
from utils.network import dialated_crf
torch.manual_seed(42)
def observe(module, inputs, output):
    if isinstance(module, dialated_crf):
        torch.save([x.detach().argmax(1) for x in (inputs[0], output)], "classes.pt")
        torch.save((inputs[0].detach(), output.detach()), "grid.pt")
torch.nn.modules.module.register_module_forward_hook(observe)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""]
        result = subprocess.run(command + ["DialatedCRF.py", *args], cwd=self.root,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def checkpoint(self, epoch):
        path, = (self.root / "checkpoint").glob(f"*Epoch-{epoch}_*.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(state["epoch"], epoch)
        step = next(iter(state["optimizer_state_dict"]["state"].values()))["step"]
        self.assertEqual(step.item(), epoch)
        self.assertEqual(len(state["logs"]["loss"]), epoch)
        return path, state["logs"]

    def test_resume_and_validate(self):
        self.assertIn("--restore", self.cli("--help"))
        self.cli("-train", "-d", "pairs")
        first, logs = self.checkpoint(1)
        self.configure("EPOCHS=2")
        self.cli("-train", "-d", "pairs", "-r", "-c", first)
        last, resumed = self.checkpoint(2)
        self.assertEqual(resumed["loss"][:1], logs["loss"])
        self.cli("-v", "-d", "pairs", "-c", last)
        self.assertTrue((self.root / "results/output/c.png").is_file())
        self.assertIn("c.png", (self.root / "results/evaluation/evaluation.txt").read_text())

    def test_refined_metrics(self):
        for loss in ("ce", "huber"):
            with self.subTest(loss=loss):
                self.configure(f"LOSS={loss!r}")
                self.cli("-train", "-d", "pairs", observe=True)
                path, logs = self.checkpoint(1)
                raw, refined = torch.load(self.root / "classes.pt", weights_only=True)
                # All training pixels belong to class 2. IoU equals recall here.
                self.assertFalse((raw == 2).any())
                expected = (refined == 2).float().mean().item()
                self.assertGreater(expected, 0)
                self.assertAlmostEqual(logs["iou"][0], expected)
                self.assertAlmostEqual(logs["recall"][0], expected)
                self.assertAlmostEqual(logs["precision"][0], 1.0)
                path.unlink()

    def test_native_pixel_loss_and_validation(self):
        # Distinct colours identify each sample regardless of filesystem order.
        for split in ("train", "test"):
            folder = self.root / "pairs" / split
            if split == "test":
                for part in ("output", "annotations"):
                    (folder / part / "c.png").unlink()
            for name, n, color in (("a", 32, "red"), ("b", 80, "blue")):
                Image.new("RGB", (n, n), color).save(folder / "output" / (name + ".png"))
                mask = Image.new("L", (n, n), 128)
                mask.paste(255, (0, 0, n // 4, n))
                mask.save(folder / "annotations" / (name + ".png"))

        self.cli("-train", "-d", "pairs", "--resize-grid", observe=True)
        path, logs = self.checkpoint(1)
        images, logits = torch.load(self.root / "grid.pt", weights_only=True)
        self.assertEqual(tuple(logits.shape), (2, 3, 64, 64))
        weight = torch.tensor([0.25, 0.25, 0.5])
        total_loss = total_weight = intersection = union = 0
        # Independent per-image sums on native pixels, including class weights.
        for image, scores in zip(images, logits):
            n = 32 if image[0, 0, 0] == 1 else 80
            scores = torch.nn.functional.interpolate(
                scores[None], size=(n, n), mode="bilinear", align_corners=False)
            target = torch.full((1, n, n), 2)
            target[:, :, :n // 4] = 0
            total_loss += torch.nn.functional.cross_entropy(
                scores, target, weight=weight, reduction="sum").item()
            total_weight += weight[target].sum().item()
            pred = scores.argmax(1) == 2
            intersection += (pred & (target == 2)).sum().item()
            union += (pred | (target == 2)).sum().item()
        self.assertAlmostEqual(logs["loss"][0], total_loss / total_weight, places=5)
        self.assertAlmostEqual(logs["iou"][0], intersection / union)
        self.cli("-v", "-d", "pairs", "-c", path, "--resize-grid")
        for name, n in (("a", 32), ("b", 80)):
            with Image.open(self.root / "results/output" / (name + ".png")) as result:
                self.assertEqual(result.size, (n, n))
