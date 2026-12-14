"""CPU gradient smoke test for a small segmentation/reconstruction proxy.

Run from the repository root with python -m examples.train_resized.
This synthetic two-stage example is not a reproduction of a W-Net project.
"""
import torch
from torch import nn
from torch.nn import functional as F

from utils.network import dialated_crf


class TinyUNet(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.encoder = nn.Conv2d(inputs, 4, 3, padding=1)
        self.middle = nn.Conv2d(4, 4, 3, padding=1)
        self.decoder = nn.Conv2d(8, outputs, 1)

    def forward(self, image):
        skip = F.relu(self.encoder(image))
        low = self.middle(F.avg_pool2d(skip, 2))
        up = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.decoder(torch.cat([skip, up], dim=1))


def main():
    torch.manual_seed(73)
    torch.set_num_threads(1)
    segment = TinyUNet(1, 3)
    crf = dialated_crf(scale=0.5)
    reconstruct = TinyUNet(3, 1)
    modules = nn.ModuleList([segment, crf, reconstruct]).train()
    optimizer = torch.optim.SGD(modules.parameters(), lr=0.1)
    watched = [segment.encoder.weight, crf.getUnary[0].weight, reconstruct.decoder.weight]
    for sizes in ((32,), (80,), (32, 80)):
        optimizer.zero_grad()
        images = [torch.rand(1, 1, n, n, requires_grad=True) for n in sizes]
        features = [segment(x) for x in images]
        if len(features) == 1:
            logits = [crf.forward_resized(features[0])]
        else:
            logits = [y.unsqueeze(0) for y in crf.forward_ragged([x[0] for x in features])]
        losses = []
        for image, score in zip(images, logits):
            assert score.shape == (1, 3, *image.shape[-2:])
            prediction = reconstruct(score.softmax(dim=1))
            losses.append(F.mse_loss(prediction, image.detach()))
        # This reconstruction demo gives each image equal weight.
        loss = torch.stack(losses).mean()
        loss.backward()
        for tensor in images + watched:
            assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
            assert tensor.grad.norm() > 0
        previous = [p.detach().clone() for p in watched]
        optimizer.step()
        updates = [(p.detach() - old).norm().item() for p, old in zip(watched, previous)]
        assert all(0 < change < float("inf") for change in updates)
        print(f"sides={sizes} loss={loss.item():.6f} updates={updates}")


if __name__ == "__main__":
    main()
