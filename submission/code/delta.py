"""Two-bit blockwise updates relative to a shared, already packaged visual encoder."""

import argparse
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from vision import make_bundle, restore_encoder


def compress(parent, child):
    output = {}
    for k, after in child.state_dict().items():
        before = parent.state_dict()[k]
        change = after.float() - before.float()
        if change.ndim < 2 or change.numel() < 4096:
            output[k] = change.half()
            continue
        x = F.pad(change.flatten(), (0, (-change.numel()) % 64)).reshape(-1, 64)
        scale = x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-9)
        for _ in range(3):
            levels = torch.where(x.abs() > scale, 1.58, 0.46) * torch.where(
                x >= 0, 1.0, -1.0
            )
            scale = (x * levels).sum(1, keepdim=True) / levels.square().sum(
                1, keepdim=True
            )
        q = (x.abs() > scale).to(torch.uint8) + 2 * (x >= 0).to(torch.uint8)
        packed = q[:, ::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
        output[k] = dict(bits=packed, scale=scale.half())
    return output


@torch.no_grad()
def apply_delta(model, delta):
    for k, weight in model.state_dict().items():
        data = delta[k]
        if isinstance(data, torch.Tensor):
            weight.add_(data.to(weight))
        else:
            bits = data["bits"]
            code = torch.stack([((bits >> i) & 3) for i in (0, 2, 4, 6)], -1).flatten(1)
            levels = torch.where((code & 1) == 1, 1.58, 0.46) * torch.where(
                code >= 2, 1.0, -1.0
            )
            update = (
                (levels * data["scale"]).flatten()[: weight.numel()].view_as(weight)
            )
            weight.add_(update.to(weight))
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("parent", "child", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    parent = restore_encoder(make_bundle(args.parent, "int8"))
    child = restore_encoder(torch.load(args.child, map_location="cpu"))
    torch.save(compress(parent, child), args.out)
