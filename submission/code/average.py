"""Average checkpoints on one fine-tuning trajectory and store their shared-base update."""

import argparse
from pathlib import Path
import torch
from delta import compress
from vision import make_bundle, restore_encoder


def run(a):
    template = restore_encoder(torch.load(a.sources[0], map_location="cpu"))
    total = sum(a.weights)
    assert len(a.sources) == len(a.weights) and total > 0
    with torch.no_grad():
        for p in template.state_dict().values():
            p.mul_(a.weights[0] / total)
        for path, w in zip(a.sources[1:], a.weights[1:]):
            model = restore_encoder(torch.load(path, map_location="cpu"))
            other = model.state_dict()
            for k, p in template.state_dict().items():
                p.add_(other[k], alpha=w / total)
            del model, other
    parent = restore_encoder(make_bundle(a.parent, "int8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(compress(parent, template), a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--weights", type=float, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
