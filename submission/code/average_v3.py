"""Average independently saved epochs from the same course fine-tuning trajectory."""

import argparse
from pathlib import Path
import torch
from vision import restore_encoder, pack_weights

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=float, nargs="+", required=True)
    p.add_argument("--precision", default="int5")
    a = p.parse_args()
    weights = [w / sum(a.weights) for w in a.weights]
    enc, head = None, None
    for source, weight in zip(a.sources, weights, strict=True):
        model = restore_encoder(torch.load(source / "encoder.pt", map_location="cpu"))
        state = model.state_dict()
        spec = torch.load(source / "head.pt", map_location="cpu")
        if enc is None:
            enc = {k: v.float() * weight for k, v in state.items()}
            head = {k: v.float() * weight for k, v in spec["head"].items()}
        else:
            for k, v in state.items():
                enc[k].add_(v, alpha=weight)
            for k, v in spec["head"].items():
                head[k].add_(v, alpha=weight)
    model.load_state_dict(enc)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(pack_weights(model, a.precision), a.out / "encoder.pt")
    torch.save(
        dict(spec, head={k: v.half() for k, v in head.items()}), a.out / "head.pt"
    )
