"""Store the mean training-image representation for a visual contrast score."""

import argparse
from pathlib import Path
import torch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("denoiser", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    state = torch.load(a.denoiser, map_location="cpu")
    x = torch.load(a.cache / "Training.pt", map_location="cpu", mmap=True)["features"]
    state["mean_training_view"] = (
        sum(v.float().sum(0) for v in x.split(96)) / len(x)
    ).half()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, a.out)
