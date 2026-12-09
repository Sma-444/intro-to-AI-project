"""Join spatially corresponding descriptors from two visual encoders."""

import argparse
from pathlib import Path
import torch


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        if split == "flip":
            items = [torch.load(p / "flip.pt", map_location="cpu") for p in a.sources]
            obj = torch.cat(items, -1)
        else:
            items = [
                torch.load(p / f"{split}.pt", map_location="cpu") for p in a.sources
            ]
            assert all(i["ids"] == items[0]["ids"] for i in items)
            obj = dict(
                ids=items[0]["ids"],
                features=torch.cat([i["features"] for i in items], -1),
            )
        torch.save(obj, a.out / f"{split}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["Training", "Validation", "flip"])
    run(p.parse_args())
