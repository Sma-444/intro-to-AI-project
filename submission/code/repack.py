import argparse
from pathlib import Path
import torch
from vision import restore_encoder, pack_weights

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--precision", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        pack_weights(
            restore_encoder(torch.load(a.source, map_location="cpu")), a.precision
        ),
        a.out,
    )
