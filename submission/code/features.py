import argparse
from pathlib import Path
import torch
from vision import encode, make_bundle, restore_encoder, paths_for

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--size", type=int, default=336)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--levels", choices=["last", "multi", "region"], default="last")
    p.add_argument("--precision", choices=["fp16", "int8", "int4"], default="fp16")
    p.add_argument("--flip-training", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = restore_encoder(make_bundle(args.encoder, args.precision))
    for split in ["Training", "Validation"]:
        paths = paths_for(args.data, split)
        feats = encode(
            model, paths, args.size, args.batch, args.workers, device, args.levels
        )
        torch.save(
            dict(ids=[p.stem for p in paths], features=feats), args.out / f"{split}.pt"
        )
        print(split, feats.shape, flush=True)
        if split == "Training" and args.flip_training:
            flipped = encode(
                model,
                paths,
                args.size,
                args.batch,
                args.workers,
                device,
                args.levels,
                flip=True,
            )
            torch.save(flipped, args.out / "flip.pt")
