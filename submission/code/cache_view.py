import argparse
from pathlib import Path
import torch
from adapt import adapted
from vision import restore_encoder, make_bundle, encode_view, encode, paths_for


def run(a):
    if a.bundle:
        bundle = torch.load(a.bundle, map_location="cpu")
    else:
        bundle = make_bundle(a.encoder, a.precision)
    model = restore_encoder(bundle)
    if a.delta:
        from delta import apply_delta

        apply_delta(model, torch.load(a.delta, map_location="cpu"))
    model.cuda()
    updates = torch.load(a.adapter, map_location="cpu")["adapter"] if a.adapter else {}
    views = [[int(item.rstrip("f")), item.endswith("f")] for item in a.augment]
    with adapted(model, updates):
        for split in a.splits:
            paths = paths_for(a.data, split)
            feat = encode_view(
                model,
                paths,
                dict(size=views[0][0], levels=a.levels, augment=views),
                a.batch,
                8,
                torch.device("cuda"),
            )
            a.out.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(ids=[p.stem for p in paths], features=feat), a.out / f"{split}.pt"
            )
            print(split, feat.shape, flush=True)
            if split == "Training" and a.training_flip:
                flip = encode(
                    model,
                    paths,
                    views[0][0],
                    a.batch,
                    8,
                    torch.device("cuda"),
                    a.levels,
                    flip=True,
                )
                torch.save(flip, a.out / "flip.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--delta", type=Path)
    p.add_argument("--precision", default="int8")
    p.add_argument("--augment", nargs="+", required=True)
    p.add_argument("--levels", default="multi")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--training-flip", action="store_true")
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["Training", "Validation"],
        default=["Validation"],
    )
    run(p.parse_args())
