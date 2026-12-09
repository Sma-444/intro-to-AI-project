import argparse
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import Captioner, PAD, read_labels, training_text


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = torch.load(args.cache / "Training.pt", map_location="cpu")
    visual = cache["features"].to(device)
    captions = read_labels(args.data, "Training", cache["ids"])
    vocab, ids, idf = training_text(captions)
    ids, idf = ids.to(device), idf.to(device)
    flip_file = args.cache / "flip.pt"
    flipped = (
        torch.load(flip_file, map_location="cpu").to(device)
        if flip_file.exists()
        else None
    )
    can_flip = torch.tensor(
        [not any(w in c.lower().split() for w in ("left", "right")) for c in captions],
        device=device,
    )
    if getattr(args, "fold", None) is not None:
        # All vocabulary statistics come from the provided training split. Captions
        # of the held-out fold never enter any parameter update of this generator.
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(7740))
        retain = order[torch.arange(len(ids)) % 3 != args.fold].to(device)
        ids, visual, can_flip = ids[retain], visual[retain], can_flip[retain]
        if flipped is not None:
            flipped = flipped[retain]
    config = dict(
        in_dim=visual.shape[-1],
        words=len(vocab),
        width=args.width,
        layers=args.layers,
        dropout=args.dropout,
        slots=getattr(args, "slots", 0),
    )
    model = Captioner(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015)
    steps = math.ceil(len(ids) / args.batch)
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = torch.zeros(2, device=device)
        for j, ix in enumerate(
            torch.randperm(len(ids), device=device).split(args.batch)
        ):
            progress = epoch - 1 + j / steps
            lr = (
                args.lr
                * min(1, (progress + 1 / steps) / 2)
                * (0.15 + 0.85 * (1 + math.cos(math.pi * progress / args.epochs)) / 2)
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            seq = ids[ix]
            length = int((seq != PAD).sum(1).max())
            seq = seq[:, :length]
            truth = torch.zeros(len(ix), len(vocab), device=device).scatter_(
                1, seq, 1.0
            )
            lexical_target = F.normalize(truth * idf)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                x = visual[ix]
                if flipped is not None:
                    alternate = (torch.rand(len(ix), device=device) < 0.5) & can_flip[
                        ix
                    ]
                    x = torch.where(alternate[:, None, None], flipped[ix], x)
                memory = model.visual(x)
                prediction = model.language(memory, seq[:, :-1])
                ce = F.cross_entropy(
                    prediction.flatten(0, 1).float(),
                    seq[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.05,
                )
                lexical = (
                    1
                    - (F.normalize(model.word_scores(memory).float()) * lexical_target)
                    .sum(1)
                    .mean()
                )
                loss = ce + 2 * lexical
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            totals += torch.stack((ce.detach(), lexical.detach())) * len(ix)
        print(epoch, *(float(x) for x in totals / len(ids)), flush=True)
        if epoch in args.save or epoch == args.epochs:
            state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
            torch.save(
                dict(
                    head=state,
                    config=config,
                    vocab=vocab,
                    idf=idf.cpu(),
                    epoch=epoch,
                    size=args.size,
                    seed=args.seed,
                ),
                args.out / f"e{epoch}.pt",
            )


def add_args(p):
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=336)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.0013)
    p.add_argument("--seed", type=int, default=2205)
    p.add_argument("--slots", type=int, default=0)
    p.add_argument("--fold", type=int, choices=[0, 1, 2])
    p.add_argument("--save", nargs="+", type=int, default=[6, 10, 16, 24, 32])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_args(parser)
    train(parser.parse_args())
