"""Adapt an image encoder jointly for image-text matching and visual attributes."""

import argparse
import math
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from caption import read_labels, training_text, tokenize
from concepts import ConceptNet, tags
from roles import RoleNet, parse
from verifier import Verifier
from adapt import install, save_updates
from delta import apply_delta
from end_to_end import Augmented
from vision import paths_for, make_bundle, restore_encoder, visual_tokens


def run(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    d = torch.device("cuda")
    base = restore_encoder(make_bundle(a.encoder, "int8"))
    if a.delta:
        apply_delta(base, torch.load(a.delta, map_location="cpu"))
    enc = base.eval().to(d)
    mods = install(enc, 8, a.rank)
    visual_params = [p for mod in mods.values() for p in mod.parameters()]
    parts = {}
    for name, cls, file in [
        ("verifier", Verifier, "verify24.pt"),
        ("concept", ConceptNet, "concept50.pt"),
        ("roles", RoleNet, "roles32.pt"),
    ]:
        spec = torch.load(a.start / file, map_location="cpu")
        net = cls(**spec["config"]).to(d)
        net.load_state_dict(spec["state"])
        parts[name] = (net, spec)
    v, vs = parts["verifier"]
    c, cs = parts["concept"]
    r, rs = parts["roles"]
    paths = paths_for(a.data, "Training")
    texts = read_labels(a.data, "Training", [p.stem for p in paths])
    vocab, seq, idf = training_text(texts)
    seq, idf = seq.to(d), idf.to(d)
    bow = F.normalize(
        torch.zeros(len(seq), len(vocab), device=d).scatter_(1, seq, 1.0) * idf
    )
    maps = [{w: i for i, w in enumerate(col)} for col in rs["labels"]]
    role = torch.tensor(
        [[g.get(w, 0) for g, w in zip(maps, parse(tokenize(t)))] for t in texts],
        device=d,
    )
    lookup = {w: i for i, w in enumerate(cs["labels"])}
    attrib = torch.zeros(len(seq), len(lookup))
    for i, t in enumerate(texts):
        attrib[i, [lookup[w] for w in tags(tokenize(t)) if w in lookup]] = 1
    attrib = attrib.to(d)
    df = cs["idf"].to(d)
    loader = DataLoader(
        Augmented(paths, texts, a.size),
        batch_size=a.batch,
        shuffle=True,
        num_workers=10,
        pin_memory=True,
        persistent_workers=True,
    )
    backbone_lr = a.lr
    heads = [p for m, s in parts.values() for p in m.parameters()]
    optimizer = torch.optim.AdamW(
        [
            dict(params=visual_params, initial=backbone_lr),
            dict(params=heads, initial=0.00017),
        ],
        lr=backbone_lr,
        weight_decay=0.03,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        total = 0.0
        for j, (images, ix) in enumerate(loader):
            ix = ix.to(d)
            n = len(ix)
            ft = epoch - 1 + j / len(loader)
            factor = min(1, (ft + 1 / len(loader)) / 2) * (
                0.10 + 0.9 * (1 + math.cos(math.pi * ft / a.epochs)) / 2
            )
            for g in optimizer.param_groups:
                g["lr"] = g["initial"] * factor
            tokens = seq[ix]
            tokens = tokens[:, : (tokens != 0).sum(1).max().item()]
            near = (bow[ix] @ bow[ix].T).clamp(0, 1)
            target = (near / 0.075).softmax(1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = visual_tokens(
                    enc, images.to(d, non_blocking=True), a.size, "multi"
                )
                vi, regions = v.encode_image(features)
                te, words = v.encode_text(tokens)
                similarity = (vi @ te.T).float() / 0.075
                contrast = (
                    -(
                        target
                        * (similarity.log_softmax(1) + similarity.T.log_softmax(1))
                    )
                    .sum(1)
                    .mean()
                    / 2
                )
                p = (similarity.detach() * 0.65).softmax(1) * (1 - near) + 0.00001
                neg = p.multinomial(1).squeeze(1)
                pos = v.pair(vi, regions, te, words, tokens != 0)
                alt = v.pair(vi, regions, te[neg], words[neg], tokens[neg] != 0)
                match = F.softplus(
                    -pos.float()
                ).mean() + F.binary_cross_entropy_with_logits(
                    alt.float(), near[torch.arange(n, device=d), neg].square()
                )
                logits = c(features).float()
                gold = attrib[ix]
                tags_loss = (
                    (
                        F.binary_cross_entropy_with_logits(
                            logits, gold, reduction="none"
                        )
                        * df
                    ).mean()
                    * 12
                    + 1
                    - (F.normalize(logits.sigmoid() * df) * F.normalize(gold * df))
                    .sum(-1)
                    .mean()
                )
                fields = r(features)
                role_loss = sum(
                    F.cross_entropy(o.float(), role[ix, i], label_smoothing=0.06)
                    for i, o in enumerate(fields)
                ) / len(fields)
                loss = 0.5 * contrast + 0.25 * match + tags_loss + 0.65 * role_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(visual_params + heads, 2.0)
            optimizer.step()
            total += loss.detach() * n
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite joint loss")
        print(epoch, float(total / len(seq)), flush=True)
        if epoch in (5, 10, a.epochs):
            out = a.out / f"t{epoch}"
            out.mkdir(exist_ok=True)
            torch.save(dict(adapter=save_updates(mods)), out / "adapter.pt")
            for name, (net, spec) in parts.items():
                torch.save(
                    dict(
                        spec,
                        state={
                            k: p.detach().cpu().half()
                            for k, p in net.state_dict().items()
                        },
                    ),
                    out / f"{name}.pt",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "encoder", "start", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--delta", type=Path)
    p.add_argument("--size", type=int, default=336)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--rank", type=int, default=12)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.00028)
    p.add_argument("--seed", type=int, default=19307)
    run(p.parse_args())
