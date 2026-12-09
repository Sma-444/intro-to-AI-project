"""Compress independent course-trained matching and attribute teachers into two small heads."""

import argparse
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import read_labels, training_text, tokenize
from concepts import ConceptNet, tags
from verifier import Verifier


def load_head(cls, path, d):
    state = torch.load(path, map_location="cpu")
    model = cls(**state["config"]).to(d).eval()
    model.load_state_dict(state["state"])
    return model, state


@torch.inference_mode()
def answers(a, seq, ids, d):
    match = torch.zeros(len(seq), seq.size(1), device=d)
    concepts = None
    for folder in a.teachers:
        cache = torch.load(folder / "Training.pt", map_location="cpu")
        assert cache["ids"] == ids
        v, _ = load_head(Verifier, folder / "verify24.pt", d)
        c, spec = load_head(ConceptNet, folder / "concept50.pt", d)
        out = []
        for start in range(0, len(seq), 32):
            x = cache["features"][start : start + 32].to(d)
            options = seq[start : start + 32].to(d).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vals = torch.cat(
                    [v.score(x, t) for t in options.split(8, 1)], 1
                ).float()
                out.append((c(x).float() / 2.0).sigmoid())
            match[start : start + len(x)] += vals / len(a.teachers)
        prob = torch.cat(out) / len(a.teachers)
        concepts = prob if concepts is None else concepts + prob
    return match, concepts


def run(a):
    d = torch.device("cuda")
    torch.manual_seed(a.seed)
    source = torch.load(a.cache / "Training.pt", map_location="cpu")
    ids = source["ids"]
    texts = read_labels(a.data, "Training", ids)
    vocab, gold, idf = training_text(texts)
    folds = [torch.load(p, map_location="cpu") for p in a.folds]
    order = torch.cat([s["index"] for s in folds])
    assert torch.equal(order.sort().values, torch.arange(len(ids)))
    options = torch.cat([s["seq"] for s in folds])[order.argsort()]
    options = torch.cat([options, gold.short()[:, None]], 1)
    teacher, prob = answers(a, options, ids, d)
    v, vs = load_head(Verifier, a.cache / "verify24.pt", d)
    c, cs = load_head(ConceptNet, a.cache / "concept50.pt", d)
    lookup = {w: i for i, w in enumerate(cs["labels"])}
    target = torch.zeros(len(ids), len(lookup))
    for i, t in enumerate(texts):
        target[i, [lookup[w] for w in tags(tokenize(t)) if w in lookup]] = 1
    target = target.to(d)
    df = cs["idf"].to(d)
    features = source["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    allowed = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts], device=d
    )
    options = options.to(d)
    gold = gold.to(d)
    idf = idf.to(d)
    bow = F.normalize(
        torch.zeros(len(ids), len(vocab), device=d).scatter_(1, gold, 1.0) * idf
    )
    params = list(v.parameters()) + list(c.parameters())
    opt = torch.optim.AdamW(params, lr=0.0002, weight_decay=0.025)
    a.out.mkdir(parents=True, exist_ok=True)
    v.train()
    c.train()
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = 0.00024 * (
            0.12 + 0.88 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2
        )
        total = 0.0
        for ix in torch.randperm(len(ids), device=d).split(a.batch):
            n = len(ix)
            image = torch.where(
                ((torch.rand(n, device=d) < 0.45) & allowed[ix])[:, None, None],
                flip[ix],
                features[ix],
            )
            pick = torch.randint(options.size(1), (n, 8), device=d)
            pick[:, -1] = options.size(1) - 1
            candidates = options[ix[:, None], pick].long()
            candidates = candidates[:, :, : int((candidates != 0).sum(-1).max())]
            desired = teacher[ix[:, None], pick]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = v.score(image, candidates).float()
                plain = F.smooth_l1_loss(score, desired, beta=0.15)
                rank = F.smooth_l1_loss(
                    score - score.mean(1, keepdim=True),
                    desired - desired.mean(1, keepdim=True),
                    beta=0.10,
                )
                vi, _ = v.encode_image(image)
                te, _ = v.encode_text(gold[ix])
                logit = (vi @ te.T).float() / 0.08
                pos = ((bow[ix] @ bow[ix].T) / 0.075).softmax(1)
                contrast = -(pos * logit.log_softmax(1)).sum(1).mean()
                att = c(image).float()
                attr = F.binary_cross_entropy_with_logits(
                    att / 2.0, prob[ix], reduction="none"
                )
                t = target[ix]
                fit = (
                    1
                    - (F.normalize(att.sigmoid() * df) * F.normalize(t * df))
                    .sum(1)
                    .mean()
                )
                loss = (
                    plain
                    + 1.2 * rank
                    + 0.22 * contrast
                    + 8 * (attr * df).mean()
                    + 0.55 * fit
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (10, a.epochs):
            for name, net, spec in [("verifier", v, vs), ("concept", c, cs)]:
                torch.save(
                    dict(
                        spec,
                        state={
                            k: t.detach().cpu().half()
                            for k, t in net.state_dict().items()
                        },
                    ),
                    a.out / f"{name}{epoch}.pt",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("teachers", "folds"):
        p.add_argument("--" + k, nargs="+", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seed", type=int, default=20413)
    run(p.parse_args())
