"""Fit a visual reranker on proposals generated out of fold on training images."""

import argparse
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import PAD, training_text, read_labels
from decoding import words_vector
from grader import Grader
from verifier import Verifier
from concepts import tags


@torch.inference_mode()
def utilities(seq, truth, idf, vocab, teachers, device):
    # Compress the repeated candidate strings before text encoding.
    n, k, l = seq.shape
    unique, inv = torch.unique(
        torch.cat([truth, seq.flatten(0, 1)]), dim=0, return_inverse=True
    )
    gi = inv[:n].to(device)
    ci = inv[n:].reshape(n, k).to(device)
    lexicon = []
    for row in unique.tolist():
        lexicon.append(tags([vocab[t] for t in row if t > 3]))
    gold_tags = [lexicon[t] for t in gi.tolist()]
    concept = torch.tensor(
        [
            [
                (
                    len(gold_tags[i] & lexicon[t])
                    / max(1, (len(gold_tags[i]) * len(lexicon[t])) ** 0.5)
                )
                for t in c
            ]
            for i, c in enumerate(ci.tolist())
        ],
        device=device,
    )
    semantic = 0.0
    for path in teachers:
        state = torch.load(path, map_location="cpu")
        teacher = Verifier(**state["config"]).to(device).eval()
        teacher.load_state_dict(state["state"])
        z = torch.cat(
            [teacher.encode_text(s.to(device))[0].half() for s in unique.split(512)]
        )
        semantic += torch.cat(
            [
                (z[idx].float() * z[g, None].float()).sum(-1)
                for idx, g in zip(ci.split(128), gi.split(128))
            ]
        ) / len(teachers)
    lex = []
    for c, g in zip(seq.split(128), truth.split(128)):
        lex.append(
            (
                words_vector(c.to(device), idf)
                * words_vector(g.to(device), idf)[:, None]
            ).sum(-1)
        )
    return torch.stack([semantic, torch.cat(lex), concept], dim=-1)


def run(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    cache = torch.load(a.cache / "Training.pt", map_location="cpu")
    features = cache["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    texts = read_labels(a.data, "Training", cache["ids"])
    vocab, ids, idf = training_text(texts)
    allowed = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts], device=d
    )
    folds = [torch.load(p, map_location="cpu") for p in a.folds]
    ix = torch.cat([f["index"] for f in folds])
    assert torch.equal(ix.sort().values, torch.arange(len(ids)))
    seq = torch.cat([f["seq"] for f in folds])[ix.argsort()].long()
    seq = torch.cat([seq, ids[:, None]], 1)
    y = utilities(seq, ids, idf.to(d), vocab, a.teacher, d)
    seq = seq.short().to(d)
    bags = words_vector(ids.to(d), idf.to(d))
    state = torch.load(a.start, map_location="cpu")
    model = Grader(**state["config"]).to(d)
    model.load_state_dict(state["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.00016, weight_decay=0.035)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = 0.00018 * (
            0.15 + 0.85 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2
        )
        total = 0.0
        for ix in torch.randperm(len(ids), device=d).split(a.batch):
            n = len(ix)
            x = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allowed[ix])[:, None, None],
                flip[ix],
                features[ix],
            )
            choice = torch.randint(seq.size(1), (n, 9), device=d)
            choice[:, -1] = seq.size(1) - 1
            samples = seq[ix[:, None], choice].long()
            samples = samples[:, :, : int((samples != PAD).sum(-1).max())]
            targets = y[ix[:, None], choice]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, words = model.score(x, samples, True)
                pred = pred.float()
                loss = F.smooth_l1_loss(pred, targets, beta=0.12)
                loss += F.smooth_l1_loss(
                    pred - pred.mean(1, keepdim=True),
                    targets - targets.mean(1, keepdim=True),
                    beta=0.10,
                )
                loss += 0.25 * (
                    1 - (F.normalize(words.float()) * bags[ix]).sum(-1).mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (6, 14, a.epochs):
            torch.save(
                dict(
                    config=state["config"],
                    state={
                        k: v.detach().cpu().half()
                        for k, v in model.state_dict().items()
                    },
                ),
                a.out / f"oof{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "start", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("teacher", "folds"):
        p.add_argument("--" + k, type=Path, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=11387)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--epochs", type=int, default=24)
    run(p.parse_args())
