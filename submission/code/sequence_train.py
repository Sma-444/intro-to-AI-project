"""Sequence-level training with a course-trained text representation and word overlap."""

import argparse
from pathlib import Path
import torch
from torch.nn import functional as F

from caption import PAD, BOS, UNK, EOS, training_text, read_labels
from decoding import restore_heads, words_vector
from verifier import Verifier


def constrained(logits, minimum=True):
    logits = logits.float() / 0.95
    logits[..., [PAD, BOS, UNK]] = -torch.inf
    if minimum:
        logits[..., EOS] = -torch.inf
    return logits


@torch.no_grad()
def draw(head, memory, count, limit=20):
    mem = memory.repeat_interleave(count, 0)
    seq = torch.full((len(mem), 1), BOS, device=mem.device, dtype=torch.long)
    done = torch.zeros(len(seq), device=mem.device, dtype=torch.bool)
    for i in range(limit):
        logits = constrained(head.language(mem, seq)[:, -1], i < 3)
        token = (
            logits.softmax(-1).multinomial(1).squeeze(1)
            if i + 1 < limit
            else torch.full_like(seq[:, 0], EOS)
        )
        token = token.masked_fill(done, PAD)
        seq = torch.cat([seq, token[:, None]], 1)
        done = done | (token == EOS)
        if done.all():
            break
    return seq


def run(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    cache = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = cache["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    captions = read_labels(a.data, "Training", cache["ids"])
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in captions],
        device=d,
    )
    vocab, ids, idf = training_text(captions)
    ids, idf = ids.to(d), idf.to(d)
    spec = torch.load(a.head, map_location="cpu")
    assert vocab == spec["vocab"]
    head = restore_heads([spec], d)[0]
    v = torch.load(a.teacher, map_location="cpu")
    teacher = Verifier(**v["config"]).to(d).eval().requires_grad_(False)
    teacher.load_state_dict(v["state"])
    with torch.no_grad():
        reference = torch.cat([teacher.encode_text(s)[0] for s in ids.split(512)])
        bags = words_vector(ids, idf)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.02)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        avg = 0.0
        for ix in torch.randperm(len(ids), device=d).split(a.batch):
            xs = torch.where(
                ((torch.rand(len(ix), device=d) < 0.5) & allow[ix])[:, None, None],
                flip[ix],
                x[ix],
            )
            truth = ids[ix]
            truth = truth[:, : (truth != PAD).sum(1).max().item()]
            head.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory = head.visual(xs)
                seq = draw(head, memory.detach(), a.samples)
            with torch.no_grad():
                semantic = teacher.encode_text(seq)[0].reshape(len(ix), a.samples, -1)
                foreground = words_vector(seq, idf).reshape(len(ix), a.samples, -1)
                reward = 0.6 * (semantic * reference[ix, None]).sum(-1) + 0.4 * (
                    foreground * bags[ix, None]
                ).sum(-1)
                adv = (
                    (reward - reward.mean(1, keepdim=True))
                    * a.samples
                    / (a.samples - 1)
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = constrained(
                    head.language(memory.repeat_interleave(a.samples, 0), seq[:, :-1]),
                    False,
                )
                logits[:, :3, EOS] = -torch.inf
                generated = seq[:, 1:]
                active = generated != PAD
                if seq.size(1) == 21:
                    active[:, -1] = False
                probs = (
                    logits.log_softmax(-1).gather(-1, generated[:, :, None]).squeeze(-1)
                )
                policy = -(
                    probs.masked_fill(~active, 0.0).sum(1).reshape_as(reward) * adv
                ).mean()
                head.train()
                memory = head.visual(xs)
                words = head.language(memory, truth[:, :-1])
                ce = F.cross_entropy(
                    words.float().flatten(0, 1),
                    truth[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.05,
                )
                bow = (
                    (F.normalize(head.word_scores(memory).float()) * bags[ix])
                    .sum(1)
                    .mean()
                )
                loss = 0.45 * ce + 0.3 * (1 - bow) + 2.5 * policy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            avg += reward.mean().detach() * len(ix)
        print(epoch, "course-trained reward", float(avg / len(ids)), flush=True)
        if epoch in (2, 5, 8, a.epochs):
            torch.save(
                dict(
                    spec,
                    head={
                        k: v.detach().cpu().half() for k, v in head.state_dict().items()
                    },
                    sequence_epoch=epoch,
                ),
                a.out / f"s{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "head", "teacher", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.00007)
    p.add_argument("--seed", type=int, default=9105)
    run(p.parse_args())
