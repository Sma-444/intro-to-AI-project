"""Distill the token distributions of course-trained caption heads into a student."""

import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import PAD, BOS, EOS, UNK, read_labels, training_text
from decoding import restore_heads, words_vector


def run(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    source = torch.load(args.cache / "Training.pt", map_location="cpu")
    ids = source["ids"]
    texts = read_labels(args.data, "Training", ids)
    vocab, tokens, idf = training_text(texts)
    tokens, idf = tokens.to(device), idf.to(device)
    student_spec = torch.load(args.head, map_location="cpu")
    assert student_spec["vocab"] == vocab
    student = restore_heads([student_spec], device)[0]
    x = source["features"].to(device)
    teachers = []
    for folder, path in zip(args.teacher_cache, args.teacher_head, strict=True):
        cache = torch.load(folder / "Training.pt", map_location="cpu")
        assert cache["ids"] == ids
        spec = torch.load(path, map_location="cpu")
        assert spec["vocab"] == vocab
        teacher = restore_heads([spec], device)[0].eval().requires_grad_(False)
        teachers.append((teacher, cache["features"].to(device)))
    target_bag = words_vector(tokens, idf)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.025)
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        total = 0
        for ix in torch.randperm(len(ids), device=device).split(args.batch):
            seq = tokens[ix]
            seq = seq[:, : int((seq != PAD).sum(1).max())]
            inp = seq[:, :-1].clone()
            y = seq[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    memories = [t.visual(f[ix]) for t, f in teachers]
                    idx = int(torch.randint(len(teachers), (1,)))
                    logits = teachers[idx][0].language(memories[idx], inp).float()
                    logits[..., [PAD, BOS, EOS, UNK]] = -1e4
                    alt = torch.multinomial(
                        (logits / 0.9).softmax(-1).flatten(0, 1), 1
                    ).reshape_as(inp)
                    replace = (
                        torch.rand_like(inp[:, 1:], dtype=torch.float32) < 0.11
                    ) & (inp[:, 1:] > UNK)
                    inp[:, 1:] = torch.where(replace, alt[:, :-1], inp[:, 1:])
                    soft = torch.stack(
                        [
                            (t.language(m, inp).float() / 1.6).softmax(-1)
                            for (t, _), m in zip(teachers, memories)
                        ]
                    ).mean(0)
                student.train()
                m = student.visual(x[ix])
                pred = student.language(m, inp).float()
                nll = F.cross_entropy(
                    pred.flatten(0, 1),
                    y.reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.04,
                )
                distill = (
                    -(soft * (pred / 1.6).log_softmax(-1)).sum(-1)[y != PAD].mean()
                )
                bag = (
                    1
                    - (F.normalize(student.word_scores(m).float()) * target_bag[ix])
                    .sum(-1)
                    .mean()
                )
                loss = 0.38 * nll + 0.62 * 1.6**2 * distill + 1.3 * bag
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(ix)
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (4, 10, args.epochs):
            torch.save(
                dict(
                    student_spec,
                    head={
                        k: v.detach().cpu().half()
                        for k, v in student.state_dict().items()
                    },
                ),
                args.out / f"kd{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "cache", "head", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("teacher-cache", "teacher-head"):
        p.add_argument("--" + key, required=True, nargs="+", type=Path)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--seed", type=int, default=140503)
    run(p.parse_args())
