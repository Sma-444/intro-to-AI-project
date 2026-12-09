"""Second-pass caption decoder trained on realistic out-of-fold drafts."""

import argparse
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from caption import Captioner, PAD, read_labels, training_text
from decoding import words_vector


class Editor(Captioner):
    def __init__(self, **config):
        super().__init__(**config)
        width = config["width"]
        self.draft_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                8,
                2 * width,
                0.22,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            1,
            nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.draft_type = nn.Parameter(torch.randn(width) * 0.03)
        self.gate = nn.Parameter(torch.tensor(-0.5))

    def condition(self, memory, drafts):
        n, k, l = drafts.shape
        flat = drafts.reshape(n * k, l)
        valid = flat != PAD
        text = self.embedding(flat) + self.position[:, :l]
        text = self.draft_encoder(text, src_key_padding_mask=~valid)
        t = torch.arange(l, device=flat.device)[None]
        cut = valid.sum(1, keepdim=True) // 2
        masks = [valid, valid & (t <= cut), valid & (t > cut)]
        tokens = torch.stack(
            [
                (text * m[:, :, None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
                for m in masks
            ],
            1,
        ).reshape(n, k * 3, -1)
        return torch.cat([memory, tokens * self.gate.sigmoid() + self.draft_type], 1)


def fit(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    cache = torch.load(a.cache / "Training.pt", map_location="cpu")
    feats = cache["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    texts = read_labels(a.data, "Training", cache["ids"])
    allowed = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts], device=d
    )
    vocab, ids, idf = training_text(texts)
    ids, idf = ids.to(d), idf.to(d)
    bags = words_vector(ids, idf)
    folds = [torch.load(p, map_location="cpu") for p in a.folds]
    ix = torch.cat([f["index"] for f in folds])
    assert torch.equal(ix.sort().values, torch.arange(len(ids)))
    candidates = torch.cat([f["seq"] for f in folds])[ix.argsort()].to(d)
    spec = torch.load(a.head, map_location="cpu")
    assert vocab == spec["vocab"]
    model = Editor(**spec["config"]).to(d)
    missing, unused = model.load_state_dict(spec["head"], strict=False)
    assert not unused and all(name.startswith(("draft", "gate")) for name in missing)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.025)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = (
            0.00035
            * min(1, epoch / 2)
            * (0.12 + 0.88 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2)
        )
        total = 0.0
        for ix in torch.randperm(len(ids), device=d).split(a.batch):
            n = len(ix)
            x = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allowed[ix])[:, None, None],
                flip[ix],
                feats[ix],
            )
            choice = torch.cat(
                [
                    torch.randint(32, (n, 5), device=d),
                    torch.randint(32, 40, (n, 2), device=d),
                ],
                1,
            )
            drafts = candidates[ix[:, None], choice].long()
            truth = ids[ix]
            truth = truth[:, : (truth != PAD).sum(1).max().item()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory = model.visual(x)
                cond = model.condition(memory, drafts)
                out = model.language(cond, truth[:, :-1])
                ce = F.cross_entropy(
                    out.flatten(0, 1).float(),
                    truth[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.07,
                )
                loss = ce + 0.8 * (
                    1
                    - (F.normalize(model.word_scores(memory).float()) * bags[ix])
                    .sum(-1)
                    .mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (8, 16, a.epochs):
            torch.save(
                dict(
                    spec,
                    editor=True,
                    head={
                        k: v.detach().cpu().half()
                        for k, v in model.state_dict().items()
                    },
                ),
                a.out / f"edit{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "head", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--folds", nargs="+", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--seed", type=int, default=14228)
    fit(p.parse_args())
