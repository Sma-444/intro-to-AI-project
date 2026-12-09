"""A caption decoder conditioned on descriptions of nearby training images."""

import argparse
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import PAD, read_labels, training_text
from decoding import words_vector
from editor import Editor
from neighbors import pooled


def key_input(x, head):
    memory = head.visual(x)
    lex = F.normalize(head.word_scores(memory).float())
    return torch.cat([pooled(x), 2.0 * lex], 1)


class RetrievalEditor(Editor):
    def set_memory(self, state, device):
        for name, t in state.items():
            self.register_buffer("bank_" + name, t.to(device), persistent=False)

    def neighbors(self, x, k=8):
        q = F.normalize(
            (key_input(x, self) - self.bank_center) @ self.bank_proj.float()
        )
        keys = F.normalize(self.bank_keys.float())
        value, indices = (q @ keys.T).topk(k)
        return self.bank_seqs[indices].long()

    def visual_with_retrieval(self, x):
        return self.condition(self.visual(x), self.neighbors(x, 7))


def run(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    raw = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = raw["features"].to(d)
    xf = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    captions = read_labels(a.data, "Training", raw["ids"])
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in captions],
        device=d,
    )
    vocab, ids, idf = training_text(captions)
    ids, idf = ids.to(d), idf.to(d)
    spec = torch.load(a.head, map_location="cpu")
    net = RetrievalEditor(**spec["config"]).to(d)
    net.load_state_dict(spec["head"], strict=False)
    # Keep key extraction fixed throughout fitting and prediction.
    for part in (net.project, net.lexical):
        part.requires_grad_(False)
    net.grid_position.requires_grad_(False)
    with torch.no_grad():
        net.eval()
        rawkey = torch.cat([key_input(t, net) for t in x.split(384)])
        center = rawkey.mean(0)
        _, s, proj = torch.pca_lowrank(rawkey - center, q=176, center=False, niter=4)
        proj = (proj / s.sqrt().clamp_min(0.01)).half()
        center = center.half().float()
        keys = F.normalize((rawkey - center) @ proj.float())
        quant = (
            (keys / keys.abs().amax(1, keepdim=True).clamp_min(1e-8) * 127)
            .round()
            .to(torch.int8)
        )
        bank = dict(
            center=center.cpu(),
            proj=proj.cpu(),
            keys=quant.cpu(),
            seqs=ids.short().cpu(),
        )
        norm = F.normalize(quant.float())
        ranking = []
        for i in range(0, len(keys), 512):
            sim = keys[i : i + 512] @ norm.T
            ii = torch.arange(len(sim), device=d)
            sim[ii, ii + i] = -torch.inf
            ranking.append(sim.topk(36).indices)
        ranking = torch.cat(ranking)
    opt = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=0.00035, weight_decay=0.025
    )
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        net.train()
        net.project.eval()
        net.lexical.eval()
        opt.param_groups[0]["lr"] = (
            0.00035
            * min(1, epoch / 2)
            * (0.12 + 0.88 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2)
        )
        total = 0.0
        for ix in torch.randperm(len(x), device=d).split(a.batch):
            n = len(ix)
            xs = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allow[ix])[:, None, None],
                xf[ix],
                x[ix],
            )
            # Randomly drop closer neighbors during training to tolerate retrieval errors.
            probs = 1 / (torch.arange(36, device=d, dtype=torch.float) + 1).pow(1.15)
            chosen = (
                probs.expand(n, -1).multinomial(7, replacement=False).sort(1).values
            )
            drafts = ids[ranking[ix].gather(1, chosen)]
            target = ids[ix]
            target = target[:, : (target != PAD).sum(1).max().item()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory = net.condition(net.visual(xs), drafts)
                out = net.language(memory, target[:, :-1])
                loss = F.cross_entropy(
                    out.float().flatten(0, 1),
                    target[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.07,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(x)), flush=True)
        if epoch in (7, 16, a.epochs):
            torch.save(
                dict(
                    spec,
                    retrieval=bank,
                    head={
                        k: v.detach().cpu().half() for k, v in net.state_dict().items()
                    },
                ),
                a.out / f"rag{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "head", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--seed", type=int, default=17307)
    run(p.parse_args())
