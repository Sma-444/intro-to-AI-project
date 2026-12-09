"""Reconstruct complementary visual representations using only paired course training images."""

import argparse
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class Translator(nn.Module):
    def __init__(self, in_dim, out_dim, width=320):
        super().__init__()
        self.reduce = nn.Linear(in_dim, width)
        self.position = nn.Parameter(torch.randn(1, 37, width) * 0.025)
        self.context = nn.TransformerEncoderLayer(
            width,
            8,
            2 * width,
            0.1,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.direct = nn.Linear(width, out_dim)
        self.refine = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, out_dim),
        )
        self.global_out = nn.Linear(width, out_dim)

    def forward(self, x):
        z = self.reduce(x) + self.position
        h = self.context(z)
        out = self.direct(z) + self.refine(h)
        return torch.cat(
            [out[:, :1] + self.global_out(h[:, 1:].mean(1))[:, None], out[:, 1:]], 1
        )


def standardize(x):
    # Separate the global descriptor from spatial tokens for feature normalization.
    mu = torch.cat(
        [x[:, :1].mean((0,), keepdim=True), x[:, 1:].mean((0, 1), keepdim=True)], 1
    )
    sd = torch.cat(
        [x[:, :1].std(0, keepdim=True), x[:, 1:].std((0, 1), keepdim=True)], 1
    ).clamp_min(0.03)
    return mu.half().cpu(), sd.half().cpu()


def expand(v):
    return torch.cat([v[:, :1], v[:, 1:].expand(-1, 36, -1)], 1)


class DistilledView:
    def __init__(self, obj, d):
        self.net = Translator(**obj["config"]).to(d).eval()
        self.net.load_state_dict(obj["state"])
        self.xmean, self.xsd, self.ymean, self.ysd = [
            expand(obj[k].to(d).float()) for k in ("xmean", "xsd", "ymean", "ysd")
        ]

    def __call__(self, x):
        return (
            self.net((x.float() - self.xmean) / self.xsd) * self.ysd + self.ymean
        ).half()


def run(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")

    def read(folder, split):
        rec = torch.load(folder / f"{split}.pt", map_location="cpu")
        return rec["ids"], rec["features"]

    ids, x = read(a.source, "Training")
    other, y = read(a.target, "Training")
    assert ids == other
    xf = torch.load(a.source / "flip.pt", map_location="cpu")
    yf = torch.load(a.target / "flip.pt", map_location="cpu")
    x, y, xf, yf = [t.to(d) for t in (x, y, xf, yf)]
    xmean, xsd = standardize(x)
    ymean, ysd = standardize(y)
    xm, xs, ym, ys = [expand(v.to(d).float()) for v in (xmean, xsd, ymean, ysd)]
    cfg = dict(in_dim=x.size(-1), out_dim=y.size(-1), width=a.width)
    net = Translator(**cfg).to(d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0013, weight_decay=0.025)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = (
            0.0013
            * min(1, epoch / 3)
            * (0.07 + 0.93 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2)
        )
        total = 0.0
        for ix in torch.randperm(len(x), device=d).split(a.batch):
            alt = torch.rand(len(ix), 1, 1, device=d) < 0.5
            inp = (torch.where(alt, xf[ix], x[ix]).float() - xm) / xs
            target = (torch.where(alt, yf[ix], y[ix]).float() - ym) / ys
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(inp).float()
                loss = F.smooth_l1_loss(
                    pred, target, beta=0.75
                ) + 0.5 * F.smooth_l1_loss(pred[:, 0], target[:, 0], beta=0.75)
                loss += 0.25 * (1 - F.cosine_similarity(pred, target, dim=-1).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(ix)
        if epoch % 5 == 0:
            print(epoch, float(total / len(x)), flush=True)
    obj = dict(
        config=cfg,
        state={k: v.detach().cpu().half() for k, v in net.state_dict().items()},
        xmean=xmean,
        xsd=xsd,
        ymean=ymean,
        ysd=ysd,
    )
    torch.save(obj, a.out / "map.pt")
    mapping = DistilledView(obj, d)
    ids, features = read(a.val_source or a.source, "Validation")
    with torch.inference_mode():
        mapped = torch.cat([mapping(t.to(d)).cpu() for t in features.split(128)])
    torch.save(dict(ids=ids, features=mapped), a.out / "Validation.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "target", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--val-source", type=Path)
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--seed", type=int, default=19277)
    run(p.parse_args())
