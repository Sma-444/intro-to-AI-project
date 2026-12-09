"""Estimate a salient crop from image features and align it to the full-frame grid."""

from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from vision import Images, visual_tokens


class Crops(Images):
    def __init__(self, paths, size, centers, fraction):
        super().__init__(paths, size)
        self.centers = centers
        self.fraction = fraction

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as pic:
            w, h = pic.size
            cx, cy = self.centers[index].tolist()
            extent = self.fraction / 2
            box = (
                round((cx - extent) * w),
                round((cy - extent) * h),
                round((cx + extent) * w),
                round((cy + extent) * h),
            )
            return self.transform(pic.convert("RGB").crop(box))


@torch.inference_mode()
def crop_features(model, paths, base, conf, batch, workers, device):
    s = int((base.size(1) - 1) ** 0.5)
    centers = []
    radius = conf.get("fraction", 0.72) / 2
    axis = (torch.arange(s) + 0.5) / s
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    prior = -2.0 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    for chunk in base.split(96):
        region = F.normalize(chunk[:, 1:, :768].float(), dim=-1).reshape(-1, s, s, 768)
        boundary = F.normalize(
            torch.cat(
                [region[:, 0], region[:, -1], region[:, :, 0], region[:, :, -1]], 1
            ).mean(1)
        )
        score = -(region * boundary[:, None, None]).sum(-1)
        score = (score - score.mean((1, 2), keepdim=True)) / score.std(
            (1, 2), keepdim=True
        ).clamp_min(0.025)
        weights = (1.35 * score + prior).flatten(1).softmax(1).reshape(-1, s, s)
        centers.append(
            torch.stack(
                [(weights * xx).sum((1, 2)), (weights * yy).sum((1, 2))], 1
            ).clamp(radius, 1 - radius)
        )
    centers = torch.cat(centers)
    loader = DataLoader(
        Crops(paths, conf["size"], centers, radius * 2),
        batch_size=batch,
        num_workers=workers,
    )
    positions = torch.stack([xx, yy], -1).to(device)
    out = []
    start = 0
    for pixels in loader:
        cur = centers[start : start + len(pixels)].to(device)
        start += len(pixels)
        with torch.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            v = visual_tokens(model, pixels.to(device), conf["size"], conf["levels"])
        grid = v[:, 1:].reshape(len(v), s, s, -1).permute(0, 3, 1, 2).float()
        loc = (positions[None] - cur[:, None, None]) / radius
        aligned = F.grid_sample(grid, loc, align_corners=False, padding_mode="border")
        out.append(
            torch.cat([v[:, :1].float(), aligned.flatten(2).transpose(1, 2)], 1)
            .half()
            .cpu()
        )
    return torch.cat(out)


def blend(base, local, weight):
    return torch.cat(
        [
            ((1 - weight) * a.float() + weight * b.float()).half()
            for a, b in zip(base.split(80), local.split(80))
        ]
    )


if __name__ == "__main__":
    import argparse, json
    from vision import make_bundle, restore_encoder, paths_for
    from delta import apply_delta

    p = argparse.ArgumentParser()
    for field in ("data", "recipe", "cache"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--view", required=True)
    args = p.parse_args()
    r = json.loads(args.recipe.read_text())
    cfg = r["views"][args.view]

    def restore(key):
        src = r["encoders"][key]
        if "delta" in src:
            return apply_delta(
                restore(src["parent"]), torch.load(src["delta"], map_location="cpu")
            )
        return restore_encoder(
            torch.load(src["bundle"], map_location="cpu")
            if "bundle" in src
            else make_bundle(src["source"], src["precision"])
        )

    enc = restore(cfg["encoder"]).cuda()
    source = torch.load(args.cache / "Validation.pt", map_location="cpu")
    paths = paths_for(args.data, "Validation")
    assert [p.stem for p in paths] == source["ids"]
    cropped = crop_features(
        enc, paths, source["features"], cfg, 80, 6, torch.device("cuda")
    )
    for weight in [0.25, 0.50]:
        folder = Path("runs") / (args.view + "focus" + str(int(100 * weight)))
        folder.mkdir(exist_ok=True)
        torch.save(
            dict(
                ids=source["ids"], features=blend(source["features"], cropped, weight)
            ),
            folder / "Validation.pt",
        )
