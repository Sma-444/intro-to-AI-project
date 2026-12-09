"""Fuse a full-image view, four overlapping crops and local color measurements."""

import torch
from torch.nn import functional as F


def region_tokens(model, images, size):
    from vision import visual_tokens

    full = visual_tokens(model, images, size, "multi")
    side = (size * 2) // 3
    crop_size = 224
    quadrants = []
    for iy in range(2):
        for ix in range(2):
            y = iy * (size - side)
            x = ix * (size - side)
            sample = F.interpolate(
                images[:, :, y : y + side, x : x + side],
                size=(crop_size, crop_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            local = visual_tokens(model, sample, crop_size, "last")
            fmap = local[:, 1:].reshape(len(images), 6, 6, -1).permute(0, 3, 1, 2)
            oy, ox = iy, ix
            tile = F.adaptive_avg_pool2d(fmap[:, :, oy : oy + 5, ox : ox + 5], 3)
            quadrants.append((local[:, 0], tile))
    top = torch.cat((quadrants[0][1], quadrants[1][1]), dim=3)
    bottom = torch.cat((quadrants[2][1], quadrants[3][1]), dim=3)
    grid = torch.cat((top, bottom), dim=2).flatten(2).transpose(1, 2)
    cls = torch.stack([q[0] for q in quadrants]).mean(0)[:, None]
    local = F.layer_norm(torch.cat((cls, grid), 1).float(), (grid.shape[-1],))
    # RGB histograms use a fixed 4 x 4 x 4 color cube for every spatial cell.
    colors = F.interpolate(images.float(), size=(96, 96), mode="area")
    means = colors.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = colors.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    bins = ((colors * std + means).clamp(0, 0.9999) * 4).long()
    index = bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2]
    hist = F.one_hot(index, 64).permute(0, 3, 1, 2).float()
    color = torch.cat(
        [
            hist.mean((2, 3))[:, None],
            F.adaptive_avg_pool2d(hist, 6).flatten(2).transpose(1, 2),
        ],
        dim=1,
    )
    color = F.layer_norm(color.sqrt(), (64,))
    return torch.cat([full, local, color.repeat(1, 1, 2)], dim=-1)
