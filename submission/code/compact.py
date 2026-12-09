"""Per-output-channel 8-bit storage for trained heads, with explicit inference restoration."""

import torch


def compact(state):
    result = {}
    scales = {}
    for key, value in state.items():
        x = value.detach().cpu().float()
        if x.ndim == 2 and x.numel() >= 4096:
            scale = (x.abs().amax(1, keepdim=True) / 127).clamp_min(1e-8).half()
            result[key] = (
                (x / scale.float().clamp_min(1e-8))
                .round()
                .clamp(-127, 127)
                .to(torch.int8)
            )
            scales[key] = scale
        else:
            result[key] = value
    return dict(tensors=result, scales=scales)


def expand_state(packed):
    if "tensors" not in packed:
        return packed
    return {
        k: v.float() * packed["scales"][k] if k in packed["scales"] else v
        for k, v in packed["tensors"].items()
    }
