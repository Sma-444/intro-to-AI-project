"""Frozen image-only DINOv2 features shared by training and inference."""

from pathlib import Path
import json

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import (
    AutoModel,
    ConvNextV2Config,
    ConvNextV2Model,
    Dinov2Config,
    Dinov2Model,
)


class Images(Dataset):
    def __init__(self, paths, size):
        self.paths = paths
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (size, size), interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def pack_weights(model, precision):
    state, scales, shapes, bitspec = {}, {}, {}, {}
    for name, tensor in model.state_dict().items():
        x = tensor.detach().cpu().float()
        if precision in ("int5", "int6") and x.ndim == 2 and x.numel() >= 4096:
            bits = int(precision[-1])
            maxq = 2 ** (bits - 1) - 1
            shapes[name] = tuple(x.shape)
            bitspec[name] = bits
            blocks = F.pad(x.flatten(), (0, (-x.numel()) % 64)).reshape(-1, 64)
            scale = (blocks.abs().amax(1, keepdim=True) / maxq).clamp_min(1e-8).half()
            q = (blocks / scale.float().clamp_min(1e-8)).round().clamp(
                -maxq, maxq
            ).long() + maxq
            groups = q.reshape(-1, 8)
            packed = (groups << (bits * torch.arange(8))).sum(1)
            state[name] = ((packed[:, None] >> (8 * torch.arange(bits))) & 255).to(
                torch.uint8
            )
            scales[name] = scale
        elif precision == "int4" and x.ndim == 2 and x.numel() >= 4096:
            shapes[name] = tuple(x.shape)
            blocks = F.pad(x.flatten(), (0, (-x.numel()) % 64)).view(-1, 64)
            scale = (blocks.abs().amax(1, keepdim=True) / 7).clamp_min(1e-8).half()
            q = (blocks / scale.float().clamp_min(1e-8)).round().clamp(-7, 7).to(
                torch.int16
            ) + 8
            state[name] = (q[:, ::2] | (q[:, 1::2] << 4)).to(torch.uint8)
            scales[name] = scale
        elif (
            precision in ("int8", "int4", "int5", "int6")
            and x.ndim >= 2
            and x.numel() >= 4096
        ):
            axes = tuple(range(1, x.ndim))
            scale = (x.abs().amax(axes, keepdim=True) / 127).clamp_min(1e-9)
            state[name] = (x / scale).round().clamp(-127, 127).to(torch.int8)
            scales[name] = scale
        else:
            state[name] = x.half()
    cfg = model.config.to_dict() if hasattr(model, "config") else model.caption_config
    return dict(
        config=cfg, encoder=state, scales=scales, shapes=shapes, bitspec=bitspec
    )


def make_bundle(source, precision):
    cfgpath = Path(source) / "config.json"
    cfg = json.loads(cfgpath.read_text()) if cfgpath.is_file() else {}
    if cfg.get("model_type") == "vitpose":
        from safetensors import safe_open
        from transformers import VitPoseBackbone, VitPoseBackboneConfig

        model = VitPoseBackbone(VitPoseBackboneConfig.from_dict(cfg["backbone_config"]))
        with safe_open(str(Path(source) / "model.safetensors"), framework="pt") as f:
            state = {
                k[len("backbone.") :]: f.get_tensor(k)
                for k in f.keys()
                if k.startswith("backbone.")
            }
        model.load_state_dict(state)
    elif cfg.get("architecture", "").endswith("_dinov3"):
        from safetensors.torch import load_file

        model = v3_model(cfg["architecture"])
        model.load_state_dict(load_file(str(Path(source) / "model.safetensors")))
    else:
        model = AutoModel.from_pretrained(source)
    return pack_weights(model, precision)


def v3_model(architecture):
    import timm

    model = timm.create_model(architecture, num_classes=0, pretrained=False)
    model.caption_config = dict(model_type="dinov3", architecture=architecture)
    return model


def restore_encoder(bundle):
    config = bundle["config"]
    if config["model_type"] == "dinov2":
        model = Dinov2Model(Dinov2Config.from_dict(config))
    elif config["model_type"] == "vitpose_backbone":
        from transformers import VitPoseBackbone, VitPoseBackboneConfig

        model = VitPoseBackbone(VitPoseBackboneConfig.from_dict(config))
    elif config["model_type"] == "dinov3":
        model = v3_model(config["architecture"])
    else:
        model = ConvNextV2Model(ConvNextV2Config.from_dict(config))
    scales = bundle.get("scales", {})
    state = {}
    for k, v in bundle["encoder"].items():
        if k in bundle.get("bitspec", {}):
            bits = bundle["bitspec"][k]
            packed = (v.long() << (8 * torch.arange(bits))).sum(1)
            q = (
                (packed[:, None] >> (bits * torch.arange(8))) & (2**bits - 1)
            ).float() - (2 ** (bits - 1) - 1)
            shape = bundle["shapes"][k]
            state[k] = (
                (q.reshape(-1, 64) * scales[k])
                .flatten()[: shape[0] * shape[1]]
                .reshape(shape)
            )
        elif k in bundle.get("shapes", {}):
            shape = bundle["shapes"][k]
            blocks = torch.stack((v & 15, v >> 4), dim=-1).flatten(1).float() - 8
            state[k] = (blocks * scales[k]).flatten()[: shape[0] * shape[1]].view(shape)
        else:
            state[k] = v.float() * scales[k] if k in scales else v
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def pool_map(feature):
    return F.adaptive_avg_pool2d(feature, (6, 6)).flatten(2).transpose(1, 2)


def visual_tokens(model, images, size, levels):
    if levels == "dense":
        depth = model.config.num_hidden_layers
        out = model(images, output_hidden_states=True)
        chunks = []
        for z in (
            out.hidden_states[depth // 3],
            out.hidden_states[2 * depth // 3],
            out.last_hidden_state,
        ):
            fmap = (
                z[:, 1:]
                .transpose(1, 2)
                .reshape(len(z), z.size(-1), size // 14, size // 14)
            )
            grid = F.adaptive_avg_pool2d(fmap, (12, 12)).flatten(2).transpose(1, 2)
            val = torch.cat([z[:, :1], grid], 1).float()
            chunks.append(F.layer_norm(val, (val.size(-1),)))
        return torch.cat(chunks, -1)
    if levels == "region":
        from region import region_tokens

        return region_tokens(model, images, size)
    if hasattr(model, "caption_config"):
        depth = len(model.blocks)
        take = (
            [depth // 3 - 1, 2 * depth // 3 - 1, depth - 1]
            if levels == "multi"
            else [depth - 1]
        )
        pairs = model.forward_intermediates(
            images, indices=take, return_prefix_tokens=True, intermediates_only=True
        )
        blocks = [
            torch.cat([prefix[:, :1], pool_map(feature)], dim=1)
            for feature, prefix in pairs
        ]
    elif model.config.model_type == "vitpose_backbone":
        inp = F.interpolate(
            images, (256, 192), mode="bilinear", align_corners=False, antialias=True
        )
        domains = torch.zeros(len(images), device=images.device, dtype=torch.long)
        out = model(inp, dataset_index=domains, output_hidden_states=True)
        states = (
            [out.hidden_states[i] for i in (4, 8, 12)]
            if levels == "multi"
            else [out.feature_maps[-1]]
        )
        blocks = []
        for z in states:
            fmap = z.transpose(1, 2).reshape(len(z), z.size(-1), 16, 12)
            blocks.append(torch.cat([z.mean(1, keepdim=True), pool_map(fmap)], 1))
    elif model.config.model_type == "dinov2":
        out = model(images, output_hidden_states=levels == "multi")
        layers = [out.last_hidden_state]
        if levels == "multi":
            depth = model.config.num_hidden_layers
            layers = [
                out.hidden_states[depth // 3],
                out.hidden_states[2 * depth // 3],
                *layers,
            ]
        blocks = []
        for x in layers:
            patches = (
                x[:, 1:]
                .transpose(1, 2)
                .reshape(len(x), x.size(-1), size // 14, size // 14)
            )
            blocks.append(torch.cat([x[:, :1], pool_map(patches)], dim=1))
    else:
        out = model(images, output_hidden_states=True)
        maps = out.hidden_states[-3:] if levels == "multi" else [out.last_hidden_state]
        blocks = [
            torch.cat([x.mean((2, 3))[:, None], pool_map(x)], dim=1) for x in maps
        ]
    if levels == "multi":
        blocks = [F.layer_norm(x.float(), (x.size(-1),)) for x in blocks]
    return torch.cat(blocks, dim=-1)


@torch.inference_mode()
def encode(model, paths, size, batch, workers, device, levels="last", flip=False):
    loader = DataLoader(
        Images(paths, size),
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    model.to(device)
    result = []
    for images in loader:
        with torch.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            images = images.to(device, non_blocking=True)
            if flip:
                images = images.flip(-1)
            result.append(visual_tokens(model, images, size, levels).half().cpu())
    return torch.cat(result)


def paths_for(root, split):
    return sorted((Path(root) / split).glob("*.jpg"))


def encode_view(model, paths, config, batch, workers, device):
    """Average spatially aligned image views; each row retains its input image ID."""
    views = config.get("augment", [[config["size"], False]])
    total = None
    for resolution, flipped in views:
        f = encode(
            model,
            paths,
            resolution,
            batch,
            workers,
            device,
            config["levels"],
            flip=flipped,
        )
        if flipped:
            side = int((f.size(1) - 1) ** 0.5)
            grid = f[:, 1:].reshape(len(f), side, side, -1).flip(2).flatten(1, 2)
            f = torch.cat([f[:, :1], grid], 1)
        if total is None:
            total = f.float()
        else:
            total.add_(f)
    averaged = (total / len(views)).half()
    if config.get("focus"):
        from focus import crop_features, blend

        local = crop_features(model, paths, averaged, config, batch, workers, device)
        return blend(averaged, local, config["focus"])
    return averaged
