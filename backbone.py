from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

IN_CHANNELS, HIDDEN, HEADS, DEPTH, PATCH = 26, 64, 4, 2, 8
DELTA_SCALE = 1000.0


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, HIDDEN, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(HIDDEN, HIDDEN, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.patch_embed = nn.Conv2d(HIDDEN, HIDDEN, kernel_size=PATCH, stride=PATCH)
        layer = nn.TransformerEncoderLayer(
            d_model=HIDDEN,
            nhead=HEADS,
            dim_feedforward=2 * HIDDEN,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=DEPTH, enable_nested_tensor=False
        )
        self.unpatch = nn.ConvTranspose2d(HIDDEN, HIDDEN, kernel_size=PATCH, stride=PATCH)
        self.decoder = nn.Sequential(
            nn.Conv2d(HIDDEN, HIDDEN, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(HIDDEN, 3, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        x = self.stem(x)
        pad_h, pad_w = (PATCH - height % PATCH) % PATCH, (PATCH - width % PATCH) % PATCH
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        x = self.patch_embed(x)
        batch, channels, patch_h, patch_w = x.shape
        tokens = self.transformer(x.flatten(2).transpose(1, 2))
        x = tokens.transpose(1, 2).reshape(batch, channels, patch_h, patch_w)
        x = self.unpatch(x)
        if pad_h or pad_w:
            x = x[:, :, :height, :width]
        return self.decoder(x)

    def lora_targets(self) -> list[tuple[nn.Module, str]]:
        points: list[tuple[nn.Module, str]] = []
        for layer in self.transformer.layers:
            points += [
                (layer.self_attn, "in_proj_weight"),
                (layer.self_attn.out_proj, "weight"),
                (layer.linear1, "weight"),
                (layer.linear2, "weight"),
            ]
        return points


def load_backbone(model: Backbone, state: dict[str, torch.Tensor]) -> None:
    names = {id(module): name for name, module in model.named_modules()}
    targets = {f"{names[id(module)]}.{attr}" for module, attr in model.lora_targets()}
    remapped = {}
    for key, value in state.items():
        if key in targets:
            module_name, _, attr = key.rpartition(".")
            key = f"{module_name}.parametrizations.{attr}.original"
        remapped[key] = value
    result = model.load_state_dict(remapped, strict=False)
    missing = [k for k in result.missing_keys if "lora_" not in k]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"backbone weights do not match: missing {missing}, unexpected {result.unexpected_keys}"
        )
