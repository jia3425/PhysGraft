from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from backbone import DELTA_SCALE, Backbone, load_backbone
from mac import Kit

LORA_RANK, ADAPTER_RANK, SEED = 4, 12, 7
Frame = tuple[Tensor, Tensor, Tensor]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LoRA(nn.Module):
    def __init__(self, out_features: int, in_features: int, rank: int = LORA_RANK) -> None:
        super().__init__()
        self.lora_down = nn.Parameter(torch.empty(rank, in_features))
        self.lora_up = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_down, a=5**0.5)

    def forward(self, base_weight: Tensor) -> Tensor:
        return base_weight + self.lora_up @ self.lora_down


class FlowAdapter(nn.Module):
    def __init__(self, in_channels: int = 29, rank: int = ADAPTER_RANK) -> None:
        super().__init__()
        self.down = nn.Conv2d(in_channels, rank, kernel_size=1, bias=False)
        self.spatial = nn.Conv2d(rank, rank, kernel_size=3, padding=1, groups=rank, bias=False)
        self.act = nn.GELU()
        self.up = nn.Conv2d(rank, 3, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.spatial.weight)
        with torch.no_grad():
            self.spatial.weight[:, 0, 1, 1] = 1.0
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.act(self.spatial(self.act(self.down(x)))))


class InputConvolution(nn.Module):
    def __init__(self, base: nn.Conv2d) -> None:
        super().__init__()
        self.base = base
        self.split = base.in_channels
        self.connection = nn.Conv2d(
            1,
            base.out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        with torch.no_grad():
            self.connection.weight.zero_()

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x[:, : self.split]) + self.connection(x[:, self.split :])


class FlowNet:
    def __init__(
        self, backbone_state: dict[str, Tensor], device: torch.device | str, *, two_way: bool
    ) -> None:
        self.device = torch.device(device)
        self.backbone = Backbone()
        self.adapter = FlowAdapter()
        for module, name in self.backbone.lora_targets():
            out_features, in_features = getattr(module, name).shape
            parametrize.register_parametrization(
                module, name, LoRA(out_features, in_features), unsafe=True
            )
        load_backbone(self.backbone, backbone_state)
        self.backbone.to(self.device).eval()
        self.adapter.to(self.device).eval()
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad_("lora_" in name)
        self.static = torch.zeros(14, 65, 257, device=self.device)  # static context channels
        self.chi: InputConvolution | None = None
        if two_way:
            stem0 = self.backbone.stem[0]
            assert isinstance(stem0, nn.Conv2d)
            self.chi = InputConvolution(stem0)
            self.backbone.stem[0] = self.chi
            self.chi.connection.weight.requires_grad_(True)

    def parameters(self) -> dict[str, Tensor]:
        named: dict[str, Tensor] = {}
        if self.chi is not None:
            named["chi.weight"] = self.chi.connection.weight
        for name, parameter in self.backbone.named_parameters():
            if "lora_" in name:
                short = (
                    name.replace("transformer.", "")
                    .replace("parametrizations.", "")
                    .replace(".0.lora_", ".")
                )
                named["lora." + short] = parameter
        named.update({f"flow_adapter.{n}": p for n, p in self.adapter.named_parameters()})
        return named

    def load(self, state: dict[str, Tensor], *, allow_missing_chi: bool = False) -> None:
        named = self.parameters()
        allowed_missing = {"chi.weight"} if allow_missing_chi else set()
        if set(state) - set(named) or (set(named) - set(state)) - allowed_missing:
            raise ValueError("flow weights do not match the flow modules")
        with torch.no_grad():
            for name, parameter in named.items():
                if name in state:
                    parameter.copy_(state[name].to(parameter.device))

    def predict(
        self, history: tuple[Frame, Frame, Frame, Frame], temperature: Tensor | None = None
    ) -> Frame:
        batch = history[-1][0].shape[0]
        static = self.static.unsqueeze(0).expand(batch, -1, -1, -1)
        backbone_input = torch.cat(
            [field for frame in history for field in frame] + [static], dim=1
        )
        network_input = (
            backbone_input
            if temperature is None
            else torch.cat((backbone_input, temperature), dim=1)
        )
        with parametrize.cached():
            raw_delta = self.backbone(network_input)
        base_delta = raw_delta / DELTA_SCALE
        last = history[-1]
        base = [last[i] + base_delta[:, i : i + 1] for i in range(3)]
        delta = self.adapter(torch.cat((backbone_input, base_delta), dim=1))
        u, v, p = (base[i] + delta[:, i : i + 1] for i in range(3))
        return u, v, p


def nodal_bc(u: Tensor, v: Tensor, p: Tensor, solid: Tensor) -> Frame:
    u, v, p = u.clone(), v.clone(), p.clone()
    u[..., :, 0] = 1.0
    v[..., :, 0] = 0.0
    u[..., :, -1] = u[..., :, -2]
    v[..., :, -1] = v[..., :, -2]
    p[..., :, -1] = 0.0
    u[..., 0, :] = 0.0
    v[..., 0, :] = 0.0
    u[..., -1, :] = 0.0
    v[..., -1, :] = 0.0
    p[..., :, 0] = p[..., :, 1]
    p[..., 0, :] = p[..., 1, :]
    p[..., -1, :] = p[..., -2, :]
    u.masked_fill_(solid, 0.0)
    v.masked_fill_(solid, 0.0)
    p.masked_fill_(solid, 0.0)
    return u, v, p


class State(NamedTuple):
    history: tuple[Frame, Frame, Frame, Frame]
    mac_u: Tensor
    mac_v: Tensor
    fields: Tensor | None


def flow_step(kit: Kit, net: FlowNet, state: State, solid: Tensor) -> tuple[Frame, Tensor, Tensor]:
    if net.chi is None:
        temperature = None
    else:
        assert state.fields is not None
        temperature = state.fields[:, 4:5]
    u, v, p = nodal_bc(*net.predict(state.history, temperature), solid)
    last = state.history[-1]
    eu, ev = kit.maps.to_faces((u - last[0])[:, 0], (v - last[1])[:, 0])
    pu, pv = kit.projector.project_linear(state.mac_u + eu.double(), state.mac_v + ev.double())
    mu, mv = pu + kit.projector.c_bc[0], pv + kit.projector.c_bc[1]
    nu_, nv_ = kit.maps.to_nodes(mu, mv)
    return (nu_.float()[:, None], nv_.float()[:, None], p), mu, mv


def _cat_frames(frames: list[Frame]) -> Frame:
    return (
        torch.cat([f[0] for f in frames]),
        torch.cat([f[1] for f in frames]),
        torch.cat([f[2] for f in frames]),
    )


def stack(states: list[State]) -> State:
    history = (
        _cat_frames([s.history[0] for s in states]),
        _cat_frames([s.history[1] for s in states]),
        _cat_frames([s.history[2] for s in states]),
        _cat_frames([s.history[3] for s in states]),
    )
    fields: Tensor | None = None
    if states[0].fields is not None:
        tensors = [s.fields for s in states]
        assert all(f is not None for f in tensors)
        fields = torch.cat([f for f in tensors if f is not None])
    return State(
        history,
        torch.cat([s.mac_u for s in states]),
        torch.cat([s.mac_v for s in states]),
        fields,
    )


def detached(state: State, row: int | None = None) -> State:
    def copy(x: Tensor) -> Tensor:
        return (x if row is None else x[row : row + 1]).detach().clone()

    def copy_frame(frame: Frame) -> Frame:
        return (copy(frame[0]), copy(frame[1]), copy(frame[2]))

    h = state.history
    return State(
        (copy_frame(h[0]), copy_frame(h[1]), copy_frame(h[2]), copy_frame(h[3])),
        copy(state.mac_u),
        copy(state.mac_v),
        None if state.fields is None else copy(state.fields),
    )


def load_state(path: str | Path, device: Any = "cpu") -> dict[str, Tensor]:
    return dict(torch.load(path, map_location=device, weights_only=True))
