from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

FIELDS = ("A", "B", "I", "C", "T")
RANK = 8
B_CYLINDER = 3.0
_BASE = ("c", "c_xp", "c_xm", "c_yp", "c_ym", "uc_xp", "uc_xm", "vc_yp", "vc_ym")
PRODUCTS = {
    "A": ("ab", "i", "t_ab"),
    "B": ("ab", "i", "t_ab"),
    "I": ("ab", "t_ab", "t_i"),
    "C": ("ab", "i", "t_i"),
    "T": ("ab", "i", "t_ab"),
}
WIDE = {"A": 0, "B": 0, "I": 16, "C": 8, "T": 0}


class Masks(NamedTuple):
    obstacle: Tensor
    inlet: Tensor
    upstream: Tensor
    species_free: Tensor
    temperature_free: Tensor
    initial: Tensor


def case_masks() -> dict[str, np.ndarray]:
    x, y = np.linspace(0.0, 4.0, 257), np.linspace(0.0, 1.0, 65)
    xx, yy = np.meshgrid(x, y)
    obstacle = (np.abs(xx - 1.0) <= 0.1) & (np.abs(yy - 0.5) <= 0.1)
    fluid = ~obstacle
    inlet = np.zeros_like(fluid)
    inlet[:, 0] = fluid[:, 0]
    interior = fluid.copy()
    interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
    interior[:, 1:] &= fluid[:, :-1]
    interior[:, :-1] &= fluid[:, 1:]
    interior[1:, :] &= fluid[:-1, :]
    interior[:-1, :] &= fluid[1:, :]
    occupied = np.any(obstacle, axis=0)
    upstream = np.broadcast_to(x < x[occupied].min(), obstacle.shape) & fluid
    return {
        "obstacle": obstacle,
        "fluid": fluid,
        "inlet": inlet,
        "interior": interior,
        "upstream": upstream,
    }


def _expand(mask: Tensor, like: Tensor) -> Tensor:
    return mask.to(like.dtype).expand(like.shape[0], 4, *like.shape[-2:])


def project_species(species: Tensor, masks: Masks) -> Tensor:
    obstacle, inlet, upstream = (
        _expand(masks.obstacle, species),
        _expand(masks.inlet, species),
        _expand(masks.upstream, species),
    )
    projected = species.clamp(0.0, 1.0)
    solid_target = torch.zeros_like(projected)
    solid_target[:, 1:2] = B_CYLINDER
    inlet_target = torch.zeros_like(projected)
    inlet_target[:, 0:1] = 1.0
    projected = torch.where(obstacle > 0.5, solid_target, projected)
    projected = torch.where(inlet > 0.5, inlet_target, projected)
    bic = torch.where(
        upstream[:, 1:4] > 0.5, torch.zeros_like(projected[:, 1:4]), projected[:, 1:4]
    )
    return torch.cat([projected[:, 0:1], bic], dim=1)


def project_single_species(field: Tensor, index: int, masks: Masks) -> Tensor:
    obstacle = masks.obstacle.to(field.dtype).expand_as(field)
    inlet = masks.inlet.to(field.dtype).expand_as(field)
    projected = field.clamp(0.0, 1.0)
    solid = torch.full_like(projected, B_CYLINDER) if index == 1 else torch.zeros_like(projected)
    inlet_target = torch.ones_like(projected) if index == 0 else torch.zeros_like(projected)
    projected = torch.where(obstacle > 0.5, solid, projected)
    projected = torch.where(inlet > 0.5, inlet_target, projected)
    if index > 0:
        upstream = masks.upstream.to(field.dtype).expand_as(field)
        projected = torch.where(upstream > 0.5, torch.zeros_like(projected), projected)
    return projected


def project_temperature(temperature: Tensor, obstacle: Tensor) -> Tensor:
    wall = torch.full_like(temperature, 1.0)
    return torch.where(obstacle.to(temperature.dtype) > 0.5, wall, temperature)


def build_masks(device: torch.device | str) -> Masks:
    raw = case_masks()

    def t(name: str) -> Tensor:
        return (
            torch.from_numpy(np.asarray(raw[name], dtype=np.float32))
            .reshape(1, 1, 65, 257)
            .to(device)
        )

    obstacle, inlet, upstream, interior = t("obstacle"), t("inlet"), t("upstream"), t("interior")
    partial = Masks(obstacle, inlet, upstream, obstacle, obstacle, obstacle)
    species = torch.zeros(1, 4, 65, 257, device=interior.device)
    species[:, 0:1] = interior
    species = project_species(species, partial)
    temperature = torch.where(obstacle > 0.5, torch.ones_like(obstacle), torch.zeros_like(obstacle))
    initial = torch.cat((species, temperature), dim=1).detach()
    with torch.no_grad():
        step = project_species(torch.full_like(initial[:, :4], 0.75), partial) - project_species(
            torch.full_like(initial[:, :4], 0.25), partial
        )
        species_free = torch.isclose(step, torch.full_like(step, 0.5), rtol=0.0, atol=0.0).to(
            initial.dtype
        )
        step_t = project_temperature(
            torch.full_like(initial[:, 4:5], 0.75), obstacle
        ) - project_temperature(torch.full_like(initial[:, 4:5], 0.25), obstacle)
        temperature_free = torch.isclose(
            step_t, torch.full_like(step_t, 0.5), rtol=0.0, atol=0.0
        ).to(initial.dtype)
    return Masks(obstacle, inlet, upstream, species_free, temperature_free, initial)


def _neighbours(field: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    padded = F.pad(field, (1, 1, 1, 1), mode="replicate")
    return (
        padded[:, :, 1:-1, 2:],
        padded[:, :, 1:-1, :-2],
        padded[:, :, 2:, 1:-1],
        padded[:, :, :-2, 1:-1],
    )


def _wide_offsets(count: int) -> list[tuple[int, int]]:
    base = {(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)}
    offsets: list[tuple[int, int]] = []
    radius = 1
    while len(offsets) < count:
        offsets += [
            (dy, dx)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if max(abs(dy), abs(dx)) == radius and (dy, dx) not in base
        ]
        radius += 1
    return offsets[:count]


def _wide_stencil(field: Tensor, count: int) -> Tensor:
    offsets = _wide_offsets(count)
    radius = max(max(abs(dy), abs(dx)) for dy, dx in offsets)
    padded = F.pad(field, (radius,) * 4, mode="replicate")
    h, w = field.shape[-2], field.shape[-1]
    return torch.cat(
        [
            padded[:, :, radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            for dy, dx in offsets
        ],
        dim=1,
    )


def features(state: Tensor, u: Tensor, v: Tensor) -> dict[str, Tensor]:
    ab = state[:, 0:1] * state[:, 1:2]
    intermediate = state[:, 2:3]
    t_ab = state[:, 4:5] * ab
    t_i = state[:, 4:5] * intermediate
    u_xp, u_xm, _, _ = _neighbours(u)
    _, _, v_yp, v_ym = _neighbours(v)
    out = {}
    for position, name in enumerate(FIELDS):
        c = state[:, position : position + 1]
        c_xp, c_xm, c_yp, c_ym = _neighbours(c)
        channels = {
            "c": c,
            "c_xp": c_xp,
            "c_xm": c_xm,
            "c_yp": c_yp,
            "c_ym": c_ym,
            "uc_xp": (u + u_xp) * c_xp,
            "uc_xm": (u + u_xm) * c_xm,
            "vc_yp": (v + v_yp) * c_yp,
            "vc_ym": (v + v_ym) * c_ym,
            "ab": ab,
            "i": intermediate,
            "t_ab": t_ab,
            "t_i": t_i,
        }
        out[name] = torch.cat([channels[k] for k in _BASE + PRODUCTS[name]], dim=1)
    return out


class Head(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.lin = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
        self.down = nn.Conv2d(in_channels, RANK, kernel_size=1, bias=False)
        self.depthwise = nn.Conv2d(RANK, RANK, kernel_size=3, padding=1, groups=RANK, bias=False)
        self.dilated = nn.Conv2d(
            RANK, RANK, kernel_size=3, dilation=2, padding=2, groups=RANK, bias=False
        )
        self.up = nn.Conv2d(RANK, 1, kernel_size=1, bias=False)
        self.act = nn.GELU()
        nn.init.zeros_(self.lin.weight)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.depthwise.weight)
        with torch.no_grad():
            self.depthwise.weight[:, 0, 1, 1] = 1.0
        nn.init.zeros_(self.dilated.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.depthwise(self.act(self.down(x))))
        h = h + self.act(self.dilated(h))
        return self.lin(x) + self.up(h)


class Adapters(nn.Module):
    _obstacle: Tensor
    _inlet: Tensor
    _upstream: Tensor
    _species_free: Tensor
    _temperature_free: Tensor
    _initial: Tensor

    def __init__(self, masks: Masks) -> None:
        super().__init__()
        self.register_buffer("_obstacle", masks.obstacle, persistent=False)
        self.register_buffer("_inlet", masks.inlet, persistent=False)
        self.register_buffer("_upstream", masks.upstream, persistent=False)
        self.register_buffer("_species_free", masks.species_free, persistent=False)
        self.register_buffer("_temperature_free", masks.temperature_free, persistent=False)
        self.register_buffer("_initial", masks.initial, persistent=False)
        self._heads: dict[str, Head] = {}
        for name in FIELDS:
            head = Head(len(_BASE) + 3 + WIDE[name])
            setattr(self, f"adapter_{name}", head)
            self._heads[name] = head

    @property
    def masks(self) -> Masks:
        return Masks(
            self._obstacle,
            self._inlet,
            self._upstream,
            self._species_free,
            self._temperature_free,
            self._initial,
        )

    def forward(self, fields: Tensor, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        phi = features(fields, u, v)
        increments = []
        for position, name in enumerate(FIELDS):
            x = phi[name]
            if WIDE[name]:
                x = torch.cat(
                    (x, _wide_stencil(fields[:, position : position + 1], WIDE[name])), dim=1
                )
            increments.append(self._heads[name](x))
        raw = fields + torch.cat(increments, dim=1)
        masks = self.masks
        deployed = torch.cat(
            (
                project_species(raw[:, :4], masks),
                project_temperature(raw[:, 4:5], masks.obstacle),
            ),
            dim=1,
        )
        return deployed, raw

    def parameters_by_name(self) -> dict[str, Tensor]:
        return dict(self.named_parameters())

    def load(self, state: dict[str, Tensor]) -> None:
        named = self.parameters_by_name()
        if set(state) != set(named):
            raise ValueError("adapter weights do not match the five adapters")
        with torch.no_grad():
            for name, parameter in named.items():
                parameter.copy_(state[name].to(parameter.device))
