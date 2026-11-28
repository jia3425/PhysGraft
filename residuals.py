from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from adapters import (
    FIELDS,
    Masks,
    project_single_species,
    project_species,
    project_temperature,
)
from mac import DT, SIGMA_U, SIGMA_V, Kit, momentum

BETA = 10.0
D = 0.002
K1, K2, GAMMA = 1.2, 0.8, 9.0
HEAT = 1.0
NODE = 1.0 / 64


def flow_bracket(
    kit: Kit, u: Tensor, v: Tensor, un: Tensor, vn: Tensor, temperature: Tensor | None
) -> tuple[Tensor, Tensor]:
    force_v = None if temperature is None else BETA * kit.maps.to_vfaces(temperature.double())
    fu, fv = momentum(kit.geo, u, v, force_v=force_v)
    return (u - un) / DT - fu, (v - vn) / DT - fv


def flow_terms(
    kit: Kit, u: Tensor, v: Tensor, un: Tensor, vn: Tensor, temperature: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    u, v, un, vn = u.double(), v.double(), un.double(), vn.double()
    bu, bv = flow_bracket(kit, u, v, un, vn, temperature)
    ru, rv = kit.projector.project_linear(bu, bv)
    ju = ((DT * ru / SIGMA_U).square() * kit.mask_u).sum(dim=(-2, -1)) / kit.geo.count_u
    jv = ((DT * rv / SIGMA_V).square() * kit.mask_v).sum(dim=(-2, -1)) / kit.geo.count_v
    return ju, jv, kit.projector.implied_pressure(bu, bv)


def implied_pressure(
    kit: Kit, u: Tensor, v: Tensor, un: Tensor, vn: Tensor, temperature: Tensor | None
) -> Tensor:
    u, v, un, vn = u.double(), v.double(), un.double(), vn.double()
    bu, bv = flow_bracket(kit, u, v, un, vn, temperature)
    return kit.projector.implied_pressure(bu, bv)


def _ddx(f: Tensor) -> Tensor:
    p = F.pad(f, (1, 1, 1, 1), mode="replicate")
    return (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]) / (2.0 * NODE)


def _ddy(f: Tensor) -> Tensor:
    p = F.pad(f, (1, 1, 1, 1), mode="replicate")
    return (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]) / (2.0 * NODE)


def advection(u: Tensor, v: Tensor, f: Tensor) -> Tensor:
    return 0.5 * ((u * _ddx(f) + v * _ddy(f)) + (_ddx(u * f) + _ddy(v * f)))


def laplacian(f: Tensor) -> Tensor:
    p = F.pad(f, (1, 1, 1, 1), mode="replicate")
    centre = p[:, :, 1:-1, 1:-1]
    return (p[:, :, 1:-1, 2:] - 2.0 * centre + p[:, :, 1:-1, :-2]) / (NODE * NODE) + (
        p[:, :, 2:, 1:-1] - 2.0 * centre + p[:, :, :-2, 1:-1]
    ) / (NODE * NODE)


def rates(species: Tensor, temperature: Tensor) -> tuple[Tensor, Tensor]:
    k1 = K1 * (1.0 + GAMMA * temperature)
    k2 = K2 * (1.0 + GAMMA * temperature)
    return k1 * species[:, 0:1] * species[:, 1:2], k2 * species[:, 2:3]


def field_residual(
    masks: Masks, previous: Tensor, candidate: Tensor, u: Tensor, v: Tensor, r1: Tensor, r2: Tensor
) -> tuple[Tensor, Tensor]:
    species, temperature = candidate[:, :4], candidate[:, 4:5]
    transport = (
        advection(u, v, species)
        - D * laplacian(species)
        - torch.cat([-r1, -r1, r1 - r2, r2], dim=1)
    )
    species_rhs = project_species(previous[:, :4] - DT * transport, masks)
    temperature_rhs = project_temperature(
        previous[:, 4:5]
        - DT * ((advection(u, v, temperature) - D * laplacian(temperature)) - HEAT * r1),
        masks.obstacle,
    )
    return (species - species_rhs) / DT, (temperature - temperature_rhs) / DT


def field_losses(
    masks: Masks, previous: Tensor, candidate: Tensor, u: Tensor, v: Tensor
) -> dict[str, Tensor]:
    r1, r2 = rates(candidate[:, :4], candidate[:, 4:5])
    rs, rt = field_residual(masks, previous, candidate, u, v, r1, r2)
    free = masks.species_free
    losses = {
        name: (rs[:, i : i + 1].square() * free[:, i : i + 1]).sum(dim=(1, 2, 3))
        / free[:, i : i + 1].sum(dim=(1, 2, 3))
        for i, name in enumerate(FIELDS[:4])
    }
    losses["T"] = (rt.square() * masks.temperature_free).sum(
        dim=(1, 2, 3)
    ) / masks.temperature_free.sum(dim=(1, 2, 3))
    return losses


def single_field_loss(
    masks: Masks,
    previous: Tensor,
    candidate: Tensor,
    held: Tensor,
    u: Tensor,
    v: Tensor,
    index: int,
) -> Tensor:
    if index < 4:
        species = torch.cat(
            [candidate[:, g : g + 1] if g == index else held[:, g : g + 1] for g in range(4)],
            dim=1,
        )
        r1, r2 = rates(species, held[:, 4:5])
        source = (-r1, -r1, r1 - r2, r2)[index]
        field = candidate[:, index : index + 1]
        transport = advection(u, v, field) - D * laplacian(field) - source
        rhs = project_single_species(previous[:, index : index + 1] - DT * transport, index, masks)
        res = (field - rhs) / DT
        free = masks.species_free[:, index : index + 1]
        return (res.square() * free).sum(dim=(1, 2, 3)) / free.sum(dim=(1, 2, 3))
    temperature = candidate[:, 4:5]
    r1, _ = rates(held[:, :4], temperature)
    rhs = project_temperature(
        previous[:, 4:5]
        - DT * ((advection(u, v, temperature) - D * laplacian(temperature)) - HEAT * r1),
        masks.obstacle,
    )
    res = (temperature - rhs) / DT
    return (res.square() * masks.temperature_free).sum(dim=(1, 2, 3)) / masks.temperature_free.sum(
        dim=(1, 2, 3)
    )
