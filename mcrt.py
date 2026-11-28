from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor

from adapters import FIELDS, Adapters, case_masks
from flow import FlowNet, Frame, State, detached, flow_step, stack
from mac import Kit, representable
from residuals import field_losses, flow_terms, implied_pressure, single_field_loss

K, BATCH = 40, 2
LR, ETA_MIN = 1e-3, 1e-4
FLOW_UPDATES, FLOW_CLIP, FLOW_WEIGHT_DECAY = 15000, 200.0, 0.0
ANCHOR_START, ANCHOR_RAMP, ANCHOR_EVERY, MIXTURE_SEED, CHUNK = 5000, 5000, 1000, 7, 8
SELF_FRAMES, SELF_EVERY = 60, 100
ADAPTER_UPDATES, ADAPTER_CLIP, ADAPTER_WEIGHT_DECAY = 5000, 1.0, 1e-5
POOL_EVERY, MAX_START = 100, 80
T_RANGE = (-0.2, 2.0)
S_GRID = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.55)
FIELD_WEIGHTS = {"A": 0.0010586, "B": 0.25932, "I": 4.4685, "C": 24.092, "T": 0.19212}
PHASES: dict[str, dict[str, Any]] = {
    "passive_1": {"per_field": False, "even_visits": False, "s_high": 1.55},
    "passive_2": {"per_field": True, "even_visits": True, "s_high": 1.55},
    "twoway_2": {"per_field": True, "even_visits": True, "s_high": 1.2},
}


class Model:
    def __init__(self, kit: Kit, net: FlowNet, adapters: Adapters | None) -> None:
        self.kit, self.net, self.adapters = kit, net, adapters
        self.solid = torch.from_numpy(np.ascontiguousarray(case_masks()["obstacle"])).to(kit.device)
        self.two_way = net.chi is not None

    def _advance(self, state: State, train: bool) -> tuple[State, Tensor | None, Tensor | None]:
        view, mu, mv = flow_step(self.kit, self.net, state, self.solid)
        fields = None
        if self.two_way:
            assert self.adapters is not None and state.fields is not None
            fields, _ = self.adapters(state.fields, view[0], view[1])
        temperature = None if fields is None else fields[:, 4]
        ju = jv = None
        if train:
            ju, jv, p_cells = flow_terms(self.kit, mu, mv, state.mac_u, state.mac_v, temperature)
        else:
            p_cells = implied_pressure(self.kit, mu, mv, state.mac_u, state.mac_v, temperature)
        view = (view[0], view[1], self.kit.maps.pressure_to_nodes(p_cells).float()[:, None])
        h = state.history
        return State((h[1], h[2], h[3], view), mu, mv, fields), ju, jv

    def predict(self, state: State) -> State:
        return self._advance(state, train=False)[0]

    def step(self, state: State) -> tuple[State, Tensor, Tensor]:
        nxt, ju, jv = self._advance(state, train=True)
        assert ju is not None and jv is not None
        return nxt, ju, jv


def _frame_view(u: Tensor, v: Tensor, p: Tensor) -> Frame:
    return u.float()[None, None], v.float()[None, None], p[None, None]


def windows(kit: Kit, data: dict[str, np.ndarray]) -> list[State]:
    device = kit.device
    u = torch.as_tensor(data["u"], dtype=torch.float64, device=device)
    v = torch.as_tensor(data["v"], dtype=torch.float64, device=device)
    u0, v0 = representable(kit, u[:1], v[:1])
    u, v = torch.cat([u0, u[1:]]), torch.cat([v0, v[1:]])
    with torch.no_grad():
        nu_, nv_ = kit.maps.to_nodes(u, v)
        p_cells = implied_pressure(kit, u[1:], v[1:], u[:-1], v[:-1], None)
        p_nodes = torch.cat(
            [
                torch.as_tensor(data["p0"], device=device)[None],
                kit.maps.pressure_to_nodes(p_cells).float(),
            ]
        )
        pnu, pnv = kit.maps.to_nodes(
            torch.as_tensor(data["pre_u"], dtype=torch.float64, device=device),
            torch.as_tensor(data["pre_v"], dtype=torch.float64, device=device),
        )
        pre_p = torch.as_tensor(data["pre_p"], dtype=torch.float32, device=device)

    views = [_frame_view(pnu[k], pnv[k], pre_p[k]) for k in range(3)] + [
        _frame_view(nu_[k], nv_[k], p_nodes[k]) for k in range(121)
    ]
    q0n_u, q0n_v = kit.maps.to_nodes(
        torch.as_tensor(data["u"][0], device=device)[None],
        torch.as_tensor(data["v"][0], device=device)[None],
    )
    ref0 = _frame_view(q0n_u[0], q0n_v[0], p_nodes[0])
    out = []
    for n in range(121):
        hist = list(views[n : n + 4])
        if 1 <= n <= 3:  # keep unprojected frame 0 in history of windows 1-3
            hist[3 - n] = ref0
        mac_u, mac_v = u[n : n + 1].clone(), v[n : n + 1].clone()
        out.append(State((hist[0], hist[1], hist[2], hist[3]), mac_u, mac_v, None))
    return out


def initial_state(kit: Kit, data: dict[str, np.ndarray], adapters: Adapters | None) -> State:
    device = kit.device
    u0, v0 = representable(
        kit,
        torch.as_tensor(data["u"][:1], dtype=torch.float64, device=device),
        torch.as_tensor(data["v"][:1], dtype=torch.float64, device=device),
    )
    with torch.no_grad():
        nu0, nv0 = kit.maps.to_nodes(u0, v0)
        p0 = torch.as_tensor(data["p0"], dtype=torch.float32, device=device)
        pnu, pnv = kit.maps.to_nodes(
            torch.as_tensor(data["pre_u"], dtype=torch.float64, device=device),
            torch.as_tensor(data["pre_v"], dtype=torch.float64, device=device),
        )
        pre_p = torch.as_tensor(data["pre_p"], dtype=torch.float32, device=device)
    history = (
        _frame_view(pnu[0], pnv[0], pre_p[0]),
        _frame_view(pnu[1], pnv[1], pre_p[1]),
        _frame_view(pnu[2], pnv[2], pre_p[2]),
        _frame_view(nu0[0], nv0[0], p0),
    )
    fields = None if adapters is None else adapters.masks.initial.clone()
    return detached(State(history, u0, v0, fields))


def rollout(model: Model, state: State, steps: int) -> dict[str, Any]:
    state = detached(state)
    views = [torch.cat(list(state.history[-1]), dim=1).cpu()]
    fields = None if state.fields is None else [state.fields.cpu()]
    with torch.no_grad():
        for _ in range(steps):
            state = model.predict(state)
            views.append(torch.cat(list(state.history[-1]), dim=1).cpu())
            if fields is not None:
                assert state.fields is not None
                fields.append(state.fields.cpu())
    return {
        "views": torch.cat(views),
        "fields": None if fields is None else torch.cat(fields),
    }


def fields_along(adapters: Adapters, views: Tensor) -> Tensor:
    device = adapters.masks.obstacle.device
    uv = views[:, :2].to(device)
    c = [adapters.masks.initial.clone()]
    with torch.no_grad():
        for n in range(views.shape[0] - 1):
            c.append(adapters(c[-1], uv[n + 1 : n + 2, 0:1], uv[n + 1 : n + 2, 1:2])[0])
    return torch.cat([x.cpu() for x in c])


class DataPool:
    def __init__(self, base: list[State]) -> None:
        self.base = tuple(detached(s) for s in base)
        self.cache: dict[int, State] = {}
        self._rng = random.Random(MIXTURE_SEED)

    def draw(self, step: int) -> State:
        roots = ((step - 1) % 121, ((step - 1) % 121 + 60) % 121)
        probability = max(0.0, min(1.0, (step - ANCHOR_START) / ANCHOR_RAMP))
        selected = []
        for root in roots:
            draw = self._rng.random() if root in self.cache else None
            selected.append(
                self.cache[root] if draw is not None and draw < probability else self.base[root]
            )
        return stack(selected)

    def refresh(self, predict: Callable[[State], State]) -> None:
        candidate: dict[int, State] = {}
        with torch.no_grad():
            for start in range(1, 121, CHUNK):
                roots = tuple(range(start, min(start + CHUNK, 121)))
                state = predict(stack([self.base[r - 1] for r in roots]))
                for row, root in enumerate(roots):
                    candidate[root] = detached(state, row=row)
        self.cache = candidate


class SelfPool:
    def __init__(self, start: State, predict: Callable[[State], State]) -> None:
        self.start, self.predict = detached(start), predict
        self.cache: list[State] = []

    def draw(self, step: int) -> State:
        if not self.cache or (step - 1) % SELF_EVERY == 0:
            state = detached(self.start)
            states = [state]
            with torch.no_grad():
                for _ in range(SELF_FRAMES):
                    state = self.predict(state)
                    states.append(detached(state))
            self.cache = states
        n = SELF_FRAMES + 1
        roots = ((step - 1) % n, ((step - 1) % n + n // 2) % n)
        return stack([self.cache[r] for r in roots])


class FlowTrainer:
    def __init__(self, model: Model, pool: DataPool | SelfPool) -> None:
        self.model, self.pool = model, pool
        self.named = model.net.parameters()
        self.optimizer = torch.optim.AdamW(
            [{"params": list(self.named.values()), "weight_decay": FLOW_WEIGHT_DECAY}], lr=LR
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=FLOW_UPDATES, eta_min=ETA_MIN
        )

    def update(self, step: int) -> dict[str, float]:
        if (
            isinstance(self.pool, DataPool)
            and step >= ANCHOR_START
            and (step - ANCHOR_START) % ANCHOR_EVERY == 0
        ):
            self.pool.refresh(self.model.predict)
        state = self.pool.draw(step)
        for parameter in self.named.values():
            parameter.grad = None
        jq, ju, jv = [], [], []
        for _ in range(K):
            state, u_term, v_term = self.model.step(state)
            jq.append(0.5 * (u_term + v_term))
            ju.append(u_term.detach())
            jv.append(v_term.detach())
        loss = torch.stack(jq).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite flow loss at update {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            tuple(self.named.values()), max_norm=FLOW_CLIP, error_if_nonfinite=True
        )
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        return {
            "update": step,
            "L_q": float(loss.detach()),
            "J_u": float(torch.stack(ju).mean()),
            "J_v": float(torch.stack(jv).mean()),
            "grad_norm": float(norm),
            "lr": lr,
        }


class AdapterPool:
    def __init__(self, adapters: Adapters, views: Tensor, s_high: float, even_visits: bool) -> None:
        device = adapters.masks.obstacle.device
        self.adapters, self.views = adapters, views[:, :2].to(device).contiguous()
        self.s_high, self.even_visits = s_high, even_visits
        self.grid = tuple(g for g in S_GRID if g <= s_high)
        self.fluid = torch.as_tensor(case_masks()["fluid"]).bool().to(device)
        self.rng = random.Random(7)
        self.caches: dict[float, Tensor] = {}
        self.valid: dict[float, int] = {}

    def _rollout(self, views: Tensor) -> Tensor:
        c = [self.adapters.masks.initial.clone()]
        with torch.no_grad():
            for n in range(views.shape[0] - 1):
                c.append(
                    self.adapters(c[-1], views[n + 1 : n + 2, 0:1], views[n + 1 : n + 2, 1:2])[0]
                )
        return torch.cat(c)

    def refresh(self) -> None:
        for s in self.grid:
            c = self._rollout(self.views * s)
            t = c[:, 4][:, self.fluid]
            tmin, tmax = t.min(dim=1).values.cpu(), t.max(dim=1).values.cpu()
            finite = torch.isfinite(c).flatten(1).all(dim=1).cpu()
            bad = [
                n
                for n in range(c.shape[0])
                if not (
                    bool(finite[n])
                    and T_RANGE[0] <= float(tmin[n])
                    and float(tmax[n]) <= T_RANGE[1]
                )
            ]
            self.caches[s] = c
            self.valid[s] = MAX_START if not bad else max(0, min(MAX_START, bad[0] - 1))

    def draw(self) -> tuple[Tensor, Tensor, Tensor]:
        s = [self.rng.uniform(1.0, self.s_high) for _ in range(BATCH)]
        near = [min(self.grid, key=lambda g: abs(g - x)) for x in s]
        if self.even_visits:  # uniform step visits over 0..V via negative start offsets
            raw = [self.rng.randint(-(K - 1), self.valid[g]) for g in near]
            roots, keep = [max(0, r) for r in raw], [K + min(0, r) for r in raw]
        else:
            roots, keep = [self.rng.randint(0, self.valid[g]) for g in near], [K] * BATCH
        device = self.views.device
        with torch.no_grad():
            starts = torch.cat(
                [self.caches[g][r : r + 1] for g, r in zip(near, roots, strict=True)]
            )
            v = torch.stack(
                [self.views[r : r + K + 1] * x for r, x in zip(roots, s, strict=True)], dim=1
            )
            mask = (
                torch.arange(K, device=device).unsqueeze(1)
                < torch.tensor(keep, device=device).unsqueeze(0)
            ).double()
        return starts, v, mask


class AdapterTrainer:
    def __init__(self, adapters: Adapters, views: Tensor, phase: str) -> None:
        recipe = PHASES[phase]
        self.adapters, self.per_field = adapters, recipe["per_field"]
        self.pool = AdapterPool(adapters, views, recipe["s_high"], recipe["even_visits"])
        self.params = list(adapters.parameters())
        for parameter in self.params:
            parameter.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(
            [{"params": self.params, "weight_decay": ADAPTER_WEIGHT_DECAY}], lr=LR
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=ADAPTER_UPDATES, eta_min=ETA_MIN
        )

    def _loss(self, c: Tensor, v: Tensor, mask: Tensor) -> tuple[Tensor, bool]:
        total = torch.zeros((), device=c.device, dtype=torch.float64)
        finite = True
        masks = self.adapters.masks
        for j in range(K):
            u_next, v_next = v[j + 1, :, 0:1], v[j + 1, :, 1:2]
            c_next, raw = self.adapters(c, u_next, v_next)
            finite = finite and bool(torch.isfinite(raw).all())
            if self.per_field:
                held = c_next.detach()
                step_loss = torch.zeros((), device=c.device, dtype=torch.float64)
                for i, f in enumerate(FIELDS):
                    loss_f = single_field_loss(masks, c, c_next, held, u_next, v_next, i)
                    step_loss = step_loss + (FIELD_WEIGHTS[f] * loss_f.double() * mask[j]).mean()
                total = total + step_loss
                c = held
            else:
                losses = field_losses(masks, c, c_next, u_next, v_next)
                weighted = torch.zeros((), device=c.device, dtype=torch.float64)
                for f in FIELDS:
                    weighted = weighted + FIELD_WEIGHTS[f] * losses[f].double()
                total = total + weighted.mean()
                c = c_next
        loss = total / K
        return loss, finite and bool(torch.isfinite(loss))

    def update(self, k: int) -> dict[str, Any]:
        if k % POOL_EVERY == 1:
            self.pool.refresh()
        starts, v, mask = self.pool.draw()
        for parameter in self.params:
            parameter.grad = None
        loss, finite = self._loss(starts, v, mask)
        lr = self.optimizer.param_groups[0]["lr"]
        if finite:
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, max_norm=ADAPTER_CLIP))
            stepped = bool(np.isfinite(norm))
            if stepped:
                self.optimizer.step()
        else:
            norm = float("nan")
            stepped = False
        self.scheduler.step()
        return {
            "update": k,
            "L_z": float(loss.detach()),
            "grad_norm": norm,
            "stepped": stepped,
            "lr": lr,
        }
