from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

NX, NY = 320, 80
DT = 0.01
NU = 0.002
SIGMA_U = 0.0038990511876687674
SIGMA_V = 0.003226099305964083
X_NODES, Y_NODES = np.linspace(0.0, 4.0, 257), np.linspace(0.0, 1.0, 65)


def geometry_arrays(nx: int = NX, ny: int = NY) -> dict[str, Any]:
    dx, dy = 4.0 / nx, 1.0 / ny
    xf, yf = np.linspace(0, 4, nx + 1), np.linspace(0, 1, ny + 1)
    xc, yc = (xf[:-1] + xf[1:]) / 2, (yf[:-1] + yf[1:]) / 2
    fluid = np.ones((ny, nx), dtype=bool)
    fluid &= ~(
        (xc[None, :] > 0.9) & (xc[None, :] < 1.1) & (yc[:, None] > 0.4) & (yc[:, None] < 0.6)
    )
    valid_u = np.zeros((ny, nx + 1), dtype=bool)
    valid_u[:, 1:-1] = fluid[:, :-1] & fluid[:, 1:]
    valid_u[:, 0], valid_u[:, -1] = fluid[:, 0], fluid[:, -1]
    valid_v = np.zeros((ny + 1, nx), dtype=bool)
    valid_v[1:-1] = fluid[:-1] & fluid[1:]
    free_u = valid_u.copy()
    free_u[:, 0] = False
    free_v = valid_v.copy()
    wt_u = free_u.astype(float)
    wt_u[:, -1] *= 0.5  # half dual volume at outlet
    wt_v = free_v.astype(float)
    return {
        "dx": np.float64(dx),
        "dy": np.float64(dy),
        "x_faces": xf,
        "y_faces": yf,
        "x_centres": xc,
        "y_centres": yc,
        "fluid": fluid,
        "u_valid": valid_u,
        "v_valid": valid_v,
        "u_free": free_u,
        "v_free": free_v,
        "wt_u": wt_u,
        "wt_v": wt_v,
    }


@dataclass(frozen=True)
class MacGeometry:
    dx: float
    dy: float
    fluid: Tensor
    u_valid: Tensor
    v_valid: Tensor
    u_free: Tensor
    v_free: Tensor
    u_any_above: Tensor
    u_any_below: Tensor
    v_any_right: Tensor
    v_any_left: Tensor
    wt_u: Tensor
    wt_v: Tensor
    count_u: int
    count_v: int

    @staticmethod
    def build(device: torch.device | str) -> MacGeometry:
        a = geometry_arrays()
        fluid = a["fluid"]

        def u_any(f: np.ndarray) -> np.ndarray:
            return np.concatenate([f[:, :1], f[:, :-1] | f[:, 1:], f[:, -1:]], axis=1)

        def v_any(f: np.ndarray) -> np.ndarray:
            return np.concatenate([f[:1], f[:-1] | f[1:], f[-1:]], axis=0)

        above = np.concatenate([fluid[1:], np.zeros_like(fluid[:1])], axis=0)
        below = np.concatenate([np.zeros_like(fluid[:1]), fluid[:-1]], axis=0)
        right = np.concatenate([fluid[:, 1:], np.zeros_like(fluid[:, :1])], axis=1)
        left = np.concatenate([np.zeros_like(fluid[:, :1]), fluid[:, :-1]], axis=1)
        wt_u = np.where(a["u_free"], a["wt_u"], 1.0)
        wt_v = np.where(a["v_free"], a["wt_v"], 1.0)

        def t(x: np.ndarray) -> Tensor:
            return torch.as_tensor(x, device=device)

        return MacGeometry(
            dx=float(a["dx"]),
            dy=float(a["dy"]),
            fluid=t(fluid),
            u_valid=t(a["u_valid"]),
            v_valid=t(a["v_valid"]),
            u_free=t(a["u_free"]),
            v_free=t(a["v_free"]),
            u_any_above=t(u_any(above)),
            u_any_below=t(u_any(below)),
            v_any_right=t(v_any(right)),
            v_any_left=t(v_any(left)),
            wt_u=t(wt_u.astype(np.float64)),
            wt_v=t(wt_v.astype(np.float64)),
            count_u=int(a["u_free"].sum()),
            count_v=int(a["v_free"].sum()),
        )


def apply_velocity_bc(
    geo: MacGeometry, u: Tensor, v: Tensor, inlet: float = 1.0
) -> tuple[Tensor, Tensor]:
    zero = u.new_zeros(())
    u = torch.where(geo.u_valid, u, zero)
    u = torch.cat([torch.full_like(u[..., :1], inlet), u[..., 1:]], dim=-1)
    v = torch.where(geo.v_valid, v, zero)
    return u, v


def divergence(geo: MacGeometry, u: Tensor, v: Tensor) -> Tensor:
    return (u[..., 1:] - u[..., :-1]) / geo.dx + (v[..., 1:, :] - v[..., :-1, :]) / geo.dy


def pressure_gradient(geo: MacGeometry, p: Tensor) -> tuple[Tensor, Tensor]:
    zero = p.new_zeros(())
    gu = torch.cat(
        [
            torch.zeros_like(p[..., :1]),
            (p[..., 1:] - p[..., :-1]) / geo.dx,
            -2 * p[..., -1:] / geo.dx,
        ],
        dim=-1,
    )
    gv = torch.cat(
        [
            torch.zeros_like(p[..., :1, :]),
            (p[..., 1:, :] - p[..., :-1, :]) / geo.dy,
            torch.zeros_like(p[..., :1, :]),
        ],
        dim=-2,
    )
    return torch.where(geo.u_free, gu, zero), torch.where(geo.v_free, gv, zero)


def advection(geo: MacGeometry, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    zrow = torch.zeros_like(u[..., :1, :])
    uc = torch.cat([zrow, 0.5 * (u[..., :-1, :] + u[..., 1:, :]), zrow], dim=-2)
    vc = torch.cat(
        [torch.zeros_like(v[..., :, :1]), 0.5 * (v[..., :, :-1] + v[..., :, 1:]), v[..., :, -1:]],
        dim=-1,
    )
    cross = uc * vc
    xx = (0.5 * (u[..., :, :-1] + u[..., :, 1:])) ** 2
    yy = (0.5 * (v[..., :-1, :] + v[..., 1:, :])) ** 2
    au = torch.cat(
        [
            torch.zeros_like(u[..., :, :1]),
            (xx[..., :, 1:] - xx[..., :, :-1]) / geo.dx,
            (u[..., :, -1:] ** 2 - xx[..., :, -1:]) / (0.5 * geo.dx),
        ],
        dim=-1,
    )
    au = au + (cross[..., 1:, :] - cross[..., :-1, :]) / geo.dy
    av = torch.cat(
        [
            torch.zeros_like(v[..., :1, :]),
            (yy[..., 1:, :] - yy[..., :-1, :]) / geo.dy,
            torch.zeros_like(v[..., :1, :]),
        ],
        dim=-2,
    )
    av = av + (cross[..., :, 1:] - cross[..., :, :-1]) / geo.dx
    return au, av


def diffusion(geo: MacGeometry, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    left_u = torch.cat([u[..., :, :1], u[..., :, :-1]], dim=-1)
    right_u = torch.cat([u[..., :, 1:], u[..., :, -1:]], dim=-1)
    lu = (right_u - 2 * u + left_u) / geo.dx**2
    lu = torch.cat([lu[..., :, :-1], lu[..., :, -1:] * 2], dim=-1)
    up_u = torch.cat([u[..., 1:, :], torch.zeros_like(u[..., :1, :])], dim=-2)
    down_u = torch.cat([torch.zeros_like(u[..., :1, :]), u[..., :-1, :]], dim=-2)
    up_u = torch.where(geo.u_any_above, up_u, -u)
    down_u = torch.where(geo.u_any_below, down_u, -u)
    lu = lu + (up_u - 2 * u + down_u) / geo.dy**2

    down_v = torch.cat([v[..., :1, :], v[..., :-1, :]], dim=-2)
    up_v = torch.cat([v[..., 1:, :], v[..., -1:, :]], dim=-2)
    lv = (up_v - 2 * v + down_v) / geo.dy**2
    right_v = torch.cat([v[..., :, 1:], v[..., :, -1:]], dim=-1)
    left_v = torch.cat([torch.zeros_like(v[..., :, :1]), v[..., :, :-1]], dim=-1)
    right_v = torch.where(geo.v_any_right, right_v, -v)
    right_v = torch.cat([right_v[..., :, :-1], v[..., :, -1:]], dim=-1)
    left_v = torch.where(geo.v_any_left, left_v, -v)
    lv = lv + (right_v - 2 * v + left_v) / geo.dx**2
    return lu, lv


def momentum(
    geo: MacGeometry, u: Tensor, v: Tensor, force_v: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    au, av = advection(geo, u, v)
    lu, lv = diffusion(geo, u, v)
    fu, fv = -au + NU * lu, -av + NU * lv
    if force_v is not None:
        fv = fv + force_v
    return fu, fv


def _perimeter_pairs(geo: MacGeometry) -> tuple[list[int], list[int]]:
    fluid = geo.fluid.cpu()
    a_list, b_list = [], []
    for j in range(NY):
        for i in range(NX):
            if not bool(fluid[j, i]):
                continue
            for dj, di in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                jj, ii = j + dj, i + di
                if 0 <= jj < NY and 0 <= ii < NX and not bool(fluid[jj, ii]):
                    a_list.append(j * NX + i)
                    b_list.append(jj * NX + ii)
    return a_list, b_list


class MacProjector:
    def __init__(self, geo: MacGeometry, device: torch.device | str) -> None:
        self.geo = geo
        self.device = torch.device(device)
        m, n, h = NY, NX, geo.dx
        if not math.isclose(geo.dx, geo.dy, rel_tol=0.0, abs_tol=0.0):
            raise ValueError("dx == dy required")
        self.m, self.n, self.h = m, n, h
        f64: dict[str, Any] = dict(dtype=torch.float64, device=self.device)
        ky = torch.arange(2 * m, **f64)
        kx = torch.arange(2 * n + 1, **f64)
        lam = -(4.0 / h**2) * (
            torch.sin(math.pi * ky / (2 * m))[:, None] ** 2
            + torch.sin(math.pi * kx / (4 * n))[None, :] ** 2
        )
        odd = (torch.arange(2 * n + 1, device=self.device) % 2 == 1)[None, :].expand(2 * m, -1)
        self.inv_symbol = torch.where(
            odd, 1.0 / torch.where(odd, lam, torch.ones_like(lam)), torch.zeros_like(lam)
        )
        a_idx, b_idx = _perimeter_pairs(geo)
        n_perim = len(a_idx)
        self.a_idx = torch.tensor(a_idx, device=self.device)
        self.b_idx = torch.tensor(b_idx, device=self.device)
        e = torch.zeros(n_perim, m * n, **f64)
        e[torch.arange(n_perim, device=self.device), self.a_idx] = 1.0
        z = self.solve_rect(e.reshape(n_perim, m, n)).reshape(n_perim, m * n)
        self.z = z
        cap = torch.eye(n_perim, **f64) + (z[:, self.a_idx] - z[:, self.b_idx]).T / h**2
        lu, pivots = torch.linalg.lu_factor(cap)
        perm, lower, upper = torch.lu_unpack(lu, pivots)
        self.perm_t = perm.T.contiguous()
        self.lower, self.upper = lower.contiguous(), upper.contiguous()
        self.fluid64 = geo.fluid.to(torch.float64)
        zu = torch.zeros(1, m, n + 1, **f64)
        zv = torch.zeros(1, m + 1, n, **f64)
        self.c_bc = tuple(t[0] for t in self.project_affine(zu, zv))

    def solve_rect(self, b: Tensor) -> Tensor:
        ey = torch.cat([b, torch.flip(b, dims=(-2,))], dim=-2)
        fx = torch.flip(ey, dims=(-1,))
        ex = torch.cat([ey, -fx, -ey, fx], dim=-1)
        spectrum = torch.fft.rfftn(ex, dim=(-2, -1)) * self.inv_symbol
        x = torch.fft.irfftn(spectrum, s=(2 * self.m, 4 * self.n), dim=(-2, -1))
        return x[..., : self.m, : self.n]

    def capacitance_solve(self, s: Tensor) -> Tensor:
        rhs = self.perm_t @ s.T
        y = torch.linalg.solve_triangular(self.lower, rhs, upper=False, unitriangular=True)
        y = torch.linalg.solve_triangular(self.upper, y, upper=True)
        return y.T

    def solve(self, rhs: Tensor) -> Tensor:
        shape = rhs.shape
        x0 = self.solve_rect(rhs).reshape(shape[0], -1)
        s = (x0[:, self.a_idx] - x0[:, self.b_idx]) / self.h**2
        y = self.capacitance_solve(s)
        x = x0 - y @ self.z
        return x.reshape(shape) * self.fluid64

    def project_affine(self, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        u0, v0 = apply_velocity_bc(self.geo, u, v)
        phi = self.solve(divergence(self.geo, u0, v0))
        gu, gv = pressure_gradient(self.geo, phi)
        return u0 - gu, v0 - gv

    def _linear(self, wu: Tensor, wv: Tensor) -> tuple[Tensor, Tensor]:
        zero = wu.new_zeros(())
        w0u = torch.where(self.geo.u_free, wu, zero)
        w0v = torch.where(self.geo.v_free, wv, zero)
        phi = self.solve(divergence(self.geo, w0u, w0v))
        gu, gv = pressure_gradient(self.geo, phi)
        return w0u - gu, w0v - gv

    def project_linear(self, wu: Tensor, wv: Tensor) -> tuple[Tensor, Tensor]:
        out = cast(tuple[Tensor, Tensor], _LinearProjection.apply(wu, wv, self))
        return out[0], out[1]

    def adjoint(self, gu: Tensor, gv: Tensor) -> tuple[Tensor, Tensor]:
        a, b = self._linear(gu / self.geo.wt_u, gv / self.geo.wt_v)
        return a * self.geo.wt_u, b * self.geo.wt_v

    def _pressure(self, bu: Tensor, bv: Tensor) -> Tensor:
        zero = bu.new_zeros(())
        w0u = torch.where(self.geo.u_free, bu, zero)
        w0v = torch.where(self.geo.v_free, bv, zero)
        return -self.solve(divergence(self.geo, w0u, w0v))

    def implied_pressure(self, bu: Tensor, bv: Tensor) -> Tensor:
        return cast(Tensor, _ImpliedPressure.apply(bu, bv, self))

    def pressure_adjoint(self, g: Tensor) -> tuple[Tensor, Tensor]:
        x = self.solve(g * self.fluid64)
        gu, gv = pressure_gradient(self.geo, x)
        return gu * self.geo.wt_u, gv * self.geo.wt_v


class _ImpliedPressure(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any) -> Tensor:
        bu, bv, projector = args
        ctx.projector = projector
        return cast(Tensor, projector._pressure(bu, bv))

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, Tensor, None]:
        a, b = ctx.projector.pressure_adjoint(grad_outputs[0])
        return a, b, None


class _LinearProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *args: Any) -> tuple[Tensor, Tensor]:
        wu, wv, projector = args
        ctx.projector = projector
        return cast(tuple[Tensor, Tensor], projector._linear(wu, wv))

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, Tensor, None]:
        a, b = ctx.projector.adjoint(grad_outputs[0], grad_outputs[1])
        return a, b, None


def interp_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(src, dst) - 1, 0, src.size - 2)
    t = (dst - src[i]) / (src[i + 1] - src[i])
    a = np.zeros((dst.size, src.size))
    rows = np.arange(dst.size)
    a[rows, i] = 1.0 - t
    a[rows, i + 1] += t
    return a


def nominal_obstacle() -> np.ndarray:
    x, y = np.meshgrid(X_NODES, Y_NODES)
    return (x >= 0.9) & (x <= 1.1) & (y >= 0.4) & (y <= 0.6)


class MacMaps:
    def __init__(self, device: torch.device | str) -> None:
        g = geometry_arrays()
        xf, yf, xc, yc = g["x_faces"], g["y_faces"], g["x_centres"], g["y_centres"]
        yp = np.r_[0.0, yc, 1.0]
        ay_nu = interp_matrix(yp, Y_NODES)[:, 1:-1]
        ax_nu = interp_matrix(xf, X_NODES)
        xp = np.r_[0.0, xc, 4.0]
        b = np.zeros((322, 320))
        b[1:321] = np.eye(320)
        b[321, 319] = 1.0
        ay_nv = interp_matrix(yf, Y_NODES)
        ax_nv = interp_matrix(xp, X_NODES) @ b
        obstacle = nominal_obstacle()
        keep_u = np.ones((65, 257))
        keep_u[:, 0] = 0.0
        keep_u[[0, -1], :] = 0.0
        keep_u[obstacle] = 0.0
        const_u = np.zeros((65, 257))
        const_u[1:-1, 0] = 1.0
        keep_v = np.ones((65, 257))
        keep_v[:, 0] = 0.0
        keep_v[[0, -1], :] = 0.0
        keep_v[obstacle] = 0.0
        ay_eu, ax_eu = interp_matrix(Y_NODES, yc), interp_matrix(X_NODES, xf)
        ay_ev, ax_ev = interp_matrix(Y_NODES, yf), interp_matrix(X_NODES, xc)
        ry = np.zeros((82, 80))
        ry[0, 0] = 1.0
        ry[1:81] = np.eye(80)
        ry[81, 79] = 1.0
        cx = np.zeros((322, 320))
        cx[0, 0] = 1.0
        cx[1:321] = np.eye(320)
        ay_np = interp_matrix(yp, Y_NODES) @ ry
        ax_np = interp_matrix(xp, X_NODES) @ cx
        keep_p = np.ones((65, 257))
        keep_p[:, -1] = 0.0
        keep_p[obstacle] = 0.0
        host = {
            "ay_nu": ay_nu,
            "axT_nu": ax_nu.T,
            "ay_nv": ay_nv,
            "axT_nv": ax_nv.T,
            "keep_u": keep_u,
            "const_u": const_u,
            "keep_v": keep_v,
            "ay_eu": ay_eu,
            "axT_eu": ax_eu.T,
            "ay_ev": ay_ev,
            "axT_ev": ax_ev.T,
            "ay_np": ay_np,
            "axT_np": ax_np.T,
            "keep_p": keep_p,
        }
        self._m = {
            dtype: {
                k: torch.as_tensor(np.ascontiguousarray(v), dtype=dtype, device=device)
                for k, v in host.items()
            }
            for dtype in (torch.float32, torch.float64)
        }

    def to_nodes(self, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        m = self._m[u.dtype]
        nu = torch.matmul(torch.matmul(m["ay_nu"], u), m["axT_nu"]) * m["keep_u"] + m["const_u"]
        nv = torch.matmul(torch.matmul(m["ay_nv"], v), m["axT_nv"]) * m["keep_v"]
        return nu, nv

    def pressure_to_nodes(self, p: Tensor) -> Tensor:
        m = self._m[p.dtype]
        return torch.matmul(torch.matmul(m["ay_np"], p), m["axT_np"]) * m["keep_p"]

    def to_faces(self, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        m = self._m[u.dtype]
        return (
            torch.matmul(torch.matmul(m["ay_eu"], u), m["axT_eu"]),
            torch.matmul(torch.matmul(m["ay_ev"], v), m["axT_ev"]),
        )

    def to_vfaces(self, t: Tensor) -> Tensor:
        m = self._m[t.dtype]
        return torch.matmul(torch.matmul(m["ay_ev"], t), m["axT_ev"])


class Kit:
    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.geo = MacGeometry.build(self.device)
        self.projector = MacProjector(self.geo, self.device)
        self.maps = MacMaps(self.device)
        self.mask_u, self.mask_v = self.geo.u_free.double(), self.geo.v_free.double()


def representable(kit: Kit, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        nu_, nv_ = kit.maps.to_nodes(u.double(), v.double())
        eu, ev = kit.maps.to_faces(nu_, nv_)
        return kit.projector.project_affine(eu, ev)
