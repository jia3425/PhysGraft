from __future__ import annotations

import numpy as np

FIELDS = ("A", "B", "I", "C", "T")
WINDOW = slice(1, 101)


def velocity_error(q: np.ndarray, ref: np.ndarray, scoring: np.ndarray) -> float:
    m, r = q[WINDOW, :2].astype(np.float64), ref[WINDOW, :2].astype(np.float64)
    return float(np.sqrt(((m - r) ** 2)[..., scoring].sum() / (r**2)[..., scoring].sum()))


def field_errors(z: np.ndarray, ref: np.ndarray, fluid: np.ndarray) -> dict[str, float]:
    out = {}
    for i, name in enumerate(FIELDS):
        m, r = z[:, i].astype(np.float64), ref[:, i].astype(np.float64)
        mse = ((m - r) ** 2)[..., fluid].reshape(m.shape[0], -1).mean(axis=1)
        den = (r**2)[:, fluid].mean(axis=1)
        out[name] = float(np.sqrt(np.sum(mse[WINDOW]) / np.sum(den[WINDOW])))
    return out


def buoyancy_response(
    q_two_way: np.ndarray,
    q_passive: np.ndarray,
    ref_beta: np.ndarray,
    ref_passive: np.ndarray,
    scoring: np.ndarray,
) -> dict[str, float]:
    d = (q_two_way.astype(np.float64) - q_passive.astype(np.float64))[WINDOW, :2]
    d_ref = (ref_beta.astype(np.float64) - ref_passive.astype(np.float64))[WINDOW, :2]
    a, b = d[..., scoring].ravel(), d_ref[..., scoring].ravel()
    return {
        "correlation": float(a @ b / np.sqrt((a @ a) * (b @ b))),
        "amplitude_ratio": float(np.sqrt((a @ a) / (b @ b))),
    }
