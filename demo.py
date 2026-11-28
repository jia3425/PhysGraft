from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adapters import Adapters, build_masks
from flow import FlowNet, load_state
from mac import Kit
from mcrt import Model, fields_along, initial_state, rollout
from metrics import FIELDS, buoyancy_response, field_errors, velocity_error

HERE = Path(__file__).resolve().parent
STEPS = 100
PAPER = {
    "passive velocity": "0.76%",
    "passive fields": "1.2% to 8.9%",
    "two-way velocity": "1.4%",
    "two-way fields": "A 1.04, B 5.11, I 10.17, C 14.84, T 9.15%",
    "passive vs beta=10 velocity": "12.7%",
    "passive / two-way field errors": "4.6 to 6.7",
    "response correlation": "0.993",
    "response amplitude ratio": "0.98",
}


def load_data() -> dict[str, np.ndarray]:
    with np.load(HERE / "data" / "flow_data.npz") as z:
        return {k: z[k] for k in z.files}


def passive(
    kit: Kit, data: dict[str, np.ndarray], weights: Path, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    net = FlowNet(load_state(weights / "backbone.pt"), kit.device, two_way=False)
    net.load(load_state(weights / "flow_passive.pt"))
    flow = rollout(Model(kit, net, None), initial_state(kit, data, None), steps)
    adapters = Adapters(build_masks(kit.device)).to(kit.device)
    adapters.load(load_state(weights / "adapters_passive.pt"))
    return flow["views"], fields_along(adapters, flow["views"])


def two_way(
    kit: Kit, data: dict[str, np.ndarray], weights: Path, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    net = FlowNet(load_state(weights / "backbone.pt"), kit.device, two_way=True)
    net.load(load_state(weights / "flow_twoway.pt"))
    adapters = Adapters(build_masks(kit.device)).to(kit.device)
    adapters.load(load_state(weights / "adapters_twoway.pt"))
    model = Model(kit, net, adapters)
    out = rollout(model, initial_state(kit, data, adapters), steps)
    return out["views"], out["fields"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained PhysGraft models over 100 steps.")
    ap.add_argument("--device", default="cpu", help="compute device (cpu or cuda)")
    ap.add_argument("--out", default="outputs", help="output directory")
    ap.add_argument("--weights", default=str(HERE / "weights"), help="weights directory")
    a = ap.parse_args()
    started = time.perf_counter()
    kit = Kit(a.device)
    data = load_data()
    t0 = time.perf_counter()
    q_p, z_p = passive(kit, data, Path(a.weights), STEPS)
    t1 = time.perf_counter()
    q_2, z_2 = two_way(kit, data, Path(a.weights), STEPS)
    t2 = time.perf_counter()
    with np.load(HERE / "data" / "reference.npz") as ref:
        r = {k: ref[k] for k in ref.files}
    qp, zp, q2, z2 = (x.double().numpy() for x in (q_p, z_p, q_2, z_2))
    m: dict[str, Any] = {
        "passive": {
            "velocity": velocity_error(qp, r["q_beta0"], r["scoring"]),
            "fields": field_errors(zp, r["z_beta0"], r["fluid"]),
        },
        "two_way": {
            "velocity": velocity_error(q2, r["q_beta10"], r["scoring"]),
            "fields": field_errors(z2, r["z_beta10"], r["fluid"]),
        },
        "passive_vs_beta10": {
            "velocity": velocity_error(qp, r["q_beta10"], r["scoring"]),
            "fields": field_errors(zp, r["z_beta10"], r["fluid"]),
        },
        "response": buoyancy_response(q2, qp, r["q_beta10"], r["q_beta0"], r["scoring"]),
    }
    m["passive_over_two_way"] = {
        f: m["passive_vs_beta10"]["fields"][f] / m["two_way"]["fields"][f] for f in FIELDS
    }
    m["seconds"] = {
        "passive_rollout": t1 - t0,
        "two_way_rollout": t2 - t1,
        "total": time.perf_counter() - started,
        "per_step_two_way": (t2 - t1) / STEPS,
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "rollouts.npz",
        passive_q=q_p.numpy(),
        passive_z=z_p.numpy(),
        two_way_q=q_2.numpy(),
        two_way_z=z_2.numpy(),
    )
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")

    def pct(x: float) -> str:
        return f"{100 * x:.2f}%"

    def fields(d: dict[str, float]) -> str:
        return ", ".join(f"{f} {100 * d[f]:.2f}" for f in FIELDS) + "%"

    ratios = m["passive_over_two_way"]
    rows = [
        ("passive velocity", pct(m["passive"]["velocity"])),
        ("passive fields", fields(m["passive"]["fields"])),
        ("two-way velocity", pct(m["two_way"]["velocity"])),
        ("two-way fields", fields(m["two_way"]["fields"])),
        ("passive vs beta=10 velocity", pct(m["passive_vs_beta10"]["velocity"])),
        ("passive / two-way field errors", ", ".join(f"{f} {ratios[f]:.2f}" for f in FIELDS)),
        ("response correlation", f"{m['response']['correlation']:.4f}"),
        ("response amplitude ratio", f"{m['response']['amplitude_ratio']:.4f}"),
    ]
    print(f"{'quantity (steps 1-100)':32s} {'this run':48s} paper")
    for name, value in rows:
        print(f"{name:32s} {value:48s} {PAPER[name]}")
    print(
        f"wall time {m['seconds']['total']:.0f} s "
        f"(two-way {1000 * m['seconds']['per_step_two_way']:.0f} ms per step);"
        f" outputs in {out}"
    )


if __name__ == "__main__":
    main()
