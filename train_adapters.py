from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from adapters import Adapters, build_masks
from demo import load_data
from flow import FlowNet, load_state, seed_everything
from mac import Kit
from mcrt import ADAPTER_UPDATES, AdapterTrainer, Model, initial_state, rollout

HERE = Path(__file__).resolve().parent
FLOW_STEPS = 120
STAGES = {
    "passive": ("adapters_start.pt", "flow_passive.pt", ("passive_1", "passive_2")),
    "twoway-step2": ("adapters_passive.pt", "flow_twoway_step1.pt", ("twoway_2",)),
}


def training_flow(kit: Kit, stage: str, flow: Path, start: Path) -> torch.Tensor:
    two_way = stage == "twoway-step2"
    net = FlowNet(load_state(HERE / "weights" / "backbone.pt"), kit.device, two_way=two_way)
    net.load(load_state(flow))
    coupled = None
    if two_way:
        coupled = Adapters(build_masks(kit.device)).to(kit.device)
        coupled.load(load_state(start))
    return rollout(Model(kit, net, coupled), initial_state(kit, load_data(), coupled), FLOW_STEPS)[
        "views"
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train mechanistic adapters with MCRT.")
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--out", help="output weights path (default: runs/adapters_<stage>.pt)")
    ap.add_argument("--adapters", help="starting adapter weights")
    ap.add_argument("--flow", help="frozen flow weights")
    ap.add_argument("--stop-after", type=int, default=ADAPTER_UPDATES, help="updates per phase")
    ap.add_argument("--device", default="cpu", help="compute device (cpu or cuda)")
    a = ap.parse_args()
    seed_everything()
    out = Path(a.out or f"runs/adapters_{a.stage}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    kit = Kit(a.device)
    start, flow, phases = STAGES[a.stage]
    start_file = Path(a.adapters) if a.adapters else HERE / "weights" / start
    started = time.perf_counter()
    views = training_flow(
        kit, a.stage, Path(a.flow) if a.flow else HERE / "weights" / flow, start_file
    )
    print(f"training flow predicted ({time.perf_counter() - started:.0f} s)", flush=True)
    adapters = Adapters(build_masks(kit.device)).to(kit.device)
    adapters.load(load_state(start_file))
    with out.with_suffix(".jsonl").open("w", encoding="utf-8") as log:
        for phase in phases:
            trainer = AdapterTrainer(adapters, views, phase)
            for k in range(1, min(a.stop_after, ADAPTER_UPDATES) + 1):
                t0 = time.perf_counter()
                row = {"phase": phase, **trainer.update(k), "seconds": time.perf_counter() - t0}
                log.write(json.dumps(row) + "\n")
                if k % 100 == 0 or k <= 3:
                    log.flush()
                    print(
                        f"{phase} {k:5d}  L_z {row['L_z']:.4e}  |g| {row['grad_norm']:.3e}  "
                        f"lr {row['lr']:.2e}  "
                        f"{row['seconds']:.2f} s",
                        flush=True,
                    )
    torch.save({k: v.detach().cpu().clone() for k, v in adapters.parameters_by_name().items()}, out)
    print(f"{out} written after {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
