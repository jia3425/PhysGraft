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
from mcrt import FLOW_UPDATES, DataPool, FlowTrainer, Model, SelfPool, initial_state, windows

HERE = Path(__file__).resolve().parent
TWO_WAY = {
    "twoway-step1": ("flow_passive.pt", "adapters_passive.pt"),
    "twoway-step3": ("flow_passive.pt", "adapters_twoway.pt"),
}


def build(stage: str, device: str, flow: str | None, adapters: str | None) -> FlowTrainer:
    seed_everything()
    kit, data = Kit(device), load_data()
    backbone = load_state(HERE / "weights" / "backbone.pt")
    if stage == "passive":
        if flow is not None or adapters is not None:
            raise ValueError("--flow and --adapters apply only to the two-way stages")
        model = Model(kit, FlowNet(backbone, kit.device, two_way=False), None)
        return FlowTrainer(model, DataPool(windows(kit, data)))
    default_flow, default_adapters = TWO_WAY[stage]
    net = FlowNet(backbone, kit.device, two_way=True)
    net.load(
        load_state(Path(flow) if flow else HERE / "weights" / default_flow),
        allow_missing_chi=True,
    )
    frozen = Adapters(build_masks(kit.device)).to(kit.device)
    frozen.load(load_state(Path(adapters) if adapters else HERE / "weights" / default_adapters))
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    model = Model(kit, net, frozen)
    return FlowTrainer(model, SelfPool(initial_state(kit, data, frozen), model.predict))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train flow LoRA with MCRT.")
    ap.add_argument("--stage", required=True, choices=["passive", *TWO_WAY])
    ap.add_argument("--out", help="output weights path (default: runs/flow_<stage>.pt)")
    ap.add_argument("--flow", help="starting flow weights for two-way stages")
    ap.add_argument("--adapters", help="frozen adapter weights for two-way stages")
    ap.add_argument("--stop-after", type=int, default=FLOW_UPDATES, help="stop after N updates")
    ap.add_argument("--device", default="cpu", help="compute device (cpu or cuda)")
    a = ap.parse_args()
    out = Path(a.out or f"runs/flow_{a.stage}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    trainer = build(a.stage, a.device, a.flow, a.adapters)
    started = time.perf_counter()
    with out.with_suffix(".jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, min(a.stop_after, FLOW_UPDATES) + 1):
            t0 = time.perf_counter()
            row = trainer.update(step)
            row["seconds"] = time.perf_counter() - t0
            log.write(json.dumps(row) + "\n")
            if step % 100 == 0 or step <= 3:
                log.flush()
                print(
                    f"{step:6d}  L_q {row['L_q']:.4e}  |g| {row['grad_norm']:.3e}  "
                    f"lr {row['lr']:.2e}  "
                    f"{row['seconds']:.2f} s",
                    flush=True,
                )
    torch.save({k: v.detach().cpu().clone() for k, v in trainer.named.items()}, out)
    print(f"{out} written after {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
