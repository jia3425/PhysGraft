# PhysGraft: square-cylinder case

Code, trained weights and data for the square-cylinder benchmark of *Label-Free Multiphysics Extension of Data-Driven
Fluid Foundation Models*: passive scalars (Fig. 2) and two-way coupling with buoyancy beta = 10 (Fig. 3).

PhysGraft keeps the pretrained flow backbone frozen and trains:

- **flow LoRA**: rank-4 updates W = W0 + U V^T on the backbone's Transformer weights plus the output flow adapter
  H_phi, adapting the backbone (pretrained at dt0 = 0.001) to dt = 0.01 and buoyant flow;
- **mechanistic adapters** A_psi: five adapters for A, B, I, C, T (four species and temperature of an exothermic
  two-step reaction), each reading local features built from its governing equation;
- **input convolution** chi (two-way coupling only): a 3x3 convolution feeding temperature T into the backbone stem.

All trainable modules are optimised with **Markov chain residual training (MCRT)**: K = 40-step rollouts from a
model-regenerated pool of start states, minimising backward Euler residuals without numerical labels for the new fields.

## 1. System requirements

- Python >= 3.11, `torch` (>= 2.6) and `numpy` (>= 2.0); no other dependencies.
- Tested with Python 3.11, PyTorch 2.12.0 and NumPy 2.4.6.
- The demo runs on GPU (`--device cuda`, ~4 s) or CPU (~15 s, ~3 GB RAM). Full training requires a CUDA GPU (Section 4);
  short runs (`--stop-after`) also run on CPU (up to ~8.5 GB RAM).

## 2. Installation

    python -m venv venv
    source venv/bin/activate         # Windows: venv\Scripts\activate
    pip install -r requirements.txt

Typical install time is 2 to 3 minutes. For GPU execution, install a CUDA-enabled PyTorch build matching your driver
from https://pytorch.org/get-started/locally/ before installing `requirements.txt`.

## 3. Demo

    python demo.py --device cuda     # or: python demo.py

Loads the trained weights in `weights/`, rolls out 100 steps (t = 0.01 to 1.0) for the passive-scalar and two-way
models, and scores both against `data/reference.npz` using the metrics of Supplementary Note S3. Expected output:

    quantity (steps 1-100)           this run                                         paper
    passive velocity                 0.76%                                            0.76%
    passive fields                   A 1.15, B 6.75, I 8.89, C 7.19, T 4.30%          1.2% to 8.9%
    two-way velocity                 1.41%                                            1.4%
    two-way fields                   A 1.04, B 5.12, I 10.17, C 14.84, T 9.14%        A 1.04, B 5.11, I 10.17, C 14.84, T 9.15%
    passive vs beta=10 velocity      12.73%                                           12.7%
    passive / two-way field errors   A 4.77, B 4.61, I 6.44, C 6.63, T 6.72           4.6 to 6.7
    response correlation             0.9929                                           0.993
    response amplitude ratio         0.9787                                           0.98

Unrounded metrics are saved to `outputs/metrics.json` and predicted nodal fields (u, v, p and A, B, I, C, T, frames
0-100) to `outputs/rollouts.npz`. "passive vs beta=10" evaluates the passive model against the buoyant reference; the
response metrics compare the predicted buoyancy-induced velocity shift (two-way minus passive) with the reference shift.
The "paper" column gives the values stated in the manuscript and plotted in Fig. 3a. CPU and GPU runs can differ by
0.01% in the last printed digit due to floating-point reduction order over the 100-step rollout.

## 4. Instructions for use

### Modules

| file | content | paper |
|---|---|---|
| `backbone.py` | frozen backbone G_theta (680,451 parameters) | Methods "Backbone models"; SI S1.2 |
| `flow.py` | flow LoRA (6,144 + 492 parameters), input convolution chi (576), flow step with Pi_q | Eqs. 3-5; SI S1.2 |
| `adapters.py` | five mechanistic adapters (1,516 parameters), features xi and projection Pi_z | Eq. 2; SI S1.3 |
| `mac.py` | staggered grid, discrete operators, exact projection P_B, grid maps | SI S1.1, S2 |
| `residuals.py` | backward Euler residuals and losses L_q, L_z | Eqs. 6-8; SI S2 |
| `mcrt.py` | MCRT start-state pools, K = 40 chains, trainers and rollouts | Methods "MCRT"; SI S5 |
| `metrics.py` | relative RMS errors and buoyancy response metrics | SI S3 |
| `demo.py` | 100-step rollouts and evaluation of the trained models | Figs. 2a-b, 3a, 3d |
| `train_flow.py`, `train_adapters.py` | training stages of SI Table S3 | SI S5.2 |

### Training (SI Table S3)

Each stage defaults to starting from the preceding stage's weights in `weights/`, so any stage can be run independently:

| stage | command | trains | updates |
|---|---|---|---|
| passive, flow | `python train_flow.py --stage passive` | flow LoRA (6,636) | 15,000 |
| passive, new fields | `python train_adapters.py --stage passive` | adapters (1,516) | 5,000 + 5,000 |
| two-way step 1 | `python train_flow.py --stage twoway-step1` | flow LoRA + chi (7,212) | 15,000 |
| two-way step 2 | `python train_adapters.py --stage twoway-step2` | adapters (1,516) | 5,000 |
| two-way step 3 | `python train_flow.py --stage twoway-step3` | flow LoRA + chi (7,212) | 15,000 |

Pass `--device cuda` to run on GPU. Each script writes `runs/<name>.pt` and a `.jsonl` loss log. Pass `--stop-after N`
to stop after N updates per phase (keeping the full-run learning-rate schedule). Pass `--flow` and `--adapters` to chain
newly trained weights across stages, and `python demo.py --weights FOLDER` to evaluate a custom weight folder containing
`backbone.pt`.

Stage summary:

- **passive, flow**: minimises L_q without buoyancy from the 121 flow-data start frames (inputs only, never targets);
  from update 5,000, one-step model anchors are refreshed every 1,000 updates and mixed in with probability ramping
  linearly from 0 to 1 over updates 5,000-10,000.
- **passive, new fields**: minimises L_z along the frozen flow rollout scaled by a random factor s in [1, 1.55], from
  self-rollout start states refreshed every 100 updates (truncated at step 80 or before T leaves [-0.2, 2]). The first
  5,000 updates differentiate jointly through all fields and chain steps; the next 5,000 update each adapter from its
  own residual (other fields and chain steps detached) with uniform step coverage over steps 0-80. Starts from
  `weights/adapters_start.pt` (SI S5.2).
- **two-way steps 1 and 3**: minimises L_q with buoyancy force (0, beta T^{n+1}) predicted by the frozen adapters
  (gradients passing through them). Flow LoRA starts from `weights/flow_passive.pt` and chi from zero; start states are
  steps 0-60 of the current two-way rollout, refreshed every 100 updates.
- **two-way step 2**: per-field adapter phase along the two-way step-1 flow, velocity factor s in [1, 1.2].

All stages use AdamW with cosine decay from 1e-3 to 1e-4 (restarted per adapter phase); flow stages use weight decay 0
and gradient-norm clipping at 200; adapter stages use weight decay 1e-5 and clipping at 1. Fixed field weights w_f
(`FIELD_WEIGHTS` in `mcrt.py`) balance L_z (Eq. 8). In phase 1 of passive adapter training, an initial loss transient
(up to ~1e7 around update 2) settles within ~10 updates while gradient clipping keeps updates bounded.

Training cost reported in Supplementary Note S4 (one NVIDIA RTX PRO 5000 GPU): ~1.45 h for the passive-scalar stage and
~2.8 h for the two-way stage, with 3.7 GB and 6.1 GB peak GPU memory. Fixed seeds are used; minor floating-point
differences across hardware and kernel versions mean retraining produces an equivalent model rather than identical
weights.

### Data and weights

| file | content |
|---|---|
| `data/flow_data.npz` | buoyancy-free numerical flow on the 320 x 80 staggered grid, frames 0-120 (u, v), nodal pressure of frame 0, and three pre-initial frames for the backbone history |
| `data/reference.npz` | reference solutions at frames 0-100 on the 257 x 65 nodal grid: velocity and five new fields without (`*_beta0`) and with buoyancy (`*_beta10`), plus fluid (16,536) and scoring (15,212) masks |
| `weights/backbone.pt` | pretrained flow backbone |
| `weights/flow_passive.pt`, `weights/adapters_passive.pt` | trained passive-scalar model |
| `weights/flow_twoway.pt`, `weights/adapters_twoway.pt` | trained two-way model (step 3 flow, step 2 adapters) |
| `weights/flow_twoway_step1.pt` | two-way step-1 flow modules (training flow for step 2) |
| `weights/adapters_start.pt` | starting adapters for the passive stage |

Reference solutions are backward Euler solutions of the coupled system on the staggered grid (SI S2), bilinearly
interpolated onto the 257 x 65 nodal grid.

## 5. Licence

See `LICENSE` (provided for peer review only).

## 6. Scope

This package covers the square-cylinder case only. It does not include the public-backbone cases (Poseidon-T, MORPH-Ti),
the filtering and observation-correction experiments of Supplementary Note S6, baselines (PINNs, full fine-tuning), or
the numerical solver used to generate the reference data.
