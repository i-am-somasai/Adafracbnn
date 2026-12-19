<div align="center">

# Ada-FracBNN

### Adaptive, hardware-cost-aware precision gating for FracBNN on CIFAR-10 — from PyTorch training to Vivado place-and-route

[![CI](https://github.com/i-am-somasai/Adafracbnn/actions/workflows/ci.yml/badge.svg)](https://github.com/i-am-somasai/Adafracbnn/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0-ee4c2c)
![Vivado HLS](https://img.shields.io/badge/Vivado%20HLS-2019.2-orange)
![Target](https://img.shields.io/badge/FPGA-Ultra96--V2%20(xczu3eg)-lightgrey)
![License](https://img.shields.io/badge/license-BSD--3--Clause-green)
![Board](https://img.shields.io/badge/physical%20board%20run-NOT%20AVAILABLE-red)

**Tile freeze-and-project (target 0.45): 88.74 ± 0.24 % accuracy (3 seeds), −13.7 % cycles vs the FracBNN baseline, closes 3.5 ns (285.7 MHz) out-of-context.**

[Results](#3-results-at-a-glance) · [Idea](#2-the-idea) · [Architecture](#4-architecture-and-flowcharts) · [Replicate](#9-how-to-replicate-on-another-laptop) · [Problems & fixes](#8-problems-we-hit-and-how-we-fixed-them) · [Caveats](#10-limitations-and-honest-caveats) · [Maintainer](#13-maintainer-and-contact)

</div>

---

> [!IMPORTANT]
> **Read this first — what is and is not claimed**
> - **There is no physical board run.** No bitstream was built and nothing was measured on an Ultra96-V2. Board FPS and power are **`NOT AVAILABLE`**.
> - Every hardware number comes from **Vivado HLS 2019.2** C-simulation (10,000 images), RTL co-simulation in `xsim` (1–6 images), and **Vivado 2019.2 out-of-context (OOC)** synthesis and place-and-route (no Zynq PS/AXI shell).
> - Labels used everywhere: **MEASURED** (a tool produced the number), **ESTIMATED** (computed from measured numbers, e.g. latency = cycles × clock period), **NOT AVAILABLE** (never run).
> - Tile gates are trained with a **cost-aware projected mask** (exact 0/1 knapsack at epoch 151), not a purely learned one. See [§10](#10-limitations-and-honest-caveats).

---

## Table of contents

1. [Project in 60 seconds](#1-project-in-60-seconds)
2. [The idea](#2-the-idea)
3. [Results at a glance](#3-results-at-a-glance)
4. [Architecture and flowcharts](#4-architecture-and-flowcharts)
5. [Detailed results](#5-detailed-results)
6. [What we built, stage by stage](#6-what-we-built-stage-by-stage)
7. [Repository layout](#7-repository-layout)
8. [Problems we hit and how we fixed them](#8-problems-we-hit-and-how-we-fixed-them)
9. [How to replicate on another laptop](#9-how-to-replicate-on-another-laptop)
10. [Limitations and honest caveats](#10-limitations-and-honest-caveats)
11. [Roadmap](#11-roadmap)
12. [Acknowledgements, licence, citation](#12-acknowledgements-licence-citation)
13. [Maintainer and contact](#13-maintainer-and-contact)
14. [Glossary](#14-glossary)

---

## 1. Project in 60 seconds

[FracBNN](https://arxiv.org/abs/2012.12206) is a binary-weight ResNet-20 whose activations are 1-bit by default and get a second bit **only where it matters**. For every output pixel the accelerator runs a cheap 1-bit **MSB pass**, checks a threshold, and conditionally runs a second 1-bit **LSB pass** (*precision gating*, PG).

**Ada-FracBNN** asks a hardware question: *can we decide at training time which parts of the network never need the LSB pass, and skip those passes entirely in hardware?*

- We add **learnable gates** (per channel, then per 16-channel **tile**, which is the unit the FPGA schedules) and train them with knowledge distillation from an FP32 teacher.
- The gate loss is weighted by the **real HLS cycle cost of each tile** (1,104 / 304 / 96 cycles), so the optimiser learns to switch off the *expensive* tiles, not just *many* channels.
- At epoch 151 the soft gates are **projected onto an exact hardware-feasible mask** (0/1 knapsack) and frozen; the weights keep fine-tuning.
- In HLS, `-DSTATIC_GATES` turns the mask into compile-time constants, so a whole LSB pass is skipped when its tile is off.
- A timing failure introduced by that change was **diagnosed to a single 33:1 mux chain** and fixed with one default-OFF pragma (`-DOPT_LB_PART`), at zero extra cycles.

| | R1f baseline (published FracBNN) | **Tile 0.45** (seed 42) | **Tile 0.30** (seed 42) |
| :-- | :-: | :-: | :-: |
| PyTorch accuracy, 10k images | 89.09 % | **88.64 %** (3-seed mean 88.74 %) | **88.02 %** |
| Co-sim cycles / image (MEASURED) | 61,292 | **52,892** (−13.7 %) | **50,636** (−17.4 %) |
| Best met clock, OOC (MEASURED) | 3.5 ns (ExtraTimingOpt only) | **3.5 ns** (Default + ExtraTimingOpt) | **3.5 ns** (Default + ExtraTimingOpt) |
| Latency @ 3.5 ns (ESTIMATED) | 214.52 µs | **185.12 µs** | **177.23 µs** |
| DSP / BRAM (post-route) | 126 / 216 | **108 / 209** | **111 / 208** |

---

## 2. The idea

### 2.1 What FracBNN does

Each 3×3 binary convolution in FracBNN is split in two passes:

```
MSB pass (always)   ->  truncated accumulator
                          |  compare with learned per-channel threshold
LSB pass (only if the pixel is "important")  ->  refined 2-bit activation
```

In hardware the comparison happens **per pixel at runtime**, so the LSB pass cannot be skipped as a whole — the datapath, the multiplier for the threshold test and the loop all stay.

### 2.2 What Ada-FracBNN changes

| Step | FracBNN | Ada-FracBNN |
| :-- | :-- | :-- |
| Who decides if the LSB pass runs | a runtime comparator, per pixel | a **trained mask**, per channel or per 16-channel tile |
| Granularity matched to hardware | no | **yes** — 42 tiles = `OUT_CHANNEL_PARALLELISM = 16` |
| Cost model in the loss | none | **exact HLS cycles per tile** from `utils/hls_cost.py` |
| In HLS | threshold multiply/compare in the inner loop | `-DSTATIC_GATES`: no multiply, whole LSB pass skipped for off tiles |
| Training signal | cross-entropy | cross-entropy + KD (T=4, α=0.7) + cycle-budget loss + entropy loss |

### 2.3 Why *per-tile and cycle-weighted* (the key lesson)

Early per-channel gating switched off many channels but almost all of them in **layer 3**, where a tile costs only 96 cycles. The expensive layer-1 tiles (1,104 cycles each, 44.1 % of the 15,008-cycle gating pool) stayed on. The result was a 3.6 % cycle saving. Making the budget **cycle-weighted and tile-aligned** told the optimiser what actually costs time.

![Per-tile cost and frozen masks](docs/figures/fig_tile_costs_and_masks.png)

*Figure: top — LSB-pass cost per tile (tiles 0–7 cost 1,104 cycles, 8–21 cost 304, 22–41 cost 96; total 15,008). Bottom — the frozen masks of every tile-trained model. Tiles 6 and 7 (`layer2.0.conv1`, 1,104 cycles each) are off in all four runs; which layer-1 tile stays on depends on the seed.*

---

## 3. Results at a glance

![Accuracy vs cycles](docs/figures/fig_pareto_accuracy_vs_cycles.png)

*Filled marker = cycles MEASURED in RTL co-simulation; hollow = ESTIMATED (61,292 − skipped LSB cycles). Accuracy is PyTorch on all 10,000 test images.*

![Cycles and latency](docs/figures/fig_cycles_and_latency.png)

**Headline claims you can check against the tracked reports**

1. Cycle-weighted tile gating at target 0.45 reaches **88.74 ± 0.24 %** (3 seeds, sample sd) — **+1.69 pt over per-channel Ada-KD** (87.05 % mean) at a *lower* cycle count. It uses far more 2-bit channels (64–79 % vs ≈16 %), so the comparison is at equal **cycle objective**, not equal bits.
2. Against the published FracBNN checkpoint (89.09 %), tile 0.45 gives up **0.35 pt** (mean) for **−13.7 % cycles**; tile 0.30 gives up 1.07 pt for **−17.4 %**.
3. Fixed-point C-simulation of the exported tile model on all 10,000 images stays within noise of PyTorch (88.59 % vs 88.64 %).
4. After the `-DOPT_LB_PART` fix, both tile designs close **3.5 ns (285.71 MHz)** OOC with the *default* P&R flow; the baseline needs the heaviest directive to do the same.
5. The wall-clock advantage at equal 3.5 ns clock **equals the cycle ratio by construction** — we do not claim any additional frequency advantage (see [§10](#10-limitations-and-honest-caveats)).

---

## 4. Architecture and flowcharts

### 4.1 End-to-end pipeline

```mermaid
flowchart LR
    A["CIFAR-10"] --> B["FP32 ResNet-20<br/>teacher<br/>92.08 %"]
    B --> C["Student training<br/>Ada-KD or tile gates<br/>cifar10.py / scripts/"]
    C --> D["Strict export<br/>weights + 672 gates<br/>export_hls_data.py"]
    D --> E["C-sim N=10,000<br/>fixed-point golden check"]
    D --> F["csynth_design<br/>Vivado HLS 2019.2"]
    F --> G["xsim RTL co-sim<br/>MEASURED cycles"]
    F --> H["Vivado OOC synth +<br/>place & route<br/>WNS / LUT / BRAM / DSP"]
    E --> I["reports/*.json<br/>crosscheck script"]
    G --> I
    H --> I
    I --> J["Estimated latency<br/>cycles x period"]
```

### 4.2 Where gating lives in the network

```mermaid
flowchart TB
    IN["32x32 RGB image"] --> ENC["Thermometer input encoder<br/>(96-bit)"]
    ENC --> C1["Conv1<br/>(LSB pass removed in HLS)"]
    C1 --> L1["Layer 1: 3 residual blocks<br/>6 gated convs - 16 ch<br/>6 tiles x 1,104 cycles"]
    L1 --> L2["Layer 2: 3 blocks<br/>6 gated convs - 32 ch<br/>12 tiles"]
    L2 --> L3["Layer 3: 3 blocks<br/>6 gated convs - 64 ch<br/>24 tiles"]
    L3 --> POOL["Average pool + linear"]
    POOL --> OUT["10 logits"]
    subgraph GATE["Inside every gated 3x3 conv (layers 1-3), per 16-channel tile"]
      M["MSB 1-bit pass<br/>always runs"] --> S{"tile mask = 1?"}
      S -- yes --> LS["LSB pass runs"]
      S -- no --> SK["LSB pass skipped<br/>entire loop removed"]
    end
```

`18 gated convs × (16/32/64 channels) = 672 gate channels = 42 tiles of 16`. Tile cost vector: tiles 0–7 → 1,104, tiles 8–21 → 304, tiles 22–41 → 96 cycles; total **15,008**.

### 4.3 Freeze-and-project training (Stage T2)

```mermaid
flowchart TD
    S0["Epoch 1<br/>42 tile logits, temperature 5 -> 1"] --> S1["Epochs 1-150: soft tile probabilities<br/>loss = CE + KD + sparsity(cycles) + entropy"]
    S1 --> S2["EMA of tempered tile probabilities<br/>decay 0.8"]
    S2 --> S3{"epoch index 150<br/>(= 0.6 x 250)"}
    S3 --> S4["Exact 0/1 knapsack DP<br/>value = EMA prob, weight = cycle cost<br/>capacity = target x 15,008"]
    S4 --> S5["Freeze gate logits to +-30<br/>undecided = 0 %"]
    S5 --> S6["Epochs 151-250<br/>fine-tune weights with a fixed mask"]
    S6 --> S7["Checkpoint -> strict export -> HLS"]
```

*Why this exists:* without the projection, tile logits **chattered** around the decision boundary — 29–79 % of gates were "undecided" in ten Kaggle smoke runs, so the final mask was not a clean 0/1 hardware configuration.

### 4.4 What `-DSTATIC_GATES` changes in the RTL

```mermaid
flowchart LR
    subgraph before["FracBNN: runtime PG"]
      B1["MSB conv"] --> B2["multiply + compare<br/>per pixel"] --> B3["LSB conv<br/>always scheduled"]
    end
    subgraph after["Ada: STATIC_GATES"]
      A1["MSB conv"] --> A2{"compile-time<br/>tile mask"}
      A2 -- on --> A3["LSB conv"]
      A2 -- off --> A4["nothing emitted"]
    end
    before ==> after
```

Removing the multiply also removes **16 DSPs in `binary_conv3x3_tile`** (18 DSPs overall: 126 → 108).

### 4.5 The timing bug and its fix (Stages 13–14)

```mermaid
flowchart TD
    P["Tile 0.45 fails 4.000 ns<br/>WNS -0.254 ns (Stage 12)"] --> D["Stage 13: read the critical path"]
    D --> R1["STATIC_GATES shortens Loop 1 (depth 14 -> 11)"]
    R1 --> R2["HLS emits 276 ap_sig_allocacmp bypass muxes"]
    R2 --> R3["BRAM -> 3:1 bank mux -> U4 33:1 mux -> U3 33:1 mux<br/>-> msb_window_buffer in ONE cycle (11 logic levels)"]
    R3 --> F["Stage 14: -DOPT_LB_PART<br/>ARRAY_PARTITION msb_line_buffer complete dim=1<br/>RESOURCE RAM_2P_LUTRAM"]
    F --> O["Loop 1 depth 11, II=1, +0 cycles<br/>bypass lines 276 -> 12<br/>MUXF7/F8 1,171/545 -> 84/33"]
    O --> W["Both tile designs meet 3.500 ns<br/>(17 equal-effort runs, 0 routing errors)"]
```

![Timing before and after](docs/figures/fig_timing_before_after.png)

*Left: the same RTL swings 0.251 ns by P&R strategy alone — so single-run timing claims need an equal-effort sweep. Right: all 17 Stage-14 runs; red-outlined points failed.*

### 4.6 Which path should I follow?

```mermaid
flowchart TD
    Q{"What do you have?"} -->|"Any laptop, no GPU"| A["Level 0: pytest + crosscheck<br/>~1 min"]
    Q -->|"NVIDIA GPU or Kaggle T4"| B["Level 1: train teacher, Ada-KD, tile freeze<br/>~4-4.5 h per 250-epoch run"]
    B --> C["Level 2: eval_full_test + export_hls_data"]
    Q -->|"Linux + Vivado HLS 2019.2"| D["Level 3: C-sim, csynth, co-sim, OOC P&R<br/>hours, see hls/REPRODUCE.md"]
    C --> D
```

---

## 5. Detailed results

All numbers below come from the tracked JSON in [`reports/`](reports/). Regenerate the figures with `python scripts/make_readme_figures.py`.

### 5.1 Accuracy on the CIFAR-10 test set

![Accuracy ladder](docs/figures/fig_accuracy_ladder.png)

Training loops score 9,984 images (`drop_last=True`); [`scripts/eval_full_test.py`](scripts/eval_full_test.py) scores all 10,000.

| Model | Seed | Acc 9,984 | **Acc 10,000** | 2-bit channels | Off tiles | Cycle-active | Effective bits |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| FP32 ResNet-20 teacher | 42 | 92.08 | **92.08** | – | – | – | 32 |
| Published FracBNN | – | 89.09 | **89.09** | runtime PG | 0 / 42 | per-pixel | runtime PG |
| Scratch binary PG | – | 87.81 | **87.82** | runtime PG | 0 / 42 | per-pixel | runtime PG |
| Per-channel Ada (no KD) | 42 | 86.29 | **86.29** | 17.71 % | 13 / 42 | 0.8614 | 1.288 |
| Per-channel Ada-KD | 42 | 87.16 | **87.16** | 15.77 % | 14 / 42 | 0.8550 | 1.263 |
| Per-channel Ada-KD | 43 | 86.93 | **86.93** | 15.62 % | 7 / 42 | 0.9275 | 1.229 |
| Per-channel Ada-KD | 44 | 87.04 | **87.05** | 15.48 % | 17 / 42 | 0.8358 | 1.288 |
| **Tile freeze t=0.45** | 42 | 88.63 | **88.64** | 78.57 % | 9 / 42 | 0.4446 | 1.662 |
| **Tile freeze t=0.45** | 43 | 89.00 | **89.01** | 71.43 % | 12 / 42 | 0.4371 | 1.647 |
| **Tile freeze t=0.45** | 44 | 88.55 | **88.56** | 64.29 % | 15 / 42 | 0.4456 | 1.610 |
| **Tile freeze t=0.30** | 42 (single seed) | 88.02 | **88.02** | 59.52 % | 17 / 42 | 0.2985 | 1.493 |

**Seed statistics** (sample sd, n = 3):

| Quantity | Mean ± sd |
| :-- | :-: |
| Tile 0.45 accuracy, 10,000 images (PyTorch) | **88.74 ± 0.24 %** |
| Tile 0.45 accuracy, 9,984 images | 88.73 ± 0.24 % |
| Tile 0.45 HLS C-sim, 10,000 images | 88.73 ± 0.39 % |
| Tile 0.45 active LSB cycles | 6,640 ± 69.7 (13.65 % of 61,292 skipped) |
| Per-channel Ada-KD accuracy (10,000) | 87.05 % (87.16 / 86.93 / 87.05) |

> The in-loop 9,984-image accuracy of the last epoch is slightly noisy: the mean of the last ten epochs is 88.26 ± 0.13 % across the three tile-0.45 seeds. The numbers above are final-checkpoint evaluations.

### 5.2 Which tiles are switched off

| Run | Off tiles (index) | Count | Active cycles |
| :-- | :-- | :-: | :-: |
| Tile 0.45, seed 42 | 0, 1, 2, 3, 5, 6, 7, 19, 21 | 9 | 6,672 |
| Tile 0.45, seed 43 | 1, 2, 3, 4, 6, 7, 13, 14, 18, 19, 20, 21 | 12 | 6,560 |
| Tile 0.45, seed 44 | 0, 2, 3, 5, 6, 7, 17, 19, 20, 21, 27, 32, 34, 37, 41 | 15 | 6,688 |
| Tile 0.30, seed 42 | 0–7, 13, 19, 20, 21, 29, 33, 35, 38, 39 | 17 | 4,480 |

Different seeds find different masks with the same cycle budget; tiles 6 and 7 are off in every run.

### 5.3 Training behaviour

![Training curves](docs/figures/fig_training_curves.png)

The soft-gate phase (epochs 1–150) oscillates in cycle-active fraction; the knapsack projection at epoch 151 lands within the budget and the remaining 100 epochs recover accuracy with a fixed mask. Per-epoch histories are in [`reports/training_runs/`](reports/training_runs/).

### 5.4 Cycle counts (RTL co-simulation, MEASURED)

| Design | Weights / flags | Cycles (image 0) | Six-image range | vs R1f |
| :-- | :-- | :-: | :-: | :-: |
| **R1k** | Published, `BASELINE_NO_GATE`, `KEEP_CONV1_LSB`, no `OPT_*` | 97,468 | – | +59.0 % |
| **R1f** | Published, `BASELINE_NO_GATE` + `OPT_QPACK/GETIMG/AVGPOOL` | 61,292 | – | baseline |
| **R2f** | per-channel Ada-KD s42, `STATIC_GATES` + 3 OPTs | 59,060 | – | −3.64 % |
| **Tile 0.45** | s42, `STATIC_GATES` + 3 OPTs | **52,892** | 52,892–52,895 | **−13.70 %** |
| **Tile 0.30** | s42, `STATIC_GATES` + 3 OPTs | **50,636** | 50,636–50,639 | **−17.39 %** |

The three shared-datapath optimisations alone (R1k → R1f) give a **1.590×** speed-up with byte-identical outputs. Prediction `61,292 − skipped cycles` was 64 cycles high for tile 0.45 (52,956 vs 52,892) and 128 high for tile 0.30 (50,764 vs 50,636); tile 0.45 seeds 43/44 (52,844 / 52,972) are **ESTIMATED** — no hardware flow was run for them.

### 5.5 Timing, resources and estimated latency (Vivado 2019.2, OOC, post-route)

Best met clock per design, equal-effort sweep ([`reports/hls_stage14_report.json`](reports/hls_stage14_report.json)):

| Design | Directive | 4.0 ns | 3.7 ns | 3.5 ns | 3.3 ns |
| :-- | :-- | :-: | :-: | :-: | :-: |
| R1f (published) | Default | – | +0.021 ✅ | −0.241 ❌ | – |
| R1f | Explore | – | +0.064 ✅ | −0.028 ❌ | – |
| R1f | ExtraTimingOpt | – | +0.020 ✅ | +0.030 ✅ | −0.233 ❌ |
| Tile 0.45 + `OPT_LB_PART` | Default | +0.001 ✅ | +0.061 ✅ | **+0.051 ✅** | not run |
| Tile 0.45 + `OPT_LB_PART` | ExtraTimingOpt | – | +0.007 ✅ | +0.043 ✅ | not run |
| Tile 0.30 + `OPT_LB_PART` | Default | +0.223 ✅ | +0.063 ✅ | **+0.020 ✅** | not run |
| Tile 0.30 + `OPT_LB_PART` | ExtraTimingOpt | – | +0.028 ✅ | +0.048 ✅ | not run |

(WNS in ns; ✅ = timing met.)

| Design @ 3.500 ns | LUT | FF | BRAM (of 216) | DSP | Latency (ESTIMATED) | Throughput (ESTIMATED) | vs R1f |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| R1f (ExtraTimingOpt) | 50,510 | 38,560 | 216 | 126 | 214.52 µs | 4,661.5 img/s | – |
| Tile 0.45 (Default) | 49,823 | 35,943 | 209 | 108 | **185.12 µs** | 5,401.8 img/s | **−13.70 %** (1.159×) |
| Tile 0.30 (Default) | 49,953 | 35,796 | 208 | 111 | **177.23 µs** | 5,642.5 img/s | **−17.39 %** (1.210×) |

Historical context (flag OFF, before the fix):

| Design | Clock | Result |
| :-- | :-: | :-- |
| R1f | 4.0 ns | WNS +0.064 ✅ |
| Old per-channel Ada-KD (R2f) | 4.0 ns | WNS −0.042 ❌ |
| Tile 0.45, Default | 4.0 ns | WNS −0.254 ❌ |
| Tile 0.45, Explore / ExtraTimingOpt | 4.0 ns | −0.047 / −0.003 ❌ |
| Tile 0.45, Default | 3.7 ns | WNS −0.419 ❌ |

Synthesis effect of the fix on tile 0.45: LUT 53,010 → 51,094, FF 39,655 → 35,847, unplaced WNS +0.517 → +1.177 ns.

### 5.6 C-simulation fidelity (as-shipped `FIX_FM_acc<16,9>` / `FIX_WT<12,4>`, 10,000 images)

| Model | HLS C-sim | PyTorch | Drop (pt) | 95 % CI of drop |
| :-- | :-: | :-: | :-: | :-: |
| Published FracBNN (R1f) | 88.11 % | 89.09 % | +0.99 | [+0.50, +1.48] |
| Per-channel Ada-KD s42 | 86.51 % | 87.16 % | +0.63 | [+0.11, +1.15] |
| **Tile 0.45 s42** | **88.59 %** | 88.64 % | +0.05 | [−0.36, +0.46] |
| Tile 0.30 s42 | 87.77 % | 88.02 % | +0.25 | [−0.22, +0.72] |

*Note on C-sim paired drops:* Published FracBNN and Ada-KD drops/CIs are vs. PyTorch `batch=1` (89.10 % and 87.14 %, vs. `batch=100` 89.09 % and 87.16 % shown above; `batch=100` drops are +0.98 `[+0.49, +1.47]` and +0.65 `[+0.13, +1.17]`). Tile 0.30 s42 is vs. `batch=100` (88.02 %; vs. `batch=1` 88.03 % it is +0.26 `[−0.21, +0.73]`). Drops are driven by near-boundary `QuantSign` flips (≈ 49 % disagreement when the logit margin is < 1, 0.08 % when it is ≥ 10).

---

## 6. What we built, stage by stage

Full narrative with commit hashes: [`docs/STAGES.md`](docs/STAGES.md). Every tracked file explained: [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md).

| Phase | Commits | What was done | Verified outcome |
| :-- | :-- | :-- | :-- |
| **P0–P2** | `f9c8c31`…`03e41ef` | Import baseline, deterministic seeding, CI, strict teacher loading, exact resume | CPU CI green; no silent random-teacher fallback |
| **P3–P5** | `d9e6589`…`dab93f4` | Gate-gradient fix, Kaggle wrappers, 10,000-image evaluation | Ada-KD 87.16 / 86.93 / 87.05 %; published 89.09 % |
| **H1–H1b** | `bf4f9c6`, `e1c60e8` | Strict golden exporter, `FIX_WT` / `QuantSign` audit | 0 `FIX_WT` saturations |
| **H2.0–H2.5** | `56b7167`…`8ced924` | Pristine HLS copy, Conv1 gate bug fix, `STATIC_GATES`, tile LSB skip, Conv1 LSB removal | 94,156 → 91,916 co-sim cycles |
| **Stage 1 / H3** | `8e0abd5`, `4a3a5f4` | 10,000-image fixed-point C-sim | Ada 86.51 %, published 88.11 % |
| **Stages 3–4** | `69b2f6d`…`774698a` | Live asserts, widened-type study, calibration of HLS pessimism, R0/R1/R2 synth + co-sim | 3.92× HLS LUT pessimism calibrated |
| **Stage 5** | `e67ddd0`…`f5819cb` | Cycle profile and shared-datapath optimisations | **1.590×**, byte-identical |
| **Stages 6–8** | `9c888b9`…`6239a0c` | Shadow check, fair OOC P&R matrix, strategy and 3.7 ns sweeps | R2f fails 4.0 ns by −0.042 ns |
| **Stages 9–11** | `fd60899`…`068be77` | Claims audit, `HARDWARE_RESULTS.md`, cycle ceiling, cross-checker | 15,008-cycle (24.5 %) ceiling proved; 41/41 scripted checks pass |
| **T1–T2** | `13bad14`, `4dd262a` | Cycle-weighted tile gates; knapsack freeze-and-project | 0 % undecided gates |
| **Stage 12 / T3** | `168adc2`, `c67a8c8` | Hardware flow and 3-seed evaluation for tile 0.45 | 88.74 ± 0.24 %, 52,892 cycles |
| **Stage 12b** | `79cfc99` | Hardware flow (pre-P&R) for tile 0.30 | 88.02 %, 50,636 cycles |
| **Stage 13** | `29c16fa` | Critical-path diagnosis, P&R strategy sweep | Root cause: 33:1 mux chain |
| **Stage 14** | `5acf35d` | `-DOPT_LB_PART` + equal-effort 17-run sweep | Both tile designs meet 3.5 ns |

---

## 7. Repository layout

```text
Adafracbnn/
├── README.md                   this file
├── CHANGES.md                  chronological change log
├── LICENSE                     BSD-3-Clause (upstream FracBNN copyright retained)
├── requirements.txt            torch 2.2.0, torchvision 0.17.0, numpy 1.26.4
├── cifar10.py                  student training (FracBNN / Ada-PG / Ada-KD / tile gates)
├── train_teacher.py            FP32 teacher training
├── kaggle_run.ipynb            Kaggle T4 runner (smoke sweep, 250-epoch runs)
├── model/fracbnn_cifar10.py    binary / PG / adaptive ResNet-20 and gate losses
├── utils/                      hls_cost.py (tile cycle costs), quantization, metrics
├── scripts/                    run_* wrappers, eval_full_test.py, export_hls_data.py,
│                               crosscheck_hardware_results.py, make_readme_figures.py
├── tests/                      CPU pytest suite (40 tests)
├── docs/
│   ├── STAGES.md               full stage-by-stage history
│   ├── FILE_GUIDE.md           role of every tracked file
│   └── figures/                PNGs used by this README
├── hls/
│   ├── PROVENANCE.md, REPRODUCE.md
│   └── xcel-cifar10/source/    Vivado HLS C++/Tcl (bnn_tiled.cc, pgconv.h, layer.h, ...)
└── reports/                    HARDWARE_RESULTS.md, eval_full_test.json,
                                hls_stage*_report.json, golden manifests,
                                training_runs/ (per-epoch histories)
```

---

## 8. Problems we hit and how we fixed them

| # | Problem | How we found it | Fix | Result |
| :-: | :-- | :-- | :-- | :-- |
| 1 | Teacher path silently fell back to **random weights** | Code audit before any long run | `strict=True` teacher loading, hard error on mismatch | No invalid KD runs |
| 2 | **Gate logits never moved** (weight decay and tiny LR zeroed their gradient) | Gate histograms stayed at init | Separate optimiser group: `gate_lr = 0.02`, `weight_decay = 0` for gate logits | Gates train |
| 3 | Reported accuracy was on **9,984 images** (`drop_last=True`) | Count mismatch against 10,000 | `scripts/eval_full_test.py` scores all 10,000 | Every table now 10k |
| 4 | **Conv1 read 48 extra gate entries** and fell back to runtime PG when gates were off | Truth-table test of `STATIC_GATES` | Conv1 forced `false`, index `% 672` | `STATIC_GATES` matches the truth table |
| 5 | **> 60 % of cycles were outside the gated convs** (quantise/pack, image load, avg-pool) | Cycle profile | `OPT_QPACK`, `OPT_GETIMG`, `OPT_AVGPOOL` | **1.590×**, identical outputs |
| 6 | Per-channel gating saved only **3.6 %** cycles | Off tiles were all layer 3 (96 cyc each) | Cycle-weighted, tile-aligned budget from real HLS costs | Tile 0.45: −13.7 % |
| 7 | Tile logits **chattered** (29–79 % undecided) | 10 Kaggle smoke runs | Freeze-and-project with exact 0/1 knapsack | 0 % undecided |
| 8 | Mask was **not purely learned** (ties resolved by cost; some learned-off layer-3 tiles switched on to use spare budget) | Read the `TILE FREEZE` log line | Documented as "cost-aware projected" everywhere | Honest attribution |
| 9 | `xelab` **segfaults** on the gated RTL during co-sim | Stock `cosim_design` crash | Manual `xelab --O0` + `xsim` on *unmodified* RTL | RTL bit-identical to C-sim |
| 10 | **Timing fails at 4.0 ns** for every gated design | Stage 12 P&R | Stage 13 path analysis → Stage 14 `-DOPT_LB_PART` | 3.5 ns met, +0 cycles |
| 11 | Early wall-clock claims were **inside P&R noise** | 0.251 ns spread between strategies on one netlist | Equal-effort sweeps; report cycles as the primary result | Claims restated |
| 12 | `MEM_OPT` (weights to LUTRAM) saved 72 BRAM but cost +5,093 LUT and timing | R2f_memopt: WNS −0.397 ns | Left as a documented negative result | Not used |
| 13 | Tiny FP32 differences flip `QuantSign` bits | Export outliers at `layer3.2.conv2` | Logged as diagnostic evidence, not hidden | Documented in manifests |
| 14 | Only ~30 GPU-h/week on Kaggle | Quota | Smoke sweeps first, one 250-epoch run per session | Three seeds finished |
| 15 | **No board available** | – | Everything labelled MEASURED / ESTIMATED / NOT AVAILABLE | No board claims |

---

## 9. How to replicate on another laptop

### Level 0 — CPU only, ~1 minute (Linux, macOS or Windows with WSL)

```bash
git clone https://github.com/i-am-somasai/Adafracbnn.git
cd Adafracbnn
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt pytest matplotlib           # CPU wheels are fine for tests
pytest -q                                                   # 40 tests
python scripts/crosscheck_hardware_results.py               # re-checks the tracked reports
python scripts/make_readme_figures.py                       # regenerates docs/figures/*.png
```

### Level 1 — train the models (NVIDIA GPU or Kaggle T4)

Full 250-epoch runs refuse to start on CPU unless you pass `--allow_cpu`. On a Kaggle T4 each run took about **4–4.5 h**. For a quick sanity check use `--smoke` (15 epochs).

```bash
# 0. quick check of the whole training stack (15 epochs)
python scripts/run_teacher.py --smoke --out_dir results_smoke

# 1. FP32 ResNet-20 teacher (92.08 %) -> results/model_teacher.pt
python scripts/run_teacher.py --seed 42 --epochs 250 --out_dir results

# 2. Per-channel Ada-KD.  NOTE: the CLI defaults are sw=1.0, ew=0.05;
#    pass the recipe explicitly to match the reported seeds 42/43/44.
python scripts/run_adaptive_pg_kd.py \
  --seed 42 --epochs 250 --teacher_path results/model_teacher.pt \
  --target_sparsity 0.15 --sparsity_weight 30 --entropy_weight 3.0 \
  --gate_lr 0.02 --kd_temperature 4.0 --kd_alpha 0.7 --out_dir results

# 3. Tile freeze-and-project, target 0.45 (88.64 %, 9/42 tiles off for seed 42)
python scripts/run_adaptive_pg_kd.py \
  --seed 42 --epochs 250 --teacher_path results/model_teacher.pt \
  --sparsity_weight 30 --entropy_weight 3.0 --gate_lr 0.02 \
  --kd_temperature 4.0 --kd_alpha 0.7 \
  --tile_gates --budget_mode cycles --target_active_cycles 0.45 \
  --tile_freeze_frac 0.6 --tile_ema_decay 0.8 --out_dir results
#    target 0.30:  --target_active_cycles 0.30        other seeds: --seed 43 / 44
```

CIFAR-10 is downloaded automatically to `--data_dir` (default `/tmp/cifar10_data`); a local `cifar-10-python.tar.gz` is extracted if present.

**On Kaggle:** open `kaggle_run.ipynb`, enable a GPU (T4) and Internet, upload the teacher checkpoint as a dataset and set `TEACHER_PATH`. The 250-epoch tile freeze-and-project run is the *Part 3B* cell: set `RUN_TILE_FREEZE_FULL = True`, choose `FREEZE_FULL_TARGET_ACTIVE_CYCLES` (0.45 or 0.30) and `TILE_SEEDS`, then run. Keep one 250-epoch run per Kaggle session to stay inside the weekly GPU quota.

### Level 2 — evaluate and export

```bash
# score checkpoints on 9,984 and 10,000 images (writes reports/eval_full_test.json)
python scripts/eval_full_test.py --artifacts_dir <dir_with_checkpoints> --data_dir /tmp/cifar10_data

# export weights + gates + golden vectors for HLS (tile model; keep outputs outside the repo)
python scripts/export_hls_data.py --checkpoint <tile_t045.pt> --arch adaptive-pg-kd \
  --tile_gates --no_abort_gates --tol 1e-5 --linear_rel_tol 1e-5 \
  --num_images 10000 --chunk_size 1000 \
  --out_dir <scratch_hls_dir> --golden_dir <scratch_golden_dir>
```

### Level 3 — hardware flow (Linux, Vivado HLS 2019.2 + Vivado 2019.2, device `xczu3eg-sbva484-1-e`)

The complete, step-by-step procedure (scratch-directory setup, C-sim, `csynth_design`, `xsim` co-simulation with the `xelab --O0` workaround, OOC synthesis and P&R Tcl) is in **[`hls/REPRODUCE.md`](hls/REPRODUCE.md)**. Essentials:

```bash
source "$VIVADO_ROOT/settings64.sh"
export CFLAGS="-DSTATIC_GATES -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL"            # tile / gated designs
export CFLAGS_BASELINE="-DBASELINE_NO_GATE -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL"  # R1f baseline
export CFLAGS_FIXED="$CFLAGS -DOPT_LB_PART"                                      # Stage 14 timing fix
```

| Row | Flags | Purpose |
| :-- | :-- | :-- |
| R1k | `-DBASELINE_NO_GATE -DKEEP_CONV1_LSB` | closest to upstream FracBNN |
| R1f | `-DBASELINE_NO_GATE -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL` | fair baseline |
| R2f | `-DSTATIC_GATES -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL` | gated design |
| R2f + fix | R2f flags `+ -DOPT_LB_PART` | meets 3.5 ns |

Rules that keep the results valid: run everything in a scratch directory outside the repository; never edit `hls/xcel-cifar10/source/typedefs.h`; run **one Vivado job at a time** (peak ≈ 6.2 GiB in `synth_design`); label every hardware number MEASURED / ESTIMATED.

Typical durations: chunked C-sim 10k ≈ 13–25 min, `csynth_design` ≈ 62–72 min, co-sim ≈ 4–17 min, OOC P&R ≈ 12–25 min per run.

### Checkpoint fingerprints (SHA-256)

| Checkpoint | Manifest | SHA-256 |
| :-- | :-- | :-- |
| `model_adaptive-pg-kd_seed42.pt` | [`hls_golden_manifest.json`](reports/hls_golden_manifest.json) | `2633968cc9795cbd028bf74b4255a71cfadde63ebab9e80677b4da1a51f46dce` |
| `fracbnn-cifar10.pt` (upstream) | [`hls_golden_manifest_fracbnn.json`](reports/hls_golden_manifest_fracbnn.json) | `2c990ab62bea9443046e63a97f80af4505b4db25260d7e93822cd509d4a4b8fc` |
| tile t=0.45 seed 42 | [`hls_golden_manifest_tile_t045_seed42.json`](reports/hls_golden_manifest_tile_t045_seed42.json) | `0bb232f03b0bb3aae9c80ec2703a7521d753bb06768cd25e33f554288d84ce1e` |
| tile t=0.30 seed 42 | [`hls_golden_manifest_tile_t030_seed42.json`](reports/hls_golden_manifest_tile_t030_seed42.json) | `39659a9201c3ae00dbfdb6e3b3db09901a30de3f02ce01d1d532ee5c294d9a1c` |

Model weights (`*.pt`) are git-ignored and not distributed here; train them with Level 1, or verify your own against these hashes.

### Troubleshooting

| Symptom | Cause / fix |
| :-- | :-- |
| `Refusing to run 250 epochs on CPU` | Use a GPU, or `--smoke`, or `--allow_cpu` if you really mean it |
| Teacher checkpoint error | Loading is strict on purpose; retrain the teacher or fix the path — never bypass `strict` |
| Accuracy differs by ~0.0x % between runs | GPU non-determinism; compare against the seed statistics in §5.1 |
| `xelab` segmentation fault | Use the manual `xelab --O0` procedure in `hls/REPRODUCE.md` §6 |
| Vivado out of memory | Run one job at a time; ≥ 8 GiB RAM free |

---

## 10. Limitations and honest caveats

1. **No physical board.** No bitstream, no AXI/PS wrapper, no power measurement. Full-system integration could change timing.
2. **Latency and throughput are ESTIMATED** (`cycles × period`) and only for runs that met the clock. They are OOC numbers.
3. **Equal-clock comparison.** At 3.5 ns the −13.70 % / −17.39 % latency equals the cycle ratio by construction. We make **no separate frequency claim**: single-run WNS noise is about ±0.06 ns, strategy choice alone moved one netlist by 0.251 ns, tile designs were not swept below 3.5 ns, and the baseline was (it failed at 3.3 ns).
4. **R1f only meets 3.5 ns with `ExtraTimingOpt`** (Default −0.241, Explore −0.028); both tile designs meet it with Default and ExtraTimingOpt.
5. **Seed coverage.** Tile 0.45 has 3 seeds in PyTorch and C-sim, but co-sim and P&R only for seed 42. Tile 0.30 is **single-seed**. No-KD controls have one seed.
6. **Cost-aware projected mask.** In seed 42, layer-1 tiles 2, 3, 5 were switched off by cost on EMA ties (0.5) and six learned-off layer-3 tiles (25, 33, 35, 36, 38, 40) were switched on because budget remained. The mask is a hardware-feasible projection of the learned probabilities, not a pure learning outcome.
7. **Co-sim coverage.** RTL co-simulation ran on 1–6 images (cycle spread 3 cycles), not all 10,000; the 10,000-image check is C-simulation.
8. **Fixed-point drop.** As-shipped `<16,9>/<12,4>` types lose 0.05–0.99 pt versus PyTorch depending on the model; widened types reduce it in C-sim but were not synthesised.
9. **Export outliers.** Isolated FP32 differences up to ≈ 3.2e-5 at `layer3.2.conv2` exceed the strict 1e-5 threshold for the tile models; they are recorded in the manifests (`--no_abort_gates`).
10. **BRAM side effect.** `-DOPT_LB_PART` uses 209 vs 208 BRAM on tile 0.45 (one buffer binds to 2 RAMB36); not on a critical path.
11. **Negative results kept:** `MEM_OPT` hurts timing; `OPT_MSB_REG` added 0 cycles and fixed nothing; 3.0 ns HLS targets fail.

---

## 11. Roadmap

| Item | Status |
| :-- | :-- |
| Training, export, C-sim, co-sim, OOC P&R for tile 0.45 / 0.30 | Done (Stages T1–14) |
| Seeds 43/44 for tile 0.30 | Not done (≈ 4.5 GPU-h each) |
| Co-sim of seeds 43/44 and a larger (≈ 20-image) co-sim set | Not done |
| Clock sweep below 3.5 ns for the tile designs | Not done |
| Same-recipe no-KD seeds 43/44 | Not done |
| Full Vivado block design, bitstream, Ultra96-V2 board run | Out of scope / NOT DONE |

---

## 12. Acknowledgements, licence, citation

This work derives from Cornell Zhang Group's **FracBNN** ([`cornell-zhang/FracBNN`](https://github.com/cornell-zhang/FracBNN), FPGA 2021). Retained from upstream: the binary/2-bit ResNet-20 backbone, thermometer input encoder, threshold PG convolution, and the Vivado HLS `FracNet_T` tiled accelerator (`typedefs.h`, inner tile datapath). New here: differentiable per-channel and cycle-weighted tile gates, knapsack freeze-and-project, the KD pipeline, `STATIC_GATES` tile skipping, shared-datapath cycle optimisations, 10,000-image golden verification and the OOC timing study.

Licensed under the **BSD 3-Clause License** ([LICENSE](LICENSE)); the upstream copyright notice is retained.

```bibtex
@inproceedings{zhang2021fracbnn,
  title     = {FracBNN: Accurate and FPGA-Efficient Binary Neural Networks with Fractional Activations},
  author    = {Zhang, Yichi and Pan, Junhao and Liu, Xinheng and Chen, Hongzheng and Chen, Deming and Zhang, Zhiru},
  booktitle = {Proceedings of the 2021 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (FPGA)},
  year      = {2021}
}
```

---

## 13. Maintainer and contact

| | |
| :-- | :-- |
| **Maintainer** | **Gaganam H V S M Soma Sai** |
| **Email** | [gaganamhvsmsomasai@gmail.com](mailto:gaganamhvsmsomasai@gmail.com) |
| **Affiliation** | B.Tech, Electronics and Communication Engineering, IIIT Kottayam |
| **Project** | B.Tech Project (BTP) — Ada-FracBNN |
| **Issues** | [github.com/i-am-somasai/Adafracbnn/issues](https://github.com/i-am-somasai/Adafracbnn/issues) |

Questions, bug reports and replication reports are welcome — please include the commit hash, the exact command, and (for hardware issues) the Vivado version.

---

## 14. Glossary

| Term | Meaning |
| :-- | :-- |
| **BNN** | Binary neural network; dot products become XNOR-popcount |
| **PG** | Precision gating: always run the MSB pass, run the LSB pass only when needed |
| **Tile** | 16 output channels, the unit the FPGA schedules (`OUT_CHANNEL_PARALLELISM = 16`); 42 in total |
| **MSB / LSB pass** | The two calls to `binary_conv3x3_tile`; skipping the LSB pass saves its whole loop |
| **KD** | Knowledge distillation from the FP32 teacher (T = 4, α = 0.7) |
| **Knapsack projection** | Exact 0/1 dynamic programme choosing the tile subset with the highest EMA probability under a cycle budget |
| **C-sim / csynth / co-sim** | HLS functional simulation / RTL generation / cycle-accurate RTL simulation |
| **OOC** | Out-of-context: the accelerator alone, no Zynq PS or AXI shell |
| **WNS** | Worst negative slack; ≥ 0 means the clock is met |
| **MEASURED / ESTIMATED / NOT AVAILABLE** | Produced by a tool / derived from measured numbers / never run |
| **QuantSign fragility** | A near-boundary 2-bit quantisation step flipped by ~1e-6 numerical noise |
