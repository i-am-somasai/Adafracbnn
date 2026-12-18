# Ada-FracBNN (CIFAR-10)

**Adaptive per-channel and cycle-weighted tile precision gating for FracBNN ResNet-20 on CIFAR-10**, spanning reproducible PyTorch training, knowledge distillation, HLS golden-vector verification, and Vivado HLS / Vivado `2019.2` out-of-context place-and-route targeting the Ultra96-V2 FPGA (`xczu3eg-sbva484-1-e`).

> [!IMPORTANT]
> **What IS and IS NOT Claimed**
> - **No physical board run exists (`NOT AVAILABLE`).** No bitstream was generated and no power or wall-clock board measurement was taken on an Ultra96-V2.
> - **What hardware numbers represent:** All hardware metrics come from Vivado HLS `2019.2` C-simulation (`N = 10,000`), `1`-image `xsim` C/RTL co-simulation (`MEASURED` cycle counts), and Vivado `2019.2` **out-of-context (OOC)** synthesis and place-and-route (`MEASURED` resource counts and WNS without an AXI/PS shell). Throughput (`img/s`) and latency (`us = cycles * period`) are **ESTIMATED**.
> - **Single-seed hardware flows:** Hardware exports and P&R were executed on **Ada-KD seed 42** and **Tile freeze-and-project `t=0.45` seed 42** (**Ada-KD seeds 43 and 44** were evaluated in PyTorch across 10,000 images, not synthesized).
> - **Cost-aware projected masks:** Tile-gated models use a cost-aware projected mask derived from a calibrated HLS LSB-cycle cost budget (`utils/hls_cost.py`) and an exact `0/1` knapsack projection freeze (`--tile_freeze_frac`), rather than unrestricted per-channel gating.

---

## 1. Project in 60 Seconds

[FracBNN](https://arxiv.org/abs/2012.12206) accelerates binary ResNet-20 on FPGAs by combining a **binary MSB convolution pass** with an optional **per-pixel 2nd-bit (LSB) precision-gating (PG) pass** computed at runtime whenever a truncated MSB accumulator exceeds a learned channel threshold.

**Ada-FracBNN** adds learnable **per-channel gates** (`672` channels across the `18` gated `3x3` convolutions: `6 x 16 + 6 x 32 + 6 x 64`) or **16-channel tile gates** (`42` hardware tiles aligned to HLS `OUT_CHANNEL_PARALLELISM = 16`), trained jointly with **Knowledge Distillation (KD)** from an FP32 ResNet-20 teacher (`92.08%`). On FPGA hardware (`FracNet_T`), statically forcing an off tile skips its entire LSB convolution pass outside the inner pipeline loop (`STATIC_GATES` + H2.3 tile skipping) and removes the runtime PG multiply/compare datapath (`-16` proven DSPs in `binary_conv3x3_tile`, `-18` DSPs overall).

Target platform across all hardware verification stages: **Ultra96-V2 (`xczu3eg-sbva484-1-e`)**, **Vivado HLS `2019.2`** / **Vivado `2019.2`**, nominal clock target `4.000 ns` (`250 MHz`, `12.5%` HLS clock uncertainty).

```mermaid
flowchart LR
    T["PyTorch Training<br/>(cifar10.py / KD /<br/>Tile Freeze DP)"] --> E["Strict Export &<br/>Golden Vectors<br/>(export_hls_data.py)"]
    E --> C["Vivado HLS 2019.2<br/>C-Sim N=10,000<br/>(tb_golden.cc)"]
    E --> S["Vivado HLS 2019.2<br/>csynth_design<br/>(syn.tcl)"]
    S --> X["1-Image xsim<br/>RTL Co-Sim<br/>(cosim / xelab --O0)"]
    S --> V["Vivado 2019.2 OOC<br/>synth_design & P&R<br/>(4.000 ns / 3.700 ns)"]
```

---

## 2. Headline Results

### Software Accuracy & Gate Budgets (CIFAR-10 Test Set)

PyTorch training loops originally evaluated `9,984` images (`batch_size=128, drop_last=True`), whereas full-dataset evaluation ([`scripts/eval_full_test.py`](scripts/eval_full_test.py)) scores all `10,000` images (`batch_size=100`, and `batch_size=1` where noted). All values below are `MEASURED` from [`reports/eval_full_test.json`](reports/eval_full_test.json) unless labelled `N/A`.

| Model | Variant / Seed | Acc (`N=9,984`) | Acc (`N=10,000`) | Active 2-bit Channels | Off 16-ch Tiles | Cycle-Active Fraction | Effective Bits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 ResNet-20 Teacher | `teacher` (seed 42) | `92.08%` (`92.0773`) | `92.08%` | N/A (FP32) | N/A | N/A | `32.00` |
| Published FracBNN | `fracbnn-cifar10.pt` | `89.09%` (`89.0925`) | `89.09%` | runtime PG (`59.62%` sparse) | `0 / 42` | N/A (per-pixel) | runtime PG |
| Scratch Baseline PG | `binput-pg` | `87.81%` (`87.8105`) | `87.82%` | runtime PG (`48.19%` sparse) | `0 / 42` | N/A (per-pixel) | runtime PG |
| Ada-PG (no KD) | `adaptive-pg` (seed 42) | `86.29%` (`86.2881`) | `86.29%` | `17.71%` | `13 / 42` | `0.8614` (`12,928/15,008`) | `1.288` |
| Ada-PG + KD | `adaptive-pg-kd` (seed 42) | `87.16%` (`87.1595`) | `87.16%` | `15.77%` | `14 / 42` | `0.8550` (`12,832/15,008`) | `1.263` |
| Ada-PG + KD | `adaptive-pg-kd` (seed 43) | `86.93%` (`86.9291`) | `86.93%` | `15.62%` | `7 / 42` | `0.9275` (`13,920/15,008`) | `1.229` |
| Ada-PG + KD | `adaptive-pg-kd` (seed 44) | `87.04%` (`87.0393`) | `87.05%` | `15.48%` | `17 / 42` | `0.8358` (`12,544/15,008`) | `1.288` |
| **Tile Freeze (`t=0.45`) + KD** | `tile-t0.45` (seed 42) | `88.63%` (`88.6318`) | `88.64%` | `78.57%` | `9 / 42` | **`0.4446` (`6,672/15,008`)** | `1.662` |

### Hardware Verification Matrix (`xczu3eg-sbva484-1-e`, As-Shipped `FIX_FM_acc<16,9>`, `FIX_WT<12,4>`)

Every row builds with shared-datapath optimizations enabled (`OPT_QPACK`, `OPT_GETIMG`, `OPT_AVGPOOL`) except `R1k`, which keeps the official/original Conv1 LSB pass (`KEEP_CONV1_LSB`) and shared-datapath loops unmodified (`OPT_*` OFF). Board timing and power are `NOT AVAILABLE`.

| Row | Weights & Flags | HLS C-Sim Acc (`N=10,000`, vs PT `b1` drop) | MEASURED Cycles (`1`-img Cosim) | OOC WNS @ `4.000 ns` (`MEASURED`) | Own Best Period (`ns`) *(WNS `MEASURED`; period = target - WNS, `ESTIMATED`)* | ESTIMATED Latency (`us` @ Own Period) | LUT / FF / BRAM\_36K / DSP (`4.000 ns` OOC P&R) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1k`** (Official-equiv baseline) | Pub FracBNN (`BASELINE_NO_GATE`, `KEEP_CONV1_LSB`) | `88.11%` (`+0.99 pt`, `[+0.50, +1.48]`) | `97,468` | `+0.098 ns` (**PASS**) | `<= 3.700` (`WNS +0.049` `MEASURED`, **PASS**) | `360.63` @ `3.700` (`389.87` @ `4.000`) | `48,749` / `36,922` / `216/216` / `126` |
| **`R1f`** (Baseline + 3 OPTs) | Pub FracBNN (`BASELINE_NO_GATE`, `OPT_QPACK`, `OPT_GETIMG`, `OPT_AVGPOOL`) | `88.11%` (`+0.99 pt`, `[+0.50, +1.48]`) | `61,292` (`1.590x` vs `R1k`) | `+0.064 ns` (**PASS**) | `<= 3.700` (`WNS +0.021` `MEASURED`, **PASS**) | `226.78` @ `3.700` (`245.17` @ `4.000`) | `50,011` / `38,205` / `216/216` / `126` |
| **`R2f`** (Channel-gated Ada) | Ada-KD seed 42 (`STATIC_GATES`, 3 `OPT_*`, `14/42` off) | `86.51%` (`+0.63 pt`, `[+0.11, +1.15]`) | `59,060` (`-3.64%` vs `R1f`) | `-0.042 ns` (**FAIL**; `236.24 us` nominal is **HYPOTHETICAL**) | `4.042` (`4.000 - (-0.042)`, `ESTIMATED`) / `4.133` (`3.700 - (-0.433)`, `ESTIMATED`) | `238.72` @ `4.042` / `244.09` @ `4.133` | `51,742` / `39,525` / `208/216` / `108` |
| **`R2f_tile045`** (Cycle-weighted tile freeze) | Tile `t=0.45` seed 42 (`STATIC_GATES`, 3 `OPT_*`, `9/42` off) | `88.59%` (`+0.05 pt`, `[-0.36, +0.46]`) | **`52,892`** (`-13.70%` vs `R1f`) | `-0.254 ns` (**FAIL**; `211.57 us` nominal is **HYPOTHETICAL**) | `4.254` (`4.000 - (-0.254)`, `ESTIMATED`) / `4.119` (`3.700 - (-0.419)`, `ESTIMATED`) | `225.00` @ `4.254` / `217.86` @ `4.119` | `51,850` / `39,562` / `208/216` / `108` |

> [!NOTE]
> For passing baseline rows (`R1k`, `R1f`), `3.700 ns` is an **upper bound** on minimum achievable clock period (the router stops once `WNS >= 0`); true unconstrained `Fmax` was not swept past `3.700 ns`. Across `5` P&R runs on the failing channel-gated Ada family (`R2f` variants), single-run WNS spread is `-0.042 ns` to `-0.433 ns` (about `+-0.1–0.2 ns` seed/strategy P&R noise). Sources: [`reports/hls_stage7_report.json`](reports/hls_stage7_report.json), [`reports/hls_stage12_report.json`](reports/hls_stage12_report.json), and [`reports/HARDWARE_RESULTS.md`](reports/HARDWARE_RESULTS.md).

---

## 3. Glossary

- **BNN (Binary Neural Network):** Network whose activations/weights are constrained to 1-bit (`{-1, +1}` mapped to `{0, 1}` in hardware), turning dot products into XNOR-popcounts.
- **FracBNN:** Mixed `1`-bit / `2`-bit (`{0, 1, 2, 3}` quantized via `to2bit`) ResNet-20 using a 96-bit thermometer-encoded RGB input layer and per-pixel precision gating.
- **PG (Precision Gating):** FracBNN mechanism that always executes a 1-bit MSB `3x3` conv pass and conditionally executes a 1-bit LSB pass. Originally gated per pixel via `msb_scale * sum > threshold`; Ada-FracBNN replaces this at synthesis with `STATIC_GATES`.
- **16-channel tile:** Hardware scheduling unit (`OUT_CHANNEL_PARALLELISM = 16`, `42` tiles across the `18` gated layers: `6` in Layer 1, `12` in Layer 2, `24` in Layer 3).
- **MSB / LSB pass:** The two consecutive calls to `binary_conv3x3_tile` inside `pg_conv3x3_tile`; skipping the LSB pass happens outside the inner pipeline only when all `16` channels of a tile are off.
- **KD (Knowledge Distillation):** Training binary student logits toward an FP32 teacher's softened distribution (`temperature = 4.0`, `alpha = 0.7`) alongside cross-entropy.
- **C-sim / RTL Co-sim / csynth:** Vivado HLS `C++` functional simulation (`csim_design`), RTL synthesis generating Verilog (`csynth_design`), and cycle-accurate C/RTL co-simulation (`cosim_design` using `xsim`).
- **OOC synth & P&R:** Vivado **out-of-context** RTL synthesis and place-and-route of `FracNet_T` standalone (no Zynq PS, DMA, or AXI interconnect wrapper).
- **WNS / TNS:** Worst Negative Slack and Total Negative Slack at the target clock period (`WNS >= 0` passes timing).
- **QuantSign fragility:** Near-boundary `to2bit` / `QuantSign` step flips where `~1e-6` FP32/batch differences invert a quantized bit and propagate to a multi-unit logit shift.
- **Cycles vs wall-clock:** Total inference cycle count (`cosim`) multiplied by minimum achievable clock period (`cycles * period`), which can make a lower-cycle design slower in `us` if its critical path worsens.

---

## 4. How the Problem Was Tackled

The first audit of the imported codebase uncovered silent training and export bugs: missing teacher fallback to random weights, zeroed gate-logit gradients caused by weight decay and low learning rate, `9,984`-sample dataloader truncation (`drop_last=True`), and HLS Conv1 erroneously consuming `48` extra entries of `gate_mask[672]` while falling back to runtime PG thresholds when gates were off (`STATIC_GATES` missing). Fixing these established a clean `87.16%` Ada-KD (`seed 42`) checkpoint and a verified, live-assert `N=10,000` fixed-point C-simulation match (`86.51%`, `0.63 pt` drop vs PyTorch `b1`, statistically indistinguishable from published FracBNN's `0.99 pt` drop).

When translated to hardware with `H2.3` tile-aligned LSB skipping and `H2.5` Conv1 LSB removal, a cycle profile revealed two surprises. First, `60%+` of runtime latency sat outside gated convolutions in shared non-conv loops (`quant_and_pack`, unpipelined `LOOP_GetImg`, and `avgpool_concat`); optimizing those shared loops (`OPT_QPACK`, `OPT_GETIMG`, `OPT_AVGPOOL`) cut baseline runtime by `1.590x` (`97,468 -> 61,292` cycles) with byte-identical outputs. Second, unconstrained channel gating (`Ada-KD seed42`) turned off `14/42` tiles *exclusively in Layer 3* (`96` cycles/tile) while keeping Layer 1 (`1,104` cycles/tile, `44.1%` of the entire `15,008`-cycle gating pool) active, saving only `3.64%` (`2,232` cycles) over `R1f`—too little to offset a `+42 ps` OOC critical-path regression inside `binary_conv3x3_tile`'s 11-level LUT/MUXF read tree.

Because per-channel penalties could not shut down whole `16`-channel tiles in expensive early layers, Stage T1 introduced a **tile-aligned, HLS-cycle-weighted budget** (`42` shared tile logits, exact `1,104 / 304 / 96` LSB costs from `utils/hls_cost.py`). Tile logits initially chattered near the boundary across epochs (`29–79%` undecided in 10 Kaggle smoke runs, outputs not tracked in the repo), so Stage T2 added **freeze-and-project** (`--tile_freeze_frac 0.6`): an EMA of gate probabilities selects the optimal tile subset via an **exact `0/1` knapsack DP** (`16`-cycle units) and freezes the binary mask (`0%` undecided) for the remaining epochs of weight tuning. With `target_active_cycles = 0.45` (`seed 42`), this cost-aware projected mask kept accuracy at **`88.64%`** (`+1.48 pt` over unconstrained Ada-KD seed 42, only `0.45 pt` below published FracBNN) — noting that `tile-t0.45` uses `78.6%` of channels at 2-bit vs `15.8%` for `Ada-KD`, so the `+1.48 pt` comparison is at equal cycle objective rather than equal bits — and cut cycles by **`-13.70%`** vs `R1f` (`52,892` vs `61,292`, `MEASURED`). However, its `ESTIMATED` wall-clock latency (`225.00 us` @ `4.254 ns` vs `R1f` `226.78 us` @ `3.700 ns`) is a `0.8%` difference, well within P&R noise (single-run WNS spread on one design is several percent), and gated builds still fail the `4.000 ns` (`250 MHz`) OOC timing target.

---

## 5. Stage-by-Stage History

Full per-stage details (goal, implementation, problems hit, resolution, commit hashes, and artifact links) live in **[docs/STAGES.md](docs/STAGES.md)**.

| Stage | Commit(s) | Focus | Key Verified Outcome |
| :--- | :--- | :--- | :--- |
| **P0–P2** | `f9c8c31`..`03e41ef` | Baseline import, seeding/CI, strict teacher & resume | Deterministic CPU CI; `strict=True` teacher loading; exact epoch/optimizer resume |
| **P3–P5** | `d9e6589`..`dab93f4` | Gate gradient fix, Kaggle wrappers, `10,000`-image eval | Ada-KD seeds `42/43/44` (`87.16% / 86.93% / 87.05%`); published FracBNN `89.09%` |
| **H1–H1b** | `bf4f9c6`, `e1c60e8` | Strict golden exporter & `FIX_WT` / `QuantSign` audit | `0` `FIX_WT` saturations; `QuantSign` fragility documented |
| **H2.0–H2.2** | `56b7167`..`8b361d0` | Pristine HLS copy, Conv1 `false` + `%672`, `STATIC_GATES` | Fixed 48-entry Conv1 gate overrun; `STATIC_GATES` matches truth table |
| **Stage 1 / H3** | `8e0abd5`, `4a3a5f4` | `N=10,000` fixed-point C-sim (Ada vs Published) | Ada `86.51%` (`+0.63 pt` drop) vs Pub `88.11%` (`+0.99 pt`); no penalty diff |
| **H2.3 & H2.5** | `9b9ce03`..`8ced924` | Tile-aligned LSB skip + Conv1 LSB removal | `94,156` baseline / `91,916` Ada cosim cycles (`14` gated + `3` Conv1 skipped) |
| **Stage 3 (3A–3E)** | `69b2f6d`..`401caeb` | Live asserts, widened `10k`, pristine audit, `BASELINE_NO_GATE` | Proven live asserts; widened `+0.65/+0.54 pt`; pristine mask `98.5%` ON |
| **Stage 4 (4A–4E)** | `b2b16e9`, `774698a` | Official diff, Apr-5 calibration, `R0/R1/R2` synth & cosim | `3.92x` HLS LUT pessimism calibrated; `R1` `94,156` / `R2` `91,916` cosim |
| **Stage 5 (5A–5D)** | `e67ddd0`..`f5819cb` | Cycle profile & `OPT_QPACK` / `OPT_GETIMG` / `OPT_AVGPOOL` / `MEM_OPT` | `1.590x` cycle speedup (`R1k 97,468 -> R1f 61,292`); `MEM_OPT` hurts P&R |
| **Stage 6 (6A–6E)** | `9c888b9`, `a6891d0` | `N=10,000` shadow-check & fair OOC P&R matrix | `0` diffs across `10k`; `R1k/R1f` PASS `4.000 ns`, `R2f` FAILS `-0.042 ns` |
| **Stage 7–8** | `146d7e9`..`6239a0c` | CI fix, `Explore` P&R, `3.700 ns` sweep, `OPT_MSB_REG`, `3.0 ns` HLS | `R1k/R1f` pass `3.700 ns`; all tool levers on frozen Ada tile fail `4.000 ns` |
| **Stage 9–11** | `fd60899`..`068be77` | Claims audit, [`HARDWARE_RESULTS.md`](reports/HARDWARE_RESULTS.md), `3B` ceiling, cross-checker | `15,008`-cycle (`24.5%`) gating ceiling proved; `41/41` scripted checks PASS |
| **Stage T1–T2** | `13bad14`, `4dd262a` | Cycle-weighted tile gates + knapsack freeze-and-project | Exact `0/1` DP projection (`0%` undecided); `t=0.45` achieves `88.64%` (`9/42` off) |
| **Stage 12** | `168adc2` | Full hardware flow for `tile t=0.45` seed `42` | `88.59%` C-sim (`+0.05 pt` drop); `52,892` cosim cycles; `225.00 us` @ `4.254 ns` |

---

## 6. Repository Structure

Every tracked file (`74` files at Commit 46 + `2` files in `docs/`) is documented with its role and caveats in **[docs/FILE_GUIDE.md](docs/FILE_GUIDE.md)**.

```text
Adafracbnn/
├── README.md                  # Project overview, headline tables, replication & caveats
├── CHANGES.md                 # Chronological log across all 46 implementation commits
├── LICENSE                    # Upstream BSD 3-Clause license (Cornell Zhang Group)
├── cifar10.py                 # Student training (FracBNN / Ada-PG / Ada-KD / Tile-DP)
├── train_teacher.py           # FP32 ResNet-20 teacher training
├── kaggle_run.ipynb           # Kaggle GPU notebook (baseline, Stage T1, Stage T2 runs)
├── requirements.txt           # Pinned torch==2.2.0, torchvision==0.17.0, numpy==1.26.4
├── model/fracbnn_cifar10.py   # Binary/PG/Ada ResNet-20 & sparsity/entropy losses
├── utils/                     # quantization.py, hls_cost.py (15,008 DP), metrics.py, utils.py
├── scripts/                   # Wrappers, eval_full_test.py, export_hls_data.py, crosscheck
├── tests/                     # CPU pytest suite + synthetic CIFAR-10 subprocess runner
├── docs/                      # STAGES.md (full narrative) & FILE_GUIDE.md (76 files)
├── hls/                       # PROVENANCE.md, REPRODUCE.md & Vivado HLS C++/Tcl sources
│   └── xcel-cifar10/source/   # bnn_tiled.cc, pgconv.h, layer.h, typedefs.h, *_golden*
└── reports/                   # HARDWARE_RESULTS.md, eval_full_test.json, hls_stage*.json
```

---

## 7. How to Replicate

### Environment & Dataset

- **Python dependencies ([`requirements.txt`](requirements.txt)):** `torch==2.2.0`, `torchvision==0.17.0`, `numpy==1.26.4` (install `pytest` for unit tests).
- **Hardware toolchain:** Xilinx **Vivado HLS `2019.2`** and **Vivado `2019.2`** targeting `xczu3eg-sbva484-1-e`.
- **Dataset:** CIFAR-10 (`--data_dir` downloads automatically on internet-enabled hosts, or auto-extracts `cifar-10-python.tar.gz` locally).

### Verification Commands (CPU, < 1 min)

```bash
pytest -q
python scripts/crosscheck_hardware_results.py
```

### Training Commands (GPU Recommended; Exact Recipes Used for Reported Models)

Full `250`-epoch runs refuse CPU unless `--allow_cpu` is passed (`~4–4.5 h` per `250`-epoch tile-freeze run on a Kaggle T4, observed):

```bash
# 1. FP32 ResNet-20 Teacher (92.08%) -> saves results/model_teacher.pt
python scripts/run_teacher.py --seed 42 --epochs 250 --out_dir results

# 2. Ada-FracBNN + KD (channel gates: sw=30, ew=3.0, T_kd=4, alpha=0.7, gate_lr=0.02, T_gate 5->1)
#    Default CLI flags in run_adaptive_pg_kd.py are sw=1.0, ew=0.05; pass -sw 30 -ew 3.0 to match seeds 42/43/44!
python scripts/run_adaptive_pg_kd.py \
  --seed 42 --epochs 250 --teacher_path results/model_teacher.pt \
  --target_sparsity 0.15 --sparsity_weight 30 --entropy_weight 3.0 \
  --gate_lr 0.02 --kd_temperature 4.0 --kd_alpha 0.7 --out_dir results

# 3. Cycle-Weighted Tile Freeze-and-Project (target 0.45, seed 42 -> 88.64%, 9/42 tiles off)
python scripts/run_adaptive_pg_kd.py \
  --seed 42 --epochs 250 --teacher_path results/model_teacher.pt \
  --sparsity_weight 30 --entropy_weight 3.0 --gate_lr 0.02 \
  --kd_temperature 4.0 --kd_alpha 0.7 \
  --tile_gates --budget_mode cycles --target_active_cycles 0.45 \
  --tile_freeze_frac 0.6 --tile_ema_decay 0.8 --out_dir results
```

### Full Test Evaluation & Golden Export

```bash
# Score checkpoints (requires checkpoints under ARTIFACTS_DIR) on 9,984 & 10,000 images
python scripts/eval_full_test.py --artifacts_dir <artifacts_dir> --data_dir /tmp/cifar10_data

# Export Ada-KD seed 42 to an isolated scratch dir + golden N=100 / N=1000 / N=10,000 vectors
python scripts/export_hls_data.py --checkpoint <ckpt.pt> --arch adaptive-pg-kd \
  --num_images 10000 --chunk_size 1000 --skip_numpy_gates \
  --out_dir <scratch_hls_dir> --golden_dir <scratch_golden_dir>

# For Stage 12 tile freeze t=0.45 (expects --tile_gates; records N=100 diagnostic gate evidence):
python scripts/export_hls_data.py --checkpoint <tile_t045.pt> --arch adaptive-pg-kd \
  --tile_gates --no_abort_gates --tol 1e-5 --linear_rel_tol 1e-5 \
  --num_images 10000 --chunk_size 1000 \
  --out_dir <scratch_hls_dir> --golden_dir <scratch_golden_dir>
```

### Hardware Simulation, Synthesis & P&R

All Vivado HLS / Vivado `2019.2` build commands, `-D` macro combinations (`STATIC_GATES`, `BASELINE_NO_GATE`, `KEEP_CONV1_LSB`, `OPT_QPACK`, `OPT_GETIMG`, `OPT_AVGPOOL`), the `xelab --O0` simulation SIGSEGV workaround, and expected runtimes (`~13–25 min` chunked C-sim `10k`, `~66–72 min` `csynth_design`, `~4–15 min` cosim, `~13–25 min` OOC P&R) are documented step by step in **[hls/REPRODUCE.md](hls/REPRODUCE.md)**.

### Tracked Checkpoint Fingerprints (`SHA-256`)

| Checkpoint | Arch & Mode | Tracked Manifest | Verified `SHA-256` |
| :--- | :--- | :--- | :--- |
| `model_adaptive-pg-kd_seed42.pt` | `adaptive-pg-kd` (`672` gates) | [`hls_golden_manifest.json`](reports/hls_golden_manifest.json) | `2633968cc9795cbd028bf74b4255a71cfadde63ebab9e80677b4da1a51f46dce` |
| `fracbnn-cifar10.pt` (Published) | `binput-pg` (`encoder.placeholder` remap) | [`hls_golden_manifest_fracbnn.json`](reports/hls_golden_manifest_fracbnn.json) | `2c990ab62bea9443046e63a97f80af4505b4db25260d7e93822cd509d4a4b8fc` |
| `model_adaptive-pg-kd_tile_t045_seed42.pt` | `adaptive-pg-kd` (`--tile_gates` freeze) | [`hls_golden_manifest_tile_t045_seed42.json`](reports/hls_golden_manifest_tile_t045_seed42.json) | `0bb232f03b0bb3aae9c80ec2703a7521d753bb06768cd25e33f554288d84ce1e` |

---

## 8. Limitations, Caveats & Negative Findings

1. **No physical FPGA board run or bitstream (`NOT AVAILABLE`):** No `.bit` file, Zynq PS/AXI wrapper, or power measurement exists. Full-system integration could add AXI/PS overhead and alter P&R timing.
2. **Gated builds fail `250 MHz` (`4.000 ns`) OOC timing:** Unconstrained `Ada-KD seed42` (`R2f`) misses by `-0.042 ns` (`5` failing endpoints) and fails across all `5` P&R strategies (`-0.042 ns` to `-0.433 ns`); `tile t=0.45` (`R2f_tile045`) misses by `-0.254 ns` at `4.000 ns` (`-0.419 ns` at `3.700 ns`). Two architectural changes (`OPT_MSB_REG` adding BRAM latency=2, and HLS `3.0 ns` target clock) both failed to split the combinational `33:1` LUT/MUXF read tree while keeping `binary_conv3x3_tile` frozen.
3. **As-shipped fixed-point accuracy drop vs widened types:** Under `FIX_FM_acc<16,9>` / `FIX_WT<12,4>`, C-sim drops `0.63 pt` on `Ada-KD` and `0.99 pt` on published `FracBNN`, driven by near-boundary `QuantSign` step flips (`48.84%` disagreement at `|[0,1)|` logit margin vs `0.08%` at `[10, inf)`). Widened `<20,9>` / `<16,4>` reduces drop (`-0.02 pt` Ada, `+0.45 pt` Pub) in C-sim (`reports/hls_stage3_report.json`), but widened resource/timing synthesis (`R3`) was not run.
4. **Known Stage 12 export outlier (`--no_abort_gates`):** In `tile t=0.45`, isolated FP32 block error in `layer3.2.conv2` reached `2.2888e-5` (`12` float32 ULPs, relative error `1.274e-5` at activation `21.51`), slightly above the strict `1e-5` H1 threshold, alongside `3/100` `QuantSign` step flips (`#39`, `#63`, `#85`). Recorded as diagnostic evidence in `reports/hls_golden_manifest_tile_t045_seed42.json`.
5. **`MEM_OPT` LUTRAM mapping hurt timing:** Moving partitioned conv weights from BRAM to LUTRAM (`-DMEM_OPT`) reduced BRAM by `72` tiles (`216->144` baseline, `208->136` Ada) at the cost of `+5,093` LUT and severe congestion/timing degradation (`R2f_memopt`: `-0.397 ns` default, `-0.741 ns` Explore).
6. **Single-seed tile hardware evaluation:** Cycle-weighted tile gating (`t=0.45`) currently has `1` full seed (`42`) evaluated in software and hardware; multi-seed variance for tile freeze-and-project has not yet been measured.
7. **Cost-aware projected tile mask (not unconstrained channel learning):** Of the `9` off tiles in `tile-t0.45` (`seed 42`), Layer-1 tiles `2, 3, 5` were turned off by the knapsack on cost grounds (learned EMA probability exactly `0.5`), whereas `6` Layer-3 tiles (`25, 33, 35, 36, 38, 40`) with learned EMA probability `~0` were switched ON by the projection because budget remained (source: the `TILE FREEZE` line in the training log, log not committed).

---

## 9. Status & Next Work

- **Completed through Stage 12 (`168adc2`):** Reproducible PyTorch training, Stage T1/T2 tile freeze-and-project methodology, `10,000`-image fixed-point C-sim verification, `1`-image cosim cycle measurements, Vivado `2019.2` OOC timing characterization, and Stage 12 hardware flow for `tile t=0.45`.
- **In Progress / NOT DONE:**
  - `t=0.30` trained on Kaggle (`88.03%` on `9,984`, final epoch; checkpoint not committed); hardware flow **NOT DONE**.
  - **Multi-seed replication (`seeds 43, 44`)** for Stage T2 freeze-and-project (`t=0.45` and `t=0.30`) alongside a matching same-recipe baseline (`binput-pg` / `kd` controls).
  - **RTL critical-path redesign (if unfreezing `binary_conv3x3_tile`):** Breaking the `msb_fmap` `33:1` combinational mux feeding `msb_window_buffer` is required to recover `250 MHz` timing closure on gated designs.
  - **Full Vivado block design & physical Ultra96-V2 board deployment:** Out of scope / **NOT DONE**.

---

## 10. Acknowledgements, Citation & Contact

### Upstream Lineage & Licence

This project derives from Cornell Zhang Research Group's **FracBNN** (`cornell-zhang/FracBNN`, FPGA 2021) via `unworld11/endingengineering@f8b613c`, and retains the upstream **BSD 3-Clause License** in [LICENSE](LICENSE).

- **Retained from upstream:** Binary/2-bit ResNet-20 backbone (`FracNet`), thermometer `InputEncoder`, threshold-based `PGBinaryConv2d`, and the Vivado HLS `FracNet_T` tiled `binary_conv3x3_tile` accelerator (`typedefs.h` `<16,9>/<12,4>`, `pgconv.h` inner tile datapath).
- **New in Ada-FracBNN:** Differentiable per-channel and cycle-weighted 16-channel tile gates (`STATIC_GATES`, H2.3 tile LSB skip, H2.5 Conv1 LSB skip), exact 0/1 knapsack freeze-and-project training, knowledge distillation pipeline, shared-datapath HLS cycle speedups (`1.590x` bit-identical), `10,000`-image fixed-point golden verification harnesses, and complete Vivado OOC timing characterization.

### How to Cite

If you build on upstream FracBNN or this adaptive hardware-aware extension, please cite the original FracBNN paper alongside this repository:

```bibtex
@inproceedings{zhang2021fracbnn,
  title={FracBNN: Accurate and FPGA-Efficient Binary Neural Networks with Fractional Activations},
  author={Zhang, Yichi and Pan, Junhao and Liu, Xinheng and Chen, Hongzheng and Chen, Deming and Zhang, Zhiru},
  booktitle={Proceedings of the 2021 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (FPGA)},
  year={2021}
}
```

### Maintainer / Contact

- **Repository maintainer:** `TODO: add maintainer name / email / project contact link before public release`
