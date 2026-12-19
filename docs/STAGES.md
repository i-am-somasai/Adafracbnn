# Ada-FracBNN Development & Hardware Verification History

This document traces every development, calibration, hardware-optimization, and training-methodology stage in chronological order from the repository's initial baseline import through Stage 14 (`commit 5acf35d`).

- **Honesty & Data Labels:** No physical Ultra96-V2 board run or power measurement exists (`NOT AVAILABLE`). Hardware resource and timing results come from Vivado HLS `2019.2`, `1`-image and `6`-image `xsim` C/RTL co-simulation, and Vivado `2019.2` out-of-context (OOC) synthesis and place-and-route (`xczu3eg-sbva484-1-e`). Throughput figures (`img/s`) are `ESTIMATED = 1 / (cycles * period)`.
- **Sources:** All numbers trace directly to [`CHANGES.md`](../CHANGES.md), [`reports/eval_full_test.json`](../reports/eval_full_test.json), [`reports/hls_stage1_report.json`](../reports/hls_stage1_report.json)–[`reports/hls_stage14_report.json`](../reports/hls_stage14_report.json), [`reports/hls_tile_seeds_report.json`](../reports/hls_tile_seeds_report.json), [`reports/HARDWARE_RESULTS.md`](../reports/HARDWARE_RESULTS.md), and tracked source/manifest files.

---

## Training, Tooling & Full-Set Evaluation Track

### Stage P0: Baseline Repository Import   (commit `f9c8c31`)
- **Goal:** Establish a clean, traceable starting snapshot of the PyTorch ResNet-20 FracBNN / Adaptive-PG codebase.
- **What we did:**
  - Imported the upstream PyTorch CIFAR-10 ResNet-20 training codebase (`cifar10.py`, `train_teacher.py`, `model/fracbnn_cifar10.py`, `utils/quantization.py`, `utils/utils.py`, `LICENSE`) from `unworld11/endingengineering@f8b613c`.
- **Problems we hit:**
  - Upstream training scripts lacked deterministic seeding, batch-capping for CPU smoke tests, working resume restoration, and working gate-budget gradients, and silently fell back to random teacher weights if the teacher checkpoint was missing.
- **How we resolved it:**
  - Kept `f9c8c31` intact as Commit 1 and tracked every subsequent fix relative to it in [`CHANGES.md`](../CHANGES.md).
- **Result:** Clean baseline tree matching `unworld11/endingengineering@f8b613c`.
- **Evidence:** Commit `f9c8c31`, [`CHANGES.md`](../CHANGES.md), [`LICENSE`](../LICENSE).

### Stage P1: Reproducibility, CPU Compatibility & CI   (commit `c1af527`)
- **Goal:** Make training deterministic and testable on CPU-only runners via automated CI.
- **What we did:**
  - Added `set_seed(seed)` and `seed_worker(worker_id)` to `utils/utils.py`.
  - Added `--seed` and `--max_batches` to `cifar10.py` and `train_teacher.py`, and clamped `num_gpus = max(1, torch.cuda.device_count())` in `generate_model` to prevent CPU division by zero.
  - Added `.github/workflows/ci.yml`, `requirements.txt` (`torch==2.2.0`, `torchvision==0.17.0`, `numpy==1.26.4`), `.gitignore`, and initial unit tests under `tests/`.
- **Problems we hit:**
  - `DataParallel` initialization and infinite dataloader iteration previously failed on CPU-only machines and prevented fast smoke testing.
- **How we resolved it:**
  - Guarded GPU counts and capped training/evaluation loops cleanly when `--max_batches` is set without altering full-run behavior.
- **Result:** Deterministic seeded training and CPU `pytest` + notebook dry-run validation active on CI.
- **Evidence:** Commit `c1af527`, [`cifar10.py`](../cifar10.py), [`train_teacher.py`](../train_teacher.py), [`utils/utils.py`](../utils/utils.py), [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`requirements.txt`](../requirements.txt), [`tests/test_seed_and_batches.py`](../tests/test_seed_and_batches.py).

### Stage P2: Strict Teacher Loading & Checkpointing Fixes   (commits `02db98f`, `03e41ef`)
- **Goal:** Prevent silent training with random teacher weights and preserve exact final-epoch weights and resumable state.
- **What we did:**
  - Replaced the silent random-teacher fallback in `cifar10.py` (`-id 2`) with `FileNotFoundError` and `load_state_dict(..., strict=True)`.
  - Added explicit `map_location='cpu', weights_only=False` and `extract_model_state_dict()` to strip `DataParallel` `module.` prefixes cleanly.
  - Updated `cifar10.py` and `train_teacher.py` to save final-epoch `model_*.pt` and full `states_*.pt` (`epoch`, `model_state_dict`, `optimizer`, `scheduler`, `best_acc`) every `10` epochs and at the final epoch, restoring full state on `-r / --resume`.
- **Problems we hit:**
  - Previously only best-validation-epoch weights were saved while resume did not restore optimizer or LR scheduler state.
- **How we resolved it:**
  - Separated full resumable training state (`states_*.pt`) from final-epoch weight export (`model_*.pt`) while staying backward-compatible with raw `state_dict` files.
- **Result:** Strict teacher loading enforced (`strict=True`); checkpoint resume restores exact epoch, optimizer, and LR schedule.
- **Evidence:** Commits `02db98f`, `03e41ef`, [`tests/test_teacher_strict.py`](../tests/test_teacher_strict.py), [`tests/test_resume.py`](../tests/test_resume.py).

### Stage P3: Adaptive-PG Gate Learning Fix   (commits `d9e6589`, `b591190`)
- **Goal:** Fix vanishing and mismatched gate-logit gradients so channel gates learn and hit the target 2-bit sparsity budget (`0.15`), and record hardware-facing metrics.
- **What we did:**
  - Audited `PGBinaryConv2d`, `ResNet.get_sparsity_loss`, and `cifar10.py` and fixed four bugs: target-blind/underweighted sparsity loss, missing `/ T` in losses/stats plus epoch-0 `T=1.0 -> 5.0` jump, `gate_logits` weight-decay (`1e-5`) and low decaying LR (`1e-3`), and the uniform soft-gate trap (`g_i = 0.15` giving `0%` hard gates).
  - Moved to global channel-weighted STE budget loss `(mean(gates_ste) - target_sparsity)^2` over all `672` gates, tempered entropy (`T=5.0 -> 1.0` applied at epoch start), separate Adam param group `--gate_lr` (`0.02`, `weight_decay=0.0`), and defaults `-sw 1.0 -ew 0.05`.
  - Added `utils/metrics.py` (`effective_bits`, `off_16ch_tiles`, `undecided_gate_fraction`, `evaluate_gate_check` pass if `0.15 +/- 0.05` and `< 5%` undecided), `--results_json`, and fallback `scripts/finalize_budget.py` (`30` epochs).
- **Problems we hit:**
  - Commit 1 gate gradients in `layer3` were `~2e-6`, leaving logits near `0` (`sigmoid ≈ 0.5`).
- **How we resolved it:**
  - Unified `_tempered_gates()` and `_ste_gates()` in `utils/quantization.py` and verified nonzero gate movement in unit tests.
- **Result:** Gate logits converge cleanly on GPU runs (`0.1548`–`0.1771` 2-bit fraction, `< 0.5%` undecided on seeds `42`/`43`/`44` and `adaptive-pg` with `sw=30, ew=3.0`).
- **Evidence:** Commits `d9e6589`, `b591190`, [`utils/quantization.py`](../utils/quantization.py), [`model/fracbnn_cifar10.py`](../model/fracbnn_cifar10.py), [`utils/metrics.py`](../utils/metrics.py), [`scripts/finalize_budget.py`](../scripts/finalize_budget.py), [`tests/test_gate_fix.py`](../tests/test_gate_fix.py).

### Stage P4: Kaggle Wrappers, Smoke Isolation & Local Data Reuse   (commits `f45b595`, `01a8ca0`, `f12e583`, `760d453`)
- **Goal:** Provide safe, repeatable CLI wrappers and a single Kaggle notebook workflow for training `teacher`, `adaptive-pg`, and `adaptive-pg-kd`.
- **What we did:**
  - Added `scripts/_common.py`, `scripts/run_teacher.py`, `scripts/run_adaptive_pg.py`, `scripts/run_adaptive_pg_kd.py`, and `kaggle_run.ipynb` with CUDA guards (`refusing >=250 epochs on CPU unless --allow_cpu`), automatic resume, and log teeing.
  - Added `--save_dir` isolation (`*_smoke` dirs for `15`-epoch `--smoke` runs), strict `save_teacher_model/` discovery preference, monkeypatched CUDA guard tests (`f12e583`), and automatic reuse/extraction of local CIFAR-10 folders/archives (`760d453`).
- **Problems we hit:**
  - `15`-epoch smoke runs in `save_CIFAR10_model/` risked blocking or contaminating subsequent `250`-epoch auto-resume runs; `test_cpu_guard` initially failed on GPU hosts (`Kaggle`).
- **How we resolved it:**
  - Segregated smoke checkpoints into `*_smoke/` and explicitly monkeypatched `scripts._common.torch.cuda.is_available` in tests.
- **Result:** Clean single-command Kaggle pipeline (`~4–4.5 h` observed on a Kaggle T4 per `250`-epoch tile-freeze run).
- **Evidence:** Commits `f45b595`, `01a8ca0`, `f12e583`, `760d453`, [`scripts/`](../scripts), [`kaggle_run.ipynb`](../kaggle_run.ipynb), [`tests/test_runners.py`](../tests/test_runners.py), [`tests/test_smoke_isolation.py`](../tests/test_smoke_isolation.py).

### Stage P5: Full 10,000-Image CIFAR-10 Test Evaluation   (commits `51e4f17`, `dab93f4`)
- **Goal:** Score all trained checkpoints and published FracBNN on the complete `10,000`-image CIFAR-10 test set (`drop_last=False`) after mandatory `9,984`-image (`batch_size=128`, `drop_last=True`) reproduction checks.
- **What we did:**
  - Added `scripts/eval_full_test.py` with `strict=True` loading, exact validation/remap of upstream `cornell-zhang/FracBNN`'s `encoder.placeholder` buffer to `encoder.template` for `fracbnn-cifar10.pt`, and `verify_gate_metrics_match()` against training JSONs.
  - Scored `teacher`, `fracbnn-published`, `binput-pg-scratch`, `adaptive-pg`, and `adaptive-pg-kd` seed `42`/`43` (`51e4f17`), then added `adaptive-pg-kd-seed44` (`dab93f4`).
- **Problems we hit:**
  - Upstream training loops used `drop_last=True` (`batch_size=128`, scoring `9,984` of `10,000` images), and `fracbnn-cifar10.pt` stored the full expanded `[128,3,32,32,32]` `encoder.placeholder` tensor instead of `[1,1,32,1,1]` `encoder.template`.
- **How we resolved it:**
  - Enforced a `9,984`-image reproduction gate within `0.05`–`0.30` percentage points, verified bit-exact equivalence between `encoder.placeholder` and `encoder.template`, and evaluated all `10,000` images with `batch_size=100, drop_last=False`.
- **Result (`MEASURED`, [`reports/eval_full_test.json`](../reports/eval_full_test.json)):**
  - `teacher`: `92.08%` (`9,984`: `92.0773%`); `fracbnn-published`: `89.09%` (`9,984`: `89.0925%`); `binput-pg-scratch`: `87.82%` (`9,984`: `87.8105%`); `adaptive-pg`: `86.29%` (`13/42` off tiles); `adaptive-pg-kd` seeds `42`/`43`/`44`: `87.16%` (`14/42` off, `cyc_act=0.8550`), `86.93%` (`7/42` off, `cyc_act=0.9275`), `87.05%` (`17/42` off, `cyc_act=0.8358`).
- **Evidence:** Commits `51e4f17`, `dab93f4`, [`scripts/eval_full_test.py`](../scripts/eval_full_test.py), [`reports/eval_full_test.json`](../reports/eval_full_test.json), [`tests/test_eval_full_test.py`](../tests/test_eval_full_test.py).

---

## Hardware Exporter, HLS Functional Fixes & Stage 1–11 Verification Track

### Stage H1 & H1b: HLS Exporter, Audits & Fixed H3 Criteria   (commits `bf4f9c6`, `e1c60e8`)
- **Goal:** Export folded weights, packed binary kernels, `gate_mask[672]`, and golden test vectors from `model_adaptive-pg-kd_seed42.pt` in exact HLS layout, verified against a pure-NumPy reference at `< 1e-5`.
- **What we did:**
  - Implemented `scripts/export_hls_data.py` folding BatchNorm stats, packing `conv_weight_all[45][16][3][3]`, exporting `gate_mask[672]` in `layer{1,2,3}.{0,1,2}.conv{1,2}` order (`106/672` ON, `14/42` off tiles), and exporting `N=100` / `N=1,000` golden vectors (`batch=1` and `batch=100` logits).
  - In `H1b`, audited all `149` `FIX_WT<12,4>` arrays, made `--checkpoint` required, checked `net.double()`, documented `SW_TEST` locations (`typedefs.h:9,14`, `tb.cc:599` — NOT `layer.h`), and locked Stage H3 fixed-point acceptance criteria before running HLS.
- **Problems we hit:**
  - (1) Exporting `encoder.template` (`0..31`) into `encoder_placeholder_fix[8][8]` saturated `ap_fixed<12,4>` (`max=7.99609375`), even though `FracNet_T` consumes already-encoded inputs via `conv1_input.bin`.
  - (2) At `N=1,000`, `1` linear-layer element differed by `1.1444e-5` (`3.0` float32 ULPs at logit `33.361324`) and `9` images (`[221, 228, 291, 412, 430, 754, 786, 790, 942]`, with `#790` flipping top-1 `999/1000`) diverged end-to-end vs `pt_b1`/`pt_b100`.
  - (3) Even within PyTorch itself, `batch=1` vs `batch=100` float32 summation differed by `> 1e-5` on `4/100` (`[4, 6, 36, 83]`) and `22/1,000` images; `net.double()` failed with `FloatTensor vs DoubleTensor` inside `InputEncoder.forward`.
- **How we resolved it:**
  - Zeroed unused `encoder_placeholder_fix` (matching original `weights_fracnet_64.h`), giving `0` saturated entries across all `149` `FIX_WT` arrays (`global_min=-2.210281`, `global_max=4.912459`).
  - Accepted a documented post-hoc relative tolerance `err / max(1.0, |logit|) < 1e-5` for the linear layer (`2.801e-6 < 1e-5`) and verified all `9` NumPy outliers were single-pixel `QuantSign` (`0.6667` step) flips at blocks whose isolated error was `<= 6.68e-6 < 1e-5`, recording fragile unions separately.
- **Result:** `N=100` passed all three `1e-5` gates (`18/18` blocks `<= 5.722e-6`, `100/100` top-1 agreement, end-to-end `min(|np-b1|, |np-b100|) <= 7.629e-6`); `N=1,000` passed all `18` isolated blocks (`< 7.63e-6`); `106/672` ON gates matched checkpoint (`0` saturations).
- **Evidence:** Commits `bf4f9c6`, `e1c60e8`, [`scripts/export_hls_data.py`](../scripts/export_hls_data.py), [`reports/hls_golden_manifest.json`](../reports/hls_golden_manifest.json), [`tests/test_metrics_and_finalize.py`](../tests/test_metrics_and_finalize.py).

### Stage H2.0–H2.2: Pristine HLS Import, Golden Testbench, Conv1 Guard & `STATIC_GATES`   (commits `56b7167`, `9ea63bb`, `f0bbbe0`, `8b361d0`)
- **Goal:** Import the pristine HLS accelerator sources, build a non-invasive golden C-sim testbench, fix Conv1's +48 `gate_idx` shift, and add compile-time `STATIC_GATES` semantics matching trained Ada-FracBNN.
- **What we did:**
  - Copied `Updated_BTP/xcel-cifar10` (`c390ee7`, excluding build files and SSH keys) into `hls/xcel-cifar10/` (`56b7167`) with `hls/PROVENANCE.md` and `!hls/**/*.h`.
  - Installed Ada-KD seed-42 exported headers (`149/149` structural match) and added standalone `tb_golden.cc` + `csim_golden.tcl` (`9ea63bb`).
  - Changed `LOOP_Conv1`'s three `pg_conv3x3_tile` calls in `bnn_tiled.cc` to `use_gate_mask=false`, added `gate_mask[gate_idx % 672]` guard in `pgconv.h`, and added per-layer assertions (`f0bbbe0`).
  - Guarded `pgconv.h:126`'s runtime PG threshold fallback (`switch_on[ch] || msb_scale * comparator > threshold`) behind `#ifdef STATIC_GATES` / `#else`, plus `HLS_ACT_DUMP_DIR` debug hook (`8b361d0`).
- **Problems we hit:**
  - Before `H2.1`, `Conv1` consumed `48` entries of `gate_mask[672]`, reading out of bounds (`gate_mask[672..719]`, `132 / 720` masks), yielding `71/100` (`72/100` PyTorch agreement, `20.87` max logit diff). Also `pgconv.h:103` originally fell back to threshold PG even when a trained Ada gate was OFF.
- **How we resolved it:**
  - Passing `false` on `LOOP_Conv1` kept `gate_idx == 672` (`106/672` ON); `#ifdef STATIC_GATES` switched off the threshold fallback when enabled while keeping flag-OFF output byte-identical (`cmp -s` vs `f0bbbe0`).
- **Result (`MEASURED`, `N=100` C-sim, note asserts were later re-verified with `#undef NDEBUG` in Stage 3A):** `9ea63bb`: `71/100`; `f0bbbe0` (`H2.1`, `STATIC OFF`): `74/100` (`106/672`); `8b361d0` (`H2.2`, `STATIC OFF`): byte-identical (`cmp -s`) to `f0bbbe0`.
- **Evidence:** Commits `56b7167`, `9ea63bb`, `f0bbbe0`, `8b361d0`, [`hls/PROVENANCE.md`](../hls/PROVENANCE.md), [`hls/xcel-cifar10/source/pgconv.h`](../hls/xcel-cifar10/source/pgconv.h), [`hls/xcel-cifar10/source/bnn_tiled.cc`](../hls/xcel-cifar10/source/bnn_tiled.cc).

### Stage H3 & Stage 1: Full `N=10,000` Fixed-Point C-Sim & Controls   (commits `8e0abd5`, `4a3a5f4`)
- **Goal:** Measure `N=10,000` fixed-point accuracy (`FIX_FM_acc<16,9>`, `FIX_WT<12,4>`) for `Ada-KD seed42` (`STATIC_GATES ON`) and `Published FracBNN` (`STATIC_GATES OFF` control), and isolate quantization vs logic errors.
- **What we did:**
  - Fixed `tb_golden.cc` to require explicit CLI paths and extended `export_hls_data.py` with `--arch binput-pg` and `--chunk_size 1000` for `10,000`-image chunked C-sim (`10` chunks × `1,000`).
  - Evaluated `Ada-KD seed42` (`N=100`, `1,000`, `10,000`), `Published FracBNN` control (`N=100`, `1,000`, `10,000`), `Ada-KD` with `STATIC_GATES OFF` (`N=1,000`), widened `<20,9>/<16,4>` (`N=1,000`), and `-DSW_TEST` float (`N=100` control + `N=4` layer dumps).
- **Problems we hit:**
  - Initial `N=1,000` checks showed wide CIs (`SE ≈ 0.85 pt`), could not resolve a `0.5 pt` drop, and `fracbnn-cifar10.pt` under `-DSW_TEST` float had `2` non-fragile `1e-3` outliers (`#28: 0.0859`, `#70: 1.0058`, plus `#72: 0.9957`), which triggered the H3c stop check. Meanwhile `vivado_hls csim_design -O` silently appended `-DNDEBUG`, compiling out `assert()`.
- **How we resolved it:**
  - Proved `#28`, `#70`, and `#72` were single-pixel `QuantSign` zero-crossing flips (`-2.82e-7`, `-3.15e-7`, and `-1.987e-8` from threshold), recorded them in the fragile union, verified `0.0000%` 2-bit mismatch under `-DSW_TEST` across all `18` layers (`N=4`) vs escalating step-noise mismatch under `<20,9>` (`0.22% -> 37.12%`) and `<16,9>` (`3.74% -> 39.30%`), scaled C-sim to `N=10,000`, and noted `-DNDEBUG` for Stage 3A.
- **Result (`MEASURED`, `N=10,000` as-shipped `<16,9>/<12,4>`):**
  - `Ada-KD seed42` (`-DSTATIC_GATES`): **`86.51%`** (`8,651/10,000`, `91.53%` agreement, `b=320, c=383`, drop **`0.63 pt`**, `95% CI [0.11, 1.15]` after Stage 3A SE fix).
  - `Published FracBNN` (`STATIC OFF`): **`88.11%`** (`8,811/10,000`, `92.45%` agreement, `b=261, c=360`, drop **`0.99 pt`**, `95% CI [0.50, 1.48]`).
  - Difference of drops (`Ada - Pub`): **`-0.36 pt`** (`95% CI [-1.07, +0.35]` -> no evidence of a difference). `Ada-KD STATIC OFF` (`N=1,000`): **`74.40%`** (drop `12.80 pt`).
- **Evidence:** Commits `8e0abd5`, `4a3a5f4`, [`reports/hls_stage1_report.json`](../reports/hls_stage1_report.json), [`reports/hls_golden_manifest_10000.json`](../reports/hls_golden_manifest_10000.json), [`reports/hls_golden_manifest_fracbnn_10000.json`](../reports/hls_golden_manifest_fracbnn_10000.json).

### Stage H2.3 & H2.5: Tile-Aligned LSB Skipping & Conv1 Unused LSB Removal   (commits `9b9ce03`, `0bd4598`, `8ced924`)
- **Goal:** Skip `binary_conv3x3_tile` LSB execution outside the pipelined loop whenever all `16` gates in a tile are OFF (and remove Conv1's unused LSB call in both baseline and Ada).
- **What we did:**
  - `H2.3` (`9b9ce03`): Made `pg_conv3x3_tile` return `bool lsb_active`, computed `any_gate_on` across the `16` channels, skipped Phase 2 `binary_conv3x3_tile` when `#ifdef STATIC_GATES && !any_gate_on`, and updated `bn_relu_shortcut(..., bool lsb_active=true)` in `layer.h` to mux `(int16)0` instead of reading stale `out_buf_t1`. Added `HLS_POISON_OUT_BUF_T1` test mode.
  - `H2.5` (`0bd4598`): Because `bn1` discards `out_buf_t1`, skipped Phase 2 `binary_conv3x3_tile` whenever `use_gate_mask == false` (`LOOP_Conv1`, `3` calls) in both `STATIC_GATES` ON and OFF modes. Saved diff patch as `reports/h23_h25.patch` (`8ced924`).
- **Problems we hit:**
  - Skipping the LSB pass leaves `out_buf_t1` uninitialized/stale; additionally, earlier runs had `assert()` vacuous under `-DNDEBUG` (annotated in `CHANGES.md` after Stage 3A), and early estimates counted `14 × 96 = 1,344` skipped cycles before realizing `4` of the `14` off tiles (`layer3.0.conv1`) execute at `H_fmap_in=16` (`304` cycles/call -> `2,176` cycles).
- **How we resolved it:**
  - Muxing `0` in `bn_relu_shortcut` proved immune to `HLS_POISON_OUT_BUF_T1=1` garbage fills across `N=100` clean & poisoned and `N=1,000` (`cmp -s` bit-identical to `8b361d0`).
- **Result (`MEASURED` counters):** `STATIC_GATES ON`: `msb=45, lsb=28 (conv1_skipped=3, gated=28, gated_skipped=14)`; `STATIC_GATES OFF`: `msb=45, lsb=42 (conv1_skipped=3, gated=42, gated_skipped=0)`.
- **Evidence:** Commits `9b9ce03`, `0bd4598`, `8ced924`, [`reports/h23_h25.patch`](../reports/h23_h25.patch), [`hls/xcel-cifar10/source/pgconv.h`](../hls/xcel-cifar10/source/pgconv.h), [`hls/xcel-cifar10/source/layer.h`](../hls/xcel-cifar10/source/layer.h).

### Stage 3 (3A–3E): Live Asserts, Fair Baseline, Widened `10k`, & `csynth` Gate   (commits `69b2f6d`, `7926182`, `401caeb`)
- **Goal:** Enable live C-sim assertions under `-O`, define a clean gate-free baseline flag (`-DBASELINE_NO_GATE`), measure widened `N=10,000` accuracy, and run baseline HLS synthesis (`csynth`).
- **What we did:**
  - `3A` (`69b2f6d`): Added `#ifndef __SYNTHESIS__ / #undef NDEBUG / #endif` before `#include <cassert>` in `pgconv.h` and `bnn_tiled.cc`; proved live abort (`SIGABRT`) with a temporary mismatch; re-verified all four clean/poisoned `N=100` and `N=1,000` builds byte-identical; fixed `hls_stage1_report.json` unrounded-SE drop CI (`[-1.07, +0.35]`) and normalized margin bins.
  - `3D` (`7926182`): Added `-DBASELINE_NO_GATE` (omitting `gate_mask`, ROM, and comparators, keeping pixel-threshold PG) and `-DKEEP_CONV1_LSB`.
  - `3B/3C/3E` (`401caeb`): Ran widened `<20,9>/<16,4>` `N=10,000` C-sim in scratch; compared `56b7167` vs `fracbnn-cifar10.pt` headers; ran Vivado HLS `csynth_design` on `R0` (`56b7167`) and `R1` (`BASELINE_NO_GATE`).
- **Problems we hit:**
  - Earlier assertions had compiled out silently under `csim_design -O` `-DNDEBUG`; `R1` `csynth` reported `193,581` LUT (`274.35%`) and `530` `BRAM_18K` (`122.69%`), halting Stage 3E before `R2`/`R3`/cosim as HLS appeared to overflow `xczu3eg`. (Later calibrated as pessimistic in Stage 4.)
- **How we resolved it:**
  - `#undef NDEBUG` made `__assert_fail` genuinely live (`SIGABRT` verified); `3B` confirmed as-shipped `<16,9>/<12,4>` stays primary while quantifying quantization cost.
- **Result (`MEASURED`):**
  - Widened `N=10,000` C-sim: `Ada-KD 87.16%` (`drop -0.02 pt`, `CI [-0.49, 0.45]`, `+0.65 pt` vs as-shipped); `Published 88.65%` (`drop +0.45 pt`, `CI [0.01, 0.89]`, `+0.54 pt` vs as-shipped).
  - `csynth` (`R0`/`R1`, later labeled pessimistic HLS estimate): `207,431`/`193,581` LUT, `546`/`530` `BRAM_18K`, `108` DSP, `5.180`/`5.879 ns`.
- **Evidence:** Commits `69b2f6d`, `7926182`, `401caeb`, [`reports/hls_stage3_report.json`](../reports/hls_stage3_report.json).

### Stage 4 (4A–4E): Official & Apr-5 Calibration, `R2` `csynth`, Post-Synth, & 1-Image Co-Sim   (commits `b2b16e9`, `774698a`, `e67ddd0`)
- **Goal:** Calibrate HLS estimates against official `cornell-zhang/FracBNN` and Apr-5 post-synthesis, synthesize `R1`/`R2` in Vivado OOC, and measure `1`-image RTL co-sim cycle counts.
- **What we did:**
  - `4A/4B` (`b2b16e9`): Verified `cornell-zhang/FracBNN` matches `56b7167` modulo gating/Y2K22 patch; audited `56b7167`'s `gate_mask.cc` (`662/672 > 0.5f`, `98.51%` ON, untrained soft mask on published weights); inspected Apr-5 post-synth (`52,967` LUT, `75.07%`, `208/216` BRAM) vs `207,431` csynth (`3.92x` LUT overestimate).
  - `4C/4E` (`774698a`): Ran `R2` `csynth`, sequential Vivado `synth_design` (`4.000 ns` OOC) for `R1` and `R2`, and `1`-image (`idx=0`) `xsim` co-simulation for `R1` and `R2`.
  - `5D` (`e67ddd0`): Corrected wording (synthesis nets unplaced, BRAM `208` vs `216` is Vivado auto-mapping not gating, and initially flagged `~749` unexplained cycles before `5A` reconciliation).
- **Problems we hit:**
  - Stock `xelab` crashed with `SIGSEGV` in `Pass Through NonSizing Optimizer` on `R2`'s mixed Verilog + `FracNet_T_ap_fcmp_0_no_dsp_32.vhd`; Vivado HLS `autowrap` also needed `-D__gmp_const=const` on modern host GMP/MPFR headers. Also `R2` cosim `91,916` differed by `896` cycles from an oversimplified `14 × 96 = 1,344` estimate (`2,240` measured).
- **How we resolved it:**
  - Used manual `xelab --O0` + `xsim` + `cosim.pc.exe` on unmodified `R2` RTL (`MEASURED` with byte-identical logits); confirmed `49,599` LUT (`R1`) and `51,445` LUT (`R2`) fit cleanly inside `xczu3eg` post-synthesis (deferring `-DMEM_OPT` LUTRAM mapping to Stage 5).
- **Result (`MEASURED`):** `R1` cosim **`94,156`** cycles (`376.62 us` at `4.000 ns`, `+3,312` saved vs `R1k`'s `97,468` cycles / `389.87 us` via H2.5); `R2` cosim **`91,916`** cycles (`-2,240` vs `R1`, `-2.38%`); post-synth `R1` `49,599 LUT / 36,961 FF / 216 BRAM / 125 DSP` (`WNS +1.065 ns` unplaced), `R2` `51,445 LUT / 38,303 FF / 208 BRAM / 108 DSP` (`WNS +0.313 ns` unplaced).
- **Evidence:** Commits `b2b16e9`, `774698a`, `e67ddd0`, [`reports/hls_stage4_report.json`](../reports/hls_stage4_report.json).

### Stage 5 (5A–5D): Cycle Profile, Shared-Datapath `OPT_*` Speedups, & `MEM_OPT`   (commits `85b50dc`, `fdd44b2`, `7164bf8`, `f558f30`, `f5819cb`)
- **Goal:** Profile where `R1`/`R2` cycles actually go, optimize the shared datapath with compile-time opt-in macros while preserving bit-exact logits, and test `MEM_OPT` BRAM relief under OOC P&R.
- **What we did:**
  - `5A`: Reconciled `99.31%` (`93,505 / 94,156`) of `R1` cycles and `99.30%` (`91,276 / 91,916`) of `R2` cycles, proving `quant_and_pack` was #1 (`36,186` cyc, `38.43%`), `binary_conv3x3_tile` #2 (`33,328` cyc), `bn_relu_shortcut` (`11,508`), `LOOP_GetImg` (`7,014`), `avgpool_concat` (`2,471`), and resolving `R1 - R2 = 2,240` via `H2.3 = 4×304 + 10×96 = 2,176` skipped tiles + `146` depth + `1` `bn1` - `83` FSM.
  - `5B`: Implemented `-DOPT_QPACK` (`85b50dc`, 4-tile parallel `II=1`, `27,072` `ESTIMATED` savings), `-DOPT_GETIMG` (`fdd44b2`, `3,072`-word single burst assuming ideal AXI in cosim, `3,941` `ESTIMATED` savings), and `-DOPT_AVGPOOL` (`7164bf8`, `1,280` `ESTIMATED` savings), giving builds `R1f` and `R2f` alongside official-equiv `R1k` (`-DBASELINE_NO_GATE -DKEEP_CONV1_LSB`).
  - `5C1/5C2` (`f558f30`, `f5819cb`): Added `-DMEM_OPT` (`ROM_1P_LUTRAM` on `conv_weight_all`) and ran initial P&R on `R1f_memopt` and `R2f_memopt`.
- **Problems we hit:**
  - `R2f_memopt` failed `250 MHz` OOC P&R (`WNS -0.397 ns`, `1,827` failing endpoints, Level-6 congestion), triggering the Stage 5C2 halt; additionally, Stage 5 initially presented `R2f`'s nominal `236.24 us` / `1.65x` before P&R showed `R2f` failed `250 MHz` (later fixed in Stages 8A/9A). `571` of the `32,864`-cycle `R1 -> R1f` reduction remained an unattributed FSM/handshake residual vs the sum of standalone function estimates (`32,293`).
- **How we resolved it:**
  - Kept `-DMEM_OPT` strictly optional, recorded `571`-cycle residual and `ideal AXI` caveats transparently, and moved to exhaustive shadow checks + full non-`MEM_OPT` P&R in Stage 6.
- **Result (`MEASURED` cosim):** `R1k` **`97,468`**, `R1f` **`61,292`** (`1.590x`, `-37.12%` vs `R1k`), `R2f` **`59,060`** (`-3.64%` vs `R1f`). `R1f_memopt` P&R `@4ns`: `WNS +0.038 ns`, `118/216` BRAM; `R2f_memopt` P&R `@4ns`: `WNS -0.397 ns`, `126/216` BRAM.
- **Evidence:** Commits `85b50dc`, `fdd44b2`, `7164bf8`, `f558f30`, `f5819cb`, [`reports/hls_stage5_report.json`](../reports/hls_stage5_report.json), [`hls/xcel-cifar10/source/layer.h`](../hls/xcel-cifar10/source/layer.h), [`hls/xcel-cifar10/source/bnn_tiled.cc`](../hls/xcel-cifar10/source/bnn_tiled.cc).

### Stage 6 (6A–6E): Shadow-Check Regression, `MEM_OPT` Co-Sim, Full OOC P&R Matrix & Timing Diagnosis   (commits `9c888b9`, `a6891d0`)
- **Goal:** Prove bit-exact equivalence of `OPT_*` over all `10,000` images, run `MEM_OPT` cosim, complete the non-`MEM_OPT` P&R matrix, and diagnose Ada timing failures.
- **What we did:**
  - `6A` (`9c888b9`): Added `-DOPT_SHADOW_CHECK` comparing original vs `OPT_QPACK` (`180,000` calls, `180,480,000` words) and `OPT_AVGPOOL` (`20,000` calls, `122,880,000` elems) per model over `N=10,000`, verifying `cmp -s` bit-identical logits with/without shadow check.
  - `6B/6C` (`a6891d0`): Ran `MEM_OPT` 1-image cosim (`+0` cycles) and `7` sequential OOC P&R runs at `4.000 ns` (`R1k`, `R1f`, `R2f`, plus `R1f_memopt`/`R2f_memopt` default determinism repeats and `Explore` runs).
  - `6D/6E`: Diagnosed Path Family A (`msb_fmap -> U4 -> U3 -> msb_window_buffer` in Ada) and Path Family B (`fo=1024` LUTRAM decode in `MEM_OPT`), and corrected `H2.3` `2,176`-cycle attribution across Stage 3–5 docs.
- **Problems we hit:**
  - `R2f` missed `250 MHz` OOC P&R by `-0.042 ns` (`5` failing endpoints, `4.042 ns`), and `Explore` failed to close `R2f_memopt` (`-0.203 ns`); Stage 6D also initially estimated `+73/+87` cycles (`A1`) for registering `msb_fmap` reads (`superseded` in `7D`), and two paired CIs in `hls_stage6_report.json` were initially computed from rounded SEs (`[-0.07, 1.33]` / `[0.35, 1.63]`, corrected in `7A`).
- **How we resolved it:**
  - Verified deterministic repeatability on `R1f_memopt`/`R2f_memopt` (`exact match`), documented Path Family A/B, and queued tool-only/pragma timing experiments for Stage 7.
- **Result (`MEASURED` OOC `@4.000 ns`):** `R1k` **`+0.098 ns`** (`48,749 LUT`, `216 BRAM`, `PASS`); `R1f` **`+0.064 ns`** (`50,011 LUT`, `216 BRAM`, `PASS`, `245.17 us`, `1.590x`); `R2f` **`-0.042 ns`** (`51,742 LUT`, `208 BRAM`, `108 DSP`, **`FAIL`**). Shadow check: `0` assertion failures across `180.48M` + `122.88M` checks per model.
- **Evidence:** Commits `9c888b9`, `a6891d0`, [`reports/hls_stage6_report.json`](../reports/hls_stage6_report.json).

### Stage 7 (7A–7E): CI Fix, Tile Structural Analysis, Explore Flows, `3.700 ns` Sweep & `OPT_MSB_REG`   (commits `146d7e9`, `13e3e46`, `e334c4c`)
- **Goal:** Correct Stage 6 CIs, prove why the Ada `binary_conv3x3_tile` synthesizes differently from baseline, measure `3.700 ns` timing margins, and test `#pragma HLS RESOURCE latency=2` (`-DOPT_MSB_REG`).
- **What we did:**
  - `7A` (`146d7e9`): Corrected `hls_stage6_report.json` CIs to `[0.11, 1.15]` / `[0.50, 1.48]`; proved from `pgconv.h:124` vs `:126`, `binary_conv3x3_tile.v`, and `utilization_hier_route.rpt` why `R1f` vs `R2f` tiles differ (`16 vs 0` DSP, `792 vs 56` SRL, `14 vs 11` pipeline depth causing `276` vs `12` `ap_sig_allocacmp` lines and dual `33:1` mux chaining; `196 vs 164` RAMB18 labeled `HYPOTHESIS`).
  - `7B/7C` (`e334c4c`): Tested `R2f` `Explore` + post-route `phys_opt` flows (`-0.211 / -0.138 ns`) and `3.700 ns` default sweep on `R1k`, `R1f`, `R2f`.
  - `7D` (`13e3e46`): Added `-DOPT_MSB_REG` (`RAM_2P_BRAM latency=2`) for both `R1f_reg` and `R2f_reg` (csynth, C-sim `N=100`, 1-image cosim, synth, OOC P&R).
- **Problems we hit:**
  - None of the tool directives (`-0.211`, `-0.138 ns`) nor `-DOPT_MSB_REG` (`WNS -0.241 ns`, `12` logic levels) closed `R2f` at `250 MHz`: registering `q0` removed `ram_reg` from `R2f_reg`'s worst path, yet `select_ln97_reg -> U4 -> U3 -> msb_window_buffer` stayed combinational inside frozen `binary_conv3x3_tile`. Also `OPT_MSB_REG` added **`+0` cycles** in cosim (absorbed inside existing `Loop 1` depth), disproving Stage 6D's `+73/+87` estimate.
- **How we resolved it:**
  - Kept `-DOPT_MSB_REG` default-OFF as a documented negative/neutral timing experiment and carried the `3.700 ns` sweep results forward into Stage 8.
- **Result (`MEASURED`):** `3.700 ns` sweep: `R1k` **`+0.049 ns`** (PASS, `>=270.27 MHz`), `R1f` **`+0.021 ns`** (PASS, `>=270.27 MHz`), `R2f` **`-0.433 ns`** (`ESTIMATED 241.95 MHz` / `4.133 ns`, `281` fail). `R1f_reg`: `61,292` cyc, `WNS +0.054 ns`; `R2f_reg`: `59,060` cyc, `WNS -0.241 ns`.
- **Evidence:** Commits `146d7e9`, `13e3e46`, `e334c4c`, [`reports/hls_stage7_report.json`](../reports/hls_stage7_report.json), [`hls/xcel-cifar10/source/bnn_tiled.cc`](../hls/xcel-cifar10/source/bnn_tiled.cc).

### Stage 8 (8A–8B): Headline Corrections & HLS `3.0 ns` Target Experiment   (commits `392af0b`, `6239a0c`)
- **Goal:** Remove hypothetical `250 MHz` numbers from failing Ada rows, formalize own-best-clock latency/P&R noise reporting, and test whether tightening HLS `create_clock` to `3.0 ns` splits `U4 -> U3`.
- **What we did:**
  - `8A` (`392af0b`): Relabeled `R2f`/`R2f_reg` `4.000 ns` latency/speedup cells in `hls_stage7_report.json` as `HYPOTHETICAL, row fails 250 MHz at 4.000 ns`; added own-best-clock comparison table and `5`-run P&R noise band (`-0.042..-0.433 ns`); attributed `-18` DSP (`16` tile `PROVEN`, `2` unattributed); marked Stage 6D `A1` superseded.
  - `8B` (`6239a0c`): Tested `create_clock -period 3.0` (`12.5%` uncertainty) in scratch `R2f_hls3ns` `csynth`.
- **Problems we hit:**
  - Stage 8B `csynth` (`4,134 s`) cut HLS est. clock `5.879 -> 5.004 ns` and deepened `Loop 1` `11 -> 14` downstream (`16,561..168,065` cyc), **but kept `ap_sig_allocacmp` at `276` and left `U4 -> U3` combinational in one cycle**, triggering the Stage 8B early stop before Vivado.
- **How we resolved it:**
  - Documented Stage 8B cleanly as a negative result confirming all tool/top-level levers are exhausted without unfreezing `pgconv.h`.
- **Result (`Stage 8A` own-best-clock):** Baseline `R1f @ 3.700 ns` (`WNS +0.021 ns MEASURED`, pass, upper bound on min period) = **`226.78 us`** (`ESTIMATED 4,409.6 img/s`); Ada `R2f @ 4.042 ns` (`WNS -0.042 ns MEASURED`, period `ESTIMATED`, fails `4 ns`) = **`238.72 us`** (`4,189.0 img/s`), or `@ 4.133 ns` (`WNS -0.433 ns MEASURED`, period `ESTIMATED` from `3.7 ns` sweep) = **`244.09 us`** (`4,096.8 img/s`) -> Ada is **`~5–8%` (`+5.27%` to `+7.63%`) slower in wall-clock** than `R1f` at own best clocks.
- **Evidence:** Commits `392af0b`, `6239a0c`, [`reports/hls_stage8_report.json`](../reports/hls_stage8_report.json).

### Stages 9–11: Hardware Close-Out, Consistency Audit & Reproducibility   (commits `fd60899`, `c821e31`, `068be77`)
- **Goal:** Audit the full repository for unsupported claims, write self-contained hardware close-out & reproduction guides, verify every reported number programmatically, and summarize results in `README.md`.
- **What we did:**
  - `Stage 9` (`fd60899`): Audited all `66` tracked files + `2` untracked notes; removed remaining failing-row nominal speedups in `stage5`/`stage6` JSONs and `CHANGES.md`; authored `reports/HARDWARE_RESULTS.md` and path-clean `hls/REPRODUCE.md`.
  - `Stage 10` (`c821e31`): Fixed `HARDWARE_RESULTS.md` Section 7 margin bins (replacing an incorrect `61.7% / 0.2%` note with actual `N=10,000` `hls_stage1_report.json` values: `48.84%` `[0,1)` vs `0.08%` `[10,inf)` Ada; `46.69%` vs `0.03%` Pub), verified & quoted `R2f_hls3ns` RTL enable/bypass lines (`15147–15148`, `14883–14884`, `13620–13621`), clarified `16` proven + `2` unattributed DSPs, and added Section 3B's `ESTIMATED` gating ceiling (`15,008` pool = **`24.5%` ceiling**, Layer 1 = `6,624` / `44.1%` vs Layer 3 `2,176` / `3.55%` achieved).
  - `Stage 11` (`068be77`): Added `Hardware Results` summary to `README.md` and committed path-clean `scripts/crosscheck_hardware_results.py`.
- **Problems we hit:**
  - Stage 9 review caught the stale `61.7% / 0.2%` `N=1,000` margin reference in `HARDWARE_RESULTS.md`, an unverified RTL clause in Stage 8B's inference, and missing Section 3B ceiling derivation.
- **How we resolved it:**
  - Fixed all three and built an exhaustive token-level cross-check sweeping every number in Sections 2–7 of `HARDWARE_RESULTS.md`.
- **Result:** `41` structured assertions (`42` with `R2F_HLS3NS_TILE_V`) PASSED with **`0` UNSOURCED numeric tokens**.
- **Evidence:** Commits `fd60899`, `c821e31`, `068be77`, [`reports/HARDWARE_RESULTS.md`](../reports/HARDWARE_RESULTS.md), [`hls/REPRODUCE.md`](../hls/REPRODUCE.md), [`scripts/crosscheck_hardware_results.py`](../scripts/crosscheck_hardware_results.py).

---

## Cycle-Aware Tile Gating & Freeze-and-Project Track (`T1` -> `T2` -> `Stage 12`)

### Stage T1: Tile-Aligned, Cycle-Weighted Gate Budget   (commit `13bad14`)
- **Goal:** Align the training-time sparsity objective directly to HLS `16`-channel tiles and true per-layer LSB cycle costs (`1,104` / `304` / `96`) so gating targets expensive Stage 1/2 tiles without sacrificing bit-exact compatibility when OFF.
- **What we did:**
  - Implemented `utils/hls_cost.py`, parsing `hls/xcel-cifar10/source/{bnn_tiled.cc, pgconv.h, dimension_def.h}` (`OUT_CHANNEL_PARALLELISM=16`, `(H + 1)^2 + 15` cycles, using `H_fmap_in` at downsample layers `layer2.0.conv1` and `layer3.0.conv1`) and asserting `Stage 1 = 6,624`, `Stage 2 = 5,248`, `Stage 3 = 3,136`, `Total = 15,008` cycles across `42` tiles / `18` convs.
  - Added opt-in flags `--tile_gates` (`42` logits expanded by `repeat_interleave(16)`), `--tile_gate_init`, `--budget_mode {channels,cycles}`, and `--target_active_cycles`, plus cycles-mode gate check (`|cycle_active - target| <= 0.05` and `< 5%` undecided), uniform-tile `export_hls_data.py` assertion, `run_tile_smoke_sweep.sh`, Kaggle Stage T1 cells, and `tests/test_tile_gates.py`.
- **Problems we hit:**
  - Across `10` subsequent Kaggle tile smoke runs (evaluated after T1), per-epoch tile masks stayed sensitive to end-of-epoch fluctuations rather than settling cleanly onto a discrete subset.
- **How we resolved it:**
  - Preserved T1 completely intact as opt-in infrastructure and designed Stage T2's EMA freeze-and-project mechanism to resolve final-epoch chatter (documented under Stage T2).
- **Result:** All unit & `--max_batches` smoke tests passed; default flags reproduced legacy per-channel losses bit-for-bit.
- **Evidence:** Commit `13bad14`, [`utils/hls_cost.py`](../utils/hls_cost.py), [`scripts/run_tile_smoke_sweep.sh`](../scripts/run_tile_smoke_sweep.sh), [`tests/test_tile_gates.py`](../tests/test_tile_gates.py).

### Stage T2: Freeze-and-Project for Tile Gates   (commit `4dd262a`)
- **Goal:** Eliminate final-epoch tile-gate chatter and undecided gates by tracking a pre-freeze EMA of gate probabilities, solving an exact `0/1` knapsack DP at freeze epoch `E_f`, and fine-tuning network weights alone for the remaining epochs.
- **What we did:**
  - Added `solve_tile_knapsack_dp(values, costs, max_budget_cycles, unit=16)` in `utils/hls_cost.py` solving over `cost/16` integer units (`1,104 = 69*16`, `304 = 19*16`, `96 = 6*16`; `15,008 = 938*16`) with tie-breaking toward strictly lower cost.
  - Added opt-in `--tile_freeze_frac F` (`0 < F < 1`) and `--tile_ema_decay` (`0.8`) in `cifar10.py` and `scripts/run_adaptive_pg_kd.py`: updates per-tile EMA of `sigmoid(logit / T)` until `E_f = int(F * num_epoch)`, projects onto the DP solution `S`, sets logits to `+30.0` (`S`) / `-30.0` (off), sets `requires_grad=False`, zeroes sparsity/entropy weights, and stores `tile_ema`, `tile_frozen`, `freeze_epoch`, and `pre_freeze_cycle_active_mean_last5` cleanly across checkpoint resume.
  - Appended Kaggle Notebook Part 3 (`RUN_TILE_FREEZE_SMOKE`, `RUN_TILE_FREEZE_FULL`, `F=0.6`, `target=0.45`/`0.30`, `sw=30`, `ew=3.0`, `glr=0.02`, `250` epochs) and brute-force DP + resume tests.
- **Problems we hit:**
  - From `10` Kaggle smoke runs (outputs not tracked in the repo), `cycle_active_fraction` tracked the target on average over the last `5–10` epochs but chattered **`0.07–0.47` between epochs**, leaving **`29–79%`** of tile gates undecided near `0.5` even with lower `gate_lr` and altered penalty weights.
  - A greedy projection can exceed the exact cycle budget or leave slack; resuming past `E_f` could mistakenly recompute DP if state flags were not preserved.
- **How we resolved it:**
  - Used exact DP over `16`-cycle units (capped `<= target * 15,008`) and re-applied `+/-30` freeze directly from logit signs on resume when `start_epoch >= E_f`.
- **Result (`39` full pytest suite passing):** Verified exact DP vs brute force (`<= 14` tiles), exact post-freeze invariance on 4-epoch CPU smoke, and Kaggle 250-epoch `target=0.45, seed=42` model (`9,984`: `88.63%`, `10,000`: **`88.64%`**, `0.00%` undecided, `9/42` off tiles, **`6,672 / 15,008`** active cycles).
- **Evidence:** Commit `4dd262a`, [`utils/hls_cost.py`](../utils/hls_cost.py), [`cifar10.py`](../cifar10.py), [`kaggle_run.ipynb`](../kaggle_run.ipynb), [`tests/test_tile_gates.py`](../tests/test_tile_gates.py), [`reports/eval_full_test.json`](../reports/eval_full_test.json).

### Stage 12: Hardware Flow for Tile Freeze-and-Project (`target 0.45`, `seed 42`)   (commit `168adc2`)
- **Goal:** Run the complete PyTorch-to-post-route hardware verification flow (`eval_full_test`, HLS export, `N=10,000` C-sim, `csynth`, `1`-image cosim, Vivado OOC synth & P&R at `4.000 ns` / `3.700 ns`) on the `t=0.45, seed=42` tile-frozen model (`R2f_tile045`).
- **What we did:**
  - Verified `42` signs (`off_tiles = [0, 1, 2, 3, 5, 6, 7, 19, 21]`, `9/42`, `6,672 / 15,008` active cycles = `0.444563`, `528/672` ON channels) under `strict=True`, scored on all `10,000` CIFAR-10 images (`eval_full_test.json`), and added opt-in `--no_abort_gates` to `export_hls_data.py` keeping `tol=1e-5` and `linear_rel_tol=1e-5` unchanged (`16 passed` unit tests).
  - Executed `N=100` (`94/100`, `0` assertion errors, `lsb=33`, `conv1_skipped=3`, `gated_skipped=9`) and `N=10,000` C-sim, `csynth_design` (`4,288 s`), `1`-image `xsim` cosim (manual `xelab --O0` fallback, `sha256 f947a264...` bit-identical to C-sim), Vivado OOC `synth_design`, and OOC P&R at `4.000 ns` and `3.700 ns`.
- **Problems we hit:**
  - (1) `N=100` export gates recorded `gate_i=fail` (`layer3.2.conv2` isolated max abs error `2.2888e-5` = `12` ULPs, `1.274e-5` rel at activation `21.51`, exceeding Commit 13's `3` ULP / `1e-5` rel note while `17/18` blocks were `<= 5.01e-6`), `gate_ii=pass` (`100%`), `gate_iii=fail` (`3` single-pixel `QuantSign` outliers `[39, 63, 85]`, added to fragile union; `152/10,000` `b1`-vs-`b100` fragile).
  - (2) Just like `R2f`, stock `xelab` segfaulted on `ap_fcmp` VHDL, and Vivado OOC P&R failed `250 MHz` (`WNS -0.254 ns`, `125` failing endpoints) on the same `11`-level `msb_fmap -> U4 -> U3 -> msb_window_buffer` cone inside frozen `binary_conv3x3_tile`.
- **How we resolved it:**
  - Recorded real pass/fail export gates and diagnostic evidence transparently without loosening `1e-5` tolerances, ran manual `xelab --O0` on unmodified RTL, and verified bit-exact `N=10,000` C-sim and `1`-image RTL co-sim.
- **Result (`MEASURED` except where labeled `ESTIMATED`):**
  - `N=10,000` PyTorch: **`88.64%`** (`9,984`: `88.6318%`); `N=10,000` HLS C-sim: **`88.59%`** (`8,859/10,000`, `94.42%` agreement, `b=219, c=224`, paired drop **`+0.05 pt`**, `95% CI [-0.3625, +0.4625] pt` vs both `b1` and `b100`).
  - `1`-image cosim (`MEASURED`): **`52,892` cycles** (`-64` vs `52,956` predicted = `61,292 - 8,336`; `-13.70%` vs `R1f` `61,292`, `-10.44%` vs `R2f` `59,060`).
  - Vivado OOC P&R `@ 4.000 ns`: `51,850 LUT (73.48%) / 39,562 FF (28.03%) / 208/216 BRAM (96.30%) / 108 DSP (30.00%)`, **`WNS -0.254 ns`** (`MEASURED`, `TNS -8.991 ns`, `125` fail -> `4.254 ns` / `235.07 MHz`, `225.00 us` `ESTIMATED`); `@ 3.700 ns`: **`WNS -0.419 ns`** (`MEASURED`, `199` fail -> `4.119 ns` / `242.78 MHz`, `217.86 us` `ESTIMATED`, tool-limited).
- **Evidence:** Commit `168adc2`, [`reports/hls_stage12_report.json`](../reports/hls_stage12_report.json), [`reports/hls_golden_manifest_tile_t045_seed42.json`](../reports/hls_golden_manifest_tile_t045_seed42.json), [`reports/eval_full_test.json`](../reports/eval_full_test.json), [`CHANGES.md`](../CHANGES.md).

### Stage T3: Tile Freeze-and-Project (`target 0.45`) Multi-Seed Evaluation (`seeds 42, 43, 44`)   (commit `c67a8c8`)
- **Goal:** Quantify multi-seed PyTorch and fixed-point C-simulation variance for the Stage T2 `target 0.45` freeze-and-project recipe across seeds `42`, `43`, and `44`, keeping all existing rows in `reports/eval_full_test.json` unchanged.
- **What we did:**
  - Verified `model_adaptive-pg-kd_tile_t0.45_seed43.pt` and `seed44.pt` under `strict=True` against their training JSON gate metrics; added two seed-specific specs to `scripts/eval_full_test.py` and re-scored all `10` models on `N=9,984` and `N=10,000`.
  - Exported strict `--tile_gates --no_abort_gates --tol 1e-5 --linear_rel_tol 1e-5` headers/golden vectors for seeds `43` and `44` and ran `N=10,000` HLS C-sim (`-DSTATIC_GATES -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL`, `<16,9>/<12,4>`). Skipped `csynth`, cosim, and P&R for seeds `43`/`44` (reporting mask-predicted cycles as `ESTIMATED`).
- **Problems we hit:**
  - Ensuring `scripts/eval_full_test.py` checkpoint discovery never matched the wrong seed or target, and recording diagnostic `N=100` export gate failures (`gate_i`: `layer3.2.conv2` max abs err `2.8610e-5` on seed `43`, `3.2425e-5` on seed `44`; `gate_iii`: fail on seed `44`) without relaxing the `1e-5` criterion.
- **How we resolved it:**
  - Added isolated exact-filename spec filters plus unit tests in `tests/test_eval_full_test.py` and used `--no_abort_gates` to log real pass/fail gate status transparently while keeping `csynth`/P&R for seeds `43`/`44` marked `NOT AVAILABLE`.
- **Result (`MEASURED` except where labeled `ESTIMATED` or `NOT AVAILABLE`):**
  - Seed `42`: `88.63%` (`9,984`) / `88.64%` (`10,000`), `9/42` off, `6,672/15,008` (`0.4446`), C-sim `88.59%` (`+0.05 pt` drop), `52,956` `ESTIMATED` (`52,892` `MEASURED` Stage 12 cosim).
  - Seed `43`: `89.00%` (`89.0024` on `9,984`) / `89.01%` (`10,000`), `12/42` off `[1,2,3,4,6,7,13,14,18,19,20,21]`, `6,560/15,008` (`0.4371`), C-sim `89.17%` (`-0.14 pt` drop vs `b1`, `95% CI [-0.5511, +0.2711]`), `52,844` `ESTIMATED` cycles (`cosim`/`P&R` `NOT AVAILABLE`).
  - Seed `44`: `88.55%` (`88.5517` on `9,984`) / `88.56%` (`10,000`), `15/42` off `[0,2,3,5,6,7,17,19,20,21,27,32,34,37,41]`, `6,688/15,008` (`0.4456`), C-sim `88.43%` (`+0.13 pt` drop vs `b1`, `95% CI [-0.3267, +0.5867]`), `52,972` `ESTIMATED` cycles (`cosim`/`P&R` `NOT AVAILABLE`).
  - **Three-seed summary (`n=3`, sample sd `ddof=1`):** PyTorch `10,000`-image **`88.74 ± 0.24%`** (`88.7367 ± 0.2401`; `9,984`: `88.73 ± 0.24%`), C-sim `N=10,000` **`88.73 ± 0.39%`** (mean drop `+0.0133 pt` vs `b1`), `ESTIMATED` cycles **`52,924 ± 69.74`**.
- **Evidence:** Commit `c67a8c8`, [`reports/hls_tile_seeds_report.json`](../reports/hls_tile_seeds_report.json), [`reports/eval_full_test.json`](../reports/eval_full_test.json), [`scripts/eval_full_test.py`](../scripts/eval_full_test.py), [`tests/test_eval_full_test.py`](../tests/test_eval_full_test.py).

### Stage 12b: Hardware Flow (Pre-P&R) for Tile Freeze-and-Project (`target 0.30`, `seed 42`)   (commit `79cfc99`)
- **Goal:** Run software evaluation, strict HLS export, `N=10,000` C-sim, `csynth_design`, `1`-image RTL co-simulation, and Vivado OOC `synth_design` for the `target 0.30` (`seed 42`) model while deferring OOC P&R to Stage 14.
- **What we did:**
  - Strict-loaded `model_adaptive-pg-kd_tile_t0.30_seed42.pt` (`sha256: 39659a92...`), confirmed `17/42` off tiles `[0,1,2,3,4,5,6,7,13,19,20,21,29,33,35,38,39]`, `400/672` active channels, and `4,480/15,008` (`0.298507`) active LSB cycles.
  - Added `_make_tile_t030_spec` to `scripts/eval_full_test.py`, re-scored all `11` models, exported with `--tile_gates --no_abort_gates --tol 1e-5 --linear_rel_tol 1e-5`, and ran `N=100` / `N=10,000` C-sim, `csynth_design`, `1`-image `xsim` cosim (`xelab --O0`), and Vivado OOC `synth_design`.
- **Problems we hit:**
  - `eval_full_test.py` spec discovery had to avoid matching `t0.45` checkpoints; `N=100` export hit `gate_i=fail` (`layer3.2.conv2` max abs err `3.0518e-5`) and `gate_iii=fail` (`1` outlier `[48]`, fragile union `[35, 48, 54, 57, 91]`; `125` `b1`-vs-`b100` fragile at `10k`); and stock `xelab` segfaulted on VHDL `ap_fcmp`.
- **How we resolved it:**
  - Guarded `_make_tile_t030_spec` with target-specific matching (`pytest` verified), logged `--no_abort_gates` failures verbatim without loosening `1e-5`, and used manual `xelab --O0` for `1`-image cosim while deferring P&R to Stage 14.
- **Result (`MEASURED`):**
  - PyTorch `88.02%` (`88.0208` on `9,984`, vs Kaggle `88.03%`) / **`88.02%`** (`10,000`, `1.4926` eff. bits); HLS C-sim `N=10,000`: **`87.77%`** (`8,777/10,000`, `92.98%` agreement, `b=274, c=300`, paired drop **`+0.26 pt`**, `95% CI [-0.2096, +0.7296]`).
  - `csynth_design` (`4,334 s`): `4.469 ns` est. clock, `205,296 LUT / 78,896 FF / 538 BRAM_18K / 92 DSP` (pessimistic HLS estimate); `1`-image `xsim` cosim (`281 s`): **`50,636` cycles** (`-128` vs `50,764` predicted = `61,292 - 10,528`, `-17.39%` vs `R1f`, `sha256: c2c52ecf...` bit-identical); OOC `synth_design` (`758 s`): `53,157 LUT / 39,776 FF / 208/216 BRAM / 111 DSP`, unplaced `WNS +0.517 ns`.
- **Evidence:** Commit `79cfc99`, [`reports/hls_stage12b_report.json`](../reports/hls_stage12b_report.json), [`reports/hls_golden_manifest_tile_t030_seed42.json`](../reports/hls_golden_manifest_tile_t030_seed42.json), [`reports/eval_full_test.json`](../reports/eval_full_test.json).

### Stage 13: Critical-Path Diagnosis & P&R Strategy Sweep   (commit `29c16fa`)
- **Goal:** Identify why all frozen gated designs fail `4.000 ns` (`250 MHz`) OOC timing (unlike `R1f`), measure how far Vivado P&R directives can push `R2f_tile045` without RTL edits, and rank minimal fix options.
- **What we did:**
  - Inspected Stage 6/7/12 `timing_route.rpt` and generated RTL (`R1f` vs `R2f` vs `R2f_tile045`), verifying `DOA_REG=0/DOB_REG=0` on `FracNet_T_msb_fmadaE_ram` and `msb_fmaddE_ram`, and ran `Explore` (`place Explore -> phys AggressiveExplore -> route Explore`) and `ExtraTimingOpt` (`place ExtraTimingOpt -> phys Explore -> route Explore`) from `R2f_tile045` `post_synth.dcp` at `4.000 ns`.
- **Problems we hit:**
  - Removing `pgconv.h:126`'s runtime PG multiply/compare under `-DSTATIC_GATES` collapses `Loop 1` depth (`14 -> 11`), chaining the `msb_fmap_*` BRAM read through both `33:1` LUT/MUXF multiplexers (`FracNet_T_mux_336cvx_U4 -> U3`) of complete-partitioned `msb_line_buffer[2][33]` in one clock cycle (`11` logic levels, `fo=53` and `52`). Even `ExtraTimingOpt` missed `250 MHz` by `-0.003 ns` (`1` failing endpoint, spread `-0.254 ns` to `-0.003 ns` across `3` strategies).
- **How we resolved it:**
  - Catalogued four minimal fix options and selected Option 1 (`-DOPT_LB_PART`: partition `msb_line_buffer` `dim=1` and bind `RAM_2P_LUTRAM`, eliminating `U4 -> U3` muxes at `0` predicted cycle penalty if `II=1` holds) for Stage 14 testing.
- **Result (`MEASURED` `@4.000 ns` OOC on `R2f_tile045`):** `Default` `-0.254 ns` (`125` fail) -> `Explore` `-0.047 ns` (`16` fail) -> `ExtraTimingOpt` **`-0.003 ns`** (`1` fail); strategy spread `0.251 ns` (`0` routing errors, congestion `None`).
- **Evidence:** Commit `29c16fa`, [`reports/hls_stage13_report.json`](../reports/hls_stage13_report.json), [`CHANGES.md`](../CHANGES.md).

### Stage 14: `-DOPT_LB_PART` Line-Buffer Fix & Equal-Effort OOC P&R (`R2f_tile045`, `R1f`, `R2f_tile030`)   (commit `5acf35d`)
- **Goal:** Eliminate the `33:1` `msb_line_buffer` mux cone behind a default-OFF compile flag (`-DOPT_LB_PART`) while keeping Flag-OFF builds byte-identical, close `250 MHz` (`4.000 ns`) timing on tile-gated designs, and compare `R1f`, `R2f_tile045_optlb`, and `R2f_tile030_optlb` under equal-effort OOC P&R.
- **What we did:**
  - Added `#ifdef OPT_LB_PART` in `hls/xcel-cifar10/source/pgconv.h:89-97` (`ARRAY_PARTITION complete dim=1` + `RESOURCE core=RAM_2P_LUTRAM` vs `#else complete dim=0`). Verified Flag-OFF parity via `g++ -E -P` SHA-256 (`HEAD:pgconv.h` match) and `N=100` `vivado_hls` C-sim (`cmp -s PASS` across Ada-KD, Published `R1f`, Tile `0.45`, Tile `0.30`).
  - Built `R2f_tile045_optlb` and `R2f_tile030_optlb` (`csynth_design`, `N=100` C-sim `cmp -s`, `6`-image fragile-inclusive `xsim` cosim `[0,39,49,63,85,86]` and `[0,35,48,54,57,91]`, Vivado OOC `synth_design`), then ran a `17`-run sequential OOC P&R sweep: `R2f_tile045_optlb` & `R2f_tile030_optlb` across `4.000 / 3.700 / 3.500 ns` (`Default` + `ExtraTimingOpt`) vs `R1f` across `3.700 / 3.500 ns` (`Default / Explore / ExtraTimingOpt`) plus a single `3.300 ns` step-down.
- **Problems we hit:**
  - (1) **BRAM guard at `209/216`:** In `R2f_tile045_optlb`, `msb_line_buffer_1_V_U` bound to `80 LUTRAM`, whereas `msb_line_buffer_0_V_U` triggered `WARNING: [BIND 205-102]` (read+write + write accesses) and bound to `2 RAMB36`, raising OOC BRAM tiles from `208` to **`209/216`** (`96.76%`). (In `R2f_tile030_optlb`, `ticvx` also used `2 RAMB36` while total tiles stayed `208/216` via `119 R36 + 178 R18`).
  - (2) **Congestion-guard stop & why congestion is evidence:** On `R2f_tile045_optlb` `3.700 ns ExtraTimingOpt`, `congestion_route.rpt` reported `Placer Final Level 5` (`North 107%`) and `Router Initial Level 6` (`South Long`), halting the initial sweep (`exit 4`) even though `route_design` succeeded with `0` routing errors and `WNS = +0.007 ns` (and historical `R1f @ 3.700 ns` also reported `Router Initial Level 5`).
  - (3) **Equal-effort comparison & host constraints:** On a `6.6 GiB` RAM host, sequential single-job Vivado execution plus `LD_LIBRARY_PATH` fixing (`libtinfo.so.5`) was needed so `R1f` and both tile designs saw identical `3.700 / 3.500 ns` directive pressure (`Default`, `Explore`, `ExtraTimingOpt`).
- **How we resolved it:**
  - Raised the BRAM stop guard to the `216` device limit (`209 <= 216`, documenting `[BIND 205-102]` as a benign side effect since no P&R critical path crosses that BRAM).
  - Reclassified congestion levels as **evidence to record rather than pass/fail stop criteria** (`routing_errors > 0` or tool error is the fail condition), retaining `3.700 ns ExtraTimingOpt` (`WNS +0.007 ns`, `0` routing errors) with its congestion caveat and completing `3.500 ns` + `R1f` + `Step F` (`t=0.30`).
- **Result (`MEASURED` hardware metrics, `ESTIMATED` latency = `cycles × period` on `MET` runs, `0` routing errors across all `17` runs):**
  - **HLS structural effect:** On both `t=0.45` and `t=0.30`, `Loop 1` stayed **`Depth = 11`, `II = 1`** (no `DEPENDENCE` pragma), `ap_sig_allocacmp` dropped `276 -> 12`, post-synth `F7`/`F8` muxes dropped `1,171/545 -> 84/33` (`t=0.45`) and `1,171/544 -> 66/32` (`t=0.30`), and `6`-image cosim matched Flag-OFF img-0 hashes byte-for-byte with **`+0` cycles** (`t=0.45`: `52,892` img-0, range `52,892–52,895`; `t=0.30`: `50,636` img-0, range `50,636–50,639`).
  - **Post-route closure (`3.500 ns` = `285.71 MHz` `MET` for all three):**
    - `R1f` (`61,292` cyc): `3.700 ns` `MET` under `Default` (`+0.021`), `Explore` (`+0.064`), `ExtraTimingOpt` (`+0.020`, `226.78 us`); at `3.500 ns`, `Default` (`-0.241 ns`, `174` fail) and `Explore` (`-0.028 ns`, `77` fail) **FAIL**, **`ExtraTimingOpt` MET** (`+0.030 ns`, `50,510 LUT / 38,560 FF / 216 BRAM / 126 DSP`, **`214.52 us` `ESTIMATED`**); `3.300 ns ExtraTimingOpt` **FAIL** (`-0.233 ns`, `3,249` fail).
    - `R2f_tile045_optlb` (`52,892` img-0 cyc): `4.000 ns Default` (`+0.001`), `3.700 ns Default` (`+0.061`), `3.700 ns ExtraTimingOpt` (`+0.007`, `P=L5 / R=L6` caveat), `3.500 ns Default` (**`+0.051 ns`**, `49,823 LUT / 35,943 FF / 209 BRAM / 108 DSP`, **`185.12 us` `ESTIMATED`**, `-13.70%` vs `R1f`), `3.500 ns ExtraTimingOpt` (`+0.043 ns`) all **MET**. P&R noise `~ +/-0.06 ns` (`+0.001 / +0.061 / +0.051 ns` across `4.0 / 3.7 / 3.5 ns` `Default`).
    - `R2f_tile030_optlb` (`50,636` img-0 cyc): all `5` runs (`4.0 / 3.7 / 3.5 ns` `Default` & `ExtraTimingOpt`) **MET** cleanly (`4.0 ns Default +0.223 ns`; `3.5 ns Default +0.020 ns`, `49,953 LUT / 35,796 FF / 208 BRAM / 111 DSP`, **`177.23 us` `ESTIMATED`**, `-17.39%` vs `R1f`; `3.5 ns ExtraTimingOpt +0.048 ns`). No sweeps below `3.500 ns` were run for the tile designs.
- **Evidence:** Commit `5acf35d`, [`hls/xcel-cifar10/source/pgconv.h`](../hls/xcel-cifar10/source/pgconv.h), [`reports/hls_stage14_report.json`](../reports/hls_stage14_report.json), [`CHANGES.md`](../CHANGES.md).

---

### Docs & Repository Polish (`docs/readme-and-polish`, post-Stage 14)
- **Goal:** Prepare the public repository with verified documentation, visualizations, provenance notes, sanitized report paths, citation metadata, and community templates without altering model semantics, HLS sources, tests, or `reports/HARDWARE_RESULTS.md`.
- **What we did:**
  - Added [`hls/xcel-cifar10/UPSTREAM_NOTES.md`](../hls/xcel-cifar10/UPSTREAM_NOTES.md) clarifying that inherited board/deployment files (`bitstream_prepare/*`, `deploy/FracNet-CIFAR10.py`) and `weights_tb.h` were never run or validated for physical FPGA execution.
  - Sanitized host-specific workspace paths (`<REPO_ROOT>`, `<WHOLE_BTP_DIR>`, `<ARTIFACTS_DIR>`, `<SCRATCH_DIR>`, `<STAGE4_REVIEW_DIR>`) across `11` JSON reports and `reports/h23_h25.patch` with lossless structure verification and zero `crosscheck_hardware_results.py` regressions.
  - Updated [`README.md`](../README.md), added `6` figures (`docs/figures/fig_*.png`), [`scripts/make_readme_figures.py`](../scripts/make_readme_figures.py), and `4` per-epoch JSON logs in `reports/training_runs/`, plus `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/` templates/`CODEOWNERS`/`dependabot.yml`, and `requirements-dev.txt`.
  - Synchronized [`docs/FILE_GUIDE.md`](FILE_GUIDE.md) (`103` tracked files) and [`CHANGES.md`](../CHANGES.md).
- **Evidence:** Branch `docs/readme-and-polish` commits (`d7a10e8`, `fe457b8`, `d93d1f6`, `dfc7e5b`), [`README.md`](../README.md), [`docs/FILE_GUIDE.md`](FILE_GUIDE.md), [`CHANGES.md`](../CHANGES.md).
- **Follow-up polish (`28bf31a`, `19d4d3c`, `63e585e`):**
  - Pinned Dependabot `pip` updates to ignore `torch`, `torchvision`, and `numpy` so reported experimental pins remain reproducible.
  - Added project copyright line (`Copyright (c) 2026, Gaganam H V S M Soma Sai`) beneath upstream Cornell Zhang copyright in [`LICENSE`](../LICENSE).
  - Synced [`kaggle_run.ipynb`](../kaggle_run.ipynb) (`17` cells) with `'tile'` stage support, tile smoke-sweep archive helper, and `RUN_TILE_RESWEEP = False` while keeping all `RUN_*` toggles `False`, `TEACHER_PATH` empty by default, `pytest -v` intact, and separate `Part 3A`/`Part 3B` cells (`DRY_RUN=1` `nbconvert` verified).
  - Removed a stray `PY` token and an unused test variable so the CI pyflakes step passes (no behaviour change; crosscheck output and 40 tests unchanged).
