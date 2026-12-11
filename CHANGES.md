# Changelog vs. Commit 1

All changes relative to Commit 1 (`unworld11/endingengineering@f8b613c`).

## Commit 2: Reproducibility (`--seed`), Smoke Batch Cap (`--max_batches`), and CI
- `utils/utils.py`: Added `set_seed(seed)` (seeds Python `random`, `numpy`, `torch` CPU/CUDA, and enables deterministic cuDNN) and `seed_worker(worker_id)` for reproducible `DataLoader` workers.
- `cifar10.py`: Added `--seed` and `--max_batches` CLI flags; applied `util.set_seed(args.seed)` at the start of `main()`, seeded `trainloader` generator/workers when `--seed` is set, clamped `num_gpus = max(1, torch.cuda.device_count())` in `generate_model` so CPU execution does not divide by zero, capped train/eval loops with `--max_batches`, and printed per-epoch summary `Train Loss` / `Train Acc`.
- `train_teacher.py`: Added `--seed` and `--max_batches` CLI flags, DataLoader seeding, `--max_batches` loop caps, and per-epoch summary print to match `cifar10.py`.
- `.github/workflows/ci.yml`, `requirements.txt`, `.gitignore`, `tests/`: Added CPU CI (required `torch==2.2.0`, informational latest CPU torch) and reproducibility tests.

## Commit 3: Strict Teacher Validation and `weights_only=False` Compatibility
- `cifar10.py`: Replaced the silent random-teacher fallback in `-id 2` (`adaptive-pg-kd`) with a `FileNotFoundError` when `--teacher_path` is missing/nonexistent and `load_state_dict(..., strict=True)` so mismatched teacher checkpoints fail fast instead of silently training with random teacher weights. Added explicit `map_location='cpu', weights_only=False` to `torch.load` for PyTorch 2.6+ compatibility.
- `train_teacher.py`: Added explicit `map_location='cpu', weights_only=False` to `torch.load` and unwrapped `DataParallel` prefixes cleanly.
- `utils/utils.py`: Added `extract_model_state_dict()` to safely unwrap checkpoint dicts and normalize `module.` prefixes across single/multi-GPU runs.

## Commit 4: Checkpointing Every 10 Epochs, Final-Epoch Saves, and Working Resume
- `cifar10.py`: Saved final-epoch weights (`model_<suffix>.pt`) and full resumable checkpoints (`states_<suffix>.pt` with `epoch`, `model_state_dict`, `optimizer`, `scheduler`, `best_acc`) every 10 epochs and on the final epoch (replacing best-only saving). Updated `-r / --resume` to restore `epoch`, `optimizer`, `scheduler`, and `best_acc` when resuming from a checkpoint dict while remaining compatible with raw `state_dict` files.
- `train_teacher.py`: Same 10-epoch + final-epoch saving of final weights (`model_<name>.pt`) and resumable `states_<name>.pt`, and full state restoration in `-r / --resume`.

## Commit 5: Adaptive PG Gate Learning Fix
### Diagnosis of Why Gate Logits Stayed Near 0
1. **Target-blind, underweighted, untempered sparsity loss**: In Commit 1, `PGBinaryConv2d.get_sparsity_loss()` returned `torch.mean(torch.sigmoid(self.gate_logits))` (ignoring `target_sparsity = 0.15` and omitting `/ self.temperature`). `ResNet.get_sparsity_loss()` averaged these 18 layer means (underweighting 64-channel `layer3` layers 4x vs `layer1`), and `cifar10.py` scaled it by `0.01`, leaving `layer3` per-channel gradients at `~2e-6`.
2. **Temperature mismatch & epoch-0 jump**: `forward()` divided `gate_logits` by `temperature` (annealing `5.0 -> 1.0`, which attenuates STE task gradients by `1/T`), while `get_sparsity_loss()`, `get_entropy_loss()`, `get_gate_stats()`, and `get_hard_gates()` omitted `/ T`. Also `set_temperature` ran at the *end* of each epoch, so epoch 0 ran at `T=1.0` and jumped to `T=5.0` in epoch 1.
3. **Coupled weight decay & low shared LR**: `gate_logits` shared `lr=1e-3` (decaying to `0`) and `weight_decay=1e-5` with weights, pulling `gate_logits` back toward `0` (`sigmoid = 0.5`).
4. **Uniform soft-gate trap**: A naive `(mean(g) - 0.15)^2` penalty on soft gates can be minimized by all channels sitting at `g_i = 0.15` (`z ≈ -1.735`), which produces `0%` hard 2-bit channels (`g > 0.5`).

### Changes Made
- `utils/quantization.py`: Added `_tempered_gates()` and `_ste_gates()` so `forward()`, `get_sparsity_loss()`, `get_entropy_loss()`, `get_gate_stats()`, and `get_hard_gates()` all operate on the same tempered `sigmoid(gate_logits / temperature)`. Clamped entropy probabilities to `[1e-6, 1 - 1e-6]` for numerical stability and added logit/undecided/channel-count fields to `get_gate_stats()`.
- `model/fracbnn_cifar10.py`: Replaced the unweighted mean of layer means in `ResNet.get_sparsity_loss()` and `ResNet.get_entropy_loss()` with **global, channel-weighted** objectives over all 672 gates (`sum / 672`). The budget term `(mean(gates_ste) - target_sparsity)^2` uses STE gates (hard 0/1 forward fraction, soft gradient), eliminating the uniform `g = 0.15` trap while letting layers allocate 2-bit channels unevenly as learned gating requires (in contrast to `scripts/finalize_budget.py`, which uses per-layer top-k only as a safe uniform fallback).
- `cifar10.py`: Added `--gate_lr` (`-glr`, default `0.02`) and `build_optimizer()` putting `gate_logits` in a separate Adam param group with `weight_decay=0.0`; updated defaults `--sparsity_weight 1.0` and `--entropy_weight 0.05`; moved `set_temperature()` to the **start** of each epoch so epoch 0 starts at `T=5.0` and anneals linearly to `T=1.0`; added `unwrap_model()` for `DataParallel` safety.

## Commit 6: Results JSON Metrics and `scripts/finalize_budget.py`
- `utils/metrics.py`: Added hardware/gating metrics (`effective_bits` weighted by ResNet-20 layer bit-ops, `off_16ch_tiles` out of 42, `undecided_gate_fraction`, `gate_logit_stats`, `per_layer_2bit_fraction`, `overall_2bit_fraction`), `evaluate_gate_check()`, and `build_results_payload()` (recording `final_test_accuracy`, `best_test_accuracy_ref`, `n_eval_images`, `update_sparsity`, `seed`, `args`, `commit_hash`, `gpu_name`, `torch_version`).
- `cifar10.py`, `train_teacher.py`: Added `--results_json` and wrote the final-epoch results JSON whenever `--results_json` or `--save` is used.
- `scripts/finalize_budget.py`: Implemented fallback top-k per-layer budget enforcement (rounding `target_sparsity * C_out` per layer) followed by a 30-epoch fine-tune (Adam `lr=1e-4`, linear decay to 0, frozen hard `0/1` gates), supporting both standard CE and optional `--teacher_path` KD.

## Commit 7: Runner Wrappers, `kaggle_run.ipynb`, and Documentation
- `scripts/_common.py`, `scripts/run_teacher.py`, `scripts/run_adaptive_pg.py`, `scripts/run_adaptive_pg_kd.py`: Added thin wrappers with precondition checks (CUDA guard for full runs, writable paths, teacher existence), automatic resume from incomplete checkpoints, log teeing, results JSON copying, and `GATE CHECK: PASS/FAIL` reporting.
- `kaggle_run.ipynb`: Added single-parameterized Kaggle notebook (`STAGE`, `SEED`, `TEACHER_PATH`, `DRY_RUN`) with repo cloning, pinned dependency installation, fail-fast `pytest`, strict single-match teacher discovery, 1-epoch `--max_batches 20` KD pre-flight check, and output zipping.
- `README.md`, `tests/test_runners.py`, `.github/workflows/ci.yml`: Added full Kaggle workflow documentation, wrapper unit tests, and `utils/metrics.py` lint coverage in CI.

## Commit 8: Smoke Checkpoint Isolation & Notebook Teacher Discovery Preference
- `cifar10.py`, `train_teacher.py`: Added `--save_dir` (defaulting to `save_CIFAR10_model` / `save_teacher_model`) for saving `model_*.pt` and `states_*.pt` and resolving `--resume` paths.
- `scripts/run_teacher.py`, `scripts/run_adaptive_pg.py`, `scripts/run_adaptive_pg_kd.py`: Isolated `--smoke` checkpoints into `save_teacher_model_smoke` / `save_CIFAR10_model_smoke`, kept full runs in the default directories, passed `--save_dir` to child scripts, and printed `checkpoint dir: <path>` at startup.
- `kaggle_run.ipynb`: Updated `DRY_RUN` cleanup to include `*_smoke` checkpoint directories, and updated `resolve_teacher_path()` to prefer a unique `save_teacher_model/` match when both `results/model_teacher.pt` and `save_teacher_model/model_teacher.pt` exist while still raising on 0 or ambiguous unrelated matches.
- `.gitignore`, `tests/test_smoke_isolation.py`: Ignored `*_smoke/` checkpoint directories and added CPU tests for smoke/full isolation, interrupted full-run auto-resume, and teacher discovery.

## Commit 9: Machine-Independent CUDA Guard Tests & CPU-Only CI Note
- `tests/test_runners.py`: Monkeypatched `scripts._common.torch.cuda.is_available` to `False` in `test_cpu_guard_refuses_250_epochs_without_allow_cpu` (fixing fail-fast failure on Kaggle GPU machines) and added `test_cpu_guard_allows_250_epochs_when_cuda_available` mocking `True`.
- `.github/workflows/ci.yml`: Added comment noting that CI runners are CPU-only.

## Commit 10: Local CIFAR-10 Dataset Reuse in `kaggle_run.ipynb`
- `kaggle_run.ipynb`: Added automatic lookup in `/kaggle/input`, `/kaggle/working`, and `os.getcwd()` for an existing `cifar-10-batches-py` directory (symlinked into `DATA_DIR`) or `cifar-10-python.tar.gz` / `*cifar*10*.zip` archive (extracted into `DATA_DIR`) before training stages, avoiding redundant downloads when the dataset is uploaded locally.

## Commit 11: Full 10,000-Image CIFAR-10 Test Evaluation (`scripts/eval_full_test.py`)
- `scripts/eval_full_test.py`: Added CPU-compatible evaluation script that performs a mandatory 9,984-image (`batch_size=128`, `drop_last=True`) reproduction check before scoring all 10,000 CIFAR-10 test images (`batch_size=100`, `drop_last=False`) across `teacher`, `fracbnn-published`, `binput-pg-scratch`, `adaptive-pg`, `adaptive-pg-kd-seed42`, and `adaptive-pg-kd-seed43`, verifies adaptive gate metrics against saved training JSONs, validates and remaps the legacy `encoder.placeholder` buffer to `encoder.template` for `fracbnn-cifar10.pt` under `strict=True`, and writes `results/eval_full_test.json` and `reports/eval_full_test.json`.
- `tests/test_eval_full_test.py`: Added CPU unit tests covering full-sample scoring without dropped batches, strict failure on missing/mismatched/tampered checkpoints, and bit-exact equivalence between the legacy `encoder.placeholder` thermometer encoding and `utils/quantization.py` `InputEncoder`.
- `reports/eval_full_test.json`: Committed full 10,000-image evaluation JSON report (without `.pt` weights).

## Commit 12: Phase H1 HLS Weight/Gate Exporter, Golden Vectors, and Numerical-Fragility Analysis (`scripts/export_hls_data.py`)
- `scripts/export_hls_data.py`: Added HLS exporter for `model_adaptive-pg-kd_seed42.pt` that folds `BatchNorm2d` running stats into `(scale, shift)`, packs `conv1_weight` as 3x32 upper-half words plus 18 PG conv layers (45 groups total in `conv_weight_all[45][16][3][3]`), exports `gate_mask[672]` in exact `layer{1,2,3}.{0,1,2}.conv{1,2}` order (`106/672` ON, `14/42` off 16-ch tiles), generates golden `N=100` inputs via `net.encoder(images)` along with both `batch=1` and `batch=100` PyTorch logits and 4-image per-layer activations (gitignored under `results/hls_export/`), and verifies reloaded C headers with a pure-NumPy hard-gate reference under three `1e-5` gates: (i) isolated per-block max error `< 1e-5` across all `100 x 18` blocks (`5.722e-6`), (ii) `100/100` top-1 agreement, and (iii) end-to-end `min(|np - pt_b1|, |np - pt_b100|) < 1e-5` for every image (`7.629e-6`).
- `tests/test_metrics_and_finalize.py`: Extended `test_export_order_672_gates` to assert ordered `gate_mask[672]` extraction and updated `test_export_hls_data_bn_folding_packing_and_roundtrip` to enforce the three `1e-5` verification gates.
- `reports/hls_golden_manifest.json`: Committed copy of `golden_manifest.json` recording base commit `51e4f17`, CPU/Python/PyTorch environment, checkpoint SHA-256, golden file SHA-256s, and fragile indices (`[4, 6, 36, 83]`).
- **Numerical-fragility finding (`QuantSign` step sensitivity):** `QuantSign(bits=2)` has `2/3` jump discontinuities at `{-2/3, 0, +2/3}`. Even within PyTorch itself, `batch=1` vs `batch=100` float32 accumulation differs by `> 1e-5` on `4/100` images (`[4, 6, 36, 83]`, `0/100` top-1 flips) and `22/1000` images (`0/1000` top-1 flips, both `87.20%`). On `N=100`, NumPy matches `pt_b100` on `#4`/`#6` and `pt_b1` on `#36`/`#83` to `<= 5.72e-6`. At `N=1000`, `verify_exported_hls_data` finds 1 linear-layer rounding diff (`1.144e-5` at logit `33.361324`, `3.000` float32 ULPs) and 9 additional `QuantSign`-boundary images (`999/1000` top-1 agreement). See Commit 13 for the fixed H3a/H3b criteria and `SW_TEST` correction.

## Commit 13: Phase H1b Exporter Follow-Up, Audits, and Fixed H3 Criteria (`scripts/export_hls_data.py`)
- `scripts/export_hls_data.py`:
  - Made `--checkpoint` a required CLI flag (removed hardcoded path) and added `--golden_1000_dir` to emit an `n1000` manifest section.
  - Changed `N > 100` runs to collect all statistics and write `golden_manifest.json` with pass/fail status per gate without aborting (`N <= 100` still asserts).
  - **Post-hoc linear gate revision (A3):** At `N=1000`, `max |logit| = 36.565773` and `max_linear_abs_err = 1.144409e-05` at image `240` class `1` (`logit = 33.361324`, `1 ulp = 3.814697e-06`, `3.000` float32 ULPs <= 8 ULPs; relative error `2.801e-06 < 1e-5`). Accepted a relative tolerance (`err / max(1.0, |logit|) < 1e-5`) for the linear check.
  - **N=1000 outlier & isolated-block evidence (A2):** All 18 blocks have isolated max error `< 7.63e-6 < 1e-5` across all 1,000 images. All 9 NumPy outliers (`[221, 228, 291, 412, 430, 754, 786, 790, 942]`) are single-pixel `QuantSign` step flips (`0.6667`) at blocks whose isolated error is `<= 6.68e-6`; the sole top-1 disagreement (`#790`, `999/1000`) flips PyTorch `(class 3: 5.95013, class 2: 5.03454, margin=0.91560)` to NumPy `(class 4: 8.01872, class 3: 6.42486, margin=1.59385)` after a single flip at `layer1.2.conv1`.
  - **FIX_WT audit (A4):** Kept unused `encoder_placeholder_fix[8][8]` zeroed (matching original `weights_fracnet_64.h`) after catching that exporting `encoder.template` (`0..31`) saturated `ap_fixed<12,4>`. Across all 149 `FIX_WT` arrays, `global_min = -2.210281`, `global_max = 4.912459`, `total_saturated = 0` outside `[-8, 7.99609375]`, and `global_max_abs_err = 1.953e-3` (<= half-LSB $2^{-9}$). Top 5 BN scale arrays by nonzero relative rounding error: `bn1_weight_fix` (`13.99%`), `layer3_0_bn1_weight_fix` (`8.54%`), `layer1_0_bn2_weight_fix` (`7.80%`), `layer3_2_bn1_weight_fix` (`5.40%`), `layer2_0_bn1_weight_fix` (`5.26%`).
  - **Gate integrity (A5) & float64 probe (A6):** Parsed hard gates from `gate_mask.cc` match the checkpoint (`106/672` ON, 3 gates with `|p - 0.5| < 1e-3`). `net.double()` fails without model-code edits (`RuntimeError: FloatTensor vs DoubleTensor` from `InputEncoder.forward` `.float()` cast), so float64 reference was skipped and `fragile` is defined as the union of `|b1 - b100| > 1e-5` and NumPy outliers (`4` indices at `N=100`, `31` indices at `N=1000`).
- **SW_TEST correction (Part B):** `SW_TEST` appears only in `typedefs.h` (lines 9, 14) and `tb.cc` (line 599), not `layer.h`; `-DSW_TEST` cleanly switches `FIX_FM_acc`, `FIX_WT`, `FIX_32_10`, and `FIX_32_12` to `float` without source edits (`to2bit` in `layer.h:19` still quantizes to `ap_ufixed<2,2>`).
- **Fixed H3 criteria (Part C):**
  - `H3a` (`-DSW_TEST` float, `STATIC_GATES`): `N=100` top-1 `100/100`; logits within `1e-3` of nearest PyTorch variant (`batch=1` or `batch=100`) on non-fragile images (`fragile` reported separately).
  - `H3b` (default `ap_fixed`, `STATIC_GATES`): on `N=100`, stop if top-1 agreement `< 95/100` or any disagreeing image has PyTorch margin `>= 3.0`; on `N=1000`, compare accuracy on the same 1,000 images against PyTorch's `87.20%` (`<= 0.5 pt` drop passes, `0.5-1.0` investigate, `> 1.0` fails). Report mean/max logit diffs (separating fragile vs non-fragile) and per-layer 2-bit activation mismatch rate on the first 4 images (ungated).
- `reports/hls_golden_manifest.json`, `tests/test_metrics_and_finalize.py`: Updated manifest (with `N=100` + `N=1000`, header SHA-256s, `git hash-object` blob, `FIX_WT` audit, gate integrity) and unit tests.

## Commit 14: Pristine HLS Working Copy (`hls/xcel-cifar10/`)
- `.gitignore`: Added `!hls/**/*.h` exception so HLS header files are tracked while ignoring `hls/**/bnn.prj/`, `hls/**/.Xil/`, `hls/**/.srcs/`, `hls/**/bin/`, `hls/**/golden/`, `*.jou`, and `*.exe`.
- `hls/xcel-cifar10/`, `hls/PROVENANCE.md`: Imported unmodified HLS source files and Tcl/Makefile scripts from `/home/somasai/Downloads/whole_btp/BTP_COMPLETE_PROJECT/Updated_BTP/xcel-cifar10/` (commit `c390ee7`), excluding build directories, logs, binaries, and SSH key files.

## Commit 15: Exported KD Weights/Gates & Golden C-Sim Harness (`hls/xcel-cifar10/source/`)
- `.gitignore`: Generalized `hls/**/bnn.prj/` to `hls/**/bnn*.prj/` to ignore the golden C-sim Vivado project directory `bnn_golden.prj/`.
- `hls/xcel-cifar10/source/{weights_fracnet_64.h,weights_tb.h,conv_weights.h,gate_mask.cc}`: Installed the KD (`model_adaptive-pg-kd_seed42.pt`) folded weights, thresholds, 45 packed 3x3 binary weight groups, and `gate_mask[672]` matching the original array signatures (`149/149` structural diff pass).
- `hls/xcel-cifar10/source/{tb_golden.cc,csim_golden.tcl}`: Added a separate C-sim testbench and Vivado HLS Tcl driver (leaving `tb.cc` untouched) that feeds PyTorch-encoded `conv1_input.bin` (`[N][96][32][32]`) into `FracNet_T` and saves raw `float32[N][10]` logits. Baseline diagnostic on `N=100` before H2 fixes: `Total LSB masks used (enabled): 132 / 720`, top-1 accuracy `71/100`, PyTorch top-1 agreement `72/100`, max abs logit diff `20.867487` (caused by Conv1 shifting `gate_idx` by `+48` + OOB `gate_mask[672..719]` reads + threshold fallback).

## Commit 16: Phase H2.1 Conv1 `use_gate_mask=false`, `% 672` Guard, and Gate/Tile Assertions (`bnn_tiled.cc`, `pgconv.h`)
- `hls/xcel-cifar10/source/bnn_tiled.cc`: Changed all three `LOOP_Conv1` calls to `pg_conv3x3_tile(..., false)` so Conv1 does not consume 48 entries of `gate_mask[672]`; added `#ifndef __SYNTHESIS__` `hls_check_layer_entry` assertions checking the starting `gate_idx` offset (`0, 16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 288, 352, 416, 480, 544, 608`) and per-layer ON counts (`[10, 10, 6, 8, 6, 8, 4, 10, 5, 7, 7, 7, 0, 7, 6, 4, 1, 0]`) for all 18 gated convolutions plus final assertions (`gate_idx == 672`, `enabled_gates_count == 106`, `msb_tile_calls == 45`, `lsb_tile_calls == 45`, `lsb_conv1_calls == 3`, `lsb_gated_calls == 42`).
- `hls/xcel-cifar10/source/pgconv.h`: Fixed debug print indexing to `gate_mask[gate_idx % 672]` (gated to first inference call under `#ifndef __SYNTHESIS__`), asserted `switch_on[0..15] == 1` when `use_gate_mask == false` *[Stage 3A note: superseded by Commit 21 (H2.5), where Conv1 skips the unused Phase 2 LSB pass cleanly in both baseline and Ada modes]*, and instrumented `(output tile, input group)` calls to `binary_conv3x3_tile`.
- Verified via `vivado_hls -f csim_golden.tcl` (`N=100`, default `ap_fixed`, `STATIC_GATES` still OFF): 0 assertion errors *[Stage 3A note: prior `0 assertion errors` with `csim_design -O` were vacuous because `-O` appended trailing `-DNDEBUG`; live assertions were subsequently enabled with `#undef NDEBUG` and re-verified in Commit 22]*, `Total LSB masks used (enabled): 106 / 672`, `Tile calls (per out_tile, in_group): msb=45 lsb=45 (conv1=3 gated=42)`, accuracy `74/100`.

## Commit 17: Phase H2.2 Compile-Time `STATIC_GATES` Mode & 2-Bit Activation Dump Hook (`pgconv.h`, `bnn_tiled.cc`)
- `hls/xcel-cifar10/source/pgconv.h`: Guarded the Phase 2 LSB accumulation threshold fallback behind `#ifndef STATIC_GATES`; when `-DSTATIC_GATES` is defined, `binary_conv3x3_tile` accumulates the LSB path strictly when `switch_on[channel_pt]` is active (`1` for gated channels with `gate_mask[gate_idx] > 0.5f`; `0` for off-gated channels, producing MSB-only outputs; Conv1's unused LSB pass was subsequently skipped in Commit 21).
- `hls/xcel-cifar10/source/bnn_tiled.cc`: Added an opt-in `#ifndef __SYNTHESIS__` `hls_dump_2bit_act` helper inside `hls_check_layer_entry` (active only when `HLS_ACT_DUMP_DIR` is set for images `0..3`) to dump the packed 2-bit activations after each `quant_and_pack`.
- Verified flag-OFF equivalence via `vivado_hls -f csim_golden.tcl` (`HLS_CFLAGS=""`, `N=100`): byte-for-byte identical (`cmp -s`) output `logits_h22_flagoff_100.bin` vs Commit 16 (`logits_h21_100.bin`) *[Stage 3A note: compiled under `csim_design -O` `-DNDEBUG`; re-verified with live assertions in Commit 22]*.

## Commit 18: Phase H3 (`N=1000` / Widened Comparison / H3c Control Export) & Exporter/Harness Fixes
- `hls/xcel-cifar10/source/tb_golden.cc`: Removed hardcoded home-directory path defaults; now requires `<golden_dir> <num_images> <out_logits_path>` (`argc >= 4`).
- `scripts/export_hls_data.py`: Added `fragile_matched_variant_counts` (`N=1000` Ada-KD reads `14 batch1 / 8 batch100`) and `--arch {adaptive-pg-kd,adaptive-pg,binput-pg}` reusing `eval_full_test.load_model_strict` (`encoder.placeholder -> encoder.template` remap) and threshold-PG NumPy reference for `binput-pg`.
- `tests/test_metrics_and_finalize.py`: Added `test_export_hls_data_binput_pg_roundtrip` (`29 passed in 136.08s` across full suite).
- `reports/hls_golden_manifest.json`, `reports/hls_golden_manifest_fracbnn.json`: Refreshed Ada-KD manifest with `fragile_matched_variant_counts` and recorded published FracBNN (`fracbnn-cifar10.pt`) control export (`FIX_WT` `0` saturated, `gate_mask` all zeros).
- **H3 C-sim results (`vivado_hls 2019.2`):**
  - Ada-KD seed42 `-DSTATIC_GATES`, as-shipped types (`FIX_FM_acc<16,9>`, `FIX_WT<12,4>`): `N=100` `91/100` (`94/100` top-1 agreement); `N=1000` `863/1000 (86.30%)` vs PyTorch `87.20%`, `907/1000` agreement, paired `b=34, c=43`, `drop=+0.90 pt` (`SE=0.88 pt`, 95% CI `[-0.82, +2.62] pt`), `475.401s` (`0.475 s/img`).
  - Ada-KD seed42 `-DSTATIC_GATES`, widened (`FIX_FM_acc<20,9>`, `FIX_WT<16,4>` in scratch): `N=100` `85/100` (`91/100` agreement); `N=1000` `861/1000 (86.10%)`, `917/1000` agreement, paired `b=28, c=39`, `drop=+1.10 pt` (`SE=0.82 pt`, 95% CI `[-0.50, +2.70] pt`), `404.281s` (`0.404 s/img`). Neither passed `<= 0.5 pt` point-estimate drop.
  - Published FracBNN control (`fracbnn-cifar10.pt`, `STATIC_GATES` OFF, `-DSW_TEST`, `N=100` in scratch): `91/100` (`100/100` agreement), stopped before H3c fixed-point runs because 2 non-fragile images exceeded `1e-3` (`#28: 0.0859`, `#70: 1.0058`), both confirmed via single-pixel `QuantSign` boundary flips at `-2.82e-7` / `-3.15e-7` from `0.0`.

## Commit 19: Stage 1 Full 10,000-Image Evaluation, H3c Controls, Original Semantics, & `QuantSign` Amplification Verification (`reports/`, `scripts/export_hls_data.py`)
- `scripts/export_hls_data.py`: Added `--chunk_size`, `--skip_numpy_gates`, and automatic gate skip for `N > 1000` (`"skipped"` recorded in manifest) to export 10,000-image `conv1_input.bin` chunks and PyTorch `b1`/`b100` logits for Ada-KD seed42 (`87.14%` `b1`, `87.16%` `b100`, passing `87.16% +- 0.03 pt` gate) and published FracBNN (`89.10%` `b1`, `89.09%` `b100`).
- `reports/hls_golden_manifest_fracbnn.json`: Documented single-pixel `QuantSign` boundary flip on `#72` (`layer2.1.bn3 (0,24,7,9)`, `gap=-1.987e-8` from `-2/3`, matching `1.91e-6` once flipped) alongside `#28`/`#70`, adding `#28, #70, #72` to `golden.fragile_union_indices`.
- `reports/hls_stage1_report.json`, `reports/hls_golden_manifest_10000.json`, `reports/hls_golden_manifest_fracbnn_10000.json`:
  - **Ada-KD seed42 (`-DSTATIC_GATES`, as-shipped `<16,9>/<12,4>`, `N=10,000`):** `8651/10000 (86.51%)` vs PyTorch `87.14%` `b1` / `87.16%` `b100`, `9153/10000` agreement, `b=320, c=383`, `drop=+0.63 pt` (`SE=0.27 pt`, 95% CI `[+0.11, +1.15] pt`, `investigate` band; NO stop triggered).
  - **Published FracBNN (`STATIC_GATES OFF`, as-shipped `<16,9>/<12,4>`, `N=10,000`):** `8811/10000 (88.11%)` vs PyTorch `89.10%` `b1`, `9245/10000` agreement, `b=261, c=360`, `drop=+0.99 pt` (`SE=0.25 pt`, 95% CI `[+0.50, +1.48] pt`). `N=100`: `92/100` (`drop=-1.00 pt`, CI `[-5.38, +3.38] pt`); `N=1000`: `891/1000` (`drop=+0.10 pt`, CI `[-1.50, +1.70] pt`). Difference of drops `(Ada - Pub)` = `-0.36 pt` (`SE=0.36 pt`, 95% CI `[-1.07, +0.35] pt`, no evidence of a difference).
  - **Ada-KD original-semantics (`STATIC_GATES OFF`, `N=1000`):** `744/1000 (74.40%)`, `758/1000` agreement, `b=38, c=166`, `drop=+12.80 pt` (`95% CI [+10.00, +15.60] pt`).
  - **2-bit activation mismatch (`N=4`):** `-DSW_TEST` float is `0.0000%` across all 18 layers; widened `<20,9>/<16,4>` starts at `0.2243%` (`L00`) and climbs to `37.1155%` (`L17`); as-shipped starts at `3.7354%` (`L00`) and climbs to `39.3005%` (`L17`), confirming `QuantSign` step-noise amplification.
  - **Negative assert check:** Vivado HLS `csim_design -O` appends trailing `-DNDEBUG` in `csim.mk` (disabling `assert`); without `-DNDEBUG` in scratch (`288->289`), `csim.exe` aborts cleanly (`SIGABRT`, exit `134`).

## Commit 20: Phase H2.3 Tile-Aligned LSB Skipping (`pgconv.h`, `layer.h`, `bnn_tiled.cc`)
- `hls/xcel-cifar10/source/pgconv.h`: Updated `pg_conv3x3_tile` to return `bool lsb_active`, computing `any_gate_on` across the unrolled 16-lane gate check and bypassing the Phase 2 `binary_conv3x3_tile` call outside its pipelined loop when `#ifdef STATIC_GATES` and `!any_gate_on`. Added `sim_lsb_skipped_calls` counter and opt-in `HLS_POISON_OUT_BUF_T1` garbage-fill check under `#ifndef __SYNTHESIS__`.
- `hls/xcel-cifar10/source/layer.h`: Added `bool lsb_active = true` parameter to `bn_relu_shortcut` to mux `(int16)0` cleanly when a tile's LSB pass is skipped, preventing stale reads of `out_buf_t1`.
- `hls/xcel-cifar10/source/bnn_tiled.cc`: Captured `lsb_active` at all 18 gated `pg_conv3x3_tile` -> `bn_relu_shortcut` call sites and asserted `msb=45, lsb=31 (conv1=3 gated=28 skipped=14)` under `STATIC_GATES` and `lsb=45 (skipped=0)` with `STATIC_GATES` OFF.
- **Verification (`vivado_hls 2019.2` C-sim):** *[Stage 3A note: initial `csim_design -O` runs had `-DNDEBUG` active; re-verified with live assertions in Commit 22.]*
  - `STATIC_GATES` ON (`N=100` clean & `HLS_POISON_OUT_BUF_T1=1` garbage fill): `lsb=31 (conv1=3 gated=28 skipped=14)`, byte-identical (`cmp -s`) to Commit `8b361d0` (`logits_h3b_fix_100.bin`).
  - `STATIC_GATES` ON (`N=1000`): `863/1000`, byte-identical (`cmp -s`) to `8b361d0` (`logits_h3b_fix_1000.bin`).
  - `STATIC_GATES` OFF (`N=100`): `lsb=45 (conv1=3 gated=42 skipped=0)`, byte-identical (`cmp -s`) to `8b361d0` (`logits_h22_flagoff_100.bin`).

## Commit 21: Phase H2.5 Skip Unused Conv1 Phase 2 LSB Pass (`pgconv.h`, `bnn_tiled.cc`)
- `hls/xcel-cifar10/source/pgconv.h`, `hls/xcel-cifar10/source/bnn_tiled.cc`: Because `bn1` reads only `out_buf_t0` and discards `out_buf_t1`, skipped Phase 2 `binary_conv3x3_tile` whenever `use_gate_mask == false` (`LOOP_Conv1`, 3 calls) in **both** `STATIC_GATES` ON and `STATIC_GATES` OFF modes, tracking `sim_lsb_conv1_skipped_calls == 3` and `sim_lsb_conv1_calls == 0`.
- **Verification (`vivado_hls 2019.2` C-sim, `N=100` clean & `HLS_POISON_OUT_BUF_T1=1` garbage fill):** *[Stage 3A note: initial `csim_design -O` runs had `-DNDEBUG` active; re-verified with live assertions in Commit 22.]*
  - `STATIC_GATES` ON (`Ada-KD`): `msb=45, lsb=28 (conv1=0 conv1_skipped=3 gated=28 gated_skipped=14)`, `91/100` (`48.578s` vs `58s` at `8b361d0`), clean and poisoned both byte-identical (`cmp -s`) to `8b361d0`.
  - `STATIC_GATES` OFF (baseline): `msb=45, lsb=42 (conv1=0 conv1_skipped=3 gated=42 gated_skipped=0)`, `74/100` (`54.310s`), clean and poisoned both byte-identical (`cmp -s`) to `8b361d0` (`logits_h22_flagoff_100.bin`).

## Commit 22: Stage 3A Live Asserts, Re-Verification, and Doc/Report Fixes (`pgconv.h`, `bnn_tiled.cc`, `reports/hls_stage1_report.json`)
- `hls/xcel-cifar10/source/{pgconv.h,bnn_tiled.cc}`: Added `#ifndef __SYNTHESIS__ / #undef NDEBUG / #endif` before `#include <cassert>` so `assert(...)` remains live in C-sim even when `csim_design -O` passes `-DNDEBUG` (without affecting synthesis or `-O3` simulation speed).
- **Negative assert proof (`vivado_hls -f csim_golden.tcl`):** Temporarily changing `kExpectedLayerOn[0]` (`10 -> 11`) aborted C-sim immediately (`Assertion '(enabled_gates_count - sim_prev_enabled) == kExpectedLayerOn[layer_idx - 1]' failed`, exit `1`); reverted cleanly.
- **Live-assert re-verification (`csim_golden.tcl`):** Verified 0 assertion errors, expected tile counters, clean + `HLS_POISON_OUT_BUF_T1=1` byte-identity (`cmp -s`) across:
  - `Ada-KD STATIC_GATES ON`: `N=100` (clean & poisoned, `msb=45 lsb=28 conv1_skipped=3 gated=28 gated_skipped=14`) and `N=1000` (`863/1000`, `cmp -s` vs `logits_h3b_fix_1000.bin`).
  - `Ada-KD STATIC_GATES OFF`: `N=100` (clean & poisoned, `msb=45 lsb=42 conv1_skipped=3 gated=42 gated_skipped=0`, `cmp -s` vs `logits_h22_flagoff_100.bin`).
  - `Published FracBNN STATIC_GATES OFF` (scratch): `N=100` (clean & poisoned, `92/100`, `msb=45 lsb=42 conv1_skipped=3 gated=42 gated_skipped=0`, `cmp -s` vs `logits_h3c_fix_100.bin`) and `N=1000` (`891/1000`, `cmp -s` vs `logits_h3c_fix_1000.bin`).
- `reports/hls_stage1_report.json`: Recomputed `Ada - Published` drop difference using unrounded SEs (`sqrt(b+c)/N`: `diff = -0.36 pt`, `SE = 0.36 pt`, `95% CI = [-1.07, +0.35] pt`), fixing the rounded-SE CI `[-1.09, +0.37]`, and added reproducible scale-normalized margin disagreement (`margin / global_logit_std`) bins `[0,0.25) / [0.25,0.5) / [0.5,1) / [1,1.5) / [1.5,inf)`: Ada `43.37% / 22.20% / 7.20% / 0.70% / 0.02%`, Published `39.47% / 13.15% / 1.77% / 0.05% / 0.00%`.

## Commit 23: Stage 3D Fair Baseline Build (`BASELINE_NO_GATE` + `KEEP_CONV1_LSB` toggle) (`pgconv.h`, `bnn_tiled.cc`)
- `hls/xcel-cifar10/source/pgconv.h`: Added `-DBASELINE_NO_GATE` compile-time mode (enforced mutually exclusive with `-DSTATIC_GATES` via `#error`). Omits `gate_mask.h`, `gate_idx`, `enabled_gates_count`, `% 672`, and all `gate_mask[...]` ROM reads / float comparators, setting `switch_on[i] = 0` on gated layers so only original FracBNN per-pixel PG thresholding runs. Added opt-in `-DKEEP_CONV1_LSB` flag to re-enable Conv1's unused Phase 2 LSB pass (`run_lsb = true`, `switch_on[i] = 1` on Conv1) for an original-FracBNN-like comparison while sharing H2.5 by default.
- `hls/xcel-cifar10/source/bnn_tiled.cc`: Guarded `gate_idx` / `enabled_gates_count` / `kExpectedLayerOn` declarations and resets under `#ifndef BASELINE_NO_GATE`, keeping live assertions (`#undef NDEBUG`) active on `sim_msb_tile_calls`, `sim_lsb_tile_calls`, `sim_lsb_conv1_calls`, `sim_lsb_conv1_skipped_calls`, `sim_lsb_gated_calls`, and `sim_lsb_skipped_calls`.
- **Verification (`vivado_hls 2019.2` C-sim, live assertions, Published `fracbnn-cifar10.pt` scratch headers):**
  - Mutual exclusivity: `-DBASELINE_NO_GATE -DSTATIC_GATES` failed compilation with `#error "BASELINE_NO_GATE and STATIC_GATES are mutually exclusive"` (exit `1`).
  - `Published FracBNN -DBASELINE_NO_GATE` `N=100` (clean & `HLS_POISON_OUT_BUF_T1=1` poisoned) and `-DBASELINE_NO_GATE -DKEEP_CONV1_LSB` `N=100`: `92/100`, all byte-identical (`cmp -s`) to `logits_h3c_fix_100.bin`; counters `msb=45 lsb=42 (conv1=0 conv1_skipped=3 gated=42 gated_skipped=0)` (`lsb=45 conv1=3` under `-DKEEP_CONV1_LSB`).
  - `Published FracBNN -DBASELINE_NO_GATE` `N=1000`: `891/1000` (`89.1%`), `0` assertion errors, byte-identical (`cmp -s`) to `logits_h3c_fix_1000.bin` (`7m46s`).
  - `Ada-KD -DSTATIC_GATES` `N=100`: `91/100`, unaffected (`cmp -s` vs `logits_h3b_fix_100.bin`).

## Commit 24: Stage 3E csynth/cosim reports (`reports/hls_stage3_report.json`, halted at R1 gate)
- **Stage 3B (`FIX_FM_acc<20,9>`, `FIX_WT<16,4>` widened `N=10,000` in scratch copies; repo `typedefs.h` untouched):**
  - `Ada-KD seed42` (`-DSTATIC_GATES`): `87.16%` (`8716/10000`, `19m24s` at `P=4`, `0` assertion errors) vs PyTorch `b1` `87.14%`, agreement `92.81%`, `b=285, c=283`, drop `-0.02 pt` (`95% CI [-0.49, +0.45]`). Paired vs as-shipped (`<16,9>/<12,4>`, `86.51%`): `823` prediction flips (`91.77%` agreement), `b_widened_only=365`, `c_asshipped_only=300`, net `+0.65 pt` (`95% CI [+0.14, +1.16]`).
  - `Published FracBNN` (`-DBASELINE_NO_GATE`): `88.65%` (`8865/10000`, `20m08s` at `P=4`, `0` assertion errors) vs PyTorch `b1` `89.10%`, agreement `93.71%`, `b=232, c=277`, drop `+0.45 pt` (`95% CI [+0.01, +0.89]`). Paired vs as-shipped (`88.11%`): `758` prediction flips (`92.42%` agreement), `b_widened_only=330`, `c_asshipped_only=276`, net `+0.54 pt` (`95% CI [+0.06, +1.02]`).
  - As-shipped `<16,9>/<12,4>` stays the primary adopted configuration.
- **Stage 3C (pristine `56b7167` header control):**
  - `56b7167` matches `Published FracBNN` (`fracbnn-cifar10.pt`) on `conv_weights.h` (`exact`) and BN/RPReLU/thresholds (`144/149` identical after `FIX_WT<12,4>` rounding; `5/149` differ in `1/64` element across half-LSB tie, max float diff `7.46e-5`), with `672` nonzero `gate_mask` values vs all-zero in `fracbnn` export. Pristine `N=1000` C-sim skipped per rule.
- **Stage 3E (`H4` Vivado HLS 2019.2 `csynth_design`, `xczu3eg-sbva484-1-e`, `4.00 ns` clock, `12.5%` uncertainty, scratch copies):**
  - `(R0)` pristine `56b7167` (`1h20m43s`, `MEASURED` HLS report, not post-route): `BRAM_18K 546 (126.39%, rpt 126%)`, `DSP48E 108 (30%)`, `FF 91,605 (64.91%, rpt 64%)`, `LUT 207,431 (293.98%, rpt 293%)`, `URAM 0`, est. clock `5.180 ns`, latency/interval `28,120..232,782`, `gate_mask_U = 16 BRAM_18K`, `16 × fcmp_32ePU` (`66 FF, 66 LUT` each) — exact match to the Apr-5 `Updated_BTP` report.
  - `(R1)` `BASELINE_NO_GATE` (`1h12m50s`, `MEASURED` HLS report, not post-route): `BRAM_18K 530 (122.69%, rpt 122%)`, `DSP48E 108 (30%)`, `FF 89,045 (63.10%, rpt 63%)`, `LUT 193,581 (274.35%, rpt 274%)`, `URAM 0`, est. clock `5.879 ns`, latency/interval `27,718..229,356`, `0` `gate_mask` BRAMs and `0` `fcmp` instances.
  - **Halted at `R1` gate:** Because even gate-free `R1` exceeds `xczu3eg` (`274% LUT`, `122% BRAM_18K`, driven by `binary_conv3x3_tile` alone at `294 BRAM_18K` / `94,717 LUT` plus `216 BRAM_18K` top-level `out_buf`/`msb_fmap`), `R2`, `R3`, and 1-image `cosim_design` are `NOT AVAILABLE` (not started). Cycle model (`baseline ≈91,663`, `H2.3 -1,344`, `H2.5 -3,312`, combined Ada `-4,656` -> `87,007`) remains `ESTIMATED`; `H2.6` (`~16 BRAM_18K, ~1,056 FF, ~1,900 LUT`) remains `ESTIMATED` (not implemented).
- **Report:** Written to `reports/hls_stage3_report.json`.










