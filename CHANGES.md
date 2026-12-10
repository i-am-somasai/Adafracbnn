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
- **Numerical-fragility finding (`QuantSign` step sensitivity):** `QuantSign(bits=2)` has `2/3` jump discontinuities at `{-2/3, 0, +2/3}`. Even within PyTorch itself, `batch=1` vs `batch=100` float32 accumulation differs by `> 1e-5` on `4/100` images (`[4, 6, 36, 83]`, `0/100` top-1 flips) and `22/1000` images (`0/1000` top-1 flips, both `87.20%`). On `N=100`, NumPy matches `pt_b100` on `#4`/`#6` and `pt_b1` on `#36`/`#83` to `<= 5.72e-6`. At `N=1000`, `verify_exported_hls_data(..., tol=1e-5)` fails on 1 linear-layer ULP (`1.144e-5`) and 9 additional `QuantSign`-boundary images (`999/1000` top-1 agreement). Because HLS `layer.h` / `typedefs.h` uses fixed-point `ap_fixed<16,9>` (`FIX_FM_acc`, LSB `2^-7`) and `ap_fixed<12,4>` (`FIX_WT`, LSB `2^-8`), H3 will evaluate 100% top-1 agreement and apply the logit tolerance only to non-fragile images, reporting fragile images separately.








