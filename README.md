# Ada-FracBNN (CIFAR-10)

Self-contained repository for training the remaining **Ada-FracBNN** ResNet-20 models on CIFAR-10:
1. Full-precision ResNet-20 teacher (`teacher`)
2. Adaptive PG student without distillation (`adaptive-pg`)
3. Adaptive PG student with Knowledge Distillation (`adaptive-pg-kd`)

## Upstream Attribution & License
- Upstream code lineage: `yz2499/FracBNN` -> `unworld11/endingengineering@f8b613c` (`main` branch).
- Licensed under the BSD 3-Clause License — see [LICENSE](LICENSE).
- See [CHANGES.md](CHANGES.md) for every change relative to Commit 1 (`unworld11/endingengineering@f8b613c`).

## Kaggle Step-by-Step Instructions

### 1. Notebook Settings (Required)
Before running `kaggle_run.ipynb`:
- **Accelerator**: **GPU** (`Tesla P100` or `T4`) — full 250-epoch scripts refuse to run on CPU unless `--allow_cpu` is passed.
- **Internet**: **On** — required to clone the repository, install pinned packages (`torch==2.2.0`, `torchvision==0.17.0`, `numpy==1.26.4`), and download CIFAR-10.
- **Execution mode**: Use **Save Version -> Save & Run All (Commit)** for long 250-epoch runs (`teacher`, `adaptive`, `kd`) so the session does not time out if your browser disconnects.

### 2. Recommended Run Order & Expected Runtime
Run stages in this order (each ~2–3 hours for 250 epochs on Kaggle P100/T4):
1. **`STAGE = "tests"`** (~1 min): Verifies environment, runs `pytest` unit tests.
2. **`STAGE = "teacher"`** (~2–3 hours): Trains full-precision ResNet-20 teacher (SGD `lr=0.1`, MultiStepLR `[100, 150, 200]`, 250 epochs) and saves final-epoch weights `model_teacher.pt`.
3. **`STAGE = "smoke"`** (~10 min): Runs a 15-epoch `adaptive-pg` smoke test (`--seed 42`) and prints `GATE CHECK: PASS` or `GATE CHECK: FAIL` with gate-logit stats.
4. **`STAGE = "adaptive"`** (~2–3 hours): Trains `adaptive-pg` for 250 epochs (Adam `lr=1e-3`, linear decay, `wd=1e-5`, `gate_lr=0.02` with `wd=0`, global STE budget loss `sw=1.0`, tempered entropy `ew=0.05`, raw `[0,1]` inputs).
5. **`STAGE = "kd"`** (~2–3 hours): Runs a 1-epoch `--max_batches 20` pre-flight check with the real teacher, then trains `adaptive-pg-kd` for 250 epochs.

### 3. Passing the Teacher Checkpoint to `STAGE = "kd"`
1. After `STAGE = "teacher"` completes, open the committed Kaggle notebook's **Output** tab and click **New Dataset** (or download `adafracbnn_outputs_teacher.zip` and upload it as a Kaggle Dataset).
2. In your `STAGE = "kd"` Kaggle session, click **Add Input -> Datasets** and attach that teacher output dataset (mounted under `/kaggle/input/...`).
3. Leave `TEACHER_PATH = ""` in the parameter cell to auto-discover `model_teacher*.pt` (fails loudly if 0 or >1 matches exist), or set `TEACHER_PATH = "/kaggle/input/.../model_teacher.pt"` explicitly.

### 4. Using a Private Repository (Optional)
If you make `Adafracbnn` private on GitHub, store a read-only GitHub Personal Access Token in **Kaggle Add-ons -> Secrets** (e.g. label `GITHUB_TOKEN`) and update `REPO_URL` in cell 1 at runtime using `UserSecretsClient().get_secret("GITHUB_TOKEN")`. Never commit tokens into code or notebooks.

### 5. Outputs & Gate Check
Each stage writes into `results/` and archives everything into `adafracbnn_outputs_<STAGE>.zip`:
- `results_<stage>.json`: Final-epoch test accuracy (`final_test_accuracy`), reference best-epoch accuracy (`best_test_accuracy_ref`), actual evaluated count (`n_eval_images`), update sparsity, per-layer and overall 2-bit fraction, gate-logit stats (`mean`/`std`/`min`/`max`), undecided fraction (`|sigmoid(z/T)-0.5| < 0.1`), `effective_bits`, `off_16ch_tiles` out of 42, `seed`, `args`, `commit_hash`, `gpu_name`, `torch_version`.
- `model_<stage>.pt`: Final-epoch model weights.
- `states_<stage>.pt`: Resumable training checkpoint saved every 10 epochs (`epoch`, `model_state_dict`, `optimizer`, `scheduler`, `best_acc`).
- `<stage>.log`: Full console log teed to disk.
- `GATE CHECK`: `PASS` means overall 2-bit fraction is within `0.15 +/- 0.05` AND undecided gates `< 5%`.

### 6. Fallback Budget Finalization (Only If `GATE CHECK: FAIL`)
If a 250-epoch run finishes with `GATE CHECK: FAIL`, run the fallback script on its saved checkpoint (takes ~20 min on GPU for 30 epochs):
```bash
python scripts/finalize_budget.py \
  --checkpoint results/model_adaptive-pg.pt \
  --target_sparsity 0.15 \
  --epochs 30 \
  --seed 42 \
  --out_dir results
# Add --teacher_path /path/to/model_teacher.pt for adaptive-pg-kd
```

## Hardware Results
- **Scope:** Vivado HLS `2019.2` C-simulation (`N=10,000`), synthesis, `1`-image `xsim` C/RTL co-simulation, and Vivado out-of-context (OOC) place-and-route on `xczu3eg-sbva484-1-e` (Ultra96-V2). Physical board runs, bitstreams, and power measurements are `NOT AVAILABLE`.
- **Shared-datapath optimizations (`R1k -> R1f`):** `MEASURED` `1.590x` cycle reduction (`97,468 -> 61,292` cycles, `-37.12%`, `245.17 us` at `4.000 ns`) across `1`-image cosim and post-route OOC (`WNS +0.064 ns` at `4.000 ns`; meets `3.700 ns` at `WNS +0.021 ns`).
- **Channel gating (`R1f -> R2f`):** `MEASURED` `-3.64%` cycles (`61,292 -> 59,060`) and `-16` `PROVEN` tile DSPs (`-18` total, `126 -> 108`), but fails `250 MHz` OOC by `42 ps` (`WNS -0.042 ns`, `+1,731` LUT) and is `~5–8%` (`+5.27%` to `+7.63%`) slower in wall-clock at own best clocks (`238.72–244.09 us` vs `226.78 us`).
- **Gating ceiling (`ESTIMATED`):** Skipping all `42` gated LSB passes would save at most `24.5%` of `R1f` cycles (`15,008` of `61,292`); Layer 1 holds `44.1%` of that pool (`6,624` cycles) while trained `Ada-KD seed42` keeps Layer 1 `37.5%–62.5%` ON (`14` off tiles all in Layer 3).
- **Details & reproduction:** See [reports/HARDWARE_RESULTS.md](reports/HARDWARE_RESULTS.md) and [hls/REPRODUCE.md](hls/REPRODUCE.md).
