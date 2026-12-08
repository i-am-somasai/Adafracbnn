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


