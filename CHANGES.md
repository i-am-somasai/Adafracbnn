# Changelog vs. Commit 1

All changes relative to Commit 1 (`unworld11/endingengineering@f8b613c`).

## Commit 2: Reproducibility (`--seed`), Smoke Batch Cap (`--max_batches`), and CI
- `utils/utils.py`: Added `set_seed(seed)` (seeds Python `random`, `numpy`, `torch` CPU/CUDA, and enables deterministic cuDNN) and `seed_worker(worker_id)` for reproducible `DataLoader` workers.
- `cifar10.py`: Added `--seed` and `--max_batches` CLI flags; applied `util.set_seed(args.seed)` at the start of `main()`, seeded `trainloader` generator/workers when `--seed` is set, clamped `num_gpus = max(1, torch.cuda.device_count())` in `generate_model` so CPU execution does not divide by zero, capped train/eval loops with `--max_batches`, and printed per-epoch summary `Train Loss` / `Train Acc`.
- `train_teacher.py`: Added `--seed` and `--max_batches` CLI flags, DataLoader seeding, `--max_batches` loop caps, and per-epoch summary print to match `cifar10.py`.
- `.github/workflows/ci.yml`, `requirements.txt`, `.gitignore`, `tests/`: Added CPU CI (required `torch==2.2.0`, informational latest CPU torch) and reproducibility tests.
