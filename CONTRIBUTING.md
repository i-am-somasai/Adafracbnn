# Contributing to Ada-FracBNN

Thank you for your interest in contributing to Ada-FracBNN.

## Setup and Verification

Use Python 3.11 and install the development dependencies in a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Before opening a pull request, run the full local check suite:

```bash
pytest -q
python scripts/crosscheck_hardware_results.py
python -m py_compile model/*.py utils/*.py scripts/*.py *.py
python scripts/make_readme_figures.py
```

## Project Rules

1. **Strict model loading:** Always load checkpoints with `strict=True`. Never fall back silently to random weights.
2. **Evidence labelling:** Every hardware figure added to documentation or reports must be tagged `MEASURED`, `ESTIMATED`, or `NOT AVAILABLE`, with no claims of physical FPGA board execution unless verified on hardware.
3. **Frozen hardware baselines:** Keep `hls/xcel-cifar10/source/typedefs.h` unchanged (`FIX_FM_acc<16,9>`, `FIX_WT<12,4>`) and keep any new RTL optimization behind a default-OFF compile macro so the baseline build remains bit-identical.
4. **No large binaries or secrets:** Never commit `.pt`/`.pth`/`.bin`/`.zip`/`.log` artifacts, dataset tarballs, private keys (`key`, `key.pub`), or machine-specific local paths.
5. **Reproducible reports:** Update `CHANGES.md` and `docs/FILE_GUIDE.md` when adding or modifying scripts, reports, or documentation.

## Reporting Bugs or Replications

Use the GitHub issue templates for bug reports and hardware/training replication logs. Include commit hashes, exact CLI flags, and tool versions (Python/PyTorch or Vivado HLS).
