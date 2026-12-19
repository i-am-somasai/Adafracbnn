## Summary

Describe the change and link any relevant issue or stage report.

## Checklist

- [ ] `pytest -q` passes all CPU tests
- [ ] `python scripts/crosscheck_hardware_results.py` reports `0 UNSOURCED claims`
- [ ] No checkpoints (`.pt`/`.pth`), datasets, logs, or keys (`key`, `key.pub`) are staged
- [ ] `hls/xcel-cifar10/source/typedefs.h` is untouched
- [ ] Any hardware metric added to docs/reports is labelled `MEASURED`, `ESTIMATED`, or `NOT AVAILABLE`
- [ ] `CHANGES.md` and `docs/FILE_GUIDE.md` updated if files or results changed
