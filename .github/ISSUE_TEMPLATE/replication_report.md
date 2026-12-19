---
name: Replication report
about: Share training or Vivado HLS / P&R replication measurements
title: "[Replication] "
labels: replication
assignees: ''
---

**Scope**
Which stage or model are you replicating? (e.g., Teacher, Ada-KD, Tile Freeze `t=0.45`, HLS C-sim 10k, Vivado OOC P&R at 3.500 ns)

**Measurements**
Label every value explicitly as `MEASURED`, `ESTIMATED`, or `NOT AVAILABLE`.

- Commit hash:
- Seed(s):
- PyTorch 10,000-image accuracy (`MEASURED`):
- HLS C-sim 10,000-image accuracy & paired drop (`MEASURED` / `N/A`):
- RTL co-sim cycles (`MEASURED` / `N/A`):
- Post-route OOC WNS / TNS / LUT / FF / BRAM / DSP (`MEASURED` / `N/A`):

**Environment & Notes**
- GPU / Kaggle runtime or Vivado 2019.2 setup:
- Any deviations from `hls/REPRODUCE.md` or `README.md`:
