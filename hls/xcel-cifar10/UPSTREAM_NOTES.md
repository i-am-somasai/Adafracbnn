# Upstream & Generated HLS Files (`hls/xcel-cifar10/`)

This note documents the upstream and legacy/generated files retained inside `hls/xcel-cifar10/` for provenance and `Makefile` build compatibility:

- **`source/bitstream_prepare/FracNet-CIFAR10.tcl`** & **`source/bitstream_prepare/design_1_wrapper.v`**: Upstream Vivado `2019.2.1` Zynq UltraScale+ block-design script and top wrapper (`Makefile` target `vivado_prj` references `bitstream_prepare`).
- **`deploy/FracNet-CIFAR10.py`**: Upstream PYNQ board-deployment Python script for `xczu3eg` / Ultra96.
- **`source/weights_tb.h`**: Generated FP32 testbench parameter/Conv1 weight header referenced only by legacy `source/tb.cc`, `source/csim.tcl`, and `source/Makefile` (`FracNet_T` hardware synthesis uses `source/weights_fracnet_64.h`; golden verification uses `source/tb_golden.cc` and `source/csim_golden.tcl`).
- **Legacy helper scripts/testbenches (`source/extract_weights.py`, `source/generate_weights.py`, `source/tb.cc`, `source/csim.tcl`, `source/vivado_syn.tcl`)**: Retained from the pristine import (`56b7167`); superseded by `scripts/export_hls_data.py`, `source/tb_golden.cc`, `source/csim_golden.tcl`, and clock-constrained Vivado OOC scripts.

> [!NOTE]
> **No board run or bitstream validation:** The physical Ultra96-V2 board flow (`bitstream_prepare/*` and `deploy/FracNet-CIFAR10.py`) was **never run or validated** in this project. No bitstream, board FPS, or board power measurement is claimed anywhere (`NOT AVAILABLE`).
