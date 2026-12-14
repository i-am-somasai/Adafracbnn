# Hardware Build & Verification Reproduction Guide (`FracNet_T`)

All synthesis, co-simulation, and place-and-route runs must be executed in an external **scratch directory** (`$SCRATCH_DIR`) outside the Git repository, leaving repository headers (`hls/xcel-cifar10/source/typedefs.h` = `FIX_FM_acc<16,9>`, `FIX_WT<12,4>`) and original sources untouched.

## 1. Environment Setup

- **Tools:** Vivado HLS `2019.2` and Vivado `2019.2`, target device `xczu3eg-sbva484-1-e`.
- **Environment variables:**
  ```bash
  source "$VIVADO_ROOT/settings64.sh"
  # Required for Vivado HLS / xelab compatibility on newer Linux hosts:
  export LD_LIBRARY_PATH="$VIVADO_ROOT/lnx64/tools/gdb_v7_2:$VIVADO_ROOT/lib/lnx64.o/SuSE:${LD_LIBRARY_PATH:-}"
  ```
- **Golden vectors & exported headers (gitignored outputs of `scripts/export_hls_data.py`):**
  - **Ada-KD (`seed42`):** weights/gates in `hls/xcel-cifar10/source/{weights_fracnet_64.h,conv_weights.h,gate_mask.cc}`; golden inputs/logits under `$REPO_ROOT/results/hls_export/golden/`.
  - **Published FracBNN (`fracbnn-cifar10.pt`):** weights/zero-gates under `$REPO_ROOT/results/hls_export_fracbnn/source/`; golden inputs/logits under `$REPO_ROOT/results/hls_export_fracbnn/golden/`.

---

## 2. Headline Build Matrix & Compile Flags

| Row | Model / Weights | `CFLAGS` (`extra_cflags`) | Purpose |
| :--- | :--- | :--- | :--- |
| **`R1k`** *(official-equiv)* | Published FracBNN | `-DBASELINE_NO_GATE -DKEEP_CONV1_LSB` | Closest baseline to official FracBNN (no gate logic, keeps Conv1 LSB pass) |
| **`R1f`** *(Baseline + 3 OPTs)* | Published FracBNN | `-DBASELINE_NO_GATE -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL` | Fair baseline with all shared-datapath optimizations (`H2.5` + 3 OPTs) |
| **`R2f`** *(Ada + 3 OPTs)* | Ada-KD `seed42` | `-DSTATIC_GATES -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL` | Primary gated Ada-FracBNN design (`H2.3` + `H2.5` + 3 OPTs) |

Optional / negative experiment flags:
- `-DMEM_OPT`: maps `conv_weight_all` (`144 × 45 × 64` ROMs) to `ROM_1P_LUTRAM`.
- `-DOPT_MSB_REG`: adds `#pragma HLS RESOURCE variable=msb_fmap core=RAM_2P_BRAM latency=2`.
- `-DOPT_SHADOW_CHECK`: simulation-only cross-check inside `layer.h` (`#ifndef __SYNTHESIS__`).

---

## 3. Scratch Directory Setup

```bash
export SCRATCH_DIR="/tmp/hls_scratch/$ROW"   # any directory outside $REPO_ROOT
rm -rf "$SCRATCH_DIR" && mkdir -p "$SCRATCH_DIR/reports" "$SCRATCH_DIR/rtl"
cp "$REPO_ROOT/hls/xcel-cifar10/source/"*.cc "$REPO_ROOT/hls/xcel-cifar10/source/"*.h "$SCRATCH_DIR/"

# For Published FracBNN rows (R1k, R1f), overwrite with the Published export:
cp "$REPO_ROOT/results/hls_export_fracbnn/source/"{weights_fracnet_64.h,conv_weights.h,gate_mask.cc} "$SCRATCH_DIR/"
```

---

## 4. C-Simulation Regression & Reference Verification

Using `$REPO_ROOT/hls/xcel-cifar10/source/csim_golden.tcl` in a scratch copy (with `HLS_CFLAGS` and `TB_ARGV` exported):

```bash
cd "$SCRATCH_DIR"
cp "$REPO_ROOT/hls/xcel-cifar10/source/csim_golden.tcl" .

# N=100 regression example (Ada R2f):
export HLS_CFLAGS="$CFLAGS"
export TB_ARGV="$REPO_ROOT/results/hls_export/golden 100 $SCRATCH_DIR/logits_100.bin"
vivado_hls -f csim_golden.tcl
cmp -s "$SCRATCH_DIR/logits_100.bin" "$REPO_ROOT/results/hls_csim/logits_3a_ada_on_100.bin"

# N=100 regression example (Published R1k / R1f):
export TB_ARGV="$REPO_ROOT/results/hls_export_fracbnn/golden 100 $SCRATCH_DIR/logits_100.bin"
vivado_hls -f csim_golden.tcl
cmp -s "$SCRATCH_DIR/logits_100.bin" "$REPO_ROOT/results/hls_csim/logits_3d_base_100.bin"
```

For `N=10,000` byte-identity verification (e.g., `10` chunks of `1,000` concatenated into `logits_10k.bin`):
- **Ada (`R2f`):** `cmp -s logits_10k.bin "$REPO_ROOT/results/hls_csim/logits_h3b_fix_10000.bin"`
- **Published (`R1f` / `R1k`):** `cmp -s logits_10k.bin "$REPO_ROOT/results/hls_csim/logits_h3c_fix_10000.bin"`

---

## 5. HLS Synthesis (`csynth_design`)

Create `$SCRATCH_DIR/syn_csynth.tcl` and run `vivado_hls -f syn_csynth.tcl`:

```tcl
open_project bnn.prj
set_top FracNet_T
set extra_cflags "$::env(CFLAGS)"
add_files weights_fracnet_64.h
add_files typedefs.h
add_files pgconv.h
add_files layer.h
add_files dimension_def.h
add_files conv_weights.h
add_files gate_mask.h
add_files gate_mask.cc -cflags $extra_cflags
add_files bnn_tiled.cc -cflags $extra_cflags
add_files bnn.h
open_solution "solution1"
set_part {xczu3eg-sbva484-1-e}
create_clock -period 4 -name default
config_sdx -target none
config_export -format ip_catalog -rtl verilog -vivado_optimization_level 2 -vivado_phys_opt place -vivado_report_level 0
set_clock_uncertainty 12.5%
csynth_design
exit
```

Outputs are written under `$SCRATCH_DIR/bnn.prj/solution1/syn/report/` and RTL under `syn/verilog/`.

---

## 6. One-Image `xsim` Co-Simulation (`cosim_design`)

1. Copy `$SCRATCH_DIR` to `$COSIM_DIR` and inject `-D__gmp_const=const` into the `cflags` attributes of `bnn_tiled.cc` and `gate_mask.cc` inside `$COSIM_DIR/bnn.prj/vivado_hls.app` (required on modern host GMP/MPFR headers during `autowrap` C-compilation).
2. Create `$COSIM_DIR/cosim.tcl`:
   ```tcl
   open_project bnn.prj
   set_top FracNet_T
   set extra_cflags "-Wno-unknown-pragmas -O3 $::env(CFLAGS) -D__gmp_const=const"
   add_files -tb tb_golden.cc -cflags $extra_cflags -csimflags $extra_cflags
   open_solution "solution1"
   cosim_design -O -ldflags "-B/usr/bin" -rtl verilog -tool xsim -argv "$::env(GOLDEN_DIR) 1 $SCRATCH_DIR/cosim_img0.bin"
   exit
   ```
3. Run `vivado_hls -f cosim.tcl`:
   - **Baseline (`R1k`, `R1f`):** stock `cosim_design` completes with `Verilog Pass` in `FracNet_T_cosim.rpt`.
   - **Ada (`R2f`) — manual `xelab --O0` workaround:** stock `xelab` (default optimization) segfaults in `Pass Through NonSizing Optimizer` while elaborating mixed Verilog + `FracNet_T_ap_fcmp_0_no_dsp_32.vhd`. Complete co-simulation on the **unmodified RTL** generated by `cosim_design` as follows (label results `MEASURED (manual xelab --O0 workaround)`):
     ```bash
     cd "$COSIM_DIR/bnn.prj/solution1/sim/verilog"
     unset LIBRARY_PATH
     ulimit -s unlimited
     xelab --O0 xil_defaultlib.apatb_FracNet_T_top glbl -prj FracNet_T.prj \
       -L smartconnect_v1_0 -L axi_protocol_checker_v1_1_12 -L axi_protocol_checker_v1_1_13 \
       -L axis_protocol_checker_v1_1_11 -L axis_protocol_checker_v1_1_12 \
       -L xil_defaultlib -L unisims_ver -L xpm \
       --initfile "$VIVADO_ROOT/data/xsim/ip/xsim_ip.ini" \
       --lib "ieee_proposed=./ieee_proposed" -s FracNet_T
     xsim --noieeewarnings FracNet_T -tclbatch FracNet_T.tcl
     cd "$COSIM_DIR/bnn.prj/solution1/sim/wrapc_pc"
     ./cosim.pc.exe "$GOLDEN_DIR" 1 "$SCRATCH_DIR/cosim_img0.bin"
     # Latency cycles reported in ../verilog/FracNet_T.result.lat.rb
     ```
4. **Byte-identity check (`idx=0` RTL logits vs C-sim image `0`):**
   - `sha256sum "$SCRATCH_DIR/cosim_img0.bin"` must match:
     - **Published (`R1k`, `R1f`):** `28433d784cef3ce7ac65ed4a8d37f4eaa46fb7ed0fed12bc86586715829ada9c`
     - **Ada (`R2f`):** `232f4ebccaafa9c459ae171c9821abdba797030a3812f134464b5ce827ff8a82`

---

## 7. Vivado Out-of-Context Post-Synthesis & Place-and-Route

### A. Out-of-Context Synthesis (`synth.tcl`)
Copy `bnn.prj/solution1/syn/verilog/*` into `$SCRATCH_DIR/rtl/` and write `clock.xdc`:
```tcl
create_clock -period 4.000 -name ap_clk [get_ports ap_clk]
```
Run `vivado -mode batch -source synth.tcl` in `$SCRATCH_DIR/rtl/`:
```tcl
set part xczu3eg-sbva484-1-e
set_part $part
set_property top FracNet_T [current_fileset]
foreach f [glob -nocomplain "./*_ip.tcl"] { source $f }
foreach f [glob -nocomplain "./*.v"] { read_verilog $f }
read_xdc ./clock.xdc
synth_design -top FracNet_T -part $part -mode out_of_context
write_checkpoint -force ../reports/post_synth.dcp
report_utilization -file ../reports/utilization.rpt
report_utilization -hierarchical -file ../reports/utilization_hier.rpt
report_timing_summary -file ../reports/timing.rpt
exit
```

### B. Out-of-Context Place-and-Route (`pnr.tcl`)
From `post_synth.dcp`, run **one Vivado job at a time** (peak RSS reaches `~4.0 GiB` in P&R, `~6.2 GiB` in `synth_design`):
```tcl
open_checkpoint ../reports/post_synth.dcp
# Optional 3.700 ns Fmax sweep (Stage 7C):
# create_clock -period 3.700 -name ap_clk [get_ports ap_clk]
# report_clocks -file ./reports/clocks.rpt
opt_design
place_design
phys_opt_design
route_design
report_utilization -file ./reports/utilization_route.rpt
report_utilization -hierarchical -file ./reports/utilization_hier_route.rpt
report_timing_summary -max_paths 5 -file ./reports/timing_route.rpt
report_route_status -file ./reports/route_status.rpt
report_design_analysis -congestion -file ./reports/congestion_route.rpt
exit
```
For the `Stage 7B` Explore attempt on `R2f`: substitute `place_design -directive Explore`, `phys_opt_design -directive AggressiveExplore`, `route_design -directive Explore`, and optional post-route `phys_opt_design -directive Explore`.
