# Ada-FracBNN Hardware Evaluation Results (Close-Out)

## 1. Scope and Honesty Statement

- **Scope:** HLS C-simulation (`N=10,000`), Vivado HLS `2019.2` synthesis (`csynth`), `1`-image `xsim` C/RTL co-simulation, Vivado `2019.2` out-of-context (OOC) RTL synthesis (`synth_design`), and Vivado OOC place-and-route (`opt_design -> place_design -> phys_opt_design -> route_design`) on device **`xczu3eg-sbva484-1-e`** (Ultra96-V2).
- **No Physical Board / No Shell:** All post-synthesis and post-route metrics are **out-of-context (OOC)** without AXI interconnect or Zynq PS shell logic. No bitstream, board run, or power measurement exists.
- **Data Labels:**
  - **`MEASURED`**: Directly observed in C-sim outputs, `1`-image RTL co-simulation (`idx=0`, Verilog RTL), or Vivado utilization/timing reports.
  - **`ESTIMATED`**: Derived by calculation (`throughput = 1 / (cycles × period)` from single-image latency; macro cycle splits from standalone function-level `csynth`; tool-limited Fmax `= 1000 / (period - WNS)` on failing runs).
  - **`NOT AVAILABLE`**: Physical Ultra96-V2 measurements, board power, full-shell P&R, widened-type synthesis (`R3`), and `N=10,000` RTL co-simulation.
- **Model & Export Baseline:** `Ada-KD seed42` (`model_adaptive-pg-kd_seed42.pt`, `87.16%` PyTorch batch-100 / `87.14%` batch-1 on `10,000` images, `672` gates over `18` gated convolutions with `106` ON / `14` of `42` `16`-channel tiles completely OFF) vs `Published FracBNN` (`fracbnn-cifar10.pt`, `89.09%` batch-100 / `89.10%` batch-1 on `10,000` images). Sources: [`reports/eval_full_test.json`](eval_full_test.json), [`reports/hls_golden_manifest.json`](hls_golden_manifest.json), [`reports/hls_stage1_report.json`](hls_stage1_report.json).

---

## 2. Accuracy (`MEASURED`, C-Sim `N=10,000`, Bit-Accurate Fixed-Point Model)

The primary adopted hardware type configuration matches the official FracBNN `typedefs.h`: **`FIX_FM_acc<16,9>` / `FIX_WT<12,4>`** (`hls/xcel-cifar10/source/typedefs.h`, unchanged from pristine `56b7167`). Widened types (`FIX_FM_acc<20,9>`, `FIX_WT<16,4>`) were tested only in scratch C-sim to quantify quantization sensitivity (`drop = (c - b) / N`, `SE = sqrt(b + c) / N`, paired 95% CI).

| Model / Build | Types | `STATIC_GATES` | PyTorch (`b1` / `b100`, `10k`) | HLS C-Sim `Acc` (`correct/10,000`) | Top-1 Agree vs `b1` | Paired `b` (HLS only) / `c` (PT only) vs `b1` | Drop vs `b1` (`pt`) [95% CI] | Source |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: | :--- |
| **`Ada-KD seed42`** *(primary)* | `FIX_FM_acc<16,9>`, `FIX_WT<12,4>` | ON | `87.14%` / `87.16%` | **`86.51%`** (`8651`) | `91.53%` (`9153`) | `320` / `383` | **`0.63`** `[0.11, 1.15]` | [`reports/hls_stage1_report.json`](hls_stage1_report.json), [`reports/hls_stage3_report.json`](hls_stage3_report.json) |
| **`Published FracBNN`** *(baseline)* | `FIX_FM_acc<16,9>`, `FIX_WT<12,4>` | OFF (`BASELINE_NO_GATE`) | `89.10%` / `89.09%` | **`88.11%`** (`8811`) | `92.45%` (`9245`) | `261` / `360` | **`0.99`** `[0.50, 1.48]` | [`reports/hls_stage1_report.json`](hls_stage1_report.json), [`reports/hls_stage3_report.json`](hls_stage3_report.json) |
| **`Ada-KD seed42`** *(widened scratch)* | `FIX_FM_acc<20,9>`, `FIX_WT<16,4>` | ON | `87.14%` / `87.16%` | **`87.16%`** (`8716`) | `92.81%` (`9281`) | `285` / `283` | **`-0.02`** `[-0.49, 0.45]` | [`reports/hls_stage3_report.json`](hls_stage3_report.json) |
| **`Published FracBNN`** *(widened scratch)* | `FIX_FM_acc<20,9>`, `FIX_WT<16,4>` | OFF (`BASELINE_NO_GATE`) | `89.10%` / `89.09%` | **`88.65%`** (`8865`) | `93.71%` (`9371`) | `232` / `277` | **`0.45`** `[0.01, 0.89]` | [`reports/hls_stage3_report.json`](hls_stage3_report.json) |

- **Difference of drops (as-shipped, `Ada - Published`):** `-0.36 pt` (`SE = sqrt(0.2651^2 + 0.2492^2) = 0.3639 pt`, 95% CI **`[-1.07, +0.35]`** — CIs overlap, no evidence of a difference in fixed-point sensitivity between Ada and Published; source: [`reports/hls_stage1_report.json`](hls_stage1_report.json)).
- **Paired widened vs as-shipped (same `10,000` images, scratch):** `Ada` gains `+0.65 pt` (`823` flips, `b=365`, `c=300`, 95% CI `[0.14, 1.16]`); `Published` gains `+0.54 pt` (`758` flips, `b=330`, `c=276`, 95% CI `[0.06, 1.02]`).
- **Original semantics (`STATIC_GATES OFF` + Ada-KD weights, `N=1,000`):** `74.4%` (`744/1000`, drop `12.80 pt`, 95% CI `[10.00, 15.60]`, `38`/`166`) because the fallback threshold test in `pgconv.h:126` misfires against an Ada checkpoint whose thresholds were never trained for pixel fallback (`reports/hls_stage1_report.json`).

---

## 3. Cycle Results (`MEASURED`, `1`-Image RTL Co-Simulation, `idx=0`)

Every row below produces logits byte-identical (`cmp -s`) to the Stage 1/3 C-sim reference image `0` (`sha256 28433d784cef3ce7ac65ed4a8d37f4eaa46fb7ed0fed12bc86586715829ada9c` for Published Baseline; `232f4ebccaafa9c459ae171c9821abdba797030a3812f134464b5ce827ff8a82` for Ada-KD). Note: `R2`/`R2f`/`R2f_memopt`/`R2f_reg` used the manual `xelab --O0 + xsim + cosim.pc.exe` flow on unmodified RTL because stock `xelab` segfaulted on `FracNet_T_ap_fcmp_0_no_dsp_32.vhd`.

| Row | Description / Flags | Weights | Cosim Flow | `MEASURED` Cycles | Delta vs Previous Step | Source |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **`R1k`** *(official-equiv)* | `-DBASELINE_NO_GATE -DKEEP_CONV1_LSB` *(no OPTs, keeps Conv1 LSB)* | Published | Stock `xsim` (`Verilog Pass`) | **`97,468`** | — *(baseline reference)* | [`reports/hls_stage5_report.json`](hls_stage5_report.json) |
| **`R1`** *(H2.5 baseline)* | `-DBASELINE_NO_GATE` *(H2.5 skips `3` unused Conv1 LSB calls)* | Published | Stock `xsim` (`Verilog Pass`) | **`94,156`** | **`-3,312`** vs `R1k` (`-3.40%`, `3 × 1,104` cycles) | [`reports/hls_stage4_report.json`](hls_stage4_report.json) |
| **`R2`** *(H2.3 + H2.5 Ada)* | `-DSTATIC_GATES` *(no Stage-5 OPTs)* | Ada-KD | Manual `xelab --O0` | **`91,916`** | **`-2,240`** vs `R1` (`-2.38%`: `2,176` skipped tiles + `146` depth + `1` `bn1` - `83` FSM) | [`reports/hls_stage4_report.json`](hls_stage4_report.json), [`reports/hls_stage5_report.json`](hls_stage5_report.json) |
| **`R1f`** *(Baseline + 3 OPTs)* | `-DBASELINE_NO_GATE -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL` | Published | Stock `xsim` (`Verilog Pass`) | **`61,292`** | **`-32,864`** vs `R1` (`-34.90%`); **`-36,176`** vs `R1k` (`-37.12%`) | [`reports/hls_stage5_report.json`](hls_stage5_report.json) |
| **`R2f`** *(Ada + 3 OPTs)* | `-DSTATIC_GATES -DOPT_QPACK -DOPT_GETIMG -DOPT_AVGPOOL` | Ada-KD | Manual `xelab --O0` | **`59,060`** | **`-2,232`** vs `R1f` (`-3.64%`); **`-38,408`** vs `R1k` (`-39.41%` cycles) | [`reports/hls_stage5_report.json`](hls_stage5_report.json) |
| **`R1f_memopt`** *(optional)* | `R1f` + `-DMEM_OPT` (`ROM_1P_LUTRAM`) | Published | Stock `xsim` (`Verilog Pass`) | **`61,292`** | **`+0`** vs `R1f` | [`reports/hls_stage6_report.json`](hls_stage6_report.json) |
| **`R2f_memopt`** *(optional)* | `R2f` + `-DMEM_OPT` (`ROM_1P_LUTRAM`) | Ada-KD | Manual `xelab --O0` | **`59,060`** | **`+0`** vs `R2f` | [`reports/hls_stage6_report.json`](hls_stage6_report.json) |
| **`R1f_reg`** *(neg/neutral exp)* | `R1f` + `-DOPT_MSB_REG` (`RAM_2P_BRAM latency=2`) | Published | Stock `xsim` (`Verilog Pass`) | **`61,292`** | **`+0`** vs `R1f` | [`reports/hls_stage7_report.json`](hls_stage7_report.json) |
| **`R2f_reg`** *(neg/neutral exp)* | `R2f` + `-DOPT_MSB_REG` (`RAM_2P_BRAM latency=2`) | Ada-KD | Manual `xelab --O0` | **`59,060`** | **`+0`** vs `R2f` | [`reports/hls_stage7_report.json`](hls_stage7_report.json) |

- **Per-macro cycle split (`R1 -> R1f`, source: [`reports/hls_stage5_report.json`](hls_stage5_report.json)):**
  - `-DOPT_QPACK` (4-tile parallel `II=1` pack): **`27,072` cycles `ESTIMATED`** *(from function-level `csynth`: `7×3,072 + 6×768 + 5×192`)*.
  - `-DOPT_GETIMG` (single `3,072`-word burst, **`ideal AXI in cosim`**): **`3,941` cycles `ESTIMATED`** *(from function-level `csynth`: `7,014 -> 3,073`)*.
  - `-DOPT_AVGPOOL` (single-pass `avgpool_concat`): **`1,280` cycles `ESTIMATED`** *(from function-level `csynth`)*.
  - Sum of `ESTIMATED` function-level savings = `32,293` vs `32,864` `MEASURED` (`R1 -> R1f`), leaving **`571` cycles** unattributed top-FSM/handshake overlap residual.
- **Gating (`H2.3`) skipped tiles (`source: reports/hls_stage4_report.json, reports/hls_stage5_report.json`):** Skips `14` of `42` gated LSB calls (`4` in `layer3.0.conv1` with `H_fmap_in=16` at `304` cycles each + `10` in later Stage-3 layers at `96` cycles each = **`2,176` cycles**; supersedes the initial uniform `14 × 96 = 1,344` estimate).

### 3B. Upper Bound of Cycle Savings from Gating (`ESTIMATED` from the Tile Cost Model)
*Sources: tile per-call costs (`1,104` / `304` / `96`) and `R1` tile subtotal (`33,328`) from [`reports/hls_stage5_report.json`](hls_stage5_report.json); `R1f` cosim total (`61,292`) from [`reports/hls_stage5_report.json`](hls_stage5_report.json); trained layer-wise 2-bit fractions from [`reports/eval_full_test.json`](eval_full_test.json).*

- **Tile call cost (`R1` / `csynth` / `cosim`):** `1,104` cycles at `H_fmap = 32`, `304` cycles at `H_fmap = 16`, and `96` cycles at `H_fmap = 8`.
- **Gated LSB-pass cycle pool (`ESTIMATED`, `42` tiles across `18` gated convolutions):**
  - **Layer 1** (`6 × 1` tile at `H=32`): `6 × 1,104 = 6,624` cycles (**`44.1%`** of the LSB pool).
  - **Layer 2** (`2` downsample tiles at `H=32` + `10` tiles at `H=16`): `2 × 1,104 + 10 × 304 = 5,248` cycles (`35.0%` of the pool).
  - **Layer 3** (`4` downsample tiles at `H=16` + `20` tiles at `H=8`): `4 × 304 + 20 × 96 = 3,136` cycles (`20.9%` of the pool).
  - **Total gated LSB-pass pool:** `6,624 + 5,248 + 3,136 =` **`15,008` cycles**.
- **Model check against `5A` profile:** `2 × 15,008` (`42` MSB + `42` LSB gated calls) `+ 3 × 1,104` (`3` Conv1 MSB calls) `=` **`33,328` cycles**, reproducing the `MEASURED`/`5A`-profile `binary_conv3x3_tile` total of `R1` (`87` calls) identically.
- **`ESTIMATED` upper bounds (not achievable results without accuracy loss):**
  - Skipping **every** gated LSB pass (`42/42` tiles) would save at most **`15,008` cycles = `24.5%`** (`24.49%`) of `R1f`'s `61,292` cycles.
  - The current `14` skipped tiles (all in layer 3) save `2,176` cycles `=` **`14.5%`** (`14.50%`) of the `15,008`-cycle LSB pool `=` **`3.55%`** of `R1f`'s `61,292` cycles (`3.64%` / `2,232` cycles including `R1f -> R2f` depth/FSM changes).
  - One layer-1 tile OFF saves **`1,104` cycles** (**`1.8%`** / `1.80%` of `R1f`) vs **`96` cycles** (**`0.16%`** of `R1f`) for a layer-3 `H=8` tile.
  - Layer 1 holds **`44.1%`** of the entire LSB pool (`6,624 / 15,008`), whereas the trained `Ada-KD seed42` checkpoint (`reports/eval_full_test.json`) keeps layer 1 at `37.5%–62.5%` ON (`0.375`–`0.625`, `0` off tiles) while pushing sparsity into layer 3 (`0.0%–10.94%` ON, all `14` off tiles); skipping layer-1 tiles directly trades off accuracy.

---

## 4. Post-Route Utilization, `4.000 ns` & `3.700 ns` Timing, and Own-Best-Clock Comparison (`xczu3eg-sbva484-1-e`, OOC)

### 4A. Final Headline Matrix (`4.000 ns` Constraint, Default OOC P&R Flow)
*Sources: [`reports/hls_stage6_report.json`](hls_stage6_report.json), [`reports/hls_stage7_report.json`](hls_stage7_report.json).*

| Row | `MEASURED` Cycles | Post-Route `WNS` / `TNS` (`Fail`) @ `4.000 ns` | Meets `250 MHz`? | Latency @ `4.000 ns` *(nominal 250 MHz)* | Speedup vs `R1k` @ `4.000 ns` | Post-Route Resources (`LUT` / `FF` / `BRAM` / `DSP`) | `3.700 ns` Sweep `WNS` & `ESTIMATED` Fmax *(Stage 7C)* |
| :--- | ---: | ---: | :---: | ---: | ---: | :--- | :--- |
| **`R1k`** *(official-equiv)* | `97,468` | **`+0.098 ns`** / `0.000` (`0`) | **YES** | `389.87 us` *(est. `2,564.9 img/s`)* | `1.000x` | `48,749 (69.09%)` / `36,922 (26.16%)` / `216/216 (100.00%)` / `126 (35.00%)` | **`+0.049 ns`** — Meets `3.700 ns` (`>= 270.27 MHz`; not extrapolated) |
| **`R1f`** *(Baseline + 3 OPTs)* | `61,292` | **`+0.064 ns`** / `0.000` (`0`) | **YES** | `245.17 us` *(est. `4,078.8 img/s`)* | **`1.590x`** | `50,011 (70.88%)` / `38,205 (27.07%)` / `216/216 (100.00%)` / `126 (35.00%)` | **`+0.021 ns`** — Meets `3.700 ns` (`>= 270.27 MHz`; not extrapolated) |
| **`R2f`** *(Ada + 3 OPTs)* | `59,060` | **`-0.042 ns`** / `-0.142` (`5`) | **NO** | **HYPOTHETICAL, row fails `250 MHz` at `4.000 ns`** *(would be `236.24 us`)* | **HYPOTHETICAL, row fails `250 MHz` at `4.000 ns`** | `51,742 (73.33%)` / `39,525 (28.01%)` / `208/216 (96.30%)` / `108 (30.00%)` | **`-0.433 ns`** — `241.95 MHz` (`4.133 ns`; `ESTIMATED`, tool-limited, not guaranteed min) |
| **`R1f_reg`** *(`R1f + OPT_MSB_REG`)* | `61,292` | **`+0.054 ns`** / `0.000` (`0`) | **YES** | `245.17 us` *(est. `4,078.8 img/s`)* | `1.590x` | `50,473 (71.53%)` / `38,405 (27.21%)` / `216/216 (100.00%)` / `125 (34.72%)` | `NOT AVAILABLE` *(not run in 7C)* |
| **`R2f_reg`** *(`R2f + OPT_MSB_REG`)* | `59,060` | **`-0.241 ns`** / `-11.128` (`126`) | **NO** | **HYPOTHETICAL, row fails `250 MHz` at `4.000 ns`** *(would be `236.24 us`)* | **HYPOTHETICAL, row fails `250 MHz` at `4.000 ns`** | `52,303 (74.13%)` / `39,918 (28.29%)` / `208/216 (96.30%)` / `108 (30.00%)` | `NOT AVAILABLE` *(not run in 7C)* |

- **`MEM_OPT` rows (separate, optional, worsens timing; source: [`reports/hls_stage6_report.json`](hls_stage6_report.json), [`reports/hls_stage5_report.json`](hls_stage5_report.json)):** `+4,406` to `+6,121` LUT, `+10,507` to `+12,570` FF, `-82` to `-98` BRAM tiles post-synthesis; post-route @ `4.000 ns`: `R1f_memopt` (`61,292` cyc, `56,073` LUT, `50,800` FF, `118/216` BRAM, `126` DSP, `WNS +0.038 ns` default/Explore -> meets `250 MHz`) and `R2f_memopt` (`59,060` cyc, `56,218` LUT, `49,966` FF, `126/216` BRAM, `108` DSP, `WNS -0.397 ns` default / `-0.203 ns` Explore -> fails `250 MHz`).

### 4B. Own-Best-Clock Wall-Clock Comparison (`Stage 8A`, Source: [`reports/hls_stage7_report.json`](hls_stage7_report.json))

| Row | `MEASURED` Cycles | Own Best Period (`ns`) | Period Status (`WNS MEASURED; period = target - WNS, ESTIMATED`) | Wall-Clock Latency | `ESTIMATED` `img/s` | Comparison vs `R1f` |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| **`R1k`** *(official-equiv)* | `97,468` | `3.700` | `WNS +0.049 ns MEASURED` pass *(upper bound on min period, not Fmax)* | `360.63 us` | `2,772.9` | — |
| **`R1f`** *(Baseline + 3 OPTs)* | `61,292` | `3.700` | `WNS +0.021 ns MEASURED` pass *(upper bound on min period, not Fmax)* | **`226.78 us`** | `4,409.6` | `1.590x` vs `R1k` @ `3.700 ns` |
| **`R2f`** *(Ada, default flow)* | `59,060` | `4.042` | `WNS -0.042 ns MEASURED`; `period = 4.000 - (-0.042)` `ESTIMATED` *(fails `4.000 ns`)* | **`238.72 us`** | `4,189.0` | **`+5.27%` slower** than `R1f` @ `3.700 ns` (`-2.63%` vs `R1f` @ `4.000 ns` `245.17 us`) |
| **`R2f`** *(Ada, `3.700 ns` sweep est.)* | `59,060` | `4.133` | `WNS -0.433 ns MEASURED`; `period = 3.700 - (-0.433)` `ESTIMATED` *(tool-limited)* | **`244.09 us`** | `4,096.8` | **`+7.63%` slower** than `R1f` @ `3.700 ns` (`-0.44%` vs `R1f` @ `4.000 ns` `245.17 us`) |

- **Ada `R2f` P&R noise band (five `MEASURED` runs, single-run variance `~ +/-0.1 to 0.2 ns`):** `-0.042 ns` (`R2f` default, Stage 6C), `-0.138 ns` (`7B` Flow 2), `-0.211 ns` (`7B` Flow 1), `-0.241 ns` (`7D` `R2f_reg`), `-0.433 ns` (`7C` `3.700 ns` sweep).

---

## 5. Attribution (`MEASURED` Numbers Only)

- **(a) Shared-datapath optimizations (`H2.5 + OPT_QPACK + OPT_GETIMG + OPT_AVGPOOL`, `R1k -> R1f`):** Cut **`36,176` cycles** (`97,468 -> 61,292`, `-37.12%` / **`1.590x` at `4.000 ns`** — `3,312` from `H2.5` + `32,864` from the three `OPT_*` macros) at a post-route cost of `+1,262` LUT and `+1,283` FF while still meeting both `4.000 ns` (`WNS +0.064 ns`) and `3.700 ns` (`WNS +0.021 ns`).
- **(b) Channel gating (`STATIC_GATES` + `H2.3`, `R1f -> R2f`):** Saves a further `2,232` cycles (`61,292 -> 59,060`, `-3.64%` cycles vs `R1f`). Regarding DSPs (`126 -> 108`, `-18` DSP total): **`16` DSPs in `binary_conv3x3_tile` are `PROVEN`** to come from `STATIC_GATES` replacing the runtime per-pixel PG multiply/compare (`pgconv.h:124` vs `pgconv.h:126`), while **the remaining `2` of the `18` are not attributed** (top-level DSP totals also vary by `1` across builds, e.g., `R1f_reg` `125` vs `R1f` `126`, [`reports/hls_stage7_report.json`](hls_stage7_report.json)). It costs `+1,731` LUT and `+1,320` FF post-route, fails `250 MHz` at `4.000 ns` (`WNS -0.042 ns` default, `-0.138`/`-0.211 ns` Explore), and is **`~5–8%` slower in wall-clock** (`238.72–244.09 us` vs `226.78 us`) when each runs at its own best tool-achievable clock. (`208` vs `216` BRAM tiles is Vivado auto-mapping, not gating; source: [`reports/hls_stage7_report.json`](hls_stage7_report.json).)
- **(c) `MEM_OPT` (`ROM_1P_LUTRAM` on `conv_weight_all`):** Trades `98` BRAM tiles (`216 -> 118` baseline) or `82` BRAM tiles (`208 -> 126` Ada) for `+6,121` LUT / `+12,570` FF (baseline) and `+4,406` LUT / `+10,507` FF (Ada) post-synthesis with `+0` cycle impact, while degrading post-route slack (`R1f_memopt +0.038 ns` vs `+0.064 ns`; `R2f_memopt -0.397 ns` vs `-0.042 ns`).

---

## 6. Negative and Neutral Timing Experiments (With Evidence)

All five tool/macro timing levers attempted without editing frozen `binary_conv3x3_tile` failed to close Ada `R2f` at `250 MHz` (`4.000 ns`):

1. **Tool-only P&R directives (`Stage 7B`, `4.000 ns`, [`reports/hls_stage7_report.json`](hls_stage7_report.json)):**
   - `Flow 1` (`place Explore -> phys_opt AggressiveExplore -> route Explore`): `WNS -0.211 ns`, `TNS -4.292 ns`, `64` failing endpoints (`msb_fmap_1_V -> U4 -> U3 -> msb_window_buffer`, `11` levels).
   - `Flow 2` (`Flow 1 + post-route phys_opt Explore`): `WNS -0.138 ns`, `TNS -3.942 ns`, `63` failing endpoints (same `11`-level path).
2. **BRAM read register (`Stage 7D -DOPT_MSB_REG`, [`reports/hls_stage7_report.json`](hls_stage7_report.json)):**
   - `RAM_2P_BRAM latency=2` registered `msb_fmap` `q0` (`q0_t0 -> q0_t1`, `[3/3]` load), yielding **`+0` extra cycles** in cosim (`59,060` Ada, `61,292` Baseline — superseding Stage 6D `A1`'s `+73/+87` estimate).
   - `R1f_reg` still met `250 MHz` (`WNS +0.054 ns`), whereas `R2f_reg` worsened to **`WNS -0.241 ns`** (`TNS -11.128 ns`, `126` failing endpoints) because `select_ln97_reg -> U4 -> U3 -> msb_window_buffer` remained chained in one cycle (`12` levels).
3. **`MEM_OPT` LUTRAM mapping (`Stage 6C`, [`reports/hls_stage6_report.json`](hls_stage6_report.json)):**
   - Worsened Ada timing to **`WNS -0.397 ns`** (`default`, `1,827` failing endpoints, North Long L6 congestion) and **`WNS -0.203 ns`** (`Explore`, `122` failing endpoints).
4. **Tighter HLS target clock (`Stage 8B`, `create_clock -period 3.0`, [`reports/hls_stage8_report.json`](hls_stage8_report.json)):**
   - Full `csynth` lowered HLS estimated clock from `5.879 ns` to `5.004 ns` and expanded `Loop 1` depth from `11` to `14` (`16,561..168,065` top latency), **but left the combinational `U4 -> U3` chain unchanged** (`276` `ap_sig_allocacmp` signals; `msb_inputs_V_q0 -> U4 -> U3 -> msb_window_buffer_0_1` in `binary_conv3x3_tile.v:15148,8248-8284,14884,8172-8208,13621`). Verbatim enable conditions in scratch `R2f_hls3ns` RTL (`binary_conv3x3_tile.v`): `if (... && (ap_enable_reg_pp0_iter4 == 1'b1)) ap_sig_allocacmp_msb_line_buffer_1_3_33 = msb_inputs_V_q0;` (`lines 15147–15148`) -> `FracNet_T_mux_336cvx_U4` (`lines 8248–8284`) -> `if (... && (ap_enable_reg_pp0_iter3 == 1'b1)) ap_sig_allocacmp_msb_line_buffer_0_3_33 = msb_line_buffer_0_0_fu_7536_p35;` (`lines 14883–14884`) -> `FracNet_T_mux_336cvx_U3` (`lines 8172–8208`) -> `if (... && (ap_enable_reg_pp0_iter2 == 1'b1)) msb_window_buffer_0_1_fu_496 <= msb_window_buffer_0_5_fu_6632_p35;` (`lines 13620–13621`). **Inference:** HLS keeps `U4 -> U3` combinational even at `3.0 ns` because the `II=1` loop-carried recurrence on `msb_line_buffer` (`pp0_iter4` and `pp0_iter3` combinational bypasses feeding `pp0_iter2`) forces single-cycle mux forwarding unless the loop structure inside frozen `binary_conv3x3_tile` is rewritten. Early stop triggered after `csynth`.

---

## 7. Verification Summary

- **`N=10,000` C-sim bit-identity (`Stage 6A`, [`reports/hls_stage6_report.json`](hls_stage6_report.json)):**
  - `Ada-KD` (`STATIC_GATES` + 3 `OPT` + `MEM_OPT`): `400,000` bytes `cmp -s` bit-identical to `results/hls_csim/logits_h3b_fix_10000.bin` (with and without `-DOPT_SHADOW_CHECK`).
  - `Published` (`BASELINE_NO_GATE` + 3 `OPT` + `MEM_OPT`): `400,000` bytes `cmp -s` bit-identical to `results/hls_csim/logits_h3c_fix_10000.bin` (with and without `-DOPT_SHADOW_CHECK`).
- **Shadow-check exhaustive assertion counts (`-DOPT_SHADOW_CHECK`, `#undef NDEBUG` live):** `0` assertion failures across `180,000` `quant_and_pack` calls (`180,480,000` `uint64` words checked, `0` unused-channel diffs) and `20,000` `avgpool_concat` calls (`122,880,000` `FIX_FM_acc` elements checked) per model (`Ada` and `Published`).
- **Regression & live asserts (`Stage 3A/3D/7D`):** Negative assertion test verified `SIGABRT` on mismatch under live `assert()`; `N=100` clean & `HLS_POISON_OUT_BUF_T1=1` regressions confirmed byte-identical for default (`no OPT`), `H2.3`/`H2.5`, `BASELINE_NO_GATE`, `MEM_OPT`, and `OPT_MSB_REG` (`reports/hls_stage3_report.json`, `reports/hls_stage7_report.json`).
- **RTL co-sim & P&R determinism:** All 9 cosim rows (`idx=0`) matched their image-`0` C-sim hashes (`28433d78...` / `232f4ebc...`); `Stage 6C` default repeats for `R1f_memopt` and `R2f_memopt` reproduced Stage 5 post-route utilization and timing identically outside timestamps.
- **Typed fixed-point & cosim caveats ([`reports/hls_stage1_report.json`](hls_stage1_report.json)):** HLS C-sim disagrees with PyTorch `b1` near low logit margins at `N=10,000`: across absolute margin bins, `Ada-KD` disagrees **`48.84%`** at `[0,1)` (`n=604`) vs **`0.08%`** at `[10,inf)` (`n=5,237`), and `Published FracBNN` disagrees **`46.69%`** at `[0,1)` (`n=726`) vs **`0.03%`** at `[10,inf)` (`n=3,766`); across scale-normalized bins (`margin / std`), `Ada-KD` disagrees **`43.37%`** at `[0,0.25)` (`n=1,132`) vs **`0.02%`** at `[1.5,inf)` (`n=4,357`), and `Published FracBNN` disagrees **`39.47%`** at `[0,0.25)` (`n=1,391`) vs **`0.00%`** at `[1.5,inf)` (`n=2,891`), reflecting `FIX_FM_acc<16,9>` / `FIX_WT<12,4>` quantization across `QuantSign` steps. Separately, `OPT_GETIMG` cosim latency assumes zero-stall single AXI bursts in `xsim`.

---

## 8. What Is `NOT AVAILABLE`

- Physical Ultra96-V2 (`xczu3eg`) execution, bitstream (`.bit`/`.xsa`), and board-measured FPS or latency.
- Dynamic/static FPGA power consumption (`W` / `mW` / energy per inference).
- Full-system post-route closure (including AXI interconnect, DMA, and Zynq PS shell).
- Widened-type (`FIX_FM_acc<20,9>`, `FIX_WT<16,4>`) `csynth`, post-synthesis, and post-route resource cost (`R3`).
- Multi-image or `N=10,000` RTL-level co-simulation (`xsim` verified `idx=0` only).

---

## 9. Open Items and Recommended Next Steps

1. **Multi-seed two-step Kaggle training (model side):** Run the full two-step recipe (float `ResNet-20` teacher -> binary `Ada-FracBNN` with KD) across at least `3` seeds (`42, 43, 44`) alongside a matched same-recipe baseline (`binput-pg` trained with the identical optimizer/schedule) to establish multi-seed accuracy error bars.
2. **Tile-aligned, cycle-weighted gate regularization:** Replace uniform per-channel budget regularization with a **cycle-weighted, tile-aligned budget** (`16`-channel groups weighted by hardware tile cost: `1,104` / `304` / `96` cycles in layers `1` / `2` / `3`) so training can move beyond the current `3.64%` cycle saving toward the **`24.5%` `ESTIMATED` ceiling** (target Stage 1/2 tiles without sacrificing accuracy as harshly as uniform Stage 1 truncation).
3. **Unfreezing `binary_conv3x3_tile` (future hardware branch, if desired):** Breaking the `U4 -> U3` combinational `ap_sig_allocacmp` recurrence inside `pgconv.h` (Stage 6D `A2`) would be required to recover the `42 ps` deficit on `Ada` (`R2f`) at `250 MHz`; re-export and re-verify `N=10,000` C-sim after any weight or tile update.
