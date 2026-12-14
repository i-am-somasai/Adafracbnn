#!/usr/bin/env bash
# Stage T1 Kaggle smoke sweep: tile-aligned, cycle-weighted gate budget.
# Runs --smoke (15 epochs) across target_active_cycles in {0.60, 0.45, 0.30}
# and sparsity_weight in {30, 100} with entropy_weight=3.0, seed=42.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEACHER_PATH="${1:-${TEACHER_PATH:-${REPO_ROOT}/save_teacher_model/model_teacher.pt}}"
DATA_DIR="${DATA_DIR:-/tmp/cifar10_data}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/results/tile_smoke_sweep}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -f "${TEACHER_PATH}" ]]; then
    echo "ERROR: Teacher checkpoint not found: ${TEACHER_PATH}" >&2
    echo "Usage: TEACHER_PATH=/path/to/model_teacher.pt $0" >&2
    exit 1
fi

TARGETS=("0.60" "0.45" "0.30")
SPARSITY_WEIGHTS=("30" "100")
ENTROPY_WEIGHT="3.0"
SEED="42"

mkdir -p "${OUT_ROOT}"

for target in "${TARGETS[@]}"; do
    for sw in "${SPARSITY_WEIGHTS[@]}"; do
        run_tag="t${target}_sw${sw}"
        run_out="${OUT_ROOT}/${run_tag}"
        run_save="${OUT_ROOT}/ckpt_${run_tag}"
        echo "=== Running tile smoke: target_active_cycles=${target}, sw=${sw}, ew=${ENTROPY_WEIGHT}, seed=${SEED} ==="
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_adaptive_pg_kd.py" \
            --smoke \
            --seed "${SEED}" \
            --teacher_path "${TEACHER_PATH}" \
            --data_dir "${DATA_DIR}" \
            --out_dir "${run_out}" \
            --save_dir "${run_save}" \
            --tile_gates \
            --budget_mode cycles \
            --target_active_cycles "${target}" \
            --sparsity_weight "${sw}" \
            --entropy_weight "${ENTROPY_WEIGHT}" \
            "${@:2}"
    done
done

"${PYTHON_BIN}" - "${OUT_ROOT}" "${TARGETS[@]}" -- "${SPARSITY_WEIGHTS[@]}" <<'PYEOF'
import json
import os
import sys
import utils.metrics as metrics_util

args = sys.argv[1:]
sep = args.index("--")
out_root = args[0]
targets = args[1:sep]
sws = args[sep + 1:]

print("\n=== Stage T1 Tile Smoke Sweep Summary (seed=42, entropy_weight=3.0) ===")
header = (
    f"{'Target':>6} {'SW':>5} {'FinalAcc':>9} {'BestAcc':>8} "
    f"{'CycAct':>8} {'ChFrac':>8} {'OffTiles':>9} {'Undec%':>8} {'GateCheck':>10}"
)
print(header)
print("-" * len(header))

for target in targets:
    for sw in sws:
        jpath = os.path.join(out_root, f"t{target}_sw{sw}", "results_adaptive-pg-kd_smoke.json")
        with open(jpath, "r") as f:
            p = json.load(f)
        passed, _ = metrics_util.evaluate_gate_check(
            p,
            float(target),
            budget_mode="cycles",
            target_active_cycles=float(target),
        )
        status = "PASS" if passed else "FAIL"
        off_str = f"{p['off_16ch_tiles']}/{p['total_16ch_tiles']}"
        print(
            f"{float(target):>6.2f} {float(sw):>5.0f} "
            f"{p['final_test_accuracy']:>8.2f}% {p['best_test_accuracy_ref']:>7.2f}% "
            f"{p['cycle_active_fraction']:>8.4f} {p['overall_2bit_fraction']:>8.4f} "
            f"{off_str:>9} {p['undecided_gate_fraction'] * 100:>7.2f}% {status:>10}"
        )
PYEOF
