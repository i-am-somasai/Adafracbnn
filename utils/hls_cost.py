"""Derive per-tile LSB-pass cycle costs from the HLS C++ sources and Section 3B model."""
from dataclasses import dataclass
import math
import os
import re
from typing import Dict, List, Sequence, Tuple


HLS_PIPE_CALL_OVERHEAD_CYCLES = 15
TILE_COST_UNIT = 16
EXPECTED_TOTAL_LSB_CYCLES = 15008
EXPECTED_LAYER_LSB_CYCLES = {1: 6624, 2: 5248, 3: 3136}
EXPECTED_TOTAL_TILES = 42
EXPECTED_TOTAL_CONVS = 18


@dataclass(frozen=True)
class HLSLayerTileCost:
    """LSB-pass cycle cost metadata for one gated 3x3 convolution layer."""

    conv_name: str
    stage: int
    out_channels: int
    num_tiles: int
    h_fmap_arg: str
    h_fmap_val: int
    tile_cost_cycles: int
    conv_lsb_cycles: int


def _default_repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_out_channel_parallelism(dim_header_path: str) -> int:
    with open(dim_header_path, "r") as f:
        text = f.read()
    m = re.search(r"^\s*#define\s+OUT_CHANNEL_PARALLELISM\s+(\d+)\b", text, re.MULTILINE)
    if not m:
        raise RuntimeError(f"Could not find OUT_CHANNEL_PARALLELISM in {dim_header_path}")
    return int(m.group(1))


def _verify_pgconv_loop_model(pgconv_path: str) -> None:
    """Confirm binary_conv3x3_tile uses (H_fmap_out + 1)^2 pipelined nested loops."""
    with open(pgconv_path, "r") as f:
        text = f.read()
    row_loop = re.search(r"for\s*\(\s*int\s+row\s*=\s*0\s*;\s*row\s*<\s*H_fmap_out\s*\+\s*1\s*;\s*row\s*\+\+\s*\)", text)
    col_loop = re.search(r"for\s*\(\s*int\s+col\s*=\s*0\s*;\s*col\s*<\s*H_fmap_out\s*\+\s*1\s*;\s*col\s*\+\+\s*\)", text)
    pipe_pragma = re.search(r"#pragma\s+HLS\s+PIPELINE\b", text)
    if not (row_loop and col_loop and pipe_pragma):
        raise RuntimeError(
            f"Expected pipelined (H_fmap_out + 1) row/col loop structure not found in {pgconv_path}"
        )


def derive_hls_tile_costs(repo_root: str = None) -> List[HLSLayerTileCost]:
    """Parse bnn_tiled.cc, pgconv.h, and dimension_def.h to derive cost_t per tile.

    Each gated pg_conv3x3_tile call runs binary_conv3x3_tile over (H + 1)^2 pipelined
    iterations plus 15 fixed pipeline/call cycles (HARDWARE_RESULTS.md Section 3B).
    Because layer2.0.conv1 and layer3.0.conv1 pass H_fmap_in rather than H_fmap_out,
    cost_t is derived directly from the H argument at each call site.
    """
    root = repo_root or _default_repo_root()
    hls_src = os.path.join(root, "hls", "xcel-cifar10", "source")
    dim_path = os.path.join(hls_src, "dimension_def.h")
    pgconv_path = os.path.join(hls_src, "pgconv.h")
    bnn_path = os.path.join(hls_src, "bnn_tiled.cc")

    tile_width = _parse_out_channel_parallelism(dim_path)
    _verify_pgconv_loop_model(pgconv_path)

    with open(bnn_path, "r") as f:
        raw_lines = f.readlines()

    # Strip single-line C++ comments while parsing assignments and pg_conv3x3_tile calls in order.
    cleaned_lines = [re.sub(r"//.*", "", line) for line in raw_lines]
    text = "".join(cleaned_lines)

    env: Dict[str, int] = {}
    records: List[HLSLayerTileCost] = []
    conv1_ungated_calls = 0

    token_re = re.compile(
        r"(?P<assign>\b(H_fmap_in|H_fmap_out|out_channels)\s*=\s*(\d+)\s*;)"
        r"|(?P<call>pg_conv3x3_tile\s*\((?P<args>[^;]*?)\)\s*;)",
        re.DOTALL,
    )
    thresh_re = re.compile(r"^layer(\d+)_(\d+)_conv(\d+)_threshold_fix\[c_out\]$")

    for m in token_re.finditer(text):
        if m.group("assign"):
            var_name = m.group(2)
            env[var_name] = int(m.group(3))
        else:
            args = [re.sub(r"\s+", " ", a.strip()) for a in m.group("args").split(",")]
            if len(args) != 10:
                raise RuntimeError(f"Expected 10 args in pg_conv3x3_tile call, got {len(args)}: {args}")
            thresh_arg, _, _, h_arg, use_gate_arg = args[5], args[6], args[7], args[8], args[9]
            if use_gate_arg == "false":
                conv1_ungated_calls += 1
                continue
            if use_gate_arg != "true":
                raise RuntimeError(f"Unexpected use_gate_mask argument: {use_gate_arg!r}")

            tm = thresh_re.match(thresh_arg)
            if not tm:
                raise RuntimeError(f"Could not parse layer name from threshold arg: {thresh_arg!r}")
            stage = int(tm.group(1))
            block = int(tm.group(2))
            conv = int(tm.group(3))
            conv_name = f"layer{stage}.{block}.conv{conv}"

            if h_arg not in env or "out_channels" not in env:
                raise RuntimeError(f"Missing HLS loop bounds before {conv_name}: env={env}")
            h_val = env[h_arg]
            out_ch = env["out_channels"]
            if out_ch % tile_width != 0:
                raise RuntimeError(f"{conv_name} out_channels={out_ch} not divisible by {tile_width}")
            num_tiles = out_ch // tile_width
            tile_cost = (h_val + 1) ** 2 + HLS_PIPE_CALL_OVERHEAD_CYCLES
            records.append(
                HLSLayerTileCost(
                    conv_name=conv_name,
                    stage=stage,
                    out_channels=out_ch,
                    num_tiles=num_tiles,
                    h_fmap_arg=h_arg,
                    h_fmap_val=h_val,
                    tile_cost_cycles=tile_cost,
                    conv_lsb_cycles=num_tiles * tile_cost,
                )
            )

    if conv1_ungated_calls != 3:
        raise AssertionError(f"Expected 3 ungated Conv1 calls, found {conv1_ungated_calls}")
    if len(records) != EXPECTED_TOTAL_CONVS:
        raise AssertionError(f"Expected {EXPECTED_TOTAL_CONVS} gated convs, found {len(records)}")

    total_tiles = sum(r.num_tiles for r in records)
    if total_tiles != EXPECTED_TOTAL_TILES:
        raise AssertionError(f"Expected {EXPECTED_TOTAL_TILES} tiles, found {total_tiles}")

    layer_sums = {1: 0, 2: 0, 3: 0}
    for r in records:
        layer_sums[r.stage] += r.conv_lsb_cycles
    for stage, expected in EXPECTED_LAYER_LSB_CYCLES.items():
        if layer_sums[stage] != expected:
            raise AssertionError(f"Layer {stage} LSB cost {layer_sums[stage]} != expected {expected}")

    total_cost = sum(r.conv_lsb_cycles for r in records)
    if total_cost != EXPECTED_TOTAL_LSB_CYCLES:
        raise AssertionError(f"Total LSB cost {total_cost} != expected {EXPECTED_TOTAL_LSB_CYCLES}")

    return records


def get_hls_tile_costs_by_layer(repo_root: str = None) -> Dict[str, HLSLayerTileCost]:
    """Return mapping from module name (e.g. 'layer2.0.conv1') to HLSLayerTileCost."""
    return {r.conv_name: r for r in derive_hls_tile_costs(repo_root=repo_root)}


def get_per_tile_cost_vector(repo_root: str = None) -> List[int]:
    """Return flat list of 42 per-tile cycle costs in execution order."""
    costs: List[int] = []
    for r in derive_hls_tile_costs(repo_root=repo_root):
        costs.extend([r.tile_cost_cycles] * r.num_tiles)
    return costs


def format_hls_tile_cost_table(records: List[HLSLayerTileCost] = None) -> str:
    """Format the derived per-layer and per-stage HLS LSB-pass cycle table."""
    if records is None:
        records = derive_hls_tile_costs()
    lines = [
        "HLS Gated LSB-Pass Tile Cost Table (derived from bnn_tiled.cc + pgconv.h, (H+1)^2 + 15):",
        f"{'Conv Layer':<16} {'Stage':>5} {'Ch':>4} {'Tiles':>5} {'HLS H_arg':<10} {'H':>3} {'Cycles/Tile':>11} {'Layer Cycles':>12} {'Share':>7}",
        "-" * 81,
    ]
    total = sum(r.conv_lsb_cycles for r in records)
    layer_totals = {1: 0, 2: 0, 3: 0}
    layer_tiles = {1: 0, 2: 0, 3: 0}
    for r in records:
        layer_totals[r.stage] += r.conv_lsb_cycles
        layer_tiles[r.stage] += r.num_tiles
        share = 100.0 * r.conv_lsb_cycles / total
        lines.append(
            f"{r.conv_name:<16} {r.stage:>5} {r.out_channels:>4} {r.num_tiles:>5} "
            f"{r.h_fmap_arg:<10} {r.h_fmap_val:>3} {r.tile_cost_cycles:>11} {r.conv_lsb_cycles:>12} {share:>6.2f}%"
        )
    lines.append("-" * 81)
    for stage in (1, 2, 3):
        share = 100.0 * layer_totals[stage] / total
        lines.append(
            f"{'Stage ' + str(stage) + ' subtotal':<16} {stage:>5} {'':>4} {layer_tiles[stage]:>5} "
            f"{'':<10} {'':>3} {'':>11} {layer_totals[stage]:>12} {share:>6.2f}%"
        )
    lines.append(
        f"{'TOTAL':<16} {'1-3':>5} {sum(r.out_channels for r in records):>4} "
        f"{sum(r.num_tiles for r in records):>5} {'':<10} {'':>3} {'':>11} {total:>12} {100.0:>6.2f}%"
    )
    return "\n".join(lines)


def solve_tile_knapsack_dp(
    values: Sequence[float],
    costs: Sequence[int],
    max_budget_cycles: float,
    unit: int = TILE_COST_UNIT,
) -> Tuple[List[int], int, float]:
    """Exact 0/1 knapsack DP over cost/unit maximizing sum(values[t]) within max_budget_cycles.

    Tie-breaks strictly toward lower total cost by scanning capacities left-to-right.
    Returns (sorted_selected_indices, selected_cost_cycles, objective_value).
    """
    n = len(values)
    if len(costs) != n:
        raise ValueError(f"values length ({n}) != costs length ({len(costs)})")
    if unit <= 0:
        raise ValueError(f"unit must be positive, got {unit}")
    for idx, c in enumerate(costs):
        if int(c) <= 0 or int(c) % unit != 0:
            raise ValueError(f"costs[{idx}]={c} must be a positive multiple of {unit}")

    weights = [int(c) // unit for c in costs]
    total_units = sum(weights)
    cap = int(math.floor(float(max_budget_cycles) / float(unit) + 1e-12))
    # Never let floating epsilon push integer capacity strictly above max_budget_cycles
    while cap > 0 and cap * unit > float(max_budget_cycles) + 1e-9:
        cap -= 1
    if cap <= 0:
        return [], 0, 0.0
    cap = min(cap, total_units)

    neg_inf = float("-inf")
    dp = [neg_inf] * (cap + 1)
    dp[0] = 0.0
    take = [bytearray(cap + 1) for _ in range(n)]

    for i in range(n):
        w = weights[i]
        v = float(values[i])
        if w > cap:
            continue
        for c in range(cap, w - 1, -1):
            prev = dp[c - w]
            if prev != neg_inf:
                cand = prev + v
                if cand > dp[c]:
                    dp[c] = cand
                    take[i][c] = 1

    best_c = 0
    best_val = dp[0]
    for c in range(1, cap + 1):
        if dp[c] > best_val:
            best_val = dp[c]
            best_c = c

    selected: List[int] = []
    rem = best_c
    for i in range(n - 1, -1, -1):
        if take[i][rem]:
            selected.append(i)
            rem -= weights[i]
    assert rem == 0, f"DP reconstruction residual weight {rem} != 0"
    selected.reverse()

    selected_cost = sum(int(costs[i]) for i in selected)
    assert selected_cost <= float(max_budget_cycles) + 1e-9
    obj = sum(float(values[i]) for i in selected)
    return selected, selected_cost, obj


if __name__ == "__main__":
    print(format_hls_tile_cost_table())
