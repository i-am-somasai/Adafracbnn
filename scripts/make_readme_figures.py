#!/usr/bin/env python3
"""Regenerate every PNG in docs/figures/ from the tracked reports.

Inputs (all tracked):  reports/eval_full_test.json, reports/hls_tile_seeds_report.json,
reports/hls_stage12b_report.json, reports/hls_stage13_report.json,
reports/hls_stage14_report.json, reports/training_runs/*.json, utils/hls_cost.py
Output: docs/figures/*.png  (needs only matplotlib + numpy; no torch, no GPU)

Usage:  python scripts/make_readme_figures.py
Labels follow the README convention: filled marker = MEASURED, hollow = ESTIMATED.
"""
import glob
import json
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)


def load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


# ---- validated default palette (light surface) ------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SUB, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
RED = "#ec4647"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": SUB,
    "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


EV = {m["model"]: m for m in load("reports/eval_full_test.json")["models"]}
SEEDS = load("reports/hls_tile_seeds_report.json")
S12B = load("reports/hls_stage12b_report.json")
S13 = load("reports/hls_stage13_report.json")
S14 = load("reports/hls_stage14_report.json")
BASE = SEEDS["baseline_r1f_cycles_measured"]      # 61,292 (R1f, MEASURED)
TOTAL = SEEDS["total_gated_lsb_cycles"]           # 15,008


def est_cycles(active):
    """Cycle model used throughout the repo: R1f - (15,008 - active LSB cycles)."""
    return BASE - (TOTAL - active)


# ---------------------------------------------------------------- 1. accuracy ladder
def fig_accuracy():
    rows = [
        ("FP32 ResNet-20 teacher", EV["teacher"]["acc_10000"], GRAY),
        ("Published FracBNN", EV["fracbnn-published"]["acc_10000"], GRAY),
        ("Tile freeze t=0.45 (3-seed mean)", SEEDS["three_seed_summary"]["acc_10000_pct"]["mean"], ORANGE),
        ("Tile freeze t=0.30 (seed 42)", EV["adaptive-pg-kd-tile-t0.30-seed42"]["acc_10000"], AQUA),
        ("Scratch binary PG (no gates)", EV["binput-pg-scratch"]["acc_10000"], GRAY),
        ("Per-channel Ada-KD (3-seed mean)",
         np.mean([EV[f"adaptive-pg-kd-seed{s}"]["acc_10000"] for s in (42, 43, 44)]), BLUE),
        ("Per-channel Ada, no KD (seed 42)", EV["adaptive-pg"]["acc_10000"], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, c) in zip(y, rows):
        ax.barh(yi, v - 80, left=80, height=0.55, color=c)
        ax.text(v + 0.12, yi, f"{v:.2f}%", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(80, 94)
    ax.set_xlabel("CIFAR-10 test accuracy, 10,000 images, PyTorch (%) - axis starts at 80")
    ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy ladder (all MEASURED, reports/eval_full_test.json)", loc="left", fontsize=10.5)
    save(fig, "fig_accuracy_ladder.png")


# ---------------------------------------------------------------- 2. pareto
def fig_pareto():
    fig, ax = plt.subplots(figsize=(8.8, 5.1))

    def pt(x, y, c, measured, marker="o", s=78, z=4):
        ax.scatter(
            x, y, s=s, marker=marker,
            facecolor=c if measured else "white",
            edgecolor=c, linewidth=2.1, zorder=z,
        )

    # Subtle Pareto frontier connecting MEASURED models
    frontier_x = [BASE, 52892, 50636]
    frontier_y = [
        EV["fracbnn-published"]["acc_10000"],
        EV["adaptive-pg-kd-tile-t0.45-seed42"]["acc_10000"],
        EV["adaptive-pg-kd-tile-t0.30-seed42"]["acc_10000"],
    ]
    ax.plot(frontier_x, frontier_y, ls="--", lw=1.2, color=GRAY, alpha=0.85, zorder=2)

    # Baseline: Published FracBNN (R1f, no gating)
    pub_acc = EV["fracbnn-published"]["acc_10000"]
    pt(BASE, pub_acc, GRAY, True, "s", 88, z=4)
    ax.annotate(
        f"Published FracBNN (R1f, baseline)\n{BASE:,} cyc  ·  {pub_acc:.2f}%",
        (BASE, pub_acc), (60950, 89.58), ha="left", va="center", fontsize=9, fontweight="bold", color=INK,
        arrowprops=dict(arrowstyle="-", color=SUB, lw=0.9),
    )

    # Earlier per-channel Ada-FracBNN (seeds 42/43/44)
    for s in (42, 43, 44):
        m = EV[f"adaptive-pg-kd-seed{s}"]
        meas = s == 42
        c = 59060 if meas else est_cycles(m["gate_metrics"]["active_lsb_cycles"])
        pt(c, m["acc_10000"], BLUE, meas, z=5 if meas else 4)
    ada_mean = np.mean([EV[f"adaptive-pg-kd-seed{s}"]["acc_10000"] for s in (42, 43, 44)])
    ax.annotate(
        f"Ada-FracBNN Per-channel KD (s42–44)\n59,060 cyc s42 (−3.6%)  ·  {ada_mean:.2f}% mean",
        (59060, 87.07), (59900, 86.18), ha="center", va="center", fontsize=8.8, fontweight="bold", color=BLUE,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9),
    )

    # Tile-aligned Ada-FracBNN t=0.45 (seeds 42/43/44)
    # Inverted X axis: lower cycles (-) is farther right, higher cycles (+) is farther left.
    t45_pos = {
        43: (-220, +0.02, "left"),
        42: (-220, +0.04, "left"),
        44: (+220, -0.05, "right"),
    }
    for p in SEEDS["per_seed"]:
        s = p["seed"]
        meas = s == 42
        c = p["cosim_measured_cycles"] if meas else p["predicted_cycles"]["value"]
        pt(c, p["acc_10000_pct"], ORANGE, meas, z=6 if meas else 4)
        dx, dy, ha_align = t45_pos[s]
        ax.text(c + dx, p["acc_10000_pct"] + dy, f"s{s}", fontsize=7.8, color=SUB,
                ha=ha_align, va="center")
    t45_mean = SEEDS["three_seed_summary"]["acc_10000_pct"]["mean"]
    t45_sd = SEEDS["three_seed_summary"]["acc_9984_pct"]["sample_sd_ddof1"]
    ax.annotate(
        f"Ada-FracBNN Tile Freeze t=0.45 (s42–44)\n52,892 cyc s42 (−13.7%)  ·  {t45_mean:.2f} ± {t45_sd:.2f}% mean",
        (52844, 89.10), (55850, 89.62), ha="left", va="center", fontsize=9, fontweight="bold", color="#c24d12",
        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9),
    )

    # Tile-aligned Ada-FracBNN t=0.30 (seed 42)
    t30_acc = EV["adaptive-pg-kd-tile-t0.30-seed42"]["acc_10000"]
    pt(50636, t30_acc, AQUA, True, z=5)
    ax.annotate(
        f"Ada-FracBNN Tile Freeze t=0.30 (s42)\n50,636 cyc (−17.4%)  ·  {t30_acc:.2f}%",
        (50636, t30_acc - 0.08), (54350, 86.92), ha="left", va="center", fontsize=9, fontweight="bold", color="#00856b",
        arrowprops=dict(arrowstyle="-", color=AQUA, lw=0.9),
    )

    ax.set_xlabel("Inference cycles per image (lower / farther right is faster)")
    ax.set_ylabel("PyTorch test accuracy, 10,000 images (%)", labelpad=8)
    ax.set_xlim(49400, 62200)
    ax.set_ylim(85.75, 90.30)
    ax.invert_xaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc=SUB, mec=SUB, label="MEASURED cycles (RTL co-sim)"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=SUB, mew=2,
                   label="ESTIMATED cycles (61,292 − skipped LSB cycles)"),
            Line2D([], [], ls="--", lw=1.2, color=GRAY, label="MEASURED Pareto front"),
        ],
        loc="upper left", bbox_to_anchor=(0.01, 0.57), fontsize=8.3,
    )
    ax.set_title("Ada-FracBNN vs. Published FracBNN: Accuracy vs. Inference Cycles",
                 loc="left", fontsize=11, fontweight="bold", pad=22)
    ax.text(0.0, 1.015, "CIFAR-10 (10,000 test images)  ·  xczu3eg (Ultra96-V2) Vivado HLS 2019.2",
            transform=ax.transAxes, fontsize=8.6, color=SUB)
    save(fig, "fig_pareto_accuracy_vs_cycles.png")


# ---------------------------------------------------------------- 3. cycles + latency
def fig_cycles_latency():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    names = ["R1k\n(upstream-\nequivalent)", "R1f\n(published,\n3 shared opts)", "R2f\n(old Ada-KD\ns42)",
             "Tile 0.45\n(s42)", "Tile 0.30\n(s42)"]
    cyc = [97468, BASE, 59060, 52892, 50636]
    cols = [GRAY, GRAY, BLUE, ORANGE, AQUA]
    x = np.arange(len(cyc))
    a.bar(x, cyc, width=0.6, color=cols)
    for xi, v in zip(x, cyc):
        a.text(xi, v + 1200, f"{v:,}", ha="center", fontsize=9)
        if xi >= 2:
            a.text(xi, v / 2, f"{(v / BASE - 1) * 100:+.1f}%\nvs R1f", ha="center", color="white", fontsize=8.5)
    a.set_xticks(x)
    a.set_xticklabels(names, fontsize=8.5)
    a.set_ylim(0, 108000)
    a.set_ylabel("Cycles per image")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    a.grid(axis="x", visible=False)
    a.set_title("Co-simulation cycles (MEASURED, image 0)", loc="left", fontsize=10.5)

    bm = S14["best_met_summary"]
    lat = [bm["R1f"]["latency_us_estimated_at_3p5ns"], bm["R2f_tile045_optlb"]["latency_us_estimated_at_3p5ns"],
           bm["R2f_tile030_optlb"]["latency_us_estimated_at_3p5ns"]]
    thr = [bm["R1f"]["throughput_img_s_estimated_at_3p5ns"], bm["R2f_tile045_optlb"]["throughput_img_s_estimated_at_3p5ns"],
           bm["R2f_tile030_optlb"]["throughput_img_s_estimated_at_3p5ns"]]
    b.bar(range(3), lat, width=0.55, color=[GRAY, ORANGE, AQUA])
    for i, (l, t) in enumerate(zip(lat, thr)):
        b.text(i, l + 4, f"{l:.2f} us\n{t:,.0f} img/s", ha="center", fontsize=9)
    b.set_xticks(range(3))
    b.set_xticklabels(["R1f", "Tile 0.45", "Tile 0.30"])
    b.set_ylim(0, 255)
    b.set_ylabel("Latency (us)")
    b.grid(axis="x", visible=False)
    b.set_title("ESTIMATED latency @ 3.500 ns, OOC", loc="left", fontsize=10.5)
    fig.text(0.5, -0.12, "Latency = cycles x clock period. Not measured on a board. Equal 3.5 ns clock, so the % equals the cycle ratio by construction.",
             ha="center", fontsize=8.5, color=SUB)
    save(fig, "fig_cycles_and_latency.png")


# ---------------------------------------------------------------- 4. timing
def fig_timing():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.6]})
    tab = S13["r2f_tile045_strategy_wns_table_4ns"]
    labels = [t["strategy"].split(" ")[0] for t in tab]
    wns = [t["wns_ns"] for t in tab]
    a.bar(range(len(wns)), wns, width=0.55, color=[RED if w < 0 else AQUA for w in wns])
    for i, w in enumerate(wns):
        a.text(i, w - 0.02 if w < 0 else w + 0.01, f"{w:+.3f}", ha="center", va="top" if w < 0 else "bottom", fontsize=9)
    a.axhline(0, color=INK, lw=1)
    a.set_xticks(range(len(wns)))
    a.set_xticklabels(labels)
    a.set_ylim(-0.32, 0.05)
    a.set_ylabel("Post-route WNS at 4.000 ns (ns)")
    a.grid(axis="x", visible=False)
    a.set_title("Before: tile 0.45, flag OFF\nP&R strategy alone swings WNS by 0.251 ns", loc="left", fontsize=10)

    designs = {"R1f": (GRAY, -0.12), "R2f_tile045_optlb": (ORANGE, 0.0), "R2f_tile030_optlb": (AQUA, 0.12)}
    for r in S14["post_route_ooc_matrix"]:
        c, dx = designs[r["design"]]
        x = r["target_period_ns"] + dx * 0.4
        mk = "o" if r["directive"] == "Default" else ("D" if r["directive"] == "ExtraTimingOpt" else "^")
        b.scatter(x, r["wns_ns"], s=55, marker=mk, color=c, edgecolor=INK if not r["meets_clock"] else "white",
                  linewidth=1.2, zorder=3)
    b.axhline(0, color=INK, lw=1)
    b.axhspan(-0.3, 0, color=RED, alpha=0.06)
    b.text(3.25, -0.012, "timing FAIL (WNS < 0)", color=RED, fontsize=8.5, va="top", ha="right")
    b.set_xlim(4.12, 3.2)
    b.set_ylim(-0.28, 0.25)
    b.set_xlabel("Target clock period (ns)  <- faster")
    b.set_ylabel("Post-route WNS (ns)")
    b.set_title("After: -DOPT_LB_PART, 17 equal-effort runs", loc="left", fontsize=10)
    h = [Patch(color=GRAY, label="R1f (published)"), Patch(color=ORANGE, label="Tile 0.45 + OPT_LB_PART"),
         Patch(color=AQUA, label="Tile 0.30 + OPT_LB_PART"),
         Line2D([], [], marker="o", ls="", color=SUB, label="Default"),
         Line2D([], [], marker="^", ls="", color=SUB, label="Explore"),
         Line2D([], [], marker="D", ls="", color=SUB, label="ExtraTimingOpt")]
    b.legend(handles=h, ncol=2, fontsize=8, loc="lower left")
    save(fig, "fig_timing_before_after.png")


# ---------------------------------------------------------------- 5. tile masks
def tile_costs():
    from utils.hls_cost import get_per_tile_cost_vector
    return list(get_per_tile_cost_vector())


def fig_masks():
    cost = tile_costs()
    assert len(cost) == 42 and sum(cost) == TOTAL, (len(cost), sum(cost))
    runs = [(f"t=0.45  s{p['seed']}", p["off_tile_indices"]) for p in SEEDS["per_seed"]]
    runs.append(("t=0.30  s42", S12B["model_checkpoint"]["off_tile_indices"]))
    fig, (top, ax) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.6], "hspace": 0.08})
    top.bar(range(42), cost, color=[ORANGE if c == 1104 else (BLUE if c == 304 else AQUA) for c in cost], width=0.8)
    top.set_ylabel("LSB cost\n(cycles/tile)")
    top.set_ylim(0, 1350)
    top.grid(axis="x", visible=False)
    top.set_title("Per-tile LSB-pass cost (top) and the frozen masks (bottom): dark = tile OFF (LSB pass skipped)", loc="left", fontsize=10)
    for i, c in enumerate(cost):
        if i in (0, 8, 22):
            top.text(i - 0.4, c + 40, f"{c:,}", fontsize=8.5)
    grid = np.zeros((len(runs), 42))
    for r, (_, off) in enumerate(runs):
        grid[r, off] = 1
    ax.imshow(grid, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#eef3fb", "#1f3a5f"]), vmin=0, vmax=1)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([r[0] for r in runs])
    ax.set_xticks(range(42))
    ax.set_xticklabels(range(42), fontsize=7)
    ax.set_xlabel("Tile index (0-5 layer1 | 6-17 layer2 | 18-41 layer3)")
    ax.set_xticks(np.arange(-0.5, 42, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(runs), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for xb in (5.5, 17.5):
        ax.axvline(xb, color="white", lw=0)
        ax.axvline(xb, ymin=0, ymax=1, color=ORANGE, lw=1.2, ls="--")
    ax.legend(handles=[Patch(color="#1f3a5f", label="OFF (LSB skipped)"), Patch(color="#eef3fb", ec=GRAY, label="ON"),
                       Patch(color=ORANGE, label="1,104 cyc"), Patch(color=BLUE, label="304 cyc"), Patch(color=AQUA, label="96 cyc")],
              ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save(fig, "fig_tile_costs_and_masks.png")


# ---------------------------------------------------------------- 6. training curves
def fig_training():
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "reports", "training_runs", "*.json")))]
    if not runs:
        print("no training_runs/*.json - skipping training figure")
        return
    col = {("0.45", 42): ORANGE, ("0.45", 43): "#f6a07a", ("0.45", 44): "#b5470f", ("0.30", 42): AQUA}
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for r in runs:
        t = f"{r['args']['target_active_cycles']:.2f}"
        h = r["epoch_history"]
        ep = [e["epoch"] for e in h]
        c = col[(t, r["seed"])]
        lab = f"target {t}, seed {r['seed']}"
        a.plot(ep, [e["test_acc"] for e in h], color=c, lw=1.6, label=lab)
        b.plot(ep, [e["cycle_active_fraction"] for e in h], color=c, lw=1.6)
    fe = runs[0]["freeze_epoch"] + 1
    for ax in (a, b):
        ax.axvline(fe, color=SUB, ls="--", lw=1)
    a.text(fe + 2, 53, "projection + freeze\n(epoch 151)", fontsize=8.5, color=SUB)
    a.set_ylim(50, 92)
    a.set_ylabel("In-loop test acc, 9,984 imgs (%)")
    a.legend(ncol=2, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.27, 0.0))
    for t, y in (("0.45", 0.45), ("0.30", 0.30)):
        b.axhline(y, color=GRAY, lw=0.8, ls=":")
        b.text(212, y + (0.02 if t == "0.45" else 0.012), f"budget {t}", fontsize=8, color=SUB)
    b.set_ylabel("Active LSB-cycle fraction")
    b.set_xlabel("Epoch")
    b.set_ylim(0.2, 0.7)
    a.set_title("250-epoch tile freeze-and-project training (Kaggle T4; reports/training_runs/)", loc="left", fontsize=10.5)
    save(fig, "fig_training_curves.png")


if __name__ == "__main__":
    fig_accuracy()
    fig_pareto()
    fig_cycles_latency()
    fig_timing()
    fig_masks()
    fig_training()
