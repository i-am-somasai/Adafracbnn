#!/usr/bin/env python3
"""Wrapper to train Adaptive-PG with Knowledge Distillation, with checks, auto-resume, JSON, and GATE CHECK."""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts._common import (  # noqa: E402
    check_preconditions,
    copy_artifact,
    find_resumable_checkpoint,
    run_and_tee,
)
import utils.metrics as metrics_util  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run Adaptive-PG-KD Ada-FracBNN Training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--smoke", action="store_true", help="Run 15-epoch smoke test")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="/tmp/cifar10_data")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--teacher_path", "-tp", type=str, required=True)
    parser.add_argument("--target_sparsity", type=float, default=0.15)
    parser.add_argument("--gate_lr", type=float, default=0.02)
    parser.add_argument("--sparsity_weight", type=float, default=1.0)
    parser.add_argument("--entropy_weight", type=float, default=0.05)
    parser.add_argument("--kd_temperature", type=float, default=4.0)
    parser.add_argument("--kd_alpha", type=float, default=0.7)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--allow_cpu", action="store_true")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--tile_gates", action="store_true")
    parser.add_argument("--tile_gate_init", type=float, default=None)
    parser.add_argument("--budget_mode", type=str, default="channels", choices=["channels", "cycles"])
    parser.add_argument("--target_active_cycles", type=float, default=None)
    parser.add_argument("--tile_freeze_frac", type=float, default=None)
    parser.add_argument("--tile_ema_decay", type=float, default=0.8)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.budget_mode == "cycles" and args.target_active_cycles is None:
        raise ValueError("--target_active_cycles is required when --budget_mode='cycles'")
    if not (0.0 <= args.tile_ema_decay < 1.0):
        raise ValueError(f"--tile_ema_decay must be in [0.0, 1.0), got {args.tile_ema_decay}")
    if args.tile_freeze_frac is not None:
        if not (0.0 < args.tile_freeze_frac < 1.0):
            raise ValueError(f"--tile_freeze_frac must satisfy 0 < F < 1, got {args.tile_freeze_frac}")
        if not (args.tile_gates and args.budget_mode == "cycles"):
            raise ValueError("--tile_freeze_frac requires --tile_gates and --budget_mode='cycles'")
    epochs = 15 if args.smoke and args.epochs == 250 else args.epochs
    out_dir = os.path.abspath(args.out_dir)

    check_preconditions(
        epochs, args.allow_cpu, args.data_dir, out_dir, teacher_path=args.teacher_path
    )

    if args.save_dir is not None:
        save_dir = os.path.abspath(args.save_dir)
    else:
        save_dir = os.path.join(REPO_ROOT, "save_CIFAR10_model_smoke" if args.smoke else "save_CIFAR10_model")
    print(f"checkpoint dir: {save_dir}")
    ckpt_path = os.path.join(save_dir, "states_adaptive-pg-kd.pt")
    resume_path = find_resumable_checkpoint(ckpt_path, epochs)
    tag = "adaptive-pg-kd_smoke" if args.smoke else "adaptive-pg-kd"
    results_json = os.path.join(out_dir, f"results_{tag}.json")
    log_path = os.path.join(out_dir, f"{tag}.log")

    cmd = [
        sys.executable,
        os.path.join(REPO_ROOT, "cifar10.py"),
        "-id", "2",
        "-e", str(epochs),
        "-b", str(args.batch_size),
        "-d", args.data_dir,
        "-tp", args.teacher_path,
        "-ts", str(args.target_sparsity),
        "-glr", str(args.gate_lr),
        "-sw", str(args.sparsity_weight),
        "-ew", str(args.entropy_weight),
        "-temp", str(args.kd_temperature),
        "-alpha", str(args.kd_alpha),
        "--seed", str(args.seed),
        "--save_dir", save_dir,
        "--results_json", results_json,
        "-s",
    ]
    if args.tile_gates:
        cmd.append("--tile_gates")
    if args.tile_gate_init is not None:
        cmd += ["--tile_gate_init", str(args.tile_gate_init)]
    if args.budget_mode != "channels":
        cmd += ["--budget_mode", args.budget_mode]
    if args.target_active_cycles is not None:
        cmd += ["--target_active_cycles", str(args.target_active_cycles)]
    if args.tile_freeze_frac is not None:
        cmd += ["--tile_freeze_frac", str(args.tile_freeze_frac)]
        cmd += ["--tile_ema_decay", str(args.tile_ema_decay)]
    if resume_path:
        cmd += ["-r", resume_path]
    if args.max_batches is not None:
        cmd += ["--max_batches", str(args.max_batches)]

    run_and_tee(cmd, log_path)
    copy_artifact(
        os.path.join(save_dir, "model_adaptive-pg-kd.pt"),
        out_dir,
        dst_name=f"model_{tag}.pt",
    )
    copy_artifact(ckpt_path, out_dir, dst_name=f"states_{tag}.pt")

    with open(results_json, "r") as f:
        payload = json.load(f)
    _, gate_msg = metrics_util.evaluate_gate_check(
        payload,
        args.target_sparsity,
        budget_mode=args.budget_mode,
        target_active_cycles=args.target_active_cycles,
    )
    print(gate_msg)
    with open(log_path, "a") as lf:
        lf.write(gate_msg + "\n")


if __name__ == "__main__":
    main()
