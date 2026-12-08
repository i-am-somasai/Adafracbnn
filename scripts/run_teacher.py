#!/usr/bin/env python3
"""Wrapper to train the Full Precision ResNet-20 teacher model with checks, auto-resume, and JSON output."""
import argparse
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run ResNet-20 Teacher Training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--smoke", action="store_true", help="Run 15-epoch smoke test")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="/tmp/cifar10_data")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--allow_cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    epochs = 15 if args.smoke and args.epochs == 250 else args.epochs
    out_dir = os.path.abspath(args.out_dir)

    check_preconditions(epochs, args.allow_cpu, args.data_dir, out_dir)

    save_dir = os.path.join(REPO_ROOT, "save_teacher_model_smoke" if args.smoke else "save_teacher_model")
    print(f"checkpoint dir: {save_dir}")
    ckpt_path = os.path.join(save_dir, "states_teacher.pt")
    resume_path = find_resumable_checkpoint(ckpt_path, epochs)
    results_json = os.path.join(out_dir, "results_teacher.json")
    log_path = os.path.join(out_dir, "teacher.log")

    cmd = [
        sys.executable,
        os.path.join(REPO_ROOT, "train_teacher.py"),
        "-e", str(epochs),
        "-b", str(args.batch_size),
        "-d", args.data_dir,
        "--seed", str(args.seed),
        "--save_dir", save_dir,
        "--results_json", results_json,
        "-s",
    ]
    if resume_path:
        cmd += ["-r", resume_path]
    if args.max_batches is not None:
        cmd += ["--max_batches", str(args.max_batches)]

    run_and_tee(cmd, log_path)
    copy_artifact(os.path.join(save_dir, "model_teacher.pt"), out_dir)
    copy_artifact(ckpt_path, out_dir)


if __name__ == "__main__":
    main()
