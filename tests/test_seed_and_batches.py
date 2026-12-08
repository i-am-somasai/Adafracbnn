"""Tests for --seed reproducibility and --max_batches capping."""
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO_ROOT, "tests", "fake_cifar_runner.py")


def _run_script(script_name, extra_args, cwd):
    cmd = [sys.executable, RUNNER, os.path.join(REPO_ROOT, script_name)] + extra_args
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=True)
    return res.stdout + "\n" + res.stderr


def _extract_train_loss(output):
    matches = re.findall(r"Epoch \[\d+\] Train Loss: ([0-9.]+)", output)
    assert matches, f"No Train Loss found in output:\n{output}"
    return [float(m) for m in matches]


def test_cifar10_seed_reproducibility_and_max_batches(tmp_path):
    args_seed42 = ["-id", "1", "-e", "1", "-b", "32", "--max_batches", "5", "--seed", "42"]
    out_a = _run_script("cifar10.py", args_seed42, tmp_path)
    out_b = _run_script("cifar10.py", args_seed42, tmp_path)
    out_diff = _run_script(
        "cifar10.py",
        ["-id", "1", "-e", "1", "-b", "32", "--max_batches", "5", "--seed", "99"],
        tmp_path,
    )

    loss_a = _extract_train_loss(out_a)
    loss_b = _extract_train_loss(out_b)
    loss_diff = _extract_train_loss(out_diff)

    assert loss_a == loss_b
    assert loss_a != loss_diff


def test_teacher_seed_reproducibility(tmp_path):
    args_seed42 = ["-e", "1", "-b", "32", "--max_batches", "5", "--seed", "42"]
    out_a = _run_script("train_teacher.py", args_seed42, tmp_path)
    out_b = _run_script("train_teacher.py", args_seed42, tmp_path)
    out_diff = _run_script(
        "train_teacher.py",
        ["-e", "1", "-b", "32", "--max_batches", "5", "--seed", "99"],
        tmp_path,
    )

    assert _extract_train_loss(out_a) == _extract_train_loss(out_b)
    assert _extract_train_loss(out_a) != _extract_train_loss(out_diff)
