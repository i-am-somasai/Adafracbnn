"""Tests for strict teacher validation on -id 2 and weights_only=False loading."""
import os
import subprocess
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO_ROOT, "tests", "fake_cifar_runner.py")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.fracbnn_cifar10 import fp_resnet20, resnet20  # noqa: E402


def _run_cifar10(extra_args, cwd):
    cmd = [sys.executable, RUNNER, os.path.join(REPO_ROOT, "cifar10.py")] + extra_args
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def test_kd_missing_teacher_raises_error(tmp_path):
    res_none = _run_cifar10(["-id", "2", "-e", "1", "-b", "32", "--max_batches", "1"], tmp_path)
    assert res_none.returncode != 0
    assert "FileNotFoundError" in res_none.stderr

    missing_path = tmp_path / "does_not_exist.pt"
    res_missing = _run_cifar10(
        ["-id", "2", "-e", "1", "-b", "32", "--max_batches", "1", "-tp", str(missing_path)],
        tmp_path,
    )
    assert res_missing.returncode != 0
    assert "FileNotFoundError" in res_missing.stderr


def test_kd_mismatched_teacher_fails_strict_load(tmp_path):
    bad_teacher = tmp_path / "bad_teacher.pt"
    student = resnet20(batch_size=32, num_gpus=1, adaptive_pg=True)
    torch.save(student.state_dict(), bad_teacher)

    res = _run_cifar10(
        ["-id", "2", "-e", "1", "-b", "32", "--max_batches", "1", "-tp", str(bad_teacher)],
        tmp_path,
    )
    assert res.returncode != 0
    assert "RuntimeError" in res.stderr or "Error(s) in loading state_dict" in res.stderr


def test_kd_valid_teacher_loads_and_runs(tmp_path):
    teacher_path = tmp_path / "teacher.pt"
    teacher = fp_resnet20(num_classes=10)
    torch.save(teacher.state_dict(), teacher_path)

    res = _run_cifar10(
        ["-id", "2", "-e", "1", "-b", "32", "--max_batches", "2", "--seed", "7", "-tp", str(teacher_path)],
        tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert "Successfully loaded pretrained teacher weights (strict=True)" in res.stdout
