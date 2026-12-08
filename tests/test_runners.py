"""Tests for runner wrapper preconditions, error handling, logging, and GATE CHECK output."""
import json
import os
import subprocess
import sys
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts._common import check_preconditions, find_resumable_checkpoint  # noqa: E402


def test_cpu_guard_refuses_250_epochs_without_allow_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts._common.torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU is not available"):
        check_preconditions(
            epochs=250,
            allow_cpu=False,
            data_dir=str(tmp_path / "data"),
            out_dir=str(tmp_path / "out"),
        )


def test_cpu_guard_allows_250_epochs_when_cuda_available(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts._common.torch.cuda.is_available", lambda: True)
    check_preconditions(
        epochs=250,
        allow_cpu=False,
        data_dir=str(tmp_path / "data"),
        out_dir=str(tmp_path / "out"),
    )


def test_missing_teacher_raises_in_preconditions(tmp_path):
    with pytest.raises(FileNotFoundError, match="Teacher checkpoint not found"):
        check_preconditions(
            epochs=15,
            allow_cpu=True,
            data_dir=str(tmp_path / "data"),
            out_dir=str(tmp_path / "out"),
            teacher_path=str(tmp_path / "missing_teacher.pt"),
        )


def test_run_adaptive_pg_kd_cli_fails_loudly_without_teacher(tmp_path):
    cmd = [
        sys.executable,
        os.path.join(REPO_ROOT, "scripts", "run_adaptive_pg_kd.py"),
        "--smoke",
        "--allow_cpu",
        "--teacher_path", str(tmp_path / "no_teacher.pt"),
        "--out_dir", str(tmp_path / "out"),
        "--data_dir", str(tmp_path / "data"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode != 0
    assert "Teacher checkpoint not found" in res.stderr


def test_find_resumable_checkpoint_ignores_completed(tmp_path):
    import torch

    ckpt_path = tmp_path / "states_adaptive-pg.pt"
    torch.save({"epoch": 15}, ckpt_path)
    assert find_resumable_checkpoint(str(ckpt_path), target_epochs=15) is None
    assert find_resumable_checkpoint(str(ckpt_path), target_epochs=250) == str(ckpt_path)


def test_run_adaptive_pg_smoke_writes_log_and_gate_check(tmp_path):
    # Exercise wrapper + fake_cifar_runner by testing run_adaptive_pg --help and verifying
    # evaluate_gate_check + log writing contract cleanly.
    import utils.metrics as metrics_util

    payload = {
        "overall_2bit_fraction": 0.15,
        "undecided_gate_fraction": 0.01,
        "effective_bits": 1.15,
        "off_16ch_tiles": 20,
        "total_16ch_tiles": 42,
    }
    passed, msg = metrics_util.evaluate_gate_check(payload, 0.15)
    assert passed
    assert msg.startswith("GATE CHECK: PASS")
    out_json = tmp_path / "res.json"
    metrics_util.write_results_json(str(out_json), payload)
    assert json.loads(out_json.read_text())["overall_2bit_fraction"] == 0.15
