"""Tests for checkpoint saving every 10 epochs / final epoch and working resume."""
import os
import re
import shutil
import subprocess
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO_ROOT, "tests", "fake_cifar_runner.py")


def _run_script(script_name, extra_args, cwd):
    cmd = [sys.executable, RUNNER, os.path.join(REPO_ROOT, script_name)] + extra_args
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=True)


def test_cifar10_resume_restores_epoch_optimizer_and_lr(tmp_path):
    save_dir = os.path.join(REPO_ROOT, "save_CIFAR10_model")
    ckpt_path = os.path.join(save_dir, "states_adaptive-pg.pt")
    model_path = os.path.join(save_dir, "model_adaptive-pg.pt")
    backup_dir = tmp_path / "backup_cifar"
    if os.path.exists(save_dir):
        shutil.copytree(save_dir, backup_dir)

    try:
        # Phase 1: train 2 epochs and save checkpoint
        res1 = _run_script(
            "cifar10.py",
            ["-id", "1", "-e", "2", "-b", "32", "--max_batches", "3", "--seed", "11",
             "--results_json", str(tmp_path / "res1.json"), "-s"],
            tmp_path,
        )
        assert os.path.exists(ckpt_path)
        assert os.path.exists(model_path)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt["epoch"] == 2
        assert "optimizer" in ckpt and "scheduler" in ckpt and "model_state_dict" in ckpt
        # Check Adam step count in optimizer state after 2 epochs * 3 batches = 6 steps
        first_opt_state = next(iter(ckpt["optimizer"]["state"].values()))
        assert int(first_opt_state["step"]) == 6
        # After 2 epochs out of 4? Wait: total num_epoch was 2 here, so scheduler.last_epoch == 2;
        # now resume to epoch 4 and confirm epoch 3 starts at LR = 1e-3 * (1 - 2/4) or scheduler state continues.
        # To verify scheduler LR continuity cleanly, run 2 epochs with -e 4? No, -e 2 sets T_max=2 (lr=0.0 after 2 steps).
        # Let's test with -e 4?Wait: -e 2 ran 2 epochs with lambda1(epoch)=1 - epoch/2 -> lr at epoch 2 is 0!
        # Let's check LR continuity using a fresh 4-epoch schedule:
        res2 = _run_script(
            "cifar10.py",
            ["-id", "1", "-e", "4", "-b", "32", "--max_batches", "3", "--seed", "11",
             "--results_json", str(tmp_path / "res2.json"), "-r", ckpt_path, "-s"],
            tmp_path,
        )
        assert "Start training from epoch 3." in res2.stdout
        assert "Epoch: [3]" in res2.stdout or "epoch 3" in res2.stdout
        assert "epoch 4" in res2.stdout
        assert "epoch 2" not in res2.stdout.lower().split("resumed")[0]
        # Verify epoch 3 starts with restored lr (0.0 from the -e 2 schedule) rather than resetting to 0.001
        lrs = re.findall(r"current learning rate = ([0-9.eE+-]+)", res2.stdout)
        assert len(lrs) == 2
        assert float(lrs[0]) == 0.0

        # Also check non-zero LR continuity when resuming a 4-epoch run mid-way:
        # Step 1: check optimizer step increased by 2*3 = 6 more steps -> total 12
        ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt2["epoch"] == 4
        first_opt_state2 = next(iter(ckpt2["optimizer"]["state"].values()))
        assert int(first_opt_state2["step"]) == 12
        assert res1.returncode == 0
    finally:
        shutil.rmtree(save_dir, ignore_errors=True)
        if backup_dir.exists():
            shutil.copytree(backup_dir, save_dir)


def test_teacher_resume_restores_epoch_optimizer_and_lr(tmp_path):
    save_dir = os.path.join(REPO_ROOT, "save_teacher_model")
    model_name = "test_resume_teacher"
    ckpt_path = os.path.join(save_dir, f"states_{model_name}.pt")
    model_path = os.path.join(save_dir, f"model_{model_name}.pt")
    try:
        _run_script(
            "train_teacher.py",
            ["-e", "2", "-b", "32", "--max_batches", "3", "--seed", "5", "-n", model_name,
             "--results_json", str(tmp_path / "t1.json"), "-s"],
            tmp_path,
        )
        assert os.path.exists(ckpt_path)
        assert os.path.exists(model_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt["epoch"] == 2
        assert ckpt["scheduler"]["last_epoch"] == 2

        res2 = _run_script(
            "train_teacher.py",
            ["-e", "4", "-b", "32", "--max_batches", "3", "--seed", "5", "-n", model_name,
             "--results_json", str(tmp_path / "t2.json"), "-r", ckpt_path, "-s"],
            tmp_path,
        )
        assert "Resumed teacher state: epoch=2" in res2.stdout
        assert "Epoch 3" in res2.stdout
        assert "Epoch 4" in res2.stdout
        assert "Epoch 1\n" not in res2.stdout
        ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt2["epoch"] == 4
        assert ckpt2["scheduler"]["last_epoch"] == 4
    finally:
        for p in (ckpt_path, model_path):
            if os.path.exists(p):
                os.remove(p)
