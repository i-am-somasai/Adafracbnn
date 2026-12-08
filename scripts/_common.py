"""Shared precondition checks, checkpoint auto-resume, logging tee, and execution helpers."""
import os
import shutil
import subprocess
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_preconditions(epochs, allow_cpu, data_dir, out_dir, teacher_path=None):
    """Validate GPU availability (for long runs), writable paths, and optional teacher file."""
    if not torch.cuda.is_available():
        if epochs >= 250 and not allow_cpu:
            raise RuntimeError(
                f"CUDA GPU is not available; refusing to run {epochs} epochs on CPU. "
                "Fix: enable GPU in Kaggle (Settings -> Accelerator -> GPU), or pass "
                "--smoke (15 epochs) or --allow_cpu to override."
            )
        print(f"WARNING: Running on CPU (epochs={epochs}). Training will be slow.")

    try:
        os.makedirs(data_dir, exist_ok=True)
        probe = os.path.join(data_dir, ".write_test")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
    except OSError as exc:
        raise PermissionError(
            f"Data directory '{data_dir}' is not writable ({exc}). "
            "Fix: pass --data_dir to a writable path (e.g. /kaggle/working/data or /tmp/cifar10_data)."
        ) from exc

    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        raise PermissionError(
            f"Output directory '{out_dir}' is not writable ({exc}). "
            "Fix: pass --out_dir to a writable directory."
        ) from exc

    if teacher_path is not None:
        if not teacher_path or not os.path.isfile(teacher_path):
            raise FileNotFoundError(
                f"Teacher checkpoint not found at '{teacher_path}'. "
                "Fix: run scripts/run_teacher.py (STAGE='teacher') first and pass --teacher_path <path>."
            )


def find_resumable_checkpoint(ckpt_path, target_epochs):
    """Return ckpt_path if it exists and recorded epoch < target_epochs, else None."""
    if not os.path.exists(ckpt_path):
        return None
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_epoch = int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    except Exception as exc:
        print(f"WARNING: Could not inspect checkpoint {ckpt_path} ({exc}); starting fresh.")
        return None

    if 0 < saved_epoch < target_epochs:
        print(f"Found resumable checkpoint at {ckpt_path} (epoch {saved_epoch}/{target_epochs}).")
        return ckpt_path
    print(
        f"Existing checkpoint {ckpt_path} is at epoch {saved_epoch} (target={target_epochs}); "
        "not auto-resuming."
    )
    return None


def run_and_tee(cmd, log_path):
    """Execute command in REPO_ROOT, streaming combined stdout/stderr to console and log_path."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print(f"Running: {' '.join(cmd)}")
    print(f"Logging to: {log_path}")

    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def copy_artifact(src_path, dst_dir, dst_name=None):
    """Copy model/checkpoint file into dst_dir if src_path exists."""
    if os.path.exists(src_path):
        os.makedirs(dst_dir, exist_ok=True)
        name = dst_name or os.path.basename(src_path)
        dst = os.path.join(dst_dir, name)
        shutil.copy2(src_path, dst)
        print(f"Copied {src_path} -> {dst}")
        return dst
    return None
