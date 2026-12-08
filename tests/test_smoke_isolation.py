"""Tests for smoke vs full checkpoint isolation, full auto-resume, and notebook teacher discovery."""
import json
import os
import shutil
import subprocess
import sys
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _make_fake_cifar_env(tmp_path):
    """Create a temporary sitecustomize.py that stubs torchvision.datasets.CIFAR10 in child processes."""
    fake_pkg = tmp_path / "fake_site"
    fake_pkg.mkdir(parents=True, exist_ok=True)
    site_code = (
        "import os, sys\n"
        f"repo = {REPO_ROOT!r}\n"
        "if repo not in sys.path:\n"
        "    sys.path.insert(0, repo)\n"
        "import torchvision.datasets\n"
        "from tests.fake_cifar_runner import SyntheticCIFAR10\n"
        "torchvision.datasets.CIFAR10 = SyntheticCIFAR10\n"
    )
    (fake_pkg / "sitecustomize.py").write_text(site_code)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{fake_pkg}:{REPO_ROOT}" + (f":{existing_pp}" if existing_pp else "")
    return env


def _run_wrapper(script_rel, args, env):
    cmd = [sys.executable, os.path.join(REPO_ROOT, script_rel)] + args
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True)


def _backup_and_clean(dirs, backup_root):
    backups = {}
    for d in dirs:
        full = os.path.join(REPO_ROOT, d)
        if os.path.exists(full):
            b = os.path.join(str(backup_root), d)
            shutil.copytree(full, b)
            backups[full] = b
            shutil.rmtree(full)
    return backups


def _restore_dirs(dirs, backups):
    for d in dirs:
        full = os.path.join(REPO_ROOT, d)
        shutil.rmtree(full, ignore_errors=True)
    for full, b in backups.items():
        shutil.copytree(b, full)


def test_smoke_then_full_adaptive_does_not_resume_from_smoke(tmp_path):
    dirs = ["save_CIFAR10_model", "save_CIFAR10_model_smoke"]
    backups = _backup_and_clean(dirs, tmp_path / "bak")
    env = _make_fake_cifar_env(tmp_path)
    smoke_out = tmp_path / "out_smoke"
    full_out = tmp_path / "out_full"

    try:
        res_smoke = _run_wrapper(
            "scripts/run_adaptive_pg.py",
            ["--smoke", "--epochs", "2", "--max_batches", "2", "--batch_size", "32",
             "--allow_cpu", "--out_dir", str(smoke_out), "--seed", "42"],
            env,
        )
        expected_smoke_dir = os.path.join(REPO_ROOT, "save_CIFAR10_model_smoke")
        expected_full_dir = os.path.join(REPO_ROOT, "save_CIFAR10_model")
        assert f"checkpoint dir: {expected_smoke_dir}" in res_smoke.stdout
        assert os.path.isfile(os.path.join(expected_smoke_dir, "states_adaptive-pg.pt"))
        assert not os.path.exists(expected_full_dir)

        res_full = _run_wrapper(
            "scripts/run_adaptive_pg.py",
            ["--epochs", "3", "--max_batches", "2", "--batch_size", "32",
             "--allow_cpu", "--out_dir", str(full_out), "--seed", "42"],
            env,
        )
        assert f"checkpoint dir: {expected_full_dir}" in res_full.stdout
        assert "Found resumable checkpoint" not in res_full.stdout
        assert "@ Resumed training state" not in res_full.stdout
        assert "Start training from epoch 1." in res_full.stdout

        smoke_ckpt = torch.load(
            os.path.join(expected_smoke_dir, "states_adaptive-pg.pt"),
            map_location="cpu", weights_only=False,
        )
        full_ckpt = torch.load(
            os.path.join(expected_full_dir, "states_adaptive-pg.pt"),
            map_location="cpu", weights_only=False,
        )
        assert smoke_ckpt["epoch"] == 2
        assert full_ckpt["epoch"] == 3
    finally:
        _restore_dirs(dirs, backups)


def test_smoke_writes_only_to_smoke_dir_for_teacher_and_kd(tmp_path):
    dirs = ["save_teacher_model", "save_teacher_model_smoke", "save_CIFAR10_model", "save_CIFAR10_model_smoke"]
    backups = _backup_and_clean(dirs, tmp_path / "bak")
    env = _make_fake_cifar_env(tmp_path)

    try:
        res_t = _run_wrapper(
            "scripts/run_teacher.py",
            ["--smoke", "--epochs", "1", "--max_batches", "2", "--batch_size", "32",
             "--allow_cpu", "--out_dir", str(tmp_path / "out_t"), "--seed", "7"],
            env,
        )
        t_smoke_dir = os.path.join(REPO_ROOT, "save_teacher_model_smoke")
        assert f"checkpoint dir: {t_smoke_dir}" in res_t.stdout
        assert os.path.isfile(os.path.join(t_smoke_dir, "states_teacher.pt"))
        assert not os.path.exists(os.path.join(REPO_ROOT, "save_teacher_model"))

        teacher_pt = tmp_path / "out_t" / "model_teacher.pt"
        res_kd = _run_wrapper(
            "scripts/run_adaptive_pg_kd.py",
            ["--smoke", "--epochs", "1", "--max_batches", "2", "--batch_size", "32",
             "--teacher_path", str(teacher_pt), "--allow_cpu",
             "--out_dir", str(tmp_path / "out_kd"), "--seed", "7"],
            env,
        )
        c_smoke_dir = os.path.join(REPO_ROOT, "save_CIFAR10_model_smoke")
        assert f"checkpoint dir: {c_smoke_dir}" in res_kd.stdout
        assert os.path.isfile(os.path.join(c_smoke_dir, "states_adaptive-pg-kd.pt"))
        assert not os.path.exists(os.path.join(REPO_ROOT, "save_CIFAR10_model"))
    finally:
        _restore_dirs(dirs, backups)


def test_interrupted_full_run_still_auto_resumes(tmp_path):
    dirs = ["save_CIFAR10_model"]
    backups = _backup_and_clean(dirs, tmp_path / "bak")
    env = _make_fake_cifar_env(tmp_path)
    out_dir = tmp_path / "out_resume"

    try:
        _run_wrapper(
            "scripts/run_adaptive_pg.py",
            ["--epochs", "2", "--max_batches", "2", "--batch_size", "32",
             "--allow_cpu", "--out_dir", str(out_dir), "--seed", "42"],
            env,
        )
        res_resume = _run_wrapper(
            "scripts/run_adaptive_pg.py",
            ["--epochs", "4", "--max_batches", "2", "--batch_size", "32",
             "--allow_cpu", "--out_dir", str(out_dir), "--seed", "42"],
            env,
        )
        expected_dir = os.path.join(REPO_ROOT, "save_CIFAR10_model")
        assert f"checkpoint dir: {expected_dir}" in res_resume.stdout
        assert "Found resumable checkpoint" in res_resume.stdout
        assert "Start training from epoch 3." in res_resume.stdout

        ckpt = torch.load(
            os.path.join(expected_dir, "states_adaptive-pg.pt"),
            map_location="cpu", weights_only=False,
        )
        assert ckpt["epoch"] == 4
    finally:
        _restore_dirs(dirs, backups)


def _load_resolve_teacher_path():
    nb = json.loads(open(os.path.join(REPO_ROOT, "kaggle_run.ipynb")).read())
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if "def resolve_teacher_path(" in src:
            ns = {"os": os}
            exec(src, ns)
            return ns["resolve_teacher_path"]
    raise AssertionError("resolve_teacher_path cell not found in kaggle_run.ipynb")


def test_resolve_teacher_path_prefers_save_teacher_model_and_rejects_ambiguous(tmp_path):
    resolve_teacher_path = _load_resolve_teacher_path()

    # 0 matches -> FileNotFoundError
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_teacher_path("", search_roots=[str(empty_root)])

    # Both results/model_teacher.pt and save_teacher_model/model_teacher.pt -> prefer save_teacher_model/
    kaggle_ds = tmp_path / "kaggle_ds"
    (kaggle_ds / "results").mkdir(parents=True)
    (kaggle_ds / "save_teacher_model").mkdir(parents=True)
    res_copy = kaggle_ds / "results" / "model_teacher.pt"
    saved_copy = kaggle_ds / "save_teacher_model" / "model_teacher.pt"
    res_copy.write_bytes(b"res")
    saved_copy.write_bytes(b"saved")
    chosen = resolve_teacher_path("", search_roots=[str(kaggle_ds)])
    assert os.path.abspath(chosen) == os.path.abspath(str(saved_copy))

    # Multiple unrelated matches (neither in save_teacher_model/) -> RuntimeError
    unrelated = tmp_path / "unrelated"
    (unrelated / "run_a").mkdir(parents=True)
    (unrelated / "run_b").mkdir(parents=True)
    (unrelated / "run_a" / "model_teacher.pt").write_bytes(b"a")
    (unrelated / "run_b" / "model_teacher.pt").write_bytes(b"b")
    with pytest.raises(RuntimeError, match="Ambiguous teacher discovery"):
        resolve_teacher_path("", search_roots=[str(unrelated)])

    # Multiple save_teacher_model/ matches -> RuntimeError
    multi_saved = tmp_path / "multi_saved"
    (multi_saved / "ds1" / "save_teacher_model").mkdir(parents=True)
    (multi_saved / "ds2" / "save_teacher_model").mkdir(parents=True)
    (multi_saved / "ds1" / "save_teacher_model" / "model_teacher.pt").write_bytes(b"1")
    (multi_saved / "ds2" / "save_teacher_model" / "model_teacher.pt").write_bytes(b"2")
    with pytest.raises(RuntimeError, match="Ambiguous teacher discovery"):
        resolve_teacher_path("", search_roots=[str(multi_saved)])
