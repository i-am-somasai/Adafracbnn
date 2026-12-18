"""CPU tests for scripts/eval_full_test.py and legacy placeholder-vs-template equivalence."""
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import model.fracbnn_cifar10 as m  # noqa: E402
from scripts.eval_full_test import (  # noqa: E402
    _load_json_by_seed,
    _make_tile_t030_spec,
    _make_tile_t045_spec,
    evaluate_loader,
    load_model_strict,
    remap_legacy_placeholder_state_dict,
)
import utils.quantization as q  # noqa: E402


def test_eval_loader_scores_all_samples_once_without_drop_last():
    torch.manual_seed(0)
    n_samples = 250  # Not divisible by 100; verifies drop_last=False keeps all 250
    images = torch.rand(n_samples, 3, 8, 8)
    # Encode unique sample id in channel 0, pixel (0, 0) to verify each sample is visited once
    sample_ids = torch.arange(n_samples, dtype=torch.float32)
    images[:, 0, 0, 0] = sample_ids
    labels = torch.randint(0, 10, (n_samples,))

    seen_ids = []

    class TinyRecorderModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 4, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(4, 10),
            )

        def forward(self, x):
            seen_ids.extend(x[:, 0, 0, 0].round().long().tolist())
            return self.net(x)

    loader = DataLoader(TensorDataset(images, labels), batch_size=100, shuffle=False, drop_last=False)
    model = TinyRecorderModel()
    acc, total, upd_sparsity = evaluate_loader(model, loader, torch.device("cpu"), collect_pg=False)

    assert total == n_samples
    assert len(seen_ids) == n_samples
    assert seen_ids == list(range(n_samples))
    assert 0.0 <= acc <= 100.0
    assert upd_sparsity is None


def test_load_model_strict_fails_loudly_on_missing_or_mismatched_checkpoint(tmp_path):
    missing_spec = {
        "name": "missing",
        "arch": "binput-pg",
        "checkpoint": str(tmp_path / "does_not_exist.pt"),
    }
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_model_strict(missing_spec, batch_size=100)

    # Mismatched architecture checkpoint (teacher weights loaded into binput-pg)
    teacher_ckpt = tmp_path / "teacher.pt"
    torch.save(m.fp_resnet20(num_classes=10).state_dict(), teacher_ckpt)
    mismatched_spec = {
        "name": "mismatched",
        "arch": "binput-pg",
        "checkpoint": str(teacher_ckpt),
    }
    with pytest.raises(RuntimeError):
        load_model_strict(mismatched_spec, batch_size=100)

    # Tampered encoder.placeholder fails assertion in legacy remap
    base_sd = m.resnet20(batch_size=100, num_gpus=1, adaptive_pg=False).state_dict()
    bad_placeholder = (
        torch.arange(32, dtype=torch.float32)
        .view(1, 1, 32, 1, 1)
        .expand(128, 3, 32, 32, 32)
        .clone()
    )
    bad_placeholder[0, 0, 0, 0, 0] = 999.0
    del base_sd["encoder.template"]
    base_sd["encoder.placeholder"] = bad_placeholder
    bad_legacy_ckpt = tmp_path / "bad_legacy.pt"
    torch.save(base_sd, bad_legacy_ckpt)
    with pytest.raises(AssertionError, match="encoder.placeholder"):
        load_model_strict(
            {
                "name": "bad-legacy",
                "arch": "binput-pg",
                "checkpoint": str(bad_legacy_ckpt),
                "allow_legacy_placeholder_remap": True,
            },
            batch_size=100,
        )


def test_legacy_placeholder_vs_template_encoder_equivalence():
    torch.manual_seed(42)
    batch_size = 128
    resolution = 8
    b = int(round(255.0 / resolution))
    x = torch.rand(batch_size, 3, 32, 32)
    x[0] = 0.0
    x[1] = 1.0

    # Original cornell-zhang/FracBNN placeholder-based thermometer encoding
    placeholder = (
        torch.arange(b, dtype=torch.float32)
        .view(1, 1, b, 1, 1)
        .expand(batch_size, 3, b, 32, 32)
    )
    x_scaled = (x * 255.0).view(batch_size, 3, 1, 32, 32)
    orig_encoded = (placeholder < torch.round(x_scaled / resolution)).float()
    orig_encoded = (orig_encoded * 2.0 - 1.0).view(batch_size, b * 3, 32, 32)

    # Repository template-based InputEncoder
    repo_encoder = q.InputEncoder(input_size=(batch_size, 3, 32, 32), resolution=resolution)
    repo_encoded = repo_encoder(x)
    assert torch.equal(orig_encoded, repo_encoded)

    # Also verify full model output equivalence after legacy checkpoint remap
    net_ref = m.resnet20(batch_size=128, num_gpus=1, adaptive_pg=False)
    net_ref.eval()
    legacy_sd = net_ref.state_dict()
    del legacy_sd["encoder.template"]
    legacy_sd["encoder.placeholder"] = placeholder.clone()

    net_remapped = m.resnet20(batch_size=128, num_gpus=1, adaptive_pg=False)
    remapped_sd, key_diff = remap_legacy_placeholder_state_dict(
        legacy_sd, net_remapped.state_dict()
    )
    assert key_diff == {
        "in_checkpoint_only": ["encoder.placeholder"],
        "in_model_only": ["encoder.template"],
    }
    net_remapped.load_state_dict(remapped_sd, strict=True)
    net_remapped.eval()

    with torch.no_grad():
        assert torch.equal(net_ref(x), net_remapped(x))


def test_tile_loader_does_not_match_wrong_seed_or_target(tmp_path):
    import json

    for fname, payload in [
        ("results_adaptive-pg-kd_tile_t0.45_seed42.json", {"seed": 42, "tile_gates": True, "final_test_accuracy": 88.61, "args": {"target_active_cycles": 0.45}}),
        ("results_adaptive-pg-kd_tile_t0.45_seed43.json", {"seed": 43, "tile_gates": True, "final_test_accuracy": 89.01, "args": {"target_active_cycles": 0.45}}),
        ("results_adaptive-pg-kd_tile_t0.45_seed44.json", {"seed": 44, "tile_gates": True, "final_test_accuracy": 88.55, "args": {"target_active_cycles": 0.45}}),
        ("results_adaptive-pg-kd_tile_t0.30_seed42.json", {"seed": 42, "tile_gates": True, "final_test_accuracy": 88.03, "args": {"target_active_cycles": 0.30}}),
    ]:
        (tmp_path / fname).write_text(json.dumps(payload))

    for seed in (42, 43, 44):
        spec = _make_tile_t045_spec(str(tmp_path), seed)
        assert spec["seed"] == seed
        assert spec["checkpoint"].endswith(f"t0.45_seed{seed}.pt")
        assert spec["results_json"].endswith(f"t0.45_seed{seed}.json")

    spec30 = _make_tile_t030_spec(str(tmp_path), 42)
    assert spec30["name"] == "adaptive-pg-kd-tile-t0.30-seed42"
    assert spec30["checkpoint"].endswith("t0.30_seed42.pt")
    assert spec30["results_json"].endswith("t0.30_seed42.json")

    with pytest.raises(FileNotFoundError):
        _load_json_by_seed(str(tmp_path), "results_adaptive-pg-kd_tile_t0.45", expected_seed=45, tile_gates=True, target_active_cycles=0.45)
