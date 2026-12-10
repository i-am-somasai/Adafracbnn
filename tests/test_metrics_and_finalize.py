"""Tests for hardware metrics, 672-gate export order, results JSON, and finalize_budget.py."""
import json
import os
import subprocess
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO_ROOT, "tests", "fake_cifar_runner.py")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.fracbnn_cifar10 import fp_resnet20, resnet20  # noqa: E402
from scripts.export_hls_data import (  # noqa: E402
    EXPECTED_LAYER_ORDER as EXPORT_LAYER_ORDER,
    audit_fixwt_headers,
    extract_folded_params,
    fold_batchnorm,
    pack_conv_weights,
    verify_exported_hls_data,
    verify_gate_integrity,
    write_hls_headers,
)
from scripts.finalize_budget import apply_topk_hard_gates  # noqa: E402
import utils.metrics as metrics_util  # noqa: E402


EXPECTED_LAYER_ORDER = [
    f"layer{layer}.{block}.conv{conv}"
    for layer in (1, 2, 3)
    for block in (0, 1, 2)
    for conv in (1, 2)
]


def test_export_order_672_gates():
    net = resnet20(batch_size=32, num_gpus=1, adaptive_pg=True, target_sparsity=0.15)
    layers = metrics_util.get_adaptive_pg_layers(net)
    names = [name for name, _ in layers]
    assert names == EXPECTED_LAYER_ORDER
    assert EXPORT_LAYER_ORDER == EXPECTED_LAYER_ORDER
    total_gates = sum(mod.gate_logits.numel() for _, mod in layers)
    assert total_gates == 672

    # Verify extract_folded_params exports gates in exact network execution order
    with torch.no_grad():
        for idx, (_, mod) in enumerate(layers):
            mod.gate_logits.copy_(torch.full((mod.out_channels,), float(idx) - 8.5))
    params, gate_mask = extract_folded_params(net)
    assert gate_mask.shape == (672,)
    offset = 0
    for idx, (_, mod) in enumerate(layers):
        c = mod.out_channels
        expected_prob = float(torch.sigmoid(torch.tensor(float(idx) - 8.5)).item())
        assert abs(float(gate_mask[offset:offset + c].mean()) - expected_prob) < 1e-6
        offset += c
    assert offset == 672
    assert params["conv1_weight"].shape == (16, 96, 3, 3)


def test_export_hls_data_bn_folding_packing_and_roundtrip(tmp_path):
    import numpy as np

    torch.manual_seed(123)
    net = resnet20(batch_size=4, num_gpus=1, adaptive_pg=True, target_sparsity=0.15)
    # Give BN non-trivial running stats (scaled realistically so activations stay O(1)) and distinct gate signs
    with torch.no_grad():
        for name, mod in net.named_modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.uniform_(0.02, 0.05) if name == "bn1" else mod.weight.uniform_(0.3, 0.8)
                mod.bias.uniform_(-0.2, 0.2)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(50.0, 200.0) if name == "bn1" else mod.running_var.uniform_(1.0, 10.0)
        for idx, (_, pg) in enumerate(metrics_util.get_adaptive_pg_layers(net)):
            pg.gate_logits.fill_(3.0 if idx % 3 == 0 else -3.0)
    net.eval()

    # Check fold_batchnorm equivalence
    x_bn = torch.randn(2, 16, 8, 8)
    w_f, b_f = fold_batchnorm(net.bn1)
    y_ref = net.bn1(x_bn)
    y_fold = x_bn * torch.from_numpy(w_f).view(1, 16, 1, 1) + torch.from_numpy(b_f).view(1, 16, 1, 1)
    assert torch.max(torch.abs(y_ref - y_fold)).item() < 1e-6

    params, gate_mask = extract_folded_params(net)
    packed = pack_conv_weights(params)
    assert packed.shape == (45, 16, 3, 3)

    out_dir = tmp_path / "src"
    golden_dir = tmp_path / "golden"
    golden_dir.mkdir()
    write_hls_headers(str(out_dir), params, packed, gate_mask)

    imgs = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        encoded = (net.encoder(imgs).numpy() > 0.0).astype(np.uint8)
        logits_b4 = net(imgs).numpy().astype(np.float32)
        logits_b1 = np.concatenate([net(imgs[i:i + 1]).numpy().astype(np.float32) for i in range(4)], axis=0)
    encoded.tofile(golden_dir / "conv1_input.bin")
    logits_b1.tofile(golden_dir / "golden_logits_b1.bin")
    logits_b4.tofile(golden_dir / "golden_logits_b100.bin")

    res = verify_exported_hls_data(
        str(out_dir), str(golden_dir), net_batch=net, images=imgs, tol=1e-5, batch_size=4
    )
    assert res["gates"]["gate_i_isolated_blocks"] == "pass"
    assert res["gates"]["gate_ii_top1_100pct"] == "pass"
    assert res["gates"]["gate_iii_end_to_end"] == "pass"
    assert res["top1_agreement_vs_b1_pct"] == 100.0
    assert res["top1_agreement_vs_b100_pct"] == 100.0
    assert res["max_end_to_end_min_err"] < 1e-5
    assert res["isolated_blocks"]["max_block_err"] < 1e-5

    fixwt = audit_fixwt_headers(str(out_dir / "weights_fracnet_64.h"))
    assert fixwt["total_saturated"] == 0
    gi = verify_gate_integrity(str(out_dir / "gate_mask.cc"), net)
    assert gi["hard_gates_match_checkpoint"] is True


def test_export_hls_data_binput_pg_roundtrip(tmp_path):
    import numpy as np

    torch.manual_seed(456)
    net = resnet20(batch_size=4, num_gpus=1, adaptive_pg=False)
    with torch.no_grad():
        for name, mod in net.named_modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.uniform_(0.02, 0.05) if name == "bn1" else mod.weight.uniform_(0.3, 0.8)
                mod.bias.uniform_(-0.2, 0.2)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(50.0, 200.0) if name == "bn1" else mod.running_var.uniform_(1.0, 10.0)
    net.eval()

    params, gate_mask = extract_folded_params(net, arch="binput-pg")
    assert np.all(gate_mask == 0.0)
    assert gate_mask.shape == (672,)
    packed = pack_conv_weights(params)
    out_dir = tmp_path / "src_pg"
    golden_dir = tmp_path / "golden_pg"
    golden_dir.mkdir()
    write_hls_headers(str(out_dir), params, packed, gate_mask)

    imgs = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        encoded = (net.encoder(imgs).numpy() > 0.0).astype(np.uint8)
        logits_b4 = net(imgs).numpy().astype(np.float32)
        logits_b1 = np.concatenate([net(imgs[i:i + 1]).numpy().astype(np.float32) for i in range(4)], axis=0)
    encoded.tofile(golden_dir / "conv1_input.bin")
    logits_b1.tofile(golden_dir / "golden_logits_b1.bin")
    logits_b4.tofile(golden_dir / "golden_logits_b100.bin")

    res = verify_exported_hls_data(
        str(out_dir),
        str(golden_dir),
        net_batch=net,
        images=imgs,
        tol=1e-5,
        batch_size=4,
        arch="binput-pg",
    )
    assert res["gates"]["gate_i_isolated_blocks"] == "pass"
    assert res["gates"]["gate_ii_top1_100pct"] == "pass"
    assert res["gates"]["gate_iii_end_to_end"] == "pass"
    gi = verify_gate_integrity(str(out_dir / "gate_mask.cc"), net, arch="binput-pg")
    assert gi["gates_on"] == 0
    assert res["fragile_matched_variant_counts"] == {"batch1": 0, "batch100": 0}


def test_effective_bits_and_off_tiles_synthetic():
    net = resnet20(batch_size=32, num_gpus=1, adaptive_pg=True, target_sparsity=0.15)
    net.set_temperature(1.0)
    layers = metrics_util.get_adaptive_pg_layers(net)

    # Case 1: all gates off -> effective_bits = 1.0, off_16ch_tiles = 42/42
    with torch.no_grad():
        for _, mod in layers:
            mod.gate_logits.fill_(-5.0)
    m_off = metrics_util.compute_adaptive_gate_metrics(net)
    assert m_off["effective_bits"] == 1.0
    assert m_off["off_16ch_tiles"] == 42
    assert m_off["total_16ch_tiles"] == 42
    assert m_off["undecided_gate_fraction"] == 0.0

    # Case 2: all gates on -> effective_bits = 2.0, off_16ch_tiles = 0/42
    with torch.no_grad():
        for _, mod in layers:
            mod.gate_logits.fill_(5.0)
    m_on = metrics_util.compute_adaptive_gate_metrics(net)
    assert m_on["effective_bits"] == 2.0
    assert m_on["off_16ch_tiles"] == 0

    # Case 3: only layer3 on; also test partial 16-ch tile in layer2.0.conv1 (1st tile on, 2nd off)
    with torch.no_grad():
        for name, mod in layers:
            if name.startswith("layer3."):
                mod.gate_logits.fill_(5.0)
            else:
                mod.gate_logits.fill_(-5.0)
    # Exact ResNet-20 ops:
    # layer1: 6 * (16*16*9*32*32) = 14,155,776
    # layer2: (32*16*9*16*16) + 5*(32*32*9*16*16) = 1,179,648 + 11,796,480 = 12,976,128
    # layer3: (64*32*9*8*8) + 5*(64*64*9*8*8) = 1,179,648 + 11,796,480 = 12,976,128
    total_ops = 14155776.0 + 12976128.0 + 12976128.0
    expected_eff = 1.0 + 12976128.0 / total_ops
    m_l3 = metrics_util.compute_adaptive_gate_metrics(net)
    assert abs(m_l3["effective_bits"] - expected_eff) < 1e-6
    assert m_l3["off_16ch_tiles"] == 6 + 12  # layer1 (6) + layer2 (12)

    # Activate 1 channel in first 16-ch tile of layer2.0.conv1 -> 1 fewer off tile
    with torch.no_grad():
        dict(layers)["layer2.0.conv1"].gate_logits[0] = 5.0
    m_partial = metrics_util.compute_adaptive_gate_metrics(net)
    assert m_partial["off_16ch_tiles"] == 6 + 11


def test_finalize_budget_keeps_exact_k_per_layer_and_freezes_gates(tmp_path):
    torch.manual_seed(0)
    net = resnet20(batch_size=32, num_gpus=1, adaptive_pg=True, target_sparsity=0.15)
    per_layer_k = apply_topk_hard_gates(net, target_sparsity=0.15)
    for name, mod in metrics_util.get_adaptive_pg_layers(net):
        expected_k = 2 if "layer1" in name else (5 if "layer2" in name else 10)
        assert per_layer_k[name] == expected_k
        hard = mod.get_hard_gates()
        assert int(hard.sum().item()) == expected_k
        assert not mod.gate_logits.requires_grad

    # End-to-end CLI check on synthetic data (with KD teacher)
    ckpt_path = tmp_path / "student.pt"
    teacher_path = tmp_path / "teacher.pt"
    out_dir = tmp_path / "out_fin"
    torch.save(net.state_dict(), ckpt_path)
    torch.save(fp_resnet20(num_classes=10).state_dict(), teacher_path)

    cmd = [
        sys.executable, RUNNER,
        os.path.join(REPO_ROOT, "scripts", "finalize_budget.py"),
        "--checkpoint", str(ckpt_path),
        "--teacher_path", str(teacher_path),
        "--epochs", "2",
        "--batch_size", "32",
        "--max_batches", "2",
        "--seed", "42",
        "--out_dir", str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert "GATE CHECK: PASS" in res.stdout
    json_path = out_dir / "results_adaptive-pg-kd-finalized.json"
    assert json_path.exists()
    data = json.loads(json_path.read_text())
    assert data["n_eval_images"] == 64  # 2 batches * 32
    assert data["undecided_gate_fraction"] == 0.0
    for name, frac in data["per_layer_2bit_fraction"].items():
        if "layer1" in name:
            assert abs(frac - 2 / 16) < 1e-6
        elif "layer2" in name:
            assert abs(frac - 5 / 32) < 1e-6
        else:
            assert abs(frac - 10 / 64) < 1e-6


def test_cifar10_writes_results_json_with_required_fields(tmp_path):
    json_path = tmp_path / "res_adaptive.json"
    cmd = [
        sys.executable, RUNNER,
        os.path.join(REPO_ROOT, "cifar10.py"),
        "-id", "1", "-e", "1", "-b", "32", "--max_batches", "2", "--seed", "7",
        "--results_json", str(json_path),
    ]
    subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert json_path.exists()
    data = json.loads(json_path.read_text())
    for key in [
        "arch", "final_test_accuracy", "best_test_accuracy_ref", "n_eval_images",
        "update_sparsity", "overall_2bit_fraction", "per_layer_2bit_fraction",
        "gate_logit_stats", "undecided_gate_fraction", "effective_bits",
        "off_16ch_tiles", "total_16ch_tiles", "seed", "args",
        "commit_hash", "gpu_name", "torch_version",
    ]:
        assert key in data, f"Missing key {key}"
    assert data["seed"] == 7
    assert data["n_eval_images"] == 64
    assert data["args"]["gate_lr"] == 0.02
    assert data["args"]["sparsity_weight"] == 1.0
    assert data["args"]["entropy_weight"] == 0.05
    assert data["total_16ch_tiles"] == 42
