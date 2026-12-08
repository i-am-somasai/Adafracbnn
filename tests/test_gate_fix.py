"""Unit tests proving the adaptive PG gate fix produces gradients and hits target budget."""
import os
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.fracbnn_cifar10 import resnet20  # noqa: E402
import utils.quantization as q  # noqa: E402


def test_gate_loss_has_nonzero_gradients_and_moves_toy_logits_to_target():
    torch.manual_seed(0)
    net = resnet20(batch_size=32, num_gpus=1, adaptive_pg=True, target_sparsity=0.15)
    gate_params = [p for n, p in net.named_parameters() if "gate_logits" in n]
    assert len(gate_params) == 18
    assert sum(p.numel() for p in gate_params) == 672

    # Check non-zero gradients at initialization (logits near 0 -> ~50% active vs 15% target)
    net.set_temperature(5.0)
    loss = 1.0 * net.get_sparsity_loss() + 0.05 * net.get_entropy_loss()
    loss.backward()
    grads = [p.grad for p in gate_params]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)

    # Optimize toy gate logits with the configured Adam gate_lr=0.02, wd=0.0 and T annealing 5.0 -> 1.0
    optimizer = torch.optim.Adam(gate_params, lr=0.02, weight_decay=0.0)
    num_steps = 600
    for step in range(num_steps):
        temp = max(5.0 - 4.0 * (step / (num_steps - 1)), 1.0)
        net.set_temperature(temp)
        optimizer.zero_grad()
        loss = 1.0 * net.get_sparsity_loss() + 0.05 * net.get_entropy_loss()
        loss.backward()
        optimizer.step()

    stats = net.get_gate_statistics()
    total_channels = sum(s["num_channels"] for s in stats)
    total_active = sum(s["active_fraction"] * s["num_channels"] for s in stats)
    total_undecided = sum(s["undecided_fraction"] * s["num_channels"] for s in stats)

    assert total_channels == 672
    overall_frac = total_active / total_channels
    overall_undecided = total_undecided / total_channels

    assert abs(overall_frac - 0.15) <= 0.05, f"Expected ~0.15, got {overall_frac:.4f}"
    assert overall_undecided < 0.05, f"Expected <0.05 undecided, got {overall_undecided:.4f}"


def test_tempered_gates_consistent_across_forward_and_stats():
    torch.manual_seed(1)
    layer = q.PGBinaryConv2d(16, 16, kernel_size=3, padding=1, adaptive_pg=True, target_sparsity=0.15)
    with torch.no_grad():
        layer.gate_logits.fill_(0.5)
    # At T=1.0, sigmoid(0.5) = 0.6225 > 0.5 -> active=1.0, undecided=0.0 (|0.6225 - 0.5| >= 0.1)
    layer.set_temperature(1.0)
    s1 = layer.get_gate_stats()
    assert abs(s1["gate_mean"] - torch.sigmoid(torch.tensor(0.5)).item()) < 1e-5
    assert s1["undecided_fraction"] == 0.0

    # At T=5.0, sigmoid(0.5/5.0) = sigmoid(0.1) = 0.525 -> undecided=1.0 (|0.525 - 0.5| < 0.1)
    layer.set_temperature(5.0)
    s5 = layer.get_gate_stats()
    assert abs(s5["gate_mean"] - torch.sigmoid(torch.tensor(0.1)).item()) < 1e-5
    assert s5["undecided_fraction"] == 1.0
    assert torch.equal(layer.get_hard_gates(), torch.ones(16))


def test_optimizer_separates_gate_logits_with_zero_weight_decay():
    sys_argv_bak = sys.argv[:]
    try:
        sys.argv = ["cifar10.py", "-id", "1"]
        import cifar10

        net = cifar10.generate_model("adaptive-pg")
        opt = cifar10.build_optimizer(net, base_lr=1e-3, weight_decay=1e-5, gate_lr=0.02)
        assert len(opt.param_groups) == 2
        assert opt.param_groups[0]["lr"] == 1e-3
        assert opt.param_groups[0]["weight_decay"] == 1e-5
        assert opt.param_groups[1]["lr"] == 0.02
        assert opt.param_groups[1]["weight_decay"] == 0.0
        assert sum(p.numel() for p in opt.param_groups[1]["params"]) == 672
    finally:
        sys.argv = sys_argv_bak
