"""Unit and CPU-smoke tests for Stage T1 tile-aligned, cycle-weighted gate budget."""
import json
import os
import subprocess
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO_ROOT, "tests", "fake_cifar_runner.py")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.fracbnn_cifar10 import fp_resnet20, resnet20  # noqa: E402
from scripts.eval_full_test import load_model_strict  # noqa: E402
from scripts.export_hls_data import (  # noqa: E402
    assert_gate_mask_tile_uniform,
    extract_folded_params,
    pack_conv_weights,
    verify_exported_hls_data,
    verify_gate_integrity,
    write_hls_headers,
)
from utils.hls_cost import (  # noqa: E402
    derive_hls_tile_costs,
    format_hls_tile_cost_table,
    get_per_tile_cost_vector,
    solve_tile_knapsack_dp,
)
import utils.metrics as metrics_util  # noqa: E402


def test_hls_cost_table_sums_derived_from_source():
    records = derive_hls_tile_costs(REPO_ROOT)
    assert len(records) == 18
    assert sum(r.num_tiles for r in records) == 42
    assert sum(r.out_channels for r in records) == 672
    by_name = {r.conv_name: r for r in records}
    # Downsample layers pass H_fmap_in (32 for layer2.0.conv1, 16 for layer3.0.conv1)
    assert by_name["layer2.0.conv1"].h_fmap_arg == "H_fmap_in"
    assert by_name["layer2.0.conv1"].tile_cost_cycles == 1104
    assert by_name["layer3.0.conv1"].h_fmap_arg == "H_fmap_in"
    assert by_name["layer3.0.conv1"].tile_cost_cycles == 304

    l1 = sum(r.conv_lsb_cycles for r in records if r.stage == 1)
    l2 = sum(r.conv_lsb_cycles for r in records if r.stage == 2)
    l3 = sum(r.conv_lsb_cycles for r in records if r.stage == 3)
    assert l1 == 6624
    assert l2 == 5248
    assert l3 == 3136
    assert l1 + l2 + l3 == 15008
    assert sum(get_per_tile_cost_vector(REPO_ROOT)) == 15008

    table = format_hls_tile_cost_table(records)
    assert "15008" in table
    assert "6624" in table and "5248" in table and "3136" in table


def test_tile_gate_expansion_shape_and_init():
    torch.manual_seed(7)
    net_rand = resnet20(batch_size=8, num_gpus=1, adaptive_pg=True, tile_gates=True)
    layers = metrics_util.get_adaptive_pg_layers(net_rand)
    assert len(layers) == 18
    assert sum(mod.gate_logits.numel() for _, mod in layers) == 42

    for name, mod in layers:
        expected_tiles = 1 if "layer1" in name else (2 if "layer2" in name else 4)
        assert mod.gate_logits.shape == (expected_tiles,)
        soft, ste = mod._ste_gates()
        assert soft.shape == (mod.out_channels,)
        assert ste.shape == (mod.out_channels,)
        assert torch.equal(soft, mod._tempered_raw_gates().repeat_interleave(16))

    net_const = resnet20(
        batch_size=8, num_gpus=1, adaptive_pg=True, tile_gates=True, tile_gate_init=-1.25
    )
    for _, mod in metrics_util.get_adaptive_pg_layers(net_const):
        assert torch.all(mod.gate_logits == -1.25)


def test_default_flags_reproduce_old_losses_and_forward_exactly():
    torch.manual_seed(42)
    x = torch.rand(4, 3, 32, 32)
    y = torch.tensor([1, 3, 5, 7], dtype=torch.long)

    torch.manual_seed(99)
    net_old = resnet20(batch_size=4, num_gpus=1, adaptive_pg=True, target_sparsity=0.15)
    net_old.set_temperature(3.5)
    out_old = net_old(x)
    sp_old = net_old.get_sparsity_loss()
    ent_old = net_old.get_entropy_loss()
    (out_old.sum() + sp_old + ent_old).backward()

    torch.manual_seed(99)
    net_new = resnet20(
        batch_size=4,
        num_gpus=1,
        adaptive_pg=True,
        target_sparsity=0.15,
        tile_gates=False,
        tile_gate_init=None,
        budget_mode="channels",
        target_active_cycles=None,
    )
    net_new.set_temperature(3.5)
    out_new = net_new(x)
    sp_new = net_new.get_sparsity_loss()
    ent_new = net_new.get_entropy_loss()
    (out_new.sum() + sp_new + ent_new).backward()

    assert torch.equal(out_old, out_new)
    assert sp_old.item() == sp_new.item()
    assert ent_old.item() == ent_new.item()

    # Also verify exact match against pre-T1 per-channel formula
    with torch.no_grad():
        layers = [m for _, m in metrics_util.get_adaptive_pg_layers(net_old)]
        cat_ste = torch.cat([m._ste_gates()[1] for m in layers], dim=0)
        cat_soft = torch.clamp(torch.cat([m._tempered_gates() for m in layers], dim=0), 1e-6, 1.0 - 1e-6)
        manual_sp = (cat_ste.mean() - 0.15) ** 2
        manual_ent = (-(cat_soft * torch.log(cat_soft) + (1.0 - cat_soft) * torch.log(1.0 - cat_soft))).mean()
    assert abs(sp_new.item() - manual_sp.item()) < 1e-7
    assert abs(ent_new.item() - manual_ent.item()) < 1e-7

    for (n1, p1), (n2, p2) in zip(net_old.named_parameters(), net_new.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert torch.equal(p1.grad, p2.grad)


def test_cycles_budget_loss_and_gate_check():
    net = resnet20(
        batch_size=4,
        num_gpus=1,
        adaptive_pg=True,
        tile_gates=True,
        tile_gate_init=-5.0,
        budget_mode="cycles",
        target_active_cycles=0.45,
    )
    layers = dict(metrics_util.get_adaptive_pg_layers(net))
    with torch.no_grad():
        # Turn ON 1 tile in layer1.0.conv1 (1104 cycles) and 1 tile in layer3.2.conv2 (96 cycles)
        layers["layer1.0.conv1"].gate_logits[0] = 5.0
        layers["layer3.2.conv2"].gate_logits[0] = 5.0

    expected_active = 1104 + 96
    expected_frac = expected_active / 15008.0
    expected_loss = (expected_frac - 0.45) ** 2

    net.set_temperature(2.0)
    sp_loss = net.get_sparsity_loss()
    assert abs(sp_loss.item() - expected_loss) < 1e-6
    sp_loss.backward()
    for _, mod in layers.items():
        assert mod.gate_logits.grad is not None
        assert torch.isfinite(mod.gate_logits.grad).all()

    metrics = metrics_util.compute_adaptive_gate_metrics(net)
    assert metrics["active_lsb_cycles"] == expected_active
    assert metrics["total_lsb_cycles"] == 15008
    assert abs(metrics["cycle_active_fraction"] - expected_frac) < 1e-9
    assert metrics["off_16ch_tiles"] == 40
    assert abs(metrics["overall_2bit_fraction"] - (2.0 / 42.0)) < 1e-9

    # Cycle target mismatch -> FAIL even if channel fraction were ignored
    passed_fail, msg_fail = metrics_util.evaluate_gate_check(
        metrics, 0.15, budget_mode="cycles", target_active_cycles=0.45
    )
    assert not passed_fail
    assert "budget_mode=cycles" in msg_fail and "FAIL" in msg_fail

    # Within +/- 0.05 cycle target and undecided < 5% -> PASS
    passed_ok, msg_ok = metrics_util.evaluate_gate_check(
        metrics, 0.15, budget_mode="cycles", target_active_cycles=expected_frac + 0.02
    )
    assert passed_ok
    assert "PASS" in msg_ok
    assert "channel_frac=" in msg_ok and "off_tiles=40/42" in msg_ok


def test_export_tile_gates_uniform_per_16ch_tile(tmp_path):
    torch.manual_seed(321)
    net = resnet20(batch_size=4, num_gpus=1, adaptive_pg=True, tile_gates=True)
    with torch.no_grad():
        for name, mod in net.named_modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.uniform_(0.02, 0.05) if name == "bn1" else mod.weight.uniform_(0.3, 0.8)
                mod.bias.uniform_(-0.2, 0.2)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(50.0, 200.0) if name == "bn1" else mod.running_var.uniform_(1.0, 10.0)
        for idx, (_, pg) in enumerate(metrics_util.get_adaptive_pg_layers(net)):
            for t in range(pg.gate_logits.numel()):
                pg.gate_logits[t] = 3.0 if ((idx + t) % 2 == 0) else -3.0
    net.eval()

    ckpt_path = tmp_path / "tile_ckpt.pt"
    torch.save(net.state_dict(), ckpt_path)
    loaded_net, _ = load_model_strict(
        {"arch": "adaptive-pg-kd", "checkpoint": str(ckpt_path)},
        batch_size=4,
    )
    loaded_net.eval()

    params, gate_mask = extract_folded_params(loaded_net)
    assert_gate_mask_tile_uniform(gate_mask)
    bad = gate_mask.copy()
    bad[5] = 0.99 if bad[5] < 0.5 else 0.01
    with pytest.raises(AssertionError):
        assert_gate_mask_tile_uniform(bad)

    packed = pack_conv_weights(params)
    out_dir = tmp_path / "src"
    golden_dir = tmp_path / "golden"
    golden_dir.mkdir()
    write_hls_headers(str(out_dir), params, packed, gate_mask)

    imgs = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        encoded = (loaded_net.encoder(imgs).numpy() > 0.0).astype(np.uint8)
        logits_b4 = loaded_net(imgs).numpy().astype(np.float32)
        logits_b1 = np.concatenate(
            [loaded_net(imgs[i:i + 1]).numpy().astype(np.float32) for i in range(4)], axis=0
        )
    encoded.tofile(golden_dir / "conv1_input.bin")
    logits_b1.tofile(golden_dir / "golden_logits_b1.bin")
    logits_b4.tofile(golden_dir / "golden_logits_b100.bin")

    gi = verify_gate_integrity(str(out_dir / "gate_mask.cc"), loaded_net)
    assert gi["tile_gates"] is True
    assert gi["tile_uniformity_verified"] is True
    res = verify_exported_hls_data(
        str(out_dir), str(golden_dir), net_batch=loaded_net, images=imgs, tol=1e-5, batch_size=4
    )
    assert res["gates"]["gate_ii_top1_100pct"] == "pass"


def test_run_adaptive_pg_kd_smoke_default_and_tile_forwarding(tmp_path, monkeypatch):
    import scripts.run_adaptive_pg_kd as runner_mod

    teacher_path = tmp_path / "teacher.pt"
    torch.save(fp_resnet20(num_classes=10).state_dict(), teacher_path)

    captured = []

    def run_via_fake_cifar(cmd, log_path):
        captured.append(list(cmd))
        fake_cmd = [sys.executable, RUNNER] + list(cmd[1:])
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        res = subprocess.run(fake_cmd, capture_output=True, text=True, check=True)
        with open(log_path, "w") as lf:
            lf.write(res.stdout)
            lf.write(res.stderr)

    monkeypatch.setattr(runner_mod, "run_and_tee", run_via_fake_cifar)

    # 1. Default behavior smoke command (channels mode, no tile flags)
    out_def = tmp_path / "out_default"
    save_def = tmp_path / "save_default"
    runner_mod.main([
        "--smoke", "--allow_cpu", "--epochs", "1", "--batch_size", "32", "--max_batches", "2",
        "--seed", "42", "--teacher_path", str(teacher_path),
        "--out_dir", str(out_def), "--save_dir", str(save_def), "--data_dir", str(tmp_path / "data"),
    ])
    assert "--tile_gates" not in captured[0]
    assert "--budget_mode" not in captured[0]
    assert "--tile_freeze_frac" not in captured[0]
    assert "--tile_ema_decay" not in captured[0]
    def_log = (out_def / "adaptive-pg-kd_smoke.log").read_text()
    assert "budget_mode=cycles" not in def_log
    def_json = json.loads((out_def / "results_adaptive-pg-kd_smoke.json").read_text())
    assert def_json["tile_gates"] is False
    assert def_json["total_gate_logits"] == 672

    # 2. Tile-gated cycles-budget smoke command
    out_tile = tmp_path / "out_tile"
    save_tile = tmp_path / "save_tile"
    runner_mod.main([
        "--smoke", "--allow_cpu", "--epochs", "1", "--batch_size", "32", "--max_batches", "2",
        "--seed", "42", "--teacher_path", str(teacher_path),
        "--out_dir", str(out_tile), "--save_dir", str(save_tile), "--data_dir", str(tmp_path / "data"),
        "--tile_gates", "--tile_gate_init", "0.25",
        "--budget_mode", "cycles", "--target_active_cycles", "0.60",
        "--sparsity_weight", "30", "--entropy_weight", "3.0",
    ])
    assert "--tile_gates" in captured[1]
    assert "--budget_mode" in captured[1] and "cycles" in captured[1]
    assert "--target_active_cycles" in captured[1] and "0.6" in captured[1]
    tile_log = (out_tile / "adaptive-pg-kd_smoke.log").read_text()
    assert "HLS Gated LSB-Pass Tile Cost Table" in tile_log
    assert "Initial epoch 0 gate state: cycle_active_fraction=1.0000 (15008/15008)" in tile_log
    assert "GATE CHECK:" in tile_log and "budget_mode=cycles" in tile_log

    tile_json = json.loads((out_tile / "results_adaptive-pg-kd_smoke.json").read_text())
    assert tile_json["tile_gates"] is True
    assert tile_json["total_gate_logits"] == 42
    assert tile_json["args"]["budget_mode"] == "cycles"
    assert tile_json["args"]["target_active_cycles"] == 0.60
    assert len(tile_json["epoch_history"]) == 1
    ep0 = tile_json["epoch_history"][0]
    for k in ("cycle_active_fraction", "channel_fraction", "off_16ch_tiles", "undecided_pct"):
        assert k in ep0


def _bruteforce_knapsack(values, costs, max_budget):
    """Exact O(2^n) reference solver breaking objective ties toward strictly lower cost."""
    n = len(values)
    best_obj = -1.0
    best_cost = 0
    best_subset = []
    for mask in range(1 << n):
        subset = [i for i in range(n) if (mask >> i) & 1]
        c = sum(costs[i] for i in subset)
        if c <= max_budget:
            obj = sum(float(values[i]) for i in subset)
            if obj > best_obj or (obj == best_obj and c < best_cost):
                best_obj = obj
                best_cost = c
                best_subset = subset
    return best_subset, best_cost, best_obj


def test_knapsack_dp_matches_bruteforce_and_tie_breaks_lower_cost():
    import random

    rng = random.Random(2026)
    unit_choices = [96, 304, 1104]
    for trial in range(120):
        n = rng.randint(1, 14)
        costs = [rng.choice(unit_choices) for _ in range(n)]
        if trial % 4 == 0:
            # Force exact equal/zero values to exercise lower-cost tie breaking
            values = [rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(n)]
        else:
            values = [round(rng.uniform(0.0, 1.0), 4) for _ in range(n)]

        total_c = sum(costs)
        if trial % 5 == 0:
            # Strictly below minimum item cost -> empty set
            max_budget = min(costs) - 1.0
        elif trial % 5 == 1:
            # Exceeds sum of all costs
            max_budget = float(total_c) + 500.0
        else:
            max_budget = rng.uniform(0.0, float(total_c))

        dp_sel, dp_cost, dp_obj = solve_tile_knapsack_dp(values, costs, max_budget)
        bf_sel, bf_cost, bf_obj = _bruteforce_knapsack(values, costs, max_budget)

        assert dp_cost <= max_budget + 1e-9
        assert dp_cost == sum(costs[i] for i in dp_sel)
        assert abs(dp_obj - bf_obj) < 1e-12
        assert dp_cost == bf_cost, f"Trial {trial}: DP cost {dp_cost} != BF min cost {bf_cost}"
        assert dp_sel == sorted(dp_sel)


def test_knapsack_dp_never_exceeds_budget_on_hls_costs():
    costs = get_per_tile_cost_vector(REPO_ROOT)
    assert len(costs) == 42 and sum(costs) == 15008
    rng = np.random.RandomState(17)
    values = rng.uniform(0.05, 0.95, size=42).tolist()
    for target in (0.0, 0.005, 0.15, 0.30, 0.45, 0.60, 0.85, 1.0):
        max_budget = target * 15008.0
        sel, sel_cost, obj = solve_tile_knapsack_dp(values, costs, max_budget)
        assert sel_cost <= max_budget + 1e-9
        assert sel_cost == sum(costs[i] for i in sel)
        assert obj >= 0.0


def test_tile_freeze_and_project_4epoch_cpu_smoke(tmp_path, monkeypatch):
    import re
    import scripts.run_adaptive_pg_kd as runner_mod

    teacher_path = tmp_path / "teacher.pt"
    torch.save(fp_resnet20(num_classes=10).state_dict(), teacher_path)

    captured = []

    def run_via_fake_cifar(cmd, log_path):
        captured.append(list(cmd))
        fake_cmd = [sys.executable, RUNNER] + list(cmd[1:])
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        res = subprocess.run(fake_cmd, capture_output=True, text=True, check=True)
        with open(log_path, "w") as lf:
            lf.write(res.stdout)
            lf.write(res.stderr)

    monkeypatch.setattr(runner_mod, "run_and_tee", run_via_fake_cifar)

    out_dir = tmp_path / "out_freeze"
    save_dir = tmp_path / "save_freeze"
    runner_mod.main([
        "--allow_cpu", "--epochs", "4", "--batch_size", "32", "--max_batches", "2",
        "--seed", "42", "--teacher_path", str(teacher_path),
        "--out_dir", str(out_dir), "--save_dir", str(save_dir), "--data_dir", str(tmp_path / "data"),
        "--tile_gates", "--budget_mode", "cycles", "--target_active_cycles", "0.45",
        "--sparsity_weight", "30", "--entropy_weight", "3.0",
        "--tile_freeze_frac", "0.5", "--tile_ema_decay", "0.8",
    ])
    assert "--tile_freeze_frac" in captured[0] and "0.5" in captured[0]
    assert "--tile_ema_decay" in captured[0] and "0.8" in captured[0]

    log_txt = (out_dir / "adaptive-pg-kd.log").read_text()
    freeze_lines = [ln for ln in log_txt.splitlines() if ln.startswith("TILE FREEZE (")]
    assert len(freeze_lines) == 1, f"Expected 1 freeze log line, got {freeze_lines}"
    fline = freeze_lines[0]
    m_proj = re.search(r"projected_cycle_active=([0-9.]+)\s+\((\d+)/15008\)", fline)
    m_tiles = re.search(r"chosen_tiles=\[([0-9,\s]*)\]", fline)
    assert m_proj and m_tiles
    proj_cyc = float(m_proj.group(1))
    proj_cycles_int = int(m_proj.group(2))
    chosen_tiles = [int(x.strip()) for x in m_tiles.group(1).split(",") if x.strip()]
    assert "dp_objective=" in fline and "instant_hard_diff=" in fline and "ema=[" in fline

    res_json = json.loads((out_dir / "results_adaptive-pg-kd.json").read_text())
    expected_proj_frac = proj_cycles_int / 15008.0
    assert res_json["freeze_epoch"] == 2
    assert res_json["undecided_gate_fraction"] == 0.0
    assert res_json["active_lsb_cycles"] == proj_cycles_int
    assert abs(res_json["cycle_active_fraction"] - expected_proj_frac) < 1e-12
    assert abs(expected_proj_frac - proj_cyc) < 1e-4
    ep_hist = res_json["epoch_history"]
    assert len(ep_hist) == 4
    expected_pre_mean = float(np.mean([ep_hist[0]["cycle_active_fraction"], ep_hist[1]["cycle_active_fraction"]]))
    assert abs(res_json["pre_freeze_cycle_active_mean_last5"] - expected_pre_mean) < 1e-6
    # Logits do not change after freeze (epochs 3 and 4 keep identical cycle_active_fraction and 0% undecided)
    assert ep_hist[2]["cycle_active_fraction"] == expected_proj_frac
    assert ep_hist[3]["cycle_active_fraction"] == expected_proj_frac
    assert ep_hist[2]["undecided_pct"] == 0.0 and ep_hist[3]["undecided_pct"] == 0.0

    # Verify saved model logits equal exact +/-30.0 matching chosen_tiles
    ckpt = torch.load(out_dir / "model_adaptive-pg-kd.pt", map_location="cpu", weights_only=False)
    gate_vecs = [ckpt[k] for k in ckpt if k.endswith(".gate_logits")]
    flat_logits = torch.cat(gate_vecs, dim=0)
    assert flat_logits.numel() == 42
    chosen_set = set(chosen_tiles)
    for idx, val in enumerate(flat_logits.tolist()):
        expected = 30.0 if idx in chosen_set else -30.0
        assert val == expected, f"Tile {idx} logit {val} != expected {expected}"


def test_tile_freeze_resume_reapplies_from_logit_signs(tmp_path):
    teacher_path = tmp_path / "teacher.pt"
    torch.save(fp_resnet20(num_classes=10).state_dict(), teacher_path)
    save_dir = tmp_path / "save_resume"

    # Phase 1: run 3 epochs with F=0.4 (E_f=1 -> freezes at epoch 2, saves states at epoch 3 >= E_f)
    res_json_1 = tmp_path / "res1.json"
    cmd1 = [
        sys.executable, RUNNER,
        os.path.join(REPO_ROOT, "cifar10.py"),
        "-id", "2", "-e", "3", "-b", "32", "--max_batches", "2", "--seed", "11",
        "-tp", str(teacher_path), "-d", str(tmp_path / "data"),
        "--save_dir", str(save_dir), "--results_json", str(res_json_1), "-s",
        "--tile_gates", "--budget_mode", "cycles", "--target_active_cycles", "0.45",
        "--sparsity_weight", "30", "--entropy_weight", "3.0",
        "--tile_freeze_frac", "0.4",
    ]
    subprocess.run(cmd1, cwd=str(tmp_path), capture_output=True, text=True, check=True)

    states_path = save_dir / "states_adaptive-pg-kd.pt"
    assert states_path.exists()
    saved_states = torch.load(states_path, map_location="cpu", weights_only=False)
    assert saved_states["epoch"] == 3
    assert saved_states["tile_frozen"] is True
    pre_resume_logits = torch.cat(
        [v.clone() for k, v in saved_states["model_state_dict"].items() if k.endswith(".gate_logits")],
        dim=0,
    )
    # Invert tile_ema in checkpoint to prove resume does NOT recompute DP projection
    saved_states["tile_ema"] = [1.0 - float(v) for v in saved_states["tile_ema"]]
    torch.save(saved_states, states_path)

    # Phase 2: resume for epoch 4 with F=0.5 (E_f=2 <= start_epoch=3)
    res_json_2 = tmp_path / "res2.json"
    cmd2 = [
        sys.executable, RUNNER,
        os.path.join(REPO_ROOT, "cifar10.py"),
        "-id", "2", "-e", "4", "-b", "32", "--max_batches", "2", "--seed", "11",
        "-tp", str(teacher_path), "-d", str(tmp_path / "data"),
        "--save_dir", str(save_dir), "--results_json", str(res_json_2),
        "-r", str(states_path), "-s",
        "--tile_gates", "--budget_mode", "cycles", "--target_active_cycles", "0.45",
        "--sparsity_weight", "30", "--entropy_weight", "3.0",
        "--tile_freeze_frac", "0.5",
    ]
    res2 = subprocess.run(cmd2, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert "TILE FREEZE RESUME (start_epoch=3 >= E_f=2)" in res2.stdout
    assert "TILE FREEZE (" not in res2.stdout  # Must NOT recompute DP

    final_ckpt = torch.load(save_dir / "model_adaptive-pg-kd.pt", map_location="cpu", weights_only=False)
    post_resume_logits = torch.cat(
        [v for k, v in final_ckpt.items() if k.endswith(".gate_logits")],
        dim=0,
    )
    assert torch.equal(pre_resume_logits, post_resume_logits)
    r1 = json.loads(res_json_1.read_text())
    r2 = json.loads(res_json_2.read_text())
    assert r2["freeze_epoch"] == 2
    assert abs(r2["pre_freeze_cycle_active_mean_last5"] - r1["pre_freeze_cycle_active_mean_last5"]) < 1e-6
