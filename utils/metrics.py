"""Metrics computation and results JSON serialization for Ada-FracBNN."""
import json
import os
import subprocess
import torch
from utils.hls_cost import get_hls_tile_costs_by_layer
import utils.quantization as q


TILE_FREEZE_LOGIT_SAT = 30.0


def collect_tile_gate_probs_and_hard(net):
    """Return (probs_list, hard_list) over all adaptive PG gate logits in execution order."""
    probs_all = []
    hard_all = []
    with torch.no_grad():
        for _, module in get_adaptive_pg_layers(net):
            probs = module._tempered_raw_gates().detach().cpu().float()
            thresh = float(module.hard_threshold.detach().cpu().item())
            hard = (probs > thresh).to(torch.int64)
            probs_all.extend(float(x) for x in probs.tolist())
            hard_all.extend(int(x) for x in hard.tolist())
    return probs_all, hard_all


def apply_tile_gate_freeze(net, active_mask=None, sat=TILE_FREEZE_LOGIT_SAT):
    """Freeze all adaptive PG gate logits to +/-sat and disable grads.

    When active_mask is None, re-applies the freeze from each logit's sign (> 0).
    Returns sorted list of active gate indices.
    """
    layers = get_adaptive_pg_layers(net)
    if active_mask is not None:
        total_logits = sum(int(mod.gate_logits.numel()) for _, mod in layers)
        if len(active_mask) != total_logits:
            raise ValueError(f"active_mask length {len(active_mask)} != total logits {total_logits}")

    offset = 0
    chosen_indices = []
    with torch.no_grad():
        for _, module in layers:
            n_logits = int(module.gate_logits.numel())
            if active_mask is None:
                chosen = module.gate_logits.detach() > 0.0
            else:
                slice_mask = [bool(x) for x in active_mask[offset:offset + n_logits]]
                chosen = torch.tensor(slice_mask, dtype=torch.bool, device=module.gate_logits.device)
            sat_val = float(sat)
            pos = torch.full_like(module.gate_logits, sat_val)
            neg = torch.full_like(module.gate_logits, -sat_val)
            module.gate_logits.copy_(torch.where(chosen, pos, neg))
            module.gate_logits.requires_grad_(False)
            module.gate_logits.grad = None
            for idx, is_on in enumerate(chosen.detach().cpu().tolist()):
                if is_on:
                    chosen_indices.append(offset + idx)
            offset += n_logits
    return chosen_indices


def _infer_spatial_size(layer_name, out_channels):
    """Return output feature map (H, W) for CIFAR-10 ResNet-20 layers."""
    if "layer1" in layer_name:
        return 32, 32
    if "layer2" in layer_name:
        return 16, 16
    if "layer3" in layer_name:
        return 8, 8
    if out_channels == 16:
        return 32, 32
    if out_channels == 32:
        return 16, 16
    if out_channels == 64:
        return 8, 8
    raise ValueError(f"Cannot infer spatial size for layer '{layer_name}' with out_channels={out_channels}")


def get_adaptive_pg_layers(net):
    """Return ordered list of (name, PGBinaryConv2d) for adaptive PG layers."""
    base = net.module if isinstance(net, torch.nn.DataParallel) else net
    layers = []
    for name, module in base.named_modules():
        if isinstance(module, q.PGBinaryConv2d) and getattr(module, "adaptive_pg", False):
            layers.append((name, module))
    return layers


def compute_adaptive_gate_metrics(net):
    """Compute per-layer/overall 2-bit fraction, logit stats, undecided fraction, effective bits, and off tiles."""
    layers = get_adaptive_pg_layers(net)
    if not layers:
        return {}

    per_layer_2bit = {}
    all_logits = []
    all_tempered_gates = []
    all_hard_gates = []

    total_ops = 0.0
    weighted_2bit_ops = 0.0
    off_tiles = 0
    total_tiles = 0
    active_lsb_cycles = 0
    total_lsb_cycles = 0
    per_layer_cycle_active = {}

    hls_cost_map = get_hls_tile_costs_by_layer()
    use_hls_cycles = [name for name, _ in layers] == list(hls_cost_map.keys())

    with torch.no_grad():
        for name, module in layers:
            logits = module.gate_logits.detach().cpu().float()
            gates = module._tempered_gates().detach().cpu().float()
            hard = (gates > float(module.hard_threshold.detach().cpu().item())).float()

            active_frac = float(hard.mean().item())
            per_layer_2bit[name] = active_frac

            all_logits.append(logits)
            all_tempered_gates.append(gates)
            all_hard_gates.append(hard)

            # Bit-op weighting for ResNet-20:
            # layer1: 16 ch @32x32, layer2: 32 ch @16x16 (first conv has 16 in_ch),
            # layer3: 64 ch @8x8 (first conv has 32 in_ch).
            h, w = _infer_spatial_size(name, module.out_channels)
            kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
            layer_ops = float(module.out_channels * module.in_channels * kh * kw * h * w)
            total_ops += layer_ops
            weighted_2bit_ops += layer_ops * active_frac

            # 16-channel tiles (42 total in ResNet-20)
            n_ch = hard.numel()
            if n_ch % 16 == 0:
                tiles = hard.view(-1, 16)
                total_tiles += tiles.shape[0]
                tile_active = (tiles.sum(dim=1) > 0)
                off_tiles += int((~tile_active).sum().item())
                if use_hls_cycles:
                    rec = hls_cost_map[name]
                    layer_act_cyc = int(tile_active.sum().item()) * rec.tile_cost_cycles
                    active_lsb_cycles += layer_act_cyc
                    total_lsb_cycles += rec.conv_lsb_cycles
                    per_layer_cycle_active[name] = float(layer_act_cyc / rec.conv_lsb_cycles)

    cat_logits = torch.cat(all_logits, dim=0)
    cat_gates = torch.cat(all_tempered_gates, dim=0)
    cat_hard = torch.cat(all_hard_gates, dim=0)

    overall_2bit_fraction = float(cat_hard.mean().item())
    bit_op_weighted_2bit = weighted_2bit_ops / total_ops if total_ops > 0 else 0.0
    effective_bits = 1.0 + bit_op_weighted_2bit
    undecided_fraction = float((torch.abs(cat_gates - 0.5) < 0.1).float().mean().item())

    result = {
        "total_gate_channels": int(cat_hard.numel()),
        "total_gate_logits": int(cat_logits.numel()),
        "tile_gates": bool(any(getattr(m, "tile_gates", False) for _, m in layers)),
        "overall_2bit_fraction": overall_2bit_fraction,
        "per_layer_2bit_fraction": per_layer_2bit,
        "gate_logit_stats": {
            "mean": float(cat_logits.mean().item()),
            "std": float(cat_logits.std(unbiased=False).item()),
            "min": float(cat_logits.min().item()),
            "max": float(cat_logits.max().item()),
        },
        "undecided_gate_fraction": undecided_fraction,
        "effective_bits": float(effective_bits),
        "bit_op_weighted_2bit_fraction": float(bit_op_weighted_2bit),
        "off_16ch_tiles": int(off_tiles),
        "total_16ch_tiles": int(total_tiles),
    }
    if use_hls_cycles and total_lsb_cycles > 0:
        result["active_lsb_cycles"] = int(active_lsb_cycles)
        result["total_lsb_cycles"] = int(total_lsb_cycles)
        result["cycle_active_fraction"] = float(active_lsb_cycles / total_lsb_cycles)
        result["per_layer_cycle_active_fraction"] = per_layer_cycle_active
    return result


def evaluate_gate_check(
    metrics,
    target_sparsity,
    tol=0.05,
    max_undecided=0.05,
    budget_mode="channels",
    target_active_cycles=None,
):
    """Return (passed: bool, message: str) for budget fraction and undecided gates."""
    if budget_mode == "cycles":
        if target_active_cycles is None:
            raise ValueError("target_active_cycles is required when budget_mode='cycles'")
        target = float(target_active_cycles)
        cyc_frac = metrics["cycle_active_fraction"]
        ch_frac = metrics["overall_2bit_fraction"]
        undecided = metrics["undecided_gate_fraction"]
        ok_frac = abs(cyc_frac - target) <= tol
        ok_undec = undecided < max_undecided
        passed = ok_frac and ok_undec
        status = "PASS" if passed else "FAIL"
        msg = (
            f"GATE CHECK: {status} "
            f"(budget_mode=cycles, cycle_active={cyc_frac:.4f}, target={target:.4f} +/- {tol:.2f}, "
            f"channel_frac={ch_frac:.4f}, "
            f"undecided={undecided * 100:.2f}% < {max_undecided * 100:.1f}%, "
            f"off_tiles={metrics['off_16ch_tiles']}/{metrics['total_16ch_tiles']}, "
            f"active_lsb_cycles={metrics['active_lsb_cycles']}/{metrics['total_lsb_cycles']})"
        )
        return passed, msg

    if budget_mode != "channels":
        raise ValueError(f"Unsupported budget_mode={budget_mode!r}")

    overall = metrics["overall_2bit_fraction"]
    undecided = metrics["undecided_gate_fraction"]
    ok_frac = abs(overall - target_sparsity) <= tol
    ok_undec = undecided < max_undecided
    passed = ok_frac and ok_undec
    status = "PASS" if passed else "FAIL"
    msg = (
        f"GATE CHECK: {status} "
        f"(overall_2bit={overall:.4f}, target={target_sparsity:.4f} +/- {tol:.2f}, "
        f"undecided={undecided * 100:.2f}% < {max_undecided * 100:.1f}%, "
        f"effective_bits={metrics['effective_bits']:.4f}, "
        f"off_tiles={metrics['off_16ch_tiles']}/{metrics['total_16ch_tiles']})"
    )
    return passed, msg


def get_git_commit_hash(repo_dir=None):
    """Return current git HEAD commit hash or 'unknown'."""
    try:
        cwd = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def get_gpu_name():
    """Return CUDA device 0 name or 'CPU'."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def build_results_payload(
    arch,
    final_acc,
    best_acc,
    n_eval_images,
    args_obj,
    net,
    update_sparsity=None,
    repo_dir=None,
    epoch_history=None,
    freeze_epoch=None,
    pre_freeze_cycle_active_mean_last5=None,
):
    """Assemble the complete results JSON dictionary for a training run."""
    args_dict = vars(args_obj).copy() if args_obj is not None else {}
    payload = {
        "arch": arch,
        "final_test_accuracy": float(final_acc),
        "best_test_accuracy_ref": float(best_acc),
        "n_eval_images": int(n_eval_images),
        "update_sparsity": float(update_sparsity) if update_sparsity is not None else None,
        "seed": args_dict.get("seed"),
        "args": args_dict,
        "commit_hash": get_git_commit_hash(repo_dir=repo_dir),
        "gpu_name": get_gpu_name(),
        "torch_version": torch.__version__,
    }
    gate_metrics = compute_adaptive_gate_metrics(net)
    if gate_metrics:
        payload.update(gate_metrics)
    if freeze_epoch is not None:
        payload["freeze_epoch"] = int(freeze_epoch)
    if pre_freeze_cycle_active_mean_last5 is not None:
        payload["pre_freeze_cycle_active_mean_last5"] = float(pre_freeze_cycle_active_mean_last5)
    if epoch_history is not None:
        payload["epoch_history"] = list(epoch_history)
    return payload


def write_results_json(out_path, payload):
    """Write results JSON to disk, creating parent directories if needed."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results JSON to {out_path}")
