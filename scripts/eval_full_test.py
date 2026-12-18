#!/usr/bin/env python3
"""Evaluate saved CIFAR-10 checkpoints on 9,984 (repro) and all 10,000 test images."""
import argparse
import hashlib
import json
import os
import sys
import torch
import torchvision
import torchvision.transforms as transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import model.fracbnn_cifar10 as m  # noqa: E402
import utils.metrics as metrics_util  # noqa: E402
import utils.quantization as q  # noqa: E402
import utils.utils as util  # noqa: E402

PUBLISHED_FRACBNN_URL = (
    "https://drive.google.com/file/d/19XJZc3na96Mbgg7wjEFuoPcuzb-xha-_/view"
)
PUBLISHED_FRACBNN_SHA256 = (
    "2c990ab62bea9443046e63a97f80af4505b4db25260d7e93822cd509d4a4b8fc"
)


def compute_sha256(path):
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def remap_legacy_placeholder_state_dict(state_dict, model_state_dict):
    """Validate and remap legacy cornell-zhang/FracBNN `encoder.placeholder` to `encoder.template`.

    Asserts `encoder.placeholder` equals the constant `arange(32)` thermometer
    expansion and that every other key matches `model_state_dict` in name and
    shape before replacing `encoder.placeholder` with the `[1, 1, 32, 1, 1]`
    `encoder.template` slice.
    """
    ckpt_keys = set(state_dict.keys())
    model_keys = set(model_state_dict.keys())
    in_ckpt_only = sorted(ckpt_keys - model_keys)
    in_model_only = sorted(model_keys - ckpt_keys)
    if in_ckpt_only != ["encoder.placeholder"] or in_model_only != ["encoder.template"]:
        raise RuntimeError(
            f"Legacy remap key mismatch: in_ckpt_only={in_ckpt_only}, "
            f"in_model_only={in_model_only}"
        )

    placeholder = state_dict["encoder.placeholder"]
    expected = (
        torch.arange(32, dtype=torch.float32)
        .view(1, 1, 32, 1, 1)
        .expand(128, 3, 32, 32, 32)
    )
    if placeholder.dtype != expected.dtype or not torch.equal(placeholder, expected):
        raise AssertionError(
            "encoder.placeholder does not equal constant arange(32) expansion"
        )

    for key in sorted(ckpt_keys & model_keys):
        if tuple(state_dict[key].shape) != tuple(model_state_dict[key].shape):
            raise RuntimeError(
                f"Shape mismatch at '{key}': ckpt={tuple(state_dict[key].shape)} "
                f"vs model={tuple(model_state_dict[key].shape)}"
            )

    remapped = type(state_dict)()
    for key, value in state_dict.items():
        if key == "encoder.placeholder":
            continue
        remapped[key] = value
    remapped["encoder.template"] = placeholder[0:1, 0:1, :, 0:1, 0:1].clone()
    key_diff = {
        "in_checkpoint_only": in_ckpt_only,
        "in_model_only": in_model_only,
    }
    return remapped, key_diff


def build_model(arch, batch_size, target_sparsity=0.15, tile_gates=False):
    """Construct the uninitialized model matching `arch`."""
    if arch == "teacher":
        return m.fp_resnet20(num_classes=10)
    if arch == "binput-pg":
        return m.resnet20(batch_size=batch_size, num_gpus=1, adaptive_pg=False)
    if arch in ("adaptive-pg", "adaptive-pg-kd"):
        return m.resnet20(
            batch_size=batch_size,
            num_gpus=1,
            adaptive_pg=True,
            target_sparsity=target_sparsity,
            tile_gates=tile_gates,
        )
    raise ValueError(f"Unsupported architecture: {arch}")


def infer_tile_gates_from_state_dict(state_dict, arch):
    """Infer whether an adaptive-pg state_dict uses 42 tile gates instead of 672 channel gates."""
    if arch not in ("adaptive-pg", "adaptive-pg-kd"):
        return False
    gate_tensors = [v for k, v in state_dict.items() if k.endswith(".gate_logits")]
    if not gate_tensors:
        return False
    total_logits = sum(int(t.numel()) for t in gate_tensors)
    if total_logits == 42:
        return True
    if total_logits == 672:
        return False
    raise RuntimeError(
        f"Unexpected total gate_logits count={total_logits} across {len(gate_tensors)} layers "
        "(expected 42 for tile_gates or 672 for channel gates)"
    )


def load_model_strict(spec, batch_size):
    """Load checkpoint onto CPU with `strict=True`, applying legacy buffer remap only when flagged."""
    ckpt_path = spec["checkpoint"]
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = util.extract_model_state_dict(loaded, is_data_parallel=False)

    tile_gates_spec = spec.get("tile_gates", None)
    detected_tile_gates = infer_tile_gates_from_state_dict(state_dict, spec["arch"])
    if tile_gates_spec is None:
        tile_gates = detected_tile_gates
    else:
        tile_gates = bool(tile_gates_spec)

    net = build_model(
        spec["arch"],
        batch_size=batch_size,
        target_sparsity=spec.get("target_sparsity", 0.15),
        tile_gates=tile_gates,
    )

    remap_info = None
    if spec.get("allow_legacy_placeholder_remap") and "encoder.placeholder" in state_dict:
        state_dict, key_diff = remap_legacy_placeholder_state_dict(
            state_dict, net.state_dict()
        )
        remap_info = {
            "legacy_buffer_remap": True,
            "key_diff": key_diff,
        }

    net.load_state_dict(state_dict, strict=True)
    return net, remap_info


def make_test_loader(data_dir, normalize_inputs, batch_size, drop_last):
    """Build deterministic CIFAR-10 test DataLoader with model-specific preprocessing."""
    t_list = [transforms.ToTensor()]
    if normalize_inputs:
        t_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )
    transform = transforms.Compose(t_list)
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=transform
    )
    return torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=drop_last,
    )


def evaluate_loader(net, loader, device, collect_pg=False):
    """Score all samples in `loader` and optionally collect PG update sparsity."""
    net.to(device)
    net.eval()
    correct = 0
    total = 0
    total_out = 0.0
    total_high = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            if collect_pg:
                for mod in net.modules():
                    if isinstance(mod, q.PGBinaryConv2d):
                        total_out += float(mod.num_out.sum().item())
                        total_high += float(mod.num_high.sum().item())

    if total == 0:
        raise RuntimeError("Evaluation loader yielded 0 samples.")
    accuracy = 100.0 * correct / total
    update_sparsity = None
    if collect_pg:
        update_sparsity = (
            100.0 - (total_high / total_out) * 100.0 if total_out > 0 else 0.0
        )
    return accuracy, total, update_sparsity


def verify_gate_metrics_match(gate_metrics, ref_json_path, tol=1e-5):
    """Verify computed adaptive gate metrics match the saved training results JSON."""
    with open(ref_json_path, "r") as f:
        ref = json.load(f)

    scalar_keys = [
        "total_gate_channels",
        "overall_2bit_fraction",
        "undecided_gate_fraction",
        "effective_bits",
        "bit_op_weighted_2bit_fraction",
        "off_16ch_tiles",
        "total_16ch_tiles",
    ]
    for key in scalar_keys:
        if abs(float(gate_metrics[key]) - float(ref[key])) > tol:
            raise AssertionError(
                f"Gate metric '{key}' mismatch vs {ref_json_path}: "
                f"got {gate_metrics[key]}, expected {ref[key]}"
            )
    for layer_name, expected_val in ref["per_layer_2bit_fraction"].items():
        got_val = gate_metrics["per_layer_2bit_fraction"].get(layer_name)
        if got_val is None or abs(float(got_val) - float(expected_val)) > tol:
            raise AssertionError(
                f"Per-layer 2-bit mismatch at '{layer_name}' vs {ref_json_path}: "
                f"got {got_val}, expected {expected_val}"
            )
    for stat_key, expected_val in ref["gate_logit_stats"].items():
        got_val = gate_metrics["gate_logit_stats"].get(stat_key)
        if got_val is None or abs(float(got_val) - float(expected_val)) > tol:
            raise AssertionError(
                f"Gate logit stat '{stat_key}' mismatch vs {ref_json_path}: "
                f"got {got_val}, expected {expected_val}"
            )


def _load_json_by_seed(
    artifacts_dir,
    prefix,
    expected_seed,
    tile_gates=False,
    target_active_cycles=None,
):
    """Find and load a results JSON in `artifacts_dir` matching prefix, seed, tile_gates, and optional target."""
    matches = []
    for fname in sorted(os.listdir(artifacts_dir)):
        if fname.startswith(prefix) and fname.endswith(".json"):
            fpath = os.path.join(artifacts_dir, fname)
            with open(fpath, "r") as f:
                data = json.load(f)
            if data.get("seed") != expected_seed:
                continue
            if bool(data.get("tile_gates", False)) != bool(tile_gates):
                continue
            if target_active_cycles is not None:
                tac = (data.get("args") or {}).get("target_active_cycles")
                if tac is None or abs(float(tac) - float(target_active_cycles)) > 1e-6:
                    continue
            matches.append((fpath, data))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 JSON matching prefix='{prefix}', seed={expected_seed}, "
            f"tile_gates={tile_gates}, target_active_cycles={target_active_cycles} in "
            f"{artifacts_dir}, found {len(matches)}"
        )
    return matches[0]


def _make_tile_spec(artifacts_dir, target_tag, seed, target_active_cycles):
    """Construct a strict tile-gated evaluation spec matching target_tag, seed, and target_active_cycles."""
    prefix = f"results_adaptive-pg-kd_tile_{target_tag}"
    json_path, json_data = _load_json_by_seed(
        artifacts_dir,
        prefix,
        expected_seed=seed,
        tile_gates=True,
        target_active_cycles=target_active_cycles,
    )
    ckpt_path = os.path.join(
        artifacts_dir, f"model_adaptive-pg-kd_tile_{target_tag}_seed{seed}.pt"
    )
    return {
        "name": f"adaptive-pg-kd-tile-{target_tag}-seed{seed}",
        "arch": "adaptive-pg-kd",
        "seed": json_data.get("seed"),
        "checkpoint": ckpt_path,
        "results_json": json_path,
        "normalize_inputs": False,
        "collect_pg": True,
        "is_adaptive": True,
        "tile_gates": True,
        "target_sparsity": json_data["args"].get("target_sparsity", 0.15),
        "repro_target": float(json_data["final_test_accuracy"]),
        "repro_tol": 0.05,
    }


def _make_tile_t045_spec(artifacts_dir, seed):
    """Construct a strict tile-gated evaluation spec matching seed and target_active_cycles=0.45."""
    return _make_tile_spec(artifacts_dir, "t0.45", seed, 0.45)


def _make_tile_t030_spec(artifacts_dir, seed):
    """Construct a strict tile-gated evaluation spec matching seed and target_active_cycles=0.30."""
    return _make_tile_spec(artifacts_dir, "t0.30", seed, 0.30)


def build_default_specs(artifacts_dir):
    """Construct evaluation specs from ~/Downloads/adafracbnn_artifacts."""
    with open(os.path.join(artifacts_dir, "results_teacher.json"), "r") as f:
        teacher_json = json.load(f)
    with open(os.path.join(artifacts_dir, "results_adaptive-pg.json"), "r") as f:
        apg_json = json.load(f)
    kd42_path, kd42_json = _load_json_by_seed(
        artifacts_dir, "results_adaptive-pg-kd", expected_seed=42
    )
    kd43_path, kd43_json = _load_json_by_seed(
        artifacts_dir, "results_adaptive-pg-kd", expected_seed=43
    )
    kd44_path, kd44_json = _load_json_by_seed(
        artifacts_dir, "results_adaptive-pg-kd", expected_seed=44
    )

    return [
        {
            "name": "teacher",
            "arch": "teacher",
            "seed": teacher_json.get("seed"),
            "checkpoint": os.path.join(artifacts_dir, "model_teacher.pt"),
            "results_json": os.path.join(artifacts_dir, "results_teacher.json"),
            "normalize_inputs": True,
            "collect_pg": False,
            "is_adaptive": False,
            "repro_target": float(teacher_json["final_test_accuracy"]),
            "repro_tol": 0.05,
        },
        {
            "name": "fracbnn-published",
            "arch": "binput-pg",
            "seed": None,
            "checkpoint": os.path.join(artifacts_dir, "fracbnn-cifar10.pt"),
            "results_json": None,
            "normalize_inputs": False,
            "collect_pg": True,
            "is_adaptive": False,
            "repro_target": 89.1,
            "repro_tol": 0.3,
            "allow_legacy_placeholder_remap": True,
            "source_url": PUBLISHED_FRACBNN_URL,
            "expected_sha256": PUBLISHED_FRACBNN_SHA256,
        },
        {
            "name": "binput-pg-scratch",
            "arch": "binput-pg",
            "seed": None,
            "checkpoint": os.path.join(artifacts_dir, "model_binput-pg.pt"),
            "results_json": None,
            "normalize_inputs": False,
            "collect_pg": True,
            "is_adaptive": False,
            "repro_target": 87.8,
            "repro_tol": 0.05,
        },
        {
            "name": "adaptive-pg",
            "arch": "adaptive-pg",
            "seed": apg_json.get("seed"),
            "checkpoint": os.path.join(artifacts_dir, "model_adaptive-pg.pt"),
            "results_json": os.path.join(artifacts_dir, "results_adaptive-pg.json"),
            "normalize_inputs": False,
            "collect_pg": True,
            "is_adaptive": True,
            "target_sparsity": apg_json["args"].get("target_sparsity", 0.15),
            "repro_target": float(apg_json["final_test_accuracy"]),
            "repro_tol": 0.05,
        },
        {
            "name": "adaptive-pg-kd-seed42",
            "arch": "adaptive-pg-kd",
            "seed": kd42_json.get("seed"),
            "checkpoint": os.path.join(artifacts_dir, "model_adaptive-pg-kd_seed42.pt"),
            "results_json": kd42_path,
            "normalize_inputs": False,
            "collect_pg": True,
            "is_adaptive": True,
            "target_sparsity": kd42_json["args"].get("target_sparsity", 0.15),
            "repro_target": float(kd42_json["final_test_accuracy"]),
            "repro_tol": 0.05,
        },
        {
            "name": "adaptive-pg-kd-seed43",
            "arch": "adaptive-pg-kd",
            "seed": kd43_json.get("seed"),
            "checkpoint": os.path.join(artifacts_dir, "model_adaptive-pg-kd_seed43.pt"),
            "results_json": kd43_path,
            "normalize_inputs": False,
            "collect_pg": True,
            "is_adaptive": True,
            "target_sparsity": kd43_json["args"].get("target_sparsity", 0.15),
            "repro_target": float(kd43_json["final_test_accuracy"]),
            "repro_tol": 0.05,
        },
        {
            "name": "adaptive-pg-kd-seed44",
            "arch": "adaptive-pg-kd",
            "seed": kd44_json.get("seed"),
            "checkpoint": os.path.join(artifacts_dir, "model_adaptive-pg-kd_seed44.pt"),
            "results_json": kd44_path,
            "normalize_inputs": False,
            "collect_pg": True,
            "is_adaptive": True,
            "target_sparsity": kd44_json["args"].get("target_sparsity", 0.15),
            "repro_target": float(kd44_json["final_test_accuracy"]),
            "repro_tol": 0.05,
        },
        _make_tile_t045_spec(artifacts_dir, 42),
        _make_tile_t045_spec(artifacts_dir, 43),
        _make_tile_t045_spec(artifacts_dir, 44),
        _make_tile_t030_spec(artifacts_dir, 42),
    ]


def run_evaluation(
    specs,
    data_dir,
    device,
    repro_only=False,
    full_batch_size=100,
    repo_dir=REPO_ROOT,
):
    """Run mandatory 9,984 reproduction checks first, then full 10,000-image scoring."""
    loaders_repro = {
        False: make_test_loader(data_dir, False, batch_size=128, drop_last=True),
        True: make_test_loader(data_dir, True, batch_size=128, drop_last=True),
    }

    repro_results = {}
    for spec in specs:
        name = spec["name"]
        if "expected_sha256" in spec:
            actual_sha = compute_sha256(spec["checkpoint"])
            if actual_sha != spec["expected_sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {name}: got {actual_sha}, "
                    f"expected {spec['expected_sha256']}"
                )

        net, remap_info = load_model_strict(spec, batch_size=128)
        acc_9984, n_repro, _ = evaluate_loader(
            net, loaders_repro[spec["normalize_inputs"]], device, collect_pg=False
        )
        target = spec["repro_target"]
        tol = spec["repro_tol"]
        diff = abs(acc_9984 - target)
        passed = diff <= tol
        print(
            f"[REPRO] {name}: acc_{n_repro}={acc_9984:.4f}% "
            f"(target={target:.4f}%, diff={diff:.4f}, tol={tol:.2f}) -> "
            f"{'PASS' if passed else 'FAIL'}"
        )
        if not passed:
            raise RuntimeError(
                f"Reproduction check FAILED for {name}: got {acc_9984:.4f}% on "
                f"{n_repro} images, expected {target:.4f}% +/- {tol:.2f}."
            )
        repro_results[name] = {
            "acc_9984": acc_9984,
            "n_repro_images": n_repro,
            "target": target,
            "tol": tol,
            "remap_info": remap_info,
        }

    if repro_only:
        return {"repro_only": True, "reproduction_checks": repro_results}

    loaders_full = {
        False: make_test_loader(
            data_dir, False, batch_size=full_batch_size, drop_last=False
        ),
        True: make_test_loader(
            data_dir, True, batch_size=full_batch_size, drop_last=False
        ),
    }

    rows = []
    for spec in specs:
        name = spec["name"]
        net, remap_info = load_model_strict(spec, batch_size=full_batch_size)
        acc_10000, n_images, upd_sparsity = evaluate_loader(
            net,
            loaders_full[spec["normalize_inputs"]],
            device,
            collect_pg=spec["collect_pg"],
        )

        gate_metrics = None
        if spec["is_adaptive"]:
            gate_metrics = metrics_util.compute_adaptive_gate_metrics(net)
            if spec.get("results_json"):
                verify_gate_metrics_match(gate_metrics, spec["results_json"])

        row = {
            "model": name,
            "arch": spec["arch"],
            "seed": spec["seed"],
            "checkpoint": os.path.basename(spec["checkpoint"]),
            "acc_9984": repro_results[name]["acc_9984"],
            "acc_10000": acc_10000,
            "n_images": n_images,
            "update_sparsity": upd_sparsity,
            "gate_metrics": gate_metrics,
        }
        if "source_url" in spec:
            row["source_url"] = spec["source_url"]
            row["sha256"] = compute_sha256(spec["checkpoint"])
        if remap_info is not None:
            row.update(remap_info)
        rows.append(row)

    return {
        "commit_hash": metrics_util.get_git_commit_hash(repo_dir=repo_dir),
        "torch_version": torch.__version__,
        "device": str(device),
        "models": rows,
    }


def format_table(rows):
    """Return human-readable summary table of full-set evaluation results."""
    header = (
        f"{'model':<24} {'acc_9984':>9} {'acc_10000':>10} {'n_img':>6} "
        f"{'upd_spar%':>10} {'2bit_frac':>10} {'cyc_act':>9} {'eff_bits':>9} {'off_tiles':>10} {'undecided':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        gm = r.get("gate_metrics") or {}
        spar = f"{r['update_sparsity']:.2f}" if r["update_sparsity"] is not None else "-"
        frac2 = f"{gm['overall_2bit_fraction']:.4f}" if gm else "-"
        cyc_act = f"{gm['cycle_active_fraction']:.4f}" if "cycle_active_fraction" in gm else "-"
        ebits = f"{gm['effective_bits']:.4f}" if gm else "-"
        tiles = f"{gm['off_16ch_tiles']}/{gm['total_16ch_tiles']}" if gm else "-"
        undec = f"{gm['undecided_gate_fraction']:.4f}" if gm else "-"
        lines.append(
            f"{r['model']:<24} {r['acc_9984']:>9.2f} {r['acc_10000']:>10.2f} "
            f"{r['n_images']:>6d} {spar:>10} {frac2:>10} {cyc_act:>9} {ebits:>9} {tiles:>10} {undec:>10}"
        )
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Re-score saved CIFAR-10 checkpoints on 9,984 (repro) and all 10,000 images."
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default=os.path.expanduser("~/Downloads/adafracbnn_artifacts"),
    )
    parser.add_argument("--data_dir", type=str, default="/tmp/cifar10_data")
    parser.add_argument(
        "--out_json",
        type=str,
        default=os.path.join(REPO_ROOT, "results", "eval_full_test.json"),
    )
    parser.add_argument(
        "--report_json",
        type=str,
        default=os.path.join(REPO_ROOT, "reports", "eval_full_test.json"),
    )
    parser.add_argument("--repro_only", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cpu")
    specs = build_default_specs(os.path.abspath(args.artifacts_dir))
    payload = run_evaluation(
        specs,
        data_dir=args.data_dir,
        device=device,
        repro_only=args.repro_only,
    )
    if args.repro_only:
        return

    print("\n" + format_table(payload["models"]))
    print(
        f"\ncommit={payload['commit_hash']} torch={payload['torch_version']} "
        f"device={payload['device']}"
    )
    metrics_util.write_results_json(args.out_json, payload)
    if args.report_json:
        metrics_util.write_results_json(args.report_json, payload)


if __name__ == "__main__":
    main()
