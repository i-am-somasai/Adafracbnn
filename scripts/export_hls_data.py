#!/usr/bin/env python3
"""Export Ada-FracBNN weights, 672-gate mask, and golden CIFAR-10 vectors for HLS."""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import numpy as np
import torch
import torchvision

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.eval_full_test import load_model_strict, make_test_loader  # noqa: E402
import utils.metrics as metrics_util  # noqa: E402

CHANNEL_OUT_T = 16
MAX_TILES = 4

EXPECTED_LAYER_ORDER = [
    f"layer{layer}.{block}.conv{conv}"
    for layer in (1, 2, 3)
    for block in (0, 1, 2)
    for conv in (1, 2)
]

BLOCK_GROUPS = [
    f"layer{layer}_{block}"
    for layer in (1, 2, 3)
    for block in (0, 1, 2)
]


def fold_batchnorm(bn_module):
    """Fold nn.BatchNorm2d running stats into (weight_fold, bias_fold)."""
    gamma = bn_module.weight.detach().cpu().float()
    beta = bn_module.bias.detach().cpu().float()
    mean = bn_module.running_mean.detach().cpu().float()
    var = bn_module.running_var.detach().cpu().float()
    scale = gamma / torch.sqrt(var + bn_module.eps)
    shift = beta - mean * scale
    return scale.numpy(), shift.numpy()


def extract_folded_params(net, arch="adaptive-pg-kd"):
    """Extract folded BN, RPReLU, conv weights/thresholds, linear params, and 672 gates."""
    params = {
        "conv1_weight": net.conv1.weight.detach().cpu().float().numpy(),
    }
    bn1_w, bn1_b = fold_batchnorm(net.bn1)
    params["bn1_weight"] = bn1_w
    params["bn1_bias"] = bn1_b

    for layer_idx in (1, 2, 3):
        layer_seq = getattr(net, f"layer{layer_idx}")
        for block_idx in (0, 1, 2):
            block = layer_seq[block_idx]
            prefix = f"layer{layer_idx}_{block_idx}"
            for rp_idx in (1, 2):
                rp = getattr(block, f"rprelu{rp_idx}")
                params[f"{prefix}_rprelu{rp_idx}_shift_x_bias"] = (
                    rp.shift_x.bias.detach().cpu().float().view(-1).numpy()
                )
                params[f"{prefix}_rprelu{rp_idx}_shift_y_bias"] = (
                    rp.shift_y.bias.detach().cpu().float().view(-1).numpy()
                )
                params[f"{prefix}_rprelu{rp_idx}_prelu_weight"] = (
                    rp.prelu.weight.detach().cpu().float().view(-1).numpy()
                )
            for conv_idx in (1, 2):
                conv = getattr(block, f"conv{conv_idx}")
                params[f"{prefix}_conv{conv_idx}_weight"] = (
                    conv.weight.detach().cpu().float().numpy()
                )
                params[f"{prefix}_conv{conv_idx}_threshold"] = (
                    conv.threshold.detach().cpu().float().view(-1).numpy()
                )
            for bn_idx in (1, 2, 3, 4):
                bn_w, bn_b = fold_batchnorm(getattr(block, f"bn{bn_idx}"))
                params[f"{prefix}_bn{bn_idx}_weight"] = bn_w
                params[f"{prefix}_bn{bn_idx}_bias"] = bn_b

    params["linear_weight"] = net.linear.weight.detach().cpu().float().numpy()
    params["linear_bias"] = net.linear.bias.detach().cpu().float().numpy()
    # FracNet_T does not run InputEncoder on FPGA; keep encoder_placeholder zeroed like original weights_fracnet_64.h
    params["encoder_placeholder"] = np.zeros(1, dtype=np.float32)

    if arch == "binput-pg":
        gate_mask = np.zeros(672, dtype=np.float32)
        return params, gate_mask

    pg_layers = metrics_util.get_adaptive_pg_layers(net)
    names = [name for name, _ in pg_layers]
    if names != EXPECTED_LAYER_ORDER:
        raise RuntimeError(f"Unexpected adaptive PG layer order: {names}")

    tile_flags = [bool(getattr(mod, "tile_gates", False)) for _, mod in pg_layers]
    if any(tile_flags) and not all(tile_flags):
        raise RuntimeError("Mixed tile_gates and per-channel layers are not supported in HLS export")
    is_tile_gated = all(tile_flags)

    gate_probs = []
    if is_tile_gated:
        tile_logits_count = sum(int(mod.gate_logits.numel()) for _, mod in pg_layers)
        if tile_logits_count != 42:
            raise RuntimeError(f"Expected 42 tile gate logits across 18 layers, got {tile_logits_count}")
        for _, mod in pg_layers:
            with torch.no_grad():
                raw_probs = mod._tempered_raw_gates().detach().cpu().float()
                expanded = raw_probs.repeat_interleave(16).numpy()
            gate_probs.append(expanded)
    else:
        for _, mod in pg_layers:
            with torch.no_grad():
                probs = mod._tempered_gates().detach().cpu().float().numpy()
            gate_probs.append(probs)

    gate_mask = np.concatenate(gate_probs, axis=0)
    if gate_mask.shape != (672,):
        raise RuntimeError(f"Expected 672 gates, got {gate_mask.shape}")
    if is_tile_gated:
        assert_gate_mask_tile_uniform(gate_mask)
    return params, gate_mask


def assert_gate_mask_tile_uniform(gate_mask):
    """Assert every 16-channel tile in gate_mask[672] has identical probabilities and hard bits."""
    arr = np.asarray(gate_mask, dtype=np.float32)
    if arr.shape != (672,):
        raise AssertionError(f"Expected 672 gates for tile-uniformity check, got {arr.shape}")
    grouped = arr.reshape(42, 16)
    if not np.all(grouped == grouped[:, :1]):
        raise AssertionError("Non-uniform float probabilities inside a 16-channel tile")
    hard_grouped = grouped > np.float32(0.5)
    if not np.all(hard_grouped == hard_grouped[:, :1]):
        raise AssertionError("Non-uniform hard gate bits inside a 16-channel tile")


def pack_conv_weights(params):
    """Pack binary conv weights into conv_weight_all[45][16][3][3] uint64 array.

    - conv1.weight (16, 96, 3, 3) -> 3 groups of 32 input channels in bits [63:32],
      matching bnn_tiled.cc LOOP_Conv1 (in_channels=32, c_in=0,1,2).
    - layerX.Y.convZ.weight (C_out, C_in, 3, 3) -> (C_out/16) groups of 16 out-channels,
      with C_in <= 64 input channels packed in bits [63 : 64-C_in], matching quant_and_pack.
    """
    groups = []

    def _pack_slice(w_slice):
        out_ch, in_ch, kh, kw = w_slice.shape
        assert out_ch <= CHANNEL_OUT_T and in_ch <= 64 and kh == 3 and kw == 3
        if np.any(w_slice == 0.0):
            raise ValueError("Encountered exact 0.0 conv weight; sign ambiguity.")
        bits = (w_slice > 0.0).astype(np.uint64)
        grp = np.zeros((CHANNEL_OUT_T, 3, 3), dtype=np.uint64)
        for oc in range(out_ch):
            for r in range(3):
                for c in range(3):
                    word = np.uint64(0)
                    for ic in range(in_ch):
                        if bits[oc, ic, r, c]:
                            word |= np.uint64(1) << np.uint64(63 - ic)
                    grp[oc, r, c] = word
        return grp

    w1 = params["conv1_weight"]
    if w1.shape != (16, 96, 3, 3):
        raise ValueError(f"Unexpected conv1 shape: {w1.shape}")
    for c_in in range(3):
        groups.append(_pack_slice(w1[:, c_in * 32:(c_in + 1) * 32, :, :]))

    for bg in BLOCK_GROUPS:
        for conv_idx in (1, 2):
            w = params[f"{bg}_conv{conv_idx}_weight"]
            out_ch = w.shape[0]
            if out_ch % CHANNEL_OUT_T != 0:
                raise ValueError(f"out_ch={out_ch} not divisible by {CHANNEL_OUT_T}")
            for tile in range(out_ch // CHANNEL_OUT_T):
                groups.append(_pack_slice(w[tile * CHANNEL_OUT_T:(tile + 1) * CHANNEL_OUT_T]))

    packed = np.stack(groups, axis=0)
    if packed.shape != (45, 16, 3, 3):
        raise RuntimeError(f"Expected packed shape (45, 16, 3, 3), got {packed.shape}")
    return packed


def _fmt_float(val):
    v = float(np.float32(val))
    if v == 0.0:
        return "0"
    return f"{v:.12g}"


def _format_tiled_fixwt(name, data_1d):
    num_ch = len(data_1d)
    num_tiles = (num_ch + CHANNEL_OUT_T - 1) // CHANNEL_OUT_T
    lines = [f"const FIX_WT {name}_fix[{MAX_TILES}][{CHANNEL_OUT_T}] = {{"]
    for t in range(MAX_TILES):
        if t < num_tiles:
            vals = [
                _fmt_float(data_1d[t * CHANNEL_OUT_T + i])
                if (t * CHANNEL_OUT_T + i) < num_ch else "0"
                for i in range(CHANNEL_OUT_T)
            ]
        else:
            vals = ["0"] * CHANNEL_OUT_T
        comma = "," if t < MAX_TILES - 1 else ""
        lines.append("      {" + ", ".join(vals[:8]) + ",")
        lines.append("      " + ", ".join(vals[8:]) + "}" + comma)
    lines.append("};")
    return "\n".join(lines)


def _format_nd_float(name, arr):
    dims = "".join(f"[{d}]" for d in arr.shape)
    if arr.ndim == 1:
        vals = arr.tolist()
        lines = [f"const float {name}{dims} = {{"]
        for i in range(0, len(vals), 8):
            chunk = vals[i:i + 8]
            comma = "," if i + 8 < len(vals) else ""
            lines.append("      " + ", ".join(_fmt_float(v) for v in chunk) + comma)
        lines.append("};")
        return "\n".join(lines)
    if arr.ndim == 2:
        lines = [f"const float {name}{dims} = {{"]
        for r in range(arr.shape[0]):
            comma = "," if r < arr.shape[0] - 1 else ""
            lines.append("      {" + ", ".join(_fmt_float(v) for v in arr[r]) + "}" + comma)
        lines.append("};")
        return "\n".join(lines)
    if arr.ndim == 4:
        lines = [f"const float {name}{dims} = {{"]
        for oc in range(arr.shape[0]):
            lines.append("  {")
            for ic in range(arr.shape[1]):
                vals = arr[oc, ic].reshape(-1).tolist()
                comma = "," if ic < arr.shape[1] - 1 else ""
                lines.append("    {" + ", ".join(_fmt_float(v) for v in vals) + "}" + comma)
            comma = "," if oc < arr.shape[0] - 1 else ""
            lines.append("  }" + comma)
        lines.append("};")
        return "\n".join(lines)
    raise ValueError(f"Unsupported ndim={arr.ndim}")


def write_hls_headers(out_dir, params, packed_weights, gate_mask):
    """Write weights_fracnet_64.h, weights_tb.h, conv_weights.h, gate_mask.h, gate_mask.cc."""
    os.makedirs(out_dir, exist_ok=True)

    frac_order = ["bn1_weight", "bn1_bias"]
    for bg in BLOCK_GROUPS:
        frac_order += [
            f"{bg}_rprelu1_shift_x_bias",
            f"{bg}_rprelu1_shift_y_bias",
            f"{bg}_rprelu1_prelu_weight",
            f"{bg}_rprelu2_shift_x_bias",
            f"{bg}_rprelu2_shift_y_bias",
            f"{bg}_rprelu2_prelu_weight",
            f"{bg}_conv1_threshold",
            f"{bg}_bn1_weight",
            f"{bg}_bn1_bias",
            f"{bg}_conv2_threshold",
            f"{bg}_bn2_weight",
            f"{bg}_bn2_bias",
            f"{bg}_bn3_weight",
            f"{bg}_bn3_bias",
            f"{bg}_bn4_weight",
            f"{bg}_bn4_bias",
        ]
    frac_lines = [_format_tiled_fixwt(name, params[name]) for name in frac_order]
    lw = params["linear_weight"]
    lw_lines = [f"const FIX_WT linear_weight_fix[{lw.shape[0]}][{lw.shape[1]}] = {{"]
    for r in range(lw.shape[0]):
        comma = "," if r < lw.shape[0] - 1 else ""
        lw_lines.append("      {" + ", ".join(_fmt_float(v) for v in lw[r]) + "}" + comma)
    lw_lines.append("};")
    frac_lines.append("\n".join(lw_lines))
    lb = params["linear_bias"]
    frac_lines.append(
        f"const FIX_WT linear_bias_fix[{len(lb)}] = {{\n"
        f"      {', '.join(_fmt_float(v) for v in lb)}\n}};"
    )
    ep = np.zeros(64, dtype=np.float32)
    ep_src = params["encoder_placeholder"].reshape(-1)
    ep[:min(64, len(ep_src))] = ep_src[:min(64, len(ep_src))]
    ep_lines = ["const FIX_WT encoder_placeholder_fix[8][8] = {"]
    for r in range(8):
        comma = "," if r < 7 else ""
        ep_lines.append("      {" + ", ".join(_fmt_float(v) for v in ep[r * 8:(r + 1) * 8]) + "}" + comma)
    ep_lines.append("};")
    frac_lines.append("\n".join(ep_lines))
    with open(os.path.join(out_dir, "weights_fracnet_64.h"), "w") as f:
        f.write("\n".join(frac_lines) + "\n")

    tb_order = ["conv1_weight", "bn1_weight", "bn1_bias"]
    for bg in BLOCK_GROUPS:
        tb_order += [
            f"{bg}_rprelu1_shift_x_bias",
            f"{bg}_rprelu1_shift_y_bias",
            f"{bg}_rprelu1_prelu_weight",
            f"{bg}_rprelu2_shift_x_bias",
            f"{bg}_rprelu2_shift_y_bias",
            f"{bg}_rprelu2_prelu_weight",
            f"{bg}_conv1_weight",
            f"{bg}_conv1_threshold",
            f"{bg}_bn1_weight",
            f"{bg}_bn1_bias",
            f"{bg}_conv2_weight",
            f"{bg}_conv2_threshold",
            f"{bg}_bn2_weight",
            f"{bg}_bn2_bias",
            f"{bg}_bn3_weight",
            f"{bg}_bn3_bias",
            f"{bg}_bn4_weight",
            f"{bg}_bn4_bias",
        ]
    tb_order += ["linear_weight", "linear_bias", "encoder_placeholder"]
    with open(os.path.join(out_dir, "weights_tb.h"), "w") as f:
        for name in tb_order:
            f.write(_format_nd_float(name, params[name]) + "\n")

    cw_lines = ['#include "typedefs.h"', "", "const uint64 conv_weight_all[45][16][3][3] = {"]
    for gi in range(45):
        cw_lines.append("    {" if gi == 0 else "     {")
        for oc in range(16):
            row_strs = []
            for h in range(3):
                vals = [f"0x{int(packed_weights[gi, oc, h, w]):016x}" for w in range(3)]
                row_strs.append("{" + ", ".join(vals) + "}")
            comma = "," if oc < 15 else ""
            cw_lines.append(f"      {{{', '.join(row_strs)}}}{comma}")
        comma = "," if gi < 44 else ""
        cw_lines.append(f"    }}{comma}")
    cw_lines.append("};")
    with open(os.path.join(out_dir, "conv_weights.h"), "w") as f:
        f.write("\n".join(cw_lines) + "\n")

    with open(os.path.join(out_dir, "gate_mask.h"), "w") as f:
        f.write(
            "#ifndef GATE_MASK\n"
            "#define GATE_MASK\n\n"
            "extern const float gate_mask[672];\n\n"
            "#endif\n"
        )

    cc_lines = [
        '#include "gate_mask.h"',
        "",
        "// Auto-generated Ada-FracBNN gating mask from checkpoint",
        "// Order: layer{1,2,3}.{0,1,2}.conv{1,2}, 672 channels total",
        "const float gate_mask[672] = {",
    ]
    for i in range(0, 672, 8):
        chunk = gate_mask[i:i + 8]
        comma = "," if i + 8 < 672 else ""
        cc_lines.append("    " + ", ".join(f"{float(v):.10f}f" for v in chunk) + comma)
    cc_lines.append("};")
    with open(os.path.join(out_dir, "gate_mask.cc"), "w") as f:
        f.write("\n".join(cc_lines) + "\n")

    header_files = [
        "weights_fracnet_64.h",
        "weights_tb.h",
        "conv_weights.h",
        "gate_mask.h",
        "gate_mask.cc",
    ]
    return {name: _file_sha256(os.path.join(out_dir, name)) for name in sorted(header_files)}


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_hash_object(path):
    try:
        return subprocess.check_output(
            ["git", "hash-object", path], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def audit_fixwt_headers(weights_fracnet_path):
    """Audit all FIX_WT arrays in weights_fracnet_64.h against ap_fixed<12,4,AP_RND,AP_SAT>."""
    with open(weights_fracnet_path, "r") as f:
        txt = f.read()
    arrays = re.findall(r"const FIX_WT (\w+)((?:\[\d+\])+)\s*=\s*\{(.*?)\};", txt, re.S)
    if not arrays:
        raise RuntimeError(f"No FIX_WT arrays found in {weights_fracnet_path}")

    step = 2.0 ** -8
    lo, hi = -8.0, 8.0 - step
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

    per_array = []
    bn_scale_arrays = []
    total_saturated = 0
    global_min = float("inf")
    global_max = float("-inf")
    global_max_abs_err = 0.0

    for name, dims, body in arrays:
        vals = np.array([float(x) for x in num_re.findall(body)], dtype=np.float64)
        vmin = float(vals.min())
        vmax = float(vals.max())
        global_min = min(global_min, vmin)
        global_max = max(global_max, vmax)
        sat_cnt = int(np.sum((vals < lo) | (vals > hi)))
        total_saturated += sat_cnt

        q_vals = np.clip(np.round(vals / step) * step, lo, hi)
        abs_err = np.abs(vals - q_vals)
        max_abs = float(abs_err.max())
        global_max_abs_err = max(global_max_abs_err, max_abs)

        nz = np.abs(vals) > 0.0
        max_rel = float(np.max(abs_err[nz] / np.abs(vals[nz]))) if np.any(nz) else 0.0

        entry = {
            "name": name,
            "dims": dims,
            "min": vmin,
            "max": vmax,
            "saturated_count": sat_cnt,
            "max_abs_err": max_abs,
            "max_rel_err_nonzero": max_rel,
        }
        per_array.append(entry)
        if re.search(r"bn\d*_weight_fix$", name):
            bn_scale_arrays.append(entry)

    if total_saturated > 0:
        sat_names = [e["name"] for e in per_array if e["saturated_count"] > 0]
        raise AssertionError(
            f"FIX_WT saturation detected: {total_saturated} values outside [{lo}, {hi}] in {sat_names}"
        )

    bn_scale_sorted = sorted(bn_scale_arrays, key=lambda e: e["max_rel_err_nonzero"], reverse=True)
    return {
        "num_arrays": len(per_array),
        "range_min": lo,
        "range_max": hi,
        "step_lsb": step,
        "global_min": global_min,
        "global_max": global_max,
        "total_saturated": total_saturated,
        "global_max_abs_err": global_max_abs_err,
        "top5_worst_bn_scale_by_rel_err": bn_scale_sorted[:5],
        "arrays": per_array,
    }


def verify_gate_integrity(gate_mask_cc_path, net, arch="adaptive-pg-kd"):
    """Assert parsed gates from gate_mask.cc match checkpoint expectations."""
    with open(gate_mask_cc_path, "r") as f:
        gm_txt = f.read()
    gm_vals = _parse_c_float_array(gm_txt, "gate_mask")
    if gm_vals.shape != (672,):
        raise AssertionError(f"Expected 672 gates in gate_mask.cc, got {gm_vals.shape}")

    if arch == "binput-pg":
        if not np.all(gm_vals == np.float32(0.0)):
            raise AssertionError("Expected all-zero gate_mask.cc for binput-pg control")
        return {
            "mode": "threshold_pg_all_zero_gates",
            "gate_count": int(gm_vals.size),
            "hard_gates_match_checkpoint": True,
            "gates_on": 0,
            "near_half_count": 0,
            "near_half_gates": [],
        }

    parsed_hard = (gm_vals > np.float32(0.5)).astype(np.float32)
    pg_layers = metrics_util.get_adaptive_pg_layers(net)
    is_tile_gated = any(bool(getattr(mod, "tile_gates", False)) for _, mod in pg_layers)
    if is_tile_gated:
        assert_gate_mask_tile_uniform(gm_vals)
        raw_tile_bits = np.concatenate(
            [(mod._tempered_raw_gates().detach().cpu().numpy() > 0.5).astype(np.float32) for _, mod in pg_layers]
        )
        if raw_tile_bits.shape != (42,):
            raise AssertionError(f"Expected 42 tile bits, got {raw_tile_bits.shape}")
        expected_from_tiles = np.repeat(raw_tile_bits, 16)
        if not np.array_equal(parsed_hard, expected_from_tiles):
            raise AssertionError("Parsed hard gates from gate_mask.cc do not match 42 expanded tile bits")
    ckpt_hard = np.concatenate([mod.get_hard_gates().detach().cpu().numpy() for _, mod in pg_layers])
    if not np.array_equal(parsed_hard, ckpt_hard):
        raise AssertionError("Parsed hard gates from gate_mask.cc do not match checkpoint hard gates")

    near_half = [
        {"index": int(i), "prob": float(gm_vals[i]), "hard": int(parsed_hard[i])}
        for i in range(672)
        if abs(float(gm_vals[i]) - 0.5) < 1e-3
    ]
    return {
        "gate_count": int(gm_vals.size),
        "tile_gates": bool(is_tile_gated),
        "tile_uniformity_verified": bool(is_tile_gated),
        "hard_gates_match_checkpoint": True,
        "gates_on": int(parsed_hard.sum()),
        "near_half_count": len(near_half),
        "near_half_gates": near_half,
    }


def check_float64_support(net_b1, sample_img):
    """Probe if net.double() runs cleanly without editing model code."""
    try:
        net64 = net_b1.double()
        with torch.no_grad():
            _ = net64(sample_img.double())
        net_b1.float()
        return {"supported": True, "reason": None}
    except Exception as exc:
        net_b1.float()
        return {"supported": False, "reason": f"{type(exc).__name__}: {exc}"}


def export_golden_vectors(
    net_batch,
    net_b1,
    data_dir,
    golden_dir,
    num_images=100,
    batch_size=100,
    num_layer_images=4,
    fragile_tol=1e-5,
    chunk_size=0,
    write_monolithic_conv1=True,
):
    """Run PyTorch model (batch=batch_size and batch=1) on N images and export golden vectors."""
    os.makedirs(golden_dir, exist_ok=True)
    loader = make_test_loader(data_dir, normalize_inputs=False, batch_size=batch_size, drop_last=False)

    net_batch.eval()
    net_b1.eval()
    layer_outputs = {}
    hooks = []

    def _hook(name):
        def fn(_mod, _inp, out):
            layer_outputs[name] = out[:num_layer_images].detach().cpu().numpy()
        return fn

    all_b1_chunks = []
    all_b100_chunks = []
    all_lbl_chunks = []
    encoded_list = [] if write_monolithic_conv1 else None
    all_images_for_verify = [] if write_monolithic_conv1 else None

    chunk_buf_enc = []
    chunk_buf_lbl = []
    chunk_buf_b1 = []
    chunk_buf_b100 = []
    chunk_idx = 0
    chunk_manifest = []

    def _flush_chunk(c_idx):
        if not chunk_buf_enc:
            return
        c_dir = os.path.join(golden_dir, "chunks", f"chunk_{c_idx:02d}")
        os.makedirs(c_dir, exist_ok=True)
        c_enc = np.concatenate(chunk_buf_enc, axis=0)
        c_lbl = np.concatenate(chunk_buf_lbl, axis=0)
        c_b1 = np.concatenate(chunk_buf_b1, axis=0)
        c_b100 = np.concatenate(chunk_buf_b100, axis=0)
        c_enc.tofile(os.path.join(c_dir, "conv1_input.bin"))
        c_lbl.tofile(os.path.join(c_dir, "labels.bin"))
        c_b1.tofile(os.path.join(c_dir, "golden_logits_b1.bin"))
        c_b100.tofile(os.path.join(c_dir, "golden_logits_b100.bin"))
        chunk_manifest.append({"chunk_id": c_idx, "num_images": int(c_lbl.shape[0]), "dir": f"chunks/chunk_{c_idx:02d}"})
        chunk_buf_enc.clear()
        chunk_buf_lbl.clear()
        chunk_buf_b1.clear()
        chunk_buf_b100.clear()

    collected = 0
    captured_layers = False
    for imgs, lbls in loader:
        need = min(num_images - collected, imgs.size(0))
        if need <= 0:
            break
        batch_imgs = imgs[:need]
        batch_lbls = lbls[:need].detach().cpu().numpy().astype(np.uint8)

        if not captured_layers:
            hooks.append(net_batch.encoder.register_forward_hook(_hook("encoder")))
            hooks.append(net_batch.conv1.register_forward_hook(_hook("conv1")))
            hooks.append(net_batch.bn1.register_forward_hook(_hook("bn1")))
            for l_idx in (1, 2, 3):
                layer_seq = getattr(net_batch, f"layer{l_idx}")
                for b_idx in (0, 1, 2):
                    blk = layer_seq[b_idx]
                    prefix = f"layer{l_idx}.{b_idx}"
                    for sub in ("conv1", "bn1", "rprelu1", "bn3", "conv2", "bn2", "rprelu2", "bn4"):
                        hooks.append(getattr(blk, sub).register_forward_hook(_hook(f"{prefix}.{sub}")))
            hooks.append(net_batch.linear.register_forward_hook(_hook("linear")))

        with torch.no_grad():
            enc_batch = (net_batch.encoder(batch_imgs).cpu().numpy() > 0.0).astype(np.uint8)
            logits_b100_batch = net_batch(batch_imgs).cpu().numpy().astype(np.float32)

        if not captured_layers:
            for h in hooks:
                h.remove()
            hooks.clear()
            captured_layers = True

        with torch.no_grad():
            logits_b1_batch = np.concatenate(
                [net_b1(batch_imgs[i:i + 1]).cpu().numpy().astype(np.float32) for i in range(need)],
                axis=0,
            )

        all_lbl_chunks.append(batch_lbls)
        all_b1_chunks.append(logits_b1_batch)
        all_b100_chunks.append(logits_b100_batch)
        if write_monolithic_conv1:
            encoded_list.append(enc_batch)
            all_images_for_verify.append(batch_imgs)
        if chunk_size > 0:
            chunk_buf_enc.append(enc_batch)
            chunk_buf_lbl.append(batch_lbls)
            chunk_buf_b1.append(logits_b1_batch)
            chunk_buf_b100.append(logits_b100_batch)
            if sum(x.shape[0] for x in chunk_buf_lbl) >= chunk_size:
                _flush_chunk(chunk_idx)
                chunk_idx += 1

        collected += need
        if collected >= num_images:
            break

    if collected < num_images:
        raise RuntimeError(f"Requested {num_images} images, only found {collected}")
    if chunk_size > 0 and chunk_buf_lbl:
        _flush_chunk(chunk_idx)

    labels_u8 = np.concatenate(all_lbl_chunks, axis=0)
    logits_b1 = np.concatenate(all_b1_chunks, axis=0)
    logits_b100 = np.concatenate(all_b100_chunks, axis=0)
    images = torch.cat(all_images_for_verify, dim=0) if write_monolithic_conv1 else None

    b1_vs_b100 = np.max(np.abs(logits_b1 - logits_b100), axis=1)
    fragile_indices = [int(i) for i in range(num_images) if float(b1_vs_b100[i]) > fragile_tol]
    top1_b1 = np.argmax(logits_b1, axis=1)
    top1_b100 = np.argmax(logits_b100, axis=1)
    top1_diff_indices = [int(i) for i in range(num_images) if top1_b1[i] != top1_b100[i]]

    files = {
        "labels.bin": os.path.join(golden_dir, "labels.bin"),
        "golden_logits_b1.bin": os.path.join(golden_dir, "golden_logits_b1.bin"),
        "golden_logits_b1.npy": os.path.join(golden_dir, "golden_logits_b1.npy"),
        "golden_logits_b100.bin": os.path.join(golden_dir, "golden_logits_b100.bin"),
        "golden_logits_b100.npy": os.path.join(golden_dir, "golden_logits_b100.npy"),
        "golden_labels.npy": os.path.join(golden_dir, "golden_labels.npy"),
        "golden_layers.npz": os.path.join(golden_dir, "golden_layers.npz"),
    }
    if write_monolithic_conv1:
        encoded_bin = np.concatenate(encoded_list, axis=0)
        files["conv1_input.bin"] = os.path.join(golden_dir, "conv1_input.bin")
        encoded_bin.tofile(files["conv1_input.bin"])
        enc_shape = list(encoded_bin.shape)
    else:
        enc_shape = [int(num_images), 96, 32, 32]
    labels_u8.tofile(files["labels.bin"])
    logits_b1.tofile(files["golden_logits_b1.bin"])
    np.save(files["golden_logits_b1.npy"], logits_b1)
    logits_b100.tofile(files["golden_logits_b100.bin"])
    np.save(files["golden_logits_b100.npy"], logits_b100)
    np.save(files["golden_labels.npy"], labels_u8)
    np.savez(files["golden_layers.npz"], **layer_outputs)

    file_sha256 = {name: _file_sha256(path) for name, path in sorted(files.items())}
    out_meta = {
        "num_images": int(num_images),
        "batch_size_batched": int(batch_size),
        "num_layer_images": int(num_layer_images),
        "pytorch_b1_top1_acc_pct": float((top1_b1 == labels_u8).mean() * 100.0),
        "pytorch_b100_top1_acc_pct": float((top1_b100 == labels_u8).mean() * 100.0),
        "fragile_tol": float(fragile_tol),
        "b1_vs_b100_fragile_count": len(fragile_indices),
        "b1_vs_b100_fragile_indices": fragile_indices,
        "top1_diff_b1_vs_b100_count": len(top1_diff_indices),
        "top1_diff_b1_vs_b100_indices": top1_diff_indices,
        "encoded_shape": enc_shape,
        "logits_shape": list(logits_b100.shape),
        "layer_keys": sorted(layer_outputs.keys()),
        "golden_file_sha256": file_sha256,
    }
    if chunk_manifest:
        out_meta["chunks"] = chunk_manifest
    return out_meta, images


def _parse_c_float_array(text, var_name):
    m = re.search(
        rf"const\s+(?:float|FIX_WT)\s+{re.escape(var_name)}(?:\[[^\]]*\])*\s*=\s*\{{(.*?)\}};",
        text,
        re.S,
    )
    if not m:
        raise KeyError(f"Array {var_name} not found")
    vals = [float(x.rstrip("f")) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?f?", m.group(1))]
    return np.array(vals, dtype=np.float32)


def _parse_conv_weight_all(text):
    m = re.search(r"const\s+uint64\s+conv_weight_all\[45\]\[16\]\[3\]\[3\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise KeyError("conv_weight_all not found")
    hex_vals = [int(h, 16) for h in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    if len(hex_vals) != 45 * 16 * 3 * 3:
        raise ValueError(f"Expected {45 * 16 * 3 * 3} uint64s, got {len(hex_vals)}")
    return np.array(hex_vals, dtype=np.uint64).reshape(45, 16, 3, 3)


def _unpack_conv_weights_to_float(packed, in_ch, start_group, num_tiles):
    """Unpack packed[start_group : start_group+num_tiles] uint64 words to {-1.0, +1.0} float32."""
    out_ch = num_tiles * CHANNEL_OUT_T
    w = np.empty((out_ch, in_ch, 3, 3), dtype=np.float32)
    for t in range(num_tiles):
        grp = packed[start_group + t]
        for oc in range(CHANNEL_OUT_T):
            for r in range(3):
                for c in range(3):
                    word = int(grp[oc, r, c])
                    for ic in range(in_ch):
                        bit = (word >> (63 - ic)) & 1
                        w[t * CHANNEL_OUT_T + oc, ic, r, c] = 1.0 if bit else -1.0
    return w


def _np_conv2d_3x3(x, w, stride=1):
    """Pure-NumPy float32 3x3 conv2d with padding=1."""
    n, c_in, h, width = x.shape
    c_out = w.shape[0]
    x_pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    h_out = (h + 2 - 3) // stride + 1
    w_out = (width + 2 - 3) // stride + 1
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (3, 3), axis=(2, 3))
    cols = cols[:, :, ::stride, ::stride, :, :]
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c_in * 9)
    w_mat = w.reshape(c_out, c_in * 9).T
    out = (cols @ w_mat).reshape(n, h_out, w_out, c_out).transpose(0, 3, 1, 2)
    return out.astype(np.float32, copy=False)


def _np_quantsign_2bit(x):
    """Pure-NumPy 2-bit QuantSign matching utils/quantization.py QuantSign(bits=2)."""
    delta = np.float32(2.0 / 3.0)
    xc = np.clip(x, np.float32(-1.0), np.float32(1.0))
    return (np.round((xc + np.float32(1.0)) / delta) * delta - np.float32(1.0)).astype(np.float32)


def _np_sign_bipolar(x):
    """Bipolar sign matching FastSign forward."""
    return np.sign(x).astype(np.float32)


def _load_parsed_hls_model(out_dir):
    with open(os.path.join(out_dir, "weights_tb.h"), "r") as f:
        tb_txt = f.read()
    with open(os.path.join(out_dir, "conv_weights.h"), "r") as f:
        cw_txt = f.read()
    with open(os.path.join(out_dir, "gate_mask.cc"), "r") as f:
        gm_txt = f.read()

    gate_mask = _parse_c_float_array(gm_txt, "gate_mask")
    if gate_mask.shape != (672,):
        raise AssertionError(f"Reloaded gate_mask shape mismatch: {gate_mask.shape}")
    packed = _parse_conv_weight_all(cw_txt)

    w_conv1 = np.concatenate(
        [_unpack_conv_weights_to_float(packed, 32, g, 1) for g in range(3)], axis=1
    )
    bn1_w = _parse_c_float_array(tb_txt, "bn1_weight").reshape(1, 16, 1, 1)
    bn1_b = _parse_c_float_array(tb_txt, "bn1_bias").reshape(1, 16, 1, 1)

    blocks = []
    grp_ptr = 3
    gate_ptr = 0
    for l_idx, (c_out, first_in, first_stride) in ((1, (16, 16, 1)), (2, (32, 16, 2)), (3, (64, 32, 2))):
        n_tiles = c_out // 16
        for b_idx in (0, 1, 2):
            bg = f"layer{l_idx}_{b_idx}"
            bgn = f"layer{l_idx}.{b_idx}"
            for conv_idx in (1, 2):
                c_in = first_in if (b_idx == 0 and conv_idx == 1) else c_out
                stride = first_stride if (b_idx == 0 and conv_idx == 1) else 1
                w_bin = _unpack_conv_weights_to_float(packed, c_in, grp_ptr, n_tiles)
                grp_ptr += n_tiles
                gates = (gate_mask[gate_ptr:gate_ptr + c_out] > np.float32(0.5)).astype(np.float32).reshape(1, c_out, 1, 1)
                gate_ptr += c_out
                bn_sc_idx = 3 if conv_idx == 1 else 4
                blocks.append({
                    "name": f"{bgn}.conv{conv_idx}",
                    "bn_out_name": f"{bgn}.bn{bn_sc_idx}",
                    "w_bin": w_bin,
                    "stride": stride,
                    "gates": gates,
                    "downsample": (b_idx == 0 and conv_idx == 1 and first_stride == 2),
                    "bn_w": _parse_c_float_array(tb_txt, f"{bg}_bn{conv_idx}_weight").reshape(1, c_out, 1, 1),
                    "bn_b": _parse_c_float_array(tb_txt, f"{bg}_bn{conv_idx}_bias").reshape(1, c_out, 1, 1),
                    "thresh": _parse_c_float_array(tb_txt, f"{bg}_conv{conv_idx}_threshold").reshape(1, c_out, 1, 1),
                    "sx": _parse_c_float_array(tb_txt, f"{bg}_rprelu{conv_idx}_shift_x_bias").reshape(1, c_out, 1, 1),
                    "sy": _parse_c_float_array(tb_txt, f"{bg}_rprelu{conv_idx}_shift_y_bias").reshape(1, c_out, 1, 1),
                    "pw": _parse_c_float_array(tb_txt, f"{bg}_rprelu{conv_idx}_prelu_weight").reshape(1, c_out, 1, 1),
                    "sc_w": _parse_c_float_array(tb_txt, f"{bg}_bn{bn_sc_idx}_weight").reshape(1, c_out, 1, 1),
                    "sc_b": _parse_c_float_array(tb_txt, f"{bg}_bn{bn_sc_idx}_bias").reshape(1, c_out, 1, 1),
                })
    assert grp_ptr == 45 and gate_ptr == 672
    lw = _parse_c_float_array(tb_txt, "linear_weight").reshape(10, 64)
    lb = _parse_c_float_array(tb_txt, "linear_bias")
    return w_conv1, bn1_w, bn1_b, blocks, lw, lb


def _run_np_block(inp, blk, arch="adaptive-pg-kd"):
    q_x = _np_quantsign_2bit(inp)
    out_msb = _np_conv2d_3x3(_np_sign_bipolar(q_x), blk["w_bin"], stride=blk["stride"]) * np.float32(2.0 / 3.0)
    out_full = _np_conv2d_3x3(q_x, blk["w_bin"], stride=blk["stride"])
    if arch == "binput-pg":
        scaled = np.clip(np.float32(5.0) * (out_msb - blk["thresh"]), np.float32(-80.0), np.float32(80.0))
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-scaled))
        mask = (sig > np.float32(0.5)).astype(np.float32)
    else:
        mask = blk["gates"]
    co = (np.float32(1.0) - mask) * out_msb + mask * out_full
    co = co * blk["bn_w"] + blk["bn_b"]
    t = co + blk["sx"]
    t = np.where(t < 0, blk["pw"] * t, t) + blk["sy"]
    if blk["downsample"]:
        n_b, c_b, h_b, w_b = inp.shape
        sc_half = inp.reshape(n_b, c_b, h_b // 2, 2, w_b // 2, 2).mean(axis=(3, 5))
        sc = np.concatenate((sc_half, sc_half), axis=1)
    else:
        sc = inp
    return (t + sc) * blk["sc_w"] + blk["sc_b"]


def _run_np_forward(x, model_tuple, arch="adaptive-pg-kd"):
    w_conv1, bn1_w, bn1_b, blocks, lw, lb = model_tuple
    out = _np_conv2d_3x3(x, w_conv1, stride=1) * bn1_w + bn1_b
    for blk in blocks:
        out = _run_np_block(out, blk, arch=arch)
    pooled = out.mean(axis=(2, 3))
    return (pooled @ lw.T + lb).astype(np.float32)


def verify_isolated_blocks(net_batch, images, model_tuple, batch_size=100, tol=1e-5, linear_rel_tol=1e-5, arch="adaptive-pg-kd"):
    """Gate (i): isolated per-block check across all N images x 18 blocks (< tol), plus linear rel check."""
    w_conv1, bn1_w, bn1_b, blocks, lw, lb = model_tuple
    net_batch.eval()
    n_img = images.size(0)

    layer_names = ["encoder", "bn1"] + [b["bn_out_name"] for b in blocks]
    captured = {k: [] for k in layer_names}
    hooks = [
        net_batch.encoder.register_forward_hook(lambda _m, _i, o: captured["encoder"].append(o.detach().cpu().numpy())),
        net_batch.bn1.register_forward_hook(lambda _m, _i, o: captured["bn1"].append(o.detach().cpu().numpy())),
    ]
    for l_idx in (1, 2, 3):
        for b_idx in (0, 1, 2):
            blk = getattr(net_batch, f"layer{l_idx}")[b_idx]
            for s in ("bn3", "bn4"):
                key = f"layer{l_idx}.{b_idx}.{s}"
                hooks.append(
                    getattr(blk, s).register_forward_hook(
                        lambda _m, _i, o, k=key: captured[k].append(o.detach().cpu().numpy())
                    )
                )
    pt_logits_list = []
    with torch.no_grad():
        for start in range(0, n_img, batch_size):
            pt_logits_list.append(net_batch(images[start:start + batch_size]).cpu().numpy())
    for h in hooks:
        h.remove()

    pt_acts = {k: np.concatenate(v, axis=0) for k, v in captured.items()}
    pt_logits = np.concatenate(pt_logits_list, axis=0)

    bn1_np = _np_conv2d_3x3(pt_acts["encoder"], w_conv1, stride=1) * bn1_w + bn1_b
    max_bn1_err = float(np.max(np.abs(bn1_np - pt_acts["bn1"])))

    per_block_max_err = {}
    prev_key = "bn1"
    for blk in blocks:
        out_np = _run_np_block(pt_acts[prev_key], blk, arch=arch)
        per_block_max_err[blk["name"]] = float(np.max(np.abs(out_np - pt_acts[blk["bn_out_name"]])))
        prev_key = blk["bn_out_name"]

    lin_np = (pt_acts["layer3.2.bn4"].mean(axis=(2, 3)) @ lw.T + lb).astype(np.float32)
    lin_diff = np.abs(lin_np - pt_logits)
    max_lin_err = float(np.max(lin_diff))
    lin_idx = np.unravel_index(np.argmax(lin_diff), lin_diff.shape)
    lin_logit_at_max = float(pt_logits[lin_idx])
    lin_ulp = float(np.spacing(np.float32(lin_logit_at_max)))
    lin_rel_err = float(np.max(lin_diff / np.maximum(1.0, np.abs(pt_logits))))

    blocks_pass = (max_bn1_err < tol) and all(v < tol for v in per_block_max_err.values())
    linear_pass = lin_rel_err < linear_rel_tol
    return {
        "blocks_pass": bool(blocks_pass),
        "linear_pass": bool(linear_pass),
        "max_bn1_err": max_bn1_err,
        "max_block_err": max(per_block_max_err.values()),
        "max_linear_abs_err": max_lin_err,
        "max_linear_rel_err": lin_rel_err,
        "max_linear_err_in_ulps": float(max_lin_err / lin_ulp) if lin_ulp > 0 else 0.0,
        "max_abs_logit": float(np.max(np.abs(pt_logits))),
        "per_block_max_err": per_block_max_err,
    }


def verify_exported_hls_data(
    out_dir,
    golden_dir,
    net_batch=None,
    images=None,
    tol=1e-5,
    linear_rel_tol=1e-5,
    batch_size=100,
    abort_on_fail=True,
    arch="adaptive-pg-kd",
):
    """Evaluate H1 gates (i), (ii), (iii); abort only when abort_on_fail=True."""
    model_tuple = _load_parsed_hls_model(out_dir)

    logits_b1 = np.fromfile(os.path.join(golden_dir, "golden_logits_b1.bin"), dtype=np.float32).reshape(-1, 10)
    logits_b100 = np.fromfile(os.path.join(golden_dir, "golden_logits_b100.bin"), dtype=np.float32).reshape(-1, 10)
    n_img = logits_b100.shape[0]
    raw_in = np.fromfile(os.path.join(golden_dir, "conv1_input.bin"), dtype=np.uint8).reshape(n_img, 96, 32, 32)
    x = raw_in.astype(np.float32) * np.float32(2.0) - np.float32(1.0)

    isolated_summary = None
    gate_i_pass = True
    if net_batch is not None and images is not None:
        isolated_summary = verify_isolated_blocks(
            net_batch, images, model_tuple, batch_size=batch_size, tol=tol, linear_rel_tol=linear_rel_tol, arch=arch
        )
        gate_i_pass = bool(isolated_summary["blocks_pass"] and isolated_summary["linear_pass"])

    np_logits = np.concatenate(
        [_run_np_forward(x[s:s + batch_size], model_tuple, arch=arch) for s in range(0, n_img, batch_size)],
        axis=0,
    )

    pred_np = np.argmax(np_logits, axis=1)
    pred_b1 = np.argmax(logits_b1, axis=1)
    pred_b100 = np.argmax(logits_b100, axis=1)
    agree_b1 = float((pred_np == pred_b1).mean() * 100.0)
    agree_b100 = float((pred_np == pred_b100).mean() * 100.0)
    gate_ii_pass = (agree_b1 == 100.0) and (agree_b100 == 100.0)

    err_b1 = np.max(np.abs(np_logits - logits_b1), axis=1)
    err_b100 = np.max(np.abs(np_logits - logits_b100), axis=1)
    min_err = np.minimum(err_b1, err_b100)
    max_min_err = float(np.max(min_err))
    gate_iii_pass = max_min_err < tol

    b1_vs_b100_fragile = [int(i) for i in range(n_img) if float(np.max(np.abs(logits_b1[i] - logits_b100[i]))) > tol]
    numpy_outliers = [int(i) for i in range(n_img) if float(min_err[i]) >= tol]
    fragile_union = sorted(set(b1_vs_b100_fragile) | set(numpy_outliers))

    b1_vs_b100_set = set(b1_vs_b100_fragile)
    non_fragile_mask = np.array([i not in b1_vs_b100_set for i in range(n_img)], dtype=bool)
    non_fragile_max_b100 = float(np.max(err_b100[non_fragile_mask])) if np.any(non_fragile_mask) else 0.0
    non_fragile_max_b1 = float(np.max(err_b1[non_fragile_mask])) if np.any(non_fragile_mask) else 0.0

    matched_variant = {
        int(i): ("batch1" if err_b1[i] < err_b100[i] else "batch100")
        for i in b1_vs_b100_fragile
    }
    matched_variant_counts = {
        "batch1": sum(1 for v in matched_variant.values() if v == "batch1"),
        "batch100": sum(1 for v in matched_variant.values() if v == "batch100"),
    }

    result = {
        "tol": float(tol),
        "linear_rel_tol": float(linear_rel_tol),
        "gates": {
            "gate_i_isolated_blocks": "pass" if gate_i_pass else "fail",
            "gate_ii_top1_100pct": "pass" if gate_ii_pass else "fail",
            "gate_iii_end_to_end": "pass" if gate_iii_pass else "fail",
        },
        "isolated_blocks": isolated_summary,
        "top1_agreement_vs_b1_pct": agree_b1,
        "top1_agreement_vs_b100_pct": agree_b100,
        "top1_disagree_vs_b1_indices": [int(i) for i in range(n_img) if pred_np[i] != pred_b1[i]],
        "top1_disagree_vs_b100_indices": [int(i) for i in range(n_img) if pred_np[i] != pred_b100[i]],
        "max_end_to_end_min_err": max_min_err,
        "non_fragile_max_err_vs_b1": non_fragile_max_b1,
        "non_fragile_max_err_vs_b100": non_fragile_max_b100,
        "numpy_outlier_count": len(numpy_outliers),
        "numpy_outlier_indices": numpy_outliers,
        "fragile_union_count": len(fragile_union),
        "fragile_union_indices": fragile_union,
        "fragile_matched_variant": matched_variant,
        "fragile_matched_variant_counts": matched_variant_counts,
    }
    if abort_on_fail and not (gate_i_pass and gate_ii_pass and gate_iii_pass):
        raise AssertionError(f"H1 gate failed: {json.dumps(result['gates'])}")
    return result


def _run_golden_and_verify(
    net_batch,
    net_b1,
    data_dir,
    out_dir,
    golden_dir,
    num_images,
    batch_size,
    num_layer_images,
    tol,
    linear_rel_tol,
    abort_on_fail,
    arch="adaptive-pg-kd",
    skip_numpy_gates=False,
    chunk_size=0,
):
    write_mono = not (chunk_size > 0 and skip_numpy_gates)
    golden_summary, images = export_golden_vectors(
        net_batch,
        net_b1,
        data_dir,
        golden_dir,
        num_images=num_images,
        batch_size=batch_size,
        num_layer_images=num_layer_images,
        fragile_tol=tol,
        chunk_size=chunk_size,
        write_monolithic_conv1=write_mono,
    )
    if skip_numpy_gates:
        verify_summary = {
            "status": "skipped",
            "gates": {
                "gate_i_isolated_blocks": "skipped",
                "gate_ii_top1_100pct": "skipped",
                "gate_iii_end_to_end": "skipped",
            },
        }
        golden_summary["fragile_union_count"] = golden_summary["b1_vs_b100_fragile_count"]
        golden_summary["fragile_union_indices"] = golden_summary["b1_vs_b100_fragile_indices"]
        return golden_summary, verify_summary

    verify_summary = verify_exported_hls_data(
        out_dir,
        golden_dir,
        net_batch=net_batch,
        images=images,
        tol=tol,
        linear_rel_tol=linear_rel_tol,
        batch_size=batch_size,
        abort_on_fail=abort_on_fail,
        arch=arch,
    )
    golden_summary["numpy_outlier_indices"] = verify_summary["numpy_outlier_indices"]
    golden_summary["fragile_union_count"] = verify_summary["fragile_union_count"]
    golden_summary["fragile_union_indices"] = verify_summary["fragile_union_indices"]
    return golden_summary, verify_summary


def main():
    parser = argparse.ArgumentParser(description="Export HLS weights, gate mask, and golden CIFAR-10 vectors.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument(
        "--arch",
        default="adaptive-pg-kd",
        choices=["adaptive-pg-kd", "adaptive-pg", "binput-pg"],
        help="Checkpoint architecture for strict loading and PG reference semantics.",
    )
    parser.add_argument("--data_dir", default=os.path.join(REPO_ROOT, "cifar10_data"))
    parser.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "results", "hls_export", "source"))
    parser.add_argument("--golden_dir", default=os.path.join(REPO_ROOT, "results", "hls_export", "golden"))
    parser.add_argument("--golden_1000_dir", default=None, help="Optional directory to also export and record N=1000.")
    parser.add_argument("--manifest_copy", default=None)
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--num_layer_images", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=0, help="Optional conv1_input chunk size (e.g. 1000) under chunks/chunk_XX/.")
    parser.add_argument("--skip_numpy_gates", action="store_true", help="Skip NumPy verification gates and record them as 'skipped'.")
    parser.add_argument("--no_abort_gates", action="store_true", help="Record H1 gate pass/fail in manifest without aborting on N<=100.")
    parser.add_argument("--tile_gates", action="store_true", help="Require tile-gated checkpoint (42 tile logits expanded to 672).")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--linear_rel_tol", type=float, default=1e-5)
    args = parser.parse_args()

    spec = {
        "name": os.path.splitext(os.path.basename(args.checkpoint))[0],
        "arch": args.arch,
        "checkpoint": args.checkpoint,
        "allow_legacy_placeholder_remap": (args.arch == "binput-pg"),
        "tile_gates": True if args.tile_gates else None,
    }
    net_batch, remap_info = load_model_strict(spec, batch_size=args.batch_size)
    net_b1, _ = load_model_strict(spec, batch_size=1)
    net_batch.eval()
    net_b1.eval()

    params, gate_mask = extract_folded_params(net_batch, arch=args.arch)
    packed_weights = pack_conv_weights(params)
    exported_header_sha256 = write_hls_headers(args.out_dir, params, packed_weights, gate_mask)

    fixwt_audit = audit_fixwt_headers(os.path.join(args.out_dir, "weights_fracnet_64.h"))
    gate_integrity = verify_gate_integrity(os.path.join(args.out_dir, "gate_mask.cc"), net_batch, arch=args.arch)

    skip_gates = args.skip_numpy_gates or (args.num_images > 1000)
    abort_main = (args.num_images <= 100) and (args.arch != "binput-pg") and (not skip_gates) and (not args.no_abort_gates)
    golden_summary, verify_summary = _run_golden_and_verify(
        net_batch,
        net_b1,
        args.data_dir,
        args.out_dir,
        args.golden_dir,
        num_images=args.num_images,
        batch_size=args.batch_size,
        num_layer_images=args.num_layer_images,
        tol=args.tol,
        linear_rel_tol=args.linear_rel_tol,
        abort_on_fail=abort_main,
        arch=args.arch,
        skip_numpy_gates=skip_gates,
        chunk_size=args.chunk_size,
    )

    loader_probe = make_test_loader(args.data_dir, normalize_inputs=False, batch_size=1, drop_last=False)
    sample_img, _ = next(iter(loader_probe))
    float64_support = check_float64_support(net_b1, sample_img)

    n1000_section = None
    if args.golden_1000_dir:
        g1000, v1000 = _run_golden_and_verify(
            net_batch,
            net_b1,
            args.data_dir,
            args.out_dir,
            args.golden_1000_dir,
            num_images=1000,
            batch_size=args.batch_size,
            num_layer_images=args.num_layer_images,
            tol=args.tol,
            linear_rel_tol=args.linear_rel_tol,
            abort_on_fail=False,
            arch=args.arch,
        )
        n1000_section = {"golden": g1000, "roundtrip_verification": v1000}

    off_tiles = int(sum(1 for t in range(0, 672, 16) if np.sum(gate_mask[t:t + 16] > 0.5) == 0))
    summary = {
        "arch": args.arch,
        "legacy_buffer_remap": remap_info,
        "checkpoint_basename": os.path.basename(args.checkpoint),
        "checkpoint_sha256": _file_sha256(args.checkpoint),
        "commit_hash": metrics_util.get_git_commit_hash(REPO_ROOT),
        "export_script_git_blob": _git_hash_object(os.path.abspath(__file__)),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "float64_support": float64_support,
        "gate_count": int(gate_mask.size),
        "gates_on": gate_integrity["gates_on"],
        "off_16ch_tiles": off_tiles,
        "exported_header_sha256": exported_header_sha256,
        "fixwt_audit": {k: v for k, v in fixwt_audit.items() if k != "arrays"},
        "gate_integrity": gate_integrity,
        "golden": golden_summary,
        "roundtrip_verification": verify_summary,
    }
    if n1000_section is not None:
        summary["n1000"] = n1000_section

    manifest_path = os.path.join(args.golden_dir, "golden_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(summary, f, indent=2)
    if args.manifest_copy:
        os.makedirs(os.path.dirname(os.path.abspath(args.manifest_copy)), exist_ok=True)
        with open(args.manifest_copy, "w") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
