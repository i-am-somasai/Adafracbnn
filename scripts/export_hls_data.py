#!/usr/bin/env python3
"""Export Ada-FracBNN weights, 672-gate mask, and golden CIFAR-10 vectors for HLS."""
import argparse
import hashlib
import json
import os
import platform
import re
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


def extract_folded_params(net):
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
    params["encoder_placeholder"] = (
        net.encoder.template.detach().cpu().float().view(-1).numpy()
    )

    pg_layers = metrics_util.get_adaptive_pg_layers(net)
    names = [name for name, _ in pg_layers]
    if names != EXPECTED_LAYER_ORDER:
        raise RuntimeError(f"Unexpected adaptive PG layer order: {names}")

    gate_probs = []
    for _, mod in pg_layers:
        with torch.no_grad():
            probs = mod._tempered_gates().detach().cpu().float().numpy()
        gate_probs.append(probs)
    gate_mask = np.concatenate(gate_probs, axis=0)
    if gate_mask.shape != (672,):
        raise RuntimeError(f"Expected 672 gates, got {gate_mask.shape}")
    return params, gate_mask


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
        "// Auto-generated Ada-FracBNN gating mask from model_adaptive-pg-kd_seed42.pt",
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


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_golden_vectors(
    net_batch,
    net_b1,
    data_dir,
    golden_dir,
    num_images=100,
    batch_size=100,
    num_layer_images=4,
    fragile_tol=1e-5,
):
    """Run PyTorch model (batch=100 and batch=1) on N images and export golden vectors."""
    os.makedirs(golden_dir, exist_ok=True)
    loader = make_test_loader(data_dir, normalize_inputs=False, batch_size=batch_size, drop_last=False)

    all_images = []
    all_labels = []
    collected = 0
    for imgs, lbls in loader:
        need = min(num_images - collected, imgs.size(0))
        all_images.append(imgs[:need])
        all_labels.append(lbls[:need])
        collected += need
        if collected >= num_images:
            break
    if collected < num_images:
        raise RuntimeError(f"Requested {num_images} images, only found {collected}")

    images = torch.cat(all_images, dim=0)
    labels = torch.cat(all_labels, dim=0)

    # Capture per-layer outputs on the first num_layer_images from batch=batch_size
    net_batch.eval()
    net_b1.eval()
    layer_outputs = {}
    hooks = []

    def _hook(name):
        def fn(_mod, _inp, out):
            layer_outputs[name] = out[:num_layer_images].detach().cpu().numpy()
        return fn

    first_batch = images[:min(batch_size, num_images)]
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
        _ = net_batch(first_batch)
    for h in hooks:
        h.remove()

    # Batched logits (batch_size=100) + encoder inputs
    encoded_list = []
    logits_b100_list = []
    with torch.no_grad():
        for start in range(0, num_images, batch_size):
            chunk = images[start:start + batch_size]
            encoded_list.append((net_batch.encoder(chunk).cpu().numpy() > 0.0).astype(np.uint8))
            logits_b100_list.append(net_batch(chunk).cpu().numpy().astype(np.float32))
    encoded_bin = np.concatenate(encoded_list, axis=0)
    logits_b100 = np.concatenate(logits_b100_list, axis=0)

    # Single-image logits (batch_size=1)
    logits_b1_list = []
    with torch.no_grad():
        for i in range(num_images):
            logits_b1_list.append(net_b1(images[i:i + 1]).cpu().numpy().astype(np.float32))
    logits_b1 = np.concatenate(logits_b1_list, axis=0)

    labels_u8 = labels.detach().cpu().numpy().astype(np.uint8)
    b1_vs_b100 = np.max(np.abs(logits_b1 - logits_b100), axis=1)
    fragile_indices = [int(i) for i in range(num_images) if float(b1_vs_b100[i]) > fragile_tol]
    top1_b1 = np.argmax(logits_b1, axis=1)
    top1_b100 = np.argmax(logits_b100, axis=1)
    top1_diff_indices = [int(i) for i in range(num_images) if top1_b1[i] != top1_b100[i]]

    files = {
        "conv1_input.bin": os.path.join(golden_dir, "conv1_input.bin"),
        "labels.bin": os.path.join(golden_dir, "labels.bin"),
        "golden_logits_b1.bin": os.path.join(golden_dir, "golden_logits_b1.bin"),
        "golden_logits_b1.npy": os.path.join(golden_dir, "golden_logits_b1.npy"),
        "golden_logits_b100.bin": os.path.join(golden_dir, "golden_logits_b100.bin"),
        "golden_logits_b100.npy": os.path.join(golden_dir, "golden_logits_b100.npy"),
        "golden_labels.npy": os.path.join(golden_dir, "golden_labels.npy"),
        "golden_layers.npz": os.path.join(golden_dir, "golden_layers.npz"),
    }
    encoded_bin.tofile(files["conv1_input.bin"])
    labels_u8.tofile(files["labels.bin"])
    logits_b1.tofile(files["golden_logits_b1.bin"])
    np.save(files["golden_logits_b1.npy"], logits_b1)
    logits_b100.tofile(files["golden_logits_b100.bin"])
    np.save(files["golden_logits_b100.npy"], logits_b100)
    np.save(files["golden_labels.npy"], labels_u8)
    np.savez(files["golden_layers.npz"], **layer_outputs)

    file_sha256 = {name: _file_sha256(path) for name, path in sorted(files.items())}
    return {
        "num_images": int(num_images),
        "batch_size_batched": int(batch_size),
        "num_layer_images": int(num_layer_images),
        "pytorch_b1_top1_acc_pct": float((top1_b1 == labels_u8).mean() * 100.0),
        "pytorch_b100_top1_acc_pct": float((top1_b100 == labels_u8).mean() * 100.0),
        "fragile_tol": float(fragile_tol),
        "fragile_count": len(fragile_indices),
        "fragile_indices": fragile_indices,
        "top1_diff_b1_vs_b100_count": len(top1_diff_indices),
        "top1_diff_b1_vs_b100_indices": top1_diff_indices,
        "encoded_shape": list(encoded_bin.shape),
        "logits_shape": list(logits_b100.shape),
        "layer_keys": sorted(layer_outputs.keys()),
        "golden_file_sha256": file_sha256,
    }, images


def _parse_c_float_array(text, var_name):
    m = re.search(
        rf"const\s+(?:float|FIX_WT)\s+{re.escape(var_name)}(?:\[[^\]]*\])*\s*=\s*\{{(.*?)\}};",
        text,
        re.S,
    )
    if not m:
        raise KeyError(f"Array {var_name} not found")
    vals = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))]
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


def _run_np_block(inp, blk):
    q_x = _np_quantsign_2bit(inp)
    out_msb = _np_conv2d_3x3(_np_sign_bipolar(q_x), blk["w_bin"], stride=blk["stride"]) * np.float32(2.0 / 3.0)
    out_full = _np_conv2d_3x3(q_x, blk["w_bin"], stride=blk["stride"])
    co = (np.float32(1.0) - blk["gates"]) * out_msb + blk["gates"] * out_full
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


def _run_np_forward(x, model_tuple):
    w_conv1, bn1_w, bn1_b, blocks, lw, lb = model_tuple
    out = _np_conv2d_3x3(x, w_conv1, stride=1) * bn1_w + bn1_b
    for blk in blocks:
        out = _run_np_block(out, blk)
    pooled = out.mean(axis=(2, 3))
    return (pooled @ lw.T + lb).astype(np.float32)


def verify_isolated_blocks(net_batch, images, model_tuple, batch_size=100, tol=1e-5):
    """Gate (i): isolated per-block check across all N images x 18 blocks (< tol)."""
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

    # Check conv1 + bn1
    bn1_np = _np_conv2d_3x3(pt_acts["encoder"], w_conv1, stride=1) * bn1_w + bn1_b
    max_bn1_err = float(np.max(np.abs(bn1_np - pt_acts["bn1"])))
    if max_bn1_err >= tol:
        raise AssertionError(f"Isolated bn1 error {max_bn1_err:.6e} >= {tol}")

    # Check all 18 blocks fed with PyTorch's exact input activation
    per_block_max_err = {}
    prev_key = "bn1"
    for blk in blocks:
        out_np = _run_np_block(pt_acts[prev_key], blk)
        err = float(np.max(np.abs(out_np - pt_acts[blk["bn_out_name"]])))
        per_block_max_err[blk["name"]] = err
        if err >= tol:
            raise AssertionError(f"Isolated block {blk['name']} error {err:.6e} >= {tol}")
        prev_key = blk["bn_out_name"]

    # Check avgpool + linear
    lin_np = (pt_acts["layer3.2.bn4"].mean(axis=(2, 3)) @ lw.T + lb).astype(np.float32)
    max_lin_err = float(np.max(np.abs(lin_np - pt_logits)))
    if max_lin_err >= tol:
        raise AssertionError(f"Isolated linear error {max_lin_err:.6e} >= {tol}")

    return {
        "max_bn1_err": max_bn1_err,
        "max_block_err": max(per_block_max_err.values()),
        "max_linear_err": max_lin_err,
        "per_block_max_err": per_block_max_err,
    }


def verify_exported_hls_data(out_dir, golden_dir, net_batch=None, images=None, tol=1e-5, batch_size=100):
    """Verify reloaded C headers under strict H1 gates (i), (ii), (iii) at tol=1e-5."""
    model_tuple = _load_parsed_hls_model(out_dir)

    logits_b1 = np.fromfile(os.path.join(golden_dir, "golden_logits_b1.bin"), dtype=np.float32).reshape(-1, 10)
    logits_b100 = np.fromfile(os.path.join(golden_dir, "golden_logits_b100.bin"), dtype=np.float32).reshape(-1, 10)
    n_img = logits_b100.shape[0]
    raw_in = np.fromfile(os.path.join(golden_dir, "conv1_input.bin"), dtype=np.uint8).reshape(n_img, 96, 32, 32)
    x = raw_in.astype(np.float32) * np.float32(2.0) - np.float32(1.0)

    # Gate (i): isolated per-block check when PyTorch model & images are provided
    isolated_summary = None
    if net_batch is not None and images is not None:
        isolated_summary = verify_isolated_blocks(net_batch, images, model_tuple, batch_size=batch_size, tol=tol)

    # Batched NumPy forward (chunks of batch_size)
    np_logits = np.concatenate(
        [_run_np_forward(x[s:s + batch_size], model_tuple) for s in range(0, n_img, batch_size)],
        axis=0,
    )

    # Gate (ii): 100% top-1 agreement with PyTorch (both b1 and b100)
    pred_np = np.argmax(np_logits, axis=1)
    pred_b1 = np.argmax(logits_b1, axis=1)
    pred_b100 = np.argmax(logits_b100, axis=1)
    agree_b1 = float((pred_np == pred_b1).mean() * 100.0)
    agree_b100 = float((pred_np == pred_b100).mean() * 100.0)
    if agree_b1 != 100.0 or agree_b100 != 100.0:
        raise AssertionError(
            f"Top-1 agreement below 100%: vs_b1={agree_b1:.2f}%, vs_b100={agree_b100:.2f}%"
        )

    # Gate (iii): every image within tol of PyTorch batch=1 OR batch=100 logits
    err_b1 = np.max(np.abs(np_logits - logits_b1), axis=1)
    err_b100 = np.max(np.abs(np_logits - logits_b100), axis=1)
    min_err = np.minimum(err_b1, err_b100)
    max_min_err = float(np.max(min_err))
    if max_min_err >= tol:
        bad = [(int(i), float(err_b1[i]), float(err_b100[i])) for i in range(n_img) if min_err[i] >= tol]
        raise AssertionError(
            f"End-to-end min(|np-b1|, |np-b100|) >= {tol} on {len(bad)} images: {bad[:5]}"
        )

    non_fragile_mask = np.max(np.abs(logits_b1 - logits_b100), axis=1) <= tol
    non_fragile_max_b100 = float(np.max(err_b100[non_fragile_mask])) if np.any(non_fragile_mask) else 0.0
    non_fragile_max_b1 = float(np.max(err_b1[non_fragile_mask])) if np.any(non_fragile_mask) else 0.0
    matched_variant = {
        int(i): ("batch1" if err_b1[i] < err_b100[i] else "batch100")
        for i in range(n_img) if not non_fragile_mask[i]
    }
    return {
        "tol": float(tol),
        "isolated_blocks": isolated_summary,
        "top1_agreement_vs_b1_pct": agree_b1,
        "top1_agreement_vs_b100_pct": agree_b100,
        "max_end_to_end_min_err": max_min_err,
        "non_fragile_max_err_vs_b1": non_fragile_max_b1,
        "non_fragile_max_err_vs_b100": non_fragile_max_b100,
        "fragile_matched_variant": matched_variant,
    }


def main():
    parser = argparse.ArgumentParser(description="Export HLS weights, gate mask, and golden CIFAR-10 vectors.")
    parser.add_argument(
        "--checkpoint",
        default="/home/somasai/Downloads/adafracbnn_artifacts/model_adaptive-pg-kd_seed42.pt",
    )
    parser.add_argument("--data_dir", default=os.path.join(REPO_ROOT, "cifar10_data"))
    parser.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "results", "hls_export", "source"))
    parser.add_argument("--golden_dir", default=os.path.join(REPO_ROOT, "results", "hls_export", "golden"))
    parser.add_argument("--manifest_copy", default=None)
    parser.add_argument("--num_images", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--num_layer_images", type=int, default=4)
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    net_batch, _ = load_model_strict(
        {"name": "adaptive-pg-kd-seed42", "arch": "adaptive-pg-kd", "checkpoint": args.checkpoint},
        batch_size=args.batch_size,
    )
    net_b1, _ = load_model_strict(
        {"name": "adaptive-pg-kd-seed42", "arch": "adaptive-pg-kd", "checkpoint": args.checkpoint},
        batch_size=1,
    )
    net_batch.eval()
    net_b1.eval()

    params, gate_mask = extract_folded_params(net_batch)
    packed_weights = pack_conv_weights(params)
    write_hls_headers(args.out_dir, params, packed_weights, gate_mask)

    golden_summary, images = export_golden_vectors(
        net_batch,
        net_b1,
        args.data_dir,
        args.golden_dir,
        num_images=args.num_images,
        batch_size=args.batch_size,
        num_layer_images=args.num_layer_images,
        fragile_tol=args.tol,
    )
    verify_summary = verify_exported_hls_data(
        args.out_dir,
        args.golden_dir,
        net_batch=net_batch,
        images=images,
        tol=args.tol,
        batch_size=args.batch_size,
    )

    on_gates = int((gate_mask > 0.5).sum())
    off_tiles = int(sum(1 for t in range(0, 672, 16) if np.sum(gate_mask[t:t + 16] > 0.5) == 0))
    summary = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": _file_sha256(args.checkpoint),
        "commit_hash": metrics_util.get_git_commit_hash(REPO_ROOT),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "gate_count": int(gate_mask.size),
        "gates_on": on_gates,
        "off_16ch_tiles": off_tiles,
        "golden": golden_summary,
        "roundtrip_verification": verify_summary,
    }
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
