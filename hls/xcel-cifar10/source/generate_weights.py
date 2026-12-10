#!/usr/bin/env python3
"""
generate_weights.py  –  AdaFracBNN Weight Generator
=====================================================
Loads a PyTorch checkpoint (model_adaptive-pg-kd.pt) and generates:
  1. weights_tb.h          – float arrays for the C simulation testbench
  2. weights_fracnet_64.h  – FIX_WT (ap_fixed<12,4>) arrays for HLS synthesis
  3. gate_mask.cc + gate_mask.bin  – gate mask from sigmoid(gate_logits)

Usage (Kaggle / Colab):
    !python generate_weights.py model_adaptive-pg-kd.pt

The generated files will be in the current directory.
Copy them into your xcel-cifar10/source/ folder.
"""

import sys, os, re, struct, math
import numpy as np

# ───────────────────────────────────────────────────────────
# Configuration
# ───────────────────────────────────────────────────────────
CHANNEL_OUT_T = 16          # Tile size for output channels
MAX_TILES     = 4           # Max tiles = CHANNEL_OUT_MAX / CHANNEL_OUT_T = 64/16
FIX_WT_TOTAL_BITS = 12      # ap_fixed<12, 4>
FIX_WT_INT_BITS   = 4       # 4 integer bits => 8 fractional bits
FIX_WT_FRAC_BITS  = FIX_WT_TOTAL_BITS - FIX_WT_INT_BITS  # = 8

# ───────────────────────────────────────────────────────────
# PyTorch key → HLS name mapping
# ───────────────────────────────────────────────────────────
def pytorch_key_to_hls_name(key):
    k = key
    for prefix in ("module.", "model.", "student.", "teacher."):
        if k.startswith(prefix):
            k = k[len(prefix):]

    if k == "conv1.weight":
        return "conv1_weight"
    m = re.match(r"^bn1\.(weight|bias)$", k)
    if m: return f"bn1_{m.group(1)}"
    m = re.match(r"^(linear|fc)\.(weight|bias)$", k)
    if m: return f"linear_{m.group(2)}"

    m = re.match(r"^layer(\d+)\.(\d+)\.rprelu(\d+)\.shift_([xy])\.bias$", k)
    if m: return f"layer{m.group(1)}_{m.group(2)}_rprelu{m.group(3)}_shift_{m.group(4)}_bias"
    m = re.match(r"^layer(\d+)\.(\d+)\.rprelu(\d+)\.prelu\.weight$", k)
    if m: return f"layer{m.group(1)}_{m.group(2)}_rprelu{m.group(3)}_prelu_weight"
    m = re.match(r"^layer(\d+)\.(\d+)\.conv(\d+)\.(weight|threshold)$", k)
    if m: return f"layer{m.group(1)}_{m.group(2)}_conv{m.group(3)}_{m.group(4)}"
    m = re.match(r"^layer(\d+)\.(\d+)\.bn(\d+)\.(weight|bias)$", k)
    if m: return f"layer{m.group(1)}_{m.group(2)}_bn{m.group(3)}_{m.group(4)}"

    m = re.match(r"^layer(\d+)\.(\d+)\.conv(\d+)\.gate_logits$", k)
    if m: return f"__gate__{m.group(1)}_{m.group(2)}_conv{m.group(3)}"

    return None

# ───────────────────────────────────────────────────────────
# Helper: format float value for C
# ───────────────────────────────────────────────────────────
def fmt_float(v):
    """Format a float for C code, handling special cases."""
    if v == 0.0:
        return "0"
    return f"{v}"

# ───────────────────────────────────────────────────────────
# Helper: generate a 1D float C array string
# ───────────────────────────────────────────────────────────
def gen_1d_float_array(name, data, dims_str):
    """Generate: const float name[dims] = {v1, v2, ...};"""
    vals = data.flatten().tolist()
    lines = [f"const float {name}{dims_str} = {{"]
    # Format 8 values per line
    for i in range(0, len(vals), 8):
        chunk = vals[i:i+8]
        line = "      " + ", ".join(fmt_float(v) for v in chunk)
        if i + 8 < len(vals):
            line += ","
        lines.append(line)
    lines.append("};")
    return "\n".join(lines)

# ───────────────────────────────────────────────────────────
# Helper: generate a multi-dim float C array string
# ───────────────────────────────────────────────────────────
def gen_nd_float_array(name, data, dims_str):
    """Generate multi-dimensional C array with nested braces."""
    shape = data.shape

    if len(shape) == 1:
        return gen_1d_float_array(name, data, dims_str)

    if len(shape) == 4:
        # [out_ch][in_ch][kH][kW]
        lines = [f"const float {name}{dims_str} = {{"]
        for oc in range(shape[0]):
            lines.append("  {")
            for ic in range(shape[1]):
                row_vals = data[oc, ic].flatten().tolist()
                row_str = "{" + ", ".join(fmt_float(v) for v in row_vals) + "}"
                comma = "," if ic < shape[1] - 1 else ""
                lines.append(f"    {row_str}{comma}")
            comma = "," if oc < shape[0] - 1 else ""
            lines.append(f"  }}{comma}")
        lines.append("};")
        return "\n".join(lines)

    if len(shape) == 2:
        # [rows][cols]
        lines = [f"const float {name}{dims_str} = {{"]
        for r in range(shape[0]):
            row_vals = data[r].flatten().tolist()
            row_str = "      {" + ", ".join(fmt_float(v) for v in row_vals) + "}"
            comma = "," if r < shape[0] - 1 else ""
            lines.append(f"{row_str}{comma}")
        lines.append("};")
        return "\n".join(lines)

    return gen_1d_float_array(name, data, dims_str)

# ───────────────────────────────────────────────────────────
# Helper: generate tiled FIX_WT array [MAX_TILES][CHANNEL_OUT_T]
# ───────────────────────────────────────────────────────────
def gen_tiled_fixwt_array(name, data_1d):
    """
    Generate a FIX_WT array in [4][16] tiled format.
    data_1d: 1D numpy array of float values (length = num_channels)
    Channels are placed into tiles of 16, remaining tiles filled with 0.
    """
    num_ch = len(data_1d)
    num_tiles = (num_ch + CHANNEL_OUT_T - 1) // CHANNEL_OUT_T

    lines = [f"const FIX_WT {name}_fix[{MAX_TILES}][{CHANNEL_OUT_T}] = {{"]

    for t in range(MAX_TILES):
        start = t * CHANNEL_OUT_T
        if t < num_tiles:
            # Fill with actual values
            vals = []
            for i in range(CHANNEL_OUT_T):
                idx = start + i
                if idx < num_ch:
                    vals.append(fmt_float(data_1d[idx]))
                else:
                    vals.append("0")
            line1 = "      {" + ", ".join(vals[:8]) + ","
            line2 = "      " + ", ".join(vals[8:]) + "}"
        else:
            # Fill with zeros
            line1 = "      {0, 0, 0, 0, 0, 0, 0, 0,"
            line2 = "      0, 0, 0, 0, 0, 0, 0, 0}"

        comma = "," if t < MAX_TILES - 1 else ""
        lines.append(line1)
        lines.append(line2 + comma)

    lines.append("};")
    return "\n".join(lines)

# ───────────────────────────────────────────────────────────
# Helper: generate encoder_placeholder_fix
# ───────────────────────────────────────────────────────────
def gen_encoder_placeholder_fix(data):
    """Generate the encoder placeholder in [8][8] format."""
    flat = data.flatten().tolist()
    # Pad to 64 values
    while len(flat) < 64:
        flat.append(0.0)
    lines = [f"const FIX_WT encoder_placeholder_fix[8][8] = {{"]
    for r in range(8):
        row = flat[r*8:(r+1)*8]
        row_str = "      {" + ", ".join(fmt_float(v) for v in row) + "}"
        comma = "," if r < 7 else ""
        lines.append(f"{row_str}{comma}")
    lines.append("};")
    return "\n".join(lines)

# ───────────────────────────────────────────────────────────
# Binary conv weight packing (sign-binarized convolution)
# ───────────────────────────────────────────────────────────
def pack_binary_conv_weights(weight_tensor):
    """
    Pack float conv weights into bit-packed uint64 format.
    weight_tensor: shape [out_ch, in_ch, kH, kW], float values
    Returns: numpy array of shape [num_weight_groups, 16, 3, 3], dtype=uint64

    The packing is: sign(weight) → 1 bit per input channel,
    packed into 64-bit integers (MSB = first channel).
    For the first layer (conv1), in_ch=96 uses two 64-bit words (MSB+LSB).
    For other layers, in_ch ≤ 64 fits in one 64-bit word.
    """
    out_ch, in_ch, kH, kW = weight_tensor.shape

    # Binarize: +1 for positive, 0 for negative (sign bit convention)
    binary = (weight_tensor > 0).astype(np.uint64)

    # Number of tiles for output channels (groups of 16)
    out_tiles = (out_ch + 15) // 16

    # For packing: each tile of output channels contributes one weight group
    # per input channel tile
    in_tiles = (in_ch + 63) // 64
    num_groups = out_tiles * in_tiles

    result = np.zeros((num_groups, 16, kH, kW), dtype=np.uint64)

    group_idx = 0
    for ot in range(out_tiles):
        for it in range(in_tiles):
            for oc_local in range(16):
                oc = ot * 16 + oc_local
                if oc >= out_ch:
                    continue
                for h in range(kH):
                    for w in range(kW):
                        packed = np.uint64(0)
                        for ic_local in range(64):
                            ic = it * 64 + ic_local
                            if ic >= in_ch:
                                break
                            bit_pos = 63 - ic_local  # MSB first
                            if binary[oc, ic, h, w]:
                                packed |= np.uint64(1) << np.uint64(bit_pos)
                        # Shift left by 32 to match format: 0xXXXXXXXX00000000
                        packed = packed << np.uint64(32)
                        result[group_idx, oc_local, h, w] = packed
            group_idx += 1

    return result[:group_idx]

def gen_conv_weight_all(all_conv_weights):
    """
    Generate conv_weight_all array from list of (name, tensor) pairs.
    Each conv layer contributes num_in_tiles weight groups.
    """
    groups = []
    for name, tensor in all_conv_weights:
        packed = pack_binary_conv_weights(tensor)
        for g in range(packed.shape[0]):
            groups.append(packed[g])

    total_groups = len(groups)
    lines = [f'#include "typedefs.h"', "",
             f"const uint64 conv_weight_all[{total_groups}][16][3][3] = {{"]

    for gi, group in enumerate(groups):
        lines.append("    {" if gi == 0 else "     {")
        for oc in range(16):
            row_strs = []
            for h in range(3):
                vals = []
                for w in range(3):
                    v = group[oc, h, w]
                    vals.append(f"0x{v:016x}")
                row_strs.append("{" + ", ".join(vals) + "}")
            comma = "," if oc < 15 else ""
            indent = "      " if oc == 0 else "       "
            lines.append(f"{indent}{{{', '.join(row_strs)}}}{comma}")
        comma = "," if gi < total_groups - 1 else ""
        lines.append(f"    }}{comma}")

    lines.append("};")
    return "\n".join(lines)

# ───────────────────────────────────────────────────────────
# Gate mask generation
# ───────────────────────────────────────────────────────────
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gen_gate_mask_files(gate_logits_list):
    """
    Generate gate_mask.cc and gate_mask.bin from gate_logits.
    gate_logits_list: list of (layer_name, tensor) pairs
    """
    all_masks = []
    for name, logits in gate_logits_list:
        mask_vals = sigmoid(logits.numpy().flatten())
        all_masks.extend(mask_vals.tolist())

    total = len(all_masks)

    # gate_mask.cc
    cc_lines = [
        '#include "gate_mask.h"',
        "",
        "// ─── Adaptive PG: global index and counter ───",
        "int gate_idx = 0;",
        "int enabled_gates_count = 0;",
        "",
        f"// Total gate mask values: {total}",
        f"// Generated from model_adaptive-pg-kd.pt gate_logits via sigmoid",
        f"float gate_mask[{total}] = {{",
    ]
    for i in range(0, total, 8):
        chunk = all_masks[i:i+8]
        line = "    " + ", ".join(f"{v:.10f}" for v in chunk)
        if i + 8 < total:
            line += ","
        cc_lines.append(line)
    cc_lines.append("};")

    # gate_mask.bin (raw float32)
    bin_data = struct.pack(f"{total}f", *all_masks)

    # gate_mask.h
    h_lines = [
        "#ifndef GATE_MASK_H",
        "#define GATE_MASK_H",
        "",
        f"extern float gate_mask[{total}];",
        "extern int gate_idx;",
        "extern int enabled_gates_count;",
        "",
        "#endif",
    ]

    return "\n".join(cc_lines), bin_data, "\n".join(h_lines)

# ───────────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_weights.py <checkpoint.pt>")
        sys.exit(1)

    ckpt_path = sys.argv[1]
    if not os.path.exists(ckpt_path):
        print(f"ERROR: File not found: {ckpt_path}")
        sys.exit(1)

    import torch

    print(f"\n{'='*70}")
    print(f"  AdaFracBNN Weight Generator")
    print(f"  Loading: {ckpt_path} ({os.path.getsize(ckpt_path)/1024:.1f} KB)")
    print(f"{'='*70}\n")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt:
                sd = ckpt[key]
                break
        else:
            sd = ckpt
    else:
        sd = ckpt

    # ── Classify keys ──
    mapped = {}        # hls_name -> tensor
    gate_logits = []   # (layer_name, tensor) in order
    conv_weights = []  # (hls_name, tensor) in order

    # Define the expected order of conv layers for conv_weight_all
    conv_order = [
        "conv1_weight",
        "layer1_0_conv1_weight", "layer1_0_conv2_weight",
        "layer1_1_conv1_weight", "layer1_1_conv2_weight",
        "layer1_2_conv1_weight", "layer1_2_conv2_weight",
        "layer2_0_conv1_weight", "layer2_0_conv2_weight",
        "layer2_1_conv1_weight", "layer2_1_conv2_weight",
        "layer2_2_conv1_weight", "layer2_2_conv2_weight",
        "layer3_0_conv1_weight", "layer3_0_conv2_weight",
        "layer3_1_conv1_weight", "layer3_1_conv2_weight",
        "layer3_2_conv1_weight", "layer3_2_conv2_weight",
    ]

    # Define the order of 1D parameters for weights_fracnet_64.h
    # (matches the original file exactly)
    fracnet_param_order = [
        "bn1_weight", "bn1_bias",
    ]
    for layer_group in ["layer1_0", "layer1_1", "layer1_2",
                        "layer2_0", "layer2_1", "layer2_2",
                        "layer3_0", "layer3_1", "layer3_2"]:
        fracnet_param_order += [
            f"{layer_group}_rprelu1_shift_x_bias",
            f"{layer_group}_rprelu1_shift_y_bias",
            f"{layer_group}_rprelu1_prelu_weight",
            f"{layer_group}_rprelu2_shift_x_bias",
            f"{layer_group}_rprelu2_shift_y_bias",
            f"{layer_group}_rprelu2_prelu_weight",
            f"{layer_group}_conv1_threshold",
            f"{layer_group}_bn1_weight",
            f"{layer_group}_bn1_bias",
            f"{layer_group}_conv2_threshold",
            f"{layer_group}_bn2_weight",
            f"{layer_group}_bn2_bias",
            f"{layer_group}_bn3_weight",
            f"{layer_group}_bn3_bias",
            f"{layer_group}_bn4_weight",
            f"{layer_group}_bn4_bias",
        ]

    # Define the order of parameters for weights_tb.h
    tb_param_order = ["conv1_weight", "bn1_weight", "bn1_bias"]
    for layer_group in ["layer1_0", "layer1_1", "layer1_2",
                        "layer2_0", "layer2_1", "layer2_2",
                        "layer3_0", "layer3_1", "layer3_2"]:
        tb_param_order += [
            f"{layer_group}_rprelu1_shift_x_bias",
            f"{layer_group}_rprelu1_shift_y_bias",
            f"{layer_group}_rprelu1_prelu_weight",
            f"{layer_group}_rprelu2_shift_x_bias",
            f"{layer_group}_rprelu2_shift_y_bias",
            f"{layer_group}_rprelu2_prelu_weight",
            f"{layer_group}_conv1_weight",
            f"{layer_group}_conv1_threshold",
            f"{layer_group}_bn1_weight",
            f"{layer_group}_bn1_bias",
            f"{layer_group}_conv2_weight",
            f"{layer_group}_conv2_threshold",
            f"{layer_group}_bn2_weight",
            f"{layer_group}_bn2_bias",
            f"{layer_group}_bn3_weight",
            f"{layer_group}_bn3_bias",
            f"{layer_group}_bn4_weight",
            f"{layer_group}_bn4_bias",
        ]
    tb_param_order += ["linear_weight", "linear_bias", "encoder_placeholder"]

    # ── Map all keys ──
    gate_logit_order = []
    for k in sd.keys():
        hls_name = pytorch_key_to_hls_name(k)
        if hls_name is None:
            continue
        if hls_name.startswith("__gate__"):
            gate_logit_order.append((k, hls_name))
            continue

        tensor = sd[k].detach().float()
        # Squeeze (1, N, 1, 1) -> (N,) for shift biases and thresholds
        if tensor.dim() == 4 and tensor.shape[0] == 1 and tensor.shape[2] == 1 and tensor.shape[3] == 1:
            tensor = tensor.squeeze()
        mapped[hls_name] = tensor

    # Sort gate logits by layer order
    gate_logit_order.sort(key=lambda x: x[1])
    for k, _ in gate_logit_order:
        gate_logits.append((k, sd[k].detach().float()))

    # Handle encoder.template -> encoder_placeholder
    if "encoder.template" in sd:
        mapped["encoder_placeholder"] = sd["encoder.template"].detach().float()
    elif "encoder_placeholder" not in mapped:
        mapped["encoder_placeholder"] = torch.zeros(1)

    print(f"  Mapped parameters: {len(mapped)}")
    print(f"  Gate logits: {len(gate_logits)}")

    # ═══════════════════════════════════════════════════════
    # FILE 1: weights_tb.h
    # ═══════════════════════════════════════════════════════
    print("\n  Generating weights_tb.h ...")

    tb_lines = []
    for name in tb_param_order:
        if name not in mapped:
            print(f"    WARNING: {name} not found in checkpoint, skipping")
            continue

        tensor = mapped[name]
        data = tensor.numpy()
        shape = data.shape

        # Build dims string like [16][96][3][3]
        dims_str = "".join(f"[{d}]" for d in shape)

        tb_lines.append(gen_nd_float_array(name, data, dims_str))

    with open("weights_tb.h", "w") as f:
        f.write("\n".join(tb_lines) + "\n")

    print(f"    ✅ weights_tb.h written ({len(tb_param_order)} arrays)")

    # ═══════════════════════════════════════════════════════
    # FILE 2: weights_fracnet_64.h
    # ═══════════════════════════════════════════════════════
    print("  Generating weights_fracnet_64.h ...")

    fracnet_lines = []
    for name in fracnet_param_order:
        if name not in mapped:
            print(f"    WARNING: {name} not found in checkpoint, skipping")
            continue

        tensor = mapped[name]
        data = tensor.numpy().flatten()

        fracnet_lines.append(gen_tiled_fixwt_array(name, data))

    # Add linear weight and bias (different format)
    if "linear_weight" in mapped:
        lw = mapped["linear_weight"].numpy()
        lines = [f"const FIX_WT linear_weight_fix[{lw.shape[0]}][{lw.shape[1]}] = {{"]
        for r in range(lw.shape[0]):
            row_vals = lw[r].tolist()
            row_str = "      {" + ", ".join(fmt_float(v) for v in row_vals) + "}"
            comma = "," if r < lw.shape[0] - 1 else ""
            lines.append(f"{row_str}{comma}")
        lines.append("};")
        fracnet_lines.append("\n".join(lines))

    if "linear_bias" in mapped:
        lb = mapped["linear_bias"].numpy().flatten().tolist()
        fracnet_lines.append(
            f"const FIX_WT linear_bias_fix[{len(lb)}] = {{\n"
            f"      {', '.join(fmt_float(v) for v in lb)}\n}};"
        )

    # Add encoder placeholder
    if "encoder_placeholder" in mapped:
        ep = mapped["encoder_placeholder"].numpy()
        fracnet_lines.append(gen_encoder_placeholder_fix(ep))

    with open("weights_fracnet_64.h", "w") as f:
        f.write("\n".join(fracnet_lines) + "\n")

    print(f"    ✅ weights_fracnet_64.h written ({len(fracnet_param_order) + 3} arrays)")

    # ═══════════════════════════════════════════════════════
    # FILE 3: conv_weights.h (binary packed conv weights)
    # ═══════════════════════════════════════════════════════
    print("  Generating conv_weights.h ...")

    conv_list = []
    for name in conv_order:
        if name in mapped:
            conv_list.append((name, mapped[name].numpy()))
        else:
            print(f"    WARNING: {name} not found!")

    conv_weights_content = gen_conv_weight_all(conv_list)

    with open("conv_weights.h", "w") as f:
        f.write(conv_weights_content + "\n")

    print(f"    ✅ conv_weights.h written ({len(conv_list)} conv layers)")

    # ═══════════════════════════════════════════════════════
    # FILE 4: gate_mask.cc + gate_mask.bin + gate_mask.h
    # ═══════════════════════════════════════════════════════
    print("  Generating gate_mask files ...")

    gate_cc, gate_bin, gate_h = gen_gate_mask_files(gate_logits)

    with open("gate_mask.cc", "w") as f:
        f.write(gate_cc + "\n")
    with open("gate_mask.bin", "wb") as f:
        f.write(gate_bin)
    with open("gate_mask.h", "w") as f:
        f.write(gate_h + "\n")

    print(f"    ✅ gate_mask.cc written ({len(gate_logits)} layers, "
          f"{sum(g[1].numel() for g in gate_logits)} total values)")
    print(f"    ✅ gate_mask.bin written ({len(gate_bin)} bytes)")
    print(f"    ✅ gate_mask.h written")

    # ═══════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  GENERATION COMPLETE!")
    print(f"{'='*70}")
    print("  Files generated:")
    print(f"    weights_tb.h          – testbench float weights")
    print(f"    weights_fracnet_64.h  – HLS synthesis FIX_WT weights")
    print(f"    conv_weights.h        – binary packed conv weights (uint64)")
    print(f"    gate_mask.cc          – gate mask values from sigmoid(gate_logits)")
    print(f"    gate_mask.bin         – raw binary gate mask")
    print(f"    gate_mask.h           – gate mask header")
    print(f"\n  Copy these files to your xcel-cifar10/source/ directory.")
    print(f"{'='*70}\n")

    # Print some statistics about gate masks
    print("  Gate mask statistics:")
    all_mask_vals = []
    for name, logits in gate_logits:
        mask = sigmoid(logits.numpy().flatten())
        all_mask_vals.extend(mask.tolist())
        enabled = np.sum(mask > 0.5)
        total = len(mask)
        short_name = name.replace("layer", "L").replace(".conv", ".c").replace(".gate_logits", "")
        print(f"    {short_name:<25} gates: {total:3d}  enabled(>0.5): {enabled:3d}  "
              f"ratio: {enabled/total:.1%}  mean: {mask.mean():.4f}")

    all_mask_vals = np.array(all_mask_vals)
    total_gates = len(all_mask_vals)
    total_enabled = np.sum(all_mask_vals > 0.5)
    print(f"    {'TOTAL':<25} gates: {total_gates:3d}  enabled(>0.5): {total_enabled:3d}  "
          f"ratio: {total_enabled/total_gates:.1%}  mean: {all_mask_vals.mean():.4f}")


if __name__ == "__main__":
    main()
