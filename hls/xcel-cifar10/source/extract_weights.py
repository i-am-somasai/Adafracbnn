#!/usr/bin/env python3
"""
extract_weights.py  –  AdaFracBNN Weight Extractor
===================================================
Loads a PyTorch checkpoint (.bin / .pt / .pth) and prints the
state_dict keys alongside their shapes.

Then it maps those keys to the HLS variable names used in:
  - weights_tb.h         (float, testbench)
  - weights_fracnet_64.h (FIX_WT, synthesis)

Usage (Kaggle / Colab):
    1. Upload  gate_mask.bin  to the notebook environment.
    2. Run this script:
         !python extract_weights.py gate_mask.bin
    3. The script will:
       a) Print all state_dict keys + shapes.
       b) Try to auto-map keys → HLS names.
       c) Show any UNMAPPED keys (manual review needed).

No files are modified – this is a DISCOVERY / INSPECTION tool.
"""

import sys, os, re, struct
from collections import OrderedDict

# ───────────────────────────────────────────────────────────
# 1.  HLS variable catalog  (from weights_tb.h)
#     These are the float arrays we need to populate.
# ───────────────────────────────────────────────────────────
HLS_TB_VARS = OrderedDict([
    # ── First conv + BN ──
    ("conv1_weight",        (16, 96, 3, 3)),      # NOTE: 96 = 3*32 (expanded input channels)
    ("bn1_weight",          (16,)),
    ("bn1_bias",            (16,)),

    # ── Layer 1_0 ──
    ("layer1_0_rprelu1_shift_x_bias", (16,)),
    ("layer1_0_rprelu1_shift_y_bias", (16,)),
    ("layer1_0_rprelu1_prelu_weight", (16,)),
    ("layer1_0_rprelu2_shift_x_bias", (16,)),
    ("layer1_0_rprelu2_shift_y_bias", (16,)),
    ("layer1_0_rprelu2_prelu_weight", (16,)),
    ("layer1_0_conv1_weight",    (16, 16, 3, 3)),
    ("layer1_0_conv1_threshold", (16,)),
    ("layer1_0_bn1_weight",      (16,)),
    ("layer1_0_bn1_bias",        (16,)),
    ("layer1_0_conv2_weight",    (16, 16, 3, 3)),
    ("layer1_0_conv2_threshold", (16,)),
    ("layer1_0_bn2_weight",      (16,)),
    ("layer1_0_bn2_bias",        (16,)),
    ("layer1_0_bn3_weight",      (16,)),
    ("layer1_0_bn3_bias",        (16,)),
    ("layer1_0_bn4_weight",      (16,)),
    ("layer1_0_bn4_bias",        (16,)),

    # ── Layer 1_1 ──
    ("layer1_1_rprelu1_shift_x_bias", (16,)),
    ("layer1_1_rprelu1_shift_y_bias", (16,)),
    ("layer1_1_rprelu1_prelu_weight", (16,)),
    ("layer1_1_rprelu2_shift_x_bias", (16,)),
    ("layer1_1_rprelu2_shift_y_bias", (16,)),
    ("layer1_1_rprelu2_prelu_weight", (16,)),
    ("layer1_1_conv1_weight",    (16, 16, 3, 3)),
    ("layer1_1_conv1_threshold", (16,)),
    ("layer1_1_bn1_weight",      (16,)),
    ("layer1_1_bn1_bias",        (16,)),
    ("layer1_1_conv2_weight",    (16, 16, 3, 3)),
    ("layer1_1_conv2_threshold", (16,)),
    ("layer1_1_bn2_weight",      (16,)),
    ("layer1_1_bn2_bias",        (16,)),
    ("layer1_1_bn3_weight",      (16,)),
    ("layer1_1_bn3_bias",        (16,)),
    ("layer1_1_bn4_weight",      (16,)),
    ("layer1_1_bn4_bias",        (16,)),

    # ── Layer 1_2 ──
    ("layer1_2_rprelu1_shift_x_bias", (16,)),
    ("layer1_2_rprelu1_shift_y_bias", (16,)),
    ("layer1_2_rprelu1_prelu_weight", (16,)),
    ("layer1_2_rprelu2_shift_x_bias", (16,)),
    ("layer1_2_rprelu2_shift_y_bias", (16,)),
    ("layer1_2_rprelu2_prelu_weight", (16,)),
    ("layer1_2_conv1_weight",    (16, 16, 3, 3)),
    ("layer1_2_conv1_threshold", (16,)),
    ("layer1_2_bn1_weight",      (16,)),
    ("layer1_2_bn1_bias",        (16,)),
    ("layer1_2_conv2_weight",    (16, 16, 3, 3)),
    ("layer1_2_conv2_threshold", (16,)),
    ("layer1_2_bn2_weight",      (16,)),
    ("layer1_2_bn2_bias",        (16,)),
    ("layer1_2_bn3_weight",      (16,)),
    ("layer1_2_bn3_bias",        (16,)),
    ("layer1_2_bn4_weight",      (16,)),
    ("layer1_2_bn4_bias",        (16,)),

    # ── Layer 2_0 ──
    ("layer2_0_rprelu1_shift_x_bias", (32,)),
    ("layer2_0_rprelu1_shift_y_bias", (32,)),
    ("layer2_0_rprelu1_prelu_weight", (32,)),
    ("layer2_0_rprelu2_shift_x_bias", (32,)),
    ("layer2_0_rprelu2_shift_y_bias", (32,)),
    ("layer2_0_rprelu2_prelu_weight", (32,)),
    ("layer2_0_conv1_weight",    (32, 16, 3, 3)),
    ("layer2_0_conv1_threshold", (32,)),
    ("layer2_0_bn1_weight",      (32,)),
    ("layer2_0_bn1_bias",        (32,)),
    ("layer2_0_conv2_weight",    (32, 32, 3, 3)),
    ("layer2_0_conv2_threshold", (32,)),
    ("layer2_0_bn2_weight",      (32,)),
    ("layer2_0_bn2_bias",        (32,)),
    ("layer2_0_bn3_weight",      (32,)),
    ("layer2_0_bn3_bias",        (32,)),
    ("layer2_0_bn4_weight",      (32,)),
    ("layer2_0_bn4_bias",        (32,)),

    # ── Layer 2_1 ──
    ("layer2_1_rprelu1_shift_x_bias", (32,)),
    ("layer2_1_rprelu1_shift_y_bias", (32,)),
    ("layer2_1_rprelu1_prelu_weight", (32,)),
    ("layer2_1_rprelu2_shift_x_bias", (32,)),
    ("layer2_1_rprelu2_shift_y_bias", (32,)),
    ("layer2_1_rprelu2_prelu_weight", (32,)),
    ("layer2_1_conv1_weight",    (32, 32, 3, 3)),
    ("layer2_1_conv1_threshold", (32,)),
    ("layer2_1_bn1_weight",      (32,)),
    ("layer2_1_bn1_bias",        (32,)),
    ("layer2_1_conv2_weight",    (32, 32, 3, 3)),
    ("layer2_1_conv2_threshold", (32,)),
    ("layer2_1_bn2_weight",      (32,)),
    ("layer2_1_bn2_bias",        (32,)),
    ("layer2_1_bn3_weight",      (32,)),
    ("layer2_1_bn3_bias",        (32,)),
    ("layer2_1_bn4_weight",      (32,)),
    ("layer2_1_bn4_bias",        (32,)),

    # ── Layer 2_2 ──
    ("layer2_2_rprelu1_shift_x_bias", (32,)),
    ("layer2_2_rprelu1_shift_y_bias", (32,)),
    ("layer2_2_rprelu1_prelu_weight", (32,)),
    ("layer2_2_rprelu2_shift_x_bias", (32,)),
    ("layer2_2_rprelu2_shift_y_bias", (32,)),
    ("layer2_2_rprelu2_prelu_weight", (32,)),
    ("layer2_2_conv1_weight",    (32, 32, 3, 3)),
    ("layer2_2_conv1_threshold", (32,)),
    ("layer2_2_bn1_weight",      (32,)),
    ("layer2_2_bn1_bias",        (32,)),
    ("layer2_2_conv2_weight",    (32, 32, 3, 3)),
    ("layer2_2_conv2_threshold", (32,)),
    ("layer2_2_bn2_weight",      (32,)),
    ("layer2_2_bn2_bias",        (32,)),
    ("layer2_2_bn3_weight",      (32,)),
    ("layer2_2_bn3_bias",        (32,)),
    ("layer2_2_bn4_weight",      (32,)),
    ("layer2_2_bn4_bias",        (32,)),

    # ── Layer 3_0 ──
    ("layer3_0_rprelu1_shift_x_bias", (64,)),
    ("layer3_0_rprelu1_shift_y_bias", (64,)),
    ("layer3_0_rprelu1_prelu_weight", (64,)),
    ("layer3_0_rprelu2_shift_x_bias", (64,)),
    ("layer3_0_rprelu2_shift_y_bias", (64,)),
    ("layer3_0_rprelu2_prelu_weight", (64,)),
    ("layer3_0_conv1_weight",    (64, 32, 3, 3)),
    ("layer3_0_conv1_threshold", (64,)),
    ("layer3_0_bn1_weight",      (64,)),
    ("layer3_0_bn1_bias",        (64,)),
    ("layer3_0_conv2_weight",    (64, 64, 3, 3)),
    ("layer3_0_conv2_threshold", (64,)),
    ("layer3_0_bn2_weight",      (64,)),
    ("layer3_0_bn2_bias",        (64,)),
    ("layer3_0_bn3_weight",      (64,)),
    ("layer3_0_bn3_bias",        (64,)),
    ("layer3_0_bn4_weight",      (64,)),
    ("layer3_0_bn4_bias",        (64,)),

    # ── Layer 3_1 ──
    ("layer3_1_rprelu1_shift_x_bias", (64,)),
    ("layer3_1_rprelu1_shift_y_bias", (64,)),
    ("layer3_1_rprelu1_prelu_weight", (64,)),
    ("layer3_1_rprelu2_shift_x_bias", (64,)),
    ("layer3_1_rprelu2_shift_y_bias", (64,)),
    ("layer3_1_rprelu2_prelu_weight", (64,)),
    ("layer3_1_conv1_weight",    (64, 64, 3, 3)),
    ("layer3_1_conv1_threshold", (64,)),
    ("layer3_1_bn1_weight",      (64,)),
    ("layer3_1_bn1_bias",        (64,)),
    ("layer3_1_conv2_weight",    (64, 64, 3, 3)),
    ("layer3_1_conv2_threshold", (64,)),
    ("layer3_1_bn2_weight",      (64,)),
    ("layer3_1_bn2_bias",        (64,)),
    ("layer3_1_bn3_weight",      (64,)),
    ("layer3_1_bn3_bias",        (64,)),
    ("layer3_1_bn4_weight",      (64,)),
    ("layer3_1_bn4_bias",        (64,)),

    # ── Layer 3_2 ──
    ("layer3_2_rprelu1_shift_x_bias", (64,)),
    ("layer3_2_rprelu1_shift_y_bias", (64,)),
    ("layer3_2_rprelu1_prelu_weight", (64,)),
    ("layer3_2_rprelu2_shift_x_bias", (64,)),
    ("layer3_2_rprelu2_shift_y_bias", (64,)),
    ("layer3_2_rprelu2_prelu_weight", (64,)),
    ("layer3_2_conv1_weight",    (64, 64, 3, 3)),
    ("layer3_2_conv1_threshold", (64,)),
    ("layer3_2_bn1_weight",      (64,)),
    ("layer3_2_bn1_bias",        (64,)),
    ("layer3_2_conv2_weight",    (64, 64, 3, 3)),
    ("layer3_2_conv2_threshold", (64,)),
    ("layer3_2_bn2_weight",      (64,)),
    ("layer3_2_bn2_bias",        (64,)),
    ("layer3_2_bn3_weight",      (64,)),
    ("layer3_2_bn3_bias",        (64,)),
    ("layer3_2_bn4_weight",      (64,)),
    ("layer3_2_bn4_bias",        (64,)),

    # ── FC ──
    ("linear_weight", (10, 64)),
    ("linear_bias",   (10,)),
])


# ───────────────────────────────────────────────────────────
# 2.  Mapping helpers
# ───────────────────────────────────────────────────────────
# FracBNN PyTorch model typically uses keys like:
#   module.layer1.0.rprelu1.shift_x.bias
#   module.layer1.0.bn1.weight
#   module.conv1.weight
#   module.linear.weight
#   module.layer2.0.move.bn.weight   (shortcut BN, mapped to bn3/bn4)
# This function translates a PyTorch key → HLS name.

def pytorch_key_to_hls_name(key: str) -> str | None:
    """
    Attempt to map a PyTorch state_dict key to an HLS variable name.
    Returns None if the key doesn't map to anything we know.
    """
    # Strip common prefixes
    k = key
    for prefix in ("module.", "model.", "student.", "teacher."):
        if k.startswith(prefix):
            k = k[len(prefix):]

    # ── conv1.weight ──
    if k == "conv1.weight":
        return "conv1_weight"

    # ── bn1.weight / bn1.bias ──
    m = re.match(r"^bn1\.(weight|bias)$", k)
    if m:
        return f"bn1_{m.group(1)}"

    # ── linear.weight / linear.bias ──
    m = re.match(r"^linear\.(weight|bias)$", k)
    if m:
        return f"linear_{m.group(1)}"
    m = re.match(r"^fc\.(weight|bias)$", k)
    if m:
        return f"linear_{m.group(1)}"

    # ── layerX.Y.rprelU.shift_x.bias etc ──
    m = re.match(r"^layer(\d+)\.(\d+)\.rprelu(\d+)\.shift_([xy])\.bias$", k)
    if m:
        return f"layer{m.group(1)}_{m.group(2)}_rprelu{m.group(3)}_shift_{m.group(4)}_bias"

    # ── layerX.Y.rprelU.prelu.weight ──
    m = re.match(r"^layer(\d+)\.(\d+)\.rprelu(\d+)\.prelu\.weight$", k)
    if m:
        return f"layer{m.group(1)}_{m.group(2)}_rprelu{m.group(3)}_prelu_weight"

    # ── layerX.Y.convN.weight  →  layerX_Y_convN_weight ──
    m = re.match(r"^layer(\d+)\.(\d+)\.conv(\d+)\.(weight|threshold)$", k)
    if m:
        return f"layer{m.group(1)}_{m.group(2)}_conv{m.group(3)}_{m.group(4)}"

    # ── layerX.Y.bnN.weight/bias  →  layerX_Y_bnN_weight ──
    m = re.match(r"^layer(\d+)\.(\d+)\.bn(\d+)\.(weight|bias)$", k)
    if m:
        return f"layer{m.group(1)}_{m.group(2)}_bn{m.group(3)}_{m.group(4)}"

    # ── layerX.Y.move.bnN.weight/bias  (shortcut path, maps to bn3/bn4) ──
    # The naming convention varies. Common: move.bn.weight → bn3, move.bn.bias → bn3_bias
    # or move.bn_lsb.weight → bn4
    m = re.match(r"^layer(\d+)\.(\d+)\.move\.bn\.(weight|bias)$", k)
    if m:
        return f"layer{m.group(1)}_{m.group(2)}_bn3_{m.group(3)}"

    m = re.match(r"^layer(\d+)\.(\d+)\.move\.bn_lsb\.(weight|bias)$", k)
    if m:
        return f"layer{m.group(1)}_{m.group(2)}_bn4_{m.group(3)}"

    # ── PG-specific: gate/gate_mask etc ──
    if "gate" in k.lower() or "mask" in k.lower():
        return f"[GATE/MASK] {k}"

    # ── BN running_mean / running_var / num_batches_tracked (skip) ──
    if "running_" in k or "num_batches" in k:
        return f"[SKIP:BN_STATS] {k}"

    return None


# ───────────────────────────────────────────────────────────
# 3.  Main
# ───────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_weights.py <checkpoint.bin>")
        print("       python extract_weights.py gate_mask.bin")
        sys.exit(1)

    ckpt_path = sys.argv[1]

    if not os.path.exists(ckpt_path):
        print(f"ERROR: File not found: {ckpt_path}")
        sys.exit(1)

    # ── Try to load as PyTorch ──
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch not found. Install with: pip install torch")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  Loading checkpoint: {ckpt_path}")
    print(f"  File size: {os.path.getsize(ckpt_path) / 1024:.1f} KB")
    print(f"{'='*70}\n")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Handle different checkpoint formats
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            print("  Found 'state_dict' key in checkpoint")
        elif "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
            print("  Found 'model_state_dict' key in checkpoint")
        elif "model" in ckpt:
            sd = ckpt["model"]
            print("  Found 'model' key in checkpoint")
        else:
            # It IS the state_dict
            sd = ckpt
            print("  Checkpoint is a raw state_dict")

        # Print extra info if available
        for extra_key in ["epoch", "accuracy", "best_acc", "acc", "loss"]:
            if extra_key in ckpt:
                print(f"  {extra_key}: {ckpt[extra_key]}")
    else:
        print(f"  WARNING: Checkpoint is of type {type(ckpt)}, not a dict.")
        print("  Attempting to treat as state_dict anyway...")
        sd = ckpt

    if not hasattr(sd, "keys"):
        print("\n  ERROR: Cannot extract keys from checkpoint. Not a dict-like object.")
        print(f"  Type: {type(sd)}")
        sys.exit(1)

    keys = list(sd.keys())
    print(f"\n  Total keys in state_dict: {len(keys)}\n")

    # ───────────────────────────────────────────────────────
    # STEP A:  Print ALL keys with shapes
    # ───────────────────────────────────────────────────────
    print(f"{'='*70}")
    print("  STEP 1: All State Dict Keys & Shapes")
    print(f"{'='*70}")
    print(f"  {'#':<4} {'Key':<60} {'Shape':<20} {'Dtype'}")
    print(f"  {'-'*4} {'-'*60} {'-'*20} {'-'*10}")

    for i, k in enumerate(keys):
        v = sd[k]
        if hasattr(v, "shape"):
            shape_str = str(tuple(v.shape))
            dtype_str = str(v.dtype)
        else:
            shape_str = str(type(v))
            dtype_str = "N/A"
        print(f"  {i:<4} {k:<60} {shape_str:<20} {dtype_str}")

    # ───────────────────────────────────────────────────────
    # STEP B:  Auto-map to HLS names
    # ───────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  STEP 2: PyTorch Key → HLS Variable Mapping")
    print(f"{'='*70}")

    mapped = {}
    unmapped = []
    skipped = []
    gate_keys = []

    for k in keys:
        hls_name = pytorch_key_to_hls_name(k)
        if hls_name is None:
            unmapped.append(k)
        elif hls_name.startswith("[SKIP"):
            skipped.append(k)
        elif hls_name.startswith("[GATE"):
            gate_keys.append((k, hls_name))
        else:
            mapped[k] = hls_name

    print(f"\n  ✅ MAPPED ({len(mapped)} keys):")
    print(f"  {'PyTorch Key':<60} {'HLS Variable':<45} {'Match in TB?'}")
    print(f"  {'-'*60} {'-'*45} {'-'*12}")
    for pt_key, hls_name in mapped.items():
        in_catalog = "✓" if hls_name in HLS_TB_VARS else "✗ NEW"
        v = sd[pt_key]
        shape_str = str(tuple(v.shape)) if hasattr(v, "shape") else "?"
        expected = str(HLS_TB_VARS.get(hls_name, "?"))
        match_ok = "✓" if shape_str == expected else f"✗ expect {expected}"
        print(f"  {pt_key:<60} {hls_name:<45} {in_catalog} {match_ok}")

    if gate_keys:
        print(f"\n  🔶 GATE/MASK KEYS ({len(gate_keys)} keys):")
        for pt_key, label in gate_keys:
            v = sd[pt_key]
            shape_str = str(tuple(v.shape)) if hasattr(v, "shape") else "?"
            print(f"  {pt_key:<60} {shape_str}")

    if skipped:
        print(f"\n  ⏭  SKIPPED BN STATS ({len(skipped)} keys): running_mean/var, num_batches_tracked")

    if unmapped:
        print(f"\n  ❌ UNMAPPED ({len(unmapped)} keys — need manual review):")
        for k in unmapped:
            v = sd[k]
            shape_str = str(tuple(v.shape)) if hasattr(v, "shape") else str(type(v))
            print(f"  {k:<60} {shape_str}")

    # ───────────────────────────────────────────────────────
    # STEP C:  Check which HLS vars are MISSING from checkpoint
    # ───────────────────────────────────────────────────────
    mapped_hls = set(mapped.values())
    missing_from_ckpt = [name for name in HLS_TB_VARS if name not in mapped_hls]

    if missing_from_ckpt:
        print(f"\n{'='*70}")
        print(f"  STEP 3: HLS Variables NOT Found in Checkpoint ({len(missing_from_ckpt)})")
        print(f"{'='*70}")
        for name in missing_from_ckpt:
            print(f"  ⚠  {name:<50} expected shape: {HLS_TB_VARS[name]}")
    else:
        print(f"\n  ✅ All {len(HLS_TB_VARS)} HLS variables found in checkpoint!")

    # ───────────────────────────────────────────────────────
    # Summary
    # ───────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    print(f"  Total checkpoint keys:     {len(keys)}")
    print(f"  Mapped to HLS:             {len(mapped)}")
    print(f"  Gate/Mask keys:            {len(gate_keys)}")
    print(f"  Skipped (BN stats):        {len(skipped)}")
    print(f"  Unmapped (review needed):  {len(unmapped)}")
    print(f"  Missing from checkpoint:   {len(missing_from_ckpt)}")
    print(f"{'='*70}\n")

    print("NEXT STEP: Once the mapping is confirmed, run the")
    print("weight generation script to produce updated .h files.")
    print("(A separate script will be provided for that.)")


if __name__ == "__main__":
    main()
