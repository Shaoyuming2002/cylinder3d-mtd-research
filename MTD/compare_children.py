#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare a base Cylinder3D checkpoint and multiple child checkpoints.

Outputs:
- Per-child: average |weight difference| w.r.t. base (global and per-layer)
- Pairwise (child_i, child_j): average |weight difference|
- Summary printed to console; optional JSON dump

Usage examples:
  python compare_children.py \
      --cfg config/semantickitti.yaml \
      --base checkpoints/base.pt \
      --children-glob mtd_children/child_*.pt

  python compare_children.py \
      --cfg config/semantickitti.yaml \
      --base checkpoints/base.pt \
      --children mtd_children/child_0001.pt mtd_children/child_0002.pt \
      --json-out compare_summary.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, List

import torch
import torch.nn as nn

# Your project-specific builder: given a model_config dict, returns a Cylinder3D nn.Module
from builder.model_builder import build as build_cylinder3d_model


# ---------------------------
# Small config utilities
# ---------------------------

def load_cfg(path: str) -> dict:
    ext = Path(path).suffix.lower()
    if ext in [".json"]:
        return json.loads(Path(path).read_text())
    elif ext in [".yaml", ".yml"]:
        import yaml
        return yaml.safe_load(Path(path).read_text())
    else:
        raise ValueError(f"Unsupported config extension: {ext}")


def extract_model_config(cfg: dict) -> dict:
    for k in ("model_config", "model_params", "model"):
        if k in cfg and isinstance(cfg[k], dict):
            return cfg[k]
    required = {"output_shape", "num_class", "num_input_features", "use_norm",
                "init_size", "fea_dim", "out_fea_dim", "model_architecture"}
    if required.issubset(set(cfg.keys())):
        return cfg
    raise KeyError(
        "Could not find model_config in cfg. "
        "Expected one of keys ['model_config','model_params','model'] "
        f"or top-level dict with keys: {required}"
    )


def build_model_from_cfg(cfg_path: str) -> nn.Module:
    cfg = load_cfg(cfg_path)
    model_cfg = extract_model_config(cfg)
    model = build_cylinder3d_model(model_cfg)
    model.eval()
    return model


# ---------------------------
# Checkpoint utilities
# ---------------------------

def load_ckpt_state_dict(ckpt_path: str) -> Dict[str, torch.Tensor]:
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict):
        if "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        elif "model" in state and isinstance(state["model"], dict):
            state = state["model"]
    if not isinstance(state, dict):
        raise ValueError(f"Unexpected checkpoint format: {ckpt_path}")
    return state


def filter_weight_tensors(
    sd: Dict[str, torch.Tensor],
    include_buffers: bool = False,   # False => drop BN running stats, etc.
) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        name = str(k)

        # Exclude obvious non-parameter buffers by default
        if not include_buffers:
            if "running_mean" in name or "running_var" in name or "num_batches_tracked" in name:
                continue

        # Usually parameters end with .weight or .bias (covers conv/linear/bn affine)
        # But we don't strictly require that; any tensor can stay unless filtered above.
        out[name] = v.detach().to(torch.float32).cpu()
    return out


def intersect_by_shape(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> List[str]:
    keys = []
    for k in a.keys():
        if k in b and a[k].shape == b[k].shape:
            keys.append(k)
    return keys


# ---------------------------
# Metrics
# ---------------------------

def mean_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.mean(torch.abs(a - b)).item()


def global_and_layer_diffs(
    base: Dict[str, torch.Tensor],
    child: Dict[str, torch.Tensor],
) -> Tuple[float, Dict[str, float], List[str], List[str]]:
    """
    Returns:
      global_avg, per_layer_avg, missing_in_child, mismatched_shape
    """
    per_layer = {}
    missing = []
    mismatched = []
    totals = []
    for k, w_base in base.items():
        if k not in child:
            missing.append(k)
            continue
        w_child = child[k]
        if w_child.shape != w_base.shape:
            mismatched.append(k)
            continue
        d = mean_abs_diff(w_base, w_child)
        per_layer[k] = d
        totals.append(d)
    global_avg = float(sum(totals) / max(len(totals), 1))
    return global_avg, per_layer, missing, mismatched


# ---------------------------
# Main comparison flow
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="Path to YAML/JSON to build a model skeleton (for key sanity).")
    ap.add_argument("--base", required=True, help="Path to base checkpoint (.pt/.pth).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--children-glob", help="Glob for child checkpoints, e.g., 'mtd_children/child_*.pt'")
    g.add_argument("--children", nargs="+", help="Explicit list of child checkpoint paths.")
    ap.add_argument("--include-buffers", action="store_true",
                    help="Include running_mean/var etc. in comparison (default: exclude).")
    ap.add_argument("--json-out", default="", help="Optional path to save JSON summary.")
    args = ap.parse_args()

    # Build model once (helps verify architecture keys if needed)
    _ = build_model_from_cfg(args.cfg)  # not strictly required for state_dict diff, but good sanity

    # Load & filter base
    base_sd = load_ckpt_state_dict(args.base)
    base_w = filter_weight_tensors(base_sd, include_buffers=args.include_buffers)

    # Resolve children
    if args.children_glob:
        children_paths = sorted([str(p) for p in Path().glob(args.children_glob)])
    else:
        children_paths = [str(Path(p)) for p in args.children]
    if not children_paths:
        raise FileNotFoundError("No child checkpoints found.")

    # Load children states
    childs: List[Dict[str, torch.Tensor]] = []
    for p in children_paths:
        sd = load_ckpt_state_dict(p)
        w = filter_weight_tensors(sd, include_buffers=args.include_buffers)
        childs.append(w)

    # 1) Base vs each child
    print("\n=== Base vs Child differences (avg |Δ|) ===")
    base_vs_child_results = []
    for idx, (p, cw) in enumerate(zip(children_paths, childs)):
        glob_avg, per_layer, missing, mismatched = global_and_layer_diffs(base_w, cw)
        base_vs_child_results.append({
            "child": p,
            "avg_abs_diff": glob_avg,
            "layers_compared": len(per_layer),
            "missing_in_child": missing[:10] + (["..."] if len(missing) > 10 else []),
            "mismatched_shape": mismatched[:10] + (["..."] if len(mismatched) > 10 else []),
            # keep the largest-Δ layers (top-10) for insight
            "top_layers": sorted(per_layer.items(), key=lambda kv: kv[1], reverse=True)[:10],
        })
        print(f"  - Child {idx:02d} | {Path(p).name:>20s} | avg |Δ| = {glob_avg:.6f} "
              f"(layers: {len(per_layer)}, miss: {len(missing)}, mismatch: {len(mismatched)})")

    # 2) Pairwise child diffs
    print("\n=== Pairwise child differences (avg |Δ|) ===")
    pairwise_results = []
    for i in range(len(childs)):
        for j in range(i + 1, len(childs)):
            ci, cj = childs[i], childs[j]
            keys = intersect_by_shape(ci, cj)
            if not keys:
                avg = float("nan")
            else:
                vals = [mean_abs_diff(ci[k], cj[k]) for k in keys]
                avg = float(sum(vals) / max(len(vals), 1))
            pairwise_results.append({
                "i": i, "j": j,
                "child_i": children_paths[i],
                "child_j": children_paths[j],
                "avg_abs_diff": avg,
                "layers_compared": len(keys),
            })
            print(f"  - Child {i:02d} vs Child {j:02d} | avg |Δ| = {avg:.6f} (layers: {len(keys)})")

    # Optional JSON dump
    summary = {
        "base": args.base,
        "children": children_paths,
        "include_buffers": args.include_buffers,
        "base_vs_child": base_vs_child_results,
        "pairwise": pairwise_results,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2))
        print(f"\n✓ JSON summary written to: {args.json_out}")

    print("\n✓ Done.\n")


if __name__ == "__main__":
    main()
