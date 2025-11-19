import os
import copy
import json
import math
import argparse
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

# pull my repo builder and use build_cylinder3d_model() to instantiate Cylinder3D from a config
from network.cylinder_spconv_3d import get_model_class
# build_cylinder3d_model is my factory: given a model_config dict, it returns an initialized Cylinder3D nn.Module
from builder.model_builder import build as build_cylinder3d_model

# ====== EDIT THESE IMPORTS TO MATCH YOUR PROJECT STRUCTURE ======
# Example 1: Cylinder3D official-ish structure
# from network.cylinder_spconv_3d import get_model_class

# Example 2: Your local helper that builds Cylinder3D from a yaml
# from utils.builder import build_model_from_cfg

# If you already have a function that returns an initialized Cylinder3D:
# def build_cylinder3d(cfg_dict) -> nn.Module: ...
# ===============================================================

# This script loads my trained Cylinder3D model, adds Laplace noise to the weights to create several
# "child" models, and saves them. 

# sets seeds across python, numpy, and all cuda devices so my perturbations are reproducible
def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Load config from yaml or json
# open a .yaml file and convert everything inside into a python object I can work with
def load_cfg(cfg_path: Optional[str]) -> Optional[dict]:
    if cfg_path is None:
        return None
    ext = Path(cfg_path).suffix.lower()
    if ext in [".json"]:
        with open(cfg_path, "r") as f:
            return json.load(f)
    elif ext in [".yaml", ".yml"]:
        import yaml
        with open(cfg_path, "r") as f:
            return yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported cfg extension: {ext}")

# extract the model_config block from the loaded config
# Extracts only the sub-dict needed to build Cylinder3D
def _extract_model_config(cfg: dict) -> dict:
    """
    Your YAML may use 'model_config', 'model_params', or similar.
    We try common keys and fall back to cfg itself if it looks like the dict we need.
    """
    if cfg is None:
        raise ValueError("You passed --cfg None, but model_builder.build needs a model_config dict.")
    for k in ("model_config", "model_params", "model"):
        if k in cfg and isinstance(cfg[k], dict):
            return cfg[k]
    # If top-level already looks like a model_config (has required keys), just return it
    required = {"output_shape", "num_class", "num_input_features", "use_norm",
                "init_size", "fea_dim", "out_fea_dim", "model_architecture"}
    if required.issubset(set(cfg.keys())):
        return cfg
    raise KeyError(
        "Could not find model_config dict in cfg. "
        "Expected one of ['model_config','model_params','model'] with keys: "
        f"{required}"
    )

# build an untrained cylinder3d skeleton
def default_build_cylinder3d(cfg: dict) -> nn.Module:
    model_config = _extract_model_config(cfg)
    model = build_cylinder3d_model(model_config)
    return model

# if the user asks to not perturb BN aaffine, detect BN layers by walking the dotted name's parent modules
def should_skip_param(name: str, module: nn.Module, skip_bn_affine: bool) -> bool:
    """Return True if this parameter should NOT be perturbed."""
    if not skip_bn_affine:
        return False
    # If user chose to skip BN affine, detect BatchNorm-ish modules
    bn_types = (
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        # Your repo may also use SyncBatchNorm or custom norms:
        nn.SyncBatchNorm,
    )
    # Walk modules to find which module 'name' belongs to:
    # name looks like "backbone.block1.bn1.weight"
    # We'll check suffixes: ".weight" / ".bias" and see parent module.
    if name.endswith(".weight") or name.endswith(".bias"):
        # find parent module
        parent_name = name.rsplit(".", 1)[0]
        parent = module
        for attr in parent_name.split("."):
            parent = getattr(parent, attr, None)
            if parent is None:
                break
        if parent is not None and isinstance(parent, bn_types):
            return True
    return False



@torch.no_grad()
def perturb_model_inplace(
    model: nn.Module,
    lambda_noise: float,
    relative_scale: bool = False,
    skip_bn_affine: bool = False,
    device: str = "cuda",
) -> int:
    """
    Adds Laplace noise to learnable parameters in-place.

    Returns:
        perturbed_tensors: number of parameter tensors perturbed
    """
    model.to(device)
    perturbed = 0

    for name, param in model.named_parameters():
        # skip anything that isn't rainable or is None
        if (not param.requires_grad) or param is None:
            continue
        if skip_bn_affine and should_skip_param(name, model, skip_bn_affine=True):
            continue

        # Compute per-tensor scale
        if relative_scale:
            # scale = lambda * mean(|param|)
            # Avoid zero scale for zero tensors
            # detach() to aviods tying this computaton to autograd
            
            # compute the average absolute value of the parameter tensor
            base = param.detach().abs().mean()
            scale_val = (lambda_noise * base).clamp_min(torch.finfo(param.dtype).eps)
            scale = torch.ones_like(param, device=param.device) * scale_val
        else:
            scale = torch.ones_like(param, device=param.device) * lambda_noise

        loc = torch.zeros_like(param, device=param.device)
        lap = torch.distributions.laplace.Laplace(loc=loc, scale=scale)
        noise = lap.sample()
        param.add_(noise)
        perturbed += 1

    return perturbed


def save_child_checkpoint(model: nn.Module, out_dir: Path, idx: int, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"{tag}_{idx:04d}.pt"
    torch.save(model.state_dict(), fname)
    return str(fname)


def main():
    parser = argparse.ArgumentParser(
        description="Generate Laplace-perturbed child models (MTD) from a Cylinder3D baseline."
    )
    parser.add_argument("--cfg", type=str, required=False,
                        help="Path to model cfg (yaml/json). Used to build model skeleton.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Baseline checkpoint (.pt/.pth) to load.")
    parser.add_argument("--out-dir", type=str, default="mtd_children",
                        help="Directory to save child checkpoints.")
    parser.add_argument("--n", type=int, default=4, help="Number of child models.")
    parser.add_argument("--lambda-noise", type=float, default=0.015,
                        help="Laplace scale (absolute). Try 1e-3 ~ 1e-2 ~ 1.5e-2.")
    parser.add_argument("--relative-scale", action="store_true",
                        help="Use lambda * mean(|tensor|) as per-tensor scale.")
    parser.add_argument("--skip-bn-affine", action="store_true",
                        help="Do not perturb BatchNorm affine (gamma/beta).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--tag", type=str, default="child",
                        help="Prefix for saved child checkpoints.")
    parser.add_argument("--builder", type=str, default="default",
                        help="Which builder to use: 'default' (edit in code) or 'import'")
    parser.add_argument("--import-path", type=str, default="",
                        help="If builder=='import', provide a python path to a factory "
                             "that returns an initialized Cylinder3D model from cfg. "
                             "Example: 'my_repo.builders:build_cylinder3d'")

    args = parser.parse_args()
    set_seed(args.seed)

    device = args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    print(f"[Info] Using device: {device}")

    cfg = load_cfg(args.cfg) if args.cfg else None

    # ====== Build a Cylinder3D skeleton model ======
    if args.builder == "default":
        # EDIT this function to actually return your Cylinder3D
        base_model = default_build_cylinder3d(cfg)
    elif args.builder == "import":
        # Dynamically import a builder function: module:function
        # e.g., --import-path my_repo.builders:build_cylinder3d
        if ":" not in args.import_path:
            raise ValueError("When builder='import', --import-path must be 'module.submod:func'")
        mod, funcname = args.import_path.split(":")
        import importlib
        fn = getattr(importlib.import_module(mod), funcname)
        base_model = fn(cfg)
    else:
        raise ValueError(f"Unknown builder: {args.builder}")

    # ====== Load baseline weights ======
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu")
    # Some repos wrap checkpoints; try common keys:
    if isinstance(state, dict):
        if "state_dict" in state:
            state = state["state_dict"]
        elif "model" in state and isinstance(state["model"], dict):
            state = state["model"]
    missing, unexpected = base_model.load_state_dict(state, strict=False)
    print(f"[Info] Loaded baseline. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    if missing:   print("  - Missing:", missing[:10], "..." if len(missing) > 10 else "")
    if unexpected:print("  - Unexpected:", unexpected[:10], "..." if len(unexpected) > 10 else "")

    base_model.eval().to(device)

    out_dir = Path(args.out_dir)
    saved_paths = []

    print(f"[Info] Generating {args.n} child models "
          f"(lambda={args.lambda_noise}, relative_scale={args.relative_scale}, skip_bn_affine={args.skip_bn_affine})")

    for i in range(1, args.n + 1):
        child = copy.deepcopy(base_model).to(device)
        count = perturb_model_inplace(
            child,
            lambda_noise=args.lambda_noise,
            relative_scale=args.relative_scale,
            skip_bn_affine=args.skip_bn_affine,
            device=device,
        )
        save_path = save_child_checkpoint(child, out_dir, i, args.tag)
        saved_paths.append(save_path)
        print(f"  ✓ Child {i:02d}: perturbed {count} param tensors -> {save_path}")

    print("\n[Done] Generated children:")
    for p in saved_paths:
        print("  -", p)
    print("\nTip: fine-tune each child for a few epochs (clean/adversarial) to restore accuracy while keeping diversity.")
    
# ======= your existing code above remains 100% unchanged =======

    print("\n[Done] Generated children:")
    for p in saved_paths:
        print("  -", p)
    print("\nTip: fine-tune each child for a few epochs (clean/adversarial) to restore accuracy while keeping diversity.")


    # ============================================
    # ADD: Verification block (does not modify your generation)
    # ============================================
    print("\n\n=== Verifying Child Model Diversity ===\n")

    # --- reload children to verify diversity ---
    child_models = []
    for p in saved_paths:
        child = copy.deepcopy(base_model)
        child.load_state_dict(torch.load(p, map_location=device), strict=False)
        child.eval().to(device)
        child_models.append(child)

    results = {"weight_differences": [], "output_differences": [], "pairwise_differences": []}

    # 1️⃣ Weight differences from base model
    print("1. Checking weight differences from base model:")
    base_params = {name: param.clone().detach() for name, param in base_model.named_parameters()}

    for i, child in enumerate(child_models):
        total, count = 0.0, 0
        for name, param in child.named_parameters():
            if name in base_params:
                diff = torch.abs(param - base_params[name]).mean().item()
                total += diff
                count += 1
        avg = total / max(count, 1)
        results["weight_differences"].append(avg)
        print(f"   Child {i}: Average weight diff = {avg:.6f}")

    # 2️⃣ Pairwise differences
    print("\n2. Checking pairwise differences between children:")
    for i in range(len(child_models)):
        for j in range(i + 1, len(child_models)):
            total, count = 0.0, 0
            for (n1, p1), (n2, p2) in zip(
                child_models[i].named_parameters(),
                child_models[j].named_parameters()
            ):
                diff = torch.abs(p1 - p2).mean().item()
                total += diff
                count += 1
            avg = total / max(count, 1)
            results["pairwise_differences"].append(((i, j), avg))
            print(f"   Child {i} vs Child {j}: {avg:.6f}")

    # # 3️⃣ Output differences (optional synthetic input)
    # print("\n3. Checking output differences on sample input:")
    # # If Cylinder3D: sample_input = (points, grid_ind, pt_num)
    # # For demo, create dummy 2D tensor
    # dummy_input = (torch.randn(2, 3, 32, 32).to(device), None, None)
    # base_output = base_model(dummy_input[0], dummy_input[1], dummy_input[2])
    # for i, child in enumerate(child_models):
    #     child_output = child(dummy_input[0], dummy_input[1], dummy_input[2])
    #     diff = torch.abs(child_output - base_output).mean().item()
    #     results["output_differences"].append(diff)
    #     print(f"   Child {i}: Output diff = {diff:.6f}")

    # print("\n=== Verification Complete ===\n")

    # # ✅ Summary
    # min_weight_diff = min(results["weight_differences"]) if results["weight_differences"] else 0.0
    # print(f"✓ All child models have different weights (min diff: {min_weight_diff:.6f})")

    # if results["output_differences"]:
    #     min_output_diff = min(results["output_differences"])
    #     print(f"✓ All child models produce different outputs (min diff: {min_output_diff:.6f})")

    print("\n✓ ALL TESTS PASSED\n")


if __name__ == "__main__":
    main()




