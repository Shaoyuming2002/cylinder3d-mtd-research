# -*- coding:utf-8 -*-
# Grid search thresholds (t1, t2, ...) for segmentation ORXE / MTD
# Uses:
#   - mtd_conf_data_semantickitti.json  (validation only)
#   - conf_estimator_child_*.pt        (one per expert)

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import itertools



# ---- keep in sync with train_conf_estimator_seg.py ----
class ConfEstimatorMLP(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LoadedConfEstimator:
    """
    Wrapper that loads a CE checkpoint and exposes .score(feat_np) -> float
    """
    def __init__(self, ckpt_path, device):
        ckpt = torch.load(ckpt_path, map_location=device)

        self.mean = torch.from_numpy(ckpt["feat_mean"]).float().to(device)  # [1,F]
        self.std  = torch.from_numpy(ckpt["feat_std"]).float().to(device)   # [1,F]

        self.model = ConfEstimatorMLP(
            input_dim=ckpt["input_dim"],
            hidden_dim=ckpt["hidden_dim"],
        ).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def score(self, feat_np):
        x = torch.from_numpy(np.asarray(feat_np, dtype=np.float32))  # [F]
        x = x.unsqueeze(0).to(self.mean.device)                      # [1,F]
        x_norm = (x - self.mean) / self.std
        s = self.model(x_norm)                                       # [1]
        return float(s.item())


def build_sample_dict(json_path):
    """
    Group records by sample_id and expert.
    Returns:
        sample_dict: {sample_id: {expert_name: {...}}}
    """
    with open(json_path, "r") as f:
        records = json.load(f)

    sample_dict = {}
    for r in records:
        sid = int(r["sample_id"])
        exp = r["expert"]
        if sid not in sample_dict:
            sample_dict[sid] = {}
        sample_dict[sid][exp] = {
            "feat": np.array(r["feat"], dtype=np.float32),
            "metric": float(r["metric"]),
            "infer_time_s": float(r.get("infer_time_s", 0.0)),
        }

    return sample_dict


def simulate_thresholds(sample_dict, estimators, expert_order, thresholds):
    """
    Simulate gating with given thresholds on the validation data.

    expert_order: list like ["child_1", "child_2", "full"]
    thresholds:   list of len(expert_order)-1, e.g. [t1, t2]
                  last expert has no threshold (always fallback)

    Returns:
      avg_miou, avg_latency, usage_counts
    """
    assert len(thresholds) == len(expert_order) - 1

    total_metric = 0.0
    total_latency = 0.0
    n_samples = 0

    usage_counts = {exp: 0 for exp in expert_order}

    for sid, exp_dict in sample_dict.items():
        # some experts might be missing for some samples in weird cases;
        # we assume your JSON is complete: each sample has all experts.
        n_samples += 1

        # compute scores for each expert
        scores = {}
        for exp in expert_order:
            feats = exp_dict[exp]["feat"]
            scores[exp] = estimators[exp].score(feats)

        # gating: go through experts in order
        chosen_exp = expert_order[-1]  # default: the last one
        for i, exp in enumerate(expert_order[:-1]):
            if scores[exp] >= thresholds[i]:
                chosen_exp = exp
                break

        usage_counts[chosen_exp] += 1

        # metric & cost from JSON
        metric = exp_dict[chosen_exp]["metric"]
        latency = exp_dict[chosen_exp]["infer_time_s"]

        total_metric += metric
        total_latency += latency

    avg_miou = total_metric / max(n_samples, 1)
    avg_latency = total_latency / max(n_samples, 1)
    return avg_miou, avg_latency, usage_counts


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    # ----- 1. build val sample dict -----
    sample_dict = build_sample_dict(args.json_path)
    print(f"Loaded {len(sample_dict)} validation samples from JSON.")

    # ----- 2. load CE models for each expert -----
    # example expert_order: child_1 -> child_2 -> child_3 -> child_4
    expert_order = args.expert_order.split(",")  # e.g. "child_1,child_2,child_3,child_4"
    estimators = {}

    for exp in expert_order:
        ckpt_path = os.path.join(args.ce_ckpt_dir, f"conf_estimator_{exp}.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"CE checkpoint not found for {exp}: {ckpt_path}")
        estimators[exp] = LoadedConfEstimator(ckpt_path, device)
        print(f"Loaded CE for {exp} from {ckpt_path}")

    # ----- 3. grid search over thresholds -----
        # ----- 3. grid search over thresholds -----
    best_cfg = None
    best_score = -1.0

    t_vals = np.arange(args.t_min, args.t_max + 1e-8, args.t_step)
    n_thr = len(expert_order) - 1   # number of thresholds we need

    print("\nStart grid search ...")
    # all combinations of thresholds, e.g. for 4 experts: (t1, t2, t3)
    for thr_tuple in itertools.product(t_vals, repeat=n_thr):
        thresholds = list(thr_tuple)   # e.g. [t1, t2, t3]

        avg_miou, avg_latency, usage_counts = simulate_thresholds(
            sample_dict, estimators, expert_order, thresholds
        )

        # simple objective: maximize mIoU - lambda * latency
        objective = avg_miou - args.latency_lambda * avg_latency

        if objective > best_score:
            best_score = objective
            best_cfg = {
                "thresholds": thresholds,
                "avg_miou": avg_miou,
                "avg_latency": avg_latency,
                "usage_counts": usage_counts,
                "objective": objective,
            }


    print("\n===== BEST CONFIG (validation) =====")
    print("expert_order:", expert_order)
    print("best thresholds:", best_cfg["thresholds"])
    print("avg mIoU:", best_cfg["avg_miou"])
    print("avg latency (s):", best_cfg["avg_latency"])
    print("usage counts:", best_cfg["usage_counts"])
    print("objective (mIoU - lambda*latency):", best_cfg["objective"])

    # save to json for later use on test set
    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, "best_thresholds_seg.json")
    with open(save_path, "w") as f:
        json.dump({
            "expert_order": expert_order,
            "best_thresholds": best_cfg["thresholds"],
            "avg_miou": best_cfg["avg_miou"],
            "avg_latency": best_cfg["avg_latency"],
            "usage_counts": best_cfg["usage_counts"],
            "latency_lambda": args.latency_lambda,
        }, f, indent=2)
    print(f"\nSaved best config to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search thresholds for segmentation MTD/ORXE")
    parser.add_argument("--json-path", type=str, required=True,
                        help="Path to mtd_conf_data_semantickitti.json (validation only)")
    parser.add_argument("--ce-ckpt-dir", type=str, default="MTD/conf_ckpts",
                        help="Directory containing conf_estimator_*.pt")
    parser.add_argument("--expert-order", type=str, required=True,
                        help="Comma-separated expert names in gating order, e.g. child_1,child_2,child_3")
    parser.add_argument("--out-dir", type=str, default="MTD/threshold_search",
                        help="Where to save best_thresholds_seg.json")

    parser.add_argument("--t-min", type=float, default=0.1)
    parser.add_argument("--t-max", type=float, default=0.9)
    parser.add_argument("--t-step", type=float, default=0.05)

    # trade-off parameter: higher -> you care more about latency
    parser.add_argument("--latency-lambda", type=float, default=0.0)

    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    print(args)
    main(args)
