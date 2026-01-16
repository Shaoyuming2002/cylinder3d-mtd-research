# -*- coding:utf-8 -*-
# Train confidence estimator for segmentation experts (Cylinder3D MTD)
# Uses mtd_conf_data_semantickitti.json generated from val split.
"""
Load JSON

Filter records for one expert (e.g. child_1)

Build a dataset of (feat, metric) pairs

Split that dataset into train / val (for CE training)

Train a small MLP that maps feat → predicted metric

Save best checkpoint to conf_estimator_child_1.pt (etc.)

"""

import os
import json
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


# -----------------------------
#  Dataset
# -----------------------------
class SegConfDataset(Dataset):
    """
    Dataset for one expert (child_x).
    Each sample = one (feat, metric) pair.
    """

    def __init__(self, json_path, expert_name):
        super().__init__()
        with open(json_path, "r") as f:
            all_records = json.load(f)

        # filter by expert
        self.records = [r for r in all_records if r["expert"] == expert_name]
        if len(self.records) == 0:
            raise ValueError(f"No records found for expert={expert_name}")

        # convert to numpy arrays for speed
        self.feats = np.array([r["feat"] for r in self.records], dtype=np.float32)  # [N, F]
        # metric is mIoU in [0,1]
        self.targets = np.array([r["metric"] for r in self.records], dtype=np.float32)  # [N]

        # optional: standardize features (mean=0, std=1)
        self.feat_mean = self.feats.mean(axis=0, keepdims=True)
        self.feat_std = self.feats.std(axis=0, keepdims=True) + 1e-6
        self.feats_norm = (self.feats - self.feat_mean) / self.feat_std

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        x = self.feats_norm[idx]          # [F]
        y = self.targets[idx]             # scalar
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


# -----------------------------
#  Model
# -----------------------------
class ConfEstimatorMLP(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()   # output \in (0,1), roughly match mIoU range
        )

    def forward(self, x):
        # x: [B, F]
        return self.net(x).squeeze(-1)   # [B]


# -----------------------------
#  Train / Eval loops
# -----------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n_samples = 0

    for feats, target in loader:
        feats = feats.to(device)      # [B, F]
        target = target.to(device)    # [B]

        optimizer.zero_grad()
        pred = model(feats)           # [B]
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()

        batch_size = feats.size(0)
        total_loss += loss.item() * batch_size
        n_samples += batch_size

    return total_loss / max(n_samples, 1)


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_samples = 0

    # also track simple correlation (optional)
    all_pred = []
    all_tgt = []

    with torch.no_grad():
        for feats, target in loader:
            feats = feats.to(device)
            target = target.to(device)
            pred = model(feats)

            loss = criterion(pred, target)

            batch_size = feats.size(0)
            total_loss += loss.item() * batch_size
            n_samples += batch_size

            all_pred.append(pred.cpu().numpy())
            all_tgt.append(target.cpu().numpy())

    avg_loss = total_loss / max(n_samples, 1)

    if len(all_pred) > 0:
        pred_cat = np.concatenate(all_pred, axis=0)
        tgt_cat = np.concatenate(all_tgt, axis=0)
        # Pearson correlation just as a sanity check
        corr = np.corrcoef(pred_cat, tgt_cat)[0, 1]
    else:
        corr = 0.0

    return avg_loss, corr


# -----------------------------
#  Main
# -----------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    # fix random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 1. build dataset for a single expert
    dataset = SegConfDataset(args.json_path, args.expert_name)
    input_dim = dataset.feats.shape[1]  # normally 6

    # 2. split into train / val (on *validation split data*)
    n_total = len(dataset)
    n_train = int(n_total * args.train_ratio)
    n_val = n_total - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    print(f"Total samples for expert {args.expert_name}: {n_total}")
    print(f"  Train: {n_train}, Val: {n_val}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)

    # 3. build model / optimizer / loss
    model = ConfEstimatorMLP(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    # 4. training loop
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_corr = eval_one_epoch(model, val_loader, criterion, device)

        print(f"[{args.expert_name}] Epoch {epoch:03d} | "
              f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | val_corr={val_corr:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                "model_state_dict": model.state_dict(),
                "input_dim": input_dim,
                "hidden_dim": args.hidden_dim,
                "feat_mean": dataset.feat_mean,
                "feat_std": dataset.feat_std,
                "expert_name": args.expert_name,
            }

    # 5. save best model
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"conf_estimator_{args.expert_name}.pt")
    torch.save(best_state, ckpt_path)
    print(f"Saved best confidence estimator for {args.expert_name} to: {ckpt_path}")
    print(f"Best val loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train confidence estimator for segmentation experts")
    parser.add_argument("--json-path", type=str, required=True,
                        help="Path to mtd_conf_data_semantickitti.json")
    parser.add_argument("--expert-name", type=str, required=True,
                        help="Which expert to train on, e.g. child_1 / child_2 / full")
    parser.add_argument("--out-dir", type=str, default="MTD/conf_ckpts",
                        help="Where to save confidence estimator checkpoints")

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force using CPU")

    args = parser.parse_args()
    print(args)
    main(args)
