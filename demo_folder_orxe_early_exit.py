# -*- coding:utf-8 -*-
# author: Ptzu (modified for CE early-exit gating over 4 children)
# @file: demo_folder_orxe_forward_ce_early_exit.py
# dataloader - forward pass - CE early-exit over 4 children - loss & metrics - aggregation - save predictions - final summary

import os
import time
import argparse
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import yaml

from utils.metric_util import per_class_iu, fast_hist_crop
from dataloader.pc_dataset import get_SemKITTI_label_name
from builder import model_builder, loss_builder
from config.config import load_config_data
from dataloader.dataset_semantickitti import get_model_class, collate_fn_BEV
from dataloader.pc_dataset import get_pc_model_class
from utils.load_save_util import load_checkpoint

import warnings

from yuming.Cylinder3D.builder import data_builder_original
warnings.filterwarnings("ignore")

import wandb
wandb.init(project="Cylinder3D-MTD")


# =========================================================
#  Confidence Estimator definition (same as training one)
# =========================================================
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
    Wrapper for CE checkpoint. Usage:
        s = ce.score(feat_np)   # feat_np: [F]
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


# =========================================================
#  Feature extraction from logits
# =========================================================
def extract_conf_features_from_logits(logits, vox_labels, ignore_label):
    """
    logits: [B, C, Dz, Hy, Wz]
    vox_labels: [B, Dz, Hy, Wz]
    returns feats: [B, 6]  (max_prob mean/std, entropy mean/std, margin mean/std)
    """
    B, C, Dz, Hy, Wz = logits.shape

    logits_flat = logits.view(B, C, -1)             # [B, C, N]
    probs_flat = torch.softmax(logits_flat, dim=1)  # [B, C, N]

    max_prob, _ = probs_flat.max(dim=1)             # [B, N]
    entropy = -(probs_flat * (probs_flat + 1e-12).log()).sum(dim=1)  # [B, N]
    top2, _ = probs_flat.topk(2, dim=1)
    margin = top2[:, 0, :] - top2[:, 1, :]          # [B, N]

    vox_labels_flat = vox_labels.view(B, -1)        # [B, N]
    valid = (vox_labels_flat != ignore_label).float()
    denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)

    def masked_mean(x):
        return (x * valid).sum(dim=1, keepdim=True) / denom

    def masked_std(x):
        mean = masked_mean(x)
        var = ((x - mean) ** 2 * valid).sum(dim=1, keepdim=True) / denom
        return torch.sqrt(var + 1e-6)

    f_max_mean = masked_mean(max_prob)
    f_max_std  = masked_std(max_prob)
    f_ent_mean = masked_mean(entropy)
    f_ent_std  = masked_std(entropy)
    f_margin_mean = masked_mean(margin)
    f_margin_std  = masked_std(margin)

    feats = torch.cat(
        [f_max_mean, f_max_std,
         f_ent_mean, f_ent_std,
         f_margin_mean, f_margin_std],
        dim=1
    )  # [B, 6]

    return feats


# =========================================================
#  Dataset builder (unchanged)
# =========================================================
def build_dataset(dataset_config,
                  data_dir,
                  grid_size=[480, 360, 32],
                  demo_label_dir=None):
    # Goal: return a dataloader that yields everything needed for model

    if demo_label_dir == '':
        imageset = "demo"
    else:
        imageset = "val"
    label_mapping = dataset_config["label_mapping"]

    SemKITTI_demo = get_pc_model_class('SemKITTI_demo')

    demo_pt_dataset = SemKITTI_demo(
        data_dir,
        imageset=imageset,
        return_ref=True,
        label_mapping=label_mapping,
        demo_label_path=demo_label_dir
    )

    demo_dataset = get_model_class(dataset_config['dataset_type'])(
        demo_pt_dataset,
        grid_size=grid_size,
        fixed_volume_space=dataset_config['fixed_volume_space'],
        max_volume_space=dataset_config['max_volume_space'],
        min_volume_space=dataset_config['min_volume_space'],
        ignore_label=dataset_config["ignore_label"],
    )
    demo_dataset_loader = torch.utils.data.DataLoader(
        dataset=demo_dataset,
        batch_size=1,
        collate_fn=collate_fn_BEV,
        shuffle=False,
        num_workers=4
    )

    return demo_dataset_loader


def main(args):
    pytorch_device = torch.device('cuda:2')
    config_path = args.config_path
    configs = load_config_data(config_path)
    dataset_config = configs['dataset_params']
    data_dir = args.demo_folder
    demo_label_dir = args.demo_label_folder
    save_dir = os.path.abspath(args.save_folder)
    os.makedirs(save_dir, exist_ok=True)

    demo_batch_size = 1
    model_config = configs['model_params']
    train_hypers = configs['train_params']

    grid_size = model_config['output_shape']
    num_class = model_config['num_class']
    ignore_label = dataset_config['ignore_label']
    model_load_path = train_hypers['model_load_path']

    SemKITTI_label_name = get_SemKITTI_label_name(dataset_config["label_mapping"])
    unique_label = np.asarray(sorted(list(SemKITTI_label_name.keys())))[1:] - 1
    unique_label_str = [SemKITTI_label_name[x] for x in unique_label + 1]

    # loss functions
    loss_func, lovasz_softmax = loss_builder.build(
        wce=True, lovasz=True,
        num_class=num_class,
        ignore_label=ignore_label
    )

    # ----------------------------------------------
    # 1) Load 4 child models (no base model)
    # ----------------------------------------------
    def build_cylinder_model():
        model = model_builder.build(model_config)
        return model

    ckpt_paths = [
        "./mtd_child_create_folder/mtd_children_0.3/child_0001_ad_motion_blur.pt",
        "./mtd_child_create_folder/mtd_children_0.3/child_0002_ad_beam_missing.pt",
        "./mtd_child_create_folder/mtd_children_0.3/child_0003_ad_cross_sensor.pt",
        "./mtd_child_create_folder/mtd_children_0.3/child_0004_ad_incomplete_echo.pt",
    ]
    num_children = len(ckpt_paths)

    child_models = []
    for i, ckpt in enumerate(ckpt_paths):
        model = build_cylinder_model()
        if os.path.exists(ckpt):
            model = load_checkpoint(ckpt, model)
            print(f"[INFO] loaded child_{i+1} from {ckpt}")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        model.to(pytorch_device)
        model.eval()
        child_models.append(model)

    # ----------------------------------------------
    # 2) Load confidence estimators + thresholds
    # ----------------------------------------------
    ce_ckpt_dir = "./conf_ckpts"
    thr_json_path = "./MTD/threshold_search_results/best_thresholds_seg.json"

    with open(thr_json_path, "r") as f:
        thr_cfg = json.load(f)
    thresholds = thr_cfg["best_thresholds"]      # length = num_children - 1
    expert_order = thr_cfg["expert_order"]       # e.g. ["child_1","child_2","child_3","child_4"]
    print("Loaded thresholds:", thresholds)
    print("Expert order from search:", expert_order)

    conf_estimators = {}
    for exp_name in expert_order:
        ckpt_path = os.path.join(ce_ckpt_dir, f"conf_estimator_{exp_name}.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"CE checkpoint not found: {ckpt_path}")
        conf_estimators[exp_name] = LoadedConfEstimator(ckpt_path, pytorch_device)
        print(f"[INFO] Loaded CE for {exp_name} from {ckpt_path}")

    # dataloader & label mapping
    demo_dataset_loader = build_dataset(
        dataset_config,
        data_dir,
        grid_size=grid_size,
        demo_label_dir=demo_label_dir
    )
    with open(dataset_config["label_mapping"], 'r') as stream:
        semkittiyaml = yaml.safe_load(stream)
    inv_learning_map = semkittiyaml['learning_map_inv']

    # ----------------------------------------------
    # statistics & logs (same as before)
    # ----------------------------------------------
    hist_list = []
    demo_loss_list = []

    child_choose_counts = {i: 0 for i in range(num_children)}
    child_infer_time   = {i: 0.0 for i in range(num_children)}
    child_ci_sum       = {i: 0.0 for i in range(num_children)}
    child_ci_count     = {i: 0   for i in range(num_children)}

    with torch.no_grad():
        for i_iter_demo, (_, demo_vox_label, demo_grid, demo_pt_labs, demo_pt_fea) in enumerate(
                demo_dataset_loader):

            demo_pt_fea_ten = [
                torch.from_numpy(i).type(torch.FloatTensor).to(pytorch_device)
                for i in demo_pt_fea
            ]
            demo_grid_ten = [
                torch.from_numpy(i).to(pytorch_device)
                for i in demo_grid
            ]
            demo_label_tensor = demo_vox_label.type(torch.LongTensor).to(pytorch_device)

            # ==================================================
            # CE-BASED EARLY-EXIT GATING (sequential)
            # ==================================================
            start_time = time.time()

            chosen_idx = None
            logits = None
            ci_value = None

            for c_idx in range(num_children):
                # 1. run this child
                logits_i = child_models[c_idx](
                    demo_pt_fea_ten,
                    demo_grid_ten,
                    demo_batch_size
                )

                # 2. extract 6-dim features and CE score
                feats = extract_conf_features_from_logits(
                    logits_i, demo_label_tensor, ignore_label=ignore_label
                )  # [B,6], B=1
                feats_np = feats[0].cpu().numpy()

                exp_name = expert_order[c_idx]
                score = conf_estimators[exp_name].score(feats_np)

                # 3. early-exit rule
                is_last = (c_idx == num_children - 1)
                if is_last:
                    # fallback: always accept last child
                    chosen_idx = c_idx
                    logits = logits_i
                    ci_value = score
                    break
                else:
                    # internal child: apply its threshold
                    if score >= thresholds[c_idx]:
                        chosen_idx = c_idx
                        logits = logits_i
                        ci_value = score
                        break
                    # otherwise keep going to next child

            elapsed = time.time() - start_time

            # safety check
            if chosen_idx is None or logits is None or ci_value is None:
                raise RuntimeError("Early-exit gating failed to choose any child.")

            print(
                f"[{i_iter_demo}] choose child {chosen_idx+1}, "
                f"CE_score(Ci)={ci_value:.4f}, time={elapsed*1000:.2f} ms"
            )

            # ------- accumulate statistics (same style as before) -------
            child_choose_counts[chosen_idx] += 1
            child_infer_time[chosen_idx] += elapsed
            child_ci_sum[chosen_idx] += ci_value
            child_ci_count[chosen_idx] += 1

            # ------- wandb log (same keys as before) -------
            wandb.log({
                "mtd/frame": i_iter_demo,
                "mtd/selected_child": chosen_idx + 1,
                "mtd/Ci_selected": ci_value,
                "mtd/inference_time_s": elapsed,
            })

            # ================= LOSS & PREDICTIONS (unchanged) =================
            probs = torch.nn.functional.softmax(logits, dim=1)
            loss = (
                lovasz_softmax(probs.detach(), demo_label_tensor, ignore=0)
                + loss_func(logits.detach(), demo_label_tensor)
            )

            predict_labels = torch.argmax(logits, dim=1)
            predict_labels = predict_labels.cpu().detach().numpy()

            for count, i_demo_grid in enumerate(demo_grid):
                hist_list.append(
                    fast_hist_crop(
                        predict_labels[
                            count,
                            demo_grid[count][:, 0],
                            demo_grid[count][:, 1],
                            demo_grid[count][:, 2],
                        ],
                        demo_pt_labs[count],
                        unique_label,
                    )
                )
                inv_labels = np.vectorize(inv_learning_map.__getitem__)(
                    predict_labels[
                        count,
                        demo_grid[count][:, 0],
                        demo_grid[count][:, 1],
                        demo_grid[count][:, 2],
                    ]
                )
                inv_labels = inv_labels.astype("uint32")
                outputPath = os.path.join(save_dir, f"{i_iter_demo:06d}.label")
                inv_labels.tofile(outputPath)
                print("save " + outputPath)

            demo_loss_list.append(loss.detach().cpu().numpy())

    # ========================= EVAL & W&B (UNCHANGED) =========================
    if demo_label_dir != '':
        iou = per_class_iu(sum(hist_list))
        print('Validation per class iou: ')
        for class_name, class_iou in zip(unique_label_str, iou):
            print('%s : %.2f%%' % (class_name, class_iou * 100))

        try:
            miou_data = [
                [f"{class_name}", class_iou * 100] for class_name, class_iou in zip(unique_label_str, iou)
            ]
            table = wandb.Table(data=miou_data, columns=["class", "iou"])
            bar_plot = wandb.plot.bar(
                table,
                "class",
                "iou",
                title="Validation per class IoU (%)"
            )
            wandb.log({"demo/val_per_class_iou": bar_plot})
        except Exception as e:
            print("W&B miou bar plot failed:", e)

        val_miou = np.nanmean(iou) * 100
        del demo_vox_label, demo_grid, demo_pt_fea, demo_grid_ten
        wandb.log({
            "val/mIoU": val_miou * 100,
        })

        print('Current val miou is %.3f' %
              (val_miou))
        print('Current val loss is %.3f' %
              (np.mean(demo_loss_list)))

        print("\n========================MTD CHILD SUMMARY========================")

        for child_idx in range(num_children):
            human_id = child_idx + 1

            choose_cnt = child_choose_counts[child_idx]
            total_time = child_infer_time[child_idx]
            total_ci = child_ci_sum[child_idx]
            ci_cnt = child_ci_count[child_idx]

            if choose_cnt > 0:
                avg_time_ms = (total_time / choose_cnt) * 1000
            else:
                avg_time_ms = 0.0

            if ci_cnt > 0:
                avg_ci = total_ci / ci_cnt
            else:
                avg_ci = float("nan")

            print(
                f"Child {human_id}: "
                f"chosen={choose_cnt}, "
                f"avg_Ci={avg_ci:.4f}, "
                f"avg_infer_time={avg_time_ms:.2f} ms"
            )

        # W&B bar plot for child selection counts (unchanged)
        try:
            table_data = [
                [f"Child {i+1}", child_choose_counts[i]] for i in range(num_children)
            ]
            table = wandb.Table(data=table_data, columns=["child", "chosen_count"])
            bar_plot = wandb.plot.bar(
                table,
                "child",
                "chosen_count",
                title="MTD: child selection counts"
            )
            wandb.log({"mtd/child_selection_bar": bar_plot})
        except Exception as e:
            print("W&B bar plot failed:", e)

        print("====================================================\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-y', '--config_path', default='config/semantickitti.yaml')
    parser.add_argument('--demo-folder', type=str, default='', help='path to the folder containing demo lidar scans', required=True)
    parser.add_argument('--save-folder', type=str, default='', help='path to save your result', required=True)
    parser.add_argument('--demo-label-folder', type=str, default='', help='path to the folder containing demo labels')
    args = parser.parse_args()

    print(' '.join(sys.argv))
    print(args)
    main(args)



