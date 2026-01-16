# -*- coding:utf-8 -*-
# author: Ptzu (modified for MTD confidence data collection)
# @file: demo_folder_collect_conf.py
# dataloader - forward pass (for each child) - per-scan metric & conf features - save JSON

import os
import time
import argparse
import sys
import numpy as np
import torch
from tqdm import tqdm
import yaml
import json  # <-- NEW: for saving records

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


def extract_conf_features_from_logits(logits, vox_labels, ignore_label):
    """
    logits: [B, C, Dz, Hy, Wz]
    vox_labels: [B, Dz, Hy, Wz] (LongTensor)
    ignore_label: int

    We flatten to [B, C, Nvox], then compute mean/std of:
      - max_prob
      - entropy
      - top2 margin
    over valid voxels (label != ignore_label).

    returns feats: [B, 6]
    """
    B, C, Dz, Hy, Wz = logits.shape
    device = logits.device

    # flatten
    logits_flat = logits.view(B, C, -1)           # [B, C, N]
    probs_flat = torch.softmax(logits_flat, dim=1)  # [B, C, N]

    max_prob, _ = probs_flat.max(dim=1)           # [B, N]
    entropy = -(probs_flat * (probs_flat + 1e-12).log()).sum(dim=1)  # [B, N]
    top2, _ = probs_flat.topk(2, dim=1)
    margin = top2[:, 0, :] - top2[:, 1, :]        # [B, N]

    vox_labels_flat = vox_labels.view(B, -1)      # [B, N]
    valid_mask = (vox_labels_flat != ignore_label)  # [B, N]
    mask_float = valid_mask.float()
    denom = mask_float.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B,1]

    def masked_mean(x):
        return (x * mask_float).sum(dim=1, keepdim=True) / denom

    def masked_std(x):
        mean = masked_mean(x)
        var = (mask_float * (x - mean) ** 2).sum(dim=1, keepdim=True) / denom
        return torch.sqrt(var + 1e-6)

    f_max_mean = masked_mean(max_prob)       # [B,1]
    f_max_std  = masked_std(max_prob)        # [B,1]
    f_ent_mean = masked_mean(entropy)        # [B,1]
    f_ent_std  = masked_std(entropy)         # [B,1]
    f_margin_mean = masked_mean(margin)      # [B,1]
    f_margin_std  = masked_std(margin)       # [B,1]

    feats = torch.cat(
        [f_max_mean, f_max_std,
         f_ent_mean, f_ent_std,
         f_margin_mean, f_margin_std],
        dim=1
    )  # [B, 6]

    return feats  # [B, 6]


def main(args):
    pytorch_device = torch.device('cuda:0')
    config_path = args.config_path
    configs = load_config_data(config_path)
    dataset_config = configs['dataset_params']
    data_dir = args.demo_folder
    demo_label_dir = args.demo_label_folder

    # where to save json
    save_dir = os.path.abspath(args.save_folder)
    os.makedirs(save_dir, exist_ok=True)
    json_output_path = os.path.join(save_dir, "mtd_conf_data_semantickitti.json")

    demo_batch_size = 1
    model_config = configs['model_params']
    train_hypers = configs['train_params']

    grid_size = model_config['output_shape']
    num_class = model_config['num_class']
    ignore_label = dataset_config['ignore_label']
    # model_load_path = train_hypers['model_load_path']

    SemKITTI_label_name = get_SemKITTI_label_name(dataset_config["label_mapping"])
    unique_label = np.asarray(sorted(list(SemKITTI_label_name.keys())))[1:] - 1
    unique_label_str = [SemKITTI_label_name[x] for x in unique_label + 1]

    # ----- build base cylinder model ctor -----
    def build_cylinder_model():
        model = model_builder.build(model_config)
        return model

    # ---- child checkpoints (experts) ----
    ckpt_paths = [
        "./mtd_child_create_folder/mtd_children_0.3/child_0001.pt",
        "./mtd_child_create_folder/mtd_children_0.3/child_0002.pt",
        "./mtd_child_create_folder/mtd_children_0.3/child_0003.pt",
        "./mtd_child_create_folder/mtd_children_0.3/child_0004.pt",
    ]
    num_children = len(ckpt_paths)

    # ==== NEW: load each child model as an independent expert ====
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

    # build dataloader (val split)
    demo_dataset_loader = build_dataset(
        dataset_config,
        data_dir,
        grid_size=grid_size,
        demo_label_dir=demo_label_dir
    )
    with open(dataset_config["label_mapping"], 'r') as stream:
        semkittiyaml = yaml.safe_load(stream)
    inv_learning_map = semkittiyaml['learning_map_inv']

    # ============== MAIN LOOP: run each child, collect (feat, metric) ==============
    records = []        # all JSON records
    global_sample_id = 0

    with torch.no_grad():
        for i_iter_demo, (_, demo_vox_label, demo_grid, demo_pt_labs, demo_pt_fea) in enumerate(
                tqdm(demo_dataset_loader, desc="Collecting MTD confidence data")):

            # to device
            demo_pt_fea_ten = [
                torch.from_numpy(i).type(torch.FloatTensor).to(pytorch_device)
                for i in demo_pt_fea
            ]
            demo_grid_ten = [
                torch.from_numpy(i).to(pytorch_device)
                for i in demo_grid
            ]
            demo_vox_label = demo_vox_label.type(torch.LongTensor).to(pytorch_device)  # [B, Dz,Hy,Wz]

            B = demo_vox_label.shape[0]
            assert B == 1, "current script assumes batch_size=1"

            # ground truth point labels (as numpy) for metric
            # demo_pt_labs: list of length B, each is [N_points] np.array
            # demo_grid: list of length B, each is [N_points, 3] voxel indices

            # ---------- loop over each child expert ----------
            for child_idx, child_model in enumerate(child_models):
                # forward
                start_time = time.time()
                logits = child_model(demo_pt_fea_ten, demo_grid_ten, demo_batch_size)
                elapsed = time.time() - start_time

                # logits: [B, C, Dz,Hy,Wz]
                # 1) extract confidence features from logits + voxel labels
                feats = extract_conf_features_from_logits(
                    logits, demo_vox_label, ignore_label=ignore_label
                )  # [B, 6]
                feats_np = feats.cpu().numpy()  # [1, 6]

                # 2) compute per-scan mIoU (sample metric) for this expert on this scan
                predict_labels = torch.argmax(logits, dim=1)  # [B, Dz,Hy,Wz]
                predict_labels = predict_labels.cpu().numpy()

                # for each sample in batch (here B=1)
                for b in range(B):
                    # voxel grid → point-wise prediction using demo_grid
                    i_demo_grid = demo_grid[b]              # [N_points, 3] numpy
                    pred_point = predict_labels[
                        b,
                        i_demo_grid[:, 0],
                        i_demo_grid[:, 1],
                        i_demo_grid[:, 2],
                    ]
                    gt_point = demo_pt_labs[b]              # [N_points] numpy

                    hist = fast_hist_crop(pred_point, gt_point, unique_label)
                    iou_per_class = per_class_iu(hist)      # numpy [n_classes]
                    miou = float(np.nanmean(iou_per_class)) # scalar

                    record = {
                        "sample_id": int(global_sample_id + b),
                        "expert": f"child_{child_idx+1}",
                        "feat": feats_np[b].tolist(),
                        "metric": miou,
                        "infer_time_s": float(elapsed)
                    }
                    records.append(record)

            global_sample_id += B

    # ==================== save all records to JSON ====================
    with open(json_output_path, "w") as f:
        json.dump(records, f)
    print(f"\nSaved {len(records)} records to: {json_output_path}\n")


if __name__ == '__main__':
    # Settings
    parser = argparse.ArgumentParser(description='Collect MTD confidence data on val split')
    parser.add_argument('-y', '--config_path', default='config/semantickitti.yaml')
    parser.add_argument('--demo-folder', type=str, default='', help='path to the folder containing lidar scans', required=True)
    parser.add_argument('--save-folder', type=str, default='', help='path to save your json', required=True)
    parser.add_argument('--demo-label-folder', type=str, default='', help='path to the folder containing labels')
    args = parser.parse_args()

    print(' '.join(sys.argv))
    print(args)
    main(args)
