# -*- coding:utf-8 -*-
# author: Ptzu
# @file: demo_folder.py

import os
import time
import argparse
import sys
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
import yaml

from utils.metric_util import per_class_iu, fast_hist_crop
from dataloader.pc_dataset import get_SemKITTI_label_name
from builder import data_builder, model_builder, loss_builder
from config.config import load_config_data
from dataloader.dataset_semantickitti import get_model_class, collate_fn_BEV
from dataloader.pc_dataset import get_pc_model_class

from utils.load_save_util import load_checkpoint

import warnings

warnings.filterwarnings("ignore")


def build_dataset(dataset_config,
                  data_dir,
                  grid_size=[480, 360, 32],
                  demo_label_dir=None):

    if demo_label_dir == '':
        imageset = "demo"
    else:
        imageset = "val"
    label_mapping = dataset_config["label_mapping"]

    SemKITTI_demo = get_pc_model_class('SemKITTI_demo')

    demo_pt_dataset = SemKITTI_demo(data_dir, imageset=imageset,
                              return_ref=True, label_mapping=label_mapping, demo_label_path=demo_label_dir)

    demo_dataset = get_model_class(dataset_config['dataset_type'])(
        demo_pt_dataset,
        grid_size=grid_size,
        fixed_volume_space=dataset_config['fixed_volume_space'],
        max_volume_space=dataset_config['max_volume_space'],
        min_volume_space=dataset_config['min_volume_space'],
        ignore_label=dataset_config["ignore_label"],
    )
    demo_dataset_loader = torch.utils.data.DataLoader(dataset=demo_dataset,
                                                     batch_size=1,
                                                     collate_fn=collate_fn_BEV,
                                                     shuffle=False,
                                                     num_workers=4)

    return demo_dataset_loader

def main(args):
    pytorch_device = torch.device(args.device)
    config_path = args.config_path
    configs = load_config_data(config_path)
    dataset_config = configs['dataset_params']
    data_dir = args.demo_folder
    demo_label_dir = args.demo_label_folder
    save_dir = args.save_folder + "/"
    os.makedirs(save_dir, exist_ok=True)

    demo_batch_size = 1
    model_config = configs['model_params']
    train_hypers = configs['train_params']

    grid_size = model_config['output_shape']
    num_class = model_config['num_class']
    ignore_label = dataset_config['ignore_label']
    model_load_path = train_hypers.get('model_load_path', '')
    model_save_path = train_hypers.get('model_save_path', '')

    SemKITTI_label_name = get_SemKITTI_label_name(dataset_config["label_mapping"])
    unique_label = np.asarray(sorted(list(SemKITTI_label_name.keys())))[1:] - 1
    unique_label_str = [SemKITTI_label_name[x] for x in unique_label + 1]

    # Pick checkpoint for inference/eval.
    # Prefer explicit --ckpt; else prefer model_save_path (fine-tuned/best saved during training);
    # fallback to model_load_path (often a base/pretrained checkpoint).
    ckpt_path = args.ckpt
    if not ckpt_path:
        if model_save_path and os.path.exists(model_save_path):
            ckpt_path = model_save_path
        else:
            ckpt_path = model_load_path

    my_model = model_builder.build(model_config)
    if ckpt_path and os.path.exists(ckpt_path):
        print(f"[demo_folder] Loading checkpoint: {ckpt_path}")
        my_model = load_checkpoint(ckpt_path, my_model)
    else:
        print(f"[demo_folder] WARNING: checkpoint not found, running random-init model. ckpt={ckpt_path}")

    my_model.to(pytorch_device)
    optimizer = optim.Adam(my_model.parameters(), lr=train_hypers["learning_rate"])

    loss_func, lovasz_softmax = loss_builder.build(wce=True, lovasz=True,
                                                   num_class=num_class, ignore_label=ignore_label)

    demo_dataset_loader = build_dataset(dataset_config, data_dir, grid_size=grid_size, demo_label_dir=demo_label_dir)
    # For SemanticKITTI-style outputs, keep prediction filenames aligned to input stems when possible.
    pt_ds = getattr(getattr(demo_dataset_loader, 'dataset', None), 'point_cloud_dataset', None)
    with open(dataset_config["label_mapping"], 'r') as stream:
        semkittiyaml = yaml.safe_load(stream)
    inv_learning_map = semkittiyaml['learning_map_inv']
    learning_map = semkittiyaml['learning_map']

    # Dense inverse map: train_id -> raw semantic label (0-255)
    # (SemanticKITTI label files store uint32, with semantic in low 16 bits)
    max_train_id = int(max(inv_learning_map.keys()))
    inv_map_array = np.full(max_train_id + 1, 255, dtype=np.uint32)
    for k, v in inv_learning_map.items():
        inv_map_array[int(k)] = np.uint32(v)

    # Raw label IDs we care about for raw-space IoU (exclude 255 ignore)
    raw_eval_ids = sorted({int(v) for v in inv_learning_map.values()} - {255})
    raw_eval_ids = np.asarray(raw_eval_ids, dtype=np.int64)
    raw_eval_names = [semkittiyaml['labels'].get(int(i), str(int(i))) for i in raw_eval_ids]

    my_model.eval()
    hist_list = []
    hist_raw_list = []
    demo_loss_list = []
    with torch.no_grad():
        for i_iter_demo, (_, demo_vox_label, demo_grid, demo_pt_labs, demo_pt_fea, *rest) in enumerate(
                demo_dataset_loader):
            demo_pt_fea_ten = [torch.from_numpy(i).type(torch.FloatTensor).to(pytorch_device) for i in
                              demo_pt_fea]
            demo_grid_ten = [torch.from_numpy(i).to(pytorch_device) for i in demo_grid]
            demo_label_tensor = demo_vox_label.type(torch.LongTensor).to(pytorch_device)

            predict_labels = my_model(demo_pt_fea_ten, demo_grid_ten, demo_batch_size)
            loss = lovasz_softmax(torch.nn.functional.softmax(predict_labels).detach(), demo_label_tensor,
                                  ignore=0) + loss_func(predict_labels.detach(), demo_label_tensor)
            predict_labels = torch.argmax(predict_labels, dim=1)
            predict_labels = predict_labels.cpu().detach().numpy()
            for count, i_demo_grid in enumerate(demo_grid):
                # For IoU inside this script, the dataset already returns GT in train-id space (uint8/uint16).
                # Use train-id GT directly to avoid double-mapping bugs.
                gt_train = demo_pt_labs[count].astype(np.int32)
                pred_train = predict_labels[count, demo_grid[count][:, 0], demo_grid[count][:, 1], demo_grid[count][:, 2]].astype(np.int32)
                hist_list.append(fast_hist_crop(pred_train, gt_train, unique_label))

                # Also compute raw-space labels (0-255) for sanity + optional raw-space IoU
                # Clamp out-of-range train IDs to 0 (-> 255 ignore) before indexing
                pred_train_safe = np.where((pred_train >= 0) & (pred_train <= max_train_id), pred_train, 0).astype(np.int64)
                gt_train_safe = np.where((gt_train >= 0) & (gt_train <= max_train_id), gt_train, 0).astype(np.int64)
                pred_raw = inv_map_array[pred_train_safe]
                gt_raw = inv_map_array[gt_train_safe]

                # Raw-space confusion (0-255), cropped to eval IDs (exclude 255)
                from utils.metric_util import fast_hist
                hist_raw_full = fast_hist(pred_raw.flatten().astype(np.int64),
                                          gt_raw.flatten().astype(np.int64),
                                          256)
                hist_raw_list.append(hist_raw_full[np.ix_(raw_eval_ids, raw_eval_ids)])

                # hist_list.append(fast_hist_crop(predict_labels[
                #                                     count, demo_grid[count][:, 0], demo_grid[count][:, 1],
                #                                     demo_grid[count][:, 2]], demo_pt_labs[count],
                #                                 unique_label))
                inv_labels = pred_raw.astype(np.uint32)

                stem = None
                if pt_ds is not None and hasattr(pt_ds, 'im_idx'):
                    global_idx = i_iter_demo * demo_batch_size + count
                    if 0 <= global_idx < len(pt_ds.im_idx):
                        stem = os.path.splitext(os.path.basename(pt_ds.im_idx[global_idx]))[0].zfill(8)
                if stem is None:
                    stem = str(i_iter_demo).zfill(8)

                outputPath = os.path.join(save_dir, f"{stem}.label")
                inv_labels.tofile(outputPath)
                print("save " + outputPath)
            demo_loss_list.append(loss.detach().cpu().numpy())

    if demo_label_dir != '':
        # --- Train-id space mIoU (this is what training uses) ---
        hist = sum(hist_list)
        iou = per_class_iu(hist)

        gt_per_class = hist.sum(axis=1)
        valid_mask = gt_per_class > 0
        val_miou = float(np.mean(iou[valid_mask])) * 100.0 if valid_mask.any() else float('nan')

        print('Validation per class iou (only GT-present classes contribute to mIoU):')
        for class_name, class_iou, gt_cnt in zip(unique_label_str, iou, gt_per_class):
            if gt_cnt == 0:
                print(f'{class_name:>20s} :  N/A   (GT=0)')
            else:
                print(f'{class_name:>20s} : {class_iou * 100:6.2f}% (GT={int(gt_cnt)})')
        print(f'Val mIoU (GT-present only) = {val_miou:.3f}')

        # --- Raw 0-255 space mIoU (after mapping both GT/pred back) ---
        # This should be consistent with train-id mIoU if mapping is 1-to-1.
        hist_raw = sum(hist_raw_list)
        iou_raw = per_class_iu(hist_raw)
        raw_miou = float(np.nanmean(iou_raw)) * 100.0
        print('Raw-label mIoU (0-255 space, eval IDs only) is %.3f' % raw_miou)

        del demo_vox_label, demo_grid, demo_pt_fea, demo_grid_ten

        print('Current val miou is %.3f' % (val_miou))
        print('Current val loss is %.3f' % (np.mean(demo_loss_list)))

if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-y', '--config_path', default='config/dso.yaml')
    parser.add_argument('--demo-folder', type=str, default='', help='path to the folder containing demo lidar scans', required=True)
    parser.add_argument('--save-folder', type=str, default='', help='path to save your result', required=True)
    parser.add_argument('--demo-label-folder', type=str, default='', help='path to the folder containing demo labels')
    parser.add_argument('--ckpt', type=str, default='', help='checkpoint path to load (overrides config)')
    parser.add_argument('--device', type=str, default='cuda:0', help='device for inference/eval, e.g. cuda:0')
    args = parser.parse_args()

    print(' '.join(sys.argv))
    print(args)
    main(args)


    # python demo_folder.py --demo-folder ./sequences/11/velodyne --save-folder ./sequences/11/predictions --demo-label-folder ./sequences/11/labels
    # python demo_folder.py -y config/dso.yaml --demo-folder ./sequences/10/velodyne --demo-label-folder ./sequences/10/labels --save-folder ./sequences/10/predictions --ckpt ./model_save_dir/dso_semanticKITTI_1.pt --device cuda:1