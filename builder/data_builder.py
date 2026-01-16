# -*- coding:utf-8 -*-
# author: Xinge
# @file: data_builder.py 

import torch
from dataloader.dataset_semantickitti import get_model_class, collate_fn_BEV
from dataloader.pc_dataset import get_pc_model_class


def _build_single_dataset_and_loader(dataset_config,
                                     dataloader_config,
                                     grid_size,
                                     nusc=None,
                                     is_train=True):
    """内部小工具：根据 dataloader_config 构建一个 dataset + dataloader"""
    data_path = dataloader_config["data_path"]
    imageset = dataloader_config["imageset"]
    return_ref = dataloader_config["return_ref"]
    label_mapping = dataset_config["label_mapping"]

    SemKITTI = get_pc_model_class(dataset_config['pc_dataset_type'])

    base_pt_dataset = SemKITTI(
        data_path,
        imageset=imageset,
        return_ref=return_ref,
        label_mapping=label_mapping,
        nusc=nusc
    )

    if is_train:
        base_dataset = get_model_class(dataset_config['dataset_type'])(
            base_pt_dataset,
            grid_size=grid_size,
            flip_aug=True,
            fixed_volume_space=dataset_config['fixed_volume_space'],
            max_volume_space=dataset_config['max_volume_space'],
            min_volume_space=dataset_config['min_volume_space'],
            ignore_label=dataset_config["ignore_label"],
            rotate_aug=True,
            scale_aug=True,
            transform_aug=True
        )
    else:
        base_dataset = get_model_class(dataset_config['dataset_type'])(
            base_pt_dataset,
            grid_size=grid_size,
            fixed_volume_space=dataset_config['fixed_volume_space'],
            max_volume_space=dataset_config['max_volume_space'],
            min_volume_space=dataset_config['min_volume_space'],
            ignore_label=dataset_config["ignore_label"],
        )

    loader = torch.utils.data.DataLoader(
        dataset=base_dataset,
        batch_size=dataloader_config["batch_size"],
        collate_fn=collate_fn_BEV,
        shuffle=dataloader_config["shuffle"],
        num_workers=dataloader_config["num_workers"]
    )

    return loader


def build(dataset_config,
          train_dataloader_config,
          val_dataloader_config,
          grid_size=[480, 360, 32]):
    """
    当 train_dataloader_config 里没有 'corruption_sets' 时：
        返回 (train_loader, val_loader)   # 兼容原来代码

    当 train_dataloader_config 里有 'corruption_sets'（list）时：
        返回 (train_loaders_dict, val_loader)
        例如：train_loaders_dict = {
            "clean": loader_clean,
            "beam_missing": loader_beam,
            "motion_blur": loader_blur,
        }
    """
    label_mapping = dataset_config["label_mapping"]
    SemKITTI = get_pc_model_class(dataset_config['pc_dataset_type'])

    nusc = None
    if "nusc" in dataset_config['pc_dataset_type']:
        from nuscenes import NuScenes
        nusc = NuScenes(version='v1.0-trainval',
                        dataroot=train_dataloader_config["data_path"],
                        verbose=True)

    # ---------- 构建 val loader（单域，和原来一样） ----------
    val_dataset_loader = _build_single_dataset_and_loader(
        dataset_config,
        val_dataloader_config,
        grid_size,
        nusc=nusc,
        is_train=False
    )

    # ---------- 情况 1：没有 corruption_sets，保持原行为 ----------
    if "corruption_sets" not in train_dataloader_config:
        train_dataset_loader = _build_single_dataset_and_loader(
            dataset_config,
            train_dataloader_config,
            grid_size,
            nusc=nusc,
            is_train=True
        )
        return train_dataset_loader, val_dataset_loader

    # ---------- 情况 2：有多个 domain，需要多个 train loader ----------
    # 1) 先建 clean loader（主域）
    train_loaders = {}
    train_loaders["clean"] = _build_single_dataset_and_loader(
        dataset_config,
        train_dataloader_config,
        grid_size,
        nusc=nusc,
        is_train=True
    )

    # 2) 再按 corruption_sets 构建其它域的 loader
    #    corruption_sets 是一个 list，每个元素都是和 train_dataloader_config 类似的 dict
    for corr_cfg in train_dataloader_config["corruption_sets"]:
        name = corr_cfg["name"]          # e.g. "beam_missing", "motion_blur"
        train_loaders[name] = _build_single_dataset_and_loader(
            dataset_config,
            corr_cfg,
            grid_size,
            nusc=nusc,
            is_train=True
        )

    return train_loaders, val_dataset_loader
