# -*- coding:utf-8 -*-
# author: Xinge
# @file: train_cylinder_asym.py


import os
import time
import argparse
import sys
import numpy as np
import torch
import torch.optim as optim
# dist管理进程间通信
import torch.distributed as dist
# DDP 自动同步梯度
from torch.nn.parallel import DistributedDataParallel as DDP
# 负责切分数据集
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from utils.metric_util import per_class_iu, fast_hist_crop
from dataloader.pc_dataset import get_SemKITTI_label_name
from builder import model_builder, loss_builder
from config.config import load_config_data

from utils.load_save_util import load_checkpoint

import warnings

from builder import data_builder_original

warnings.filterwarnings("ignore")


def main(args):

    # previous single GPU code
    # pytorch_device = torch.device('cuda:0')

    # 初始化分布式进程组
    # ===============================================================
    # (1) Initialize distributed communication (NCCL for NVIDIA GPUs)
    # ===============================================================
    dist.init_process_group(backend='nccl')
    # dist.init_process_group(backend='gloo', init_method='env://')

    # 确认没哥进程使用哪个GPU设备
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    pytorch_device = torch.device(f'cuda:{local_rank}')

    
    


    config_path = args.config_path

    configs = load_config_data(config_path)

    dataset_config = configs['dataset_params']
    train_dataloader_config = configs['train_data_loader']
    val_dataloader_config = configs['val_data_loader']

    val_batch_size = val_dataloader_config['batch_size']
    train_batch_size = train_dataloader_config['batch_size']

    model_config = configs['model_params']
    train_hypers = configs['train_params']

    grid_size = model_config['output_shape']
    num_class = model_config['num_class']
    ignore_label = dataset_config['ignore_label']

    model_load_path = train_hypers['model_load_path']
    model_save_path = train_hypers['model_save_path']

    SemKITTI_label_name = get_SemKITTI_label_name(dataset_config["label_mapping"])
    unique_label = np.asarray(sorted(list(SemKITTI_label_name.keys())))[1:] - 1
    unique_label_str = [SemKITTI_label_name[x] for x in unique_label + 1]

    # my_model = model_builder.build(model_config)
    # if os.path.exists(model_load_path):
    #     my_model = load_checkpoint(model_load_path, my_model)

    # my_model.to(pytorch_device)
    # optimizer = optim.Adam(my_model.parameters(), lr=train_hypers["learning_rate"])
    my_model = model_builder.build(model_config)
    if os.path.exists(model_load_path):
        my_model = load_checkpoint(model_load_path, my_model)
    
    # 模型并行化
    my_model.to(pytorch_device)
    # DDP() 是让所有 GPU 共享参数并在每次 backward() 后自动同步梯度。
    # find_unused_parameters=True 避免因网络里某些分支没参与反传而报错
    my_model = DDP(my_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)  # 🟩 新增
    optimizer = optim.Adam(my_model.parameters(), lr=train_hypers["learning_rate"])


    loss_func, lovasz_softmax = loss_builder.build(wce=True, lovasz=True,
                                                   num_class=num_class, ignore_label=ignore_label)
# # -------DataLoader 分布式化
#     train_dataset_loader, val_dataset_loader = data_builder.build(dataset_config,
#                                                                   train_dataloader_config,
#                                                                   val_dataloader_config,
#                                                                   grid_size=grid_size)
   
#     # === 取出 dataset 与 collate_fn，用于重建 DataLoader ===
#     train_dataset = train_dataset_loader.dataset
#     val_dataset   = val_dataset_loader.dataset
#     train_collate = getattr(train_dataset_loader, 'collate_fn', None)
#     val_collate   = getattr(val_dataset_loader, 'collate_fn', None)

#     # 取配置里的 num_workers（DataLoader 对象本身拿不到）
#     from torch.utils.data import DataLoader
#     train_workers = train_dataloader_config.get('num_workers', 4)
#     val_workers   = val_dataloader_config.get('num_workers', 4)

#     # === 分布式采样器（训练）；验证保留单机但只在 rank0 上跑 ===
# #     DistributedSampler 自动将数据集切成 4 份，每张 GPU 各训练一部分。
# # shuffle=True 保证每个 epoch 打乱不同切片。
# # 验证集用单 GPU（rank0）执行即可。
#     train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=False)

#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=train_batch_size,
#         sampler=train_sampler,              # 分布式采样
#         num_workers=train_workers,
#         collate_fn=train_collate,
#         pin_memory=True,
#         drop_last=False
#     )

#     # 验证：为了汇总与简单性，只在 rank0 上用单机 DataLoader 跑完全集
#     val_loader = DataLoader(
#         val_dataset,
#         batch_size=val_batch_size,
#         shuffle=False,
#         num_workers=val_workers,
#         collate_fn=val_collate,
#         pin_memory=True,
#         drop_last=False
#     )
        # -------DataLoader 分布式化（支持“单域 / 多域”两种情况）-------
    train_dataset_loader, val_dataset_loader = data_builder_original.build(
        dataset_config, train_dataloader_config, val_dataloader_config, grid_size=grid_size)

    from torch.utils.data import DataLoader

    # === 把 YAML 里的 FV 参数“注入”到 dataset 实例（训练启用，验证关闭） ===
    def _apply_fv_flags(ds, is_train: bool):
        for k, v in {
            'fv_enable':   dataset_config.get('fv_enable', False) and (is_train or not dataset_config.get('fv_train_only', True)),
            'fv_gamma':     float(dataset_config.get('fv_gamma', 0.03)),
            'fv_prob':      float(dataset_config.get('fv_prob', 1.0)),
            'fv_per_axis':  bool(dataset_config.get('fv_per_axis', True)),
            'fv_train_only':bool(dataset_config.get('fv_train_only', True)),
        }.items():
            if hasattr(ds, k):
                setattr(ds, k, v)

    # ============ 先处理验证集（始终是单域） ============
    val_dataset = val_dataset_loader.dataset
    val_collate = getattr(val_dataset_loader, 'collate_fn', None)
    _apply_fv_flags(val_dataset, is_train=False)

    val_workers   = val_dataloader_config.get('num_workers', 4)
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=val_workers,
        collate_fn=val_collate,
        pin_memory=True,
        drop_last=False
    )

    # ============ 再处理训练集：区分“单域 / 多域” ============
    train_workers = train_dataloader_config.get('num_workers', 4)

    # 单域情况：data_builder 返回的是一个 DataLoader（保持原行为）
    if not isinstance(train_dataset_loader, dict):
        # ---- 原单域逻辑保留在这里 ----
        train_dataset = train_dataset_loader.dataset
        train_collate = getattr(train_dataset_loader, 'collate_fn', None)
        _apply_fv_flags(train_dataset, is_train=True)

        train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=False)
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            sampler=train_sampler,
            num_workers=train_workers,
            collate_fn=train_collate,
            pin_memory=True,
            drop_last=False
        )

        # 为了后面统一接口，构造“伪多域结构”：只有一个域 'clean'
        train_loaders = {"clean": train_loader}
        train_samplers = {"clean": train_sampler}
        multi_domain = False

    else:
        # 多域情况：data_builder 返回的是一个 dict，例如：
        # {"clean": loader_clean, "beam_missing": loader_beam, "motion_blur": loader_blur}
        multi_domain = True
        train_loaders = {}
        train_samplers = {}

        for name, loader in train_dataset_loader.items():
            ds = loader.dataset
            collate = getattr(loader, 'collate_fn', None)
            _apply_fv_flags(ds, is_train=True)

            sampler = DistributedSampler(ds, shuffle=True, drop_last=False)
            new_loader = DataLoader(
                ds,
                batch_size=train_batch_size,   # 每个域各自的 batch_size（例如 2）
                sampler=sampler,
                num_workers=train_workers,
                collate_fn=collate,
                pin_memory=True,
                drop_last=False
            )
            train_loaders[name] = new_loader
            train_samplers[name] = sampler

    # 注意：后面训练循环中我们统一使用 train_loaders / train_samplers；
    # 单域时 multi_domain=False，只会用到 'clean' 那一个。




    # training
    epoch = 0
    best_val_miou = 0
    my_model.train()
    global_iter = 0
    check_iter = train_hypers['eval_every_n_steps']

    while epoch < train_hypers['max_num_epochs']:
        # train_sampler.set_epoch(epoch)  # 🟩 新增
        for s in train_samplers.values():
            s.set_epoch(epoch)

        loss_list = []


        # pbar = tqdm(total=len(train_loader)) if local_rank == 0 else None

        if local_rank == 0:
            if len(train_loaders) == 1:
                total_iter = len(next(iter(train_loaders.values())))
            else:
                total_iter = min(len(l) for l in train_loaders.values())
            pbar = tqdm(total=total_iter)
        else:
            pbar = None
        time.sleep(10)
        # lr_scheduler.step(epoch)
        # for i_iter, (_, train_vox_label, train_grid, _, train_pt_fea) in enumerate(train_dataset_loader):
        # for i_iter, (_, train_vox_label, train_grid, _, train_pt_fea) in enumerate(train_loader):
        #     if (global_iter % check_iter == 0) and (epoch >= 1) and (local_rank == 0):  # 只在 rank0 验证与保存
        #         my_model.eval()
        #         hist_list = []
        #         val_loss_list = []
        #         with torch.no_grad():
        #             for i_iter_val, (_, val_vox_label, val_grid, val_pt_labs, val_pt_fea) in enumerate(val_loader):
        #                 val_pt_fea_ten = [torch.from_numpy(i).float().to(pytorch_device) for i in val_pt_fea]
        #                 val_grid_ten   = [torch.from_numpy(i).to(pytorch_device) for i in val_grid]
        #                 val_label_tensor = val_vox_label.long().to(pytorch_device)
        #                 val_batch_size = val_vox_label.shape[0]
        #                 predict_labels = my_model(val_pt_fea_ten, val_grid_ten, val_batch_size)
        #                 loss = lovasz_softmax(torch.nn.functional.softmax(predict_labels).detach(), val_label_tensor, ignore=0) \
        #                     + loss_func(predict_labels.detach(), val_label_tensor)
        #                 predict_labels = torch.argmax(predict_labels, dim=1).cpu().numpy()
        #                 for count, _ in enumerate(val_grid):
        #                     hist_list.append(fast_hist_crop(
        #                         predict_labels[count, val_grid[count][:, 0], val_grid[count][:, 1], val_grid[count][:, 2]],
        #                         val_pt_labs[count], unique_label))
        #                 val_loss_list.append(loss.detach().cpu().numpy())
        #         my_model.train()
        #         iou = per_class_iu(sum(hist_list))
        #         print('Validation per class iou: ')
        #         for class_name, class_iou in zip(unique_label_str, iou):
        #             print('%s : %.2f%%' % (class_name, class_iou * 100))
        #         val_miou = np.nanmean(iou) * 100

        #         # 重要：DDP 包了一层 module
        #         # This is reposible for saving the model checkpoint.
        #         if best_val_miou < val_miou:
        #             best_val_miou = val_miou
        #             torch.save(my_model.module.state_dict(), model_save_path)  # 修改：module.state_dict()
        #             print('Best model updated and saved.')

        #         print('Current val miou is %.3f while the best val miou is %.3f' % (val_miou, best_val_miou))
        #         print('Current val loss is %.3f' % (np.mean(val_loss_list)))

        loaders_list = list(train_loaders.values())
        names_list   = list(train_loaders.keys())

        for i_iter, batches in enumerate(zip(*loaders_list)):
            # batches 是一个 tuple，长度 = 域数
            # 每个元素形如：(_, vox_label, grid, _, pt_fea)

            # === 1) 把来自不同域的 batch 拼接成一个“大 batch” ===
            vox_label_list = []
            grid_list = []
            pt_fea_list = []

            for b_idx, batch in enumerate(batches):
                _, vox_label, grid, _, pt_fea = batch

                vox_label_list.append(vox_label)   # numpy [B_dom, ...]
                grid_list.extend(grid)             # list 拼在一起
                pt_fea_list.extend(pt_fea)         # list 拼在一起

            # 沿 batch 维度拼接标签：最终 [B_total, ...]
            train_vox_label = np.concatenate(vox_label_list, axis=0)
            train_grid = grid_list
            train_pt_fea = pt_fea_list

            # === 2) 后面部分与原先完全一致，只是变量来自“大 batch” ===
            if (global_iter % check_iter == 0) and (epoch >= 1) and (local_rank == 0):
                my_model.eval()
                hist_list = []
                val_loss_list = []
                with torch.no_grad():
                    for i_iter_val, (_, val_vox_label, val_grid, val_pt_labs, val_pt_fea) in enumerate(val_loader):
                        val_pt_fea_ten = [torch.from_numpy(i).float().to(pytorch_device) for i in val_pt_fea]
                        val_grid_ten   = [torch.from_numpy(i).to(pytorch_device) for i in val_grid]
                        val_label_tensor = val_vox_label.long().to(pytorch_device)
                        val_batch_size = val_vox_label.shape[0]
                        predict_labels = my_model(val_pt_fea_ten, val_grid_ten, val_batch_size)
                        loss = lovasz_softmax(torch.nn.functional.softmax(predict_labels).detach(), val_label_tensor, ignore=0) \
                            + loss_func(predict_labels.detach(), val_label_tensor)
                        predict_labels = torch.argmax(predict_labels, dim=1).cpu().numpy()
                        for count, _ in enumerate(val_grid):
                            hist_list.append(fast_hist_crop(
                                predict_labels[count, val_grid[count][:, 0], val_grid[count][:, 1], val_grid[count][:, 2]],
                                val_pt_labs[count], unique_label))
                        val_loss_list.append(loss.detach().cpu().numpy())
                my_model.train()
                iou = per_class_iu(sum(hist_list))
                print('Validation per class iou: ')
                for class_name, class_iou in zip(unique_label_str, iou):
                    print('%s : %.2f%%' % (class_name, class_iou * 100))
                val_miou = np.nanmean(iou) * 100
                if best_val_miou < val_miou:
                    best_val_miou = val_miou
                    torch.save(my_model.module.state_dict(), model_save_path)
                    print('Best model updated and saved.')
                print('Current val miou is %.3f while the best val miou is %.3f' % (val_miou, best_val_miou))
                print('Current val loss is %.3f' % (np.mean(val_loss_list)))




            train_pt_fea_ten = [torch.from_numpy(i).type(torch.FloatTensor).to(pytorch_device) for i in train_pt_fea]
            train_vox_ten    = [torch.from_numpy(i).to(pytorch_device) for i in train_grid]
            point_label_tensor = train_vox_label.astype(np.int64)
            point_label_tensor = torch.from_numpy(point_label_tensor).to(pytorch_device)

            train_batch_size = train_vox_label.shape[0]

            outputs = my_model(train_pt_fea_ten, train_vox_ten, train_batch_size)
            loss = lovasz_softmax(torch.nn.functional.softmax(outputs), point_label_tensor, ignore=0) \
                   + loss_func(outputs, point_label_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())

            if local_rank == 0 and global_iter % 1000 == 0:
                if len(loss_list) > 0:
                    print('epoch %d iter %5d, loss: %.3f\n' %
                          (epoch, i_iter, np.mean(loss_list)))
                else:
                    print('loss error')

            # optimizer.zero_grad()
            if pbar:
                pbar.update(1)
            global_iter += 1

            if global_iter % check_iter == 0:
                if len(loss_list) > 0:
                    print('epoch %d iter %5d, loss: %.3f\n' %
                          (epoch, i_iter, np.mean(loss_list)))
                else:
                    print('loss error')
        if pbar: pbar.close()
        epoch += 1
            # loss.backward()
        #         optimizer.step()
        #         optimizer.zero_grad()
        #         loss_list.append(loss.item())

        #         global_iter += 1
        #         if local_rank == 0 and global_iter % 1000 == 0:
        #             print(f'epoch {epoch} iter {i_iter}, loss: {np.mean(loss_list):.3f}')
        #         if pbar:
        #             pbar.update(1)

        # if pbar:
        #     pbar.close()
        # epoch += 1


        # clean up
    dist.destroy_process_group()


if __name__ == '__main__':
    # Argument parsing & config loading
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-y', '--config_path', default='config/semantickitti.yaml')
    args = parser.parse_args()

    print(' '.join(sys.argv))
    print(args)
    main(args)
