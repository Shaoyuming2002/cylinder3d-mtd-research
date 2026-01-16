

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
from tqdm import tqdm

from utils.metric_util import per_class_iu, fast_hist_crop
from dataloader.pc_dataset import get_nuScenes_label_name
from builder import model_builder, loss_builder
from config.config import load_config_data

from utils.load_save_util import load_checkpoint, load_checkpoint_1b1

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import warnings

from builder import data_builder_original

warnings.filterwarnings("ignore")





def main(args):
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    pytorch_device = torch.device('cuda', local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()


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

    SemKITTI_label_name = get_nuScenes_label_name(dataset_config["label_mapping"])
    unique_label = np.asarray(sorted(list(SemKITTI_label_name.keys())))[1:] - 1
    unique_label_str = [SemKITTI_label_name[x] for x in unique_label + 1]

    my_model = model_builder.build(model_config)
    if os.path.exists(model_load_path):
        my_model = load_checkpoint_1b1(model_load_path, my_model)

    my_model.to(pytorch_device)
    my_model = DDP(my_model, device_ids=[local_rank], output_device=local_rank)
    optimizer = optim.Adam(my_model.parameters(), lr=train_hypers["learning_rate"])

    loss_func, lovasz_softmax = loss_builder.build(wce=True, lovasz=True,
                                                   num_class=num_class, ignore_label=ignore_label)

    train_dataset_loader, val_dataset_loader = data_builder_original.build(dataset_config,
                                                                  train_dataloader_config,
                                                                  val_dataloader_config,
                                                                  grid_size=grid_size)
    train_dataset = train_dataset_loader.dataset
    val_dataset = val_dataset_loader.dataset
     # === 把 YAML 里的 FV 参数“注入”到 dataset 实例（训练启用，验证关闭） ===
    def _apply_fv_flags(ds, is_train: bool):
        # 数据集可能是 cylinder_dataset 或 voxel_dataset；有些 wrapper 没这些属性，先判断
        for k, v in {
            'fv_enable':   dataset_config.get('fv_enable', False) and (is_train or not dataset_config.get('fv_train_only', True)),
            'fv_gamma':     float(dataset_config.get('fv_gamma', 0.03)),
            'fv_prob':      float(dataset_config.get('fv_prob', 1.0)),
            'fv_per_axis':  bool(dataset_config.get('fv_per_axis', True)),
            'fv_train_only':bool(dataset_config.get('fv_train_only', True)),
        }.items():
            if hasattr(ds, k):
                setattr(ds, k, v)
    # 训练集启用 FV，验证集关闭 FV
    _apply_fv_flags(train_dataset, is_train=True)
    _apply_fv_flags(val_dataset,   is_train=False)
    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
    val_sampler = DistributedSampler(val_dataset)
    from torch.utils.data import DataLoader
    train_workers = train_dataloader_config.get('num_workers', 4)
    val_workers = val_dataloader_config.get('num_workers', 4)
    train_collate = train_dataset_loader.collate_fn
    val_collate   = val_dataset_loader.collate_fn

   

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        sampler=train_sampler,              # 分布式采样
        num_workers=train_workers,
        collate_fn=train_collate,
        pin_memory=True,
        drop_last=True
    )
    val_loader = None
    if rank == 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=val_workers,
            collate_fn=val_collate,
            pin_memory=True,
            drop_last=False
        )



    # training
    epoch = 0
    best_val_miou = 0
    my_model.train()
    global_iter = 0
    check_iter = train_hypers['eval_every_n_steps']

    while epoch < train_hypers['max_num_epochs']:
        train_sampler.set_epoch(epoch)
        loss_list = []
        pbar = tqdm(total=len(train_loader))
        time.sleep(10)
        for i_iter, (_, train_vox_label, train_grid, _, train_pt_fea) in enumerate(train_loader):
            if rank == 0:
                do_eval = int((global_iter % check_iter == 0) and (epoch >= 0))
            else:
                do_eval = 0
            flag = torch.tensor([do_eval], device=pytorch_device, dtype=torch.int32)
            dist.broadcast(flag, src=0)

            if flag.item() == 1:
                # All ranks stop training together
            

                my_model.eval()
                if rank == 0:
                    hist_list = []
                    val_loss_list = []
                    with torch.no_grad():
                        for _, val_vox_label, val_grid, val_pt_labs, val_pt_fea in val_loader:
                            val_pt_fea_ten = [torch.from_numpy(i).float().to(pytorch_device) for i in val_pt_fea]
                            val_grid_ten = [torch.from_numpy(i).to(pytorch_device) for i in val_grid]
                            val_label_tensor = val_vox_label.long().to(pytorch_device)
                            cur_bs_val = val_label_tensor.shape[0]

                            predict_logits = my_model(val_pt_fea_ten, val_grid_ten, cur_bs_val)

                            loss_val = lovasz_softmax(torch.nn.functional.softmax(predict_logits, dim=1).detach(),
                                                    val_label_tensor, ignore=0) + \
                                    loss_func(predict_logits.detach(), val_label_tensor)

                            pred = torch.argmax(predict_logits, dim=1).cpu().numpy()

                            for count, _ in enumerate(val_grid):
                                hist_list.append(
                                    fast_hist_crop(
                                        pred[count,
                                            val_grid[count][:, 0],
                                            val_grid[count][:, 1],
                                            val_grid[count][:, 2]],
                                        val_pt_labs[count],
                                        unique_label
                                    )
                                )
                            val_loss_list.append(loss_val.detach().cpu().numpy())

                    iou = per_class_iu(sum(hist_list))
                    print('Validation per class iou: ')
                    for class_name, class_iou in zip(unique_label_str, iou):
                        print('%s : %.2f%%' % (class_name, class_iou * 100))
                    val_miou = np.nanmean(iou) * 100

                    # save model if performance is improved (rank0 only)
                    if best_val_miou < val_miou:
                        best_val_miou = val_miou
                        torch.save(my_model.state_dict(), model_save_path)

                    print('Current val miou is %.3f while the best val miou is %.3f' %
                        (val_miou, best_val_miou))
                    print('Current val loss is %.3f' % (np.mean(val_loss_list)))

                # Make sure rank0 finished printing/saving before others continue
                
                my_model.train()

               

            train_pt_fea_ten = [torch.from_numpy(i).type(torch.FloatTensor).to(pytorch_device) for i in train_pt_fea]
            train_vox_ten = [torch.from_numpy(i).to(pytorch_device) for i in train_grid]
            point_label_tensor = train_vox_label.type(torch.LongTensor).to(pytorch_device)
            cur_bs = point_label_tensor.shape[0]

            # forward + backward + optimize
            # outputs = my_model(train_pt_fea_ten, train_vox_ten, train_batch_size)
            outputs = my_model(train_pt_fea_ten, train_vox_ten, cur_bs)
            loss = lovasz_softmax(torch.nn.functional.softmax(outputs, dim=1), point_label_tensor, ignore=0) + loss_func(
                outputs, point_label_tensor)
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())

            if local_rank == 0 and global_iter % 1000 == 0:
                if len(loss_list) > 0:
                    print('epoch %d iter %5d, loss: %.3f\n' %
                          (epoch, i_iter, np.mean(loss_list)))
                else:
                    print('loss error')

            optimizer.zero_grad()
            pbar.update(1)
            global_iter += 1
            if global_iter % check_iter == 0:
                if len(loss_list) > 0:
                    print('epoch %d iter %5d, loss: %.3f\n' %
                          (epoch, i_iter, np.mean(loss_list)))
                else:
                    print('loss error')
        pbar.close()
        epoch += 1
    dist.destroy_process_group()


if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-y', '--config_path', default='config/nuScenes.yaml')
    args = parser.parse_args()

    print(' '.join(sys.argv))
    print(args)
    main(args)
