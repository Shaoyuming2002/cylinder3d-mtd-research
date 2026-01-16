# -*- coding:utf-8 -*-
# author: Ptzu
# @file: demo_folder.py
# dataloader - forwaard pass - loss & metrics - aggregation - save predictions - final summary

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
from builder import model_builder, loss_builder
from config.config import load_config_data
from dataloader.dataset_semantickitti import get_model_class, collate_fn_BEV
from dataloader.pc_dataset import get_pc_model_class
from MTD.cylinder_scheduler import CylinderMTDScheduler as CylinderScheduler


from utils.load_save_util import load_checkpoint

import warnings

from builder import data_builder_original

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
                                                     num_workers=0)

    return demo_dataset_loader

def run_demo(config_path, demo_folder, save_folder, demo_label_folder=""):
    ...
    pytorch_device = torch.device('cuda:0')
    config_path = config_path
    configs = load_config_data(config_path)
    dataset_config = configs['dataset_params']
    data_dir = demo_folder
    demo_label_dir = demo_label_folder
    # save_dir = args.save_folder + "/"
    save_dir = os.path.abspath(save_folder) 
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

  
    loss_func, lovasz_softmax = loss_builder.build(wce=True, lovasz=True,
                                                   num_class=num_class, ignore_label=ignore_label)
    def build_cylinder_model():
        model = model_builder.build(model_config)
        return model
    
    ckpt_paths = [
        "./model_save_dir/cylinder3d_mixtraining_ie_cs_0.75.pt",
        "./model_save_dir/cylinder3d_mixtraining_ie_cs_0.75.pt",
        "./model_save_dir/cylinder3d_mixtraining_ie_cs_0.75.pt",
        "./model_save_dir/cylinder3d_mixtraining_ie_cs_0.75.pt",
    
    ]
    
    Key_class_dis = [9, 11, 1, 6]  # e.g. road, sidewalk, car, person
    mtd_scheduler = CylinderScheduler(
        base_model_ctor=build_cylinder_model,
        ckpt_paths=ckpt_paths,
        device=str(pytorch_device),
        key_class_ids=Key_class_dis,
        wg=0.2,
        wk=0.8,
    ).to(pytorch_device)

    mtd_scheduler.eval()



    demo_dataset_loader = build_dataset(dataset_config, data_dir, grid_size=grid_size, demo_label_dir=demo_label_dir)
    with open(dataset_config["label_mapping"], 'r') as stream:
        semkittiyaml = yaml.safe_load(stream)
    inv_learning_map = semkittiyaml['learning_map_inv']


    hist_list = []
    # 计算每个样本的loss，最后取平均值
    demo_loss_list = []
    
    # 定义child数量
    num_children = len(ckpt_paths)
    #初始化统计字典
    child_choose_counts = {i: 0 for i in range(num_children)}   # 每个 child 被选次数
    child_infer_time   = {i: 0.0 for i in range(num_children)}  # 每个 child 累计推理时间（秒）
    child_ci_sum       = {i: 0.0 for i in range(num_children)}  # 每个 child 的 Ci 总和
    child_ci_count     = {i: 0   for i in range(num_children)}  # 每个 child 的 Ci 计数

    with torch.no_grad():
        # Exactly what does each batch from my DataLoader look like?
        # _ : index or dummy info
        # demo_vox_label: [B, D, H, W] tensor
        # demo_grid,voxel indices for each point: list length B, list of [N, 3] tensor,每个点对应一个体素的 xyz 下标
        # demo_pt_fea: list of [N, C] array
        # demo_pt_labs: list of [N] array
        for i_iter_demo, (_, demo_vox_label, demo_grid, demo_pt_labs, demo_pt_fea, ref) in enumerate(
                demo_dataset_loader):
            ref0 = ref[0]  # batch size = 1
            demo_pt_fea_ten = [
                torch.from_numpy(i).type(torch.FloatTensor).to(pytorch_device)
                for i in demo_pt_fea
            ]
            demo_grid_ten = [
                torch.from_numpy(i).to(pytorch_device)
                for i in demo_grid
            ]
            demo_label_tensor = demo_vox_label.type(torch.LongTensor).to(pytorch_device)
            
            start_time = time.time()

            demo_pt_fea_ten = [
                    fea[:, :-1] for fea in demo_pt_fea_ten   # 👈 去掉 sensorId
                ]

            # === 调用 MTD 调度器，内部会跑所有子模型并选 Ci 最高的那个 ===
            # logits: output of the selected child model, shape [B, num_classes, Dz, Hz, Wz]
            logits, best_idx, scores = mtd_scheduler(
                demo_pt_fea_ten,
                demo_grid_ten,
                demo_batch_size,
                return_all=False,
            )
            elapsed = time.time() - start_time

            # best_idx tensor → python int
            if isinstance(best_idx, torch.Tensor):
                best_idx_int = int(best_idx.item())
            else:
                best_idx_int = int(best_idx)

            ci_value = float(scores["Ci"])

            print(
                f"[{i_iter_demo}] choose child {best_idx_int+1}, "
                f"Ci={ci_value:.4f}, time={elapsed*1000:.2f} ms"
            )

            # ------- 累积统计 -------
            child_choose_counts[best_idx_int] += 1
            child_infer_time[best_idx_int] += elapsed
            child_ci_sum[best_idx_int] += ci_value
            child_ci_count[best_idx_int] += 1

            # # ------- log 到 wandb -------
            # wandb.log({
            #     "mtd/frame": i_iter_demo,
            #     "mtd/selected_child": best_idx_int + 1,
            #     "mtd/Ci_selected": ci_value,
            #     "mtd/inference_time_s": elapsed,
            # })

            # 你可以暂时打印一下，看看干净 / 攻击数据下调度行为
            # print(f"[{i_iter_demo}] choose child model {best_idx}, Ci={scores['Ci']:.4f}")

            # === loss 计算仍然用选中模型的 logits ===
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
                 # ================= NEW .ply OUTPUT FOR AISG MTD EVAL ==================
                # semanticLabel: uint8 (0–255) as required by spec
                sem_labels = inv_labels.astype('uint8')
                num_points = sem_labels.shape[0]

                # sensorId: float32, must follow the same point ordering as input
                # 假设 demo_pt_fea[count] 的最后一维存的是 sensorId
                # 如果 sensorId 在别的位置，只需要改下面这一行的索引即可。
                sensor_ids = demo_pt_fea[count][:, -1].astype(np.float32)

                assert sensor_ids.shape[0] == num_points, \
                    "sensor_ids and semantic labels must have the same length"

                # ply_path = os.path.join(save_dir, f"{i_iter_demo:06d}.ply")
                # ref0 = 当前样本的输入文件名 (stem)
                stem = os.path.splitext(os.path.basename(str(ref0)))[0]  # 00000012 or 00000012.bin
                ply_path = os.path.join(save_dir, f"{stem}.ply")


                # 写 PLY header（ASCII），数据部分为 binary_little_endian
                header = (
                    "ply\n"
                    "format binary_little_endian 1.0\n"
                    f"element vertex {num_points}\n"
                    "property float sensorId\n"
                    "property uchar semanticLabel\n"
                    "end_header\n"
                )

                with open(ply_path, "wb") as f:
                    # header
                    f.write(header.encode("ascii"))

                    # interleaved binary data: sensorId (float32 little-endian) + semanticLabel (uint8)
                    ply_struct = np.empty(
                        num_points,
                        dtype=[("sensorId", "<f4"), ("semanticLabel", "u1")]  # <f4 = float32 little-endian
                    )
                    ply_struct["sensorId"] = sensor_ids
                    ply_struct["semanticLabel"] = sem_labels
                    ply_struct.tofile(f)

                print("save " + ply_path)
                # =======================================================================

                # inv_labels = inv_labels.astype("uint32")
                # outputPath = os.path.join(save_dir, f"{i_iter_demo:06d}.label")
                # inv_labels.tofile(outputPath)
                # print("save " + outputPath)

            demo_loss_list.append(loss.detach().cpu().numpy())

            # for count, i_demo_grid in enumerate(demo_grid):
            #     hist_list.append(fast_hist_crop(predict_labels[
            #                                         count, demo_grid[count][:, 0], demo_grid[count][:, 1],
            #                                         demo_grid[count][:, 2]], demo_pt_labs[count],
            #                                     unique_label))
            #     inv_labels = np.vectorize(inv_learning_map.__getitem__)(predict_labels[count, demo_grid[count][:, 0], demo_grid[count][:, 1], demo_grid[count][:, 2]]) 
            #     inv_labels = inv_labels.astype('uint32')
            #     # outputPath = save_dir + str(i_iter_demo).zfill(6) + '.label'
            #     outputPath = os.path.join(save_dir, f"{i_iter_demo:06d}.label")  # 跨平台、免手写斜杠

            #     inv_labels.tofile(outputPath)
            #     print("save " + outputPath)
            # demo_loss_list.append(loss.detach().cpu().numpy())

    if demo_label_dir != '':
        # my_model.train()
        iou = per_class_iu(sum(hist_list))
        print('Validation per class iou: ')
        for class_name, class_iou in zip(unique_label_str, iou):
            print('%s : %.2f%%' % (class_name, class_iou * 100))
        
            # wandb.log({f"demo/iou_{class_name}": class_iou})
        try:
            miou_data = [
                [f"{class_name}", class_iou * 100] for class_name, class_iou in zip(unique_label_str, iou)
            ]
            # table = wandb.Table(data=miou_data, columns=["class", "iou"])
            # bar_plot = wandb.plot.bar(
            #     table,
            #     "class",
            #     "iou",
            #     title="Validation per class IoU (%)"
            # )
            # wandb.log({"demo/val_per_class_iou": bar_plot})
        except Exception as e:
            print("W&B miou bar plot failed:", e)
            
        val_miou = np.nanmean(iou) * 100
        del demo_vox_label, demo_grid, demo_pt_fea, demo_grid_ten
#         wandb.log({
#     "val/mIoU": val_miou * 100,
   
# })


        print('Current val miou is %.3f' %
              (val_miou))
        print('Current val loss is %.3f' %
              (np.mean(demo_loss_list)))
        
        print("\n========================MTD CHILD SUMMARY========================")

        # mtd_log_dict = {}  # 最后一次性 wandb.log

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

            # ----------- 打印 -----------
            print(
                f"Child {human_id}: "
                f"chosen={choose_cnt}, "
                f"avg_Ci={avg_ci:.4f}, "
                f"avg_infer_time={avg_time_ms:.2f} ms"
            )

        #     # ----------- log to W&B -----------
        #     mtd_log_dict[f"child{human_id}/chosen_count"] = choose_cnt
        #     mtd_log_dict[f"child{human_id}/avg_Ci"] = avg_ci
        #     mtd_log_dict[f"child{human_id}/avg_infer_time_ms"] = avg_time_ms

        # # 一次性写入 wandb
        # wandb.log(mtd_log_dict)

        # ---------------------------------------------------------
        # ==========   W&B 柱状图：child 选择次数   ===============
        # ---------------------------------------------------------
        try:
            table_data = [
                [f"Child {i+1}", child_choose_counts[i]] for i in range(num_children)
            ]
            # table = wandb.Table(data=table_data, columns=["child", "chosen_count"])
            # bar_plot = wandb.plot.bar(
            #     table,
            #     "child",
            #     "chosen_count",
            #     title="MTD: child selection counts"
            # )
            # wandb.log({"mtd/child_selection_bar": bar_plot})
        except Exception as e:
            print("W&B bar plot failed:", e)

        print("====================================================\n")




if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-y', '--config_path', default='config/semantickitti.yaml')
    parser.add_argument('--demo-folder', type=str, default='', help='path to the folder containing demo lidar scans', required=True)
    parser.add_argument('--save-folder', type=str, default='', help='path to save your result', required=True)
    parser.add_argument('--demo-label-folder', type=str, default='', help='path to the folder containing demo labels')
    args = parser.parse_args()


    # docker container evaluation
    run_demo(
        config_path=args.config_path,
        demo_folder=args.demo_folder,
        save_folder=args.save_folder,
        demo_label_folder=args.demo_label_folder,
    )

    # print(' '.join(sys.argv))
    # print(args)
    # main(args)
