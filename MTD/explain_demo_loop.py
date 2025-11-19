

# 练习：把eval loop拆成几个逻辑模块，对每个模块说清楚：
# 输入，输出，约束条件/不变量，为什么要在这里做这件事


# 数据加载和设备搬运模块
# 读batch
def build_dataset(dataset_config,
                  data_dir,
                  grid_size=[480, 360, 32],
                  demo_label_dir=None):
# Goal: 
# Input: 
# Output: 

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

demo_dataset_loader = torch.utils.data.DataLoader(dataset=demo_dataset,
                                                     batch_size=1,
                                                     collate_fn=collate_fn_BEV,
                                                     shuffle=False,
                                                     num_workers=4)

#numpy to tensor to GPU
 mtd_scheduler = CylinderScheduler(
        base_model_ctor=build_cylinder_model,
        ckpt_paths=ckpt_paths,
        device=str(pytorch_device),
        key_class_ids=Key_class_dis,
        wg=0.2,
        wk=0.8,
    ).to(pytorch_device)

with torch.no_grad():
        # demo_grid: list of [N, 3] tensor,每个点对应一个体素的 xyz 下标
        # demo_pt_fea: list of [N, C] array
        # demo_pt_labs: list of [N] array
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
            











