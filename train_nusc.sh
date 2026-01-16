name=cylinder_asym_networks_nusc
gpuid=0

CUDA_VISIBLE_DEVICES=${gpuid}  python -u train_cylinder_asym_nuscenes.py \
2>&1 | tee logs_dir/${name}_logs_tee.txt



# #-------this is for multi-GPU training --------
# name=cylinder_asym_networks_nusc_multiGPU
# num_gpus=4  # we will use all 4 GPUs
# # torchrun is the modern launcher for multi-GPU training
# torchrun --nproc_per_node=${num_gpus} train_cylinder_asym_nuscenes_parallel.py \
#     -y config/nuScenes.yaml \
#     2>&1 | tee logs_dir/${name}_multiGPU_logs.txt