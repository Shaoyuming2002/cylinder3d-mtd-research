# name=child_0004_0.03_ad_retrain_incomplete_echo
# gpuid=3
# # 这会使用单GPU进行训练
# CUDA_VISIBLE_DEVICES=${gpuid}  python -u train_cylinder_asym.py \
# 2>&1 | tee logs_dir/${name}_logs_tee.txt
# !/bin/bash

name=dso_semanticKITTI_training
num_gpus=4  # we will use all 4 GPUs

# torchrun is the modern launcher for multi-GPU training
torchrun --nproc_per_node=${num_gpus} train_cylinder_asym_parallel.py \
    -y config/dso.yaml \
    2>&1 | tee logs_dir/${name}_multiGPU_logs.txt




