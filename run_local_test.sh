#!/bin/bash
set -e

ISOLATED_DOCKER_NETWORK_NAME=exec_env_jail_network

# Create network if not exists
if ! sudo docker network ls | grep -q "$ISOLATED_DOCKER_NETWORK_NAME"; then
  sudo docker network create \
    --driver bridge \
    --internal \
    --subnet 172.20.0.0/16 \
    "$ISOLATED_DOCKER_NETWORK_NAME"
fi

# Run container
cat local_test/evaluation_script.txt | \
sudo docker run --init \
  --attach stdin \
  --attach stdout \
  --attach stderr \
  --cpus 2 \
  --gpus '"device=0"' \
  --memory 4g \
  --memory-swap 0 \
  --ulimit nproc=65535 \
  --ulimit nofile=65535 \
  --network "$ISOLATED_DOCKER_NETWORK_NAME" \
  --read-only \
  --mount type=bind,source="$(pwd)"/local_test/input,target=/input,readonly \
  --mount type=bind,source="$(pwd)/model_save_dir",target=/app/model_save_dir,readonly \
  --mount type=bind,source="$(pwd)"/local_test/output,target=/output \
  --mount type=tmpfs,destination=/tmp,tmpfs-size=5368709120,tmpfs-mode=1777 \
  --interactive \
  cylinder3d_mtd:latest \
1>local_test/stdout.txt \
2>local_test/stderr.txt
