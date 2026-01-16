
# 用 devel 版本方便编译 spconv / cumm
# FROM nvidia/cuda:11.8.0-devel-ubuntu22.04
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04


ENV DEBIAN_FRONTEND=noninteractive

# ---- 1. 系统依赖 ----
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip \
        # git wget unzip \
        build-essential \
        # ffmpeg libsm6 libxext6 \
        libboost-all-dev cmake && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip
# 下面统一用 pip 这个命令（其实就是 python3 -m pip）

# ---- 2. 安装 PyTorch cu118（和你现在环境一致）----
# RUN pip install --index-url https://download.pytorch.org/whl/cu118 \
#     torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu118 torch==2.4.1



# ---- 3. 核心 Python 依赖（从你 requirements 里挑出来）----
RUN pip install \
    numpy==1.26.4 \
    numba==0.58.1 \
    pyyaml==6.0.2 \
    cython==3.1.5 \
    strictyaml==1.7.3 \
    tqdm==4.65.2 \
    rich==13.4.2 \
    requests==2.28.2 \
    plyfile==1.0.3 \
    portalocker==3.0.0 \
    fire==0.7.1 \
    # wandb==0.17.0 \
    packaging==24.2 \
    protobuf==4.25.8

# 如果你真的需要 aliyun / oss / openxlab 再加：
# RUN pip install aliyun-python-sdk-core==2.16.0 \
#     aliyun-python-sdk-kms==2.16.5 \
#     oss2==2.17.0 \
#     openxlab==0.1.3

# ---- 4. CUDA 相关扩展（跟 cu118 匹配）----
# cumm + spconv 直接用 cu118 预编译包（不用自己编）
RUN pip install \
    cumm-cu118==0.4.11 \
    spconv-cu118==2.3.6

# torch-scatter 用官方提供的 cu118 + torch2.4 轮子
RUN pip install \
    torch-scatter==2.1.2+pt24cu118 \
    -f https://data.pyg.org/whl/torch-2.4.0+cu118.html

# 其他你 requirements 里出现但只是 notebook/jupyter 工具的，
# 就不要装了（ipython、ipykernel、jupyter_*、matplotlib-inline 等）
# 推理容器不需要这些，越干净越稳定。

# ---- 5. 拷贝你的代码 ----
WORKDIR /app
COPY . /app

# 如果你还有一些项目内的 setup，可以在这里补充：
# RUN pip install -e .

# ---- 6. 入口 ----
ENTRYPOINT ["python3", "main.py"]
