FROM dustynv/l4t-pytorch:r36.2.0

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev \
    build-essential \
    cmake \
    ninja-build \
    git \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install -U pip setuptools wheel


RUN dustynv/numba:r36.2.0
RUN dustynv/numpy:r36.2.0


RUN pip install --no-cache-dir \
    numpy \
    pyyaml==6.0.2 \
    cython \
    strictyaml==1.7.3 \
    tqdm==4.65.2 \
    rich==13.4.2 \
    requests==2.28.2 \
    plyfile==1.0.3 \
    portalocker==3.0.0 \
    fire==0.7.1 \
    packaging==24.2 \
    protobuf==4.25.8

# ---- 编译 spconv / cumm ----
ENV CUMM_CUDA_ARCH_LIST="8.7"
ENV TORCH_CUDA_ARCH_LIST="8.7"

# 确保系统里没残留旧 spconv/cumm
RUN pip uninstall -y spconv cumm spconv-cu* cumm-cu* || true


RUN git clone --depth=1 https://github.com/FindDefinition/cumm /tmp/cumm \
 && cd /tmp/cumm \
 && pip wheel . -w /tmp/wheels \
 && pip install /tmp/wheels/cumm-*.whl \
 && rm -rf /tmp/cumm

# 编译安装 spconv（同样 wheel）
RUN git clone --depth=1 https://github.com/traveller59/spconv /tmp/spconv \
 && cd /tmp/spconv \
 && pip wheel . -w /tmp/wheels \
 && pip install /tmp/wheels/spconv-*.whl \
 && rm -rf /tmp/spconv

# 快速 sanity check（不触发 JIT，直接 import）
RUN python3 -c "import spconv; import cumm; print('spconv ok', spconv.__version__)"


WORKDIR /app
COPY . /app
ENTRYPOINT ["python3", "main.py"]
