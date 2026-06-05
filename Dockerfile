# LAM stack — single-image 3D Gaussian Splatting talking head.
# Pins matching the README's tested combo for sm_120 Blackwell:
#   CUDA 12.8 (cu128), Python 3.10, PyTorch 2.7.1+cu128, PyTorch3D from
#   source (no wheel exists for sm_120). The lam-self-host plan doc flags
#   PyTorch3D as the highest-risk step; we install it as its own RUN layer
#   so a rebuild after a successful compile is fast.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    FORCE_CUDA=1

# Tools needed for the PyTorch3D source build (gcc/ninja/cmake) + audio
# stack (ffmpeg/libsndfile) + the usual GL libs the cv stack drags in.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3.10-dev python3-pip \
        git curl ca-certificates wget unzip \
        build-essential gcc-11 g++-11 ninja-build cmake \
        ffmpeg libsndfile1 libsndfile1-dev \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 100 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-11 100 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python3 \
    && python -m pip install --upgrade pip wheel setuptools

# Torch first from cu128 index, wget --continue style so a dropped socket
# resumes (LiveTalking / CV2 install fell over here on plain pip).
RUN mkdir -p /tmp/wheels && cd /tmp/wheels && \
    for url in \
        "https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
        "https://download.pytorch.org/whl/cu128/torchvision-0.22.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
        "https://download.pytorch.org/whl/cu128/torchaudio-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
    ; do \
        n=10; \
        while [ $n -gt 0 ]; do \
            wget --continue --tries=3 --timeout=120 -q --show-progress "$url" && break; \
            n=$((n-1)); echo "retry $url ($n left)"; sleep 5; \
        done; \
    done && \
    pip install --no-cache-dir /tmp/wheels/torch*.whl /tmp/wheels/torchvision*.whl /tmp/wheels/torchaudio*.whl \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --extra-index-url https://pypi.org/simple && \
    rm -rf /tmp/wheels

# PyTorch3D core deps (iopath/fvcore are wheels) — install these BEFORE
# the source compile so the build can find them.
RUN pip install --no-cache-dir "iopath" "fvcore"

# PyTorch3D source build. The plan doc calls this out as the biggest
# 5090/Blackwell risk: no upstream wheel for cu128/sm_120 exists, must
# compile from source. Takes 15-30 min on a desktop CPU. If this layer
# fails we'll iterate it without rebuilding the prior ones.
RUN pip install --no-cache-dir --no-build-isolation \
        "git+https://github.com/facebookresearch/pytorch3d.git@stable" \
    || (echo "pytorch3d build failed — see log above" && false)

# LAM extras + general ML deps. Loose pins for anything the LAM repos
# don't strictly fix; tight pins inherited from upstream pyproject.
RUN pip install --no-cache-dir \
        "numpy>=1.26,<2.3" "scipy" "opencv-python" "Pillow" \
        "librosa" "soundfile" "soxr" "matplotlib" \
        "transformers>=4.36" "diffusers" "accelerate" "safetensors" \
        "huggingface_hub" "modelscope" "tqdm" "rich" \
        "omegaconf" "hydra-core" "pyyaml" \
        "trimesh" "scikit-image" "imageio" "imageio-ffmpeg" \
        "einops" "ninja" "Cython" \
        "fastapi" "uvicorn" "websockets" \
        "wav2vec2" || true   # wav2vec2 not on pypi; transformers covers it

WORKDIR /workspace
EXPOSE 8011
CMD ["bash"]
