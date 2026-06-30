#!/usr/bin/env bash
# Build the image, prepare the 1M index, compile and run the CUDA prototype --
# everything inside the GPU-enabled container.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${BBC_DATA_DIR:-/home/ruanboyu/annlite-data-hetero}"
IMAGE="bbc-gpu-async:latest"

echo "==> [1/4] docker build"
docker build -t "$IMAGE" "$HERE"

# one container for prep + compile + run; -v mounts, --gpus all for the 4090
DOCKER_RUN=(docker run --rm --gpus all
  -v "$DATA_DIR":/data:ro
  -v "$HERE":/work
  -w /work "$IMAGE")

echo "==> [2/4] prepare index (skip if /work/index/meta.txt exists)"
"${DOCKER_RUN[@]}" bash -lc '[ -f /work/index/meta.txt ] || python3 /work/prep.py'

echo "==> [3/4] compile proto.cu (sm_89 = Ada / RTX 4090)"
"${DOCKER_RUN[@]}" bash -lc 'nvcc -O3 -arch=sm_89 -o /work/proto /work/proto.cu'

echo "==> [4/4] run prototype"
"${DOCKER_RUN[@]}" ./proto /work/index
