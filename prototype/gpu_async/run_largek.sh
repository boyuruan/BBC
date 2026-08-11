#!/usr/bin/env bash
# Build + measure the large-k GPU prototypes (sync vs async) inside the
# GPU container. Logs go to results/wit1m-compare/gpu_{sync,async}/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
IMAGE="bbc-gpu-async:latest"
RES="$ROOT/results/wit1m-compare"
mkdir -p "$RES/gpu_sync" "$RES/gpu_async"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "==> docker build"
  docker build -t "$IMAGE" "$HERE"
fi

DOCKER_RUN=(docker run --rm --gpus all
  -v "$HERE":/work
  -v "$RES":/results
  -w /work "$IMAGE")

echo "==> compile (sm_89)"
"${DOCKER_RUN[@]}" bash -lc '
  set -e
  nvcc -O3 -arch=sm_89 -o /work/proto_largek_sync  /work/proto_largek_sync.cu
  nvcc -O3 -arch=sm_89 -Xcompiler -fopenmp -o /work/proto_largek_async /work/proto_largek_async.cu -lgomp
  chmod 777 /work/proto_largek_sync /work/proto_largek_async'

run_sys() {
  local sys="$1" bin="proto_largek_$1"
  echo "==> $sys: warmup"
  "${DOCKER_RUN[@]}" bash -lc "./$bin 2>&1 | tee /results/gpu_$sys/warmup.log"
  for r in 1 2 3; do
    echo "==> $sys: run $r"
    "${DOCKER_RUN[@]}" bash -lc "./$bin 2>&1 | tee /results/gpu_$sys/run_$r.log"
  done
}

run_sys sync
run_sys async

"${DOCKER_RUN[@]}" bash -lc 'chmod -R a+rwX /results'
echo "==> done; logs under $RES"
