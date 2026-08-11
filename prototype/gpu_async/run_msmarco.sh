#!/usr/bin/env bash
# MS MARCO 10M out-of-core pilot: compile proto_msmarco.cu, run M4 sweeps and
# the 2-mode x 2-K pilot (nq=8), tee logs to results/msmarco-compare/gpu_pilot/.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
IMAGE="bbc-gpu-async:latest"
RES="$ROOT/results/msmarco-compare/gpu_pilot"
mkdir -p "$RES"

DOCKER_RUN=(docker run --rm --gpus all
  -v /home/ruanboyu/msmarco-data:/data:ro
  -v "$HERE":/work
  -v "$RES":/results
  -w /work "$IMAGE")

echo "==> compile"
"${DOCKER_RUN[@]}" bash -lc 'nvcc -O3 -arch=sm_89 -o /work/proto_msmarco /work/proto_msmarco.cu && chmod 777 /work/proto_msmarco'

run() { # name args...
  local name="$1"; shift
  echo "==> $name"
  "${DOCKER_RUN[@]}" bash -lc "./proto_msmarco /data/idx /data/base_raw.bin $* 2>&1 | tee /results/$name.log"
}

# ---- M4 sweep (async, nq=8) ----
for M4 in 100000 200000 400000; do
  run "sweep_async_k100k_m4${M4}" 100000 "$M4" 8
done
for M4 in 500000 1000000 1500000; do
  run "sweep_async_k1m_m4${M4}" 1000000 "$M4" 8
done

# ---- pilot: 2 modes x 2 K (nq=8) ----
run "pilot_async_k100k_m4200000"  100000  200000 8
run "pilot_sync_k100k_m4200000"   100000  200000 8 --sync
run "pilot_async_k1m_m41000000"   1000000 1000000 8
run "pilot_sync_k1m_m41000000"    1000000 1000000 8 --sync

"${DOCKER_RUN[@]}" bash -lc 'chmod -R a+rwX /results'
echo "==> done; logs under $RES"
