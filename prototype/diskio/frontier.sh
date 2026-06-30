#!/usr/bin/env bash
# recall-QPS frontier at top-100k on the FULL 1677 queries: sweep nprobe, async T=8
# (peak throughput; sync is infeasible at 1677 x top-100k). Both families per run.
set -e
cd /home/ruanboyu/Documents/BBC/prototype/diskio
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
for npb in 512 1024 2048 4096; do
  echo "############### nprobe=$npb (top-100k, CB=200000, 1677 queries, async T=8) ###############"
  ./diskio_bench2 -async_only -T 8 -k 100000 -cb 200000 -nprobe "$npb" -nq 1677 -gtn 1677
done
echo "############### FRONTIER DONE ###############"
