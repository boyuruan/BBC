#!/usr/bin/env bash
# num_cand x nprobe frontier sweep for OPQ async on MS MARCO 10M subsets.
# usage: opq_frontier.sh <K> <subset_dir> <cell_dir> <pair...>   pair = num_cand:nprobe
set -uo pipefail
K=$1; SUB=$2; CELL=$3; shift 3
SUB="${SUB%/}/"   # the binary concatenates filenames directly
BIN=/home/ruanboyu/Documents/BBC/build-msmarco/bbc_opq_search_async
mkdir -p "${CELL}/results"
for pair in "$@"; do
  nc=${pair%%:*}; np=${pair##*:}
  rm -f "${CELL}/results/msmarco_ivfpq_scan.log"
  ( cd "${CELL}" && BBC_NUM_CAND=${nc} BBC_NPROBE=${np} /usr/bin/time -v "${BIN}" \
      -d msmarco -k "${K}" -s "${SUB}" > "out_nc${nc}_np${np}.txt" 2> "time_nc${nc}_np${np}.txt" )
  rc=$?
  mv "${CELL}/results/msmarco_ivfpq_scan.log" "${CELL}/log_nc${nc}_np${np}.log" 2>/dev/null
  echo "== nc=${nc} np=${np} rc=${rc} =="
  grep -E "Recall|Time =|num_cand" "${CELL}/log_nc${nc}_np${np}.log" 2>/dev/null
  grep -E "Elapsed|Maximum resident" "${CELL}/time_nc${nc}_np${np}.txt"
done
