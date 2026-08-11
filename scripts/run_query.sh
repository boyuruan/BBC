#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <config.env> <target>" >&2
  echo "Targets: rabitq-baseline rabitq-bbc rabitq-bbc-async rabitq-bbc-syncdisk opq-baseline opq-bbc opq-bbc-async" >&2
  exit 2
fi

CONFIG=$1
TARGET=$2

if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config file: ${CONFIG}" >&2
  exit 2
fi

# shellcheck disable=SC1090
source "${CONFIG}"

BUILD_DIR=${BBC_BUILD_DIR:-build}
DATASET=${BBC_DATASET:?BBC_DATASET is required}
DATA_ROOT=${BBC_DATA_ROOT:?BBC_DATA_ROOT is required}
TOPK=${BBC_TOPK:-500}
RESULT_ROOT=${BBC_RESULT_ROOT:-results}

DATA_DIR="${DATA_ROOT%/}/${DATASET}/"
RESULT_DIR="${RESULT_ROOT%/}/${DATASET}/"
mkdir -p "${RESULT_DIR}"

case "${TARGET}" in
  rabitq-baseline)
    BIN="${BUILD_DIR}/rabitq_search"
    ;;
  rabitq-bbc)
    BIN="${BUILD_DIR}/bbc_rabitq_search"
    ;;
  rabitq-bbc-async)
    BIN="${BUILD_DIR}/bbc_rabitq_search_async"
    ;;
  rabitq-bbc-syncdisk)
    BIN="${BUILD_DIR}/bbc_rabitq_search_syncdisk"
    ;;
  opq-baseline)
    BIN="${BUILD_DIR}/opq_search"
    ;;
  opq-bbc)
    BIN="${BUILD_DIR}/bbc_opq_search"
    ;;
  opq-bbc-async)
    BIN="${BUILD_DIR}/bbc_opq_search_async"
    ;;
  *)
    echo "Unknown target: ${TARGET}" >&2
    exit 2
    ;;
esac

if [[ ! -x "${BIN}" ]]; then
  echo "Missing executable: ${BIN}" >&2
  echo "Run scripts/build.sh ${CONFIG} first." >&2
  exit 2
fi

if [[ "${TARGET}" == opq-* ]]; then
  "${BIN}" -d "${DATASET}" -k "${TOPK}" -s "${DATA_DIR}"
else
  "${BIN}" -d "${DATASET}" -r "${RESULT_DIR}" -k "${TOPK}" -s "${DATA_DIR}"
fi
