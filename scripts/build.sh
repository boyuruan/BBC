#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config.env>" >&2
  exit 2
fi

CONFIG=$1
if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config file: ${CONFIG}" >&2
  exit 2
fi

# shellcheck disable=SC1090
source "${CONFIG}"

BUILD_DIR=${BBC_BUILD_DIR:-build}
BUILD_TYPE=${BBC_BUILD_TYPE:-Release}
JOBS=${BBC_JOBS:-}

cmake_args=(
  -S .
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  -DBBC_DIM="${BBC_DIM:-1024}"
  -DBBC_BITS="${BBC_BITS:-1024}"
  -DBBC_NUM_CENTROIDS="${BBC_NUM_CENTROIDS:-4096}"
  -DBBC_QUERY_BITS="${BBC_QUERY_BITS:-4}"
  -DBBC_BUILD_BASELINES="${BBC_BUILD_BASELINES:-ON}"
  -DBBC_BUILD_BBC="${BBC_BUILD_BBC:-ON}"
  -DBBC_BUILD_OPQ="${BBC_BUILD_OPQ:-OFF}"
  -DBBC_BUILD_ASYNC_IO="${BBC_BUILD_ASYNC_IO:-OFF}"
)

if [[ -n "${BBC_X86_SIMD_SORT_INCLUDE_DIR:-}" ]]; then
  cmake_args+=(-DBBC_X86_SIMD_SORT_INCLUDE_DIR="${BBC_X86_SIMD_SORT_INCLUDE_DIR}")
fi

if [[ -n "${BBC_X86_SIMD_SORT_LIBRARY_DIR:-}" ]]; then
  cmake_args+=(-DBBC_X86_SIMD_SORT_LIBRARY_DIR="${BBC_X86_SIMD_SORT_LIBRARY_DIR}")
fi

cmake "${cmake_args[@]}"

build_args=(--build "${BUILD_DIR}")
if [[ -n "${JOBS}" ]]; then
  build_args+=(--parallel "${JOBS}")
fi

cmake "${build_args[@]}"
