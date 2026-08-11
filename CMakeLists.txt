cmake_minimum_required(VERSION 3.20)

project(BBC LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BBC_BUILD_BASELINES "Build baseline query/index targets" ON)
option(BBC_BUILD_BBC "Build BBC-enhanced query targets" ON)
option(BBC_BUILD_OPQ "Build OPQ/PQ targets" OFF)
option(BBC_BUILD_ASYNC_IO "Build disk-backed async IO targets" OFF)

set(BBC_DIM "1024" CACHE STRING "Vector dimension for template-based targets")
set(BBC_BITS "1024" CACHE STRING "RaBitQ padded bit width")
set(BBC_NUM_CENTROIDS "4096" CACHE STRING "IVF centroid count")
set(BBC_QUERY_BITS "4" CACHE STRING "RaBitQ query quantization bits")
set(BBC_X86_SIMD_SORT_INCLUDE_DIR "" CACHE PATH "Path to x86-simd-sort/lib")
set(BBC_X86_SIMD_SORT_LIBRARY_DIR "" CACHE PATH "Path to x86-simd-sort build directory")

find_package(Eigen3 3.4 QUIET NO_MODULE)

set(BBC_HAS_X86_SIMD_SORT OFF)
if(BBC_X86_SIMD_SORT_INCLUDE_DIR AND EXISTS "${BBC_X86_SIMD_SORT_INCLUDE_DIR}/x86simdsort.h")
  set(BBC_HAS_X86_SIMD_SORT ON)
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=core-avx2" BBC_HAS_CORE_AVX2)

function(bbc_target_defaults target)
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(
    ${target}
    PRIVATE
      BB=${BBC_BITS}
      DIM=${BBC_DIM}
      numC=${BBC_NUM_CENTROIDS}
      B_QUERY=${BBC_QUERY_BITS}
      USE_AVX2
      EIGEN_DONT_PARALLELIZE)
  if(BBC_HAS_CORE_AVX2)
    target_compile_options(${target} PRIVATE -march=core-avx2)
  endif()
  target_compile_options(${target} PRIVATE -O3)
  if(Eigen3_FOUND)
    target_link_libraries(${target} PRIVATE Eigen3::Eigen)
  endif()
endfunction()

function(bbc_require_eigen target)
  if(NOT Eigen3_FOUND)
    message(FATAL_ERROR
      "${target} requires Eigen3. Install Eigen 3.4 or set CMAKE_PREFIX_PATH.")
  endif()
endfunction()

function(bbc_add_rabitq_target target source include_dir)
  add_executable(${target} ${source})
  target_include_directories(${target} PRIVATE ${include_dir})
  bbc_target_defaults(${target})
  bbc_require_eigen(${target})
endfunction()

function(bbc_add_x86simdsort target)
  target_include_directories(${target} PRIVATE ${BBC_X86_SIMD_SORT_INCLUDE_DIR})
  if(BBC_X86_SIMD_SORT_LIBRARY_DIR)
    target_link_directories(${target} PRIVATE ${BBC_X86_SIMD_SORT_LIBRARY_DIR})
    target_link_libraries(${target} PRIVATE x86simdsortcpp)
  endif()
endfunction()

if(BBC_BUILD_BASELINES AND Eigen3_FOUND)
  bbc_add_rabitq_target(
    rabitq_index
    src/baselines/rabitq/src/index.cpp
    src/baselines/rabitq/src)
  target_compile_definitions(rabitq_index PRIVATE SCAN)

  bbc_add_rabitq_target(
    rabitq_search
    src/baselines/rabitq/src/search.cpp
    src/baselines/rabitq/src)
  target_compile_definitions(rabitq_search PRIVATE FAST_SCAN)
elseif(BBC_BUILD_BASELINES)
  message(STATUS "Skipping baseline C++ targets: Eigen3 was not found.")
endif()

if(BBC_BUILD_BBC AND Eigen3_FOUND AND BBC_HAS_X86_SIMD_SORT)
  bbc_add_rabitq_target(
    bbc_rabitq_index
    src/bbc/rabitq/src/index.cpp
    src/bbc/rabitq/src)
  target_compile_definitions(bbc_rabitq_index PRIVATE SCAN)
  bbc_add_x86simdsort(bbc_rabitq_index)
  target_link_libraries(bbc_rabitq_index PRIVATE aio)

  bbc_add_rabitq_target(
    bbc_rabitq_search
    src/bbc/rabitq/src/search.cpp
    src/bbc/rabitq/src)
  target_compile_definitions(bbc_rabitq_search PRIVATE FAST_SCAN)
  bbc_add_x86simdsort(bbc_rabitq_search)
  target_link_libraries(bbc_rabitq_search PRIVATE aio)

  if(BBC_BUILD_ASYNC_IO)
    bbc_add_rabitq_target(
      bbc_rabitq_search_async
      src/bbc/rabitq/src/search_on_disk.cpp
      src/bbc/rabitq/src)
    target_compile_definitions(bbc_rabitq_search_async PRIVATE FAST_SCAN)
    bbc_add_x86simdsort(bbc_rabitq_search_async)
    target_link_libraries(bbc_rabitq_search_async PRIVATE aio)

    bbc_add_rabitq_target(
      bbc_rabitq_search_syncdisk
      src/bbc/rabitq/src/search_on_disk_sync.cpp
      src/bbc/rabitq/src)
    target_compile_definitions(bbc_rabitq_search_syncdisk PRIVATE FAST_SCAN BBC_SYNC_DISK)
    bbc_add_x86simdsort(bbc_rabitq_search_syncdisk)
    target_link_libraries(bbc_rabitq_search_syncdisk PRIVATE aio)
  endif()
elseif(BBC_BUILD_BBC AND NOT Eigen3_FOUND)
  message(STATUS "Skipping BBC-enhanced targets: Eigen3 was not found.")
elseif(BBC_BUILD_BBC)
  message(STATUS "Skipping BBC-enhanced targets: set BBC_X86_SIMD_SORT_INCLUDE_DIR to x86-simd-sort/lib.")
endif()

if(BBC_BUILD_OPQ)
  if(NOT Eigen3_FOUND)
    message(FATAL_ERROR "OPQ targets require Eigen3.")
  endif()
  if(NOT BBC_HAS_X86_SIMD_SORT)
    message(FATAL_ERROR "OPQ targets require BBC_X86_SIMD_SORT_INCLUDE_DIR.")
  endif()

  add_executable(opq_search src/baselines/opq/query.cpp)
  target_include_directories(opq_search PRIVATE src/baselines/opq)
  bbc_target_defaults(opq_search)
  bbc_add_x86simdsort(opq_search)
  target_link_libraries(opq_search PRIVATE aio)

  add_executable(bbc_opq_search src/bbc/opq/query.cpp)
  target_include_directories(bbc_opq_search PRIVATE src/bbc/opq)
  bbc_target_defaults(bbc_opq_search)
  bbc_add_x86simdsort(bbc_opq_search)
  target_link_libraries(bbc_opq_search PRIVATE aio uring)

  if(BBC_BUILD_ASYNC_IO)
    add_executable(opq_search_async src/baselines/opq/query_on_disk.cpp)
    target_include_directories(opq_search_async PRIVATE src/baselines/opq)
    bbc_target_defaults(opq_search_async)
    bbc_add_x86simdsort(opq_search_async)
    target_link_libraries(opq_search_async PRIVATE aio)

    add_executable(bbc_opq_search_async src/bbc/opq/query_on_disk.cpp)
    target_include_directories(bbc_opq_search_async PRIVATE src/bbc/opq)
    bbc_target_defaults(bbc_opq_search_async)
    bbc_add_x86simdsort(bbc_opq_search_async)
    target_link_libraries(bbc_opq_search_async PRIVATE aio uring)
  endif()
endif()
