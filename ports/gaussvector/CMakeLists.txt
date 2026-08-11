cmake_minimum_required(VERSION 3.20)

project(gaussvector_ivf_bbc_port LANGUAGES CXX)

include(CTest)

add_executable(
  ivf_bbc_components_test
  tests/ivf_bbc_components_test.cpp)

target_compile_features(ivf_bbc_components_test PRIVATE cxx_std_17)
target_include_directories(
  ivf_bbc_components_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(
    ivf_bbc_components_test
    PRIVATE
      -Wall
      -Wextra
      -Wpedantic
      -Werror)
endif()

add_test(NAME ivf_bbc_components COMMAND ivf_bbc_components_test)
