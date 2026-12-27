# Copyright (c) 2026 Panos N. Alevizos
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Licensed under the PolyForm Noncommercial License 1.0.0:
# https://polyformproject.org/licenses/noncommercial/1.0.0

cmake_minimum_required(VERSION 3.16)
project(nr_uplink_mu_mimo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

option(NR_MIMO_NATIVE_SIMD "Enable host AVX2/FMA instructions for Release targets" OFF)
find_package(Threads REQUIRED)
option(NR_MIMO_FAST_COMPLEX "Enable -fcx-limited-range for Release targets" ON)
set(NR_MIMO_BUILD_TAG "p7" CACHE STRING "Build provenance tag recorded in simulator JSON")

function(apply_release_flags target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /W4)
  else()
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>
      $<$<AND:$<CONFIG:Release>,$<BOOL:${NR_MIMO_FAST_COMPLEX}>>:-fcx-limited-range>)
    if(NR_MIMO_NATIVE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
      target_compile_options(${target_name} PRIVATE $<$<CONFIG:Release>:-mavx2 -mfma $<$<BOOL:${MINGW}>:-Wa,-muse-unaligned-vector-move>>)
    endif()
  endif()
endfunction()

function(apply_mingw_static target_name)
  if(MINGW)
    target_link_options(${target_name} PRIVATE -static -static-libgcc -static-libstdc++)
  endif()
endfunction()

# Core libraries
add_library(nr_tx STATIC src/ldpc_encoder.cpp)
target_include_directories(nr_tx PUBLIC include)
apply_release_flags(nr_tx)

add_library(nr_mimo STATIC src/mimo_detector.cpp src/mimo_advanced.cpp src/mimo_precoder.cpp src/mimo_study.cpp)
target_include_directories(nr_mimo PUBLIC include)
apply_release_flags(nr_mimo)

add_library(nr_mimo_simulation STATIC src/mimo_simulation.cpp)
target_include_directories(nr_mimo_simulation PUBLIC include)
target_link_libraries(nr_mimo_simulation PUBLIC nr_mimo nr_tx)
if(WIN32)
  target_link_libraries(nr_mimo_simulation PUBLIC psapi)
endif()
apply_release_flags(nr_mimo_simulation)

add_library(nr_uplink STATIC src/nr_uplink.cpp src/spatial_channel.cpp src/cdl_channel.cpp src/uma_channel.cpp)
target_include_directories(nr_uplink PUBLIC include)
target_link_libraries(nr_uplink PUBLIC nr_mimo_simulation)
if(NOT MINGW)  # MinGW links winpthread statically below
  target_link_libraries(nr_uplink PUBLIC Threads::Threads)
endif()
apply_release_flags(nr_uplink)

# Primary uplink simulator & 3GPP specification dumper
add_executable(nr_uplink_sim tools/nr_uplink_sim_cli.cpp)
target_link_libraries(nr_uplink_sim PRIVATE nr_uplink)
target_compile_definitions(nr_uplink_sim PRIVATE NR_MIMO_BUILD_TAG="${NR_MIMO_BUILD_TAG}")
if(MINGW)
  target_link_options(nr_uplink_sim PRIVATE -static -static-libgcc -static-libstdc++ -Wl,--whole-archive -lwinpthread -Wl,--no-whole-archive)
endif()

add_executable(nr_uplink_spec_dump tools/nr_uplink_spec_dump.cpp)
target_link_libraries(nr_uplink_spec_dump PRIVATE nr_uplink)
apply_mingw_static(nr_uplink_spec_dump)

# Self-contained C++17 verification tests
add_executable(nr_mimo_checks test/mimo_checks.cpp)
target_link_libraries(nr_mimo_checks PRIVATE nr_mimo)
if(WIN32)
  target_link_libraries(nr_mimo_checks PRIVATE psapi)
endif()
apply_mingw_static(nr_mimo_checks)
add_test(NAME native_mimo COMMAND nr_mimo_checks ${CMAKE_CURRENT_BINARY_DIR}/mimo_validation.json)

add_executable(nr_mimo_advanced_checks test/mimo_advanced_checks.cpp)
target_link_libraries(nr_mimo_advanced_checks PRIVATE nr_mimo)
apply_mingw_static(nr_mimo_advanced_checks)
add_test(NAME native_mimo_advanced COMMAND nr_mimo_advanced_checks)

add_executable(nr_dmrs_pilot_checks test/dmrs_pilot_checks.cpp)
target_link_libraries(nr_dmrs_pilot_checks PRIVATE nr_mimo)
apply_mingw_static(nr_dmrs_pilot_checks)
add_test(NAME native_dmrs_pilots COMMAND nr_dmrs_pilot_checks ${CMAKE_CURRENT_BINARY_DIR}/dmrs_pilot_validation.json)

# Needs the DeepMIMO ray bank, which is not redistributed, so it is not a CTest case:
#   nr_spatial_checks path_bank.bin record.json
add_executable(nr_spatial_checks test/spatial_channel_checks.cpp)
target_link_libraries(nr_spatial_checks PRIVATE nr_uplink)
apply_mingw_static(nr_spatial_checks)

add_executable(nr_cdl_checks test/cdl_channel_checks.cpp)
target_link_libraries(nr_cdl_checks PRIVATE nr_uplink)
apply_mingw_static(nr_cdl_checks)
add_test(NAME native_cdl COMMAND nr_cdl_checks ${CMAKE_CURRENT_BINARY_DIR}/cdl_validation.json)

add_test(NAME coded_cdl_paired_slot COMMAND ${CMAKE_COMMAND}
  -DSIMULATOR=$<TARGET_FILE:nr_uplink_sim> -P ${CMAKE_CURRENT_SOURCE_DIR}/test/coded_cdl_slot.cmake)
