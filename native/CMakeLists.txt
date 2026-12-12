cmake_minimum_required(VERSION 3.16)
project(nr_uplink_mu_mimo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

option(ISAC_NATIVE_SIMD "Enable host AVX2/FMA instructions for Release targets" OFF)
option(ISAC_FAST_COMPLEX "Enable -fcx-limited-range for Release targets" ON)
set(ISAC_BUILD_TAG "p7" CACHE STRING "Build provenance tag recorded in simulator JSON")

function(apply_release_flags target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /W4)
  else()
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>
      $<$<AND:$<CONFIG:Release>,$<BOOL:${ISAC_FAST_COMPLEX}>>:-fcx-limited-range>)
    if(ISAC_NATIVE_SIMD)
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
add_library(isac_tx STATIC src/ldpc_encoder.cpp)
target_include_directories(isac_tx PUBLIC include)
apply_release_flags(isac_tx)

add_library(isac_mimo STATIC src/mimo_detector.cpp src/mimo_advanced.cpp src/mimo_precoder.cpp src/mimo_study.cpp)
target_include_directories(isac_mimo PUBLIC include)
apply_release_flags(isac_mimo)

add_library(isac_mimo_simulation STATIC src/mimo_simulation.cpp)
target_include_directories(isac_mimo_simulation PUBLIC include)
target_link_libraries(isac_mimo_simulation PUBLIC isac_mimo isac_tx)
if(WIN32)
  target_link_libraries(isac_mimo_simulation PUBLIC psapi)
endif()
apply_release_flags(isac_mimo_simulation)

add_library(isac_nr_uplink STATIC src/nr_uplink.cpp src/spatial_channel.cpp src/cdl_channel.cpp src/uma_channel.cpp)
target_include_directories(isac_nr_uplink PUBLIC include)
target_link_libraries(isac_nr_uplink PUBLIC isac_mimo_simulation)
apply_release_flags(isac_nr_uplink)

# Primary uplink simulator & 3GPP specification dumper
add_executable(isac_nr_uplink_sim tools/nr_uplink_sim_cli.cpp)
target_link_libraries(isac_nr_uplink_sim PRIVATE isac_nr_uplink)
target_compile_definitions(isac_nr_uplink_sim PRIVATE ISAC_BUILD_TAG="${ISAC_BUILD_TAG}")
if(MINGW)
  target_link_options(isac_nr_uplink_sim PRIVATE -static -static-libgcc -static-libstdc++ -Wl,--whole-archive -lwinpthread -Wl,--no-whole-archive)
endif()

add_executable(isac_nr_uplink_spec_dump tools/nr_uplink_spec_dump.cpp)
target_link_libraries(isac_nr_uplink_spec_dump PRIVATE isac_nr_uplink)
apply_mingw_static(isac_nr_uplink_spec_dump)

# Self-contained C++17 verification tests
add_executable(isac_mimo_checks test/mimo_checks.cpp)
target_link_libraries(isac_mimo_checks PRIVATE isac_mimo)
if(WIN32)
  target_link_libraries(isac_mimo_checks PRIVATE psapi)
endif()
apply_mingw_static(isac_mimo_checks)
add_test(NAME native_mimo COMMAND isac_mimo_checks ${CMAKE_CURRENT_BINARY_DIR}/mimo_validation.json)

add_executable(isac_mimo_advanced_checks test/mimo_advanced_checks.cpp)
target_link_libraries(isac_mimo_advanced_checks PRIVATE isac_mimo)
apply_mingw_static(isac_mimo_advanced_checks)
add_test(NAME native_mimo_advanced COMMAND isac_mimo_advanced_checks)

add_executable(isac_dmrs_pilot_checks test/dmrs_pilot_checks.cpp)
target_link_libraries(isac_dmrs_pilot_checks PRIVATE isac_mimo)
apply_mingw_static(isac_dmrs_pilot_checks)
add_test(NAME native_dmrs_pilots COMMAND isac_dmrs_pilot_checks ${CMAKE_CURRENT_BINARY_DIR}/dmrs_pilot_validation.json)

add_executable(isac_spatial_checks test/spatial_channel_checks.cpp)
target_link_libraries(isac_spatial_checks PRIVATE isac_nr_uplink)
apply_mingw_static(isac_spatial_checks)

add_executable(isac_cdl_checks test/cdl_channel_checks.cpp)
target_link_libraries(isac_cdl_checks PRIVATE isac_nr_uplink)
apply_mingw_static(isac_cdl_checks)
add_test(NAME native_cdl COMMAND isac_cdl_checks ${CMAKE_CURRENT_BINARY_DIR}/cdl_validation.json)

add_test(NAME coded_cdl_paired_slot COMMAND ${CMAKE_COMMAND}
  -DSIMULATOR=$<TARGET_FILE:isac_nr_uplink_sim> -P ${CMAKE_CURRENT_SOURCE_DIR}/test/coded_cdl_slot.cmake)
