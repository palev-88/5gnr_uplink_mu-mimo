# Copyright (c) 2026 Panos N. Alevizos
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Licensed under the PolyForm Noncommercial License 1.0.0:
# https://polyformproject.org/licenses/noncommercial/1.0.0

# Exercise the public CLI, including pilot mapping, detection, rate recovery,
# ten decoder sweeps and transport decisions. Use fresh names on every retry.
string(RANDOM LENGTH 12 suffix)
foreach(arm perfect estimated)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/coded_cdl_${suffix}_${arm}.json")
    execute_process(
        COMMAND "${SIMULATOR}" --channel cdl_c --estimator frequency_lmmse
            --antennas 4 --users 3 --mcs-cycle 10,13,16 --slots 2 --seed 8471309
            --csi ${arm} --noise estimated --snr-db 45
            --methods "LMMSE,Ordered MMSE-SIC,EP" --output "${output}"
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Coded CDL ${arm} run failed")
    endif()
    file(READ "${output}" summary)
    if(summary MATCHES "\"failed_blocks\":[1-9]" OR NOT summary MATCHES "\"user_blocks\":6")
        message(FATAL_ERROR "High-SNR packet regression in ${output}")
    endif()
    string(REGEX MATCH "\"gaussian_perfect_csir_sum_mbps\":[0-9.eE+-]+" rate "${summary}")
    if(NOT rate OR (arm STREQUAL "estimated" AND NOT rate STREQUAL reference_rate))
        message(FATAL_ERROR "Paired CSI reference channel changed in ${output}")
    endif()
    set(reference_rate "${rate}")
    file(REMOVE "${output}")
endforeach()

# A longer cold-start replay must preserve every earlier adaptive decision.
# Running LMMSE before the adaptive arm must have no effect on its state.
set(arm "Adaptive NKR + fallback")
foreach(order short adaptive_first adaptive_last)
    set(filespec "${CMAKE_CURRENT_BINARY_DIR}/coded_clip_${suffix}_${order}")
    set(count 6)
    set(methods "${arm},LMMSE")
    if(order STREQUAL "short")
        set(count 2)
    elseif(order STREQUAL "adaptive_last")
        set(methods "LMMSE,${arm}")
    endif()
    execute_process(COMMAND "${SIMULATOR}" --channel cdl_c --estimator frequency_lmmse
        --antennas 4 --users 3 --mcs-cycle 10,13,16 --slots "${count}" --seed 19047623
        --csi estimated --noise estimated --snr-db 16 --transport-only --tb-acceptance crc_only
        --methods "${methods}" --output "${filespec}.json" --user-records "${filespec}.csv"
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Adaptive NR replay failed for ${order}")
    endif()
    file(READ "${filespec}.json" summary)
    string(REGEX MATCH "\"next_slot_search_clip\":([0-9.eE+-]+)" match "${summary}")
    if(NOT match)
        message(FATAL_ERROR "Missing post-decoder cap")
    endif()
    set(cap_${order} "${CMAKE_MATCH_1}")
    file(STRINGS "${filespec}.csv" rows_${order} REGEX "[0-9]+,Adaptive NKR")
    file(REMOVE "${filespec}.json" "${filespec}.csv")
endforeach()
list(LENGTH rows_short row_count)
if(NOT row_count EQUAL 6)
    message(FATAL_ERROR "Expected three UE decisions per slot in two slots")
endif()
list(SUBLIST rows_adaptive_first 0 6 first_two_slots)
if(NOT rows_short STREQUAL first_two_slots OR NOT rows_adaptive_first STREQUAL rows_adaptive_last
   OR NOT cap_adaptive_first STREQUAL cap_adaptive_last OR cap_short STREQUAL cap_adaptive_first)
    message(FATAL_ERROR "Adaptive cap lost its history, causality or method isolation")
endif()

