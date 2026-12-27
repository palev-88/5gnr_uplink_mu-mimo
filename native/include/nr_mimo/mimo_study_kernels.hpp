// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

#pragma once

/// @file mimo_study_kernels.hpp
/// @brief Low-level C-ABI kernels for QR tree search, pairwise COIL message
///        construction, and belief-propagation / row-layered min-sum LDPC
///        decoding.
///
/// ### Data Layout Conventions
/// - Complex arrays passed across the `extern "C"` boundary (`constellation`,
///   `upper`, `projected`, `mean`, `covariance`) store interleaved `(real, imag)`
///   `double` pairs in row-major order.
/// - Bit LLRs use positive values for bit `0`: $\log \frac{P(b=0)}{P(b=1)}$.
/// - CSR parity-check matrices (`offsets`, `indices`) use zero-based variable
///   indices; row `r` spans `indices[offsets[r] .. offsets[r + 1] - 1]`.

#include <cstdint>

extern "C" {

/// @brief Batch QR tree-search detector (exact sphere, GeoSphere, DARE, and K-best).
///
/// `mode` selects the search variant:
/// - `0`: naive full-alphabet sorted depth-first sphere search,
/// - `1`: 2-D PAM Young-tableau depth-first sphere search,
/// - `2`: DARE breadth-first decision-aided region search,
/// - `3`: K-best breadth-first search with max-log LLR output,
/// - `4`: Nikitopoulos-Konstantinos-R (NKR) quadrant-bound sphere search,
/// - `5`: K-best breadth-first search with exact log-sum-exp LLR output,
/// - `6`: K-best breadth-first search with 8-entry lookup-table `max*` LLR output.
void mimo_search(int vectors, int layers, int qm, int axis_size,
                 const double* axis_levels, const std::int32_t* axis_labels,
                 const double* constellation, const double* upper,
                 const double* projected, double noise, double clip,
                 int mode, int width, double region,
                 double* llrs, std::uint32_t* distance_counts);

/// @brief NKR depth-first sphere search with a hard per-RE score budget.
///        Sets `completed[re] = 0` and fills `llrs` with NaN if the budget expires,
///        allowing the caller to invoke a fixed-cost K-best fallback.
void mimo_nkr_budgeted(int vectors, int layers, int qm, int axis_size,
                       const double* axis_levels, const std::int32_t* axis_labels,
                       const double* constellation, const double* upper,
                       const double* projected, double noise, double clip,
                       std::uint32_t budget, double* llrs,
                       std::uint32_t* distance_counts, std::uint8_t* completed);

/// @brief Construct maximum-spanning-tree pairwise Ising bit couplings (COIL)
///        from the Gaussian LMMSE posterior mean and covariance.
void mimo_coil(int vectors, int layers, int qm, const double* constellation,
               const double* mean, const double* covariance,
               double* singles, double* fields, std::int32_t* endpoints,
               double* coupling, double* marginals);

/// @brief Two-layer exact pairwise marginal variant of COIL (`layers == 2`).
void mimo_coil_exact_pair(int vectors, int qm, const double* constellation,
                          const double* mean, const double* covariance,
                          double* singles, double* fields, std::int32_t* endpoints,
                          double* coupling, double* marginals);

/// @brief Legacy flooding/layered LDPC belief-propagation kernels with optional
///        inter-user COIL pairwise edges and per-sweep payload belief traces.
void mimo_ldpc(int variables, int checks, const std::int32_t* offsets,
               const std::int32_t* indices, const double* channel, int pairs,
               const std::int32_t* endpoints, const double* coupling,
               int iterations, int payload_crc, double* trace,
               std::uint8_t* syndrome);

void mimo_ldpc_wide(int variables, int checks, const std::int32_t* offsets,
                    const std::int32_t* indices, const double* channel, int pairs,
                    const std::int32_t* endpoints, const double* coupling,
                    int iterations, int payload_crc, double* trace,
                    std::uint8_t* syndrome, int schedule);

void mimo_ldpc_final(int variables, int checks, const std::int32_t* offsets,
                     const std::int32_t* indices, const double* channel, int pairs,
                     const std::int32_t* endpoints, const double* coupling,
                     int iterations, int schedule, double* final_beliefs,
                     std::uint8_t* syndrome);

void mimo_ldpc_final_clipped(int variables, int checks, const std::int32_t* offsets,
                             const std::int32_t* indices, const double* channel, int pairs,
                             const std::int32_t* endpoints, const double* coupling,
                             int iterations, int schedule, double* final_beliefs,
                             std::uint8_t* syndrome, double check_clip);

/// @brief Generic CSR row-layered min-sum decoder for a single LDPC codeword.
///
/// @param rule        `1` = normalized min-sum (`parameter * min`),
///                    `2` = offset min-sum (`max(min - parameter, 0)`).
/// @param early_stop  Nonzero terminates after the first full sweep with zero syndrome.
/// @return Number of executed full sweeps in `[1, iterations]`, or `-1` on invalid input.
int mimo_ldpc_min_sum(int variables, int checks, const std::int32_t* offsets,
                      const std::int32_t* indices, const double* channel,
                      int iterations, int rule, double parameter, int early_stop,
                      double* final_beliefs, double* messages);

/// @brief Quasi-cyclic $Z$-circulant row-layered min-sum decoder for 3GPP NR
///        BG1/BG2 LDPC codewords (`Z <= 384`).
///
/// Exploits the disjointness of the $Z$ lifted parity checks within each base
/// row `rb` to process $Z$-element contiguous slices without CSR index gathers,
/// enabling compiler AVX2 auto-vectorization while remaining **bit-identical**
/// to `mimo_ldpc_min_sum` on the expanded CSR graph.
///
/// @param z_lift      3GPP lifting size $Z \in [1, 384]$.
/// @param mb          Number of active base-graph check rows ($m_b \le 46$).
/// @param nb          Number of base-graph variable columns ($n_b \in \{52, 68\}$).
/// @param base_graph  Column-major `mb x nb` shift table (`-1` = zero block,
///                    `>= 0` = right-circulant shift modulo `z_lift`).
/// @return Number of executed full sweeps in `[1, iterations]`, or `-1` on invalid input.
int mimo_ldpc_min_sum_qc(int z_lift, int mb, int nb, const int* base_graph,
                         const double* channel, int iterations, int rule,
                         double parameter, int early_stop,
                         double* final_beliefs, double* messages);

/// @brief Single-codeword sum-product (exact `phi` check rule) reference counterpart
///        to `mimo_ldpc_min_sum` with optional syndrome early stopping.
int mimo_ldpc_sum_product(int variables, int checks, const std::int32_t* offsets,
                          const std::int32_t* indices, const double* channel,
                          int iterations, int early_stop, double check_clip,
                          double* final_beliefs);

} // extern "C"
