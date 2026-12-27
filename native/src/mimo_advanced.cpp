// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
/// @file mimo_advanced.cpp
/// @brief Implementation of single-pass nonlinear tree/subspace, matrix-inversion-free
///        linear, and message-passing soft-output MIMO detectors (`STS-SD`,
///        `LFSD`, `FlexCore`, `SUMIS`, `CG-LMMSE`, `GS-LMMSE`, `SVD-OAMP`, `AMP`).
///
/// See `mimo_advanced.hpp` for algorithmic citations and
/// `test/mimo_advanced_checks.cpp` for validation against `exact_app`
/// and `exhaustive_maxlog`.
///
/// ### Monograph Detector Taxonomy & Archived Phase-1 Baselines
/// Across the 3GPP NR PUSCH multi-user receiver study, every retained detector
/// processes each scheduled data resource element (RE)
/// $\mathbf{y} = H \mathbf{s} + \mathbf{n}$ in a **single forward pass** and
/// delivers bit log-likelihood ratios (LLRs) to an independent per-UE QC-LDPC
/// decoder:
/// - **Method 1 (`LMMSE`, `mimo_detector.cpp`)**: Exact Cholesky soft-LMMSE
///   anchor ($O(M U^2 + U^3)$ per tone, $O(M U + U^2)$ per RE).
/// - **Method 2 (`CG-LMMSE`, Section 5 below)**: Jacobi-preconditioned Conjugate
///   Gradient on $(I_U + G)\boldsymbol{\mu} = \tilde{\mathbf{z}}$ with shared
///   `[0/1]` Padé-resummed second-order Schur post-SINR estimation.
/// - **Method 3 (`GS-LMMSE`, Section 5 below)**: Forward-sweep Gauss-Seidel
///   relaxation $(D + L_{\text{str}})\boldsymbol{\mu}^{(t)} = \tilde{\mathbf{z}} - L_{\text{str}}^H \boldsymbol{\mu}^{(t-1)}$
///   with zero per-RE divisions and unconditional Ostrowski-Reich convergence.
/// - **Method 4 (`EP`, `mimo_detector.cpp`)** & **SUMIS (Section 4 below)**:
///   Gaussian expectation propagation (with `0.01` cavity variance floor) and
///   two-stage real-PAM subspace marginalization with rank-$n_s$ Woodbury downdate.
/// - **Method 5 (`K-best`, `mimo_study.cpp`)** & **Tree Family (`STS-SD`, `LFSD`,
///   `FlexCore`, Sections 1–3 below)**: QR-domain tree detectors with separable
///   1-D PAM Schnorr-Euchner / Young-tableau enumeration.
/// - **Method 6 (`SVD-OAMP`, Section 6 below)**: Per-tone eigenspace Orthogonal
///   AMP diagonalizing $G_{\text{raw}} = H^H H = V \Xi V^H$ once per tone via
///   Rutishauser's cyclic complex Jacobi solver so per-RE iterations execute in
///   $O(U^2)$ MACs with exact componentwise zero self-feedback.
/// - **Method 7 (`AMP`, Section 7 below)**: Matrix-free Bayesian AMP ($2 M U$
///   CMACs/iter) with scalar Marchenko-Pastur Onsager correction and runaway
///   norm guard ($10^{60}$), retained to quantify Onsager breakdown on correlated
///   3GPP planar arrays.
///
/// Five Phase-1 diagnostic baselines in `mimo_detector.cpp` / `mimo_study.cpp`
/// were screened on the CDL-C benchmark and archived outside the Phase-2 set:
/// - **`Ordered MMSE-SIC`**: Hard-decision error propagation and uncalibrated
///   residual variance cause severe LLR overconfidence ($5.1 \times 10^3$
///   wrong-sign $|L| \ge 50$ bits/Mbit at $16\text{ dB}$), losing to linear `LMMSE`.
/// - **`Soft MMSE-PIC IDD`**: Outer detector-LDPC turbo iterations violate the
///   single-pass latency budget and exceed the single-pass BICM boundary.
/// - **`DARE`**: Fixed heuristic pruning radius $\Delta$ loses counter-hypotheses
///   under fading/near-far spread or suffers unbounded candidate growth.
/// - **`NKR` / `Adaptive NKR`**: Unclipped depth-first sphere radius lacks a
///   polynomial node bound, exhausting the per-RE budget and falling back to `K-best`.
/// - **`COIL`**: Pairwise Ising bit couplings tie all UEs into a joint multi-user
///   factor graph requiring slow joint SPA decoding without early stopping.
///
/// ### Shared Mathematical & Software Conventions
/// 1. **Bit LLR Sign & Ordering:**
///    Every detector writes $\text{LLR}(b) = \log \frac{P(b = 0 \mid \mathbf{y})}{P(b = 1 \mid \mathbf{y})}$
///    (positive favors bit `0`), stored **layer-major, MSB-first** according to
///    the 3GPP TS 38.211 Gray-coded square QAM bit label.
/// 2. **Upper-Triangular Tree Model (`TreeModel`):**
///    Tree-search detectors (`STS-SD`, `LFSD`, `FlexCore`) orthogonalize the
///    column-permuted channel $H \Pi = Q R$ with $Q \in \mathbb{C}^{M \times U}$
///    column-orthonormal ($Q^H Q = I_U$) and $R \in \mathbb{C}^{U \times U}$
///    upper triangular having strictly positive real diagonal pivots ($R_{kk} > 0$).
///    Projected observations satisfy:
///      $$\tilde{\mathbf{y}} = Q^H \mathbf{y} = R \mathbf{s}_{\Pi} + \tilde{\mathbf{n}},
///        \qquad \tilde{\mathbf{n}} \sim \mathcal{CN}(\mathbf{0}, \sigma^2 I_U).$$
///    Row $k$ of $R$ corresponds to tree level $k$: level $U - 1$ is the root
///    (first detected layer) and level $0$ holds the leaves.
/// 3. **Euclidean Tree Metrics & Max-Log / Jacobian-Log Extraction:**
///    Partial path metrics accumulate unscaled squared Euclidean distances
///    $d(\mathbf{s}) = \|\tilde{\mathbf{y}} - R \mathbf{s}\|_2^2$. Under `tree_llr == 0`
///    (max-log), bit LLRs equal $(d_{\min}^{(1)} - d_{\min}^{(0)}) / \sigma^2$,
///    symmetrically clamped to $[-\text{clip}, +\text{clip}]$; bits lacking a
///    counter-hypothesis in the visited leaf set saturate at $\pm\text{clip}$.
///    `tree_llr == 1` applies the exact Jacobian logarithm (`log-sum-exp`) over
///    visited leaves, and `tree_llr == 2` folds sequential `max*` corrections
///    from an 8-entry lookup table (`maxstar_lut.hpp`).
/// 4. **Zero-Allocation Per-RE Execution:**
///    All per-RE search and matrix buffers reside in `thread_local` scratch
///    structures or fixed-capacity stack `std::array`s ($U \le 64$,
///    $\sqrt{|\mathcal{Q}|} \le 16$), keeping hot resource-element loops free of
///    heap allocations while remaining thread-safe across parallel campaigns.

#include "mimo_advanced.hpp"
#include "maxstar_lut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace nr_mimo {

// Trivially-destructible per-thread scratch accessor: avoids MinGW-w64 static
// TLS destructor heap faults (`tls_callback -> run_dtor_list`) at `std::thread`
// teardown while allocating at most one bounded scratch struct per OS thread.
template <typename T, int Tag = 0>
inline T& tls_scratch() {
    thread_local T* ptr = nullptr;
    if (!ptr) {
        ptr = new T();
    }
    return *ptr;
}

/// @brief Orthonormal QR tree representation $H \Pi = Q R$ for one subcarrier.
struct TreeModel {
    std::size_t layers = 0;                 ///< Number of spatial layers $U$.
    std::size_t antennas = 0;               ///< Number of BS receive antennas $M$.
    std::vector<Complex> upper;             ///< Upper-triangular $R \in \mathbb{C}^{U \times U}$ (row-major, $R_{kk} > 0$).
    std::vector<Complex> conjugate_q_trans; ///< $Q^H \in \mathbb{C}^{U \times M}$ (layer-major) for contiguous dot products.
    std::vector<std::size_t> layer;         ///< Permutation `layer[k]` = original transmitted UE index at tree level `k`.
};

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

/// @brief Extract bit `position` (`0` = MSB, `bits_per_symbol - 1` = LSB) from a QAM integer label.
inline int label_bit(int label, int position, int bits_per_symbol) {
    return (label >> (bits_per_symbol - 1 - position)) & 1;
}

/// @brief Invert an $n \times n$ complex Hermitian positive-definite matrix in
///        $\frac{1}{2} n^3$ complex MACs via Cholesky $A = L L^H$, forward
///        triangular inversion $L^{-1}$, and $A^{-1} = L^{-H} L^{-1}$.
Matrix hermitian_spd_inverse(const Matrix& matrix, NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t dim = matrix.rows;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    const double min_piv = minimum_reduced_pivot(prec);
    const double min_piv_sq = min_piv * min_piv;
    Matrix lower(dim, dim);
    std::vector<double> inv_diag(dim);

    // 1. Lower-triangular Cholesky factorization A = L * L^H.
    for (std::size_t row = 0; row < dim; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            Complex sum = matrix(row, col);
            for (std::size_t k = 0; k < col; ++k) {
                sum = exact_fp64
                    ? (sum - lower(row, k) * std::conj(lower(col, k)))
                    : quantize_core_complex(sum - quantize_core_complex(lower(row, k) * std::conj(lower(col, k)), prec), prec);
            }
            if (row == col) {
                double piv_re = sum.real();
                if (!exact_fp64 && (!std::isfinite(piv_re) || !std::isfinite(sum.imag()) || piv_re <= min_piv_sq)) {
                    piv_re = min_piv_sq;
                    sum = {min_piv_sq, 0.0};
                }
                if (!(piv_re > 0.0) || !std::isfinite(piv_re)) {
                    throw std::runtime_error("Normal matrix is not positive definite");
                }
                const double diag = exact_fp64 ? std::sqrt(piv_re) : quantize_core_scalar(std::sqrt(piv_re), prec);
                lower(row, row) = diag;
                inv_diag[row] = exact_fp64 ? (1.0 / diag) : quantize_core_scalar(1.0 / std::max(diag, min_piv), prec);
            } else {
                if (!exact_fp64 && (!std::isfinite(sum.real()) || !std::isfinite(sum.imag()))) {
                    sum = 0.0;
                }
                lower(row, col) = exact_fp64 ? (sum * inv_diag[col]) : quantize_core_complex(sum * inv_diag[col], prec);
            }
        }
    }

    // 2. Forward substitution for lower-triangular inverse L^-1.
    Matrix lower_inv(dim, dim);
    for (std::size_t col = 0; col < dim; ++col) {
        lower_inv(col, col) = inv_diag[col];
        for (std::size_t row = col + 1; row < dim; ++row) {
            Complex sum{};
            for (std::size_t k = col; k < row; ++k) {
                sum = exact_fp64
                    ? (sum + lower(row, k) * lower_inv(k, col))
                    : quantize_core_complex(sum + quantize_core_complex(lower(row, k) * lower_inv(k, col), prec), prec);
            }
            lower_inv(row, col) = exact_fp64 ? (-sum * inv_diag[row]) : quantize_core_complex(-sum * inv_diag[row], prec);
        }
    }

    // 3. Hermitian outer product A^-1 = (L^-1)^H * L^-1 on the lower triangle.
    Matrix inverse(dim, dim);
    for (std::size_t row = 0; row < dim; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            Complex sum{};
            for (std::size_t k = row; k < dim; ++k) {
                sum = exact_fp64
                    ? (sum + std::conj(lower_inv(k, row)) * lower_inv(k, col))
                    : quantize_core_complex(sum + quantize_core_complex(std::conj(lower_inv(k, row)) * lower_inv(k, col), prec), prec);
            }
            inverse(row, col) = sum;
            if (row != col) {
                inverse(col, row) = std::conj(sum);
            }
        }
    }
    return inverse;
}

/// @brief Modified Gram-Schmidt QR decomposition of `channel` with columns
///        permuted according to `order` (`order[k]` is placed on tree level `k`).
///
/// Stores columns contiguously as `U` vectors of length `M` during orthogonalization
/// and writes `Q^H` directly in layer-major order so per-RE projections `Q^H y`
/// execute as `U` contiguous length-`M` inner products.
TreeModel ordered_qr(const Matrix& channel, const std::vector<std::size_t>& order,
                     NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t antenna_count = channel.rows;
    const std::size_t layer_count = channel.columns;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    const double min_piv = minimum_reduced_pivot(prec);
    std::vector<Complex> q_columns(layer_count * antenna_count);
    for (std::size_t k = 0; k < layer_count; ++k) {
        Complex* dst_col = &q_columns[k * antenna_count];
        const std::size_t src_layer = order[k];
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            dst_col[ant] = channel(ant, src_layer);
        }
    }

    TreeModel tree;
    tree.layers = layer_count;
    tree.antennas = antenna_count;
    tree.layer = order;
    tree.upper.assign(layer_count * layer_count, Complex{});

    for (std::size_t i = 0; i < layer_count; ++i) {
        Complex* qi = &q_columns[i * antenna_count];
        double squared_norm = 0.0;
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            squared_norm = exact_fp64
                ? (squared_norm + std::norm(qi[ant]))
                : quantize_core_scalar(squared_norm + quantize_core_scalar(std::norm(qi[ant]), prec), prec);
        }
        double norm = exact_fp64 ? std::sqrt(squared_norm) : quantize_core_scalar(std::sqrt(std::max(squared_norm, 0.0)), prec);
        if (!exact_fp64 && (!std::isfinite(norm) || norm <= min_piv)) {
            norm = min_piv;
        }
        if (!(norm > 0.0)) {
            throw std::invalid_argument("Rank-deficient channel in tree preprocessing");
        }
        tree.upper[i * layer_count + i] = exact_fp64 ? norm : std::max(quantize_sram_scalar(norm, prec), min_piv);
        const double inv_norm = exact_fp64 ? (1.0 / norm) : quantize_core_scalar(1.0 / norm, prec);
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            qi[ant] = exact_fp64 ? (qi[ant] * inv_norm) : quantize_core_complex(qi[ant] * inv_norm, prec);
        }
        for (std::size_t j = i + 1; j < layer_count; ++j) {
            Complex* qj = &q_columns[j * antenna_count];
            Complex projection{};
            for (std::size_t ant = 0; ant < antenna_count; ++ant) {
                projection = exact_fp64
                    ? (projection + std::conj(qi[ant]) * qj[ant])
                    : quantize_core_complex(projection + quantize_core_complex(std::conj(qi[ant]) * qj[ant], prec), prec);
            }
            tree.upper[i * layer_count + j] = exact_fp64 ? projection : quantize_sram_complex(projection, prec);
            for (std::size_t ant = 0; ant < antenna_count; ++ant) {
                qj[ant] = exact_fp64
                    ? (qj[ant] - projection * qi[ant])
                    : quantize_core_complex(qj[ant] - quantize_core_complex(projection * qi[ant], prec), prec);
            }
        }
    }

    tree.conjugate_q_trans.resize(layer_count * antenna_count);
    for (std::size_t k = 0; k < layer_count; ++k) {
        const Complex* qk = &q_columns[k * antenna_count];
        Complex* qh_row = &tree.conjugate_q_trans[k * antenna_count];
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            qh_row[ant] = exact_fp64 ? std::conj(qk[ant]) : quantize_sram_complex(std::conj(qk[ant]), prec);
        }
    }
    return tree;
}

/// @brief Single-pass Sorted QR Decomposition (SQRD; Wübben et al., *IEEE
///        Commun. Lett.*, 2001).
///
/// At step `i = 0 .. U - 1` (from leaf level `0` up to root level `U - 1`),
/// selects the remaining column with minimum residual norm so the strongest,
/// best-conditioned streams land near the root (`U - 1`), maximizing early
/// tree pruning in STS-SD and FlexCore. Updates residual squared column norms
/// in place during orthogonalization, avoiding a second QR pass.
TreeModel sorted_qr(const Matrix& channel, NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t antenna_count = channel.rows;
    const std::size_t layer_count = channel.columns;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    const double min_piv = minimum_reduced_pivot(prec);
    std::vector<Complex> q_columns(layer_count * antenna_count);
    std::vector<double> residual_sq_norms(layer_count, 0.0);

    for (std::size_t k = 0; k < layer_count; ++k) {
        Complex* col = &q_columns[k * antenna_count];
        double sq_norm = 0.0;
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            col[ant] = channel(ant, k);
            sq_norm = exact_fp64
                ? (sq_norm + std::norm(col[ant]))
                : quantize_core_scalar(sq_norm + quantize_core_scalar(std::norm(col[ant]), prec), prec);
        }
        residual_sq_norms[k] = sq_norm;
    }

    TreeModel tree;
    tree.layers = layer_count;
    tree.antennas = antenna_count;
    tree.layer.resize(layer_count);
    std::iota(tree.layer.begin(), tree.layer.end(), 0);
    tree.upper.assign(layer_count * layer_count, Complex{});

    for (std::size_t i = 0; i < layer_count; ++i) {
        std::size_t best_col = i;
        double smallest_sq_norm = kInfinity;
        for (std::size_t j = i; j < layer_count; ++j) {
            if (residual_sq_norms[j] < smallest_sq_norm) {
                smallest_sq_norm = residual_sq_norms[j];
                best_col = j;
            }
        }
        if (best_col != i) {
            std::swap_ranges(&q_columns[i * antenna_count],
                             &q_columns[(i + 1) * antenna_count],
                             &q_columns[best_col * antenna_count]);
            for (std::size_t prev_row = 0; prev_row < i; ++prev_row) {
                std::swap(tree.upper[prev_row * layer_count + i],
                          tree.upper[prev_row * layer_count + best_col]);
            }
            std::swap(residual_sq_norms[i], residual_sq_norms[best_col]);
            std::swap(tree.layer[i], tree.layer[best_col]);
        }

        // Recompute the exact Euclidean norm of the chosen pivot column so
        // R_ii is free of accumulated subtraction roundoff.
        Complex* qi = &q_columns[i * antenna_count];
        double exact_sq_norm = 0.0;
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            exact_sq_norm = exact_fp64
                ? (exact_sq_norm + std::norm(qi[ant]))
                : quantize_core_scalar(exact_sq_norm + quantize_core_scalar(std::norm(qi[ant]), prec), prec);
        }
        double norm = exact_fp64 ? std::sqrt(exact_sq_norm)
                                 : quantize_core_scalar(std::sqrt(std::max(exact_sq_norm, 0.0)), prec);
        if (!exact_fp64 && (!std::isfinite(norm) || norm <= min_piv)) {
            norm = min_piv;
        }
        if (!(norm > 0.0)) {
            throw std::invalid_argument("Rank-deficient channel in tree preprocessing");
        }
        tree.upper[i * layer_count + i] = exact_fp64 ? norm : std::max(quantize_sram_scalar(norm, prec), min_piv);
        const double inv_norm = exact_fp64 ? (1.0 / norm) : quantize_core_scalar(1.0 / norm, prec);
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            qi[ant] = exact_fp64 ? (qi[ant] * inv_norm) : quantize_core_complex(qi[ant] * inv_norm, prec);
        }

        // Project remaining columns orthogonal to qi and refresh their norms.
        for (std::size_t j = i + 1; j < layer_count; ++j) {
            Complex* qj = &q_columns[j * antenna_count];
            Complex projection{};
            for (std::size_t ant = 0; ant < antenna_count; ++ant) {
                projection = exact_fp64
                    ? (projection + std::conj(qi[ant]) * qj[ant])
                    : quantize_core_complex(projection + quantize_core_complex(std::conj(qi[ant]) * qj[ant], prec), prec);
            }
            tree.upper[i * layer_count + j] = exact_fp64 ? projection : quantize_sram_complex(projection, prec);
            double updated_sq_norm = 0.0;
            for (std::size_t ant = 0; ant < antenna_count; ++ant) {
                qj[ant] = exact_fp64
                    ? (qj[ant] - projection * qi[ant])
                    : quantize_core_complex(qj[ant] - quantize_core_complex(projection * qi[ant], prec), prec);
                updated_sq_norm = exact_fp64
                    ? (updated_sq_norm + std::norm(qj[ant]))
                    : quantize_core_scalar(updated_sq_norm + quantize_core_scalar(std::norm(qj[ant]), prec), prec);
            }
            residual_sq_norms[j] = updated_sq_norm;
        }
    }

    tree.conjugate_q_trans.resize(layer_count * antenna_count);
    for (std::size_t k = 0; k < layer_count; ++k) {
        const Complex* qk = &q_columns[k * antenna_count];
        Complex* qh_row = &tree.conjugate_q_trans[k * antenna_count];
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            qh_row[ant] = exact_fp64 ? std::conj(qk[ant]) : quantize_sram_complex(std::conj(qk[ant]), prec);
        }
    }
    return tree;
}

/// @brief Fixed-Complexity Sphere Decoder (FSD) channel ordering and QR
///        factorization (Barbero and Thompson, *IEEE TWC*, 2008).
///
/// Selects columns from the root (`level = U - 1`) down to the leaf (`level = 0`):
/// - On the `full_levels` fully expanded root levels (`U - 1 - level < full_levels`),
///   picks the remaining layer with the **largest** zero-forcing noise
///   amplification $\text{diag}((H_{\mathcal{S}}^H H_{\mathcal{S}})^{-1})$ so
///   exhaustive $|Q|$-ary branching resolves the worst-conditioned stream(s).
/// - On single-child levels below, picks the remaining layer with the **smallest**
///   noise amplification so decision-directed PAM slicing sees maximum post-SINR.
///
/// **Fast Schur-Complement Downdate ($O(M U^2 + U^3)$ vs. $O(M U^3 + U^4)$):**
/// By block matrix inversion of $H_{\mathcal{S}}^H H_{\mathcal{S}}$, removing
/// layer $p$ from the active set $\mathcal{S}$ updates the inverse Gram matrix
/// of $\mathcal{S} \setminus \{p\}$ via a rank-1 Schur complement:
///   $$(H_{\mathcal{S}\setminus\{p\}}^H H_{\mathcal{S}\setminus\{p\}})^{-1}
///       = C_{\mathcal{S}\setminus\{p\}} - \frac{c_p c_p^H}{C_{pp}},$$
/// requiring only one initial $U \times U$ inversion plus $O(k^2)$ updates.
TreeModel fsd_ordered_qr(const Matrix& channel, std::size_t full_levels, const Matrix* precomputed_gram,
                         NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t layer_count = channel.columns;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    const double min_piv = minimum_reduced_pivot(prec);
    Matrix local_gram;
    if (!precomputed_gram) {
        if (exact_fp64) {
            local_gram = hermitian_gram(channel);
        } else {
            local_gram = Matrix(layer_count, layer_count);
            for (std::size_t ant = 0; ant < channel.rows; ++ant) {
                const Complex* h_row = &channel.values[ant * layer_count];
                for (std::size_t r = 0; r < layer_count; ++r) {
                    const Complex conj_hr = std::conj(h_row[r]);
                    for (std::size_t c = 0; c <= r; ++c) {
                        local_gram(r, c) = quantize_core_complex(
                            local_gram(r, c) + quantize_core_complex(conj_hr * h_row[c], prec), prec);
                    }
                }
            }
            for (std::size_t r = 0; r < layer_count; ++r) {
                for (std::size_t c = 0; c < r; ++c) {
                    local_gram(c, r) = std::conj(local_gram(r, c));
                }
            }
        }
    }
    const Matrix& gram = precomputed_gram ? *precomputed_gram : local_gram;
    Matrix inv_gram = hermitian_spd_inverse(gram, prec);

    std::vector<std::size_t> remaining(layer_count);
    std::vector<std::size_t> order(layer_count);
    std::iota(remaining.begin(), remaining.end(), 0);

    for (std::size_t level = layer_count; level-- > 0;) {
        const bool is_full_expansion_level = (layer_count - 1 - level) < full_levels;
        std::size_t chosen_pos = 0;
        for (std::size_t idx = 1; idx < remaining.size(); ++idx) {
            const double candidate_var = inv_gram(remaining[idx], remaining[idx]).real();
            const double current_var = inv_gram(remaining[chosen_pos], remaining[chosen_pos]).real();
            if (is_full_expansion_level ? (candidate_var > current_var) : (candidate_var < current_var)) {
                chosen_pos = idx;
            }
        }
        const std::size_t picked_layer = remaining[chosen_pos];
        order[level] = picked_layer;
        remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(chosen_pos));

        if (!remaining.empty()) {
            double pivot_diag = inv_gram(picked_layer, picked_layer).real();
            if (!exact_fp64 && (!std::isfinite(pivot_diag) || pivot_diag <= min_piv)) {
                pivot_diag = min_piv;
            }
            if (!(pivot_diag > 0.0) || !std::isfinite(pivot_diag)) {
                throw std::runtime_error("Nonpositive FSD Schur-complement pivot");
            }
            const double inv_pivot = exact_fp64 ? (1.0 / pivot_diag) : quantize_core_scalar(1.0 / pivot_diag, prec);
            for (std::size_t row : remaining) {
                const Complex scale = exact_fp64
                    ? (inv_gram(row, picked_layer) * inv_pivot)
                    : quantize_core_complex(inv_gram(row, picked_layer) * inv_pivot, prec);
                for (std::size_t col : remaining) {
                    inv_gram(row, col) = exact_fp64
                        ? (inv_gram(row, col) - scale * inv_gram(picked_layer, col))
                        : quantize_core_complex(inv_gram(row, col) - quantize_core_complex(scale * inv_gram(picked_layer, col), prec), prec);
                }
            }
        }
    }
    return ordered_qr(channel, order, prec);
}

/// @brief Compute the interference-cancelled scalar observation at tree level `k`:
///        $c_k = \tilde{y}_k - \sum_{j = k + 1}^{U - 1} R_{kj} s_j$.
inline Complex cancel_upper_interference(const TreeModel& tree, const std::vector<Complex>& projected_y,
                                         const std::vector<int>& path, const Constellation& qam,
                                         std::size_t level, NumericPrecision prec = NumericPrecision::fp64) {
    Complex cancelled = projected_y[level];
    const std::size_t layer_count = tree.layers;
    const Complex* upper_row = &tree.upper[level * layer_count];
    if (prec == NumericPrecision::fp64) {
        for (std::size_t j = level + 1; j < layer_count; ++j) {
            cancelled -= upper_row[j] * qam.symbols[path[j]];
        }
    } else {
        for (std::size_t j = level + 1; j < layer_count; ++j) {
            cancelled = quantize_core_complex(
                cancelled - quantize_core_complex(upper_row[j] * qam.symbols[path[j]], prec), prec);
        }
    }
    return cancelled;
}

/// @brief Ascending Schnorr-Euchner 1-D PAM level order and squared 1-D distances
///        $(c_{\text{coord}} - R_{kk} a_m)^2$ for real positive pivot $R_{kk} > 0$.
///
/// Because `axis_levels` is a uniform grid (`side <= 16` for up to 256-QAM),
/// rounding `target_coord / R_{kk}` locates the nearest PAM index in $O(1)$ time,
/// and a two-pointer zigzag walk enumerates all remaining levels in strictly
/// non-decreasing distance order without calling `std::sort`.
struct PamAxisOrder {
    std::array<double, 16> squared_distance;
    std::array<int, 16> pam_index;
};

/// Order the PAM levels of one axis by distance to `target_coord / r_kk`.
inline PamAxisOrder sort_pam_axis(double target_coord, double r_kk, const std::vector<double>& axis_levels,
                                  NumericPrecision prec = NumericPrecision::fp64) {
    const int side = static_cast<int>(axis_levels.size());
    const double lowest_level = axis_levels[0];
    const double level_step = axis_levels[1] - lowest_level;
    const double unscaled_coord = quantize_core_scalar(target_coord / r_kk, prec);
    const int nearest = std::clamp(
        static_cast<int>(std::round((unscaled_coord - lowest_level) / level_step)), 0, side - 1);

    PamAxisOrder order{};
    order.pam_index[0] = nearest;
    const double diff0 = quantize_core_scalar(target_coord - quantize_core_scalar(r_kk * axis_levels[nearest], prec), prec);
    order.squared_distance[0] = quantize_core_scalar(diff0 * diff0, prec);

    int left = nearest - 1;
    int right = nearest + 1;
    for (int rank = 1; rank < side; ++rank) {
        int pick = 0;
        if (right == side) {
            pick = left--;
        } else if (left < 0) {
            pick = right++;
        } else {
            const double dist_left = std::abs(quantize_core_scalar(target_coord - quantize_core_scalar(r_kk * axis_levels[left], prec), prec));
            const double dist_right = std::abs(quantize_core_scalar(target_coord - quantize_core_scalar(r_kk * axis_levels[right], prec), prec));
            pick = (dist_left <= dist_right) ? left-- : right++;
        }
        order.pam_index[rank] = pick;
        const double diff = quantize_core_scalar(target_coord - quantize_core_scalar(r_kk * axis_levels[pick], prec), prec);
        order.squared_distance[rank] = quantize_core_scalar(diff * diff, prec);
    }
    return order;
}

/// @brief Per-bit metric accumulator over a visited leaf candidate list.
///
/// Supports three soft-output rules (`DetectorOptions::tree_llr`):
/// - `0` (`maxlog`): tracks $\min_{\mathbf{s}: b=0} d(\mathbf{s})$ and
///   $\min_{\mathbf{s}: b=1} d(\mathbf{s})$.
/// - `1` (`logsumexp`): maintains shifted partition sums
///   $\sum \exp(-(d - d_{\min}) / \sigma^2)$ to form exact list log-sum-exp LLRs.
/// - `2` (`maxstar_lut`): folds $-d / \sigma^2$ sequentially through the 8-entry
///   Jacobian-logarithm lookup table (`maxstar_lut`).
struct ListMinima {
    std::vector<std::array<double, 2>> minima;
    std::vector<std::array<double, 2>> sums;
    int rule = 0;
    bool exact_lse = false;
    double noise = 1.0;

    void reset(std::size_t total_bits, int llr_rule, double noise_variance) {
        rule = llr_rule;
        exact_lse = (llr_rule == 1);
        noise = noise_variance;
        minima.assign(total_bits, {kInfinity, kInfinity});
        if (rule == 1) {
            sums.assign(total_bits, {0.0, 0.0});
        } else if (rule == 2) {
            sums.assign(total_bits, {-kInfinity, -kInfinity});
        }
    }

    void record_leaf(const std::vector<int>& path, double metric, int bits_per_symbol) {
        const std::size_t layer_count = path.size();
        if (rule == 2) {
            const double neg_scaled_metric = -metric / noise;
            for (std::size_t k = 0; k < layer_count; ++k) {
                const int symbol_label = path[k];
                for (int b = 0; b < bits_per_symbol; ++b) {
                    const int bit_val = label_bit(symbol_label, b, bits_per_symbol);
                    minima[k * bits_per_symbol + b][bit_val] =
                        std::min(minima[k * bits_per_symbol + b][bit_val], metric);
                    sums[k * bits_per_symbol + b][bit_val] =
                        maxstar_lut(sums[k * bits_per_symbol + b][bit_val], neg_scaled_metric);
                }
            }
            return;
        }
        if (exact_lse) {
            const double inv_noise = 1.0 / noise;
            for (std::size_t k = 0; k < layer_count; ++k) {
                const int symbol_label = path[k];
                for (int b = 0; b < bits_per_symbol; ++b) {
                    const int bit_val = label_bit(symbol_label, b, bits_per_symbol);
                    double& best_metric = minima[k * bits_per_symbol + b][bit_val];
                    double& scaled_sum = sums[k * bits_per_symbol + b][bit_val];
                    if (metric < best_metric) {
                        scaled_sum = (std::isfinite(best_metric)
                                          ? scaled_sum * std::exp((metric - best_metric) * inv_noise)
                                          : 0.0) + 1.0;
                        best_metric = metric;
                    } else {
                        scaled_sum += std::exp((best_metric - metric) * inv_noise);
                    }
                }
            }
            return;
        }
        for (std::size_t k = 0; k < layer_count; ++k) {
            const int symbol_label = path[k];
            for (int b = 0; b < bits_per_symbol; ++b) {
                double& best_metric =
                    minima[k * bits_per_symbol + b][label_bit(symbol_label, b, bits_per_symbol)];
                best_metric = std::min(best_metric, metric);
            }
        }
    }

    void write_llrs(const TreeModel& tree, int bits_per_symbol, double noise_variance,
                    double clip, std::vector<double>& llrs) const {
        const double inv_noise = 1.0 / noise_variance;
        for (std::size_t k = 0; k < tree.layers; ++k) {
            for (int b = 0; b < bits_per_symbol; ++b) {
                const auto& bit_min = minima[k * bits_per_symbol + b];
                double llr = (std::isfinite(bit_min[0]) && std::isfinite(bit_min[1]))
                                 ? (bit_min[1] - bit_min[0]) * inv_noise
                             : std::isfinite(bit_min[0]) ? clip : -clip;
                if (exact_lse && std::isfinite(bit_min[0]) && std::isfinite(bit_min[1])) {
                    llr += std::log(sums[k * bits_per_symbol + b][0])
                         - std::log(sums[k * bits_per_symbol + b][1]);
                }
                if (rule == 2 && std::isfinite(bit_min[0]) && std::isfinite(bit_min[1])) {
                    llr = sums[k * bits_per_symbol + b][0] - sums[k * bits_per_symbol + b][1];
                }
                llrs[tree.layer[k] * bits_per_symbol + b] = std::clamp(llr, -clip, clip);
            }
        }
    }
};

// =============================================================================
// 1. Single-Tree-Search Soft-Output Sphere Decoder (STS-SD, Studer et al. 2008)
// =============================================================================

/// @brief Thread-local search state for STS-SD using lazy 2-D PAM Young-tableau
///        enumeration per tree level.
///
/// Because $R_{kk} > 0$ is real, the 2-D child distance decomposes into a sum of
/// two sorted 1-D arrays:
///   $$d_k(u, v) = d_{\text{base}} + \text{inphase\_order.dist}[u] + \text{quadrature\_order.dist}[v].$$
/// This forms a row- and column-monotone Young tableau: cell `(0, 0)` is the
/// Schnorr-Euchner nearest symbol, popping `(u, v)` unlocks `(u, v + 1)` (and
/// `(u + 1, 0)` when `v == 0`), so at most `side <= 16` frontier entries ever
/// coexist per level—eliminating $O(|Q| \log |Q|)$ full-constellation sorting.
struct StsScratch {
    struct FrontierCell {
        double metric;
        int label;
        int col_rank;
        int row_rank;
    };
    struct LevelState {
        PamAxisOrder inphase_order;
        PamAxisOrder quadrature_order;
        double base_metric = 0.0;
        std::array<FrontierCell, 16> frontier{};
        int frontier_count = 0;
    };
    std::vector<LevelState> levels;
    std::vector<int> path;
    std::vector<int> ml_path;
    std::vector<double> counter_metric; ///< $\bar{\lambda}_{k,b}$: best counter-hypothesis metric per bit.
    std::vector<double> max_bar_below;  ///< `max_bar_below[k]` = $\max_{j < k, b} \bar{\lambda}_{j,b}$.
};

/// @brief Depth-first Schnorr-Euchner Single-Tree-Search Sphere Decoder (`STS-SD`;
///        Studer, Burg, and Bölcskei, *IEEE JSAC*, vol. 26, no. 2, Feb. 2008,
///        Secs. III-B & IV, Eq. 13) with dynamic LLR-clipping radius contraction
///        and a hard per-RE visited-node cap `budget`.
///
/// ### Single-Tree Max-Log Counter-Hypothesis Administration
/// Unlike naive repeated-tree sphere decoding (which runs $1 + U Q_m$ separate
/// ML searches per RE), `STS-SD` finds the maximum-likelihood leaf metric
/// $\lambda^{\text{ML}} = d(\mathbf{s}^{\text{ML}})$ **and** every bit's best
/// counter-hypothesis metric $\bar{\lambda}_{k,b} = \min_{\mathbf{s}: b_{k,b}(\mathbf{s}) \ne b_{k,b}(\mathbf{s}^{\text{ML}})} d(\mathbf{s})$
/// during a **single** depth-first tree traversal:
/// 1. **Leaf Update Rule:** When a leaf $\mathbf{s}$ arrives with metric
///    $d(\mathbf{s}) < \lambda^{\text{ML}}$, the old ML hypothesis $\mathbf{s}^{\text{ML}}$
///    becomes a valid counter-hypothesis for every bit position $(k, b)$ where
///    $b_{k,b}(\mathbf{s}) \ne b_{k,b}(\mathbf{s}^{\text{ML}})$, so those bits
///    inherit $\bar{\lambda}_{k,b} \leftarrow \lambda^{\text{ML}}$ before
///    promoting $\mathbf{s}^{\text{ML}} \leftarrow \mathbf{s}$ and
///    $\lambda^{\text{ML}} \leftarrow d(\mathbf{s})$. Built-in LLR clipping
///    (Studer et al., Eq. 13) immediately tightens every counter-hypothesis
///    bound to $\bar{\lambda}_{k,b} \leftarrow \min(\bar{\lambda}_{k,b},\, \lambda^{\text{ML}} + L_{\max}\sigma^2)$,
///    shrinking the active search sphere without losing any LLR fidelity within
///    $[-L_{\max}, +L_{\max}]$. Otherwise ($d(\mathbf{s}) \ge \lambda^{\text{ML}}$),
///    $\bar{\lambda}_{k,b} \leftarrow \min(\bar{\lambda}_{k,b},\, d(\mathbf{s}))$
///    on all bits differing from $\mathbf{s}^{\text{ML}}$.
/// 2. **Active Pruning Radius at Interior Level $k$:** A partial path
///    $(s_k, \dots, s_{U-1})$ can only improve $\lambda^{\text{ML}}$ or a
///    counter-hypothesis belonging to:
///    - any bit $(j, b)$ in the undecided levels $j < k$ (captured in $O(1)$ by
///      the precomputed prefix maximum `max_below[k]` $= \max_{j < k, b} \bar{\lambda}_{j,b}$), or
///    - a decided bit $(j, b)$ at $j \ge k$ that *already* differs from
///      $s_j^{\text{ML}}$.
///    Whenever the partial metric exceeds the maximum over this active set
///    $\mathcal{A}(s_k, \dots, s_{U-1})$, the subtree cannot alter any clipped
///    output LLR and is pruned soundly.
/// 3. **Monotone Sibling Cutoff & Node Budget:** Because the 2-D PAM Young
///    tableau pops siblings at level $k$ in strictly non-decreasing metric order,
///    any pop exceeding the global maximum $\max_{j,b} \bar{\lambda}_{j,b}$
///    (`max_below[U]`) immediately discards the remaining level frontier. If
///    `visited_nodes` reaches `budget`, `result.used_fallback = true` is
///    recorded and LLRs are emitted from the best metrics found so far.
void sts_sphere(const TreeModel& tree, const std::vector<Complex>& projected_y,
                const Constellation& qam, double noise, double clip,
                std::uint32_t budget, Detection& result,
                NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t layer_count = tree.layers;
    const int bits_per_symbol = qam.bits_per_symbol;
    const int side = static_cast<int>(qam.axis_levels.size());
    const std::size_t total_bits = layer_count * bits_per_symbol;
    const double clip_metric = clip * noise;
    const auto* axis_grid = qam.axis_labels.data();

    auto& scratch = tls_scratch<StsScratch, 1>();
    scratch.levels.resize(layer_count);
    scratch.path.assign(layer_count, 0);
    scratch.ml_path.assign(layer_count, 0);
    scratch.counter_metric.assign(total_bits, kInfinity);
    scratch.max_bar_below.assign(layer_count + 1, 0.0);

    auto& path = scratch.path;
    auto& ml_path = scratch.ml_path;
    auto& bar = scratch.counter_metric;
    auto& max_below = scratch.max_bar_below;
    double ml_metric = kInfinity;

    // `bar` changes only at leaves, so recomputing prefix maxima `max_below`
    // at leaves makes interior-node radius checks O(U - k) instead of O(U * Qm).
    const auto refresh_max_below = [&]() {
        for (std::size_t k = 0; k < layer_count; ++k) {
            double running_max = max_below[k];
            for (int b = 0; b < bits_per_symbol; ++b) {
                running_max = std::max(running_max, bar[k * bits_per_symbol + b]);
            }
            max_below[k + 1] = running_max;
        }
    };

    const auto push_frontier_cell = [&](StsScratch::LevelState& lvl, int col_rank, int row_rank) {
        if (col_rank >= side || row_rank >= side) {
            return;
        }
        const double candidate_metric = quantize_core_scalar(
            quantize_core_scalar(lvl.base_metric + lvl.inphase_order.squared_distance[col_rank], prec)
            + lvl.quadrature_order.squared_distance[row_rank], prec);
        if (std::isfinite(ml_metric) && candidate_metric > max_below[layer_count]) {
            return;
        }
        const int label = axis_grid[lvl.inphase_order.pam_index[col_rank] * side
                                  + lvl.quadrature_order.pam_index[row_rank]];
        lvl.frontier[lvl.frontier_count++] = {candidate_metric, label, col_rank, row_rank};
    };

    const auto expand_level = [&](std::size_t k, double parent_metric) {
        auto& lvl = scratch.levels[k];
        const Complex cancelled = cancel_upper_interference(tree, projected_y, path, qam, k, prec);
        const double r_kk = tree.upper[k * layer_count + k].real();
        lvl.base_metric = parent_metric;
        lvl.inphase_order = sort_pam_axis(cancelled.real(), r_kk, qam.axis_levels, prec);
        lvl.quadrature_order = sort_pam_axis(cancelled.imag(), r_kk, qam.axis_levels, prec);
        lvl.frontier_count = 0;
        push_frontier_cell(lvl, 0, 0);
    };

    const auto pop_best_cell = [&](StsScratch::LevelState& lvl) {
        int best_idx = 0;
        for (int i = 1; i < lvl.frontier_count; ++i) {
            const auto& cand = lvl.frontier[i];
            const auto& best = lvl.frontier[best_idx];
            if (cand.metric < best.metric || (cand.metric == best.metric && cand.label < best.label)) {
                best_idx = i;
            }
        }
        const auto chosen = lvl.frontier[best_idx];
        lvl.frontier[best_idx] = lvl.frontier[--lvl.frontier_count];
        push_frontier_cell(lvl, chosen.col_rank, chosen.row_rank + 1);
        if (chosen.row_rank == 0) {
            push_frontier_cell(lvl, chosen.col_rank + 1, 0);
        }
        return chosen;
    };

    // Leaf update (Studer et al., Sec. III-B): either promote `path` to ML and
    // demote the previous ML into `bar` on differing bits, or tighten `bar`.
    const auto update_at_leaf = [&](double leaf_metric) {
        if (leaf_metric < ml_metric) {
            if (std::isfinite(ml_metric)) {
                for (std::size_t k = 0; k < layer_count; ++k) {
                    const int diff_bits = path[k] ^ ml_path[k];
                    for (int b = 0; b < bits_per_symbol; ++b) {
                        if (label_bit(diff_bits, b, bits_per_symbol)) {
                            bar[k * bits_per_symbol + b] = ml_metric;
                        }
                    }
                }
            }
            ml_metric = leaf_metric;
            ml_path = path;
            for (double& val : bar) {
                val = std::min(val, ml_metric + clip_metric);
            }
        } else {
            for (std::size_t k = 0; k < layer_count; ++k) {
                const int diff_bits = path[k] ^ ml_path[k];
                for (int b = 0; b < bits_per_symbol; ++b) {
                    if (label_bit(diff_bits, b, bits_per_symbol)) {
                        bar[k * bits_per_symbol + b] = std::min(bar[k * bits_per_symbol + b], leaf_metric);
                    }
                }
            }
        }
        refresh_max_below();
    };

    std::uint32_t visited_nodes = 0;
    std::size_t level = layer_count - 1;
    expand_level(level, 0.0);

    while (true) {
        auto& lvl = scratch.levels[level];
        if (lvl.frontier_count == 0) {
            if (level == layer_count - 1) {
                break;
            }
            ++level;
            continue;
        }
        const auto cell = pop_best_cell(lvl);
        const double metric = cell.metric;
        const int label = cell.label;

        if (std::isfinite(ml_metric)) {
            // Because Young-tableau pops are non-decreasing in metric, exceeding
            // the global maximum counter-hypothesis metric prunes all siblings.
            if (metric > max_below[layer_count]) {
                lvl.frontier_count = 0;
                continue;
            }
            // Studer's active pruning radius: maximum over all bits in levels
            // below `level`, plus bits in `level .. U - 1` that already flip ML.
            double radius = max_below[level];
            for (std::size_t j = level; j < layer_count; ++j) {
                const int diff_bits = (j == level ? label : path[j]) ^ ml_path[j];
                if (diff_bits == 0) {
                    continue;
                }
                for (int b = 0; b < bits_per_symbol; ++b) {
                    if (label_bit(diff_bits, b, bits_per_symbol)) {
                        radius = std::max(radius, bar[j * bits_per_symbol + b]);
                    }
                }
            }
            if (metric > radius) {
                continue;
            }
        }

        if (visited_nodes == budget) {
            result.used_fallback = true;
            break;
        }
        ++visited_nodes;
        path[level] = label;
        if (level == 0) {
            update_at_leaf(metric);
        } else {
            expand_level(level - 1, metric);
            --level;
        }
    }

    result.distance_evaluations = visited_nodes;
    result.llrs.assign(total_bits, 0.0);
    const double inv_noise = 1.0 / noise;
    for (std::size_t k = 0; k < layer_count; ++k) {
        for (int b = 0; b < bits_per_symbol; ++b) {
            const double magnitude = (bar[k * bits_per_symbol + b] - ml_metric) * inv_noise;
            const double signed_llr = (label_bit(ml_path[k], b, bits_per_symbol) == 0) ? magnitude : -magnitude;
            result.llrs[tree.layer[k] * bits_per_symbol + b] = std::clamp(signed_llr, -clip, clip);
        }
    }
}

// =============================================================================
// 2. List Fixed-Complexity Sphere Decoder (LFSD, Barbero & Thompson 2008)
// =============================================================================

/// @brief List Fixed-Complexity Sphere Decoder (`LFSD`; Barbero and Thompson,
///        *IEEE TWC*, vol. 7, no. 6, Jun. 2008).
///
/// ### Data-Independent Control Flow & Complexity Profile
/// Pairs with `fsd_ordered_qr()` (which places the `full_levels` streams with
/// largest zero-forcing noise amplification at the root $k = U - 1 \dots U - p$
/// and orders the remaining $U - p$ streams from smallest to largest conditional
/// noise amplification):
/// - **Exhaustive Root Expansion ($U - 1 - k < p$):** Evaluates all $|\mathcal{Q}|$
///   children by computing $2\sqrt{|\mathcal{Q}|}$ 1-D real/imaginary PAM squared
///   residuals (`inphase_sq_err`, `quadrature_sq_err`) and summing pairwise on
///   the stack, visiting branches in natural label order $0 \dots |\mathcal{Q}| - 1$
///   so non-associative sequential `max*` LUT reductions (`tree_llr == 2`)
///   remain deterministic.
/// - **Decision-Directed 1-D PAM Slicing ($U - 1 - k \ge p$):** Because
///   $R_{kk} > 0$ is real and positive, the exact Euclidean nearest QAM symbol
///   to $c_k / R_{kk}$ decouples into two $O(1)$ clamped integer roundings on
///   the uniform PAM grid (`nearest_inphase`, `nearest_quadrature`).
///
/// Total visited leaves equal $|\mathcal{Q}|^p$ unconditionally on every RE,
/// guaranteeing data-independent execution latency and full spatial diversity
/// order when $p \ge \lceil \sqrt{U} - 1 \rceil$.
void lfsd(const TreeModel& tree, const std::vector<Complex>& projected_y,
          const Constellation& qam, double noise, double clip,
          std::size_t full_levels, int llr_rule, Detection& result,
          NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t layer_count = tree.layers;
    const std::size_t alphabet_size = qam.symbols.size();
    const int bits_per_symbol = qam.bits_per_symbol;
    const int side = static_cast<int>(qam.axis_levels.size());
    const double lowest_level = qam.axis_levels[0];
    const double inv_step = 1.0 / (qam.axis_levels[1] - lowest_level);
    const auto* axis_levels = qam.axis_levels.data();
    const auto* axis_grid = qam.axis_labels.data();

    auto& path = tls_scratch<std::vector<int>, 2>();
    auto& leaf_list = tls_scratch<ListMinima, 2>();
    path.assign(layer_count, 0);
    leaf_list.reset(layer_count * bits_per_symbol, llr_rule, noise);

    std::uint32_t evaluations = 0;
    std::uint64_t leaf_count = 0;

    const auto descend = [&](auto&& self, std::size_t k, double parent_metric) -> void {
        const Complex cancelled = cancel_upper_interference(tree, projected_y, path, qam, k, prec);
        const double r_kk = tree.upper[k * layer_count + k].real();

        if (layer_count - 1 - k < full_levels) {
            // Full |Q|-ary expansion using separable 1-D squared errors (2*side
            // squares instead of |Q| complex norms).
            evaluations += static_cast<std::uint32_t>(alphabet_size);
            std::array<double, 16> inphase_sq_err{};
            std::array<double, 16> quadrature_sq_err{};
            for (int i = 0; i < side; ++i) {
                const double err_re = quantize_core_scalar(cancelled.real() - quantize_core_scalar(r_kk * axis_levels[i], prec), prec);
                const double err_im = quantize_core_scalar(cancelled.imag() - quantize_core_scalar(r_kk * axis_levels[i], prec), prec);
                inphase_sq_err[i] = quantize_core_scalar(err_re * err_re, prec);
                quadrature_sq_err[i] = quantize_core_scalar(err_im * err_im, prec);
            }
            // Scatter into natural symbol-label order 0 .. |Q| - 1 so sequential
            // lookup-table max* (`tree_llr == 2`) folds leaves in identical order.
            std::array<double, 256> step_dist_by_label{};
            for (int i = 0; i < side; ++i) {
                const double re_part = inphase_sq_err[i];
                for (int q = 0; q < side; ++q) {
                    step_dist_by_label[axis_grid[i * side + q]] = quantize_core_scalar(re_part + quadrature_sq_err[q], prec);
                }
            }
            for (std::size_t s = 0; s < alphabet_size; ++s) {
                path[k] = static_cast<int>(s);
                const double child_metric = quantize_core_scalar(parent_metric + step_dist_by_label[s], prec);
                if (k == 0) {
                    leaf_list.record_leaf(path, child_metric, bits_per_symbol);
                    ++leaf_count;
                } else {
                    self(self, k - 1, child_metric);
                }
            }
            return;
        }

        // Single-child Schnorr-Euchner level: because R_kk > 0 is real, the
        // closest 2-D QAM point is the independent 1-D PAM rounding of Re and Im.
        const double inv_r_kk = quantize_core_scalar(1.0 / r_kk, prec);
        const int nearest_inphase = std::clamp(
            static_cast<int>(std::round((quantize_core_scalar(cancelled.real() * inv_r_kk, prec) - lowest_level) * inv_step)),
            0, side - 1);
        const int nearest_quadrature = std::clamp(
            static_cast<int>(std::round((quantize_core_scalar(cancelled.imag() * inv_r_kk, prec) - lowest_level) * inv_step)),
            0, side - 1);
        const int sliced_label = axis_grid[nearest_inphase * side + nearest_quadrature];
        const double err_re = quantize_core_scalar(cancelled.real() - quantize_core_scalar(r_kk * axis_levels[nearest_inphase], prec), prec);
        const double err_im = quantize_core_scalar(cancelled.imag() - quantize_core_scalar(r_kk * axis_levels[nearest_quadrature], prec), prec);
        const double step_metric = quantize_core_scalar(quantize_core_scalar(err_re * err_re, prec)
                                                       + quantize_core_scalar(err_im * err_im, prec), prec);

        ++evaluations;
        path[k] = sliced_label;
        const double next_metric = quantize_core_scalar(parent_metric + step_metric, prec);
        if (k == 0) {
            leaf_list.record_leaf(path, next_metric, bits_per_symbol);
            ++leaf_count;
        } else {
            self(self, k - 1, next_metric);
        }
    };

    descend(descend, layer_count - 1, 0.0);
    result.distance_evaluations = evaluations;
    result.candidate_vectors = leaf_count;
    result.llrs.assign(layer_count * bits_per_symbol, 0.0);
    leaf_list.write_llrs(tree, bits_per_symbol, noise, clip, result.llrs);
}

// =============================================================================
// 3. FlexCore Parallel-Path Detector (Husmann et al., USENIX NSDI 2017)
// =============================================================================

/// @brief Analytical high-SNR square-QAM symbol error probability on tree level
///        `k` (Husmann et al., Eqs. 4 & 6, unit symbol energy $E_s = 1$):
///        $P_{e,k} = 2 (1 - 1 / \sqrt{|Q|}) \, \text{erfc}\!\left(\sqrt{\frac{3 R_{kk}^2}{2(|Q|-1)\sigma^2}}\right)$.
double level_symbol_error_prob(double pivot_r_kk, double noise, std::size_t alphabet_size) {
    const double q_size = static_cast<double>(alphabet_size);
    const double argument = std::sqrt(3.0 * pivot_r_kk * pivot_r_kk / (2.0 * (q_size - 1.0) * noise));
    const double pe = 2.0 * (1.0 - 1.0 / std::sqrt(q_size)) * std::erfc(argument);
    return std::clamp(pe, 1e-300, 0.999);
}

/// @brief Precomputed per-tone FlexCore schedule of `flexcore_paths` position
///        vectors, sorted lexicographically from root to leaf so adjacent paths
///        share common prefix calculations, plus `needed[k] = 1 + max_p p_k`.
struct FlexcorePlan {
    std::vector<std::array<std::uint8_t, 64>> positions;
    std::vector<std::size_t> needed;
};

/// @brief Select the `path_count` most probable rank-offset position vectors
///        $\mathbf{p} = (p_0, \dots, p_{U-1}) \in \{0, \dots, |\mathcal{Q}| - 1\}^U$
///        under Husmann et al.'s geometric symbol-error model
///        $P_c(\mathbf{p}) = \prod_{k=0}^{U-1} (1 - P_{e,k}) P_{e,k}^{p_k}$
///        (*USENIX NSDI*, 2017, Sec. 3.1.1).
///
/// ### Duplicate-Free Best-First Prefix-Tree Enumeration
/// Starting from the all-zero Schnorr-Euchner Babai path $\mathbf{p}^{(0)} = \mathbf{0}$
/// (whose log-score is $\sum_{k=0}^{U-1} \ln(1 - P_{e,k})$), incrementing coordinate
/// $w$ adds $\ln P_{e,w} < 0$ to the log-probability. Enforcing the canonical
/// monotonicity invariant `w <= current.max_increment_level` ensures every
/// multi-index $\mathbf{p}$ has a **unique** creation path in the priority queue
/// (requiring no hash set), while sorting the chosen `path_count` vectors
/// root-first lexicographically maximizes shared upper-tree interference
/// cancellation and Young-tableau prefix reuse in `flexcore()`.
FlexcorePlan flexcore_plan(const TreeModel& tree, double noise,
                           std::size_t alphabet_size, std::size_t path_count) {
    const std::size_t layer_count = tree.layers;
    std::vector<double> log_pe(layer_count);
    double all_zero_logp = 0.0;
    for (std::size_t k = 0; k < layer_count; ++k) {
        const double pe = level_symbol_error_prob(tree.upper[k * layer_count + k].real(), noise, alphabet_size);
        log_pe[k] = std::log(pe);
        all_zero_logp += std::log1p(-pe);
    }

    struct QueueNode {
        double logp;
        std::array<std::uint8_t, 64> ranks;
        std::size_t max_increment_level;
    };
    const auto lower_prob = [](const QueueNode& a, const QueueNode& b) { return a.logp < b.logp; };
    std::priority_queue<QueueNode, std::vector<QueueNode>, decltype(lower_prob)> pq(lower_prob);
    pq.push({all_zero_logp, {}, layer_count - 1});

    FlexcorePlan plan;
    plan.positions.reserve(path_count);
    while (plan.positions.size() < path_count && !pq.empty()) {
        QueueNode current = pq.top();
        pq.pop();
        // Non-increasing increment level `w <= max_increment_level` generates
        // every distinct position vector at most once without a visited set.
        for (std::size_t w = 0; w <= current.max_increment_level; ++w) {
            if (current.ranks[w] + 1u >= alphabet_size) {
                continue;
            }
            QueueNode child = current;
            ++child.ranks[w];
            child.logp += log_pe[w];
            child.max_increment_level = w;
            pq.push(child);
        }
        plan.positions.push_back(current.ranks);
    }

    // Root-first lexicographic order groups identical upper-tree prefixes.
    std::sort(plan.positions.begin(), plan.positions.end(), [layer_count](const auto& a, const auto& b) {
        for (std::size_t k = layer_count; k-- > 0;) {
            if (a[k] != b[k]) {
                return a[k] < b[k];
            }
        }
        return false;
    });

    plan.needed.assign(layer_count, 1);
    for (const auto& ranks : plan.positions) {
        for (std::size_t k = 0; k < layer_count; ++k) {
            plan.needed[k] = std::max<std::size_t>(plan.needed[k], ranks[k] + 1u);
        }
    }
    return plan;
}

/// @brief Execute the prepared `FlexCore` position-vector schedule for one RE
///        (Husmann et al., *USENIX NSDI*, 2017, Sec. 3.2), extended from hard
///        ML selection to soft leaf-list LLR extraction (`ListMinima`).
///
/// ### Prefix-Sharing & Lazy Young-Tableau Top-$K_k$ Extraction
/// Because `plan.positions` is sorted lexicographically from root (`U - 1`) to
/// leaf (`0`), consecutive position vectors $\mathbf{p}^{(m-1)}$ and $\mathbf{p}^{(m)}$
/// share an identical symbol prefix above their highest differing level
/// $k_{\text{div}}$ (`diverge_level`):
/// - Every level $j > k_{\text{div}}$ retains its decided symbol `path[j]` and
///   accumulated partial Euclidean distance `partial_metric[j]`.
/// - Even **at** level $k_{\text{div}}$ itself, the parent symbols
///   $(s_{k_{\text{div}}+1}, \dots, s_{U-1})$ did not change, so the cached
///   ordered child list `ranked_children[k_div]` remains valid and rank
///   `ranks[k_div]` is indexed in $O(1)$ without re-canceling interference!
/// - Only levels $k < k_{\text{div}}$ recompute $c_k = \tilde{y}_k - \sum_{j > k} R_{kj} s_j$
///   and extract the `plan.needed[k]` $= 1 + \max_m p_k^{(m)} \ll |\mathcal{Q}|$
///   closest QAM points via the 2-D PAM Young tableau (`required_ranks == 1`
///   short-circuits directly to $O(1)$ 1-D PAM rounding).
void flexcore(const TreeModel& tree, const FlexcorePlan& plan,
              const std::vector<Complex>& projected_y, const Constellation& qam,
              double noise, double clip, int llr_rule, Detection& result,
              NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t layer_count = tree.layers;
    const int bits_per_symbol = qam.bits_per_symbol;
    const int side = static_cast<int>(qam.axis_levels.size());
    const auto* axis_grid = qam.axis_labels.data();

    auto& ranked_children = tls_scratch<std::vector<std::vector<std::pair<double, int>>>, 3>();
    auto& path = tls_scratch<std::vector<int>, 3>();
    auto& partial_metric = tls_scratch<std::vector<double>, 3>();
    auto& leaf_list = tls_scratch<ListMinima, 3>();

    ranked_children.resize(layer_count);
    for (std::size_t k = 0; k < layer_count; ++k) {
        ranked_children[k].resize(plan.needed[k]);
    }
    path.assign(layer_count, 0);
    partial_metric.assign(layer_count + 1, 0.0);
    leaf_list.reset(layer_count * bits_per_symbol, llr_rule, noise);

    struct FrontierCell {
        double metric;
        int label;
        int col_rank;
        int row_rank;
    };

    const std::array<std::uint8_t, 64>* prev_ranks = nullptr;
    for (const auto& ranks : plan.positions) {
        // Find highest level where `ranks` diverges from `prev_ranks`; levels
        // strictly above `diverge_level` retain their symbols, and `ranked_children`
        // AT `diverge_level` remains valid because its parents did not change!
        std::size_t diverge_level = layer_count - 1;
        if (prev_ranks) {
            while ((*prev_ranks)[diverge_level] == ranks[diverge_level]) {
                --diverge_level;
            }
        }
        for (std::size_t k = diverge_level + 1; k-- > 0;) {
            auto& top_k_list = ranked_children[k];
            if (!prev_ranks || k < diverge_level) {
                const Complex cancelled = cancel_upper_interference(tree, projected_y, path, qam, k, prec);
                const double r_kk = tree.upper[k * layer_count + k].real();
                const auto inphase_order = sort_pam_axis(cancelled.real(), r_kk, qam.axis_levels, prec);
                const auto quadrature_order = sort_pam_axis(cancelled.imag(), r_kk, qam.axis_levels, prec);
                const std::size_t required_ranks = plan.needed[k];

                if (required_ranks == 1) {
                    // Fast O(1) path when every position vector requests rank 0 at level k.
                    top_k_list[0] = {
                        quantize_core_scalar(inphase_order.squared_distance[0] + quadrature_order.squared_distance[0], prec),
                        axis_grid[inphase_order.pam_index[0] * side + quadrature_order.pam_index[0]]};
                } else {
                    std::array<FrontierCell, 16> frontier{};
                    int frontier_count = 0;
                    const auto push_cell = [&](int col_rank, int row_rank) {
                        if (col_rank >= side || row_rank >= side) {
                            return;
                        }
                        frontier[frontier_count++] = {
                            quantize_core_scalar(inphase_order.squared_distance[col_rank] + quadrature_order.squared_distance[row_rank], prec),
                            axis_grid[inphase_order.pam_index[col_rank] * side + quadrature_order.pam_index[row_rank]],
                            col_rank, row_rank};
                    };
                    push_cell(0, 0);
                    for (std::size_t out_rank = 0; out_rank < required_ranks; ++out_rank) {
                        int best_idx = 0;
                        for (int i = 1; i < frontier_count; ++i) {
                            if (frontier[i].metric < frontier[best_idx].metric
                                || (frontier[i].metric == frontier[best_idx].metric
                                    && frontier[i].label < frontier[best_idx].label)) {
                                best_idx = i;
                            }
                        }
                        const auto chosen = frontier[best_idx];
                        frontier[best_idx] = frontier[--frontier_count];
                        top_k_list[out_rank] = {chosen.metric, chosen.label};
                        if (out_rank + 1 < required_ranks) {
                            push_cell(chosen.col_rank, chosen.row_rank + 1);
                            if (chosen.row_rank == 0) {
                                push_cell(chosen.col_rank + 1, 0);
                            }
                        }
                    }
                }
            }
            const auto& [step_distance, chosen_label] = top_k_list[ranks[k]];
            path[k] = chosen_label;
            partial_metric[k] = quantize_core_scalar(partial_metric[k + 1] + step_distance, prec);
        }
        leaf_list.record_leaf(path, partial_metric[0], bits_per_symbol);
        prev_ranks = &ranks;
    }

    result.distance_evaluations = static_cast<std::uint32_t>(plan.positions.size() * layer_count);
    result.candidate_vectors = plan.positions.size();
    result.llrs.assign(layer_count * bits_per_symbol, 0.0);
    leaf_list.write_llrs(tree, bits_per_symbol, noise, clip, result.llrs);
}

// =============================================================================
// 3b. Reduced-Precision Breadth-First K-Best (Guo & Nilsson 2006)
// =============================================================================

/// @brief Breadth-first `K-best` search whose tree arithmetic runs in `prec`.
///
/// The FP64 detector uses `mimo_search` (`mimo_study.cpp`). This version is used only
/// for reduced precision, so that `K-best` is rounded exactly as `STS-SD`, `LFSD`, and
/// `FlexCore` are: SQRD factors from `sorted_qr(channel, prec)`, and interference
/// cancellation, child distances, and path metrics quantized after every operation.
/// Each parent enumerates its children in ascending order on the 2-D PAM Young tableau
/// and stops at the current `list_width`-th best metric; ties keep expansion order.
void kbest_reduced(const TreeModel& tree, const std::vector<Complex>& projected_y,
                   const Constellation& qam, double noise, double clip, std::size_t list_width,
                   int llr_rule, Detection& result, NumericPrecision prec) {
    struct Survivor {
        std::vector<int> path;
        double metric;
    };
    struct Candidate {
        double metric;
        std::size_t parent;
        int label;
    };
    struct Cell {
        double metric;
        int col_rank;
        int row_rank;
    };
    const std::size_t layer_count = tree.layers;
    const int bits_per_symbol = qam.bits_per_symbol;
    const int side = static_cast<int>(qam.axis_levels.size());

    std::vector<Survivor> parents{{std::vector<int>(layer_count, 0), 0.0}};
    std::vector<Candidate> children;
    std::vector<double> best_metrics; // max-heap of the `list_width` smallest child metrics
    std::vector<Cell> frontier;
    std::uint32_t evaluations = 0;

    for (std::size_t k = layer_count; k-- > 0;) {
        const double r_kk = tree.upper[k * layer_count + k].real();
        children.clear();
        best_metrics.clear();
        for (std::size_t p = 0; p < parents.size(); ++p) {
            const Complex cancelled = cancel_upper_interference(tree, projected_y, parents[p].path, qam, k, prec);
            const auto inphase = sort_pam_axis(cancelled.real(), r_kk, qam.axis_levels, prec);
            const auto quadrature = sort_pam_axis(cancelled.imag(), r_kk, qam.axis_levels, prec);
            const auto push_cell = [&](int col_rank, int row_rank) {
                if (col_rank < side && row_rank < side) {
                    const double step = quantize_core_scalar(
                        inphase.squared_distance[col_rank] + quadrature.squared_distance[row_rank], prec);
                    frontier.push_back({quantize_core_scalar(parents[p].metric + step, prec), col_rank, row_rank});
                }
            };
            frontier.clear();
            push_cell(0, 0);
            while (!frontier.empty()) {
                const auto best = std::min_element(frontier.begin(), frontier.end(),
                    [](const Cell& a, const Cell& b) { return a.metric < b.metric; });
                const Cell cell = *best;
                frontier.erase(best);
                ++evaluations;
                if (best_metrics.size() == list_width) {
                    if (cell.metric >= best_metrics.front()) {
                        break;
                    }
                    std::pop_heap(best_metrics.begin(), best_metrics.end());
                    best_metrics.pop_back();
                }
                best_metrics.push_back(cell.metric);
                std::push_heap(best_metrics.begin(), best_metrics.end());
                children.push_back({cell.metric, p, static_cast<int>(
                    qam.axis_labels[inphase.pam_index[cell.col_rank] * side + quadrature.pam_index[cell.row_rank]])});
                push_cell(cell.col_rank, cell.row_rank + 1);
                if (cell.row_rank == 0) {
                    push_cell(cell.col_rank + 1, 0);
                }
            }
        }
        std::stable_sort(children.begin(), children.end(),
                         [](const Candidate& a, const Candidate& b) { return a.metric < b.metric; });
        children.resize(std::min(children.size(), list_width));
        std::vector<Survivor> survivors;
        survivors.reserve(children.size());
        for (const Candidate& child : children) {
            survivors.push_back({parents[child.parent].path, child.metric});
            survivors.back().path[k] = child.label;
        }
        parents = std::move(survivors);
    }

    ListMinima leaf_list;
    leaf_list.reset(layer_count * bits_per_symbol, llr_rule, noise);
    for (const Survivor& leaf : parents) {
        leaf_list.record_leaf(leaf.path, leaf.metric, bits_per_symbol);
    }
    result.distance_evaluations = evaluations;
    result.candidate_vectors = parents.size();
    result.llrs.assign(layer_count * bits_per_symbol, 0.0);
    leaf_list.write_llrs(tree, bits_per_symbol, noise, clip, result.llrs);
}

// =============================================================================
// 4. Subspace Marginalization with Interference Suppression (SUMIS, 2014)
// =============================================================================

/// @brief Invert an $n \times n$ real symmetric positive-definite matrix in
///        $\frac{1}{2} n^3$ real MACs via Cholesky $A = L L^T$, forward
///        triangular inversion $L^{-1}$, and $A^{-1} = L^{-T} L^{-1}$.
void spd_inverse(const std::vector<double>& matrix, std::size_t dim,
                 std::vector<double>& lower, std::vector<double>& lower_inv,
                 std::vector<double>& inverse) {
    lower.assign(dim * dim, 0.0);
    for (std::size_t row = 0; row < dim; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            double sum = matrix[row * dim + col];
            for (std::size_t k = 0; k < col; ++k) {
                sum -= lower[row * dim + k] * lower[col * dim + k];
            }
            if (row == col) {
                if (!(sum > 0.0)) {
                    throw std::runtime_error("SUMIS covariance is not positive definite");
                }
                // Store 1 / L_{ii} directly on the diagonal to replace divisions with multiplies.
                lower[row * dim + row] = 1.0 / std::sqrt(sum);
            } else {
                lower[row * dim + col] = sum * lower[col * dim + col];
            }
        }
    }

    lower_inv.assign(dim * dim, 0.0);
    for (std::size_t col = 0; col < dim; ++col) {
        lower_inv[col * dim + col] = lower[col * dim + col];
        for (std::size_t row = col + 1; row < dim; ++row) {
            double sum = 0.0;
            for (std::size_t k = col; k < row; ++k) {
                sum += lower[row * dim + k] * lower_inv[k * dim + col];
            }
            lower_inv[row * dim + col] = -sum * lower[row * dim + row];
        }
    }

    inverse.resize(dim * dim);
    for (std::size_t row = 0; row < dim; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            double sum = 0.0;
            for (std::size_t k = row; k < dim; ++k) {
                sum += lower_inv[k * dim + row] * lower_inv[k * dim + col];
            }
            inverse[row * dim + col] = sum;
            inverse[col * dim + row] = sum;
        }
    }
}

/// @brief Solve the small $n_s \times n_s$ linear system `lhs_mat * X = rhs_mat`
///        in place using Gaussian elimination with partial row pivoting.
///
/// Used for the rank-$n_s$ SUMIS Woodbury subspace downdate ($n_s = 3$ by default).
void solve_small_linear_system(std::size_t dim, std::vector<double>& lhs_mat,
                               std::vector<double>& rhs_mat, std::size_t rhs_cols) {
    for (std::size_t col = 0; col < dim; ++col) {
        std::size_t pivot_row = col;
        double max_abs = std::abs(lhs_mat[col * dim + col]);
        for (std::size_t row = col + 1; row < dim; ++row) {
            const double candidate = std::abs(lhs_mat[row * dim + col]);
            if (candidate > max_abs) {
                max_abs = candidate;
                pivot_row = row;
            }
        }
        if (!(max_abs > 1e-30)) {
            throw std::runtime_error("Singular SUMIS subspace downdate");
        }
        if (pivot_row != col) {
            for (std::size_t c = col; c < dim; ++c) {
                std::swap(lhs_mat[col * dim + c], lhs_mat[pivot_row * dim + c]);
            }
            for (std::size_t c = 0; c < rhs_cols; ++c) {
                std::swap(rhs_mat[col * rhs_cols + c], rhs_mat[pivot_row * rhs_cols + c]);
            }
        }
        const double inv_pivot = 1.0 / lhs_mat[col * dim + col];
        for (std::size_t row = col + 1; row < dim; ++row) {
            const double factor = lhs_mat[row * dim + col] * inv_pivot;
            for (std::size_t c = col + 1; c < dim; ++c) {
                lhs_mat[row * dim + c] -= factor * lhs_mat[col * dim + c];
            }
            for (std::size_t c = 0; c < rhs_cols; ++c) {
                rhs_mat[row * rhs_cols + c] -= factor * rhs_mat[col * rhs_cols + c];
            }
        }
    }

    for (std::size_t row = dim; row-- > 0;) {
        const double inv_pivot = 1.0 / lhs_mat[row * dim + row];
        for (std::size_t c = 0; c < rhs_cols; ++c) {
            double sum = rhs_mat[row * rhs_cols + c];
            for (std::size_t k = row + 1; k < dim; ++k) {
                sum -= lhs_mat[row * dim + k] * rhs_mat[k * rhs_cols + c];
            }
            rhs_mat[row * rhs_cols + c] = sum * inv_pivot;
        }
    }
}

/// @brief Precomputed Stage-I and subspace index state for one real PAM dimension.
struct SumisSubspace {
    std::vector<std::size_t> inside;      ///< `inside[0]` is target dim `d`; `inside[1..n_s-1]` are strongest interferers.
    std::vector<double> gram_inside;      ///< Subblock $G_{\mathcal{B},\mathcal{B}} \in \mathbb{R}^{n_s \times n_s}$.
    std::vector<double> stage1_quad;      ///< Stage-I quadratic form $A_1 \in \mathbb{R}^{n_s \times n_s}$.
    std::vector<double> stage1_proj_full; ///< Stage-I linear filter $F_1 \in \mathbb{R}^{n_s \times 2U}$ (`b_1 = F_1 * z`).
};

/// @brief Mapping from 1-D PAM level index to the Gray-coded bit positions
///        carried exclusively by either the I-axis or Q-axis of a square QAM grid.
struct AxisBits {
    std::vector<int> positions;
    std::vector<std::vector<int>> values;
};

/// Bit positions carried by one axis (I or Q) of the constellation and,
/// per axis level, the values of those bits.
AxisBits extract_axis_bits(const Constellation& qam, bool inphase) {
    const std::size_t side = qam.axis_levels.size();
    AxisBits out;
    out.values.assign(side, {});
    for (int b = 0; b < qam.bits_per_symbol; ++b) {
        bool carried_by_this_axis = true;
        for (std::size_t target_idx = 0; target_idx < side && carried_by_this_axis; ++target_idx) {
            for (std::size_t ortho_idx = 0; ortho_idx < side && carried_by_this_axis; ++ortho_idx) {
                const auto here = qam.axis_labels[inphase ? target_idx * side + ortho_idx
                                                          : ortho_idx * side + target_idx];
                const auto first = qam.axis_labels[inphase ? target_idx * side : target_idx];
                carried_by_this_axis = (qam.bit(here, b) == qam.bit(first, b));
            }
        }
        if (!carried_by_this_axis) {
            continue;
        }
        out.positions.push_back(b);
        for (std::size_t target_idx = 0; target_idx < side; ++target_idx) {
            out.values[target_idx].push_back(
                qam.bit(qam.axis_labels[inphase ? target_idx * side : target_idx], b));
        }
    }
    return out;
}

} // namespace

/// @brief Per-tone prepared state owned by `nr_mimo::Detector`.
struct AdvancedPrep {
    std::shared_ptr<const TreeModel> shared_tree;
    TreeModel local_tree;
    const TreeModel* tree = nullptr;
    FlexcorePlan flexcore;

    // SUMIS real-valued PAM model (2U dimensions: d < U is Re(s_d), d >= U is Im(s_{d-U})).
    std::size_t dims = 0;
    std::size_t sumis_subspace_dim = 0;
    double half_noise = 0.0;     ///< Real-axis AWGN variance $v = \sigma^2 / 2$.
    double prior_variance = 0.0; ///< Uniform 1-D PAM symbol variance $\psi = 1 / 2$.
    std::vector<double> gram;    ///< Real Gram matrix $G = H_r^T H_r \in \mathbb{R}^{2U \times 2U}$.
    std::vector<SumisSubspace> subspaces;
    AxisBits inphase_bits;
    AxisBits quadrature_bits;

    // Inversion-free Iterative Soft-LMMSE (CG-LMMSE and GS-LMMSE) state:
    // System matrix A = I_U + (1 / sigma^2) H^H H in contiguous row-major order.
    std::vector<Complex> lmmse_system;          ///< $A = I_U + \frac{1}{\sigma^2} H^H H \in \mathbb{C}^{U \times U}$.
    std::vector<double> lmmse_inv_diag;         ///< Diagonal preconditioner $1 / A_{uu}$ per layer.
    std::vector<double> approx_lmmse_inv_gain;  ///< Unbiased gain reciprocal $1 / \tilde{\gamma}_u$ per layer.
    std::vector<double> approx_lmmse_inv_var;   ///< Effective post-SINR $1 / \tilde{\nu}_u = G_{\text{eff}, u}$ per layer.

    // Per-tone SVD-OAMP (Ma & Ping 2017 / VAMP) eigenspace state:
    // Unnormalized Gram G_raw = H^H H = V * diag(eigenvalues) * V^H.
    std::vector<Complex> oamp_eigvecs;          ///< Unitary eigenvectors $V \in \mathbb{C}^{U \times U}$ (row-major).
    std::vector<Complex> oamp_eigvecs_h;        ///< Conjugate transpose $V^H \in \mathbb{C}^{U \times U}$ (row-major).
    std::vector<double> oamp_eigvals;           ///< Nonnegative eigenvalues $\lambda_0, \dots, \lambda_{U-1}$ of $H^H H$.
    std::vector<double> oamp_abs_v_sq;          ///< $|V_{uk}|^2 \in \mathbb{R}^{U \times U}$ for $O(U^2)$ exact layer cavities.

    // Matrix-free Bayesian AMP per-tone column norms:
    std::vector<double> amp_col_sq_norms;       ///< $g_u = \|\mathbf{h}_u\|_2^2$ per layer.
    std::vector<double> amp_inv_col_sq_norms;   ///< $1 / \|\mathbf{h}_u\|_2^2$ per layer.
    double amp_mean_entry_power = 1.0;          ///< $\bar{g} = \frac{1}{M U} \|H\|_F^2$ for Onsager scaling.
};

namespace {

/// @brief Exact log-sum-exp marginalization over an $n_s$-dimensional real PAM
///        subspace $\mathcal{B}$ (`inside[0]` $= d$ is the target coordinate)
///        under the quadratic Gaussian log-likelihood
///        $\ell(\mathbf{s}_{\mathcal{B}}) = \mathbf{b}^T \mathbf{s}_{\mathcal{B}} - \frac{1}{2} \mathbf{s}_{\mathcal{B}}^T A \mathbf{s}_{\mathcal{B}}$.
///
/// ### Concave Parabola Peak-Outward Pruning for $n_s = 3$
/// For Čirkić and Larsson's standard $n_s = 3$ subspace ($A \in \mathbb{R}^{3 \times 3}$,
/// $A_{22} > 0$), holding $(s_0, s_1)$ fixed makes $\ell(s_0, s_1, s_2)$ a
/// strictly concave 1-D parabola in $s_2$ with unconstrained apex
/// $s_2^* = (b_2 - A_{02} s_0 - A_{12} s_1) / A_{22}$. Locating the nearest
/// discrete PAM index $p_2$ in $O(1)$ time gives each $(s_0, s_1)$ fiber's exact
/// discrete maximum `row_peak[i1]` and the global $s_0$-slice maximum
/// `slice_peak`. Any point more than `kPruneThreshold = 45.0` nats below
/// `slice_peak` contributes $< e^{-45} \approx 2.86 \times 10^{-20} \ll 2^{-53}$
/// (`DBL_EPSILON`), so walking outward from $p_2$ (`p2 - 1` downward and
/// `p2 + 1` upward) and breaking at the first term $< \text{slice\_peak} - 45$
/// preserves IEEE-754 double-precision log-sum-exp marginal accuracy while
/// pruning negligible high-order QAM lattice points at medium-to-high SNR.
/// Arbitrary $n_s \ne 3$ falls back to an exact mixed-radix odometer sweep.
void subspace_marginal(const std::vector<double>& quad_a, const std::vector<double>& linear_b,
                       std::size_t subspace_dim, const std::vector<double>& axis_levels,
                       std::vector<std::size_t>& scratch_idx, std::vector<double>& point,
                       std::vector<double>& marginal, std::uint32_t& evaluations) {
    const std::size_t side = axis_levels.size();
    marginal.assign(side, -kInfinity);

    if (subspace_dim == 3 && side >= 2 && side <= 16 && quad_a[8] > 1e-18) {
        const double half_a00 = 0.5 * quad_a[0];
        const double half_a11 = 0.5 * quad_a[4];
        const double half_a22 = 0.5 * quad_a[8];
        const double inv_a22 = 1.0 / quad_a[8];
        const double a01 = quad_a[1];
        const double a02 = quad_a[2];
        const double a12 = quad_a[5];
        const double b0 = linear_b[0];
        const double b1 = linear_b[1];
        const double b2 = linear_b[2];
        const double low = axis_levels[0];
        const double inv_step = 1.0 / (axis_levels[1] - axis_levels[0]);
        constexpr double kPruneThreshold = 45.0;  // exp(-45) ≈ 2.86e-20 << double eps

        std::array<double, 16> base1_row{};
        std::array<double, 16> coeff2_row{};
        std::array<double, 16> row_peak{};
        std::array<int, 16> peak_idx{};
        std::uint32_t evaluated = 0;
        const int side_i = static_cast<int>(side);

        for (int i0 = 0; i0 < side_i; ++i0) {
            const double s0 = axis_levels[i0];
            const double base0 = b0 * s0 - half_a00 * s0 * s0;
            const double eff_b1 = b1 - a01 * s0;
            const double eff_b2 = b2 - a02 * s0;
            double slice_peak = -kInfinity;

            for (int i1 = 0; i1 < side_i; ++i1) {
                const double s1 = axis_levels[i1];
                const double base1 = base0 + eff_b1 * s1 - half_a11 * s1 * s1;
                const double coeff2 = eff_b2 - a12 * s1;
                const double s2_star = coeff2 * inv_a22;
                const int p2 = std::clamp(
                    static_cast<int>(std::llround((s2_star - low) * inv_step)), 0, side_i - 1);
                const double s2_p = axis_levels[p2];
                const double pk = base1 + coeff2 * s2_p - half_a22 * s2_p * s2_p;
                base1_row[i1] = base1;
                coeff2_row[i1] = coeff2;
                peak_idx[i1] = p2;
                row_peak[i1] = pk;
                if (pk > slice_peak) {
                    slice_peak = pk;
                }
            }

            const double cutoff = slice_peak - kPruneThreshold;
            double sum_exp = 0.0;
            for (int i1 = 0; i1 < side_i; ++i1) {
                if (row_peak[i1] < cutoff) {
                    continue;
                }
                const double base1 = base1_row[i1];
                const double coeff2 = coeff2_row[i1];
                const int p2 = peak_idx[i1];
                sum_exp += std::exp(row_peak[i1] - slice_peak);
                ++evaluated;

                for (int i2 = p2 - 1; i2 >= 0; --i2) {
                    const double s2 = axis_levels[i2];
                    const double term = base1 + coeff2 * s2 - half_a22 * s2 * s2;
                    if (term < cutoff) {
                        break;
                    }
                    sum_exp += std::exp(term - slice_peak);
                    ++evaluated;
                }
                for (int i2 = p2 + 1; i2 < side_i; ++i2) {
                    const double s2 = axis_levels[i2];
                    const double term = base1 + coeff2 * s2 - half_a22 * s2 * s2;
                    if (term < cutoff) {
                        break;
                    }
                    sum_exp += std::exp(term - slice_peak);
                    ++evaluated;
                }
            }
            marginal[i0] = (sum_exp > 0.0) ? (slice_peak + std::log(sum_exp)) : -kInfinity;
        }
        evaluations += evaluated;
        return;
    }

    scratch_idx.assign(subspace_dim, 0);
    point.resize(subspace_dim);
    while (true) {
        for (std::size_t i = 0; i < subspace_dim; ++i) {
            point[i] = axis_levels[scratch_idx[i]];
        }
        double metric = 0.0;
        for (std::size_t i = 0; i < subspace_dim; ++i) {
            double row_dot = 0.0;
            for (std::size_t j = 0; j < subspace_dim; ++j) {
                row_dot += quad_a[i * subspace_dim + j] * point[j];
            }
            metric += linear_b[i] * point[i] - 0.5 * point[i] * row_dot;
        }
        marginal[scratch_idx[0]] = log_add(marginal[scratch_idx[0]], metric);
        ++evaluations;

        std::size_t pos = 0;
        while (pos < subspace_dim && ++scratch_idx[pos] == side) {
            scratch_idx[pos++] = 0;
        }
        if (pos == subspace_dim) {
            break;
        }
    }
}

/// @brief Thread-local buffers for $O(U^3)$ SUMIS per-RE detection.
struct SumisScratch {
    std::vector<double> real_matched_z;
    std::vector<double> mean;
    std::vector<double> variance;
    std::vector<double> std_dev;
    std::vector<double> global_spd;
    std::vector<double> global_spd_inv;
    std::vector<double> scaled_inv;
    std::vector<double> gram_times_gain;
    std::vector<double> psi_all;
    std::vector<double> mean_cancelled_z;
    std::vector<double> filtered_residual;
    std::vector<double> downdate_lhs;
    std::vector<double> downdate_rhs;
    std::vector<double> quad_a;
    std::vector<double> linear_b;
    std::vector<double> lower;
    std::vector<double> lower_inv;
    std::vector<double> marginal;
    std::vector<double> point;
    std::vector<std::size_t> index;
};

/// @brief Execute two-stage SUMIS for one resource element in $O(U^3)$ time
///        (Čirkić and Larsson, *IEEE TSP* 2014, Secs. III–IV & Appendix A).
///
/// ### Singularity-Free Rank-$n_s$ Woodbury Downdate Derivation
/// Let $G = H_r^T H_r \in \mathbb{R}^{2U \times 2U}$, $v = \sigma^2 / 2$, and
/// $D = \text{diag}(d_0, \dots, d_{2U-1})$ hold the Stage-I residual variances
/// ($d_i \ge 0$). Instead of inverting $2U$ separate $(2U - n_s) \times (2U - n_s)$
/// interference covariances per RE ($O(U^4)$ total), form the **single** global
/// $2U \times 2U$ operator:
///   $$F_{\text{all}} = I_{2U} + \frac{1}{v} G D.$$
/// Writing $R = \sqrt{D}$, the symmetric positive-definite matrix
/// $M_{\text{all}} = v I_{2U} + R G R$ is inverted once in $\frac{1}{2} (2U)^3 = 4 U^3$ real MACs ($1.0\,U^3$ CMACs),
/// giving:
///   $$F_{\text{all}}^{-1} = I_{2U} - G R M_{\text{all}}^{-1} R, \qquad
///     \Psi_{\text{all}} = F_{\text{all}}^{-1} G.$$
/// For any target subspace $\mathcal{B}$ ($|\mathcal{B}| = n_s$), excluding
/// $\mathcal{B}$ from the Gaussian interference covariance simply sets
/// $D_{\mathcal{B}} \leftarrow 0$, which is a rank-$n_s$ perturbation
/// $F_{\mathcal{T}} = F_{\text{all}} - \frac{1}{v} G_{:,\mathcal{B}} D_{\mathcal{B}} E_{\mathcal{B}}^T$.
/// Applying the Woodbury identity yields the $n_s \times n_s$ linear system:
///   $$\left(I_{n_s} - \frac{1}{v} \Psi_{\mathcal{B},\mathcal{B}} D_{\mathcal{B}}\right) (v A_2)
///       = \Psi_{\mathcal{B},\mathcal{B}},$$
///   $$\left(I_{n_s} - \frac{1}{v} \Psi_{\mathcal{B},\mathcal{B}} D_{\mathcal{B}}\right) (v \mathbf{b}_2 - v A_2 \boldsymbol{\mu}_{\mathcal{B}})
///       = \left[F_{\text{all}}^{-1} (\mathbf{z} - G \boldsymbol{\mu})\right]_{\mathcal{B}}.$$
/// Because $D_{\mathcal{B}}$ appears only as a multiplier (never inverted), this
/// downdate remains **exact and nonsingular even when $d_i = 0$ at high SNR**.
void sumis(const AdvancedPrep& prep, const std::vector<Complex>& received,
           const Matrix& channel, const Constellation& qam, double clip,
           Detection& result, const std::vector<Complex>* precomputed_matched) {
    const std::size_t layer_count = channel.columns;
    const std::size_t dims = prep.dims;
    const std::size_t subspace_dim = prep.sumis_subspace_dim;
    const auto& axis_levels = qam.axis_levels;
    const std::size_t side = axis_levels.size();
    const double half_noise = prep.half_noise;
    const double inv_half_noise = 1.0 / half_noise;
    const auto& gram = prep.gram;

    auto& scratch = tls_scratch<SumisScratch, 4>();
    auto& z_real = scratch.real_matched_z;
    z_real.resize(dims);
    if (precomputed_matched) {
        for (std::size_t k = 0; k < layer_count; ++k) {
            z_real[k] = (*precomputed_matched)[k].real();
            z_real[layer_count + k] = (*precomputed_matched)[k].imag();
        }
    } else {
        std::fill(z_real.begin(), z_real.end(), 0.0);
        for (std::size_t ant = 0; ant < channel.rows; ++ant) {
            const Complex y_ant = received[ant];
            const Complex* h_row = &channel.values[ant * layer_count];
            for (std::size_t k = 0; k < layer_count; ++k) {
                const Complex prod = std::conj(h_row[k]) * y_ant;
                z_real[k] += prod.real();
                z_real[layer_count + k] += prod.imag();
            }
        }
    }

    std::uint32_t evaluations = 0;
    scratch.mean.resize(dims);
    scratch.variance.resize(dims);

    const auto compute_pam_moments = [&](std::size_t d) {
        double max_log = -kInfinity;
        for (double val : scratch.marginal) {
            max_log = std::max(max_log, val);
        }
        double mass = 0.0;
        double first_moment = 0.0;
        double second_moment = 0.0;
        for (std::size_t idx = 0; idx < side; ++idx) {
            const double prob = std::exp(scratch.marginal[idx] - max_log);
            mass += prob;
            first_moment += prob * axis_levels[idx];
            second_moment += prob * axis_levels[idx] * axis_levels[idx];
        }
        scratch.mean[d] = first_moment / mass;
        scratch.variance[d] = std::max(second_moment / mass - scratch.mean[d] * scratch.mean[d], 0.0);
    };

    // --- Stage I: Soft MMSE + subspace marginalization using uniform PAM prior ---
    scratch.linear_b.resize(subspace_dim);
    for (std::size_t d = 0; d < dims; ++d) {
        const auto& sub = prep.subspaces[d];
        for (std::size_t i = 0; i < subspace_dim; ++i) {
            double dot = 0.0;
            const double* filter_row = &sub.stage1_proj_full[i * dims];
            for (std::size_t j = 0; j < dims; ++j) {
                dot += filter_row[j] * z_real[j];
            }
            scratch.linear_b[i] = dot;
        }
        subspace_marginal(sub.stage1_quad, scratch.linear_b, subspace_dim, axis_levels,
                          scratch.index, scratch.point, scratch.marginal, evaluations);
        compute_pam_moments(d);
    }

    // --- Stage II: Soft interference cancellation + residual-variance downdate ---
    result.llrs.assign(layer_count * qam.bits_per_symbol, 0.0);
    const bool full_space = (subspace_dim == dims);

    if (!full_space) {
        scratch.std_dev.resize(dims);
        for (std::size_t i = 0; i < dims; ++i) {
            scratch.std_dev[i] = std::sqrt(scratch.variance[i]);
        }

        // Form M_all = v * I + R * G * R and invert once via Cholesky.
        scratch.global_spd.resize(dims * dims);
        for (std::size_t i = 0; i < dims; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                const double val = scratch.std_dev[i] * gram[i * dims + j] * scratch.std_dev[j]
                                 + (i == j ? half_noise : 0.0);
                scratch.global_spd[i * dims + j] = val;
                scratch.global_spd[j * dims + i] = val;
            }
        }
        spd_inverse(scratch.global_spd, dims, scratch.lower, scratch.lower_inv, scratch.global_spd_inv);

        // scaled_inv = R * M_all^-1 * R, and gram_times_gain = G * scaled_inv = I - F_all^-1.
        scratch.scaled_inv.resize(dims * dims);
        for (std::size_t i = 0; i < dims; ++i) {
            for (std::size_t j = 0; j < dims; ++j) {
                scratch.scaled_inv[i * dims + j] =
                    scratch.std_dev[i] * scratch.global_spd_inv[i * dims + j] * scratch.std_dev[j];
            }
        }
        scratch.gram_times_gain.assign(dims * dims, 0.0);
        for (std::size_t i = 0; i < dims; ++i) {
            const double* g_row = &gram[i * dims];
            double* gain_row = &scratch.gram_times_gain[i * dims];
            for (std::size_t l = 0; l < dims; ++l) {
                const double g_il = g_row[l];
                const double* sinv_row = &scratch.scaled_inv[l * dims];
                for (std::size_t j = 0; j < dims; ++j) {
                    gain_row[j] += g_il * sinv_row[j];
                }
            }
        }

        // Symmetric Psi_all = F_all^-1 * G = G - gram_times_gain * G.
        scratch.psi_all.resize(dims * dims);
        for (std::size_t i = 0; i < dims; ++i) {
            const double* gain_row = &scratch.gram_times_gain[i * dims];
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = gram[i * dims + j];
                for (std::size_t l = 0; l < dims; ++l) {
                    sum -= gain_row[l] * gram[l * dims + j];
                }
                scratch.psi_all[i * dims + j] = sum;
                scratch.psi_all[j * dims + i] = sum;
            }
        }

        // Mean-cancelled matched filter r = z - G * mu, and filtered_residual = F_all^-1 * r.
        scratch.mean_cancelled_z.resize(dims);
        for (std::size_t i = 0; i < dims; ++i) {
            double sum = z_real[i];
            const double* g_row = &gram[i * dims];
            for (std::size_t j = 0; j < dims; ++j) {
                sum -= g_row[j] * scratch.mean[j];
            }
            scratch.mean_cancelled_z[i] = sum;
        }
        scratch.filtered_residual.resize(dims);
        for (std::size_t i = 0; i < dims; ++i) {
            double sum = scratch.mean_cancelled_z[i];
            const double* gain_row = &scratch.gram_times_gain[i * dims];
            for (std::size_t j = 0; j < dims; ++j) {
                sum -= gain_row[j] * scratch.mean_cancelled_z[j];
            }
            scratch.filtered_residual[i] = sum;
        }
    }

    scratch.quad_a.resize(subspace_dim * subspace_dim);
    scratch.linear_b.resize(subspace_dim);
    scratch.downdate_lhs.resize(subspace_dim * subspace_dim);
    scratch.downdate_rhs.resize(subspace_dim * (subspace_dim + 1));

    for (std::size_t d = 0; d < dims; ++d) {
        const auto& sub = prep.subspaces[d];
        if (full_space) {
            for (std::size_t i = 0; i < subspace_dim * subspace_dim; ++i) {
                scratch.quad_a[i] = sub.gram_inside[i] * inv_half_noise;
            }
            for (std::size_t i = 0; i < subspace_dim; ++i) {
                scratch.linear_b[i] = z_real[sub.inside[i]] * inv_half_noise;
            }
        } else {
            for (std::size_t i = 0; i < subspace_dim; ++i) {
                const std::size_t sub_row_dim = sub.inside[i];
                for (std::size_t c = 0; c < subspace_dim; ++c) {
                    const std::size_t sub_col_dim = sub.inside[c];
                    const double psi_ic = scratch.psi_all[sub_row_dim * dims + sub_col_dim];
                    scratch.downdate_lhs[i * subspace_dim + c] =
                        (i == c ? 1.0 : 0.0) - inv_half_noise * psi_ic * scratch.variance[sub_col_dim];
                    scratch.downdate_rhs[i * (subspace_dim + 1) + c] = psi_ic;
                }
                scratch.downdate_rhs[i * (subspace_dim + 1) + subspace_dim] =
                    scratch.filtered_residual[sub_row_dim];
            }
            solve_small_linear_system(subspace_dim, scratch.downdate_lhs,
                                      scratch.downdate_rhs, subspace_dim + 1);

            for (std::size_t i = 0; i < subspace_dim; ++i) {
                for (std::size_t c = 0; c < subspace_dim; ++c) {
                    // Symmetrize numerical roundoff in A_2.
                    scratch.quad_a[i * subspace_dim + c] =
                        0.5 * inv_half_noise * (scratch.downdate_rhs[i * (subspace_dim + 1) + c]
                                              + scratch.downdate_rhs[c * (subspace_dim + 1) + i]);
                }
            }
            for (std::size_t i = 0; i < subspace_dim; ++i) {
                // Re-add subspace mean contribution b_2 = (1/v) * downdate_q + A_2 * mu_B.
                double sum = inv_half_noise * scratch.downdate_rhs[i * (subspace_dim + 1) + subspace_dim];
                for (std::size_t c = 0; c < subspace_dim; ++c) {
                    sum += scratch.quad_a[i * subspace_dim + c] * scratch.mean[sub.inside[c]];
                }
                scratch.linear_b[i] = sum;
            }
        }

        subspace_marginal(scratch.quad_a, scratch.linear_b, subspace_dim, axis_levels,
                          scratch.index, scratch.point, scratch.marginal, evaluations);

        const bool is_inphase = (d < layer_count);
        const auto& axis_map = is_inphase ? prep.inphase_bits : prep.quadrature_bits;
        const std::size_t layer = is_inphase ? d : (d - layer_count);
        for (std::size_t bit_idx = 0; bit_idx < axis_map.positions.size(); ++bit_idx) {
            double log_p0 = -kInfinity;
            double log_p1 = -kInfinity;
            for (std::size_t lvl = 0; lvl < side; ++lvl) {
                if (axis_map.values[lvl][bit_idx] == 0) {
                    log_p0 = log_add(log_p0, scratch.marginal[lvl]);
                } else {
                    log_p1 = log_add(log_p1, scratch.marginal[lvl]);
                }
            }
            result.llrs[layer * qam.bits_per_symbol + axis_map.positions[bit_idx]] =
                std::clamp(log_p0 - log_p1, -clip, clip);
        }
    }
    result.distance_evaluations = evaluations;
}

/// @brief Precompute per-tone `SUMIS` real-PAM subspaces $\mathcal{B}_d$ and
///        Stage-I linear/quadratic forms $(A_{1,d}, F_{1,d})$ in $O(M U^2 + U^3)$
///        operations (Čirkić and Larsson, *IEEE TSP*, Jan. 2014, Sec. III).
///
/// ### Real-Valued Isomorphism & $O(U^3)$ Stage-I Woodbury Precomputation
/// Under the real-valued representation $\mathbf{s}_r = [\operatorname{Re}(\mathbf{s})^T, \operatorname{Im}(\mathbf{s})^T]^T \in \mathcal{A}_{\text{PAM}}^{2U}$
/// with per-coordinate prior variance $\psi = \mathbb{E}[s_{r,d}^2] = 1/2$ and
/// real AWGN variance $v = \sigma^2 / 2$, the $2U \times 2U$ real Gram matrix is
///   $$G = H_r^T H_r = [ \operatorname{Re}(H^H H), -\operatorname{Im}(H^H H) ;
///                       \operatorname{Im}(H^H H),  \operatorname{Re}(H^H H) ].$$
/// For each target real coordinate $d \in \{0, \dots, 2U - 1\}$:
/// 1. **Subspace Selection:** $\mathcal{B}_d$ consists of $d$ (`inside[0]`) plus
///    the $n_s - 1$ interfering coordinates $l \ne d$ maximizing coupling
///    magnitude $|G_{d,l}|$ (`std::stable_sort` preserves deterministic index
///    tie-breaking when $\operatorname{Re}$ and $\operatorname{Im}$ couplings tie).
/// 2. **Global Stage-I Matrix Inversion & Rank-$n_s$ Downdate:** Because every
///    coordinate shares uniform prior variance $D = \psi I_{2U}$ in Stage I,
///    inverting the single global SPD matrix $M_1 = v I_{2U} + \psi G$ once per
///    tone yields $F_1^{-1} = I_{2U} - \psi G M_1^{-1}$ and $\Psi_1 = F_1^{-1} G$.
///    Each subspace $\mathcal{B}_d$ then solves an $n_s \times n_s$ Woodbury
///    downdate system $(I_{n_s} - \frac{\psi}{v} \Psi_{1,\mathcal{B}_d,\mathcal{B}_d}) [v A_{1,d},\, v F_{1,d}] = [\Psi_{1,\mathcal{B}_d,\mathcal{B}_d},\, (F_1^{-1})_{\mathcal{B}_d,:}]$,
///    producing the exact Stage-I quadratic form $A_{1,d} \in \mathbb{R}^{n_s \times n_s}$
///    and projection filter $F_{1,d} \in \mathbb{R}^{n_s \times 2U}$ ($\mathbf{b}_{1,d} = F_{1,d} \mathbf{z}_r$)
///    independently of receive antenna count $M$.
void prepare_sumis(AdvancedPrep& prep, const Matrix& channel, double noise,
                   const Constellation& qam, std::size_t subspace_dim,
                   const Matrix* precomputed_gram) {
    const std::size_t layer_count = channel.columns;
    const std::size_t dims = 2 * layer_count;
    prep.dims = dims;
    prep.sumis_subspace_dim = subspace_dim;
    prep.half_noise = noise / 2.0;

    double second_moment = 0.0;
    for (double level : qam.axis_levels) {
        second_moment += level * level;
    }
    prep.prior_variance = second_moment / static_cast<double>(qam.axis_levels.size());

    const Matrix local_gram = precomputed_gram ? Matrix{} : hermitian_gram(channel);
    const Matrix& complex_gram = precomputed_gram ? *precomputed_gram : local_gram;

    // Real-valued Gram matrix G = H_r^T H_r:
    //   [  Re(H^H H)   -Im(H^H H) ]
    //   [  Im(H^H H)    Re(H^H H) ]
    prep.gram.assign(dims * dims, 0.0);
    for (std::size_t i = 0; i < layer_count; ++i) {
        for (std::size_t j = 0; j < layer_count; ++j) {
            const Complex g_ij = complex_gram(i, j);
            prep.gram[i * dims + j] = g_ij.real();
            prep.gram[i * dims + layer_count + j] = -g_ij.imag();
            prep.gram[(layer_count + i) * dims + j] = g_ij.imag();
            prep.gram[(layer_count + i) * dims + layer_count + j] = g_ij.real();
        }
    }
    prep.inphase_bits = extract_axis_bits(qam, true);
    prep.quadrature_bits = extract_axis_bits(qam, false);

    const auto& gram = prep.gram;
    const auto gram_at = [&](std::size_t i, std::size_t j) { return gram[i * dims + j]; };
    const double half_noise = prep.half_noise;
    const double inv_half_noise = 1.0 / half_noise;
    const double prior_var = prep.prior_variance;

    const bool full_space = (subspace_dim == dims);
    std::vector<double> global_f_inv(dims * dims, 0.0);
    std::vector<double> global_psi(dims * dims, 0.0);
    if (!full_space) {
        std::vector<double> global_spd(dims * dims);
        std::vector<double> lower;
        std::vector<double> lower_inv;
        std::vector<double> global_spd_inv;
        for (std::size_t i = 0; i < dims; ++i) {
            for (std::size_t j = 0; j < dims; ++j) {
                global_spd[i * dims + j] = prior_var * gram[i * dims + j]
                                         + (i == j ? half_noise : 0.0);
            }
        }
        spd_inverse(global_spd, dims, lower, lower_inv, global_spd_inv);

        for (std::size_t i = 0; i < dims; ++i) {
            for (std::size_t j = 0; j < dims; ++j) {
                double sum = 0.0;
                for (std::size_t l = 0; l < dims; ++l) {
                    sum += gram[i * dims + l] * global_spd_inv[l * dims + j];
                }
                global_f_inv[i * dims + j] = (i == j ? 1.0 : 0.0) - prior_var * sum;
            }
        }
        for (std::size_t i = 0; i < dims; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = 0.0;
                for (std::size_t l = 0; l < dims; ++l) {
                    sum += global_f_inv[i * dims + l] * gram[l * dims + j];
                }
                global_psi[i * dims + j] = sum;
                global_psi[j * dims + i] = sum;
            }
        }
    }

    std::vector<double> downdate_lhs(subspace_dim * subspace_dim);
    std::vector<double> downdate_rhs(subspace_dim * (subspace_dim + dims));
    prep.subspaces.reserve(dims);

    for (std::size_t d = 0; d < dims; ++d) {
        SumisSubspace sub;
        // Select the n_s - 1 strongest real-domain interferers by |G_{d, l}|
        // (Čirkić and Larsson 2014, Eq. 11; stable sort breaks ties by index).
        std::vector<std::size_t> candidates;
        candidates.reserve(dims - 1);
        for (std::size_t l = 0; l < dims; ++l) {
            if (l != d) {
                candidates.push_back(l);
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
            return std::abs(gram_at(d, a)) > std::abs(gram_at(d, b));
        });
        sub.inside.push_back(d);
        sub.inside.insert(sub.inside.end(), candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(subspace_dim - 1));

        sub.gram_inside.resize(subspace_dim * subspace_dim);
        for (std::size_t i = 0; i < subspace_dim; ++i) {
            for (std::size_t j = 0; j < subspace_dim; ++j) {
                sub.gram_inside[i * subspace_dim + j] = gram_at(sub.inside[i], sub.inside[j]);
            }
        }

        sub.stage1_quad.resize(subspace_dim * subspace_dim);
        sub.stage1_proj_full.assign(subspace_dim * dims, 0.0);
        if (full_space) {
            for (std::size_t i = 0; i < subspace_dim * subspace_dim; ++i) {
                sub.stage1_quad[i] = sub.gram_inside[i] * inv_half_noise;
            }
            for (std::size_t i = 0; i < subspace_dim; ++i) {
                sub.stage1_proj_full[i * dims + sub.inside[i]] = inv_half_noise;
            }
        } else {
            const std::size_t rhs_cols = subspace_dim + dims;
            for (std::size_t i = 0; i < subspace_dim; ++i) {
                const std::size_t sub_row_dim = sub.inside[i];
                for (std::size_t c = 0; c < subspace_dim; ++c) {
                    const std::size_t sub_col_dim = sub.inside[c];
                    const double psi_ic = global_psi[sub_row_dim * dims + sub_col_dim];
                    downdate_lhs[i * subspace_dim + c] =
                        (i == c ? 1.0 : 0.0) - inv_half_noise * prior_var * psi_ic;
                    downdate_rhs[i * rhs_cols + c] = psi_ic;
                }
                for (std::size_t j = 0; j < dims; ++j) {
                    downdate_rhs[i * rhs_cols + subspace_dim + j] = global_f_inv[sub_row_dim * dims + j];
                }
            }
            solve_small_linear_system(subspace_dim, downdate_lhs, downdate_rhs, rhs_cols);
            for (std::size_t i = 0; i < subspace_dim; ++i) {
                for (std::size_t c = 0; c < subspace_dim; ++c) {
                    sub.stage1_quad[i * subspace_dim + c] =
                        0.5 * inv_half_noise * (downdate_rhs[i * rhs_cols + c]
                                              + downdate_rhs[c * rhs_cols + i]);
                }
                for (std::size_t j = 0; j < dims; ++j) {
                    sub.stage1_proj_full[i * dims + j] =
                        inv_half_noise * downdate_rhs[i * rhs_cols + subspace_dim + j];
                }
            }
        }
        prep.subspaces.push_back(std::move(sub));
    }
}

// =============================================================================
// 5. Matrix-Inversion-Free Iterative Soft-LMMSE:
//    - Shared `[0/1]` Padé-Resummed Second-Order Schur Post-SINR Estimator
//    - Method 2: Jacobi-Preconditioned Conjugate Gradient (`CG-LMMSE`)
//    - Method 3: Forward-Sweep Gauss-Seidel Relaxation (`GS-LMMSE`)
// =============================================================================

/// @brief Precompute the regularized Hermitian normal matrix
///        $A = I_U + G$ ($G = \frac{1}{\sigma^2} H^H H$) and the `[0/1]`
///        Padé-resummed second-order Schur post-SINR diagonal estimator
///        (`estimate_iterative_lmmse_diagonal`) in $O(U^2)$ operations per tone.
///
/// ### `[0/1]` Padé-Resummed Second-Order Schur Post-SINR Estimator
/// Exact soft-output LMMSE demapping requires both the posterior mean vector
/// $\boldsymbol{\mu} = A^{-1} \tilde{\mathbf{z}}$ ($\tilde{\mathbf{z}} = \frac{1}{\sigma^2} H^H \mathbf{y}$)
/// and the diagonal entries $C_{uu} = (A^{-1})_{uu} \in (0, 1)$ so each stream's
/// biased LMMSE estimate $\mu_u = \gamma_u s_u + w_u$ can be rescaled to an
/// unbiased Gaussian pseudo-observation:
///   $$\hat{s}_{\text{unb}, u} = \frac{\mu_u}{\gamma_u}, \qquad
///     \gamma_u = 1 - C_{uu}, \qquad
///     \nu_u = \mathbb{E}\!\left[|\hat{s}_{\text{unb}, u} - s_u|^2\right]
///           = \frac{C_{uu}}{1 - C_{uu}} = \frac{1 - \gamma_u}{\gamma_u}.$$
/// Computing $C_{uu}$ directly from $A^{-1}$ would reintroduce an $O(U^3)$
/// Cholesky factorization, defeating inversion-free detection. Instead,
/// partitioning $A = I_U + G$ around stream $u$ gives the exact block Schur
/// complement
///   $$C_{uu} = \left(1 + G_{uu} - \mathbf{g}_{-u}^H A_{-u,-u}^{-1} \mathbf{g}_{-u}\right)^{-1},$$
/// where $\mathbf{g}_{-u} \in \mathbb{C}^{U-1}$ holds the off-diagonal couplings
/// $G_{j,u}$ ($j \ne u$). Approximating the $(U-1)\times(U-1)$ resolvent
/// $A_{-u,-u}^{-1}$ by its Jacobi diagonal $\operatorname{diag}(1 + G_{jj})^{-1}$
/// yields the second-order cross-user interference leakage
///   $$\tilde{\delta}_u = \sum_{j \ne u} \frac{|G_{uj}|^2}{1 + G_{jj}} \ge 0.$$
/// Crucially, when spatial correlation or high user load ($U \approx M$) makes
/// $\tilde{\delta}_u \ge G_{uu}$, the naive truncated Schur difference
/// $G_{uu} - \tilde{\delta}_u$ (or a 2-term hollow Neumann series) can turn
/// zero or negative, producing non-positive variance $\nu_u \le 0$ and inverted
/// LLR signs. Applying the `[0/1]` Padé rational resummation to
/// $G_{uu}(1 - \tilde{\delta}_u / G_{uu})$ yields the effective post-equalization
/// SNR
///   $$G_{\text{eff}, u} = \frac{G_{uu}^2}{G_{uu} + \tilde{\delta}_u} \in (0, G_{uu}],$$
/// together with unbiased gain $\tilde{\gamma}_u = \frac{G_{\text{eff}, u}}{1 + G_{\text{eff}, u}}$
/// and post-equalization variance $\tilde{\nu}_u = \frac{1}{G_{\text{eff}, u}} > 0$.
/// Expanding $\tilde{C}_{uu} = (1 + G_{\text{eff}, u})^{-1}$ in powers of $\tilde{\delta}_u$:
///   $$\tilde{C}_{uu} = \frac{1}{1 + G_{uu}} + \frac{\tilde{\delta}_u}{(1 + G_{uu})^2}
///                    + O\!\left(\frac{\tilde{\delta}_u^2}{(1 + G_{uu})^3}\right),$$
/// proving exact second-order agreement with the 2-term hollow Neumann expansion
/// (Wu et al., *IEEE TCAS-I*, Dec. 2014; Dai et al., *IEEE TVT*, Jun. 2015) at
/// weak coupling while guaranteeing **strictly positive error variance
/// $\tilde{\nu}_u > 0$** on arbitrarily ill-conditioned or full-load ($U = M$)
/// channels.
void prepare_iterative_lmmse(AdvancedPrep& prep, const Matrix& channel, double noise,
                             const Constellation& qam, const Matrix* precomputed_gram) {
    const std::size_t layers = channel.columns;
    const Matrix local_gram = precomputed_gram ? Matrix{} : hermitian_gram(channel);
    const Matrix& raw_gram = precomputed_gram ? *precomputed_gram : local_gram;
    const double inv_noise = 1.0 / noise;

    prep.inphase_bits = extract_axis_bits(qam, true);
    prep.quadrature_bits = extract_axis_bits(qam, false);
    prep.lmmse_system.resize(layers * layers);
    prep.lmmse_inv_diag.resize(layers);
    prep.approx_lmmse_inv_gain.resize(layers);
    prep.approx_lmmse_inv_var.resize(layers);

    // Form A = I_U + G with G = (1 / sigma^2) * H^H H, and cache D^-1 = diag(A)^-1
    // once per subcarrier so neither CG-LMMSE nor GS-LMMSE performs per-RE divisions.
    for (std::size_t row = 0; row < layers; ++row) {
        for (std::size_t col = 0; col < layers; ++col) {
            Complex val = raw_gram(row, col) * inv_noise;
            if (row == col) {
                val += 1.0;
            }
            prep.lmmse_system[row * layers + col] = val;
        }
        prep.lmmse_inv_diag[row] = 1.0 / prep.lmmse_system[row * layers + row].real();
    }

    // Evaluate the [0/1] Padé-resummed second-order Schur post-SINR per layer u:
    //   delta_tilde_u = sum_{j != u} |G_{uj}|^2 / (1 + G_{jj}),
    //   G_{eff,u}     = G_{uu}^2 / (G_{uu} + delta_tilde_u) = 1 / nu_tilde_u,
    //   gamma_tilde_u = G_{eff,u} / (1 + G_{eff,u}).
    for (std::size_t u = 0; u < layers; ++u) {
        const double g_uu = prep.lmmse_system[u * layers + u].real() - 1.0;
        if (!(g_uu > 0.0) || !std::isfinite(g_uu)) {
            prep.approx_lmmse_inv_gain[u] = 0.0;
            prep.approx_lmmse_inv_var[u] = 0.0;
            continue;
        }
        double delta_u = 0.0;
        const Complex* sys_row = &prep.lmmse_system[u * layers];
        for (std::size_t j = 0; j < layers; ++j) {
            if (j != u) {
                delta_u += std::norm(sys_row[j]) * prep.lmmse_inv_diag[j];
            }
        }
        const double g_eff = (g_uu * g_uu) / (g_uu + delta_u);
        const double gamma_tilde = g_eff / (1.0 + g_eff);
        prep.approx_lmmse_inv_gain[u] = 1.0 / gamma_tilde;
        prep.approx_lmmse_inv_var[u] = g_eff;
    }
}

/// @brief Thread-local buffers for CG-LMMSE and GS-LMMSE per-RE linear solves.
struct IterativeLinearScratch {
    std::vector<Complex> rhs;       ///< Noise-scaled matched filter $\tilde{\mathbf{z}} = \frac{1}{\sigma^2} H^H \mathbf{y}$.
    std::vector<Complex> mu;        ///< Current iterate $\boldsymbol{\mu}^{(t)} \in \mathbb{C}^U$.
    std::vector<Complex> residual;  ///< Krylov residual $\mathbf{r}^{(t)} = \tilde{\mathbf{z}} - A \boldsymbol{\mu}^{(t)}$.
    std::vector<Complex> precond_z; ///< Preconditioned residual $\mathbf{z}^{(t)} = D^{-1} \mathbf{r}^{(t)}$.
    std::vector<Complex> direction; ///< $A$-conjugate search direction $\mathbf{p}^{(t)}$.
    std::vector<Complex> ap_vec;    ///< Matrix-vector product $\mathbf{q}^{(t)} = A \mathbf{p}^{(t)}$.
};

/// @brief Separable 1-D PAM max-log soft demapping for unbiased linear estimates.
///
/// Given posterior mean approximation $\mu_u$, forms the unbiased estimate
/// $\hat{s}_u = \mu_u / \tilde{\gamma}_u$ with complex error variance
/// $\tilde{\nu}_u = 1 / G_{\text{eff}, u}$ (so each real I/Q coordinate sees
/// variance $\tilde{\nu}_u / 2$ and log-likelihood weight
/// $-|\operatorname{Re}(\hat{s}_u) - a_m|^2 / \tilde{\nu}_u$). Matches
/// `Method::lmmse` in `mimo_detector.cpp`, deferring LLR magnitude clamping
/// to the downstream QC-LDPC decoder input stage.
void demap_unbiased_pam_maxlog(const AdvancedPrep& prep, const std::vector<Complex>& posterior_mu,
                               const Constellation& qam, std::vector<double>& llrs) {
    const std::size_t layers = posterior_mu.size();
    const std::size_t side = qam.axis_levels.size();
    const double* levels = qam.axis_levels.data();
    const int qm = qam.bits_per_symbol;
    llrs.assign(layers * qm, 0.0);

    std::array<double, 16> inphase_weights{};
    std::array<double, 16> quadrature_weights{};

    for (std::size_t u = 0; u < layers; ++u) {
        const double inv_post_var = prep.approx_lmmse_inv_var[u];
        if (!(inv_post_var > 0.0) || !std::isfinite(inv_post_var)) {
            continue;
        }
        const Complex unbiased_est = posterior_mu[u] * prep.approx_lmmse_inv_gain[u];
        for (std::size_t idx = 0; idx < side; ++idx) {
            const double diff_re = unbiased_est.real() - levels[idx];
            const double diff_im = unbiased_est.imag() - levels[idx];
            inphase_weights[idx] = -diff_re * diff_re * inv_post_var;
            quadrature_weights[idx] = -diff_im * diff_im * inv_post_var;
        }
        for (std::size_t bit_idx = 0; bit_idx < prep.inphase_bits.positions.size(); ++bit_idx) {
            double in_zero = -kInfinity;
            double in_one = -kInfinity;
            double qu_zero = -kInfinity;
            double qu_one = -kInfinity;
            for (std::size_t idx = 0; idx < side; ++idx) {
                if (prep.inphase_bits.values[idx][bit_idx] == 0) {
                    in_zero = std::max(in_zero, inphase_weights[idx]);
                } else {
                    in_one = std::max(in_one, inphase_weights[idx]);
                }
                if (prep.quadrature_bits.values[idx][bit_idx] == 0) {
                    qu_zero = std::max(qu_zero, quadrature_weights[idx]);
                } else {
                    qu_one = std::max(qu_one, quadrature_weights[idx]);
                }
            }
            llrs[u * qm + prep.inphase_bits.positions[bit_idx]] = in_zero - in_one;
            llrs[u * qm + prep.quadrature_bits.positions[bit_idx]] = qu_zero - qu_one;
        }
    }
}

// -----------------------------------------------------------------------------
// Method 2: Jacobi-Preconditioned Conjugate Gradient Soft-LMMSE (`CG-LMMSE`)
// -----------------------------------------------------------------------------

/// @brief Method 2 (`CG-LMMSE`): Jacobi-preconditioned Conjugate Gradient solver
///        on $(I_U + G)\boldsymbol{\mu} = \tilde{\mathbf{z}}$ (Yin et al.,
///        *IEEE JSTSP*, vol. 8, no. 5, Oct. 2014).
///
/// ### Mathematical Formulation & Early Halt at Step $T - 1$
/// Minimizes the strictly convex quadratic objective
/// $f(\boldsymbol{\mu}) = \frac{1}{2}\boldsymbol{\mu}^H A \boldsymbol{\mu} - \operatorname{Re}(\boldsymbol{\mu}^H \tilde{\mathbf{z}})$
/// over the preconditioned Krylov subspace
/// $\mathcal{K}_T(D^{-1} A, D^{-1} \tilde{\mathbf{z}})$ with Jacobi diagonal
/// preconditioner $D = \operatorname{diag}(A_{00}, \dots, A_{U-1,U-1}) \succ 0$:
/// 1. **Initialization ($t = 0$):**
///    $\boldsymbol{\mu}^{(0)} = \mathbf{0}$, $\mathbf{r}^{(0)} = \tilde{\mathbf{z}}$,
///    $\mathbf{z}^{(0)} = D^{-1} \mathbf{r}^{(0)}$,
///    $\rho_0 = \operatorname{Re}\!\left((\mathbf{r}^{(0)})^H \mathbf{z}^{(0)}\right) \ge 0$,
///    $\mathbf{p}^{(0)} = \mathbf{z}^{(0)}$.
/// 2. **Krylov Step ($t = 0, \dots, T - 1$):**
///    - Matrix-vector multiply: $\mathbf{q}^{(t)} = A \mathbf{p}^{(t)}$ ($U^2$ CMACs)
///      and curvature $\kappa_t = \operatorname{Re}\!\left((\mathbf{p}^{(t)})^H \mathbf{q}^{(t)}\right) > 0$.
///    - Exact line-search step length: $\alpha_t = \rho_t / \kappa_t$, updating
///      $\boldsymbol{\mu}^{(t+1)} = \boldsymbol{\mu}^{(t)} + \alpha_t \mathbf{p}^{(t)}$.
///    - **Final-Step Early Halt (`iter + 1 == iterations`, i.e., $t = T - 1$):**
///      Once $\boldsymbol{\mu}^{(T)}$ is formed at $t = T - 1$, neither
///      $\mathbf{r}^{(T)}$, $\mathbf{z}^{(T)}$, nor $\mathbf{p}^{(T)}$ is
///      consumed by demapping; halting immediately saves $3U$ real-complex
///      products and one inner product on the final sweep.
///    - Residual & $A$-conjugate direction update ($t < T - 1$):
///      $\mathbf{r}^{(t+1)} = \mathbf{r}^{(t)} - \alpha_t \mathbf{q}^{(t)}$,
///      $\mathbf{z}^{(t+1)} = D^{-1} \mathbf{r}^{(t+1)}$,
///      $\rho_{t+1} = \operatorname{Re}\!\left((\mathbf{r}^{(t+1)})^H \mathbf{z}^{(t+1)}\right)$,
///      $\beta_t = \rho_{t+1} / \rho_t$, and
///      $\mathbf{p}^{(t+1)} = \mathbf{z}^{(t+1)} + \beta_t \mathbf{p}^{(t)}$.
///
/// Jacobi preconditioning equilibrates near-far UE power disparities in $D^{-1}A$
/// at zero extra per-tone division cost, guaranteeing exact convergence to
/// $A^{-1}\tilde{\mathbf{z}}$ in at most $T = U$ steps (in exact arithmetic)
/// and geometric error contraction bounded by
/// $2 \left(\frac{\sqrt{\kappa(D^{-1}A)} - 1}{\sqrt{\kappa(D^{-1}A)} + 1}\right)^T$
/// in the $A$-energy norm.
void detect_cg_lmmse(const AdvancedPrep& prep, const std::vector<Complex>& received,
                     const Matrix& channel, double noise, const Constellation& qam,
                     int iterations, Detection& result,
                     const std::vector<Complex>* precomputed_matched) {
    const std::size_t layers = channel.columns;
    const double inv_noise = 1.0 / noise;
    auto& s = tls_scratch<IterativeLinearScratch, 5>();
    s.rhs = precomputed_matched ? *precomputed_matched : matched_filter(channel, received);
    for (Complex& val : s.rhs) {
        val *= inv_noise;
    }

    // Initialize mu^(0) = 0, r^(0) = z_tilde, z^(0) = D^-1 r^(0), p^(0) = z^(0).
    s.mu.assign(layers, Complex{});
    s.residual = s.rhs;
    s.precond_z.resize(layers);
    double rho = 0.0;
    for (std::size_t u = 0; u < layers; ++u) {
        s.precond_z[u] = s.residual[u] * prep.lmmse_inv_diag[u];
        rho += std::real(std::conj(s.residual[u]) * s.precond_z[u]);
    }
    s.direction = s.precond_z;
    s.ap_vec.resize(layers);

    for (int iter = 0; iter < iterations && rho > 1e-30; ++iter) {
        // Compute q^(t) = A p^(t) and positive-definite quadratic form <p^(t), A p^(t)>.
        double p_dot_ap = 0.0;
        for (std::size_t row = 0; row < layers; ++row) {
            const Complex* sys_row = &prep.lmmse_system[row * layers];
            Complex sum{};
            for (std::size_t col = 0; col < layers; ++col) {
                sum += sys_row[col] * s.direction[col];
            }
            s.ap_vec[row] = sum;
            p_dot_ap += std::real(std::conj(s.direction[row]) * sum);
        }
        if (!(p_dot_ap > 1e-30) || !std::isfinite(p_dot_ap)) {
            break;
        }
        const double alpha = rho / p_dot_ap;
        for (std::size_t u = 0; u < layers; ++u) {
            s.mu[u] += alpha * s.direction[u];
        }
        // Early halt at step T - 1: skip unused residual/direction update on last iteration.
        if (iter + 1 == iterations) {
            break;
        }
        double rho_next = 0.0;
        for (std::size_t u = 0; u < layers; ++u) {
            s.residual[u] -= alpha * s.ap_vec[u];
            s.precond_z[u] = s.residual[u] * prep.lmmse_inv_diag[u];
            rho_next += std::real(std::conj(s.residual[u]) * s.precond_z[u]);
        }
        if (!(rho_next > 1e-30)) {
            break;
        }
        const double beta = rho_next / rho;
        for (std::size_t u = 0; u < layers; ++u) {
            s.direction[u] = s.precond_z[u] + beta * s.direction[u];
        }
        rho = rho_next;
    }

    result.distance_evaluations = static_cast<std::uint32_t>(iterations * layers);
    demap_unbiased_pam_maxlog(prep, s.mu, qam, result.llrs);
}

// -----------------------------------------------------------------------------
// Method 3: Forward-Sweep Gauss-Seidel Soft-LMMSE (`GS-LMMSE`)
// -----------------------------------------------------------------------------

/// @brief Method 3 (`GS-LMMSE`): Forward-sweep Gauss-Seidel iterative soft-LMMSE
///        (Dai et al., *IEEE TVT*, vol. 64, no. 6, Jun. 2015).
///
/// ### Mathematical Formulation, Zero Per-RE Divisions & Ostrowski-Reich Proof
/// Decompose the Hermitian positive-definite normal matrix $A = I_U + G \succ 0$
/// into its positive real diagonal $D = \operatorname{diag}(A)$, strictly lower
/// triangle $L_{\text{str}}$, and strictly upper triangle $L_{\text{str}}^H$:
///   $$A = D + L_{\text{str}} + L_{\text{str}}^H.$$
/// Starting from the diagonal matched-filter estimate
/// $\mu_u^{(0)} = D_{uu}^{-1} \tilde{z}_u$, each forward sweep $t = 1, \dots, T$
/// solves
///   $$(D + L_{\text{str}}) \boldsymbol{\mu}^{(t)}
///       = \tilde{\mathbf{z}} - L_{\text{str}}^H \boldsymbol{\mu}^{(t-1)}$$
/// component-by-component in place for $u = 0, \dots, U - 1$:
///   $$\mu_u^{(t)} = D_{uu}^{-1} \!\left(
///       \tilde{z}_u
///       - \sum_{j < u} A_{uj} \mu_j^{(t)}
///       - \sum_{j > u} A_{uj} \mu_j^{(t-1)}
///     \right).$$
/// Because $D_{uu}^{-1} = 1 / A_{uu}$ is precomputed once per tone in
/// `prepare_iterative_lmmse()`, every per-RE sweep requires $U(U - 1)$ CMACs,
/// $U$ real-complex scales, and **zero floating-point divisions** (unlike CG's
/// per-step $\alpha_t, \beta_t$ scalar divisions and synchronization barriers).
///
/// **Unconditional Spectral Convergence (Ostrowski-Reich Theorem):**
/// Let $\lambda \in \mathbb{C}$ and $\mathbf{v} \in \mathbb{C}^U \setminus \{\mathbf{0}\}$
/// be any eigenpair of the Gauss-Seidel iteration operator
/// $M_{\text{GS}} = -(D + L_{\text{str}})^{-1} L_{\text{str}}^H$, so
/// $(D + L_{\text{str}}) \lambda \mathbf{v} = -L_{\text{str}}^H \mathbf{v}$.
/// Taking the inner product with $\mathbf{v}^H$ and defining
///   $$d = \mathbf{v}^H D \mathbf{v} > 0, \qquad
///     z = \mathbf{v}^H L_{\text{str}} \mathbf{v} \in \mathbb{C}, \qquad
///     a = \mathbf{v}^H A \mathbf{v} = d + 2 \operatorname{Re}(z) > 0,$$
/// gives $(d + z)\lambda = -z^*$. Expanding the denominator modulus squared and
/// substituting $2 \operatorname{Re}(z) = a - d$:
///   $$|d + z|^2 = d^2 + 2 d \operatorname{Re}(z) + |z|^2
///               = d^2 + d(a - d) + |z|^2 = d a + |z|^2 > |z|^2,$$
/// because both $D \succ 0$ ($d > 0$) and $A \succ 0$ ($a > 0$). Therefore, every
/// eigenvalue of $M_{\text{GS}}$ satisfies
///   $$|\lambda|^2 = \frac{|z|^2}{d a + |z|^2} < 1 \quad \Longrightarrow \quad
///     \rho\!\left((D + L_{\text{str}})^{-1} L_{\text{str}}^H\right) < 1$$
/// unconditionally for every channel realization, spatial correlation profile,
/// SNR, and system load $U \le M$ (contrasting sharply with Jacobi iteration,
/// which diverges whenever $\rho(D^{-1}(L_{\text{str}} + L_{\text{str}}^H)) \ge 1$
/// on correlated or heavily loaded arrays).
void detect_gs_lmmse(const AdvancedPrep& prep, const std::vector<Complex>& received,
                     const Matrix& channel, double noise, const Constellation& qam,
                     int iterations, Detection& result,
                     const std::vector<Complex>* precomputed_matched) {
    const std::size_t layers = channel.columns;
    const double inv_noise = 1.0 / noise;
    auto& s = tls_scratch<IterativeLinearScratch, 6>();
    s.rhs = precomputed_matched ? *precomputed_matched : matched_filter(channel, received);
    s.mu.resize(layers);
    // Warm-start at the diagonal matched-filter estimate mu_u^(0) = D_{uu}^-1 z_tilde_u.
    for (std::size_t u = 0; u < layers; ++u) {
        s.rhs[u] *= inv_noise;
        s.mu[u] = s.rhs[u] * prep.lmmse_inv_diag[u];
    }

    // Execute T forward Gauss-Seidel sweeps updating s.mu[u] in place so indices
    // j < u automatically contribute mu_j^(t) and indices j > u contribute mu_j^(t-1).
    for (int sweep = 0; sweep < iterations; ++sweep) {
        for (std::size_t u = 0; u < layers; ++u) {
            const Complex* sys_row = &prep.lmmse_system[u * layers];
            Complex off_diag_sum{};
            for (std::size_t j = 0; j < layers; ++j) {
                if (j != u) {
                    off_diag_sum += sys_row[j] * s.mu[j];
                }
            }
            s.mu[u] = (s.rhs[u] - off_diag_sum) * prep.lmmse_inv_diag[u];
        }
    }

    result.distance_evaluations = static_cast<std::uint32_t>(iterations * layers);
    demap_unbiased_pam_maxlog(prep, s.mu, qam, result.llrs);
}

// =============================================================================
// 6. Method 6: Per-Tone Eigenspace Orthogonal AMP (`SVD-OAMP`; Ma & Ping 2017 /
//    Rangan, Schniter & Fletcher VAMP 2019)
// =============================================================================

/// @brief Rutishauser's cyclic complex Jacobi Hermitian eigensolver
///        $G_{\text{raw}} = V \Xi V^H$ ($U \le 64$, amortized once per subcarrier).
///
/// ### Mathematical Derivation of Complex Rutishauser Plane Rotations
/// Diagonalizes an $n \times n$ complex Hermitian positive-semidefinite Gram
/// matrix $G_{\text{raw}} = H^H H$ by applying cyclic sweeps over all upper-triangle
/// index pairs $(p, q)$ ($0 \le p < q < n$). For a non-negligible off-diagonal
/// pivot $A_{pq} = r e^{i\phi}$ ($r = |A_{pq}| > \text{tol}$), we factor out the
/// complex unit phase $e^{i\phi} = A_{pq} / r$ and construct the unitary
/// $2 \times 2$ plane rotation embedded in $(p, q)$:
///   $$J_{pq} = \begin{bmatrix} c & -s e^{i\phi} \\ s e^{-i\phi} & c \end{bmatrix},
///     \qquad c \in \mathbb{R}_{>0},\; s = t c \in \mathbb{R},\; c^2 + s^2 = 1.$$
/// Similarity transformation $A' = J_{pq}^H A J_{pq}$ annihilates $A'_{pq} = A'_{qp} = 0$
/// if and only if $t = s / c$ satisfies the quadratic Jacobi tangent equation
///   $$t^2 + 2 \tau t - 1 = 0, \qquad \tau = \frac{d_p - d_q}{2 r}.$$
/// Selecting Rutishauser's smaller-magnitude root (Rutishauser, *Numer. Math.*,
/// vol. 9, 1966)
///   $$t = \frac{\operatorname{sign}(\tau)}{|\tau| + \sqrt{1 + \tau^2}} \in [-1, 1]$$
/// prevents catastrophic floating-point cancellation when $|\tau| \gg 1$,
/// guarantees $|t| \le 1$ (rotation angle $|\theta| \le \pi / 4$ for fast
/// asymptotic quadratic convergence across sweeps), and yields exact rank-1
/// diagonal updates $d'_p = d_p + t r$ and $d'_q = d_q - t r$ without
/// re-evaluating $2 \times 2$ inner products. Final eigenvalues $\xi_k$ are
/// floored at $0$ to eliminate sub-epsilon negative roundoff in the nullspace
/// when $H$ is ill-conditioned.
void hermitian_eigendecompose(const Matrix& hermitian_mat, std::vector<Complex>& eigvecs,
                              std::vector<double>& eigvals) {
    JacobiEigenOptions opts;
    opts.rel_tol = 1e-15;
    opts.max_sweeps = 60;
    opts.use_diag_norm = true;
    opts.compute_eigenvectors = true;
    opts.clamp_nonnegative = true;
    opts.sort_order = 0;
    Matrix vec_mat;
    hermitian_jacobi_eigen(hermitian_mat, eigvals, &vec_mat, opts);
    eigvecs = std::move(vec_mat.values);
}

/// @brief Precompute the per-tone eigenspace $G_{\text{raw}} = H^H H = V \Xi V^H$
///        and squared modulus table $|V_{uk}|^2$ for $O(U^2)$-per-RE `SVD-OAMP`.
///
/// Executed once per subcarrier and amortized across all scheduled data OFDM
/// symbols on that subcarrier; storing both $V$, $V^H$, and $|V_{uk}|^2$ lets
/// every per-RE iteration evaluate $V^H \hat{\mathbf{x}}_A$, $V \tilde{\boldsymbol{\Delta}}$,
/// $C_{uu}$, and $\gamma_u$ via contiguous row-wise inner products.
void prepare_oamp(AdvancedPrep& prep, const Matrix& channel, const Constellation& qam,
                  const Matrix* precomputed_gram, NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t layers = channel.columns;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    Matrix local_gram;
    if (!precomputed_gram) {
        if (exact_fp64) {
            local_gram = hermitian_gram(channel);
        } else {
            local_gram = Matrix(layers, layers);
            for (std::size_t ant = 0; ant < channel.rows; ++ant) {
                const Complex* h_row = &channel.values[ant * layers];
                for (std::size_t r = 0; r < layers; ++r) {
                    const Complex conj_hr = std::conj(h_row[r]);
                    for (std::size_t c = 0; c <= r; ++c) {
                        local_gram(r, c) = quantize_core_complex(
                            local_gram(r, c) + quantize_core_complex(conj_hr * h_row[c], prec), prec);
                    }
                }
            }
            for (std::size_t r = 0; r < layers; ++r) {
                for (std::size_t c = 0; c < r; ++c) {
                    local_gram(c, r) = std::conj(local_gram(r, c));
                }
            }
        }
    }
    const Matrix& raw_gram = precomputed_gram ? *precomputed_gram : local_gram;

    prep.inphase_bits = extract_axis_bits(qam, true);
    prep.quadrature_bits = extract_axis_bits(qam, false);
    hermitian_eigendecompose(raw_gram, prep.oamp_eigvecs, prep.oamp_eigvals);

    if (!exact_fp64) {
        for (Complex& v : prep.oamp_eigvecs) {
            v = quantize_sram_complex(v, prec);
        }
        for (double& ev : prep.oamp_eigvals) {
            ev = std::max(0.0, quantize_sram_scalar(ev, prec));
        }
    }

    prep.oamp_eigvecs_h.resize(layers * layers);
    prep.oamp_abs_v_sq.resize(layers * layers);
    for (std::size_t row = 0; row < layers; ++row) {
        for (std::size_t col = 0; col < layers; ++col) {
            const Complex v_rc = prep.oamp_eigvecs[row * layers + col];
            prep.oamp_eigvecs_h[col * layers + row] = std::conj(v_rc);
            const double abs_sq = std::norm(v_rc);
            prep.oamp_abs_v_sq[row * layers + col] = exact_fp64 ? abs_sq : quantize_sram_scalar(abs_sq, prec);
        }
    }
}

/// @brief Separable 1-D PAM posterior mean and variance under complex circular
///        Gaussian pseudo-observation $r = \eta / \tau \sim \mathcal{CN}(s, 1 / \tau)$.
///
/// Because $-\tau |s - r|^2 = -\tau (s_{\text{re}}^2 + s_{\text{im}}^2) + 2(\eta_{\text{re}} s_{\text{re}} + \eta_{\text{im}} s_{\text{im}}) - \tau |r|^2$,
/// the 2-D QAM posterior factors into two independent $\sqrt{|\mathcal{Q}|}$-point
/// 1-D PAM posteriors ($2\sqrt{|\mathcal{Q}|}$ exponentials instead of $|\mathcal{Q}|$).
inline void pam_gaussian_moments(const Constellation& qam, double tau, Complex eta,
                                 Complex& mean_out, double& var_out) {
    constexpr double kMinVar = 1e-12;
    const std::size_t side = qam.axis_levels.size();
    const double* levels = qam.axis_levels.data();
    std::array<double, 16> log_w{};
    std::array<double, 16> probs{};

    const auto one_axis = [&](double eta_coord, double& ax_mean, double& ax_var) {
        double max_w = -kInfinity;
        for (std::size_t i = 0; i < side; ++i) {
            const double lvl = levels[i];
            log_w[i] = -tau * lvl * lvl + 2.0 * eta_coord * lvl;
            max_w = std::max(max_w, log_w[i]);
        }
        double mass = 0.0;
        double first = 0.0;
        for (std::size_t i = 0; i < side; ++i) {
            probs[i] = std::exp(log_w[i] - max_w);
            mass += probs[i];
            first += probs[i] * levels[i];
        }
        const double inv_mass = 1.0 / mass;
        ax_mean = first * inv_mass;
        double second_centered = 0.0;
        for (std::size_t i = 0; i < side; ++i) {
            const double diff = levels[i] - ax_mean;
            second_centered += (probs[i] * inv_mass) * diff * diff;
        }
        ax_var = second_centered;
    };

    double mean_re = 0.0, var_re = 0.0, mean_im = 0.0, var_im = 0.0;
    one_axis(eta.real(), mean_re, var_re);
    one_axis(eta.imag(), mean_im, var_im);
    mean_out = {mean_re, mean_im};
    var_out = std::max(var_re + var_im, kMinVar);
}

/// @brief Separable 1-D PAM exact log-sum-exp bit LLRs from Gaussian cavity $(\tau_u, \eta_u)$.
void write_pam_cavity_llrs(const AdvancedPrep& prep, const std::vector<double>& cavity_tau,
                           const std::vector<Complex>& cavity_eta, const Constellation& qam,
                           double clip, std::vector<double>& llrs) {
    const std::size_t layers = cavity_tau.size();
    const std::size_t side = qam.axis_levels.size();
    const double* levels = qam.axis_levels.data();
    const int qm = qam.bits_per_symbol;
    llrs.assign(layers * qm, 0.0);

    std::array<double, 16> inphase_weights{};
    std::array<double, 16> quadrature_weights{};
    for (std::size_t u = 0; u < layers; ++u) {
        const double tau = cavity_tau[u];
        const Complex eta = cavity_eta[u];
        for (std::size_t idx = 0; idx < side; ++idx) {
            const double lvl = levels[idx];
            inphase_weights[idx] = -tau * lvl * lvl + 2.0 * eta.real() * lvl;
            quadrature_weights[idx] = -tau * lvl * lvl + 2.0 * eta.imag() * lvl;
        }
        for (std::size_t bit_idx = 0; bit_idx < prep.inphase_bits.positions.size(); ++bit_idx) {
            double in_zero = -kInfinity, in_one = -kInfinity;
            double qu_zero = -kInfinity, qu_one = -kInfinity;
            for (std::size_t idx = 0; idx < side; ++idx) {
                if (prep.inphase_bits.values[idx][bit_idx] == 0) {
                    in_zero = log_add(in_zero, inphase_weights[idx]);
                } else {
                    in_one = log_add(in_one, inphase_weights[idx]);
                }
                if (prep.quadrature_bits.values[idx][bit_idx] == 0) {
                    qu_zero = log_add(qu_zero, quadrature_weights[idx]);
                } else {
                    qu_one = log_add(qu_one, quadrature_weights[idx]);
                }
            }
            llrs[u * qm + prep.inphase_bits.positions[bit_idx]] =
                std::clamp(in_zero - in_one, -clip, clip);
            llrs[u * qm + prep.quadrature_bits.positions[bit_idx]] =
                std::clamp(qu_zero - qu_one, -clip, clip);
        }
    }
}

/// @brief Thread-local scratch for per-RE `SVD-OAMP`.
struct OampScratch {
    std::vector<Complex> matched;      ///< Raw matched filter $H^H \mathbf{y} \in \mathbb{C}^U$.
    std::vector<Complex> tilde_z;      ///< Eigenspace matched filter $\tilde{\mathbf{z}} = V^H H^H \mathbf{y}$.
    std::vector<Complex> site_natural; ///< Damped scalar-precision natural message $\lambda_A \hat{\mathbf{x}}_A$.
    std::vector<Complex> x_prior;      ///< Linear-module input mean $\hat{\mathbf{x}}_A = v_A (\lambda_A \hat{\mathbf{x}}_A)$.
    std::vector<Complex> tilde_x;      ///< Eigenspace prior mean $\tilde{\mathbf{x}}_A = V^H \hat{\mathbf{x}}_A$.
    std::vector<Complex> tilde_delta;  ///< Eigenspace innovation $\tilde{\Delta}_k = w_k (\tilde{z}_k - \xi_k \tilde{x}_{A,k})$.
    std::vector<Complex> x_post;       ///< Gaussian LMMSE posterior mean $\hat{\mathbf{x}}_{\text{post}} = \hat{\mathbf{x}}_A + V \tilde{\boldsymbol{\Delta}}$.
    std::vector<double> mode_cov;      ///< Eigenmode posterior variance $c_k = \sigma^2 w_k$.
    std::vector<double> mode_alpha;    ///< Eigenmode shrinkage gain $\alpha_k = w_k \xi_k$.
    std::vector<double> cavity_tau;    ///< Per-layer extrinsic linear precision $\tau_{B,u} = \gamma_u / C_{uu}$.
    std::vector<Complex> cavity_eta;   ///< Per-layer extrinsic natural parameter $\eta_{B,u} = \tau_{B,u} r_{B,u}$.
    std::vector<Complex> tilted_mean;  ///< Denoiser MMSE posterior mean $\hat{s}_u = \mathbb{E}[s_u \mid r_{B,u}, \tau_{B,u}]$.
    std::vector<double> tilted_var;    ///< Denoiser MMSE posterior variance $v_u = \operatorname{Var}(s_u \mid r_{B,u}, \tau_{B,u})$.
};

/// @brief Method 6 (`SVD-OAMP`): Per-tone eigenspace Orthogonal / Vector AMP in
///        $O(U^2)$ MACs per RE (Ma & Ping, *IEEE Access*, 2017; Rangan,
///        Schniter, and Fletcher, *IEEE TIT*, 2019).
///
/// ### 1. $O(U^2)$ Componentwise Divergence-Free Linear Module
/// Unlike standard AMP—which assumes i.i.d. sub-Gaussian $H$—OAMP/VAMP remains
/// asymptotically Bayes-optimal on **unitarily invariant / arbitrarily
/// ill-conditioned** channels by exchanging *divergence-free* (extrinsic)
/// messages between a linear MMSE estimator and a separable constellation
/// denoiser. Given isotropic prior precision $\lambda_A = 1 / v_A$ and prior
/// mean $\hat{\mathbf{x}}_A$, the precomputed eigendecomposition
/// $G_{\text{raw}} = H^H H = V \Xi V^H$ ($\Xi = \operatorname{diag}(\xi_0, \dots, \xi_{U-1})$)
/// diagonalizes the Gaussian posterior covariance for *every* scalar $v_A$
/// without per-RE matrix inversion:
///   $$w_k = \frac{v_A}{\sigma^2 + v_A \xi_k}, \qquad
///     c_k = \sigma^2 w_k = \frac{\sigma^2 v_A}{\sigma^2 + v_A \xi_k}, \qquad
///     \alpha_k = w_k \xi_k = \frac{v_A \xi_k}{\sigma^2 + v_A \xi_k} = 1 - \lambda_A c_k.$$
/// In the spatial domain, the posterior mean update $\boldsymbol{\Delta} = V \tilde{\boldsymbol{\Delta}}$
/// with $\tilde{\Delta}_k = w_k (\tilde{z}_k - \xi_k (V^H \hat{\mathbf{x}}_A)_k)$,
/// exact posterior diagonal variance $C_{uu}$, and effective layer gain
/// $\gamma_u = 1 - \lambda_A C_{uu}$ follow in $O(U^2)$ MACs:
///   $$C_{uu} = \sum_{k=0}^{U-1} |V_{uk}|^2 c_k, \qquad
///     \gamma_u = \sum_{k=0}^{U-1} |V_{uk}|^2 \alpha_k.$$
/// Dividing the Gaussian posterior $\mathcal{CN}(\hat{x}_{A,u} + \Delta_u, C_{uu})$
/// by the Gaussian prior $\mathcal{CN}(\hat{x}_{A,u}, v_A)$ yields each stream's
/// componentwise cavity precision $\tau_{B,u} = C_{uu}^{-1} - \lambda_A = \gamma_u / C_{uu}$
/// and extrinsic linear pseudo-observation
///   $$r_{B,u} = \frac{\eta_{B,u}}{\tau_{B,u}}
///             = \hat{x}_{A,u} + \frac{\Delta_u}{\gamma_u}, \qquad
///     \eta_{B,u} = \tau_{B,u} \hat{x}_{A,u} + \frac{\Delta_u}{C_{uu}}.$$
/// Differentiating $r_{B,u}$ with respect to stream $u$'s own input $\hat{x}_{A,u}$,
/// noting $\frac{\partial \Delta_u}{\partial \hat{x}_{A,u}} = -\sum_{k=0}^{U-1} |V_{uk}|^2 w_k \xi_k = -\gamma_u$,
/// proves **exact componentwise zero self-feedback on every spatial stream**:
///   $$\frac{\partial r_{B,u}}{\partial \hat{x}_{A,u}}
///       = 1 + \frac{1}{\gamma_u} (-\gamma_u) = 0 \qquad \forall u \in \{0, \dots, U - 1\},$$
/// even under severe near-far power imbalance where trace-averaged scalar OAMP
/// ($\gamma_{\text{scalar}} = \frac{1}{U}\sum_k \alpha_k$) leaks self-noise onto
/// unequal-norm columns.
///
/// ### 2. Stein/Wirtinger Divergence Double-Clipping & Variance-Domain State Evolution
/// For the circular-Gaussian QAM denoiser $\eta_u(r_{B,u}) = \mathbb{E}[s_u \mid r_{B,u}, \tau_{B,u}]$
/// with posterior variance $v_u = \operatorname{Var}(s_u \mid r_{B,u}, \tau_{B,u})$,
/// complex Stein's lemma / Wirtinger differentiation gives the exact local
/// sensitivity
///   $$\alpha_{\text{div}, u} = \frac{\partial \eta_u(r_{B,u})}{\partial r_{B,u}}
///                            = \tau_{B,u} v_u \in [0, 1].$$
/// To safeguard the extrinsic division $(1 - \bar{\alpha})^{-1}$ when high-SNR
/// streams approach hard QAM decisions, $\tau_{B,u} v_u$ is **double-clipped**:
/// first clamped per stream to $[0, 0.999]$ before averaging, and then clamped
/// on the layer mean $\bar{\alpha} = \frac{1}{U}\sum_u \operatorname{clip}(\tau_{B,u} v_u, 0, 0.999)$
/// to $[0, 0.995]$. The extrinsic denoiser message and scalar variance update
/// follow Ma & Ping (2017, Eqs. 19–21):
///   $$x_{\text{ext}, u} = \frac{\hat{s}_u - \bar{\alpha}\, r_{B,u}}{1 - \bar{\alpha}}, \qquad
///     v_A^{\text{prop}} = \frac{\bar{v}_{\text{post}} (1 - 2\bar{\alpha}) + \bar{\alpha}^2 \bar{v}_B}{(1 - \bar{\alpha})^2},$$
/// where $\bar{v}_{\text{post}} = \frac{1}{U}\sum_u v_u$ and
/// $\bar{v}_B = \frac{1}{U}\sum_u \tau_{B,u}^{-1}$ are arithmetic means in the
/// **variance domain**. Averaging precisions ($\frac{1}{U}\sum_u v_u^{-1}$)
/// instead of variances fails catastrophically under unequal fading via
/// **Jensen's inequality**:
///   $$\frac{1}{U} \sum_{u=0}^{U-1} \frac{1}{v_u}
///       \ge \left(\frac{1}{U} \sum_{u=0}^{U-1} v_u\right)^{-1},$$
/// because a single strong stream with $v_u \to 0$ drives the mean precision to
/// $+\infty$, collapsing $v_A \to 0$ prematurely and freezing interference
/// cancellation before weaker faded streams resolve.
void detect_oamp(const AdvancedPrep& prep, const std::vector<Complex>& received,
                 const Matrix& channel, double noise, const Constellation& qam,
                 const DetectorOptions& options, Detection& result,
                 const std::vector<Complex>* precomputed_matched) {
    const std::size_t layers = channel.columns;
    auto& s = tls_scratch<OampScratch, 7>();
    const NumericPrecision prec = options.precision;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    if (exact_fp64) {
        s.matched = precomputed_matched ? *precomputed_matched : matched_filter(channel, received);
    } else {
        s.matched.assign(layers, Complex{});
        for (std::size_t ant = 0; ant < channel.rows; ++ant) {
            const Complex y_ant = received[ant];
            const Complex* h_row = &channel.values[ant * layers];
            for (std::size_t u = 0; u < layers; ++u) {
                s.matched[u] = quantize_core_complex(
                    s.matched[u] + quantize_core_complex(std::conj(h_row[u]) * y_ant, prec), prec);
            }
        }
    }

    // Transform matched filter into the subcarrier eigenbasis once per RE: tilde_z = V^H * (H^H y).
    s.tilde_z.resize(layers);
    for (std::size_t k = 0; k < layers; ++k) {
        const Complex* vh_row = &prep.oamp_eigvecs_h[k * layers];
        Complex dot{};
        for (std::size_t u = 0; u < layers; ++u) {
            dot = exact_fp64
                ? (dot + vh_row[u] * s.matched[u])
                : quantize_core_complex(dot + quantize_core_complex(vh_row[u] * s.matched[u], prec), prec);
        }
        s.tilde_z[k] = dot;
    }

    double site_precision = 1.0; // Uniform unit-energy QAM prior precision 1 / E[|s|^2] = 1.
    s.site_natural.assign(layers, Complex{});
    s.x_prior.assign(layers, Complex{});
    s.tilde_x.resize(layers);
    s.tilde_delta.resize(layers);
    s.x_post.resize(layers);
    s.mode_cov.resize(layers);
    s.mode_alpha.resize(layers);
    s.cavity_tau.resize(layers);
    s.cavity_eta.resize(layers);
    s.tilted_mean.resize(layers);
    s.tilted_var.resize(layers);

    // O(U^2) eigenspace linear MMSE module: projects x_prior into V^H, applies
    // diagonal spectral weights (w_k, c_k, alpha_k), and extracts each stream's
    // divergence-free Gaussian cavity (tau_{B,u}, eta_{B,u}).
    const auto compute_eigenspace_cavity = [&]() {
        const double v_a = quantize_core_scalar(1.0 / site_precision, prec);
        for (std::size_t u = 0; u < layers; ++u) {
            s.x_prior[u] = quantize_core_complex(s.site_natural[u] * v_a, prec);
        }
        for (std::size_t k = 0; k < layers; ++k) {
            const Complex* vh_row = &prep.oamp_eigvecs_h[k * layers];
            Complex dot{};
            for (std::size_t u = 0; u < layers; ++u) {
                dot = exact_fp64
                    ? (dot + vh_row[u] * s.x_prior[u])
                    : quantize_core_complex(dot + quantize_core_complex(vh_row[u] * s.x_prior[u], prec), prec);
            }
            s.tilde_x[k] = dot;
            const double lambda_k = prep.oamp_eigvals[k];
            const double denom = quantize_core_scalar(noise + quantize_core_scalar(v_a * lambda_k, prec), prec);
            const double w_k = quantize_core_scalar(v_a / std::max(denom, minimum_reduced_pivot(prec)), prec);
            s.mode_cov[k] = quantize_core_scalar(noise * w_k, prec);
            s.mode_alpha[k] = quantize_core_scalar(w_k * lambda_k, prec);
            s.tilde_delta[k] = quantize_core_complex(
                w_k * quantize_core_complex(s.tilde_z[k] - quantize_core_complex(lambda_k * dot, prec), prec), prec);
        }
        const double max_tau = (options.ep_variance_floor > 0.0)
                                   ? (1.0 / options.ep_variance_floor)
                                   : kInfinity;
        for (std::size_t u = 0; u < layers; ++u) {
            const Complex* v_row = &prep.oamp_eigvecs[u * layers];
            const double* v_sq_row = &prep.oamp_abs_v_sq[u * layers];
            Complex delta_u{};
            double c_uu = 0.0;
            double gamma_u = 0.0;
            for (std::size_t k = 0; k < layers; ++k) {
                delta_u = exact_fp64
                    ? (delta_u + v_row[k] * s.tilde_delta[k])
                    : quantize_core_complex(delta_u + quantize_core_complex(v_row[k] * s.tilde_delta[k], prec), prec);
                c_uu = exact_fp64
                    ? (c_uu + v_sq_row[k] * s.mode_cov[k])
                    : quantize_core_scalar(c_uu + quantize_core_scalar(v_sq_row[k] * s.mode_cov[k], prec), prec);
                gamma_u = exact_fp64
                    ? (gamma_u + v_sq_row[k] * s.mode_alpha[k])
                    : quantize_core_scalar(gamma_u + quantize_core_scalar(v_sq_row[k] * s.mode_alpha[k], prec), prec);
            }
            s.x_post[u] = quantize_core_complex(s.x_prior[u] + delta_u, prec);
            c_uu = std::max(c_uu, exact_fp64 ? 1e-15 : minimum_reduced_pivot(prec));
            gamma_u = std::max(gamma_u, 0.0);
            double tau_u = quantize_core_scalar(gamma_u / c_uu, prec);
            // Cancellation-free cavity natural parameter (d r_{B,u} / d x_{A,u} == 0):
            // eta_u = x_post / C_uu - site_precision * x_prior
            //       = (gamma_u * x_prior + delta_u) / C_uu = tau_u * x_prior + delta_u / C_uu.
            Complex eta_u = (tau_u > 0.0)
                ? quantize_core_complex(quantize_core_complex(tau_u * s.x_prior[u], prec) + quantize_core_complex(delta_u / c_uu, prec), prec)
                : Complex{};
            if (tau_u > max_tau) {
                eta_u *= (max_tau / tau_u);
                tau_u = max_tau;
            }
            s.cavity_tau[u] = tau_u;
            s.cavity_eta[u] = eta_u;
        }
    };

    for (int iter = 0; iter < options.oamp_iterations; ++iter) {
        compute_eigenspace_cavity();
        double v_post_sum = 0.0;
        double v_b_sum = 0.0;
        double alpha_sum = 0.0;
        for (std::size_t u = 0; u < layers; ++u) {
            pam_gaussian_moments(qam, s.cavity_tau[u], s.cavity_eta[u],
                                 s.tilted_mean[u], s.tilted_var[u]);
            const double tau_u = std::max(s.cavity_tau[u], 1e-12);
            v_post_sum += s.tilted_var[u];
            v_b_sum += 1.0 / tau_u;
            // First clip of Stein/Wirtinger divergence tau_{B,u} * v_u to [0, 0.999] per stream.
            alpha_sum += std::clamp(tau_u * s.tilted_var[u], 0.0, 0.999);
        }
        // Variance-domain state evolution (Ma & Ping 2017, Eqs. 19-21) with
        // second clip on layer-mean divergence bar{alpha} in [0, 0.995].
        // Averaging variances rather than precisions avoids Jensen's-inequality
        // collapse when strong UEs saturate ahead of faded UEs.
        const double inv_layers = 1.0 / static_cast<double>(layers);
        const double mean_v_post = v_post_sum * inv_layers;
        const double mean_v_b = v_b_sum * inv_layers;
        const double mean_alpha = std::clamp(alpha_sum * inv_layers, 0.0, 0.995);
        const double one_minus_alpha = 1.0 - mean_alpha;
        const double numer_v_a = mean_v_post * (1.0 - 2.0 * mean_alpha)
                               + mean_alpha * mean_alpha * mean_v_b;
        const double prop_v_a = std::max(numer_v_a / (one_minus_alpha * one_minus_alpha),
                                         std::max(options.ep_variance_floor, 1e-6));
        const double prop_scalar_prec = 1.0 / prop_v_a;
        if (!std::isfinite(prop_scalar_prec) || !(prop_scalar_prec > 0.0)) {
            result.rejected_sites += layers;
            continue;
        }
        site_precision += options.ep_damping * (prop_scalar_prec - site_precision);
        for (std::size_t u = 0; u < layers; ++u) {
            const Complex r_b = (s.cavity_tau[u] > 0.0)
                                    ? (s.cavity_eta[u] / s.cavity_tau[u])
                                    : Complex{};
            const Complex x_ext = (s.tilted_mean[u] - mean_alpha * r_b) / one_minus_alpha;
            const Complex prop_nat = prop_scalar_prec * x_ext;
            if (std::isfinite(prop_nat.real()) && std::isfinite(prop_nat.imag())) {
                s.site_natural[u] += options.ep_damping * (prop_nat - s.site_natural[u]);
            }
        }
    }

    compute_eigenspace_cavity();
    result.distance_evaluations = static_cast<std::uint32_t>(options.oamp_iterations * layers);
    write_pam_cavity_llrs(prep, s.cavity_tau, s.cavity_eta, qam, options.llr_clip, result.llrs);
}

// =============================================================================
// 7. Method 7: Matrix-Free Bayesian AMP (`AMP`; Donoho et al. 2009 / Jeon et al. 2015)
// =============================================================================

/// @brief Precompute per-layer squared column norms $g_u = \|\mathbf{h}_u\|_2^2$,
///        reciprocals $g_u^{-1}$, and mean entry power $\bar{g} = \frac{1}{M U}\|H\|_F^2$
///        in $M U$ real multiply-adds per tone (zero Gram matrix formation).
void prepare_amp(AdvancedPrep& prep, const Matrix& channel, const Constellation& qam) {
    const std::size_t antennas = channel.rows;
    const std::size_t layers = channel.columns;
    prep.inphase_bits = extract_axis_bits(qam, true);
    prep.quadrature_bits = extract_axis_bits(qam, false);
    prep.amp_col_sq_norms.assign(layers, 0.0);
    prep.amp_inv_col_sq_norms.assign(layers, 0.0);

    double total_power = 0.0;
    for (std::size_t m = 0; m < antennas; ++m) {
        const Complex* h_row = &channel.values[m * layers];
        for (std::size_t u = 0; u < layers; ++u) {
            const double p = std::norm(h_row[u]);
            prep.amp_col_sq_norms[u] += p;
            total_power += p;
        }
    }
    for (std::size_t u = 0; u < layers; ++u) {
        prep.amp_inv_col_sq_norms[u] = (prep.amp_col_sq_norms[u] > 1e-30)
                                           ? (1.0 / prep.amp_col_sq_norms[u])
                                           : 0.0;
    }
    prep.amp_mean_entry_power = total_power / static_cast<double>(antennas * layers);
}

/// @brief Thread-local buffers for matrix-free complex `AMP`.
struct AmpScratch {
    std::vector<Complex> s_hat;      ///< Current denoiser posterior symbol mean $\hat{\mathbf{s}}^{(t)} \in \mathbb{C}^U$.
    std::vector<Complex> z_res;      ///< Current Onsager-corrected antenna residual $\mathbf{z}_{\text{res}}^{(t)} \in \mathbb{C}^M$.
    std::vector<Complex> z_prev;     ///< Previous antenna residual $\mathbf{z}_{\text{res}}^{(t-1)} \in \mathbb{C}^M$.
    std::vector<double> cavity_tau;  ///< Effective per-layer Gaussian precision $\tau_{B,u}^{(t)} = g_u / \tau_{\text{res}}^{(t)}$.
    std::vector<Complex> cavity_eta; ///< Effective natural parameter $\eta_{B,u}^{(t)} = \tau_{B,u}^{(t)} r_u^{(t)}$.
};

/// @brief Method 7 (`AMP`): Matrix-free Bayesian Approximate Message Passing in
///        $2 M U$ complex MACs per iteration (Donoho, Maleki, and Montanari,
///        *PNAS*, 2009; Jeon, Ghods, Maleki, and Studer, *IEEE ISIT*, 2015).
///
/// ### 1. Matrix-Free Iteration & Scalar Marchenko-Pastur Onsager Reaction
/// Avoids forming or factoring $H^H H$ altogether, touching $H$ only through one
/// forward product $H \hat{\mathbf{s}}^{(t)}$ ($M U$ CMACs) and one adjoint
/// product $H^H \mathbf{z}_{\text{res}}^{(t)}$ ($M U$ CMACs) per iteration
/// ($2 I M U$ CMACs per RE total):
///   $$\tau_{\text{res}}^{(t)} = \sigma^2 + \bar{g} U \bar{v}^{(t)}, \qquad
///     \mathbf{z}_{\text{res}}^{(t)} = \mathbf{y} - H \hat{\mathbf{s}}^{(t)}
///       + \underbrace{\frac{\bar{g} U \bar{v}^{(t)}}{\tau_{\text{res}}^{(t-1)}} \mathbf{z}_{\text{res}}^{(t-1)}}_{\text{scalar Marchenko-Pastur Onsager reaction}},$$
///   $$r_u^{(t)} = \hat{s}_u^{(t)} + \frac{1}{g_u} \mathbf{h}_u^H \mathbf{z}_{\text{res}}^{(t)}, \qquad
///     \tau_{B,u}^{(t)} = \min\!\left(\frac{g_u}{\tau_{\text{res}}^{(t)}},\, \tau_{\max}\right), \qquad
///     \hat{s}_u^{(t+1)} = \mathbb{E}\!\left[s_u \mid r_u^{(t)}, \tau_{B,u}^{(t)}\right],$$
/// initialized at $\hat{\mathbf{s}}^{(0)} = \mathbf{0}$, $\mathbf{z}_{\text{res}}^{(-1)} = \mathbf{0}$,
/// and uniform prior variance $\bar{v}^{(0)} = 1$.
///
/// ### 2. Why Rank-$U$ Jacobian Structure Breaks Scalar Onsager on Planar Arrays
/// In belief propagation on dense factor graphs, the exact first-order feedback
/// from $\mathbf{z}_{\text{res}}^{(t-1)}$ into $H \hat{\mathbf{s}}^{(t)}$ is
/// governed by the $M \times M$ **rank-$U$ Jacobian operator**
///   $$J^{(t)} = \frac{\partial \big(H \boldsymbol{\eta}(\mathbf{r}^{(t-1)})\big)}{\partial \mathbf{z}_{\text{res}}^{(t-1)}}
///             = H \, \operatorname{diag}\!\left(\frac{\tau_{B,u}^{(t-1)} v_u^{(t)}}{g_u}\right) H^H
///             = \frac{1}{\tau_{\text{res}}^{(t-1)}} H \operatorname{diag}\!\big(v_u^{(t)}\big) H^H.$$
/// On zero-mean i.i.d. sub-Gaussian channels as $M, U \to \infty$, Marchenko-Pastur
/// concentration makes $H \operatorname{diag}(v_u^{(t)}) H^H$ act on the previous
/// residual subspace like the isotropic scalar multiple
/// $(\bar{g} U \bar{v}^{(t)}) I_M$, so the scalar Onsager term cancels memory
/// feedback cleanly. On spatially correlated 3GPP planar arrays (CDL-A/C/D and
/// UMa NLOS), however, user steering vectors cluster along dominant angular
/// subspaces with $\lambda_{\max}(H^H H) \gg M \bar{g}$ while $J^{(t)}$ remains
/// strictly rank-$U$ ($U \le M$). Subtracting $J^{(t)} \mathbf{z}_{\text{res}}^{(t-1)}$
/// while adding back the isotropic scalar $\frac{\bar{g} U \bar{v}^{(t)}}{\tau_{\text{res}}^{(t-1)}} \mathbf{z}_{\text{res}}^{(t-1)}$
/// **under-cancels** dominant eigenmodes ($\lambda_k > M \bar{g}$) and
/// **over-corrects** weak/null modes, creating an unstable feedback eigenvalue
/// $> 1$ and exponential residual growth across iterations.
///
/// ### 3. $10^{60}$ Runaway Norm Guard
/// Before overflow reaches IEEE-754 `Inf` / `NaN` (around $\sim 10^{308}$ in
/// `double` or $\sim 10^{154}$ in `|z_m|`), checking `!std::isfinite(...)` or
/// `std::norm(z_m) > 1e60` (`|z_m|^2 > 10^{60}`) catches oscillatory runaway
/// cleanly, flags `result.used_fallback = true`, and emits finite LLRs from the
/// last valid cavity state so Monte Carlo campaigns record AMP's true physical
/// divergence floor without `NaN` corruption.
void detect_amp(const AdvancedPrep& prep, const std::vector<Complex>& received,
                const Matrix& channel, double noise, const Constellation& qam,
                const DetectorOptions& options, Detection& result) {
    const std::size_t antennas = channel.rows;
    const std::size_t layers = channel.columns;
    auto& s = tls_scratch<AmpScratch, 8>();
    s.s_hat.assign(layers, Complex{});
    s.z_res.assign(antennas, Complex{});
    s.z_prev.assign(antennas, Complex{});
    s.cavity_tau.assign(layers, 0.0);
    s.cavity_eta.assign(layers, Complex{});

    double mean_symbol_var = 1.0;
    double prev_tau_res = 1.0;
    const double max_tau = (options.ep_variance_floor > 0.0)
                               ? (1.0 / options.ep_variance_floor)
                               : 1e6;

    for (int iter = 0; iter < options.oamp_iterations; ++iter) {
        const double interference_var =
            prep.amp_mean_entry_power * static_cast<double>(layers) * mean_symbol_var;
        const double tau_res = std::max(noise + interference_var, 1e-15);
        const double onsager = (iter == 0) ? 0.0 : (interference_var / prev_tau_res);

        // 1. Antenna-domain residual with Onsager reaction: z^(t) = y - H s_hat^(t) + onsager * z^(t-1).
        bool diverged = false;
        for (std::size_t m = 0; m < antennas; ++m) {
            const Complex* h_row = &channel.values[m * layers];
            Complex hs{};
            for (std::size_t u = 0; u < layers; ++u) {
                hs += h_row[u] * s.s_hat[u];
            }
            const Complex z_m = received[m] - hs + onsager * s.z_prev[m];
            if (!std::isfinite(z_m.real()) || !std::isfinite(z_m.imag()) || std::norm(z_m) > 1e60) {
                diverged = true;
                break;
            }
            s.z_res[m] = z_m;
        }
        if (diverged) {
            result.used_fallback = true;
            break;
        }

        // 2. Matched-filter step: r_u^(t) = s_hat_u^(t) + (1 / g_u) * (h_u^H z^(t)).
        std::fill(s.cavity_eta.begin(), s.cavity_eta.end(), Complex{});
        for (std::size_t m = 0; m < antennas; ++m) {
            const Complex z_m = s.z_res[m];
            const Complex* h_row = &channel.values[m * layers];
            for (std::size_t u = 0; u < layers; ++u) {
                s.cavity_eta[u] += std::conj(h_row[u]) * z_m;
            }
        }

        double next_var_sum = 0.0;
        for (std::size_t u = 0; u < layers; ++u) {
            const Complex r_u = s.s_hat[u] + s.cavity_eta[u] * prep.amp_inv_col_sq_norms[u];
            const double tau_u = std::min(prep.amp_col_sq_norms[u] / tau_res, max_tau);
            s.cavity_tau[u] = tau_u;
            s.cavity_eta[u] = tau_u * r_u;

            if (iter + 1 < options.oamp_iterations) {
                Complex post_mean{};
                double post_var = 1.0;
                pam_gaussian_moments(qam, tau_u, s.cavity_eta[u], post_mean, post_var);
                s.s_hat[u] = post_mean;
                next_var_sum += std::max(post_var, options.ep_variance_floor);
            }
        }
        s.z_prev.swap(s.z_res);
        prev_tau_res = tau_res;
        mean_symbol_var = next_var_sum / static_cast<double>(layers);
    }

    result.distance_evaluations = static_cast<std::uint32_t>(options.oamp_iterations * layers);
    write_pam_cavity_llrs(prep, s.cavity_tau, s.cavity_eta, qam, options.llr_clip, result.llrs);
}

} // namespace

// =============================================================================
// 8. Public Entry Points & Per-Tone / Per-RE Dispatch (`mimo_advanced.hpp`)
// =============================================================================

/// @brief Construct and share an immutable Sorted QR Decomposition (SQRD)
///        $H \Pi = Q R$ across multiple tree detectors on one subcarrier.
std::shared_ptr<const TreeModel> make_sorted_qr(const Matrix& channel) {
    return std::make_shared<TreeModel>(sorted_qr(channel));
}

/// @brief Tree-level order of a sorted QR: entry `k` is the original UE index on level `k`.
std::vector<std::size_t> sorted_layer_order(const TreeModel& tree) {
    return tree.layer;
}

/// @brief Compute the orthonormal QR projection $\tilde{\mathbf{y}} = Q^H \mathbf{y} \in \mathbb{C}^U$.
///
/// Traverses `tree.conjugate_q_trans` in layer-major contiguous rows of length $M$,
/// executing $U$ sequential dot products ($M U$ CMACs) at unit cache stride.
std::vector<Complex> project_tree(const TreeModel& tree, const std::vector<Complex>& received) {
    std::vector<Complex> projected(tree.layers);
    const std::size_t antenna_count = tree.antennas;
    for (std::size_t k = 0; k < tree.layers; ++k) {
        const Complex* qh_row = &tree.conjugate_q_trans[k * antenna_count];
        Complex dot{};
        for (std::size_t ant = 0; ant < antenna_count; ++ant) {
            dot += qh_row[ant] * received[ant];
        }
        projected[k] = dot;
    }
    return projected;
}

/// @brief Query whether `method` belongs to the `mimo_advanced` detector suite.
bool is_advanced(Method method) {
    return method == Method::sts_sphere || method == Method::lfsd
        || method == Method::flexcore || method == Method::sumis
        || method == Method::cg_lmmse || method == Method::gs_lmmse
        || method == Method::oamp || method == Method::amp;
}

/// @brief Precompute per-subcarrier detector state amortized across all data
///        OFDM symbols sharing the subcarrier's channel estimate $H$ and noise $\sigma^2$.
///
/// Summary of per-tone preprocessing work by detector family:
/// - `STS-SD` / `FlexCore`: $O(M U^2)$ SQRD (or $O(1)$ pointer share when
///   `precomputed_sqrd` is supplied); `FlexCore` additionally runs $O(P U \log P)$
///   best-first position-vector scheduling (`flexcore_plan`).
/// - `LFSD`: $O(M U^2 + U^3)$ FSD ordering with rank-1 Schur-complement inverse
///   Gram downdates (`fsd_ordered_qr`).
/// - `SUMIS`: $O(M U^2 + U^3)$ real-PAM Gram formation, $2U \times 2U$ global
///   Stage-I Cholesky inversion, and $2U$ rank-$n_s$ Woodbury downdates.
/// - `CG-LMMSE` / `GS-LMMSE`: $O(M U^2 + U^2)$ Gram formation (shared if
///   `precomputed_gram != nullptr`) plus `[0/1]` Padé post-SINR diagonal estimation.
/// - `SVD-OAMP`: $O(M U^2 + U^3)$ Gram formation plus Rutishauser cyclic complex
///   Jacobi eigendecomposition $H^H H = V \Xi V^H$ and $|V_{uk}|^2$ tabulation.
/// - `AMP`: $O(M U)$ column squared-norm and Frobenius power accumulation only.
std::shared_ptr<const AdvancedPrep> prepare_advanced(
    Method method, const Matrix& channel, double noise, const Constellation& qam,
    const DetectorOptions& options, const Matrix* precomputed_gram,
    std::shared_ptr<const TreeModel> precomputed_sqrd) {
    const std::size_t layer_count = channel.columns;
    const std::size_t alphabet_size = qam.symbols.size();
    if (!std::isfinite(options.search_llr_clip)) {
        throw std::invalid_argument("Tree detectors need a finite LLR clip");
    }

    auto prep = std::make_shared<AdvancedPrep>();
    if (method == Method::sts_sphere) {
        if (options.sphere_node_budget < layer_count) {
            throw std::invalid_argument("STS node budget is below one SIC descent");
        }
        if (precomputed_sqrd && options.precision == NumericPrecision::fp64) {
            prep->shared_tree = std::move(precomputed_sqrd);
            prep->tree = prep->shared_tree.get();
        } else {
            prep->local_tree = sorted_qr(channel, options.precision);
            prep->tree = &prep->local_tree;
        }
    } else if (method == Method::lfsd) {
        if (options.fsd_full_levels < 1 || options.fsd_full_levels > layer_count) {
            throw std::invalid_argument("LFSD full-expansion levels must be between one and the layer count");
        }
        const double leaf_count =
            std::pow(static_cast<double>(alphabet_size), static_cast<double>(options.fsd_full_levels));
        if (leaf_count > static_cast<double>(options.candidate_limit)) {
            throw std::invalid_argument("LFSD list exceeds the candidate limit");
        }
        prep->local_tree = fsd_ordered_qr(channel, options.fsd_full_levels,
                                          options.precision == NumericPrecision::fp64 ? precomputed_gram : nullptr,
                                          options.precision);
        prep->tree = &prep->local_tree;
    } else if (method == Method::k_best) {
        // Reduced precision only; the FP64 detector does not use this module.
        if (options.list_width < 1) {
            throw std::invalid_argument("K-best list width must be positive");
        }
        prep->local_tree = sorted_qr(channel, options.precision);
        prep->tree = &prep->local_tree;
    } else if (method == Method::flexcore) {
        if (options.flexcore_paths < 1 || options.flexcore_paths > options.candidate_limit) {
            throw std::invalid_argument("FlexCore path count must be positive and within the candidate limit");
        }
        if (precomputed_sqrd && options.precision == NumericPrecision::fp64) {
            prep->shared_tree = std::move(precomputed_sqrd);
            prep->tree = prep->shared_tree.get();
        } else {
            prep->local_tree = sorted_qr(channel, options.precision);
            prep->tree = &prep->local_tree;
        }
        prep->flexcore = flexcore_plan(*prep->tree, noise, alphabet_size, options.flexcore_paths);
    } else if (method == Method::sumis) {
        const std::size_t subspace_dim = options.sumis_subspace;
        if (subspace_dim < 1 || subspace_dim > 2 * layer_count) {
            throw std::invalid_argument("SUMIS subspace size must be between one and 2U");
        }
        if (std::pow(static_cast<double>(qam.axis_levels.size()), static_cast<double>(subspace_dim))
            > static_cast<double>(options.candidate_limit)) {
            throw std::invalid_argument("SUMIS subspace exceeds the candidate limit");
        }
        prepare_sumis(*prep, channel, noise, qam, subspace_dim, precomputed_gram);
    } else if (method == Method::cg_lmmse || method == Method::gs_lmmse) {
        prepare_iterative_lmmse(*prep, channel, noise, qam, precomputed_gram);
    } else if (method == Method::oamp) {
        prepare_oamp(*prep, channel, qam,
                     options.precision == NumericPrecision::fp64 ? precomputed_gram : nullptr,
                     options.precision);
    } else if (method == Method::amp) {
        prepare_amp(*prep, channel, qam);
    } else {
        throw std::invalid_argument("Not an advanced detector");
    }
    return prep;
}

/// @brief Dispatch per-resource-element soft-output MIMO detection.
///
/// Reuses `precomputed_matched` ($H^H \mathbf{y}$) across `SUMIS`, `CG-LMMSE`,
/// `GS-LMMSE`, and `SVD-OAMP`, and reuses `precomputed_sqrd_z` ($Q^H \mathbf{y}$)
/// across `STS-SD` and `FlexCore` when evaluating multiple detectors on the
/// same slot (`Detector::process_shared`), while computing `LFSD`'s distinct
/// FSD-ordered projection $Q_{\text{FSD}}^H \mathbf{y}$ locally.
void detect_advanced(Method method, const AdvancedPrep& prep, const std::vector<Complex>& received,
                     const Matrix& channel, double noise, const Constellation& qam,
                     const DetectorOptions& options, Detection& result,
                     const std::vector<Complex>* precomputed_sqrd_z,
                     const std::vector<Complex>* precomputed_matched) {
    switch (method) {
        case Method::sumis:
            sumis(prep, received, channel, qam, options.llr_clip, result, precomputed_matched);
            return;
        case Method::cg_lmmse:
            detect_cg_lmmse(prep, received, channel, noise, qam, options.linear_iterations,
                            result, precomputed_matched);
            return;
        case Method::gs_lmmse:
            detect_gs_lmmse(prep, received, channel, noise, qam, options.linear_iterations,
                            result, precomputed_matched);
            return;
        case Method::oamp:
            detect_oamp(prep, received, channel, noise, qam, options, result, precomputed_matched);
            return;
        case Method::amp:
            detect_amp(prep, received, channel, noise, qam, options, result);
            return;
        default:
            break;
    }
    std::vector<Complex> local_projected_y;
    const bool uses_shared_sqrd = (options.precision == NumericPrecision::fp64)
                               && (prep.shared_tree != nullptr)
                               && (precomputed_sqrd_z != nullptr);
    if (!uses_shared_sqrd) {
        if (options.precision == NumericPrecision::fp64) {
            local_projected_y = project_tree(*prep.tree, received);
        } else {
            local_projected_y.assign(prep.tree->layers, Complex{});
            for (std::size_t k = 0; k < prep.tree->layers; ++k) {
                const Complex* qh_row = &prep.tree->conjugate_q_trans[k * prep.tree->antennas];
                Complex dot{};
                for (std::size_t ant = 0; ant < prep.tree->antennas; ++ant) {
                    dot = quantize_core_complex(
                        dot + quantize_core_complex(qh_row[ant] * received[ant], options.precision), options.precision);
                }
                local_projected_y[k] = dot;
            }
        }
    }
    const std::vector<Complex>& projected_y = uses_shared_sqrd ? *precomputed_sqrd_z : local_projected_y;
    const double clip = options.search_llr_clip;
    if (method == Method::sts_sphere) {
        sts_sphere(*prep.tree, projected_y, qam, noise, clip, options.sphere_node_budget, result, options.precision);
    } else if (method == Method::lfsd) {
        lfsd(*prep.tree, projected_y, qam, noise, clip, options.fsd_full_levels, options.tree_llr, result, options.precision);
    } else if (method == Method::k_best) {
        kbest_reduced(*prep.tree, projected_y, qam, noise, clip, options.list_width, options.tree_llr, result, options.precision);
    } else {
        flexcore(*prep.tree, prep.flexcore, projected_y, qam, noise, clip, options.tree_llr, result, options.precision);
    }
}

} // namespace nr_mimo
