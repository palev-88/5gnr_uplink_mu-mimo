// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

#pragma once

/// @file linalg.hpp
/// @brief Shared small-matrix Hermitian linear-algebra and log-domain helpers
///        used across the MU-MIMO detector, covariance, and CLI modules.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "nr_mimo/mimo_detector.hpp"

namespace nr_mimo {

/// @brief Exact two-term Jacobian logarithm
///        $\ln(e^a + e^b) = \max(a, b) + \ln(1 + e^{-|a - b|})$,
///        treating $-\infty$ as the additive identity ($\ln 0$).
inline double log_add(double first, double second) {
    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    if (first == kNegInf) {
        return second;
    }
    if (second == kNegInf) {
        return first;
    }
    const double maximum = std::max(first, second);
    return maximum + std::log1p(std::exp(-std::abs(first - second)));
}

/// @brief Assemble the Hermitian Gram matrix $\mathbf{G} = \mathbf{H}^H \mathbf{H} \in \mathbb{C}^{U \times U}$
///        in $\frac{1}{2} M U (U + 1)$ complex MACs by streaming contiguously across BS antenna rows.
inline Matrix hermitian_gram(const Matrix& channel) {
    const std::size_t antenna_count = channel.rows;
    const std::size_t layer_count = channel.columns;
    Matrix gram(layer_count, layer_count);

    for (std::size_t ant = 0; ant < antenna_count; ++ant) {
        const Complex* h_row = &channel.values[ant * layer_count];
        for (std::size_t row = 0; row < layer_count; ++row) {
            const Complex conj_h_row = std::conj(h_row[row]);
            Complex* gram_row = &gram.values[row * layer_count];
            for (std::size_t col = 0; col <= row; ++col) {
                gram_row[col] += conj_h_row * h_row[col];
            }
        }
    }

    for (std::size_t row = 0; row < layer_count; ++row) {
        for (std::size_t col = 0; col < row; ++col) {
            gram(col, row) = std::conj(gram(row, col));
        }
    }
    return gram;
}

/// @brief Configuration for cyclic complex Rutishauser--Jacobi eigendecomposition.
struct JacobiEigenOptions {
    double rel_tol = 1.0e-14;            ///< Off-diagonal stopping tolerance relative to reference norm.
    int max_sweeps = 60;                 ///< Maximum cyclic Jacobi sweeps.
    bool adaptive_early_sweeps = false;  ///< Use coarse threshold on sweeps 0..3 for fast covariance clamping.
    bool use_diag_norm = false;          ///< Scale tolerance by $\|\mathrm{diag}(\mathbf{A})\|_2$ instead of $\|\mathbf{A}\|_F$.
    bool compute_eigenvectors = true;    ///< Accumulate unitary eigenvector basis $\mathbf{V}$.
    bool clamp_nonnegative = false;      ///< Floor residual negative round-off eigenvalues at 0.
    int sort_order = 0;                  ///< `0` = unsorted, `+1` = ascending, `-1` = descending.
};

/// @brief Cyclic complex Rutishauser--Jacobi eigendecomposition of an $n \times n$
///        Hermitian matrix $\mathbf{A} = \mathbf{V}\,\mathrm{diag}(\boldsymbol{\lambda})\,\mathbf{V}^H$.
///
/// Accumulates eigenvectors transposed row-wise inside `vecs_t` during plane
/// rotations $(p, q)$ so inner loops stream contiguously across L1 cache lines.
inline void hermitian_jacobi_eigen(const Matrix& hermitian_mat,
                                   std::vector<double>& eigvals,
                                   Matrix* eigvecs = nullptr,
                                   const JacobiEigenOptions& opts = {}) {
    const std::size_t n = hermitian_mat.rows;
    Matrix work(n, n);
    const bool want_vecs = opts.compute_eigenvectors && (eigvecs != nullptr);
    Matrix vecs_t(want_vecs ? n : 0, want_vecs ? n : 0);
    eigvals.assign(n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        if (want_vecs) {
            vecs_t(i, i) = Complex{1.0, 0.0};
        }
        eigvals[i] = hermitian_mat(i, i).real();
        work(i, i) = Complex{eigvals[i], 0.0};
        for (std::size_t j = i + 1; j < n; ++j) {
            const Complex avg = 0.5 * (hermitian_mat(i, j) + std::conj(hermitian_mat(j, i)));
            work(i, j) = avg;
            work(j, i) = std::conj(avg);
        }
    }

    double ref_sq = 0.0;
    if (opts.use_diag_norm) {
        for (std::size_t i = 0; i < n; ++i) {
            ref_sq += eigvals[i] * eigvals[i];
        }
    } else {
        for (const Complex& v : work.values) {
            ref_sq += std::norm(v);
        }
    }
    const double tol = opts.rel_tol * std::sqrt(std::max(ref_sq, 1.0e-30));

    for (int sweep = 0; sweep < opts.max_sweeps; ++sweep) {
        double off_sq = 0.0;
        double max_off = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            const Complex* row_p = &work.values[p * n];
            for (std::size_t q = p + 1; q < n; ++q) {
                const double ns = std::norm(row_p[q]);
                off_sq += ns;
                if (ns > max_off) {
                    max_off = ns;
                }
            }
        }
        max_off = std::sqrt(max_off);
        if (max_off <= tol) {
            break;
        }
        const double sweep_thresh = (opts.adaptive_early_sweeps && sweep < 4)
            ? std::max(tol, 0.25 * std::sqrt(off_sq) / static_cast<double>(n))
            : tol;

        for (std::size_t p = 0; p < n; ++p) {
            Complex* w_row_p = &work.values[p * n];
            Complex* v_row_p = want_vecs ? &vecs_t.values[p * n] : nullptr;
            for (std::size_t q = p + 1; q < n; ++q) {
                const Complex a_pq = w_row_p[q];
                const double r = std::abs(a_pq);
                if (r <= sweep_thresh) {
                    if (r <= tol) {
                        w_row_p[q] = Complex{};
                        work(q, p) = Complex{};
                    }
                    continue;
                }
                const Complex phase = a_pq / r;
                const Complex conj_phase = std::conj(phase);
                const double tau = (eigvals[p] - eigvals[q]) / (2.0 * r);
                const double sign_tau = (tau >= 0.0) ? 1.0 : -1.0;
                const double t = sign_tau / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const Complex s_phase = s * phase;
                const Complex s_conj_phase = s * conj_phase;

                eigvals[p] += t * r;
                eigvals[q] -= t * r;
                w_row_p[p] = Complex{eigvals[p], 0.0};
                Complex* w_row_q = &work.values[q * n];
                w_row_q[q] = Complex{eigvals[q], 0.0};
                w_row_p[q] = Complex{};
                w_row_q[p] = Complex{};

                for (std::size_t k = 0; k < n; ++k) {
                    if (k != p && k != q) {
                        const Complex ap_k = w_row_p[k];
                        const Complex aq_k = w_row_q[k];
                        w_row_p[k] = c * ap_k + s_phase * aq_k;
                        w_row_q[k] = -s_conj_phase * ap_k + c * aq_k;
                    }
                }
                for (std::size_t k = 0; k < n; ++k) {
                    if (k != p && k != q) {
                        work.values[k * n + p] = std::conj(w_row_p[k]);
                        work.values[k * n + q] = std::conj(w_row_q[k]);
                    }
                }
                if (want_vecs) {
                    Complex* v_row_q = &vecs_t.values[q * n];
                    for (std::size_t k = 0; k < n; ++k) {
                        const Complex vkp = v_row_p[k];
                        const Complex vkq = v_row_q[k];
                        v_row_p[k] = c * vkp + s_conj_phase * vkq;
                        v_row_q[k] = -s_phase * vkp + c * vkq;
                    }
                }
            }
        }
    }

    if (opts.clamp_nonnegative) {
        for (double& ev : eigvals) {
            ev = std::max(ev, 0.0);
        }
    }

    if (opts.sort_order == 0) {
        if (want_vecs) {
            *eigvecs = Matrix(n, n);
            for (std::size_t col = 0; col < n; ++col) {
                const Complex* src_row = &vecs_t.values[col * n];
                for (std::size_t row = 0; row < n; ++row) {
                    (*eigvecs)(row, col) = src_row[row];
                }
            }
        }
        return;
    }

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    if (opts.sort_order < 0) {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return eigvals[a] > eigvals[b];
        });
    } else {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return eigvals[a] < eigvals[b];
        });
    }

    std::vector<double> sorted_vals(n);
    if (want_vecs) {
        *eigvecs = Matrix(n, n);
    }
    for (std::size_t col = 0; col < n; ++col) {
        const std::size_t src = order[col];
        sorted_vals[col] = eigvals[src];
        if (want_vecs) {
            const Complex* src_row = &vecs_t.values[src * n];
            for (std::size_t row = 0; row < n; ++row) {
                (*eigvecs)(row, col) = src_row[row];
            }
        }
    }
    eigvals = std::move(sorted_vals);
}

} // namespace nr_mimo
