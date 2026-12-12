// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file maxstar_lut.hpp
/// @brief Midpoint-quantized 8-entry Robertson Jacobian logarithm (`max*`) for
///        soft-list MIMO tree-search LLR extraction.
///
/// ### Role in Soft-List LLR Extraction (`DetectorOptions::tree_llr`)
/// List-based QR tree-search detectors (`LFSD`, `FlexCore`, and `K-best`) collect
/// a candidate leaf list $\mathcal{L} \subset \mathcal{Q}^U$ with negative scaled
/// Euclidean log-metrics $\alpha(\mathbf{s}) = -\|\tilde{\mathbf{y}} - \mathbf{R}\mathbf{s}\|_2^2 / \sigma^2$.
/// For each transmitted bit $b_{u,m} \in \{0, 1\}$, partitioning $\mathcal{L}$ into
/// $\mathcal{L}_{u,m}^{(0)}$ and $\mathcal{L}_{u,m}^{(1)}$ yields three soft-output
/// aggregation rules controlled by `DetectorOptions::tree_llr`:
///   - `tree_llr == 0` (**Max-Log**): approximates $\ln \sum_{\mathbf{s}} e^{\alpha(\mathbf{s})}$
///     by $\max_{\mathbf{s}} \alpha(\mathbf{s})$, avoiding all transcendental operations
///     at the cost of slight LLR magnitude overconfidence when multiple nearby paths compete.
///   - `tree_llr == 1` (**Exact Log-Sum-Exp**): evaluates the shift-stabilized sum
///     $\alpha_{\max} + \ln \sum_{\mathbf{s}} \exp(\alpha(\mathbf{s}) - \alpha_{\max})$
///     in double-precision floating point.
///   - `tree_llr == 2` (**Lookup-Table Jacobian Logarithm**, implemented below):
///     folds leaf log-metrics sequentially in visit order via Robertson's pairwise
///     $\operatorname{max}^*$ operator (Robertson, Villebrun, and Hoeher, *IEEE ICC*, 1995):
///     $$\operatorname{max}^*(a, b) = \ln\!\left(e^a + e^b\right)
///       = \max(a, b) + \ln\!\left(1 + e^{-|a - b|}\right),$$
///     replacing the transcendental correction $f(d) = \ln(1 + e^{-d})$ with an
///     8-entry piecewise-constant midpoint table on $d = |a - b| \in [0, 4.0)$.

#include <cmath>
#include <limits>

namespace isac::mimo {

// ============================================================================
// Soft-List LLR Extraction: 8-Entry Midpoint-Quantized Robertson max* Operator
// ============================================================================

/// @brief Evaluate the pairwise Jacobian logarithm $\operatorname{max}^*(a, b)$
///        using an 8-bin uniform midpoint lookup table over $|a - b| \in [0, 4.0)$.
///
/// #### Quantization Grid & Error Bound
/// - The non-negative difference domain $d = |a - b| \ge 0$ is partitioned into
///   8 uniform intervals $I_i = [0.5\,i,\; 0.5\,(i + 1))$ of step width $\Delta = 0.5$
///   nats for $i \in \{0, 1, \dots, 7\}$, indexed via $\lfloor 2 d \rfloor$.
/// - Table entry `table[i]` stores the exact correction at the bin midpoint
///   $d_i = 0.5\,i + 0.25$:
///   $$\text{table}[i] = \ln\!\left(1 + \exp(-(0.5\,i + 0.25))\right).$$
/// - For $d \ge 4.0$, the exact correction satisfies $\ln(1 + e^{-d}) \le \ln(1 + e^{-4})
///   \approx 0.01815$ nats and is truncated to zero (`max-log` tail).
/// - The worst-case single-pair error occurs at $d = 0$ ($\ln 2 - \text{table}[0]
///   \approx 0.1172$ nats) and decays monotonically below $0.048$ nats for $d \ge 0.5$.
///
/// #### Identity & Folding Semantics
/// - $-\infty$ acts as the exact log-domain additive identity ($\ln 0$), so empty
///   bit-hypothesis accumulators can be initialized to $-\infty$ without triggering
///   `(-inf) - (-inf) = NaN` inside `std::abs(a - b)`.
/// - Note that quantized $\operatorname{max}^*$ is symmetric in $(a, b)$ but slightly
///   non-associative; folding candidates sequentially in deterministic tree-visit
///   order guarantees reproducible bit-identical LLRs across runs.
///
/// @param a First log-likelihood metric (or $-\infty$ if uninitialized).
/// @param b Second log-likelihood metric (or $-\infty$ if uninitialized).
/// @return Approximate log-sum $\ln(e^a + e^b)$ in nats.
inline double maxstar_lut(double a, double b) {
    // Precomputed midpoint corrections ln(1 + exp(-(0.5 * i + 0.25))) for i = 0..7:
    //   i=0: d in [0.0, 0.5), midpoint 0.25 -> 0.57593941988
    //   i=1: d in [0.5, 1.0), midpoint 0.75 -> 0.38687100611
    //   i=2: d in [1.0, 1.5), midpoint 1.25 -> 0.25192908135
    //   i=3: d in [1.5, 2.0), midpoint 1.75 -> 0.16022415044
    //   i=4: d in [2.0, 2.5), midpoint 2.25 -> 0.10020655892
    //   i=5: d in [2.5, 3.0), midpoint 2.75 -> 0.06196758900
    //   i=6: d in [3.0, 3.5), midpoint 3.25 -> 0.03804137169
    //   i=7: d in [3.5, 4.0), midpoint 3.75 -> 0.02324546437
    static constexpr double table[8] = {
        0.57593941988, 0.38687100611, 0.25192908135, 0.16022415044,  // log(1+exp(-(0.5i+0.25)))
        0.10020655892, 0.06196758900, 0.03804137169, 0.02324546437};
    // Guard against -infinity identity inputs before forming |a - b|.
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    const double d = std::abs(a - b);
    const double top = a > b ? a : b;
    // Direct uniform bin lookup for d in [0, 4.0); truncate correction to 0 for d >= 4.0.
    return d < 4.0 ? top + table[static_cast<int>(d * 2.0)] : top;
}

} // namespace isac::mimo
