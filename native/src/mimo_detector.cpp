// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.

/// @file mimo_detector.cpp
/// @brief Core linear algebra, 3GPP TS 38.211 square-QAM / PAM tables, per-tone
///        factorizations, and soft-output multi-user 5G NR PUSCH MIMO detectors.
///
/// ### Architectural & Mathematical Overview
/// For each scheduled OFDM subcarrier, an $M$-antenna base station receives
/// $U$ single-layer spatial streams ($1 \le U \le 64$, $M \ge U$):
/// $$\mathbf{y} = \mathbf{H}\mathbf{s} + \mathbf{n}, \qquad
///   \mathbf{s} \in \mathcal{Q}^U,\;
///   \mathbf{n} \sim \mathcal{CN}(\mathbf{0}, \sigma^2 \mathbf{I}_M),$$
/// and produces layer-major, MSB-first Bit-Interleaved Coded Modulation (BICM)
/// log-likelihood ratios $L_{u,m} = \ln \frac{P(b_{u,m} = 0 \mid \mathbf{y})}{P(b_{u,m} = 1 \mid \mathbf{y})}$
/// (positive favors bit `0`).
///
/// To avoid redundant $O(M U^2 + U^3)$ factorizations across data OFDM symbols
/// sharing a subcarrier's DM-RS channel estimate, `Detector::Detector(...)`
/// precomputes all channel- and noise-dependent operators once per tone, while
/// `Detector::process()` and `Detector::process_shared()` perform lightweight
/// per-resource-element inference.
///
/// ### Organization of This Translation Unit & Companion Modules
/// 1. **Statistical Pilot MMSE Shrinkage (`condition_iid_pilots`):**
///    Scalar Wiener shrinkage and effective data-RE noise variance accounting
///    for synthetic i.i.d. Rayleigh pilot benchmarks.
/// 2. **Discrete Priors, Log-Domain Marginals & Baseline Gaussian Cavities:**
///    Shift-stabilized Jacobian-logarithm arithmetic, product-of-Bernoulli bit
///    priors, discrete constellation moments, and reference Gaussian cavities.
/// 3. **Method 5 — Gaussian-Site Expectation Propagation (`EP`):**
///    Thread-local zero-allocation iterative loop featuring $\frac{1}{2} U^3$
///    Cholesky cavity inversion, analytic cancellation of $\gamma_u$ prior to
///    $C_{uu}$ division, cancellation-safe cavity precision, exact separable
///    1-D PAM KL moment matching ($2\sqrt{|\mathcal{Q}|}$ exponentials), and
///    variance floor $v_{\text{floor}}$ (e.g. `0.01`) preventing high-SNR /
///    3GPP NR LDPC BG2 degree-1 parity collapse.
/// 4. **Subspace Woodbury Reduction (`group_app`, Reliability Partition) &
///    Comparison with Method 8 (`SUMIS` in `mimo_advanced.cpp`):**
///    Antenna-count-independent Schur-complement elimination of Gaussian
///    nuisance streams, paired with `detect_advanced` dispatch to real-valued
///    $2M \times 2U$ PAM SUMIS (active neighborhood $n_s$, Stage-I/II
///    marginalization, singularity-free rank-$n_s$ Woodbury downdate, and
///    concave slice-peak pruning).
/// 5. **Column-Ordered QR Factorizations (`prepare_qr` & `ToneShared::sqrd`):**
///    Unit-stride column-major Householder QR (unregularized or Tikhonov-loaded
///    for `DARE`), cooperating with Wubben single-pass SQRD (`STS-SD`, `FlexCore`)
///    and Barbero-Thompson Schur-downdate FSD ordering (`LFSD`) in `mimo_advanced.cpp`.
/// 6. **Complex Dense Matrix Primitives, Cholesky & $\frac{1}{2} U^3$ Inversion:**
///    Row-major matrix arithmetic, Hermitian Cholesky $\mathbf{A} = \mathbf{L}\mathbf{L}^H$,
///    triangular forward/backward solves, $\mathbf{L}^{-H}\mathbf{L}^{-1}$ inversion,
///    and streaming matched-filter / SQRD projections.
/// 7. **3GPP TS 38.211 Gray-Coded Square QAM & Separable 1-D PAM Axis Tables:**
///    Recursive reflected-Gray constellation construction for $Q_m \in \{2,4,6,8\}$
///    and 1-D ascending PAM level/label lookup grids enabling separable demapping
///    and lazy 2-D PAM Young-tableau Schnorr-Euchner child enumeration.
/// 8. **Per-Subcarrier Setup & Method 1 — Gram-Domain Unbiased Cholesky `LMMSE`:**
///    Push-through Gram formulation $\mathbf{P} = \mathbf{I}_U + \mathbf{G} = \mathbf{L}\mathbf{L}^H$,
///    cancellation-safe layer gain $\gamma_u = 1 - C_{uu}$ (switching to
///    $\operatorname{Re}\sum_j C_{uj} G_{ju}$ when $C_{uu} > 0.5$), unbiased
///    post-SINR $\frac{1}{C_{uu}} - 1$, precomputed `Exact APP` quadratic tables,
///    and explicit gauge-rotated $\mathbf{Q}^H$ ($R_{kk} \ge 0$).
/// 9. **Ordered MMSE-SIC & Exhaustive Bayesian BICM Benchmark (`Exact APP`):**
///    Single-inversion Schur-complement V-BLAST filters with genie feedback
///    diagnostics, and dual-origin shift-stabilized exhaustive `Exact APP`.
/// 10. **Per-RE Detection Dispatch, QR Tree-Search Detectors (Methods 9–12), &
///     Soft-List LLR Extraction (`max-log`, `ln sum exp`, `maxstar_lut`):**
///     Unified per-RE execution for `LMMSE` $O(U^2)$ solves, `EP`, `Exact APP`,
///     `SUMIS`, `STS-SD`, `LFSD`, `FlexCore`, `K-best`, `DARE`, `NKR`, and `COIL`.

#include "nr_mimo/mimo_detector.hpp"
#include "nr_mimo/linalg.hpp"
#include "nr_mimo/mimo_study_kernels.hpp"
#include "mimo_advanced.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace nr_mimo {

// ============================================================================
// Statistical Pilot MMSE Shrinkage & Effective Noise Conditioning
// ============================================================================

/// @brief Compute posterior MMSE channel mean and effective data-RE noise variance
///        for an i.i.d. $\mathcal{CN}(0, \sigma_h^2)$ Rayleigh link observed through
///        orthogonal pilots of accumulated energy $E_p$.
///
/// Under $\hat{H}_{m,u}^{\text{LS}} = H_{m,u} + E_{m,u}$ with $E_{m,u} \sim \mathcal{CN}(0, \sigma_w^2 / E_p)$
/// independent of $H_{m,u} \sim \mathcal{CN}(0, \sigma_h^2)$:
///   - Pilot LS error variance: $\sigma_{\text{LS}}^2 = \sigma_w^2 / E_p$.
///   - Scalar Wiener shrinkage: $\alpha = \frac{\sigma_h^2}{\sigma_h^2 + \sigma_{\text{LS}}^2} \in (0, 1)$.
///   - Posterior mean & residual CSI variance: $\hat{H}_{m,u}^{\text{MMSE}} = \alpha \hat{H}_{m,u}^{\text{LS}}$,
///     $\sigma_e^2 = \mathbb{E}[|H_{m,u} - \hat{H}_{m,u}^{\text{MMSE}}|^2] = \alpha \sigma_{\text{LS}}^2$.
///   - Effective per-antenna data noise variance under $\mathbb{E}[\mathbf{s}\mathbf{s}^H] = \mathbf{I}_U$:
///     $\sigma_{\text{eff}}^2 = \sigma_w^2 + U \sigma_e^2$.
PilotPosterior condition_iid_pilots(const Matrix& least_squares, double prior_variance,
                                   double thermal_variance, double pilot_energy) {
    if (least_squares.rows == 0 || least_squares.columns == 0 || !(pilot_energy > 0.0) || !std::isfinite(pilot_energy)
        || !(prior_variance > 0.0) || !std::isfinite(prior_variance)
        || !(thermal_variance > 0.0) || !std::isfinite(thermal_variance)) {
        throw std::invalid_argument("Invalid iid pilot posterior configuration");
    }
    const double pilot_error = thermal_variance / pilot_energy;
    const double shrink = prior_variance / (prior_variance + pilot_error);
    PilotPosterior result{least_squares};
    for (Complex& value : result.mean.values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            throw std::invalid_argument("Nonfinite pilot coefficient");
        }
        value *= shrink;
    }
    result.coefficient_error_variance = shrink * pilot_error;
    // Absorb independent CSI estimation error across all U active transmit layers
    // into the effective uncorrelated noise variance seen during data detection.
    result.effective_data_noise = thermal_variance
        + least_squares.columns * result.coefficient_error_variance;
    return result;
}

namespace {

// ============================================================================
// Discrete Symbol Priors, Log-Domain Marginals, and Baseline Gaussian Cavities
// ============================================================================

/// @brief Return true for detectors formulated over explicit per-layer discrete
///        constellation log-priors (supporting soft-input extrinsic LLR mode).
bool uses_discrete_priors(Method method) {
    return method == Method::expectation_propagation || method == Method::reliability_partition
        || method == Method::exact_app || method == Method::exhaustive_maxlog || method == Method::soft_mmse_pic;
}

/// @brief Return true for Coupled-Observation Ising LLR (`COIL`) tree detectors.
bool uses_coil_tree(Method method) {
    return method == Method::coil || method == Method::coil_exact_pair;
}

constexpr double infinity = std::numeric_limits<double>::infinity();
/// Lower safeguard ($10^{-12}$) preventing $1 / v_u$ overflow when a discrete
/// symbol distribution concentrates entirely onto a single constellation point.
constexpr double minimum_variance = 1e-12;
/// Per-layer unnormalized constellation log-weight table of shape `[U][|Q|]`.
using LogWeights = std::vector<std::vector<double>>;

/// @brief Return true iff both real and imaginary components of `value` are finite IEEE-754 numbers.
bool finite(Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

/// @brief Flatten complex array `values` into interleaved `[re_0, im_0, re_1, im_1, ...]`
///        `double` storage for the C-ABI kernels in `mimo_study_kernels.hpp`.
std::vector<double> pack_complex(const std::vector<Complex>& values) {
    std::vector<double> packed(2 * values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        packed[2 * index] = values[index].real();
        packed[2 * index + 1] = values[index].imag();
    }
    return packed;
}

/// @brief First- and second-order circular moments $(\mu_u, v_u)$ across $U$ spatial layers,
///        where $\mu_u = \mathbb{E}[s_u] \in \mathbb{C}$ and $v_u = \mathbb{E}[|s_u - \mu_u|^2] > 0$.
struct Moments {
    std::vector<Complex> mean;
    std::vector<double> variance;
};

/// @brief Compute exact per-layer mean $\mu_u$ and centered variance $v_u$ (floored at $10^{-12}$)
///        from unnormalized discrete log-weights `weights[u][a]` over constellation `qam`.
///
/// Subtracts $w_{u,\max} = \max_a w_{u,a}$ before exponentiation so the largest term equals
/// $\exp(0) = 1$, guaranteeing $Z_u = \sum_a \exp(w_{u,a} - w_{u,\max}) \in [1, |\mathcal{Q}|]$
/// without floating-point overflow or total underflow.
Moments symbol_moments(const LogWeights& weights, const Constellation& qam) {
    Moments result{std::vector<Complex>(weights.size()), std::vector<double>(weights.size())};
    for (std::size_t layer = 0; layer < weights.size(); ++layer) {
        const double maximum = *std::max_element(weights[layer].begin(), weights[layer].end());
        double mass = 0.0;
        for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
            const double probability = std::exp(weights[layer][label] - maximum);
            mass += probability;
            result.mean[layer] += probability * qam.symbols[label];
        }
        result.mean[layer] /= mass;
        // Second pass accumulates centered second moment sum_a p_a |s_a - mu_u|^2,
        // avoiding catastrophic E[|s|^2] - |E[s]|^2 cancellation near saturation.
        for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
            const double probability = std::exp(weights[layer][label] - maximum) / mass;
            result.variance[layer] += probability * std::norm(qam.symbols[label] - result.mean[layer]);
        }
        result.variance[layer] = std::max(result.variance[layer], minimum_variance);
    }
    return result;
}

/// @brief Marginalize per-layer constellation log-weights `weights[u][a]` into
///        layer-major, MSB-first bit LLRs $L_{u,m} = \ln \frac{P(b_{u,m}=0)}{P(b_{u,m}=1)}$.
///
/// @param weights  Unnormalized log-probabilities of shape `[U][|Q|]`.
/// @param qam      3GPP Gray-coded square QAM constellation.
/// @param max_log  If true, replaces exact `log_add` with `std::max` (`max-log`).
std::vector<double> bit_logits(const LogWeights& weights, const Constellation& qam, bool max_log = false) {
    const std::size_t bits = static_cast<std::size_t>(qam.bits_per_symbol);
    std::vector<double> logits(weights.size() * bits);
    for (std::size_t layer = 0; layer < weights.size(); ++layer) {
        for (int bit = 0; bit < qam.bits_per_symbol; ++bit) {
            double zero = -infinity;
            double one = -infinity;
            for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
                double& sum = qam.bit(label, bit) == 0 ? zero : one;
                sum = max_log ? std::max(sum, weights[layer][label]) : log_add(sum, weights[layer][label]);
            }
            logits[layer * bits + bit] = zero - one;
        }
    }
    return logits;
}

/// @brief Convert incoming independent bit prior LLRs $L_{u,m}^a = \ln \frac{P(b_{u,m}=0)}{P(b_{u,m}=1)}$
///        into max-normalized symbol log-priors $\ln P_0(s_u = s_a)$.
///
/// Up to an $a$-independent additive constant per layer,
/// $$\ln P_0(s_u = s_a) = \sum_{m=0}^{Q_m - 1} \frac{1}{2}\bigl(1 - 2\,b_m(a)\bigr)\,\tilde{L}_{u,m}^a + \text{const},$$
/// where $\tilde{L}_{u,m}^a = \operatorname{clip}(L_{u,m}^a, -1000, +1000)$. Shifting each
/// layer so $\max_a w_{u,a} = 0$ keeps all entries in $[ -1000\,Q_m, 0 ]$.
LogWeights symbol_priors(const std::vector<double>& priors, std::size_t layers,
                         const Constellation& qam) {
    LogWeights weights(layers, std::vector<double>(qam.symbols.size()));
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
            for (int bit = 0; bit < qam.bits_per_symbol; ++bit) {
                const double prior = std::clamp(priors[layer * qam.bits_per_symbol + bit], -1000.0, 1000.0);
                weights[layer][label] += 0.5 * (1 - 2 * qam.bit(label, bit)) * prior;
            }
        }
        const double maximum = *std::max_element(weights[layer].begin(), weights[layer].end());
        for (double& value : weights[layer]) {
            value -= maximum;
        }
    }
    return weights;
}

/// @brief Extrinsic Gaussian cavity parameters $(\tau_u, \eta_u)$ in natural form,
///        representing $q^{\backslash u}(s_u) \propto \exp(-\tau_u |s_u|^2 + 2\operatorname{Re}(\eta_u s_u^*))$
///        with cavity variance $v_u^{\backslash u} = 1 / \tau_u$ and mean $m_u^{\backslash u} = \eta_u / \tau_u$.
struct Cavity {
    std::vector<double> precision;  ///< Extrinsic cavity precision $\tau_u \ge 0$ (`1 / v_cavity`).
    std::vector<Complex> natural;   ///< Extrinsic natural mean $\eta_u = \tau_u m_u^{\backslash u}$.
};

/// @brief Reference single-shot Gaussian cavity computation used by `Soft MMSE-PIC`
///        and `Reliability partition`.
///
/// Forms the joint Gaussian posterior covariance $\mathbf{C} = (\mathbf{G} + \operatorname{diag}(\boldsymbol{\lambda}))^{-1}$,
/// where $\mathbf{G} = \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{H}$ and $\mathbf{z} = \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{y}$,
/// and removes each layer's own Gaussian site $(\lambda_u, \gamma_u)$ analytically:
///   - $\tau_u = C_{uu}^{-1} - \lambda_u = \frac{\operatorname{Re}((\mathbf{C}\mathbf{G})_{uu})}{C_{uu}}$,
///   - $\eta_u = \frac{\mu_u}{C_{uu}} - \gamma_u = \frac{(\mathbf{C}\mathbf{z})_u + \sum_{j \ne u} C_{uj}\gamma_j}{C_{uu}}$.
Cavity gaussian_cavity(const Matrix& gram, const std::vector<Complex>& matched,
                       const std::vector<double>& site_precision,
                       const std::vector<Complex>& site_natural) {
    Matrix precision = gram;
    const std::size_t layers = gram.rows;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        precision(layer, layer) += site_precision[layer];
    }
    const Matrix covariance = inverse_positive_definite(precision);
    Cavity cavity{std::vector<double>(layers), std::vector<Complex>(layers)};
    for (std::size_t layer = 0; layer < layers; ++layer) {
        Complex diagonal_product = 0.0;
        Complex natural = 0.0;
        for (std::size_t other = 0; other < layers; ++other) {
            diagonal_product += covariance(layer, other) * gram(other, layer);
            natural += covariance(layer, other) * matched[other];
            if (other != layer) {
                natural += covariance(layer, other) * site_natural[other];
            }
        }
        const double diagonal = covariance(layer, layer).real();
        cavity.precision[layer] = std::max(0.0, diagonal_product.real() / diagonal);
        cavity.natural[layer] = cavity.precision[layer] > 0.0 ? natural / diagonal : Complex{};
    }
    return cavity;
}

/// @brief Combine discrete log-priors `prior[u][a]` with the Gaussian extrinsic cavity
///        log-likelihood $-\tau_u |s_a|^2 + 2\operatorname{Re}(\eta_u s_a^*)$ to form
///        tilted symbol log-posteriors for every layer $u$ and symbol $s_a \in \mathcal{Q}$.
LogWeights discrete_weights(const Cavity& cavity, const LogWeights& prior,
                            const Constellation& qam) {
    LogWeights weights = prior;
    for (std::size_t layer = 0; layer < prior.size(); ++layer) {
        for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
            const Complex symbol = qam.symbols[label];
            weights[layer][label] += -cavity.precision[layer] * std::norm(symbol)
                + 2.0 * std::real(cavity.natural[layer] * std::conj(symbol));
        }
    }
    return weights;
}

/// @brief Evaluate the initial Gaussian cavity when Gaussian sites are seeded from
///        prior symbol moments $(\mu_u^0, v_u^0)$ via $\lambda_u = 1 / v_u^0$, $\gamma_u = \mu_u^0 / v_u^0$.
Cavity initial_cavity(const Matrix& gram, const std::vector<Complex>& matched,
                      const Moments& prior) {
    std::vector<double> precision(prior.mean.size());
    std::vector<Complex> natural(prior.mean.size());
    for (std::size_t layer = 0; layer < precision.size(); ++layer) {
        precision[layer] = 1.0 / prior.variance[layer];
        natural[layer] = prior.mean[layer] * precision[layer];
    }
    return gaussian_cavity(gram, matched, precision, natural);
}

// ============================================================================
// Method 5: Gaussian-Site Expectation Propagation (EP)
// ============================================================================
//
// Mathematical Formulation (Cespedes et al., IEEE TCOM, 2014, adapted to 5G NR):
// Approximate the intractable discrete posterior P(s | y) proportional to
//   exp(2 Re(s^H z) - s^H G s) * prod_{u=0}^{U-1} P_0(s_u)
// by replacing each discrete constellation factor P_0(s_u) with a circular
// complex Gaussian site exp(2 Re(gamma_u^* s_u) - lambda_u |s_u|^2), yielding
// the joint Gaussian approximation q(s) = CN(s; mu, C) with precision matrix
//   P = G + diag(lambda),   C = P^{-1},   mu = C (z + gamma),
// where G = H^H H / sigma^2 and z = H^H y / sigma^2.
//
// Each EP sweep k = 0 .. I_{EP}-1 performs three steps in parallel across u:
//   1. Cavity Division (`ep_cavity` + `ep_limit_cavity`):
//      Remove site u from q_u(s_u) = CN(mu_u, C_{uu}) to form the extrinsic
//      cavity q^{\u}(s_u) proportional to exp(-tau_u |s_u|^2 + 2 Re(eta_u s_u^*)):
//        tau_u = C_{uu}^{-1} - lambda_u = (1 - C_{uu} lambda_u) / C_{uu},
//        eta_u = mu_u / C_{uu} - gamma_u
//              = [ C_{uu} z_u + sum_{j != u} C_{uj} (z_j + gamma_j) ] / C_{uu}.
//      Apply optional variance floor v_floor (`ep_variance_floor`, e.g., 0.01)
//      so tau_u <= 1 / v_floor while holding cavity mean eta_u / tau_u fixed.
//   2. KL Moment Matching (`ep_moments_uniform_pam` or `ep_weights`+`ep_moments`):
//      Form the tilted discrete PMF p_hat_u(s_a) proportional to
//      P_0(s_a) exp(-tau_u |s_a|^2 + 2 Re(eta_u s_a^*)) and compute its exact
//      mean mu_hat_u and variance v_hat_u. Under uniform priors, square-QAM
//      Cartesian separability factors this 2-D sum of |Q| exponentials into
//      two 1-D PAM sums of sqrt(|Q|) exponentials each.
//   3. Damped Site Update:
//      Match Gaussian moments to tilted moments (with v_tilde_u = max(v_hat_u, v_floor)):
//        lambda_u^{new} = 1 / v_tilde_u - tau_u,
//        gamma_u^{new}  = mu_hat_u / v_tilde_u - eta_u.
//      Reject non-positive lambda_u^{new} <= 0 (`++rejected_sites`) to guarantee
//      P = G + diag(lambda) remains strictly positive definite, and apply
//      exponential damping beta = `ep_damping` in (0, 1].
// ============================================================================

/// @brief Per-thread preallocated scratch buffers reused across resource elements
///        so all $I_{\text{EP}}$ inner sweeps execute with zero dynamic allocations.
struct EpScratch {
    std::vector<Complex> system;          ///< Flattened $U \times U$ precision matrix $\mathbf{P} = \mathbf{G} + \operatorname{diag}(\boldsymbol{\lambda})$.
    std::vector<Complex> lower;           ///< Lower Cholesky factor $\mathbf{L} \in \mathbb{C}^{U \times U}$ ($\mathbf{P} = \mathbf{L}\mathbf{L}^H$).
    std::vector<Complex> lower_inv;       ///< Explicit lower-triangular inverse $\mathbf{L}^{-1} \in \mathbb{C}^{U \times U}$.
    std::vector<Complex> covariance;      ///< Joint Gaussian posterior covariance $\mathbf{C} = \mathbf{L}^{-H}\mathbf{L}^{-1} \in \mathbb{C}^{U \times U}$.
    std::vector<Complex> rhs;             ///< Reserved workspace vector.
    std::vector<double> inv_diag;         ///< Reciprocal real Cholesky pivots $1 / L_{uu}$.
    std::vector<double> site_precision;   ///< Current Gaussian site precisions $\lambda_u > 0$ ($u \in [0, U)$).
    std::vector<double> cavity_precision; ///< Extrinsic cavity precisions $\tau_u \ge 0$ ($u \in [0, U)$).
    std::vector<double> tilted_variance;  ///< Tilted discrete symbol variances $\hat{v}_u > 0$ ($u \in [0, U)$).
    std::vector<double> weights;          ///< Flattened `[U * |Q|]` tilted log-weights (non-uniform prior path).
    std::vector<double> probability;      ///< Temporary `[|Q|]` unnormalized tilted probabilities.
    std::vector<Complex> site_natural;    ///< Current Gaussian site natural means $\gamma_u$ ($u \in [0, U)$).
    std::vector<Complex> cavity_natural;  ///< Extrinsic cavity natural means $\eta_u$ ($u \in [0, U)$).
    std::vector<Complex> tilted_mean;     ///< Tilted discrete symbol means $\hat{\mu}_u$ ($u \in [0, U)$).
};

/// @brief Compute the extrinsic Gaussian cavity $(\tau_u, \eta_u)$ for all $U$ layers
///        in $\frac{1}{2} U^3$ leading-order complex MACs via Cholesky inversion,
///        with dual numerical cancellation safeguards and optional reduced-precision rounding.
void ep_cavity(const Matrix& gram, const std::vector<Complex>& matched, EpScratch& s,
               NumericPrecision precision = NumericPrecision::fp64) {
    const std::size_t n = gram.rows;
    const bool exact_fp64 = (precision == NumericPrecision::fp64);
    const double min_piv_sq = minimum_reduced_pivot(precision) * minimum_reduced_pivot(precision);
    const auto q_sc = [precision](double v) { return quantize_core_scalar(v, precision); };
    const auto q_cx = [precision](Complex v) { return quantize_core_complex(v, precision); };

    // Form Hermitian SPD precision matrix P = G + diag(site_precision) in row-major scratch.
    s.system.assign(gram.values.begin(), gram.values.end());
    for (std::size_t i = 0; i < n; ++i) {
        s.system[i * n + i] = exact_fp64
            ? (s.system[i * n + i] + s.site_precision[i])
            : q_cx(s.system[i * n + i] + q_sc(s.site_precision[i]));
    }
    // Step 1: Cholesky factorization P = L * L^H ((1/6) U^3 complex MACs),
    // caching reciprocal pivots inv_diag[r] = 1 / L_{rr} to replace divisions by multiplications.
    s.lower.assign(n * n, Complex{});
    s.inv_diag.resize(n);
    for (std::size_t row = 0; row < n; ++row) {
        const Complex* sys_row = &s.system[row * n];
        Complex* low_row = &s.lower[row * n];
        for (std::size_t col = 0; col <= row; ++col) {
            Complex value = sys_row[col];
            const Complex* low_col = &s.lower[col * n];
            for (std::size_t inner = 0; inner < col; ++inner) {
                if (exact_fp64) {
                    value -= low_row[inner] * std::conj(low_col[inner]);
                } else {
                    value = q_cx(value - q_cx(low_row[inner] * std::conj(low_col[inner])));
                }
            }
            if (row == col) {
                double piv_re = value.real();
                if (!exact_fp64 && (!finite(value) || piv_re <= min_piv_sq)) {
                    piv_re = min_piv_sq;
                    value = {min_piv_sq, 0.0};
                }
                if (!(piv_re > 0.0) || !finite(value)) {
                    throw std::runtime_error("Normal matrix is not positive definite");
                }
                const double diag = exact_fp64 ? std::sqrt(piv_re) : q_sc(std::sqrt(piv_re));
                low_row[col] = diag;
                s.inv_diag[row] = exact_fp64 ? (1.0 / diag) : q_sc(1.0 / std::max(diag, minimum_reduced_pivot(precision)));
            } else {
                if (!exact_fp64 && !finite(value)) {
                    value = 0.0;
                }
                low_row[col] = exact_fp64 ? (value * s.inv_diag[col]) : q_cx(value * s.inv_diag[col]);
            }
        }
    }
    // Step 2: Explicit lower-triangular inversion L^{-1} via column-wise forward substitution
    // (L^{-1})_{r,c} = - (1 / L_{r,r}) * sum_{k=c}^{r-1} L_{r,k} (L^{-1})_{k,c} for r > c.
    s.lower_inv.assign(n * n, Complex{});
    for (std::size_t col = 0; col < n; ++col) {
        s.lower_inv[col * n + col] = s.inv_diag[col];
        for (std::size_t row = col + 1; row < n; ++row) {
            const Complex* low_row = &s.lower[row * n];
            Complex sum{};
            for (std::size_t k = col; k < row; ++k) {
                if (exact_fp64) {
                    sum += low_row[k] * s.lower_inv[k * n + col];
                } else {
                    sum = q_cx(sum + q_cx(low_row[k] * s.lower_inv[k * n + col]));
                }
            }
            s.lower_inv[row * n + col] = exact_fp64 ? (-sum * s.inv_diag[row]) : q_cx(-sum * s.inv_diag[row]);
        }
    }
    // Step 3: Hermitian outer product C = L^{-H} * L^{-1} ((1/6) U^3 complex MACs),
    // computing the lower triangle r >= c from overlapping column tails k = r .. U-1
    // and mirroring the upper triangle by conjugate symmetry.
    s.covariance.resize(n * n);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            Complex sum{};
            for (std::size_t k = row; k < n; ++k) {
                if (exact_fp64) {
                    sum += std::conj(s.lower_inv[k * n + row]) * s.lower_inv[k * n + col];
                } else {
                    sum = q_cx(sum + q_cx(std::conj(s.lower_inv[k * n + row]) * s.lower_inv[k * n + col]));
                }
            }
            s.covariance[row * n + col] = sum;
            if (row != col) {
                s.covariance[col * n + row] = std::conj(sum);
            }
        }
    }
    // Step 4: Extract extrinsic cavity precision tau_u and natural mean eta_u per layer.
    s.cavity_precision.resize(n);
    s.cavity_natural.resize(n);
    for (std::size_t layer = 0; layer < n; ++layer) {
        const Complex* cov_row = &s.covariance[layer * n];
        const double diagonal = exact_fp64
            ? cov_row[layer].real()
            : std::max(cov_row[layer].real(), minimum_reduced_pivot(precision));
        double diag_prod = exact_fp64
            ? (1.0 - diagonal * s.site_precision[layer])
            : q_sc(1.0 - q_sc(diagonal * q_sc(s.site_precision[layer])));
        if (diagonal * s.site_precision[layer] > 0.5) {
            // Switch to Re((C * G)_{uu}) when 1 - C_{uu} * lambda_u loses mantissa precision.
            Complex direct_prod = 0.0;
            for (std::size_t other = 0; other < n; ++other) {
                if (exact_fp64) {
                    direct_prod += cov_row[other] * gram(other, layer);
                } else {
                    direct_prod = q_cx(direct_prod + q_cx(cov_row[other] * gram(other, layer)));
                }
            }
            diag_prod = direct_prod.real();
        }
        // Omit `other == layer` on `site_natural` directly rather than adding
        // and subtracting `diagonal * site_natural[layer]`, preventing mantissa
        // cancellation when strong incoming priors drive `site_precision` to 1e12.
        Complex natural = exact_fp64 ? (cov_row[layer] * matched[layer]) : q_cx(cov_row[layer] * matched[layer]);
        for (std::size_t other = 0; other < n; ++other) {
            if (other != layer) {
                if (exact_fp64) {
                    natural += cov_row[other] * (matched[other] + s.site_natural[other]);
                } else {
                    natural = q_cx(natural + q_cx(cov_row[other] * q_cx(matched[other] + q_cx(s.site_natural[other]))));
                }
            }
        }
        s.cavity_precision[layer] = std::max(0.0, exact_fp64 ? (diag_prod / diagonal) : q_sc(diag_prod / diagonal));
        s.cavity_natural[layer] = s.cavity_precision[layer] > 0.0
            ? (exact_fp64 ? (natural / diagonal) : q_cx(natural / diagonal))
            : Complex{};
    }
}

/// @brief Enforce the EP cavity variance floor $v_u^{\backslash u} \ge v_{\text{floor}}$
///        (`min_variance` = `options.ep_variance_floor`).
///
/// Caps $\tau_u \le \tau_{\max} = 1 / v_{\text{floor}}$ while rescaling
/// $\eta_u \leftarrow \eta_u \cdot (\tau_{\max} / \tau_u)$ so the extrinsic cavity
/// mean $m_u^{\backslash u} = \eta_u / \tau_u$ remains unchanged. Setting
/// $v_{\text{floor}} = 0.01$ prevents premature cavity collapse on dense 64/256-QAM
/// constellations and avoids extreme LLR spikes that destabilize degree-1 parity
/// nodes in 3GPP NR LDPC Base Graph 2 (BG2).
void ep_limit_cavity(EpScratch& s, double min_variance) {
    if (min_variance == 0.0) {
        return;
    }
    const double limit = 1.0 / min_variance;
    for (std::size_t u = 0; u < s.cavity_precision.size(); ++u) {
        if (s.cavity_precision[u] > limit) {
            s.cavity_natural[u] *= limit / s.cavity_precision[u];
            s.cavity_precision[u] = limit;
        }
    }
}

/// @brief Evaluate 2-D tilted log-weights $w_{u,a} = \ln P_0(s_u = s_a) - \tau_u |s_a|^2 + 2\operatorname{Re}(\eta_u s_a^*)$
///        across all $U$ layers and $|\mathcal{Q}|$ symbols when non-uniform bit priors are active.
void ep_weights(const LogWeights& prior, const Constellation& qam, EpScratch& s) {
    const std::size_t alphabet = qam.symbols.size();
    s.weights.resize(prior.size() * alphabet);
    for (std::size_t layer = 0; layer < prior.size(); ++layer) {
        for (std::size_t label = 0; label < alphabet; ++label) {
            const Complex symbol = qam.symbols[label];
            s.weights[layer * alphabet + label] = prior[layer][label]
                + (-s.cavity_precision[layer] * std::norm(symbol)
                   + 2.0 * std::real(s.cavity_natural[layer] * std::conj(symbol)));
        }
    }
}

/// @brief Compute 2-D tilted discrete mean $\hat{\mu}_u$ and centered variance $\hat{v}_u$
///        (floored at $10^{-12}$) from `s.weights` on the non-uniform prior path.
void ep_moments(const Constellation& qam, EpScratch& s) {
    const std::size_t alphabet = qam.symbols.size();
    const std::size_t layers = s.weights.size() / alphabet;
    s.tilted_mean.assign(layers, Complex{});
    s.tilted_variance.assign(layers, 0.0);
    s.probability.resize(alphabet);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const double* w = &s.weights[layer * alphabet];
        const double maximum = *std::max_element(w, w + alphabet);
        double mass = 0.0;
        for (std::size_t label = 0; label < alphabet; ++label) {
            s.probability[label] = std::exp(w[label] - maximum);
            mass += s.probability[label];
            s.tilted_mean[layer] += s.probability[label] * qam.symbols[label];
        }
        s.tilted_mean[layer] /= mass;
        for (std::size_t label = 0; label < alphabet; ++label) {
            s.tilted_variance[layer] +=
                (s.probability[label] / mass) * std::norm(qam.symbols[label] - s.tilted_mean[layer]);
        }
        s.tilted_variance[layer] = std::max(s.tilted_variance[layer], minimum_variance);
    }
}

/// @brief Exact separable 1-D PAM KL moment matching under uniform symbol priors.
///
/// For any Cartesian square QAM symbol $s = s_I + j s_Q \in \mathcal{A} \times \mathcal{A}$
/// under uniform priors, the circular Gaussian cavity likelihood factors cleanly across I and Q:
/// $$\exp\!\left(-\tau_u |s|^2 + 2\operatorname{Re}(\eta_u s^*)\right)
///   = \exp\!\left(-\tau_u s_I^2 + 2\eta_{u,I} s_I\right)
///     \cdot \exp\!\left(-\tau_u s_Q^2 + 2\eta_{u,Q} s_Q\right).$$
/// Consequently, I and Q are conditionally independent under the tilted distribution:
/// $$\hat{\mu}_u = \hat{\mu}_{u,I} + j\,\hat{\mu}_{u,Q}, \qquad
///   \hat{v}_u = \max\!\left(\hat{v}_{u,I} + \hat{v}_{u,Q},\, 10^{-12}\right),$$
/// cutting per-layer exponential evaluations from $|\mathcal{Q}| = 2^{Q_m}$ to
/// $2\sqrt{|\mathcal{Q}|} = 2 \cdot 2^{Q_m/2}$ (e.g., an $8\times$ reduction on 256-QAM)
/// with fixed stack buffers (`side <= 16`).
void ep_moments_uniform_pam(const Constellation& qam, EpScratch& s) {
    const std::size_t side = qam.axis_levels.size();
    const double* levels = qam.axis_levels.data();
    const std::size_t layers = s.cavity_precision.size();
    s.tilted_mean.resize(layers);
    s.tilted_variance.resize(layers);
    std::array<double, 16> axis_log_weights{};
    std::array<double, 16> axis_probs{};

    // 1-D max-shifted softmax and centered variance over `side` PAM levels.
    const auto compute_axis_moments = [&](double tau, double eta_coord,
                                          double& mean_out, double& var_out) {
        double max_weight = -infinity;
        for (std::size_t i = 0; i < side; ++i) {
            const double level = levels[i];
            axis_log_weights[i] = -tau * level * level + 2.0 * eta_coord * level;
            max_weight = std::max(max_weight, axis_log_weights[i]);
        }
        double mass = 0.0;
        double first_moment = 0.0;
        for (std::size_t i = 0; i < side; ++i) {
            axis_probs[i] = std::exp(axis_log_weights[i] - max_weight);
            mass += axis_probs[i];
            first_moment += axis_probs[i] * levels[i];
        }
        const double inv_mass = 1.0 / mass;
        mean_out = first_moment * inv_mass;
        double variance_sum = 0.0;
        for (std::size_t i = 0; i < side; ++i) {
            const double centered = levels[i] - mean_out;
            variance_sum += (axis_probs[i] * inv_mass) * centered * centered;
        }
        var_out = variance_sum;
    };

    for (std::size_t layer = 0; layer < layers; ++layer) {
        double mean_re = 0.0;
        double var_re = 0.0;
        double mean_im = 0.0;
        double var_im = 0.0;
        const double tau = s.cavity_precision[layer];
        const Complex eta = s.cavity_natural[layer];
        compute_axis_moments(tau, eta.real(), mean_re, var_re);
        compute_axis_moments(tau, eta.imag(), mean_im, var_im);
        s.tilted_mean[layer] = {mean_re, mean_im};
        s.tilted_variance[layer] = std::max(var_re + var_im, minimum_variance);
    }
}

/// @brief Execute Method 5 (Expectation Propagation) for `options.ep_iterations`
///        damped sweeps and extract exact log-sum-exp posterior bit LLRs.
///
/// Note that on the uniform-prior path ($L_{u,m}^a = 0$), posterior and extrinsic
/// bit LLRs coincide and are marginalized separably on the 1-D I/Q PAM axes in
/// $O(U Q_m \sqrt{|\mathcal{Q}|})$ via `log_add`. When incoming bit priors are
/// nonzero, `Detector::process()` subtracts the clamped incoming priors from the
/// returned posterior logits to produce true extrinsic LLRs.
std::vector<double> expectation_propagation(
    const Matrix& gram, const std::vector<Complex>& matched, const LogWeights& prior,
    const Moments& initial, const Constellation& qam, bool uniform_prior,
    const std::vector<int>& inphase_bit_positions, const std::vector<int>& quadrature_bit_positions,
    const std::vector<int>& inphase_bit_values, const std::vector<int>& quadrature_bit_values,
    const DetectorOptions& options, Detection& status) {
    // Allocate one persistent scratch workspace per OS thread (pointer-initialized
    // to avoid static TLS destructor ordering issues on Windows / MinGW-w64).
    thread_local EpScratch* s_ptr = nullptr;
    if (!s_ptr) {
        s_ptr = new EpScratch();
    }
    auto& s = *s_ptr;
    const std::size_t layers = initial.mean.size();
    s.site_precision.resize(layers);
    s.site_natural.resize(layers);
    // Initialize Gaussian sites from prior moments: lambda_u^{(0)} = 1 / v_u^0,
    // gamma_u^{(0)} = mu_u^0 / v_u^0 (yielding lambda_u^{(0)} = 1, gamma_u^{(0)} = 0
    // under unit-energy uniform QAM priors, so sweep 0 begins at exact LMMSE).
    for (std::size_t layer = 0; layer < layers; ++layer) {
        s.site_precision[layer] = 1.0 / initial.variance[layer];
        s.site_natural[layer] = initial.mean[layer] * s.site_precision[layer];
    }
    for (int iteration = 0; iteration < options.ep_iterations; ++iteration) {
        ep_cavity(gram, matched, s, options.precision);
        ep_limit_cavity(s, options.ep_variance_floor);
        if (uniform_prior) {
            ep_moments_uniform_pam(qam, s);
        } else {
            ep_weights(prior, qam, s);
            ep_moments(qam, s);
        }
        // Moment-matching site update with positivity enforcement and damping beta.
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const double variance = std::max(s.tilted_variance[layer], options.ep_variance_floor);
            const double proposed_precision = quantize_core_scalar(1.0 / variance - s.cavity_precision[layer], options.precision);
            const Complex proposed_natural = quantize_core_complex(s.tilted_mean[layer] / variance - s.cavity_natural[layer], options.precision);
            if (!(proposed_precision > 0.0) || !std::isfinite(proposed_precision) || !finite(proposed_natural)) {
                // Skip non-positive site updates to keep P = G + diag(lambda) SPD.
                ++status.rejected_sites;
                continue;
            }
            s.site_precision[layer] = quantize_core_scalar(
                s.site_precision[layer] + options.ep_damping * (proposed_precision - s.site_precision[layer]), options.precision);
            s.site_natural[layer] = quantize_core_complex(
                s.site_natural[layer] + options.ep_damping * (proposed_natural - s.site_natural[layer]), options.precision);
        }
    }
    // Final cavity evaluation after all site updates have converged.
    ep_cavity(gram, matched, s, options.precision);
    ep_limit_cavity(s, options.ep_variance_floor);
    const int qm = qam.bits_per_symbol;
    std::vector<double> logits(layers * qm);
    if (uniform_prior) {
        // Exact separable 1-D PAM log-sum-exp LLR extraction using precomputed
        // TS 38.211 even (I-axis) and odd (Q-axis) Gray bit tables.
        const std::size_t side = qam.axis_levels.size();
        const double* levels = qam.axis_levels.data();
        const std::size_t bits_per_axis = inphase_bit_positions.size();
        std::array<double, 16> inphase_weights{};
        std::array<double, 16> quadrature_weights{};
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const double tau = s.cavity_precision[layer];
            const Complex eta = s.cavity_natural[layer];
            for (std::size_t idx = 0; idx < side; ++idx) {
                const double level = levels[idx];
                inphase_weights[idx] = -tau * level * level + 2.0 * eta.real() * level;
                quadrature_weights[idx] = -tau * level * level + 2.0 * eta.imag() * level;
            }
            for (std::size_t bit_idx = 0; bit_idx < bits_per_axis; ++bit_idx) {
                double inphase_zero = -infinity;
                double inphase_one = -infinity;
                double quadrature_zero = -infinity;
                double quadrature_one = -infinity;
                for (std::size_t idx = 0; idx < side; ++idx) {
                    if (inphase_bit_values[idx * bits_per_axis + bit_idx] == 0) {
                        inphase_zero = log_add(inphase_zero, inphase_weights[idx]);
                    } else {
                        inphase_one = log_add(inphase_one, inphase_weights[idx]);
                    }
                    if (quadrature_bit_values[idx * bits_per_axis + bit_idx] == 0) {
                        quadrature_zero = log_add(quadrature_zero, quadrature_weights[idx]);
                    } else {
                        quadrature_one = log_add(quadrature_one, quadrature_weights[idx]);
                    }
                }
                logits[layer * qm + inphase_bit_positions[bit_idx]] = inphase_zero - inphase_one;
                logits[layer * qm + quadrature_bit_positions[bit_idx]] = quadrature_zero - quadrature_one;
            }
        }
        return logits;
    }
    // Non-uniform incoming bit priors couple the 2-D symbol weights; marginalize over |Q|.
    ep_weights(prior, qam, s);
    const std::size_t alphabet = qam.symbols.size();
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (int bit = 0; bit < qm; ++bit) {
            double zero = -infinity;
            double one = -infinity;
            for (std::size_t label = 0; label < alphabet; ++label) {
                double& sum = ((label >> (qm - 1 - bit)) & 1U) == 0 ? zero : one;
                sum = log_add(sum, s.weights[layer * alphabet + label]);
            }
            logits[layer * qm + bit] = zero - one;
        }
    }
    return logits;
}

// ============================================================================
// Subspace Woodbury Reduction (`group_app`) & Method 8 (`SUMIS`) Paradigm
// ============================================================================
//
// Subspace-marginalization detectors partition the spatial degrees of freedom
// into a small discrete active subset S (enumerated jointly over the lattice)
// and a complementary nuisance subset N (approximated as independent Gaussians
// with mean mu_N and diagonal covariance V_N = diag(v_N)):
//
// 1. Complex-Domain Reliability Partition (`group_app`, implemented below):
//    Selects the |S| <= `joint_layers` least-reliable complex streams after an
//    initial Gaussian-cavity pass. Eliminating s_N ~ CN(mu_N, V_N) from
//    y = H_S s_S + H_N s_N + n yields an effective observation covariance
//    Sigma_N = sigma^2 I_M + H_N V_N H_N^H. Applying the Woodbury matrix
//    identity in the normalized Gram domain G = H^H H / sigma^2, z = H^H y / sigma^2
//    reduces all M-dimensional operations to an |N| x |N| Cholesky system
//      M_N = G_{NN} + V_N^{-1} = L_N L_N^H:
//      z_eff = z_S - G_{SN} mu_N - G_{SN} M_N^{-1} (z_N - G_{NN} mu_N),
//      G_eff = G_{SS} - G_{SN} M_N^{-1} G_{NS},
//    whose complexity O(|N|^3) is completely independent of the BS array size M.
//
// 2. Method 8 — Real 2M x 2U PAM Subspace Marginalization (`Method::sumis`,
//    dispatched via `prepare_advanced` / `detect_advanced` in `mimo_advanced.cpp`):
//    Cirkic and Larsson (IEEE TSP, 2014) formulate the system under the exact
//    2M x 2U real-valued 1-D PAM isomorphism y_r = H_r x + n_r. For each target
//    real coordinate k in [0, 2U), an active neighborhood S_k of size n_s
//    (`options.sumis_subspace`, typically n_s = 3) collects the strongest-coupled
//    interfering PAM coordinates from G_r = H_r^T H_r:
//      - Stage I (a-priori marginalization) treats non-active coordinates with
//        unit a-priori PAM variance; Stage II (soft-cancelled marginalization)
//        subtracts Stage-I soft PAM means and substitutes residual variances d_i.
//      - Singularity-free O(U^3) rank-n_s Woodbury downdate: instead of forming
//        D^{-1} = diag(1 / d_i)—which diverges whenever a high-SNR Stage-I soft
//        symbol saturates to d_i -> 0—SUMIS factors the symmetric positive-definite
//        scaled matrix M_all = (sigma^2 / 2) I_{2U} + R_D G_r R_D with R_D = diag(sqrt(d_i))
//        once in O(U^3), and performs a rank-n_s downdate per target coordinate.
//      - Concave quadratic 1-D PAM slice-peak pruning skips inner PAM hypotheses
//        whose parabolic upper bound falls below the active max-log / log-sum-exp threshold.
// ============================================================================

/// @brief Compute $|\mathcal{Q}|^{L}$ (`alphabet^layers`) with integer-overflow
///        and budget protection, returning `0` if $|\mathcal{Q}|^{L} > \text{limit}$.
std::uint64_t candidate_count(std::size_t alphabet, std::size_t layers, std::uint64_t limit) {
    std::uint64_t count = 1;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        if (count > limit / alphabet) {
            return 0;
        }
        count *= alphabet;
    }
    return count;
}

/// @brief Solve $\mathbf{L}\mathbf{x} = \mathbf{b}$ in $O(n^2)$ complex MACs for a
///        lower-triangular matrix $\mathbf{L}$ with strictly positive real diagonal pivots.
std::vector<Complex> forward_solve(const Matrix& lower, const std::vector<Complex>& right) {
    std::vector<Complex> result = right;
    for (std::size_t row = 0; row < lower.rows; ++row) {
        for (std::size_t column = 0; column < row; ++column) {
            result[row] -= lower(row, column) * result[column];
        }
        result[row] /= lower(row, row).real();
    }
    return result;
}

/// @brief Jointly marginalize the active layer subset `selected` ($\mathcal{S}$)
///        by exact enumeration over $\mathcal{Q}^{|\mathcal{S}|}$ after Woodbury
///        Schur-complement suppression of the Gaussian nuisance subset $\mathcal{N}$.
///
/// Enumerates one candidate vector $\mathbf{s}_{\mathcal{S}} \in \mathcal{Q}^{|\mathcal{S}|}$
/// at a time so working memory remains $O(|\mathcal{S}| Q_m)$ rather than $O(|\mathcal{Q}|^{|\mathcal{S}|})$.
std::vector<double> group_app(const Matrix& gram, const std::vector<Complex>& matched,
    const LogWeights& prior, const std::vector<std::size_t>& selected,
    const Moments& nuisance_moments, const Constellation& qam,
    const DetectorOptions& options, Detection& status) {
    // Identify complementary nuisance layers N = {0 .. U-1} \ S.
    std::vector<std::size_t> nuisance;
    for (std::size_t layer = 0; layer < gram.rows; ++layer) {
        if (std::find(selected.begin(), selected.end(), layer) == selected.end()) {
            nuisance.push_back(layer);
        }
    }
    // Extract bare active-subspace matched filter z_S - G_{SN} mu_N and Gram block G_{SS}.
    Matrix effective_gram(selected.size(), selected.size());
    std::vector<Complex> effective_matched(selected.size());
    for (std::size_t position = 0; position < selected.size(); ++position) {
        effective_matched[position] = matched[selected[position]];
        for (std::size_t layer : nuisance) {
            effective_matched[position] -= gram(selected[position], layer) * nuisance_moments.mean[layer];
        }
        for (std::size_t other = 0; other < selected.size(); ++other) {
            effective_gram(position, other) = gram(selected[position], selected[other]);
        }
    }
    // Woodbury Schur-complement reduction of (sigma^2 I_M + H_N diag(v_N) H_N^H)^{-1}:
    // all Cholesky solves have dimension |N| < U, independent of BS antenna count M.
    if (!nuisance.empty()) {
        Matrix normal(nuisance.size(), nuisance.size());
        std::vector<Complex> residual(nuisance.size());
        for (std::size_t row = 0; row < nuisance.size(); ++row) {
            residual[row] = matched[nuisance[row]];
            for (std::size_t column = 0; column < nuisance.size(); ++column) {
                normal(row, column) = gram(nuisance[row], nuisance[column]);
                residual[row] -= normal(row, column) * nuisance_moments.mean[nuisance[column]];
            }
            normal(row, row) += 1.0 / nuisance_moments.variance[nuisance[row]];
        }
        const Matrix lower = cholesky_factor(normal);
        const auto filtered_residual = solve_cholesky(lower, residual);
        for (std::size_t position = 0; position < selected.size(); ++position) {
            for (std::size_t row = 0; row < nuisance.size(); ++row) {
                effective_matched[position] -= gram(selected[position], nuisance[row]) * filtered_residual[row];
            }
        }
        // Downdate G_eff = G_{SS} - G_{SN} * M_N^{-1} * G_{NS} column by column.
        for (std::size_t column = 0; column < selected.size(); ++column) {
            std::vector<Complex> right(nuisance.size());
            for (std::size_t row = 0; row < nuisance.size(); ++row) {
                right[row] = gram(nuisance[row], selected[column]);
            }
            const auto filtered_column = solve_cholesky(lower, right);
            for (std::size_t position = 0; position < selected.size(); ++position) {
                for (std::size_t row = 0; row < nuisance.size(); ++row) {
                    effective_gram(position, column) -= gram(selected[position], nuisance[row]) * filtered_column[row];
                }
            }
        }
    }
    const std::uint64_t count = candidate_count(qam.symbols.size(), selected.size(), options.candidate_limit);
    if (count == 0) {
        throw std::invalid_argument("APP group exceeds the candidate limit");
    }
    // Stream over all |Q|^{|S|} active hypotheses and accumulate exact log-sum-exp bit weights.
    const std::size_t bits = selected.size() * qam.bits_per_symbol;
    std::vector<double> zero(bits, -infinity), one(bits, -infinity);
    std::vector<std::size_t> labels(selected.size());
    std::vector<Complex> symbols(selected.size());
    for (std::uint64_t candidate = 0; candidate < count; ++candidate) {
        std::uint64_t remaining = candidate;
        double weight = 0.0;
        for (std::size_t position = 0; position < selected.size(); ++position) {
            labels[position] = remaining % qam.symbols.size();
            remaining /= qam.symbols.size();
            weight += prior[selected[position]][labels[position]];
            symbols[position] = qam.symbols[labels[position]];
        }
        for (std::size_t position = 0; position < selected.size(); ++position) {
            weight += 2.0 * std::real(std::conj(symbols[position]) * effective_matched[position]);
            for (std::size_t other = 0; other < selected.size(); ++other) {
                weight -= std::real(std::conj(symbols[position]) * effective_gram(position, other) * symbols[other]);
            }
        }
        for (std::size_t position = 0; position < selected.size(); ++position) {
            for (int bit = 0; bit < qam.bits_per_symbol; ++bit) {
                const std::size_t index = position * qam.bits_per_symbol + bit;
                double& accumulator = qam.bit(labels[position], bit) == 0 ? zero[index] : one[index];
                accumulator = log_add(accumulator, weight);
            }
        }
    }
    status.candidate_vectors = count;
    status.selected_layers = selected.size();
    for (std::size_t bit = 0; bit < bits; ++bit) {
        zero[bit] -= one[bit];
    }
    return zero;
}

// ============================================================================
// Column-Ordered QR Factorizations: Householder QR, Wubben Single-Pass SQRD,
// and Barbero-Thompson Schur-Downdate FSD Ordering
// ============================================================================
//
// Tree-search detectors convert the M x U spatial interference model into an
// equivalent U x U upper-triangular causal tree y_tilde = Q^H y = R s_Pi + n_tilde
// with R_{kk} >= 0, using three distinct QR factorizations matched to each
// algorithm's pruning behavior:
//
// 1. Householder QR (`prepare_qr` below + unit-phase gauge rotation in
//    `Detector::Detector`, used by Method 12 `K-best`, `DARE`, and `NKR`):
//    Orthogonalizes H (when `load == 0`) or the Tikhonov-regularized MMSE
//    augmented channel H_aug = [H^T, sqrt(sigma^2) I_U]^T in C^{(M+U) x U}
//    (when `load == sigma^2` for `DARE`) via U unitary Householder reflections
//    I - 2 v_k v_k^H. Working columns are transposed into contiguous `U x rows`
//    layout (`work_cols(column, row)`) so reflector norms, projections, and AXPY
//    updates stream sequentially at unit stride even on large BS arrays (M = 256+).
//
// 2. Wubben Single-Pass Sorted QR Decomposition (`SQRD`, `make_sorted_qr` in
//    `mimo_advanced.cpp`, shared via `ToneShared::sqrd` for Method 9 `STS-SD`,
//    Method 11 `FlexCore`, and the column order of Method 12 `K-best`):
//    Pivots the remaining column of smallest residual Euclidean norm at step k
//    during modified Gram-Schmidt orthogonalization, pushing the strongest-SNR
//    streams toward the tree root (level U - 1) to maximize early radius pruning.
//
// 3. Barbero-Thompson Schur-Downdate FSD Ordering (in `mimo_advanced.cpp` for
//    Method 10 `LFSD`):
//    Uses the inverse Gram diagonal ((H^H H)^{-1})_{uu} to place the `fsd_full_levels`
//    (L_f) weakest-conditioned layers at the tree root for exhaustive |Q|^{L_f}
//    expansion (eliminating their spatial diversity bottleneck), then reverses to
//    strongest-first post-detection SNR ordering across the remaining U - L_f
//    levels where O(1) Schnorr-Euchner PAM slicing executes.
// ============================================================================

/// @brief Compute the thin Householder QR factorization of $\mathbf{H} \in \mathbb{C}^{M \times U}$
///        (or $[\mathbf{H}^T,\; \sqrt{\text{load}}\,\mathbf{I}_U]^T$ when `load > 0`).
///
/// @param channel     Input channel matrix $\mathbf{H} \in \mathbb{C}^{M \times U}$ (row-major).
/// @param load        Tikhonov diagonal loading (`0.0` for ML QR; `noise_variance` for MMSE-QR `DARE`).
/// @param reflectors  Output unit-norm Householder vectors stored column-major (`U x rows_aug`).
/// @param upper       Output upper-triangular factor $\mathbf{R} \in \mathbb{C}^{U \times U}$ (prior to gauge rotation).
void prepare_qr(const Matrix& channel, double load, Matrix& reflectors, Matrix& upper,
                NumericPrecision prec = NumericPrecision::fp64) {
    const std::size_t rows = channel.rows + (load > 0.0 ? channel.columns : 0);
    const std::size_t cols = channel.columns;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    // Store working matrix in column-major layout (row index minor, column index major)
    // so inner loops over `row = column .. rows - 1` read/write contiguous memory.
    Matrix work_cols(cols, rows);
    reflectors = Matrix(cols, rows);
    for (std::size_t row = 0; row < channel.rows; ++row) {
        for (std::size_t column = 0; column < cols; ++column) {
            work_cols(column, row) = channel(row, column);
        }
    }
    if (load > 0.0) {
        // Append sqrt(load) * I_U below H so R^H R = H^H H + load * I_U.
        const double root_load = exact_fp64 ? std::sqrt(load) : quantize_core_scalar(std::sqrt(load), prec);
        for (std::size_t column = 0; column < cols; ++column) {
            work_cols(column, channel.rows + column) = root_load;
        }
    }
    for (std::size_t column = 0; column < cols; ++column) {
        const Complex* work_col = &work_cols.values[column * rows];
        Complex* refl_col = &reflectors.values[column * rows];
        double norm = 0.0;
        for (std::size_t row = column; row < rows; ++row) {
            norm = exact_fp64
                ? (norm + std::norm(work_col[row]))
                : quantize_core_scalar(norm + quantize_core_scalar(std::norm(work_col[row]), prec), prec);
        }
        norm = exact_fp64 ? std::sqrt(norm) : quantize_core_scalar(std::sqrt(std::max(norm, 0.0)), prec);
        if (norm == 0.0) {
            continue;
        }
        // Choose Householder pivot sign aligned with work_col[column] (`first / |first|`)
        // to maximize ||v_col||_2 and avoid catastrophic cancellation in refl_col[column].
        const Complex first = work_col[column];
        const Complex phase = std::abs(first) == 0.0 ? Complex{1.0}
            : (exact_fp64 ? (first / std::abs(first)) : quantize_core_complex(first / std::abs(first), prec));
        for (std::size_t row = column; row < rows; ++row) {
            refl_col[row] = work_col[row];
        }
        refl_col[column] = exact_fp64 ? (refl_col[column] + phase * norm)
                                      : quantize_core_complex(refl_col[column] + quantize_core_complex(phase * norm, prec), prec);
        double vector_norm = 0.0;
        for (std::size_t row = column; row < rows; ++row) {
            vector_norm = exact_fp64
                ? (vector_norm + std::norm(refl_col[row]))
                : quantize_core_scalar(vector_norm + quantize_core_scalar(std::norm(refl_col[row]), prec), prec);
        }
        if (!exact_fp64 && vector_norm <= 0.0) {
            continue;
        }
        const double inv_vec_norm = exact_fp64 ? (1.0 / std::sqrt(vector_norm))
                                               : quantize_core_scalar(1.0 / std::sqrt(vector_norm), prec);
        for (std::size_t row = column; row < rows; ++row) {
            refl_col[row] = exact_fp64 ? (refl_col[row] * inv_vec_norm)
                                       : quantize_core_complex(refl_col[row] * inv_vec_norm, prec);
        }
        // Apply unitary reflection (I - 2 v v^H) to trailing columns `target = column .. U - 1`.
        for (std::size_t target = column; target < cols; ++target) {
            Complex* target_col = &work_cols.values[target * rows];
            Complex projection = 0.0;
            for (std::size_t row = column; row < rows; ++row) {
                projection = exact_fp64
                    ? (projection + std::conj(refl_col[row]) * target_col[row])
                    : quantize_core_complex(projection + quantize_core_complex(std::conj(refl_col[row]) * target_col[row], prec), prec);
            }
            for (std::size_t row = column; row < rows; ++row) {
                target_col[row] = exact_fp64
                    ? (target_col[row] - 2.0 * refl_col[row] * projection)
                    : quantize_core_complex(target_col[row] - quantize_core_complex(2.0 * refl_col[row] * projection, prec), prec);
            }
        }
    }
    // Extract the U x U upper-triangular factor R back into standard row-major Matrix storage.
    upper = Matrix(cols, cols);
    for (std::size_t row = 0; row < cols; ++row) {
        for (std::size_t column = row; column < cols; ++column) {
            upper(row, column) = work_cols(column, row);
        }
    }
}


} // namespace

// ============================================================================
// Complex Dense Matrix Primitives, Cholesky Factorization, and Triangular Inversion
// ============================================================================

/// @brief Allocate a zero-initialized `row_count x column_count` row-major complex matrix
///        with multiplicative `std::size_t` overflow checking.
Matrix::Matrix(std::size_t row_count, std::size_t column_count)
    : rows(row_count), columns(column_count) {
    if (columns != 0 && rows > values.max_size() / columns) {
        throw std::length_error("Matrix dimensions overflow");
    }
    values.resize(rows * columns);
}
Complex& Matrix::operator()(std::size_t row, std::size_t column) { return values[row * columns + column]; }
const Complex& Matrix::operator()(std::size_t row, std::size_t column) const { return values[row * columns + column]; }

/// @brief Conjugate transpose $(\mathbf{A}^H)_{c,r} = A_{r,c}^*$.
Matrix hermitian(const Matrix& matrix) {
    Matrix result(matrix.columns, matrix.rows);
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t column = 0; column < matrix.columns; ++column) {
            result(column, row) = std::conj(matrix(row, column));
        }
    }
    return result;
}

/// @brief Dense complex matrix multiplication $\mathbf{C} = \mathbf{A}\mathbf{B}$ using
///        row-streaming `row -> inner -> column` (`ikj`) order for contiguous inner writes.
Matrix multiply(const Matrix& left, const Matrix& right) {
    if (left.columns != right.rows) {
        throw std::invalid_argument("Matrix product dimensions differ");
    }
    Matrix result(left.rows, right.columns);
    for (std::size_t row = 0; row < left.rows; ++row) {
        for (std::size_t inner = 0; inner < left.columns; ++inner) {
            for (std::size_t column = 0; column < right.columns; ++column) {
                result(row, column) += left(row, inner) * right(inner, column);
            }
        }
    }
    return result;
}

/// @brief Dense row-major matrix-vector product $\mathbf{y} = \mathbf{A}\mathbf{x}$ in $R \cdot C$ complex MACs.
std::vector<Complex> multiply(const Matrix& matrix, const std::vector<Complex>& vector) {
    if (matrix.columns != vector.size()) {
        throw std::invalid_argument("Matrix/vector dimensions differ");
    }
    std::vector<Complex> result(matrix.rows);
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t column = 0; column < matrix.columns; ++column) {
            result[row] += matrix(row, column) * vector[column];
        }
    }
    return result;
}

/// @brief Lower-triangular Cholesky factorization $\frac{1}{2}(\mathbf{A} + \mathbf{A}^H) = \mathbf{L}\mathbf{L}^H$
///        in $\frac{1}{6} n^3$ complex MACs.
///
/// Symmetrizes off-diagonal round-off via $\frac{1}{2}(A_{rc} + A_{cr}^*)$ and verifies
/// that every Schur-complement pivot $L_{rr}^2 = A_{rr} - \sum_{k < r} |L_{rk}|^2$ is
/// finite and strictly positive.
Matrix cholesky_factor(const Matrix& matrix) {
    if (matrix.rows != matrix.columns) {
        throw std::invalid_argument("Cholesky requires a square matrix");
    }
    Matrix lower(matrix.rows, matrix.columns);
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t column = 0; column <= row; ++column) {
            Complex value = 0.5 * (matrix(row, column) + std::conj(matrix(column, row)));
            for (std::size_t inner = 0; inner < column; ++inner) {
                value -= lower(row, inner) * std::conj(lower(column, inner));
            }
            if (row == column) {
                if (!(value.real() > 0.0) || !finite(value)) {
                    throw std::runtime_error("Normal matrix is not positive definite");
                }
                lower(row, column) = std::sqrt(value.real());
            } else {
                lower(row, column) = value / lower(column, column).real();
            }
        }
    }
    return lower;
}

/// @brief Solve $(\mathbf{L}\mathbf{L}^H)\mathbf{x} = \mathbf{b}$ in $n^2$ complex MACs
///        given lower Cholesky factor $\mathbf{L}$: forward-solve $\mathbf{L}\mathbf{y} = \mathbf{b}$,
///        then backward-solve $\mathbf{L}^H\mathbf{x} = \mathbf{y}$.
std::vector<Complex> solve_cholesky(const Matrix& lower, const std::vector<Complex>& right) {
    if (lower.rows != lower.columns || lower.rows != right.size()) {
        throw std::invalid_argument("Cholesky solve dimensions differ");
    }
    std::vector<Complex> solution = forward_solve(lower, right);
    for (std::size_t row = lower.rows; row-- > 0;) {
        for (std::size_t column = row + 1; column < lower.columns; ++column) {
            solution[row] -= std::conj(lower(column, row)) * solution[column];
        }
        solution[row] /= lower(row, row).real();
    }
    return solution;
}

/// @brief Invert an $n \times n$ Hermitian positive-definite matrix in $\frac{1}{2} n^3$
///        leading-order complex MACs via $\mathbf{A} = \mathbf{L}\mathbf{L}^H$, column-wise
///        triangular inversion $\mathbf{L}^{-1}$, and Hermitian outer product $\mathbf{L}^{-H}\mathbf{L}^{-1}$.
Matrix inverse_positive_definite(const Matrix& matrix) {
    // Step 1: Factor Hermitian SPD A = L * L^H in (1/6) n^3 complex MACs.
    const Matrix lower = cholesky_factor(matrix);
    const std::size_t dim = matrix.rows;
    Matrix lower_inv(dim, dim);
    std::vector<double> inv_diag(dim);
    // Precompute reciprocal real diagonal pivots 1 / L_{i,i} > 0.
    for (std::size_t i = 0; i < dim; ++i) {
        inv_diag[i] = 1.0 / lower(i, i).real();
    }
    // Step 2: Column-wise forward substitution L * (L^{-1})_{:,col} = e_{col},
    // yielding (L^{-1})_{row,col} = -(1 / L_{row,row}) sum_{k=col}^{row-1} L_{row,k} (L^{-1})_{k,col}.
    for (std::size_t col = 0; col < dim; ++col) {
        lower_inv(col, col) = inv_diag[col];
        for (std::size_t row = col + 1; row < dim; ++row) {
            Complex sum{};
            for (std::size_t k = col; k < row; ++k) {
                sum += lower(row, k) * lower_inv(k, col);
            }
            lower_inv(row, col) = -sum * inv_diag[row];
        }
    }
    // Step 3: Form A^{-1} = L^{-H} * L^{-1} on the lower triangle row >= col
    // in (1/6) n^3 complex MACs (total (1/2) n^3 across all three steps) and mirror the upper triangle.
    Matrix inverse(dim, dim);
    for (std::size_t row = 0; row < dim; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            Complex sum{};
            for (std::size_t k = row; k < dim; ++k) {
                sum += std::conj(lower_inv(k, row)) * lower_inv(k, col);
            }
            inverse(row, col) = sum;
            if (row != col) {
                inverse(col, row) = std::conj(sum);
            }
        }
    }
    return inverse;
}

/// @brief Precompute shared per-subcarrier Gram ($\mathbf{H}^H\mathbf{H}$) and/or
///        Wubben single-pass SQRD tree across multiple detectors on the same tone.
ToneShared prepare_tone_shared(const Matrix& channel, bool need_gram, bool need_sqrd) {
    ToneShared shared;
    if (need_gram) {
        shared.gram = hermitian_gram(channel);
    }
    if (need_sqrd) {
        shared.sqrd = make_sorted_qr(channel);
    }
    return shared;
}

/// @brief Compute the unnormalized matched-filter vector $\mathbf{H}^H\mathbf{y} = \sum_{m=0}^{M-1} y_m \mathbf{h}_{m,:}^H$
///        in $M \cdot U$ complex MACs by streaming sequentially across rows of $\mathbf{H}$.
std::vector<Complex> matched_filter(const Matrix& channel, const std::vector<Complex>& received) {
    const std::size_t antenna_count = channel.rows;
    const std::size_t layer_count = channel.columns;
    std::vector<Complex> matched(layer_count, Complex{});
    for (std::size_t ant = 0; ant < antenna_count; ++ant) {
        const Complex y_ant = received[ant];
        const Complex* h_row = &channel.values[ant * layer_count];
        for (std::size_t k = 0; k < layer_count; ++k) {
            matched[k] += std::conj(h_row[k]) * y_ant;
        }
    }
    return matched;
}

/// @brief Project $\mathbf{y} \in \mathbb{C}^M$ onto the shared Wubben SQRD basis $\tilde{\mathbf{y}} = \mathbf{Q}^H\mathbf{y} \in \mathbb{C}^U$.
std::vector<Complex> project_shared_sqrd(const ToneShared& shared, const std::vector<Complex>& received) {
    return project_tree(*shared.sqrd, received);
}

// ============================================================================
// 3GPP TS 38.211 Gray-Coded Square QAM & Separable 1-D PAM Axis Tables
// ============================================================================

/// @brief Extract bit `position` (`0` = MSB, `bits_per_symbol - 1` = LSB) of integer QAM label `label`.
int Constellation::bit(std::size_t label, int position) const {
    return static_cast<int>((label >> (bits_per_symbol - 1 - position)) & 1U);
}

/// @brief Build the unit-energy 3GPP TS 38.211 Section 5.1.3 Gray-coded square QAM
///        constellation and separable 1-D PAM axis tables for $Q_m \in \{2, 4, 6, 8\}$.
///
/// #### Recursive Reflected-Gray Construction & Normalization
/// Let $K = Q_m / 2 \in \{1, 2, 3, 4\}$ be the number of bits per real axis.
/// In 3GPP TS 38.211 Formulas (5.1.3-1)–(5.1.3-4), even bits $b(2p)$ govern the
/// in-phase ($I$) PAM coordinate and odd bits $b(2p + 1)$ govern the quadrature ($Q$)
/// PAM coordinate via recursive Gray folding around $2^{K - 1 - p}$:
///   - Base LSB step ($p = K - 1$): $a_{K-1} = 1 - 2\,b \in \{-1, +1\}$.
///   - Folding steps ($p = K - 2 \dots 0$): $a_p = (1 - 2\,b)\,\bigl(2^{K - 1 - p} - a_{p+1}\bigr)$,
/// producing unnormalized odd-integer PAM levels $\{\pm 1, \pm 3, \dots, \pm(2^K - 1)\}$.
/// Dividing by $\sqrt{\frac{2}{3}(4^K - 1)}$ normalizes average complex symbol power to unity:
///   - $Q_m = 2$ (QPSK):    scale $1 / \sqrt{2}$,   $|\mathcal{A}| = 2$,
///   - $Q_m = 4$ (16-QAM):  scale $1 / \sqrt{10}$,  $|\mathcal{A}| = 4$,
///   - $Q_m = 6$ (64-QAM):  scale $1 / \sqrt{42}$,  $|\mathcal{A}| = 8$,
///   - $Q_m = 8$ (256-QAM): scale $1 / \sqrt{170}$, $|\mathcal{A}| = 16$.
///
/// Sorting and deduplicating the real coordinates populates `axis_levels` ($\mathcal{A}$),
/// and binary-searching each symbol's $(I, Q)$ coordinates populates the $2^K \times 2^K$
/// inverse grid `axis_labels[i * 2^K + q] = label`.
Constellation nr_constellation(int qm) {
    if (qm != 2 && qm != 4 && qm != 6 && qm != 8) {
        throw std::invalid_argument("Supported Qm values are 2, 4, 6 and 8");
    }
    Constellation qam;
    qam.bits_per_symbol = qm;
    qam.symbols.resize(std::size_t{1} << qm);
    const int axis_bits = qm / 2;
    const double normalization = std::sqrt(2.0 * (std::pow(4.0, axis_bits) - 1.0) / 3.0);
    for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
        double inphase = 1 - 2 * qam.bit(label, qm - 2);
        double quadrature = 1 - 2 * qam.bit(label, qm - 1);
        for (int position = axis_bits - 2; position >= 0; --position) {
            const double offset = std::pow(2.0, axis_bits - 1 - position);
            inphase = (1 - 2 * qam.bit(label, 2 * position)) * (offset - inphase);
            quadrature = (1 - 2 * qam.bit(label, 2 * position + 1)) * (offset - quadrature);
        }
        qam.symbols[label] = {inphase / normalization, quadrature / normalization};
        qam.axis_levels.push_back(inphase / normalization);
    }
    std::sort(qam.axis_levels.begin(), qam.axis_levels.end());
    qam.axis_levels.erase(std::unique(qam.axis_levels.begin(), qam.axis_levels.end()), qam.axis_levels.end());
    qam.axis_labels.resize(qam.symbols.size());
    for (std::size_t label = 0; label < qam.symbols.size(); ++label) {
        const auto inphase = std::lower_bound(qam.axis_levels.begin(), qam.axis_levels.end(), qam.symbols[label].real()) - qam.axis_levels.begin();
        const auto quadrature = std::lower_bound(qam.axis_levels.begin(), qam.axis_levels.end(), qam.symbols[label].imag()) - qam.axis_levels.begin();
        qam.axis_labels[inphase * qam.axis_levels.size() + quadrature] = static_cast<std::int32_t>(label);
    }
    return qam;
}

// ============================================================================
// Detector Registry, Naming, and Closed-Loop Search LLR Clipping
// ============================================================================

/// @brief Map `Method` enumerator to its canonical benchmark / monograph identifier.
std::string method_name(Method method) {
    switch (method) {
        case Method::lmmse: return "LMMSE";
        case Method::ordered_mmse_sic: return "Ordered MMSE-SIC";
        case Method::k_best: return "K-best";
        case Method::nkr: return "NKR + fallback";
        case Method::adaptive_nkr: return "Adaptive NKR + fallback";
        case Method::dare: return "DARE";
        case Method::coil: return "COIL";
        case Method::coil_exact_pair: return "COIL exact pair";
        case Method::expectation_propagation: return "EP";
        case Method::reliability_partition: return "Reliability partition";
        case Method::exact_app: return "Exact APP";
        case Method::exhaustive_maxlog: return "Exhaustive max-log";
        case Method::soft_mmse_pic: return "Soft MMSE-PIC IDD";
        case Method::sts_sphere: return "STS-SD";
        case Method::lfsd: return "LFSD";
        case Method::flexcore: return "FlexCore";
        case Method::sumis: return "SUMIS";
        case Method::cg_lmmse: return "CG-LMMSE";
        case Method::gs_lmmse: return "GS-LMMSE";
        case Method::oamp: return "OAMP";
        case Method::amp: return "AMP";
    }
    throw std::invalid_argument("Unknown detector method");
}

/// @brief Resolve a canonical detector display string into its `Method` enumerator.
Method parse_method(const std::string& name) {
    for (Method method : {Method::lmmse, Method::k_best, Method::nkr, Method::adaptive_nkr,
                          Method::dare, Method::coil, Method::coil_exact_pair,
                          Method::expectation_propagation, Method::reliability_partition, Method::exact_app,
                          Method::ordered_mmse_sic, Method::exhaustive_maxlog, Method::soft_mmse_pic,
                          Method::sts_sphere, Method::lfsd, Method::flexcore, Method::sumis,
                          Method::cg_lmmse, Method::gs_lmmse, Method::oamp, Method::amp}) {
        if (method_name(method) == name) {
            return method;
        }
    }
    throw std::invalid_argument("Unknown detector method: " + name);
}

/// @brief Update the adaptive sphere-search LLR clipping threshold $L_{\text{clip}}$
///        from the preceding transport block's decoded LDPC payload bit posteriors.
///
/// Selects the $K \le 50$ smallest-magnitude posterior beliefs $|L_k|$ in $O(N)$
/// time via `std::nth_element`, estimates the block tail bit-error rate
/// $\hat{P}_e = \frac{1}{N} \sum_{k=1}^{K} \frac{1}{1 + e^{|L_k|}}$, and applies
/// a damped log-ratio step $L_{\text{clip}}' = \operatorname{clip}\bigl(L_{\text{clip}}
/// + 0.1 \ln(\hat{P}_e / 10^{-3}),\; 0.25,\; \ln 999\bigr)$.
double adapt_search_clip(double previous, const std::vector<double>& posteriors) {
    if (posteriors.empty() || !std::isfinite(previous)) {
        throw std::invalid_argument("Adaptive clipping needs previous-block payload beliefs");
    }
    std::vector<double> weakest;
    weakest.reserve(posteriors.size());
    for (double value : posteriors) {
        if (std::isnan(value)) {
            throw std::invalid_argument("NaN posterior in adaptive clipping");
        }
        weakest.push_back(std::abs(value));
    }
    const std::size_t retained = std::min<std::size_t>(50, weakest.size());
    if (retained < weakest.size()) {
        std::nth_element(weakest.begin(), weakest.begin() + retained, weakest.end());
        weakest.resize(retained);
    }
    double estimated_errors = 0.0;
    for (double magnitude : weakest) {
        const double probability = std::exp(-magnitude);
        estimated_errors += probability / (1.0 + probability);
    }
    // Match the previous study's target-error update. MU reception pools the
    // independently coded users' payload beliefs within the preceding block.
    const double estimate = std::max(estimated_errors / posteriors.size(), std::numeric_limits<double>::min());
    return std::clamp(previous + 0.1 * std::log(estimate / 1e-3), 0.25, std::log(999.0));
}

// ============================================================================
// Per-Subcarrier Detector Setup, Method 1 (Gram-Domain Unbiased Cholesky LMMSE),
// and Gauge-Rotated QR Setup for Lazy 2-D PAM Young-Tableau Enumeration
// ============================================================================

/// @brief Validate dimensions/options and precompute all immutable per-subcarrier
///        operators required by `method` across all data REs on this tone.
///
/// #### Key Per-Subcarrier Factorizations
/// - **Separable 1-D PAM Bit Tables (`LMMSE`, `EP`):** Splits the $Q_m$ symbol bit
///   positions into even I-axis indices `inphase_bit_positions_` and odd Q-axis
///   indices `quadrature_bit_positions_`, caching each 1-D PAM level's Gray bits.
/// - **Method 1 — Gram-Domain Unbiased Cholesky `LMMSE`:**
///   By the matrix push-through identity,
///   $$\mathbf{W}_{\text{MMSE}} = \mathbf{H}^H\!\left(\mathbf{H}\mathbf{H}^H + \sigma^2 \mathbf{I}_M\right)^{-1}
///     = \left(\mathbf{I}_U + \mathbf{G}\right)^{-1} \frac{1}{\sigma^2}\mathbf{H}^H
///     = \mathbf{C}\,\frac{1}{\sigma^2}\mathbf{H}^H, \qquad
///     \mathbf{G} = \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{H}.$$
///   Factoring $\mathbf{P} = \mathbf{I}_U + \mathbf{G} = \mathbf{L}\mathbf{L}^H$ and
///   inverting $\mathbf{L}^{-1}$ in $\frac{1}{3} U^3$ complex MACs avoids forming
///   both the $M \times M$ antenna covariance and the $U \times M$ filter matrix.
///   From $C_{uu} = \|(\mathbf{L}^{-1})_{:,u}\|_2^2 \in (0, 1]$:
///     - Unbiased desired-signal gain: $\gamma_u = (\mathbf{C}\mathbf{G})_{uu} = 1 - C_{uu}$,
///       switching to the direct sum $\operatorname{Re}\sum_{j=0}^{U-1} C_{uj} G_{ju}$
///       whenever $C_{uu} > 0.5$ to prevent mantissa cancellation in deep fades.
///     - Unbiased post-equalization SINR & effective noise-plus-interference variance:
///       $$\operatorname{SINR}_u = \frac{\gamma_u}{C_{uu}} = \frac{1}{C_{uu}} - 1, \qquad
///         \nu_u = \frac{C_{uu}}{\gamma_u} = \operatorname{SINR}_u^{-1}.$$
/// - **Precomputed Tone Quadratic Table (`Exact APP`, `Exhaustive max-log`):**
///   Evaluates `hypothesis_energy_[n]` $= \mathbf{s}_n^H \mathbf{G} \mathbf{s}_n
///   = \frac{1}{\sigma^2}\mathbf{s}_n^H \mathbf{G}_{\text{raw}} \mathbf{s}_n$ and
///   base-$|\mathcal{Q}|$ digit labels `hypothesis_labels_` once per tone for all
///   $|\mathcal{Q}|^U$ joint symbol vectors.
/// - **Lazy 2-D PAM Young-Tableau Schnorr-Euchner Setup (`K-best`, `DARE`, `NKR`):**
///   Materializes $\mathbf{Q}^H \in \mathbb{C}^{U \times M}$ from `prepare_qr` and
///   applies the diagonal unit-phase gauge rotation $\phi_k = R_{kk}^* / |R_{kk}|$
///   to row $k$ of $\mathbf{R}$ and $\mathbf{Q}^H$. Because $R_{kk} = |R_{kk}| \ge 0$
///   is now real and non-negative, the tree-level Euclidean branch increment
///   $$|\tilde{z}_k - R_{kk} s_k|^2
///     = \bigl(\operatorname{Re}\tilde{z}_k - R_{kk} s_{k,I}\bigr)^2
///       + \bigl(\operatorname{Im}\tilde{z}_k - R_{kk} s_{k,Q}\bigr)^2$$
///   decomposes into the sum of two independent 1-D squared-distance sequences.
///   Sorting the $\sqrt{|\mathcal{Q}|}$ 1-D PAM levels along I and Q defines an
///   implicit $\sqrt{|\mathcal{Q}|} \times \sqrt{|\mathcal{Q}|}$ **Young tableau**
///   (monotone along rows and columns), allowing `mimo_search` to enumerate 2-D QAM
///   children lazily in exact Schnorr-Euchner ascending order without evaluating
///   or sorting all $|\mathcal{Q}|$ complex constellation points.
Detector::Detector(Method method, Matrix channel, double noise, Constellation qam,
                   DetectorOptions options, const ToneShared* shared)
    : method_(method), channel_(std::move(channel)), noise_variance_(noise),
      constellation_(std::move(qam)), options_(options) {
    // 1. Validate dimensions (1 <= U <= 64, M >= U), positive noise variance,
    //    TS 38.211 square-QAM geometry, and algorithm hyperparameter bounds.
    if (channel_.columns < 1 || channel_.columns > 64 || channel_.rows < channel_.columns
        || !(noise > 0.0) || !std::isfinite(noise)) throw std::invalid_argument("Invalid MIMO channel or noise variance");
    for (Complex value : channel_.values) {
        if (!finite(value)) {
            throw std::invalid_argument("Nonfinite channel coefficient");
        }
    }
    if ((constellation_.bits_per_symbol != 2 && constellation_.bits_per_symbol != 4
         && constellation_.bits_per_symbol != 6 && constellation_.bits_per_symbol != 8)
        || constellation_.symbols.size() != (std::size_t{1} << constellation_.bits_per_symbol)
        || constellation_.axis_levels.size() * constellation_.axis_levels.size() != constellation_.symbols.size()
        || constellation_.axis_labels.size() != constellation_.symbols.size()) {
        throw std::invalid_argument("Invalid NR constellation geometry");
    }
    if (options.ep_iterations < 1 || !(options.ep_damping > 0.0 && options.ep_damping <= 1.0)
        || options.linear_iterations < 1 || options.oamp_iterations < 1
        || options.candidate_limit == 0 || !(options.llr_clip > 0.0) || !std::isfinite(options.llr_clip)
        || !(options.reliability_threshold >= 0.0) || !std::isfinite(options.reliability_threshold)
        || options.list_width < 1 || options.list_width > 64 || options.search_budget == 0
        || !(options.search_llr_clip > 0.0)) throw std::invalid_argument("Invalid detector options");
    if (!std::isfinite(options.ep_variance_floor) || options.ep_variance_floor < 0.0)
        throw std::invalid_argument("EP variance floor must be finite and nonnegative");
    if (method == Method::dare && options.list_width > 16) {
        throw std::invalid_argument("DARE width exceeds sixteen");
    }
    if ((method == Method::coil && channel_.columns < 2)
        || (method == Method::coil_exact_pair && channel_.columns != 2)) throw std::invalid_argument("Invalid COIL layer count");
    const bool exhaustive_method = method == Method::exact_app || method == Method::exhaustive_maxlog;
    if (exhaustive_method && candidate_count(constellation_.symbols.size(), channel_.columns, options.candidate_limit) == 0) {
        throw std::invalid_argument("Full APP exceeds the candidate limit");
    }

    // 2. Quantize streaming tile input H and noise variance when a reduced-precision
    //    hardware datapath is requested (zero change on default `NumericPrecision::fp64`).
    const NumericPrecision prec = options_.precision;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    if (!exact_fp64) {
        for (Complex& val : channel_.values) {
            val = quantize_sram_complex(val, prec);
        }
        noise_variance_ = std::max(quantize_core_scalar(noise_variance_, prec),
                                   minimum_reduced_pivot(prec));
        noise = noise_variance_;
    }

    // 3. Precompute separable 1-D PAM Gray bit tables for LMMSE and uniform-prior EP.
    //    In 3GPP TS 38.211 square QAM, even bit positions (0, 2, ...) modulate the
    //    I-axis PAM level and odd bit positions (1, 3, ...) modulate the Q-axis PAM level.
    if (method == Method::lmmse || method == Method::expectation_propagation) {
        const std::size_t side = constellation_.axis_levels.size();
        const int qm_bits = constellation_.bits_per_symbol;
        for (int b = 0; b < qm_bits; ++b) {
            if (b % 2 == 0) {
                inphase_bit_positions_.push_back(b);
            } else {
                quadrature_bit_positions_.push_back(b);
            }
        }
        const std::size_t bits_per_axis = inphase_bit_positions_.size();
        inphase_bit_values_.resize(side * bits_per_axis);
        quadrature_bit_values_.resize(side * bits_per_axis);
        for (std::size_t idx = 0; idx < side; ++idx) {
            // Slice along q = 0 (`idx * side`) to read I-axis bits and along i = 0 (`idx`) for Q-axis bits.
            const auto label_inphase = constellation_.axis_labels[idx * side];
            const auto label_quadrature = constellation_.axis_labels[idx];
            for (std::size_t bit_idx = 0; bit_idx < bits_per_axis; ++bit_idx) {
                inphase_bit_values_[idx * bits_per_axis + bit_idx] =
                    constellation_.bit(label_inphase, inphase_bit_positions_[bit_idx]);
                quadrature_bit_values_[idx * bits_per_axis + bit_idx] =
                    constellation_.bit(label_quadrature, quadrature_bit_positions_[bit_idx]);
            }
        }
    }

    // 4. Dispatch per-tone preparation by detector family.
    const bool coil = uses_coil_tree(method);
    const bool discrete = uses_discrete_priors(method);
    const bool sic = method == Method::ordered_mmse_sic;
    // Reduced-precision K-best uses the single-pass SQRD engine and quantized tree
    // arithmetic of the other tree detectors (`kbest_reduced`), not the FP64 path below.
    const bool reduced_kbest = method == Method::k_best && options.kbest_sqrd && !exact_fp64;
    const bool advanced = is_advanced(method) || reduced_kbest;
    const bool qr_search = !discrete && !coil && method != Method::lmmse && !sic && !advanced;
    if (advanced) {
        // Delegate per-tone preprocessing for SUMIS (Method 8), STS-SD (Method 9),
        // LFSD (Method 10), FlexCore (Method 11), CG/GS-LMMSE, OAMP, and AMP.
        advanced_ = prepare_advanced(method, channel_, noise, constellation_, options,
                                     shared && shared->gram.rows ? &shared->gram : nullptr,
                                     shared ? shared->sqrd : nullptr);
    } else if (!qr_search) {
        // Form noise-normalized Hermitian Gram matrix G = (H^H H) / sigma^2,
        // reusing `shared->gram` (G_raw = H^H H) when supplied by the caller.
        if (sic || coil) channel_hermitian_ = hermitian(channel_);
        if (exact_fp64) {
            gram_ = (shared && shared->gram.rows) ? shared->gram : hermitian_gram(channel_);
            const double inv_noise = 1.0 / noise;
            for (Complex& value : gram_.values) {
                value *= inv_noise;
            }
        } else {
            // Accumulate G_raw = H^H H in core precision, quantize G_raw into on-chip
            // factor SRAM (FP16 in `fp16_mixed`), then scale by 1/sigma^2 in core registers.
            raw_gram_ = Matrix(channel_.columns, channel_.columns);
            for (std::size_t ant = 0; ant < channel_.rows; ++ant) {
                const Complex* h_row = &channel_.values[ant * channel_.columns];
                for (std::size_t r = 0; r < channel_.columns; ++r) {
                    const Complex conj_hr = std::conj(h_row[r]);
                    for (std::size_t c = 0; c <= r; ++c) {
                        raw_gram_(r, c) = quantize_core_complex(
                            raw_gram_(r, c) + quantize_core_complex(conj_hr * h_row[c], prec), prec);
                    }
                }
            }
            // In `LMMSE`, setup computes Cholesky L in FP32 core registers and stores L in FP16
            // factor SRAM; in `EP`, G_raw itself is stored in FP16 factor SRAM across the slot.
            const bool store_gram_in_sram = (method != Method::lmmse);
            for (std::size_t r = 0; r < channel_.columns; ++r) {
                raw_gram_(r, r) = store_gram_in_sram
                    ? quantize_sram_scalar(raw_gram_(r, r).real(), prec)
                    : quantize_core_scalar(raw_gram_(r, r).real(), prec);
                for (std::size_t c = 0; c < r; ++c) {
                    raw_gram_(r, c) = store_gram_in_sram
                        ? quantize_sram_complex(raw_gram_(r, c), prec)
                        : quantize_core_complex(raw_gram_(r, c), prec);
                    raw_gram_(c, r) = std::conj(raw_gram_(r, c));
                }
            }
            gram_ = raw_gram_;
            const double inv_noise = quantize_core_scalar(1.0 / noise_variance_, prec);
            for (Complex& value : gram_.values) {
                value = quantize_core_complex(value * inv_noise, prec);
            }
        }
    }
    if (coil || sic) {
        // Full U x U Gaussian posterior covariance C = (I_U + G)^{-1} for COIL and SIC ordering.
        Matrix precision = gram_;
        for (std::size_t layer = 0; layer < channel_.columns; ++layer) {
            precision(layer, layer) += 1.0;
        }
        gaussian_covariance_ = inverse_positive_definite(precision);
    }
    if (discrete) {
        if (exhaustive_method) {
            // Precompute s_n^H G s_n = (1 / sigma^2) s_n^H G_raw s_n and base-|Q| digit labels
            // across all |Q|^U joint hypotheses n, exploiting Hermitian symmetry of G:
            //   s^H G s = sum_i G_{ii} |s_i|^2 + 2 sum_{i > j} Re(s_i^* G_{ij} s_j).
            const auto alphabet = constellation_.symbols.size();
            const auto layers = channel_.columns;
            const auto count = candidate_count(alphabet, layers, options.candidate_limit);
            hypothesis_energy_.resize(count);
            hypothesis_labels_.resize(count * layers);
            for (std::size_t n = 0; n < count; ++n) {
                auto index = n;
                auto* labels = hypothesis_labels_.data() + n * layers;
                for (std::size_t u = 0; u < layers; ++u) {
                    labels[u] = static_cast<std::uint8_t>(index % alphabet);
                    index /= alphabet;
                }
                double energy = 0.0;
                for (std::size_t i = 0; i < layers; ++i) {
                    const auto si = std::conj(constellation_.symbols[labels[i]]);
                    energy += gram_(i,i).real() * std::norm(si);
                    for (std::size_t j = 0; j < i; ++j)
                        energy += 2.0 * std::real(si * gram_(i,j) * constellation_.symbols[labels[j]]);
                }
                hypothesis_energy_[n] = energy;
            }
        }
        // Cache exact uniform-prior constellation mean and variance (0 and 1 for TS 38.211 QAM).
        for (Complex symbol : constellation_.symbols)
            uniform_symbol_mean_ += symbol / static_cast<double>(constellation_.symbols.size());
        uniform_symbol_variance_ = 0.0;
        for (Complex symbol : constellation_.symbols)
            uniform_symbol_variance_ += std::norm(symbol - uniform_symbol_mean_) / constellation_.symbols.size();
    }
    if (coil || qr_search)
        packed_symbols_ = pack_complex(constellation_.symbols);
    if (coil) {
        packed_covariance_ = pack_complex(gaussian_covariance_.values);
    }
    if (method == Method::lmmse) {
        // Method 1 — Gram-domain unbiased Cholesky LMMSE setup in (1/3) U^3 complex MACs:
        //   1. Factor P = I_U + G = L L^H once per subcarrier (`lmmse_lower_`).
        //   2. Invert L -> L^{-1} by forward triangular substitution without forming
        //      the full dense inverse C = L^{-H} L^{-1} unless a deep-fade row requires it.
        //   3. Extract diagonal posterior covariance C_{uu} = sum_{k=u}^{U-1} |(L^{-1})_{k,u}|^2,
        //      unbiased layer gain gamma_u = 1 - C_{uu} (or Re sum_j C_{uj} G_{ju} if C_{uu} > 0.5),
        //      and unbiased post-equalization error variance nu_u = C_{uu} / gamma_u = (1/C_{uu} - 1)^{-1}.
        const std::size_t layer_count = channel_.columns;
        Matrix precision = gram_;
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            precision(layer, layer) += 1.0;
        }
        if (exact_fp64) {
            lmmse_lower_ = cholesky_factor(precision);
        } else {
            lmmse_lower_ = Matrix(layer_count, layer_count);
            const double min_piv_sq = minimum_reduced_pivot(prec) * minimum_reduced_pivot(prec);
            for (std::size_t row = 0; row < layer_count; ++row) {
                for (std::size_t col = 0; col <= row; ++col) {
                    Complex value = quantize_core_complex(
                        0.5 * (precision(row, col) + std::conj(precision(col, row))), prec);
                    for (std::size_t inner = 0; inner < col; ++inner) {
                        value = quantize_core_complex(
                            value - quantize_core_complex(lmmse_lower_(row, inner) * std::conj(lmmse_lower_(col, inner)), prec), prec);
                    }
                    if (row == col) {
                        const double piv_re = (!std::isfinite(value.real()) || value.real() <= min_piv_sq) ? min_piv_sq : value.real();
                        lmmse_lower_(row, col) = quantize_core_scalar(std::sqrt(piv_re), prec);
                    } else {
                        const double d = std::max(lmmse_lower_(col, col).real(), minimum_reduced_pivot(prec));
                        lmmse_lower_(row, col) = quantize_core_complex(value / d, prec);
                    }
                }
            }
        }
        Matrix lower_inv(layer_count, layer_count);
        std::vector<double> inv_diag(layer_count);
        for (std::size_t i = 0; i < layer_count; ++i) {
            const double d = exact_fp64 ? lmmse_lower_(i, i).real()
                                        : std::max(lmmse_lower_(i, i).real(), minimum_reduced_pivot(prec));
            inv_diag[i] = exact_fp64 ? (1.0 / d) : quantize_core_scalar(1.0 / d, prec);
        }
        for (std::size_t col = 0; col < layer_count; ++col) {
            lower_inv(col, col) = inv_diag[col];
            for (std::size_t row = col + 1; row < layer_count; ++row) {
                Complex sum{};
                for (std::size_t k = col; k < row; ++k) {
                    sum = exact_fp64
                        ? (sum + lmmse_lower_(row, k) * lower_inv(k, col))
                        : quantize_core_complex(sum + quantize_core_complex(lmmse_lower_(row, k) * lower_inv(k, col), prec), prec);
                }
                lower_inv(row, col) = exact_fp64 ? (-sum * inv_diag[row])
                                                 : quantize_core_complex(-sum * inv_diag[row], prec);
            }
        }
        if (!exact_fp64) {
            for (Complex& val : lmmse_lower_.values) {
                val = quantize_sram_complex(val, prec);
            }
        }
        lmmse_inv_gain_.resize(layer_count);
        linear_variance_.resize(layer_count);
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            double c_ii = 0.0;
            for (std::size_t k = layer; k < layer_count; ++k) {
                c_ii += std::norm(lower_inv(k, layer));
            }
            double gain = 1.0 - c_ii;
            if (c_ii > 0.5) {
                // Cancellation-safe fallback: evaluate gamma_u = Re sum_j C_{uj} G_{ju}
                // directly from columns of L^{-1} when C_{uu} > 0.5 (SINR_u < 0 dB).
                Complex direct_gain = 0.0;
                for (std::size_t other = 0; other < layer_count; ++other) {
                    Complex cov_entry = 0.0;
                    const std::size_t start = std::max(layer, other);
                    for (std::size_t k = start; k < layer_count; ++k) {
                        cov_entry += std::conj(lower_inv(k, layer)) * lower_inv(k, other);
                    }
                    direct_gain += cov_entry * gram_(other, layer);
                }
                gain = direct_gain.real();
            }
            if (gain > 0.0 && std::isfinite(gain)) {
                lmmse_inv_gain_[layer] = 1.0 / gain;
                linear_variance_[layer] = c_ii / gain;
            } else {
                // Degenerate zero-gain column: emit 0.0 neutral LLRs on this layer.
                lmmse_inv_gain_[layer] = 0.0;
                linear_variance_[layer] = infinity;
            }
        }
    }
    if (qr_search) {
        // FP64 K-best in SQRD column order: only the order is taken from the shared
        // factorization, so the Householder path below is the same in both modes. The
        // second factorization costs host time only; its factors equal the SQRD factors
        // up to rounding, and keeping it leaves the published records bit-exact.
        if (method == Method::k_best && options.kbest_sqrd) {
            kbest_layer_ = sorted_layer_order((shared && shared->sqrd) ? *shared->sqrd : *make_sorted_qr(channel_));
            const Matrix natural = channel_;
            for (std::size_t level = 0; level < natural.columns; ++level) {
                for (std::size_t row = 0; row < natural.rows; ++row) {
                    channel_(row, level) = natural(row, kbest_layer_[level]);
                }
            }
        }
        // Orthogonalize H (or [H^T, sqrt(sigma^2) I_U]^T for DARE) via Householder QR.
        prepare_qr(channel_, method == Method::dare ? noise : 0.0, qr_vectors_, qr_upper_, prec);
        // Materialize explicit U x M projection matrix Q^H from the Householder
        // reflectors once per tone (backward accumulation col = U-1 .. 0 onto [I_U; 0])
        // and apply diagonal unit-phase gauge rotation `phase_rot = conj(R_kk) / |R_kk|`
        // so every pivot R_kk is real nonnegative, enabling lazy 2-D PAM Young-tableau
        // Schnorr-Euchner child expansion in `mimo_search` (`K-best` / sphere).
        const std::size_t total_rows = qr_vectors_.columns;
        const std::size_t antenna_count = channel_.rows;
        const std::size_t layer_count = channel_.columns;
        Matrix q_cols(layer_count, total_rows);
        for (std::size_t k = 0; k < layer_count; ++k) {
            q_cols(k, k) = 1.0;
        }
        for (std::size_t col = layer_count; col-- > 0;) {
            const Complex* refl_col = &qr_vectors_.values[col * total_rows];
            for (std::size_t target = col; target < layer_count; ++target) {
                Complex* q_col = &q_cols.values[target * total_rows];
                Complex projection = 0.0;
                for (std::size_t r = col; r < total_rows; ++r) {
                    projection = exact_fp64
                        ? (projection + std::conj(refl_col[r]) * q_col[r])
                        : quantize_core_complex(projection + quantize_core_complex(std::conj(refl_col[r]) * q_col[r], prec), prec);
                }
                for (std::size_t r = col; r < total_rows; ++r) {
                    q_col[r] = exact_fp64
                        ? (q_col[r] - 2.0 * refl_col[r] * projection)
                        : quantize_core_complex(q_col[r] - quantize_core_complex(2.0 * refl_col[r] * projection, prec), prec);
                }
            }
        }
        qr_qh_ = Matrix(layer_count, antenna_count);
        for (std::size_t k = 0; k < layer_count; ++k) {
            const Complex diag = qr_upper_(k, k);
            const double mag = std::abs(diag);
            const Complex phase_rot = mag > 0.0 ? (std::conj(diag) / mag) : Complex{1.0, 0.0};
            if (mag > 0.0) {
                qr_upper_(k, k) = mag;
                for (std::size_t c = k + 1; c < layer_count; ++c) {
                    qr_upper_(k, c) *= phase_rot;
                }
            }
            // Store only the top M receive-antenna columns of Q^H (the bottom U
            // Tikhonov augmentation rows multiply implicit zeros on y in C^M).
            const Complex* q_col = &q_cols.values[k * total_rows];
            Complex* qh_row = &qr_qh_.values[k * antenna_count];
            for (std::size_t ant = 0; ant < antenna_count; ++ant) {
                qh_row[ant] = phase_rot * std::conj(q_col[ant]);
            }
        }
        qr_vectors_ = {};
        if (!exact_fp64) {
            // Quantize stored Q^H and upper-triangular R into half-PRB factor SRAM.
            for (Complex& val : qr_qh_.values) {
                val = quantize_sram_complex(val, prec);
            }
            for (std::size_t r = 0; r < layer_count; ++r) {
                qr_upper_(r, r) = std::max(quantize_sram_scalar(qr_upper_(r, r).real(), prec),
                                           minimum_reduced_pivot(prec));
                for (std::size_t c = r + 1; c < layer_count; ++c) {
                    qr_upper_(r, c) = quantize_sram_complex(qr_upper_(r, c), prec);
                }
            }
        }
        packed_upper_ = pack_complex(qr_upper_.values);
    }
    if (sic)
        prepare_ordered_sic();
    // Release setup-only intermediates no longer needed during per-RE detection.
    if (sic) {
        channel_hermitian_ = {};
        gaussian_covariance_ = {};
    }
    if (!discrete)
        gram_ = {};
}

// ============================================================================
// Ordered MMSE-SIC: Greedy Minimum-Variance Ordering & Schur Downdating
// ============================================================================

/// @brief Precompute all $U$ V-BLAST Ordered MMSE-SIC stage filters and unbiased
///        post-SINR variances from a single initial $U \times U$ posterior covariance.
///
/// At each stage, selects the remaining active layer $u^\star \in \mathcal{A}$ with
/// smallest Gaussian MMSE error variance $C_{u^\star u^\star}$ (highest post-detection
/// SINR), forms its unbiased filter row $\mathbf{w}_{u^\star}^H = \gamma_{u^\star}^{-1}
/// \sigma^{-2} \mathbf{C}_{u^\star, \mathcal{A}} \mathbf{H}_{:,\mathcal{A}}^H$ using the
/// cancellation-safe inner product $\gamma_{u^\star} = (\text{raw filter}) \cdot \mathbf{h}_{u^\star}$,
/// and removes $u^\star$ from the active covariance via the rank-1 Schur complement
/// $C_{rc} \leftarrow C_{rc} - C_{r u^\star} C_{u^\star c} / C_{u^\star u^\star}$ for $r, c \in \mathcal{A} \setminus \{u^\star\}$.
/// Original transmitted layer indices are preserved so bit outputs never permute FEC codewords.
void Detector::prepare_ordered_sic() {
    const auto layers = channel_.columns;
    auto covariance = std::move(gaussian_covariance_);
    linear_filter_ = Matrix(layers, channel_.rows);
    linear_variance_.assign(layers, infinity);
    std::vector<std::size_t> active(layers);
    std::iota(active.begin(), active.end(), 0);
    while (!active.empty()) {
        const auto best = std::min_element(active.begin(), active.end(), [&](auto a, auto b) {
            return covariance(a, a).real() < covariance(b, b).real();
        });
        const auto layer = *best;
        const double variance = covariance(layer, layer).real();
        if (!(variance > 0) || !std::isfinite(variance))
            throw std::runtime_error("Invalid ordered-SIC posterior variance");
        sic_order_.push_back(layer);

        Complex gain = 0;
        for (std::size_t antenna = 0; antenna < channel_.rows; ++antenna) {
            Complex coefficient = 0;
            for (auto other : active)
                coefficient += covariance(layer, other) * channel_hermitian_(other, antenna);
            linear_filter_(layer, antenna) = coefficient / noise_variance_;
            gain += linear_filter_(layer, antenna) * channel_(antenna, layer);
        }
        // Compute the gain directly rather than 1 - variance: subtracting a
        // posterior variance near unity loses precision for deeply faded streams.
        if (gain.real() > 0) {
            linear_variance_[layer] = variance / gain.real();
            for (std::size_t antenna = 0; antenna < channel_.rows; ++antenna)
                linear_filter_(layer, antenna) /= gain;
        }
        active.erase(best);
        // Condition remaining Gaussian streams on exact knowledge of `layer` (Schur complement).
        for (auto row : active)
            for (auto column : active)
                covariance(row, column) -= covariance(row, layer) * covariance(layer, column) / variance;
    }
}

// ============================================================================
// Exhaustive Bayesian BICM Benchmark (`Exact APP` & `Exhaustive Max-Log`)
// ============================================================================

/// @brief Exact joint $U$-layer Bayesian a-posteriori probability (`Exact APP`)
///        and joint ML counter-hypothesis (`Exhaustive max-log`) reference detector.
///
/// #### Sufficient-Statistic Decomposition & Dual-Origin Shift Stabilization
/// Expanding the scaled log-posterior of joint hypothesis $\mathbf{s}_n \in \mathcal{Q}^U$
/// and dropping the $\mathbf{s}$-independent constant $-\|\mathbf{y}\|_2^2 / \sigma^2$:
/// $$\Lambda(\mathbf{s}_n)
///   = \ln P_0(\mathbf{s}_n) - \frac{\|\mathbf{y} - \mathbf{H}\mathbf{s}_n\|_2^2}{\sigma^2} + \frac{\|\mathbf{y}\|_2^2}{\sigma^2}
///   = \sum_{u=0}^{U-1} \Bigl[\ln P_0(s_{n,u}) + 2\operatorname{Re}\!\left(s_{n,u}^* z_u\right)\Bigr]
///     - \underbrace{\mathbf{s}_n^H \mathbf{G} \mathbf{s}_n}_{\text{hypothesis\_energy\_}[n]},$$
/// where $\mathbf{z} = \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{y}$ (`matched`).
/// - **Pass 1:** Computes the $U \times |\mathcal{Q}|$ linear score table `linear[u][a]`
///   in $O(U |\mathcal{Q}|)$, then evaluates every joint score `scores[n]` using only
///   $U$ table lookups/additions (zero multiplications or integer divisions per hypothesis),
///   tracking both the global MAP peak $\Lambda_{\max}$ (`peak`) and each layer-symbol
///   bin maximum $\Lambda_{u,a}^{\max}$ (`peaks[u][a]`).
/// - **Pass 2 (`Exact APP`):** Accumulates marginal symbol masses using a **dual-origin
///   shift**: bins within $500$ nats of $\Lambda_{\max}$ reuse the single per-hypothesis
///   exponential $\exp(\Lambda(\mathbf{s}_n) - \Lambda_{\max})$, whereas deeply unlikely
///   counter-hypothesis bins ($\Lambda_{u,a}^{\max} < \Lambda_{\max} - 500$) shift
///   relative to their own local peak $\Lambda_{u,a}^{\max}$ so high-SNR bit LLRs never
///   underflow to $\ln 0 = -\infty$ in IEEE-754 double precision ($\exp(-745) = 0$).
Detection Detector::exhaustive(const std::vector<Complex>& matched, const LogWeights& priors) const {
    const auto layers = matched.size(), alphabet = constellation_.symbols.size();
    const bool maxlog = method_ == Method::exhaustive_maxlog;
    LogWeights linear = priors, peaks(layers, std::vector<double>(alphabet, -infinity));
    for (std::size_t u = 0; u < layers; ++u)
        for (std::size_t a = 0; a < alphabet; ++a)
            linear[u][a] += 2.0 * std::real(std::conj(constellation_.symbols[a]) * matched[u]);
    std::vector<double> scores(hypothesis_energy_.size());
    double peak = -infinity;
    for (std::size_t n = 0; n < scores.size(); ++n) {
        const auto* labels = hypothesis_labels_.data() + n * layers;
        double value = -hypothesis_energy_[n];
        for (std::size_t u = 0; u < layers; ++u) value += linear[u][labels[u]];
        scores[n] = value;
        peak = std::max(peak, value);
        for (std::size_t u = 0; u < layers; ++u)
            peaks[u][labels[u]] = std::max(peaks[u][labels[u]], value);
    }
    Detection result;
    if (!maxlog) {
        LogWeights sums(layers, std::vector<double>(alphabet));
        double total_mass = 0.0;
        for (std::size_t n = 0; n < scores.size(); ++n) {
            const auto* labels = hypothesis_labels_.data() + n * layers;
            const double mass = std::exp(scores[n] - peak);
            total_mass += mass;
            for (std::size_t u = 0; u < layers; ++u) {
                const double bin_peak = peaks[u][labels[u]];
                // Local-origin shift keeps rare high-SNR bit counter-hypotheses
                // numerically observable when `exp(scores[n] - peak)` would underflow.
                sums[u][labels[u]] += bin_peak < peak - 500.0
                    ? std::exp(scores[n] - bin_peak) : mass;
            }
        }
        result.log_partition = peak + std::log(total_mass);
        for (std::size_t u = 0; u < layers; ++u) {
            for (std::size_t a = 0; a < alphabet; ++a) {
                const double origin = peaks[u][a] < peak - 500.0 ? peaks[u][a] : peak;
                peaks[u][a] = origin + std::log(sums[u][a]);
            }
        }
    }
    result.llrs = bit_logits(peaks, constellation_, maxlog);
    result.selected_layers = layers;
    result.candidate_vectors = scores.size();
    return result;
}

// ============================================================================
// Ordered MMSE-SIC Per-RE Cancellation & Genie Feedback Diagnostic
// ============================================================================

/// @brief Execute sequential V-BLAST Ordered MMSE-SIC along `sic_order_`.
///
/// At each stage $u$, projects the current antenna residual $\mathbf{r}$ onto the
/// precomputed unbiased MMSE row $\mathbf{w}_u^H$, evaluates max-log bit metrics
/// from $-|\hat{s}_u - s_a|^2 / \nu_u$, and subtracts $\mathbf{h}_u \tilde{s}_u$
/// from $\mathbf{r}$ using either the hard ML slice (`known_feedback == nullptr`,
/// subject to decision-error propagation) or genie truth (`known_feedback != nullptr`).
Detection Detector::ordered_sic(const std::vector<Complex>& received,
                                const std::vector<Complex>* known_feedback) const {
    auto residual = received;
    const auto& symbols = constellation_.symbols;
    LogWeights weights(channel_.columns, std::vector<double>(symbols.size()));
    for (const auto layer : sic_order_) {
        Complex estimate = 0;
        for (std::size_t antenna = 0; antenna < residual.size(); ++antenna)
            estimate += linear_filter_(layer, antenna) * residual[antenna];
        auto& scores = weights[layer];
        for (std::size_t label = 0; label < symbols.size(); ++label)
            scores[label] = -std::norm(estimate - symbols[label]) / linear_variance_[layer];
        const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        const Complex feedback = known_feedback ? (*known_feedback)[layer] : symbols[best];
        for (std::size_t antenna = 0; antenna < residual.size(); ++antenna)
            residual[antenna] -= channel_(antenna, layer) * feedback;
    }
    Detection result;
    result.llrs = bit_logits(weights, constellation_, true);
    return result;
}

/// @brief Validated public entry point for genie-cancelled Ordered MMSE-SIC diagnostics.
Detection Detector::diagnose_sic_feedback(const std::vector<Complex>& received,
                                         const std::vector<Complex>& transmitted) const {
    if (method_ != Method::ordered_mmse_sic || received.size() != channel_.rows ||
        transmitted.size() != channel_.columns || !std::all_of(received.begin(), received.end(), finite))
        throw std::invalid_argument("Known-feedback diagnostic requires one valid SIC observation");
    for (auto value : transmitted) {
        if (std::find(constellation_.symbols.begin(), constellation_.symbols.end(), value) == constellation_.symbols.end())
            throw std::invalid_argument("Known feedback must contain transmitted constellation points");
    }
    auto result = ordered_sic(received, &transmitted);
    if (!std::all_of(result.llrs.begin(), result.llrs.end(), [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("Nonfinite known-feedback diagnostic LLR");
    result.uncoded_llrs = result.llrs;
    return result;
}

// ============================================================================
// Per-RE Detection Dispatch, Separable LMMSE, QR Tree-Search Family (Methods 9-12),
// and Soft-List LLR Extraction (`max-log`, `ln sum exp`, `maxstar_lut`)
// ============================================================================

/// @brief Detect one resource element $\mathbf{y} \in \mathbb{C}^M$ with optional
///        a-priori bit LLRs `incoming` ($L_{u,m}^a$, length $U \cdot Q_m$).
///
/// - When `incoming` is empty (or all zeros for single-pass detectors), forwards
///   directly to the zero-prior fast path `process_shared(received, nullptr, nullptr)`.
/// - When `incoming` carries nonzero decoder feedback for a prior-aware Bayesian
///   method (`EP`, `Soft MMSE-PIC`, `Exact APP`, `Exhaustive max-log`, or
///   `Reliability partition`), computes posterior bit logits $L_{u,m}^{\text{post}}$
///   and subtracts clamped incoming priors to return clipped extrinsic LLRs:
///   $$L_{u,m}^{\text{ext}} = \operatorname{clip}\!\Bigl(
///       L_{u,m}^{\text{post}} - \operatorname{clip}(L_{u,m}^a, -1000, +1000),\;
///       -L_{\max},\; +L_{\max}\Bigr).$$
Detection Detector::process(const std::vector<Complex>& received, const std::vector<double>& incoming) const {
    return incoming.empty() ? process_shared(received, nullptr, nullptr) : [&]() {
        if (received.size() != channel_.rows) {
            throw std::invalid_argument("Received vector dimensions differ");
        }
        for (Complex value : received) {
            if (!finite(value)) {
                throw std::invalid_argument("Nonfinite received sample");
            }
        }
        const std::size_t layers = channel_.columns;
        const std::size_t bits = layers * constellation_.bits_per_symbol;
        if (incoming.size() != bits) {
            throw std::invalid_argument("Prior LLR dimensions differ");
        }
        for (double value : incoming) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Nonfinite prior LLR");
            }
        }
        const bool soft_input = uses_discrete_priors(method_);
        if (!soft_input && std::any_of(incoming.begin(), incoming.end(), [](double value) { return value != 0.0; })) {
            throw std::invalid_argument("This legacy detector has no soft-input interface");
        }
        if (!soft_input) return process_shared(received, nullptr, nullptr);
        Detection result;
        // Compute noise-normalized matched filter z = (H^H y) / sigma^2 in O(M U).
        std::vector<Complex> matched = matched_filter(channel_, received);
        const double inv_noise = 1.0 / noise_variance_;
        for (Complex& value : matched) value *= inv_noise;
        const bool uniform = std::all_of(incoming.begin(), incoming.end(), [](double value) { return value == 0.0; });
        LogWeights prior;
        Moments prior_moments;
        if (uniform) {
            if (method_ != Method::expectation_propagation)
                prior.assign(layers, std::vector<double>(constellation_.symbols.size()));
            prior_moments = {std::vector<Complex>(layers, uniform_symbol_mean_),
                             std::vector<double>(layers, uniform_symbol_variance_)};
        } else {
            prior = symbol_priors(incoming, layers, constellation_);
            prior_moments = symbol_moments(prior, constellation_);
        }
        if (method_ == Method::expectation_propagation) {
            result.llrs = expectation_propagation(
                gram_, matched, prior, prior_moments, constellation_, uniform,
                inphase_bit_positions_, quadrature_bit_positions_,
                inphase_bit_values_, quadrature_bit_values_, options_, result);
        } else if (method_ == Method::soft_mmse_pic) {
            result.llrs = bit_logits(discrete_weights(initial_cavity(gram_, matched, prior_moments), prior, constellation_),
                                     constellation_);
        } else if (method_ == Method::exact_app || method_ == Method::exhaustive_maxlog) {
            result = exhaustive(matched, prior);
        } else {
            // Reliability Partition: score per-layer confidence as min_m |LLR_{u,m}|
            // after an initial Gaussian-cavity pass, then refine up to `joint_layers`
            // least-confident layers (< `reliability_threshold`) via Woodbury `group_app`.
            const Cavity cavity = initial_cavity(gram_, matched, prior_moments);
            const LogWeights posterior = discrete_weights(cavity, prior, constellation_);
            result.llrs = bit_logits(posterior, constellation_);
            std::vector<std::size_t> selected(layers);
            std::iota(selected.begin(), selected.end(), 0);
            std::vector<double> confidence(layers, infinity);
            for (std::size_t layer = 0; layer < layers; ++layer)
                for (int bit = 0; bit < constellation_.bits_per_symbol; ++bit)
                    confidence[layer] = std::min(confidence[layer], std::abs(result.llrs[layer * constellation_.bits_per_symbol + bit]));
            std::stable_sort(selected.begin(), selected.end(), [&](std::size_t first, std::size_t second) { return confidence[first] < confidence[second]; });
            selected.erase(std::remove_if(selected.begin(), selected.end(), [&](std::size_t layer) { return confidence[layer] >= options_.reliability_threshold; }), selected.end());
            if (selected.size() > options_.joint_layers) selected.resize(options_.joint_layers);
            while (!selected.empty() && candidate_count(constellation_.symbols.size(), selected.size(), options_.candidate_limit) == 0)
                selected.pop_back();
            if (!selected.empty()) {
                const Moments nuisance = selected.size() == layers ? Moments{} : symbol_moments(posterior, constellation_);
                const auto group = group_app(gram_, matched, prior, selected, nuisance, constellation_, options_, result);
                for (std::size_t position = 0; position < selected.size(); ++position)
                    for (int bit = 0; bit < constellation_.bits_per_symbol; ++bit)
                        result.llrs[selected[position] * constellation_.bits_per_symbol + bit] = group[position * constellation_.bits_per_symbol + bit];
            }
        }
        // Convert posterior logits to extrinsic LLRs and enforce [-llr_clip, +llr_clip].
        for (std::size_t bit = 0; bit < bits; ++bit) {
            result.llrs[bit] = std::clamp(result.llrs[bit] - std::clamp(incoming[bit], -1000.0, 1000.0), -options_.llr_clip, options_.llr_clip);
        }
        if (!options_.skip_uncoded_copy && result.uncoded_llrs.empty()) result.uncoded_llrs = result.llrs;
        for (double value : result.llrs)
            if (!std::isfinite(value)) throw std::runtime_error("Detector produced a nonfinite LLR");
        return result;
    }();
}

/// @brief Zero-prior single-pass per-RE detection entry point supporting shared
///        per-RE front-end projections (`precomputed_matched` $= \mathbf{H}^H\mathbf{y}$,
///        `precomputed_sqrd_z` $= \mathbf{Q}^H\mathbf{y}$).
///
/// #### Summary of Dispatched Single-Pass Detector Paths
/// - **Method 5 (`expectation_propagation`):** Uniform-prior damped Gaussian-site EP
///   with $\frac{1}{2} U^3$ Cholesky cavity updates and separable 1-D PAM moments/LLRs.
/// - **Exhaustive Benchmark (`exact_app`, `exhaustive_maxlog`):** Precomputed quadratic
///   energy lookup + dual-origin shift-stabilized per-bit log-sum-exp marginalization.
/// - **Companion `mimo_advanced.cpp` Detectors (`advanced_`):**
///   - *Method 8 (`sumis`):* Real $2M \times 2U$ PAM subspace marginalization with
///     active neighborhood $n_s$, Stage-I/II soft cancellation, singularity-free
///     rank-$n_s$ Woodbury downdate, and concave slice-peak pruning.
///   - *Method 9 (`sts_sphere`):* Wubben SQRD Single-Tree-Search depth-first sphere
///     decoder with online LLR-clipped Schnorr-Euchner counter-hypothesis radius pruning.
///   - *Method 10 (`lfsd`):* Barbero-Thompson FSD tree with $|\mathcal{Q}|^{L_f}$
///     exhaustive root fan-out and $O(1)$ Schnorr-Euchner PAM slicing on upper levels.
///   - *Method 11 (`flexcore`):* SQRD parallel tree search prioritized by analytical
///     `erfc` symbol-rank transition probabilities over `flexcore_paths` leaves.
///   - *Methods 2, 3, 6, 7 (`cg_lmmse`, `gs_lmmse`, `oamp`, `amp`):* Matrix-inversion-free
///     iterative linear and message-passing equalizers.
/// - **Method 1 (`lmmse`):** Solves $\mathbf{L}\mathbf{L}^H \boldsymbol{\mu} = \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{y}$
///   in $U^2$ complex MACs, rescales to unbiased $\hat{s}_u = \mu_u / \gamma_u$, and
///   evaluates separable 1-D PAM max-log LLRs in $2\sqrt{|\mathcal{Q}|}$ squared distances
///   per layer. Because circular post-equalization noise $e_u \sim \mathcal{CN}(0, \nu_u)$
///   has real per-axis variance $\sigma_{\text{axis}}^2 = \nu_u / 2$, the exact per-axis
///   Gaussian log-likelihood is $-\frac{(\Delta_{\text{axis}})^2}{2(\nu_u / 2)} = -\frac{(\Delta_{\text{axis}})^2}{\nu_u}$
///   with no extra factor of $2$.
/// - **QR Tree-Search Kernels (`mimo_nkr_budgeted`, `mimo_search`):**
///   Projects $\tilde{\mathbf{y}} = \mathbf{Q}^H\mathbf{y}$ onto the gauge-rotated
///   Householder basis ($R_{kk} \ge 0$) and runs lazy 2-D PAM Young-tableau child
///   enumeration for budgeted `NKR` (with $K=16$ K-best fallback when `completed == 0`),
///   `DARE` (`mode = 2`), or **Method 12 (`k_best`)** breadth-first top-$K$ max-heap
///   search with Young-tableau early break and **Soft-List LLR Extraction** (`tree_llr`:
///   `0` $\to$ `mode = 3` max-log, `1` $\to$ `mode = 5` exact `ln sum exp`,
///   `2` $\to$ `mode = 6` 8-entry midpoint-quantized Robertson `maxstar_lut`).
Detection Detector::process_shared(const std::vector<Complex>& received,
                                   const std::vector<Complex>* precomputed_matched,
                                   const std::vector<Complex>* precomputed_sqrd_z) const {
    if (received.size() != channel_.rows) {
        throw std::invalid_argument("Received vector dimensions differ");
    }
    for (Complex value : received) {
        if (!finite(value)) {
            throw std::invalid_argument("Nonfinite received sample");
        }
    }
    const NumericPrecision prec = options_.precision;
    const bool exact_fp64 = (prec == NumericPrecision::fp64);
    std::vector<Complex> quantized_rx;
    if (!exact_fp64) {
        quantized_rx.resize(received.size());
        for (std::size_t m = 0; m < received.size(); ++m) {
            quantized_rx[m] = quantize_sram_complex(received[m], prec);
        }
    }
    const std::vector<Complex>& rx_in = exact_fp64 ? received : quantized_rx;

    const std::size_t layers = channel_.columns;
    const std::size_t bits = layers * constellation_.bits_per_symbol;
    const bool soft_input = uses_discrete_priors(method_);
    Detection result;
    std::vector<Complex> matched;
    // Reuse caller-supplied H^H y when available; normalize by 1 / sigma^2 -> z.
    if (soft_input || uses_coil_tree(method_) || method_ == Method::lmmse) {
        if (exact_fp64) {
            matched = precomputed_matched ? *precomputed_matched : matched_filter(channel_, rx_in);
            const double inv_noise = 1.0 / noise_variance_;
            for (Complex& value : matched) value *= inv_noise;
        } else {
            matched.assign(layers, Complex{});
            for (std::size_t ant = 0; ant < channel_.rows; ++ant) {
                const Complex y_ant = rx_in[ant];
                const Complex* h_row = &channel_.values[ant * layers];
                for (std::size_t k = 0; k < layers; ++k) {
                    matched[k] = quantize_core_complex(
                        matched[k] + quantize_core_complex(std::conj(h_row[k]) * y_ant, prec), prec);
                }
            }
            const double inv_noise = quantize_core_scalar(1.0 / noise_variance_, prec);
            for (Complex& value : matched) {
                value = quantize_core_complex(value * inv_noise, prec);
            }
        }
    }
    if (method_ == Method::expectation_propagation) {
        // Method 5 (EP): uniform-prior fast path (1-D PAM moments and 1-D PAM log_add LLRs).
        LogWeights empty_prior;
        const Moments prior_moments{std::vector<Complex>(layers, uniform_symbol_mean_),
                                    std::vector<double>(layers, uniform_symbol_variance_)};
        result.llrs = expectation_propagation(
            gram_, matched, empty_prior, prior_moments, constellation_, true,
            inphase_bit_positions_, quadrature_bit_positions_,
            inphase_bit_values_, quadrature_bit_values_, options_, result);
    } else if (method_ == Method::soft_mmse_pic) {
        const LogWeights prior(layers, std::vector<double>(constellation_.symbols.size()));
        const Moments prior_moments{std::vector<Complex>(layers, uniform_symbol_mean_),
                                    std::vector<double>(layers, uniform_symbol_variance_)};
        result.llrs = bit_logits(discrete_weights(initial_cavity(gram_, matched, prior_moments), prior, constellation_),
                                 constellation_);
    } else if (method_ == Method::exact_app || method_ == Method::exhaustive_maxlog) {
        // Exhaustive Bayesian BICM ceiling (`Exact APP`) or joint ML (`Exhaustive max-log`).
        const LogWeights prior(layers, std::vector<double>(constellation_.symbols.size()));
        result = exhaustive(matched, prior);
    } else if (method_ == Method::reliability_partition) {
        // Two-stage Reliability Partition (zero-prior path):
        //   Stage A: Compute single-layer Gaussian-cavity bit LLRs across all U streams
        //            and measure each stream's worst-bit confidence min_m |LLR_{u,m}|.
        //   Stage B: Stable-sort streams by ascending confidence, retain at most
        //            `joint_layers` streams below `reliability_threshold` (bounded by
        //            `candidate_limit`), and replace their LLRs via Woodbury `group_app`.
        const LogWeights prior(layers, std::vector<double>(constellation_.symbols.size()));
        const Moments prior_moments{std::vector<Complex>(layers, uniform_symbol_mean_),
                                    std::vector<double>(layers, uniform_symbol_variance_)};
        const Cavity cavity = initial_cavity(gram_, matched, prior_moments);
        const LogWeights posterior = discrete_weights(cavity, prior, constellation_);
        result.llrs = bit_logits(posterior, constellation_);
        std::vector<std::size_t> selected(layers);
        std::iota(selected.begin(), selected.end(), 0);
        std::vector<double> confidence(layers, infinity);
        for (std::size_t layer = 0; layer < layers; ++layer)
            for (int bit = 0; bit < constellation_.bits_per_symbol; ++bit)
                confidence[layer] = std::min(confidence[layer], std::abs(result.llrs[layer * constellation_.bits_per_symbol + bit]));
        std::stable_sort(selected.begin(), selected.end(), [&](std::size_t first, std::size_t second) { return confidence[first] < confidence[second]; });
        selected.erase(std::remove_if(selected.begin(), selected.end(), [&](std::size_t layer) { return confidence[layer] >= options_.reliability_threshold; }), selected.end());
        if (selected.size() > options_.joint_layers) selected.resize(options_.joint_layers);
        while (!selected.empty() && candidate_count(constellation_.symbols.size(), selected.size(), options_.candidate_limit) == 0)
            selected.pop_back();
        if (!selected.empty()) {
            const Moments nuisance = selected.size() == layers ? Moments{} : symbol_moments(posterior, constellation_);
            const auto group = group_app(gram_, matched, prior, selected, nuisance, constellation_, options_, result);
            for (std::size_t position = 0; position < selected.size(); ++position)
                for (int bit = 0; bit < constellation_.bits_per_symbol; ++bit)
                    result.llrs[selected[position] * constellation_.bits_per_symbol + bit] = group[position * constellation_.bits_per_symbol + bit];
        }
    } else if (advanced_) {
        // Delegate to `mimo_advanced.cpp` (SUMIS, STS-SD, LFSD, FlexCore, CG/GS-LMMSE, OAMP, AMP).
        detect_advanced(method_, *advanced_, rx_in, channel_, noise_variance_, constellation_, options_, result,
                        precomputed_sqrd_z, precomputed_matched);
    } else if (method_ == Method::ordered_mmse_sic) {
        result = ordered_sic(rx_in);
    } else if (method_ == Method::lmmse) {
        // Method 1 (Gram-Domain Unbiased Cholesky LMMSE):
        //   1. Solve L * L^H * mu = z = (H^H y / sigma^2) in O(U^2) complex MACs.
        //   2. Rescale mu_u by 1 / gamma_u -> unbiased estimate s_hat_u, with
        //      post-equalization variance nu_u = C_{uu} / gamma_u = (1 / C_{uu} - 1)^{-1}.
        //   3. Evaluate 1-D PAM axis log-metrics -(Re(s_hat_u) - a_idx)^2 / nu_u and
        //      -(Im(s_hat_u) - a_idx)^2 / nu_u and take per-bit max-log differences.
        std::vector<Complex> posterior_mean;
        if (exact_fp64) {
            posterior_mean = solve_cholesky(lmmse_lower_, matched);
        } else {
            posterior_mean = matched;
            for (std::size_t row = 0; row < layers; ++row) {
                for (std::size_t col = 0; col < row; ++col) {
                    posterior_mean[row] = quantize_core_complex(
                        posterior_mean[row] - quantize_core_complex(lmmse_lower_(row, col) * posterior_mean[col], prec), prec);
                }
                const double d = std::max(lmmse_lower_(row, row).real(), minimum_reduced_pivot(prec));
                posterior_mean[row] = quantize_core_complex(posterior_mean[row] / d, prec);
            }
            for (std::size_t row = layers; row-- > 0;) {
                for (std::size_t col = row + 1; col < layers; ++col) {
                    posterior_mean[row] = quantize_core_complex(
                        posterior_mean[row] - quantize_core_complex(std::conj(lmmse_lower_(col, row)) * posterior_mean[col], prec), prec);
                }
                const double d = std::max(lmmse_lower_(row, row).real(), minimum_reduced_pivot(prec));
                posterior_mean[row] = quantize_core_complex(posterior_mean[row] / d, prec);
            }
        }
        const std::size_t side = constellation_.axis_levels.size();
        const double* levels = constellation_.axis_levels.data();
        const int qm = constellation_.bits_per_symbol;
        const std::size_t bits_per_axis = inphase_bit_positions_.size();
        result.llrs.assign(bits, 0.0);
        std::array<double, 16> inphase_weights{};
        std::array<double, 16> quadrature_weights{};

        for (std::size_t layer = 0; layer < layers; ++layer) {
            const double post_var = linear_variance_[layer];
            if (!std::isfinite(post_var)) {
                // Rank-deficient zero-gain column leaves neutral 0.0 LLRs for LDPC erasure handling.
                continue;
            }
            const double inv_post_var = 1.0 / post_var;
            const Complex unbiased_est = posterior_mean[layer] * lmmse_inv_gain_[layer];
            // Compute 1-D PAM log-likelihoods on I and Q in 2 * sqrt(|Q|) real squares.
            for (std::size_t idx = 0; idx < side; ++idx) {
                const double diff_re = unbiased_est.real() - levels[idx];
                const double diff_im = unbiased_est.imag() - levels[idx];
                inphase_weights[idx] = -diff_re * diff_re * inv_post_var;
                quadrature_weights[idx] = -diff_im * diff_im * inv_post_var;
            }
            // Partition 1-D PAM levels into b = 0 and b = 1 subsets for each axis bit.
            for (std::size_t bit_idx = 0; bit_idx < bits_per_axis; ++bit_idx) {
                double inphase_max_zero = -infinity;
                double inphase_max_one = -infinity;
                double quadrature_max_zero = -infinity;
                double quadrature_max_one = -infinity;
                for (std::size_t idx = 0; idx < side; ++idx) {
                    if (inphase_bit_values_[idx * bits_per_axis + bit_idx] == 0) {
                        inphase_max_zero = std::max(inphase_max_zero, inphase_weights[idx]);
                    } else {
                        inphase_max_one = std::max(inphase_max_one, inphase_weights[idx]);
                    }
                    if (quadrature_bit_values_[idx * bits_per_axis + bit_idx] == 0) {
                        quadrature_max_zero = std::max(quadrature_max_zero, quadrature_weights[idx]);
                    } else {
                        quadrature_max_one = std::max(quadrature_max_one, quadrature_weights[idx]);
                    }
                }
                result.llrs[layer * qm + inphase_bit_positions_[bit_idx]] =
                    inphase_max_zero - inphase_max_one;
                result.llrs[layer * qm + quadrature_bit_positions_[bit_idx]] =
                    quadrature_max_zero - quadrature_max_one;
            }
        }
    } else if (method_ == Method::coil || method_ == Method::coil_exact_pair) {
        // Pairwise Ising maximum-spanning-tree Coupled-Observation LLR construction.
        const auto mean = pack_complex(multiply(gaussian_covariance_, matched));
        std::vector<double> singles(bits);
        result.llrs.resize(bits);
        result.uncoded_llrs.resize(bits);
        result.pair_endpoints.resize(2 * (bits - 1));
        result.pair_couplings.resize(bits - 1);
        if (method_ == Method::coil_exact_pair) {
            mimo_coil_exact_pair(1, constellation_.bits_per_symbol, packed_symbols_.data(), mean.data(), packed_covariance_.data(),
                singles.data(), result.llrs.data(), result.pair_endpoints.data(), result.pair_couplings.data(), result.uncoded_llrs.data());
        } else {
            mimo_coil(1, static_cast<int>(layers), constellation_.bits_per_symbol, packed_symbols_.data(), mean.data(), packed_covariance_.data(),
                singles.data(), result.llrs.data(), result.pair_endpoints.data(), result.pair_couplings.data(), result.uncoded_llrs.data());
        }
    } else {
        // QR Tree-Search path: project y_tilde = Q^H y in O(M U) and dispatch to C-ABI kernels.
        std::vector<Complex> proj_vec;
        if (exact_fp64) {
            proj_vec = multiply(qr_qh_, rx_in);
        } else {
            proj_vec.assign(layers, Complex{});
            for (std::size_t k = 0; k < layers; ++k) {
                for (std::size_t ant = 0; ant < channel_.rows; ++ant) {
                    proj_vec[k] = quantize_core_complex(
                        proj_vec[k] + quantize_core_complex(qr_qh_(k, ant) * rx_in[ant], prec), prec);
                }
            }
        }
        const auto projected = pack_complex(proj_vec);
        result.llrs.resize(bits);
        const int axis_size = static_cast<int>(constellation_.axis_levels.size());
        if (method_ == Method::nkr || method_ == Method::adaptive_nkr) {
            // Depth-first NKR sphere search bounded by `search_budget` node evaluations;
            // falls back deterministically to K-best (K = 16, mode = 3 max-log) on timeout.
            std::uint8_t completed = 0;
            const double cap = method_ == Method::adaptive_nkr ? options_.search_llr_clip : infinity;
            mimo_nkr_budgeted(1, static_cast<int>(layers), constellation_.bits_per_symbol, axis_size,
                constellation_.axis_levels.data(), constellation_.axis_labels.data(), packed_symbols_.data(),
                packed_upper_.data(), projected.data(), noise_variance_, cap, options_.search_budget,
                result.llrs.data(), &result.distance_evaluations, &completed);
            result.used_fallback = completed == 0;
            if (result.used_fallback) {
                std::uint32_t extra = 0;
                mimo_search(1, static_cast<int>(layers), constellation_.bits_per_symbol, axis_size,
                    constellation_.axis_levels.data(), constellation_.axis_labels.data(), packed_symbols_.data(),
                    packed_upper_.data(), projected.data(), noise_variance_, std::min(8.0, cap),
                    3, 16, 0.0, result.llrs.data(), &extra);
                result.distance_evaluations += extra;
            }
        } else {
            // DARE (`mode = 2`) or Method 12 (`K-best` breadth-first top-K selection with
            // lazy 2-D PAM Young-tableau early break and Soft-List LLR Extraction:
            //   tree_llr == 0 -> mode 3: max-log,
            //   tree_llr == 1 -> mode 5: exact log-sum-exp,
            //   tree_llr == 2 -> mode 6: 8-entry midpoint-quantized Robertson `maxstar_lut`).
            mimo_search(1, static_cast<int>(layers), constellation_.bits_per_symbol, axis_size,
                constellation_.axis_levels.data(), constellation_.axis_labels.data(), packed_symbols_.data(),
                packed_upper_.data(), projected.data(), noise_variance_, options_.search_llr_clip,
                method_ == Method::dare ? 2 : (options_.tree_llr ? 4 + options_.tree_llr : 3), options_.list_width, options_.dare_region,
                result.llrs.data(), &result.distance_evaluations);
        }
    }
    if (!kbest_layer_.empty()) {
        // Return LLRs from tree-level order to transmitted UE order.
        const std::vector<double> by_level = result.llrs;
        const auto qm = static_cast<std::size_t>(constellation_.bits_per_symbol);
        for (std::size_t level = 0; level < layers; ++level) {
            std::copy_n(by_level.begin() + static_cast<std::ptrdiff_t>(level * qm), qm,
                        result.llrs.begin() + static_cast<std::ptrdiff_t>(kbest_layer_[level] * qm));
        }
    }
    if (soft_input) {
        for (std::size_t bit = 0; bit < bits; ++bit) {
            result.llrs[bit] = std::clamp(result.llrs[bit], -options_.llr_clip, options_.llr_clip);
        }
    }
    if (!exact_fp64) {
        quantize_output_llrs(result.llrs, prec);
    }
    if (!options_.skip_uncoded_copy && result.uncoded_llrs.empty()) {
        result.uncoded_llrs = result.llrs;
    }
    for (double value : result.llrs) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Detector produced a nonfinite LLR");
        }
    }
    return result;
}

} // namespace nr_mimo
