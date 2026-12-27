// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file mimo_detector.hpp
/// @brief Public C++17 interface for soft-output frequency-domain multi-user
///        MIMO detection on a 3GPP 5G NR PUSCH resource element.
///
/// ### 1. Baseband System Model & BICM LLR Conventions
/// On a single scheduled OFDM subcarrier and symbol (one resource element, RE),
/// $U$ single-layer active UEs (or spatial streams, $1 \le U \le 64$) transmit
/// Gray-coded square QAM symbols $\mathbf{s} = [s_0, \dots, s_{U-1}]^T \in \mathcal{Q}^U$
/// ($\mathbb{E}[|s_u|^2] = 1$) to an $M$-antenna base-station receiver ($M \ge U$):
/// $$\mathbf{y} = \mathbf{H}\mathbf{s} + \mathbf{n}, \qquad
///   \mathbf{y} \in \mathbb{C}^M,\;
///   \mathbf{H} \in \mathbb{C}^{M \times U},\;
///   \mathbf{n} \sim \mathcal{CN}\!\left(\mathbf{0},\, \sigma^2 \mathbf{I}_M\right),$$
/// where $\sigma^2 = \text{noise\_variance} > 0$ denotes the effective complex
/// thermal-plus-CSI-error variance per receive antenna element.
///
/// - **Matrix Memory Layout:** Dense complex matrices (`Matrix`) use contiguous
///   **row-major** storage (`values[ant * U + u]`), placing all $U$ layer
///   coefficients for a given receive antenna in adjacent memory addresses so
///   row-streaming inner products (`matched_filter`, `hermitian_gram`) execute
///   at unit stride without materializing $\mathbf{H}^H \in \mathbb{C}^{U \times M}$.
/// - **Bit LLR Polarity & Ordering:** Every detector emits Bit-Interleaved Coded
///   Modulation (BICM) log-likelihood ratios in **layer-major, MSB-first** order
///   (`llrs[u * Q_m + m]` for layer $u \in [0, U)$ and bit $m \in [0, Q_m)$):
///   $$L_{u,m} = \ln \frac{P(b_{u,m} = 0 \mid \mathbf{y})}{P(b_{u,m} = 1 \mid \mathbf{y})},$$
///   where positive values favor bit `0` and negative values favor bit `1`,
///   matching 3GPP TS 38.211 Section 5.1 Gray-coded square QAM symbol labels.
///
/// ### 2. Two-Stage Subcarrier Factorization vs. Per-RE Detection
/// Channel- and noise-dependent preprocessing ($O(M U^2 + U^3)$ Gram matrices,
/// Cholesky factorizations, triangular inverses, or column-ordered QR trees) runs
/// **once per subcarrier** inside `Detector::Detector(...)` and is amortized across
/// all data OFDM symbols sharing that tone's DM-RS channel estimate. When multiple
/// detectors are compared on identical slot realizations, `ToneShared` and
/// `Detector::process_shared(...)` share $\mathbf{H}^H\mathbf{H}$, Wubben SQRD,
/// $\mathbf{H}^H\mathbf{y}$, and $\mathbf{Q}^H\mathbf{y}$ across methods with
/// bit-identical numerical outputs.
///
/// ### 3. Monograph Detector Taxonomy & Source Module Organization
/// - **Linear & Matrix-Inversion-Free Equalizers:**
///   - *Method 1 (`Method::lmmse`, `mimo_detector.cpp`):* Gram-domain unbiased
///     Cholesky LMMSE via the push-through identity, $\frac{1}{3} U^3$ triangular
///     inversion, cancellation-safe layer gain $\gamma_u$, and separable 1-D PAM
///     max-log demapping.
///   - *Methods 2–3 (`Method::cg_lmmse`, `Method::gs_lmmse`, `mimo_advanced.cpp`):*
///     Jacobi-preconditioned Conjugate Gradient and Gauss-Seidel iterative linear
///     equalizers with Pade-resummed post-SINR estimation.
///   - *Ordered Cancellation Baseline (`Method::ordered_mmse_sic`, `mimo_detector.cpp`):*
///     Greedy minimum-variance V-BLAST ordering via Schur-complement downdating.
/// - **Gaussian-Site & Approximate Message-Passing Detectors:**
///   - *Method 5 (`Method::expectation_propagation`, `mimo_detector.cpp`):*
///     Damped Gaussian-site EP with $\frac{1}{2} U^3$ Cholesky cavity inversion,
///     analytic cancellation of site natural means before $C_{uu}$ division,
///     separable 1-D PAM KL moment matching, and variance floor $v_{\text{floor}}$.
///   - *Methods 6–7 (`Method::oamp`, `Method::amp`, `mimo_advanced.cpp`):*
///     Per-tone eigenspace OAMP/VAMP and Onsager-corrected matrix-free AMP.
///   - *Auxiliary Soft/Graph Baselines (`mimo_detector.cpp` / `mimo_study_kernels.hpp`):*
///     `soft_mmse_pic`, `reliability_partition` (Woodbury nuisance reduction),
///     and pairwise Ising spanning-tree `coil` / `coil_exact_pair`.
/// - **Subspace & Exhaustive Bayesian Benchmarks:**
///   - *Method 8 (`Method::sumis`, `mimo_advanced.cpp`):* Real $2M \times 2U$ PAM
///     isomorphism, active neighborhood $n_s$, Stage-I/II marginalization,
///     singularity-free $O(U^3)$ rank-$n_s$ Woodbury downdate, and concave
///     quadratic slice-peak pruning.
///   - *Exact Bayesian Ceiling (`Method::exact_app`, `Method::exhaustive_maxlog`,
///     `mimo_detector.cpp`):* Precomputed tone quadratic energy table $\mathbf{s}^H \mathbf{G} \mathbf{s}$
///     with dual-origin shift-stabilized per-bit log-sum-exp marginalization.
/// - **Column-Ordered QR Tree-Search Family & Soft-List LLR Extraction:**
///   - *Method 9 (`Method::sts_sphere`, `mimo_advanced.cpp`):* Wubben single-pass
///     SQRD + Single-Tree-Search clipped Schnorr-Euchner counter-hypothesis pruning.
///   - *Method 10 (`Method::lfsd`, `mimo_advanced.cpp`):* Barbero-Thompson
///     Schur-downdate FSD ordering + $|\mathcal{Q}|^{L_f}$ root fan-out + $O(1)$ PAM slicing.
///   - *Method 11 (`Method::flexcore`, `mimo_advanced.cpp`):* Wubben SQRD +
///     analytical symbol-rank `erfc` priority queue & parallel prefix paths.
///   - *Method 12 (`Method::k_best`, `mimo_detector.cpp` + `mimo_study_kernels.hpp`):*
///     Phase-rotated Householder QR on SQRD-ordered columns (`fp64`) or the shared
///     rounded SQRD engine (`kbest_reduced` in `mimo_advanced.cpp`, all reduced
///     precisions) + breadth-first top-$K$ max-heap selection +
///     lazy 2-D PAM Young-tableau Schnorr-Euchner child enumeration (alongside
///     `dare` and budgeted `nkr` / `adaptive_nkr`).
///   - *Soft-List LLR Rules (`DetectorOptions::tree_llr`, `maxstar_lut.hpp`):*
///     `0` = max-log, `1` = exact `ln sum exp`, `2` = 8-entry midpoint-quantized
///     Robertson Jacobian logarithm `maxstar_lut` on $[0, 4.0)$.

#include "nr_mimo/numeric_precision.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nr_mimo {

struct AdvancedPrep;
struct TreeModel;

using Complex = std::complex<double>;

// ============================================================================
// Complex Dense Matrix Primitives, Cholesky Factorization, and Triangular Inversion
// ============================================================================

/// @brief Dense complex matrix $\mathbf{A} \in \mathbb{C}^{\text{rows} \times \text{columns}}$
///        stored in contiguous row-major order (`values[row * columns + column]`).
struct Matrix {
    std::size_t rows = 0;          ///< Number of matrix rows (e.g., BS receive antennas $M$ or layers $U$).
    std::size_t columns = 0;       ///< Number of matrix columns (e.g., active transmit layers $U$).
    std::vector<Complex> values;   ///< Flattened row-major buffer of length `rows * columns`.

    Matrix() = default;
    Matrix(std::size_t row_count, std::size_t column_count);
    Complex& operator()(std::size_t row, std::size_t column);
    const Complex& operator()(std::size_t row, std::size_t column) const;
};

/// @brief Return the conjugate transpose $\mathbf{A}^H \in \mathbb{C}^{C \times R}$ of an $R \times C$ matrix.
Matrix hermitian(const Matrix& matrix);

/// @brief Compute the dense matrix product $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{C}^{R \times K}$
///        for $\mathbf{A} \in \mathbb{C}^{R \times P}$ and $\mathbf{B} \in \mathbb{C}^{P \times K}$.
Matrix multiply(const Matrix& left, const Matrix& right);

/// @brief Compute the dense matrix-vector product $\mathbf{y} = \mathbf{A}\mathbf{x} \in \mathbb{C}^R$
///        for $\mathbf{A} \in \mathbb{C}^{R \times C}$ and $\mathbf{x} \in \mathbb{C}^C$.
std::vector<Complex> multiply(const Matrix& matrix, const std::vector<Complex>& vector);

/// @brief Compute the lower-triangular Cholesky factor $\mathbf{L} \in \mathbb{C}^{n \times n}$
///        ($L_{ii} > 0$) satisfying $\frac{1}{2}(\mathbf{A} + \mathbf{A}^H) = \mathbf{L}\mathbf{L}^H$.
/// @throws std::invalid_argument if `matrix` is non-square; std::runtime_error if not positive definite.
Matrix cholesky_factor(const Matrix& matrix);

/// @brief Solve the Hermitian positive-definite system $(\mathbf{L}\mathbf{L}^H)\mathbf{x} = \mathbf{b}$
///        in $O(n^2)$ complex MACs via forward and conjugate-backward triangular substitution.
std::vector<Complex> solve_cholesky(const Matrix& lower, const std::vector<Complex>& right);

/// @brief Invert an $n \times n$ Hermitian positive-definite matrix $\mathbf{A}$ in
///        $\frac{1}{2} n^3$ complex MACs via $\mathbf{A} = \mathbf{L}\mathbf{L}^H$,
///        explicit triangular inversion $\mathbf{L}^{-1}$, and $\mathbf{A}^{-1} = \mathbf{L}^{-H}\mathbf{L}^{-1}$.
Matrix inverse_positive_definite(const Matrix& matrix);

/// @brief Posterior channel mean and effective data-RE noise variance under an i.i.d. Rayleigh prior.
struct PilotPosterior {
    Matrix mean;                              ///< LMMSE-shrunk channel estimate $\hat{\mathbf{H}}_{\text{MMSE}} \in \mathbb{C}^{M \times U}$.
    double coefficient_error_variance = 0.0;  ///< Per-entry posterior CSI error variance $\sigma_e^2$.
    double effective_data_noise = 0.0;        ///< Effective per-antenna data noise $\sigma_{\text{eff}}^2 = \sigma_w^2 + U \sigma_e^2$.
};

/// @brief Scalar LMMSE pilot conditioning for synthetic i.i.d. $\mathcal{CN}(0, \sigma_h^2)$ Rayleigh links.
///
/// Given a least-squares pilot estimate $\hat{\mathbf{H}}_{\text{LS}} = \mathbf{H} + \mathbf{E}$
/// with per-entry error variance $\sigma_{\text{LS}}^2 = \sigma_w^2 / E_p$, applies the Wiener
/// shrinkage factor $\alpha = \sigma_h^2 / (\sigma_h^2 + \sigma_{\text{LS}}^2)$ so that
/// $\sigma_e^2 = \alpha \sigma_{\text{LS}}^2$ and $\sigma_{\text{eff}}^2 = \sigma_w^2 + U \sigma_e^2$.
///
/// @param least_squares    Raw LS channel matrix $\hat{\mathbf{H}}_{\text{LS}} \in \mathbb{C}^{M \times U}$.
/// @param prior_variance   Prior complex channel variance $\sigma_h^2 > 0$ per entry.
/// @param thermal_variance Per-antenna complex thermal AWGN variance $\sigma_w^2 > 0$.
/// @param pilot_energy     Accumulated orthogonal pilot symbol energy $E_p > 0$.
PilotPosterior condition_iid_pilots(const Matrix& least_squares, double prior_variance,
                                    double thermal_variance, double pilot_energy);

// ============================================================================
// 3GPP TS 38.211 Gray-Coded Square QAM & Separable 1-D PAM Axis Tables
// ============================================================================

/// @brief Unit-energy 3GPP TS 38.211 Section 5.1 Gray-coded square QAM constellation
///        for modulation orders $Q_m \in \{2, 4, 6, 8\}$ (QPSK, 16-QAM, 64-QAM, 256-QAM).
///
/// Because 3GPP square QAM is the Cartesian product $\mathcal{Q} = \mathcal{A} \times \mathcal{A}$
/// of two identical, independently Gray-labeled $2^{Q_m/2}$-PAM axes (even bit indices
/// $0, 2, \dots$ on the I axis; odd bit indices $1, 3, \dots$ on the Q axis):
/// - `symbols` stores all $|\mathcal{Q}| = 2^{Q_m}$ complex points normalized to
///   $\mathbb{E}[|s|^2] = 1$ (scale factor $1 / \sqrt{\frac{2}{3}(2^{Q_m} - 1)}$).
/// - `axis_levels` stores the $\sqrt{|\mathcal{Q}|} = 2^{Q_m/2}$ sorted ascending 1-D PAM
///   amplitudes $\mathcal{A}$, enabling $O(\sqrt{|\mathcal{Q}|})$ separable LMMSE/EP
///   demapping, $2M \times 2U$ real-PAM SUMIS, and 2-D Young-tableau child enumeration.
/// - `axis_labels[i * side + q]` maps 1-D PAM index pair $(i, q) \in [0, \sqrt{|\mathcal{Q}|})^2$
///   back to its integer Gray bit label in $[0, |\mathcal{Q}|)$.
struct Constellation {
    int bits_per_symbol = 0;               ///< Modulation order $Q_m = \log_2 |\mathcal{Q}| \in \{2, 4, 6, 8\}$.
    std::vector<Complex> symbols;          ///< Complex symbol table `symbols[label]` of size $2^{Q_m}$.
    std::vector<double> axis_levels;       ///< Ascending 1-D PAM levels $\mathcal{A}$ of size $2^{Q_m/2}$.
    std::vector<std::int32_t> axis_labels; ///< Row-major 2-D grid `(i, q) -> label` of size $2^{Q_m}$.

    /// @brief Extract bit `position` (`0` = MSB, `bits_per_symbol - 1` = LSB) of `label`.
    int bit(std::size_t label, int position) const;
};

/// @brief Construct the unit-energy 3GPP TS 38.211 square QAM constellation for `bits_per_symbol` ($Q_m$).
Constellation nr_constellation(int bits_per_symbol);

// ============================================================================
// Detector Taxonomy, Hyperparameters, and Shared Per-Subcarrier Factorizations
// ============================================================================

/// @brief Enumeration of linear, iterative message-passing, subspace, exhaustive,
///        and QR tree-search soft-output MIMO detectors.
enum class Method {
    lmmse,                    ///< Method 1: Gram-domain unbiased Cholesky LMMSE + separable 1-D PAM max-log LLR.
    k_best,                   ///< Method 12: Householder QR (SQRD order by default, optionally natural) breadth-first K-best + Young-tableau early break.
    nkr,                      ///< Budgeted depth-first NKR sphere search with $K=16$ K-best timeout fallback.
    adaptive_nkr,             ///< Budgeted NKR with closed-loop adaptive LLR radius clipping + K-best fallback.
    dare,                     ///< Tikhonov-regularized QR Decision-Aided Region Enumeration (DARE).
    coil,                     ///< Pairwise Ising maximum-spanning-tree Coupled-Observation LLR detector.
    coil_exact_pair,          ///< Exact two-layer pairwise marginal COIL reference ($U = 2$).
    expectation_propagation,  ///< Method 5: Damped Gaussian-site EP with Cholesky cavity division & 1-D PAM moments.
    reliability_partition,    ///< Hybrid Gaussian-cavity + Woodbury-reduced group-APP on least-reliable layers.
    exact_app,                ///< Exhaustive Bayesian BICM benchmark (`Exact APP`, dual-origin log-sum-exp).
    exhaustive_maxlog,        ///< Exhaustive joint maximum-likelihood counter-hypothesis benchmark (`max-log`).
    soft_mmse_pic,            ///< Single-pass Soft MMSE Parallel Interference Cancellation (IDD inner block).
    ordered_mmse_sic,         ///< Greedy minimum-variance V-BLAST Ordered MMSE-SIC (Schur-complement stages).
    // Non-iterative nonlinear and low-complexity iterative soft-output detectors (src/mimo_advanced.cpp).
    sts_sphere,               ///< Method 9: Wubben SQRD Single-Tree-Search clipped Schnorr-Euchner sphere decoder.
    lfsd,                     ///< Method 10: Barbero-Thompson FSD ordering + $|Q|^{L_f}$ root fan-out + $O(1)$ slicing.
    flexcore,                 ///< Method 11: SQRD analytical symbol-rank `erfc` priority-queue parallel tree search.
    sumis,                    ///< Method 8: Real $2M \times 2U$ PAM Subspace Marginalization with rank-$n_s$ Woodbury downdate.
    cg_lmmse,                 ///< Method 2: Jacobi-preconditioned Conjugate Gradient inversion-free soft LMMSE.
    gs_lmmse,                 ///< Method 3: Forward Gauss-Seidel inversion-free soft LMMSE with Pade post-SINR.
    oamp,                     ///< Method 6: Per-tone eigenspace Orthogonal / Vector Approximate Message Passing.
    amp                       ///< Method 7: Matrix-free Bayesian Approximate Message Passing with Onsager term.
};

/// @brief Return the canonical CLI and report display string for `method` (e.g., `"LMMSE"`, `"EP"`, `"SUMIS"`).
std::string method_name(Method method);

/// @brief Parse a canonical display string back into its `Method` enumerator.
Method parse_method(const std::string& name);

/// @brief Closed-loop outer-block LLR clip controller updating `search_llr_clip`
///        from the 50 weakest decoded LDPC payload bit posteriors toward a $10^{-3}$ BER target.
double adapt_search_clip(double previous, const std::vector<double>& payload_posteriors);

/// @brief Algorithmic hyperparameters and numerical safeguards configuring `Detector`.
struct DetectorOptions {
    /// EP (`Method::expectation_propagation`): number of damped site-update sweeps $I_{\text{EP}} \ge 1$.
    int ep_iterations = 6;
    /// EP exponential site-parameter damping factor $\beta \in (0, 1]$.
    double ep_damping = 0.5;
    /// Reliability Partition: per-layer minimum `|LLR|` threshold below which a layer joins the active APP group.
    double reliability_threshold = 4.0;
    /// Reliability Partition: maximum active joint-enumeration subset cardinality $|\mathcal{S}|$.
    std::size_t joint_layers = 2;
    /// Exhaustive / Group-APP safety ceiling on $|\mathcal{Q}|^{|\mathcal{S}|}$ enumerated symbol vectors.
    std::uint64_t candidate_limit = 65536;
    /// K-best (`Method::k_best`, $K \in [1, 64]$) and DARE ($K \in [1, 16]$) surviving path width per tree level.
    int list_width = 16;
    /// K-best column order: true = Wubben SQRD order (strongest residual column at the tree root,
    /// as in STS-SD and FlexCore), false = natural UE order (ordering ablation only).
    bool kbest_sqrd = true;
    /// DARE decision-aided acceptance region threshold.
    double dare_region = 0.25;
    /// NKR / Adaptive NKR maximum partial Euclidean distance evaluations per RE before K-best fallback.
    std::uint32_t search_budget = 20000;
    /// Symmetric saturation bound $[-L_{\max}, +L_{\max}]$ applied to soft-input extrinsic bit LLRs.
    double llr_clip = 50.0;
    /// Symmetric saturation bound $[-L_{\text{tree}}, +L_{\text{tree}}]$ for tree-search counter-hypothesis LLRs.
    double search_llr_clip = 8.0;
    /// Minimum EP cavity and tilted-symbol variance $v_{\text{floor}} \ge 0$ (squared-symbol units).
    /// `0.0` retains the unfloored reference safeguard ($10^{-12}$); `0.01` prevents high-SNR
    /// cavity variance collapse and avoids 3GPP NR LDPC BG2 degree-1 parity-bit saturation collapse.
    double ep_variance_floor = 0.0;
    /// STS-SD (`Method::sts_sphere`): deterministic per-RE cap on visited internal/leaf tree nodes.
    std::uint32_t sphere_node_budget = 128;
    /// LFSD (`Method::lfsd`): number of root tree levels $L_f$ receiving exhaustive $|\mathcal{Q}|^{L_f}$ fan-out.
    std::size_t fsd_full_levels = 1;
    /// FlexCore (`Method::flexcore`): number of parallel root-to-leaf prefix paths $P$ expanded per RE.
    std::size_t flexcore_paths = 64;
    /// SUMIS (`Method::sumis`): real-valued 1-D PAM active neighborhood size $n_s \in [1, 2U]$.
    std::size_t sumis_subspace = 3;
    /// Soft-list LLR extraction rule for `LFSD`, `FlexCore`, and `K-best`:
    /// - `0`: max-log counter-hypothesis difference,
    /// - `1`: exact shift-stabilized log-sum-exp (`ln sum exp`),
    /// - `2`: sequential pairwise Robertson Jacobian logarithm with 8-entry midpoint LUT (`maxstar_lut.hpp`).
    /// (`STS-SD` tracks scalar per-bit counter-hypothesis radii online and always uses max-log.)
    int tree_llr = 0;
    /// CG-LMMSE and GS-LMMSE: number of matrix-inversion-free solver iterations $T \ge 1$.
    int linear_iterations = 3;
    /// OAMP and AMP: number of nonlinear message-passing iterations $I \ge 1$.
    int oamp_iterations = 6;
    /// Omit duplicating `llrs` into `uncoded_llrs` when uncoded pre-FEC BER diagnostics are not requested.
    bool skip_uncoded_copy = false;
    /// Hardware numerical precision regime (`fp64` default, `fp32`, `fp16_mixed`, `bf16`, `fp16_pure`).
    NumericPrecision precision = NumericPrecision::fp64;
};

/// @brief Reusable per-subcarrier channel factorizations shared across multiple `Detector` instances.
struct ToneShared {
    Matrix gram;                           ///< Unnormalized Hermitian Gram matrix $\mathbf{H}^H\mathbf{H} \in \mathbb{C}^{U \times U}$.
    std::shared_ptr<const TreeModel> sqrd; ///< Shared Wubben single-pass SQRD tree for `STS-SD` and `FlexCore`.
};

/// @brief Precompute requested per-subcarrier shared structures ($\mathbf{H}^H\mathbf{H}$ and/or Wubben SQRD).
ToneShared prepare_tone_shared(const Matrix& channel, bool need_gram, bool need_sqrd);

/// @brief Compute the unnormalized matched-filter vector $\mathbf{H}^H\mathbf{y} \in \mathbb{C}^U$
///        by streaming row-wise across receive antennas $m = 0 \dots M-1$ at unit memory stride.
std::vector<Complex> matched_filter(const Matrix& channel, const std::vector<Complex>& received);

/// @brief Project received vector $\mathbf{y} \in \mathbb{C}^M$ onto the shared SQRD basis
///        $\tilde{\mathbf{y}} = \mathbf{Q}^H\mathbf{y} \in \mathbb{C}^U$.
std::vector<Complex> project_shared_sqrd(const ToneShared& shared, const std::vector<Complex>& received);

// ============================================================================
// Per-Resource-Element Detection Output & Stateful Per-Tone Detector Interface
// ============================================================================

/// @brief Per-resource-element soft bit decisions and algorithmic complexity telemetry.
struct Detection {
    /// Extrinsic (when priors are supplied) or marginal bit LLRs, length $U \cdot Q_m$
    /// (layer-major, MSB-first; positive favors bit `0`).
    std::vector<double> llrs;
    /// Uncoded marginal bit LLRs (distinct from `llrs` for tree-coupled COIL; empty when `skip_uncoded_copy` is set).
    std::vector<double> uncoded_llrs;
    /// Flattened `(bit_i, bit_j)` endpoint indices of the $U Q_m - 1$ spanning-tree edges for COIL.
    std::vector<std::int32_t> pair_endpoints;
    /// Pairwise Ising coupling strengths along `pair_endpoints` for COIL-augmented LDPC decoding.
    std::vector<double> pair_couplings;
    /// Number of full $U$-layer (or active-subspace) symbol vectors evaluated on this RE.
    std::uint64_t candidate_vectors = 0;
    /// Number of partial or leaf Euclidean tree-node distance evaluations executed on this RE.
    std::uint32_t distance_evaluations = 0;
    /// Number of jointly enumerated layers ($U$ for `Exact APP`, $|\mathcal{S}|$ for `Reliability partition`).
    std::size_t selected_layers = 0;
    /// Number of negative-precision EP site updates rejected across iterations on this RE.
    std::size_t rejected_sites = 0;
    /// True if budgeted `NKR` exhausted `search_budget` and invoked its deterministic K-best fallback.
    bool used_fallback = false;
    /// Log partition function $\ln \sum_{\mathbf{s} \in \mathcal{Q}^U} P(\mathbf{s}) \exp((2\operatorname{Re}(\mathbf{s}^H\mathbf{z}) - \mathbf{s}^H\mathbf{G}\mathbf{s}))$
    /// for `Method::exact_app` (omitting the $\mathbf{s}$-invariant constant $-\|\mathbf{y}\|_2^2 / \sigma^2$).
    double log_partition = 0.0;
};

/// @brief Immutable per-subcarrier MIMO detector prepared for a fixed $(\mathbf{H}, \sigma^2, \mathcal{Q})$.
///
/// Construct one `Detector` per scheduled subcarrier (optionally passing `ToneShared` when
/// benchmarking multiple algorithms on the same channel matrix), then invoke `process()`
/// or `process_shared()` for each data OFDM symbol on that subcarrier:
/// - `expectation_propagation`, `reliability_partition`, `soft_mmse_pic`, `exact_app`, and
///   `exhaustive_maxlog` accept optional a-priori bit LLRs via `process(received, prior_llrs)`
///   and return clipped extrinsic bit LLRs $L^{\text{ext}} = L^{\text{post}} - L^{\text{prior}}$.
/// - Single-pass linear, subspace, and QR tree-search detectors operate without decoder feedback
///   (requiring empty or all-zero `prior_llrs`).
class Detector {
public:
    /// @brief Validate dimensions/options and precompute all per-subcarrier matrix factorizations.
    ///
    /// @param method          Selected detection algorithm.
    /// @param channel         Complex channel matrix $\mathbf{H} \in \mathbb{C}^{M \times U}$ ($1 \le U \le 64$, $M \ge U$).
    /// @param noise_variance  Effective complex noise variance $\sigma^2 > 0$ per receive antenna.
    /// @param constellation   Unit-energy 3GPP TS 38.211 square QAM constellation ($Q_m \in \{2, 4, 6, 8\}$).
    /// @param options         Hyperparameters, search budgets, and numerical safeguards.
    /// @param shared          Optional precomputed $\mathbf{H}^H\mathbf{H}$ and/or Wubben SQRD for this tone.
    Detector(Method method, Matrix channel, double noise_variance,
             Constellation constellation, DetectorOptions options = {},
             const ToneShared* shared = nullptr);

    /// @brief Detect one received vector $\mathbf{y} \in \mathbb{C}^M$, optionally incorporating
    ///        incoming bit prior LLRs `prior_llrs` (length $U \cdot Q_m$, positive favors `0`).
    Detection process(const std::vector<Complex>& received,
                      const std::vector<double>& prior_llrs = {}) const;

    /// @brief Zero-prior single-pass detection fast path accepting optional precomputed
    ///        unnormalized matched filter $\mathbf{H}^H\mathbf{y}$ and/or SQRD projection $\mathbf{Q}^H\mathbf{y}$.
    Detection process_shared(const std::vector<Complex>& received,
                             const std::vector<Complex>* precomputed_matched,
                             const std::vector<Complex>* precomputed_sqrd_z) const;

    /// @brief Simulation-only genie interference-cancellation diagnostic for `Method::ordered_mmse_sic`:
    ///        each stage still equalizes and demaps from the noisy residual, but subtracts the true
    ///        `transmitted` symbol afterward to isolate error propagation from linear post-SINR loss.
    Detection diagnose_sic_feedback(const std::vector<Complex>& received,
                                    const std::vector<Complex>& transmitted) const;

private:
    void prepare_ordered_sic();
    Detection ordered_sic(const std::vector<Complex>& received,
                          const std::vector<Complex>* known_feedback = nullptr) const;
    Detection exhaustive(const std::vector<Complex>& matched,
                         const std::vector<std::vector<double>>& priors) const;

    std::vector<std::size_t> sic_order_;          ///< Greedy V-BLAST detection order (transmitted layer indices).
    std::vector<double> hypothesis_energy_;       ///< Precomputed $\mathbf{s}_n^H \mathbf{G} \mathbf{s}_n$ table for `Exact APP`.
    std::vector<std::uint8_t> hypothesis_labels_; ///< Flattened `[n * U + u]` base-$|\mathcal{Q}|$ symbol labels.
    Method method_;                               ///< Active detection algorithm.
    std::vector<std::size_t> kbest_layer_;        ///< SQRD order (`[k]` = UE index on tree level `k`); empty in natural order.
    Matrix channel_;                              ///< Subcarrier channel $\mathbf{H} \in \mathbb{C}^{M \times U}$.
    Matrix channel_hermitian_;                    ///< Cached $\mathbf{H}^H \in \mathbb{C}^{U \times M}$ (COIL only after setup).
    double noise_variance_;                       ///< Per-antenna complex noise variance $\sigma^2$.
    Constellation constellation_;                 ///< 3GPP square QAM constellation $\mathcal{Q}$.
    DetectorOptions options_;                     ///< Active hyperparameters and LLR clips.
    Matrix gram_;                                 ///< Normalized Gram matrix $\mathbf{G} = \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{H} \in \mathbb{C}^{U \times U}$.
    Matrix raw_gram_;                             ///< Unnormalized FP16-SRAM Gram matrix $\mathbf{G}_{\text{raw}} = \mathbf{H}^H\mathbf{H}$ (`fp16_mixed`).
    Matrix gaussian_covariance_;                  ///< Gaussian MMSE posterior covariance $(\mathbf{I}_U + \mathbf{G})^{-1}$ (COIL).
    Matrix lmmse_lower_;                          ///< Lower Cholesky factor $\mathbf{L}$ of $\mathbf{I}_U + \frac{1}{\sigma^2}\mathbf{H}^H\mathbf{H}$.
    std::vector<double> lmmse_inv_gain_;          ///< Unbiased LMMSE layer normalization $1 / \gamma_u$ ($u \in [0, U)$).
    Matrix linear_filter_;                        ///< Stage-wise unbiased $U \times M$ linear filters for Ordered MMSE-SIC.
    std::vector<double> linear_variance_;         ///< Post-equalization error variance $\nu_u = C_{uu} / \gamma_u = \operatorname{SINR}_u^{-1}$.
    Matrix qr_vectors_;                           ///< Temporary column-major Householder reflectors (cleared post-setup).
    Matrix qr_qh_;                                ///< Phase-rotated $\mathbf{Q}^H \in \mathbb{C}^{U \times M}$ ensuring real $R_{kk} \ge 0$.
    Matrix qr_upper_;                             ///< Gauge-rotated upper-triangular factor $\mathbf{R} \in \mathbb{C}^{U \times U}$.
    std::vector<double> packed_upper_;            ///< Interleaved `(re, im)` copy of `qr_upper_` for C-ABI tree kernels.
    std::vector<double> packed_covariance_;       ///< Interleaved `(re, im)` copy of `gaussian_covariance_` for COIL kernels.
    std::vector<double> packed_symbols_;          ///< Interleaved `(re, im)` copy of `constellation_.symbols`.
    std::vector<int> inphase_bit_positions_;      ///< Even symbol bit indices $\{0, 2, \dots\}$ modulated on the I-axis PAM level.
    std::vector<int> quadrature_bit_positions_;   ///< Odd symbol bit indices $\{1, 3, \dots\}$ modulated on the Q-axis PAM level.
    std::vector<int> inphase_bit_values_;         ///< Flattened `[pam_idx * (Q_m/2) + b]` Gray bit table for I-axis levels.
    std::vector<int> quadrature_bit_values_;      ///< Flattened `[pam_idx * (Q_m/2) + b]` Gray bit table for Q-axis levels.
    std::shared_ptr<const AdvancedPrep> advanced_;///< Immutable per-tone state for `mimo_advanced.cpp` methods.
    Complex uniform_symbol_mean_ = 0.0;           ///< Uniform-prior constellation mean ($0$ for symmetric QAM).
    double uniform_symbol_variance_ = 1.0;        ///< Uniform-prior constellation variance ($1$ for unit-energy QAM).
};

} // namespace nr_mimo
