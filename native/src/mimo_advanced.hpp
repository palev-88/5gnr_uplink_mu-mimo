// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file mimo_advanced.hpp
/// @brief Single-pass nonlinear tree-search, subspace-marginalization,
///        matrix-inversion-free linear, and message-passing soft-output MIMO
///        detectors for 3GPP 5G NR PUSCH multi-user reception.
///
/// ### Architectural Scope & Single-Pass BICM Boundary
/// Every detector in this module operates on the narrowband per-resource-element
/// (RE) complex baseband uplink model
///   $$\mathbf{y} = H \mathbf{s} + \mathbf{n}, \qquad
///     \mathbf{y} \in \mathbb{C}^M,\; H \in \mathbb{C}^{M \times U},\;
///     \mathbf{s} \in \mathcal{Q}^U,\; \mathbf{n} \sim \mathcal{CN}(\mathbf{0}, \sigma^2 I_M),$$
/// executing a **single forward detection pass** per RE without outer turbo /
/// iterative detection-and-decoding (IDD) feedback from the QC-LDPC channel
/// decoder. Because no prior bit beliefs are fed back from the decoder, the
/// exhaustive bit-interleaved coded-modulation (BICM) posterior marginalizer
/// (`Method::exact_app` in `mimo_detector.cpp`) forms the exact information-
/// theoretic performance ceiling for every algorithm in this module wherever
/// $|\mathcal{Q}|^U$ is computationally tractable.
///
/// ### Active Monograph & Phase-2 Detector Catalogue
/// Together with the exact Cholesky baseline **Method 1 (`LMMSE`)** and
/// **Method 4 (`EP`)** / **Method 5 (`K-best`)** in `mimo_detector.cpp`, this
/// module provides the advanced detector families evaluated across array scales:
///
/// - **Method 2 — `CG-LMMSE`** (`Method::cg_lmmse`):
///   Matrix-inversion-free Jacobi-preconditioned Conjugate Gradient solver on
///   the regularized $U \times U$ Hermitian normal equations
///   $(I_U + G)\boldsymbol{\mu} = \tilde{\mathbf{z}}$ with
///   $G = \frac{1}{\sigma^2} H^H H$ and $\tilde{\mathbf{z}} = \frac{1}{\sigma^2} H^H \mathbf{y}$
///   (Yin et al., *IEEE JSTSP*, 2014), paired with the `[0/1]` Padé-resummed
///   second-order Schur post-SINR estimator (`prepare_iterative_lmmse`).
/// - **Method 3 — `GS-LMMSE`** (`Method::gs_lmmse`):
///   Forward-sweep Gauss-Seidel relaxation
///   $(D + L_{\text{str}})\boldsymbol{\mu}^{(t)} = \tilde{\mathbf{z}} - L_{\text{str}}^H \boldsymbol{\mu}^{(t-1)}$
///   with zero per-RE divisions and unconditional Ostrowski-Reich spectral
///   convergence $|\lambda|^2 = |z|^2 / (d a + |z|^2) < 1$ on $A \succ 0$
///   (Dai et al., *IEEE TVT*, 2015), sharing the `[0/1]` Padé post-SINR stage.
/// - **Method 6 — `SVD-OAMP`** (`Method::oamp`):
///   Per-tone eigenspace Orthogonal / Vector Approximate Message Passing
///   (Ma and Ping, *IEEE Access*, 2017; Rangan, Schniter, and Fletcher,
///   *IEEE Trans. Inf. Theory*, 2019). Diagonalizes $G_{\text{raw}} = H^H H = V \Xi V^H$
///   once per subcarrier via Rutishauser's cyclic complex Jacobi eigensolver so
///   each per-RE iteration executes in $O(U^2)$ MACs with exact componentwise
///   zero self-feedback ($\partial r_{B,u} / \partial \hat{x}_{A,u} = 0$),
///   double-clipped Stein/Wirtinger divergence, and variance-domain state evolution.
/// - **Method 7 — `AMP`** (`Method::amp`):
///   Matrix-free Bayesian Approximate Message Passing in $2 M U$ complex MACs
///   per iteration with the scalar Marchenko-Pastur Onsager reaction term
///   $\frac{\bar{g} U \bar{v}^{(t)}}{\tau_{\text{res}}^{(t-1)}} \mathbf{z}_{\text{res}}^{(t-1)}$
///   (Donoho, Maleki, and Montanari, *PNAS*, 2009; Jeon et al., *IEEE ISIT*, 2015),
///   included both as an $O(M U)$ i.i.d.-Rayleigh benchmark and to demonstrate
///   why rank-$U$ Jacobian mismatch drives Onsager divergence on spatially
///   correlated 3GPP planar-array multipath channels.
/// - **Tree & Subspace Nonlinear Detectors** (`STS-SD`, `LFSD`, `FlexCore`, `SUMIS`):
///   - `Method::sts_sphere` (**STS-SD**): Single-Tree-Search depth-first
///     Schnorr-Euchner sphere decoder with dynamic LLR-clipping radius tightening
///     and deterministic per-RE node budget (Studer, Burg, and Bölcskei,
///     *IEEE JSAC*, vol. 26, no. 2, Feb. 2008).
///   - `Method::lfsd` (**LFSD**): List Fixed-Complexity Sphere Decoder combining
///     exhaustive $|\mathcal{Q}|$-ary branching on the `fsd_full_levels`
///     worst-conditioned root layers with $O(1)$ 1-D PAM slicing below
///     (Barbero and Thompson, *IEEE TWC* / *IEEE TVT*, 2008).
///   - `Method::flexcore` (**FlexCore**): Parallel-path tree detector scheduled
///     from an analytical symbol-error position-vector probability model
///     (Husmann, Georgis, Nikitopoulos, and Jamieson, *USENIX NSDI*, 2017),
///     adapted here to soft leaf-list LLR extraction with prefix-sharing Young
///     tableaus.
///   - `Method::sumis` (**SUMIS**): Two-stage Subspace Marginalization with
///     Interference Suppression in the $2U$-dimensional real PAM domain
///     (Čirkić and Larsson, *IEEE Trans. Signal Process.*, vol. 62, no. 2,
///     Jan. 2014), reformulated via a singularity-free $O(U^3)$ global Gram
///     inverse and rank-$n_s$ Woodbury downdate.
///
/// ### Archived Phase-1 Diagnostic Baselines (Companion `mimo_detector` / `mimo_study`)
/// Five additional detectors remain callable in `mimo_detector.cpp` and
/// `mimo_study.cpp` for historical Phase-1 reproduction, but were screened out
/// of the Phase-2 scalable single-pass candidate set for distinct mathematical
/// and complexity reasons:
/// 1. **Ordered MMSE-SIC** (`Method::ordered_mmse_sic`): Hard-sliced successive
///    interference cancellation suffers from decision-error propagation and
///    uncalibrated residual interference variance, generating severe LLR
///    overconfidence ($> 5 \times 10^3$ wrong-sign $|L| \ge 50$ bits per million
///    at $16\text{ dB}$ on CDL-C) and falling below linear `LMMSE` in coded goodput.
/// 2. **Soft MMSE-PIC IDD** (`Method::soft_mmse_pic`): Turbo iterative detection
///    and decoding requires multiple outer detector-LDPC passes per slot,
///    multiplying latency and decoder buffer traffic while violating the
///    single-pass BICM boundary bounded by `exact_app`.
/// 3. **DARE** (`Method::dare`): Decision-Aided Region Enumeration prunes
///    breadth-first tree expansion by a fixed normalized radius $\Delta$; under
///    frequency-selective fading and near-far power spread, a static $\Delta$
///    either prunes valid counter-hypotheses (degrading soft LLRs well below
///    `K-best`) or degenerates toward exponential tree expansion.
/// 4. **NKR / Adaptive NKR** (`Method::nkr`, `Method::adaptive_nkr`): Depth-first
///    quadrant-bound sphere search without Studer's single-tree LLR-clipping
///    radius contraction lacks a polynomial worst-case complexity bound,
///    frequently exhausting the per-RE evaluation cap on ill-conditioned
///    subcarriers and falling back to fixed-width `K-best`.
/// 5. **Coupled / Marginal COIL** (`Method::coil`, `Method::coil_exact_pair`):
///    Maximum-spanning-tree pairwise Ising bit couplings link variables across
///    distinct UEs into a joint multi-codeword factor graph, preventing
///    independent per-UE QC-circulant min-sum vectorization and syndrome early
///    stopping, requiring multi-second joint sum-product sweeps per slot, and
///    confounding detector gains with SPA-versus-NMS check-rule differences.
///
/// @note Internal to the `isac_mimo` library; `isac::mimo::Detector` owns the
///       immutable per-tone `AdvancedPrep` state and dispatches per-RE calls.

#include "nr_mimo/mimo_detector.hpp"

#include <memory>

namespace isac::mimo {

struct AdvancedPrep;
struct TreeModel;

/// @brief Return `true` if `method` is handled by the `mimo_advanced` module
///        (`sts_sphere`, `lfsd`, `flexcore`, `sumis`, `cg_lmmse`, `gs_lmmse`,
///        `oamp`, or `amp`).
bool is_advanced(Method method);

/// @brief Compute the unnormalized $U \times U$ Hermitian Gram matrix $G_{\text{raw}} = H^H H$.
///
/// Accumulates rank-1 outer products row-by-row across the $M$ receive antennas
/// of the row-major $M \times U$ `channel` matrix so inner loops traverse memory
/// at unit stride in L1 cache. Evaluates only the lower triangle $(r \ge c)$ in
/// $\frac{1}{2} M U (U + 1)$ complex multiply-accumulates (CMACs) and mirrors
/// the strictly upper triangle by Hermitian conjugation $G_{cr} = G_{rc}^*$.
///
/// @param channel Complex baseband channel matrix $H \in \mathbb{C}^{M \times U}$
///                (row-major: receive antenna major, spatial layer minor).
/// @return Hermitian positive-semidefinite Gram matrix $H^H H \in \mathbb{C}^{U \times U}$.
Matrix hermitian_gram(const Matrix& channel);

/// @brief Build a shared Sorted QR Decomposition (SQRD) tree model $H \Pi = Q R$ on one tone.
///
/// Shared across `Method::sts_sphere`, `Method::flexcore`, and `Method::k_best`
/// via `ToneShared` when multiple tree detectors evaluate the same subcarrier,
/// amortizing the $O(M U^2)$ modified Gram-Schmidt orthogonalization.
std::shared_ptr<const TreeModel> make_sorted_qr(const Matrix& channel);

/// @brief Project a received antenna vector $\mathbf{y} \in \mathbb{C}^M$ onto
///        the QR orthonormal basis $\tilde{\mathbf{y}} = Q^H \mathbf{y} \in \mathbb{C}^U$
///        in $M U$ CMACs.
std::vector<Complex> project_tree(const TreeModel& tree, const std::vector<Complex>& received);

/// @brief Prepare immutable channel- and noise-dependent state for one tone.
///
/// Executed once per subcarrier coherence interval and amortized across all
/// scheduled data OFDM symbols sharing that tone's channel estimate. Accepts
/// optional precomputed $H^H H$ and SQRD factors when shared across multiple
/// detectors in a paired benchmark.
///
/// @param method            Target advanced detector (`sts_sphere`, `lfsd`, `flexcore`,
///                          `sumis`, `cg_lmmse`, `gs_lmmse`, `oamp`, or `amp`).
/// @param channel           Channel matrix $H \in \mathbb{C}^{M \times U}$ on this tone.
/// @param noise             Effective complex AWGN + CSI-error variance $\sigma^2$ per antenna.
/// @param qam               3GPP TS 38.211 square QAM constellation ($Q_m \in \{2,4,6,8\}$).
/// @param options           Detector hyperparameters (node budget, solver sweeps, clips, floors).
/// @param precomputed_gram  Optional pointer to $H^H H \in \mathbb{C}^{U \times U}$.
/// @param precomputed_sqrd  Optional shared SQRD `TreeModel` for `sts_sphere` / `flexcore`.
/// @throws std::invalid_argument on unsupported dimensions or invalid option bounds.
std::shared_ptr<const AdvancedPrep> prepare_advanced(
    Method method, const Matrix& channel, double noise, const Constellation& qam,
    const DetectorOptions& options, const Matrix* precomputed_gram = nullptr,
    std::shared_ptr<const TreeModel> precomputed_sqrd = nullptr);

/// @brief Detect one resource element and populate layer-major, MSB-first bit LLRs.
///
/// Positive LLRs favor bit `0`:
///   $$\text{LLR}(b_{u,q}) = \log \frac{P(b_{u,q} = 0 \mid \mathbf{y}, H)}{P(b_{u,q} = 1 \mid \mathbf{y}, H)}.$$
/// Also populates `result.distance_evaluations`, `result.candidate_vectors`,
/// `result.rejected_sites`, and `result.used_fallback` for complexity and
/// numerical-stability telemetry.
///
/// @param method               Target advanced detector.
/// @param prep                 Per-tone state returned by `prepare_advanced()`.
/// @param received             Received antenna vector $\mathbf{y} \in \mathbb{C}^M$ on this RE.
/// @param channel              Channel matrix $H \in \mathbb{C}^{M \times U}$ on this tone.
/// @param noise                Effective complex noise variance $\sigma^2$ per receive antenna.
/// @param qam                  3GPP square QAM constellation.
/// @param options              Detector hyperparameters.
/// @param result               Output container receiving `llrs` and complexity counters.
/// @param precomputed_sqrd_z   Optional shared $\tilde{\mathbf{y}} = Q^H \mathbf{y} \in \mathbb{C}^U$.
/// @param precomputed_matched  Optional shared matched filter $H^H \mathbf{y} \in \mathbb{C}^U$.
void detect_advanced(Method method, const AdvancedPrep& prep, const std::vector<Complex>& received,
                     const Matrix& channel, double noise, const Constellation& qam,
                     const DetectorOptions& options, Detection& result,
                     const std::vector<Complex>* precomputed_sqrd_z = nullptr,
                     const std::vector<Complex>* precomputed_matched = nullptr);

} // namespace isac::mimo
