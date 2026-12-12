// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file spatial_channel.hpp
/// @brief Ray-based 3GPP / DeepMIMO spatial frequency-selective channel synthesis,
///        Type-1 DM-RS Walsh/comb channel smoothing, scalar in-band noise sensing,
///        and spatial signal/interference covariance estimation and Cholesky whitening.
///
/// ### Physical & Algorithmic Scope (Monograph Sections 2 & 3)
/// - **Propagation Synthesis (Section 2.2):** Models uplink reception on a half-wavelength
///   uniform planar base-station array (UPA) from single-antenna UEs under static slot
///   reciprocity. Provides both an exact per-ray geometric-progression renderer
///   (`spatial_frequency_channels`) and a separable row/column local Taylor-tile renderer
///   (`spatial_frequency_channels_tiled`, $< 10^{-15}$ relative per-ray error over 24-tone tiles).
/// - **DM-RS Channel Estimation (Section 3.2):** Implements pilot-only LMMSE/Wiener smoothing
///   (`estimate_frequency_channel`) and zero-prior single-slot Sparse Bayesian Learning
///   (`estimate_nonparametric_eb_channel`), exploiting orthogonal Type-1 DM-RS comb and
///   Walsh time covers to decouple multi-user estimation into exact $12 \times 12$ subsystems.
/// - **Scalar & Spatial Covariance Estimation (Sections 3.3--3.4):** Implements spare-port
///   in-band scalar noise sensing (`unused_dmrs_port_noise`), single-pass pilot-residual
///   RBLW/OAS shrinkage (`estimate_spatial_noise_covariance`), and $T_{\mathrm{d}}$-snapshot
///   data-domain extensions (`estimate_signal_covariance`, `estimate_sigcov_sub_noise_covariance`,
///   `decontaminate_signal_subspace_and_covariance`, `estimate_dd_data_noise_covariance`),
///   paired with lower-triangular Cholesky forward-substitution whitening (`L_w^{-1}`).

#include "nr_mimo/mimo_detector.hpp"
#include <array>
#include <istream>

namespace isac::mimo {

/// @brief Single multipath ray component in global BS panel coordinates.
struct SpatialPath {
    double power_db = 0.0;
    double phase_degrees = 0.0;
    double azimuth_degrees = 0.0;
    double polar_degrees = 0.0;
    double delay_seconds = 0.0;
};

/// @brief Ray cluster collection and 3-D position for one UE link.
struct SpatialUser {
    std::uint64_t dataset_row = 0;
    std::array<double, 3> position{};
    std::vector<SpatialPath> paths;
};

/// @brief Multi-group bank of spatial ray links plus calibration PDP prior.
struct SpatialRayBank {
    std::size_t groups = 0;
    std::size_t users = 0;
    double power_reference = 0.0;
    double panel_yaw_degrees = 0.0;
    std::vector<std::pair<double, double>> delay_prior; ///< `(normalized_weight, excess_delay_s)` pairs.
    std::array<std::vector<SpatialUser>, 2> profiles;
};

SpatialRayBank read_spatial_ray_bank(std::istream& input);
bool prefer_tiled_spatial_backend(const SpatialRayBank& bank, std::size_t profile, std::size_t group,
                                  std::size_t antennas, std::size_t subcarriers);

/// @brief Direct per-ray frequency-domain channel renderer ($H[k] \in \mathbb{C}^{M \times U}$).
///
/// Static TDD reciprocity: the BS departure steering vector is transposed into
/// the uplink receive column for each UE. Re-anchors uniform-grid phasor
/// recurrences every 128 subcarriers to prevent floating-point drift.
std::vector<Matrix> spatial_frequency_channels(const SpatialRayBank& bank,
    std::size_t profile, std::size_t group, std::size_t antennas, std::size_t subcarriers,
    double first_frequency_hz, double spacing_hz, bool equalized_long_term_power,
    std::size_t horizontal_elements = 0, double carrier_hz = 0.0);

/// @brief Separable row/column local Taylor-tile channel renderer (up to 1,024 antennas).
///
/// Expands only the narrowband aperture-squint phase across 24-subcarrier tiles
/// (choosing Taylor order $\ge 5$ until $x^n / n! < 10^{-15}$) while keeping the
/// path-delay phase $e^{-j 2\pi f \tau}$ exact on every tone.
std::vector<Matrix> spatial_frequency_channels_tiled(const SpatialRayBank& bank,
    std::size_t profile, std::size_t group, std::size_t antennas, std::size_t subcarriers,
    double first_frequency_hz, double spacing_hz, bool equalized_long_term_power,
    double carrier_hz);

/// @brief Build the $K \times K$ Hermitian Toeplitz frequency correlation matrix
///        from the bank's normalized delay prior.
Matrix calibrated_frequency_covariance(const SpatialRayBank& bank,
                                       std::size_t subcarriers, double spacing_hz);

/// @brief Output of pilot-only frequency-selective channel estimation across $K$ tones.
struct FrequencyChannelEstimate {
    std::vector<Matrix> channel;              ///< Estimated $\hat{H}[k] \in \mathbb{C}^{M \times U}$ per tone.
    std::vector<double> effective_noise;      ///< Thermal variance + summed per-UE CSI error variance per tone.
    std::vector<double> coefficient_variance; ///< Posterior MSE per coefficient (`tone * U + user`).
};

/// @brief Estimate thermal noise variance by differencing two repeated DM-RS symbols
///        sharing a common time cover across active ports.
double repeated_dmrs_noise(const Matrix& pilots, const Matrix& received);

/// @brief Sinc-kernel Hermitian Toeplitz frequency correlation for a uniform
///        power-delay profile on `[0, support_s]`.
Matrix uniform_delay_covariance(std::size_t tones, double spacing_hz, double support_s);

/// @brief Bundle-averaged least-squares DM-RS estimator with linear tone interpolation.
FrequencyChannelEstimate interpolate_dmrs_ls(const Matrix& pilots, const Matrix& received,
                                             double thermal);

/// @brief Pilot-only MMSE/Wiener frequency-domain channel estimator.
///
/// Uses a disjoint calibration covariance (`frequency_covariance`), caller-measured
/// noise variance (`estimated_thermal`), and long-term per-UE power priors
/// (`prior_powers`). Instantaneous test-link ray delays or powers never enter
/// the estimator.
FrequencyChannelEstimate estimate_frequency_channel(const Matrix& pilots,
    const Matrix& observations, const Matrix& frequency_covariance,
    double estimated_thermal, const std::vector<double>& prior_powers);

/// @brief Zero-prior non-parametric Empirical-Bayes (Type-II ML / SBL) delay-tap
///        Wiener channel estimator.
///
/// Places 25 free non-negative delay-tap variances across `[0, 0.09 / spacing_hz]`
/// (`3.0 us` at 30 kHz SCS, strictly inside the Type-1 FD-OCC unambiguous delay
/// window `1 / (8 * spacing_hz)`), initialized uniformly (`prior_powers[u] / 25`),
/// and runs 10 monotonic convex-bounding Type-II ML updates on each decoupled
/// component's `S_c x S_c` antenna sample covariance before computing per-UE
/// Wiener interpolation weights and posterior MSE across all `frequencies` tones.
FrequencyChannelEstimate estimate_nonparametric_eb_channel(const Matrix& pilots,
    const Matrix& observations, std::size_t frequencies, double spacing_hz,
    double estimated_thermal, const std::vector<double>& prior_powers);

/// @brief Fixed-regularizer delay-shifted sinc MMSE pilot channel estimator baseline
///        (Monograph Section 3.4.2, Remark 3.1).
///
/// Estimates mean propagation delay and RMS delay spread from bundle-LS pilot
/// autocorrelation across frequency lag $P_{\mathrm{lag}} = 4$, builds a delay-shifted
/// $\operatorname{sinc}(\Delta f \cdot W)$ Toeplitz frequency correlation matrix with
/// $W = \operatorname{clip}(\sqrt{12}\hat{\tau}_{\mathrm{rms}}, [0.1\,\mu\text{s}, 2.34\,\mu\text{s}])$,
/// and runs pilot-only MMSE smoothing at a fixed nominal noise regularizer
/// (`regularizer_n0 = 1e-3`, corresponding to a $30\text{ dB}$ nominal design SNR).
FrequencyChannelEstimate estimate_cuphy_delay_sinc_channel(const Matrix& pilots,
    const Matrix& observations, std::size_t frequencies, double spacing_hz,
    const std::vector<double>& prior_powers, double regularizer_n0 = 1.0e-3);

/// @brief Estimate in-band scalar noise-plus-interference variance by projecting
///        received DM-RS observations onto unoccupied orthogonal Type-1 DM-RS port
///        columns ($u' \in \{U, \dots, P_{\mathrm{ports}}-1\}$) on each 8-tone bundle
///        (Monograph Section 3.3, Model N2).
double unused_dmrs_port_noise(const Matrix& full_port_pilots,
                              std::size_t active_users,
                              const Matrix& pilot_observations);

/// @brief Spatial noise-plus-interference covariance regularization rule (Section 3.4.2).
enum class SpatialShrinkage {
    diagonal_dmrs, ///< Per-antenna diagonal residual variance, zeroing off-diagonals (Model N3).
    unshrunk,      ///< Raw sample covariance + $\epsilon_{\mathrm{reg}} I_M$, $\rho = 0$ (Model N4).
    rblw,          ///< Rao-Blackwell Ledoit-Wolf Frobenius-MSE analytical shrinkage (Model N5).
    oas,           ///< Oracle Approximating Shrinkage towards scaled identity (Models N5/N6/E1-E3).
    /// RBLW weight re-derived for circularly symmetric complex Gaussian snapshots:
    /// $\rho = (t_1^2 - t_2/T) / ((T + 1)(t_2 - t_1^2/M))$ (real form: Chen et al. 2010).
    rblw_complex,
    /// OAS weight re-derived for circularly symmetric complex Gaussian snapshots:
    /// $\rho = (t_1^2 - t_2/M) / ((T - 1/M)(t_2 - t_1^2/M))$ (real form: Chen et al. 2010).
    oas_complex
};

/// @brief Map a real-moment shrinkage rule to its complex-moment counterpart
///        (`rblw -> rblw_complex`, `oas -> oas_complex`); other rules are returned unchanged.
inline SpatialShrinkage complex_moment_variant(SpatialShrinkage mode) {
    if (mode == SpatialShrinkage::rblw) return SpatialShrinkage::rblw_complex;
    if (mode == SpatialShrinkage::oas) return SpatialShrinkage::oas_complex;
    return mode;
}

/// @brief Estimated $M \times M$ spatial noise-plus-interference covariance and Cholesky factor.
struct SpatialNoiseCovariance {
    Matrix covariance;     ///< Hermitian positive-definite shrunk covariance $\hat{R}_{\mathrm{shrunk}} \in \mathbb{C}^{M \times M}$.
    Matrix cholesky_lower; ///< Lower-triangular Cholesky factor $L_w$ with $L_w L_w^H = \hat{R}_{\mathrm{shrunk}}$.
    double shrinkage_rho = 0.0;
    double mean_diagonal = 0.0;
    std::size_t sample_count = 0;
};

/// @brief Apply the diagonal stabilization and shrinkage rule `mode` to a Hermitian
///        sample covariance formed from `sample_count` snapshots and factor the result.
///        Exposed for unit tests and offline studies; the estimators below call the same routine.
SpatialNoiseCovariance shrink_sample_covariance(
    Matrix sample_covariance, std::size_t sample_count,
    SpatialShrinkage mode, double regularizer = 1.0e-5);

/// @brief Estimate the $M \times M$ spatial noise-plus-interference covariance over
///        tones `[tone_begin, tone_end)` across all DM-RS OFDM symbols in the slot.
SpatialNoiseCovariance estimate_spatial_noise_covariance(
    const Matrix& pilots, const Matrix& pilot_observations,
    const std::vector<Matrix>& estimated_channels,
    std::size_t tone_begin, std::size_t tone_end,
    SpatialShrinkage mode, double regularizer = 1.0e-5);

/// @brief Estimate the $M \times M$ received data-symbol signal covariance
///        $\hat{R}_{yy,b} = \frac{1}{T_{\mathrm{d}}}\sum_{s,f} y[s,f] y[s,f]^H$
///        over tones `[tone_begin, tone_end)` across all PUSCH data OFDM symbols.
Matrix estimate_signal_covariance(
    const Matrix& data_observations, std::size_t frequencies,
    std::size_t tone_begin, std::size_t tone_end);

/// @brief Estimate the $M \times M$ spatial interference-plus-noise covariance via
///        signal-covariance subtraction $\mathcal{P}_{\succeq}(\hat{R}_{yy,b} - \hat{R}_{\mathrm{sig},b})$
///        followed by RBLW/OAS shrinkage across $T_{\mathrm{d}}$ data REs.
SpatialNoiseCovariance estimate_sigcov_sub_noise_covariance(
    const Matrix& data_observations,
    const std::vector<Matrix>& estimated_channels,
    std::size_t tone_begin, std::size_t tone_end,
    SpatialShrinkage mode = SpatialShrinkage::oas,
    double regularizer = 1.0e-5);

/// @brief Estimate the $M \times M$ spatial interference-plus-noise covariance via
///        two-stage variance-corrected decision-directed data residuals across $T_{\mathrm{d}}$ data REs:
///        $\mathcal{P}_{\succeq}(\frac{1}{T_{\mathrm{d}}}\sum [(y - \hat{H}\bar{s})(y - \hat{H}\bar{s})^H - \hat{H}\operatorname{diag}(v)\hat{H}^H])$.
SpatialNoiseCovariance estimate_dd_data_noise_covariance(
    const Matrix& data_observations,
    const std::vector<Matrix>& estimated_channels,
    const SpatialNoiseCovariance& stage1_cov,
    const std::vector<double>& stage1_tone_noise_scale,
    const Constellation& qam,
    std::size_t tone_begin, std::size_t tone_end,
    SpatialShrinkage mode = SpatialShrinkage::oas,
    double regularizer = 1.0e-5);

/// @brief Output of blind signal-subspace pilot decontamination (`Yin-Gesbert` / `Mueller-Vehkapera`).
struct SubspaceDecontaminationResult {
    std::vector<Matrix> decontaminated_channels; ///< $\hat{P}_S \hat{H}[f]$ projected onto top-$U$ eigenvectors of $\hat{R}_{yy}$.
    SpatialNoiseCovariance noise_covariance;     ///< Shrunk complementary interference-plus-noise covariance on $\hat{U}_{\perp}$.
    double tail_noise_variance = 0.0;            ///< Estimated clean noise floor from lower noise-subspace eigenvalues.
};

/// @brief Perform blind signal-subspace pilot decontamination and complementary
///        interference-covariance estimation from the slot's received data covariance $\hat{R}_{yy}$.
SubspaceDecontaminationResult decontaminate_signal_subspace_and_covariance(
    const Matrix& data_observations,
    const std::vector<Matrix>& estimated_channels,
    SpatialShrinkage mode = SpatialShrinkage::oas,
    double regularizer = 1.0e-5);

/// @brief Solve $L_w \tilde{y} = y$ by lower-triangular forward substitution ($\frac{1}{2}M^2$ CMACs).
std::vector<Complex> whiten_observation_vector(const Matrix& cholesky_lower,
                                               const std::vector<Complex>& observation);

/// @brief Solve $L_w \tilde{H} = H$ column-by-column by forward substitution ($\frac{1}{2}M^2 U$ CMACs).
Matrix whiten_channel_matrix(const Matrix& cholesky_lower, const Matrix& channel);

} // namespace isac::mimo
