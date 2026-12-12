// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
/// @file spatial_channel.cpp
/// @brief Ray-bank binary I/O, direct and Taylor-tiled frequency-domain UPA
///        channel synthesis, block-diagonal Type-1 DM-RS channel estimation
///        (known-PDP Wiener, single-slot Empirical-Bayes SBL, bundle-LS, and
///        delay-shifted sinc), spare-port in-band scalar noise sensing, and
///        spatial signal/interference covariance estimation and whitening.
///
/// ### Cross-Reference to Monograph Equations
/// - **Section 2.2 (UPA Spatial Channels):** `spatial_frequency_channels()` and
///   `spatial_frequency_channels_tiled()` implement exact half-wavelength planar
///   array steering with fractional-bandwidth aperture squint $(1 + f_f / f_c)$.
/// - **Section 3.2 (DM-RS Channel Estimation):** `estimate_frequency_channel()`
///   and `estimate_nonparametric_eb_channel()` perform per-tone Gold de-spinning,
///   unitary $S_{\mathrm{p}}$-point Walsh-Hadamard time-cover projection, comb
///   connected-component discovery, Wipf-Nagarajan Type-II ML delay-covariance
///   learning, and $12 \times 12$ Cholesky Wiener frequency interpolation.
/// - **Section 3.3 (Scalar Noise Sensing):** `repeated_dmrs_noise()` and
///   `unused_dmrs_port_noise()` measure in-band pilot-band disturbance power.
/// - **Section 3.4 & Section 4.3 (Spatial Covariance & Pre-Whitening):**
///   `estimate_spatial_noise_covariance()` (Models N3--N6),
///   `estimate_signal_covariance()`, `estimate_sigcov_sub_noise_covariance()` (E1),
///   `decontaminate_signal_subspace_and_covariance()` (E2),
///   `estimate_dd_data_noise_covariance()` (E3), and `whiten_*()` (`L_w^{-1}`).

#include "nr_mimo/spatial_channel.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

namespace isac::mimo {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Read a little-endian unsigned integer of `bytes` bytes.
std::uint64_t read_integer(std::istream& input, int bytes) {
    std::uint64_t value = 0;
    for (int byte = 0; byte < bytes; ++byte) {
        const int next = input.get();
        if (next < 0) {
            throw std::runtime_error("Truncated ray bank");
        }
        value |= static_cast<std::uint64_t>(next) << (8 * byte);
    }
    return value;
}

/// Read a little-endian IEEE-754 double and reject non-finite values.
double read_number(std::istream& input) {
    const auto bits = read_integer(input, 8);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) {
        throw std::runtime_error("Nonfinite ray-bank value");
    }
    return value;
}

} // namespace

// ============================================================================
// 1. Binary Ray-Bank Deserialization (`ISACRAY1` Format)
// ============================================================================

/// Read an `ISACRAY1` binary ray bank:
///   - 8-byte magic `"ISACRAY1"`, `groups` (uint32), `users` (uint32, must be 16),
///     `prior_count` (uint32), `power_reference` (double), `panel_yaw_degrees` (double);
///   - `prior_count` pairs of `(normalized_weight, excess_delay_seconds)` summing to 1.0
///     (derived strictly from calibration locations disjoint from evaluation drops);
///   - Two link profiles (`0 = LOS`, `1 = NLOS`), each holding `groups * users` UE links
///     with 3-D coordinates and up to 2,048 multipath ray tuples `(power_db, phase, az, el, delay)`.
SpatialRayBank read_spatial_ray_bank(std::istream& input) {
    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    if (std::memcmp(magic.data(), "ISACRAY1", 8) != 0) {
        throw std::runtime_error("Invalid ray-bank header");
    }
    SpatialRayBank bank;
    bank.groups = read_integer(input, 4);
    bank.users = read_integer(input, 4);
    const auto prior_count = read_integer(input, 4);
    bank.power_reference = read_number(input);
    bank.panel_yaw_degrees = read_number(input);
    if (bank.groups < 1 || bank.groups > 256 || bank.users != 16 || prior_count < 1
        || prior_count > 100000 || bank.power_reference <= 0.0) {
        throw std::runtime_error("Unsupported ray-bank geometry");
    }
    double prior_sum = 0.0;
    for (std::size_t index = 0; index < prior_count; ++index) {
        const double weight = read_number(input);
        const double delay = read_number(input);
        if (weight < 0.0 || delay < 0.0) {
            throw std::runtime_error("Invalid calibration prior");
        }
        bank.delay_prior.emplace_back(weight, delay);
        prior_sum += weight;
    }
    if (std::abs(prior_sum - 1.0) > 1e-8) {
        throw std::runtime_error("Unnormalized calibration prior");
    }
    for (auto& profile : bank.profiles) {
        profile.resize(bank.groups * bank.users);
        for (auto& user : profile) {
            user.dataset_row = read_integer(input, 8);
            for (double& coordinate : user.position) {
                coordinate = read_number(input);
            }
            const auto count = read_integer(input, 4);
            if (count < 1 || count > 2048) {
                throw std::runtime_error("Unsupported path count");
            }
            user.paths.resize(count);
            for (auto& path : user.paths) {
                path.power_db = read_number(input);
                path.phase_degrees = read_number(input);
                path.azimuth_degrees = read_number(input);
                path.polar_degrees = read_number(input);
                path.delay_seconds = read_number(input);
            }
        }
    }
    return bank;
}

// ============================================================================
// 2. UPA Multipath Frequency-Domain Channel Synthesis (Monograph Section 2.2)
// ============================================================================

/// Direct per-ray frequency-domain channel synthesis:
///   H_{m,u}[f] = \sum_{r=1}^{R_u} \sqrt{P_{u,r} / P_{\mathrm{ref},u}}
///                * \exp(j\varphi_{u,r} + j\Psi_m(\theta_{u,r}, \phi_{u,r}; f_f) - j 2\pi f_f \tilde{\tau}_{u,r}),
/// where \Psi_m(\theta, \phi; f_f) = \pi (1 + f_f / f_c)(m_h \sin\theta\sin\phi + m_v \cos\theta)
/// retains exact wideband spatial squint across the M_h x M_v half-wavelength planar panel,
/// and \tilde{\tau}_{u,r} = \tau_{u,r} - \min_{r'} \tau_{u,r'} aligns each link to earliest arrival.
std::vector<Matrix> spatial_frequency_channels(
    const SpatialRayBank& bank, std::size_t profile, std::size_t group,
    std::size_t antennas, std::size_t subcarriers, double first_frequency,
    double spacing, bool equalized, std::size_t horizontal_elements, double carrier_hz) {
    if (profile > 1 || group >= bank.groups || antennas < 1 || antennas > 1024
        || subcarriers < 1 || subcarriers > 8192 || !std::isfinite(first_frequency)
        || !(spacing > 0.0) || carrier_hz < 0.0 || !std::isfinite(carrier_hz)) {
        throw std::invalid_argument("Invalid spatial channel dimensions");
    }
    // Factor `antennas = M_h * M_v` as close to square as possible when `horizontal_elements == 0`
    // (producing 2x2, 4x4, 8x8, and 16x16 UPAs for M in {4, 16, 64, 256}).
    std::size_t horizontal = horizontal_elements;
    if (!horizontal) {
        horizontal = static_cast<std::size_t>(std::sqrt(antennas));
        while (antennas % horizontal) {
            --horizontal;
        }
    }
    if (horizontal > antennas || antennas % horizontal) {
        throw std::invalid_argument("Array dimensions must multiply to antenna count");
    }

    std::vector<Matrix> result(subcarriers, Matrix(antennas, bank.users));
    const double yaw = bank.panel_yaw_degrees * kPi / 180.0;

    // Accumulate each user's [antenna x subcarrier] response contiguously with
    // frequency as the fastest index, then scatter into the per-tone M x U matrices.
    // Every coefficient sums its rays in identical order, preserving bit-exactness.
    std::vector<Complex> response(antennas * subcarriers);
    for (std::size_t user = 0; user < bank.users; ++user) {
        std::fill(response.begin(), response.end(), Complex{});
        const auto& link = bank.profiles[profile][group * bank.users + user];
        double first_delay = std::numeric_limits<double>::infinity();
        double power = 0.0;
        double last_delay = 0.0;
        for (const auto& path : link.paths) {
            first_delay = std::min(first_delay, path.delay_seconds);
            last_delay = std::max(last_delay, path.delay_seconds);
            power += std::pow(10.0, path.power_db / 10.0);
        }
        if (!std::isfinite(last_delay - first_delay) || !(power > 0.0)) {
            throw std::runtime_error("Invalid ray support or power");
        }
        // `equalized == true` normalizes total multipath ray energy of link `u` to unity;
        // `equalized == false` preserves physical path loss relative to `bank.power_reference`.
        const double reference = equalized ? power : bank.power_reference;
        for (const auto& path : link.paths) {
            const double amplitude = std::pow(10.0, (path.power_db - 10.0 * std::log10(reference)) / 20.0);
            const double polar = path.polar_degrees * kPi / 180.0;
            const double azimuth = path.azimuth_degrees * kPi / 180.0 - yaw;
            const double phase = path.phase_degrees * kPi / 180.0;
            const double excess = path.delay_seconds - first_delay;
            for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
                // Nominal carrier-center half-wavelength UPA phase:
                //   spatial = \pi (m_h \sin\theta\sin\phi + m_v \cos\theta).
                const double spatial = kPi * ((antenna % horizontal) * std::sin(polar) * std::sin(azimuth)
                                            + (antenna / horizontal) * std::cos(polar));
                Complex* row = response.data() + antenna * subcarriers;
                if (carrier_hz > 0.0) {
                    // Uniform frequency-grid phasor recurrence across subcarriers, re-anchored
                    // to `std::polar` every 128 tones so accumulated rounding stays < 1e-15.
                    const auto step = std::polar(1.0, spacing * (spatial / carrier_hz - 2.0 * kPi * excess));
                    Complex value{};
                    for (std::size_t frequency = 0; frequency < subcarriers; ++frequency) {
                        if (frequency % 128 == 0) {
                            const double hz = first_frequency + spacing * frequency;
                            value = std::polar(amplitude,
                                               phase + (1.0 + hz / carrier_hz) * spatial - 2.0 * kPi * hz * excess);
                        }
                        row[frequency] += value;
                        value *= step;
                    }
                    continue;
                }
                for (std::size_t frequency = 0; frequency < subcarriers; ++frequency) {
                    const double hz = first_frequency + spacing * frequency;
                    const double scale = carrier_hz > 0.0 ? 1.0 + hz / carrier_hz : 1.0;
                    if (!(scale > 0.0)) {
                        throw std::invalid_argument("Nonpositive absolute frequency");
                    }
                    row[frequency] += std::polar(amplitude, phase + scale * spatial - 2.0 * kPi * hz * excess);
                }
            }
        }
        for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
            for (std::size_t frequency = 0; frequency < subcarriers; ++frequency) {
                result[frequency](antenna, user) = response[antenna * subcarriers + frequency];
            }
        }
    }
    return result;
}

/// Heuristic backend choice: tiled synthesis for the 256-antenna wideband
/// case, or when the links average at least four rays per delay cluster.
bool prefer_tiled_spatial_backend(const SpatialRayBank& bank, std::size_t profile,
                                  std::size_t group, std::size_t antennas,
                                  std::size_t subcarriers) {
    if (profile > 1 || group >= bank.groups) {
        throw std::invalid_argument("Invalid backend-selection group");
    }
    if (antennas == 256 && subcarriers >= 3168) {
        return true;
    }
    std::size_t rays = 0;
    std::size_t clusters = 0;
    for (std::size_t u = 0; u < bank.users; ++u) {
        std::map<double, int> delays;
        for (const auto& path : bank.profiles[profile][group * bank.users + u].paths) {
            ++rays;
            ++delays[path.delay_seconds];
        }
        clusters += delays.size();
    }
    return rays >= 4 * clusters;
}

/// Separable row/column local Taylor-tile UPA renderer (fast path for 3GPP CDL/UMa
/// clusters where 20 sub-rays share a common cluster propagation delay \tau_c).
///
/// ### Mathematical Idea
/// Within a 24-subcarrier tile centered at offset `center`, decompose each ray's
/// frequency-dependent phase into:
///   1. Tile-center separable UPA steering `exp(j (1 + center/f_c) \Psi_m)`, factored
///      as `vertical_phase[m_v] * horizontal_phase[m_h]` in O(M_h + M_v) trig calls;
///   2. Residual intra-tile aperture squint `exp(j ((f_f - center)/f_c) \Psi_m)`,
///      expanded in an adaptive 5th-to-10th order Taylor polynomial in `relative = (f_f - center)/f_c`
///      whose spatial moments `(j \Psi_m)^n / n!` are summed ONCE across all 20 sub-rays
///      sharing cluster delay `cluster.first`; and
///   3. Exact per-subcarrier propagation-delay phase `exp(-j 2\pi f_f \tilde{\tau}_c)`,
///      evaluated via Horner's rule per tone with < 1e-15 relative error vs. direct `std::polar`.
std::vector<Matrix> spatial_frequency_channels_tiled(
    const SpatialRayBank& bank, std::size_t profile, std::size_t group,
    std::size_t antennas, std::size_t subcarriers, double first_frequency,
    double spacing, bool equalized, double carrier_hz) {
    if (profile > 1 || group >= bank.groups || antennas < 1 || antennas > 1024
        || subcarriers < 1 || subcarriers > 8192 || !std::isfinite(first_frequency)
        || !(spacing > 0.0) || !(carrier_hz > 0.0)) {
        throw std::invalid_argument("Invalid tiled channel parameters");
    }
    std::size_t horizontal = static_cast<std::size_t>(std::sqrt(antennas));
    while (antennas % horizontal) {
        --horizontal;
    }
    const auto vertical = antennas / horizontal;
    // Guard against wideband tiles whose spatial phase Taylor remainder could exceed machine double precision.
    const double maximum_spatial = kPi * std::hypot(double(horizontal - 1), double(vertical - 1));
    constexpr std::size_t kTileWidth = 24;
    if (maximum_spatial * 11.5 * spacing / carrier_hz > 0.02) {
        throw std::invalid_argument("Spatial Taylor tile too wide; use direct channel backend");
    }

    // Select minimum Taylor order >= 5 (up to 10) guaranteeing worst-case truncation error < 1e-15.
    const double max_arg = maximum_spatial * 0.5 * (kTileWidth - 1) * spacing / carrier_hz;
    std::size_t orders = 5;
    for (double term = std::pow(max_arg, 5) / 120.0; orders < 10 && term >= 1e-15; ++orders) {
        term *= max_arg / double(orders + 1);
    }

    std::vector<Matrix> result(subcarriers, Matrix(antennas, bank.users));
    std::vector<double> column_index(antennas);
    std::vector<double> row_index(antennas);
    for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
        column_index[antenna] = double(antenna % horizontal);
        row_index[antenna] = double(antenna / horizontal);
    }

    std::vector<Complex> moments(orders * antennas);
    std::vector<Complex> values(subcarriers * antennas);
    std::vector<Complex> horizontal_phase(horizontal);
    std::vector<Complex> vertical_phase(vertical);
    std::vector<double> spatial(antennas);

    for (std::size_t user = 0; user < bank.users; ++user) {
        const auto& link = bank.profiles[profile][group * bank.users + user];
        std::map<double, std::vector<const SpatialPath*>> clusters;
        double first_delay = std::numeric_limits<double>::infinity();
        double power = 0.0;
        for (const auto& path : link.paths) {
            clusters[path.delay_seconds].push_back(&path);
            first_delay = std::min(first_delay, path.delay_seconds);
            power += std::pow(10.0, path.power_db / 10.0);
        }
        const double reference = equalized ? power : bank.power_reference;
        if (!(reference > 0.0) || clusters.empty()) {
            throw std::invalid_argument("Invalid path power");
        }
        const double reference_db = 10.0 * std::log10(reference);
        std::fill(values.begin(), values.end(), Complex{});

        for (std::size_t start = 0; start < subcarriers; start += kTileWidth) {
            const std::size_t count = std::min(kTileWidth, subcarriers - start);
            const double center = first_frequency + (start + 0.5 * (count - 1)) * spacing;
            const double scale = 1.0 + center / carrier_hz;
            for (const auto& cluster : clusters) {
                std::fill(moments.begin(), moments.end(), Complex{});
                for (const auto* path : cluster.second) {
                    const double amplitude = std::pow(10.0, (path->power_db - reference_db) / 20.0);
                    const double theta = path->polar_degrees * kPi / 180.0;
                    const double phi = (path->azimuth_degrees - bank.panel_yaw_degrees) * kPi / 180.0;
                    const double along_row = kPi * std::sin(theta) * std::sin(phi);
                    const double along_column = kPi * std::cos(theta);
                    // Separable UPA steering at tile center frequency:
                    //   exp(j scale (m_h * along_row + m_v * along_column))
                    //   = horizontal_phase[m_h] * vertical_phase[m_v].
                    for (std::size_t h = 0; h < horizontal; ++h) {
                        horizontal_phase[h] = std::polar(1.0, scale * along_row * double(h));
                    }
                    for (std::size_t v = 0; v < vertical; ++v) {
                        vertical_phase[v] = std::polar(1.0, scale * along_column * double(v));
                    }
                    const Complex base = std::polar(amplitude, path->phase_degrees * kPi / 180.0);
                    for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
                        spatial[antenna] = along_row * column_index[antenna] + along_column * row_index[antenna];
                    }
                    // Accumulate Taylor spatial moments: term_n = term_0 * (j * s_antenna)^n / n!
                    // using the recurrence j * (a + j b) = (-b + j a) without complex multiplies.
                    for (std::size_t v = 0; v < vertical; ++v) {
                        const Complex row_base = base * vertical_phase[v];
                        for (std::size_t h = 0; h < horizontal; ++h) {
                            const std::size_t antenna = v * horizontal + h;
                            Complex term = row_base * horizontal_phase[h];
                            const double s_antenna = spatial[antenna];
                            for (std::size_t order = 0; order < orders; ++order) {
                                moments[order * antennas + antenna] += term;
                                const double factor = s_antenna / double(order + 1);
                                term = Complex{-term.imag() * factor, term.real() * factor};
                            }
                        }
                    }
                }
                // Evaluate polynomial across all tones in the 24-tone tile via Horner's rule,
                // then multiply by the exact cluster propagation-delay phasor exp(-j 2\pi f_f \tau_c).
                const double delay = cluster.first - first_delay;
                for (std::size_t f = 0; f < count; ++f) {
                    const double hz = first_frequency + (start + f) * spacing;
                    const double relative = (hz - center) / carrier_hz;
                    const auto delay_phase = std::polar(1.0, -2.0 * kPi * hz * delay);
                    Complex* out = &values[(start + f) * antennas];
                    const Complex* top = &moments[(orders - 1) * antennas];
                    for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
                        Complex value = top[antenna];
                        for (std::size_t order = orders - 1; order-- > 0;) {
                            value = value * relative + moments[order * antennas + antenna];
                        }
                        out[antenna] += value * delay_phase;
                    }
                }
            }
        }
        for (std::size_t f = 0; f < subcarriers; ++f) {
            for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
                result[f](antenna, user) = values[f * antennas + antenna];
            }
        }
    }
    return result;
}

// ============================================================================
// 3. Prior Frequency Covariances, Simple Noise Differencing, and Bundle-LS
// ============================================================================

/// Construct the F x F Hermitian Toeplitz prior frequency correlation matrix:
///   [R]_{r, c} = \sum_{(\pi_\ell, \tau_\ell)} \pi_\ell \exp(-j 2\pi (r - c) \Delta f \tau_\ell),
/// matching Monograph Eq. (eq:toeplitz_rf) for known/population/pooled PDP priors.
Matrix calibrated_frequency_covariance(const SpatialRayBank& bank, std::size_t subcarriers,
                                       double spacing) {
    if (subcarriers < 1 || subcarriers > 96 || !(spacing > 0.0)) {
        throw std::invalid_argument("Invalid covariance geometry");
    }
    std::vector<Complex> correlation(subcarriers);
    for (std::size_t lag = 0; lag < subcarriers; ++lag) {
        const double phase_per_second = -2.0 * kPi * (lag * spacing);
        for (const auto& [weight, delay] : bank.delay_prior) {
            correlation[lag] += weight * std::polar(1.0, phase_per_second * delay);
        }
    }
    Matrix result(subcarriers, subcarriers);
    for (std::size_t row = 0; row < subcarriers; ++row) {
        for (std::size_t column = 0; column < subcarriers; ++column) {
            result(row, column) = row >= column ? correlation[row - column]
                                                : std::conj(correlation[column - row]);
        }
    }
    return result;
}

/// Estimate pilot-band noise variance by differencing two adjacent DM-RS OFDM
/// symbols when all active ports on tone `k` share the same time-cover sign ratio
/// `rotation = P_u[1, k] / P_u[0, k]` (valid when only a single time cover is occupied).
double repeated_dmrs_noise(const Matrix& pilots, const Matrix& received) {
    if (pilots.rows % 2 || received.rows != pilots.rows || !received.columns) {
        throw std::invalid_argument("Two aligned pilot symbols are required");
    }
    const auto tones = pilots.rows / 2;
    double energy = 0.0;
    std::size_t count = 0;
    for (std::size_t k = 0; k < tones; ++k) {
        Complex rotation{};
        for (std::size_t u = 0; u < pilots.columns; ++u) {
            if (std::abs(pilots(k, u)) < 1e-12) {
                continue;
            }
            const Complex ratio = pilots(k + tones, u) / pilots(k, u);
            if (rotation != Complex{} && std::abs(rotation - ratio) > 1e-10) {
                throw std::invalid_argument("Incompatible time covers for pilot differencing");
            }
            rotation = ratio;
        }
        if (rotation == Complex{}) {
            continue;
        }
        for (std::size_t m = 0; m < received.columns; ++m) {
            energy += std::norm(received(k + tones, m) - rotation * received(k, m))
                    / (1.0 + std::norm(rotation));
            ++count;
        }
    }
    if (!count) {
        throw std::invalid_argument("No active pilots for noise estimation");
    }
    return std::max(1e-15, energy / count);
}

/// Construct the F x F Hermitian Toeplitz correlation matrix of a flat boxcar
/// uniform power-delay profile on `[0, support_s]`:
///   [R]_{i, j} = \int_0^{T} \frac{1}{T} e^{-j 2\pi (i-j)\Delta f \tau} d\tau
///              = e^{-j \pi (i-j)\Delta f T} \operatorname{sinc}(\pi (i-j)\Delta f T),
/// used for the `uniform_cp` channel-estimator prior ablation (Monograph Section 8.7.1).
Matrix uniform_delay_covariance(std::size_t tones, double spacing_hz, double support_s) {
    if (!tones || !(spacing_hz > 0.0) || !(support_s > 0.0)) {
        throw std::invalid_argument("Invalid uniform delay support");
    }
    Matrix result(tones, tones);
    for (std::size_t i = 0; i < tones; ++i) {
        result(i, i) = 1.0;
        for (std::size_t j = 0; j < i; ++j) {
            const double phase = kPi * (i - j) * spacing_hz * support_s;
            result(i, j) = std::polar(1.0, -phase) * (std::sin(phase) / phase);
            result(j, i) = std::conj(result(i, j));
        }
    }
    return result;
}

/// Bundle-averaged least-squares (LS) DM-RS channel estimator with piecewise-linear
/// interpolation across 8-subcarrier (4-comb-tone) FD-OCC bundles (`ls_linear` baseline).
/// Despreads each user's orthogonal cover code across 2 pilot symbols x 8 subcarriers,
/// computes the bundle centroid frequency and LS noise variance `thermal / pilot_energy`,
/// and linearly interpolates between adjacent bundle centroids across all `tones`.
FrequencyChannelEstimate interpolate_dmrs_ls(const Matrix& pilots, const Matrix& received,
                                             double thermal) {
    const auto tones = pilots.rows / 2;
    const auto users = pilots.columns;
    const auto antennas = received.columns;
    if (tones == 0 || tones % 8 || pilots.rows != 2 * tones || received.rows != pilots.rows
        || !users || !antennas || !(thermal > 0.0)) {
        throw std::invalid_argument("Invalid bundle LS geometry");
    }
    const auto bundles = tones / 8;
    FrequencyChannelEstimate result;
    result.channel.assign(tones, Matrix(antennas, users));
    result.effective_noise.assign(tones, thermal);
    result.coefficient_variance.resize(tones * users);

    for (std::size_t u = 0; u < users; ++u) {
        Matrix estimates(bundles, antennas);
        std::vector<double> centers(bundles);
        std::vector<double> variances(bundles);
        for (std::size_t b = 0; b < bundles; ++b) {
            double pilot_energy = 0.0;
            for (std::size_t t = 0; t < 2; ++t) {
                for (std::size_t k = 8 * b; k < 8 * (b + 1); ++k) {
                    const auto p = pilots(t * tones + k, u);
                    pilot_energy += std::norm(p);
                    centers[b] += k * std::norm(p);
                    for (std::size_t m = 0; m < antennas; ++m) {
                        estimates(b, m) += std::conj(p) * received(t * tones + k, m);
                    }
                }
            }
            if (!(pilot_energy > 0.0)) {
                throw std::invalid_argument("Missing frequency-cover bundle");
            }
            centers[b] /= pilot_energy;
            variances[b] = thermal / pilot_energy;
            for (std::size_t m = 0; m < antennas; ++m) {
                estimates(b, m) /= pilot_energy;
            }
        }
        for (std::size_t k = 0; k < tones; ++k) {
            auto upper = std::lower_bound(centers.begin(), centers.end(), static_cast<double>(k));
            const auto hi = std::min<std::size_t>(upper - centers.begin(), bundles - 1);
            const auto lo = (hi == 0 || upper == centers.end()) ? hi : hi - 1;
            const double w = (lo == hi) ? 0.0 : (k - centers[lo]) / (centers[hi] - centers[lo]);
            for (std::size_t m = 0; m < antennas; ++m) {
                result.channel[k](m, u) = (1.0 - w) * estimates(lo, m) + w * estimates(hi, m);
            }
            const double error = (1.0 - w) * (1.0 - w) * variances[lo] + w * w * variances[hi];
            result.coefficient_variance[k * users + u] = error;
            result.effective_noise[k] += error;
        }
    }
    return result;
}

/// @brief Exact pilot-only Wiener/LMMSE frequency-domain channel estimator,
///        accelerated via per-tone unitary Walsh-Hadamard decoupling and
///        connected-component block-diagonal Cholesky factorization.
///
/// ### Mathematical Equivalence Guarantee
/// 1. **Unitary Symbol Rotation:**
///    On each tone $k$, the channel $H[k] \in \mathbb{C}^{M \times U}$ is static
///    across the $S$ DM-RS OFDM symbols (`S in {2, 4, 8}`), while thermal noise
///    across the $S$ symbols is i.i.d. $\mathcal{CN}(0, \sigma^2 I_S)$. Applying
///    any $S \times S$ unitary matrix $V_k$ ($V_k^H V_k = I_S$) to both the
///    known pilot column $p_{:,u}[k]$ and the received antenna matrix $Y[k]$
///    leaves the Gaussian likelihood—and therefore both the LMMSE posterior mean
///    $\hat{H}[k]$ and error covariance—**mathematically invariant**.
/// 2. **Walsh-Cover Decoupling:**
///    In 3GPP NR Type-1 DM-RS, ports on the same comb share a symbol-dependent
///    Gold QPSK sequence multiplied by orthogonal time-domain Walsh covers.
///    De-spinning the reference Gold phase on tone $k$ and applying the normalized
///    $S \times S$ Walsh-Hadamard transform collapses each time-cover group onto
///    a single transformed row per comb tone!
/// 3. **Block-Diagonal Connected Components + Cache-Friendly Projection:**
///    A breadth-first search on the bipartite `(transformed_row, user_port)`
///    support graph partitions the global $S K \times S K$ pilot covariance
///    into independent $S_c \times S_c$ blocks (e.g., 16 decoupled $12 \times 12$
///    blocks instead of one $192 \times 192$ dense system at $U = 48$, $K = 24$),
///    and applies the solved conjugate Wiener weights via contiguous L1-resident
///    row accumulations across all $M$ antennas.
FrequencyChannelEstimate estimate_frequency_channel(
    const Matrix& pilots, const Matrix& observations, const Matrix& covariance,
    double thermal, const std::vector<double>& powers) {
    const std::size_t frequencies = covariance.rows;
    const std::size_t total_samples = pilots.rows;
    const std::size_t users = pilots.columns;

    if (frequencies < 1 || covariance.columns != frequencies
        || total_samples < 2 * frequencies || total_samples % frequencies != 0
        || observations.rows != total_samples || powers.size() != users
        || observations.columns < 1 || !(thermal > 0.0) || !std::isfinite(thermal)) {
        throw std::invalid_argument("Invalid frequency-estimator input");
    }
    for (std::size_t user = 0; user < users; ++user) {
        if (!(powers[user] > 0.0) || !std::isfinite(powers[user])) {
            throw std::invalid_argument("Invalid prior power");
        }
    }

    const std::size_t dmrs_symbols = total_samples / frequencies;
    const std::size_t antennas = observations.columns;

    // 1. Apply unitary per-tone phase de-spin + normalized Walsh-Hadamard transform
    //    whenever `dmrs_symbols` is a power of two up to 16.
    const bool walsh_capable = ((dmrs_symbols & (dmrs_symbols - 1)) == 0) && (dmrs_symbols <= 16);
    Matrix rotated_pilots = pilots;
    Matrix rotated_observations = observations;

    if (walsh_capable) {
        const double inv_sqrt_symbols = 1.0 / std::sqrt(static_cast<double>(dmrs_symbols));
        std::array<Complex, 16> despin_phase{};
        std::array<Complex, 16> transformed_pilot{};
        std::vector<Complex> transformed_obs(dmrs_symbols * antennas);

        for (std::size_t k = 0; k < frequencies; ++k) {
            std::size_t ref_user = users;
            for (std::size_t u = 0; u < users; ++u) {
                if (std::norm(pilots(k, u)) > 1e-24) {
                    ref_user = u;
                    break;
                }
            }
            if (ref_user == users) {
                continue;
            }
            // Identify the first active port on tone `k` to extract the shared symbol-dependent
            // TS 38.211 Gold QPSK phase `r_gold[l_s, q(k)]` on comb `g = k mod 2`.
            for (std::size_t sym = 0; sym < dmrs_symbols; ++sym) {
                const Complex ref_val = pilots(sym * frequencies + k, ref_user);
                const double mag = std::abs(ref_val);
                despin_phase[sym] = (mag > 1e-12) ? (std::conj(ref_val) / mag) : Complex{1.0, 0.0};
            }
            // Project each user's pilot column on tone `k` onto the normalized S_p x S_p
            // Walsh-Hadamard time-cover basis:
            //   W_{h, s} = (1 / sqrt(S_p)) * (-1)^{popcount(h & s)}.
            // Because user `u` uses Walsh cover `(-1)^{c_t t + popcount(c_p & r)}`,
            // orthogonality collapses user `u` onto a single nonzero Walsh bin `h(u)`.
            for (std::size_t u = 0; u < users; ++u) {
                for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                    Complex sum{};
                    for (std::size_t sym = 0; sym < dmrs_symbols; ++sym) {
                        unsigned bit_overlap = static_cast<unsigned>(sym & walsh_idx);
                        unsigned odd_parity = 0;
                        // Brian Kernighan bit-clearing loop computes popcount(sym & walsh_idx) mod 2.
                        for (; bit_overlap != 0; bit_overlap &= (bit_overlap - 1)) {
                            odd_parity ^= 1U;
                        }
                        const Complex despun = despin_phase[sym] * pilots(sym * frequencies + k, u);
                        sum += odd_parity ? -despun : despun;
                    }
                    transformed_pilot[walsh_idx] = sum * inv_sqrt_symbols;
                }
                for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                    rotated_pilots(walsh_idx * frequencies + k, u) = transformed_pilot[walsh_idx];
                }
            }

            // Apply the exact same unitary de-spin + Walsh-Hadamard transform to the M-antenna
            // observation rows on tone `k`, preserving circular AWGN covariance \sigma^2 I_M.
            std::fill(transformed_obs.begin(), transformed_obs.end(), Complex{});
            for (std::size_t sym = 0; sym < dmrs_symbols; ++sym) {
                const Complex base_scale = despin_phase[sym] * inv_sqrt_symbols;
                const Complex* src_row = &observations(sym * frequencies + k, 0);
                for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                    unsigned bit_overlap = static_cast<unsigned>(sym & walsh_idx);
                    unsigned odd_parity = 0;
                    for (; bit_overlap != 0; bit_overlap &= (bit_overlap - 1)) {
                        odd_parity ^= 1U;
                    }
                    const Complex scale = odd_parity ? -base_scale : base_scale;
                    Complex* dst_row = &transformed_obs[walsh_idx * antennas];
                    for (std::size_t m = 0; m < antennas; ++m) {
                        dst_row[m] += scale * src_row[m];
                    }
                }
            }
            for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                std::copy_n(&transformed_obs[walsh_idx * antennas], antennas,
                            &rotated_observations(walsh_idx * frequencies + k, 0));
            }
        }
    }

    double max_pilot_sq_norm = 0.0;
    for (const Complex& v : rotated_pilots.values) {
        max_pilot_sq_norm = std::max(max_pilot_sq_norm, std::norm(v));
    }
    const double support_threshold = 1e-26 * std::max(1.0, max_pilot_sq_norm);

    FrequencyChannelEstimate result;
    result.channel.assign(frequencies, Matrix(antennas, users));
    result.effective_noise.assign(frequencies, thermal);
    result.coefficient_variance.resize(frequencies * users);

    // 2. Partition users and active pilot rows into decoupled connected components.
    std::vector<bool> sample_visited(total_samples, false);
    std::vector<bool> user_visited(users, false);
    std::vector<Complex> cross_covariance;
    std::vector<Complex> rhs_vector;
    std::vector<Complex> conjugate_weights;
    std::vector<Complex> component_observations;
    std::vector<Complex> component_estimates;

    for (std::size_t seed_user = 0; seed_user < users; ++seed_user) {
        if (user_visited[seed_user]) {
            continue;
        }
        std::vector<std::size_t> component_users{seed_user};
        std::vector<std::size_t> component_samples;
        user_visited[seed_user] = true;

        // Breadth-first traversal over the bipartite (pilot_row, user_port) support graph.
        // After Walsh projection and comb-2 separation, each connected component corresponds
        // to one (comb g, Walsh bin h) subsystem with S_c = F/2 = 12 comb tones and U_c <= 4
        // frequency-OCC users (Monograph Section 3.2.2, Eq. (eq:dmrs_simplified_equiv)).
        std::size_t user_cursor = 0;
        std::size_t sample_cursor = 0;
        while (user_cursor < component_users.size() || sample_cursor < component_samples.size()) {
            while (user_cursor < component_users.size()) {
                const std::size_t u = component_users[user_cursor++];
                for (std::size_t r = 0; r < total_samples; ++r) {
                    if (!sample_visited[r] && std::norm(rotated_pilots(r, u)) > support_threshold) {
                        sample_visited[r] = true;
                        component_samples.push_back(r);
                    }
                }
            }
            while (sample_cursor < component_samples.size()) {
                const std::size_t r = component_samples[sample_cursor++];
                for (std::size_t u = 0; u < users; ++u) {
                    if (!user_visited[u] && std::norm(rotated_pilots(r, u)) > support_threshold) {
                        user_visited[u] = true;
                        component_users.push_back(u);
                    }
                }
            }
        }

        // Edge case: if a user port carries zero pilot energy across the entire slot,
        // its posterior estimate remains zero and its MSE equals its prior variance `powers[u]`.
        if (component_samples.empty()) {
            for (std::size_t u : component_users) {
                for (std::size_t f = 0; f < frequencies; ++f) {
                    result.coefficient_variance[f * users + u] = powers[u];
                    result.effective_noise[f] += powers[u];
                }
            }
            continue;
        }

        // Sort indices so rows and users follow deterministic ascending order regardless of BFS discovery.
        std::sort(component_samples.begin(), component_samples.end());
        std::sort(component_users.begin(), component_users.end());
        const std::size_t component_sample_count = component_samples.size();
        const std::size_t component_user_count = component_users.size();

        // 3. Build and Cholesky-factor the component's S_c x S_c observation covariance:
        //    \Sigma_{g,h} = \hat{\sigma}_{\mathrm{pilot}}^2 I + \sum_{u \in U_{g,h}} p_u \Phi_u R_{F_g, F_g} \Phi_u^H
        //    (Monograph Section 3.2.3, Eq. (eq:wiener_cov)).
        Matrix component_covariance(component_sample_count, component_sample_count);
        for (std::size_t i = 0; i < component_sample_count; ++i) {
            const std::size_t row_r = component_samples[i];
            for (std::size_t j = 0; j <= i; ++j) {
                const std::size_t col_c = component_samples[j];
                Complex pilot_gram{};
                for (std::size_t u : component_users) {
                    pilot_gram += powers[u] * rotated_pilots(row_r, u) * std::conj(rotated_pilots(col_c, u));
                }
                const Complex cov_entry =
                    pilot_gram * covariance(row_r % frequencies, col_c % frequencies);
                component_covariance(i, j) = cov_entry;
                component_covariance(j, i) = std::conj(cov_entry);
            }
            component_covariance(i, i) += thermal;
        }
        const Matrix cholesky_lower = cholesky_factor(component_covariance);

        // 4. Solve Wiener interpolation weights and plug-in posterior MSE for every
        //    (output tone f in [0, F), user u in U_{g,h}) pair (Eqs. (eq:wiener_est)--(eq:wiener_mse)):
        //      c_{f,u}^H = E[H_{m,u}[f] \check{y}_m^H] = p_u [R]_{f, F_g} \Phi_u^H,
        //      w_{f,u}   = \Sigma_{g,h}^{-1} c_{f,u},
        //      MSE_{f,u} = p_u - c_{f,u}^H w_{f,u}.
        //    Accumulating `MSE_{f,u}` into `result.effective_noise[f]` builds the shared
        //    effective data-RE variance \sigma^2[f] = \hat{\sigma}_{\mathrm{pilot}}^2 + \sum_u MSE_{f,u}.
        const std::size_t target_count = frequencies * component_user_count;
        conjugate_weights.resize(target_count * component_sample_count);
        cross_covariance.resize(component_sample_count);
        rhs_vector.resize(component_sample_count);

        for (std::size_t f = 0; f < frequencies; ++f) {
            for (std::size_t ui = 0; ui < component_user_count; ++ui) {
                const std::size_t u = component_users[ui];
                for (std::size_t i = 0; i < component_sample_count; ++i) {
                    const std::size_t row_r = component_samples[i];
                    cross_covariance[i] = powers[u] * covariance(f, row_r % frequencies)
                                        * std::conj(rotated_pilots(row_r, u));
                    rhs_vector[i] = std::conj(cross_covariance[i]);
                }
                const auto weights = solve_cholesky(cholesky_lower, rhs_vector);
                Complex mse_reduction{};
                Complex* weight_row = &conjugate_weights[(f * component_user_count + ui) * component_sample_count];
                for (std::size_t i = 0; i < component_sample_count; ++i) {
                    mse_reduction += cross_covariance[i] * weights[i];
                    weight_row[i] = std::conj(weights[i]);
                }
                const double posterior_mse = std::max(0.0, powers[u] - mse_reduction.real());
                result.coefficient_variance[f * users + u] = posterior_mse;
                result.effective_noise[f] += posterior_mse;
            }
        }

        // 5. Apply conjugate Wiener weights to all M receive antennas via contiguous row-major GEMM.
        component_observations.resize(component_sample_count * antennas);
        for (std::size_t i = 0; i < component_sample_count; ++i) {
            std::copy_n(&rotated_observations(component_samples[i], 0), antennas,
                        &component_observations[i * antennas]);
        }
        component_estimates.assign(target_count * antennas, Complex{});
        for (std::size_t t = 0; t < target_count; ++t) {
            const Complex* weight_row = &conjugate_weights[t * component_sample_count];
            Complex* dst_est = &component_estimates[t * antennas];
            for (std::size_t i = 0; i < component_sample_count; ++i) {
                const Complex w = weight_row[i];
                const Complex* src_obs = &component_observations[i * antennas];
                for (std::size_t m = 0; m < antennas; ++m) {
                    dst_est[m] += w * src_obs[m];
                }
            }
        }

        for (std::size_t f = 0; f < frequencies; ++f) {
            for (std::size_t ui = 0; ui < component_user_count; ++ui) {
                const std::size_t u = component_users[ui];
                const Complex* src_est = &component_estimates[(f * component_user_count + ui) * antennas];
                for (std::size_t m = 0; m < antennas; ++m) {
                    result.channel[f](m, u) = src_est[m];
                }
            }
        }
    }
    return result;
}

// ============================================================================
// 4. Zero-Prior Empirical-Bayes (Type-II ML / SBL) DM-RS Channel Estimator
// ============================================================================

/// Zero-prior single-slot Sparse Bayesian Learning (Type-II ML) Wiener channel estimator
/// (`nonparametric_eb`, Monograph Section 3.2.3, Eqs. (eq:sbl_model)--(eq:sbl_update)):
///   1. Applies exact per-tone Gold phase de-spinning and unitary S_p-point Walsh-Hadamard
///      projection across DM-RS OFDM symbols (identical to `estimate_frequency_channel`).
///   2. Discovers independent (comb, Walsh) connected components `(S = 12 tones, U_c <= 4 UEs)`.
///   3. Forms the S x S spatial sample covariance `\hat{S}_{g,h} = (1/M) \sum_m \check{y}_m \check{y}_m^H`
///      once per slot, making the subsequent SBL loop O(1) with respect to antenna count M.
///   4. Places Q = 25 nonnegative candidate delay variances `\gamma_{u,q}` uniformly across
///      `[0, 0.09 / \Delta f]` (`3.0 us` at 30 kHz SCS, strictly inside the `4.17 us` FD-OCC
///      aliasing horizon) and runs 10 Wipf-Nagarajan majorization-minimization updates via
///      Cholesky forward-whitened inner products (`z = L^{-1} v_{u,q}`).
///   5. Assembles each user's learned Toeplitz frequency covariance `R_u`, computes the
///      exact S x S Cholesky Wiener interpolation weights and plug-in posterior `MSE_{f,u}`,
///      and projects across all M receive antennas via contiguous row-major GEMM.
FrequencyChannelEstimate estimate_nonparametric_eb_channel(
    const Matrix& pilots, const Matrix& observations, std::size_t frequencies,
    double spacing_hz, double thermal, const std::vector<double>& powers) {
    const std::size_t total_samples = pilots.rows;
    const std::size_t users = pilots.columns;

    if (frequencies < 1 || total_samples < 2 * frequencies || total_samples % frequencies != 0
        || observations.rows != total_samples || powers.size() != users
        || observations.columns < 1 || !(spacing_hz > 0.0) || !std::isfinite(spacing_hz)
        || !(thermal > 0.0) || !std::isfinite(thermal)) {
        throw std::invalid_argument("Invalid non-parametric Empirical-Bayes estimator input");
    }
    for (std::size_t user = 0; user < users; ++user) {
        if (!(powers[user] > 0.0) || !std::isfinite(powers[user])) {
            throw std::invalid_argument("Invalid prior power");
        }
    }

    const std::size_t dmrs_symbols = total_samples / frequencies;
    const std::size_t antennas = observations.columns;

    // 1. Unitary per-tone Gold phase de-spin + normalized Walsh-Hadamard transform.
    const bool walsh_capable = ((dmrs_symbols & (dmrs_symbols - 1)) == 0) && (dmrs_symbols <= 16);
    Matrix rotated_pilots = pilots;
    Matrix rotated_observations = observations;

    if (walsh_capable) {
        const double inv_sqrt_symbols = 1.0 / std::sqrt(static_cast<double>(dmrs_symbols));
        std::array<Complex, 16> despin_phase{};
        std::array<Complex, 16> transformed_pilot{};
        std::vector<Complex> transformed_obs(dmrs_symbols * antennas);

        for (std::size_t k = 0; k < frequencies; ++k) {
            std::size_t ref_user = users;
            for (std::size_t u = 0; u < users; ++u) {
                if (std::norm(pilots(k, u)) > 1e-24) {
                    ref_user = u;
                    break;
                }
            }
            if (ref_user == users) {
                continue;
            }
            // Identify the first active port on tone `k` to extract the shared symbol-dependent
            // TS 38.211 Gold QPSK phase `r_gold[l_s, q(k)]` on comb `g = k mod 2`.
            for (std::size_t sym = 0; sym < dmrs_symbols; ++sym) {
                const Complex ref_val = pilots(sym * frequencies + k, ref_user);
                const double mag = std::abs(ref_val);
                despin_phase[sym] = (mag > 1e-12) ? (std::conj(ref_val) / mag) : Complex{1.0, 0.0};
            }
            // Project each user's pilot column on tone `k` onto the normalized S_p x S_p
            // Walsh-Hadamard time-cover basis:
            //   W_{h, s} = (1 / sqrt(S_p)) * (-1)^{popcount(h & s)}.
            // Because user `u` uses Walsh cover `(-1)^{c_t t + popcount(c_p & r)}`,
            // orthogonality collapses user `u` onto a single nonzero Walsh bin `h(u)`.
            for (std::size_t u = 0; u < users; ++u) {
                for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                    Complex sum{};
                    for (std::size_t sym = 0; sym < dmrs_symbols; ++sym) {
                        unsigned bit_overlap = static_cast<unsigned>(sym & walsh_idx);
                        unsigned odd_parity = 0;
                        // Brian Kernighan bit-clearing loop computes popcount(sym & walsh_idx) mod 2.
                        for (; bit_overlap != 0; bit_overlap &= (bit_overlap - 1)) {
                            odd_parity ^= 1U;
                        }
                        const Complex despun = despin_phase[sym] * pilots(sym * frequencies + k, u);
                        sum += odd_parity ? -despun : despun;
                    }
                    transformed_pilot[walsh_idx] = sum * inv_sqrt_symbols;
                }
                for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                    rotated_pilots(walsh_idx * frequencies + k, u) = transformed_pilot[walsh_idx];
                }
            }

            // Apply the exact same unitary de-spin + Walsh-Hadamard transform to the M-antenna
            // observation rows on tone `k`, preserving circular AWGN covariance \sigma^2 I_M.
            std::fill(transformed_obs.begin(), transformed_obs.end(), Complex{});
            for (std::size_t sym = 0; sym < dmrs_symbols; ++sym) {
                const Complex base_scale = despin_phase[sym] * inv_sqrt_symbols;
                const Complex* src_row = &observations(sym * frequencies + k, 0);
                for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                    unsigned bit_overlap = static_cast<unsigned>(sym & walsh_idx);
                    unsigned odd_parity = 0;
                    for (; bit_overlap != 0; bit_overlap &= (bit_overlap - 1)) {
                        odd_parity ^= 1U;
                    }
                    const Complex scale = odd_parity ? -base_scale : base_scale;
                    Complex* dst_row = &transformed_obs[walsh_idx * antennas];
                    for (std::size_t m = 0; m < antennas; ++m) {
                        dst_row[m] += scale * src_row[m];
                    }
                }
            }
            for (std::size_t walsh_idx = 0; walsh_idx < dmrs_symbols; ++walsh_idx) {
                std::copy_n(&transformed_obs[walsh_idx * antennas], antennas,
                            &rotated_observations(walsh_idx * frequencies + k, 0));
            }
        }
    }

    // 2. Non-parametric continuous delay dictionary on [0, 0.09 / spacing_hz]
    //    (3.0 us at 30 kHz SCS; strictly inside the 1 / (8 * spacing_hz) FD-OCC sector).
    constexpr std::size_t kDelayBins = 25;
    constexpr int kSblIterations = 10;
    const double tau_max = 0.09 / spacing_hz;
    Matrix delay_basis(frequencies, kDelayBins);
    for (std::size_t f = 0; f < frequencies; ++f) {
        for (std::size_t q = 0; q < kDelayBins; ++q) {
            const double tau = (tau_max * static_cast<double>(q)) / static_cast<double>(kDelayBins - 1);
            delay_basis(f, q) = std::polar(1.0, -2.0 * kPi * (static_cast<double>(f) * spacing_hz) * tau);
        }
    }

    double max_pilot_sq_norm = 0.0;
    for (const Complex& v : rotated_pilots.values) {
        max_pilot_sq_norm = std::max(max_pilot_sq_norm, std::norm(v));
    }
    const double support_threshold = 1e-26 * std::max(1.0, max_pilot_sq_norm);

    FrequencyChannelEstimate result;
    result.channel.assign(frequencies, Matrix(antennas, users));
    result.effective_noise.assign(frequencies, thermal);
    result.coefficient_variance.resize(frequencies * users);

    std::vector<bool> sample_visited(total_samples, false);
    std::vector<bool> user_visited(users, false);
    std::vector<Complex> component_observations;
    std::vector<Complex> component_estimates;
    std::vector<Complex> conjugate_weights;
    std::vector<Complex> cross_covariance;
    std::vector<Complex> rhs_vector;

    // 3. Process each decoupled (comb, walsh) connected component independently.
    for (std::size_t seed_user = 0; seed_user < users; ++seed_user) {
        if (user_visited[seed_user]) {
            continue;
        }
        std::vector<std::size_t> component_users{seed_user};
        std::vector<std::size_t> component_samples;
        user_visited[seed_user] = true;

        std::size_t user_cursor = 0;
        std::size_t sample_cursor = 0;
        while (user_cursor < component_users.size() || sample_cursor < component_samples.size()) {
            while (user_cursor < component_users.size()) {
                const std::size_t u = component_users[user_cursor++];
                for (std::size_t r = 0; r < total_samples; ++r) {
                    if (!sample_visited[r] && std::norm(rotated_pilots(r, u)) > support_threshold) {
                        sample_visited[r] = true;
                        component_samples.push_back(r);
                    }
                }
            }
            while (sample_cursor < component_samples.size()) {
                const std::size_t r = component_samples[sample_cursor++];
                for (std::size_t u = 0; u < users; ++u) {
                    if (!user_visited[u] && std::norm(rotated_pilots(r, u)) > support_threshold) {
                        user_visited[u] = true;
                        component_users.push_back(u);
                    }
                }
            }
        }

        if (component_samples.empty()) {
            for (std::size_t u : component_users) {
                for (std::size_t f = 0; f < frequencies; ++f) {
                    result.coefficient_variance[f * users + u] = powers[u];
                    result.effective_noise[f] += powers[u];
                }
            }
            continue;
        }

        std::sort(component_samples.begin(), component_samples.end());
        std::sort(component_users.begin(), component_users.end());
        const std::size_t S = component_samples.size();
        const std::size_t U_c = component_users.size();

        // Gather component observations and precompute the S x S Hermitian antenna
        // sample covariance S_hat = (1/M) * Y_c * Y_c^H once (making SBL O(1) in M).
        component_observations.resize(S * antennas);
        for (std::size_t i = 0; i < S; ++i) {
            std::copy_n(&rotated_observations(component_samples[i], 0), antennas,
                        &component_observations[i * antennas]);
        }
        Matrix sample_cov(S, S);
        const double inv_antennas = 1.0 / static_cast<double>(antennas);
        for (std::size_t i = 0; i < S; ++i) {
            const Complex* row_i = &component_observations[i * antennas];
            for (std::size_t j = 0; j <= i; ++j) {
                const Complex* row_j = &component_observations[j * antennas];
                Complex acc{};
                for (std::size_t m = 0; m < antennas; ++m) {
                    acc += row_i[m] * std::conj(row_j[m]);
                }
                acc *= inv_antennas;
                sample_cov(i, j) = acc;
                if (i != j) {
                    sample_cov(j, i) = std::conj(acc);
                }
            }
        }

        // Precompute modulated pilot-delay atoms v_{ui, q} in C^S and initialize flat p_{ui,q} = powers[u] / Q.
        const std::size_t total_atoms = U_c * kDelayBins;
        std::vector<Complex> atoms_flat(total_atoms * S);
        std::vector<std::array<double, kDelayBins>> p_weights(U_c);
        for (std::size_t ui = 0; ui < U_c; ++ui) {
            const std::size_t u = component_users[ui];
            p_weights[ui].fill(powers[u] / static_cast<double>(kDelayBins));
            for (std::size_t q = 0; q < kDelayBins; ++q) {
                Complex* vec = &atoms_flat[(ui * kDelayBins + q) * S];
                for (std::size_t i = 0; i < S; ++i) {
                    const std::size_t r = component_samples[i];
                    vec[i] = rotated_pilots(r, u) * delay_basis(r % frequencies, q);
                }
            }
        }

        // 4. Zero-allocation Type-II ML (Wipf-Nagarajan SBL) delay-tap shrinkage:
        //    Using whitened vector z = L^{-1} v gives v^H Sigma^{-1} v = ||z||_2^2 and
        //    v^H Sigma^{-1} S_hat Sigma^{-1} v = z^H (L^{-1} S_hat L^{-H}) z without back-substitution.
        Matrix sigma_model(S, S);
        Matrix whitened_sample(S, S);
        Matrix temp_ls(S, S);
        std::vector<Complex> z_vec(S);
        std::vector<std::array<double, kDelayBins>> p_next(U_c);

        for (int iter = 0; iter < kSblIterations; ++iter) {
            // Assemble current S x S model covariance \Sigma(\gamma) = \hat{\sigma}_{\mathrm{pilot}}^2 I + \sum_{u,q} \gamma_{u,q} v_{u,q} v_{u,q}^H.
            std::fill(sigma_model.values.begin(), sigma_model.values.end(), Complex{});
            for (std::size_t i = 0; i < S; ++i) {
                sigma_model(i, i) = thermal;
            }
            for (std::size_t ui = 0; ui < U_c; ++ui) {
                for (std::size_t q = 0; q < kDelayBins; ++q) {
                    const double pq = p_weights[ui][q];
                    if (pq <= 1e-12) {
                        continue;
                    }
                    const Complex* vec = &atoms_flat[(ui * kDelayBins + q) * S];
                    for (std::size_t i = 0; i < S; ++i) {
                        const Complex p_vi = pq * vec[i];
                        for (std::size_t j = 0; j <= i; ++j) {
                            sigma_model(i, j) += p_vi * std::conj(vec[j]);
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < S; ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    sigma_model(j, i) = std::conj(sigma_model(i, j));
                }
            }
            const Matrix L = cholesky_factor(sigma_model);

            // Pre-whiten the S x S antenna sample covariance in two triangular passes:
            //   temp_ls         = L^{-1} \hat{S}_{g,h},
            //   whitened_sample = L^{-1} \hat{S}_{g,h} L^{-H}.
            // This avoids solving \Sigma^{-1} v_{u,q} via full back-substitution on every atom.
            for (std::size_t col = 0; col < S; ++col) {
                for (std::size_t i = 0; i < S; ++i) {
                    Complex sum = sample_cov(i, col);
                    for (std::size_t k = 0; k < i; ++k) {
                        sum -= L(i, k) * temp_ls(k, col);
                    }
                    temp_ls(i, col) = sum / L(i, i);
                }
            }
            for (std::size_t row = 0; row < S; ++row) {
                for (std::size_t i = 0; i <= row; ++i) {
                    Complex sum = temp_ls(row, i);
                    for (std::size_t k = 0; k < i; ++k) {
                        sum -= whitened_sample(row, k) * std::conj(L(i, k));
                    }
                    const Complex val = sum / std::conj(L(i, i));
                    whitened_sample(row, i) = val;
                    if (row != i) {
                        whitened_sample(i, row) = std::conj(val);
                    }
                }
            }

            // Multiplicative Wipf-Nagarajan Type-II ML fixed-point update (Eq. (eq:sbl_update)):
            //   z_{u,q}        = L^{-1} v_{u,q},
            //   vHw            = ||z_{u,q}||_2^2               = v_{u,q}^H \Sigma^{-1} v_{u,q},
            //   mean_sq        = z_{u,q}^H whitened_sample z_{u,q} = v_{u,q}^H \Sigma^{-1} \hat{S} \Sigma^{-1} v_{u,q},
            //   \gamma_{u,q}^+ = \gamma_{u,q} * sqrt(mean_sq / vHw).
            // Prunes negligible taps (< 1e-8 * p_u) and guards against degenerate all-zero collapse.
            for (std::size_t ui = 0; ui < U_c; ++ui) {
                const double floor_thresh = 1e-8 * powers[component_users[ui]];
                double total_u = 0.0;
                for (std::size_t q = 0; q < kDelayBins; ++q) {
                    const double pq = p_weights[ui][q];
                    if (pq <= 1e-12) {
                        p_next[ui][q] = 0.0;
                        continue;
                    }
                    const Complex* vec = &atoms_flat[(ui * kDelayBins + q) * S];
                    double vHw = 0.0;
                    for (std::size_t i = 0; i < S; ++i) {
                        Complex sum = vec[i];
                        for (std::size_t k = 0; k < i; ++k) {
                            sum -= L(i, k) * z_vec[k];
                        }
                        const Complex zi = sum / L(i, i);
                        z_vec[i] = zi;
                        vHw += std::norm(zi);
                    }
                    double mean_sq = 0.0;
                    for (std::size_t i = 0; i < S; ++i) {
                        Complex row_dot{};
                        for (std::size_t j = 0; j < S; ++j) {
                            row_dot += whitened_sample(i, j) * z_vec[j];
                        }
                        mean_sq += std::real(std::conj(z_vec[i]) * row_dot);
                    }
                    mean_sq = std::max(0.0, mean_sq);
                    const double updated = pq * std::sqrt(mean_sq / std::max(1e-18, vHw));
                    p_next[ui][q] = (updated < floor_thresh) ? 0.0 : updated;
                    total_u += p_next[ui][q];
                }
                if (total_u < 1e-6 * powers[component_users[ui]]) {
                    p_next[ui].fill(1e-3 * powers[component_users[ui]] / static_cast<double>(kDelayBins));
                }
            }
            p_weights.swap(p_next);
        }

        // 5. Construct learned per-user Toeplitz covariances R_{f,u} and solve Wiener weights.
        std::vector<Matrix> user_covs(U_c, Matrix(frequencies, frequencies));
        for (std::size_t ui = 0; ui < U_c; ++ui) {
            for (std::size_t r = 0; r < frequencies; ++r) {
                for (std::size_t c = 0; c <= r; ++c) {
                    Complex sum{};
                    for (std::size_t q = 0; q < kDelayBins; ++q) {
                        const double pq = p_weights[ui][q];
                        if (pq > 0.0) {
                            sum += pq * delay_basis(r, q) * std::conj(delay_basis(c, q));
                        }
                    }
                    user_covs[ui](r, c) = sum;
                    if (r != c) {
                        user_covs[ui](c, r) = std::conj(sum);
                    }
                }
            }
        }

        // Assemble S x S component observation covariance from learned per-user Toeplitz matrices R_u,
        // factor via Cholesky, and solve final per-tone Wiener weights and posterior MSE_{f,u}.
        Matrix component_covariance(S, S);
        for (std::size_t i = 0; i < S; ++i) {
            const std::size_t row_r = component_samples[i];
            for (std::size_t j = 0; j <= i; ++j) {
                const std::size_t col_c = component_samples[j];
                Complex cov_entry{};
                for (std::size_t ui = 0; ui < U_c; ++ui) {
                    const std::size_t u = component_users[ui];
                    cov_entry += rotated_pilots(row_r, u)
                               * user_covs[ui](row_r % frequencies, col_c % frequencies)
                               * std::conj(rotated_pilots(col_c, u));
                }
                component_covariance(i, j) = cov_entry;
                component_covariance(j, i) = std::conj(cov_entry);
            }
            component_covariance(i, i) += thermal;
        }
        const Matrix cholesky_lower = cholesky_factor(component_covariance);

        const std::size_t target_count = frequencies * U_c;
        conjugate_weights.resize(target_count * S);
        cross_covariance.resize(S);
        rhs_vector.resize(S);

        for (std::size_t f = 0; f < frequencies; ++f) {
            for (std::size_t ui = 0; ui < U_c; ++ui) {
                const std::size_t u = component_users[ui];
                const Matrix& Ru = user_covs[ui];
                for (std::size_t i = 0; i < S; ++i) {
                    const std::size_t row_r = component_samples[i];
                    cross_covariance[i] = Ru(f, row_r % frequencies) * std::conj(rotated_pilots(row_r, u));
                    rhs_vector[i] = std::conj(cross_covariance[i]);
                }
                const auto weights = solve_cholesky(cholesky_lower, rhs_vector);
                Complex mse_reduction{};
                Complex* weight_row = &conjugate_weights[(f * U_c + ui) * S];
                for (std::size_t i = 0; i < S; ++i) {
                    mse_reduction += cross_covariance[i] * weights[i];
                    weight_row[i] = std::conj(weights[i]);
                }
                const double posterior_mse = std::max(0.0, Ru(f, f).real() - mse_reduction.real());
                result.coefficient_variance[f * users + u] = posterior_mse;
                result.effective_noise[f] += posterior_mse;
            }
        }

        // 6. Apply conjugate Wiener weights across all M antennas via contiguous row-major GEMM.
        component_estimates.assign(target_count * antennas, Complex{});
        for (std::size_t t = 0; t < target_count; ++t) {
            const Complex* weight_row = &conjugate_weights[t * S];
            Complex* dst_est = &component_estimates[t * antennas];
            for (std::size_t i = 0; i < S; ++i) {
                const Complex w = weight_row[i];
                const Complex* src_obs = &component_observations[i * antennas];
                for (std::size_t m = 0; m < antennas; ++m) {
                    dst_est[m] += w * src_obs[m];
                }
            }
        }

        for (std::size_t f = 0; f < frequencies; ++f) {
            for (std::size_t ui = 0; ui < U_c; ++ui) {
                const std::size_t u = component_users[ui];
                const Complex* src_est = &component_estimates[(f * U_c + ui) * antennas];
                for (std::size_t m = 0; m < antennas; ++m) {
                    result.channel[f](m, u) = src_est[m];
                }
            }
        }
    }
    return result;
}

// ============================================================================
// 5. Fixed-Regularizer Delay-Sinc Pilot Filter & Spare-Port Noise Sensing
// ============================================================================

/// Fixed-regularizer delay-shifted sinc MMSE pilot channel estimator baseline
/// (Monograph Section 3.4.2, Remark 3.1, and Section 8.8 single-cell ablation):
///   1. Runs a 2-symbol bundle-LS pass (`interpolate_dmrs_ls`) to obtain coarse
///      per-tone channel estimates across all `M * U` spatial links.
///   2. Computes lag-0 energy `r0` and lag-4 frequency autocorrelation `r1` to
///      estimate mean propagation delay `\hat{\tau}_{\mathrm{mean}} = -\arg(r_1) / (2\pi P_{\mathrm{lag}} \Delta f)`
///      and RMS delay spread `\hat{\tau}_{\mathrm{rms}} = \sqrt{2(1 - |r_1|/r_{0,\mathrm{eff}})} / (2\pi P_{\mathrm{lag}} \Delta f)`.
///   3. Forms a uniform-window delay-shifted `sinc(\pi \Delta f W)` Toeplitz covariance
///      with window width `W = clip(\sqrt{12} \hat{\tau}_{\mathrm{rms}}, [0.1 us, 2.34 us])`
///      and runs `estimate_frequency_channel()` at fixed nominal regularizer `N_0 = 1e-3`.
FrequencyChannelEstimate estimate_cuphy_delay_sinc_channel(
    const Matrix& pilots, const Matrix& observations, std::size_t frequencies,
    double spacing_hz, const std::vector<double>& prior_powers, double regularizer_n0) {
    if (frequencies < 8 || frequencies % 8 != 0 || !(spacing_hz > 0.0)
        || !(regularizer_n0 > 0.0) || !std::isfinite(regularizer_n0)
        || pilots.rows < 2 * frequencies || pilots.rows % frequencies != 0
        || observations.rows != pilots.rows || prior_powers.size() != pilots.columns) {
        throw std::invalid_argument("Invalid delay-sinc channel estimator input");
    }
    // Extract first double-symbol pair for 2-tap delay/spread estimation if >2 DM-RS symbols.
    Matrix pair_pilots(2 * frequencies, pilots.columns);
    Matrix pair_obs(2 * frequencies, observations.columns);
    std::copy_n(pilots.values.begin(), pair_pilots.values.size(), pair_pilots.values.begin());
    std::copy_n(observations.values.begin(), pair_obs.values.size(), pair_obs.values.begin());

    const auto ls = interpolate_dmrs_ls(pair_pilots, pair_obs, regularizer_n0);
    const std::size_t users = pilots.columns;
    const std::size_t antennas = observations.columns;
    const std::size_t lag = std::min<std::size_t>(4, frequencies / 2);

    double r0 = 0.0;
    Complex r1{};
    for (std::size_t u = 0; u < users; ++u) {
        for (std::size_t m = 0; m < antennas; ++m) {
            for (std::size_t f = 0; f < frequencies; ++f) {
                r0 += std::norm(ls.channel[f](m, u));
                if (f + lag < frequencies) {
                    r1 += std::conj(ls.channel[f](m, u)) * ls.channel[f + lag](m, u);
                }
            }
        }
    }
    const double scale0 = static_cast<double>(frequencies - lag) / static_cast<double>(frequencies);
    const double r0_eff = std::max(1.0e-18, r0 * scale0);
    const double delay_mean_s = -std::arg(r1) / (2.0 * kPi * static_cast<double>(lag) * spacing_hz);
    const double ratio = std::min(1.0, std::abs(r1) / r0_eff);
    const double delay_rms_s = std::sqrt(2.0 * (1.0 - ratio)) / (2.0 * kPi * static_cast<double>(lag) * spacing_hz);
    const double win_s = std::clamp(std::sqrt(12.0) * delay_rms_s, 1.0e-7, 2.34e-6);

    Matrix cov(frequencies, frequencies);
    for (std::size_t r = 0; r < frequencies; ++r) {
        cov(r, r) = 1.0;
        for (std::size_t c = 0; c < r; ++c) {
            const double df_hz = static_cast<double>(r - c) * spacing_hz;
            const double x = kPi * df_hz * win_s;
            const double sinc_val = (std::abs(x) < 1.0e-12) ? 1.0 : (std::sin(x) / x);
            const Complex entry = std::polar(1.0, -2.0 * kPi * df_hz * delay_mean_s) * sinc_val;
            cov(r, c) = entry;
            cov(c, r) = std::conj(entry);
        }
    }
    return estimate_frequency_channel(pilots, observations, cov, regularizer_n0, prior_powers);
}

/// In-band scalar pilot disturbance estimator via unoccupied orthogonal DM-RS ports
/// (Monograph Section 3.3, Model N2):
///   - Projects `pilot_observations` onto spare orthogonal Type-1 DM-RS port columns
///     `u' in [first_unused, total_ports)` across each 8-subcarrier FD-OCC bundle.
///   - Because serving-cell channels are orthogonal to unoccupied time/comb/FD-OCC covers
///     over each 8-tone bundle, `|<p_{u'}, y_p>|^2 / ||p_{u'}||_2^2` measures the true
///     in-band scalar noise-plus-interference power `\hat{\sigma}_{\mathrm{in}}^2 \approx \tr(R_{ww}) / M`,
///     preventing Empirical-Bayes channel estimation from overfitting uncoordinated pilot interference.
double unused_dmrs_port_noise(const Matrix& full_port_pilots,
                              std::size_t active_users,
                              const Matrix& pilot_observations) {
    if (full_port_pilots.rows == 0 || full_port_pilots.rows != pilot_observations.rows
        || pilot_observations.columns == 0 || active_users >= full_port_pilots.columns) {
        throw std::invalid_argument("Unused DM-RS port noise requires spare orthogonal DM-RS ports");
    }
    // Prefer unused time-cover / pair-cover ports (u' >= 4 when active_users <= 4, or
    // u' >= 16 when active_users <= 16 and columns >= 32), because static-slot time
    // orthogonality has identically zero frequency-selectivity leakage; otherwise use
    // all spare orthogonal ports u' in [active_users, total_ports).
    const std::size_t total_ports = full_port_pilots.columns;
    std::size_t first_unused = active_users;
    if (active_users <= 4 && total_ports >= 8) {
        first_unused = 4;
    } else if (active_users <= 16 && total_ports >= 32) {
        first_unused = 16;
    }
    // Determine subcarrier count assuming 2, 4, or 8 DM-RS symbols on an 8-tone bundle grid.
    std::size_t dmrs_symbols = 2;
    if (total_ports > 32) dmrs_symbols = 8;
    else if (total_ports > 16) dmrs_symbols = 4;
    if (full_port_pilots.rows % dmrs_symbols != 0) {
        throw std::invalid_argument("Pilot row count is not divisible by inferred DM-RS symbols");
    }
    const std::size_t tones = full_port_pilots.rows / dmrs_symbols;
    if (tones == 0 || tones % 8 != 0) {
        throw std::invalid_argument("Unused DM-RS port projection requires 8-subcarrier bundles");
    }
    const std::size_t bundles = tones / 8;
    const std::size_t antennas = pilot_observations.columns;

    double total_energy = 0.0;
    std::size_t projections = 0;
    std::vector<Complex> accum(antennas);

    for (std::size_t u = first_unused; u < total_ports; ++u) {
        for (std::size_t b = 0; b < bundles; ++b) {
            std::fill(accum.begin(), accum.end(), Complex{});
            double port_norm_sq = 0.0;
            for (std::size_t s = 0; s < dmrs_symbols; ++s) {
                for (std::size_t k = 8 * b; k < 8 * (b + 1); ++k) {
                    const std::size_t row = s * tones + k;
                    const Complex p = full_port_pilots(row, u);
                    const double nsq = std::norm(p);
                    if (nsq <= 1.0e-24) continue;
                    port_norm_sq += nsq;
                    const Complex pc = std::conj(p);
                    const Complex* obs_row = &pilot_observations(row, 0);
                    for (std::size_t m = 0; m < antennas; ++m) {
                        accum[m] += pc * obs_row[m];
                    }
                }
            }
            if (port_norm_sq <= 1.0e-18) continue;
            for (std::size_t m = 0; m < antennas; ++m) {
                total_energy += std::norm(accum[m]) / port_norm_sq;
            }
            projections += antennas;
        }
    }
    if (projections == 0) {
        throw std::invalid_argument("No active spare DM-RS port projections found");
    }
    return std::max(1.0e-15, total_energy / static_cast<double>(projections));
}

// ============================================================================
// 6. Spatial Signal & Interference Covariance Helpers (Shrinkage, Jacobi, PAM)
// ============================================================================

namespace {

/// Apply diagonal stabilization and analytical Frobenius-MSE shrinkage towards
/// the scaled identity `(t_1 / M) I_M` (Chen, Wiesel, Eldar & Hero, IEEE TSP 2010;
/// Monograph Section 3.4.2, Eqs. (eq:shrunk_rww)--(eq:rho_oas)):
///   - `diagonal_dmrs` (Model N3): retains only diagonal antenna variances `[R]_{mm}`.
///   - `unshrunk` (Model N4): uses `\rho = 0` (`\hat{R}_{ww} + \epsilon_{\mathrm{reg}} I_M`).
///   - `rblw` (Model N5): Rao-Blackwell Ledoit-Wolf weight `\rho_{\mathrm{RBLW}}` over `T = sample_count`.
///   - `oas` (Models N5/N6/E1-E3): Oracle Approximating Shrinkage weight `\rho_{\mathrm{OAS}}`,
///     driving `\rho -> 1` in white noise (`t_2 \approx t_1^2 / M`) and `\rho -> 0.08..0.25`
///     under directional interference (`t_2 >> t_1^2 / M`), then factoring `L_w L_w^H = \hat{R}_{\mathrm{shrunk}}`.
SpatialNoiseCovariance finalize_shrunk_covariance(
    Matrix r_sample, std::size_t sample_count,
    SpatialShrinkage mode, double regularizer) {
    const std::size_t antennas = r_sample.rows;
    double trace_r = 0.0;
    // Enforce strictly real positive diagonal entries >= `regularizer` and exact Hermitian symmetry.
    for (std::size_t i = 0; i < antennas; ++i) {
        const double diag_val = std::max(regularizer, r_sample(i, i).real() + regularizer);
        r_sample(i, i) = Complex{diag_val, 0.0};
        trace_r += diag_val;
        if (mode != SpatialShrinkage::diagonal_dmrs) {
            for (std::size_t j = 0; j < i; ++j) {
                r_sample(j, i) = std::conj(r_sample(i, j));
            }
        }
    }

    SpatialNoiseCovariance out;
    out.sample_count = sample_count;
    out.mean_diagonal = trace_r / static_cast<double>(antennas);

    // Diagonal mode (Model N3): trivial diagonal square-root factor, zero spatial nulling.
    if (mode == SpatialShrinkage::diagonal_dmrs) {
        out.shrinkage_rho = 1.0;
        out.covariance = r_sample;
        out.cholesky_lower = Matrix(antennas, antennas);
        for (std::size_t m = 0; m < antennas; ++m) {
            out.cholesky_lower(m, m) = std::sqrt(r_sample(m, m).real());
        }
        return out;
    }

    // Analytical RBLW / OAS shrinkage weight from t_1 = tr(R) and t_2 = tr(R^2) = ||R||_F^2.
    double rho = 0.0;
    if (mode == SpatialShrinkage::rblw || mode == SpatialShrinkage::oas ||
        mode == SpatialShrinkage::rblw_complex || mode == SpatialShrinkage::oas_complex) {
        double trace_r_sq = 0.0;
        for (const Complex& entry : r_sample.values) {
            trace_r_sq += std::norm(entry);
        }
        const double m_d = static_cast<double>(antennas);
        const double t_d = static_cast<double>(sample_count);
        const double trace_sq = trace_r * trace_r;
        const double denom_core = trace_r_sq - trace_sq / m_d;
        if (denom_core <= 1.0e-30) {
            rho = 1.0; // Sample covariance is already proportional to I_M.
        } else if (mode == SpatialShrinkage::rblw) {
            rho = (((t_d - 2.0) / t_d) * trace_r_sq + trace_sq) / ((t_d + 2.0) * denom_core);
        } else if (mode == SpatialShrinkage::rblw_complex) {
            // Complex Wishart: E[||x_t||^4 | S] = T/(T+1) (tr S^2 + tr^2 S) replaces the real
            // T/(T+2) (2 tr S^2 + tr^2 S), giving the Rao-Blackwellized Ledoit-Wolf weight below.
            rho = (trace_sq - trace_r_sq / t_d) / ((t_d + 1.0) * denom_core);
        } else if (mode == SpatialShrinkage::oas_complex) {
            // Complex Wishart moments E[tr S^2] = tr R^2 + tr^2 R / T and E[tr^2 S] = tr^2 R + tr R^2 / T
            // give the oracle weight (tr^2 R - tr R^2 / M) / ((T - 1/M) tr R^2 + (1 - T/M) tr^2 R);
            // its non-trivial OAS fixed point (the other root is rho = 1) is evaluated here.
            rho = (trace_sq - trace_r_sq / m_d) / ((t_d - 1.0 / m_d) * denom_core);
        } else {
            rho = ((1.0 - 2.0 / m_d) * trace_r_sq + trace_sq) / ((t_d + 1.0 - 2.0 / m_d) * denom_core);
        }
        rho = std::clamp(rho, 0.0, 1.0);
    }

    // Convex trace-preserving combination: (1 - \rho) R_sample + \rho (t_1 / M) I_M.
    out.shrinkage_rho = rho;
    out.covariance = Matrix(antennas, antennas);
    const double keep = 1.0 - rho;
    const double iso = rho * out.mean_diagonal;
    for (std::size_t i = 0; i < antennas; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const Complex val = keep * r_sample(i, j);
            out.covariance(i, j) = val;
            out.covariance(j, i) = std::conj(val);
        }
        out.covariance(i, i) = Complex{std::max(regularizer, keep * r_sample(i, i).real() + iso), 0.0};
    }
    out.cholesky_lower = cholesky_factor(out.covariance);
    return out;
}

/// Cyclic thresholded complex Rutishauser-Jacobi Hermitian eigensolver returning
/// eigenvalues sorted in descending order (`eigvals[0] >= ... >= eigvals[n-1]`)
/// and corresponding orthonormal eigenvectors as columns of `eigvecs`.
///
/// ### Cache & Numerical Design
/// - Accumulates eigenvectors transposed row-wise inside `vecs_t` during plane
///   rotations `(p, q)` so inner loops stream contiguously across L1 cache lines
///   (accelerating 64x64 covariance clamping by ~3x).
/// - Uses an adaptive early-sweep threshold (`0.25 * ||off||_F / n` for sweeps 0..3)
///   to zero dominant off-diagonal entries first before polishing down to `1e-6 * ||A||_F`.
void hermitian_jacobi_sorted(const Matrix& mat, Matrix& eigvecs, std::vector<double>& eigvals) {
    const std::size_t n = mat.rows;
    Matrix work(n, n);
    Matrix vecs_t(n, n);
    eigvals.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        vecs_t(i, i) = Complex{1.0, 0.0};
        eigvals[i] = mat(i, i).real();
        work(i, i) = Complex{eigvals[i], 0.0};
        for (std::size_t j = i + 1; j < n; ++j) {
            const Complex avg = 0.5 * (mat(i, j) + std::conj(mat(j, i)));
            work(i, j) = avg;
            work(j, i) = std::conj(avg);
        }
    }

    double frob_sq = 0.0;
    for (const Complex& v : work.values) {
        frob_sq += std::norm(v);
    }
    const double frob_norm = std::sqrt(std::max(frob_sq, 1.0e-30));
    const double tol = 1.0e-6 * frob_norm;

    constexpr int kMaxSweeps = 12;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double off_sq = 0.0;
        double max_off = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            const Complex* row_p = &work.values[p * n];
            for (std::size_t q = p + 1; q < n; ++q) {
                const double ns = std::norm(row_p[q]);
                off_sq += ns;
                if (ns > max_off) max_off = ns;
            }
        }
        max_off = std::sqrt(max_off);
        if (max_off <= tol) {
            break;
        }
        const double sweep_thresh = (sweep < 4)
            ? std::max(tol, 0.25 * std::sqrt(off_sq) / static_cast<double>(n))
            : tol;
        for (std::size_t p = 0; p < n; ++p) {
            Complex* w_row_p = &work.values[p * n];
            Complex* v_row_p = &vecs_t.values[p * n];
            // Complex Rutishauser-Jacobi 2x2 unitary plane rotation annihilating A_{pq}:
            //   tau = (d_p - d_q) / (2 |A_{pq}|),  t = sgn(tau) / (|tau| + sqrt(1 + tau^2)),
            //   c = 1 / sqrt(1 + t^2),             s = t * c.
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

                // Secant update of diagonal eigenvalues and exact zeroing of pivot (p, q).
                eigvals[p] += t * r;
                eigvals[q] -= t * r;
                w_row_p[p] = Complex{eigvals[p], 0.0};
                Complex* w_row_q = &work.values[q * n];
                w_row_q[q] = Complex{eigvals[q], 0.0};
                w_row_p[q] = Complex{};
                w_row_q[p] = Complex{};

                // Update rows p and q contiguously, then mirror Hermitian columns p and q.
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
                // Accumulate unitary eigenvector basis row-wise in `vecs_t` (V^T).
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

    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return eigvals[a] > eigvals[b];
    });
    eigvecs = Matrix(n, n);
    std::vector<double> sorted_vals(n);
    for (std::size_t col = 0; col < n; ++col) {
        const std::size_t src = order[col];
        sorted_vals[col] = eigvals[src];
        const Complex* src_row = &vecs_t.values[src * n];
        for (std::size_t row = 0; row < n; ++row) {
            eigvecs(row, col) = src_row[row];
        }
    }
    eigvals = std::move(sorted_vals);
}

/// Project a Hermitian difference matrix `diff` (such as `\hat{R}_{yy} - \hat{R}_{\mathrm{sig}}`
/// or the variance-corrected DD-Data residual covariance) onto the positive-definite cone
/// `\mathcal{P}_{\succeq \hat{\sigma}_{\mathrm{tail}}^2}` using a single eigendecomposition:
///   - By Weyl's eigenvalue interlacing theorem, subtracting a rank-`U` positive semidefinite
///     signal term leaves the interior noise-subspace eigenvalues `[U, M - U)` anchored at
///     the clean thermal background floor `\hat{\sigma}_{\mathrm{tail}}^2`, while finite-sample
///     undershoot affects at most the bottom `U` eigenvalues.
///   - Clamping every eigenvalue below `floor_val = max(regularizer, vals[idx])` up to `floor_val`
///     restores strict positive definiteness without biasing dominant interferer modes.
///   - `idx` is the median of `[U, M - U)`. At `M = 2U` (e.g. 16x8) that interval is empty and
///     `idx = U`, the first eigenvalue past the bottom-`U` undershoot region; the `U / 2`
///     fallback applies only for `M < 2U`. (The published Campaign B used `M >= 2U`; a later
///     `M > 2U` regression sent 16x8 to the fallback, flooring at the 5th-largest eigenvalue.)
Matrix clamp_hermitian_psd_auto(const Matrix& diff, std::size_t users, double regularizer) {
    const std::size_t n = diff.rows;
    Matrix vecs;
    std::vector<double> vals;
    hermitian_jacobi_sorted(diff, vecs, vals);
    double floor_val = regularizer;
    if (n > users && !vals.empty()) {
        const std::size_t idx = std::min(n - 1, (n >= 2 * users) ? (users + (n - 2 * users) / 2) : (users / 2));
        if (vals[idx] > regularizer) {
            floor_val = vals[idx];
        }
    }
    Matrix clamped(n, n);
    for (std::size_t k = 0; k < n; ++k) {
        const double lam = std::max(floor_val, vals[k]);
        for (std::size_t i = 0; i < n; ++i) {
            const Complex l_vi = lam * vecs(i, k);
            Complex* row_i = &clamped(i, 0);
            for (std::size_t j = 0; j <= i; ++j) {
                row_i[j] += l_vi * std::conj(vecs(j, k));
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        clamped(i, i) = Complex{clamped(i, i).real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
            clamped(j, i) = std::conj(clamped(i, j));
        }
    }
    return clamped;
}

/// Separable 1-D PAM soft posterior mean `\bar{s} = E[s | r]` and variance `v = Var(s | r)`
/// under complex Gaussian observation natural parameters `(\tau, \eta = \tau r)`:
///   \log w(a) = -\tau a^2 + 2 \Re(\eta) a  (up to additive constant -\tau (\Re r)^2),
/// evaluated independently on I and Q axes in `2 \sqrt{|\mathcal{Q}|}` real exponentials
/// with max-shift log-domain stabilization against overflow/underflow.
void pam_soft_posterior(const Constellation& qam, double tau, Complex eta,
                        Complex& mean_out, double& var_out) {
    const std::size_t side = qam.axis_levels.size();
    const double* levels = qam.axis_levels.data();
    std::array<double, 16> log_w{};
    std::array<double, 16> probs{};

    const auto one_axis = [&](double eta_coord, double& ax_mean, double& ax_var) {
        double max_w = -1.0e300;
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
        const double inv_mass = 1.0 / std::max(1.0e-300, mass);
        ax_mean = first * inv_mass;
        double second = 0.0;
        for (std::size_t i = 0; i < side; ++i) {
            const double d = levels[i] - ax_mean;
            second += (probs[i] * inv_mass) * d * d;
        }
        ax_var = second;
    };

    double mr = 0.0, vr = 0.0, mi = 0.0, vi = 0.0;
    one_axis(eta.real(), mr, vr);
    one_axis(eta.imag(), mi, vi);
    mean_out = Complex{mr, mi};
    var_out = std::clamp(vr + vi, 0.0, 1.0);
}

} // namespace

// ============================================================================
// 7. Public Spatial Covariance Estimators (N3--N6, E1--E3) & Cholesky Whitening
// ============================================================================

/// Public wrapper around `finalize_shrunk_covariance()` for unit tests and offline studies.
SpatialNoiseCovariance shrink_sample_covariance(
    Matrix sample_covariance, std::size_t sample_count,
    SpatialShrinkage mode, double regularizer) {
    return finalize_shrunk_covariance(std::move(sample_covariance), sample_count, mode, regularizer);
}

/// Single-pass DM-RS pilot-residual spatial covariance estimator
/// (Monograph Section 3.4.2, Eq. (eq:sample_rww), Models N3--N6):
///   e[s, f] = y_p[s, f] - \hat{H}[f] p[s, f],
///   \hat{R}_{ww,b} = \frac{1}{T_{\mathrm{p}}} \sum_{s=0}^{S_{\mathrm{p}}-1} \sum_{f \in [tone\_begin, tone\_end)} e[s,f] e[s,f]^H,
/// followed by diagonal/unshrunk/RBLW/OAS regularization in `finalize_shrunk_covariance()`.
SpatialNoiseCovariance estimate_spatial_noise_covariance(
    const Matrix& pilots, const Matrix& pilot_observations,
    const std::vector<Matrix>& estimated_channels,
    std::size_t tone_begin, std::size_t tone_end,
    SpatialShrinkage mode, double regularizer) {
    const std::size_t frequencies = estimated_channels.size();
    if (frequencies == 0 || tone_begin >= tone_end || tone_end > frequencies
        || pilots.rows == 0 || pilots.rows % frequencies != 0
        || pilot_observations.rows != pilots.rows || pilot_observations.columns == 0
        || !(regularizer > 0.0) || !std::isfinite(regularizer)) {
        throw std::invalid_argument("Invalid spatial noise covariance estimation input");
    }
    const std::size_t dmrs_symbols = pilots.rows / frequencies;
    const std::size_t antennas = pilot_observations.columns;
    const std::size_t users = pilots.columns;
    for (std::size_t f = tone_begin; f < tone_end; ++f) {
        if (estimated_channels[f].rows != antennas || estimated_channels[f].columns != users) {
            throw std::invalid_argument("Estimated channel dimensions do not match pilot observations");
        }
    }

    const std::size_t sample_count = (tone_end - tone_begin) * dmrs_symbols;
    const double inv_samples = 1.0 / static_cast<double>(sample_count);

    Matrix r_sample(antennas, antennas);
    std::vector<Complex> residual(antennas);

    // Sweep all T_p = (tone_end - tone_begin) * S_p pilot resource elements in the PRB,
    // subtracting the reconstructed intra-cell DM-RS contribution \sum_u \hat{h}_u[f] P_u[s,f]
    // from each received antenna vector y_p[s,f] and accumulating the lower Hermitian triangle.
    for (std::size_t s = 0; s < dmrs_symbols; ++s) {
        for (std::size_t f = tone_begin; f < tone_end; ++f) {
            const std::size_t row = s * frequencies + f;
            const Matrix& h_f = estimated_channels[f];
            const Complex* obs_row = &pilot_observations(row, 0);
            std::copy_n(obs_row, antennas, residual.begin());
            for (std::size_t u = 0; u < users; ++u) {
                const Complex p = pilots(row, u);
                if (std::norm(p) <= 1.0e-30) continue; // Inactive comb-2 tone for port `u`.
                for (std::size_t m = 0; m < antennas; ++m) {
                    residual[m] -= h_f(m, u) * p;
                }
            }
            if (mode == SpatialShrinkage::diagonal_dmrs) {
                // Model N3 (`Diag-MMSE`): accumulate per-antenna diagonal variances only.
                for (std::size_t m = 0; m < antennas; ++m) {
                    r_sample(m, m) += Complex{std::norm(residual[m]) * inv_samples, 0.0};
                }
            } else {
                // Models N4--N6: accumulate lower triangle of full M x M spatial outer product e e^H.
                for (std::size_t i = 0; i < antennas; ++i) {
                    const Complex ei_scaled = residual[i] * inv_samples;
                    Complex* row_i = &r_sample(i, 0);
                    for (std::size_t j = 0; j <= i; ++j) {
                        row_i[j] += ei_scaled * std::conj(residual[j]);
                    }
                }
            }
        }
    }
    return finalize_shrunk_covariance(std::move(r_sample), sample_count, mode, regularizer);
}

/// Empirical received data-symbol signal covariance across `T_d = (tone_end - tone_begin) * S_d`
/// PUSCH data resource elements (Monograph Section 3.4.1, Eq. (eq:signal_cov_decomp)):
///   \hat{R}_{yy,b} = \frac{1}{T_{\mathrm{d}}} \sum_{s=0}^{S_{\mathrm{d}}-1} \sum_{f \in \mathcal{F}_b} y[s, f] y[s, f]^H.
Matrix estimate_signal_covariance(
    const Matrix& data_observations, std::size_t frequencies,
    std::size_t tone_begin, std::size_t tone_end) {
    if (frequencies == 0 || tone_begin >= tone_end || tone_end > frequencies
        || data_observations.rows == 0 || data_observations.rows % frequencies != 0
        || data_observations.columns == 0) {
        throw std::invalid_argument("Invalid data signal covariance estimation input");
    }
    const std::size_t data_symbols = data_observations.rows / frequencies;
    const std::size_t antennas = data_observations.columns;
    const std::size_t sample_count = (tone_end - tone_begin) * data_symbols;
    const double inv_samples = 1.0 / static_cast<double>(sample_count);

    Matrix r_yy(antennas, antennas);
    for (std::size_t s = 0; s < data_symbols; ++s) {
        for (std::size_t f = tone_begin; f < tone_end; ++f) {
            const Complex* y_row = &data_observations(s * frequencies + f, 0);
            for (std::size_t i = 0; i < antennas; ++i) {
                const Complex yi_scaled = y_row[i] * inv_samples;
                Complex* row_i = &r_yy(i, 0);
                for (std::size_t j = 0; j <= i; ++j) {
                    row_i[j] += yi_scaled * std::conj(y_row[j]);
                }
            }
        }
    }
    for (std::size_t i = 0; i < antennas; ++i) {
        r_yy(i, i) = Complex{r_yy(i, i).real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
            r_yy(j, i) = std::conj(r_yy(i, j));
        }
    }
    return r_yy;
}

/// Extension E1 (`SigCov-Sub`, Monograph Section 3.4.3):
/// Estimates interference-plus-noise covariance without preliminary symbol decisions by
/// subtracting the intra-cell channel covariance `\hat{R}_{\mathrm{sig},b} = \frac{1}{|\mathcal{F}_b|} \sum_f \hat{H}[f]\hat{H}[f]^H`
/// from the empirical received data covariance `\hat{R}_{yy,b}`, clamping negative finite-sample
/// eigenvalues to the Weyl noise-subspace median floor, and applying OAS/RBLW shrinkage (`T = T_d`).
SpatialNoiseCovariance estimate_sigcov_sub_noise_covariance(
    const Matrix& data_observations,
    const std::vector<Matrix>& estimated_channels,
    std::size_t tone_begin, std::size_t tone_end,
    SpatialShrinkage mode, double regularizer) {
    const std::size_t frequencies = estimated_channels.size();
    if (frequencies == 0 || tone_begin >= tone_end || tone_end > frequencies
        || !(regularizer > 0.0) || !std::isfinite(regularizer)) {
        throw std::invalid_argument("Invalid SigCov-Sub covariance input");
    }
    const Matrix r_yy = estimate_signal_covariance(data_observations, frequencies, tone_begin, tone_end);
    const std::size_t antennas = r_yy.rows;
    const std::size_t users = estimated_channels[tone_begin].columns;
    const std::size_t data_symbols = data_observations.rows / frequencies;
    const std::size_t sample_count = (tone_end - tone_begin) * data_symbols;

    // Subtract tone-averaged intra-cell signal covariance (1/|F_b|) \sum_f \hat{H}[f] \hat{H}[f]^H
    // under unit-energy QAM prior E[s s^H] = I_U from the empirical data covariance \hat{R}_{yy,b}.
    Matrix diff = r_yy;
    const double inv_tones = 1.0 / static_cast<double>(tone_end - tone_begin);
    for (std::size_t f = tone_begin; f < tone_end; ++f) {
        const Matrix& h_f = estimated_channels[f];
        if (h_f.rows != antennas || h_f.columns != users) {
            throw std::invalid_argument("Channel dimensions mismatch in SigCov-Sub");
        }
        for (std::size_t i = 0; i < antennas; ++i) {
            const Complex* hi = &h_f(i, 0);
            for (std::size_t j = 0; j <= i; ++j) {
                const Complex* hj = &h_f(j, 0);
                Complex hh{};
                for (std::size_t u = 0; u < users; ++u) {
                    hh += hi[u] * std::conj(hj[u]);
                }
                diff(i, j) -= inv_tones * hh;
            }
        }
    }
    for (std::size_t i = 0; i < antennas; ++i) {
        diff(i, i) = Complex{diff(i, i).real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
            diff(j, i) = std::conj(diff(i, j));
        }
    }
    Matrix clamped = clamp_hermitian_psd_auto(diff, users, regularizer);
    return finalize_shrunk_covariance(std::move(clamped), sample_count, mode, regularizer);
}

/// Extension E3 (`DD-Data`, Monograph Section 3.4.3, Eq. (eq:dd_data_cov)):
/// Variance-corrected decision-directed data-residual spatial covariance estimator across `T_d` data REs:
///   1. Pre-whitens `(y, \hat{H}[f])` using the previous pass's whitening factor `stage1_cov.cholesky_lower`
///      and tone scale `stage1_tone_noise_scale[f]`, solving the U x U whitened LMMSE system per tone.
///   2. Extracts each stream's unbiased extrinsic Gaussian precision `\tau_u = (1 - g_u) / g_u` and
///      natural mean `\eta_u = z_u / g_u` (`g_u = [A^{-1}]_{uu} \bar{\sigma}^2`), then evaluates exact
///      separable 1-D PAM posterior symbol means `\bar{s}_u[f,s]` and uncertainties `v_u[f,s]`.
///   3. Accumulates `(y - \hat{H}\bar{s})(y - \hat{H}\bar{s})^H - \hat{H} \diag(v) \hat{H}^H` in
///      the unwhitened antenna domain across all `T_d = 144` data REs of the PRB:
///      - Subtracting `\hat{H} \diag(v) \hat{H}^H` removes posterior symbol-error self-bias at low SNR;
///      - Under coherent DM-RS pilot contamination (`\hat{h}_{u_j} \approx h_{u_j} + h_{\mathrm{ext},j}`),
///        independent data modulation (`x_{\mathrm{ext},j} != s_{u_j}`) directly exposes `h_{\mathrm{ext},j} h_{\mathrm{ext},j}^H`!
///   4. Projects onto the PSD cone (`clamp_hermitian_psd_auto`) and applies OAS shrinkage (`T = T_d`).
SpatialNoiseCovariance estimate_dd_data_noise_covariance(
    const Matrix& data_observations,
    const std::vector<Matrix>& estimated_channels,
    const SpatialNoiseCovariance& stage1_cov,
    const std::vector<double>& stage1_tone_noise_scale,
    const Constellation& qam,
    std::size_t tone_begin, std::size_t tone_end,
    SpatialShrinkage mode, double regularizer) {
    const std::size_t frequencies = estimated_channels.size();
    if (frequencies == 0 || tone_begin >= tone_end || tone_end > frequencies
        || data_observations.rows == 0 || data_observations.rows % frequencies != 0
        || stage1_tone_noise_scale.size() != frequencies
        || !(regularizer > 0.0) || !std::isfinite(regularizer)) {
        throw std::invalid_argument("Invalid DD-Data covariance input");
    }
    const std::size_t data_symbols = data_observations.rows / frequencies;
    const std::size_t antennas = data_observations.columns;
    const std::size_t users = estimated_channels[tone_begin].columns;
    const std::size_t sample_count = (tone_end - tone_begin) * data_symbols;
    const double inv_samples = 1.0 / static_cast<double>(sample_count);

    Matrix diff(antennas, antennas);
    std::vector<Complex> y_vec(antennas);
    std::vector<Complex> residual(antennas);
    std::vector<Complex> s_mean(users);
    std::vector<double> s_var(users);

    for (std::size_t f = tone_begin; f < tone_end; ++f) {
        // Pre-whiten tone channel \bar{H}[f] = L_w^{-1} \hat{H}[f] and form U x U Gram inverse
        // A^{-1} = (\bar{\sigma}^2 I_U + \bar{H}^H \bar{H})^{-1} once per tone.
        const Matrix& h_f = estimated_channels[f];
        const Matrix h_bar = whiten_channel_matrix(stage1_cov.cholesky_lower, h_f);
        const double sigma2_bar = std::max(1.0e-12, stage1_tone_noise_scale[f]);
        Matrix a_mat = multiply(hermitian(h_bar), h_bar);
        for (std::size_t u = 0; u < users; ++u) {
            a_mat(u, u) += Complex{sigma2_bar, 0.0};
        }
        const Matrix a_inv = inverse_positive_definite(a_mat);
        const Matrix h_bar_h = hermitian(h_bar);

        for (std::size_t s = 0; s < data_symbols; ++s) {
            std::copy_n(&data_observations(s * frequencies + f, 0), antennas, y_vec.begin());
            const auto y_bar = whiten_observation_vector(stage1_cov.cholesky_lower, y_vec);
            const auto b_vec = multiply(h_bar_h, y_bar);
            const auto z_vec = multiply(a_inv, b_vec);

            // Convert biased MMSE output z_u = \mu_u s_u + e_u (\mu_u = 1 - g_u, g_u = [A^{-1}]_{uu} \bar{\sigma}^2)
            // into natural Gaussian parameters (\tau_u = \mu_u / g_u, \eta_u = z_u / g_u) for soft QAM denoising.
            for (std::size_t u = 0; u < users; ++u) {
                const double g_u = std::clamp(a_inv(u, u).real() * sigma2_bar, 1.0e-6, 1.0);
                const double mu_u = 1.0 - g_u;
                if (mu_u <= 1.0e-6) {
                    s_mean[u] = Complex{};
                    s_var[u] = 1.0;
                } else {
                    const double tau_u = mu_u / g_u;
                    const Complex eta_u = z_vec[u] / g_u;
                    pam_soft_posterior(qam, tau_u, eta_u, s_mean[u], s_var[u]);
                }
            }

            // Reconstruct unwhitened antenna-space data residual r = y - \hat{H} \bar{s}.
            std::copy(y_vec.begin(), y_vec.end(), residual.begin());
            for (std::size_t m = 0; m < antennas; ++m) {
                const Complex* hm = &h_f(m, 0);
                Complex hs{};
                for (std::size_t u = 0; u < users; ++u) {
                    hs += hm[u] * s_mean[u];
                }
                residual[m] -= hs;
            }

            // Accumulate lower triangle of (1/T_d) [ r r^H - \hat{H} \diag(v) \hat{H}^H ].
            for (std::size_t i = 0; i < antennas; ++i) {
                const Complex* hi = &h_f(i, 0);
                const Complex ri_scaled = residual[i] * inv_samples;
                Complex* row_i = &diff(i, 0);
                for (std::size_t j = 0; j <= i; ++j) {
                    const Complex* hj = &h_f(j, 0);
                    Complex hvh{};
                    for (std::size_t u = 0; u < users; ++u) {
                        hvh += s_var[u] * hi[u] * std::conj(hj[u]);
                    }
                    row_i[j] += ri_scaled * std::conj(residual[j]) - inv_samples * hvh;
                }
            }
        }
    }
    for (std::size_t i = 0; i < antennas; ++i) {
        diff(i, i) = Complex{diff(i, i).real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
            diff(j, i) = std::conj(diff(i, j));
        }
    }
    Matrix clamped = clamp_hermitian_psd_auto(diff, users, regularizer);
    return finalize_shrunk_covariance(std::move(clamped), sample_count, mode, regularizer);
}

/// Extension E2 (`Subspace-Ryy`, Yin-Gesbert / Mueller-Vehkapera blind subspace method;
/// Monograph Section 3.4.3):
///   1. Eigendecomposes the slot's received data signal covariance `\hat{R}_{yy} = \sum_k \hat{\lambda}_k \hat{u}_k \hat{u}_k^H`.
///   2. Projects `\hat{H}[f]` onto the top-`U` signal subspace `P_S = \sum_{k < U} \hat{u}_k \hat{u}_k^H`
///      to reject orthogonal out-of-cell pilot components on low-rank channels.
///   3. Reconstructs the complementary disturbance covariance on `k >= U` (replacing the
///      projected top-`U` directions by the noise-subspace median floor `tail_var`) and shrinks via OAS.
SubspaceDecontaminationResult decontaminate_signal_subspace_and_covariance(
    const Matrix& data_observations,
    const std::vector<Matrix>& estimated_channels,
    SpatialShrinkage mode, double regularizer) {
    const std::size_t frequencies = estimated_channels.size();
    if (frequencies == 0 || data_observations.rows == 0
        || data_observations.rows % frequencies != 0
        || !(regularizer > 0.0) || !std::isfinite(regularizer)) {
        throw std::invalid_argument("Invalid Subspace-Ryy decontamination input");
    }
    const Matrix r_yy = estimate_signal_covariance(data_observations, frequencies, 0, frequencies);
    const std::size_t antennas = r_yy.rows;
    const std::size_t users = estimated_channels.front().columns;
    const std::size_t sample_count = data_observations.rows;

    Matrix eigvecs;
    std::vector<double> eigvals;
    hermitian_jacobi_sorted(r_yy, eigvecs, eigvals);

    // Estimate background thermal floor from the median eigenvalue of the orthogonal complement [U, M),
    // construct the rank-U signal-subspace projector P_S = \sum_{k=0}^{U-1} \hat{u}_k \hat{u}_k^H,
    // and reconstruct the complementary interference-plus-noise covariance on k >= U.
    double tail_var = regularizer;
    if (antennas > users) {
        const std::size_t mid_idx = std::min(antennas - 1, users + (antennas - users) / 2);
        tail_var = std::max(regularizer, eigvals[mid_idx]);
    } else if (!eigvals.empty()) {
        tail_var = std::max(regularizer, eigvals.back());
    }

    const std::size_t sig_rank = std::min(users, antennas);
    Matrix p_sig(antennas, antennas);
    for (std::size_t k = 0; k < sig_rank; ++k) {
        for (std::size_t i = 0; i < antennas; ++i) {
            const Complex vi = eigvecs(i, k);
            for (std::size_t j = 0; j <= i; ++j) {
                p_sig(i, j) += vi * std::conj(eigvecs(j, k));
            }
        }
    }
    for (std::size_t i = 0; i < antennas; ++i) {
        p_sig(i, i) = Complex{p_sig(i, i).real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
            p_sig(j, i) = std::conj(p_sig(i, j));
        }
    }

    SubspaceDecontaminationResult res;
    res.tail_noise_variance = tail_var;
    res.decontaminated_channels.reserve(frequencies);
    for (std::size_t f = 0; f < frequencies; ++f) {
        res.decontaminated_channels.push_back(
            antennas > users ? multiply(p_sig, estimated_channels[f]) : estimated_channels[f]);
    }

    Matrix r_perp(antennas, antennas);
    for (std::size_t k = 0; k < antennas; ++k) {
        const double lam = (k < sig_rank) ? tail_var : std::max(tail_var, eigvals[k]);
        for (std::size_t i = 0; i < antennas; ++i) {
            const Complex l_vi = lam * eigvecs(i, k);
            Complex* row_i = &r_perp(i, 0);
            for (std::size_t j = 0; j <= i; ++j) {
                row_i[j] += l_vi * std::conj(eigvecs(j, k));
            }
        }
    }
    for (std::size_t i = 0; i < antennas; ++i) {
        r_perp(i, i) = Complex{r_perp(i, i).real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
            r_perp(j, i) = std::conj(r_perp(i, j));
        }
    }
    res.noise_covariance = finalize_shrunk_covariance(std::move(r_perp), sample_count, mode, regularizer);
    return res;
}

/// Lower-triangular forward substitution `\bar{y} = L_w^{-1} y` (`\frac{1}{2} M^2` CMACs/RE;
/// Monograph Section 4.3, Eq. (eq:cholesky_prewhitening)), mapping colored interference
/// covariance `L_w L_w^H` onto spatially white unit-variance coordinates.
std::vector<Complex> whiten_observation_vector(const Matrix& cholesky_lower,
                                               const std::vector<Complex>& observation) {
    const std::size_t m_rows = cholesky_lower.rows;
    if (m_rows == 0 || cholesky_lower.columns != m_rows || observation.size() != m_rows) {
        throw std::invalid_argument("Whitening factor and observation dimensions do not match");
    }
    std::vector<Complex> whitened(m_rows);
    for (std::size_t i = 0; i < m_rows; ++i) {
        Complex sum = observation[i];
        const Complex* l_row = &cholesky_lower.values[i * m_rows];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= l_row[k] * whitened[k];
        }
        whitened[i] = sum / l_row[i].real();
    }
    return whitened;
}

/// Batched lower-triangular forward substitution `\bar{H} = L_w^{-1} H` across all `U`
/// user columns simultaneously (`\frac{1}{2} M^2 U` CMACs/tone; Eq. (eq:cholesky_prewhitening)),
/// streaming row-by-row across user columns for contiguous SIMD/cache locality.
Matrix whiten_channel_matrix(const Matrix& cholesky_lower, const Matrix& channel) {
    const std::size_t m_rows = cholesky_lower.rows;
    const std::size_t users = channel.columns;
    if (m_rows == 0 || cholesky_lower.columns != m_rows || channel.rows != m_rows) {
        throw std::invalid_argument("Whitening factor and channel dimensions do not match");
    }
    Matrix whitened(m_rows, users);
    for (std::size_t i = 0; i < m_rows; ++i) {
        const Complex* l_row = &cholesky_lower.values[i * m_rows];
        const double inv_diag = 1.0 / l_row[i].real();
        Complex* dst_row = &whitened.values[i * users];
        const Complex* src_row = &channel.values[i * users];
        std::copy_n(src_row, users, dst_row);
        for (std::size_t k = 0; k < i; ++k) {
            const Complex l_ik = l_row[k];
            const Complex* prev_row = &whitened.values[k * users];
            for (std::size_t u = 0; u < users; ++u) {
                dst_row[u] -= l_ik * prev_row[u];
            }
        }
        for (std::size_t u = 0; u < users; ++u) {
            dst_row[u] *= inv_diag;
        }
    }
    return whitened;
}

} // namespace isac::mimo
