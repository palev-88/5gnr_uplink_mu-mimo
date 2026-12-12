// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
/// @file uma_channel.cpp
/// @brief 3GPP TR 38.901 Urban Macro (`UMa`) NLOS stochastic fast-fading ray
///        synthesis (Clause 7.5, Steps 1–11; Tables 7.4.1-1 and 7.5-2..7.5-6)
///        for single-antenna uplink UEs.
///
/// ### Stochastic Geometry & 3GPP TR 38.901 Clause 7.5 Synthesis Pipeline
/// Unlike the fixed angular/delay templates of `CDL-A/C/D`, `UMa NLOS` draws a
/// fresh per-UE large-scale and small-scale propagation environment on every
/// drop across a $120^\circ$ macro-cell sector annulus
/// $d_{2\text{D}} \in [35\text{ m}, 250\text{ m}]$ ($h_{\text{BS}} = 25\text{ m}$,
/// $h_{\text{UT}} = 1.5\text{ m}$):
/// 1. **6-D Cholesky-Correlated Large-Scale Parameters (`draw_large_scale`, Step 4):**
///    Draws $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, I_6)$ and applies the lower
///    Cholesky factor $L$ ($C_{\text{LSP}} = L L^T$, Table 7.5-6) to correlate
///    shadow fading $\text{SF}$ (in dB) with the five log10-Gaussian spreads
///    $[\log_{10}\text{DS}, \log_{10}\text{ASD}, \log_{10}\text{ASA}, \log_{10}\text{ZSD}, \log_{10}\text{ZSA}]^T$.
///    In particular, the RMS delay spread $\text{DS} = 10^{\mu_{\lg\text{DS}}(f_c) + \sigma_{\lg\text{DS}} \tilde{g}_1}$
///    is **log-normally distributed** across UE drops (with $f_c$ clamped to
///    $6\text{ GHz}$ below $6\text{ GHz}$ per Table 7.5-6 Note 6), while azimuth
///    spreads are capped at $104^\circ$ and zenith spreads at $52^\circ$.
/// 2. **20 Exponential Clusters + 3-Subcluster Delay Splitting (Steps 5, 6, 11):**
///    Synthesizes $N = 20$ clusters (`numClusters = 20`) with exponential raw
///    delays $\tau'_n = -r_\tau \text{DS} \ln U_n$ ($r_\tau = 2.3$), shifts the
///    earliest cluster to $\tau_0 = 0$, weights cluster powers by an exponential
///    PDP times $3\text{ dB}$ per-cluster log-normal shadowing, and prunes
///    clusters $> 25\text{ dB}$ below the strongest cluster. Each surviving
///    cluster expands into $M = 20$ rays; on the **two strongest clusters**
///    (`strength_order[0]` and `strength_order[1]`), those 20 rays split into
///    **3 subclusters** of $\{10, 6, 4\}$ rays at delay offsets
///    $\{0,\, 1.28 c_{\text{DS}},\, 2.56 c_{\text{DS}}\}$ (Table 7.5-5).
/// 3. **Departure Angles, Random Ray Coupling & Initial Phases (Steps 7, 8, 10):**
///    Cluster BS departure angles follow the wrapped-Gaussian azimuth
///    ($C_\phi^{\text{NLOS}} = 1.289$, Table 7.5-2) and Laplacian zenith
///    ($C_\theta^{\text{NLOS}} = 1.178$, Table 7.5-4) inverse-power mappings
///    around $(\phi_{\text{LOS}}, \theta_{\text{LOS}} + \mu_{\text{offset,ZOD}})$.
///    Intra-cluster azimuth and zenith basis offsets (Table 7.5-3) are randomly
///    permuted per cluster via `std::shuffle`, and rays receive i.i.d. uniform
///    phases $\Phi_{n,m} \sim \mathcal{U}(-180^\circ, +180^\circ)$.
///
/// See `uma_channel.hpp` for explicit modeling boundaries (independent UE drops
/// without 2-D spatial correlation grids, isotropic co-polarized single-antenna
/// UEs, and a disjoint 4,000-drop Monte Carlo PDP prior for DM-RS LMMSE).

#include "nr_mimo/uma_channel.hpp"
#include "../generated/nr_cdl_a_uma_constants.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>

namespace isac::mimo {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSpeedOfLight = 299792458.0;
constexpr double kBsHeightMeters = 25.0;
constexpr double kUtHeightMeters = 1.5;
constexpr double kMinDistance2dMeters = 35.0;
constexpr double kMaxDistance2dMeters = 250.0;
constexpr std::size_t kRaysPerCluster = 20;

// TR 38.901 Table 7.5-3: 20 deterministic symmetric intra-cluster ray angle
// basis offsets alpha_m (degrees per degree of cluster RMS angular spread).
constexpr double kRayAngleOffsets[]{
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492, 0.3715, -0.3715,
    0.5129, -0.5129, 0.6797, -0.6797, 0.8844, -0.8844, 1.1481, -1.1481,
    1.5195, -1.5195, 2.1551, -2.1551};

// TR 38.901 Table 7.5-5: zero-based subcluster index s in {0, 1, 2} for the 20
// rays of each of the two strongest clusters:
//   - Subcluster 0 (s = 0, delay + 0.00 * c_DS): 10 rays {0..7, 18, 19}
//   - Subcluster 1 (s = 1, delay + 1.28 * c_DS):  6 rays {8..11, 16, 17}
//   - Subcluster 2 (s = 2, delay + 2.56 * c_DS):  4 rays {12..15}.
constexpr int kSubclusterOfRay[]{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 0, 0};

/// @brief Realization of the 6 correlated TR 38.901 UMa NLOS large-scale parameters.
struct LargeScaleParameters {
    double shadow_fading_db;             ///< Log-normal shadow fading $\text{SF} \sim \mathcal{N}(0, \sigma_{\text{SF}}^2)$ in dB ($\sigma_{\text{SF}} = 6\text{ dB}$).
    double delay_spread_s;               ///< Log-normal RMS delay spread $\text{DS}$ in seconds.
    double azimuth_spread_departure_deg; ///< BS azimuth spread of departure $\text{ASD} \le 104^\circ$.
    double azimuth_spread_arrival_deg;   ///< UE azimuth spread of arrival $\text{ASA} \le 104^\circ$.
    double zenith_spread_departure_deg;  ///< BS zenith spread of departure $\text{ZSD} \le 52^\circ$.
    double zenith_spread_arrival_deg;    ///< UE zenith spread of arrival $\text{ZSA} \le 52^\circ$.
};

// =============================================================================
// 1. Step 4: 6-D Cholesky-Correlated Large-Scale Parameter Synthesis
// =============================================================================

/// @brief TR 38.901 Clause 7.5 Step 4: draw correlated large-scale parameters
///        `[SF, DS, ASD, ASA, ZSD, ZSA]` via 6-D Cholesky factorization.
///
/// Because the symmetric positive-definite $6 \times 6$ LSP cross-correlation
/// matrix $C_{\text{LSP}}$ in TR 38.901 Table 7.5-6 is a compile-time constant,
/// its lower-triangular Cholesky factor $L$ ($C_{\text{LSP}} = L L^T$) is
/// evaluated once in a C++17 thread-safe `static const` lambda and reused
/// across every UE drop without altering `rng` draw order ($\tilde{\mathbf{g}} = L \mathbf{w}$,
/// $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, I_6)$).
LargeScaleParameters draw_large_scale(double fc_ghz, double distance_2d, std::mt19937_64& rng) {
    using namespace uma_nlos;
    const double log_fc = std::log10(fc_ghz);

    static const auto kCholeskyLower = [] {
        const std::array<std::array<double, 6>, 6> correlation{{
            {1.0, corrDSvsSF, corrASDvsSF, corrASAvsSF, corrZSDvsSF, corrZSAvsSF},
            {corrDSvsSF, 1.0, corrASDvsDS, corrASAvsDS, corrZSDvsDS, corrZSAvsDS},
            {corrASDvsSF, corrASDvsDS, 1.0, corrASDvsASA, corrZSDvsASD, corrZSAvsASD},
            {corrASAvsSF, corrASAvsDS, corrASDvsASA, 1.0, corrZSDvsASA, corrZSAvsASA},
            {corrZSDvsSF, corrZSDvsDS, corrZSDvsASD, corrZSDvsASA, 1.0, corrZSDvsZSA},
            {corrZSAvsSF, corrZSAvsDS, corrZSAvsASD, corrZSAvsASA, corrZSDvsZSA, 1.0}}};
        std::array<std::array<double, 6>, 6> lower{};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = correlation[i][j];
                for (int k = 0; k < j; ++k) {
                    sum -= lower[i][k] * lower[j][k];
                }
                if (i == j) {
                    if (!(sum > 0.0)) {
                        throw std::logic_error("UMa LSP correlation is not positive definite");
                    }
                    lower[i][i] = std::sqrt(sum);
                } else {
                    lower[i][j] = sum / lower[j][j];
                }
            }
        }
        return lower;
    }();

    std::normal_distribution<double> standard_normal;
    std::array<double, 6> white_draws{};
    std::array<double, 6> correlated{};
    for (double& val : white_draws) {
        val = standard_normal(rng);
    }
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k <= i; ++k) {
            correlated[i] += kCholeskyLower[i][k] * white_draws[k];
        }
    }

    // Table 7.5-7 UMa NLOS distance-dependent ZSD log10-mean mu_{lgZSD}.
    const double zsd_log_mean =
        std::max(-0.5, -2.1 * distance_2d / 1000.0 - 0.01 * (kUtHeightMeters - 1.5) + 0.9);
    return {
        sigmaSF * correlated[0],
        std::pow(10.0, muDSa * log_fc + muDSc + sigmaDSc * correlated[1]),
        std::min(104.0, std::pow(10.0, muASDa * log_fc + muASDc + sigmaASDc * correlated[2])),
        std::min(104.0, std::pow(10.0, muASAa * log_fc + muASAc + sigmaASAc * correlated[3])),
        std::min(52.0, std::pow(10.0, zsd_log_mean + sigmaZSD * correlated[4])),
        std::min(52.0, std::pow(10.0, muZSAa * log_fc + muZSAc + sigmaZSAc * correlated[5]))};
}

/// @brief Wrap an azimuth angle into $[-180^\circ, +180^\circ]$.
double wrap_azimuth(double degrees) {
    return std::remainder(degrees, 360.0);
}

/// @brief Reflect/fold a zenith angle onto $[0^\circ, 180^\circ]$ per TR 38.901 Step 7.
double fold_zenith(double degrees) {
    degrees = std::fmod(std::fmod(degrees, 360.0) + 360.0, 360.0);
    return degrees > 180.0 ? 360.0 - degrees : degrees;
}

// =============================================================================
// 2. Steps 1 & 5–11: Per-UE 20-Cluster / 3-Subcluster Fast-Fading Ray Synthesis
// =============================================================================

/// @brief Synthesize TR 38.901 Clause 7.5 Steps 1 and 4–11 for one UMa NLOS UE drop.
SpatialUser draw_user(double carrier_hz, std::uint64_t seed) {
    using namespace uma_nlos;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::normal_distribution<double> normal;

    // TR 38.901 Table 7.5-6 Note 6: for UMa, f_c in GHz is clamped to 6 GHz
    // whenever the physical carrier lies below 6 GHz in LSP/c_DS formulas.
    const double fc_ghz = std::max(6.0, carrier_hz / 1e9);
    const double log_fc = std::log10(fc_ghz);

    // Step 1: area-uniform UE placement across the 120-deg sector annulus [35 m, 250 m].
    const double distance_2d = std::sqrt(
        kMinDistance2dMeters * kMinDistance2dMeters
        + uniform(rng) * (kMaxDistance2dMeters * kMaxDistance2dMeters
                          - kMinDistance2dMeters * kMinDistance2dMeters));
    const double sector_yaw_deg = uniform(rng) * 120.0 - 60.0;
    const double distance_3d = std::hypot(distance_2d, kBsHeightMeters - kUtHeightMeters);
    const double los_azimuth_deg = sector_yaw_deg;
    const double los_zenith_deg =
        std::acos(-(kBsHeightMeters - kUtHeightMeters) / distance_3d) * 180.0 / kPi;
    const auto lsp = draw_large_scale(fc_ghz, distance_2d, rng);

    // Steps 5–6: draw N = 20 exponential cluster delays tau'_n = -r_tau * DS * ln(U_n),
    // sort and shift so tau_0 = 0, and weight by exponential decay * 10^(-zeta Z_n / 10)
    // (r_tau = 2.3, per-cluster shadowing std zeta = 3 dB).
    const std::size_t cluster_count = static_cast<std::size_t>(numClusters);
    std::vector<double> delays(cluster_count);
    std::vector<double> powers(cluster_count);
    for (double& delay : delays) {
        delay = -rTau * lsp.delay_spread_s * std::log(uniform(rng));
    }
    std::sort(delays.begin(), delays.end());
    const double earliest_delay = delays.front();
    for (std::size_t n = 0; n < cluster_count; ++n) {
        delays[n] -= earliest_delay;
        powers[n] = std::exp(-delays[n] * (rTau - 1.0) / (rTau * lsp.delay_spread_s))
                  * std::pow(10.0, -zeta * normal(rng) / 10.0);
    }
    const double total_power = std::accumulate(powers.begin(), powers.end(), 0.0);
    for (double& power : powers) {
        power /= total_power;
    }
    const double strongest_power = *std::max_element(powers.begin(), powers.end());

    // Step 7 & Table 7.5-7: UMa NLOS ZoD elevation offset mu_{offset,ZOD},
    // intra-cluster zenith spread c_ZSD = (3/8) * 10^{mu_{lgZSD}}, and
    // intra-cluster delay spread c_DS = max(0.25, 6.5622 - 3.4084 * log10(f_c)) ns.
    const double zsd_log_mean =
        std::max(-0.5, -2.1 * distance_2d / 1000.0 - 0.01 * (kUtHeightMeters - 1.5) + 0.9);
    const double zod_offset_deg =
        7.66 * log_fc - 5.96
        - std::pow(10.0, (0.208 * log_fc - 0.782) * std::log10(std::max(25.0, distance_2d))
                             - 0.13 * log_fc + 2.03 - 0.07 * (kUtHeightMeters - 1.5));
    const double ray_zenith_spread = (3.0 / 8.0) * std::pow(10.0, zsd_log_mean);
    const double cluster_delay_spread_s = std::max(cDSa, cDSb - cDSc * log_fc) * 1e-9;

    // Rank clusters in descending power order so the two strongest clusters
    // (`strength_order[0]` and `strength_order[1]`) undergo 3-subcluster delay
    // splitting in Step 11 (Table 7.5-5).
    std::vector<std::size_t> strength_order(cluster_count);
    std::iota(strength_order.begin(), strength_order.end(), 0);
    std::sort(strength_order.begin(), strength_order.end(),
              [&](std::size_t a, std::size_t b) { return powers[a] > powers[b]; });

    SpatialUser user;
    user.position = {distance_2d * std::cos(sector_yaw_deg * kPi / 180.0),
                     distance_2d * std::sin(sector_yaw_deg * kPi / 180.0),
                     kUtHeightMeters};

    for (std::size_t n = 0; n < cluster_count; ++n) {
        // Step 7: wrapped-Gaussian AoD (C_phi^NLOS = 1.289) and Laplacian ZoD
        // (C_theta^NLOS = 1.178) cluster centroids with random +-1 signs X_n, Y_n.
        const double relative_power = powers[n] / strongest_power;
        const double sign_azimuth = uniform(rng) < 0.5 ? -1.0 : 1.0;
        const double sign_zenith = uniform(rng) < 0.5 ? -1.0 : 1.0;
        const double cluster_azimuth =
            sign_azimuth * 2.0 * (lsp.azimuth_spread_departure_deg / 1.4)
                * std::sqrt(-std::log(relative_power)) / CPhiNLoS
            + normal(rng) * lsp.azimuth_spread_departure_deg / 7.0 + los_azimuth_deg;
        const double cluster_zenith =
            sign_zenith * (-lsp.zenith_spread_departure_deg * std::log(relative_power)) / CThetaNLoS
            + normal(rng) * lsp.zenith_spread_departure_deg / 7.0 + los_zenith_deg + zod_offset_deg;

        // Step 8: random intra-cluster coupling of the 20 azimuth and zenith ray offsets.
        std::array<std::size_t, kRaysPerCluster> zenith_permutation{};
        std::iota(zenith_permutation.begin(), zenith_permutation.end(), 0);
        std::shuffle(zenith_permutation.begin(), zenith_permutation.end(), rng);

        // Step 6 pruning: discard clusters > 25 dB below peak power AFTER
        // consuming the cluster's angle/permutation RNG draws.
        if (relative_power < std::pow(10.0, -2.5)) {
            continue;
        }

        // Steps 10–11: emit 20 equal-power rays with uniform initial phase in
        // [-180, 180] deg and 3-subcluster delay offsets {0, 1.28, 2.56} * c_DS
        // on the top-2 strongest clusters.
        const bool split_subclusters = (n == strength_order[0] || n == strength_order[1]);
        const double ray_power_db = 10.0 * std::log10(powers[n] / kRaysPerCluster);
        for (std::size_t m = 0; m < kRaysPerCluster; ++m) {
            const double subcluster_delay =
                delays[n] + (split_subclusters ? 1.28 * kSubclusterOfRay[m] * cluster_delay_spread_s : 0.0);
            user.paths.push_back({
                ray_power_db,
                360.0 * uniform(rng) - 180.0,
                wrap_azimuth(cluster_azimuth + cASD * kRayAngleOffsets[m]),
                fold_zenith(cluster_zenith + ray_zenith_spread * kRayAngleOffsets[zenith_permutation[m]]),
                subcluster_delay});
        }
    }

    // Apply macroscopic UMa NLOS path loss (Table 7.4.1-1) + correlated shadow fading.
    const double total_loss_db = uma_nlos_path_loss_db(distance_2d, carrier_hz) + lsp.shadow_fading_db;
    for (auto& path : user.paths) {
        path.power_db -= total_loss_db;
    }
    return user;
}

/// @brief Compute a non-oracle 4,000-drop Monte Carlo population power-delay
///        profile (`1 ns` delay bins) using fixed disjoint calibration seeds
///        (`0x5eed0000ULL + drop`), cached per carrier frequency for DM-RS
///        frequency-domain LMMSE channel estimation.
std::vector<std::pair<double, double>> population_prior(double carrier_hz) {
    static std::mutex guard;
    static std::map<double, std::vector<std::pair<double, double>>> cache;
    std::lock_guard<std::mutex> lock(guard);
    if (auto found = cache.find(carrier_hz); found != cache.end()) {
        return found->second;
    }

    constexpr int kCalibrationDrops = 4000;
    constexpr double kBinSeconds = 1e-9;
    std::map<long long, double> histogram;
    for (int drop = 0; drop < kCalibrationDrops; ++drop) {
        const auto user = draw_user(carrier_hz, 0x5eed0000ULL + static_cast<std::uint64_t>(drop));
        double total = 0.0;
        for (const auto& path : user.paths) {
            total += std::pow(10.0, path.power_db / 10.0);
        }
        for (const auto& path : user.paths) {
            histogram[std::llround(path.delay_seconds / kBinSeconds)] +=
                std::pow(10.0, path.power_db / 10.0) / (total * kCalibrationDrops);
        }
    }

    std::vector<std::pair<double, double>> prior;
    for (const auto& [bin_idx, weight] : histogram) {
        prior.emplace_back(weight, bin_idx * kBinSeconds);
    }
    return cache[carrier_hz] = prior;
}

} // namespace

// =============================================================================
// 3. Public UMa NLOS Path-Loss & Multi-User Ray-Bank Entry Points
// =============================================================================

/// @brief 3GPP TR 38.901 Table 7.4.1-1 Urban Macro (`UMa`) NLOS path loss in dB:
///        $\text{PL}_{\text{UMa-NLOS}} = \max(\text{PL}_{\text{UMa-LOS}}, \text{PL}'_{\text{UMa-NLOS}})$
///        ($h_{\text{BS}} = 25\text{ m}$, $h_{\text{UT}} = 1.5\text{ m}$, $h_E = 1\text{ m}$).
double uma_nlos_path_loss_db(double distance_2d, double carrier_hz) {
    if (distance_2d < 10.0 || distance_2d > 5000.0 || carrier_hz < 0.5e9 || carrier_hz > 100e9) {
        throw std::invalid_argument("UMa path-loss parameters outside supported range");
    }
    // TR 38.901 Table 7.4.1-1 UMa dual-slope LOS reference with h_E = 1 m.
    const double fc_ghz = carrier_hz / 1e9;
    const double distance_3d = std::hypot(distance_2d, kBsHeightMeters - kUtHeightMeters);
    const double breakpoint_m =
        4.0 * (kBsHeightMeters - 1.0) * (kUtHeightMeters - 1.0) * carrier_hz / kSpeedOfLight;
    const double pl_los = (distance_2d <= breakpoint_m)
        ? 28.0 + 22.0 * std::log10(distance_3d) + 20.0 * std::log10(fc_ghz)
        : 28.0 + 40.0 * std::log10(distance_3d) + 20.0 * std::log10(fc_ghz)
              - 9.0 * std::log10(breakpoint_m * breakpoint_m
                                 + (kBsHeightMeters - kUtHeightMeters) * (kBsHeightMeters - kUtHeightMeters));
    const double pl_nlos =
        13.54 + 39.08 * std::log10(distance_3d) + 20.0 * std::log10(fc_ghz)
        - 0.6 * (kUtHeightMeters - 1.5);
    return std::max(pl_los, pl_nlos);
}

/// @brief Generate an independent `users`-UE 3GPP TR 38.901 UMa NLOS ray bank
///        seeded deterministically per user via golden-ratio 64-bit hashing.
SpatialRayBank make_uma_nlos_bank(double carrier_hz, std::uint64_t seed, std::size_t users) {
    if (users < 1 || users > 64 || !(carrier_hz >= 0.5e9 && carrier_hz <= 100e9)) {
        throw std::invalid_argument("Invalid UMa NLOS bank size or carrier");
    }
    SpatialRayBank bank;
    bank.groups = 1;
    bank.users = users;
    bank.power_reference = 1e-10;
    bank.panel_yaw_degrees = 0.0;
    bank.delay_prior = population_prior(carrier_hz);
    auto& links = bank.profiles[1];
    for (std::size_t index = 0; index < users; ++index) {
        links.push_back(draw_user(carrier_hz, seed + 0x9e3779b97f4a7c15ULL * (index + 1)));
        links.back().dataset_row = index; // Synthetic per-UE realization index.
    }
    return bank;
}

} // namespace isac::mimo
