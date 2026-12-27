// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
/// @file cdl_channel.cpp
/// @brief 3GPP TR 38.901 Clustered Delay Line (`CDL-A`, `CDL-C`, `CDL-D`)
///        spatial multipath ray synthesis with UMi street-canyon path loss
///        (Clauses 7.4.1, 7.5, and 7.7.1; Tables 7.4.1-1 and 7.7.1-1/3/4).
///
/// ### Physical Model & 3GPP TR 38.901 Calibration Details
/// 1. **Clustered Delay Line Profiles (`CDL-A`, `CDL-C`, `CDL-D`):**
///    - **`CDL-A` (Table 7.7.1-1, NLOS):** $N = 23$ diffuse clusters with
///      per-cluster azimuth spread of departure $c_{\text{ASD}} = 5^\circ$ and
///      zenith spread of departure $c_{\text{ZSD}} = 3^\circ$.
///    - **`CDL-C` (Table 7.7.1-3, NLOS):** $N = 24$ diffuse clusters with tighter
///      azimuth spread $c_{\text{ASD}} = 2^\circ$ and $c_{\text{ZSD}} = 3^\circ$.
///    - **`CDL-D` (Table 7.7.1-4, LOS):** 14 table entries comprising **1 specular
///      LOS ray** at index $0$ ($\tau = 0$, power $-0.2\text{ dB}$, canonical
///      boresight $(\phi_0, \theta_0) = (0^\circ, 98.5^\circ)$) plus **13 diffuse
///      20-ray clusters** at indices $1 \dots 13$ ($c_{\text{ASD}} = 5^\circ$,
///      $c_{\text{ZSD}} = 3^\circ$), where index $1$ is co-delayed at $\tau = 0$
///      with relative power $-13.5\text{ dB}$.
/// 2. **Full-Model Ricean $K_{\text{Rice}} = 9.0\text{ dB}$ vs. Cluster-1 $13.3\text{ dB}$:**
///    In `CDL-D` (Table 7.7.1-4), comparing the specular ray ($P_{\text{LOS}} = 10^{-0.2/10} \approx 0.9550$)
///    solely against the co-delayed first diffuse cluster ($P_{1,\text{diff}} = 10^{-13.5/10} \approx 0.0447$)
///    yields the **cluster-1 Ricean ratio** $K_1 = -0.2 - (-13.5) = 13.3\text{ dB}$.
///    Summing linear power across *all* 13 diffuse clusters ($\sum_{n=1}^{13} 10^{P_n/10} \approx 0.1207$),
///    however, yields the **full-model narrowband Ricean factor**
///      $$K_{\text{Rice}} = 10 \log_{10}\!\left(\frac{10^{-0.2/10}}{\sum_{n=1}^{13} 10^{P_n/10}}\right)
///                        \approx 8.985\text{ dB} \approx 9.0\text{ dB},$$
///    matching the canonical UMi/UMa LOS mean $\mu_K = 9\text{ dB}$ in Table 7.5-6.
///    Dividing every cluster's linear power by `sum` $=\sum_{n=0}^{N-1} 10^{P_n/10}$
///    normalizes total multipath gain to $0\text{ dB}$ before applying UMi path loss
///    and log-normal shadow fading ($\sigma_{\text{SF}} = 4\text{ dB}$ LOS,
///    $7.82\text{ dB}$ NLOS).
/// 3. **3-D $\mathrm{SO}(3)$ Yaw-Pitch Cluster Rotation (Clause 7.7.5.1):**
///    All three CDL tables are published relative to a canonical BS boresight of
///    $(\phi_0, \theta_0) = (0^\circ, 98.5^\circ)$. Rather than adding zenith
///    offsets $\theta + \Delta\theta$ independently—which distorts spherical
///    inter-ray solid angles on $\mathbb{S}^2$—`rotate_direction()` maps each
///    ray's unit direction vector $\mathbf{u}(\phi, \theta) \in \mathbb{S}^2$
///    through the rigid orthogonal rotation $R_z(\psi_{\text{yaw}}) R_y(\Delta\theta_{\text{pitch}}) \in \mathrm{SO}(3)$
///    with $\Delta\theta_{\text{pitch}} = \arccos(-8.5 / d_{3\text{D}}) - 98.5^\circ$,
///    aligning the canonical boresight onto each UE's true 3-D LOS vector.
/// 4. **Modeling Scope:**
///    Single-antenna isotropic co-polarized (`VV`) UEs ($h_{\text{UT}} = 1.5\text{ m}$,
///    $h_{\text{BS}} = 10\text{ m}$), static paths within one slot; cross-polar
///    (`VH`/`HV`/`HH`) XPR terms are unobservable under single co-polar elements.
#include "nr_mimo/cdl_channel.hpp"
#include "../generated/nr_cdl_constants.hpp"
#include "../generated/nr_cdl_a_uma_constants.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace nr_mimo {
namespace {

constexpr double pi = 3.14159265358979323846, c = 299792458;

// TR 38.901 Table 7.5-3: 20 deterministic symmetric ray basis offsets alpha_m
// (scaled by cluster c_ASD in azimuth and c_ZSD = 3 deg in zenith).
constexpr double offsets[]{
    .0447, -.0447, .1413, -.1413, .2492, -.2492, .3715, -.3715,
    .5129, -.5129, .6797, -.6797, .8844, -.8844, 1.1481, -1.1481,
    1.5195, -1.5195, 2.1551, -2.1551};

/// @brief Immutable descriptor binding one 3GPP TR 38.901 Clause 7.7.1 CDL table.
struct Profile {
    const double* delays;   ///< Normalized cluster delays $\tau_n^{\text{norm}}$ (multiplied by target RMS `ds`).
    const double* powers;   ///< Unnormalized cluster powers $P_n$ in dB.
    const double* azimuth;  ///< Canonical cluster azimuths of departure $\phi_{n,\text{AoD}}$ (degrees).
    const double* polar;    ///< Canonical cluster zeniths of departure $\theta_{n,\text{ZoD}}$ (degrees).
    std::size_t count;      ///< Number of table rows ($14$ for `CDL-D`, $23$ for `CDL-A`, $24$ for `CDL-C`).
    double azimuth_spread;  ///< Per-cluster azimuth spread $c_{\text{ASD}}$ ($5^\circ$ `CDL-A/D`, $2^\circ$ `CDL-C`).
    bool los;               ///< `true` when row 0 is a single deterministic specular LOS ray (`CDL-D`).
};

/// @brief Select the TR 38.901 CDL profile: `CDL-D` (Table 7.7.1-4) for LOS,
///        and `CDL-A` (Table 7.7.1-1) or `CDL-C` (Table 7.7.1-3) for NLOS.
Profile profile(bool los, CdlNlosModel nlos = CdlNlosModel::c) {
    using namespace cdl_tables;
    if (los) {
        return {cdl_d_delays, cdl_d_powers, cdl_d_aod, cdl_d_zod, 14, 5, true};
    }
    if (nlos == CdlNlosModel::a) {
        return {cdl_a_delays, cdl_a_powers, cdl_a_aod, cdl_a_zod, 23, cdl_a_casd, false};
    }
    return {cdl_c_delays, cdl_c_powers, cdl_c_aod, cdl_c_zod, 24, 2, false};
}

/// @brief Apply an exact 3-D $\mathrm{SO}(3)$ yaw-pitch rotation
///        $\mathbf{u}' = R_z(\text{yaw}) R_y(\text{pitch}) \mathbf{u}(\text{azimuth}, \text{polar})$
///        mapping CDL's canonical $98.5^\circ$ zenith boresight onto the UE's
///        geometric direction without distorting spherical ray angles.
std::pair<double, double> rotate_direction(double azimuth, double polar, double yaw, double pitch) {
    const double a = azimuth * pi / 180, t = polar * pi / 180;
    const double x = std::sin(t) * std::cos(a), y = std::sin(t) * std::sin(a), z = std::cos(t);
    const double tilted_x = std::cos(pitch) * x + std::sin(pitch) * z;
    const double tilted_z = -std::sin(pitch) * x + std::cos(pitch) * z;
    const double global_x = std::cos(yaw) * tilted_x - std::sin(yaw) * y;
    const double global_y = std::sin(yaw) * tilted_x + std::cos(yaw) * y;
    return {std::atan2(global_y, global_x) * 180 / pi,
            std::acos(std::clamp(tilted_z, -1.0, 1.0)) * 180 / pi};
}

} // namespace

// =============================================================================
// 1. 3GPP TR 38.901 UMi Street-Canyon Path Loss & CDL Spatial Ray Synthesis
// =============================================================================

/// @brief 3GPP TR 38.901 Table 7.4.1-1 Urban Micro (UMi) street-canyon path loss
///        in dB ($h_{\text{BS}} = 10\text{ m}$, $h_{\text{UT}} = 1.5\text{ m}$,
///        effective environment height $h_E = 1\text{ m}$).
///
/// Evaluates the dual-slope LOS formula across breakpoint distance
/// $d'_{\text{BP}} = 4 (h_{\text{BS}} - h_E)(h_{\text{UT}} - h_E) f_c / c$,
/// returning $\text{PL}_{\text{UMi-LOS}}$ in LOS and
/// $\max(\text{PL}_{\text{UMi-LOS}}, \text{PL}'_{\text{UMi-NLOS}})$ in NLOS.
double umi_path_loss_db(double distance_2d, double carrier_hz, bool los) {
    if (distance_2d < 10 || distance_2d > 5000 || carrier_hz < .5e9 || carrier_hz > 100e9)
        throw std::invalid_argument("UMi path-loss parameters outside supported range");
    constexpr double height_bs = 10, height_ue = 1.5, height_environment = 1;
    const double height = height_bs - height_ue;
    const double d = std::hypot(distance_2d, height), fc = carrier_hz / 1e9;
    const double breakpoint = 4 * (height_bs - height_environment) * (height_ue - height_environment) * carrier_hz / c;
    const double pl_los = distance_2d <= breakpoint
        ? 32.4 + 21 * std::log10(d) + 20 * std::log10(fc)
        : 32.4 + 40 * std::log10(d) + 20 * std::log10(fc) - 9.5 * std::log10(breakpoint * breakpoint + height * height);
    const double pl_nlos = 35.3 * std::log10(d) + 22.4 + 21.3 * std::log10(fc);
    return los ? pl_los : std::max(pl_los, pl_nlos);
}

/// @brief Synthesize a reproducible bank of LOS (`CDL-D`) and NLOS (`CDL-C` or
///        `CDL-A`) multi-user spatial ray ensembles scaled to RMS delay spread `ds`.
///
/// ### Random-Stream Separation & Intra-Cluster Ray Coupling
/// - Each UE index uses an independent 64-bit golden-ratio stream (`geometry`)
///   for its uniform annular drop $d_{2\text{D}} \in [20\text{ m}, 200\text{ m}]$
///   and $120^\circ$ sector azimuth $\psi_{\text{yaw}} \in [-60^\circ, +60^\circ]$,
///   ensuring LOS and NLOS profiles share identical user positions.
/// - A second independent 64-bit stream (`rng`) draws log-normal shadow fading,
///   randomly shuffles `zenith_order[0..19]` via `std::shuffle` within every
///   cluster (TR 38.901 Clause 7.7.1 Step 2 random azimuth-zenith ray coupling),
///   and assigns uniform random initial phases $\Phi_{n,m} \sim \mathcal{U}(-180^\circ, +180^\circ)$
///   to diffuse rays, while the `CDL-D` specular LOS ray receives deterministic
///   propagation phase $-360^\circ \cdot \operatorname{rem}(d_{3\text{D}} f_c / c, 1)$.
SpatialRayBank make_cdl_umi_bank(std::size_t groups, double carrier_hz, double ds, std::uint64_t seed,
                                std::size_t users, CdlNlosModel nlos, CdlDelayPrior prior) {
    if (groups < 1 || groups > 256 || users < 1 || users > 64 || !(ds > 0) || ds > 1e-6)
        throw std::invalid_argument("Invalid CDL ensemble size or delay spread");
    SpatialRayBank bank;
    bank.groups = groups;
    bank.users = users;
    bank.power_reference = 1e-10;
    bank.panel_yaw_degrees = 0;

    // Build a non-oracle 50/50 mixture PDP prior over the declared LOS/NLOS CDL
    // tables for DM-RS frequency-domain LMMSE pilot covariance construction
    // (independent of realization phases, shadow fading, and UE drop positions).
    // `CdlDelayPrior::los` / `nlos` keep only the table that generates the slot.
    const double weight = prior == CdlDelayPrior::pooled ? .5 : 1.0;
    for (bool los : {true, false}) {
        if (prior == (los ? CdlDelayPrior::nlos : CdlDelayPrior::los)) continue;
        const auto p = profile(los, nlos);
        double sum = 0;
        for (std::size_t cluster = 0; cluster < p.count; ++cluster) {
            sum += std::pow(10.0, p.powers[cluster] / 10);
        }
        for (std::size_t cluster = 0; cluster < p.count; ++cluster) {
            bank.delay_prior.emplace_back(weight * std::pow(10.0, p.powers[cluster] / 10) / sum,
                                          p.delays[cluster] * ds);
        }
    }

    for (std::size_t kind = 0; kind < 2; ++kind) {
        const auto p = profile(kind == 0, nlos);
        auto& links = bank.profiles[kind];
        links.resize(groups * users);
        double sum = 0;
        for (std::size_t cluster = 0; cluster < p.count; ++cluster) {
            sum += std::pow(10.0, p.powers[cluster] / 10);
        }
        for (std::size_t index = 0; index < links.size(); ++index) {
            // Area-uniform sector drop in [20 m, 200 m] x [-60 deg, +60 deg],
            // shared identically across LOS/NLOS and array-size sweeps.
            std::mt19937_64 geometry(seed + 0x9e3779b97f4a7c15ULL * (index + 1));
            std::uniform_real_distribution<double> uniform(0, 1);
            const double distance = std::sqrt(20 * 20 + uniform(geometry) * (200 * 200 - 20 * 20));
            const double yaw = (uniform(geometry) * 120 - 60) * pi / 180;
            const double distance_3d = std::hypot(distance, 8.5);
            const double pitch = std::acos(-8.5 / distance_3d) - 98.5 * pi / 180;

            // Independent fast-fading / shadow-fading stream per (UE, LOS/NLOS kind).
            std::mt19937_64 rng(seed + 0xbf58476d1ce4e5b9ULL * (index + 1) + kind);
            std::normal_distribution<double> shadow(0, p.los ? 4 : 7.82);
            const double path_loss = umi_path_loss_db(distance, carrier_hz, p.los) + shadow(rng);

            auto& link = links[index];
            link.dataset_row = index; // Synthetic realization ID (not an external dataset index).
            link.position = {distance * std::cos(yaw), distance * std::sin(yaw), 1.5};

            for (std::size_t cluster = 0; cluster < p.count; ++cluster) {
                const bool specular = p.los && cluster == 0;
                const std::size_t rays = specular ? 1 : 20;
                std::vector<int> zenith_order(20);
                std::iota(zenith_order.begin(), zenith_order.end(), 0);
                std::shuffle(zenith_order.begin(), zenith_order.end(), rng);

                // Split normalized cluster linear power equally across its `rays`
                // sub-paths (1 ray for CDL-D LOS row 0; 20 equal-power rays otherwise).
                const double power_db = p.powers[cluster] - 10 * std::log10(sum * rays) - path_loss;
                for (std::size_t ray = 0; ray < rays; ++ray) {
                    const double a = p.azimuth[cluster] + (specular ? 0 : p.azimuth_spread * offsets[ray]);
                    const double t = p.polar[cluster] + (specular ? 0 : 3 * offsets[zenith_order[ray]]);
                    const auto angles = rotate_direction(a, t, yaw, pitch);
                    const double phase = specular ? -360 * std::remainder(distance_3d * carrier_hz / c, 1.0)
                                                  : 360 * uniform(rng) - 180;
                    link.paths.push_back({power_db, phase, angles.first, angles.second, p.delays[cluster] * ds});
                }
            }
        }
    }
    return bank;
}
} // namespace nr_mimo
