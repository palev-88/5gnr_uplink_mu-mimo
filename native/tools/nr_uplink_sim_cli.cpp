// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.

/// @file nr_uplink_sim_cli.cpp
/// @brief Standalone C++17 Monte Carlo evaluation driver (`isac_nr_uplink_sim`)
///        for 3GPP 5G NR CP-OFDM PUSCH multi-user MIMO uplink reception.
///
/// ### Architecture Overview & Monograph Mapping
/// This executable implements the end-to-end slot-paired link-level PUSCH physical-layer
/// simulation bench accompanying the monograph:
/// 1. **CP-OFDM Resource Grid & Spatial Propagation Channels (TS 38.211 Section 4.2, Section 6.4; TR 38.901; Monograph Section 2):**
///    Configures normal-CP FR1/FR2 numerologies ($\mu \in \{1, 2, 3\}$ for $30, 60, 120\text{ kHz}$
///    subcarrier spacing) over contiguous even-aligned PRB grants ($N_{\mathrm{PRB}} \in \{2, 4, 6, 8\}$,
///    $F = 12 N_{\mathrm{PRB}}$ subcarriers, $14$ OFDM symbols per slot). Synthesizes flat i.i.d.
///    Rayleigh or uniform-planar-array (UPA) channels, independent per-slot 3GPP TR 38.901
///    CDL-A/C/D and UMa NLOS spatial ray ensembles (via direct phasor recurrences or separable
///    Taylor-tiled rendering), or site-specific ray-traced banks, optionally superposing
///    directional co-channel external interferers with random QPSK or coherent pilot-contaminating
///    transmissions.
/// 2. **Enhanced Type-1 DM-RS Channel, Scalar Noise & Spatial Covariance Estimation (TS 38.211 Section 6.4.1.1; Monograph Section 3):**
///    Propagates orthogonal comb-2 + TD-OCC + FD-OCC Type-1 DM-RS pilots ($S_{\mathrm{p}} \in \{2, 4, 8\}$
///    symbols, up to $64$ ports) through the noisy/interfered uplink channel. Estimates in-band
///    scalar noise variance from quiet guard REs (`estimated`), repeated-symbol DM-RS differencing
///    (`dmrs_residual`), unoccupied orthogonal DM-RS ports (`unused_dmrs`), or interfered guard REs
///    (`guard_interfered`). Executes pilot-only frequency-domain CSI estimation via bundle-linear LS
///    (`ls_linear`), calibrated Wiener/LMMSE (`frequency_lmmse`), uniform-CP sinc MMSE (`uniform_cp`),
///    fixed-regularizer delay-shifted sinc MMSE (`cuphy_delay_sinc`), or zero-prior non-parametric
///    Empirical-Bayes / Sparse Bayesian Learning (`nonparametric_eb`). Optionally estimates $M \times M$
///    per-PRB spatial interference-plus-noise covariance via pilot residuals (`Diag-MMSE`, `Unshrunk`,
///    `RBLW`, `OAS`), data-domain signal-covariance subtraction (`SigCov-Sub`), two-pass variance-corrected
///    decision-directed residuals (`DD-Data`), or blind signal-subspace decontamination (`Subspace-Ryy`),
///    applying lower-triangular Cholesky forward-substitution whitening ($L_w^{-1}$) either universally
///    (`--prewhiten`) or as standalone MMSE-IRC detector arms.
/// 3. **Shared-Factorization Multi-Detector Soft-LLR Extraction (Monograph Sections 4--6):**
///    Evaluates an arbitrary user-requested list of linear (`LMMSE`, `CG-LMMSE`, `GS-LMMSE`,
///    `Ordered MMSE-SIC`), message-passing / Bayesian (`EP`, `OAMP`, `AMP`, `SUMIS`, `Soft MMSE-PIC IDD`,
///    `COIL`), and tree-search / subspace (`STS-SD`, `LFSD`, `FlexCore`, `K-best`,
///    `Reliability partition`, `NKR`, `Adaptive NKR`, `DARE`, `Exact APP`, `Exhaustive Max-Log`)
///    MIMO detectors on identical slot realizations. Common per-tone channel factorizations
///    ($H^H H$ and Wuebben SQRD) and per-RE projections ($H^H y$ and $Q^H y$) are computed once
///    per slot and shared across eligible detectors without altering IEEE-754 results.
/// 4. **Rate Recovery, Layered QC-LDPC Decoding & Bounded-RAM Telemetry (TS 38.212 / TS 38.214; Monograph Section 7):**
///    Performs per-UE RNTI descrambling, TS 38.212 rectangular bit de-interleaving, RV0 circular-buffer
///    insertion, layered belief-propagation decoding (`SPA`, `NMS`, or `OMS` up to the configured sweep
///    budget), and 16-bit TB-CRC / full codeword syndrome verification. Streams scalar counters and
///    optional block/UE/parity-row CSV traces within a strict $2\text{ GB}$ process memory ceiling,
///    merging worker-thread slot outcomes in deterministic slot order for bit-identical multi-threaded
///    reproducibility.

#include "nr_mimo/nr_uplink.hpp"
#include "nr_mimo/cdl_channel.hpp"
#include "nr_mimo/uma_channel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#ifndef ISAC_BUILD_TAG
#define ISAC_BUILD_TAG "local"
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace isac::mimo;
using isac::TransportEncoder;
using Clock = std::chrono::steady_clock;

namespace {

// ============================================================================
// Radio Carrier Presets, Experiment Configuration & Telemetry Accumulators
// ============================================================================

/// @brief RF carrier, delay-spread prior, nominal channel bandwidth, and numerology preset.
///
/// `rf_bandwidth_mhz` and `carrier_prbs` characterize the macro/micro carrier grid
/// (affecting DM-RS Gold sequence slicing via `first_prb` and carrier-frequency array
/// steering), whereas transport coding and allocated spectral efficiency are measured
/// strictly over the scheduled `allocation.prbs` grant width.
struct RadioProfile {
    /// Preset identifier (`mu1_fixture`, `fr1_100`, `fr2_200_60`, `fr2_200_120`, `fr2_400`).
    std::string name = "mu1_fixture";
    /// RF center frequency $f_c$ in Hz (governs path loss and aperture-squint phase).
    double carrier_hz = 3.5e9;
    /// Nominal TR 38.901 CDL scaling RMS delay spread $\tau_{\mathrm{DS}}$ in seconds.
    double delay_spread_seconds = 100e-9;
    /// Nominal RF channel bandwidth in MHz (`0` for the 24-PRB study fixture).
    int rf_bandwidth_mhz = 0;
    /// Carrier resource-grid width $N_{\mathrm{grid}}^{\mathrm{size},\mu}$ in PRBs.
    int carrier_prbs = 24;
    /// 3GPP normal-CP numerology $\mu \in \{1, 2, 3\}$ ($30, 60, 120\text{ kHz}$ SCS).
    int numerology = 1;
};

/// @brief Resolve a named FR1/FR2 radio carrier preset into its physical parameters.
/// @param name Preset token; `"mu1_fixture"` selects the default $3.5\text{ GHz}$, 24-PRB, $30\text{ kHz}$ bench.
RadioProfile radio_profile(const std::string& name) {
    if (name == "mu1_fixture") return {};
    if (name == "fr1_100") return {name, 3.5e9, 100e-9, 100, 273, 1};
    if (name == "fr2_200_60") return {name, 28e9, 30e-9, 200, 264, 2};
    if (name == "fr2_200_120") return {name, 28e9, 30e-9, 200, 132, 3};
    if (name == "fr2_400") return {name, 28e9, 30e-9, 400, 264, 3};
    throw std::invalid_argument("Unknown radio profile: " + name);
}

/// @brief Complete immutable configuration of one `isac_nr_uplink_sim` campaign run.
struct Options {
    /// Required output path for the schema-v3 JSON summary (must not already exist).
    std::string output;
    /// Optional per-slot aggregate outcome CSV path (`--records`).
    std::string records;
    /// Optional per-slot, per-UE outcome CSV path (`--user-records`).
    std::string user_records;
    /// Optional failed parity-check row diagnostic CSV path (`--row-trace`).
    std::string row_trace;
    /// Optional per-slot channel conditioning CSV path (`--condition-records`): eigenvalue
    /// spread of the true, power-normalized Gram matrix H[k]^H H[k] across the grant's tones.
    std::string condition_records;
    /// Stop each slot after channel synthesis and normalization (`--channel-only`); requires
    /// `--condition-records`. Detector counters in the JSON summary are then empty.
    bool channel_only = false;
    /// Accumulate 11-bin `|LLR|` reliability histograms and GMI / bit-metric loss (`--calibration`).
    bool measure_calibration = false;
    /// Maximum layered QC-LDPC sweeps per transport block (`1..50`).
    int decoder_iterations = 10;
    /// Magnitude saturation bound applied to channel LLRs entering the LDPC decoder.
    double decoder_clip = 50.0;
    /// Global multiplicative post-detector LLR scale factor (`1.0` = unscaled).
    double llr_scale = 1.0;
    /// QC-LDPC check-node update rule (`SPA`, `NMS`, `OMS`), scale/offset, and syndrome early-stop flag.
    DecoderSettings decoder;
    /// Receiver CSI arm: `"estimated"` (actual DM-RS estimation) or `"perfect"` (genie $H[f]$).
    std::string csi = "estimated";
    /// Scalar noise variance source: `"estimated"`, `"perfect"`, `"dmrs_residual"`, `"unused_dmrs"`, or `"guard_interfered"`.
    std::string noise_control = "estimated";
    /// Pilot channel estimator token (`ls`, `iid_lmmse`, `ls_linear`, `frequency_lmmse`, `uniform_cp`, `cuphy_delay_sinc`, `nonparametric_eb`).
    std::string estimator = "iid_lmmse";
    /// Spatial propagation model (`iid`, `upa_separated`, `upa_clustered`, `cdl_a`, `cdl_c`, `cdl_d`, `uma_nlos`, `deepmimo_los`, `deepmimo_nlos`).
    std::string channel = "iid";
    /// Binary spatial ray-bank file path for `deepmimo_los` / `deepmimo_nlos`.
    std::string ray_bank;
    /// Long-term UE path-loss policy: `"equalized"` (unit mean element power) or `"common"` (retains relative path loss).
    std::string ray_power = "equalized";
    /// Spatial ray-sum evaluation backend:
    /// - `"direct"`: exact per-ray geometric phasor recurrence (reference),
    /// - `"tiled"`: separable UPA row/column local Taylor expansion ($\approx 10^{-15}$ relative error; synthetic CDL/UMa),
    /// - `"auto"`: selects `"tiled"` for synthetic CDL/UMa ray channels.
    std::string channel_backend = "direct";
    /// Operating SNR normalization convention (Monograph Section 2.4):
    /// - `"average"`: nominal SNR is defined against unit ensemble-average path power
    ///   (standard link-level ensemble-average path-power convention; instantaneous slot fading fluctuates),
    /// - `"received"`: each UE's faded slot transfer tensor $H_u[f]$ is rescaled per slot to
    ///   exact target power per data RE and BS receive antenna, isolating detector/estimator behavior at fixed realized SNR.
    std::string snr_reference = "average";
    /// Per-UE cyclic MCS assignment (`mcs = mcs_cycle[u % mcs_cycle.size()]`, sharing common $Q_m$).
    std::vector<int> mcs_cycle{10, 13, 16};
    /// 3GPP TS 38.214 PUSCH MCS table (`1` = 64-QAM table, `2` = 256-QAM table).
    nr::McsTable mcs_table = nr::McsTable::qam64;
    /// Common modulation order $Q_m \in \{2, 4, 6, 8\}$ bits/symbol derived from `mcs_cycle`.
    int qm = 4;
    /// DM-RS symbols per slot (`0` = auto-select minimum in `{2, 4, 8}` providing $\ge U$ orthogonal ports).
    int dmrs_symbols = 0;
    /// Optional per-UE relative power offsets (dB) and excess timing offsets (ns) for CDL/UMa slots.
    std::vector<double> power_db, timing_ns;
    /// Universal pre-detector spatial Cholesky whitening mode (`none` or any `IrcAliasSpec` token).
    std::string prewhiten = "none";
    /// Shrinkage-weight moment model for RBLW/OAS: `"real"` (Chen et al. 2010 real-Gaussian
    /// closed forms; published default) or `"complex"` (re-derived for circular complex snapshots).
    std::string shrinkage_moments = "real";
    /// Number of uncoordinated co-channel directional external interferers $U_{\mathrm{int}} \in [0, 16]$.
    std::size_t external_interferers = 0;
    /// Per-interferer received power per RE and BS antenna in dB relative to unit desired UE power ($0\text{ dB} = 1.0$).
    double interferer_power_db = 0.0;
    /// External interferer behavior on DM-RS REs: `"random"` (independent QPSK) or `"coherent"` (reuses scheduled DM-RS columns, causing pilot contamination).
    std::string interferer_pilot_mode = "random";
    /// Ordered list of MIMO detector / MMSE-IRC names evaluated on every slot.
    std::vector<std::string> methods{"LMMSE", "EP", "Reliability partition"};
    /// Number of BS receive antennas $M \in [U, 1024]$.
    std::size_t antennas = 256;
    /// Number of co-scheduled single-layer UEs $U \in [1, 64]$.
    std::size_t users = 16;
    /// Number of independent PUSCH slots (`frames` in JSON schema) to simulate (`1..1,000,000`).
    int slots = 1;
    /// Maximum worker threads (`1..64`; automatically forced to `1` when cross-slot state is active).
    int threads = 1;
    /// Starting global block index (`block = first_block + slot`) for shardable deterministic campaigns.
    std::uint64_t first_block = 0;
    /// Master 64-bit campaign seed mixed with `block` and stream tags via SplitMix64.
    std::uint64_t seed = 26112197;
    /// Nominal per-UE, per-receive-antenna SNR $\mathrm{SNR}_{\mathrm{dB}} = 10 \log_{10}(1 / \sigma^2)$ in dB.
    double snr_db = -12.0;
    /// Deterministic noiseless sanity-check mode (requires zero coded block errors and zero uncoded bit errors).
    bool validation = false;
    /// Run an independent uncoded QAM slot branch alongside coded transport (`false` under `--transport-only`).
    bool measure_uncoded = true;
    /// Transport-block acceptance criterion (`crc_only` or `crc_and_parity`).
    TransportAcceptance acceptance = TransportAcceptance::crc_only;
    /// Lower Windows process scheduling priority (`BELOW_NORMAL_PRIORITY_CLASS`) during long background runs.
    bool low_priority = true;
    /// Scheduled PUSCH CP-OFDM resource-grid and DM-RS geometry.
    nr::UplinkAllocation allocation;
    /// Active RF carrier and numerology preset.
    RadioProfile radio;
    /// Algorithm-specific budgets and tuning knobs forwarded to `Detector`.
    DetectorOptions detector;
};

/// @brief Streamed per-UE error and LDPC iteration counters accumulated for one detector method.
struct UserCounts {
    /// True transport-block delivery failures under the active `acceptance` rule (missed CRC/parity OR undetected wrong payload).
    std::uint64_t failures = 0;
    /// Post-LDPC information-payload bit errors summed across all simulated slots.
    std::uint64_t payload_errors = 0;
    /// Undetected block errors: transport block accepted by `acceptance` rule despite $\ge 1$ payload bit error.
    std::uint64_t accepted_wrong = 0;
    /// Hard-sliced pre-decoder bit errors on the independent uncoded diagnostic branch.
    std::uint64_t uncoded_errors = 0;
    /// True transport-block failures evaluated strictly under the 16-bit TB-CRC rule (`!transport_crc_ok || payload_bit_errors > 0`).
    std::uint64_t crc_only_failures = 0;
    /// Total executed layered QC-LDPC sweeps (reflects savings when `--decoder-early-stop` is enabled).
    std::uint64_t decoder_sweeps = 0;
};

/// @brief Aggregate error, soft-output calibration, search complexity, and wall-clock telemetry for one detector arm.
struct Statistics {
    /// Configured method or MMSE-IRC alias label.
    std::string name;
    /// Per-UE counter array of length $U$.
    std::vector<UserCounts> users;
    /// Cross-slot state for `Method::adaptive_nkr`: dynamic search-LLR saturation bound updated
    /// from previous slot payload posteriors. Slot zero always initializes cold to $\ln(999)$.
    double next_search_clip = std::log(999.0);
    /// Number of coded data REs on which a bounded tree/list search triggered LMMSE/counter-hypothesis fallback.
    std::uint64_t fallback_data_re = 0;
    /// Total Euclidean tree-node or candidate distance evaluations across coded data REs.
    std::uint64_t distance_evaluations = 0;
    /// Histogram bin for soft-LLR calibration auditing over $|L| \in [e_b, e_{b+1})$.
    struct ReliabilityBin {
        /// Number of uncoded diagnostic bits landing in this $|L|$ interval.
        std::uint64_t bits = 0;
        /// Empirical hard-decision errors (`(L < 0) != sent_bit`) in this bin.
        std::uint64_t wrong = 0;
        /// Sum of Bayesian posterior error probabilities $1 / (1 + e^{|L|})$ (equals `wrong` in expectation if well-calibrated).
        double predicted_errors = 0.0;
    };
    /// 11 magnitude bins partitioned by `reliability_edges`.
    std::array<ReliabilityBin, 11> calibration{};
    /// Cumulative binary cross-entropy loss $\sum \log_2(1 + e^{-(1 - 2b)L})$ for generalized mutual information (GMI) $S_1$.
    double bit_metric_loss = 0.0;
    /// Severe overconfidence counter: wrong hard decisions with $|L| > 20$.
    std::uint64_t wrong_above_20 = 0;
    /// Clipped overconfidence counter: wrong hard decisions with $|L| \ge 50$.
    std::uint64_t wrong_at_least_50 = 0;
    /// Cumulative joint symbol-vector GMI bits (evaluated for `Method::exact_app` under `--calibration`).
    double joint_information_bits = 0.0;
    /// Cumulative wall-clock milliseconds spent in per-tone `Detector` construction (Gram/Cholesky/QR/IRC setup).
    double setup_ms = 0.0;
    /// Cumulative wall-clock milliseconds spent in per-RE soft-LLR detection across coded data REs.
    double detection_ms = 0.0;
    /// Cumulative wall-clock milliseconds spent in descrambling, de-interleaving, QC-LDPC decoding, and CRC/syndrome checks.
    double recovery_decode_crc_ms = 0.0;
    /// Worst-case single-slot total processing latency (`estimation + setup + detection + decode`) in milliseconds.
    double maximum_processing_ms = 0.0;
};

/// @brief Method-independent slot propagation, channel-estimation NMSE, and capacity diagnostics.
struct ReceiverDiagnostics {
    /// Number of distinct multi-UE ray groups loaded when using a `deepmimo_*` dataset bank.
    std::size_t dataset_groups = 0;
    /// Sum over slots of per-UE pilot channel estimation NMSE $\|\hat{H}_u - H_u\|_F^2 / \|H_u\|_F^2$.
    std::vector<double> estimator_nmse;
    /// Sum over slots of tone-averaged perfect-CSIR Gaussian MAC capacity (bits / complex RE).
    double gaussian_bits_per_data_re_sum = 0.0;
    /// Sum over `(slot, UE)` pairs of pre-normalization realized fading power excursion $10 \log_{10}(P_{u,\mathrm{slot}} / P_{u,\mathrm{target}})$.
    double received_power_db_sum = 0.0;
    /// Sum over slots of average ray power fraction arriving after the shortest normal cyclic prefix (nonzero only for `uma_nlos`).
    double power_beyond_cp_sum = 0.0;
    /// Sum of squared pre-normalization dB power excursions (used to report empirical dB standard deviation).
    double received_power_db_square_sum = 0.0;
};

// ============================================================================
// Bit-Level LLR Calibration & Failed Parity-Check Row Diagnostics
// ============================================================================

/// @brief Lower `|LLR|` boundaries defining the 11 soft-output reliability calibration bins.
constexpr std::array<double, 11> reliability_edges{0, .5, 1, 2, 4, 8, 12, 16, 20, 32, 50};

/// @brief Update soft-LLR calibration histogram, overconfidence counters, and binary GMI loss for one bit.
///
/// Under a well-calibrated log-posterior ratio $L = \ln \frac{P(b=0 \mid y)}{P(b=1 \mid y)}$,
/// the predicted error probability on a bit with magnitude $|L|$ is $\frac{e^{-|L|}}{1 + e^{-|L|}}$,
/// and the mismatched bit-metric decoding loss relative to 1 bit is
/// $\log_2\!\left(1 + e^{(-1)^b (-L)}\right) = \frac{\max(0, (2b - 1)L) + \ln(1 + e^{-|L|})}{\ln 2}$
/// evaluated in numerically stable log-sum-exp form.
void record_bit_reliability(Statistics& stats, double llr, bool bit) {
    const double magnitude = std::abs(llr);
    const auto end = std::upper_bound(reliability_edges.begin(), reliability_edges.end(), magnitude);
    auto& bin = stats.calibration[static_cast<std::size_t>(end - reliability_edges.begin() - 1)];
    const bool wrong = (llr < 0.0) != bit;
    const double odds = std::exp(-magnitude);
    ++bin.bits;
    bin.wrong += wrong;
    bin.predicted_errors += odds / (1.0 + odds);
    stats.wrong_above_20 += wrong && magnitude > 20.0;
    stats.wrong_at_least_50 += wrong && magnitude >= 50.0;
    const double signed_loss = bit ? llr : -llr;
    stats.bit_metric_loss += (std::max(0.0, signed_loss) + std::log1p(odds)) / std::log(2.0);
}

/// @brief Emit one CSV line per unsatisfied lifted parity-check equation after QC-LDPC decoding (`--row-trace`).
///
/// Partitions all $n_b Z_c$ mother-codeword variable nodes into four mutually exclusive categories:
/// - `0` (`transmitted`): rate-matched bits actually sent over the air (`profile.mapping`),
/// - `1` (`punctured`): the mandatory $2 Z_c$ punctured systematic core nodes `[0, 2*Z_c)`,
/// - `2` (`filler`): shortened `<NULL>` systematic nodes in `[B, K)` where `filler[bit] == 1`,
/// - `3` (`untransmitted`): higher-index parity nodes in `[K, n_b*Z_c)` omitted by RV0 rate matching.
///
/// The transmitted mother codeword `truth` is used exclusively here for post-decode logging
/// (and verified to satisfy every parity check itself); it never enters the receiver.
void trace_failed_checks(std::ostream& out, std::uint64_t block, const std::string& method,
    std::size_t user, const CodeBank& bank, const UserDecodeOutcome& outcome,
    const double* beliefs, const std::vector<std::uint8_t>& truth) {
    // Default every variable node to category 3 (untransmitted parity), then override
    // punctured core [0, 2*Z), shortened filler nodes, and rate-matched transmitted nodes.
    std::vector<unsigned> kind(bank.variables, 3);
    std::fill_n(kind.begin(), 2 * bank.encoder.Z, 1);
    for (int bit = 0; bit < bank.encoder.K; ++bit)
        if (bank.encoder.filler[bit]) kind[bit] = 2;
    for (auto bit : bank.profiles.front().mapping) kind[bit] = 0;

    // Sweep every lifted CSR check row: accumulate degree and hard-decision bit errors per category,
    // verify that the ground-truth mother word satisfies the graph, and log unsatisfied rows.
    for (std::size_t row = 0; row + 1 < bank.check_offsets.size(); ++row) {
        std::array<int, 4> counts{}, errors{};
        bool parity = false, true_parity = false;
        for (int j = bank.check_offsets[row]; j < bank.check_offsets[row + 1]; ++j) {
            const int bit = bank.check_variables[j];
            const bool hard = beliefs[bit] < 0.0;
            parity ^= hard;
            true_parity ^= truth[bit] != 0;
            ++counts[kind[bit]];
            errors[kind[bit]] += hard != (truth[bit] != 0);
        }
        if (true_parity) throw std::runtime_error("Transmitted mother word violates a configured parity check");
        if (!parity) continue;
        // `row / Z` identifies the base-graph check index (0..mb-1); rows 0..3 form the high-degree dual-diagonal core.
        out << block << ',' << method << ',' << user << ',' << outcome.transport_crc_ok << ','
            << outcome.payload_bit_errors << ',' << row << ',' << row / bank.encoder.Z << ','
            << (row / bank.encoder.Z < 4);
        for (int n : counts) out << ',' << n;
        for (int n : errors) out << ',' << n;
        out << '\n';
    }
}

// ============================================================================
// Spatial Interference-Rejection Combining (IRC) Mode & Detector Alias Parsing
// ============================================================================

/// @brief CLI method name selecting genie interference subtraction for Ordered MMSE-SIC diagnostics.
constexpr const char* known_feedback_name = "SIC known feedback";

/// @brief Sample source for $M \times M$ spatial interference-plus-noise covariance estimation (Monograph Section 3.4).
enum class IrcCovarianceSource {
    /// Single-pass DM-RS pilot residuals $Y_{\mathrm{p}} - \hat{H} X_{\mathrm{p}}$ across a 12-tone PRB ($24$ snapshots for $S_{\mathrm{p}}=2$).
    dmrs_residual,
    /// Data-domain received covariance minus reconstructed desired signal covariance $\mathcal{P}_{\succeq}(\hat{R}_{yy} - \hat{H}\hat{H}^H)$.
    sigcov_sub,
    /// Two-pass variance-corrected soft decision-directed data residuals across $T_{\mathrm{d}} = 144$ data REs per PRB.
    dd_data,
    /// Slot-wide blind top-$U$ eigenspace pilot decontamination ($\hat{P}_S \hat{H}$) + orthogonal noise-subspace covariance.
    subspace_ryy
};

/// @brief Parsed descriptor for a spatial covariance / Cholesky pre-whitening configuration.
struct IrcAliasSpec {
    /// `true` when the token matches a recognized spatial whitening / MMSE-IRC mode.
    bool active = false;
    /// Pilot-residual or data-domain covariance sample estimator.
    IrcCovarianceSource source = IrcCovarianceSource::dmrs_residual;
    /// Covariance regularization rule (`diagonal_dmrs`, `unshrunk`, `rblw`, or `oas`).
    SpatialShrinkage shrinkage = SpatialShrinkage::oas;
    /// Inflate post-whitening scalar noise variance by tone-dependent DM-RS CSI error factor (`+MSE`).
    bool add_csi_mse = false;
};

/// @brief Process-wide `--shrinkage-moments complex` switch: when `true`, every RBLW/OAS
///        rule resolved by `parse_irc_mode_token()` uses its complex-moment variant.
bool g_complex_shrinkage_moments = false;

/// @brief Real-moment token table behind `parse_irc_mode_token()`.
IrcAliasSpec parse_irc_mode_token_base(const std::string& token) {
    // 1. Single-pass DM-RS pilot-residual spatial covariance estimators (Monograph Section 3.4.2, Models N3--N6):
    //    - diagonal_dmrs: per-antenna noise variance without spatial cross-correlations (N3),
    //    - unshrunk: raw pilot-residual sample covariance + 1e-5 * I_M (N4; rank-deficient when M > 24),
    //    - rblw / oas: analytical Frobenius shrinkage towards scaled identity (N5),
    //    - rblw_mse / oas_mse: shrinkage + post-whitening pilot CSI-MSE calibration kappa_cal[f] (N6).
    if (token == "diag_dmrs" || token == "Diag-MMSE (DMRS)")
        return {true, IrcCovarianceSource::dmrs_residual, SpatialShrinkage::diagonal_dmrs, false};
    if (token == "unshrunk" || token == "MMSE-IRC (Unshrunk)")
        return {true, IrcCovarianceSource::dmrs_residual, SpatialShrinkage::unshrunk, false};
    if (token == "rblw" || token == "MMSE-IRC (RBLW)")
        return {true, IrcCovarianceSource::dmrs_residual, SpatialShrinkage::rblw, false};
    if (token == "oas" || token == "MMSE-IRC (OAS)")
        return {true, IrcCovarianceSource::dmrs_residual, SpatialShrinkage::oas, false};
    if (token == "rblw_mse" || token == "MMSE-IRC (RBLW+MSE)")
        return {true, IrcCovarianceSource::dmrs_residual, SpatialShrinkage::rblw, true};
    if (token == "oas_mse" || token == "MMSE-IRC (OAS+MSE)")
        return {true, IrcCovarianceSource::dmrs_residual, SpatialShrinkage::oas, true};
    // 2. Data-domain spatial covariance & pilot-decontamination extensions (Monograph Section 3.4.3--3.4.4, Modes E1--E3):
    //    - sigcov_oas[_mse]: PSD-projected R_yy - R_sig subtraction across T_d data REs per PRB (E1),
    //    - dd_oas[_mse]: two-pass posterior-variance-corrected soft decision-directed data residuals (E3),
    //    - subspace_oas[_mse]: slot-wide top-U eigenspace pilot decontamination + complementary noise covariance (E2).
    if (token == "sigcov_oas" || token == "MMSE-IRC (SigCov-Sub)")
        return {true, IrcCovarianceSource::sigcov_sub, SpatialShrinkage::oas, false};
    if (token == "sigcov_oas_mse" || token == "MMSE-IRC (SigCov-Sub+MSE)")
        return {true, IrcCovarianceSource::sigcov_sub, SpatialShrinkage::oas, true};
    if (token == "dd_oas" || token == "MMSE-IRC (DD-Data)")
        return {true, IrcCovarianceSource::dd_data, SpatialShrinkage::oas, false};
    if (token == "dd_oas_mse" || token == "MMSE-IRC (DD-Data+MSE)")
        return {true, IrcCovarianceSource::dd_data, SpatialShrinkage::oas, true};
    if (token == "subspace_oas" || token == "MMSE-IRC (Subspace-Ryy)")
        return {true, IrcCovarianceSource::subspace_ryy, SpatialShrinkage::oas, false};
    if (token == "subspace_oas_mse" || token == "MMSE-IRC (Subspace-Ryy+MSE)")
        return {true, IrcCovarianceSource::subspace_ryy, SpatialShrinkage::oas, true};
    return {};
}

/// @brief Map either a short `--prewhiten` CLI flag token (e.g. `"oas_mse"`) or a display
///        `--methods` detector alias (e.g. `"MMSE-IRC (OAS+MSE)"`) to its `IrcAliasSpec`,
///        switching RBLW/OAS to complex-moment weights under `--shrinkage-moments complex`.
IrcAliasSpec parse_irc_mode_token(const std::string& token) {
    IrcAliasSpec spec = parse_irc_mode_token_base(token);
    if (spec.active && g_complex_shrinkage_moments)
        spec.shrinkage = complex_moment_variant(spec.shrinkage);
    return spec;
}

/// @brief Return `true` when `name` is a standalone spatial-whitening + LMMSE detector alias.
bool is_irc_method_alias(const std::string& name) {
    return parse_irc_mode_token(name).active;
}

/// @brief Resolve a configured method label into its underlying `Detector` enumeration value.
///
/// MMSE-IRC aliases run `Method::lmmse` after per-PRB Cholesky pre-whitening;
/// `"COIL marginal"` runs `Method::coil` while discarding pairwise factor-graph couplings;
/// `"SIC known feedback"` runs `Method::ordered_mmse_sic` via `diagnose_sic_feedback()`.
Method selected_detector(const std::string& name) {
    if (is_irc_method_alias(name)) return Method::lmmse;
    if (name == "COIL marginal") return Method::coil;
    return name == known_feedback_name ? Method::ordered_mmse_sic : parse_method(name);
}

/// @brief Return `true` for synthetic 3GPP TR 38.901 spatial multipath ray models drawn fresh per slot.
bool is_cdl(const std::string& channel) {
    return channel == "cdl_a" || channel == "cdl_c" || channel == "cdl_d" || channel == "uma_nlos";
}

/// @brief Return `true` for offline ray-traced spatial channel banks loaded from `--ray-bank`.
bool is_dataset(const std::string& channel) {
    return channel == "deepmimo_los" || channel == "deepmimo_nlos";
}

/// @brief Compute elapsed wall-clock duration in milliseconds since `start`.
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

/// @brief Split a comma-delimited CLI argument string into non-empty tokens.
std::vector<std::string> split(const std::string& text) {
    std::stringstream input(text);
    std::vector<std::string> values;
    std::string value;
    while (std::getline(input, value, ',')) {
        if (!value.empty()) {
            values.push_back(value);
        }
    }
    return values;
}

/// @brief Parse an exact integer CLI token via `std::from_chars`, rejecting trailing garbage or signed/unsigned overflow.
template<typename Integer>
Integer integer_argument(const std::string& flag, const std::string& text) {
    Integer result{};
    const char* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Invalid integer for " + flag + ": " + text);
    return result;
}

// ============================================================================
// Command-Line Parsing & Experiment Invariant Validation
// ============================================================================

/// @brief Parse all command-line flags into `Options` and verify physical, algorithmic, and file-safety invariants.
///
/// Enforces:
/// - Orthogonal DM-RS port sufficiency ($U \le 8 S_{\mathrm{p}}$) and estimator/channel compatibility
///   (flat estimators only on flat channels; frequency-selective estimators only on multipath ray channels).
/// - Common modulation order $Q_m$ across all entries in `--mcs-cycle` so every scheduled layer
///   on a resource element shares one standardized 3GPP QAM constellation.
/// - Exhaustive-search complexity cap ($Q_m U \le 12$, i.e. $|\mathcal{Q}|^U \le 4096$ hypotheses per RE)
///   and even LDPC iteration budgets for two-exchange `Soft MMSE-PIC IDD`.
/// - Non-overwriting distinct output paths so historical simulation artifacts are never clobbered.
Options parse_options(int argc, char** argv) {
    Options options;
    bool explicit_first_prb = false;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        // Zero-argument boolean mode switches:
        if (flag == "--calibration") {
            options.measure_calibration = true;
            continue;
        }
        if (flag == "--transport-only") {
            options.measure_uncoded = false;
            continue;
        }
        if (flag == "--channel-only") {
            options.channel_only = true;
            continue;
        }
        if (flag == "--validate") {
            options.validation = true;
            continue;
        }
        if (flag == "--decoder-early-stop") {
            options.decoder.early_stop = true;
            continue;
        }
        if (flag == "--normal-priority") {
            options.low_priority = false;
            continue;
        }
        if (flag == "--help") {
            std::cout << "isac_nr_uplink_sim --output new.json [--records blocks.csv --user-records users.csv]\n"
                      << "  [--condition-records kappa.csv [--channel-only]]\n"
                      << "  --antennas 256 --users 16 --slots 1 --threads 1 --first-block 0 --seed 26112197\n"
                      << "  --dmrs-symbols auto|2|4|8 (8 ports per symbol)\n"
                      << "  --mcs-table 1|2 --mcs-cycle 10,13,16 --prbs 2 --first-prb 10 --snr-db -12\n"
                      << "  --csi perfect|estimated --noise perfect|estimated --estimator ls|iid_lmmse|frequency_lmmse\n"
                      << "  --channel iid|upa_separated|upa_clustered|cdl_a|cdl_c|cdl_d|uma_nlos|deepmimo_los|deepmimo_nlos\n"
                      << "  --ray-power equalized|common --ray-bank <dataset file> --methods LMMSE,EP\n"
                      << "  --snr-reference average|received\n"
                      << "  --radio mu1_fixture|fr1_100|fr2_200_60|fr2_200_120|fr2_400\n"
                      << "  --tb-acceptance crc_only|crc_and_parity (CRC-only by default)\n"
                      << "  --decoder-iterations 10 --decoder-clip 50 --llr-scale 1 --ep-variance-floor 0\n"
                      << "  --ldpc-rule spa|nms|oms --min-sum-factor 0.75 --min-sum-offset 0.5 --decoder-early-stop\n"
                      << "  --calibration --row-trace rows.csv --search-clip 8\n"
                      << "  --sphere-node-budget 128 --fsd-full-levels 1 --flexcore-paths 64 --sumis-subspace 3 --kbest-list 16 --ep-iterations 6\n"
                      << "  --linear-iterations 3 (CG-LMMSE, GS-LMMSE) --oamp-iterations 6 (OAMP, AMP)\n"
                      << "  --tree-llr maxlog|logsumexp|maxstar_lut (LFSD, FlexCore, K-best; default maxlog)\n"
                      << "  --detector-precision fp64|fp32|fp16_mixed|bf16|fp16_pure (default fp64)\n"
                      << "  --channel-backend direct|tiled|auto (default direct)\n"
                      << "  --estimator frequency_lmmse|nonparametric_eb|cuphy_delay_sinc|uniform_cp|ls_linear\n"
                      << "  --noise estimated|perfect|dmrs_residual|unused_dmrs|guard_interfered\n"
                      << "  --shrinkage-moments real|complex (default real; RBLW/OAS weight model)\n"
                      << "  --prewhiten none|diag_dmrs|unshrunk|rblw|oas|rblw_mse|oas_mse\n"
                      << "  --external-interferers 0 --interferer-power-db 0 (co-channel directional interferers)\n"
                      << "  --ue-power-db 0,-3,-6 --timing-offset-ns 0,100,250 (CDL)\n"
                      << "  --transport-only (omit the independent uncoded branch) --validate --normal-priority\n";
            std::exit(0);
        }
        // Single-value flags: require a following token and provide a strict finite-double parser.
        if (++index >= argc) {
            throw std::invalid_argument("Missing value for " + flag);
        }
        const std::string value = argv[index];
        const auto finite_real = [&]() {
            std::size_t end = 0;
            const double number = std::stod(value, &end);
            if (end != value.size() || !std::isfinite(number))
                throw std::invalid_argument("Invalid real value for " + flag);
            return number;
        };
        // Output paths, array dimensions, Monte Carlo slot sharding, and operating SNR:
        if (flag == "--output") {
            options.output = value;
        } else if (flag == "--records") {
            options.records = value;
        } else if (flag == "--user-records") {
            options.user_records = value;
        } else if (flag == "--condition-records") {
            options.condition_records = value;
        } else if (flag == "--antennas") {
            options.antennas = integer_argument<std::size_t>(flag, value);
        } else if (flag == "--users") {
            options.users = integer_argument<std::size_t>(flag, value);
        } else if (flag == "--slots") {
            options.slots = integer_argument<int>(flag, value);
        } else if (flag == "--threads") {
            options.threads = integer_argument<int>(flag, value);
            if (options.threads < 1 || options.threads > 64)
                throw std::invalid_argument("--threads must be between 1 and 64");
        } else if (flag == "--first-block") {
            options.first_block = integer_argument<std::uint64_t>(flag, value);
        } else if (flag == "--seed") {
            options.seed = integer_argument<std::uint64_t>(flag, value);
        } else if (flag == "--snr-db") {
            std::size_t consumed = 0;
            options.snr_db = std::stod(value, &consumed);
            if (consumed != value.size()) throw std::invalid_argument("Invalid SNR: " + value);
        // Receiver CSI, scalar noise sensing, pilot estimator, propagation model, and active detectors:
        } else if (flag == "--csi") {
            options.csi = value;
        } else if (flag == "--noise") {
            options.noise_control = value;
        } else if (flag == "--estimator") {
            options.estimator = value;
        } else if (flag == "--channel") {
            options.channel = value;
        } else if (flag == "--ray-bank") {
            options.ray_bank = value;
        } else if (flag == "--channel-backend") {
            if (value != "direct" && value != "tiled" && value != "auto")
                throw std::invalid_argument("--channel-backend must be direct, tiled or auto");
            options.channel_backend = value;
        } else if (flag == "--ray-power") {
            options.ray_power = value;
        } else if (flag == "--snr-reference") {
            options.snr_reference = value;
        } else if (flag == "--methods") {
            options.methods = split(value);
        // Per-UE MCS schedule, near-far power / timing offsets, and QC-LDPC layered decoder settings:
        } else if (flag == "--mcs-table") {
            const int table = integer_argument<int>(flag, value);
            if (table != 1 && table != 2) throw std::invalid_argument("--mcs-table must be 1 or 2");
            options.mcs_table = static_cast<nr::McsTable>(table);
        } else if (flag == "--mcs-cycle") {
            options.mcs_cycle.clear();
            for (const auto& entry : split(value)) {
                options.mcs_cycle.push_back(integer_argument<int>(flag, entry));
            }
        } else if (flag == "--ue-power-db" || flag == "--timing-offset-ns") {
            auto& list = flag == "--ue-power-db" ? options.power_db : options.timing_ns;
            list.clear();
            for (const auto& entry : split(value)) {
                std::size_t consumed = 0;
                const double number = std::stod(entry, &consumed);
                if (consumed != entry.size() || !std::isfinite(number))
                    throw std::invalid_argument("Invalid profile value in " + flag);
                list.push_back(number);
            }
            if (list.empty()) throw std::invalid_argument("Empty profile for " + flag);
        } else if (flag == "--row-trace") {
            options.row_trace = value;
        } else if (flag == "--decoder-iterations") {
            options.decoder_iterations = integer_argument<int>(flag, value);
        } else if (flag == "--ldpc-rule") {
            options.decoder.rule = parse_check_rule(value);
        } else if (flag == "--min-sum-factor") {
            options.decoder.normalization = finite_real();
        } else if (flag == "--min-sum-offset") {
            options.decoder.offset = finite_real();
        } else if (flag == "--decoder-clip") {
            options.decoder_clip = finite_real();
        // MIMO detector search budgets, damping/variance floors, iterative counts, and LLR aggregation rules:
        } else if (flag == "--search-clip") {
            options.detector.search_llr_clip = finite_real();
        } else if (flag == "--llr-scale") {
            options.llr_scale = finite_real();
        } else if (flag == "--ep-variance-floor") {
            options.detector.ep_variance_floor = finite_real();
        } else if (flag == "--sphere-node-budget") {
            options.detector.sphere_node_budget = integer_argument<std::uint32_t>(flag, value);
        } else if (flag == "--fsd-full-levels") {
            options.detector.fsd_full_levels = integer_argument<std::size_t>(flag, value);
        } else if (flag == "--flexcore-paths") {
            options.detector.flexcore_paths = integer_argument<std::size_t>(flag, value);
        } else if (flag == "--ep-iterations") {
            options.detector.ep_iterations = integer_argument<int>(flag, value);
        } else if (flag == "--linear-iterations") {
            options.detector.linear_iterations = integer_argument<int>(flag, value);
        } else if (flag == "--oamp-iterations") {
            options.detector.oamp_iterations = integer_argument<int>(flag, value);
        } else if (flag == "--tree-llr") {
            if (value != "maxlog" && value != "logsumexp" && value != "maxstar_lut")
                throw std::invalid_argument("--tree-llr must be maxlog, logsumexp or maxstar_lut");
            options.detector.tree_llr = value == "logsumexp" ? 1 : value == "maxstar_lut" ? 2 : 0;
        } else if (flag == "--detector-precision") {
            options.detector.precision = parse_precision(value);
        } else if (flag == "--kbest-list") {
            options.detector.list_width = integer_argument<int>(flag, value);
        } else if (flag == "--sumis-subspace") {
            options.detector.sumis_subspace = integer_argument<std::size_t>(flag, value);
        } else if (flag == "--tb-acceptance") {
            if (value == "crc_only") options.acceptance = TransportAcceptance::crc_only;
            else if (value == "crc_and_parity") options.acceptance = TransportAcceptance::crc_and_parity;
            else throw std::invalid_argument("Unknown transport acceptance rule: " + value);
        // Radio carrier preset, DM-RS symbol density, PRB grant placement, pre-whitening, and external interferers:
        } else if (flag == "--radio") {
            options.radio = radio_profile(value);
        } else if (flag == "--dmrs-symbols") {
            options.dmrs_symbols = value == "auto" ? 0 : integer_argument<int>(flag, value);
            if (options.dmrs_symbols != 0 && options.dmrs_symbols != 2 && options.dmrs_symbols != 4
                && options.dmrs_symbols != 8)
                throw std::invalid_argument("--dmrs-symbols must be auto, 2, 4 or 8");
        } else if (flag == "--prbs") {
            options.allocation.prbs = integer_argument<int>(flag, value);
        } else if (flag == "--first-prb") {
            options.allocation.first_prb = integer_argument<int>(flag, value);
            explicit_first_prb = true;
        } else if (flag == "--shrinkage-moments") {
            if (value != "real" && value != "complex")
                throw std::invalid_argument("--shrinkage-moments must be real or complex");
            options.shrinkage_moments = value;
            g_complex_shrinkage_moments = value == "complex";
        } else if (flag == "--prewhiten") {
            if (value != "none" && !parse_irc_mode_token(value).active)
                throw std::invalid_argument("Invalid --prewhiten mode: " + value);
            options.prewhiten = value;
        } else if (flag == "--external-interferers") {
            options.external_interferers = integer_argument<std::size_t>(flag, value);
            if (options.external_interferers > 16)
                throw std::invalid_argument("--external-interferers must be between 0 and 16");
        } else if (flag == "--interferer-power-db") {
            options.interferer_power_db = finite_real();
        } else if (flag == "--interferer-pilot-mode") {
            if (value != "random" && value != "coherent")
                throw std::invalid_argument("--interferer-pilot-mode must be random or coherent");
            options.interferer_pilot_mode = value;
        } else {
            throw std::invalid_argument("Unknown option " + flag);
        }
    }

    // Cross-field physical and statistical boundary checks.
    if (options.output.empty() || options.users < 1 || options.users > 64 || options.antennas < options.users
        || options.decoder_iterations < 1 || options.decoder_iterations > 50 || options.decoder_clip <= 0.0
        || options.llr_scale <= 0.0 || (options.measure_calibration && !options.measure_uncoded)
        || options.antennas > 1024 || options.slots < 1 || options.slots > 1000000 || options.methods.empty() || options.mcs_cycle.empty()
        || !std::isfinite(options.snr_db) || (options.csi != "perfect" && options.csi != "estimated")
        || (options.noise_control != "perfect" && options.noise_control != "estimated"
            && options.noise_control != "dmrs_residual" && options.noise_control != "unused_dmrs"
            && options.noise_control != "guard_interfered")
        || (options.estimator != "ls" && options.estimator != "iid_lmmse" && options.estimator != "frequency_lmmse"
            && options.estimator != "nonparametric_eb" && options.estimator != "cuphy_delay_sinc"
            && options.estimator != "uniform_cp" && options.estimator != "ls_linear")
        || (options.channel != "iid" && options.channel != "upa_separated" && options.channel != "upa_clustered"
            && !is_dataset(options.channel) && !is_cdl(options.channel))
        || options.first_block > std::numeric_limits<std::uint64_t>::max() - options.slots) {
        throw std::invalid_argument("Invalid configured uplink experiment");
    }
    if (options.channel != "iid" && options.estimator == "iid_lmmse") {
        throw std::invalid_argument("Use LS for angular channels; iid prior conditioning is a separate control");
    }
    const bool dataset = is_dataset(options.channel);
    if (options.radio.name != "mu1_fixture" && !is_cdl(options.channel))
        throw std::invalid_argument("Named FR1/FR2 carrier presets currently use CDL propagation");

    // Synchronize allocation numerology, carrier size, even center-band PRB placement, and DM-RS port capacity.
    // On wideband FR1/FR2 presets (`carrier_prbs > 24`), default `first_prb` places the grant near
    // the DC carrier center while rounding down to an even PRB boundary (`2 * ((carrier_prbs - prbs) / 4)`).
    options.allocation.numerology = options.radio.numerology;
    options.allocation.carrier_prbs = options.radio.carrier_prbs;
    if (options.allocation.prbs < 2 || options.allocation.prbs > 8)
        throw std::invalid_argument("The configured grant supports 2 to 8 PRBs");
    if (!explicit_first_prb && options.radio.name != "mu1_fixture")
        options.allocation.first_prb = 2 * ((options.radio.carrier_prbs - options.allocation.prbs) / 4);
    // Each Type-1 DM-RS symbol provides 8 orthogonal ports (16 per double-symbol pair: 2 comb groups x 2 TD-OCC x 4 FD-OCC).
    options.allocation.dmrs_symbols = options.dmrs_symbols ? options.dmrs_symbols
        : options.users <= 16 ? 2 : options.users <= 32 ? 4 : 8;
    if (options.users > static_cast<std::size_t>(options.allocation.dmrs_ports()))
        throw std::invalid_argument("More UEs than orthogonal DM-RS ports; raise --dmrs-symbols");
    // Repeated-symbol residual-noise differencing and bundle linear LS assume a single double-symbol pair.
    if (options.allocation.dmrs_symbols != 2
        && (options.noise_control == "dmrs_residual" || options.estimator == "ls_linear"))
        throw std::invalid_argument("dmrs_residual noise and ls_linear need --dmrs-symbols 2");
    const bool rays = dataset || is_cdl(options.channel);
    const bool selective_estimator = options.estimator == "frequency_lmmse" ||
                                     options.estimator == "nonparametric_eb" ||
                                     options.estimator == "cuphy_delay_sinc" ||
                                     options.estimator == "uniform_cp" || options.estimator == "ls_linear";
    // `dmrs_residual` differences symbol 2 and symbol 3 directly, which cancels the desired signal
    // only when all active ports use the [+1, +1] TD-OCC cover (ports 0..3, hence U <= 4).
    // `unused_dmrs` projects onto spare orthogonal ports u' in [U, P_ports - 1] and thus requires U < P_ports.
    if (options.noise_control == "dmrs_residual" && (!rays || options.users > 4))
        throw std::invalid_argument("DM-RS differencing requires a selective profile with common time covers");
    if (options.noise_control == "unused_dmrs"
        && (!rays || options.users >= static_cast<std::size_t>(options.allocation.dmrs_ports())))
        throw std::invalid_argument("unused_dmrs noise requires a selective profile with spare DM-RS ports");
    // Per-UE power offsets (dB) and arrival timing offsets (ns) are supported only on synthetic CDL/UMa slots
    // and must specify one non-negative excess-delay / relative-power entry per scheduled UE.
    for (const auto* values : {&options.power_db, &options.timing_ns})
        if (!values->empty() && (!is_cdl(options.channel) || values->size() != options.users))
            throw std::invalid_argument("Power and timing offsets require one entry per CDU user in a CDL slot");
    for (double value : options.timing_ns)
        if (value < 0.0) throw std::invalid_argument("Timing offsets are excess delay from the aligned first arrival");
    // Enforce exact pairing between multipath ray channels and frequency-selective estimators,
    // 16-UE ray-bank geometry for offline DeepMIMO datasets, and perfect-CSI noiseless selective checks.
    if ((dataset && (options.ray_bank.empty() || options.users != 16))
        || (!dataset && !options.ray_bank.empty())
        || (rays != selective_estimator)
        || (options.ray_power != "equalized" && options.ray_power != "common")
        || (options.snr_reference != "average" && options.snr_reference != "received")
        || (rays && options.validation && options.csi != "perfect")) {
        throw std::invalid_argument("Selective channels require frequency_lmmse; only DeepMIMO takes a bank and requires 16 UEs. Noiseless selective checks use perfect CSI.");
    }

    // All co-scheduled layers share one narrowband Detector constellation Q, while code rates may differ per UE.
    // Verify that every MCS index in `--mcs-cycle` maps to the same bits-per-symbol Q_m in the selected table,
    // and reject duplicate detector labels in `--methods` so JSON/CSV method keys are unique.
    options.qm = nr::standard_mcs(options.mcs_table, options.mcs_cycle.front()).bits_per_symbol;
    for (int mcs : options.mcs_cycle) {
        if (nr::standard_mcs(options.mcs_table, mcs).bits_per_symbol != options.qm)
            throw std::invalid_argument("All MCS entries in the cycle must use the same modulation order");
    }
    auto names = options.methods;
    std::sort(names.begin(), names.end());
    if (std::adjacent_find(names.begin(), names.end()) != names.end()) {
        throw std::invalid_argument("Duplicate detector name");
    }
    // Validate method-specific structural constraints (even sweep count for 2-pass IDD, U=2 for exact-pair COIL,
    // and |Q|^U <= 4,096 per RE for exhaustive APP / Max-Log enumeration).
    for (const auto& name : options.methods) {
        const auto method = selected_detector(name);
        if (method == Method::soft_mmse_pic && options.decoder_iterations % 2 != 0)
            throw std::invalid_argument("Two-exchange IDD requires an even total LDPC sweep budget");
        if (method == Method::coil_exact_pair && options.users != 2) {
            throw std::invalid_argument("Exact-pair COIL requires two users");
        }
        // Exhaustive APP / Max-Log detectors enumerate 2^(Q_m * U) joint symbol vectors per RE; cap at 4,096.
        if ((method == Method::exact_app || method == Method::exhaustive_maxlog) && options.qm * options.users > 12) {
            throw std::invalid_argument("Exact APP exceeds the 4,096-hypothesis ceiling (Q^U)");
        }
    }

    // Refuse duplicate or pre-existing output files to protect archived simulation campaigns.
    if (options.channel_only && options.condition_records.empty())
        throw std::invalid_argument("--channel-only needs --condition-records");
    std::vector<std::string> paths{options.output};
    if (!options.row_trace.empty()) paths.push_back(options.row_trace);
    if (!options.condition_records.empty()) paths.push_back(options.condition_records);
    if (!options.records.empty()) {
        paths.push_back(options.records);
    }
    if (!options.user_records.empty()) {
        paths.push_back(options.user_records);
    }
    std::sort(paths.begin(), paths.end());
    if (std::adjacent_find(paths.begin(), paths.end()) != paths.end()) {
        throw std::invalid_argument("Result and log paths must be distinct");
    }
    for (const auto& path : paths) {
        if (std::filesystem::exists(path)) {
            throw std::invalid_argument("Choose fresh output paths");
        }
    }
    options.allocation.validate();
    return options;
}

// ============================================================================
// SplitMix64 Deterministic Stream Separation & Flat/Planar Channel Synthesis
// ============================================================================

/// @brief Compute a bijective 64-bit SplitMix64 avalanche hash of `(seed, tag)`.
///
/// ### Orthogonal Sub-Stream Tag Assignment per Slot (`slot_seed = mixed_seed(options.seed, block)`)
/// | Tag        | Physical Random Process                                                  |
/// |------------|--------------------------------------------------------------------------|
/// | `1`        | Desired $U$-user propagation channel realization (Rayleigh/UPA/CDL/UMa)  |
/// | `2`        | Complex AWGN matrix $W_{\mathrm{p}} \in \mathbb{C}^{(S_{\mathrm{p}} F) \times M}$ on DM-RS pilot REs |
/// | `3`        | Complex AWGN matrix $W_{\mathrm{d}} \in \mathbb{C}^{N_{\mathrm{RE}} \times M}$ on coded PUSCH data REs |
/// | `4`        | Complex AWGN matrix $W_{\mathrm{raw}} \in \mathbb{C}^{N_{\mathrm{RE}} \times M}$ on uncoded diagnostic REs |
/// | `5`        | Out-of-grant quiet/interfered guard noise samples ($32 \times M$ REs)    |
/// | `50`       | Co-channel external directional interferer propagation channels ($U_{\mathrm{int}}$) |
/// | `60`       | External interferer random QPSK symbols on DM-RS pilot REs               |
/// | `61`       | External interferer random QPSK symbols on coded PUSCH data REs          |
/// | `62`       | External interferer random QPSK symbols on uncoded diagnostic REs        |
/// | `100 + u`  | UE $u$'s information transport-block payload bits ($A_u$ bits)           |
/// | `200 + u`  | UE $u$'s independent uncoded diagnostic bit sequence ($E_u$ bits)        |
///
/// Isolating each stochastic source onto its own hash branch guarantees strict **slot-paired
/// common random numbers**: varying `--methods`, `--csi`, `--estimator`, `--prewhiten`,
/// `--mcs-cycle`, `--threads`, `--first-block` sharding, or `--transport-only` leaves the
/// underlying channel and noise realizations of every block index `block` bit-for-bit identical.
std::uint64_t mixed_seed(std::uint64_t seed, std::uint64_t tag) {
    auto value = seed + tag + 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

/// @brief Circularly symmetric unit-variance complex Gaussian $\mathcal{CN}(0, 1)$ PRNG stream.
struct GaussianStream {
    std::mt19937_64 random;
    std::normal_distribution<double> normal;
    explicit GaussianStream(std::uint64_t seed) : random(seed) {}
    /// @brief Draw one $\mathcal{CN}(0, 1)$ sample with $\mathbb{E}[|\mathrm{sample}|^2] = 1$.
    Complex sample() {
        return Complex{normal(random), normal(random)} / std::sqrt(2.0);
    }
};

/// @brief Synthesize a flat-fading $M \times U$ MIMO channel matrix for one slot.
///
/// - `options.validation == true`: deterministic $M \times U$ truncated identity ($H_{m,u} = \delta_{m,u}$).
/// - `options.channel == "iid"`: unstructured i.i.d. Rayleigh fading $H_{m,u} \sim \mathcal{CN}(0, 1)$.
/// - `options.channel == "upa_separated"` / `"upa_clustered"`: Rician-like half-wavelength
///   uniform planar array ($90\%$ planar-wavefront steering power with wide $1.2 \times 0.6\text{ rad}$
///   or tightly clustered $0.08 \times 0.08\text{ rad}$ angular spread across UEs, plus $10\%$ diffuse
///   i.i.d. Rayleigh scattering) to stress spatially correlated multi-user conditioning.
Matrix channel_realization(const Options& options, std::uint64_t seed) {
    GaussianStream stream(seed);
    Matrix channel(options.antennas, options.users);
    // Factorize M into the most square rectangular UPA grid (rows = M / columns, cols = columns).
    std::size_t columns = static_cast<std::size_t>(std::sqrt(options.antennas));
    while (options.antennas % columns != 0) {
        --columns;
    }
    // Place UEs on a deterministic 2-D angular lattice in [-0.5, +0.5]^2 scaled by wide or clustered spread.
    const int user_columns = static_cast<int>(std::ceil(std::sqrt(options.users)));
    const int user_rows = static_cast<int>((options.users + user_columns - 1) / user_columns);
    for (std::size_t user = 0; user < options.users; ++user) {
        const double horizontal = user_columns == 1 ? 0.0 : static_cast<double>(user % user_columns) / (user_columns - 1) - .5;
        const double vertical = user_rows == 1 ? 0.0 : static_cast<double>(user / user_columns) / (user_rows - 1) - .5;
        const bool clustered = options.channel == "upa_clustered";
        const double azimuth = horizontal * (clustered ? .08 : 1.2);
        const double elevation = vertical * (clustered ? .08 : .6);
        const double phase = 2 * 3.14159265358979323846 * std::generate_canonical<double, 53>(stream.random);
        for (std::size_t antenna = 0; antenna < options.antennas; ++antenna) {
            if (options.validation) {
                channel(antenna, user) = antenna == user ? 1.0 : 0.0;
            } else if (options.channel == "iid") {
                channel(antenna, user) = stream.sample();
            } else {
                // Half-wavelength (d = lambda / 2 -> 2*pi*(d/lambda) = pi) separable planar array phase shift.
                const double spatial = 3.14159265358979323846 * ((antenna % columns) * std::sin(azimuth) * std::cos(elevation)
                    + (antenna / columns) * std::sin(elevation));
                channel(antenna, user) = std::sqrt(.9) * std::polar(1.0, phase + spatial) + std::sqrt(.1) * stream.sample();
            }
        }
    }
    return channel;
}

// ============================================================================
// Memory-Budget Enforcement, QAM Mapping & Slot Propagation
// ============================================================================

/// @brief Enforce the strict $2\text{ GB}$ peak working-set / commit-charge process memory ceiling.
void check_memory() {
    const auto memory = process_memory();
    if (std::max(memory.peak_working_set, memory.peak_commit) > 2000000000ULL) {
        throw std::runtime_error("Owned native process exceeded the 2 GB budget");
    }
}

/// @brief Modulate each UE's scrambled coded bit sequence onto Gray-coded 3GPP QAM symbols.
///
/// Packs `qm` consecutive MSB-first bits `[qm * re .. qm * re + qm - 1]` of UE `u` into an
/// integer constellation label in `[0, 2^qm - 1]`.
/// @return Complex symbol matrix $X_{\mathrm{d}} \in \mathbb{C}^{N_{\mathrm{RE}} \times U}$ (`rows = data REs`, `columns = UEs`).
Matrix data_symbols(const std::vector<EncodedUser>& users, const Constellation& qam) {
    const std::size_t qm = qam.bits_per_symbol;
    Matrix symbols(users.front().transmitted_bits.size() / qm, users.size());
    for (std::size_t re = 0; re < symbols.rows; ++re) {
        for (std::size_t user = 0; user < users.size(); ++user) {
            std::size_t label = 0;
            for (std::size_t bit = 0; bit < qm; ++bit) {
                label = 2 * label + users[user].transmitted_bits[qm * re + bit];
            }
            symbols(re, user) = qam.symbols[label];
        }
    }
    return symbols;
}

/// @brief Propagate a slot of pilot or data symbol vectors through flat or frequency-selective channels plus AWGN.
///
/// Resource elements are ordered frequency-first within each successive OFDM symbol
/// (`re = symbol_idx * F + tone_idx`). Passing a 1-element `channels` vector models a flat slot
/// (`re % 1 == 0`); passing an $F$-element `channels` vector indexes the exact subcarrier
/// transfer matrix $H[\mathrm{re} \bmod F] \in \mathbb{C}^{M \times U}$. Both cases evaluate
/// $y[\mathrm{re}, m] = \sum_{u=0}^{U-1} H[\mathrm{re} \bmod |\mathcal{F}|]_{m,u} x[\mathrm{re}, u] + \sigma w[\mathrm{re}, m]$
/// in identical row-major `(re, antenna)` RNG draw order.
///
/// @param symbols        Transmitted pilot or data matrix $X \in \mathbb{C}^{N_{\mathrm{rows}} \times U}$.
/// @param channels       Per-tone channel tensor $\{H[f]\}$ of length $1$ (flat) or $F$ (selective), each $M \times U$.
/// @param noise_variance Complex AWGN variance $\sigma^2$ per receive antenna sample.
/// @param seed           SplitMix64 sub-stream seed dedicated to this observation matrix's thermal noise.
/// @param noiseless      Omit thermal noise addition when `true` (`--validate`).
/// @return Received observation matrix $Y \in \mathbb{C}^{N_{\mathrm{rows}} \times M}$ (`rows = REs`, `columns = BS antennas`).
Matrix propagate_slot(const Matrix& symbols, const std::vector<Matrix>& channels,
                      double noise_variance, std::uint64_t seed, bool noiseless) {
    if (channels.empty() || symbols.rows % channels.size() != 0)
        throw std::invalid_argument("Channel grid must cover complete symbol rows");
    const auto antennas = channels.front().rows;
    for (const auto& channel : channels)
        if (channel.columns != symbols.columns || channel.rows != antennas)
            throw std::invalid_argument("Channel and transmitted symbol dimensions differ");

    Matrix received(symbols.rows, antennas);
    GaussianStream noise(seed);
    const double noise_std = std::sqrt(noise_variance);
    for (std::size_t re = 0; re < symbols.rows; ++re) {
        const auto& channel = channels[re % channels.size()];
        const auto* transmitted = symbols.values.data() + re * symbols.columns;
        for (std::size_t antenna = 0; antenna < antennas; ++antenna) {
            const auto* gains = channel.values.data() + antenna * channel.columns;
            Complex sample = 0;
            for (std::size_t user = 0; user < symbols.columns; ++user)
                sample += gains[user] * transmitted[user];
            if (!noiseless) sample += noise_std * noise.sample();
            received(re, antenna) = sample;
        }
    }
    return received;
}

// ============================================================================
// Synthetic Spatial Ray-Bank Synthesis, Excess-CP Audit & Quiet-Guard Sensing
// ============================================================================

/// @brief Synthesize one independent normal-CP 3GPP CDL-A/C/D or UMa NLOS multi-UE ray bank and audit CP support.
///
/// Checks every ray's worst-case propagation + array-aperture + timing-offset arrival delay against
/// the shortest normal cyclic prefix $T_{\mathrm{CP,short}} = \frac{144}{2048 \Delta f}$ ($2.34\,\mu\text{s}$ at $30\text{ kHz}$ SCS):
/// - Fixed-profile CDL-A/C/D configurations must remain strictly inside the CP (throws if violated,
///   because time-domain ISI/ICI waveform modeling would otherwise be required).
/// - Log-normal UMa NLOS delay spreads occasionally spawn late clusters beyond $T_{\mathrm{CP,short}}$;
///   the idealized frequency-domain slot model retains their full transfer response without ISI, while
///   recording the UE-averaged late-ray power fraction in `beyond_cp` for explicit JSON disclosure.
SpatialRayBank draw_cdl_slot(const Options& options, std::size_t profile, std::uint64_t seed, double& beyond_cp) {
    const bool uma = options.channel == "uma_nlos";
    auto bank = uma ? make_uma_nlos_bank(options.radio.carrier_hz, seed, options.users)
        : make_cdl_umi_bank(1, options.radio.carrier_hz, options.radio.delay_spread_seconds, seed, options.users,
                            options.channel == "cdl_a" ? CdlNlosModel::a : CdlNlosModel::c);
    // Worst-case end-fire travel time across M half-wavelength antenna spacings:
    // (M - 1) * (lambda / 2) / c = (M - 1) / (2 * f_c).
    // Shortest normal-CP duration (non-0/7-half-subframe symbols, TS 38.211 Section 5.3.1):
    // 144 * kappa * 2^{-mu} * T_c = 144 / (2048 * Delta_f) (e.g. 2.34375 us at 30 kHz SCS).
    const double aperture_delay = (options.antennas - 1) / (2 * options.radio.carrier_hz);
    const double shortest_cp = 144.0 / (2048 * options.allocation.spacing_hz());
    double late = 0, total = 0;
    for (std::size_t u = 0; u < bank.profiles[profile].size(); ++u) {
        const auto& link = bank.profiles[profile][u];
        const double timing_delay = options.timing_ns.empty() ? 0.0 : 1e-9 * options.timing_ns.at(u);
        double link_late = 0, link_total = 0;
        for (const auto& path : link.paths) {
            const double power = std::pow(10.0, path.power_db / 10);
            link_total += power;
            if (path.delay_seconds + aperture_delay + timing_delay <= shortest_cp) continue;
            if (!uma) throw std::invalid_argument("CDL support exceeds the CP; waveform processing is required");
            link_late += power;
        }
        late += link_late / link_total;
        total += 1;
    }
    beyond_cp = late / total;
    return bank;
}

/// @brief Compute the ascending real eigenvalues of the $U \times U$ Hermitian Gram matrix $\mathbf{G} = \mathbf{H}^H \mathbf{H}$.
///
/// Used exclusively by the `--condition-records` diagnostic path to record exact true-channel
/// spatial conditioning $\kappa(\mathbf{H}^H \mathbf{H}) = \lambda_{\max} / \lambda_{\min}$ across
/// subcarriers without perturbing any detector workspace or random stream:
///   1. Forms $\mathbf{G} = \mathbf{H}^H \mathbf{H} \in \mathbb{C}^{U \times U}$ and its Frobenius norm $\|\mathbf{G}\|_F$.
///   2. Applies cyclic complex Rutishauser--Jacobi $2 \times 2$ unitary plane rotations $\mathbf{J}_{pq}$
///      until every off-diagonal magnitude satisfies $|G_{pq}| \le 10^{-14} \|\mathbf{G}\|_F$
///      (absolute accuracy about 1e-14 of lambda_max, so kappa loses precision beyond ~130 dB).
///   3. Clamps residual numerical round-off at zero (since $\mathbf{G} \succeq \mathbf{0}$) and sorts
///      $\lambda_0 \le \lambda_1 \le \dots \le \lambda_{U-1}$.
std::vector<double> gram_eigenvalues(const Matrix& channel) {
    const std::size_t num_users = channel.columns;
    std::vector<Complex> gram(num_users * num_users);
    double frobenius_sq = 0.0;
    for (std::size_t p = 0; p < num_users; ++p) {
        for (std::size_t q = 0; q < num_users; ++q) {
            Complex sum{};
            for (std::size_t m = 0; m < channel.rows; ++m) {
                sum += std::conj(channel(m, p)) * channel(m, q);
            }
            gram[p * num_users + q] = sum;
            frobenius_sq += std::norm(sum);
        }
    }
    const double tol = 1.0e-14 * std::sqrt(frobenius_sq);
    constexpr int kMaxJacobiSweeps = 100;
    for (int sweep = 0; sweep < kMaxJacobiSweeps; ++sweep) {
        double max_off_diag = 0.0;
        for (std::size_t p = 0; p < num_users; ++p) {
            for (std::size_t q = p + 1; q < num_users; ++q) {
                max_off_diag = std::max(max_off_diag, std::abs(gram[p * num_users + q]));
            }
        }
        if (max_off_diag <= tol) {
            break;
        }
        for (std::size_t p = 0; p < num_users; ++p) {
            for (std::size_t q = p + 1; q < num_users; ++q) {
                const Complex g_pq = gram[p * num_users + q];
                const double abs_pq = std::abs(g_pq);
                if (abs_pq <= tol) {
                    continue;
                }
                // Unitary 2x2 Jacobi rotation J annihilating off-diagonal pivot G(p, q):
                //   tau = (G_qq - G_pp) / (2 |G_pq|),  t = sgn(tau) / (|tau| + sqrt(1 + tau^2)),
                //   c   = 1 / sqrt(1 + t^2),           s = t * c * (G_pq / |G_pq|).
                const Complex phase = g_pq / abs_pq;
                const double tau = (gram[q * num_users + q].real() - gram[p * num_users + p].real()) / (2.0 * abs_pq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                const double cos_theta = 1.0 / std::sqrt(1.0 + t * t);
                const Complex sin_theta = t * cos_theta * phase;
                // Right rotation: G <- G * J (updates columns p and q).
                for (std::size_t k = 0; k < num_users; ++k) {
                    const Complex g_kp = gram[k * num_users + p];
                    const Complex g_kq = gram[k * num_users + q];
                    gram[k * num_users + p] = cos_theta * g_kp - std::conj(sin_theta) * g_kq;
                    gram[k * num_users + q] = sin_theta * g_kp + cos_theta * g_kq;
                }
                // Left rotation: G <- J^H * G (updates rows p and q) and exact pivot zeroing.
                for (std::size_t k = 0; k < num_users; ++k) {
                    const Complex g_pk = gram[p * num_users + k];
                    const Complex g_qk = gram[q * num_users + k];
                    gram[p * num_users + k] = cos_theta * g_pk - sin_theta * g_qk;
                    gram[q * num_users + k] = std::conj(sin_theta) * g_pk + cos_theta * g_qk;
                }
                gram[p * num_users + q] = Complex{};
                gram[q * num_users + p] = Complex{};
            }
        }
    }
    std::vector<double> values(num_users);
    for (std::size_t i = 0; i < num_users; ++i) {
        values[i] = std::max(0.0, gram[i * num_users + i].real());
    }
    std::sort(values.begin(), values.end());
    return values;
}

/// @brief Return the exact sample median of a non-empty vector (averaging the two central elements for even length).
double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return (n % 2 != 0) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

/// @brief Estimate scalar noise variance from $32$ unscheduled quiet guard resource elements across all $M$ BS antennas.
///
/// Models a physical out-of-grant noise-floor measurement ($32 \times M$ complex samples drawn from
/// an independent SplitMix64 stream tag `5`) rather than reading the true simulation parameter `thermal`.
/// Note that under co-channel in-band external interference (`--external-interferers > 0`), quiet
/// out-of-band guards (`--noise estimated`) observe only clean `thermal` variance, whereas `--noise guard_interfered`
/// models interfered guard tones observing `thermal + U_int * P_int` (Monograph Section 3.3, Models N1 vs N1-intf).
double guard_noise_estimate(std::size_t antennas, double thermal, std::uint64_t seed) {
    GaussianStream stream(seed);
    constexpr std::size_t guards = 32;
    double energy = 0;
    for (std::size_t sample = 0; sample < antennas * guards; ++sample)
        energy += std::norm(std::sqrt(thermal) * stream.sample());
    return energy / (antennas * guards);
}

// ============================================================================
// Multi-Slot Parallel/Sequential PUSCH Evaluation Engine
// ============================================================================

/// @brief Execute the complete multi-slot PUSCH physical-layer Monte Carlo campaign.
///
/// Orchestrates DM-RS pilot caching, spatial channel synthesis, co-channel interference
/// injection, pilot-only scalar noise and CSI estimation, spatial covariance pre-whitening,
/// shared per-tone / per-RE linear algebra (`ToneShared`), multi-detector soft-LLR extraction,
/// rate recovery, layered QC-LDPC decoding, and soft-output calibration telemetry.
///
/// Parallelism Policy:
/// - When every active detector is stateless across slots, worker threads claim slot indices
///   atomically (`next_slot`), write isolated `SlotOutcome` records, and merge in strict
///   monotone slot order (`0 .. options.slots - 1`) after joining, guaranteeing IEEE-754
///   bit-identical numerical totals and CSV line order relative to `--threads 1`.
/// - When any detector carries cross-slot adaptive state (`Method::adaptive_nkr`),
///   `effective_threads` is forced to `1` so `next_search_clip` propagates sequentially.
///
/// @param options               Validated experiment configuration.
/// @param banks                 Per-UE `CodeBank` instances (`size = U`), carrying heterogeneous MCS / lifting sizes.
/// @param results               Per-method `Statistics` accumulators (`size = options.methods.size()`).
/// @param shared_estimation_ms  Output cumulative milliseconds spent in shared pilot propagation, CSI estimation, and `--prewhiten`.
/// @param encoding_ms           Output cumulative milliseconds spent in per-UE transport-block LDPC encoding and QAM mapping.
/// @param diagnostics           Output method-independent channel power, excess-CP, NMSE, and Gaussian MAC capacity accumulators.
/// @param effective_threads_out Output actual worker thread count used (`1 .. options.threads`).
void evaluate(const Options& options, const std::vector<CodeBank>& banks, std::vector<Statistics>& results,
              double& shared_estimation_ms, double& encoding_ms, ReceiverDiagnostics& diagnostics,
              int& effective_threads_out) {
    // ------------------------------------------------------------------------
    // 1. Decoder Handle Setup, Cross-Slot State Check & Full-Frame DM-RS Cache
    // ------------------------------------------------------------------------
    std::vector<const CodeBank*> bank_pointers;
    std::vector<const CodeProfile*> profiles;
    for (const auto& bank : banks) {
        bank_pointers.push_back(&bank);
        profiles.push_back(&bank.profiles.front());
    }
    const bool need_half_decoder =
        std::find(options.methods.begin(), options.methods.end(), "Soft MMSE-PIC IDD") != options.methods.end();
    const bool has_cross_slot_state = std::any_of(
        options.methods.begin(), options.methods.end(),
        [](const std::string& name) { return selected_detector(name) == Method::adaptive_nkr; });
    const int effective_threads = has_cross_slot_state
        ? 1 : std::min(options.threads, std::max(1, options.slots));
    effective_threads_out = effective_threads;

    // Precompute the standardized QAM constellation and all slot-in-frame DM-RS pilot matrices
    // X_p in C^{(S_p * F) x U} (plus the full P_ports-column matrix when --noise unused_dmrs
    // projects received pilots onto unoccupied orthogonal Type-1 DM-RS ports u' >= U).
    const auto qam = nr_constellation(options.qm);
    std::vector<Matrix> pilot_cache;
    std::vector<Matrix> full_port_pilot_cache;
    for (int slot = 0; slot < options.allocation.slots_per_frame(); ++slot) {
        pilot_cache.push_back(nr::dmrs_pilots(options.allocation, options.users, slot));
        if (options.noise_control == "unused_dmrs") {
            full_port_pilot_cache.push_back(
                nr::dmrs_pilots(options.allocation, static_cast<std::size_t>(options.allocation.dmrs_ports()), slot));
        }
    }

    // ------------------------------------------------------------------------
    // 2. Optional Diagnostic CSV Stream Initialization & Thermal Variance Setup
    // ------------------------------------------------------------------------
    std::ofstream records, user_records;
    std::ofstream row_trace;
    std::ofstream condition_records;
    if (!options.condition_records.empty()) {
        condition_records.open(options.condition_records);
        if (!condition_records) throw std::runtime_error("Could not create channel condition log");
        // kappa_* in dB of the Gram matrix (= 20 log10 of the singular-value ratio of H);
        // lambda_*_over_m are Gram eigenvalues divided by M (unit-power columns give ~1 when orthogonal).
        condition_records << "block,tones,kappa_db_median,kappa_db_min,kappa_db_max,kappa_reg_db_median,"
                             "lambda_min_over_m_median,lambda_max_over_m_median,gaussian_bits_per_re,"
                             "mean_relative_db\n";
    }
    if (!options.row_trace.empty()) {
        row_trace.open(options.row_trace);
        if (!row_trace) throw std::runtime_error("Could not open failed-check trace");
        row_trace << "block,method,user,crc_ok,payload_errors,row,base_row,core,"
                     "transmitted,punctured,filler,untransmitted,wrong_transmitted,wrong_punctured,"
                     "wrong_filler,wrong_untransmitted\n";
    }
    if (!options.records.empty()) {
        records.open(options.records);
        if (!records) {
            throw std::runtime_error("Could not create block outcome log");
        }
        records << "block,method,user_blocks,failed_blocks,accepted_wrong_blocks,payload_bit_errors,"
                   "uncoded_bit_errors,uncoded_bits,failed_user_mask,accepted_wrong_user_mask\n";
    }
    if (!options.user_records.empty()) {
        user_records.open(options.user_records);
        if (!user_records) {
            throw std::runtime_error("Could not create per-UE outcome log");
        }
        user_records << "block,method,user,mcs,payload_bits,failed,payload_bit_errors,accepted,uncoded_bit_errors,"
                        "transport_crc_ok,codeword_parity_ok\n";
    }

    // Nominal complex AWGN variance sigma^2 = 10^(-SNR_dB / 10) against unit symbol & unit path energy.
    const double thermal = std::pow(10.0, -options.snr_db / 10.0);
    if (!(thermal > 0.0) || !std::isfinite(thermal)) {
        throw std::invalid_argument("SNR produced an invalid thermal variance");
    }

    // ------------------------------------------------------------------------
    // 3. Spatial Ray-Bank Loading & Prior Frequency-Correlation Matrix Setup
    // ------------------------------------------------------------------------
    const bool dataset = is_dataset(options.channel);
    const bool cdl = is_cdl(options.channel);
    const bool rays = dataset || cdl;
    // SpatialRayBank stores LOS in profile[0] (cdl_d, deepmimo_los) and NLOS in profile[1] (cdl_a, cdl_c, uma_nlos, deepmimo_nlos).
    const std::size_t profile = options.channel == "cdl_d" || options.channel == "deepmimo_los" ? 0 : 1;
    const int tones = 12 * options.allocation.prbs;
    const double subcarrier_spacing_hz = options.allocation.spacing_hz();
    // Baseband offset of the grant's lowest subcarrier relative to the RF carrier center.
    const double first_frequency = (12 * options.allocation.first_prb - 6 * options.allocation.carrier_prbs)
                                 * subcarrier_spacing_hz;
    SpatialRayBank dataset_bank;
    Matrix frequency_covariance;
    if (dataset) {
        std::ifstream input(options.ray_bank, std::ios::binary);
        dataset_bank = read_spatial_ray_bank(input);
        for (const auto& link : dataset_bank.profiles[options.channel == "deepmimo_los" ? 0 : 1]) {
            double first = std::numeric_limits<double>::infinity(), last = 0;
            for (const auto& path : link.paths) {
                first = std::min(first, path.delay_seconds);
                last = std::max(last, path.delay_seconds);
            }
            if (last - first > 2.00001e-6) throw std::invalid_argument("Ray support exceeds configured mu1 fixture");
        }
        diagnostics.dataset_groups = dataset_bank.groups;
    }
    if (rays) {
        diagnostics.estimator_nmse.assign(options.users, 0.0);
        // Only parametric Wiener estimators (`frequency_lmmse` and `uniform_cp`) require a
        // precomputed F x F frequency correlation matrix R_ff. `ls_linear`, `nonparametric_eb`
        // (zero-prior SBL), and `cuphy_delay_sinc` (fixed-regularizer delay-shifted sinc MMSE
        // pilot filter baseline) estimate everything directly from the current slot's pilots.
        if (options.estimator != "ls_linear" && options.estimator != "nonparametric_eb"
            && options.estimator != "cuphy_delay_sinc" && options.slots > 0) {
            const double cp = 144.0 / (2048 * subcarrier_spacing_hz);
            if (options.estimator == "uniform_cp") {
                frequency_covariance = uniform_delay_covariance(tones, subcarrier_spacing_hz, cp);
            } else if (cdl) {
                double dummy_beyond = 0.0;
                const auto seed0 = mixed_seed(options.seed, options.first_block);
                const auto bank0 = draw_cdl_slot(options, profile, mixed_seed(seed0, 1), dummy_beyond);
                frequency_covariance = calibrated_frequency_covariance(bank0, tones, subcarrier_spacing_hz);
            } else {
                frequency_covariance = calibrated_frequency_covariance(dataset_bank, tones, subcarrier_spacing_hz);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4. Shared Per-Tone / Per-RE Linear-Algebra Consumer Discovery
    // ------------------------------------------------------------------------
    // Count how many non-IRC detector arms consume the common per-tone Gram matrix H^H H,
    // the Wuebben SQRD tree factorization (Q, R, P), and the per-RE matched-filter output H^H y.
    // Whenever at least two active detectors share an operator, precomputing it once per slot
    // via `ToneShared` and `process_shared()` avoids redundant O(M U^2) and O(M U) work while
    // preserving bit-identical IEEE-754 results. (Standalone IRC method aliases build their own
    // method-specific whitened channels L_w^{-1} H and therefore bypass unwhitened sharing.)
    int gram_consumers = 0;
    int sqrd_consumers = 0;
    int matched_consumers = 0;
    for (const auto& stats : results) {
        if (is_irc_method_alias(stats.name)) continue;
        const auto method = selected_detector(stats.name);
        if (method == Method::lmmse || method == Method::expectation_propagation
            || method == Method::sumis || method == Method::lfsd
            || method == Method::cg_lmmse || method == Method::gs_lmmse
            || method == Method::oamp
            || method == Method::exact_app || method == Method::exhaustive_maxlog
            || method == Method::soft_mmse_pic || method == Method::reliability_partition
            || method == Method::coil || method == Method::coil_exact_pair
            || method == Method::ordered_mmse_sic) {
            ++gram_consumers;
        }
        if (method == Method::sts_sphere || method == Method::flexcore) {
            ++sqrd_consumers;
        }
        if (method == Method::lmmse || method == Method::expectation_propagation
            || method == Method::sumis
            || method == Method::cg_lmmse || method == Method::gs_lmmse
            || method == Method::oamp
            || method == Method::exact_app
            || method == Method::exhaustive_maxlog || method == Method::soft_mmse_pic
            || method == Method::reliability_partition || method == Method::coil
            || method == Method::coil_exact_pair) {
            ++matched_consumers;
        }
    }
    // Disable shared FP64 tone/RE precomputations whenever a reduced-precision detector
    // datapath is under test so each detector runs its exact standalone arithmetic regime.
    const bool allow_shared_fp64 = (options.detector.precision == NumericPrecision::fp64);
    const bool share_gram = allow_shared_fp64 && (gram_consumers >= 2);
    const bool share_sqrd = allow_shared_fp64 && (sqrd_consumers >= 2);
    const bool share_matched = allow_shared_fp64 && (matched_consumers >= 2);

    // ------------------------------------------------------------------------
    // 5. Thread-Isolated Per-Slot Outcome Buffer & Deterministic Ordered Merger
    // ------------------------------------------------------------------------
    // Each worker writes into `slot_outcomes[slot]` (or `slot_outcomes[0]` when single-threaded),
    // buffering formatted CSV lines in memory per slot so no mutex is ever acquired on hot I/O paths
    // and multi-threaded CSV/JSON outputs match single-threaded runs byte-for-byte.
    struct SlotOutcome {
        /// Wall-clock ms for slot pilot propagation, CSI estimation, and optional `--prewhiten`.
        double estimation_ms = 0.0;
        /// Wall-clock ms for per-UE TB-CRC/LDPC encoding and QAM constellation mapping.
        double encoding_ms = 0.0;
        /// Fraction of ray power exceeding the normal cyclic prefix on this slot (`uma_nlos`).
        double beyond_cp = 0.0;
        /// Tone-averaged perfect-CSIR Gaussian MAC sum capacity (bits / complex RE) on this slot.
        double slot_information = 0.0;
        /// Pre-normalization fading power excursion in dB for each UE (`size = U`).
        std::vector<double> relative_db;
        /// Per-UE frequency-domain channel estimation NMSE on this slot (`size = U`).
        std::vector<double> estimator_nmse;
        /// Per-detector outcomes, calibration bins, and stage latencies on this slot.
        std::vector<Statistics> method_stats;
        /// Buffered `--user-records` CSV lines for this slot across all methods and UEs.
        std::string user_csv;
        /// Buffered `--records` CSV lines for this slot across all methods.
        std::string block_csv;
        /// Buffered `--row-trace` CSV lines for unsatisfied parity checks on this slot.
        std::string trace_csv;
        /// Buffered `--condition-records` CSV line for this slot.
        std::string condition_csv;
    };

    const bool write_user_csv = user_records.is_open();
    const bool write_block_csv = records.is_open();
    const bool write_trace_csv = row_trace.is_open();
    const bool write_condition_csv = condition_records.is_open();

    std::vector<SlotOutcome> slot_outcomes(effective_threads > 1 ? options.slots : 1);
    std::atomic<int> next_slot{0};
    std::mutex error_mutex;
    std::exception_ptr worker_error = nullptr;

    // Reduce one completed slot's counters, floating-point sums, and CSV rows into campaign totals.
    const auto merge_slot_into_totals = [&](const SlotOutcome& so) {
        shared_estimation_ms += so.estimation_ms;
        encoding_ms += so.encoding_ms;
        if (cdl) {
            diagnostics.power_beyond_cp_sum += so.beyond_cp;
        }
        for (double rdb : so.relative_db) {
            diagnostics.received_power_db_sum += rdb;
            diagnostics.received_power_db_square_sum += rdb * rdb;
        }
        diagnostics.gaussian_bits_per_data_re_sum += so.slot_information;
        if (rays) {
            for (std::size_t u = 0; u < options.users; ++u) {
                diagnostics.estimator_nmse[u] += so.estimator_nmse[u];
            }
        }
        for (std::size_t m = 0; m < results.size(); ++m) {
            auto& dst = results[m];
            const auto& src = so.method_stats[m];
            dst.next_search_clip = src.next_search_clip;
            dst.fallback_data_re += src.fallback_data_re;
            dst.distance_evaluations += src.distance_evaluations;
            dst.bit_metric_loss += src.bit_metric_loss;
            dst.wrong_above_20 += src.wrong_above_20;
            dst.wrong_at_least_50 += src.wrong_at_least_50;
            dst.joint_information_bits += src.joint_information_bits;
            dst.setup_ms += src.setup_ms;
            dst.detection_ms += src.detection_ms;
            dst.recovery_decode_crc_ms += src.recovery_decode_crc_ms;
            dst.maximum_processing_ms = std::max(dst.maximum_processing_ms, src.maximum_processing_ms);
            for (std::size_t b = 0; b < dst.calibration.size(); ++b) {
                dst.calibration[b].bits += src.calibration[b].bits;
                dst.calibration[b].wrong += src.calibration[b].wrong;
                dst.calibration[b].predicted_errors += src.calibration[b].predicted_errors;
            }
            for (std::size_t u = 0; u < options.users; ++u) {
                dst.users[u].failures += src.users[u].failures;
                dst.users[u].payload_errors += src.users[u].payload_errors;
                dst.users[u].accepted_wrong += src.users[u].accepted_wrong;
                dst.users[u].uncoded_errors += src.users[u].uncoded_errors;
                dst.users[u].crc_only_failures += src.users[u].crc_only_failures;
                dst.users[u].decoder_sweeps += src.users[u].decoder_sweeps;
            }
        }
        if (write_user_csv) user_records << so.user_csv;
        if (write_block_csv) records << so.block_csv;
        if (write_trace_csv) row_trace << so.trace_csv;
        if (write_condition_csv) condition_records << so.condition_csv;
    };

    // ------------------------------------------------------------------------
    // 6. Per-Thread Worker Body: Full Slot Physical-Layer & Receiver Pipeline
    // ------------------------------------------------------------------------
    const auto worker_fn = [&]() {
        try {
            // Instantiate thread-private LDPC encoders and layered BP decoder workspaces
            // so worker threads allocate work buffers once and run completely lock-free.
            std::vector<TransportEncoder> encoders;
            encoders.reserve(banks.size());
            for (const auto& bank : banks) {
                encoders.emplace_back(bank.encoder);
            }
            UserDecoder decoder(bank_pointers, profiles, options.decoder_iterations);
            decoder.configure(options.decoder);
            std::unique_ptr<UserDecoder> half_decoder;
            if (need_half_decoder) {
                // Two-exchange Soft MMSE-PIC IDD splits the sweep budget into two equal halves;
                // early stopping is disabled on the first exchange so full soft posteriors are refined.
                half_decoder = std::make_unique<UserDecoder>(bank_pointers, profiles, options.decoder_iterations / 2);
                DecoderSettings first_exchange = options.decoder;
                first_exchange.early_stop = false;
                half_decoder->configure(first_exchange);
            }

            while (true) {
                const int slot = next_slot.fetch_add(1, std::memory_order_relaxed);
                if (slot >= options.slots) {
                    break;
                }
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (worker_error) break;
                }
                check_memory();
                SlotOutcome& so = slot_outcomes[effective_threads > 1 ? slot : 0];
                so = SlotOutcome{};
                so.relative_db.resize(options.users, 0.0);
                if (rays) so.estimator_nmse.assign(options.users, 0.0);
                so.method_stats.reserve(results.size());
                for (const auto& base : results) {
                    Statistics st{base.name, std::vector<UserCounts>(options.users)};
                    st.next_search_clip = base.next_search_clip;
                    so.method_stats.push_back(std::move(st));
                }
                std::ostringstream user_ss, block_ss, trace_ss;

                // ------------------------------------------------------------
                // Step 6a: Block Seed Derivation & Spatial Channel Synthesis
                // ------------------------------------------------------------
                // `block` uniquely identifies this slot across sharded runs (`--first-block`).
                // SplitMix64 stream tag `1` is reserved exclusively for the desired UEs' propagation channel.
                const auto block = options.first_block + slot;
                const auto seed = mixed_seed(options.seed, block);
                std::vector<Matrix> frequency_actual;
                if (rays) {
                    const SpatialRayBank* active_bank = &dataset_bank;
                    SpatialRayBank cdl_bank;
                    if (cdl) {
                        cdl_bank = draw_cdl_slot(options, profile, mixed_seed(seed, 1), so.beyond_cp);
                        active_bank = &cdl_bank;
                    }
                    // Render H[k] in C^{M x U} across all F = 12 * prbs subcarriers via either the
                    // separable Taylor-tiled UPA kernel (`tiled`/`auto` on CDL/UMa) or the direct ray sum.
                    if (cdl && options.channel_backend != "direct")
                        frequency_actual = spatial_frequency_channels_tiled(*active_bank, profile, block % active_bank->groups,
                            options.antennas, tones, first_frequency, subcarrier_spacing_hz,
                            options.ray_power == "equalized", options.radio.carrier_hz);
                    else
                        frequency_actual = spatial_frequency_channels(*active_bank, profile, block % active_bank->groups,
                            options.antennas, tones, first_frequency, subcarrier_spacing_hz,
                            options.ray_power == "equalized", 0, cdl ? options.radio.carrier_hz : 0.0);
                    // Apply optional per-UE near-far power imbalance (--ue-power-db) and asynchronous
                    // excess arrival delay phase ramp exp(-j 2*pi f_k tau_u) (--timing-offset-ns).
                    if (!options.power_db.empty() || !options.timing_ns.empty()) {
                        for (std::size_t k = 0; k < frequency_actual.size(); ++k) {
                            const double frequency = first_frequency + k * subcarrier_spacing_hz;
                            for (std::size_t u = 0; u < options.users; ++u) {
                                const double amplitude = options.power_db.empty() ? 1.0 : std::pow(10.0, options.power_db[u] / 20);
                                const double delay = options.timing_ns.empty() ? 0.0 : options.timing_ns[u] * 1e-9;
                                const auto gain = std::polar(amplitude, -2 * 3.14159265358979323846 * frequency * delay);
                                for (std::size_t m = 0; m < options.antennas; ++m) frequency_actual[k](m, u) *= gain;
                            }
                        }
                    }
                } else {
                    frequency_actual.push_back(channel_realization(options, mixed_seed(seed, 1)));
                }

                // ------------------------------------------------------------
                // Step 6b: Per-UE Realized Power Audit, `received` vs `average`
                //          SNR Normalization & Perfect-CSIR MAC Capacity
                // ------------------------------------------------------------
                // Measure each UE's realized slot-averaged spatial-frequency channel power
                // P_{u,slot} = (1 / (|F| * M)) * sum_{k,m} |H[k](m, u)|^2 and record its dB excursion
                // relative to target power. Under `--snr-reference received`, rescale H[k](:, u) by
                // sqrt(P_{u,target} / P_{u,slot}) so every UE experiences the exact nominal SNR on every slot;
                // under `--snr-reference average`, leave natural slot-to-slot multipath fading intact.
                const auto antennas = options.antennas;
                for (std::size_t u = 0; u < options.users; ++u) {
                    const double target = options.power_db.empty() ? 1.0 : std::pow(10.0, options.power_db[u] / 10);
                    double power = 0.0;
                    for (const auto& channel : frequency_actual)
                        for (std::size_t m = 0; m < antennas; ++m) power += std::norm(channel(m, u));
                    power /= static_cast<double>(frequency_actual.size() * antennas);
                    if (!(power > 0.0) || !std::isfinite(power))
                        throw std::runtime_error("Slot produced no received power for a UE");
                    so.relative_db[u] = 10.0 * std::log10(power / target);
                    if (options.snr_reference == "received") {
                        const double amplitude = std::sqrt(target / power);
                        for (auto& channel : frequency_actual)
                            for (std::size_t m = 0; m < antennas; ++m) channel(m, u) *= amplitude;
                    }
                }
                const double prior_scale = 1.0;
                double slot_information = 0.0;
                for (const auto& channel : frequency_actual)
                    slot_information += nr::gaussian_mac_bits_per_re(channel, thermal);
                so.slot_information = slot_information / frequency_actual.size();

                // Optional per-slot conditioning audit of the true physical channel H[k]
                // after `received`/`average` power normalization and prior to pilot estimation or
                // external interference (Monograph Section 8.7). Across all allocated grant tones k,
                // records:
                //   - unregularized Gram condition number kappa(H^H H) = lambda_max / lambda_min [dB],
                //   - thermal-regularized condition number kappa(H^H H + sigma_0^2 I_U) [dB], and
                //   - array-normalized extreme eigenvalues lambda_min / M and lambda_max / M.
                if (write_condition_csv) {
                    std::vector<double> kappa_db;
                    std::vector<double> kappa_reg_db;
                    std::vector<double> low;
                    std::vector<double> high;
                    kappa_db.reserve(frequency_actual.size());
                    kappa_reg_db.reserve(frequency_actual.size());
                    low.reserve(frequency_actual.size());
                    high.reserve(frequency_actual.size());
                    for (const auto& channel : frequency_actual) {
                        const auto lambda = gram_eigenvalues(channel);
                        const double lo = lambda.front() / static_cast<double>(antennas);
                        const double hi = lambda.back() / static_cast<double>(antennas);
                        kappa_db.push_back(lo > 0.0 ? 10.0 * std::log10(hi / lo) : 999.0);
                        kappa_reg_db.push_back(10.0 * std::log10((lambda.back() + thermal) / (lambda.front() + thermal)));
                        low.push_back(lo);
                        high.push_back(hi);
                    }
                    double mean_relative = 0.0;
                    for (double value : so.relative_db) {
                        mean_relative += value / static_cast<double>(so.relative_db.size());
                    }
                    std::ostringstream row;
                    row << std::setprecision(8) << block << ',' << frequency_actual.size() << ','
                        << median_of(kappa_db) << ',' << *std::min_element(kappa_db.begin(), kappa_db.end()) << ','
                        << *std::max_element(kappa_db.begin(), kappa_db.end()) << ',' << median_of(kappa_reg_db) << ','
                        << median_of(low) << ',' << median_of(high) << ',' << so.slot_information << ','
                        << mean_relative << '\n';
                    so.condition_csv = row.str();
                }
                if (options.channel_only) {
                    // Single-threaded mode reuses `slot_outcomes[0]` and merges immediately;
                    // multi-threaded mode stores into `slot_outcomes[slot]` and merges deterministically post-join.
                    if (effective_threads == 1) {
                        merge_slot_into_totals(so);
                    }
                    continue;
                }

                // ------------------------------------------------------------
                // Step 6c: Co-Channel External Interferer Channel Synthesis &
                //          Random / Coherent Pilot-Contaminating Injection
                // ------------------------------------------------------------
                // SplitMix64 tag `50` draws an independent U_int-column interferer channel tensor
                // (or shifts dataset group by +17 modulo dataset_groups), normalized to
                // `interferer_power_db` under the active `snr_reference` convention.
                // On DM-RS symbols (`is_pilot == true`, stream tag `60`):
                // - `"random"` transmits uncoordinated unit-energy QPSK symbols, producing spatially
                //   colored interference without biasing the pilot matched filter in expectation;
                // - `"coherent"` transmits the scheduled Type-1 DM-RS columns `pilots(re, j % U)`,
                //   creating subspace-aligned inter-cell pilot contamination (Monograph Section 3.4.4).
                const auto& pilots = pilot_cache[block % pilot_cache.size()];
                std::vector<Matrix> interferer_channels;
                const double interferer_power_linear = options.external_interferers > 0
                    ? std::pow(10.0, options.interferer_power_db / 10.0) : 0.0;
                if (options.external_interferers > 0) {
                    if (cdl) {
                        Options intf_opts = options;
                        intf_opts.users = options.external_interferers;
                        intf_opts.power_db.clear();
                        intf_opts.timing_ns.clear();
                        double dummy_beyond = 0.0;
                        const auto intf_bank = draw_cdl_slot(intf_opts, profile, mixed_seed(seed, 50), dummy_beyond);
                        interferer_channels = (options.channel_backend != "direct")
                            ? spatial_frequency_channels_tiled(intf_bank, profile, 0, options.antennas, tones,
                                first_frequency, subcarrier_spacing_hz, true, options.radio.carrier_hz)
                            : spatial_frequency_channels(intf_bank, profile, 0, options.antennas, tones,
                                first_frequency, subcarrier_spacing_hz, true, 0, options.radio.carrier_hz);
                    } else if (dataset) {
                        const std::size_t igroup = (block + 17) % dataset_bank.groups;
                        auto full_intf = spatial_frequency_channels(dataset_bank, profile, igroup,
                            options.antennas, tones, first_frequency, subcarrier_spacing_hz, true);
                        interferer_channels.assign(tones, Matrix(options.antennas, options.external_interferers));
                        for (std::size_t k = 0; k < static_cast<std::size_t>(tones); ++k)
                            for (std::size_t m = 0; m < options.antennas; ++m)
                                for (std::size_t j = 0; j < options.external_interferers; ++j)
                                    interferer_channels[k](m, j) = full_intf[k](m, j % full_intf[k].columns);
                    } else {
                        Options intf_opts = options;
                        intf_opts.users = options.external_interferers;
                        interferer_channels.push_back(channel_realization(intf_opts, mixed_seed(seed, 50)));
                    }
                    for (std::size_t j = 0; j < options.external_interferers; ++j) {
                        double pwr = 0.0;
                        for (const auto& ch_j : interferer_channels)
                            for (std::size_t m = 0; m < options.antennas; ++m) pwr += std::norm(ch_j(m, j));
                        pwr /= static_cast<double>(interferer_channels.size() * options.antennas);
                        if (options.snr_reference == "received" && pwr > 0.0) {
                            const double amp = std::sqrt(interferer_power_linear / pwr);
                            for (auto& ch_j : interferer_channels)
                                for (std::size_t m = 0; m < options.antennas; ++m) ch_j(m, j) *= amp;
                        } else {
                            const double amp = std::sqrt(interferer_power_linear);
                            for (auto& ch_j : interferer_channels)
                                for (std::size_t m = 0; m < options.antennas; ++m) ch_j(m, j) *= amp;
                        }
                    }
                }
                const auto inject_external_interference = [&](Matrix& obs, std::uint64_t stream_tag, bool is_pilot) {
                    if (interferer_channels.empty() || obs.rows == 0) return;
                    GaussianStream intf_rng(mixed_seed(seed, stream_tag));
                    std::vector<Complex> x_intf(options.external_interferers);
                    for (std::size_t re = 0; re < obs.rows; ++re) {
                        const Matrix& h_i = interferer_channels[re % interferer_channels.size()];
                        if (is_pilot && options.interferer_pilot_mode == "coherent") {
                            for (std::size_t j = 0; j < options.external_interferers; ++j) {
                                x_intf[j] = pilots(re, j % pilots.columns);
                            }
                        } else {
                            for (std::size_t j = 0; j < options.external_interferers; ++j) {
                                const double re_s = intf_rng.normal(intf_rng.random) >= 0.0 ? 1.0 : -1.0;
                                const double im_s = intf_rng.normal(intf_rng.random) >= 0.0 ? 1.0 : -1.0;
                                x_intf[j] = Complex{re_s, im_s} / std::sqrt(2.0);
                            }
                        }
                        for (std::size_t m = 0; m < options.antennas; ++m) {
                            Complex sum{};
                            for (std::size_t j = 0; j < options.external_interferers; ++j)
                                sum += h_i(m, j) * x_intf[j];
                            obs(re, m) += sum;
                        }
                    }
                };

                // ------------------------------------------------------------
                // Step 6d: DM-RS Pilot Propagation, Scalar Noise Sensing &
                //          Pilot-Only Channel Estimation (Monograph Section 3)
                // ------------------------------------------------------------
                // SplitMix64 tag `2` draws pilot AWGN; tag `60` injects co-channel pilot interference.
                // Scalar noise variance sensing (`modeled_noise` / `slot_modeled_noise`) governs
                // regularizer strength in SBL (`nonparametric_eb`) and MMSE (`frequency_lmmse`, `uniform_cp`):
                // - `"estimated"` (tag `5`): quiet out-of-grant guard REs seeing clean `thermal` variance.
                //   Under in-band directional interference, passing clean thermal variance to SBL causes
                //   Type-II ML to misinterpret unmodeled interference energy as spurious multipath delay taps!
                // - `"unused_dmrs"`: projects `pilot_observations` onto spare orthogonal Type-1 DM-RS ports
                //   (`U .. P_ports - 1`), directly sensing true in-band thermal + random-interferer variance
                //   on the pilot grid itself and restoring SBL / Wiener regularization accuracy.
                // - `"guard_interfered"`: guard REs exposed to the same total interference power `thermal + U_int * P_int`.
                // - `"dmrs_residual"`: differences the two DM-RS OFDM symbols when all active ports share `[+1, +1]` TD-OCC (`U <= 4`).
                const auto estimation_start = Clock::now();
                auto pilot_observations = propagate_slot(pilots, frequency_actual, thermal,
                                                         mixed_seed(seed, 2), options.validation);
                inject_external_interference(pilot_observations, 60, true);
                std::vector<Matrix> detected_channels;
                std::vector<double> detected_noise;
                double slot_modeled_noise = thermal;
                double pilot_energy = 0.0;
                for (std::size_t re = 0; re < pilots.rows; ++re) {
                    pilot_energy += std::norm(pilots(re, 0));
                }
                if (rays) {
                    const double guard_var = options.noise_control == "guard_interfered"
                        ? (thermal + static_cast<double>(options.external_interferers) * interferer_power_linear)
                        : thermal;
                    const double measured_noise = options.noise_control == "dmrs_residual"
                        ? repeated_dmrs_noise(pilots, pilot_observations)
                        : options.noise_control == "unused_dmrs"
                        ? unused_dmrs_port_noise(full_port_pilot_cache[block % full_port_pilot_cache.size()],
                                                 options.users, pilot_observations)
                        : guard_noise_estimate(options.antennas, guard_var, mixed_seed(seed, 5));
                    const double modeled_noise = options.noise_control == "perfect" ? guard_var : measured_noise;
                    slot_modeled_noise = modeled_noise;

                    // Under `--ray-power common` (unequalized path loss), estimate each UE's long-term
                    // macro power prior from bias-corrected antenna-averaged flat pilot energy.
                    std::vector<double> prior_power(options.users, prior_scale);
                    if (options.ray_power == "common") {
                        const auto preliminary = nr::estimate_flat_channel(pilots, pilot_observations);
                        for (std::size_t user = 0; user < options.users; ++user) {
                            double energy = 0;
                            for (std::size_t antenna = 0; antenna < options.antennas; ++antenna)
                                energy += std::norm(preliminary.channel(antenna, user)) / options.antennas;
                            prior_power[user] = std::max(1e-6, energy - modeled_noise / pilot_energy);
                        }
                    }

                    // Dispatch the configured frequency-selective DM-RS channel estimator across all F tones.
                    auto estimate = options.estimator == "ls_linear"
                        ? interpolate_dmrs_ls(pilots, pilot_observations, modeled_noise)
                        : options.estimator == "nonparametric_eb"
                        ? estimate_nonparametric_eb_channel(pilots, pilot_observations, tones,
                                                            subcarrier_spacing_hz, modeled_noise, prior_power)
                        : options.estimator == "cuphy_delay_sinc"
                        ? estimate_cuphy_delay_sinc_channel(pilots, pilot_observations, tones,
                                                            subcarrier_spacing_hz, prior_power, 1.0e-3)
                        : estimate_frequency_channel(pilots, pilot_observations, frequency_covariance, modeled_noise, prior_power);
                    detected_noise = options.csi == "perfect" ? std::vector<double>(frequency_actual.size(), modeled_noise)
                                                              : std::move(estimate.effective_noise);
                    for (std::size_t user = 0; user < options.users; ++user) {
                        double error = 0, energy = 0;
                        for (std::size_t frequency = 0; frequency < frequency_actual.size(); ++frequency)
                            for (std::size_t antenna = 0; antenna < options.antennas; ++antenna) {
                                error += std::norm(estimate.channel[frequency](antenna, user) - frequency_actual[frequency](antenna, user));
                                energy += std::norm(frequency_actual[frequency](antenna, user));
                            }
                        so.estimator_nmse[user] = error / std::max(1e-30, energy);
                    }
                    if (options.csi == "estimated")
                        detected_channels = std::move(estimate.channel);
                } else {
                    // Flat-fading slot estimation: multi-port Cholesky LS + optional i.i.d. Rayleigh shrinkage.
                    const auto estimated = nr::estimate_flat_channel(pilots, pilot_observations);
                    const double modeled_thermal = options.noise_control == "perfect" ? thermal : estimated.thermal_variance;
                    slot_modeled_noise = modeled_thermal;
                    Matrix detected = options.csi == "perfect" ? frequency_actual.front() : estimated.channel;
                    double variance = modeled_thermal;
                    if (options.csi == "estimated") {
                        if (options.estimator == "iid_lmmse") {
                            const auto posterior = condition_iid_pilots(estimated.channel, prior_scale, modeled_thermal, pilot_energy);
                            detected = posterior.mean;
                            variance = posterior.effective_data_noise;
                        } else {
                            variance *= 1.0 + options.users / pilot_energy;
                        }
                    }
                    detected_channels.push_back(std::move(detected));
                    detected_noise.push_back(variance);
                }
                so.estimation_ms = elapsed(estimation_start);

                // ------------------------------------------------------------
                // Step 6e: Per-UE Transport Encoding, QAM Mapping & Data Slot Propagation
                // ------------------------------------------------------------
                // Dedicated per-UE SplitMix64 streams (`100 + user` for coded TB payloads and
                // `200 + user` for uncoded diagnostic bits) keep user `u`'s payload invariant
                // if another user's MCS changes or if `--transport-only` disables `measure_uncoded`.
                // SplitMix64 tags `3` & `61` drive coded-data AWGN & external interference;
                // tags `4` & `62` drive uncoded-diagnostic AWGN & external interference.
                const auto encoding_start = Clock::now();
                std::vector<EncodedUser> users, uncoded;
                for (std::size_t user = 0; user < options.users; ++user) {
                    std::mt19937_64 payload(mixed_seed(seed, 100 + user));
                    users.push_back(encode_user(banks[user], banks[user].profiles.front(), encoders[user], payload));
                    if (!options.measure_uncoded) continue;
                    EncodedUser raw = users.back();
                    std::mt19937_64 random_bits(mixed_seed(seed, 200 + user));
                    for (auto& bit : raw.transmitted_bits) {
                        bit = random_bits() & 1U;
                    }
                    uncoded.push_back(std::move(raw));
                }
                const auto symbols = data_symbols(users, qam);
                const auto raw_symbols = options.measure_uncoded ? data_symbols(uncoded, qam) : Matrix{};
                so.encoding_ms = elapsed(encoding_start);

                auto received = propagate_slot(symbols, frequency_actual, thermal, mixed_seed(seed, 3), options.validation);
                inject_external_interference(received, 61, false);
                auto raw_received = options.measure_uncoded
                    ? propagate_slot(raw_symbols, frequency_actual, thermal, mixed_seed(seed, 4), options.validation)
                    : Matrix{};
                if (options.measure_uncoded) inject_external_interference(raw_received, 62, false);
                const auto& raw_receiver_channels = rays && options.csi == "perfect" ? frequency_actual : detected_channels;

                // ------------------------------------------------------------
                // Step 6f: Spatial Interference-Plus-Noise Covariance Estimation &
                //          Universal Cholesky Pre-Whitening (Monograph Section 3.4)
                // ------------------------------------------------------------
                // Given an M x M shrunk spatial covariance estimate R_shrunk = L_w L_w^H on each
                // 12-subcarrier PRB (or across the full grant for `subspace_ryy`), applying
                // L_w^{-1} to both y and H_hat transforms colored interference + thermal noise
                // into an approximately white unit-covariance floor I_M.
                //
                // Post-Whitening CSI-MSE Calibration (`tone_noise_scale[f]` when `spec.add_csi_mse` is true):
                // `noise_vec[f]` holds the pilot estimator's scalar effective noise variance
                // sigma^2_eff[f] = sigma^2_modeled + sum_u MSE_u[f]. After L_w^{-1} normalizes the
                // spatial interference-plus-noise floor to unit diagonal, two distinct dimensionless
                // inflation ratios arise depending on the covariance estimator:
                // 1. Pilot-residual `OAS+MSE` / `RBLW+MSE` (`IrcCovarianceSource::dmrs_residual`):
                //    computes kappa_cal[f] = max(1.0, noise_vec[f] / mean_diag), where `mean_diag`
                //    is (1/M) tr(R_shrunk). When `noise_vec[f]` comes from quiet guards (seeing only
                //    clean thermal noise + thermal CSI MSE) while `mean_diag` includes strong in-band
                //    interference, `noise_vec[f] / mean_diag <= 1` cleanly clamps to 1.0 without
                //    over-inflating post-whitening noise; at low SNR or without external interference,
                //    `mean_diag ~ sigma^2_modeled` and kappa_cal[f] restores the exact pilot MSE boost.
                // 2. Data-domain estimators (`SigCov-Sub+MSE`, `Subspace-Ryy+MSE`, and the two
                //    refinement passes of `DD-Data+MSE`): compute
                //    gamma_CSI[f] = max(1.0, noise_vec[f] / slot_modeled_noise)
                //                 = 1 + (sum_u MSE_u[f]) / slot_modeled_noise,
                //    scaling the whitened unit noise floor by the relative frequency-dependent pilot
                //    estimation error ratio (which peaks at grant-edge subcarriers).
                struct ToneWhitenerSet {
                    std::vector<SpatialNoiseCovariance> prb_covs;
                    std::size_t prb_width = 1;
                    std::vector<double> tone_noise_scale;
                    std::vector<Matrix> effective_channels;
                };

                const auto build_tone_whiteners = [&](const IrcAliasSpec& spec,
                                                      const std::vector<Matrix>& ch_vec,
                                                      const std::vector<double>& noise_vec,
                                                      const Matrix& data_obs) {
                    ToneWhitenerSet ws;
                    const std::size_t k_count = ch_vec.size();
                    ws.prb_width = (k_count >= 12 && k_count % 12 == 0) ? 12 : k_count;
                    const std::size_t n_prbs = k_count / ws.prb_width;

                    // Mode E2 (`subspace_ryy`): slot-wide blind eigenspace pilot decontamination
                    // (projecting H_hat[f] onto the top-U signal eigenvectors of R_yy) paired with
                    // OAS shrinkage on the orthogonal noise-plus-interference complement.
                    if (spec.source == IrcCovarianceSource::subspace_ryy) {
                        auto sub = decontaminate_signal_subspace_and_covariance(data_obs, ch_vec, spec.shrinkage);
                        ws.prb_width = k_count;
                        ws.prb_covs.push_back(std::move(sub.noise_covariance));
                        ws.effective_channels = std::move(sub.decontaminated_channels);
                        ws.tone_noise_scale.assign(k_count, 1.0);
                        if (spec.add_csi_mse) {
                            const double denom = std::max(1.0e-15, slot_modeled_noise);
                            for (std::size_t f = 0; f < k_count; ++f) {
                                ws.tone_noise_scale[f] = std::max(1.0, noise_vec[f] / denom);
                            }
                        }
                        return ws;
                    }

                    // Mode E1 (`sigcov_sub`): per-PRB PSD-projected signal-covariance subtraction
                    // P_+(R_yy,p - (1/|F_p|) sum_{f in F_p} H_hat[f] H_hat[f]^H) across T_d data REs.
                    ws.prb_covs.reserve(n_prbs);
                    if (spec.source == IrcCovarianceSource::sigcov_sub) {
                        for (std::size_t p = 0; p < n_prbs; ++p) {
                            ws.prb_covs.push_back(estimate_sigcov_sub_noise_covariance(
                                data_obs, ch_vec, p * ws.prb_width, (p + 1) * ws.prb_width, spec.shrinkage));
                        }
                        ws.tone_noise_scale.assign(k_count, 1.0);
                        if (spec.add_csi_mse) {
                            const double denom = std::max(1.0e-15, slot_modeled_noise);
                            for (std::size_t f = 0; f < k_count; ++f) {
                                ws.tone_noise_scale[f] = std::max(1.0, noise_vec[f] / denom);
                            }
                        }
                        return ws;
                    }

                    // Mode E3 (`dd_data`): bootstrap from pilot-residual OAS + kappa_cal[f], then run
                    // two soft decision-directed data-residual refinement passes with posterior QAM
                    // variance correction and gamma_CSI[f] post-whitening noise scaling.
                    if (spec.source == IrcCovarianceSource::dd_data) {
                        std::vector<double> stage_scale(k_count, 1.0);
                        std::vector<SpatialNoiseCovariance> stage_covs;
                        stage_covs.reserve(n_prbs);
                        for (std::size_t p = 0; p < n_prbs; ++p) {
                            stage_covs.push_back(estimate_spatial_noise_covariance(
                                pilots, pilot_observations, ch_vec,
                                p * ws.prb_width, (p + 1) * ws.prb_width, spec.shrinkage));
                        }
                        for (std::size_t f = 0; f < k_count; ++f) {
                            const double md = std::max(1.0e-15, stage_covs[f / ws.prb_width].mean_diagonal);
                            stage_scale[f] = std::max(1.0, noise_vec[f] / md);
                        }
                        const double denom = std::max(1.0e-15, slot_modeled_noise);
                        for (int dd_pass = 0; dd_pass < 2; ++dd_pass) {
                            std::vector<SpatialNoiseCovariance> next_covs;
                            next_covs.reserve(n_prbs);
                            for (std::size_t p = 0; p < n_prbs; ++p) {
                                next_covs.push_back(estimate_dd_data_noise_covariance(
                                    data_obs, ch_vec, stage_covs[p], stage_scale, qam,
                                    p * ws.prb_width, (p + 1) * ws.prb_width, spec.shrinkage));
                            }
                            stage_covs = std::move(next_covs);
                            for (std::size_t f = 0; f < k_count; ++f) {
                                stage_scale[f] = std::max(1.0, noise_vec[f] / denom);
                            }
                        }
                        ws.prb_covs = std::move(stage_covs);
                        ws.tone_noise_scale.assign(k_count, 1.0);
                        if (spec.add_csi_mse) {
                            ws.tone_noise_scale = std::move(stage_scale);
                        }
                        return ws;
                    }

                    // Modes N3--N6 (`dmrs_residual`): single-pass per-PRB DM-RS pilot residual covariance
                    // with diagonal, unshrunk, RBLW, or OAS regularization + optional kappa_cal[f] scaling.
                    for (std::size_t p = 0; p < n_prbs; ++p) {
                        ws.prb_covs.push_back(estimate_spatial_noise_covariance(
                            pilots, pilot_observations, ch_vec,
                            p * ws.prb_width, (p + 1) * ws.prb_width, spec.shrinkage));
                    }
                    ws.tone_noise_scale.assign(k_count, 1.0);
                    if (spec.add_csi_mse) {
                        for (std::size_t f = 0; f < k_count; ++f) {
                            const double mean_diag = std::max(1.0e-15, ws.prb_covs[f / ws.prb_width].mean_diagonal);
                            ws.tone_noise_scale[f] = std::max(1.0, noise_vec[f] / mean_diag);
                        }
                    }
                    return ws;
                };

                // When universal `--prewhiten` is active, whiten all tones' channel estimates and all
                // coded/uncoded received data vectors once in-place (accounted in `so.estimation_ms`)
                // so every downstream linear, Bayesian, or tree-search detector automatically inherits
                // spatial interference suppression!
                std::vector<Matrix> prewhitened_channels;
                const auto prewhiten_spec = parse_irc_mode_token(options.prewhiten);
                if (prewhiten_spec.active) {
                    const auto pre_start = Clock::now();
                    const auto ws = build_tone_whiteners(prewhiten_spec, raw_receiver_channels, detected_noise, received);
                    const auto& base_ch = ws.effective_channels.empty() ? raw_receiver_channels : ws.effective_channels;
                    prewhitened_channels.resize(base_ch.size());
                    for (std::size_t f = 0; f < base_ch.size(); ++f) {
                        const auto& l_prb = ws.prb_covs[f / ws.prb_width].cholesky_lower;
                        prewhitened_channels[f] = whiten_channel_matrix(l_prb, base_ch[f]);
                        detected_noise[f] = ws.tone_noise_scale[f];
                    }
                    std::vector<Complex> tmp_row(options.antennas);
                    const std::size_t k_count = raw_receiver_channels.size();
                    for (std::size_t re = 0; re < received.rows; ++re) {
                        const auto& l_prb = ws.prb_covs[(re % k_count) / ws.prb_width].cholesky_lower;
                        std::copy_n(received.values.begin() + re * received.columns, options.antennas, tmp_row.begin());
                        const auto w_row = whiten_observation_vector(l_prb, tmp_row);
                        std::copy_n(w_row.begin(), options.antennas, received.values.begin() + re * received.columns);
                    }
                    for (std::size_t re = 0; re < raw_received.rows; ++re) {
                        const auto& l_prb = ws.prb_covs[(re % k_count) / ws.prb_width].cholesky_lower;
                        std::copy_n(raw_received.values.begin() + re * raw_received.columns, options.antennas, tmp_row.begin());
                        const auto w_row = whiten_observation_vector(l_prb, tmp_row);
                        std::copy_n(w_row.begin(), options.antennas, raw_received.values.begin() + re * raw_received.columns);
                    }
                    so.estimation_ms += elapsed(pre_start);
                }
                const auto& receiver_channels = prewhiten_spec.active ? prewhitened_channels : raw_receiver_channels;

                // ------------------------------------------------------------
                // Step 6g: Shared Per-Tone Factorizations (`ToneShared`: H^H H & SQRD)
                //          and Per-RE Projections (H^H y & Q^H y)
                // ------------------------------------------------------------
                std::vector<ToneShared> shared_tones;
                if (share_gram || share_sqrd) {
                    shared_tones.reserve(receiver_channels.size());
                    for (const auto& tone_channel : receiver_channels) {
                        shared_tones.push_back(prepare_tone_shared(tone_channel, share_gram, share_sqrd));
                    }
                }

                // Unpack contiguous row-major received data REs into per-RE M-vectors once for all methods.
                std::vector<std::vector<Complex>> received_rows(
                    received.rows, std::vector<Complex>(options.antennas));
                for (std::size_t re = 0; re < received.rows; ++re) {
                    std::copy_n(received.values.begin() + re * received.columns,
                                received.columns, received_rows[re].begin());
                }

                std::vector<std::vector<Complex>> shared_matched_re;
                std::vector<std::vector<Complex>> shared_sqrd_re;
                if (share_matched) {
                    shared_matched_re.resize(received.rows);
                    for (std::size_t re = 0; re < received.rows; ++re) {
                        shared_matched_re[re] = matched_filter(
                            receiver_channels[re % receiver_channels.size()], received_rows[re]);
                    }
                }
                if (share_sqrd) {
                    shared_sqrd_re.resize(received.rows);
                    for (std::size_t re = 0; re < received.rows; ++re) {
                        shared_sqrd_re[re] = project_shared_sqrd(
                            shared_tones[re % shared_tones.size()], received_rows[re]);
                    }
                }

                // ------------------------------------------------------------
                // Step 6h: Per-Method MIMO Detection, IDD/QC-LDPC Decoding &
                //          Uncoded / Calibration Telemetry (Monograph Sections 4--7)
                // ------------------------------------------------------------
                for (auto& stats : so.method_stats) {
                    // 1. Per-tone Detector setup (Cholesky / QR / subspace precomputation).
                    const auto setup_start = Clock::now();
                    std::vector<Detector> detectors;
                    detectors.reserve(receiver_channels.size());
                    const auto irc_spec = parse_irc_mode_token(stats.name);
                    ToneWhitenerSet irc_ws;
                    const auto method = selected_detector(stats.name);
                    auto settings = options.detector;
                    settings.skip_uncoded_copy = !options.measure_uncoded && stats.name != "COIL marginal";
                    const bool adaptive = method == Method::adaptive_nkr;
                    if (adaptive) settings.search_llr_clip = stats.next_search_clip;
                    if (irc_spec.active) {
                        irc_ws = build_tone_whiteners(irc_spec, receiver_channels, detected_noise, received);
                        const auto& base_ch = irc_ws.effective_channels.empty() ? receiver_channels : irc_ws.effective_channels;
                        for (std::size_t frequency = 0; frequency < base_ch.size(); ++frequency) {
                            const auto& l_prb = irc_ws.prb_covs[frequency / irc_ws.prb_width].cholesky_lower;
                            detectors.emplace_back(
                                Method::lmmse,
                                whiten_channel_matrix(l_prb, base_ch[frequency]),
                                irc_ws.tone_noise_scale[frequency], qam, settings, nullptr);
                        }
                    } else {
                        for (std::size_t frequency = 0; frequency < receiver_channels.size(); ++frequency)
                            detectors.emplace_back(method, receiver_channels[frequency],
                                                   detected_noise[frequency], qam, settings,
                                                   shared_tones.empty() ? nullptr : &shared_tones[frequency]);
                    }
                    const double setup_ms = elapsed(setup_start);

                    // 2. Per-RE soft-LLR extraction across all scheduled PUSCH data resource elements.
                    //    - Standalone IRC aliases (`irc_spec.active`) whiten each RE's received vector y
                    //      on the fly via L_w^{-1} y using the PRB's lower-triangular Cholesky factor.
                    //    - Standard single-pass / iterative detectors (`!known_feedback`) call `process_shared()`,
                    //      reusing precomputed H^H y (`shared_matched_re`) and/or Q^H y (`shared_sqrd_re`)
                    //      when >= 2 detectors in `--methods` share those projections.
                    //    - `"SIC known feedback"` calls `diagnose_sic_feedback()` with ground-truth interference
                    //      cancellation to separate SIC error-propagation loss from per-layer linear filtering loss.
                    const auto detection_start = Clock::now();
                    std::vector<Detection> observations;
                    observations.reserve(received.rows);
                    std::vector<Complex> vector(options.antennas);
                    const bool known_feedback = stats.name == known_feedback_name;
                    std::vector<Complex> feedback(known_feedback ? options.users : 0);
                    const std::size_t k_count = receiver_channels.size();
                    const auto detect_re = [&](std::size_t re, const Matrix& samples, const Matrix& transmitted) {
                        std::copy_n(samples.values.begin() + re * samples.columns, samples.columns, vector.begin());
                        const auto& detector = detectors[re % detectors.size()];
                        if (irc_spec.active) {
                            const auto& l_prb = irc_ws.prb_covs[(re % k_count) / irc_ws.prb_width].cholesky_lower;
                            return detector.process(whiten_observation_vector(l_prb, vector));
                        }
                        if (!known_feedback)
                            return detector.process(vector);
                        std::copy_n(transmitted.values.begin() + re * options.users, options.users, feedback.begin());
                        return detector.diagnose_sic_feedback(vector, feedback);
                    };
                    for (std::size_t re = 0; re < received.rows; ++re) {
                        if (irc_spec.active) {
                            const auto& detector = detectors[re % detectors.size()];
                            const auto& l_prb = irc_ws.prb_covs[(re % k_count) / irc_ws.prb_width].cholesky_lower;
                            observations.push_back(detector.process(
                                whiten_observation_vector(l_prb, received_rows[re])));
                        } else if (!known_feedback) {
                            const auto& detector = detectors[re % detectors.size()];
                            observations.push_back(detector.process_shared(
                                received_rows[re],
                                share_matched ? &shared_matched_re[re] : nullptr,
                                share_sqrd ? &shared_sqrd_re[re] : nullptr));
                        } else {
                            observations.push_back(detect_re(re, received, symbols));
                        }
                        auto& observation = observations.back();
                        // `"COIL marginal"` ablates COIL's pairwise bit-coupling edges before LDPC decoding,
                        // isolating how much gain comes from joint factor-graph edges vs unary marginal beliefs.
                        if (stats.name == "COIL marginal") {
                            observation.llrs = observation.uncoded_llrs;
                            observation.pair_endpoints.clear();
                            observation.pair_couplings.clear();
                        }
                        // Apply optional uniform post-detector temperature/scale factor `--llr-scale`.
                        if (options.llr_scale != 1.0) {
                            for (auto& llr : observation.llrs) llr *= options.llr_scale;
                            for (auto& coupling : observation.pair_couplings) coupling *= options.llr_scale;
                        }
                        stats.fallback_data_re += observations.back().used_fallback;
                        stats.distance_evaluations += observations.back().distance_evaluations;
                    }
                    const double detection_ms = elapsed(detection_start);

                    // 3. Rate recovery, optional two-exchange IDD feedback, layered QC-LDPC decoding & TB-CRC check.
                    const auto decoder_start = Clock::now();
                    auto& final_decoder = method == Method::soft_mmse_pic ? *half_decoder : decoder;
                    if (method == Method::soft_mmse_pic) {
                        // First turbo exchange:
                        //   a) Run `decoder_iterations / 2` layered LDPC sweeps without early stopping.
                        //   b) For every coded bit j = Q_m * re + b of UE u, retrieve its total a-posteriori belief
                        //      at mother-codeword index `prof.mapping[j]` and undo Gold scrambling via
                        //      `sign = (1 - 2 * scramble[j])` in {+1, -1}.
                        //   c) Subtract the clamped first-pass intrinsic detector LLR `own` so only genuine
                        //      parity-check extrinsic information `incoming` is fed back into Soft MMSE-PIC,
                        //      preventing positive-feedback self-reinforcement loops.
                        half_decoder->decode(users, observations, false, options.acceptance, options.decoder_clip);
                        const auto& posteriors = half_decoder->final_beliefs();
                        const std::size_t qm_sz = options.qm;
                        std::vector<double> incoming(qm_sz * options.users);
                        for (std::size_t re = 0; re < received.rows; ++re) {
                            std::size_t offset = 0;
                            for (std::size_t u = 0; u < options.users; ++u) {
                                const auto& prof = *profiles[u];
                                for (std::size_t b = 0; b < qm_sz; ++b) {
                                    const auto j = qm_sz * re + b, local = qm_sz * u + b;
                                    const double sign = prof.scramble[j] ? -1.0 : 1.0;
                                    const double own = std::clamp(observations[re].llrs[local], -options.decoder_clip, options.decoder_clip);
                                    incoming[local] = std::clamp(sign * posteriors[offset + prof.mapping[j]] - own,
                                                                 -options.decoder_clip, options.decoder_clip);
                                }
                                offset += banks[u].variables;
                            }
                            std::copy_n(received.values.begin() + re * received.columns, received.columns, vector.begin());
                            observations[re] = detectors[re % detectors.size()].process(vector, incoming);
                            for (double& llr : observations[re].llrs) llr *= options.llr_scale;
                        }
                    }
                    const auto decoded = final_decoder.decode(users, observations, adaptive, options.acceptance, options.decoder_clip);
                    if (adaptive) {
                        // Update Adaptive NKR's search-LLR saturation threshold for slot + 1 from decoded payload posteriors.
                        stats.next_search_clip = adapt_search_clip(settings.search_llr_clip, decoded.payload_posteriors);
                    }
                    const double decoder_ms = elapsed(decoder_start);

                    // 4. Optional post-decode failed parity-check row diagnostics (--row-trace).
                    if (write_trace_csv) {
                        std::size_t offset = 0;
                        for (std::size_t u = 0; u < options.users; ++u) {
                            const auto& bank = banks[u];
                            const auto& outcome = decoded.users[u];
                            if (!outcome.codeword_parity_ok)
                                trace_failed_checks(trace_ss, block, stats.name, u, bank, outcome,
                                    final_decoder.final_beliefs().data() + offset, encoders[u].last_mother_word());
                            offset += bank.variables;
                        }
                    }

                    // 5. Optional independent uncoded BER & soft-LLR calibration / GMI evaluation.
                    //    Runs on `raw_received` (an independent uncoded QAM slot sharing the same H[f] and whitener)
                    //    so bit-reliability histograms reflect true i.i.d. uniform bit priors without LDPC code constraints.
                    std::vector<std::uint64_t> uncoded_errors(options.users);
                    for (std::size_t re = 0; re < raw_received.rows; ++re) {
                        const auto detected = detect_re(re, raw_received, raw_symbols);
                        for (std::size_t user = 0; user < options.users; ++user) {
                            for (int bit = 0; bit < options.qm; ++bit) {
                                const auto local = options.qm * user + bit;
                                const auto sent = uncoded[user].transmitted_bits[options.qm * re + bit] != 0;
                                if (options.measure_calibration) {
                                    record_bit_reliability(stats, options.llr_scale * detected.uncoded_llrs[local], sent);
                                }
                                uncoded_errors[user] += (detected.uncoded_llrs[local] < 0.0) != sent;
                            }
                        }
                        // Exact joint symbol-vector GMI rate:
                        //   I_joint = log_2(|Q|^U) + log_2(P_model(s_sent | y))
                        // Since -||y - H s||^2 / sigma^2 = (2 Re{(H s)^H y} - ||H s||^2 - ||y||^2) / sigma^2
                        // and `detected.log_partition` omits the common -||y||^2 / sigma^2 term,
                        // `(score / sigma^2 - log_partition) / ln(2)` equals log_2(|Q|^U P_model(s_sent | y)) - log_2(|Q|^U).
                        if (options.measure_calibration && method == Method::exact_app) {
                            const auto& h = receiver_channels[re % receiver_channels.size()];
                            double score = 0.0;
                            for (std::size_t m = 0; m < h.rows; ++m) {
                                Complex hx{};
                                for (std::size_t u = 0; u < h.columns; ++u) hx += h(m, u) * raw_symbols(re, u);
                                score += 2.0 * std::real(std::conj(hx) * raw_received(re, m)) - std::norm(hx);
                            }
                            stats.joint_information_bits += 4.0 * options.users +
                                (score / detected_noise[re % detected_noise.size()] - detected.log_partition) / std::log(2.0);
                        }
                    }

                    // 6. Per-UE and per-slot transport outcome accounting & CSV formatting.
                    //    Distinguishes true transport failures (`outcome.failed`: rejected OR accepted with bit errors),
                    //    undetected CRC/syndrome false accepts (`outcome.accepted && outcome.failed`), and the
                    //    acceptance-policy-invariant 16-bit CRC-only failure reference (`crc_only_failures`).
                    std::uint64_t raw_errors = 0;
                    for (std::size_t user = 0; user < options.users; ++user) {
                        const auto& outcome = decoded.users[user];
                        stats.users[user].failures += outcome.failed;
                        stats.users[user].payload_errors += outcome.payload_bit_errors;
                        stats.users[user].accepted_wrong += outcome.accepted && outcome.failed;
                        stats.users[user].uncoded_errors += uncoded_errors[user];
                        stats.users[user].crc_only_failures += !outcome.transport_crc_ok || outcome.payload_bit_errors > 0;
                        stats.users[user].decoder_sweeps += outcome.decoder_sweeps;
                        raw_errors += uncoded_errors[user];
                        if (write_user_csv) {
                            user_ss << block << ',' << stats.name << ',' << user << ','
                                    << options.mcs_cycle[user % options.mcs_cycle.size()] << ',' << banks[user].payload_bits
                                    << ',' << outcome.failed << ',' << outcome.payload_bit_errors << ',' << outcome.accepted
                                    << ',' << uncoded_errors[user] << ',' << outcome.transport_crc_ok
                                    << ',' << outcome.codeword_parity_ok << '\n';
                        }
                    }
                    if (write_block_csv) {
                        block_ss << block << ',' << stats.name << ',' << options.users << ',' << decoded.failed_blocks
                                 << ',' << decoded.accepted_wrong_blocks << ',' << decoded.payload_bit_errors << ',' << raw_errors
                                 << ',' << options.users * raw_received.rows * options.qm << ',' << decoded.failed_user_mask
                                 << ',' << decoded.accepted_wrong_user_mask << '\n';
                    }
                    if (options.validation && (decoded.failed_blocks != 0 || raw_errors != 0)) {
                        throw std::runtime_error("Noiseless configured NR check failed for " + stats.name);
                    }
                    // Record per-stage latencies for this slot; `maximum_processing_ms` tracks worst-case slot latency.
                    stats.setup_ms = setup_ms;
                    stats.detection_ms = detection_ms;
                    stats.recovery_decode_crc_ms = decoder_ms;
                    stats.maximum_processing_ms = so.estimation_ms + setup_ms + detection_ms + decoder_ms;
                    check_memory();
                }

                if (write_user_csv) so.user_csv = user_ss.str();
                if (write_block_csv) so.block_csv = block_ss.str();
                if (write_trace_csv) so.trace_csv = trace_ss.str();

                if (effective_threads == 1) {
                    merge_slot_into_totals(so);
                    // Propagate adaptive_nkr search clip to next slot if active.
                    for (std::size_t m = 0; m < results.size(); ++m) {
                        so.method_stats[m].next_search_clip = results[m].next_search_clip;
                    }
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!worker_error) {
                worker_error = std::current_exception();
            }
        }
    };

    // ------------------------------------------------------------------------
    // 7. Single-Thread Execution or Multi-Thread Pool Join & Ordered Slot Merge
    // ------------------------------------------------------------------------
    if (effective_threads == 1) {
        worker_fn();
        if (worker_error) std::rethrow_exception(worker_error);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(effective_threads);
        for (int t = 0; t < effective_threads; ++t) {
            pool.emplace_back(worker_fn);
        }
        for (auto& th : pool) {
            th.join();
        }
        if (worker_error) std::rethrow_exception(worker_error);
        // Ordered per-slot merge guarantees IEEE-754 bit-identity to --threads 1.
        for (int slot = 0; slot < options.slots; ++slot) {
            merge_slot_into_totals(slot_outcomes[slot]);
        }
    }
    if ((!options.records.empty() && !records) || (!options.user_records.empty() && !user_records)
        || (!options.row_trace.empty() && !row_trace)
        || (!options.condition_records.empty() && !condition_records)) {
        throw std::runtime_error("Scalar outcome log write failed");
    }
}

// ============================================================================
// Bounded-RAM JSON Summary Serialization & CLI Entry Point
// ============================================================================

/// @brief Serialize the schema-v3 JSON campaign report (physical-layer configuration,
///        channel/estimator disclosures, memory watermark, wall-clock stage timings,
///        goodput/spectral-efficiency metrics, calibration histograms, and per-UE outcomes).
///
/// Note on Accounting Boundaries:
/// - `delivered` counts payload bits only from transport blocks with `outcome.failed == false`
///   (so undetected CRC false accepts never inflate delivered goodput or spectral efficiency).
/// - `delivered_payload_bits_per_re` and `allocated_spectral_efficiency_bps_hz` divide by the
///   full scheduled slot footprint (`allocated_prbs * 12 * 14` REs and `slot_seconds * allocated_prbs * 12 * SCS`),
///   penalizing DM-RS pilot and cyclic-prefix overhead honestly.
void write_results(const Options& options, const std::vector<CodeBank>& banks, const std::vector<Statistics>& results,
                   double estimation_ms, double encoding_ms, const ReceiverDiagnostics& diagnostics,
                   int effective_threads) {
    // Compute peak memory watermarks and convert perfect-CSIR Gaussian MAC capacity from bits/RE to Mbps.
    const auto memory = process_memory();
    const bool cdl = is_cdl(options.channel);
    const bool rays = cdl || is_dataset(options.channel);
    const double slot_seconds = options.allocation.slot_seconds();
    const double subcarrier_spacing_hz = options.allocation.spacing_hz();
    const double data_re_per_second = options.allocation.data_re() / slot_seconds;
    const double gaussian_mbps = diagnostics.gaussian_bits_per_data_re_sum / options.slots
                               * data_re_per_second / 1e6;
    std::ofstream output(options.output);
    // 1. Top-level campaign provenance, 3GPP resource-grid geometry, channel/interference & decoder metadata:
    output << std::setprecision(12)
           << "{\n\"schema\":3,\n\"runtime\":\"standalone C++17\",\n"
           << "\"build_tag\":\"" << ISAC_BUILD_TAG << "\",\n"
           << "\"threads\":" << effective_threads << ",\n"
           << "\"scope\":\"Configured NR PUSCH resource grid; supplied timing/grants; "
           << (rays ? "static frequency-selective multipath channel" : "flat slot channel") << "\",\n"
           << "\"specification_profile\":\"38.211/212/214 V19.1.0, configured subset\",\n"
           << "\"tb_acceptance\":\"" << (options.acceptance == TransportAcceptance::crc_only
               ? "crc_only" : "crc_and_parity") << "\",\n"
           << "\"dmrs\":\"Enhanced type 1, symbols 2 and 3, two CDM groups without data, literal 3 dB boost\",\n"
           << "\"channel\":\"" << (options.validation && !rays ? "orthogonal deterministic" : options.channel) << "\",\n"
           << "\"csi\":\"" << options.csi << "\",\n\"noise_control\":\"" << options.noise_control << "\",\n"
           << "\"channel_estimator\":\"" << options.estimator << "\",\n"
           << "\"prewhiten\":\"" << options.prewhiten << "\",\n"
           << "\"external_interferers\":" << options.external_interferers << ",\n"
           << "\"interferer_power_db\":" << options.interferer_power_db << ",\n"
           << "\"interferer_pilot_mode\":\"" << options.interferer_pilot_mode << "\",\n"
           << "\"uncoded_diagnostic_enabled\":" << (options.measure_uncoded ? "true" : "false") << ",\n"
           << "\"channel_normalization\":\"" << (rays ? (options.ray_power == "equalized"
               ? "ideal long-term UE power control; unit incoherent path power per element"
               : "shared dataset reference; relative path loss retained") : "fixed-element") << "\",\n"
           << "\"snr_reference\":\"" << (options.snr_reference == "received"
               ? "received: per UE and slot, H_u x_u rescaled to its target power per RE and receive antenna"
               : "average: per UE per receive antenna, unit average path power") << "\",\n"
           << "\"mean_ue_received_power_db_before_scaling\":" << diagnostics.received_power_db_sum / (options.slots * options.users) << ",\n"
           << "\"std_ue_received_power_db_before_scaling\":" << std::sqrt(std::max(0.0,
               diagnostics.received_power_db_square_sum / (options.slots * options.users)
               - std::pow(diagnostics.received_power_db_sum / (options.slots * options.users), 2))) << ",\n"
           << "\"channel_backend\":\"" << (cdl && options.channel_backend != "direct" ? "tiled" : "direct") << "\",\n"
           << "\"channel_sampling\":\"" << (cdl ? "independent static CDL group per slot" : rays ? "fixed-dataset" : "iid-ensemble") << "\",\n"
           << "\"gaussian_perfect_csir_sum_mbps\":" << gaussian_mbps << ",\n"
           << "\"radio_profile\":\"" << options.radio.name << "\",\n"
           << "\"rf_bandwidth_mhz\":" << options.radio.rf_bandwidth_mhz << ",\n"
           << "\"subcarrier_spacing_hz\":" << subcarrier_spacing_hz << ",\n"
           << "\"cdl_carrier_hz\":" << (cdl ? options.radio.carrier_hz : 0) << ",\n"
           << "\"cdl_delay_spread_seconds\":" << (cdl && options.channel != "uma_nlos" ? options.radio.delay_spread_seconds : 0) << ",\n"
           << "\"power_beyond_cp_mean\":" << diagnostics.power_beyond_cp_sum / options.slots << ",\n"
           << "\"dataset_groups\":" << diagnostics.dataset_groups << ",\n"
           << "\"guard_noise_re_per_antenna\":" << (rays && options.noise_control == "estimated" ? 32 : 0) << ",\n"
           << "\"bs_antennas\":" << options.antennas
           << ",\n\"users\":" << options.users << ",\n\"qm\":" << options.qm << ",\n\"mcs_table\":" << static_cast<int>(options.mcs_table) << ",\n\"frames\":" << options.slots
           << ",\n\"sampling_unit\":\"" << (is_dataset(options.channel)
               ? "held-out dataset group indexed by block modulo dataset_groups; repeats are not new geometries"
               : "independent channel realization with one configured uplink slot") << "\",\n"
           << "\"slot_duration_seconds\":" << slot_seconds << ",\n\"carrier_prbs\":" << options.radio.carrier_prbs
           << ",\n\"allocated_prbs\":" << options.allocation.prbs
           << ",\n\"first_prb\":" << options.allocation.first_prb << ",\n\"dmrs_symbols\":" << options.allocation.dmrs_symbols << ",\n\"data_re_per_ue\":" << options.allocation.data_re()
           << ",\n\"allocated_slot_re\":" << options.allocation.prbs * 12 * 14
           << ",\n\"ldpc_iterations\":" << options.decoder_iterations
           << ",\n\"ordinary_decoder_clip\":" << options.decoder_clip
           << ",\n\"ldpc_check_rule\":\"" << check_rule_name(options.decoder.rule) << '"'
           << ",\n\"min_sum_factor\":" << options.decoder.normalization
           << ",\n\"min_sum_offset\":" << options.decoder.offset
           << ",\n\"ldpc_early_stop\":" << (options.decoder.early_stop ? "true" : "false")
           << ",\n\"detector_llr_scale\":" << options.llr_scale
           << ",\n\"search_clip\":" << options.detector.search_llr_clip
           << ",\n\"ep_variance_floor\":" << options.detector.ep_variance_floor
           << ",\n\"sphere_node_budget\":" << options.detector.sphere_node_budget
           << ",\n\"fsd_full_levels\":" << options.detector.fsd_full_levels
           << ",\n\"flexcore_paths\":" << options.detector.flexcore_paths
           << ",\n\"sumis_subspace\":" << options.detector.sumis_subspace
           << ",\n\"kbest_list\":" << options.detector.list_width
           << ",\n\"ep_iterations\":" << options.detector.ep_iterations
           << ",\n\"linear_iterations\":" << options.detector.linear_iterations
           << ",\n\"oamp_iterations\":" << options.detector.oamp_iterations
           << ",\n\"tree_llr\":\"" << (options.detector.tree_llr == 1 ? "logsumexp" : options.detector.tree_llr == 2 ? "maxstar_lut" : "maxlog") << "\""
           << ",\n\"detector_precision\":\"" << precision_name(options.detector.precision) << "\""
           << ",\n\"shrinkage_moments\":\"" << options.shrinkage_moments << "\""
           << ",\n\"channel_only\":" << (options.channel_only ? "true" : "false")
           << ",\n\"condition_records\":\"" << std::filesystem::path(options.condition_records).generic_string() << "\""
           << ",\n\"seed\":" << options.seed
           << ",\n\"seed_policy\":\"splitmix64 block ID with separate channel/pilot/data/raw/payload streams\",\n"
           << "\"independent_block_seeds\":true,\n\"first_block\":" << options.first_block
           << ",\n\"block_records\":\"" << std::filesystem::path(options.records).generic_string()
           << "\",\n\"user_records\":\"" << std::filesystem::path(options.user_records).generic_string() << "\",\n"
           << "\"unit_symbol_noise_snr_db\":" << options.snr_db
           << ",\n\"validation_only\":" << (options.validation ? "true" : "false")
           << ",\n\"low_priority\":" << (options.low_priority ? "true" : "false")
           << ",\n\"peak_working_set_bytes\":" << memory.peak_working_set
           << ",\n\"peak_commit_bytes\":" << memory.peak_commit
           << ",\n\"encoding_and_mapping_ms_mean\":" << encoding_ms / options.slots
           << ",\n\"shared_training_ms_mean\":" << estimation_ms / options.slots << ",\n\"methods\":[\n";
    // 2. Per-method aggregate transport delivery, goodput, spectral efficiency, latency & search telemetry:
    //    - `delivered`: total error-free information payload bits delivered across all UEs and slots.
    //    - `delivered_payload_bits_per_re`: net information efficiency over the full 14-symbol PRB grant
    //      (`allocated_prbs * 12 * 14` total slot REs, accounting for DM-RS overhead).
    //    - `payload_goodput_mbps`: net delivered data rate in Mbit/s (`delivered / (slots * T_slot * 1e6)`).
    //    - `allocated_spectral_efficiency_bps_hz`: net information spectral efficiency in bit/s/Hz over the
    //      scheduled grant bandwidth `allocated_prbs * 12 * Delta_f` (naturally incorporating CP & pilot overhead).
    for (std::size_t method = 0; method < results.size(); ++method) {
        const auto& stats = results[method];
        std::uint64_t failures = 0, wrong = 0, errors = 0, raw_errors = 0, delivered = 0;
        for (std::size_t user = 0; user < options.users; ++user) {
            failures += stats.users[user].failures;
            wrong += stats.users[user].accepted_wrong;
            errors += stats.users[user].payload_errors;
            raw_errors += stats.users[user].uncoded_errors;
            delivered += (options.slots - stats.users[user].failures) * banks[user].payload_bits;
        }
        output << "{\"name\":\"" << stats.name << "\",\"user_blocks\":" << options.users * options.slots
               << ",\"failed_blocks\":" << failures << ",\"accepted_wrong_blocks\":" << wrong
               << ",\"payload_bit_errors\":" << errors << ",\"uncoded_bit_errors\":" << raw_errors
               << ",\"uncoded_bits\":" << (options.measure_uncoded ? options.users * options.slots * options.allocation.data_re() * options.qm : 0)
               << ",\"delivered_payload_bits_per_re\":" << static_cast<double>(delivered) / (options.slots * options.allocation.prbs * 12 * 14)
               << ",\"payload_goodput_mbps\":" << delivered / (options.slots * slot_seconds * 1e6)
               << ",\"allocated_spectral_efficiency_bps_hz\":" << delivered /
                    (options.slots * slot_seconds * options.allocation.prbs * 12 * subcarrier_spacing_hz)
               << ",\"setup_ms_mean\":" << stats.setup_ms / options.slots
               << ",\"coded_processing_ms_mean\":" << stats.detection_ms / options.slots
               << ",\"rate_recovery_ldpc_crc_ms_mean\":" << stats.recovery_decode_crc_ms / options.slots
               << ",\"shared_training_ms_mean\":" << estimation_ms / options.slots
               << ",\"maximum_accounted_processing_ms\":" << stats.maximum_processing_ms
               << ",\"coded_search_fallback_re\":" << stats.fallback_data_re
               << ",\"coded_search_distance_evaluations\":" << stats.distance_evaluations;
        if (selected_detector(stats.name) == Method::adaptive_nkr)
            output << ",\"next_slot_search_clip\":" << stats.next_search_clip;
        // 3. Optional bit-metric / joint-metric GMI rates and 11-bin |LLR| reliability calibration table:
        //    `samples = slots * N_RE` normalizes cumulative bit-metric cross-entropy loss to bits per complex data RE.
        if (options.measure_calibration) {
            const auto samples = options.slots * static_cast<double>(options.allocation.data_re());
            output << ",\"raw_bit_metric_rate_s1_bits_per_re\":" << 4.0 * options.users - stats.bit_metric_loss / samples;
            output << ",\"wrong_abs_llr_above_20\":" << stats.wrong_above_20
                   << ",\"wrong_abs_llr_at_least_50\":" << stats.wrong_at_least_50;
            if (selected_detector(stats.name) == Method::exact_app)
                output << ",\"raw_joint_metric_rate_s1_bits_per_re\":" << stats.joint_information_bits / samples;
            output << ",\"reliability_bins\":[";
            for (std::size_t b = 0; b < stats.calibration.size(); ++b) {
                const auto& bin = stats.calibration[b];
                if (b) output << ',';
                output << "{\"min_abs_llr\":" << reliability_edges[b] << ",\"bits\":" << bin.bits
                       << ",\"wrong\":" << bin.wrong << ",\"predicted_errors\":" << bin.predicted_errors << '}';
            }
            output << ']';
        }
        // 4. Per-UE heterogeneous MCS geometry, TB error / false-accept counts, LDPC sweeps & pilot NMSE:
        //    `effective_information_rate = B / E = (A + 16) / (N_RE * Q_m)` includes the 16-bit TB-CRC bits.
        output << ",\"per_user\":[";
        for (std::size_t user = 0; user < options.users; ++user) {
            const auto& bank = banks[user];
            const auto mcs = nr::standard_mcs(options.mcs_table, options.mcs_cycle[user % options.mcs_cycle.size()]);
            output << "{\"user\":" << user << ",\"rnti\":" << 0x1234 + user << ",\"dmrs_port\":" << user
                   << ",\"mcs\":" << mcs.index << ",\"target_rate\":" << mcs.rate_times_1024 / 1024.0
                   << ",\"payload_bits\":" << bank.payload_bits << ",\"transmitted_bits\":" << bank.encoder.E
                   << ",\"effective_information_rate\":" << static_cast<double>(bank.encoder.B) / bank.encoder.E
                   << ",\"lifting_size\":" << bank.encoder.Z << ",\"failed_blocks\":" << stats.users[user].failures
                   << ",\"payload_bit_errors\":" << stats.users[user].payload_errors
                   << ",\"crc_only_true_failures\":" << stats.users[user].crc_only_failures
                   << ",\"mean_decoder_sweeps\":" << static_cast<double>(stats.users[user].decoder_sweeps) / options.slots
                   << ",\"uncoded_bit_errors\":" << stats.users[user].uncoded_errors
                   << ",\"accepted_wrong_blocks\":" << stats.users[user].accepted_wrong;
            if (rays) output << ",\"pilot_estimator_nmse_diagnostic\":"
                             << diagnostics.estimator_nmse[user] / options.slots;
            output << '}'
                   << (user + 1 == options.users ? "" : ",");
        }
        output << "]}" << (method + 1 == results.size() ? "\n" : ",\n");
    }
    output << "]\n}\n";
    if (!output) {
        throw std::runtime_error("Result write failed");
    }
}

} // namespace

/// @brief CLI entry point for `isac_nr_uplink_sim`: parse options, optionally lower
///        process priority, construct heterogeneous per-UE QC-LDPC code banks (`RNTI = 0x1234 + u`),
///        execute the slot campaign, verify the $2\text{ GB}$ memory ceiling, and write JSON results.
int main(int argc, char** argv) {
    try {
        // 1. Parse and validate all physical-layer, detector, decoder, and output-file options.
        const auto options = parse_options(argc, argv);
#ifdef _WIN32
        // 2. Yield interactive desktop responsiveness during multi-hour Monte Carlo campaigns unless `--normal-priority`.
        if (options.low_priority && !SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)) {
            throw std::runtime_error("Could not set background study priority");
        }
#endif
        // 3. Construct per-UE QC-LDPC code banks cycling across `--mcs-cycle` with distinct RNTIs (`0x1234 + u`).
        std::vector<CodeBank> banks;
        for (std::size_t user = 0; user < options.users; ++user) {
            banks.push_back(nr::make_user_bank(options.allocation, options.mcs_cycle[user % options.mcs_cycle.size()],
                                               static_cast<std::uint16_t>(0x1234 + user), options.mcs_table));
        }
        // 4. Initialize streamed per-method and per-UE statistical accumulators.
        std::vector<Statistics> results;
        for (const auto& name : options.methods) {
            results.push_back({name, std::vector<UserCounts>(options.users)});
        }
        // 5. Execute the slot-paired PUSCH evaluation, verify the 2 GB RAM cap, and write the JSON summary.
        double estimation_ms = 0.0, encoding_ms = 0.0;
        int effective_threads = 1;
        ReceiverDiagnostics diagnostics;
        evaluate(options, banks, results, estimation_ms, encoding_ms, diagnostics, effective_threads);
        check_memory();
        write_results(options, banks, results, estimation_ms, encoding_ms, diagnostics, effective_threads);
        std::cout << "Completed configured NR uplink DM-RS and mixed-MCS experiment\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
