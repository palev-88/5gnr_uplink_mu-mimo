// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file nr_uplink.hpp
/// @brief 3GPP 5G NR CP-OFDM PUSCH resource-grid parameterization, Enhanced Type-1
///        DM-RS pilot synthesis, transport-block sizing, and single-code-block
///        QC-LDPC code-bank construction.
///
/// ### Physical-Layer & Monograph Mapping
/// - **CP-OFDM Resource Grid & Numerology (TS 38.211 Section 4.2 / Section 6.4; Monograph Section 2.1):**
///   Zero-based slot, OFDM-symbol ($0 \dots 13$), PRB, and subcarrier indexing for
///   normal-CP PUSCH grants ($\mu \in \{1, 2, 3\}$ corresponding to $30, 60, 120\text{ kHz}$
///   subcarrier spacing) without transform precoding, frequency hopping, UCI multiplexing,
///   or PT-RS. Each active single-layer UE transmits one CRC-protected transport block
///   across the $N_{\mathrm{RE}}$ data resource elements of the scheduled slot.
/// - **Enhanced Type-1 DM-RS & Flat-Slot Baseline CSI (TS 38.211 Section 5.2.1 / Section 6.4.1.1; Monograph Section 3.1--3.2):**
///   Length-31 Gold pseudo-random sequence generation (`gold_sequence`), orthogonal
///   comb-2 + length-2 TD-OCC + length-4 FD-OCC double-symbol DM-RS synthesis with
///   multi-pair Walsh extension up to 64 ports (`dmrs_pilots`), and pilot-only flat-slot
///   least-squares channel and residual noise estimation (`estimate_flat_channel`).
/// - **MCS Tables, Small-TBS Sizing & QC-LDPC Code Banks (TS 38.214 Section 5.1.3 / Section 6.1.4.2; TS 38.212 Section 5.2--5.4, Section 6.2.2; Monograph Section 7):**
///   Standardized QPSK to 256-QAM MCS lookup (`standard_mcs`), small-TBS quantization
///   for $A \le 3824$ (`transport_block_size`), UL-SCH BG1/BG2 selection (`ldpc_base_graph`),
///   and RV0 rate-matched, bit-interleaved, RNTI-scrambled `CodeBank` construction
///   (`make_code_bank`, `make_user_bank`).
/// - **Information-Theoretic Benchmark (Monograph Section 2.3):**
///   Perfect-CSIR Gaussian multiple-access channel sum capacity per complex data RE
///   (`gaussian_mac_bits_per_re`).
///
/// ### Simulation Separation Invariant
/// Channel estimation consumes only noisy received pilot observations and known pilot
/// sequences. True propagation channels, noiseless symbol labels, and payload bit truth
/// remain strictly isolated for physical propagation, the perfect-CSI reference arm,
/// and post-decode error accounting.

#include "nr_mimo/mimo_simulation.hpp"

namespace isac::mimo::nr {

// ============================================================================
// CP-OFDM PUSCH Resource-Grid Configuration (TS 38.211 / TS 38.214)
// ============================================================================

/// @brief Configured normal-CP CP-OFDM PUSCH resource-grid and pilot profile.
///
/// Timing synchronization and scheduling grants are supplied by configuration.
/// The baseline profile assigns one spatial layer per UE, enhanced Type-1
/// double-symbol DM-RS reserving both CDM groups without data multiplexing
/// (`numCDMGroupsWithoutData = 2`), no UCI/PT-RS/intra-slot hopping, and
/// redundancy version RV0.
struct UplinkAllocation {
    int carrier_prbs = 24;        ///< Total carrier bandwidth in PRBs ($N_{\mathrm{grid}}^{\mathrm{size},\mu} \in [2, 273]$).
    int first_prb = 10;           ///< Zero-based starting common PRB index of the contiguous grant (even-aligned).
    int prbs = 2;                 ///< Scheduled contiguous PUSCH bandwidth in PRBs ($N_{\mathrm{PRB}} \in \{2, 4, 6, 8\}$).
    int symbols = 14;             ///< OFDM symbols per normal-CP slot ($N_{\mathrm{symb}}^{\mathrm{slot}} = 14$).
    int dmrs_first_symbol = 2;    ///< Zero-based starting OFDM symbol $l_0$ of the front-loaded DM-RS pair ($l_0 = 2$).
    /// Total DM-RS OFDM symbols $S_{\mathrm{p}}$ per slot: `2` (16 orthogonal ports, standard
    /// 3GPP Release-16/18 enhanced Type-1 double-symbol DM-RS), or research extensions
    /// `4` (32 ports, two pairs) and `8` (64 ports, four pairs) via inter-pair Walsh covers.
    int dmrs_symbols = 2;
    int dmrs_scrambling_id = 42;  ///< DM-RS sequence scrambling identity $N_{\mathrm{ID}}^{n_{\mathrm{SCID}}} \in [0, 65535]$.
    int data_scrambling_id = 42;  ///< PUSCH data bit-scrambling identity $n_{\mathrm{ID}} \in [0, 1023]$ (TS 38.211 Section 6.3.1.1).
    int numerology = 1;           ///< 3GPP numerology index $\mu \in \{1, 2, 3\}$ ($30, 60, 120\text{ kHz}$ normal-CP SCS).

    /// @brief Validate that all grid, PRB-alignment, symbol, and scrambling fields lie within supported bounds.
    /// @throws std::invalid_argument on any out-of-profile parameter combination.
    void validate() const;

    /// @brief Count total scheduled PUSCH data resource elements $N_{\mathrm{RE}}$ across the grant.
    /// @return `prbs * min(156, 12 * (symbols - dmrs_symbols))` per TS 38.214 Section 5.1.3.2 / 6.1.4.2.
    int data_re() const;

    /// @brief Maximum number of mutually orthogonal Type-1 DM-RS antenna ports ($8 \times S_{\mathrm{p}}$).
    int dmrs_ports() const { return 8 * dmrs_symbols; }

    /// @brief Return the zero-based starting OFDM symbol index of double-symbol DM-RS pair `pair`.
    /// @param pair Pair index in `[0, dmrs_symbols / 2 - 1]`.
    int dmrs_pair_symbol(int pair) const;

    /// @brief Number of normal-CP slots per $10\text{ ms}$ radio frame ($10 \times 2^{\mu}$).
    int slots_per_frame() const;

    /// @brief Subcarrier spacing $\Delta f = 15\text{ kHz} \times 2^{\mu}$ in Hz.
    double spacing_hz() const;

    /// @brief Duration $T_{\mathrm{slot}} = 0.010 / (10 \times 2^{\mu})$ of one normal-CP slot in seconds.
    double slot_seconds() const;
};

// ============================================================================
// PUSCH MCS Lookup, Small-TBS Sizing & Information-Theoretic Capacity
// ============================================================================

/// @brief 3GPP TS 38.214 PUSCH MCS index tables for CP-OFDM without transform precoding:
///        `qam64` selects Table 5.1.3.1-1 (up to 64-QAM) and `qam256` selects Table 5.1.3.1-2 (up to 256-QAM).
enum class McsTable { qam64 = 1, qam256 = 2 };

/// @brief Standardized modulation order and target code rate entry from TS 38.214 Section 5.1.3.1.
struct Mcs {
    McsTable table = McsTable::qam64; ///< Source 3GPP MCS table identifier (`1` or `2`).
    int index = 0;                    ///< Standardized MCS index $I_{\mathrm{MCS}}$ (`0..28` in Table 1, `0..27` in Table 2).
    int bits_per_symbol = 4;          ///< Modulation order $Q_m \in \{2, 4, 6, 8\}$ bits per complex QAM symbol.
    double rate_times_1024 = 0;       ///< Target code rate $R \times 1024$ (stored as `double` for half-integer entries `682.5` and `916.5` in Table 2).
};

/// @brief Compute the ergodic/instantaneous perfect-CSIR Gaussian MAC sum rate on one narrowband RE.
///
/// Evaluates $\log_2 \det\!\left(I_M + \frac{1}{\sigma^2} H H^H\right) = \log_2 \det\!\left(I_U + \frac{1}{\sigma^2} H^H H\right)$
/// in bits per complex data RE for independent unit-energy Gaussian inputs. Pilot and cyclic-prefix
/// overheads are accounted for separately by the caller.
///
/// @param channel        Narrowband MIMO channel matrix $H \in \mathbb{C}^{M \times U}$ (`rows = M` BS receive antennas, `columns = U` unit-power UE streams).
/// @param noise_variance Complex thermal noise variance $\sigma^2 > 0$ per receive antenna sample.
/// @return Sum mutual information in bits per complex resource element.
double gaussian_mac_bits_per_re(const Matrix& channel, double noise_variance);

/// @brief Look up a standardized non-reserved PUSCH MCS entry from TS 38.214 Table 5.1.3.1-1 or 5.1.3.1-2.
/// @throws std::invalid_argument for reserved retransmission indices (`29..31` in Table 1, `28..31` in Table 2) or out-of-range values.
Mcs standard_mcs(McsTable table, int index);

/// @brief Convenience lookup restricted to the 16-QAM rows (`indices 10..16`) of TS 38.214 Table 5.1.3.1-1.
Mcs mcs_table1_16qam(int index);

/// @brief Determine the PUSCH transport block size $A$ in payload bits (TS 38.214 Section 6.1.4.2 / 5.1.3.2).
///
/// Implements the single-code-block small-TBS quantization table (Table 5.1.3.2-1)
/// covering $24 \le A \le 3824$ bits ($N_{\mathrm{info}} \le 3824$).
///
/// @param allocation Validated PUSCH resource-grid allocation providing $N_{\mathrm{RE}}$.
/// @param mcs        Standardized MCS entry providing $Q_m$ and $R \times 1024$.
/// @return Quantized byte-aligned transport block size $A \in [24, 3824]$ bits.
int transport_block_size(const UplinkAllocation& allocation, const Mcs& mcs);

// ============================================================================
// Gold Pseudo-Random Sequences, Enhanced Type-1 DM-RS & Flat-Slot Estimation
// ============================================================================

/// @brief Generate `length` bits of the 3GPP length-31 Gold sequence $c(n)$ (TS 38.211 Section 5.2.1).
/// @param initialization 31-bit sequence seed $c_{\mathrm{init}}$ (masked to bits `0..30`, warmed up by $N_C = 1600$ steps).
/// @param length         Number of output bits (`<= 2,000,000`), returned as `0` or `1` per `uint8_t` element.
std::vector<std::uint8_t> gold_sequence(std::uint32_t initialization, std::size_t length);

/// @brief Synthesize the multi-port PUSCH DM-RS pilot matrix $X_{\mathrm{p}} \in \mathbb{C}^{(S_{\mathrm{p}} F) \times U}$ for one slot.
///
/// Rows index DM-RS resource elements in OFDM-symbol-major order (`row = s_p * F + f`, where
/// $s_{\mathrm{p}} \in [0, S_{\mathrm{p}}-1]$ and $F = 12 N_{\mathrm{PRB}}$); columns index active single-layer UEs / ports
/// $u \in [0, U-1]$. Ports `0..15` follow the 3GPP enhanced Type-1 double-symbol design
/// (two comb-2 CDM groups without data, length-2 time OCC, and length-4 phase-ramp frequency OCC)
/// scaled by the literal $+3\text{ dB}$ DM-RS-to-data EPRE ratio $\beta = 10^{3/20}$ when both CDM
/// groups are reserved. Ports `p >= 16` extend orthogonality up to 64 ports under static-slot
/// channels by applying a Hadamard/Walsh cover across successive double-symbol pairs (`p / 16`).
///
/// @param allocation    Validated PUSCH resource-grid configuration.
/// @param users         Number of active single-layer UEs $U \in [1, 8 S_{\mathrm{p}}]$.
/// @param slot_in_frame Zero-based slot index $n_{\mathrm{s,f}}^{\mu} \in [0, 10 \cdot 2^{\mu} - 1]$ within the $10\text{ ms}$ frame.
/// @return Complex pilot matrix of shape `(dmrs_symbols * 12 * prbs) x users` (zeros on each port's inactive comb subcarriers).
Matrix dmrs_pilots(const UplinkAllocation& allocation, std::size_t users, int slot_in_frame);

/// @brief Flat-slot least-squares MIMO channel estimate and pilot-residual noise variance.
struct FlatChannelEstimate {
    Matrix channel;                 ///< Estimated narrowband channel $\hat{H} \in \mathbb{C}^{M \times U}$ (`rows = M` BS antennas, `columns = U` UE layers).
    double thermal_variance = 0.0;  ///< Unbiased residual complex noise variance $\hat{\sigma}^2$ per receive antenna sample.
};

/// @brief Estimate a constant-over-slot MIMO channel and thermal noise floor from received DM-RS observations.
///
/// Solves the multi-user normal equations $(X_{\mathrm{p}}^H X_{\mathrm{p}}) \hat{H}^T_{\text{ant}} = X_{\mathrm{p}}^H Y_{\mathrm{p}}$
/// via Cholesky factorization and estimates $\hat{\sigma}^2 = \|Y_{\mathrm{p}} - X_{\mathrm{p}} \hat{H}^T\|_F^2 / (M (N_{\mathrm{p}} - U))$.
///
/// @param pilots   Known pilot matrix $X_{\mathrm{p}} \in \mathbb{C}^{N_{\mathrm{p}} \times U}$ (`N_p > U`).
/// @param received Noisy pilot observations $Y_{\mathrm{p}} \in \mathbb{C}^{N_{\mathrm{p}} \times M}$ (`rows = pilot REs`, `columns = BS antennas`).
FlatChannelEstimate estimate_flat_channel(const Matrix& pilots, const Matrix& received);

// ============================================================================
// Single-Code-Block UL-SCH QC-LDPC Code-Bank Construction (TS 38.212)
// ============================================================================

/// @brief Select the 3GPP UL-SCH QC-LDPC base graph (`1` or `2`) per TS 38.212 Section 6.2.2.
///
/// Selects BG2 when $A \le 292$, when $A \le 3824$ and $R \le 0.67$, or when $R \le 0.25$;
/// selects BG1 otherwise.
int ldpc_base_graph(int payload_bits, double target_rate);

/// @brief Construct one UE's complete single-code-block BG1/BG2 RV0 coding, scrambling,
///        bit-interleaving, and CSR parity-check geometry (`A <= 3824`, 16-bit TB-CRC).
///
/// @param payload_bits     Byte-aligned transport block size $A \in [24, 3824]$ bits.
/// @param transmitted_bits Rate-matched output length $E = N_{\mathrm{RE}} Q_m$ bits (no circular-buffer repetition).
/// @param qm               Modulation order $Q_m \in \{2, 4, 6, 8\}$ bits per QAM symbol.
/// @param target_rate      Nominal code rate $R \in (0, 1)$ used for BG1/BG2 selection.
/// @param rnti             Non-zero user RNTI $n_{\mathrm{RNTI}}$ seeding PUSCH bit scrambling ($c_{\mathrm{init}} = n_{\mathrm{RNTI}} \cdot 2^{15} + n_{\mathrm{ID}}$).
/// @param scrambling_id    PUSCH data scrambling identity $n_{\mathrm{ID}} \in [0, 1023]$.
/// @return Populated `CodeBank` ready for `TransportEncoder` and `UserDecoder`.
CodeBank make_code_bank(int payload_bits, int transmitted_bits, int qm,
                        double target_rate, std::uint16_t rnti, int scrambling_id);

/// @brief Construct one UE's `CodeBank` directly from a PUSCH allocation, MCS index, RNTI, and MCS table.
CodeBank make_user_bank(const UplinkAllocation& allocation, int mcs_index, std::uint16_t rnti,
                        McsTable table = McsTable::qam64);

} // namespace isac::mimo::nr
