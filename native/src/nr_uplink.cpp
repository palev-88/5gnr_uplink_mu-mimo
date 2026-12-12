// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.

/// @file nr_uplink.cpp
/// @brief Implementation of the configured 3GPP 5G NR CP-OFDM PUSCH resource grid,
///        Enhanced Type-1 DM-RS synthesis, flat-slot pilot LS estimation, and
///        single-code-block UL-SCH QC-LDPC code-bank construction.
///
/// ### Standards & Monograph Cross-Reference
/// - **Resource Grid & Numerology (Monograph Section 2.1):**
///   `UplinkAllocation` enforces normal-CP slot structure ($14$ OFDM symbols,
///   $\mu \in \{1, 2, 3\}$ for $30, 60, 120\text{ kHz}$ SCS) and even-PRB alignment
///   so every 8-subcarrier Type-1 FD-OCC bundle (spanning $2/3$ of a PRB, i.e.,
///   three bundles per 2 PRBs) aligns cleanly with the grant boundaries.
/// - **Gaussian MAC Capacity Benchmark (Monograph Section 2.3):**
///   `gaussian_mac_bits_per_re` evaluates $\log_2 \det(I_U + \sigma^{-2} H^H H)$ via
///   Sylvester's determinant identity and a $U \times U$ Cholesky factorization.
/// - **Enhanced Type-1 DM-RS & Flat LS CSI (TS 38.211 Section 5.2.1, Section 6.4.1.1; Monograph Section 3.1--3.2):**
///   `gold_sequence` generates the length-31 Gold sequence; `dmrs_pilots` synthesizes
///   up to 64 orthogonal ports using comb-2 CDM groups, length-2 time covers,
///   length-4 cyclic-shift frequency covers, and inter-pair Walsh covers with the
///   literal $+3\text{ dB}$ EPRE boost ($\beta = 10^{3/20}$) of TS 38.214 Table 6.2.2-1;
///   `estimate_flat_channel` solves the multi-port LS normal equations.
/// - **MCS, Small-TBS & QC-LDPC Code Banks (TS 38.214 Section 5.1.3, Section 6.1.4.2; TS 38.212 Section 5.2--5.4, Section 6.2.2; Monograph Section 7):**
///   `standard_mcs` and `transport_block_size` quantize single-block payloads
///   ($24 \le A \le 3824$); `ldpc_base_graph`, `make_code_bank`, and `make_user_bank`
///   select BG1/BG2, minimum valid lifting factor $Z_c$ from the eight 3GPP lifting
///   sets, shortened systematic filler bits, punctured $2 Z_c$ core columns, RV0
///   rate matching, rectangular $Q_m$-row bit interleaving, RNTI data scrambling,
///   and the lifted compressed-sparse-row (CSR) parity-check matrix.

#include "nr_mimo/nr_uplink.hpp"
#include "../generated/nr_bg1_shifts.hpp"
#include "../generated/nr_bg2_shifts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace isac::mimo::nr {
namespace {

// ============================================================================
// Standardized Small-TBS & QC-LDPC Lifting Tables and CSR Graph Expansion
// ============================================================================

constexpr double pi = 3.14159265358979323846;

/// @brief 3GPP TS 38.214 Table 5.1.3.2-1: discrete byte-aligned transport block
///        sizes $A \in [24, 3824]$ used in the small-TBS quantization branch.
constexpr int small_transport_sizes[]{
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160,
    168, 176, 184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384,
    408, 432, 456, 480, 504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848,
    888, 928, 984, 1032, 1064, 1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352,
    1416, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152,
    2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104,
    3240, 3368, 3496, 3624, 3752, 3824};

/// @brief 3GPP TS 38.212 Table 5.3.2-1: eight QC-LDPC lifting-size sets $i_{\mathrm{LS}} \in \{0 \dots 7\}$
///        of the form $Z_c = a \cdot 2^j$ ($a \in \{2, 3, 5, 7, 9, 11, 13, 15\}$); trailing zeros mark unused slots.
constexpr int lifting_sets[8][8]{
    {2, 4, 8, 16, 32, 64, 128, 256}, {3, 6, 12, 24, 48, 96, 192, 384},
    {5, 10, 20, 40, 80, 160, 320, 0}, {7, 14, 28, 56, 112, 224, 0, 0},
    {9, 18, 36, 72, 144, 288, 0, 0}, {11, 22, 44, 88, 176, 352, 0, 0},
    {13, 26, 52, 104, 208, 0, 0, 0}, {15, 30, 60, 120, 240, 0, 0, 0}};

/// @brief Expand the $m_b \times n_b$ cyclic-shift base graph in `bank.encoder` into the
///        lifted $(m_b Z_c) \times (n_b Z_c)$ binary parity-check matrix in CSR layout.
///
/// Each non-negative base-graph entry $P_{r,c} \in [0, Z_c - 1]$ represents a $Z_c \times Z_c$
/// right-circulant identity permutation: check row $r Z_c + z$ ($z \in [0, Z_c - 1]$) connects
/// to mother-codeword variable node $c Z_c + ((z + P_{r,c}) \bmod Z_c)$. Negative entries (`-1`)
/// denote $Z_c \times Z_c$ zero blocks.
void build_check_graph(CodeBank& bank) {
    bank.check_offsets.push_back(0);
    for (int row = 0; row < bank.encoder.mb; ++row) {
        for (int position = 0; position < bank.encoder.Z; ++position) {
            for (int column = 0; column < bank.encoder.nb; ++column) {
                const int shift = bank.encoder.base_graph[row + column * bank.encoder.mb];
                if (shift >= 0) {
                    bank.check_variables.push_back(column * bank.encoder.Z + (position + shift) % bank.encoder.Z);
                }
            }
            bank.check_offsets.push_back(static_cast<std::int32_t>(bank.check_variables.size()));
        }
    }
}

} // namespace

// ============================================================================
// PUSCH Resource-Grid Validation & Numerology Timing (TS 38.211 / TS 38.214)
// ============================================================================

/// @brief Verify that the resource-grid parameters satisfy the configured PUSCH profile.
///
/// Enforces:
/// - Normal-CP numerology $\mu \in \{1, 2, 3\}$ ($30, 60, 120\text{ kHz}$ SCS) and $14$ OFDM symbols per slot.
/// - Carrier width $N_{\mathrm{grid}}^{\mathrm{size},\mu} \in [2, 273]$ PRBs, grant width $N_{\mathrm{PRB}} \in \{2, 4, 6, 8\}$ PRBs,
///   and even `first_prb` / `prbs` alignment so every 8-subcarrier Type-1 DM-RS bundle
///   ($24$ subcarriers $= 3$ complete bundles per 2 PRBs) lies strictly inside or outside the grant.
/// - Front-loaded DM-RS starting at OFDM symbol $l_0 = 2$ with $S_{\mathrm{p}} \in \{2, 4, 8\}$ pilot symbols.
/// - Valid 3GPP DM-RS scrambling ID ($0 \dots 65535$) and PUSCH data scrambling ID ($0 \dots 1023$).
void UplinkAllocation::validate() const {
    if (numerology < 1 || numerology > 3 || carrier_prbs < 2 || carrier_prbs > 273 || symbols != 14 || dmrs_first_symbol != 2
        || first_prb < 0 || first_prb % 2 != 0 || prbs < 2 || prbs > 8 || prbs % 2 != 0
        || first_prb > carrier_prbs - prbs || dmrs_scrambling_id < 0 || dmrs_scrambling_id > 65535
        || data_scrambling_id < 0 || data_scrambling_id > 1023
        || (dmrs_symbols != 2 && dmrs_symbols != 4 && dmrs_symbols != 8)) {
        throw std::invalid_argument("Unsupported configured uplink allocation");
    }
}

/// @brief Return the starting OFDM symbol index of double-symbol DM-RS pair `pair`.
///
/// - `dmrs_symbols == 2` ($1$ pair): standard front-loaded NR double symbol at `{2, 3}`.
/// - `dmrs_symbols == 4` ($2$ pairs): standard NR `dmrs-AdditionalPosition = pos1` at `{2, 3}` and `{10, 11}`.
/// - `dmrs_symbols == 8` ($4$ pairs): high-rank research extension placing four double-symbol
///   pairs evenly across the 14-symbol slot at `{2, 3}`, `{5, 6}`, `{8, 9}`, and `{11, 12}`.
int UplinkAllocation::dmrs_pair_symbol(int pair) const {
    constexpr int two_pairs[]{2, 10}, four_pairs[]{2, 5, 8, 11};
    const int pairs = dmrs_symbols / 2;
    if (pair < 0 || pair >= pairs) throw std::invalid_argument("DM-RS pair outside the configuration");
    return pairs == 1 ? dmrs_first_symbol : pairs == 2 ? two_pairs[pair] : four_pairs[pair];
}

/// @brief Number of normal-CP slots per $10\text{ ms}$ radio frame: $N_{\mathrm{slot}}^{\mathrm{frame},\mu} = 10 \times 2^{\mu}$.
int UplinkAllocation::slots_per_frame() const {
    if (numerology < 1 || numerology > 3)
        throw std::invalid_argument("Supported normal-CP numerologies are 1, 2 and 3");
    return 10 * (1 << numerology);
}

/// @brief Subcarrier spacing $\Delta f = 15\text{ kHz} \times 2^{\mu}$ in Hz.
double UplinkAllocation::spacing_hz() const {
    const int slots_per_subframe = slots_per_frame() / 10;
    return 15000.0 * slots_per_subframe;
}

/// @brief Slot duration $T_{\mathrm{slot}} = 10\text{ ms} / N_{\mathrm{slot}}^{\mathrm{frame},\mu}$ in seconds.
double UplinkAllocation::slot_seconds() const {
    return 0.010 / slots_per_frame();
}

/// @brief Total scheduled PUSCH data resource elements $N_{\mathrm{RE}}$ across the grant.
///
/// With both Type-1 CDM groups reserved without data (`numCDMGroupsWithoutData = 2`),
/// all $12$ subcarriers of every DM-RS OFDM symbol are excluded from PUSCH data mapping,
/// leaving $N'_{\mathrm{RE}} = 12 (N_{\mathrm{symb}}^{\mathrm{slot}} - S_{\mathrm{p}})$ data REs per PRB, capped at $156$ per PRB
/// per TS 38.214 Section 6.1.4.2 / Section 5.1.3.2.
int UplinkAllocation::data_re() const {
    validate();
    return prbs * std::min(156, 12 * symbols - 12 * dmrs_symbols);
}

// ============================================================================
// PUSCH MCS Lookup & Small Transport-Block Sizing (TS 38.214 Section 5.1.3)
// ============================================================================

/// @brief Look up modulation order $Q_m$ and scaled target code rate $R \times 1024$
///        from TS 38.214 Table 5.1.3.1-1 (up to 64-QAM) or Table 5.1.3.1-2 (up to 256-QAM).
Mcs standard_mcs(McsTable table, int index) {
    struct Entry { int qm; double rate_times_1024; };
    // TS 38.214 Table 5.1.3.1-1 (64-QAM table, non-reserved indices 0..28).
    constexpr Entry table1[]{
        {2, 120}, {2, 157}, {2, 193}, {2, 251}, {2, 308}, {2, 379}, {2, 449}, {2, 526}, {2, 602}, {2, 679},
        {4, 340}, {4, 378}, {4, 434}, {4, 490}, {4, 553}, {4, 616}, {4, 658},
        {6, 438}, {6, 466}, {6, 517}, {6, 567}, {6, 616}, {6, 666}, {6, 719}, {6, 772}, {6, 822}, {6, 873}, {6, 910}, {6, 948}};
    // TS 38.214 Table 5.1.3.1-2 (256-QAM table, non-reserved indices 0..27; includes half-integers 682.5 and 916.5).
    constexpr Entry table2[]{
        {2, 120}, {2, 193}, {2, 308}, {2, 449}, {2, 602},
        {4, 378}, {4, 434}, {4, 490}, {4, 553}, {4, 616}, {4, 658},
        {6, 466}, {6, 517}, {6, 567}, {6, 616}, {6, 666}, {6, 719}, {6, 772}, {6, 822}, {6, 873},
        {8, 682.5}, {8, 711}, {8, 754}, {8, 797}, {8, 841}, {8, 885}, {8, 916.5}, {8, 948}};
    const bool first = table == McsTable::qam64;
    const int entries = first ? 29 : 28;
    if ((table != McsTable::qam64 && table != McsTable::qam256) || index < 0 || index >= entries) {
        throw std::invalid_argument("MCS index is reserved or outside the selected table");
    }
    const auto entry = first ? table1[index] : table2[index];
    return {table, index, entry.qm, entry.rate_times_1024};
}

/// @brief Look up one of the 16-QAM entries (`indices 10..16`) from TS 38.214 Table 5.1.3.1-1.
Mcs mcs_table1_16qam(int index) {
    if (index < 10 || index > 16) {
        throw std::invalid_argument("Initial mixed-rate profile supports table-1 MCS 10..16, all 16-QAM");
    }
    return standard_mcs(McsTable::qam64, index);
}

/// @brief Compute the standardized PUSCH transport block size $A$ via TS 38.214 Section 6.1.4.2 / 5.1.3.2.
///
/// Procedure for single-layer ($v = 1$) grants in the small-TBS regime ($N_{\mathrm{info}} \le 3824$):
/// 1. Compute intermediate unquantized information bits $N_{\mathrm{info}} = N_{\mathrm{RE}} \cdot Q_m \cdot R \cdot 1$.
/// 2. Compute step exponent $n = \max(3, \lfloor \log_2(N_{\mathrm{info}}) \rfloor - 6)$ and quantized target
///    $N'_{\mathrm{info}} = \max(24, 2^n \lfloor N_{\mathrm{info}} / 2^n \rfloor)$.
/// 3. Select the smallest TBS entry in TS 38.214 Table 5.1.3.2-1 that is $\ge N'_{\mathrm{info}}$.
int transport_block_size(const UplinkAllocation& allocation, const Mcs& mcs) {
    const auto expected = standard_mcs(mcs.table, mcs.index);
    if (mcs.bits_per_symbol != expected.bits_per_symbol || mcs.rate_times_1024 != expected.rate_times_1024) {
        throw std::invalid_argument("MCS fields differ from the selected standardized entry");
    }
    const double information = allocation.data_re() * mcs.bits_per_symbol * mcs.rate_times_1024 / 1024.0;
    if (!(information > 0.0) || information > 3824.0) {
        throw std::invalid_argument("Initial profile implements the small-TBS branch only");
    }
    const int exponent = std::max(3, static_cast<int>(std::floor(std::log2(information))) - 6);
    const int step = 1 << exponent;
    const int quantized = std::max(24, step * static_cast<int>(std::floor(information / step)));
    for (int size : small_transport_sizes) {
        if (size >= quantized) {
            return size;
        }
    }
    throw std::runtime_error("No supported transport size");
}

// ============================================================================
// Gold Sequence Generation & Gaussian MAC Capacity Benchmark
// ============================================================================

/// @brief Generate `length` bits of the 3GPP length-31 Gold sequence $c(n)$ (TS 38.211 Section 5.2.1).
///
/// Two 31-stage LFSRs are initialized with $x_1(0) = 1, x_1(1 \dots 30) = 0$ and
/// $\sum_{i=0}^{30} x_2(i) 2^i = c_{\mathrm{init}} \bmod 2^{31}$, stepped through $N_C = 1600$
/// warm-up shifts (`x_1(n+31) = x_1(n+3) + x_1(n) mod 2` and
/// `x_2(n+31) = x_2(n+3) + x_2(n+2) + x_2(n+1) + x_2(n) mod 2`), and XORed to produce
/// $c(n) = (x_1(n + N_C) + x_2(n + N_C)) \bmod 2$.
std::vector<std::uint8_t> gold_sequence(std::uint32_t initialization, std::size_t length) {
    if (length > 2000000) {
        throw std::invalid_argument("Gold sequence length exceeds the bounded profile");
    }
    std::uint32_t first = 1;
    std::uint32_t second = initialization & 0x7fffffffU;
    const auto advance = [&]() {
        const auto a = ((first >> 3) ^ first) & 1U;
        const auto b = ((second >> 3) ^ (second >> 2) ^ (second >> 1) ^ second) & 1U;
        first = (first >> 1) | (a << 30);
        second = (second >> 1) | (b << 30);
    };
    for (int warmup = 0; warmup < 1600; ++warmup) {
        advance();
    }
    std::vector<std::uint8_t> sequence(length);
    for (std::size_t bit = 0; bit < length; ++bit) {
        sequence[bit] = (first ^ second) & 1U;
        advance();
    }
    return sequence;
}

/// @brief Evaluate the perfect-CSIR Gaussian multiple-access channel sum capacity
///        $C_{\mathrm{sum}} = \log_2 \det\!\left(I_U + \frac{1}{\sigma^2} H^H H\right)$ in bits per complex RE.
///
/// By Sylvester's determinant identity, $\det(I_M + \sigma^{-2} H H^H) = \det(I_U + \sigma^{-2} H^H H)$,
/// reducing an $M \times M$ determinant ($M$ up to $1024$) to a $U \times U$ Cholesky factorization
/// ($L L^H = I_U + \sigma^{-2} H^H H$), from which $\log_2 \det(L L^H) = 2 \sum_{u=0}^{U-1} \log_2 L_{u,u}$.
double gaussian_mac_bits_per_re(const Matrix& channel, double noise_variance) {
    if (channel.rows == 0 || channel.columns == 0 ||
        !(noise_variance > 0.0) || !std::isfinite(noise_variance)) {
        throw std::invalid_argument("Gaussian MAC requires a channel and positive finite noise variance");
    }

    // Stream row-wise across M BS antennas to accumulate the lower triangle of H^H H.
    Matrix gram(channel.columns, channel.columns);
    for (std::size_t antenna = 0; antenna < channel.rows; ++antenna) {
        for (std::size_t u = 0; u < channel.columns; ++u) {
            const auto conjugate_gain = std::conj(channel(antenna, u));
            for (std::size_t v = 0; v <= u; ++v) {
                gram(u, v) += conjugate_gain * channel(antenna, v);
            }
        }
    }
    // Form G = I_U + (1 / sigma^2) H^H H as a full Hermitian positive-definite matrix.
    for (std::size_t u = 0; u < channel.columns; ++u) {
        for (std::size_t v = 0; v < u; ++v) {
            gram(u, v) /= noise_variance;
            gram(v, u) = std::conj(gram(u, v));
        }
        gram(u, u) = 1.0 + gram(u, u).real() / noise_variance;
    }
    const auto factor = cholesky_factor(gram);
    double bits = 0.0;
    for (std::size_t u = 0; u < channel.columns; ++u) {
        bits += 2.0 * std::log2(factor(u, u).real());
    }
    return bits;
}

// ============================================================================
// Enhanced Type-1 DM-RS Pilot Synthesis (TS 38.211 Section 6.4.1.1)
// ============================================================================

/// @brief Synthesize the multi-port PUSCH DM-RS matrix $X_{\mathrm{p}} \in \mathbb{C}^{(S_{\mathrm{p}} F) \times U}$.
///
/// ### Detailed Orthogonal Port Multiplexing Architecture (Monograph Section 3.1)
/// Each double-symbol Type-1 DM-RS pair provides $16$ mutually orthogonal ports across every
/// 8-subcarrier bundle ($4$ comb-2 pilot tones per CDM group $\times$ $2$ OFDM symbols):
/// 1. **Gold Sequence Initialization (TS 38.211 Section 6.4.1.1.1):**
///    For OFDM symbol $l \in [0, 13]$ in slot $n_{\mathrm{s,f}}^{\mu}$ with scrambling identity
///    $N_{\mathrm{ID}} = \text{dmrs\_scrambling\_id}$ and $n_{\mathrm{SCID}} = 0$,
///    $$c_{\mathrm{init}} = \left(2^{17} (14 n_{\mathrm{s,f}}^{\mu} + l + 1)(2 N_{\mathrm{ID}} + 1) + 2 N_{\mathrm{ID}}\right) \bmod 2^{31}.$$
///    The QPSK base sequence $r(m) = \frac{1}{\sqrt{2}}\big[(1 - 2 c(2m)) + j(1 - 2 c(2m+1))\big]$
///    is indexed relative to common PRB 0 so that partial-band grants starting at `first_prb`
///    slice the exact standardized carrier sequence.
/// 2. **Port Decomposition (`user` $u \in [0, U-1]$):**
///    - **Comb-2 CDM Group** $\lambda = \lfloor (u \bmod 4) / 2 \rfloor \in \{0, 1\}$:
///      assigns even common subcarriers ($\lambda = 0$) or odd common subcarriers ($\lambda = 1$),
///      achieving exact frequency-division isolation between the two CDM groups.
///    - **Length-2 Time-Domain OCC (TD-OCC)** $w_t(l') \in \{+1, -1\}$ for $l' \in \{0, 1\}$:
///      controlled by `time_cover = (u % 8) / 4`, yielding $[+1, +1]$ for ports $\{0..3, 8..11\}$
///      and $[+1, -1]$ for ports $\{4..7, 12..15\}$ within each double-symbol pair.
///    - **Length-4 Frequency-Domain OCC (FD-OCC / Cyclic Shift)** $w_f(k') = e^{j \frac{\pi}{2} c_f k'}$
///      for $k' \in \{0, 1, 2, 3\}$ across the 4 comb tones of an 8-subcarrier bundle:
///      controlled by `frequency_cover` $c_f = 2 (u \bmod 2) + \lfloor (u \bmod 16) / 8 \rfloor \in \{0, 1, 2, 3\}$.
///      Legacy Release-15 ports `0..7` use $c_f \in \{0, 2\}$ ($\pm 1$ alternating sign), while
///      Release-16/18 enhanced Type-1 ports `8..15` add the quadrature ramps $c_f \in \{1, 3\}$,
///      splitting the comb-2 unambiguous delay domain $[0, \frac{1}{2 \Delta f})$ into four
///      disjoint delay windows of width $\frac{1}{8 \Delta f}$ ($4.17\,\mu\text{s}$ at $30\text{ kHz}$ SCS).
///    - **Inter-Pair Walsh-Hadamard Cover (`pair_cover = u / 16`):**
///      For high-rank research configurations ($16 < U \le 64$ with $S_{\mathrm{p}} \in \{4, 8\}$),
///      port $u \ge 16$ reuses intra-pair port $u \bmod 16$ multiplied by the Hadamard sign
///      $(-1)^{\operatorname{popcount}((u / 16) \,\&\, p)}$ on pair index $p \in [0, S_{\mathrm{p}}/2 - 1]$,
///      preserving exact $U$-port orthogonality on channels that are static across the slot.
/// 3. **EPRE Scaling (TS 38.214 Table 6.2.2-1):**
///    With two CDM groups without data, DM-RS EPRE is boosted by literal $+3\text{ dB}$ over data
///    on each occupied comb subcarrier ($\beta_{\mathrm{DMRS}} = 10^{3/20}$), compensating the 50%
///    comb sparsity so per-symbol pilot energy closely matches data symbol energy.
Matrix dmrs_pilots(const UplinkAllocation& allocation, std::size_t users, int slot_in_frame) {
    allocation.validate();
    if (users < 1 || users > static_cast<std::size_t>(allocation.dmrs_ports())
        || slot_in_frame < 0 || slot_in_frame >= allocation.slots_per_frame()) {
        throw std::invalid_argument("Invalid DM-RS user count or slot number for this numerology");
    }
    const int subcarriers = 12 * allocation.prbs;
    // Combine QPSK 1/sqrt(2) normalization with TS 38.214's literal +3 dB EPRE boost 10^(3/20).
    const double amplitude = std::pow(10.0, 3.0 / 20.0) / std::sqrt(2.0);
    Matrix pilots(allocation.dmrs_symbols * subcarriers, users);

    for (int row_symbol = 0; row_symbol < allocation.dmrs_symbols; ++row_symbol) {
        // Map pilot-only symbol row `row_symbol` to double-symbol pair index and intra-pair offset `time` in {0, 1}.
        const int pair = row_symbol / 2, time = row_symbol % 2;
        const int symbol = allocation.dmrs_pair_symbol(pair) + time;
        const std::uint64_t identity = allocation.dmrs_scrambling_id;

        // TS 38.211 Section 6.4.1.1.1 Gold sequence seed c_init (with n_SCID = 0).
        // Two bits per comb-2 QPSK symbol across (first_prb + prbs) PRBs require 12 * (first_prb + prbs) Gold bits.
        const auto initialization = static_cast<std::uint32_t>(((1ULL << 17)
            * (14 * slot_in_frame + symbol + 1) * (2 * identity + 1) + 2 * identity) & 0x7fffffffULL);
        const auto bits = gold_sequence(initialization, 12 * (allocation.first_prb + allocation.prbs));

        for (std::size_t user = 0; user < users; ++user) {
            // Decode Type-1 port indices: comb group in {0, 1}, TD-OCC in {0, 1}, FD-OCC cyclic shift in {0, 1, 2, 3}.
            const int base = static_cast<int>(user) % 8;
            const int group = (base % 4) / 2;
            const int time_cover = base / 4;
            const int frequency_cover = 2 * (base % 2) + static_cast<int>(user % 16) / 8;

            // Inter-pair Walsh-Hadamard cover across double-symbol pairs: (-1)^popcount(pair_cover & pair).
            const int pair_cover = static_cast<int>(user) / 16;
            int overlap = pair_cover & pair, parity = 0;
            for (; overlap; overlap &= overlap - 1) parity ^= 1;
            const double pair_sign = parity ? -1.0 : 1.0;

            // Sweep 8-subcarrier FD-OCC bundles across the carrier (3 bundles per 2 PRBs = 1.5 bundles/PRB -> 2 * carrier_prbs upper bound)
            // and retain subcarriers landing inside the scheduled grant [12 * first_prb, 12 * (first_prb + prbs)).
            for (int bundle = 0; bundle < 2 * allocation.carrier_prbs; ++bundle) {
                for (int position = 0; position < 4; ++position) {
                    const int common_subcarrier = 8 * bundle + 2 * position + group;
                    const int local = common_subcarrier - 12 * allocation.first_prb;
                    if (local < 0 || local >= subcarriers) {
                        continue;
                    }
                    const int sequence_index = 4 * bundle + position;
                    const Complex qpsk{1.0 - 2.0 * bits[2 * sequence_index],
                                       1.0 - 2.0 * bits[2 * sequence_index + 1]};
                    const double time_sign = (time_cover * time) % 2 == 0 ? 1.0 : -1.0;
                    const Complex frequency = std::polar(1.0, pi / 2 * frequency_cover * position);
                    // TS 38.214's literal -3 dB data/DM-RS EPRE ratio gives
                    // beta = 10^(3/20). Retain that convention explicitly rather
                    // than silently replacing 3 dB with 10*log10(2).
                    pilots(row_symbol * subcarriers + local, user) = amplitude * qpsk * time_sign * pair_sign * frequency;
                }
            }
        }
    }
    return pilots;
}

// ============================================================================
// Flat-Slot Multi-User Pilot Channel & Noise Estimation (Monograph Section 3.2)
// ============================================================================

/// @brief Estimate a flat-fading MIMO channel $\hat{H} \in \mathbb{C}^{M \times U}$ and
///        unbiased thermal noise variance $\hat{\sigma}^2$ from received DM-RS pilots.
///
/// Forms the $U \times U$ pilot Gram matrix $G_{\mathrm{p}} = X_{\mathrm{p}}^H X_{\mathrm{p}}$ once,
/// computes its lower Cholesky factor $L_{\mathrm{p}} L_{\mathrm{p}}^H = G_{\mathrm{p}}$, and for each
/// BS receive antenna $m \in [0, M-1]$ solves $L_{\mathrm{p}} L_{\mathrm{p}}^H \hat{h}_m = X_{\mathrm{p}}^H y_{\mathrm{p},m}$.
/// The residual energy $\|y_{\mathrm{p},m} - X_{\mathrm{p}} \hat{h}_m\|_2^2$ summed across all $M$ antennas is
/// divided by the residual degrees of freedom $M (N_{\mathrm{p}} - U)$ and floored at $10^{-15}$.
FlatChannelEstimate estimate_flat_channel(const Matrix& pilots, const Matrix& received) {
    if (pilots.rows != received.rows || pilots.columns < 1 || pilots.rows <= pilots.columns
        || received.columns < 1) {
        throw std::invalid_argument("Invalid DM-RS estimation dimensions");
    }
    const Matrix gram = multiply(hermitian(pilots), pilots);
    const Matrix lower = cholesky_factor(gram);
    FlatChannelEstimate estimate{Matrix(received.columns, pilots.columns), 0.0};
    for (std::size_t antenna = 0; antenna < received.columns; ++antenna) {
        std::vector<Complex> matched(pilots.columns);
        for (std::size_t user = 0; user < pilots.columns; ++user) {
            for (std::size_t re = 0; re < pilots.rows; ++re) {
                matched[user] += std::conj(pilots(re, user)) * received(re, antenna);
            }
        }
        const auto fitted = solve_cholesky(lower, matched);
        for (std::size_t user = 0; user < pilots.columns; ++user) {
            estimate.channel(antenna, user) = fitted[user];
        }
        for (std::size_t re = 0; re < pilots.rows; ++re) {
            Complex error = received(re, antenna);
            for (std::size_t user = 0; user < pilots.columns; ++user) {
                error -= pilots(re, user) * fitted[user];
            }
            estimate.thermal_variance += std::norm(error);
        }
    }
    estimate.thermal_variance /= received.columns * (pilots.rows - pilots.columns);
    estimate.thermal_variance = std::max(1e-15, estimate.thermal_variance);
    return estimate;
}

// ============================================================================
// Transport-Block Coding, RV0 Rate Matching, Interleaving & Scrambling (TS 38.212)
// ============================================================================

/// @brief Select LDPC base graph `1` or `2` for UL-SCH per TS 38.212 Section 6.2.2:
///        BG2 if $A \le 292$, or ($A \le 3824$ and $R \le 0.67$), or $R \le 0.25$; otherwise BG1.
int ldpc_base_graph(int payload_bits, double target_rate) {
    const bool bg2 = payload_bits <= 292 || (payload_bits <= 3824 && target_rate <= 0.67) || target_rate <= 0.25;
    return bg2 ? 2 : 1;
}

/// @brief Construct a single-code-block 3GPP NR QC-LDPC `CodeBank` (`A <= 3824`).
///
/// ### Step-by-Step Standards Pipeline (Monograph Section 7.1)
/// 1. **TB-CRC & Segmentation Check (TS 38.212 Section 6.2.1 / 5.2.2):**
///    For $A \le 3824$, a 16-bit CRC (`CRC16`) is appended ($B = A + 16 \le 3840$) with a
///    single code block ($C = 1$, no CB-CRC24B segmentation).
/// 2. **Lifting Size Selection (TS 38.212 Section 5.2.2):**
///    Sets effective systematic column budget $K_b = 22$ for BG1, or $K_b \in \{10, 9, 8, 6\}$
///    for BG2 depending on $B > 640, 560, 192$, and finds the minimum lifting size $Z_c$ across
///    all eight Table 5.3.2-1 sets satisfying $K_b Z_c \ge B$, recording its set index $i_{\mathrm{LS}}$
///    for cyclic-shift table lookup (`edge[2 + selected_set] % Z_c`).
/// 3. **Shortening Filler & Punctured Core (TS 38.212 Section 5.3.2 / 5.4.2.1):**
///    Mother-codeword systematic width is $K = 22 Z_c$ (BG1) or $K = 10 Z_c$ (BG2), with
///    indices $[B, K)$ marked as known `<NULL>` filler bits (infinite $+L$ prior in the decoder).
///    The first $2 Z_c$ variable nodes are always punctured; the RV0 circular buffer (`valid`)
///    collects all non-filler mother-codeword indices in $[2 Z_c, n_b Z_c)$.
/// 4. **Bit Interleaving & PUSCH Data Scrambling (TS 38.212 Section 5.4.2.2; TS 38.211 Section 6.3.1.1):**
///    Applies the rectangular $(E / Q_m) \times Q_m$ row-write / column-read bit interleaver
///    (`mapping[qm * (bit % columns) + bit / columns] = valid[bit]`) and precomputes the UE-specific
///    PUSCH Gold scrambling sequence with $c_{\mathrm{init}} = n_{\mathrm{RNTI}} \cdot 2^{15} + n_{\mathrm{ID}}$,
///    plus an all-zero-payload reference codeword and the lifted CSR parity-check graph.
CodeBank make_code_bank(int payload_bits, int transmitted_bits, int qm,
                        double target_rate, std::uint16_t rnti, int scrambling_id) {
    if (payload_bits < 24 || payload_bits > 3824 || payload_bits % 8 != 0
        || (qm != 2 && qm != 4 && qm != 6 && qm != 8)
        || transmitted_bits < 1 || transmitted_bits > 2000000 || transmitted_bits % qm != 0
        || !(target_rate > 0.0 && target_rate < 1.0)
        || rnti == 0 || scrambling_id < 0 || scrambling_id > 1023) {
        throw std::invalid_argument("Unsupported single-block LDPC coding profile");
    }
    const int base_graph = ldpc_base_graph(payload_bits, target_rate);
    CodeBank bank;
    bank.payload_bits = payload_bits;
    auto& config = bank.encoder;
    config.mb = base_graph == 1 ? 46 : 42;
    config.nb = base_graph == 1 ? 68 : 52;
    config.qm = qm;
    config.E = transmitted_bits;
    config.C = 1;
    config.crc_bits = 16;
    config.B = payload_bits + 16;

    // TS 38.212 Section 5.2.2: K_b is 22 for BG1; for BG2 it steps through {10, 9, 8, 6} by B.
    const int selection_columns = base_graph == 1 ? 22
        : config.B > 640 ? 10 : config.B > 560 ? 9 : config.B > 192 ? 8 : 6;
    int selected_set = -1;
    config.Z = std::numeric_limits<int>::max();
    for (int set = 0; set < 8; ++set) {
        for (int lifting : lifting_sets[set]) {
            if (lifting > 0 && lifting * selection_columns >= config.B && lifting < config.Z) {
                config.Z = lifting;
                selected_set = set;
            }
        }
    }
    if (selected_set < 0) {
        throw std::runtime_error("No valid lifting size");
    }

    // BG2 always carries 10 systematic columns in the mother graph, padding [B, 10*Z) with filler bits.
    config.K = (base_graph == 1 ? 22 : 10) * config.Z;
    bank.variables = config.nb * config.Z;
    config.base_graph.assign(config.mb * config.nb, -1);
    const auto place = [&](const auto& edges) {
        for (const auto& edge : edges) {
            config.base_graph[edge[0] + edge[1] * config.mb] = edge[2 + selected_set] % config.Z;
        }
    };
    if (base_graph == 1) {
        place(bg1_edges);
    } else {
        place(bg2_edges);
    }

    // Mark shortened systematic positions [B, K) as filler bits and build the RV0 circular buffer.
    config.filler.resize(config.K);
    for (int bit = config.B; bit < config.K; ++bit) {
        config.filler[bit] = 1;
    }
    std::vector<std::int32_t> valid;
    for (int bit = 2 * config.Z; bit < bank.variables; ++bit) {
        if (bit >= config.K || !config.filler[bit]) {
            valid.push_back(bit);
        }
    }
    if (transmitted_bits > static_cast<int>(valid.size())) {
        throw std::invalid_argument("RV0 rate matching without repetition requires E not above the circular buffer");
    }

    // Populate the modulation-specific scrambling vector, TS 38.212 5.4.2.2 rectangular bit interleaver,
    // and scrambled all-zero reference codeword.
    CodeProfile profile;
    profile.bits_per_symbol = qm;
    profile.scramble = gold_sequence((static_cast<std::uint32_t>(rnti) << 15) + scrambling_id, transmitted_bits);
    profile.mapping.resize(transmitted_bits);
    const int columns = transmitted_bits / qm;
    for (int bit = 0; bit < transmitted_bits; ++bit) {
        profile.mapping[qm * (bit % columns) + bit / columns] = valid[bit];
    }
    bank.reference_payload.resize(payload_bits / 8);
    TransportEncoder encoder(config);
    profile.reference_transmission = encoder.encode(bank.reference_payload.data(), bank.reference_payload.size());
    for (int bit = 0; bit < transmitted_bits; ++bit) {
        profile.reference_transmission[bit] ^= profile.scramble[bit];
    }
    bank.profiles.push_back(std::move(profile));
    build_check_graph(bank);
    return bank;
}

/// @brief Build one UE's `CodeBank` from the PUSCH resource-grid allocation, standardized MCS index,
///        UE RNTI, and MCS table (`E = allocation.data_re() * Q_m`).
CodeBank make_user_bank(const UplinkAllocation& allocation, int mcs_index, std::uint16_t rnti, McsTable table) {
    const auto mcs = standard_mcs(table, mcs_index);
    return make_code_bank(transport_block_size(allocation, mcs), allocation.data_re() * mcs.bits_per_symbol,
                          mcs.bits_per_symbol, mcs.rate_times_1024 / 1024.0, rnti, allocation.data_scrambling_id);
}

} // namespace isac::mimo::nr
