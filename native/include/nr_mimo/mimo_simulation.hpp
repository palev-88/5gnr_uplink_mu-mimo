// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file mimo_simulation.hpp
/// @brief 3GPP TS 38.212 / TS 38.211 PUSCH code-bank configuration, per-UE
///        transport-block encoding, rate recovery, RNTI Gold descrambling, and
///        row-layered QC-LDPC belief-propagation decoding (`SPA`, `MS`, `NMS`,
///        `OMS`) with syndrome early-stopping and CRC-16 verification.
///
/// ### End-to-End 3GPP NR Uplink BICM Link Architecture
/// For each scheduled user equipment (UE) $u \in \{0, \dots, U - 1\}$, this
/// module bridges the per-resource-element (RE) soft-output MIMO detector
/// (`isac::mimo::Detector`) to the 3GPP NR transport-channel chain:
/// 1. **Base Graph & Lifting Geometry (TS 38.212 Clauses 5.2.2, 5.3.2, 6.2.2):**
///    - **BG1** ($m_b = 46$ check rows, $n_b = 68$ variable columns,
///      $K_b = n_b - m_b = 22$ systematic columns, mother rate $22/68 \approx 1/3$)
///      serves larger transport blocks and high target coding rates.
///    - **BG2** ($m_b = 42$, $n_b = 52$, $K_b = 10$ maximum systematic columns,
///      mother rate $10/52 \approx 1/5$) is selected when transport block size
///      $A \le 292$, when $A \le 3824$ with target coding rate $R \le 0.67$, or
///      whenever $R \le 0.25$.
///    - **Quasi-Cyclic Lifting ($Z$):** Chosen as the smallest $Z = a \cdot 2^j \in [2, 384]$
///      ($a \in \{2,3,5,7,9,11,13,15\}$, Table 5.3.2-1) such that $K_b Z \ge K'$,
///      yielding mother codeword length $N_{\text{var}} = n_b Z$ and $M_{\text{chk}} = m_b Z$
///      parity checks.
/// 2. **Puncturing, Filler Pinning, Bit Interleaving & Gold Scrambling:**
///    - The first $2Z$ high-degree systematic bits ($0 \le k < 2Z$) undergo
///      **mandatory $2Z$ puncturing** (never transmitted; initialized to `0.0`
///      extrinsic channel LLR at the receiver).
///    - Shortened segmentation **filler bits** (`<NULL>` at $K' \le k < K$) are
///      skipped during RV0 circular-buffer bit selection and pinned at the
///      receiver to $+50.0$ LLR favoring deterministic bit `0` (or $+\infty$
///      in unclipped COIL mode).
///    - Rate-matched bits are block-interleaved across $Q_m \in \{2, 4, 6, 8\}$
///      rows (TS 38.212 Clause 5.4.2.2) and XOR-scrambled by the UE/RNTI/Cell-ID
///      length-31 Gold sequence $c_i \in \{0, 1\}$ (TS 38.211 Clause 6.3.1.1);
///      at the receiver, descrambling flips detector LLR signs via
///      $L_{\text{ch}, i} = (1 - 2 c_i) L_{\text{det}, i}$ and accumulates soft
///      Chase-combined observations into the lifted variable buffer.
/// 3. **Row-Layered Belief Propagation (TDMP) & Transport Acceptance:**
///    - Supports floating-point reference **Sum-Product (`SPA`)** and
///      two-minimum $(m_1, m_2)$ row-layered **Min-Sum** variants: unscaled
///      **`MS`** ($\alpha = 1.0$ or $\beta = 0.0$), **Normalized Min-Sum (`NMS`,
///      default $\alpha = 0.75$)**, and **Offset Min-Sum (`OMS`, default
///      $\beta = 0.5$)**, with optional zero-syndrome early stopping
///      ($H \hat{\mathbf{c}}^T = \mathbf{0} \pmod 2$) and CRC-16 (`0x1021`)
///      transport-block verification.

#include "nr_mimo/ldpc_encoder.hpp"
#include "nr_mimo/mimo_detector.hpp"

#include <istream>
#include <random>

namespace isac::mimo {

/// @brief Modulation-specific rate-matching, bit-interleaving, and RNTI Gold
///        scrambling profile for one `CodeBank`.
///
/// Maps each transmitted slot bit $i \in \{0, \dots, E - 1\}$ to its unique
/// mother-codeword variable index `mapping[i]` $\in [2Z, n_b Z)$ (incorporating
/// mandatory $2Z$ puncturing, `<NULL>` filler skipping, and $Q_m$-row rectangular
/// bit interleaving) and stores the UE's pseudorandom Gold scrambling bit
/// `scramble[i]` $\in \{0, 1\}$.
struct CodeProfile {
    int bits_per_symbol = 0;                       ///< Modulation order $Q_m \in \{2, 4, 6, 8\}$ (QPSK to 256-QAM).
    std::vector<std::uint8_t> scramble;            ///< Per-bit TS 38.211 RNTI Gold sequence $c_i \in \{0, 1\}$ of length $E$.
    std::vector<std::int32_t> mapping;             ///< Interleaved rate-matching map: transmitted bit $i \mapsto$ variable $v \in [0, n_b Z)$.
    std::vector<std::uint8_t> reference_transmission; ///< Golden scrambled transmission for self-checking `TransportEncoder`.
};

/// @brief Complete 3GPP NR QC-LDPC code configuration, lifted CSR parity-check
///        graph, and modulation profiles for one UE transport block ($C = 1$).
struct CodeBank {
    TransportConfig encoder;                       ///< Base graph ($m_b, n_b$), lifting size $Z$, shift table, and filler mask.
    int payload_bits = 0;                          ///< Uncoded transport-block payload length $A = B - 16$ (excludes 16-bit CRC).
    int variables = 0;                             ///< Total mother-codeword variable nodes $N_{\text{var}} = n_b Z$.
    std::vector<std::int32_t> check_offsets;       ///< CSR row pointer array of length $m_b Z + 1$ for lifted $H$.
    std::vector<std::int32_t> check_variables;     ///< CSR column index array listing adjacent variable nodes per check row.
    std::vector<std::uint8_t> reference_payload;   ///< Packed golden payload bytes ($A / 8$) for bit-exact encoder validation.
    std::vector<CodeProfile> profiles;             ///< Available modulation/rate-matching profiles ($Q_m \in \{2, 4, 6, 8\}$).
};

/// @brief Deserialize a portable binary `ISACMIM1` code bank and expand its
///        $m_b \times n_b$ shift table into the $m_b Z \times n_b Z$ CSR graph.
CodeBank read_code_bank(std::istream& input);

/// @brief Look up the `CodeProfile` matching `bits_per_symbol` ($Q_m$).
const CodeProfile& select_profile(const CodeBank& bank, int bits_per_symbol);

/// @brief Verify bit-exact equivalence between the native $O(N)$ dual-diagonal
///        `TransportEncoder` and the golden `reference_transmission` stored in `profile`.
void validate_native_encoder(const CodeBank& bank, const CodeProfile& profile);

/// @brief Ground-truth payload bits and Gold-scrambled rate-matched slot bits
///        for one simulated UE in one PUSCH slot.
struct EncodedUser {
    std::vector<std::uint8_t> payload_bits;        ///< Uncoded MSB-first transport payload bits $\mathbf{a} \in \{0, 1\}^A$.
    std::vector<std::uint8_t> transmitted_bits;    ///< Scrambled, interleaved bits $\tilde{\mathbf{b}} \in \{0, 1\}^E$ fed to QAM mapper.
};

/// @brief Draw $A$ uniformly random payload bits from `random`, attach CRC-16,
///        QC-LDPC encode, rate-match/interleave to $E$ bits, and XOR-scramble.
EncodedUser encode_user(const CodeBank& bank, const CodeProfile& profile,
                        TransportEncoder& encoder, std::mt19937_64& random);

/// @brief Per-UE transport-block decoding and verification telemetry for one slot.
struct UserDecodeOutcome {
    std::uint64_t payload_bit_errors = 0; ///< Hamming distance between hard-decoded $\hat{\mathbf{a}}$ and true $\mathbf{a}$ ($0 \dots A$).
    bool accepted = false;                ///< `true` if block passes the active `TransportAcceptance` gate (`crc_only` or `crc_and_parity`).
    bool failed = false;                  ///< True BLER event: `!accepted || (payload_bit_errors != 0)` (counts undetected CRC false accepts).
    bool transport_crc_ok = false;        ///< `true` if the 16-bit TS 38.212 CRC-16 (`0x1021`) remainder over $A + 16$ hard bits is zero.
    bool codeword_parity_ok = false;      ///< `true` if all $m_b Z$ lifted parity-check equations satisfy $H \hat{\mathbf{c}}^T = \mathbf{0} \pmod 2$.
    int decoder_sweeps = 0;               ///< Number of executed row-layered LDPC sweeps in $[1, I_{\max}]$ for this UE's codeword.
};

/// @brief Check-node message-update rule for row-layered belief propagation
///        (Turbo-Decoding Message Passing, TDMP).
///
/// For check row $c$ with incoming variable-to-check extrinsic messages
/// $q_{c \to v} = L_v - r_{c \to v}^{\text{old}}$:
/// - `sum_product` (**SPA**): Exact hyperbolic-tangent / $\phi(x) = \log\frac{e^x+1}{e^x-1}$
///   update $r_{c \to v}^{\text{new}} = \left(\prod_{v' \ne v} \operatorname{sgn}(q_{c \to v'})\right) \phi\!\left(\sum_{v' \ne v} \phi(|q_{c \to v'}|)\right)$.
/// - `normalized_min_sum` (**NMS** / unscaled **MS**): Tracks the two smallest
///   magnitudes $m_1 \le m_2$ and $v_{\min} = \arg\min_v |q_{c \to v}|$, setting
///   $|r_{c \to v}^{\text{new}}| = \alpha \cdot (v = v_{\min} ? m_2 : m_1)$ with
///   $\alpha \in (0, 1]$ (`0.75` default; $\alpha = 1.0$ recovers unscaled **MS**).
/// - `offset_min_sum` (**OMS** / unscaled **MS**): Applies additive shrinkage
///   $|r_{c \to v}^{\text{new}}| = \max\big((v = v_{\min} ? m_2 : m_1) - \beta,\, 0\big)$
///   with $\beta \ge 0$ (`0.5` default; $\beta = 0.0$ recovers unscaled **MS**).
enum class CheckRule { sum_product, normalized_min_sum, offset_min_sum };

/// @brief Common row-layered QC-LDPC decoder configuration shared across all
///        compared MIMO detectors in a study campaign.
struct DecoderSettings {
    CheckRule rule = CheckRule::sum_product; ///< Check-node rule (`SPA`, `NMS`, or `OMS`).
    double normalization = 0.75;             ///< `NMS` multiplicative attenuation factor $\alpha \in (0, 1]$ (`1.0` = unscaled `MS`).
    double offset = 0.5;                     ///< `OMS` subtractive magnitude offset $\beta \ge 0$ (`0.0` = unscaled `MS`).
    bool early_stop = false;                 ///< Terminate each UE's sweeps as soon as its full $m_b Z$ parity syndrome vanishes.
};
CheckRule parse_check_rule(const std::string& name);
std::string check_rule_name(CheckRule rule);

/// @brief Transport-block delivery gate applied to final posterior hard decisions.
///
/// Both policies inspect identical final LDPC beliefs without altering iteration
/// dynamics. Under `crc_and_parity`, both CRC-16 and all $m_b Z$ parity checks
/// must pass; under `crc_only` (standard 3GPP MAC delivery), CRC-16 alone
/// governs acceptance so an isolated degree-1 BG2 extension-parity bit error
/// cannot discard an error-free transport payload.
enum class TransportAcceptance { crc_and_parity, crc_only };
UserDecodeOutcome classify_transport(std::uint64_t payload_errors, bool crc_ok,
                                     bool parity_ok, TransportAcceptance rule);

/// @brief Aggregated multi-user slot decoding outcome across all $U$ UEs.
struct DecodeResult {
    std::uint64_t payload_bit_errors = 0;       ///< Sum of payload bit errors across all $U$ UEs in this slot.
    std::uint64_t failed_blocks = 0;            ///< Number of UEs whose transport block failed (`!accepted || errors > 0`).
    std::uint64_t accepted_wrong_blocks = 0;    ///< Number of undetected CRC/parity false accepts (`accepted && errors > 0`).
    std::uint64_t failed_user_mask = 0;         ///< Bitmask: bit $u$ set iff UE $u$ failed ($U \le 64$).
    std::uint64_t accepted_wrong_user_mask = 0; ///< Bitmask: bit $u$ set iff UE $u$ suffered an undetected false accept.
    std::vector<double> payload_posteriors;     ///< Optional concatenated final payload LLRs ($U \times A$) for clip adaptation.
    std::vector<UserDecodeOutcome> users;       ///< Per-UE outcomes in constructor user order $0 \dots U - 1$.
};

/// @brief Convenience one-shot multi-UE decode using default `SPA` settings.
DecodeResult decode_users(const CodeBank& bank, const CodeProfile& profile,
                          const std::vector<EncodedUser>& users,
                          const std::vector<Detection>& observations, int iterations);

/// @brief Reusable zero-reallocation multi-user QC-LDPC rate-recovery and
///        row-layered belief-propagation decoder.
///
/// Preallocates both the concatenated multi-user CSR graph (used by joint SPA
/// and archived inter-UE `COIL` factor graphs) and per-UE local CSR / QC
/// workspaces (used by independent early-stopped `SPA` and $Z$-circulant
/// `NMS`/`OMS`). Referenced `CodeBank` and `CodeProfile` objects must outlive
/// the `UserDecoder` instance.
class UserDecoder {
public:
    /// @brief Construct a homogeneous multi-UE decoder where all `users` share
    ///        the same `bank` and `profile`.
    UserDecoder(const CodeBank& bank, const CodeProfile& profile,
                std::size_t users, int iterations, std::size_t layers_per_user = 1);

    /// @brief Construct a heterogeneous mixed-MCS multi-UE decoder with distinct
    ///        base graphs / code rates per UE sharing a common QAM order and RE grid.
    UserDecoder(std::vector<const CodeBank*> banks, std::vector<const CodeProfile*> profiles,
                int iterations, std::size_t layers_per_user = 1);

    /// @brief Descramble, de-interleave, pin `<NULL>` filler bits to $+50$ LLR,
    ///        run up to `iterations_` row-layered LDPC sweeps per UE, and verify
    ///        CRC-16 and parity checks.
    DecodeResult decode(const std::vector<EncodedUser>& users,
                        const std::vector<Detection>& observations,
                        bool retain_payload_posteriors = false,
                        TransportAcceptance acceptance = TransportAcceptance::crc_and_parity,
                        double decoder_clip = 50.0);

    /// @brief Read-only view of concatenated mother-codeword posterior LLRs
    ///        ($\sum_u n_{b,u} Z_u$) from the most recent `decode()` call.
    const std::vector<double>& final_beliefs() const noexcept { return final_beliefs_; }

    /// @brief Configure check-node rule (`SPA`, `NMS`, `OMS`), scaling/offset,
    ///        and syndrome early stopping for subsequent `decode()` calls.
    /// @note Archived coupled `COIL` observations always execute joint `SPA`
    ///       without early stopping because pairwise Ising edges couple UEs.
    void configure(const DecoderSettings& settings);
    const DecoderSettings& settings() const noexcept { return settings_; }

private:
    std::vector<const CodeBank*> banks_;
    std::vector<const CodeProfile*> profiles_;
    std::vector<int> user_offsets_;
    std::size_t users_;
    std::size_t layers_per_user_;
    int iterations_;
    int variables_;
    std::vector<std::int32_t> offsets_;
    std::vector<std::int32_t> indices_;
    std::vector<double> channel_;
    std::vector<double> final_beliefs_;
    std::vector<std::uint8_t> syndrome_;
    std::vector<std::int32_t> endpoints_;
    std::vector<double> couplings_;
    DecoderSettings settings_;
    // Per-UE local CSR copies and edge-message scratch for independent (optionally early-stopped) decoding.
    std::vector<std::vector<std::int32_t>> local_offsets_, local_indices_;
    std::vector<double> edge_messages_;
};

/// @brief Peak resident working-set and committed virtual memory (bytes) for
///        enforcing the 2 GB simulation campaign budget.
struct MemoryUsage {
    std::uint64_t peak_working_set = 0;
    std::uint64_t peak_commit = 0;
};
MemoryUsage process_memory();

} // namespace isac::mimo
