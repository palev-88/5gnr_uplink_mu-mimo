// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
/// @file mimo_simulation.cpp
/// @brief 3GPP NR PUSCH transport-block encoding validation, RNTI Gold
///        descrambling, rate-matching / bit-interleaving recovery, row-layered
///        QC-LDPC belief-propagation dispatch (`SPA`, `MS`, `NMS`, `OMS`),
///        syndrome early-stopping, CRC-16 verification, and memory telemetry.
///
/// ### Signal-Processing & Decoding Pipeline Overview
/// 1. **QC-LDPC Graph Expansion (`read_code_bank`):**
///    Reads the 3GPP TS 38.212 base graph (**BG1**: $m_b = 46, n_b = 68, K_b = 22$;
///    **BG2**: $m_b = 42, n_b = 52, K_b = 10$) and lifting factor $Z \in [1, 384]$.
///    Each non-negative entry $V_{r,c} \in [0, Z - 1]$ represents a $Z \times Z$
///    right-circulant permutation block connecting lifted check row $r Z + z$
///    ($0 \le z < Z$) to lifted variable node $c Z + (z + V_{r,c}) \bmod Z$.
/// 2. **Tx Bit-Interleaved Coded Modulation & Gold Scrambling (`encode_user`):**
///    Draws $A$ random payload bits, attaches the 16-bit TS 38.212 Clause 5.1
///    transport CRC ($g_{\text{CRC16}}(D) = D^{16} + D^{12} + D^5 + 1$, hex
///    `0x1021`), encodes the $n_b Z$-bit QC-LDPC mother codeword via
///    `TransportEncoder` (puncturing `[0, 2Z)` and skipping `<NULL>` filler bits),
///    applies $Q_m$-row rectangular bit interleaving, and XOR-scrambles with the
///    UE's TS 38.211 RNTI/Cell-ID Gold sequence $c_i \in \{0, 1\}$.
/// 3. **Rx Rate Recovery, Filler Pinning & Descrambling (`UserDecoder::decode`):**
///    - Initializes all $n_b Z$ variable channel LLRs to `0.0` (automatically
///      assigning neutral $0$ LLR to the mandatory $2Z$ punctured columns and
///      any untransmitted high-order parity columns).
///    - Pins shortened `<NULL>` filler positions ($K' \le k < K$, known
///      deterministically to equal `0` at both Tx and Rx) to $+50.0$ LLR
///      (or $+\infty$ in unclipped `COIL` mode).
///    - Reverses Gold scrambling via $L_{\text{descr}, i} = (1 - 2 c_i) L_{\text{det}, i}$,
///      symmetrically clamps each detector LLR to $[-\text{clip}, +\text{clip}]$,
///      and accumulates (`+=`) into `profile.mapping[i]` to undo $Q_m$-row bit
///      interleaving and perform exact log-likelihood Chase combining if repeated.
/// 4. **Row-Layered Belief Propagation (TDMP) & Verification:**
///    Dispatches each UE's codeword to the row-layered (Turbo-Decoding Message
///    Passing) kernels in `mimo_study.cpp`:
///    - `SPA` (`mimo_ldpc_final_clipped` / `mimo_ldpc_sum_product`),
///    - $Z$-circulant SIMD `NMS` ($\alpha = 0.75$, or $\alpha = 1.0$ for unscaled
///      `MS`) and `OMS` ($\beta = 0.5$, or $\beta = 0.0$ for unscaled `MS`) via
///      `mimo_ldpc_min_sum_qc`, using 2-minimum $(m_1, m_2, \text{argmin})$
///      check-node updates and optional zero-syndrome early stopping,
///    followed by independent parity-syndrome and CRC-16 checks.
#include "nr_mimo/mimo_simulation.hpp"
#include "nr_mimo/mimo_study_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace isac::mimo {
namespace {

// =============================================================================
// 1. Binary Code-Bank Deserialization & TS 38.212 CRC-16 Verification Helpers
// =============================================================================

/// @brief Replicate a single `CodeBank` or `CodeProfile` pointer across `users`
///        homogeneous UEs ($1 \le U \le 64$).
template<typename Configuration>
std::vector<const Configuration*> repeated_configuration(const Configuration& value, std::size_t users) {
    if (users < 1 || users > 64) {
        throw std::invalid_argument("Invalid decoder user count");
    }
    return std::vector<const Configuration*>(users, &value);
}

/// @brief Read a little-endian 32-bit unsigned integer from a portable binary
///        `ISACMIM1` code-bank stream (configuration data, never stored runs).
std::uint32_t read_unsigned(std::istream& input) {
    std::uint32_t value = 0;
    for (int byte = 0; byte < 4; ++byte) {
        const int next = input.get();
        if (next < 0) {
            throw std::runtime_error("Truncated native code bank");
        }
        value |= static_cast<std::uint32_t>(next) << (8 * byte);
    }
    return value;
}

/// @brief Read and validate `count` unpacked binary values (`0` or `1`, one byte
///        each) from a binary code-bank stream.
std::vector<std::uint8_t> read_bits(std::istream& input, std::size_t count) {
    std::vector<std::uint8_t> values(count);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count));
    if (!input) {
        throw std::runtime_error("Truncated native bit array");
    }
    for (std::uint8_t value : values) {
        if (value > 1) {
            throw std::runtime_error("Invalid stored bit");
        }
    }
    return values;
}

/// @brief Verify the 3GPP TS 38.212 Clause 5.1 16-bit cyclic redundancy check
///        ($g_{\text{CRC16}}(D) = D^{16} + D^{12} + D^5 + 1$, polynomial `0x1021`)
///        on hard decisions $\hat{b}_k = \mathbb{I}(L_k < 0)$ over the $A$
///        systematic payload bits followed immediately by their 16 parity bits.
///
/// Clocking all $B = A + 16$ systematic-plus-CRC bits MSB-first through a
/// zero-initialized 16-bit LFSR yields zero final state (`state == 0`) if and
/// only if the received polynomial is divisible by $g_{\text{CRC16}}(D)$.
bool crc16_ok(const double* beliefs, int bits) {
    std::uint32_t state = 0;
    for (int bit = 0; bit < bits; ++bit) {
        const bool feedback = ((state >> 15) & 1U) != static_cast<unsigned>(beliefs[bit] < 0.0);
        state = (state << 1) & 0xffffU;
        if (feedback) {
            state ^= 0x1021U;
        }
    }
    return state == 0;
}

} // namespace

// =============================================================================
// 2. 3GPP NR QC-LDPC Code-Bank Loading, Graph Lifting & Encoder Self-Check
// =============================================================================

/// @brief Load a binary `ISACMIM1` code bank, validate 3GPP BG1/BG2 geometry,
///        and lift the $m_b \times n_b$ circulant shift table into CSR format.
CodeBank read_code_bank(std::istream& input) {
    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    if (!input || std::memcmp(magic.data(), "ISACMIM1", 8) != 0) {
        throw std::runtime_error("Invalid native MIMO code-bank header");
    }
    CodeBank bank;
    bank.encoder.mb = static_cast<int>(read_unsigned(input));
    bank.encoder.nb = static_cast<int>(read_unsigned(input));
    bank.encoder.Z = static_cast<int>(read_unsigned(input));
    bank.payload_bits = static_cast<int>(read_unsigned(input));
    const int filler_count = static_cast<int>(read_unsigned(input));
    const int profiles = static_cast<int>(read_unsigned(input));

    // Enforce 3GPP TS 38.212 BG2 (42 x 52, K_b = 10) or BG1 (46 x 68, K_b = 22)
    // and valid lifting size Z in [1, 384] with byte-aligned payload A >= 8.
    if (!((bank.encoder.mb == 42 && bank.encoder.nb == 52) || (bank.encoder.mb == 46 && bank.encoder.nb == 68))
        || bank.encoder.Z < 1 || bank.encoder.Z > 384 || bank.payload_bits < 8
        || bank.payload_bits % 8 != 0 || profiles < 1 || profiles > 4) {
        throw std::runtime_error("Invalid native code-bank geometry");
    }
    bank.encoder.K = (bank.encoder.nb - bank.encoder.mb) * bank.encoder.Z;
    bank.encoder.C = 1;
    bank.encoder.B = bank.payload_bits + 16;
    bank.encoder.crc_bits = 16;
    bank.variables = bank.encoder.nb * bank.encoder.Z;
    if (bank.encoder.B > bank.encoder.K || filler_count != bank.encoder.K) {
        throw std::runtime_error("Unsupported code-bank segmentation");
    }

    // Column-major mb x nb shift matrix: 0xFFFFFFFF deserializes to -1 (zero block);
    // non-negative entries give right-circulant shifts V_{r,c} mod Z in [0, Z - 1].
    bank.encoder.base_graph.resize(bank.encoder.mb * bank.encoder.nb);
    for (int& shift : bank.encoder.base_graph) {
        const std::uint32_t value = read_unsigned(input);
        shift = value == std::numeric_limits<std::uint32_t>::max() ? -1 : static_cast<int>(value);
        if (shift < -1 || shift >= bank.encoder.Z) {
            throw std::runtime_error("Invalid graph shift");
        }
    }
    bank.encoder.filler = read_bits(input, filler_count);
    bank.reference_payload.resize(bank.payload_bits / 8);
    input.read(reinterpret_cast<char*>(bank.reference_payload.data()),
               static_cast<std::streamsize>(bank.reference_payload.size()));
    if (!input) {
        throw std::runtime_error("Truncated reference payload");
    }

    // Load modulation-specific Gold scrambling sequences and RV0 interleaved maps
    // for QPSK (Q_m=2), 16-QAM (Q_m=4), 64-QAM (Q_m=6), and/or 256-QAM (Q_m=8).
    for (int index = 0; index < profiles; ++index) {
        CodeProfile profile;
        profile.bits_per_symbol = static_cast<int>(read_unsigned(input));
        const auto coded_bits = read_unsigned(input);
        if ((profile.bits_per_symbol != 2 && profile.bits_per_symbol != 4
             && profile.bits_per_symbol != 6 && profile.bits_per_symbol != 8)
            || coded_bits == 0 || coded_bits > 2000000 || coded_bits % profile.bits_per_symbol != 0) {
            throw std::runtime_error("Invalid stored modulation profile");
        }
        profile.scramble = read_bits(input, coded_bits);
        profile.mapping.resize(coded_bits);
        std::vector<bool> seen(bank.variables);
        for (std::int32_t& variable : profile.mapping) {
            variable = static_cast<std::int32_t>(read_unsigned(input));
            if (variable < 0 || variable >= bank.variables || seen[variable]) {
                throw std::runtime_error("Expected a unique in-range study rate map");
            }
            seen[variable] = true;
        }
        profile.reference_transmission = read_bits(input, coded_bits);
        bank.profiles.push_back(std::move(profile));
    }

    // Expand the mb x nb QC base graph into an explicit (mb * Z) x (nb * Z) CSR
    // parity-check graph: base row `row` and lift `lift` connect to lifted
    // variable `column * Z + (lift + shift) % Z`.
    bank.check_offsets.push_back(0);
    for (int row = 0; row < bank.encoder.mb; ++row) {
        for (int lift = 0; lift < bank.encoder.Z; ++lift) {
            for (int column = 0; column < bank.encoder.nb; ++column) {
                const int shift = bank.encoder.base_graph[row + column * bank.encoder.mb];
                if (shift >= 0) {
                    bank.check_variables.push_back(column * bank.encoder.Z + (lift + shift) % bank.encoder.Z);
                }
            }
            bank.check_offsets.push_back(static_cast<std::int32_t>(bank.check_variables.size()));
        }
    }
    return bank;
}

/// @brief Select the `CodeProfile` matching modulation order `bits_per_symbol` ($Q_m$).
const CodeProfile& select_profile(const CodeBank& bank, int bits_per_symbol) {
    for (const auto& profile : bank.profiles) {
        if (profile.bits_per_symbol == bits_per_symbol) {
            return profile;
        }
    }
    throw std::invalid_argument("Code bank has no requested modulation profile");
}

/// @brief Cross-check the native $O(N)$ dual-diagonal `TransportEncoder` against
///        the code bank's pre-verified golden transmission bit-for-bit.
void validate_native_encoder(const CodeBank& bank, const CodeProfile& profile) {
    TransportConfig config = bank.encoder;
    config.qm = profile.bits_per_symbol;
    config.E = static_cast<int>(profile.mapping.size());
    TransportEncoder encoder(config);
    const auto& encoded = encoder.encode(bank.reference_payload.data(), bank.reference_payload.size());
    for (std::size_t bit = 0; bit < encoded.size(); ++bit) {
        if ((encoded[bit] ^ profile.scramble[bit]) != profile.reference_transmission[bit]) {
            throw std::runtime_error("Native NR encoding differs from the saved code-bank reference");
        }
    }
}

/// @brief Generate one UE's random transport block, encode it through CRC-16 +
///        QC-LDPC + RV0 rate matching + $Q_m$ bit interleaving, and apply TS 38.211
///        RNTI Gold scrambling $\tilde{b}_i = b_i \oplus c_i$.
EncodedUser encode_user(const CodeBank& bank, const CodeProfile& profile,
                        TransportEncoder& encoder, std::mt19937_64& random) {
    std::vector<std::uint8_t> bytes(bank.payload_bits / 8);
    for (auto& byte : bytes) {
        byte = static_cast<std::uint8_t>(random() & 0xffU);
    }
    EncodedUser user;
    user.payload_bits.resize(bank.payload_bits);
    for (int bit = 0; bit < bank.payload_bits; ++bit) {
        user.payload_bits[bit] = (bytes[bit / 8] >> (7 - bit % 8)) & 1U;
    }
    user.transmitted_bits = encoder.encode(bytes.data(), bytes.size());
    for (std::size_t bit = 0; bit < user.transmitted_bits.size(); ++bit) {
        user.transmitted_bits[bit] ^= profile.scramble[bit];
    }
    return user;
}

/// @brief Convenience wrapper decoding all UEs once with a temporary `UserDecoder`.
DecodeResult decode_users(const CodeBank& bank, const CodeProfile& profile,
                          const std::vector<EncodedUser>& users,
                          const std::vector<Detection>& observations, int iterations) {
    UserDecoder decoder(bank, profile, users.size(), iterations);
    return decoder.decode(users, observations);
}

// =============================================================================
// 3. Reusable Multi-User Rate Recovery & Row-Layered QC-LDPC Decoder
// =============================================================================

/// @brief Homogeneous constructor: all `users` UEs share one `CodeBank` and `CodeProfile`.
UserDecoder::UserDecoder(const CodeBank& bank, const CodeProfile& profile,
                         std::size_t users, int iterations, std::size_t layers_per_user)
    : UserDecoder(repeated_configuration(bank, users),
                  repeated_configuration(profile, users), iterations, layers_per_user) {}

/// @brief Heterogeneous mixed-rate constructor: assembles both the block-diagonal
///        concatenated CSR graph (for joint SPA / archived COIL runs) and
///        per-UE local CSR / edge-message buffers (for independent TDMP sweeps).
UserDecoder::UserDecoder(std::vector<const CodeBank*> banks, std::vector<const CodeProfile*> profiles,
                         int iterations, std::size_t layers_per_user)
    : banks_(std::move(banks)), profiles_(std::move(profiles)), users_(banks_.size()),
      layers_per_user_(layers_per_user), iterations_(iterations), variables_(0) {
    if (users_ < 1 || users_ > 64 || profiles_.size() != users_ || iterations < 1 || iterations > 50) {
        throw std::invalid_argument("Invalid decoder user count or sweep budget");
    }
    // Single-UE multi-layer research fixtures map 1..16 spatial layers onto one
    // codeword; multi-UE PUSCH experiments assign one independent codeword per UE.
    if (layers_per_user_ < 1 || layers_per_user_ > 16 || (layers_per_user_ > 1 && users_ != 1)) {
        throw std::invalid_argument("Layered fixture requires one codeword and 1..16 layers");
    }
    offsets_.push_back(0);
    for (std::size_t user = 0; user < users_; ++user) {
        if (!banks_[user] || !profiles_[user]) {
            throw std::invalid_argument("Missing per-UE code configuration");
        }
        const CodeBank& bank = *banks_[user];
        const CodeProfile& profile = *profiles_[user];
        if (profile.bits_per_symbol != profiles_[0]->bits_per_symbol
            || profile.mapping.size() != profiles_[0]->mapping.size()) {
            throw std::invalid_argument("Mixed rates require a common QAM order and data allocation");
        }
        const int checks_per_user = static_cast<int>(bank.check_offsets.size() - 1);
        user_offsets_.push_back(variables_);
        for (int row = 0; row < checks_per_user; ++row) {
            for (int edge = bank.check_offsets[row]; edge < bank.check_offsets[row + 1]; ++edge) {
                indices_.push_back(static_cast<std::int32_t>(variables_ + bank.check_variables[edge]));
            }
            offsets_.push_back(static_cast<std::int32_t>(indices_.size()));
        }
        variables_ += bank.variables;
    }
    channel_.resize(variables_);
    final_beliefs_.resize(variables_);
    syndrome_.resize(iterations);

    // Cache local CSR arrays and size `edge_messages_` to the largest per-UE
    // edge count so per-UE min-sum decoding executes with zero heap allocations.
    std::size_t largest = 0;
    for (std::size_t user = 0; user < users_; ++user) {
        const CodeBank& bank = *banks_[user];
        local_offsets_.push_back(bank.check_offsets);
        local_indices_.push_back(bank.check_variables);
        largest = std::max(largest, bank.check_variables.size());
    }
    edge_messages_.resize(largest);
}

/// @brief Parse CLI check-node rule identifier (`spa`/`sum_product`,
///        `nms`/`normalized_min_sum`, or `oms`/`offset_min_sum`).
CheckRule parse_check_rule(const std::string& name) {
    if (name == "spa" || name == "sum_product") return CheckRule::sum_product;
    if (name == "nms" || name == "normalized_min_sum") return CheckRule::normalized_min_sum;
    if (name == "oms" || name == "offset_min_sum") return CheckRule::offset_min_sum;
    throw std::invalid_argument("Unknown LDPC check rule: " + name);
}

/// @brief Canonical string name of `rule` recorded in JSON campaign manifests.
std::string check_rule_name(CheckRule rule) {
    switch (rule) {
    case CheckRule::sum_product: return "sum_product";
    case CheckRule::normalized_min_sum: return "normalized_min_sum";
    case CheckRule::offset_min_sum: return "offset_min_sum";
    }
    throw std::invalid_argument("Unknown LDPC check rule");
}

/// @brief Validate and store TDMP check-node parameters ($\alpha \in (0, 1]$ for
///        `NMS` / unscaled `MS`, $\beta \ge 0$ for `OMS` / unscaled `MS`).
void UserDecoder::configure(const DecoderSettings& settings) {
    if (!(settings.normalization > 0.0) || settings.normalization > 1.0
        || !(settings.offset >= 0.0) || !std::isfinite(settings.offset))
        throw std::invalid_argument("Min-sum factor must lie in (0,1] and the offset must be nonnegative");
    settings_ = settings;
}

/// @brief Classify transport-block delivery under `crc_only` or `crc_and_parity`.
///
/// True BLER (`failed == true`) triggers whenever a block is rejected OR is
/// accepted with non-zero `errors` (an undetected CRC false-alarm event).
UserDecodeOutcome classify_transport(std::uint64_t errors, bool crc_ok, bool parity_ok, TransportAcceptance rule) {
    const bool accepted = crc_ok && (rule == TransportAcceptance::crc_only || parity_ok);
    return {errors, accepted, errors != 0 || !accepted, crc_ok, parity_ok};
}

/// @brief Execute rate recovery, RNTI Gold descrambling, `<NULL>` filler pinning,
///        row-layered belief propagation, and CRC-16 + parity verification.
///
/// ### Row-Layered TDMP Check Rules & Kernel Dispatch
/// Within each sweep $t = 1 \dots I_{\max}$, base rows $r_b = 0 \dots m_b - 1$
/// are processed sequentially (Turbo-Decoding Message Passing):
/// 1. Extrinsic subtraction: $q_{c \to v} = L_v - r_{c \to v}^{\text{old}}$.
/// 2. Check-to-variable update:
///    - **SPA**: $r_{c \to v}^{\text{new}} = \left(\prod_{v' \ne v}\operatorname{sgn}(q_{c \to v'})\right)\phi\!\left(\sum_{v' \ne v}\phi(\operatorname{clip}(|q_{c \to v'}|))\right)$.
///    - **NMS / MS**: Two-minimum scan finds $m_1 = \min_{v'} |q_{c \to v'}|$,
///      $v_{\min} = \arg\min_{v'} |q_{c \to v'}|$, and $m_2 = \min_{v' \ne v_{\min}} |q_{c \to v'}|$,
///      emitting $|r_{c \to v}^{\text{new}}| = \alpha \cdot (v = v_{\min} ? m_2 : m_1)$
///      ($\alpha = 0.75$ for `NMS`, $\alpha = 1.0$ for unscaled `MS`).
///    - **OMS / MS**: Uses the same $(m_1, m_2, v_{\min})$ scan with additive
///      shrinkage $|r_{c \to v}^{\text{new}}| = \max((v = v_{\min} ? m_2 : m_1) - \beta, 0)$
///      ($\beta = 0.5$ for `OMS`, $\beta = 0.0$ for unscaled `MS`).
/// 3. Immediate posterior write-back $L_v \leftarrow q_{c \to v} + r_{c \to v}^{\text{new}}$
///    exposes updated beliefs to subsequent check rows in the *same* sweep,
///    yielding $\approx 2\times$ faster convergence than flooding schedules.
/// 4. When `settings_.early_stop` is enabled, sweeps halt immediately once
///    hard decisions $\hat{c}_v = \mathbb{I}(L_v < 0)$ satisfy all $m_b Z$
///    lifted parity checks.
DecodeResult UserDecoder::decode(const std::vector<EncodedUser>& users,
                                 const std::vector<Detection>& observations,
                                 bool retain_payload_posteriors, TransportAcceptance acceptance, double decoder_clip) {
    if (!(decoder_clip > 0.0) || !std::isfinite(decoder_clip))
        throw std::invalid_argument("Invalid SPA clamp");
    const std::size_t count = users_;
    const int qm = profiles_[0]->bits_per_symbol;
    const std::size_t bits_per_user_observation = layers_per_user_ * qm;
    if (users.size() != count || observations.empty()
        || observations.size() * bits_per_user_observation != profiles_[0]->mapping.size()) {
        throw std::invalid_argument("Coded block dimensions differ from the prepared decoder");
    }
    const bool coil = std::any_of(observations.begin(), observations.end(),
        [](const Detection& observation) { return !observation.pair_couplings.empty(); });

    // Zero all mother-codeword variable LLRs (setting mandatory 2Z punctured
    // bits and untransmitted extension parity bits to neutral LLR = 0.0), then
    // pin known-zero <NULL> segmentation filler bits (K' <= bit < K) to +50.0
    // (or +infinity in wide COIL mode).
    std::fill(channel_.begin(), channel_.end(), 0.0);
    endpoints_.clear();
    couplings_.clear();
    for (std::size_t user = 0; user < count; ++user) {
        const CodeBank& bank = *banks_[user];
        if (users[user].payload_bits.size() != static_cast<std::size_t>(bank.payload_bits)) {
            throw std::invalid_argument("Payload truth length differs");
        }
        for (std::size_t bit = 0; bit < bank.encoder.filler.size(); ++bit) {
            if (bank.encoder.filler[bit]) {
                channel_[user_offsets_[user] + bit] = coil ? std::numeric_limits<double>::infinity() : 50.0;
            }
        }
    }

    // Undo TS 38.211 RNTI Gold scrambling (flipping LLR sign wherever c_i == 1)
    // and scatter-accumulate through `profile.mapping` to invert Q_m-row bit
    // interleaving and RV0 circular-buffer rate matching. Archived COIL edges
    // transform signs across both endpoint bits consistently.
    for (std::size_t re = 0; re < observations.size(); ++re) {
        const Detection& observation = observations[re];
        if (observation.llrs.size() != count * bits_per_user_observation
            || observation.pair_endpoints.size() != 2 * observation.pair_couplings.size()) {
            throw std::invalid_argument("Detector output differs from the user count");
        }
        for (std::size_t user = 0; user < count; ++user) {
            const CodeProfile& profile = *profiles_[user];
            for (std::size_t bit = 0; bit < bits_per_user_observation; ++bit) {
                const std::size_t transmitted = re * bits_per_user_observation + bit;
                const double sign = profile.scramble[transmitted] ? -1.0 : 1.0;
                const double llr = observation.llrs[user * bits_per_user_observation + bit] * sign;
                if (!std::isfinite(llr)) {
                    throw std::invalid_argument("Nonfinite detector field");
                }
                channel_[user_offsets_[user] + profile.mapping[transmitted]] +=
                    coil ? llr : std::clamp(llr, -decoder_clip, decoder_clip);
            }
        }
        for (std::size_t edge = 0; edge < observation.pair_couplings.size(); ++edge) {
            double sign = 1.0;
            for (int side = 0; side < 2; ++side) {
                const std::size_t local = observation.pair_endpoints[2 * edge + side];
                if (local >= count * bits_per_user_observation) {
                    throw std::invalid_argument("COIL endpoint is outside the user vector");
                }
                const std::size_t user = local / bits_per_user_observation;
                const CodeProfile& profile = *profiles_[user];
                const std::size_t transmitted = re * bits_per_user_observation + local % bits_per_user_observation;
                endpoints_.push_back(static_cast<std::int32_t>(user_offsets_[user] + profile.mapping[transmitted]));
                if (profile.scramble[transmitted]) {
                    sign = -sign;
                }
            }
            const double coupling = sign * observation.pair_couplings[edge];
            if (!std::isfinite(coupling)) {
                throw std::invalid_argument("Nonfinite COIL coupling");
            }
            couplings_.push_back(coupling);
        }
    }

    // Dispatch row-layered belief propagation:
    // - Unstopped SPA and coupled COIL call the historical joint CSR kernel
    //   `mimo_ldpc_final_clipped` for bit-identical legacy reproduction.
    // - Early-stopped SPA and all Min-Sum variants (`NMS`, `OMS`, unscaled `MS`)
    //   decode each UE independently, taking the Z-circulant vectorizable path
    //   `mimo_ldpc_min_sum_qc` whenever a valid 3GPP base graph (Z <= 384) exists.
    std::vector<int> sweeps(count, iterations_);
    const bool independent = !coil
        && (settings_.rule != CheckRule::sum_product || settings_.early_stop);
    if (!independent) {
        mimo_ldpc_final_clipped(variables_, static_cast<int>(offsets_.size() - 1), offsets_.data(), indices_.data(),
            channel_.data(), static_cast<int>(couplings_.size()), endpoints_.data(), couplings_.data(),
            iterations_, coil ? 2 : 0, final_beliefs_.data(), syndrome_.data(), decoder_clip);
    } else {
        for (std::size_t user = 0; user < count; ++user) {
            const CodeBank& bank = *banks_[user];
            const int checks = static_cast<int>(local_offsets_[user].size() - 1);
            const double* input = channel_.data() + user_offsets_[user];
            double* output = final_beliefs_.data() + user_offsets_[user];
            if (settings_.rule == CheckRule::sum_product) {
                sweeps[user] = mimo_ldpc_sum_product(bank.variables, checks, local_offsets_[user].data(),
                    local_indices_[user].data(), input, iterations_, settings_.early_stop, decoder_clip, output);
            } else {
                const bool normalized = settings_.rule == CheckRule::normalized_min_sum;
                const double param = normalized ? settings_.normalization : settings_.offset;
                if (!bank.encoder.base_graph.empty() && bank.encoder.Z > 0 && bank.encoder.Z <= 384) {
                    sweeps[user] = mimo_ldpc_min_sum_qc(bank.encoder.Z, bank.encoder.mb, bank.encoder.nb,
                        bank.encoder.base_graph.data(), input, iterations_, normalized ? 1 : 2,
                        param, settings_.early_stop, output, edge_messages_.data());
                } else {
                    sweeps[user] = mimo_ldpc_min_sum(bank.variables, checks, local_offsets_[user].data(),
                        local_indices_[user].data(), input, iterations_, normalized ? 1 : 2,
                        param, settings_.early_stop, output, edge_messages_.data());
                }
            }
            if (sweeps[user] < 1) throw std::runtime_error("LDPC kernel rejected its arguments");
        }
    }

    // Evaluate payload bit error count, full parity-check syndrome H * c_hat^T == 0,
    // and TS 38.212 CRC-16 (`0x1021`) remainder independently for every UE.
    //
    // Why `TransportAcceptance` separates `crc_only` from `crc_and_parity`:
    // In 3GPP BG1/BG2, extension rows r = 4 .. m_b - 1 contain degree-1 parity
    // variables p_r that participate in only a single check row. If an approximate
    // nonlinear detector emits one overconfident wrong-sign LLR (|L| >> 1) on a
    // transmitted degree-1 parity bit, that single extension check row can remain
    // unsatisfied after 10 sweeps even when all K_b Z systematic variables (and
    // therefore all A payload bits + 16 CRC bits) converged without error.
    // Recording both `parity_ok` and `crc_ok` lets diagnostic campaigns quantify
    // correct-payload parity rejections alongside standard 3GPP CRC delivery.
    const double* final = final_beliefs_.data();
    DecodeResult result;
    for (std::size_t user = 0; user < count; ++user) {
        const CodeBank& bank = *banks_[user];
        const int checks_per_user = static_cast<int>(bank.check_offsets.size() - 1);
        const double* beliefs = final + user_offsets_[user];
        if (retain_payload_posteriors) {
            result.payload_posteriors.insert(result.payload_posteriors.end(), beliefs, beliefs + bank.payload_bits);
        }
        std::uint64_t errors = 0;
        for (int bit = 0; bit < bank.payload_bits; ++bit) {
            errors += (beliefs[bit] < 0.0) != (users[user].payload_bits[bit] != 0);
        }
        bool parity_ok = true;
        for (int row = 0; row < checks_per_user; ++row) {
            bool parity = false;
            for (int edge = bank.check_offsets[row]; edge < bank.check_offsets[row + 1]; ++edge) {
                parity ^= beliefs[bank.check_variables[edge]] < 0.0;
            }
            parity_ok = parity_ok && !parity;
        }
        // Record both parity_ok and crc_ok even when parity fails: a degree-1
        // BG2 extension parity bit with an overconfident wrong-sign detector LLR
        // can fail its single check row while all A + 16 payload+CRC bits are exact.
        const bool crc_ok = crc16_ok(beliefs, bank.payload_bits + 16);
        auto outcome = classify_transport(errors, crc_ok, parity_ok, acceptance);
        outcome.decoder_sweeps = sweeps[user];
        result.users.push_back(outcome);
        result.payload_bit_errors += errors;
        result.failed_blocks += outcome.failed;
        result.accepted_wrong_blocks += errors != 0 && outcome.accepted;
        if (outcome.failed) {
            result.failed_user_mask |= std::uint64_t{1} << user;
        }
        if (errors != 0 && outcome.accepted) {
            result.accepted_wrong_user_mask |= std::uint64_t{1} << user;
        }
    }
    return result;
}

/// @brief Query Windows OS peak working-set and peak committed pagefile usage.
MemoryUsage process_memory() {
    MemoryUsage result;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) {
        throw std::runtime_error("Could not read process memory counters");
    }
    result.peak_working_set = counters.PeakWorkingSetSize;
    result.peak_commit = counters.PeakPagefileUsage;
#endif
    return result;
}

} // namespace isac::mimo
