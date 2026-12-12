// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file ldpc_encoder.hpp
/// @brief 3GPP NR transport-block encoder (TS 38.212 5.1-5.4): CRC,
///        segmentation, QC-LDPC encoding and RV0 rate matching/interleaving.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nr_mimo {

/// Encoder configuration. Sizes follow TS 38.212 notation.
struct TransportConfig {
    int Z = 0;        ///< lifting size
    int K = 0;        ///< code-block length including filler bits (kb * Z)
    int C = 0;        ///< number of code blocks
    int B = 0;        ///< transport bits including the transport CRC
    int crc_bits = 0; ///< transport CRC length: 16 or 24
    int qm = 0;       ///< bits per modulation symbol: 2, 4, 6 or 8
    int E = 0;        ///< total rate-matched output bits (all code blocks)
    int mb = 0;       ///< base-graph rows: 46 (BG1) or 42 (BG2)
    int nb = 0;       ///< base-graph columns: 68 (BG1) or 52 (BG2)
    std::vector<int> base_graph;       ///< mb x nb shifts, column-major (row + column * mb); -1 = zero block
    std::vector<std::uint8_t> filler;  ///< C x K filler flags, filler[cb + k * C] for bit k of block cb
};

/// Allocation-free (after construction) NR transport encoder. Validates the
/// configuration and the base-graph core structure on construction.
class TransportEncoder {
public:
    explicit TransportEncoder(TransportConfig config);
    /// Encode `count` payload bytes (MSB first); returns the E rate-matched,
    /// interleaved bits (before scrambling). The reference stays valid until the next call.
    const std::vector<std::uint8_t>& encode(const std::uint8_t* bytes, std::size_t count);
    /// Bytes held by the internal buffers.
    std::size_t workspace_bytes() const;
    /// Mother codeword (nb * Z bits) of the last encoded code block.
    const std::vector<std::uint8_t>& last_mother_word() const noexcept { return word_; }

private:
    TransportConfig c_;
    int kb_ = 0;       // systematic base-graph columns
    int p0_shift_ = 0; // shift left on p0 after summing the four core rows
    std::vector<int> core_rows_, core_columns_, core_shifts_; // solve order of p1..p3
    std::vector<std::vector<int>> valid_; // transmittable circular-buffer positions per block
    std::vector<std::uint8_t> transport_, block_, word_, syndromes_, out_;
    void codeblock(); // LDPC-encode block_ into word_
};

} // namespace nr_mimo
