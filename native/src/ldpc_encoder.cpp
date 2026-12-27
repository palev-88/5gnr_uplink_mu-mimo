// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.

/// @file ldpc_encoder.cpp
/// @brief 3GPP TS 38.212 PUSCH/PDSCH transport-block encoder: CRC attachment
///        (Clause 5.1), code-block segmentation (Clause 5.2.2), linear-time
///        $O(N)$ dual-diagonal QC-LDPC encoding for BG1/BG2 (Clause 5.3.2), and
///        RV0 circular-buffer rate matching with $Q_m$-row bit interleaving
///        (Clause 5.4.2).
///
/// ### Dual-Diagonal $O(N)$ QC-LDPC Encoding Algebra (TS 38.212 Clause 5.3.2)
/// Let $Z \in [2, 384]$ ($Z = a \cdot 2^j$, Table 5.3.2-1) denote the lifting
/// size and $K_b = n_b - m_b \in \{22, 10\}$ the systematic column count for
/// **BG1** ($46 \times 68$, rate $22/68$) or **BG2** ($42 \times 52$, rate $10/52$).
/// Partitioning the codeword into systematic vector $\mathbf{u} \in \mathbb{F}_2^{K_b Z}$,
/// 4 core parity blocks $\mathbf{p}_{\text{core}} = [\mathbf{p}_0^T, \mathbf{p}_1^T, \mathbf{p}_2^T, \mathbf{p}_3^T]^T \in \mathbb{F}_2^{4Z}$,
/// and $m_b - 4$ extension parity blocks $\mathbf{p}_{\text{ext}} = [\mathbf{p}_4^T, \dots, \mathbf{p}_{m_b-1}^T]^T \in \mathbb{F}_2^{(m_b-4)Z}$
/// puts the lifted parity-check matrix $H \in \mathbb{F}_2^{m_b Z \times n_b Z}$
/// in the lower-block-triangular form:
///   $$H \begin{bmatrix} \mathbf{u} \\ \mathbf{p}_{\text{core}} \\ \mathbf{p}_{\text{ext}} \end{bmatrix}
///     = \begin{bmatrix}
///         A   & B   & 0 \\[0pt]
///         C_1 & C_2 & D_{\text{ext}}
///       \end{bmatrix}
///       \begin{bmatrix} \mathbf{u} \\ \mathbf{p}_{\text{core}} \\ \mathbf{p}_{\text{ext}} \end{bmatrix}
///     = \mathbf{0} \pmod 2,$$
/// where:
/// 1. **Core Bidiagonal ($B \in \mathbb{F}_2^{4Z \times 4Z}$) Cancellation for $\mathbf{p}_0$:**
///    In every 3GPP NR BG1/BG2 shift table ($i_{LS} \in \{0,\dots,7\}$), columns
///    $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3$ form a dual-diagonal (bidiagonal)
///    staircase in which each column appears in **exactly two** of the first four
///    base rows with zero shift ($I_Z$), whereas column $\mathbf{p}_0$ has weight 3
///    with two identical shifts that cancel modulo 2 and one surviving shift
///    $P^{s_0}$ ($s_0 = \text{p0\_shift\_}$). Summing the four core syndrome
///    equations $\mathbf{s}_r = \sum_{c=0}^{K_b-1} P^{V_{r,c}} \mathbf{u}_c$
///    ($r = 0,1,2,3$) over $\mathbb{F}_2$ annihilates $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3$:
///      $$P^{s_0} \mathbf{p}_0 = \mathbf{s}_0 \oplus \mathbf{s}_1 \oplus \mathbf{s}_2 \oplus \mathbf{s}_3
///        \quad \Longrightarrow \quad
///        p_0[(z + s_0) \bmod Z] = s_0[z] \oplus s_1[z] \oplus s_2[z] \oplus s_3[z].$$
/// 2. **Sequential Core Back-Substitution for $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3$:**
///    Once $\mathbf{p}_0$ is known, three of the four core rows successively
///    expose a single remaining unknown core parity block, determined directly
///    by constructor-verified elimination order `(core_rows_, core_columns_, core_shifts_)`.
/// 3. **Degree-1 Diagonal Extension Parity ($D_{\text{ext}} \cong I_{(m_b-4)Z}$):**
///    Rows $r = 4 \dots m_b - 1$ have zero entries to the right of diagonal
///    column $K_b + r$ and a single circulant block $P^{V_{r, K_b+r}}$ (shift 0,
///    i.e. $I_{(m_b-4)Z}$ in standard 3GPP tables) on the diagonal, yielding
///    each $\mathbf{p}_r$ in one forward pass in $O(|E_{\text{BG}}| \cdot Z) = O(N)$ XORs.
///
/// Crucially, `TransportEncoder`'s constructor verifies all three structural
/// properties directly on `config.base_graph` rather than assuming a table ID.
#include "nr_mimo/ldpc_encoder.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nr_mimo {
namespace {

/// @brief Throw `std::invalid_argument(message)` unless `condition` holds.
void need(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

/// @brief Multiply-accumulate a $Z \times Z$ right-circulant permutation matrix
///        $P^{\text{shift}}$ over $\mathbb{F}_2$:
///        `out[k] ^= in[(k + shift) mod Z]` for $k = 0 \dots Z - 1$.
///
/// Splitting the modulo wrap at `split = Z - shift` yields two branchless,
/// unit-stride loops without integer division.
void shift_xor(std::uint8_t* out, const std::uint8_t* in, int shift, int Z) {
    const int split = Z - shift;
    for (int k = 0; k < split; ++k) {
        out[k] ^= in[k + shift];
    }
    for (int k = split; k < Z; ++k) {
        out[k] ^= in[k - split];
    }
}

/// @brief Compute and append a `width`-bit 3GPP TS 38.212 Clause 5.1 cyclic
///        redundancy check (`CRC16` `0x1021`, `CRC24A` `0x864CFB`, or `CRC24B`
///        `0x800063`) using an MSB-first zero-initialized Galois LFSR.
void attach(std::vector<std::uint8_t>& bits, int width, std::uint32_t polynomial) {
    std::uint32_t state = 0;
    const std::uint32_t mask = (std::uint32_t(1) << width) - 1;
    for (auto bit : bits) {
        const bool feedback = ((state >> (width - 1)) ^ bit) != 0;
        state = (state << 1) & mask;
        if (feedback) {
            state ^= polynomial;
        }
    }
    for (int k = width - 1; k >= 0; --k) {
        bits.push_back((state >> k) & 1);
    }
}

} // namespace

// =============================================================================
// 1. Base-Graph Structural Verification & RV0 Circular-Buffer Setup
// =============================================================================

TransportEncoder::TransportEncoder(TransportConfig config) : c_(std::move(config)) {
    const auto& v = c_;
    kb_ = v.nb - v.mb; // Systematic base-graph columns: K_b = 22 (BG1) or K_b = 10 (BG2).

    // Validate modulation order Q_m in {2, 4, 6, 8}, BG1/BG2 dimensions,
    // lifting factor Z in [1, 384], and code-block segmentation geometry.
    need(v.qm == 2 || v.qm == 4 || v.qm == 6 || v.qm == 8, "Invalid modulation order");
    need(v.Z > 0 && v.Z <= 384
             && ((v.nb == 68 && v.mb == 46 && kb_ == 22) || (v.nb == 52 && v.mb == 42 && kb_ == 10)),
         "Invalid NR LDPC encoder graph");
    need(v.K == kb_ * v.Z && v.C >= 1 && v.C <= 128 && v.B > v.crc_bits && v.B <= v.C * v.K
             && (v.crc_bits == 16 || v.crc_bits == 24) && v.E > 0 && v.E <= 2000000 && v.E % v.qm == 0,
         "Invalid NR transport geometry");
    need(v.base_graph.size() == std::size_t(v.mb * v.nb) && v.filler.size() == std::size_t(v.C * v.K),
         "Invalid encoder maps");
    for (int shift : v.base_graph) {
        need(shift >= -1 && shift < v.Z, "Encoder shift must be reduced modulo Z");
    }
    for (auto bit : v.filler) {
        need(bit <= 1, "Invalid encoder filler bit");
    }

    // Access column-major base-graph shift V_{row, column}; -1 denotes an all-zero Z x Z block.
    auto edge = [&](int row, int column) { return v.base_graph[row + column * v.mb]; };

    // Verify dual-diagonal core cancellation across rows 0..3 and parity columns
    // kb_ + {0, 1, 2, 3}: summing rows 0..3 modulo 2 must cancel columns p1..p3
    // completely (0 odd shifts) and leave exactly 1 surviving circulant shift
    // `p0_shift_` on column p0, with zero coupling into extension columns >= kb_ + 4.
    for (int column = 0; column < 4; ++column) {
        std::vector<bool> odd(v.Z, false);
        for (int row = 0; row < 4; ++row) {
            const int shift = edge(row, kb_ + column);
            if (shift >= 0) {
                odd[shift] = !odd[shift];
            }
        }
        const int count = int(std::count(odd.begin(), odd.end(), true));
        need(count == (column == 0 ? 1 : 0), "NR core cancellation property missing");
        if (column == 0) {
            p0_shift_ = int(std::find(odd.begin(), odd.end(), true) - odd.begin());
        }
    }
    for (int row = 0; row < 4; ++row) {
        for (int column = kb_ + 4; column < v.nb; ++column) {
            need(edge(row, column) < 0, "Unexpected extension in core equation");
        }
    }

    // Determine the exact peeling order for core parity columns p1, p2, p3 once
    // p0 is solved: at each step, pick a core row (0..3) containing a single
    // still-unknown core parity column.
    bool known[4] = {true, false, false, false};
    for (int pass = 0; pass < 3; ++pass) {
        bool found = false;
        for (int row = 0; row < 4 && !found; ++row) {
            int unknown = 0;
            int target = -1;
            for (int column = 0; column < 4; ++column) {
                if (!known[column] && edge(row, kb_ + column) >= 0) {
                    ++unknown;
                    target = column;
                }
            }
            if (unknown == 1) {
                core_rows_.push_back(row);
                core_columns_.push_back(target);
                core_shifts_.push_back(edge(row, kb_ + target));
                known[target] = true;
                found = true;
            }
        }
        need(found, "NR core parity cannot be solved sequentially");
    }

    // Verify causal degree-1 lower-triangular extension submatrix (rows 4 .. mb - 1):
    // row r must populate diagonal column (kb_ + r) and have only -1 to its right.
    for (int row = 4; row < v.mb; ++row) {
        need(edge(row, kb_ + row) >= 0, "Missing extension diagonal");
        for (int column = kb_ + row + 1; column < v.nb; ++column) {
            need(edge(row, column) < 0, "Noncausal extension graph");
        }
    }

    // Precompute RV0 circular-buffer bit indices `valid_[cb]` (TS 38.212 Clause 5.4.2.1):
    // 1. Mandatory 2Z puncturing omits high-degree systematic bits k in [0, 2Z).
    // 2. Shortened <NULL> segmentation filler bits (K' <= k < K, stored code-block
    //    interleaved at `filler[cb + k * C]`) are omitted from transmission.
    valid_.resize(v.C);
    const int actual = (v.B + (v.C > 1 ? 24 * v.C : 0) + v.C - 1) / v.C; // Payload+CRC bits K' per block.
    for (int cb = 0; cb < v.C; ++cb) {
        for (int k = 0; k < v.K; ++k) {
            need(bool(v.filler[cb + k * v.C]) == (k >= actual), "Unexpected segmentation filler layout");
        }
        for (int k = 2 * v.Z; k < v.nb * v.Z; ++k) {
            if (k >= v.K || !v.filler[cb + k * v.C]) {
                valid_[cb].push_back(k);
            }
        }
    }
    need(actual <= v.K, "Transport exceeds selected lifting size");

    // Preallocate all working buffers once so `encode()` performs zero heap allocations.
    transport_.reserve(v.B);
    block_.reserve(v.K);
    word_.resize(v.nb * v.Z);
    syndromes_.resize(v.mb * v.Z);
    out_.resize(v.E);
}

// =============================================================================
// 2. Linear-Time O(N) Code-Block QC-LDPC Parity Solver & Rate-Matched Encoder
// =============================================================================

void TransportEncoder::codeblock() {
    const auto& c = c_;
    auto edge = [&](int row, int column) { return c.base_graph[row + column * c.mb]; };

    // 1. Load systematic information bits [0, K') into `word_`; positions [K', K)
    //    remain 0 (matching deterministic <NULL> filler bits in TS 38.212 5.2.2).
    std::fill(word_.begin(), word_.end(), 0);
    std::copy(block_.begin(), block_.end(), word_.begin());

    // 2. Accumulate systematic check syndromes s_r = sum_{col=0}^{K_b-1} P^{V_{r,col}} u_{col}
    //    across all mb check block-rows in O(|E_sys| * Z) XORs.
    std::fill(syndromes_.begin(), syndromes_.end(), 0);
    for (int row = 0; row < c.mb; ++row) {
        for (int column = 0; column < kb_; ++column) {
            const int shift = edge(row, column);
            if (shift >= 0) {
                shift_xor(syndromes_.data() + row * c.Z, word_.data() + column * c.Z, shift, c.Z);
            }
        }
    }

    // 3. Solve first core parity block p0 via dual-diagonal row-sum cancellation:
    //    P^{p0_shift_} p0 = s_0 ^ s_1 ^ s_2 ^ s_3.
    for (int z = 0; z < c.Z; ++z) {
        word_[c.K + (z + p0_shift_) % c.Z] =
            syndromes_[z] ^ syndromes_[c.Z + z] ^ syndromes_[2 * c.Z + z] ^ syndromes_[3 * c.Z + z];
    }

    // 4. Solve remaining core parity blocks p1..p3 by back-substituting known
    //    core columns in constructor-determined elimination order.
    bool known[4] = {true, false, false, false};
    for (int step = 0; step < 3; ++step) {
        const int row = core_rows_[step];
        const int target = core_columns_[step];
        const int shift = core_shifts_[step];
        auto* sum = syndromes_.data() + row * c.Z;
        for (int column = 0; column < 4; ++column) {
            if (known[column] && edge(row, kb_ + column) >= 0) {
                shift_xor(sum, word_.data() + (kb_ + column) * c.Z, edge(row, kb_ + column), c.Z);
            }
        }
        for (int z = 0; z < c.Z; ++z) {
            word_[(kb_ + target) * c.Z + (z + shift) % c.Z] = sum[z];
        }
        known[target] = true;
    }

    // 5. Solve degree-1 diagonal extension parity blocks p4 .. p_{mb-1} causally
    //    one base row at a time: P^{V_{row, kb_ + row}} p_{row} = s_{row} + C_2 p_core.
    for (int row = 4; row < c.mb; ++row) {
        auto* sum = syndromes_.data() + row * c.Z;
        for (int column = kb_; column < kb_ + row; ++column) {
            const int shift = edge(row, column);
            if (shift >= 0) {
                shift_xor(sum, word_.data() + column * c.Z, shift, c.Z);
            }
        }
        const int shift = edge(row, kb_ + row);
        for (int z = 0; z < c.Z; ++z) {
            word_[(kb_ + row) * c.Z + (z + shift) % c.Z] = sum[z];
        }
    }
}

const std::vector<std::uint8_t>& TransportEncoder::encode(const std::uint8_t* bytes, std::size_t count) {
    const auto& c = c_;
    need(bytes && count * 8 == std::size_t(c.B - c.crc_bits), "Transport payload length mismatch");

    // Unpack payload bytes MSB-first and attach transport-block CRC (TS 38.212 5.1:
    // CRC-16 `0x1021` for A <= 3824, or CRC-24A `0x864CFB` for A > 3824).
    transport_.clear();
    for (std::size_t k = 0; k < count; ++k) {
        for (int bit = 7; bit >= 0; --bit) {
            transport_.push_back((bytes[k] >> bit) & 1);
        }
    }
    attach(transport_, c.crc_bits, c.crc_bits == 16 ? 0x1021u : 0x864cfbu);

    const int per_block = (c.B + c.C - 1) / c.C; // Transport bits per segmented code block.
    int offset = 0;
    int total = 0;
    for (int cb = 0; cb < c.C; ++cb) {
        // Code-block segmentation (TS 38.212 5.2.2): when C > 1, each segment
        // receives its own 24-bit code-block CRC-24B (`0x800063`).
        block_.clear();
        if (c.C == 1) {
            block_ = transport_;
        } else {
            block_.resize(per_block, 0);
            const int n = std::min(per_block, c.B - offset);
            std::copy(transport_.begin() + offset, transport_.begin() + offset + n, block_.begin());
            offset += n;
            attach(block_, 24, 0x800063u);
        }
        codeblock();

        // Rate-matched output length E_r for code block `cb` (TS 38.212 5.4.2.1):
        // first C - ((E / Q_m) mod C) blocks take Q_m * floor(E / (Q_m C)) bits,
        // remaining blocks take Q_m * ceil(E / (Q_m C)) bits.
        const int E = c.qm * (cb < c.C - (c.E / c.qm) % c.C ? c.E / (c.qm * c.C)
                                                             : (c.E + c.qm * c.C - 1) / (c.qm * c.C));

        // RV0 circular-buffer selection (wrapping modulo N_cb when E_r > N_cb)
        // fused with TS 38.212 5.4.2.2 Q_m-row rectangular bit interleaving:
        // writing E_r bits row-by-row into Q_m rows x (E_r / Q_m) columns and
        // reading column-by-column places input index k at `Q_m * (k % columns) + k / columns`,
        // aligning systematic bits with the highest-reliability MSB levels of QAM symbols.
        const int columns = E / c.qm;
        const auto& positions = valid_[cb];
        for (int k = 0; k < E; ++k) {
            out_[total + c.qm * (k % columns) + k / columns] = word_[positions[k % positions.size()]];
        }
        total += E;
    }
    need(total == c.E, "Rate matching length mismatch");
    return out_;
}

std::size_t TransportEncoder::workspace_bytes() const {
    std::size_t bytes = transport_.capacity() + block_.capacity() + word_.capacity()
                        + syndromes_.capacity() + out_.capacity();
    for (const auto& positions : valid_) {
        bytes += positions.capacity() * sizeof(int);
    }
    return bytes;
}

} // namespace nr_mimo
