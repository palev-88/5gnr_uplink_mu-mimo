// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate license from the author.
#pragma once

/// @file numeric_precision.hpp
/// @brief Software-emulated IEEE-754 reduced-precision (`FP32`, `FP16`, `BF16`)
///        and signed 8-bit fixed-point (`Q5.3 INT8`) quantizers for VLSI MIMO
///        detector datapath sensitivity analysis.
///
/// @note `quantize_fp16()` and `quantize_bf16()` convert `double -> float -> target`
///       with round-to-nearest-even and finite saturation (`+/-65504` on `FP16`;
///       `+/-FLT_MAX` on `BF16`) rather than overflowing to `Inf`, modeling
///       saturating hardware datapath registers.
///
/// ### Hardware Datapath Modes Modeled
/// To bridge the analytic VLSI complexity and FP16/INT8 tile-SRAM budgets in
/// Monograph Section 7 with actual coded 3GPP NR PUSCH link performance, five
/// selectable detector arithmetic regimes are provided:
///
/// 1. **`fp64` (`NumericPrecision::fp64`, default):**
///    Full IEEE-754 `binary64` (1 sign, 11 exponent, 52 mantissa bits). Zero
///    quantization hooks execute on this path, preserving bit-identical outputs
///    and full speed across all primary campaign drivers.
/// 2. **`fp32` (`NumericPrecision::fp32`):**
///    IEEE-754 `binary32` single precision (1 sign, 8 exponent, 23 mantissa bits)
///    for inputs, per-tone factorizations, per-RE detection, and output LLRs.
/// 3. **`fp16_mixed` (`NumericPrecision::fp16_mixed` — Section 7 Reference Silicon Tile):**
///    Matches the mixed-precision baseband tile architecture sized in Table 7:
///    - Streaming tile inputs ($\widehat{\mathbf{H}}, \mathbf{y}$) and packed
///      per-tone SRAM factor banks ($\mathbf{L}$, unnormalized $\mathbf{G}_{\mathrm{raw}}$,
///      $\mathbf{R}$, $\mathbf{Q}^H$, $\mathbf{V}$, $|V_{uk}|^2$) are quantized
///      to saturating IEEE-754 `binary16` (`FP16`: 1 sign, 5 exponent, 10 mantissa
///      bits; finite normal range $[6.10 \times 10^{-5}, 65504]$).
///    - Inner-product MAC accumulators, Cholesky/QR diagonal pivots, and per-RE
///      solves execute in `FP32`.
///    - Output channel bit LLRs written to the 16-PRB LLR tile buffer are
///      quantized to signed 8-bit `Q5.3` fixed-point (`int8_t` in $[-128, +127]$,
///      step $2^{-3} = 0.125\text{ nats}$, range $[-16.0, +15.875]\text{ nats}$).
/// 4. **`bf16` (`NumericPrecision::bf16` — 16-bit `bfloat16` Matrix Core + `Q5.3` LLR):**
///    Quantizes inputs, per-tone matrix factorizations, and per-RE iterative /
///    tree arithmetic to `bfloat16` (1 sign, 8 exponent, 7 mantissa bits) plus
///    `Q5.3 INT8` output LLRs, isolating 7-bit mantissa rounding on ill-conditioned
///    channels without `FP16`'s 5-bit exponent ceiling.
/// 5. **`fp16_pure` (`NumericPrecision::fp16_pure` — Pure `FP16` Matrix Core + `Q5.3` LLR):**
///    Quantizes inputs, noise-normalized Gram matrices, Cholesky/QR pivots,
///    iterative cavities, and tree metrics directly to saturating `FP16`
///    ($\pm 65504$) plus `Q5.3 INT8` output LLRs, exposing 5-bit exponent
///    saturation and Schur-complement underflow when `FP32` accumulators are omitted.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace isac::mimo {

/// @brief Hardware numerical precision regime for MIMO detector setup, core arithmetic, and LLR output.
enum class NumericPrecision {
    fp64,        ///< IEEE-754 binary64 reference (default; zero quantization overhead).
    fp32,        ///< IEEE-754 binary32 single-precision datapath.
    fp16_mixed,  ///< FP16 tile/factor SRAM + FP32 MAC/pivot core + Q5.3 INT8 output LLRs.
    bf16,        ///< 16-bit bfloat16 (8-bit exp, 7-bit mantissa) core + Q5.3 INT8 output LLRs.
    fp16_pure    ///< Pure saturating IEEE-754 binary16 (5-bit exp, 10-bit mantissa) core + Q5.3 INT8 output LLRs.
};

/// @brief Return canonical CLI / JSON identifier for `mode`.
inline std::string precision_name(NumericPrecision mode) {
    switch (mode) {
        case NumericPrecision::fp64: return "fp64";
        case NumericPrecision::fp32: return "fp32";
        case NumericPrecision::fp16_mixed: return "fp16_mixed";
        case NumericPrecision::bf16: return "bf16";
        case NumericPrecision::fp16_pure: return "fp16_pure";
    }
    throw std::invalid_argument("Unknown NumericPrecision value");
}

/// @brief Parse a CLI token into `NumericPrecision`.
inline NumericPrecision parse_precision(const std::string& token) {
    if (token == "fp64") return NumericPrecision::fp64;
    if (token == "fp32") return NumericPrecision::fp32;
    if (token == "fp16_mixed") return NumericPrecision::fp16_mixed;
    if (token == "bf16") return NumericPrecision::bf16;
    if (token == "fp16_pure") return NumericPrecision::fp16_pure;
    throw std::invalid_argument(
        "Unknown detector precision '" + token + "' (expected fp64, fp32, fp16_mixed, bf16, or fp16_pure)");
}

/// @brief Quantize a real scalar to IEEE-754 `binary32` (`float`, 24-bit significand).
inline double quantize_fp32(double value) noexcept {
    if (!std::isfinite(value)) {
        return value;
    }
    const float narrowed = static_cast<float>(value);
    return static_cast<double>(narrowed);
}

/// @brief Quantize a real scalar to `bfloat16` (1 sign, 8 exponent, 7 mantissa bits)
///        using IEEE-754 round-to-nearest-even on the upper 16 bits of `binary32`.
inline double quantize_bf16(double value) noexcept {
    if (!std::isfinite(value)) {
        return value;
    }
    const float f32 = static_cast<float>(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f32, sizeof(bits));

    // Preserve NaN/Inf payload; otherwise apply round-to-nearest-even at bit 16.
    const std::uint32_t exp_mask = 0x7F800000u;
    if ((bits & exp_mask) != exp_mask) {
        const std::uint32_t lsb = (bits >> 16) & 1u;
        const std::uint32_t rounding_bias = 0x00007FFFu + lsb;
        bits += rounding_bias;
    }
    bits &= 0xFFFF0000u;

    // Clamp finite overflows that rounded into +/-Inf back to max finite bfloat16 (~3.3895e38).
    if ((bits & exp_mask) == exp_mask) {
        bits = (bits & 0x80000000u) | 0x7F7F0000u;
    }
    float out_f32 = 0.0f;
    std::memcpy(&out_f32, &bits, sizeof(out_f32));
    return static_cast<double>(out_f32);
}

/// @brief Quantize a real scalar to saturating IEEE-754 `binary16` (`FP16`: 1 sign,
///        5 exponent, 10 mantissa bits; max finite normal $\pm 65504.0$; subnormals
///        down to $2^{-24} \approx 5.96 \times 10^{-8}$) with round-to-nearest-even.
///
/// Hardware DSP / baseband `FP16` ALUs saturate magnitudes above $65504$ to
/// $\pm 65504$ rather than emitting `+/-Inf`, preventing `Inf - Inf = NaN` faults
/// in downstream Cholesky, QR, and LLR pipelines.
inline double quantize_fp16(double value) noexcept {
    if (!std::isfinite(value)) {
        return value;
    }
    constexpr double kFp16Max = 65504.0;
    if (value >= kFp16Max) {
        return kFp16Max;
    }
    if (value <= -kFp16Max) {
        return -kFp16Max;
    }

    const float f32 = static_cast<float>(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f32, sizeof(bits));

    const std::uint32_t sign = bits & 0x80000000u;
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // Values strictly below 2^-25 round to signed zero in IEEE-754 binary16.
    if (abs_bits < 0x33000000u) {
        return value < 0.0 ? -0.0 : 0.0;
    }

    // Subnormal binary16 range: [2^-25, 2^-14), where binary32 biased exponent < 113 (0x38800000).
    if (abs_bits < 0x38800000u) {
        const int f32_exp = static_cast<int>(abs_bits >> 23) - 127;
        const std::uint32_t significand = 0x00800000u | (abs_bits & 0x007FFFFFu);
        // Binary16 subnormal LSB is 2^-24; significand implicit bit is at 2^23 -> shift = 23 - (-24 - f32_exp) = -1 - f32_exp.
        const int shift = -1 - f32_exp;  // in [14, 24]
        const std::uint32_t half_bit = 1u << (shift - 1);
        const std::uint32_t rem_mask = half_bit - 1u;
        const std::uint32_t lsb = (significand >> shift) & 1u;
        std::uint32_t sub_mant = significand >> shift;
        const std::uint32_t rem = significand & (half_bit | rem_mask);
        if (rem > half_bit || (rem == half_bit && lsb == 1u)) {
            ++sub_mant;
        }
        const double mag = std::ldexp(static_cast<double>(sub_mant), -24);
        return sign ? -mag : mag;
    }

    // Normal binary16 range: round 23-bit binary32 mantissa to 10 bits (discard low 13 bits).
    const std::uint32_t lsb = (abs_bits >> 13) & 1u;
    const std::uint32_t rounded = abs_bits + 0x00000FFFu + lsb;

    // Clamp any border value (~65520) that rounded into binary16 exponent 31 back to 65504.0.
    if (rounded >= 0x47800000u) {
        return sign ? -kFp16Max : kFp16Max;
    }

    const std::uint32_t out_bits = sign | (rounded & 0xFFFFE000u);
    float out_f32 = 0.0f;
    std::memcpy(&out_f32, &out_bits, sizeof(out_f32));
    return static_cast<double>(out_f32);
}

/// @brief Quantize a soft bit LLR to signed 8-bit `Q5.3` fixed-point (`int8_t` in
///        $[-128, +127]$, LSB $= 2^{-3} = 0.125\text{ nats}$, range $[-16.0, +15.875]$).
///
/// Matches the 1-byte-per-coded-bit LLR streaming tile buffer in Monograph Table 7
/// and standard row-layered NMS QC-LDPC hardware soft-input interfaces.
inline double quantize_llr_q5_3_int8(double llr) noexcept {
    if (!std::isfinite(llr)) {
        return llr > 0.0 ? 15.875 : (llr < 0.0 ? -16.0 : 0.0);
    }
    const double scaled = std::nearbyint(llr * 8.0);
    const double clamped = std::clamp(scaled, -128.0, 127.0);
    return clamped * 0.125;
}

/// @brief Quantize an active core arithmetic scalar according to `mode`.
///
/// Note that in `fp16_mixed`, internal core registers/accumulators run in `FP32`
/// (while SRAM tensors are quantized explicitly via `quantize_sram_scalar`).
inline double quantize_core_scalar(double value, NumericPrecision mode) noexcept {
    switch (mode) {
        case NumericPrecision::fp64: return value;
        case NumericPrecision::fp32:
        case NumericPrecision::fp16_mixed: return quantize_fp32(value);
        case NumericPrecision::bf16: return quantize_bf16(value);
        case NumericPrecision::fp16_pure: return quantize_fp16(value);
    }
    return value;
}

/// @brief Quantize an active core arithmetic complex value according to `mode`.
inline std::complex<double> quantize_core_complex(std::complex<double> value, NumericPrecision mode) noexcept {
    if (mode == NumericPrecision::fp64) {
        return value;
    }
    return {quantize_core_scalar(value.real(), mode), quantize_core_scalar(value.imag(), mode)};
}

/// @brief Quantize a value written into on-chip tile or half-PRB factor SRAM.
///
/// Maps `fp16_mixed` and `fp16_pure` to `FP16`, `bf16` to `BF16`, `fp32` to `FP32`,
/// and leaves `fp64` exact.
inline double quantize_sram_scalar(double value, NumericPrecision mode) noexcept {
    switch (mode) {
        case NumericPrecision::fp64: return value;
        case NumericPrecision::fp32: return quantize_fp32(value);
        case NumericPrecision::fp16_mixed:
        case NumericPrecision::fp16_pure: return quantize_fp16(value);
        case NumericPrecision::bf16: return quantize_bf16(value);
    }
    return value;
}

/// @brief Quantize a complex value written into on-chip tile or half-PRB factor SRAM.
inline std::complex<double> quantize_sram_complex(std::complex<double> value, NumericPrecision mode) noexcept {
    if (mode == NumericPrecision::fp64) {
        return value;
    }
    return {quantize_sram_scalar(value.real(), mode), quantize_sram_scalar(value.imag(), mode)};
}

/// @brief Minimum positive pivot floor preventing hard exceptions when 16-bit
///        Cholesky or QR Schur complements lose positive definiteness on ill-conditioned tones.
inline double minimum_reduced_pivot(NumericPrecision mode) noexcept {
    switch (mode) {
        case NumericPrecision::fp16_pure: return 1.0e-3;
        case NumericPrecision::bf16: return 2.0e-3;
        case NumericPrecision::fp32:
        case NumericPrecision::fp16_mixed: return 1.0e-4;
        case NumericPrecision::fp64: return 0.0;
    }
    return 0.0;
}

/// @brief Quantize detector output bit LLRs according to `mode` (`Q5.3 INT8` for 16-bit modes, `FP32` for `fp32`).
inline void quantize_output_llrs(std::vector<double>& llrs, NumericPrecision mode) noexcept {
    if (mode == NumericPrecision::fp64) {
        return;
    }
    if (mode == NumericPrecision::fp32) {
        for (double& val : llrs) {
            val = quantize_fp32(val);
        }
        return;
    }
    for (double& val : llrs) {
        val = quantize_llr_q5_3_int8(val);
    }
}

} // namespace isac::mimo
