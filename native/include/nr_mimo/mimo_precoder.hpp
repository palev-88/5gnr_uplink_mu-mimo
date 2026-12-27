// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

#pragma once

#include "nr_mimo/mimo_detector.hpp"

namespace nr_mimo {

enum class PrecodingMethod { mrt, zf, rzf, wmmse };

struct PrecoderOptions {
    double total_power = 1.0;
    int maximum_iterations = 20;
    double relative_tolerance = 1e-6;
    std::vector<double> user_weights;
};

struct PrecoderDesign {
    Matrix beams; // [BS antenna, user]
    std::vector<double> weighted_sum_rate_history;
    int iterations = 0;
};

double transmit_power(const Matrix& beams);
double weighted_sum_rate(const Matrix& channel, const Matrix& beams,
                         const std::vector<double>& noise,
                         const std::vector<double>& user_weights);
PrecoderDesign design_precoder(PrecodingMethod method, const Matrix& estimated_channel,
                               const std::vector<double>& noise,
                               PrecoderOptions options = {});

struct PerturbationOptions {
    int integer_radius = 1;
    int maximum_sweeps = 4;
    std::uint64_t candidate_budget = 256;
};

struct Perturbation {
    std::vector<Complex> integer_offsets;
    std::vector<Complex> unscaled_transmit;
    double original_energy = 0.0;
    double selected_energy = 0.0;
    std::uint64_t candidates = 0;
    bool budget_exhausted = false;
};

// Local bounded coordinate search. The caller normalizes over a complete
// scheduled block and sounds that block's gain for the modulo receiver.
Perturbation perturb_symbols(const Matrix& zero_forcing_filter,
                             const std::vector<Complex>& symbols, double period,
                             PerturbationOptions options = {});
Complex complex_modulo(Complex value, double period);
std::vector<double> wrapped_gaussian_llrs(Complex equalized, double noise_variance,
                                         const Constellation& qam, double clip = 50.0);

} // namespace nr_mimo
