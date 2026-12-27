// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

#include "nr_mimo/mimo_detector.hpp"
#include "nr_mimo/mimo_precoder.hpp"
#include "nr_mimo/mimo_study_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

using namespace nr_mimo;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double log_add(double first, double second) {
    if (first == -std::numeric_limits<double>::infinity()) {
        return second;
    }
    return std::max(first, second) + std::log1p(std::exp(-std::abs(first - second)));
}

void close(double actual, double expected, double tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance * std::max(1.0, std::abs(expected))) {
        std::cerr << message << ": actual=" << actual << ", expected=" << expected << '\n';
        throw std::runtime_error(message);
    }
}

// Independent direct likelihood enumeration, without whitening or Gaussian sites.
std::vector<double> brute_force(const Matrix& channel, const std::vector<Complex>& received,
                                double variance, const Constellation& qam,
                                const std::vector<double>& prior, bool max_log = false) {
    std::uint64_t count = 1;
    for (std::size_t layer = 0; layer < channel.columns; ++layer) {
        count *= qam.symbols.size();
    }
    const std::size_t bits = channel.columns * qam.bits_per_symbol;
    std::vector<double> zero(bits, -std::numeric_limits<double>::infinity());
    std::vector<double> one = zero;
    std::vector<std::size_t> labels(channel.columns);
    for (std::uint64_t candidate = 0; candidate < count; ++candidate) {
        std::uint64_t remaining = candidate;
        double metric = 0.0;
        for (std::size_t layer = channel.columns; layer-- > 0;) {
            labels[layer] = remaining % qam.symbols.size();
            remaining /= qam.symbols.size();
            for (int bit = 0; bit < qam.bits_per_symbol; ++bit) {
                metric += 0.5 * (1 - 2 * qam.bit(labels[layer], bit)) * prior[layer * qam.bits_per_symbol + bit];
            }
        }
        for (std::size_t receive = 0; receive < channel.rows; ++receive) {
            Complex residual = received[receive];
            for (std::size_t layer = 0; layer < channel.columns; ++layer) {
                residual -= channel(receive, layer) * qam.symbols[labels[layer]];
            }
            metric -= std::norm(residual) / variance;
        }
        for (std::size_t layer = 0; layer < channel.columns; ++layer) {
            for (int bit = 0; bit < qam.bits_per_symbol; ++bit) {
                const std::size_t index = layer * qam.bits_per_symbol + bit;
                double& sum = qam.bit(labels[layer], bit) == 0 ? zero[index] : one[index];
                sum = max_log ? std::max(sum,metric) : log_add(sum, metric);
            }
        }
    }
    for (std::size_t bit = 0; bit < bits; ++bit) {
        zero[bit] = std::clamp(zero[bit] - one[bit] - prior[bit], -50.0, 50.0);
    }
    return zero;
}

// Slow reference: rebuild an antenna-domain solve after each decision, then
// use the standalone LMMSE detector on the reduced problem. This exercises
// both SIC ordering and the original-layer mapping of every returned LLR.
void check_ordered_sic() {
    const Matrix channel = [] {
        Matrix h(4, 3);
        h.values = {0.2, Complex{0.4,0.1}, 1.0, Complex{0,0.3}, 1.1, 0.7,
                    0.5, Complex{0,-0.2}, 0.8, 0.1, 0.4, Complex{0.2,0.6}};
        return h;
    }();
    constexpr double noise = 0.35;
    for (int qm : {2, 4, 6, 8}) {
        const auto qam = nr_constellation(qm);
        std::vector<Complex> residual{{-0.2,0.9},{0.7,-0.4},{0.3,0.1},{-0.1,0.6}};
        const Detector sic(Method::ordered_mmse_sic, channel, noise, qam);
        const auto actual = sic.process(residual);
        const auto initial_observation = residual;
        std::vector<Complex> feedback(channel.columns);
        std::vector<std::size_t> active{0,1,2};
        while (!active.empty()) {
            Matrix h(channel.rows, active.size());
            for (std::size_t r = 0; r < h.rows; ++r)
                for (std::size_t u = 0; u < h.columns; ++u)
                    h(r,u) = channel(r,active[u]);
            auto receive_covariance = multiply(h, hermitian(h));
            for (std::size_t r = 0; r < h.rows; ++r)
                receive_covariance(r,r) += noise;
            const auto transfer = multiply(hermitian(h), multiply(inverse_positive_definite(receive_covariance), h));
            std::size_t best = 0;
            for (std::size_t u = 1; u < active.size(); ++u)
                if (transfer(u,u).real() > transfer(best,best).real()) best = u;
            const auto expected = Detector(Method::lmmse, h, noise, qam).process(residual);
            std::size_t label = 0;
            for (int bit = 0; bit < qm; ++bit) {
                const double reference = expected.llrs[best * qm + bit];
                close(actual.llrs[active[best] * qm + bit], reference, 1e-11, "Ordered SIC LLR");
                label = 2 * label + (reference < 0);
            }
            feedback[active[best]] = qam.symbols[label];
            for (std::size_t r = 0; r < h.rows; ++r)
                residual[r] -= h(r,best) * qam.symbols[label];
            active.erase(active.begin() + best);
        }
        require(sic.diagnose_sic_feedback(initial_observation, feedback).llrs == actual.llrs,
                "Known feedback changed SIC when all feedback symbols matched the decisions");
    }
}

void check_app_and_partition() {
    Matrix channel(2, 2);
    channel.values = {1.0, Complex{0.0, 0.6}, Complex{0.2, -0.1}, 0.8};
    const std::vector<Complex> received{{0.3, -0.2}, {-0.4, 0.5}};
    for (int qm : {4, 6, 8}) {
        const auto qam = nr_constellation(qm);
        std::vector<double> prior(2 * qm);
        for (std::size_t bit = 0; bit < prior.size(); ++bit) {
            prior[bit] = -0.5 + 1.2 * bit / (prior.size() - 1);
        }
        const auto expected = brute_force(channel, received, 0.3, qam, prior);
        const auto max_reference = brute_force(channel, received, 0.3, qam, prior,true);
        const auto max_result = Detector(Method::exhaustive_maxlog,channel,0.3,qam).process(received,prior);
        for (std::size_t bit = 0; bit < prior.size(); ++bit)
            close(max_result.llrs[bit],max_reference[bit],2e-10,"Exhaustive max-log mismatch");
        DetectorOptions options;
        options.reliability_threshold = 1e6;
        for (Method method : {Method::exact_app, Method::reliability_partition}) {
            const auto actual = Detector(method, channel, 0.3, qam, options).process(received, prior);
            for (std::size_t bit = 0; bit < prior.size(); ++bit) {
                close(actual.llrs[bit], expected[bit], 2e-10, "APP marginal differs");
            }
            require(actual.selected_layers == 2, "Full partition did not select both layers");
        }
    }
}

void check_ep_and_strong_priors() {
    Matrix channel(1, 1);
    channel(0, 0) = 1.0;
    const std::vector<Complex> received{{0.2, 0.4}};
    const auto qam = nr_constellation(4);
    const std::vector<double> prior{80.0, -80.0, 80.0, -80.0};
    const auto expected = brute_force(channel, received, 1.0, qam, prior);
    for (Method method : {Method::expectation_propagation, Method::reliability_partition, Method::exact_app}) {
        const auto actual = Detector(method, channel, 1.0, qam).process(received, prior);
        for (std::size_t bit = 0; bit < prior.size(); ++bit) {
            close(actual.llrs[bit], expected[bit], 2e-10, "Strong prior lost extrinsic evidence");
        }
    }
}

void check_partition_covariance_reduction() {
    Matrix channel(4, 3);
    channel.values = {1.0, Complex{0.0, 0.6}, 0.2,
                      0.1, 0.8, Complex{0.0, 0.3},
                      Complex{0.0, 0.3}, 0.2, 1.1,
                      0.2, Complex{0.0, -0.1}, 0.4};
    const std::vector<Complex> received{{0.3, -0.2}, {-0.4, 0.5}, {0.1, 0.2}, {0.0, -0.2}};
    // Frozen dense receive-covariance Cholesky reference from the Python prototype.
    // This catches mistakes in the stream-domain Woodbury reduction.
    const std::vector<double> expected{
        2.2178032113160873, 0.19819693520189574, 0.6226579731051833, 2.1963890453292123,
        -1.879413217595321, 1.7102887071404436, 0.7509762466210832, 0.8920209326375244,
        0.8663964546582568, -0.38917449647132507, 2.7836117623966183, 3.1972309942670076};
    DetectorOptions options;
    options.reliability_threshold = 1e6;
    const auto actual = Detector(Method::reliability_partition, channel, 0.3, nr_constellation(4), options).process(received);
    for (std::size_t bit = 0; bit < expected.size(); ++bit) {
        close(actual.llrs[bit], expected[bit], 2e-10, "Covariance reduction differs");
    }
}

void check_large_bs_dimensions() {
    Matrix pilot_fit(1, 2);
    pilot_fit.values = {Complex{2.0, -1.0}, Complex{-0.5, 0.4}};
    const auto posterior = condition_iid_pilots(pilot_fit, 1.0, 32.0, 32);
    close(std::abs(posterior.mean(0, 0) - Complex{1.0, -0.5}), 0.0, 1e-14, "Pilot posterior gain differs");
    close(posterior.coefficient_error_variance, 0.5, 1e-14, "Pilot posterior error differs");
    close(posterior.effective_data_noise, 33.0, 1e-14, "Pilot posterior data variance differs");
    for (std::size_t antennas : {128, 256}) {
        Matrix channel(antennas, 16);
        for (std::size_t receive = 0; receive < channel.rows; ++receive) {
            for (std::size_t user = 0; user < channel.columns; ++user) {
                channel(receive, user) = std::polar(1.0 / std::sqrt(static_cast<double>(antennas)),
                    2.0 * 3.14159265358979323846 * receive * user / antennas);
            }
        }
        const auto qam = nr_constellation(4);
        std::vector<Complex> transmitted(16);
        for (std::size_t user = 0; user < transmitted.size(); ++user) {
            transmitted[user] = qam.symbols[user];
        }
        const auto received = multiply(channel, transmitted);
        for (Method method : {Method::lmmse, Method::expectation_propagation, Method::reliability_partition}) {
            const auto result = Detector(method, channel, 0.2, qam).process(received);
            for (double llr : result.llrs) {
                require(std::isfinite(llr), "Large BS output is nonfinite");
            }
        }
        PrecoderOptions options;
        options.maximum_iterations = 2;
        const auto design = design_precoder(PrecodingMethod::wmmse, hermitian(channel), std::vector<double>(16, 0.1), options);
        close(transmit_power(design.beams), 1.0, 2e-9, "Large BS power differs");
    }
}

void check_legacy_detectors() {
    Matrix channel(3, 2);
    channel.values = {1.0, Complex{0.0, 0.3}, 0.2, 1.1, Complex{0.1, 0.2}, -0.2};
    const auto qam = nr_constellation(4);
    const std::vector<std::size_t> labels{3, 9};
    const auto received = multiply(channel, {qam.symbols[labels[0]], qam.symbols[labels[1]]});
    for (Method method : {Method::lmmse, Method::k_best, Method::nkr, Method::adaptive_nkr,
                          Method::dare, Method::coil, Method::coil_exact_pair}) {
        DetectorOptions options;
        options.list_width = 8;
        const auto actual = Detector(method, channel, 0.01, qam, options).process(received);
        for (std::size_t layer = 0; layer < labels.size(); ++layer) {
            for (int bit = 0; bit < qam.bits_per_symbol; ++bit) {
                require((actual.uncoded_llrs[layer * qam.bits_per_symbol + bit] < 0) == (qam.bit(labels[layer], bit) != 0), "Legacy detector hard decision differs");
            }
        }
    }
}

Matrix precoder_channel() {
    Matrix channel(3, 5);
    for (std::size_t user = 0; user < channel.rows; ++user) {
        for (std::size_t antenna = 0; antenna < channel.columns; ++antenna) {
            const double phase = 0.61 * (user + 1) * (antenna + 1);
            channel(user, antenna) = std::polar(1.0 + 0.1 * user, phase);
            if (user == antenna) {
                channel(user, antenna) += 0.7;
            }
        }
    }
    return channel;
}

void check_precoders() {
    const Matrix channel = precoder_channel();
    const std::vector<double> noise{0.1, 0.2, 0.15};
    for (PrecodingMethod method : {PrecodingMethod::mrt, PrecodingMethod::zf, PrecodingMethod::rzf, PrecodingMethod::wmmse}) {
        const auto design = design_precoder(method, channel, noise);
        close(transmit_power(design.beams), 1.0, 2e-9, "Precoder power differs");
        for (std::size_t index = 1; index < design.weighted_sum_rate_history.size(); ++index) {
            require(design.weighted_sum_rate_history[index] + 1e-10 >= design.weighted_sum_rate_history[index - 1], "WMMSE objective decreased");
        }
        if (method == PrecodingMethod::zf) {
            const Matrix effective = multiply(channel, design.beams);
            for (std::size_t user = 0; user < channel.rows; ++user) {
                for (std::size_t other = 0; other < channel.rows; ++other) {
                    if (user != other) {
                        close(std::abs(effective(user, other)), 0.0, 1e-10, "ZF leakage differs");
                    }
                }
            }
        }
    }
}

void check_vector_perturbation() {
    const Matrix channel = precoder_channel();
    const auto beams = design_precoder(PrecodingMethod::zf, channel, {0.1, 0.1, 0.1}).beams;
    const auto qam = nr_constellation(6);
    const double period = qam.axis_levels.size() * (qam.axis_levels[1] - qam.axis_levels[0]);
    const std::vector<Complex> symbols{qam.symbols[2], qam.symbols[21], qam.symbols[47]};
    const auto result = perturb_symbols(beams, symbols, period);
    require(result.selected_energy <= result.original_energy + 1e-12, "Perturbation increased transmit energy");
    std::vector<Complex> shifted = symbols;
    for (std::size_t layer = 0; layer < shifted.size(); ++layer) {
        shifted[layer] += period * result.integer_offsets[layer];
    }
    const auto expected = multiply(beams, shifted);
    for (std::size_t antenna = 0; antenna < expected.size(); ++antenna) {
        close(std::abs(expected[antenna] - result.unscaled_transmit[antenna]), 0.0, 2e-12, "Perturbation output differs");
    }
    for (int qm : {2, 4, 6, 8}) {
        const auto modulation = nr_constellation(qm);
        const double spacing = modulation.axis_levels[1] - modulation.axis_levels[0];
        const double modulo_period = modulation.axis_levels.size() * spacing;
        for (std::size_t label = 0; label < modulation.symbols.size(); ++label) {
            const Complex shifted_symbol = modulation.symbols[label] + modulo_period * Complex{2.0, -3.0};
            close(std::abs(complex_modulo(shifted_symbol, modulo_period) - modulation.symbols[label]), 0.0, 2e-12, "Modulo identity differs");
            const auto llrs = wrapped_gaussian_llrs(shifted_symbol, 1e-5, modulation);
            for (int bit = 0; bit < qm; ++bit) {
                require((llrs[bit] < 0) == (modulation.bit(label, bit) != 0), "Modulo demapper bit differs");
            }
        }
    }
}

void check_final_decoder_output() {
    const std::int32_t offsets[]{0, 2, 4};
    const std::int32_t indices[]{0, 1, 1, 2};
    const std::int32_t endpoints[]{0, 1, 1, 2};
    const double channel[]{1.0, -0.6, 2.0};
    const double couplings[]{0.2, -0.1};
    for (int mode : {0, 1, 2}) {
        double trace[9]{};
        double final[3]{};
        std::uint8_t original_syndrome[3]{}, final_syndrome[3]{};
        if (mode == 0) {
            mimo_ldpc(3, 2, offsets, indices, channel, 2, endpoints, couplings,
                3, 3, trace, original_syndrome);
        } else {
            mimo_ldpc_wide(3, 2, offsets, indices, channel, 2, endpoints, couplings,
                3, 3, trace, original_syndrome, mode);
        }
        mimo_ldpc_final(3, 2, offsets, indices, channel, 2, endpoints, couplings,
            3, mode, final, final_syndrome);
        for (int bit = 0; bit < 3; ++bit) {
            require(final[bit] == trace[6 + bit], "Final decoder belief changed");
        }
        for (int sweep = 0; sweep < 3; ++sweep) {
            require(final_syndrome[sweep] == original_syndrome[sweep], "Final decoder syndrome changed");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::invalid_argument("Usage: nr_mimo_checks output.json");
        }
        check_app_and_partition();
        check_ep_and_strong_priors();
        check_partition_covariance_reduction();
        check_large_bs_dimensions();
        check_legacy_detectors();
        check_ordered_sic();
        check_precoders();
        check_vector_perturbation();
        check_final_decoder_output();
        std::uint64_t peak_working_set = 0;
        std::uint64_t peak_commit = 0;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX memory{};
        memory.cb = sizeof(memory);
        if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory))) {
            throw std::runtime_error("Could not read process memory counters");
        }
        peak_working_set = memory.PeakWorkingSetSize;
        peak_commit = memory.PeakPagefileUsage;
        require(std::max(peak_working_set, peak_commit) <= 2000000000ULL, "Native checks exceeded 2 GB");
#endif
        std::ofstream output(argv[1]);
        if (!output) {
            throw std::runtime_error("Could not create validation output");
        }
        output << "{\n  \"scope\": \"Deterministic C++ detector and precoder checks, no performance campaign\",\n"
               << "  \"check_groups\": 9,\n  \"passed\": true,\n"
               << "  \"peak_working_set_bytes\": " << peak_working_set << ",\n"
               << "  \"peak_commit_bytes\": " << peak_commit << "\n}\n";
        std::cout << "Passed nine native detector/precoder check groups\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
