// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

// Algebra and resource-mapping audit of CP-OFDM PUSCH DM-RS cover codes.
// Source: TS 38.211 V19.1.0, 6.4.1.1.3 and Tables 6.4.1.1.3-1/-2/-5.
// This checks pilot geometry, not Gold initialization, scheduling or a modem.
#include "nr_mimo/mimo_detector.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace nr_mimo;

namespace {

constexpr double pi = 3.14159265358979323846;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<int> supported_ports(int type, bool enhanced, int symbols) {
    const int groups = type == 1 ? 2 : 3;
    std::vector<int> ports;
    for (int port = 0; port < 2 * groups * symbols; ++port) {
        ports.push_back(port);
    }
    if (enhanced) {
        for (int port = 4 * groups; port < 4 * groups + 2 * groups * symbols; ++port) {
            ports.push_back(port);
        }
    }
    return ports;
}

Matrix pilot_geometry(int type, bool enhanced, int symbols, int resource_blocks) {
    const int groups = type == 1 ? 2 : 3;
    const int subcarriers = 12 * resource_blocks;
    const auto ports = supported_ports(type, enhanced, symbols);
    Matrix pilots(subcarriers * symbols, ports.size());
    for (std::size_t column = 0; column < ports.size(); ++column) {
        const int port = ports[column];
        const int base = port % (4 * groups);
        const int group = (base % (2 * groups)) / 2;
        const int time_cover = base / (2 * groups);
        const int extra_frequency_cover = port / (4 * groups);
        // Table order is DFT indices 0, 2, 1, 3 for length four.
        const int frequency_cover = 2 * (base % 2) + extra_frequency_cover;
        const int cover_length = enhanced ? 4 : 2;
        const int delta = type == 1 ? group : 2 * group;
        for (int symbol = 0; symbol < symbols; ++symbol) {
            for (int bundle = 0; bundle < subcarriers; ++bundle) {
                for (int position = 0; position < cover_length; ++position) {
                    int subcarrier = 0;
                    if (type == 1) {
                        subcarrier = (enhanced ? 8 : 4) * bundle + 2 * position + delta;
                    } else {
                        subcarrier = (enhanced ? 12 : 6) * bundle + position + delta;
                        if (enhanced && position >= 2) {
                            subcarrier += 4;
                        }
                    }
                    if (subcarrier >= subcarriers) {
                        continue;
                    }
                    const int dft_index = enhanced ? frequency_cover : base % 2;
                    const Complex frequency = std::polar(1.0, 2 * pi * dft_index * position / cover_length);
                    const double time = (time_cover * symbol) % 2 == 0 ? 1.0 : -1.0;
                    // Any common unit-modulus base sequence leaves this Gram
                    // matrix unchanged. A common QPSK pattern tests that fact.
                    const Complex common = std::polar(1.0, pi / 2 * ((subcarrier + 3 * symbol) % 4));
                    pilots(symbol * subcarriers + subcarrier, column) = frequency * time * common;
                }
            }
        }
    }
    return pilots;
}

double normalized_cross_correlation(const Matrix& pilots) {
    const Matrix gram = multiply(hermitian(pilots), pilots);
    double largest = 0.0;
    for (std::size_t first = 0; first < gram.rows; ++first) {
        require(gram(first, first).real() > 0.0, "Empty pilot column");
        for (std::size_t second = 0; second < first; ++second) {
            largest = std::max(largest, std::abs(gram(first, second))
                / std::sqrt(gram(first, first).real() * gram(second, second).real()));
        }
    }
    return largest;
}

void check_port_capacities() {
    for (int type : {1, 2}) {
        for (bool enhanced : {false, true}) {
            for (int symbols : {1, 2}) {
                const Matrix pilots = pilot_geometry(type, enhanced, symbols, 2);
                const std::size_t expected = (type == 1 ? 4 : 6) * symbols * (enhanced ? 2 : 1);
                require(pilots.columns == expected, "DM-RS port count differs from the pinned table");
                require(normalized_cross_correlation(pilots) < 1e-12, "Complete-bundle pilots are not orthogonal");
                std::vector<Complex> channel(pilots.columns);
                for (std::size_t layer = 0; layer < channel.size(); ++layer) {
                    channel[layer] = Complex{0.13 * layer - 0.3, 0.21 - 0.07 * layer};
                }
                const auto received = multiply(pilots, channel);
                const auto matched = multiply(hermitian(pilots), received);
                const auto gram = multiply(hermitian(pilots), pilots);
                for (std::size_t layer = 0; layer < channel.size(); ++layer) {
                    require(std::abs(matched[layer] / gram(layer, layer) - channel[layer]) < 1e-12,
                            "Flat-channel despreading failed");
                }
            }
        }
    }
}

void check_pilot_collision() {
    const Matrix full = pilot_geometry(1, true, 2, 2);
    Matrix collided(full.rows, 2);
    for (std::size_t row = 0; row < full.rows; ++row) {
        collided(row, 0) = collided(row, 1) = full(row, 0);
    }
    const auto first = multiply(collided, {Complex{0.3, 0.1}, Complex{-0.2, 0.4}});
    const auto second = multiply(collided, {Complex{0.6, -0.1}, Complex{-0.5, 0.6}});
    for (std::size_t row = 0; row < full.rows; ++row) {
        require(std::abs(first[row] - second[row]) < 1e-14, "Pilot-collision ambiguity changed");
    }
}

double check_time_variation() {
    const Matrix pilots = pilot_geometry(1, true, 2, 2);
    const double phase_change = 0.2;
    Complex correlation = 0.0;
    double energy = 0.0;
    for (std::size_t row = 0; row < pilots.rows; ++row) {
        const double phase = row >= pilots.rows / 2 ? phase_change : 0.0;
        // Ports 0 and 4 share a frequency cover but have opposite time covers.
        correlation += std::conj(pilots(row, 0)) * pilots(row, 4) * std::polar(1.0, phase);
        energy += std::norm(pilots(row, 0));
    }
    const double leakage = std::abs(correlation) / energy;
    require(std::abs(leakage - std::sin(phase_change / 2)) < 1e-13,
            "Channel-weighted time-cover leakage differs");
    return leakage;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::invalid_argument("Usage: nr_dmrs_pilot_checks output.json");
        }
        check_port_capacities();
        check_pilot_collision();
        const double leakage = check_time_variation();
        const double truncated = normalized_cross_correlation(pilot_geometry(1, true, 2, 1));
        require(truncated > 0.1, "Incomplete frequency covers unexpectedly remained orthogonal");
        std::ofstream output(argv[1]);
        output << "{\n  \"scope\": \"DM-RS pilot geometry and identifiability audit, not a waveform receiver\",\n"
               << "  \"pinned_spec\": \"TS 38.211 V19.1.0, 6.4.1.1.3\",\n"
               << "  \"capacity_cases\": 8,\n  \"passed\": true,\n"
               << "  \"phase_change_radians\": 0.2,\n"
               << "  \"time_cover_amplitude_leakage\": " << leakage << ",\n"
               << "  \"one_rb_truncated_cover_correlation\": " << truncated << "\n}\n";
        if (!output) {
            throw std::runtime_error("Could not write DM-RS audit output");
        }
        std::cout << "Passed DM-RS port, collision and channel-variation checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
