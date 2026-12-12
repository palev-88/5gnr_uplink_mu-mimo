#include "nr_mimo/mimo_precoder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace isac::mimo {
namespace {

constexpr double pi = 3.14159265358979323846;

// Power and small user-domain linear systems.
// The expensive factorizations scale with user count, not BS antenna count.
double vector_energy(const std::vector<Complex>& vector) {
    double energy = 0.0;
    for (Complex value : vector) {
        energy += std::norm(value);
    }
    return energy;
}

void normalize_power(Matrix& beams, double target) {
    const double power = transmit_power(beams);
    if (!(power > 0.0) || !std::isfinite(power)) {
        throw std::runtime_error("Precoder has no finite transmit energy");
    }
    const double scale = std::sqrt(target / power);
    for (Complex& value : beams.values) {
        value *= scale;
    }
}

Matrix regularized_beams(const Matrix& channel, double regularization) {
    const Matrix conjugate = hermitian(channel);
    Matrix gram = multiply(channel, conjugate);
    for (std::size_t user = 0; user < channel.rows; ++user) {
        gram(user, user) += regularization;
    }
    return multiply(conjugate, inverse_positive_definite(gram));
}

Matrix wmmse_power_update(const Matrix& scaled_channel, const Matrix& dual_gram,
                          const std::vector<Complex>& right_scale, double multiplier) {
    Matrix precision = dual_gram;
    for (std::size_t user = 0; user < precision.rows; ++user) {
        precision(user, user) += multiplier;
    }
    const Matrix lower = cholesky_factor(precision);
    Matrix solved(precision.rows, precision.columns);
    for (std::size_t user = 0; user < precision.rows; ++user) {
        std::vector<Complex> right(precision.rows);
        right[user] = right_scale[user];
        const auto column = solve_cholesky(lower, right);
        for (std::size_t row = 0; row < precision.rows; ++row) {
            solved(row, user) = column[row];
        }
    }
    return multiply(hermitian(scaled_channel), solved);
}

Matrix constrained_wmmse_update(const Matrix& channel, const Matrix& beams,
                                const std::vector<double>& noise,
                                const std::vector<double>& priorities, double target_power) {
    const Matrix effective = multiply(channel, beams);
    Matrix scaled_channel(channel.rows, channel.columns);
    std::vector<Complex> right_scale(channel.rows);
    for (std::size_t user = 0; user < channel.rows; ++user) {
        double received_power = noise[user];
        for (std::size_t other = 0; other < channel.rows; ++other) {
            received_power += std::norm(effective(user, other));
        }
        const Complex equalizer = effective(user, user) / received_power;
        const double error = std::max(1e-15, 1.0 - std::norm(effective(user, user)) / received_power);
        const double weight = priorities[user] / error;
        const double root_weight = std::sqrt(weight) * std::abs(equalizer);
        for (std::size_t antenna = 0; antenna < channel.columns; ++antenna) {
            scaled_channel(user, antenna) = root_weight * channel(user, antenna);
        }
        right_scale[user] = root_weight > 0.0 ? weight * equalizer / root_weight : Complex{};
    }
    const Matrix dual_gram = multiply(scaled_channel, hermitian(scaled_channel));
    // The user-domain system has K rows even when the BS has many antennas.
    try {
        Matrix unconstrained = wmmse_power_update(scaled_channel, dual_gram, right_scale, 0.0);
        if (transmit_power(unconstrained) <= target_power) {
            return unconstrained;
        }
    } catch (const std::runtime_error&) {
        // A singular zero-multiplier system is resolved by the positive load.
    }
    double lower = 0.0;
    double upper = 1.0;
    Matrix feasible;
    for (int bracket = 0; bracket < 128; ++bracket) {
        feasible = wmmse_power_update(scaled_channel, dual_gram, right_scale, upper);
        if (transmit_power(feasible) <= target_power) {
            break;
        }
        upper *= 2.0;
        if (!std::isfinite(upper) || bracket == 127) {
            throw std::runtime_error("Could not bracket WMMSE power multiplier");
        }
    }
    for (int iteration = 0; iteration < 60; ++iteration) {
        const double middle = 0.5 * (lower + upper);
        Matrix candidate = wmmse_power_update(scaled_channel, dual_gram, right_scale, middle);
        if (transmit_power(candidate) > target_power) {
            lower = middle;
        } else {
            upper = middle;
            feasible = std::move(candidate);
        }
    }
    return feasible;
}

double log_add(double first, double second) {
    if (first == -std::numeric_limits<double>::infinity()) {
        return second;
    }
    if (second == -std::numeric_limits<double>::infinity()) {
        return first;
    }
    return std::max(first, second) + std::log1p(std::exp(-std::abs(first - second)));
}

} // namespace

double transmit_power(const Matrix& beams) { return vector_energy(beams.values); }

double weighted_sum_rate(const Matrix& channel, const Matrix& beams,
                         const std::vector<double>& noise, const std::vector<double>& priorities) {
    if (beams.rows != channel.columns || beams.columns != channel.rows
        || noise.size() != channel.rows || priorities.size() != channel.rows) {
        throw std::invalid_argument("Weighted sum-rate dimensions differ");
    }
    const Matrix effective = multiply(channel, beams);
    double rate = 0.0;
    for (std::size_t user = 0; user < channel.rows; ++user) {
        double disturbance = noise[user];
        for (std::size_t other = 0; other < channel.rows; ++other) {
            if (other != user) {
                disturbance += std::norm(effective(user, other));
            }
        }
        rate += priorities[user] * std::log2(1.0 + std::norm(effective(user, user)) / disturbance);
    }
    return rate;
}

PrecoderDesign design_precoder(PrecodingMethod method, const Matrix& channel,
                               const std::vector<double>& noise, PrecoderOptions options) {
    if (channel.rows == 0 || channel.columns < channel.rows || noise.size() != channel.rows
        || !(options.total_power > 0.0) || !std::isfinite(options.total_power)
        || options.maximum_iterations < 1 || !(options.relative_tolerance >= 0.0)
        || !std::isfinite(options.relative_tolerance)) throw std::invalid_argument("Invalid precoder configuration");
    for (Complex value : channel.values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            throw std::invalid_argument("Nonfinite CSIT coefficient");
        }
    }
    for (double value : noise) {
        if (!(value > 0.0) || !std::isfinite(value)) {
            throw std::invalid_argument("Invalid receiver noise variance");
        }
    }
    if (options.user_weights.empty()) {
        options.user_weights.assign(channel.rows, 1.0);
    }
    if (options.user_weights.size() != channel.rows) {
        throw std::invalid_argument("User-weight dimensions differ");
    }
    for (double value : options.user_weights) {
        if (!(value > 0.0) || !std::isfinite(value)) {
            throw std::invalid_argument("Invalid user weight");
        }
    }
    PrecoderDesign result;
    if (method == PrecodingMethod::mrt) {
        result.beams = hermitian(channel);
        for (std::size_t user = 0; user < channel.rows; ++user) {
            double energy = 0.0;
            for (std::size_t antenna = 0; antenna < channel.columns; ++antenna) {
                energy += std::norm(result.beams(antenna, user));
            }
            if (energy == 0.0) {
                continue;
            }
            for (std::size_t antenna = 0; antenna < channel.columns; ++antenna) {
                result.beams(antenna, user) /= std::sqrt(energy);
            }
        }
    } else {
        double regularization = 0.0;
        if (method != PrecodingMethod::zf) {
            for (double value : noise) {
                regularization += value / options.total_power;
            }
        }
        result.beams = regularized_beams(channel, regularization);
    }
    normalize_power(result.beams, options.total_power);
    result.weighted_sum_rate_history.push_back(weighted_sum_rate(channel, result.beams, noise, options.user_weights));
    if (method != PrecodingMethod::wmmse) {
        return result;
    }
    for (int iteration = 0; iteration < options.maximum_iterations; ++iteration) {
        Matrix candidate = constrained_wmmse_update(channel, result.beams, noise, options.user_weights, options.total_power);
        const double previous = result.weighted_sum_rate_history.back();
        const double rate = weighted_sum_rate(channel, candidate, noise, options.user_weights);
        if (rate + 1e-10 * std::max(1.0, previous) < previous) {
            throw std::runtime_error("WMMSE numerical update reduced its objective");
        }
        result.beams = std::move(candidate);
        result.weighted_sum_rate_history.push_back(rate);
        ++result.iterations;
        if (rate - previous <= options.relative_tolerance * std::max(1.0, previous)) {
            break;
        }
    }
    return result;
}

Perturbation perturb_symbols(const Matrix& filter, const std::vector<Complex>& symbols,
                             double period, PerturbationOptions options) {
    if (filter.columns != symbols.size() || symbols.empty() || !(period > 0.0)
        || !std::isfinite(period) || options.integer_radius < 0 || options.maximum_sweeps < 1
        || options.candidate_budget < 1) throw std::invalid_argument("Invalid vector-perturbation configuration");
    for (Complex value : filter.values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            throw std::invalid_argument("Nonfinite perturbation filter");
        }
    }
    for (Complex value : symbols) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
            throw std::invalid_argument("Nonfinite perturbation symbol");
        }
    }
    Perturbation result;
    result.integer_offsets.resize(symbols.size());
    result.unscaled_transmit = multiply(filter, symbols);
    result.original_energy = result.selected_energy = vector_energy(result.unscaled_transmit);
    result.candidates = 1;
    std::vector<double> column_energy(filter.columns);
    for (std::size_t column = 0; column < filter.columns; ++column) {
        for (std::size_t row = 0; row < filter.rows; ++row) {
            column_energy[column] += std::norm(filter(row, column));
        }
    }
    for (int sweep = 0; sweep < options.maximum_sweeps; ++sweep) {
        bool changed = false;
        for (std::size_t coordinate = 0; coordinate < 2 * symbols.size(); ++coordinate) {
            const std::size_t layer = coordinate / 2;
            const bool quadrature = coordinate % 2 != 0;
            const double current = quadrature ? result.integer_offsets[layer].imag() : result.integer_offsets[layer].real();
            Complex accepted_step = 0.0;
            double best_energy = result.selected_energy;
            for (int direction : {-1, 1}) {
                if (std::abs(current + direction) > options.integer_radius) {
                    continue;
                }
                if (result.candidates >= options.candidate_budget) {
                    result.budget_exhausted = true;
                    break;
                }
                const Complex step = quadrature ? Complex{0.0, period * direction} : Complex{period * direction, 0.0};
                Complex projection = 0.0;
                for (std::size_t row = 0; row < filter.rows; ++row) {
                    projection += std::conj(result.unscaled_transmit[row]) * filter(row, layer);
                }
                const double energy = result.selected_energy + 2.0 * std::real(step * projection) + std::norm(step) * column_energy[layer];
                ++result.candidates;
                if (energy < best_energy - 1e-12 * std::max(1.0, best_energy)) {
                    best_energy = energy;
                    accepted_step = step;
                }
            }
            if (accepted_step != Complex{}) {
                result.integer_offsets[layer] += accepted_step / period;
                for (std::size_t row = 0; row < filter.rows; ++row) {
                    result.unscaled_transmit[row] += accepted_step * filter(row, layer);
                }
                result.selected_energy = vector_energy(result.unscaled_transmit);
                changed = true;
            }
            if (result.budget_exhausted) {
                break;
            }
        }
        if (!changed || result.budget_exhausted) {
            break;
        }
    }
    return result;
}

// UE modulo reception: wrap each real axis and sum the Gaussian aliases.
Complex complex_modulo(Complex value, double period) {
    if (!(period > 0.0) || !std::isfinite(period)) {
        throw std::invalid_argument("Invalid modulo period");
    }
    const auto wrap = [period](double component) { return component - period * std::floor(component / period + 0.5); };
    return {wrap(value.real()), wrap(value.imag())};
}

std::vector<double> wrapped_gaussian_llrs(Complex equalized, double noise,
                                         const Constellation& qam, double clip) {
    if (!(noise > 0.0) || !std::isfinite(noise) || !(clip > 0.0)
        || !std::isfinite(clip) || !std::isfinite(equalized.real()) || !std::isfinite(equalized.imag())
        || qam.axis_levels.size() < 2) throw std::invalid_argument("Invalid modulo demapper input");
    const double period = qam.axis_levels.size() * (qam.axis_levels[1] - qam.axis_levels[0]);
    std::vector<double> llrs(qam.bits_per_symbol);
    // The first Fourier coefficient bounds the deviation from uniform density.
    if (pi * pi * noise / (period * period) > 36.0) {
        return llrs;
    }
    const Complex value = complex_modulo(equalized, period);
    const int aliases = static_cast<int>(std::ceil(std::sqrt(36.0 * noise) / period)) + 2;
    for (int axis = 0; axis < 2; ++axis) {
        const double coordinate = axis == 0 ? value.real() : value.imag();
        std::vector<double> likelihood(qam.axis_levels.size());
        for (std::size_t level = 0; level < qam.axis_levels.size(); ++level) {
            double sum = -std::numeric_limits<double>::infinity();
            for (int shift = -aliases; shift <= aliases; ++shift) {
                const double error = coordinate - qam.axis_levels[level] + shift * period;
                sum = log_add(sum, -error * error / noise);
            }
            likelihood[level] = sum;
        }
        for (int bit = axis; bit < qam.bits_per_symbol; bit += 2) {
            double zero = -std::numeric_limits<double>::infinity();
            double one = zero;
            for (std::size_t level = 0; level < qam.axis_levels.size(); ++level) {
                const std::size_t label = axis == 0 ? qam.axis_labels[level * qam.axis_levels.size()] : qam.axis_labels[level];
                double& sum = qam.bit(label, bit) == 0 ? zero : one;
                sum = log_add(sum, likelihood[level]);
            }
            llrs[bit] = std::clamp(zero - one, -clip, clip);
        }
    }
    return llrs;
}

} // namespace isac::mimo
