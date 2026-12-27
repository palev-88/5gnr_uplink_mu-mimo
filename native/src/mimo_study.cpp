// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

/// @file mimo_study.cpp
/// @brief Low-level C++17 kernels for QR sphere/K-best/DARE/NKR search,
///        COIL pairwise spanning-tree approximations, and CSR / quasi-cyclic
///        $Z$-circulant belief-propagation and row-layered min-sum LDPC decoding.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "maxstar_lut.hpp"
#include "nr_mimo/linalg.hpp"

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

namespace {
using Complex = std::complex<double>;
constexpr int max_layers = 64, max_qam = 256, max_bits = 8;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double tiny_pivot = 1e-14;
using Path = std::array<int, max_layers>;
using BoundEntry = std::pair<double, int>;

std::vector<BoundEntry> build_visiting_order(int side) {
    const int size = side*side;
    std::vector<BoundEntry> order(4*size*size);
    for (int near = 0; near < size; ++near)
        for (int quadrant = 0; quadrant < 4; ++quadrant) {
            int sign_i = (quadrant & 2) ? -1 : 1, sign_q = (quadrant & 1) ? -1 : 1;
            auto begin = order.begin() + (4*near+quadrant)*size;
            for (int point = 0; point < size; ++point) {
                int di = point/side-near/side, dq = point%side-near%side;
                double radius = std::hypot(di, dq);
                double lower = di*sign_i < 0 && dq*sign_q < 0 ? radius
                    : std::max(0.0, radius-1/std::sqrt(2.0));
                begin[point] = {lower*lower, point};
            }
            std::sort(begin, begin+size);
        }
    return order;
}

const BoundEntry* visiting_order(int side) {
    switch (side) {
        case 2: { static const auto order = build_visiting_order(2); return order.data(); }
        case 4: { static const auto order = build_visiting_order(4); return order.data(); }
        case 8: { static const auto order = build_visiting_order(8); return order.data(); }
        default: { static const auto order = build_visiting_order(16); return order.data(); }
    }
}

struct Search {
    const Complex* r;
    const Complex* z;
    const Complex* symbols;
    const std::int32_t* grid;
    int layers, qm, side;
    double low, step, noise, clip;
    const BoundEntry* ordered_bounds;
    Path path{};
    double best = inf;
    std::array<std::array<double, 2>, max_layers * max_bits> minima{};
    std::uint32_t scores = 0;
    std::uint32_t budget = std::numeric_limits<std::uint32_t>::max();
    bool exhausted = false;

    bool spend(int count) {
        if (static_cast<std::uint32_t>(count) > budget - scores) {
            exhausted = true;
            return false;
        }
        scores += count;
        return true;
    }

    int bit(int symbol, int b) const { return (symbol >> (qm - 1 - b)) & 1; }
    int slice(double x) const {
        return static_cast<int>(std::clamp(std::round((x - low) / step), 0.0, double(side - 1)));
    }
    int label(int i, int q) const { return grid[i * side + q]; }
    Complex center(int k, const Path& p) const {
        Complex result = z[k];
        for (int j = k + 1; j < layers; ++j) result -= r[k * layers + j] * symbols[p[j]];
        return result;
    }
    void leaf(double d) {
        best = std::min(best, d);
        for (int k = 0; k < layers; ++k)
            for (int b = 0; b < qm; ++b) {
                auto& m = minima[k * qm + b][bit(path[k], b)];
                m = std::min(m, d);
            }
    }
    double bound(int free_through) const {
        double radius = best;
        const double ceiling = best + clip * noise;
        for (int k = 0; k < layers; ++k)
            for (int b = 0; b < qm; ++b) {
                const auto& m = minima[k * qm + b];
                double eligible = k <= free_through ? std::max(m[0], m[1]) : m[bit(path[k], b)];
                radius = std::max(radius, std::min(ceiling, eligible));
            }
        return radius;
    }
    bool outside(double d, double radius) const {
        return d > radius + 1e-12 * (1.0 + std::abs(radius));
    }
    double full_metric() {
        double d = 0.0;
        for (int k = 0; k < layers; ++k)
            d += std::norm(center(k, path) - r[k * layers + k] * symbols[path[k]]);
        return d;
    }
    void seed() {
        for (auto& m : minima) m = {inf, inf};
        for (int k = layers - 1; k >= 0; --k) {
            Complex pivot = r[k * layers + k];
            Complex value = std::abs(pivot) > tiny_pivot ? center(k, path)/pivot : Complex{};
            path[k] = label(slice(value.real()), slice(value.imag()));
        }
        if (!spend(layers)) return;
        leaf(full_metric());
        if (std::isfinite(clip)) return;
        for (int k = 0; k < layers; ++k)
            for (int b = 0; b < qm; ++b) {
                if (!spend(layers)) return;
                int mask = 1 << b;
                path[k] ^= mask;
                leaf(full_metric());
                path[k] ^= mask;
            }
    }
    void visit(int k, double parent, int mode) {
        if (k < 0) { leaf(parent); return; }
        Complex pivot = r[k * layers + k], target = center(k, path);
        auto descend = [&](int s, double metric) {
            path[k] = s;
            if (!outside(metric, bound(k - 1))) visit(k - 1, metric, mode);
        };
        if (mode == 0 || std::abs(pivot) <= tiny_pivot) {
            if (!spend(side * side)) return;
            std::array<std::pair<double, int>, max_qam> choices;
            for (int s = 0; s < side * side; ++s)
                choices[s] = {parent + std::norm(target - pivot * symbols[s]), s};
            std::sort(choices.begin(), choices.begin() + side * side);
            for (int i = 0; !exhausted && i < side * side && !outside(choices[i].first, bound(k)); ++i)
                descend(choices[i].second, choices[i].first);
            return;
        }

        // GeoSphere: lazily merge ordered vertical PAM columns. A column
        // enters when the nearest point of the preceding column is visited.
        const Complex obs = target / pivot;
        const int i0 = slice(obs.real()), q0 = slice(obs.imag());
        if (mode == 4) {
            // Nikitopoulos et al., Eq. (6)–(7). The precomputed bound
            // controls the sibling break. Exact distance only prunes children.
            int quadrant = (obs.real() < low+step*i0 ? 2 : 0) | (obs.imag() < low+step*q0 ? 1 : 0);
            int size = side*side;
            const auto* order = ordered_bounds + (4*(i0*side+q0)+quadrant)*size;
            double gain = std::norm(pivot)*step*step;
            for (int i = 0; !exhausted && i < size && !outside(parent+gain*order[i].first, bound(k)); ++i) {
                if (!spend(1)) return;
                int symbol = grid[order[i].second];
                double metric = parent+std::norm(target-pivot*symbols[symbol]);
                descend(symbol, metric);
            }
            return;
        }
        auto zigzag = [&](double x, int nearest) {
            std::array<int, 16> order{};
            order[0] = nearest;
            int left = nearest - 1, right = nearest + 1;
            for (int j = 1; j < side; ++j) {
                if (right == side || (left >= 0 && x - (low + step * left) <= (low + step * right) - x))
                    order[j] = left--;
                else order[j] = right++;
            }
            return order;
        };
        auto inphase = zigzag(obs.real(), i0), quadrature = zigzag(obs.imag(), q0);
        struct Candidate { double metric; int column, row; };
        std::array<Candidate, 16> pending;
        int used = 0;
        auto push = [&](int column, int row) {
            if (column == side || row == side) return;
            int i = inphase[column], q = quadrature[row];
            const double di = std::max(0.0, std::abs(i - i0) - 0.5);
            const double dq = std::max(0.0, std::abs(q - q0) - 0.5);
            const double lower = parent + std::norm(pivot) * step * step * (di * di + dq * dq);
            if (outside(lower, bound(k))) return;
            pending[used++] = {parent + std::norm(target - pivot * symbols[label(i, q)]), column, row};
            ++scores;
        };
        push(0, 0);
        while (used) {
            auto next = std::min_element(pending.begin(), pending.begin() + used,
                [](const auto& a, const auto& b) { return a.metric < b.metric; });
            Candidate c = *next;
            *next = pending[--used];
            if (outside(c.metric, bound(k))) break;
            descend(label(inphase[c.column], quadrature[c.row]), c.metric);
            push(c.column, c.row + 1);
            if (c.row == 0) push(c.column + 1, 0);
        }
    }
    void output(double* llr) const {
        for (int i = 0; i < layers * qm; ++i) {
            double l = (minima[i][1] - minima[i][0]) / noise;
            llr[i] = std::clamp(l, -clip, clip);
        }
    }
    void dare(int width, double region, double* llr) {
        struct Node { Path path; double metric; };
        std::array<Node, 16> parents{}, children{};
        int count = 1;
        for (int k = layers - 1; k >= 0; --k) {
            Complex pivot = r[k * layers + k];
            double pivot2 = std::norm(pivot);
            double smallest = inf;
            std::array<std::array<int, 4>, 16> labels{};
            std::array<int, 16> sizes{};
            std::array<Complex, 16> observation;
            for (int n = 0; n < count; ++n) {
                smallest = std::min(smallest, parents[n].metric);
                observation[n] = center(k, parents[n].path) / pivot;
                const auto obs = observation[n];
                int i = slice(obs.real()), q = slice(obs.imag());
                double di = (obs.real() - low) / step - i, dq = (obs.imag() - low) / step - q;
                int ii = std::clamp(i + (di >= 0 ? 1 : -1), 0, side - 1);
                int qq = std::clamp(q + (dq >= 0 ? 1 : -1), 0, side - 1);
                auto& order = labels[n];
                int used = 0;
                auto append = [&](int s) {
                    if (std::find(order.begin(), order.begin() + used, s) == order.begin() + used)
                        order[used++] = s;
                };
                append(label(i, q));
                bool near_i = ii != i && std::abs(di) >= region;
                bool near_q = qq != q && std::abs(dq) >= region;
                if (near_i && (!near_q || std::abs(di) > std::abs(dq))) append(label(ii, q));
                if (near_q) append(label(i, qq));
                if (near_i) append(label(ii, q));
                if (near_i && near_q) append(label(ii, qq));
                sizes[n] = used;
            }
            const double threshold = smallest + (width + 1) * step * step * pivot2 / (8 * noise);
            std::array<Node, 16> first{};
            int used = 0;
            for (int rank = 0; rank < 4; ++rank)
                for (int n = 0; n < count && used < width; ++n) {
                    if (rank >= sizes[n]) continue;
                    const int s = labels[n][rank];
                    Node node = parents[n];
                    node.path[k] = s;
                    node.metric += pivot2 * std::norm(observation[n] - symbols[s]) / noise - std::norm(symbols[s]);
                    ++scores;
                    if (rank == 0) first[n] = node;
                    if (node.metric < threshold) children[used++] = node;
                    else sizes[n] = rank + 1;
                }
            if (used) { parents = children; count = used; }
            else parents = first;
        }
        for (auto& m : minima) m = {inf, inf};
        for (int n = 0; n < count; ++n) { path = parents[n].path; leaf(parents[n].metric * noise); }
        output(llr);
    }
    /// @brief Breadth-first K-best tree search keeping at most `width` ($K$)
    ///        lowest-metric partial paths per level.
    ///
    /// **Separable 1-D PAM Zigzag Pruning ($|Q| \ge 16$, $R_{kk} > 0$):**
    /// Instead of generating and sorting all $K \times |Q|$ children at every
    /// level, each surviving parent orders the I and Q PAM axes in $O(\sqrt{|Q|})$
    /// zigzag order and maintains a running size-$K$ max-heap of the best child
    /// metrics seen at level `k`. Any `(col_rank, row_rank)` pair whose lower
    /// bound exceeds the current $K$-th best metric (`kth_best_bound`) breaks
    /// out of the inner Q-axis (or outer I-axis) loop immediately, while
    /// preserving the exact IEEE-754 expression `(er*er + ei*ei)` and original
    /// expansion-order tie-breaker `parent * |Q| + symbol`.
    ///
    /// Soft LLR aggregation `rule`:
    /// - `0`: max-log over the $K$ leaf survivors,
    /// - `1`: exact log-sum-exp over the $K$ leaf survivors,
    /// - `2`: lookup-table `max*` folded in survivor order.
    void kbest(int width, double* llr, int rule = 0) {
        struct Survivor {
            Path path;
            double metric;
        };
        struct Candidate {
            double metric;
            int expansion_order;
            int parent_idx;
            int symbol_label;
        };
        struct KbestScratch {
            std::vector<Survivor> parents;
            std::vector<Survivor> survivors;
            std::vector<Candidate> children;
            std::vector<double> top_k_heap;
        };
        thread_local KbestScratch* kb_ptr = nullptr;
        if (!kb_ptr) {
            kb_ptr = new KbestScratch();
        }
        auto& parents = kb_ptr->parents;
        auto& survivors = kb_ptr->survivors;
        auto& children = kb_ptr->children;
        auto& top_k_heap = kb_ptr->top_k_heap;

        parents.assign(1, Survivor{Path{}, 0.0});
        const int alphabet = side * side;
        const auto better_candidate = [](const Candidate& a, const Candidate& b) {
            return std::tie(a.metric, a.expansion_order) < std::tie(b.metric, b.expansion_order);
        };

        for (int k = layers - 1; k >= 0; --k) {
            children.clear();
            const int parent_count = static_cast<int>(parents.size());
            const Complex pivot = r[k * layers + k];
            const bool real_positive_pivot = (pivot.imag() == 0.0 && pivot.real() > tiny_pivot);

            if (real_positive_pivot && alphabet >= 16) {
                const double r_kk = pivot.real();
                const double inv_r_kk = 1.0 / r_kk;
                top_k_heap.clear();
                double kth_best_bound = inf;

                for (int p = 0; p < parent_count; ++p) {
                    const double parent_metric = parents[p].metric;
                    if (parent_metric > kth_best_bound) {
                        continue;
                    }
                    const Complex target = center(k, parents[p].path);
                    const int nearest_inphase = slice(target.real() * inv_r_kk);
                    const int nearest_quadrature = slice(target.imag() * inv_r_kk);
                    std::array<int, 16> inphase_order{};
                    std::array<int, 16> quadrature_order{};
                    std::array<double, 16> inphase_sq_dist{};
                    std::array<double, 16> quadrature_sq_dist{};

                    const auto build_axis_order = [&](double target_coord, int near_idx,
                                                      std::array<int, 16>& axis_ord,
                                                      std::array<double, 16>& axis_dist) {
                        axis_ord[0] = near_idx;
                        const double diff0 = target_coord - r_kk * (low + step * near_idx);
                        axis_dist[0] = diff0 * diff0;
                        int left = near_idx - 1;
                        int right = near_idx + 1;
                        for (int j = 1; j < side; ++j) {
                            int pick = 0;
                            if (right == side) {
                                pick = left--;
                            } else if (left < 0) {
                                pick = right++;
                            } else {
                                const double dist_left = std::abs(target_coord - r_kk * (low + step * left));
                                const double dist_right = std::abs(target_coord - r_kk * (low + step * right));
                                pick = (dist_left <= dist_right) ? left-- : right++;
                            }
                            axis_ord[j] = pick;
                            const double diff = target_coord - r_kk * (low + step * pick);
                            axis_dist[j] = diff * diff;
                        }
                    };
                    build_axis_order(target.real(), nearest_inphase, inphase_order, inphase_sq_dist);
                    build_axis_order(target.imag(), nearest_quadrature, quadrature_order, quadrature_sq_dist);

                    const int base_order = p * alphabet;
                    for (int col_rank = 0; col_rank < side; ++col_rank) {
                        const double metric_with_re = parent_metric + inphase_sq_dist[col_rank];
                        if (metric_with_re + quadrature_sq_dist[0] > kth_best_bound) {
                            break;
                        }
                        const int grid_row_offset = inphase_order[col_rank] * side;
                        for (int row_rank = 0; row_rank < side; ++row_rank) {
                            if (metric_with_re + quadrature_sq_dist[row_rank]
                                > kth_best_bound + 1e-12 * (1.0 + std::abs(kth_best_bound))) {
                                break;
                            }
                            const int symbol_label = grid[grid_row_offset + quadrature_order[row_rank]];
                            // Preserve exact IEEE-754 rounding of std::norm(target - pivot * symbols[s]).
                            const double err_re = target.real() - r_kk * symbols[symbol_label].real();
                            const double err_im = target.imag() - r_kk * symbols[symbol_label].imag();
                            const double candidate_metric = parent_metric + (err_re * err_re + err_im * err_im);
                            ++scores;
                            if (candidate_metric > kth_best_bound) {
                                continue;
                            }
                            children.push_back({candidate_metric, base_order + symbol_label, p, symbol_label});

                            if (static_cast<int>(top_k_heap.size()) < width) {
                                top_k_heap.push_back(candidate_metric);
                                if (static_cast<int>(top_k_heap.size()) == width) {
                                    std::make_heap(top_k_heap.begin(), top_k_heap.end());
                                    kth_best_bound = top_k_heap.front();
                                }
                            } else if (candidate_metric < kth_best_bound) {
                                std::pop_heap(top_k_heap.begin(), top_k_heap.end());
                                top_k_heap.back() = candidate_metric;
                                std::push_heap(top_k_heap.begin(), top_k_heap.end());
                                kth_best_bound = top_k_heap.front();
                            }
                        }
                    }
                }
            } else {
                for (int p = 0; p < parent_count; ++p) {
                    const Complex target = center(k, parents[p].path);
                    const int base_order = p * alphabet;
                    for (int s = 0; s < alphabet; ++s) {
                        ++scores;
                        children.push_back({parents[p].metric + std::norm(target - pivot * symbols[s]),
                                            base_order + s, p, s});
                    }
                }
            }

            const int keep_count = std::min(width, static_cast<int>(children.size()));
            if (static_cast<int>(children.size()) > 2 * keep_count) {
                std::nth_element(children.begin(), children.begin() + keep_count,
                                 children.end(), better_candidate);
                std::sort(children.begin(), children.begin() + keep_count, better_candidate);
            } else {
                std::partial_sort(children.begin(), children.begin() + keep_count,
                                  children.end(), better_candidate);
            }
            survivors.clear();
            for (int i = 0; i < keep_count; ++i) {
                const Candidate& c = children[i];
                survivors.push_back({parents[c.parent_idx].path, c.metric});
                survivors.back().path[k] = c.symbol_label;
            }
            std::swap(parents, survivors);
        }
        if (rule == 2) {
            for (int i = 0; i < layers * qm; ++i) {
                const int k = i / qm, b = i % qm;
                std::array<double, 2> j{-inf, -inf};
                for (const auto& node : parents) j[bit(node.path[k], b)] = nr_mimo::maxstar_lut(j[bit(node.path[k], b)], -node.metric / noise);
                const double l = std::isfinite(j[0]) && std::isfinite(j[1]) ? j[0] - j[1] : std::isfinite(j[0]) ? clip : -clip;
                llr[i] = std::clamp(l, -clip, clip);
            }
            return;
        }
        if (rule == 1) {
            for (int i = 0; i < layers * qm; ++i) {
                const int k = i / qm, b = i % qm;
                std::array<double, 2> low{inf, inf}, total{0.0, 0.0};
                for (const auto& node : parents) low[bit(node.path[k], b)] = std::min(low[bit(node.path[k], b)], node.metric);
                for (const auto& node : parents) total[bit(node.path[k], b)] += std::exp((low[bit(node.path[k], b)] - node.metric) / noise);
                double l = (low[1] - low[0]) / noise;  // +-inf if one value is absent
                if (std::isfinite(low[0]) && std::isfinite(low[1])) l += std::log(total[0]) - std::log(total[1]);
                llr[i] = std::clamp(l, -clip, clip);
            }
            return;
        }
        for (auto& m : minima) m = {inf, inf};
        for (const auto& node : parents) { path = node.path; leaf(node.metric); }
        output(llr);
    }
};

double boxplus(double a, double b) {
    const double aa = std::abs(a), bb = std::abs(b);
    double magnitude = std::min(aa, bb);
    if (std::isfinite(aa) && std::isfinite(bb))
        magnitude = magnitude + std::log1p(std::exp(-aa - bb)) - std::log1p(std::exp(-std::abs(aa - bb)));
    return (a < 0) != (b < 0) ? -magnitude : magnitude;
}

double phi(double magnitude) {
    return std::log1p(2.0 / std::expm1(std::max(magnitude, 1e-22)));
}
}

namespace {
void run_search(int n, int layers, int qm, int side, const double* levels,
    const std::int32_t* grid, const double* constellation, const double* upper,
    const double* projected, double noise, double clip, int mode, int width, double region,
    double* llr, std::uint32_t* scores, std::uint32_t budget, std::uint8_t* completed) {
    std::array<Complex, max_qam> symbols;
    std::array<Complex, max_layers * max_layers> r;
    std::array<Complex, max_layers> z;
    const auto* order = mode == 4 ? visiting_order(side) : nullptr;
    for (int i = 0; i < side * side; ++i) symbols[i] = {constellation[2*i], constellation[2*i+1]};
    for (int re = 0; re < n; ++re) {
        for (int i = 0; i < layers * layers; ++i) r[i] = {upper[2*i], upper[2*i+1]};
        for (int i = 0; i < layers; ++i) z[i] = {projected[2*i], projected[2*i+1]};
        Search search{r.data(), z.data(), symbols.data(), grid, layers, qm, side,
            levels[0], levels[1] - levels[0], noise, clip, order};
        search.budget = budget;
        if (mode == 2) search.dare(width, region, llr);
        else if (mode == 3) search.kbest(width, llr);
        else if (mode == 5) search.kbest(width, llr, 1);
        else if (mode == 6) search.kbest(width, llr, 2);
        else {
            search.seed();
            if (!search.exhausted) search.visit(layers - 1, 0.0, mode);
            if (search.exhausted)
                std::fill_n(llr, layers * qm, std::numeric_limits<double>::quiet_NaN());
            else search.output(llr);
        }
        if (completed) completed[re] = !search.exhausted;
        scores[re] = search.scores;
        upper += 2 * layers * layers;
        projected += 2 * layers;
        llr += layers * qm;
    }
}
}

EXPORT int mimo_max_layers() { return max_layers; }

EXPORT void mimo_search(int n, int layers, int qm, int side, const double* levels,
    const std::int32_t* grid, const double* constellation, const double* upper,
    const double* projected, double noise, double clip, int mode, int width, double region,
    double* llr, std::uint32_t* scores) {
    run_search(n, layers, qm, side, levels, grid, constellation, upper, projected, noise, clip,
        mode, width, region, llr, scores, std::numeric_limits<std::uint32_t>::max(), nullptr);
}

EXPORT void mimo_nkr_budgeted(int n, int layers, int qm, int side, const double* levels,
    const std::int32_t* grid, const double* constellation, const double* upper,
    const double* projected, double noise, double clip, std::uint32_t budget,
    double* llr, std::uint32_t* scores, std::uint8_t* completed) {
    run_search(n, layers, qm, side, levels, grid, constellation, upper, projected, noise, clip,
        4, 0, 0.0, llr, scores, budget, completed);
}

namespace {
using BitBins = std::array<double, 4>;
using nr_mimo::log_add;

void pair_bit_logs(int qam, int qm, int first_bit, const std::vector<double>& probability,
                   const std::vector<double>& weight, double maximum,
                   std::array<BitBins, max_bits>& logs) {
    std::array<std::array<double, max_qam>, 2> marginal{};
    const int shift = qm - 1 - first_bit;
    // Share the sum over the first symbol between every second-symbol bit.
    for (int a = 0; a < qam; ++a) {
        auto& row = marginal[(a >> shift) & 1];
        for (int b = 0; b < qam; ++b)
            row[b] += probability[a*qam+b];
    }
    std::array<bool, 2> need_log{};
    for (int q = 0; q < qm; ++q) {
        auto& bins = logs[q];
        bins = {};
        for (int state = 0; state < 2; ++state) {
            for (int b = 0; b < qam; ++b)
                bins[2*state + ((b >> (qm-1-q)) & 1)] += marginal[state][b];
            need_log[state] |= std::min(bins[2*state], bins[2*state+1]) <= 1e-250;
        }
    }
    for (int state = 0; state < 2; ++state) {
        std::array<double, max_qam> peak, log_marginal;
        if (need_log[state]) {
            // Recover rare bins with a separate log-sum-exp per second symbol.
            // The expensive fallback is shared by all of that symbol's bits.
            peak.fill(-inf);
            log_marginal.fill(0.);
            for (int a = 0; a < qam; ++a) {
                if (((a >> shift) & 1) != state) continue;
                for (int b = 0; b < qam; ++b)
                    peak[b] = std::max(peak[b], weight[a*qam+b]);
            }
            for (int a = 0; a < qam; ++a) {
                if (((a >> shift) & 1) != state) continue;
                for (int b = 0; b < qam; ++b)
                    log_marginal[b] += std::exp(weight[a*qam+b] - peak[b]);
            }
            for (int b = 0; b < qam; ++b)
                log_marginal[b] = peak[b] - maximum + std::log(log_marginal[b]);
        }
        for (int q = 0; q < qm; ++q) {
            for (int value = 0; value < 2; ++value) {
                double& bin = logs[q][2*state+value];
                if (bin > 1e-250) {
                    bin = std::log(bin);
                    continue;
                }
                double top = -inf;
                for (int b = 0; b < qam; ++b)
                    if (((b >> (qm-1-q)) & 1) == value) top = std::max(top, log_marginal[b]);
                double sum = 0.;
                for (int b = 0; b < qam; ++b)
                    if (((b >> (qm-1-q)) & 1) == value) sum += std::exp(log_marginal[b] - top);
                bin = top + std::log(sum);
            }
        }
    }
}

void coil(int vectors, int layers, int qm, const double* constellation,
    const double* mean, const double* covariance, double* singles, double* fields,
    std::int32_t* endpoints, double* coupling, double* marginals, bool exact_pair) {
    constexpr int max_nodes = max_layers * max_bits;
    struct Edge { int i, j; double first, second, gamma, score; };
    const int qam = 1 << qm, nodes = layers * qm;
    std::array<Complex, max_qam> symbols;
    std::array<double, max_qam> energy;
    for (int a = 0; a < qam; ++a) {
        symbols[a] = {constellation[2*a], constellation[2*a+1]};
        energy[a] = exact_pair ? std::norm(symbols[a]) : 0.;
    }
    auto bit = [qm](int a, int b) { return (a >> (qm - 1 - b)) & 1; };
    std::vector<double> weight(qam * qam), probability(qam * qam);
    std::vector<Edge> edges;
    edges.reserve(nodes * nodes / 2);
    std::vector<std::array<Complex, max_qam>> delta(layers);
    for (int re = 0; re < vectors; ++re) {
        std::array<double, max_layers> variance;
        for (int i = 0; i < layers; ++i) {
            variance[i] = covariance[2*(i*layers+i)];
            Complex center{mean[2*i], mean[2*i+1]};
            std::array<double, max_qam> metric;
            for (int a = 0; a < qam; ++a) {
                delta[i][a] = symbols[a] - center;
                metric[a] = -std::norm(delta[i][a]) / variance[i];
            }
            for (int b = 0; !exact_pair && b < qm; ++b) {
                std::array<double, 2> maximum{-inf, -inf}, sum{};
                for (int a = 0; a < qam; ++a) maximum[bit(a,b)] = std::max(maximum[bit(a,b)], metric[a]);
                for (int a = 0; a < qam; ++a) sum[bit(a,b)] += std::exp(metric[a] - maximum[bit(a,b)]);
                singles[i*qm+b] = fields[i*qm+b] = maximum[0] - maximum[1] + std::log(sum[0]/sum[1]);
            }
        }
        edges.clear();
        for (int i = 0; i < layers; ++i)
            for (int j = i + 1; j < layers; ++j) {
                int index = 2*(i*layers+j);
                Complex c{covariance[index], covariance[index+1]};
                double det = variance[i]*variance[j] - std::norm(c), maximum = -inf;
                for (int a = 0; a < qam; ++a) {
                    Complex u = delta[i][a];
                    double da = variance[j] * std::norm(u);
                    for (int b = 0; b < qam; ++b) {
                        Complex v = delta[j][b];
                        double metric = -(da + variance[i]*std::norm(v) - 2*std::real(std::conj(u)*c*v))/det
                            + energy[a] + energy[b];
                        weight[a*qam+b] = metric;
                        maximum = std::max(maximum, metric);
                    }
                }
                for (int k = 0; k < qam*qam; ++k) probability[k] = std::exp(weight[k] - maximum);
                for (int p = 0; p < qm; ++p) {
                    std::array<BitBins, max_bits> logs;
                    pair_bit_logs(qam, qm, p, probability, weight, maximum, logs);
                    for (int q = 0; q < qm; ++q) {
                        const auto [aa, ab, ba, bb] = logs[q];
                        double first = 0.5*(aa + ab - ba - bb), second = 0.5*(aa + ba - ab - bb);
                        double gamma = 0.5*(aa + bb - ab - ba);
                        auto uncertainty = [](double llr) {
                            double p = std::exp(-std::abs(llr));
                            return 4*p / ((1+p)*(1+p));
                        };
                        double score = gamma*gamma*uncertainty(first)*uncertainty(second);
                        if (exact_pair) {
                            const std::array<double, 2> row{log_add(aa, ab), log_add(ba, bb)};
                            const std::array<double, 2> col{log_add(aa, ba), log_add(ab, bb)};
                            if (q == 0) singles[p] = fields[p] = row[0] - row[1];
                            if (p == 0) singles[qm+q] = fields[qm+q] = col[0] - col[1];
                            const double total = log_add(row[0], row[1]);
                            score = 0.;
                            for (int b = 0; b < 4; ++b)
                                score += std::exp(logs[q][b] - total)
                                    * (logs[q][b] - row[b/2] - col[b%2] + total);
                        }
                        edges.push_back({i*qm+p, j*qm+q, first, second, gamma, score});
                    }
                }
            }
        std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.score > b.score; });
        std::array<int, max_nodes> root, order{}, parent{}, link{};
        std::array<double, max_nodes> beliefs;
        auto find = [&](int i) { while (root[i] != i) i = root[i]; return i; };
        for (int i = 0; i < nodes; ++i) root[i] = i;
        int used = 0;
        for (const auto& e : edges) {
            int a = find(e.i), b = find(e.j);
            if (a == b) continue;
            root[a] = b;
            fields[e.i] += e.first - singles[e.i];
            fields[e.j] += e.second - singles[e.j];
            endpoints[2*used] = e.i;
            endpoints[2*used+1] = e.j;
            coupling[used++] = e.gamma;
            if (used == nodes - 1) break;
        }
        // Exact marginalization on the selected tree for uncoded BER only.
        // The coded path consumes the fields and edges directly.
        if (marginals) {
        std::fill_n(parent.begin(), nodes, -1);
        parent[0] = 0;
        int reached = 1;
        for (int i = 0; i < reached; ++i) {
            int u = order[i];
            for (int e = 0; e < used; ++e) {
                int a = endpoints[2*e], b = endpoints[2*e+1];
                int v = a == u ? b : b == u ? a : -1;
                if (v < 0 || parent[v] >= 0) continue;
                parent[v] = u;
                link[v] = e;
                order[reached++] = v;
            }
        }
        std::copy_n(fields, nodes, beliefs.begin());
        for (int i = nodes-1; i > 0; --i) {
            int v = order[i];
            beliefs[parent[v]] += boxplus(beliefs[v], coupling[link[v]]);
        }
        marginals[0] = beliefs[0];
        for (int i = 1; i < nodes; ++i) {
            int v = order[i];
            double g = coupling[link[v]];
            marginals[v] = beliefs[v] + boxplus(marginals[parent[v]] - boxplus(beliefs[v], g), g);
        }
        marginals += nodes;
        }
        singles += nodes; fields += nodes;
        endpoints += 2*(nodes-1); coupling += nodes-1;
        mean += 2*layers; covariance += 2*layers*layers;
    }
}
}

EXPORT void mimo_coil(int vectors, int layers, int qm, const double* constellation,
    const double* mean, const double* covariance, double* singles, double* fields,
    std::int32_t* endpoints, double* coupling, double* marginals) {
    coil(vectors, layers, qm, constellation, mean, covariance, singles, fields, endpoints,
         coupling, marginals, false);
}

EXPORT void mimo_coil_exact_pair(int vectors, int qm, const double* constellation,
    const double* mean, const double* covariance, double* singles, double* fields,
    std::int32_t* endpoints, double* coupling, double* marginals) {
    coil(vectors, 2, qm, constellation, mean, covariance, singles, fields, endpoints,
         coupling, marginals, true);
}

namespace {
// Coupling edges on different REs are disjoint trees after one-to-one rate recovery.
struct CoilForest {
    std::vector<std::vector<int>> neighbors;
    std::vector<int> target, parent, order;
    std::vector<double> messages;

    CoilForest(int variables, int pairs, const std::int32_t* endpoints)
        : neighbors(variables), target(endpoints, endpoints+2*pairs), parent(variables, -2), messages(2*pairs) {
        for (int e = 0; e < 2*pairs; ++e) neighbors[target[e^1]].push_back(e);
        for (int v = 0; v < variables; ++v) {
            if (neighbors[v].empty() || parent[v] != -2) continue;
            std::size_t cursor = order.size();
            order.push_back(v);
            parent[v] = -1;
            while (cursor < order.size()) {
                int i = order[cursor++];
                for (int e : neighbors[i]) {
                    int j = target[e];
                    if (parent[j] != -2) continue;
                    parent[j] = e^1;
                    order.push_back(j);
                }
            }
        }
    }

    void update(std::vector<double>& belief, const double* gamma) {
        for (std::size_t e = 0; e < target.size(); ++e) belief[target[e]] -= messages[e];
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int e = parent[*it];
            if (e < 0) continue;
            messages[e] = boxplus(gamma[e/2], belief[*it]);
            belief[target[e]] += messages[e];
        }
        for (int v : order) {
            int e = parent[v];
            if (e < 0) continue;
            messages[e^1] = boxplus(gamma[e/2], belief[target[e]] - messages[e]);
            belief[v] += messages[e^1];
        }
    }
};

void ldpc(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int pairs,
    const std::int32_t* endpoints, const double* coupling, int iterations, int payload_crc,
    double* trace, std::uint8_t* syndrome, int mode, double* final_beliefs = nullptr, double check_clip = 50.0,
    bool stop_on_syndrome = false, int* sweeps_used = nullptr) {
    constexpr int max_degree = 68;
    std::vector<double> belief(channel, channel + variables), messages(offsets[checks] + 2 * pairs);
    std::array<double, max_degree> extrinsic, prefix, suffix, transformed;
    const auto clamp = [check_clip](double v) { return std::clamp(v, -check_clip, check_clip); };
    const bool wide = mode != 0, tree = mode == 2;
    CoilForest forest(tree ? variables : 0, tree ? pairs : 0, endpoints);
    if (tree) forest.update(belief, coupling);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (int row = 0; row < checks; ++row) {
            const int start = offsets[row], degree = offsets[row + 1] - start;
            bool negative = false;
            for (int j = 0; j < degree; ++j) {
                extrinsic[j] = belief[indices[start+j]] - messages[start+j];
                transformed[j] = wide ? extrinsic[j] : phi(std::abs(clamp(extrinsic[j])));
                negative ^= extrinsic[j] < 0;
            }
            prefix[0] = transformed[0];
            suffix[degree-1] = transformed[degree-1];
            for (int j = 1; j < degree; ++j)
                prefix[j] = wide ? boxplus(prefix[j-1], transformed[j]) : prefix[j-1] + transformed[j];
            for (int j = degree - 2; j >= 0; --j)
                suffix[j] = wide ? boxplus(suffix[j+1], transformed[j]) : suffix[j+1] + transformed[j];
            for (int j = 0; j < degree; ++j) {
                if (wide && std::isinf(channel[indices[start+j]])) continue;
                double msg = wide ? boxplus(j == 0 ? inf : prefix[j-1], j == degree-1 ? inf : suffix[j+1])
                    : (negative != (extrinsic[j] < 0) ? -1 : 1) *
                        phi((j == 0 ? 0 : prefix[j-1]) + (j == degree-1 ? 0 : suffix[j+1]));
                messages[start+j] = msg;
                belief[indices[start+j]] = extrinsic[j] + msg;
            }
        }
        if (tree) forest.update(belief, coupling);
        for (int p = 0; !tree && p < pairs; ++p) {
            int e = offsets[checks] + 2*p, i = endpoints[2*p], j = endpoints[2*p+1];
            double a = belief[i] - messages[e], b = belief[j] - messages[e+1];
            messages[e] = boxplus(coupling[p], wide ? b : clamp(b));
            messages[e+1] = boxplus(coupling[p], wide ? a : clamp(a));
            belief[i] = a + messages[e];
            belief[j] = b + messages[e+1];
        }
        syndrome[iteration] = 1;
        for (int row = 0; row < checks; ++row) {
            bool parity = false;
            for (int j = offsets[row]; j < offsets[row+1]; ++j) parity ^= belief[indices[j]] < 0.0;
            if (parity) { syndrome[iteration] = 0; break; }
        }
        if (trace) std::copy_n(belief.begin(), payload_crc, trace + iteration * payload_crc);
        if (sweeps_used) *sweeps_used = iteration + 1;
        if (stop_on_syndrome && syndrome[iteration]) break;
    }
    if (final_beliefs) std::copy(belief.begin(), belief.end(), final_beliefs);
}
}

EXPORT void mimo_ldpc(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int pairs,
    const std::int32_t* endpoints, const double* coupling, int iterations, int payload_crc,
    double* trace, std::uint8_t* syndrome) {
    ldpc(variables, checks, offsets, indices, channel, pairs, endpoints, coupling,
         iterations, payload_crc, trace, syndrome, 0);
}

EXPORT void mimo_ldpc_wide(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int pairs,
    const std::int32_t* endpoints, const double* coupling, int iterations, int payload_crc,
    double* trace, std::uint8_t* syndrome, int schedule) {
    ldpc(variables, checks, offsets, indices, channel, pairs, endpoints, coupling,
         iterations, payload_crc, trace, syndrome, schedule);
}

// Evaluation runs need the final codeword, while the historical diagnostic
// entry points retain their complete sweep traces.
EXPORT void mimo_ldpc_final(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int pairs,
    const std::int32_t* endpoints, const double* coupling, int iterations,
    int mode, double* final_beliefs, std::uint8_t* syndrome) {
    ldpc(variables, checks, offsets, indices, channel, pairs, endpoints, coupling,
        iterations, 0, nullptr, syndrome, mode, final_beliefs);
}

EXPORT void mimo_ldpc_final_clipped(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int pairs,
    const std::int32_t* endpoints, const double* coupling, int iterations,
    int mode, double* final_beliefs, std::uint8_t* syndrome, double check_clip) {
    ldpc(variables, checks, offsets, indices, channel, pairs, endpoints, coupling,
        iterations, 0, nullptr, syndrome, mode, final_beliefs, check_clip);
}

// Row-layered min-sum decoding of one codeword, as implemented in practical
// NR LDPC hardware.
//
// Algorithm. For every check row in order, form the variable-to-check
// messages q_j = L_v(j) - r_j. Keep the two smallest magnitudes |q| and the
// position of the smallest. The new check-to-variable message is
//   r_j = s_j * g(j == argmin ? min2 : min1),
// where s_j is the product of the other signs. g(m) = factor * m for
// normalized min-sum (rule 1) and g(m) = max(m - offset, 0) for offset
// min-sum (rule 2). The update L_v(j) = q_j + r_j is visible to the next row.
// No transcendental function is evaluated. With early_stop, decoding ends
// after the first full sweep whose hard decisions satisfy every row.
//
// Inputs: CSR rows (offsets/indices are local to this codeword), channel
// LLRs (positive favours zero), sweep budget, rule and its parameter.
// Outputs: final beliefs and the number of sweeps actually executed.
EXPORT int mimo_ldpc_min_sum(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int iterations, int rule,
    double parameter, int early_stop, double* final_beliefs, double* messages) {
    if (variables <= 0 || checks <= 0 || iterations <= 0 || (rule != 1 && rule != 2)
        || !(parameter >= 0.0) || !std::isfinite(parameter)) return -1;
    double* belief = final_beliefs;
    std::copy(channel, channel + variables, belief);
    std::fill(messages, messages + offsets[checks], 0.0);
    constexpr int max_degree = 68;
    std::array<double, max_degree> q;
    const auto shrink = [rule, parameter](double magnitude) {
        return rule == 1 ? parameter * magnitude : std::max(magnitude - parameter, 0.0);
    };
    for (int iteration = 1; iteration <= iterations; ++iteration) {
        for (int row = 0; row < checks; ++row) {
            const int start = offsets[row], degree = offsets[row + 1] - start;
            double min1 = inf, min2 = inf;
            int argmin = 0;
            bool negative = false;
            for (int j = 0; j < degree; ++j) {
                q[j] = belief[indices[start + j]] - messages[start + j];
                const double magnitude = std::abs(q[j]);
                negative ^= q[j] < 0.0;
                if (magnitude < min1) { min2 = min1; min1 = magnitude; argmin = j; }
                else if (magnitude < min2) { min2 = magnitude; }
            }
            const double first = shrink(min1), second = shrink(min2);
            for (int j = 0; j < degree; ++j) {
                const bool sign = negative != (q[j] < 0.0);
                const double magnitude = j == argmin ? second : first;
                const double message = sign ? -magnitude : magnitude;
                messages[start + j] = message;
                belief[indices[start + j]] = q[j] + message;
            }
        }
        if (!early_stop) continue;
        bool satisfied = true;
        for (int row = 0; row < checks && satisfied; ++row) {
            bool parity = false;
            for (int j = offsets[row]; j < offsets[row + 1]; ++j) parity ^= belief[indices[j]] < 0.0;
            satisfied = !parity;
        }
        if (satisfied) return iteration;
    }
    return iterations;
}

/// @brief Quasi-cyclic $Z$-circulant row-layered min-sum decoder for 3GPP TS
///        38.212 BG1/BG2 LDPC codewords.
///
/// ### Why $Z$-Circulant Processing Is Bit-Identical & Vectorizable
/// In 3GPP NR QC-LDPC, each entry $(r_b, c_b)$ of the $m_b \times n_b$ base
/// graph is either `-1` (an all-zero $Z \times Z$ block) or a right-circulant
/// shift $s \in [0, Z - 1]$ connecting lifted check $(r_b, z)$ to lifted
/// variable $c_b Z + (z + s) \bmod Z$. Consequently:
/// 1. Within a single base row $r_b$, the $Z$ lifted checks $z = 0 \dots Z - 1$
///    touch **pairwise-disjoint** variable nodes inside every base column $c_b$,
///    so updating all $Z$ lifts simultaneously produces **bit-for-bit identical**
///    variable beliefs and check messages to sequential CSR row-by-row min-sum.
/// 2. Splitting the cyclic shift `(z + s) % Z` at `split = Z - s` converts each
///    edge access into two unit-stride contiguous loops (`[0, split)` and
///    `[split, Z)`), eliminating indirect CSR index loads and allowing AVX2
///    4-wide `double` auto-vectorization on 32-byte aligned stack buffers.
EXPORT int mimo_ldpc_min_sum_qc(int z_lift, int mb, int nb, const int* base_graph,
    const double* channel, int iterations, int rule, double parameter, int early_stop,
    double* final_beliefs, double* messages) {
    if (z_lift <= 0 || z_lift > 384 || mb <= 0 || nb <= 0 || !base_graph || iterations <= 0
        || (rule != 1 && rule != 2) || !(parameter >= 0.0) || !std::isfinite(parameter)) {
        return -1;
    }
    const int variables = nb * z_lift;
    double* belief = final_beliefs;
    std::copy(channel, channel + variables, belief);

    struct CirculantEdge {
        int base_col;
        int shift;
    };
    constexpr int kMaxBaseRows = 46;
    constexpr int kMaxRowDegree = 20;
    constexpr int kMaxLiftSize = 384;
    if (mb > kMaxBaseRows) {
        return -1;
    }

    std::array<std::array<CirculantEdge, kMaxRowDegree>, kMaxBaseRows> row_edges{};
    std::array<int, kMaxBaseRows> row_degree{};
    std::array<int, kMaxBaseRows> row_msg_offset{};
    int total_base_edges = 0;

    for (int rb = 0; rb < mb; ++rb) {
        row_msg_offset[rb] = total_base_edges;
        int deg = 0;
        for (int cb = 0; cb < nb; ++cb) {
            const int raw_shift = base_graph[rb + cb * mb];
            if (raw_shift >= 0) {
                if (deg >= kMaxRowDegree) {
                    return -1;
                }
                row_edges[rb][deg++] = {cb, raw_shift % z_lift};
                ++total_base_edges;
            }
        }
        row_degree[rb] = deg;
    }
    std::fill(messages, messages + total_base_edges * z_lift, 0.0);

    std::array<std::array<double, kMaxLiftSize>, kMaxRowDegree> variable_to_check{};
    std::array<double, kMaxLiftSize> min1_mag{};
    std::array<double, kMaxLiftSize> min2_mag{};
    std::array<double, kMaxLiftSize> scaled_min1{};
    std::array<double, kMaxLiftSize> scaled_min2{};
    std::array<int, kMaxLiftSize> argmin_edge{};
    std::array<std::uint8_t, kMaxLiftSize> row_sign_parity{};
    std::array<std::uint8_t, kMaxLiftSize> syndrome_parity{};

    for (int iteration = 1; iteration <= iterations; ++iteration) {
        for (int rb = 0; rb < mb; ++rb) {
            const int deg = row_degree[rb];
            if (deg == 0) {
                continue;
            }
            const int msg_base = row_msg_offset[rb];
            for (int z = 0; z < z_lift; ++z) {
                min1_mag[z] = inf;
                min2_mag[z] = inf;
                argmin_edge[z] = 0;
                row_sign_parity[z] = 0;
            }

            // 1. Subtract prior check-to-variable messages and track (min1, min2, argmin, parity).
            for (int edge_idx = 0; edge_idx < deg; ++edge_idx) {
                const double* col_belief = belief + row_edges[rb][edge_idx].base_col * z_lift;
                const double* edge_msg = messages + (msg_base + edge_idx) * z_lift;
                double* q_edge = variable_to_check[edge_idx].data();
                const int shift = row_edges[rb][edge_idx].shift;
                const int wrap_split = z_lift - shift;

                for (int z = 0; z < wrap_split; ++z) {
                    q_edge[z] = col_belief[z + shift] - edge_msg[z];
                }
                for (int z = wrap_split; z < z_lift; ++z) {
                    q_edge[z] = col_belief[z - wrap_split] - edge_msg[z];
                }
                for (int z = 0; z < z_lift; ++z) {
                    const double q_val = q_edge[z];
                    const double abs_q = std::abs(q_val);
                    row_sign_parity[z] ^= static_cast<std::uint8_t>(q_val < 0.0);
                    if (abs_q < min1_mag[z]) {
                        min2_mag[z] = min1_mag[z];
                        min1_mag[z] = abs_q;
                        argmin_edge[z] = edge_idx;
                    } else if (abs_q < min2_mag[z]) {
                        min2_mag[z] = abs_q;
                    }
                }
            }

            // 2. Apply normalized min-sum (rule 1) or offset min-sum (rule 2) scaling.
            if (rule == 1) {
                for (int z = 0; z < z_lift; ++z) {
                    scaled_min1[z] = parameter * min1_mag[z];
                    scaled_min2[z] = parameter * min2_mag[z];
                }
            } else {
                for (int z = 0; z < z_lift; ++z) {
                    scaled_min1[z] = std::max(min1_mag[z] - parameter, 0.0);
                    scaled_min2[z] = std::max(min2_mag[z] - parameter, 0.0);
                }
            }

            // 3. Emit updated check-to-variable messages and write back posterior beliefs.
            for (int edge_idx = 0; edge_idx < deg; ++edge_idx) {
                double* col_belief = belief + row_edges[rb][edge_idx].base_col * z_lift;
                double* edge_msg = messages + (msg_base + edge_idx) * z_lift;
                const double* q_edge = variable_to_check[edge_idx].data();
                const int shift = row_edges[rb][edge_idx].shift;
                const int wrap_split = z_lift - shift;

                for (int z = 0; z < wrap_split; ++z) {
                    const bool is_negative = (row_sign_parity[z] != 0) != (q_edge[z] < 0.0);
                    const double mag = (argmin_edge[z] == edge_idx) ? scaled_min2[z] : scaled_min1[z];
                    const double new_msg = is_negative ? -mag : mag;
                    edge_msg[z] = new_msg;
                    col_belief[z + shift] = q_edge[z] + new_msg;
                }
                for (int z = wrap_split; z < z_lift; ++z) {
                    const bool is_negative = (row_sign_parity[z] != 0) != (q_edge[z] < 0.0);
                    const double mag = (argmin_edge[z] == edge_idx) ? scaled_min2[z] : scaled_min1[z];
                    const double new_msg = is_negative ? -mag : mag;
                    edge_msg[z] = new_msg;
                    col_belief[z - wrap_split] = q_edge[z] + new_msg;
                }
            }
        }

        if (!early_stop) {
            continue;
        }
        bool all_checks_satisfied = true;
        for (int rb = 0; rb < mb && all_checks_satisfied; ++rb) {
            const int deg = row_degree[rb];
            std::fill_n(syndrome_parity.begin(), z_lift, std::uint8_t{0});
            for (int edge_idx = 0; edge_idx < deg; ++edge_idx) {
                const double* col_belief = belief + row_edges[rb][edge_idx].base_col * z_lift;
                const int shift = row_edges[rb][edge_idx].shift;
                const int wrap_split = z_lift - shift;
                for (int z = 0; z < wrap_split; ++z) {
                    syndrome_parity[z] ^= static_cast<std::uint8_t>(col_belief[z + shift] < 0.0);
                }
                for (int z = wrap_split; z < z_lift; ++z) {
                    syndrome_parity[z] ^= static_cast<std::uint8_t>(col_belief[z - wrap_split] < 0.0);
                }
            }
            for (int z = 0; z < z_lift; ++z) {
                if (syndrome_parity[z] != 0) {
                    all_checks_satisfied = false;
                    break;
                }
            }
        }
        if (all_checks_satisfied) {
            return iteration;
        }
    }
    return iterations;
}

// Sum-product counterpart of mimo_ldpc_min_sum for one codeword, with the
// same early-stop rule. It is the floating-point reference for min-sum.
EXPORT int mimo_ldpc_sum_product(int variables, int checks, const std::int32_t* offsets,
    const std::int32_t* indices, const double* channel, int iterations, int early_stop,
    double check_clip, double* final_beliefs) {
    if (variables <= 0 || checks <= 0 || iterations <= 0) return -1;
    std::vector<std::uint8_t> syndrome(iterations);
    int used = iterations;
    ldpc(variables, checks, offsets, indices, channel, 0, nullptr, nullptr,
         iterations, 0, nullptr, syndrome.data(), 0, final_beliefs, check_clip,
         early_stop != 0, &used);
    return used;
}
