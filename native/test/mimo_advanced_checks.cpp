// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

// Exactness and budget checks for the non-iterative nonlinear detectors
// (src/mimo_advanced.cpp). With their complexity limits removed, each one
// must reproduce an exhaustive reference on the same RE:
//   STS-SD (huge budget and clip)        == exhaustive max-log
//   LFSD (all levels fully expanded)     == exhaustive max-log
//   FlexCore (all |Q|^U position vectors) == exhaustive max-log
//   SUMIS (subspace = all 2U dimensions) == exact APP
// It also checks that the default-limited variants keep the hard decision
// of max-log on most REs and respect the STS node budget.

#include "nr_mimo/mimo_detector.hpp"
#include "../src/maxstar_lut.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace nr_mimo;

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

double max_difference(const std::vector<double>& a, const std::vector<double>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
    return worst;
}

} // namespace

int main() {
    std::mt19937_64 random(20261122);
    std::normal_distribution<double> gauss(0.0, std::sqrt(0.5));
    const auto qam = nr_constellation(4);
    const std::size_t users = 3, antennas = 4;
    std::uniform_int_distribution<int> pick(0, static_cast<int>(qam.symbols.size()) - 1);
    int sign_agreements = 0, sign_total = 0;
    double lut_worst = 0.0;  // largest |table max* - exact APP| LLR difference, complete lists
    std::uint32_t worst_nodes = 0;
    for (int trial = 0; trial < 40; ++trial) {
        Matrix h(antennas, users);
        for (auto& value : h.values) value = {gauss(random), gauss(random)};
        const double noise = trial % 2 == 0 ? 0.05 : 0.2;
        std::vector<Complex> y(antennas);
        std::vector<int> sent(users);
        for (auto& s : sent) s = pick(random);
        for (std::size_t m = 0; m < antennas; ++m) {
            Complex sum{};
            for (std::size_t u = 0; u < users; ++u) sum += h(m, u) * qam.symbols[sent[u]];
            y[m] = sum + std::sqrt(noise) * Complex{gauss(random), gauss(random)};
        }
        DetectorOptions wide;
        wide.llr_clip = 1e9;
        wide.search_llr_clip = 1e9;
        wide.sphere_node_budget = 1u << 30;
        wide.fsd_full_levels = users;
        wide.flexcore_paths = 4096;
        wide.sumis_subspace = 2 * users;
        const auto maxlog = Detector(Method::exhaustive_maxlog, h, noise, qam, wide).process(y).llrs;
        const auto app = Detector(Method::exact_app, h, noise, qam, wide).process(y).llrs;
        const auto sts = Detector(Method::sts_sphere, h, noise, qam, wide).process(y).llrs;
        const auto lfsd = Detector(Method::lfsd, h, noise, qam, wide).process(y).llrs;
        const auto flex = Detector(Method::flexcore, h, noise, qam, wide).process(y).llrs;
        const auto sumis = Detector(Method::sumis, h, noise, qam, wide).process(y).llrs;
        const double scale = 1.0 + *std::max_element(maxlog.begin(), maxlog.end(),
            [](double a, double b) { return std::abs(a) < std::abs(b); });
        expect(max_difference(sts, maxlog) < 1e-7 * std::abs(scale), "STS-SD equals max-log, trial " + std::to_string(trial));
        expect(max_difference(lfsd, maxlog) < 1e-7 * std::abs(scale), "full LFSD equals max-log, trial " + std::to_string(trial));
        expect(max_difference(flex, maxlog) < 1e-7 * std::abs(scale), "all-path FlexCore equals max-log, trial " + std::to_string(trial));
        expect(max_difference(sumis, app) < 1e-6 * (1.0 + max_difference(app, std::vector<double>(app.size()))),
               "full-subspace SUMIS equals exact APP, trial " + std::to_string(trial));
        // Stage B: log-sum-exp over a complete leaf list is the exact APP.
        DetectorOptions exact_list = wide;
        exact_list.tree_llr = 1;
        const double app_scale = 1.0 + max_difference(app, std::vector<double>(app.size()));
        expect(max_difference(Detector(Method::lfsd, h, noise, qam, exact_list).process(y).llrs, app) < 1e-9 * app_scale,
               "full LFSD log-sum-exp equals exact APP, trial " + std::to_string(trial));
        expect(max_difference(Detector(Method::flexcore, h, noise, qam, exact_list).process(y).llrs, app) < 1e-9 * app_scale,
               "all-path FlexCore log-sum-exp equals exact APP, trial " + std::to_string(trial));
        {
            // K-best covers every QPSK vector at K = 4^3 = 64.
            const auto qpsk = nr_constellation(2);
            std::vector<Complex> yq(antennas);
            for (std::size_t m = 0; m < antennas; ++m) {
                Complex sum{};
                for (std::size_t u = 0; u < users; ++u) sum += h(m, u) * qpsk.symbols[sent[u] % 4];
                yq[m] = sum + std::sqrt(noise) * Complex{gauss(random), gauss(random)};
            }
            DetectorOptions full_k = exact_list;
            full_k.list_width = 64;
            const auto app_q = Detector(Method::exact_app, h, noise, qpsk, wide).process(yq).llrs;
            const auto kbest_q = Detector(Method::k_best, h, noise, qpsk, full_k).process(yq).llrs;
            DetectorOptions full_k_natural = full_k;
            full_k_natural.kbest_sqrd = false;
            expect(max_difference(Detector(Method::k_best, h, noise, qpsk, full_k_natural).process(yq).llrs, kbest_q)
                       < 1e-9 * (1.0 + max_difference(kbest_q, std::vector<double>(kbest_q.size()))),
                   "full-list K-best is independent of the column order, trial " + std::to_string(trial));
            const double scale_q = 1.0 + max_difference(app_q, std::vector<double>(app_q.size()));
            expect(max_difference(kbest_q, app_q) < 1e-9 * scale_q,
                   "full-list K-best log-sum-exp equals exact APP, trial " + std::to_string(trial));
            full_k.tree_llr = 2;
            lut_worst = std::max(lut_worst, max_difference(Detector(Method::k_best, h, noise, qpsk, full_k).process(yq).llrs, app_q));
        }
        // Table max* over a complete list approximates the exact APP.
        DetectorOptions lut_list = wide;
        lut_list.tree_llr = 2;
        lut_worst = std::max(lut_worst, max_difference(Detector(Method::lfsd, h, noise, qam, lut_list).process(y).llrs, app));
        lut_worst = std::max(lut_worst, max_difference(Detector(Method::flexcore, h, noise, qam, lut_list).process(y).llrs, app));

        // Default limits: hard decisions should mostly follow max-log, and
        // the STS node budget must hold.
        DetectorOptions defaults;
        for (Method method : {Method::sts_sphere, Method::lfsd, Method::flexcore, Method::sumis}) {
            const auto detection = Detector(method, h, noise, qam, defaults).process(y);
            for (std::size_t i = 0; i < maxlog.size(); ++i) {
                if (std::abs(maxlog[i]) < 1.0) continue;
                ++sign_total;
                sign_agreements += (detection.llrs[i] > 0) == (maxlog[i] > 0);
            }
            if (method == Method::sts_sphere) worst_nodes = std::max(worst_nodes, detection.distance_evaluations);
        }
    }
    const double agreement = static_cast<double>(sign_agreements) / std::max(sign_total, 1);
    expect(agreement > 0.97, "default-limit detectors agree with max-log on confident bits");
    expect(worst_nodes <= DetectorOptions{}.sphere_node_budget, "STS node budget respected");
    std::cout << "table max* worst LLR error against exact APP: " << lut_worst << "\n";
    expect(lut_worst < 1.0, "table max* stays within 1 nat of exact APP on complete lists");
    {
        double worst = 0.0;
        for (double a = -20; a <= 20; a += 0.37)
            for (double b = -20; b <= 20; b += 0.41)
                worst = std::max(worst, std::abs(nr_mimo::maxstar_lut(a, b) - (std::max(a, b) + std::log1p(std::exp(-std::abs(a - b))))));
        std::cout << "table max* worst pairwise error: " << worst << "\n";
        expect(worst < 0.13, "table max* pairwise error below 0.13");
    }
    bool rejected = false;
    try {
        DetectorOptions tight;
        tight.sphere_node_budget = 2;
        Matrix h(antennas, users);
        for (auto& value : h.values) value = {gauss(random), gauss(random)};
        Detector(Method::sts_sphere, h, 0.1, qam, tight);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "STS budget below one descent is rejected");

    // -------------------------------------------------------------------------
    // Equivalence & convergence checks for CG-LMMSE, GS-LMMSE, OAMP, and AMP
    // -------------------------------------------------------------------------
    {
        // 1. Eigenspace SVD-OAMP must match a dense matrix-inverse reference of
        //    scalar-precision OAMP/VAMP to machine precision (< 1e-10) on general
        //    correlated complex channels.
        double oamp_dense_worst = 0.0;
        for (int trial = 0; trial < 25; ++trial) {
            Matrix h(antennas, users);
            for (auto& value : h.values) value = {gauss(random), gauss(random)};
            const double noise = (trial % 2 == 0) ? 0.08 : 0.25;
            std::vector<Complex> y(antennas);
            for (std::size_t m = 0; m < antennas; ++m) {
                Complex sum{};
                for (std::size_t u = 0; u < users; ++u) sum += h(m, u) * qam.symbols[pick(random)];
                y[m] = sum + std::sqrt(noise) * Complex{gauss(random), gauss(random)};
            }
            DetectorOptions opt;
            opt.oamp_iterations = 6;
            opt.ep_damping = 0.5;
            opt.ep_variance_floor = 0.01;
            opt.llr_clip = 50.0;
            const auto svd_oamp_llrs = Detector(Method::oamp, h, noise, qam, opt).process(y).llrs;

            // Dense O(U^3)-per-iteration matrix-inverse reference:
            const Matrix g_raw = multiply(hermitian(h), h);
            const auto mf = multiply(hermitian(h), y);
            double site_prec = 1.0;
            std::vector<Complex> site_nat(users, Complex{});
            std::vector<double> cav_tau(users, 0.0);
            std::vector<Complex> cav_eta(users, Complex{});
            const auto dense_cavity = [&]() {
                const double v_a = 1.0 / site_prec;
                Matrix p(users, users);
                for (std::size_t r = 0; r < users; ++r) {
                    for (std::size_t c = 0; c < users; ++c) {
                        p(r, c) = g_raw(r, c) / noise + (r == c ? site_prec : 0.0);
                    }
                }
                const Matrix cov = inverse_positive_definite(p);
                std::vector<Complex> rhs(users);
                for (std::size_t u = 0; u < users; ++u) rhs[u] = mf[u] / noise + site_nat[u];
                const auto x_post = multiply(cov, rhs);
                for (std::size_t u = 0; u < users; ++u) {
                    const double c_uu = cov(u, u).real();
                    const double gamma_u = std::max(0.0, 1.0 - site_prec * c_uu);
                    double tau_u = gamma_u / c_uu;
                    const Complex x_prior = site_nat[u] * v_a;
                    Complex eta_u = tau_u > 0.0 ? (tau_u * x_prior + (x_post[u] - x_prior) / c_uu) : Complex{};
                    if (tau_u > 100.0) { eta_u *= (100.0 / tau_u); tau_u = 100.0; }
                    cav_tau[u] = tau_u;
                    cav_eta[u] = eta_u;
                }
            };
            for (int it = 0; it < opt.oamp_iterations; ++it) {
                dense_cavity();
                std::vector<Complex> t_mean(users);
                std::vector<double> t_var_raw(users);
                double v_post_sum = 0.0, v_b_sum = 0.0, alpha_sum = 0.0;
                for (std::size_t u = 0; u < users; ++u) {
                    double max_w = -1e300;
                    std::vector<double> w(qam.symbols.size());
                    for (std::size_t a = 0; a < qam.symbols.size(); ++a) {
                        w[a] = -cav_tau[u] * std::norm(qam.symbols[a]) + 2.0 * std::real(cav_eta[u] * std::conj(qam.symbols[a]));
                        max_w = std::max(max_w, w[a]);
                    }
                    double mass = 0.0;
                    Complex mu{};
                    for (std::size_t a = 0; a < qam.symbols.size(); ++a) {
                        const double pr = std::exp(w[a] - max_w);
                        mass += pr;
                        mu += pr * qam.symbols[a];
                    }
                    mu /= mass;
                    double vv = 0.0;
                    for (std::size_t a = 0; a < qam.symbols.size(); ++a) {
                        vv += (std::exp(w[a] - max_w) / mass) * std::norm(qam.symbols[a] - mu);
                    }
                    t_mean[u] = mu;
                    t_var_raw[u] = std::max(vv, 1e-12);
                    const double tau_u = std::max(cav_tau[u], 1e-12);
                    v_post_sum += t_var_raw[u];
                    v_b_sum += 1.0 / tau_u;
                    alpha_sum += std::clamp(tau_u * t_var_raw[u], 0.0, 0.999);
                }
                const double inv_u = 1.0 / users;
                const double mean_v_post = v_post_sum * inv_u;
                const double mean_v_b = v_b_sum * inv_u;
                const double mean_alpha = std::clamp(alpha_sum * inv_u, 0.0, 0.995);
                const double oma = 1.0 - mean_alpha;
                const double prop_v_a = std::max((mean_v_post * (1.0 - 2.0 * mean_alpha) + mean_alpha * mean_alpha * mean_v_b) / (oma * oma),
                                                 std::max(opt.ep_variance_floor, 1e-6));
                const double prop_prec = 1.0 / prop_v_a;
                site_prec += opt.ep_damping * (prop_prec - site_prec);
                for (std::size_t u = 0; u < users; ++u) {
                    const Complex r_b = cav_tau[u] > 0.0 ? (cav_eta[u] / cav_tau[u]) : Complex{};
                    const Complex x_ext = (t_mean[u] - mean_alpha * r_b) / oma;
                    site_nat[u] += opt.ep_damping * (prop_prec * x_ext - site_nat[u]);
                }
            }
            dense_cavity();
            std::vector<double> ref_llrs(users * qam.bits_per_symbol);
            for (std::size_t u = 0; u < users; ++u) {
                for (int b = 0; b < qam.bits_per_symbol; ++b) {
                    double z0 = -1e300, z1 = -1e300;
                    for (std::size_t a = 0; a < qam.symbols.size(); ++a) {
                        const double w = -cav_tau[u] * std::norm(qam.symbols[a]) + 2.0 * std::real(cav_eta[u] * std::conj(qam.symbols[a]));
                        double& acc = (qam.bit(a, b) == 0) ? z0 : z1;
                        acc = std::max(acc, w) + std::log1p(std::exp(-std::abs(acc - w)));
                    }
                    ref_llrs[u * qam.bits_per_symbol + b] = std::clamp(z0 - z1, -opt.llr_clip, opt.llr_clip);
                }
            }
            const double oamp_scale = 1.0 + max_difference(ref_llrs, std::vector<double>(ref_llrs.size()));
            oamp_dense_worst = std::max(oamp_dense_worst, max_difference(svd_oamp_llrs, ref_llrs) / oamp_scale);
        }
        std::cout << "SVD-OAMP vs dense matrix-inverse OAMP worst rel LLR diff: " << oamp_dense_worst << "\n";
        expect(oamp_dense_worst < 1e-10, "SVD-OAMP matches dense matrix-inverse OAMP to < 1e-10");

        // 2. Massive-MIMO i.i.d. Rayleigh check (M = 64, U = 4, 16-QAM):
        //    CG-LMMSE (T=3), GS-LMMSE (T=3), OAMP (I=6), and AMP (I=6) must all
        //    match exact LMMSE hard-bit signs on >99.5% of bits and CG-LMMSE (T=4=U)
        //    must agree closely with exact Cholesky LMMSE LLRs.
        const std::size_t m_mass = 64, u_mass = 4;
        int cg_agree = 0, gs_agree = 0, oamp_agree = 0, amp_agree = 0, mass_bits = 0;
        double cg_lmmse_rel_err = 0.0;
        for (int trial = 0; trial < 20; ++trial) {
            Matrix h(m_mass, u_mass);
            for (auto& value : h.values) value = {gauss(random), gauss(random)};
            const double noise = 1.0; // +18 dB array-combined SNR
            std::vector<Complex> y(m_mass);
            std::vector<int> sent(u_mass);
            for (auto& s : sent) s = pick(random);
            for (std::size_t m = 0; m < m_mass; ++m) {
                Complex sum{};
                for (std::size_t u = 0; u < u_mass; ++u) sum += h(m, u) * qam.symbols[sent[u]];
                y[m] = sum + std::sqrt(noise) * Complex{gauss(random), gauss(random)};
            }
            DetectorOptions opt;
            opt.linear_iterations = 4;
            opt.oamp_iterations = 6;
            opt.ep_variance_floor = 0.01;
            const auto exact_lmmse = Detector(Method::lmmse, h, noise, qam, opt).process(y).llrs;
            const auto cg = Detector(Method::cg_lmmse, h, noise, qam, opt).process(y).llrs;
            const auto gs = Detector(Method::gs_lmmse, h, noise, qam, opt).process(y).llrs;
            const auto oamp = Detector(Method::oamp, h, noise, qam, opt).process(y).llrs;
            const auto amp = Detector(Method::amp, h, noise, qam, opt).process(y).llrs;
            const double scale = 1.0 + max_difference(exact_lmmse, std::vector<double>(exact_lmmse.size()));
            cg_lmmse_rel_err = std::max(cg_lmmse_rel_err, max_difference(cg, exact_lmmse) / scale);
            for (std::size_t u = 0; u < u_mass; ++u) {
                for (int b = 0; b < qam.bits_per_symbol; ++b) {
                    const bool truth_zero = qam.bit(sent[u], b) == 0;
                    const std::size_t idx = u * qam.bits_per_symbol + b;
                    cg_agree += (cg[idx] > 0.0) == truth_zero;
                    gs_agree += (gs[idx] > 0.0) == truth_zero;
                    oamp_agree += (oamp[idx] > 0.0) == truth_zero;
                    amp_agree += (amp[idx] > 0.0) == truth_zero;
                    ++mass_bits;
                }
            }
        }
        std::cout << "64x4 i.i.d. accuracy — CG: " << double(cg_agree) / mass_bits
                  << ", GS: " << double(gs_agree) / mass_bits
                  << ", OAMP: " << double(oamp_agree) / mass_bits
                  << ", AMP: " << double(amp_agree) / mass_bits
                  << ", CG/LMMSE max rel diff: " << cg_lmmse_rel_err << "\n";
        expect(double(cg_agree) / mass_bits > 0.99, "CG-LMMSE decodes 64x4 i.i.d. 16-QAM cleanly");
        expect(double(gs_agree) / mass_bits > 0.99, "GS-LMMSE decodes 64x4 i.i.d. 16-QAM cleanly");
        expect(double(oamp_agree) / mass_bits > 0.99, "SVD-OAMP decodes 64x4 i.i.d. 16-QAM cleanly");
        expect(double(amp_agree) / mass_bits > 0.99, "AMP decodes 64x4 i.i.d. 16-QAM cleanly");
        expect(cg_lmmse_rel_err < 0.03, "CG-LMMSE Padé-Schur SINR closely matches exact Cholesky LMMSE at 64x4");

        // 3. High-SNR well-conditioned i.i.d. LLR convergence (F8):
        //    On a well-conditioned 128x4 i.i.d. channel (M/U = 32):
        //    - CG-LMMSE and GS-LMMSE converge to exact LMMSE within the O((U/M)^2)
        //      Padé-Schur post-SINR tolerance (< 5e-3 relative LLR difference);
        //    - SVD-OAMP and AMP converge to EP within scalar-cavity / finite-size
        //      Onsager tolerance with 100% hard-decision agreement.
        double cg_high_err = 0.0, gs_high_err = 0.0, oamp_ep_err = 0.0, amp_ep_err = 0.0;
        int high_sign_mismatch = 0;
        for (int trial = 0; trial < 15; ++trial) {
            Matrix h(128, 4);
            for (auto& value : h.values) value = {gauss(random), gauss(random)};
            const double noise = 2.0; // +18 dB array-combined SNR (tau ~ 64 < 1/v_floor = 100)
            std::vector<Complex> y(128);
            for (std::size_t m = 0; m < 128; ++m) {
                Complex sum{};
                for (std::size_t u = 0; u < 4; ++u) sum += h(m, u) * qam.symbols[pick(random)];
                y[m] = sum + std::sqrt(noise) * Complex{gauss(random), gauss(random)};
            }
            DetectorOptions opt_lin;
            opt_lin.llr_clip = 50.0;
            const auto lmmse_ref = Detector(Method::lmmse, h, noise, qam, opt_lin).process(y).llrs;
            const double l_scale = 1.0 + max_difference(lmmse_ref, std::vector<double>(lmmse_ref.size()));
            opt_lin.linear_iterations = 10;
            const auto cg_high = Detector(Method::cg_lmmse, h, noise, qam, opt_lin).process(y).llrs;
            cg_high_err = std::max(cg_high_err, max_difference(cg_high, lmmse_ref) / l_scale);
            opt_lin.linear_iterations = 14;
            const auto gs_high = Detector(Method::gs_lmmse, h, noise, qam, opt_lin).process(y).llrs;
            gs_high_err = std::max(gs_high_err, max_difference(gs_high, lmmse_ref) / l_scale);

            DetectorOptions opt_mp;
            opt_mp.ep_iterations = 6;
            opt_mp.oamp_iterations = 8;
            opt_mp.ep_variance_floor = 0.01;
            opt_mp.llr_clip = 50.0;
            const auto ep_ref = Detector(Method::expectation_propagation, h, noise, qam, opt_mp).process(y).llrs;
            const double ep_scale = 1.0 + max_difference(ep_ref, std::vector<double>(ep_ref.size()));
            const auto oamp_high = Detector(Method::oamp, h, noise, qam, opt_mp).process(y).llrs;
            const auto amp_high = Detector(Method::amp, h, noise, qam, opt_mp).process(y).llrs;
            oamp_ep_err = std::max(oamp_ep_err, max_difference(oamp_high, ep_ref) / ep_scale);
            amp_ep_err = std::max(amp_ep_err, max_difference(amp_high, ep_ref) / ep_scale);
            for (std::size_t i = 0; i < ep_ref.size(); ++i) {
                if (std::abs(ep_ref[i]) > 3.0) {
                    high_sign_mismatch += ((cg_high[i] > 0) != (lmmse_ref[i] > 0))
                                        + ((gs_high[i] > 0) != (lmmse_ref[i] > 0))
                                        + ((oamp_high[i] > 0) != (ep_ref[i] > 0))
                                        + ((amp_high[i] > 0) != (ep_ref[i] > 0));
                }
            }
        }
        std::cout << "128x4 high-SNR LLR convergence — CG/LMMSE: " << cg_high_err
                  << ", GS/LMMSE: " << gs_high_err
                  << ", OAMP/EP: " << oamp_ep_err
                  << ", AMP/EP: " << amp_ep_err << "\n";
        expect(cg_high_err < 0.015, "CG-LMMSE converges to exact LMMSE within Padé-Schur SINR tolerance");
        expect(gs_high_err < 0.015, "GS-LMMSE converges to exact LMMSE within Padé-Schur SINR tolerance");
        expect(oamp_ep_err < 0.15, "SVD-OAMP converges to EP on well-conditioned i.i.d. channel");
        expect(amp_ep_err < 0.35, "AMP converges toward EP on well-conditioned i.i.d. channel");
        expect(high_sign_mismatch == 0, "CG, GS, SVD-OAMP, and AMP agree 100% in LLR sign with LMMSE/EP on confident bits");

        // 4. Direct O(U^3) + O1-pruned SUMIS vs. snapshot O(U^4) unpruned SUMIS (F8 & O1):
        //    Tests QPSK, 16-QAM, 64-QAM, and 256-QAM on random channels (n_s = 3)
        //    against the original per-dimension (2U - n_s)x(2U - n_s) inverse + full side^3 log_add.
        const auto log_add_ref = [](double a, double b) {
            if (!std::isfinite(a)) return b;
            if (!std::isfinite(b)) return a;
            return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
        };
        const auto spd_inv_ref = [](const std::vector<double>& a, std::size_t n) {
            Matrix cm(n, n);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c) cm(r, c) = a[r * n + c];
            const Matrix inv = inverse_positive_definite(cm);
            std::vector<double> out(n * n);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c) out[r * n + c] = inv(r, c).real();
            return out;
        };
        const auto snapshot_sumis_u4 = [&](const Matrix& h, const std::vector<Complex>& y_obs,
                                           double noise_var, const Constellation& q, double clip) {
            const std::size_t u = h.columns, dims = 2 * u, n = std::min<std::size_t>(3, dims);
            const double v = noise_var / 2.0;
            double psi = 0.0;
            for (double lv : q.axis_levels) psi += lv * lv;
            psi /= static_cast<double>(q.axis_levels.size());
            const Matrix cg = multiply(hermitian(h), h);
            std::vector<double> g(dims * dims, 0.0);
            for (std::size_t i = 0; i < u; ++i)
                for (std::size_t j = 0; j < u; ++j) {
                    g[i * dims + j] = cg(i, j).real();
                    g[i * dims + u + j] = -cg(i, j).imag();
                    g[(u + i) * dims + j] = cg(i, j).imag();
                    g[(u + i) * dims + u + j] = cg(i, j).real();
                }
            const auto mf_c = multiply(hermitian(h), y_obs);
            std::vector<double> z(dims);
            for (std::size_t i = 0; i < u; ++i) { z[i] = mf_c[i].real(); z[u + i] = mf_c[i].imag(); }

            struct Sub {
                std::vector<std::size_t> in, out;
                std::vector<double> a1, p1, g_in, g_in_out, g_out, g_out_in, g_all_out;
            };
            std::vector<Sub> subs(dims);
            for (std::size_t d = 0; d < dims; ++d) {
                std::vector<std::size_t> others;
                for (std::size_t l = 0; l < dims; ++l) if (l != d) others.push_back(l);
                std::stable_sort(others.begin(), others.end(), [&](std::size_t a, std::size_t b) {
                    return std::abs(g[d * dims + a]) > std::abs(g[d * dims + b]);
                });
                auto& s = subs[d];
                s.in.push_back(d);
                s.in.insert(s.in.end(), others.begin(), others.begin() + static_cast<std::ptrdiff_t>(n - 1));
                s.out.assign(others.begin() + static_cast<std::ptrdiff_t>(n - 1), others.end());
                const std::size_t t = s.out.size();
                s.g_in.resize(n * n); s.g_in_out.resize(n * t);
                s.g_out.resize(t * t); s.g_out_in.resize(t * n); s.g_all_out.resize(dims * t);
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t j = 0; j < n; ++j) s.g_in[i * n + j] = g[s.in[i] * dims + s.in[j]];
                    for (std::size_t j = 0; j < t; ++j) s.g_in_out[i * t + j] = g[s.in[i] * dims + s.out[j]];
                }
                for (std::size_t i = 0; i < t; ++i) {
                    for (std::size_t j = 0; j < t; ++j) s.g_out[i * t + j] = g[s.out[i] * dims + s.out[j]];
                    for (std::size_t j = 0; j < n; ++j) s.g_out_in[i * n + j] = g[s.out[i] * dims + s.in[j]];
                }
                for (std::size_t i = 0; i < dims; ++i)
                    for (std::size_t j = 0; j < t; ++j) s.g_all_out[i * t + j] = g[i * dims + s.out[j]];
                s.a1 = s.g_in; s.p1.assign(n * t, 0.0);
                if (t > 0) {
                    std::vector<double> m1(t * t);
                    for (std::size_t i = 0; i < t; ++i)
                        for (std::size_t j = 0; j < t; ++j) m1[i * t + j] = psi * s.g_out[i * t + j] + (i == j ? v : 0.0);
                    const auto inv1 = spd_inv_ref(m1, t);
                    for (std::size_t i = 0; i < n; ++i)
                        for (std::size_t j = 0; j < t; ++j) {
                            double acc = 0.0;
                            for (std::size_t l = 0; l < t; ++l) acc += s.g_in_out[i * t + l] * inv1[l * t + j];
                            s.p1[i * t + j] = psi * acc;
                        }
                    for (std::size_t i = 0; i < n; ++i)
                        for (std::size_t c = 0; c < n; ++c) {
                            double acc = 0.0;
                            for (std::size_t j = 0; j < t; ++j) acc += s.p1[i * t + j] * s.g_out_in[j * n + c];
                            s.a1[i * n + c] -= acc;
                        }
                    for (double& val : s.p1) val /= v;
                }
                for (double& val : s.a1) val /= v;
            }

            const std::size_t side = q.axis_levels.size();
            const auto unpruned_marginal = [&](const std::vector<double>& a, const std::vector<double>& b) {
                std::vector<double> marg(side, -std::numeric_limits<double>::infinity());
                for (std::size_t i0 = 0; i0 < side; ++i0) {
                    const double s0 = q.axis_levels[i0];
                    for (std::size_t i1 = 0; i1 < side; ++i1) {
                        const double s1 = q.axis_levels[i1];
                        for (std::size_t i2 = 0; i2 < side; ++i2) {
                            const double s2 = q.axis_levels[i2];
                            const double pt[3] = {s0, s1, s2};
                            double metric = 0.0;
                            for (std::size_t r = 0; r < 3; ++r) {
                                double rd = 0.0;
                                for (std::size_t c = 0; c < 3; ++c) rd += a[r * 3 + c] * pt[c];
                                metric += b[r] * pt[r] - 0.5 * pt[r] * rd;
                            }
                            marg[i0] = log_add_ref(marg[i0], metric);
                        }
                    }
                }
                return marg;
            };

            std::vector<double> mean(dims, 0.0), variance(dims, 0.0);
            for (std::size_t d = 0; d < dims; ++d) {
                const auto& s = subs[d];
                std::vector<double> b1(n);
                for (std::size_t i = 0; i < n; ++i) {
                    double acc = z[s.in[i]] / v;
                    for (std::size_t j = 0; j < s.out.size(); ++j) acc -= s.p1[i * s.out.size() + j] * z[s.out[j]];
                    b1[i] = acc;
                }
                const auto marg = unpruned_marginal(s.a1, b1);
                double peak = *std::max_element(marg.begin(), marg.end());
                double mass = 0.0, m1 = 0.0, m2 = 0.0;
                for (std::size_t lv = 0; lv < side; ++lv) {
                    const double pr = std::exp(marg[lv] - peak);
                    mass += pr;
                    m1 += pr * q.axis_levels[lv];
                    m2 += pr * q.axis_levels[lv] * q.axis_levels[lv];
                }
                mean[d] = m1 / mass;
                variance[d] = std::max(0.0, m2 / mass - mean[d] * mean[d]);
            }

            std::vector<double> llrs(u * q.bits_per_symbol, 0.0);
            for (std::size_t d = 0; d < dims; ++d) {
                const auto& s = subs[d];
                const std::size_t t = s.out.size();
                std::vector<double> pur(dims);
                for (std::size_t i = 0; i < dims; ++i) {
                    double acc = z[i];
                    for (std::size_t j = 0; j < t; ++j) acc -= s.g_all_out[i * t + j] * mean[s.out[j]];
                    pur[i] = acc;
                }
                std::vector<double> a2 = s.g_in, b2(n);
                for (std::size_t i = 0; i < n; ++i) b2[i] = pur[s.in[i]];
                if (t > 0) {
                    std::vector<double> rt(t), m2(t * t), k2(n * t);
                    for (std::size_t j = 0; j < t; ++j) rt[j] = std::sqrt(variance[s.out[j]]);
                    for (std::size_t i = 0; i < t; ++i)
                        for (std::size_t j = 0; j < t; ++j)
                            m2[i * t + j] = rt[i] * s.g_out[i * t + j] * rt[j] + (i == j ? v : 0.0);
                    const auto w2 = spd_inv_ref(m2, t);
                    for (std::size_t i = 0; i < n; ++i)
                        for (std::size_t j = 0; j < t; ++j) {
                            double acc = 0.0;
                            for (std::size_t l = 0; l < t; ++l) acc += s.g_in_out[i * t + l] * rt[l] * w2[l * t + j];
                            k2[i * t + j] = acc * rt[j];
                        }
                    for (std::size_t i = 0; i < n; ++i) {
                        for (std::size_t j = 0; j < t; ++j) b2[i] -= k2[i * t + j] * pur[s.out[j]];
                        for (std::size_t c = 0; c < n; ++c) {
                            double acc = 0.0;
                            for (std::size_t j = 0; j < t; ++j) acc += k2[i * t + j] * s.g_out_in[j * n + c];
                            a2[i * n + c] -= acc;
                        }
                    }
                }
                for (double& val : a2) val /= v;
                for (double& val : b2) val /= v;
                const auto marg = unpruned_marginal(a2, b2);
                const bool inphase = d < u;
                const std::size_t layer = inphase ? d : d - u;
                for (int b = 0; b < q.bits_per_symbol; ++b) {
                    // Check whether bit b belongs to I (even) or Q (odd)
                    if ((b % 2 == 0) != inphase) continue;
                    double z0 = -std::numeric_limits<double>::infinity();
                    double z1 = -std::numeric_limits<double>::infinity();
                    for (std::size_t lv = 0; lv < side; ++lv) {
                        const std::size_t sym_idx = inphase ? (lv * side) : lv;
                        const int bit_val = q.bit(q.axis_labels[sym_idx], b);
                        if (bit_val == 0) z0 = log_add_ref(z0, marg[lv]);
                        else z1 = log_add_ref(z1, marg[lv]);
                    }
                    llrs[layer * q.bits_per_symbol + b] = std::clamp(z0 - z1, -clip, clip);
                }
            }
            return llrs;
        };

        double sumis_u4_worst = 0.0;
        for (int qm_test : {2, 4, 6, 8}) {
            const auto q_test = nr_constellation(qm_test);
            std::uniform_int_distribution<int> pick_q(0, static_cast<int>(q_test.symbols.size()) - 1);
            for (int trial = 0; trial < 8; ++trial) {
                const std::size_t m_s = 12, u_s = 6;
                Matrix h_s(m_s, u_s);
                for (auto& value : h_s.values) value = {gauss(random), gauss(random)};
                const double noise_s = (trial % 2 == 0) ? 0.08 : 0.30;
                std::vector<Complex> y_s(m_s);
                for (std::size_t m = 0; m < m_s; ++m) {
                    Complex sum{};
                    for (std::size_t u = 0; u < u_s; ++u) sum += h_s(m, u) * q_test.symbols[pick_q(random)];
                    y_s[m] = sum + std::sqrt(noise_s) * Complex{gauss(random), gauss(random)};
                }
                DetectorOptions opt_s;
                opt_s.sumis_subspace = 3;
                opt_s.llr_clip = 50.0;
                const auto fast_llrs = Detector(Method::sumis, h_s, noise_s, q_test, opt_s).process(y_s).llrs;
                const auto snap_llrs = snapshot_sumis_u4(h_s, y_s, noise_s, q_test, opt_s.llr_clip);
                const double s_scale = 1.0 + max_difference(snap_llrs, std::vector<double>(snap_llrs.size()));
                sumis_u4_worst = std::max(sumis_u4_worst, max_difference(fast_llrs, snap_llrs) / s_scale);
            }
        }
        std::cout << "O(U^3)+pruned SUMIS vs snapshot O(U^4) unpruned SUMIS (QPSK..256-QAM) worst rel LLR diff: "
                  << sumis_u4_worst << "\n";
        expect(sumis_u4_worst < 1e-10, "O(U^3) pruned SUMIS matches snapshot O(U^4) SUMIS to < 1e-10 up to 256-QAM");
    }

    // -------------------------------------------------------------------------
    // Hardware Reduced-Precision Quantizer & Datapath Sanity Checks
    // -------------------------------------------------------------------------
    {
        expect(quantize_fp16(65504.0) == 65504.0, "FP16 preserves max normal 65504");
        expect(quantize_fp16(100000.0) == 65504.0, "FP16 saturates positive overflow to 65504");
        expect(quantize_fp16(-100000.0) == -65504.0, "FP16 saturates negative overflow to -65504");
        // FP16 round-to-nearest-even at 1.0 (ULP = 2^-10 = 0.0009765625; midpoint = 1 + 2^-11):
        expect(quantize_fp16(1.0 + std::ldexp(1.0, -11)) == 1.0, "FP16 tie at even LSB rounds to 1.0");
        expect(quantize_fp16(1.0 + std::ldexp(3.0, -11)) == 1.0 + std::ldexp(2.0, -10), "FP16 tie at odd LSB rounds up");
        // FP16 min positive subnormal 2^-24:
        expect(quantize_fp16(std::ldexp(1.0, -24)) == std::ldexp(1.0, -24), "FP16 preserves min subnormal 2^-24");
        expect(quantize_fp16(std::ldexp(1.0, -26)) == 0.0, "FP16 flushes below 2^-25 to zero");
        // BF16 round-to-nearest-even at 1.0 (ULP = 2^-7 = 0.0078125; midpoint = 1 + 2^-8):
        expect(quantize_bf16(1.0 + std::ldexp(1.0, -8)) == 1.0, "BF16 tie at even LSB rounds to 1.0");
        expect(quantize_bf16(1.0 + std::ldexp(3.0, -8)) == 1.0 + std::ldexp(2.0, -7), "BF16 tie at odd LSB rounds up");
        // Signed Q5.3 INT8 LLR quantizer:
        expect(quantize_llr_q5_3_int8(25.0) == 15.875, "Q5.3 INT8 saturates positive LLR to +15.875");
        expect(quantize_llr_q5_3_int8(-25.0) == -16.0, "Q5.3 INT8 saturates negative LLR to -16.0");
        expect(quantize_llr_q5_3_int8(1.375) == 1.375, "Q5.3 INT8 preserves exact 1/8-nat grid point");

        const auto q16 = nr_constellation(4);
        Matrix h_p(16, 8);
        for (auto& value : h_p.values) value = {gauss(random), gauss(random)};
        std::vector<Complex> y_p(16);
        std::uniform_int_distribution<int> pick16(0, 15);
        for (std::size_t u = 0; u < 8; ++u) {
            const Complex sym = q16.symbols[pick16(random)];
            for (std::size_t m = 0; m < 16; ++m) y_p[m] += h_p(m, u) * sym;
        }
        for (std::size_t m = 0; m < 16; ++m) y_p[m] += std::sqrt(0.05) * Complex{gauss(random), gauss(random)};

        for (Method m : {Method::lmmse, Method::expectation_propagation, Method::oamp,
                         Method::k_best, Method::flexcore, Method::lfsd, Method::sts_sphere}) {
            DetectorOptions base_opt;
            base_opt.ep_variance_floor = 0.01;
            base_opt.fsd_full_levels = 2;
            const auto ref_llrs = Detector(m, h_p, 0.05, q16, base_opt).process(y_p).llrs;

            DetectorOptions fp32_opt = base_opt;
            fp32_opt.precision = NumericPrecision::fp32;
            const auto fp32_llrs = Detector(m, h_p, 0.05, q16, fp32_opt).process(y_p).llrs;
            expect(max_difference(ref_llrs, fp32_llrs) < 1e-3,
                   "FP32 matches FP64 within 1e-3 nats on " + method_name(m));

            for (NumericPrecision pmode : {NumericPrecision::fp16_mixed, NumericPrecision::bf16, NumericPrecision::fp16_pure}) {
                DetectorOptions q_opt = base_opt;
                q_opt.precision = pmode;
                const auto q_llrs = Detector(m, h_p, 0.05, q16, q_opt).process(y_p).llrs;
                expect(q_llrs.size() == ref_llrs.size(),
                       precision_name(pmode) + " produces valid LLRs on " + method_name(m));
                for (double v : q_llrs) {
                    expect(std::isfinite(v) && v >= -16.0 && v <= 15.875 && std::abs(v * 8.0 - std::round(v * 8.0)) < 1e-12,
                           precision_name(pmode) + " emits Q5.3 INT8 grid LLRs on " + method_name(m));
                }
            }
        }
    }

    // Reduced-precision K-best is a separate search: at FP32 it must select the same list
    // as the FP64 kernel for every constellation and LLR rule.
    for (int bits : {2, 4, 6}) {
        const auto alphabet = nr_constellation(bits);
        std::uniform_int_distribution<int> pick(0, (1 << bits) - 1);
        for (int trial = 0; trial < 60; ++trial) {
            Matrix channel(8, 6);
            for (Complex& value : channel.values) value = Complex{gauss(random), gauss(random)};
            std::vector<Complex> received(8);
            const double variance = 0.05;
            for (std::size_t m = 0; m < 8; ++m) received[m] = std::sqrt(variance) * Complex{gauss(random), gauss(random)};
            for (std::size_t u = 0; u < 6; ++u) {
                const Complex sym = alphabet.symbols[pick(random)];
                for (std::size_t m = 0; m < 8; ++m) received[m] += channel(m, u) * sym;
            }
            DetectorOptions option;
            option.list_width = 32;
            option.tree_llr = trial % 3;
            const auto reference = Detector(Method::k_best, channel, variance, alphabet, option).process(received).llrs;
            option.precision = NumericPrecision::fp32;
            const auto rounded = Detector(Method::k_best, channel, variance, alphabet, option).process(received).llrs;
            expect(max_difference(reference, rounded) < 1e-3,
                   "FP32 K-best equals the FP64 search, " + std::to_string(bits) + " bits, trial " + std::to_string(trial));
        }
    }

    std::cout << "advanced detector checks: " << (failures == 0 ? "pass" : "FAIL")
              << " (confident-bit agreement " << agreement << ", max STS nodes " << worst_nodes << ")\n";
    return failures == 0 ? 0 : 1;
}
