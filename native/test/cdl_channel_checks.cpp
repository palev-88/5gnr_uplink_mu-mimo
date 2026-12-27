// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

// Validate the restricted static co-polarized CDL channel and its fast backend.
#include "nr_mimo/cdl_channel.hpp"
#include "nr_mimo/uma_channel.hpp"
#include <algorithm>
#include <complex>
#include <vector>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace nr_mimo;
void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}
int main(int argc,char** argv) {
    try {
        if (argc!=2) throw std::invalid_argument("Usage: cdl_checks new_record.json");
        double largest_error=0;
        // An asymmetric two-tap PDP has a complex correlation. Compare every
        // signed lag with its direct Fourier sum so a conjugation error in
        // the Toeplitz fill cannot pass a flat-channel or magnitude-only test.
        SpatialRayBank prior;
        constexpr double delayed_tap_seconds = 175e-9;
        prior.delay_prior = {{0.3, 0.0}, {0.7, delayed_tap_seconds}};
        const auto correlation = calibrated_frequency_covariance(prior, 24, 120e3);
        for (std::size_t row = 0; row < correlation.rows; ++row) {
            for (std::size_t column = 0; column < correlation.columns; ++column) {
                const double delta_hz = (static_cast<double>(row) - column) * 120e3;
                const double phase = -2 * std::acos(-1.0) * delta_hz * delayed_tap_seconds;
                const auto reference = 0.3 + 0.7 * std::exp(Complex{0, phase});
                require(std::abs(correlation(row, column) - reference) < 1e-13,
                        "Signed frequency-lag covariance differs");
            }
        }
        for (const double fc:{3.5e9,28e9}) {
            const double ds=fc<1e10 ? 100e-9 : 30e-9;
            const auto bank=make_cdl_umi_bank(1,fc,ds,77129);
            for (std::size_t profile=0;profile<2;++profile) {
                for (const auto& link:bank.profiles[profile]) {
                    require(link.paths.size()==(profile==0 ? 261U : 480U),"CDL subray count differs from tables");
                    double power=0,first=0,second=0;
                    for (const auto& path:link.paths) {
                        const double p=std::pow(10.0,path.power_db/10);
                        power+=p; first+=p*path.delay_seconds; second+=p*path.delay_seconds*path.delay_seconds;
                        require(path.polar_degrees>=0 && path.polar_degrees<=180,"Invalid rigidly rotated direction");
                    }
                    const double rms=std::sqrt(second/power-std::pow(first/power,2))/ds;
                    // Rounded standard tables give C~0.999996 and D~0.993721.
                    require(std::abs(rms-(profile==0 ? .99372056685 : .999995822139))<1e-9,
                            "CDL normalized power-delay spread differs from published tables");
                }
                const double spacing=fc<1e10 ? 30000 : 120000;
                const double band_edge=fc<1e10 ? -49140000 : -190080000;
                // Full panel, worst band edge, and tile boundaries. The direct
                // backend retains every subray and performs no Taylor expansion.
                const auto fast=spatial_frequency_channels_tiled(bank,profile,0,256,48,band_edge,spacing,false,fc);
                const auto direct=spatial_frequency_channels(bank,profile,0,256,48,band_edge,spacing,false,0,fc);
                double difference=0,energy=0;
                for (std::size_t f=0;f<48;++f) for (std::size_t i=0;i<fast[f].values.size();++i) {
                    difference+=std::norm(fast[f].values[i]-direct[f].values[i]);
                    energy+=std::norm(direct[f].values[i]);
                }
                const double error=std::sqrt(difference/energy);
                largest_error=std::max(largest_error,error);
                require(error<1e-9,"Spatial Taylor backend differs from direct subray sum");
            }
            const double breakpoint=4*9*.5*fc/299792458;
            const double left=umi_path_loss_db(breakpoint*(1-1e-9),fc,true);
            const double right=umi_path_loss_db(breakpoint*(1+1e-9),fc,true);
            require(std::abs(left-right)<1e-6,"UMi path loss discontinuity at breakpoint");
            require(umi_path_loss_db(100,fc,false)>=umi_path_loss_db(100,fc,true),
                    "NLOS loss below LOS deterministic loss");
        }
        // CDL-A: published 23-cluster table, scaled to the requested RMS delay spread.
        {
            const auto bank = make_cdl_umi_bank(1, 3.5e9, 100e-9, 7, 4, CdlNlosModel::a);
            for (const auto& link : bank.profiles[1]) {
                require(link.paths.size() == 23 * 20, "CDL-A ray count differs from 23 clusters x 20 rays");
                double p = 0, t = 0, t2 = 0;
                for (const auto& r : link.paths) {
                    const double w = std::pow(10.0, r.power_db / 10);
                    p += w; t += w * r.delay_seconds; t2 += w * r.delay_seconds * r.delay_seconds;
                }
                const double spread = std::sqrt(t2 / p - (t / p) * (t / p));
                require(std::abs(spread / 100e-9 - 1) < 1e-3, "CDL-A realized RMS delay spread differs");
            }
            // The exact priors hold one normalized table each; the pooled prior is their equal mixture.
            const auto pooled = bank.delay_prior;
            const auto los = make_cdl_umi_bank(1, 3.5e9, 100e-9, 7, 4, CdlNlosModel::a, CdlDelayPrior::los).delay_prior;
            const auto nlos = make_cdl_umi_bank(1, 3.5e9, 100e-9, 7, 4, CdlNlosModel::a, CdlDelayPrior::nlos).delay_prior;
            require(nlos.size() == 23 && pooled.size() == los.size() + nlos.size(), "CDL prior table sizes differ");
            double total = 0;
            for (std::size_t i = 0; i < pooled.size(); ++i) {
                const auto& exact = i < los.size() ? los[i] : nlos[i - los.size()];
                require(exact.second == pooled[i].second && std::abs(exact.first - 2 * pooled[i].first) < 1e-15,
                        "Pooled CDL prior is not the equal mixture of the exact priors");
                total += exact.first;
            }
            require(std::abs(total - 2) < 1e-12, "Exact CDL priors are not normalized");
        }
        // UMa NLOS: reproducible drops, normalized prior, and population medians of
        // the realized DS and ASD near the TR 38.901 log-normal medians (fc clipped to 6 GHz).
        {
            const auto a = make_uma_nlos_bank(3.5e9, 11, 3), b = make_uma_nlos_bank(3.5e9, 11, 3);
            for (std::size_t u = 0; u < 3; ++u) {
                require(a.profiles[1][u].paths.size() == b.profiles[1][u].paths.size(), "UMa drop not reproducible");
                for (std::size_t r = 0; r < a.profiles[1][u].paths.size(); ++r)
                    require(a.profiles[1][u].paths[r].delay_seconds == b.profiles[1][u].paths[r].delay_seconds
                            && a.profiles[1][u].paths[r].power_db == b.profiles[1][u].paths[r].power_db,
                            "UMa drop not reproducible");
            }
            double prior = 0;
            for (const auto& [w, t] : a.delay_prior) prior += w;
            require(std::abs(prior - 1) < 1e-12, "UMa population prior is not normalized");
            std::vector<double> spreads, azimuths;
            for (int drop = 0; drop < 64; ++drop) {
                const auto drawn = make_uma_nlos_bank(3.5e9, 100 + drop, 16);
                for (const auto& link : drawn.profiles[1]) {
                    require(link.paths.size() >= 20 && link.paths.size() <= 400 && link.paths.size() % 20 == 0,
                            "UMa ray count outside 20 clusters x 20 rays");
                    double p = 0, t = 0, t2 = 0, first = 1;
                    std::complex<double> c{};
                    for (const auto& r : link.paths) {
                        const double w = std::pow(10.0, r.power_db / 10);
                        p += w; t += w * r.delay_seconds; t2 += w * r.delay_seconds * r.delay_seconds;
                        c += w * std::polar(1.0, r.azimuth_degrees * std::acos(-1.0) / 180);
                        first = std::min(first, r.delay_seconds);
                    }
                    require(first == 0 && std::isfinite(p) && p > 0, "UMa link delay origin or power invalid");
                    double s = 0;
                    for (const auto& r : link.paths) {
                        const double d = std::remainder(r.azimuth_degrees * std::acos(-1.0) / 180 - std::arg(c),
                                                        2 * std::acos(-1.0));
                        s += std::pow(10.0, r.power_db / 10) * d * d;
                    }
                    spreads.push_back(std::sqrt(t2 / p - (t / p) * (t / p)));
                    azimuths.push_back(std::sqrt(s / p) * 180 / std::acos(-1.0));
                }
            }
            std::nth_element(spreads.begin(), spreads.begin() + spreads.size() / 2, spreads.end());
            std::nth_element(azimuths.begin(), azimuths.begin() + azimuths.size() / 2, azimuths.end());
            const double ds_median = std::pow(10.0, -6.28 - 0.204 * std::log10(6.0));
            const double asd_median = std::pow(10.0, 1.5 - 0.1144 * std::log10(6.0));
            require(std::abs(spreads[spreads.size() / 2] / ds_median - 1) < .15, "UMa median DS far from TR 38.901");
            require(std::abs(azimuths[azimuths.size() / 2] / asd_median - 1) < .15, "UMa median ASD far from TR 38.901");
            require(uma_nlos_path_loss_db(200, 3.5e9) > uma_nlos_path_loss_db(50, 3.5e9), "UMa loss not increasing");
        }
        std::ofstream record(argv[1]);
        record<<"{\"passed\":true,\"scope\":\"restricted static VV CDL algebra and direct-backend comparison\","
              <<"\"checks\":[\"published ray counts and PDP moments\",\"rigid directions\","
              <<"\"UMi breakpoint continuity\",\"CDL-A ray count and DS scaling\",\"UMa NLOS reproducibility, prior and median DS/ASD\",\"direct versus fourth-order local phase expansion\"],"
              <<"\"maximum_relative_channel_error\":"<<largest_error
              <<",\"full_external_coefficient_generator_comparison\":false}\n";
        if (!record) throw std::runtime_error("Could not write checks");
        std::cout<<"Passed CDL checks; direct-backend relative error "<<largest_error<<'\n';
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n'; return 1;
    }
}
