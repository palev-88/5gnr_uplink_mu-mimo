// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0

// Algebraic and geometry checks, not a link-performance campaign.
#include "nr_mimo/nr_uplink.hpp"
#include "nr_mimo/spatial_channel.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace nr_mimo;
void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}
int main(int argc,char** argv) {
    try {
        if (argc!=3 && argc!=5) throw std::invalid_argument("Usage: spatial_checks ray_bank.bin new_record.json [oracle_rays.bin oracle.reference.bin]");
        std::ifstream input(argv[1],std::ios::binary);
        const auto bank=read_spatial_ray_bank(input);
        const auto pilots=nr::dmrs_pilots(nr::UplinkAllocation{},16,0);

        // A zero-delay prior must reduce exactly to the scalar iid posterior.
        SpatialRayBank flat;
        flat.delay_prior={{1.0,0.0}};
        const Matrix covariance=calibrated_frequency_covariance(flat,24,30000);
        Matrix channel(3,16),observations(48,3);
        for (std::size_t r=0;r<3;++r) for (std::size_t u=0;u<16;++u)
            channel(r,u)=Complex{std::sin(r+u*.7),std::cos(2*r-u*.2)};
        for (std::size_t p=0;p<48;++p) for (std::size_t r=0;r<3;++r)
            for (std::size_t u=0;u<16;++u) observations(p,r)+=pilots(p,u)*channel(r,u);
        const auto estimated=estimate_frequency_channel(pilots,observations,covariance,.7,std::vector<double>(16,1.0));
        double energy=0;
        for (std::size_t p=0;p<48;++p) energy+=std::norm(pilots(p,0));
        const double gain=energy/(energy+.7),error=.7/(energy+.7);
        double maximum_difference=0;
        for (const auto& frequency:estimated.channel)
            for (std::size_t index=0;index<channel.values.size();++index)
                maximum_difference=std::max(maximum_difference,std::abs(frequency.values[index]-gain*channel.values[index]));
        require(maximum_difference<1e-11,"Frequency estimator differs from iid flat limit");
        for (double variance:estimated.effective_noise)
            require(std::abs(variance-(.7+16*error))<1e-11,"Incorrect posterior noise");

        // One ray has a calculable rectangular-panel phase and constant modulus.
        SpatialRayBank one;
        one.groups=1; one.users=16; one.power_reference=1; one.panel_yaw_degrees=-120;
        one.profiles[0].resize(16);
        for (auto& user:one.profiles[0]) user.paths={{-80,30,-120,110,2e-7}};
        const auto response=spatial_frequency_channels(one,0,0,256,24,-720000,30000,true);
        for (const auto& frequency:response) for (Complex value:frequency.values)
            require(std::abs(std::abs(value)-1)<1e-12,"Incorrect ray power normalization");
        require(std::abs(response[0](0,0)-response[0](15,0))<1e-12,"Unexpected horizontal steering phase");
        const auto vertical=response[0](16,0)/response[0](0,0);
        require(std::abs(vertical-std::polar(1.0,3.14159265358979323846*std::cos(110*3.14159265358979323846/180)))<1e-12,
                "Incorrect vertical steering phase");

        // Real records must produce finite matrices and calibrated covariance.
        const auto actual=spatial_frequency_channels(bank,1,0,256,24,-720000,30000,true);
        const auto calibrated=calibrated_frequency_covariance(bank,24,30000);
        for (std::size_t f=0;f<24;++f) {
            require(std::abs(calibrated(f,f)-Complex{1,0})<1e-10,"Unnormalized delay covariance");
            for (std::size_t g=0;g<24;++g)
                require(std::abs(calibrated(f,g)-std::conj(calibrated(g,f)))<1e-12,"Non-Hermitian covariance");
        }
        for (Complex value:actual[0].values)
            require(std::isfinite(value.real()) && std::isfinite(value.imag()),"Invalid generated channel");
        // Zero-prior non-parametric Empirical-Bayes estimator must reconstruct
        // a noiseless 16-UE held-out DeepMIMO slot accurately without any PDP input.
        Matrix dm_obs(48,256);
        for (std::size_t p=0;p<48;++p) {
            const auto& H_f=actual[p%24];
            for (std::size_t m=0;m<256;++m)
                for (std::size_t u=0;u<16;++u) dm_obs(p,m)+=pilots(p,u)*H_f(m,u);
        }
        const auto np_est=estimate_nonparametric_eb_channel(pilots,dm_obs,24,30000,1e-4,std::vector<double>(16,1.0));
        double np_err=0,np_ref=0;
        for (std::size_t f=0;f<24;++f)
            for (std::size_t i=0;i<actual[f].values.size();++i) {
                np_err+=std::norm(np_est.channel[f].values[i]-actual[f].values[i]);
                np_ref+=std::norm(actual[f].values[i]);
            }
        require(np_err/np_ref<1e-3,"Non-parametric Empirical-Bayes estimator failed held-out DeepMIMO check");
        for (double v:np_est.effective_noise)
            require(std::isfinite(v) && v>=1e-4,"Invalid non-parametric posterior effective noise");
        // A saved package-generated ULA is an independent sign/normalization
        // oracle, rather than another evaluation of our steering expression.
        double oracle_error=0;
        if (argc==5) {
            std::ifstream raw(argv[3],std::ios::binary),expected(argv[4],std::ios::binary);
            const auto oracle_bank=read_spatial_ray_bank(raw);
            char magic[8]{};
            expected.read(magic,8);
            require(std::string(magic,8)=="ISACREF1","Invalid reference header");
            double difference=0,reference_energy=0;
            for (std::size_t profile=0;profile<2;++profile) {
                const auto generated=spatial_frequency_channels(oracle_bank,profile,0,16,4,-3750000,2500000,false,16);
                for (const auto& frequency:generated) for (const auto value:frequency.values) {
                    double components[2]{};
                    expected.read(reinterpret_cast<char*>(components),sizeof(components));
                    require(bool(expected),"Truncated reference");
                    const Complex reference{components[0],components[1]};
                    difference+=std::norm(value-reference);
                    reference_energy+=std::norm(reference);
                }
            }
            oracle_error=std::sqrt(difference/reference_energy);
            require(oracle_error<2e-5,"Native ray reconstruction differs from saved DeepMIMO package");
        }
        // Physical array delay changes phase with absolute frequency. Splitting
        // the frequency grid into tiles must not reset that phase.
        const auto wide=spatial_frequency_channels(one,0,0,256,3276,-49140000,30000,true,16,3.5e9);
        const auto tile=spatial_frequency_channels(one,0,0,256,24,-49140000+30000*3000,30000,true,16,3.5e9);
        for (std::size_t f=0;f<24;++f)
            for (std::size_t i=0;i<tile[f].values.size();++i)
                require(std::abs(tile[f].values[i]-wide[3000+f].values[i])<1e-13,"Wideband tile phase discontinuity");
        const auto phase_ratio=wide[0](16,0)/wide[0](0,0);
        const double angle=3.14159265358979323846*std::cos(110*3.14159265358979323846/180);
        require(std::abs(phase_ratio-std::polar(1.0,angle*(1-49140000/3.5e9)))<1e-12,"Wideband array delay is absent");
        nr::UplinkAllocation large;
        large.carrier_prbs=273; large.first_prb=270;
        const auto last_pilots=nr::dmrs_pilots(large,16,19);
        const auto pilot_gram=multiply(hermitian(last_pilots),last_pilots);
        for (std::size_t u=0;u<16;++u) for (std::size_t v=0;v<16;++v)
            require(std::abs(pilot_gram(u,v)-(u==v ? pilot_gram(0,0) : Complex{}))<1e-10,"Band-edge DM-RS loses flat-channel orthogonality");

        // Spatial noise covariance checks: RBLW and OAS shrinkage in [0, 1],
        // rank-deficient T=24 < M=64 positive-definiteness, directional interferer
        // detection (rho < 0.25), and exact algebraic equivalence of whitened LMMSE
        // at unit noise variance when covariance = sigma^2 I_M.
        {
            const auto p8 = nr::dmrs_pilots(nr::UplinkAllocation{}, 8, 0);
            const auto p16_full = nr::dmrs_pilots(nr::UplinkAllocation{}, 16, 0);
            std::vector<Matrix> h64(24, Matrix(64, 8));
            for (std::size_t f = 0; f < 24; ++f) {
                for (std::size_t m = 0; m < 64; ++m)
                    for (std::size_t u = 0; u < 8; ++u)
                        h64[f](m, u) = actual[f](m, u);
            }
            Matrix obs_iso(48, 64), obs_col(48, 64);
            std::vector<Complex> dir_vec(64);
            for (std::size_t m = 0; m < 64; ++m)
                dir_vec[m] = std::polar(1.0, 0.37 * static_cast<double>(m));
            for (std::size_t r = 0; r < 48; ++r) {
                const auto& hf = h64[r % 24];
                const Complex intf_sym = std::polar(2.5, 0.91 * static_cast<double>(r));
                for (std::size_t m = 0; m < 64; ++m) {
                    Complex sig{};
                    for (std::size_t u = 0; u < 8; ++u) sig += hf(m, u) * p8(r, u);
                    // Deterministic quasi-white residual vs rank-1 directional interferer
                    const Complex w = 0.25 * std::polar(1.0, 1.73 * static_cast<double>((r + 1) * (m + 3)) + 0.11 * static_cast<double>(r * r));
                    obs_iso(r, m) = sig + w;
                    obs_col(r, m) = sig + w + dir_vec[m] * intf_sym;
                }
            }
            const auto cov_rblw_iso = estimate_spatial_noise_covariance(p8, obs_iso, h64, 0, 12, SpatialShrinkage::rblw);
            const auto cov_oas_iso = estimate_spatial_noise_covariance(p8, obs_iso, h64, 0, 12, SpatialShrinkage::oas);
            const auto cov_oas_col = estimate_spatial_noise_covariance(p8, obs_col, h64, 0, 12, SpatialShrinkage::oas);
            require(cov_rblw_iso.sample_count == 24, "Unexpected PRB pilot sample count");
            require(cov_rblw_iso.shrinkage_rho >= 0.0 && cov_rblw_iso.shrinkage_rho <= 1.0, "RBLW rho out of [0,1]");
            require(cov_oas_iso.shrinkage_rho >= 0.0 && cov_oas_iso.shrinkage_rho <= 1.0, "OAS rho out of [0,1]");
            require(cov_oas_col.shrinkage_rho < cov_oas_iso.shrinkage_rho, "OAS rho must decrease under directional interference");
            for (std::size_t m = 0; m < 64; ++m) {
                require(cov_oas_col.cholesky_lower(m, m).real() > 0.0 && std::isfinite(cov_oas_col.cholesky_lower(m, m).real()),
                        "Non-positive Cholesky diagonal in T < M OAS covariance");
            }
            // Unused orthogonal DM-RS port noise check on 8 active of 16 ports
            const double spare_var = unused_dmrs_port_noise(p16_full, 8, obs_col);
            require(std::isfinite(spare_var) && spare_var > 5.0, "Unused DM-RS port noise missed in-band interference");

            // Isotropic whitening equivalence check: L_w = sqrt(sigma2) * I_M must give identical LLRs to scalar LMMSE.
            const double sigma2 = 0.37;
            Matrix l_iso(16, 16), h16(16, 4);
            std::vector<Complex> y16(16);
            for (std::size_t m = 0; m < 16; ++m) {
                l_iso(m, m) = std::sqrt(sigma2);
                y16[m] = Complex{0.4 * std::sin(m + 1.0), -0.3 * std::cos(2.0 * m)};
                for (std::size_t u = 0; u < 4; ++u) h16(m, u) = actual[0](m, u);
            }
            const auto qam16 = nr_constellation(4);
            Detector det_scalar(Method::lmmse, h16, sigma2, qam16);
            Detector det_white(Method::lmmse, whiten_channel_matrix(l_iso, h16), 1.0, qam16);
            const auto out_s = det_scalar.process(y16);
            const auto out_w = det_white.process(whiten_observation_vector(l_iso, y16));
            for (std::size_t b = 0; b < out_s.llrs.size(); ++b) {
                require(std::abs(out_s.llrs[b] - out_w.llrs[b]) < 1e-11, "Isotropic whitened LMMSE differs from scalar LMMSE");
            }

            // Signal-covariance subtraction, decision-directed data covariance, and
            // blind signal-subspace decontamination under coherent pilot reuse.
            Matrix data_obs(12 * 24, 16);
            std::vector<Matrix> h_true16(24, Matrix(16, 4)), h_contam16(24, Matrix(16, 4));
            std::vector<Complex> intf16(16);
            const std::array<double, 4> user_freqs{-1.7, -0.6, 0.5, 1.6};
            for (std::size_t m = 0; m < 16; ++m)
                intf16[m] = 0.55 * std::polar(1.0, 2.35 * static_cast<double>(m));
            for (std::size_t f = 0; f < 24; ++f) {
                for (std::size_t m = 0; m < 16; ++m) {
                    for (std::size_t u = 0; u < 4; ++u) {
                        const Complex h_val = std::polar(1.0, user_freqs[u] * static_cast<double>(m));
                        h_true16[f](m, u) = h_val;
                        h_contam16[f](m, u) = h_val + (u == 0 ? intf16[m] : Complex{});
                    }
                }
            }
            std::uint64_t lcg = 987654321ULL;
            auto next_rand = [&]() {
                lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
                return static_cast<std::size_t>((lcg >> 33) & 0xFFFFU);
            };
            for (std::size_t s = 0; s < 12; ++s) {
                for (std::size_t f = 0; f < 24; ++f) {
                    const std::size_t row = s * 24 + f;
                    const Complex x_i = qam16.symbols[next_rand() % qam16.symbols.size()];
                    std::array<Complex, 4> u_syms{};
                    for (std::size_t u = 0; u < 4; ++u) {
                        u_syms[u] = qam16.symbols[next_rand() % qam16.symbols.size()];
                    }
                    for (std::size_t m = 0; m < 16; ++m) {
                        Complex sig{};
                        for (std::size_t u = 0; u < 4; ++u) {
                            sig += h_true16[f](m, u) * u_syms[u];
                        }
                        const Complex w = 0.03 * std::polar(1.0, 1.31 * static_cast<double>((row + 1) * (m + 2)));
                        data_obs(row, m) = sig + intf16[m] * x_i + w;
                    }
                }
            }
            const Matrix r_yy = estimate_signal_covariance(data_obs, 24, 0, 12);
            require(r_yy.rows == 16 && r_yy.columns == 16 && r_yy(0, 0).real() > 1.0, "Invalid R_yy signal covariance");
            const auto sigcov_uncont = estimate_sigcov_sub_noise_covariance(data_obs, h_true16, 0, 12);
            require(sigcov_uncont.sample_count == 144 && sigcov_uncont.cholesky_lower(0, 0).real() > 0.0,
                    "Invalid SigCov-Sub covariance");
            const std::vector<double> ones24(24, 1.0);
            const auto dd_uncont = estimate_dd_data_noise_covariance(data_obs, h_true16, sigcov_uncont, ones24, qam16, 0, 12);
            require(dd_uncont.sample_count == 144 && dd_uncont.cholesky_lower(0, 0).real() > 0.0,
                    "Invalid DD-Data covariance");
            const auto sub_dec = decontaminate_signal_subspace_and_covariance(data_obs, h_contam16);
            double err_before = 0.0, err_after = 0.0;
            for (std::size_t f = 0; f < 24; ++f) {
                for (std::size_t m = 0; m < 16; ++m) {
                    err_before += std::norm(h_contam16[f](m, 0) - h_true16[f](m, 0));
                    err_after += std::norm(sub_dec.decontaminated_channels[f](m, 0) - h_true16[f](m, 0));
                }
            }
            require(err_after < 0.15 * err_before, "Subspace-Ryy failed to reduce coherent pilot contamination error");
        }

        // Complex-moment RBLW/OAS weights: on circular complex Gaussian snapshots they must
        // (i) still shrink fully in white noise and (ii) give a lower mean Frobenius error than
        // the real-Gaussian closed forms when two strong interferer directions dominate R.
        double complex_oas_mse_ratio_spiked = 0.0, complex_rblw_mse_ratio_spiked = 0.0;
        {
            std::mt19937_64 rng(20261211);
            std::normal_distribution<double> gauss(0.0, std::sqrt(0.5));
            const auto run_case = [&](std::size_t m_ant, std::size_t t_snap, double spike_power,
                                      double& mse_real_oas, double& mse_cplx_oas,
                                      double& mse_real_rblw, double& mse_cplx_rblw,
                                      double& rho_real_oas, double& rho_cplx_oas) {
                Matrix sigma(m_ant, m_ant), root(m_ant, m_ant);
                std::vector<Complex> a(m_ant), b(m_ant);
                for (std::size_t m = 0; m < m_ant; ++m) {
                    a[m] = std::polar(1.0, 0.37 * static_cast<double>(m));
                    b[m] = std::polar(1.0, -1.21 * static_cast<double>(m) + 0.3);
                }
                // Snapshot model x = w + sqrt(P) (a s_a + b s_b), w ~ CN(0, I), s ~ CN(0, 1).
                for (std::size_t i = 0; i < m_ant; ++i)
                    for (std::size_t j = 0; j < m_ant; ++j)
                        sigma(i, j) = (i == j ? 1.0 : 0.0)
                            + spike_power * (a[i] * std::conj(a[j]) + b[i] * std::conj(b[j]));
                const int trials = 300;
                mse_real_oas = mse_cplx_oas = mse_real_rblw = mse_cplx_rblw = 0.0;
                rho_real_oas = rho_cplx_oas = 0.0;
                for (int trial = 0; trial < trials; ++trial) {
                    Matrix sample(m_ant, m_ant);
                    std::vector<Complex> x(m_ant);
                    for (std::size_t t = 0; t < t_snap; ++t) {
                        const Complex sa{gauss(rng), gauss(rng)}, sb{gauss(rng), gauss(rng)};
                        for (std::size_t m = 0; m < m_ant; ++m)
                            x[m] = Complex{gauss(rng), gauss(rng)}
                                 + std::sqrt(spike_power) * (a[m] * sa + b[m] * sb);
                        for (std::size_t i = 0; i < m_ant; ++i)
                            for (std::size_t j = 0; j < m_ant; ++j)
                                sample(i, j) += x[i] * std::conj(x[j]) / static_cast<double>(t_snap);
                    }
                    const auto err = [&](const SpatialNoiseCovariance& c) {
                        double e = 0.0;
                        for (std::size_t k = 0; k < sigma.values.size(); ++k) e += std::norm(c.covariance.values[k] - sigma.values[k]);
                        return e;
                    };
                    const auto ro = shrink_sample_covariance(sample, t_snap, SpatialShrinkage::oas);
                    const auto co = shrink_sample_covariance(sample, t_snap, SpatialShrinkage::oas_complex);
                    const auto rr = shrink_sample_covariance(sample, t_snap, SpatialShrinkage::rblw);
                    const auto cr = shrink_sample_covariance(sample, t_snap, SpatialShrinkage::rblw_complex);
                    mse_real_oas += err(ro) / trials;
                    mse_cplx_oas += err(co) / trials;
                    mse_real_rblw += err(rr) / trials;
                    mse_cplx_rblw += err(cr) / trials;
                    rho_real_oas += ro.shrinkage_rho / trials;
                    rho_cplx_oas += co.shrinkage_rho / trials;
                }
            };
            double ro, co, rr, cr, rho_r, rho_c;
            run_case(64, 24, 0.0, ro, co, rr, cr, rho_r, rho_c);
            // In white noise full shrinkage is ideal, so the (over-shrinking) real forms are marginally
            // closer; both errors must stay negligible relative to ||R||_F^2 = M.
            require(rho_c > 0.95 && rho_r > 0.95, "Complex/real OAS must shrink almost fully in white noise");
            require(co < 0.01 * 64.0 && cr < 0.01 * 64.0, "Complex-moment weights must stay accurate in white noise");
            run_case(64, 24, 10.0, ro, co, rr, cr, rho_r, rho_c);
            require(rho_c < rho_r, "Complex OAS must shrink less than real OAS under strong interference");
            require(co < ro && cr < rr, "Complex-moment weights must lower Frobenius MSE under strong interference (T < M)");
            complex_oas_mse_ratio_spiked = co / ro;
            complex_rblw_mse_ratio_spiked = cr / rr;
            run_case(16, 24, 10.0, ro, co, rr, cr, rho_r, rho_c);
            require(co < ro && cr < rr, "Complex-moment weights must lower Frobenius MSE under strong interference (T > M)");
        }
        std::ofstream output(argv[2]);
        output<<"{\"passed\":true,\"checks\":[\"flat posterior identity\",\"panel phase/power\",\"held-out ray expansion/covariance\"],"
              <<"\"flat_limit_max_error\":"<<maximum_difference<<",\"dataset_groups_per_class\":"<<bank.groups
              <<",\"independent_reference_checked\":"<<(argc==5 ? "true" : "false")
              <<",\"independent_reference_relative_error\":"<<oracle_error
              <<",\"wideband_subcarriers_checked\":3276,\"band_edge_dmrs_checked\":true"
              <<",\"complex_oas_mse_ratio_64x24_spiked\":"<<complex_oas_mse_ratio_spiked
              <<",\"complex_rblw_mse_ratio_64x24_spiked\":"<<complex_rblw_mse_ratio_spiked<<"}\n";
        if (!output) throw std::runtime_error("Could not save check record");
        std::cout<<"Passed spatial ray generation and frequency-estimator checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
