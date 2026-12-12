// Published TR 38.901 facts: CDL-A (Table 7.7.1-1) and UMa NLOS (Tables 7.5-6/7).
// Provenance and notice: cdl_reference/. Generated; do not edit.
#pragma once
namespace isac::mimo::cdl_tables {
inline constexpr double cdl_a_delays[]{0.0, 0.3819, 0.4025, 0.5868, 0.461, 0.5375, 0.6708, 0.575, 0.7618, 1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582, 4.081, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586};
inline constexpr double cdl_a_powers[]{-13.4, 0.0, -2.2, -4.0, -6.0, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2, -18.3, -18.9, -16.6, -19.9, -29.7};
inline constexpr double cdl_a_aod[]{-178.1, -4.2, -4.2, -4.2, 90.2, 90.2, 90.2, 121.5, -81.7, 158.4, -83.0, 134.8, -153.0, -172.0, -129.9, -136.0, 165.4, 148.4, 132.7, -118.6, -154.1, 126.5, -56.2};
inline constexpr double cdl_a_zod[]{50.2, 93.2, 93.2, 93.2, 122.0, 122.0, 122.0, 150.2, 55.2, 26.4, 126.4, 171.6, 151.4, 157.2, 47.2, 40.4, 43.3, 161.8, 10.8, 16.7, 171.7, 22.7, 144.9};
inline constexpr double cdl_a_casd = 5.0;
} // namespace isac::mimo::cdl_tables
namespace isac::mimo::uma_nlos {
inline constexpr double muDSa = -0.204;
inline constexpr double muDSc = -6.28;
inline constexpr double sigmaDSc = 0.39;
inline constexpr double muASDa = -0.1144;
inline constexpr double muASDc = 1.5;
inline constexpr double sigmaASDc = 0.28;
inline constexpr double muASAa = -0.27;
inline constexpr double muASAc = 2.08;
inline constexpr double sigmaASAc = 0.11;
inline constexpr double muZSAa = -0.3236;
inline constexpr double muZSAc = 1.512;
inline constexpr double sigmaZSAc = 0.16;
inline constexpr double sigmaSF = 6.0;
inline constexpr double sigmaZSD = 0.49;
inline constexpr double numClusters = 20.0;
inline constexpr double rTau = 2.3;
inline constexpr double zeta = 3.0;
inline constexpr double cDSa = 0.25;
inline constexpr double cDSb = 6.5622;
inline constexpr double cDSc = 3.4084;
inline constexpr double cASD = 2.0;
inline constexpr double cASA = 15.0;
inline constexpr double cZSA = 7.0;
inline constexpr double CPhiNLoS = 1.289;
inline constexpr double CThetaNLoS = 1.178;
inline constexpr double corrASDvsDS = 0.4;
inline constexpr double corrASAvsDS = 0.6;
inline constexpr double corrASAvsSF = 0.0;
inline constexpr double corrASDvsSF = -0.6;
inline constexpr double corrDSvsSF = -0.4;
inline constexpr double corrASDvsASA = 0.4;
inline constexpr double corrZSDvsSF = 0.0;
inline constexpr double corrZSAvsSF = -0.4;
inline constexpr double corrZSDvsDS = -0.5;
inline constexpr double corrZSAvsDS = 0.0;
inline constexpr double corrZSDvsASD = 0.5;
inline constexpr double corrZSAvsASD = -0.1;
inline constexpr double corrZSDvsASA = 0.0;
inline constexpr double corrZSAvsASA = 0.0;
inline constexpr double corrZSDvsZSA = 0.0;
} // namespace isac::mimo::uma_nlos
