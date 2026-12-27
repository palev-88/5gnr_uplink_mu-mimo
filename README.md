# 5G NR Uplink Multi-User MIMO Detection and Decoding

Reproducible C++17 simulation campaign, analytic hardware complexity model, and technical monograph evaluating **twelve practical single-pass soft-output multi-user MIMO detectors and the exhaustive `Exact APP` ceiling** across **3GPP NR PUSCH** link-level channels (`TS 38.211 / 38.212 / 38.214` & `TR 38.901` CDL-A, CDL-C, CDL-D, and UMa NLOS, ray-traced DeepMIMO `asu_campus_3p5`, an i.i.d. Rayleigh control, and multi-cell co-channel interference / coherent DM-RS pilot contamination) from **$M = 4$ to $M = 256$ digital base-station receive chains**, **$U = 2$ to $U = 48$ simultaneous UEs** (including **100% full load $U = M$**), and **QPSK through 256-QAM** with mixed-rate QC-LDPC decoding and CRC-16 verification.

> **Channel-estimation note:** every primary result uses a **zero-prior** DM-RS Wiener estimator (`--estimator nonparametric_eb`) that learns a delay-regularized frequency covariance per user from the current slot's pilots by sparse Bayesian learning, with the $M$ antennas as snapshots. An earlier campaign gave the receiver a pooled reference power-delay profile (`frequency_lmmse`: an equal mixture of the CDL-D table and the evaluated NLOS table for CDL, a disjoint population profile for UMa); the report now uses that only as a paired reference and quantifies the difference (median +0.04 dB over 1,137 paired CDL thresholds against the pooled CDL profile, +0.02 dB over all 1,473 Stage C/D thresholds including UMa, and +0.10 dB against the exact CDL profile in a six-configuration control; losses at high SNR with $M = 4$ / $16\times 8$ UMa and $16\times 16$ full load; median gains of 0.65-0.95 dB on UMa at $M \ge 64$).

> **Architectural Scope Note (Full-Digital Baseband vs. Hybrid RF Beamforming):** All models, results, and VLSI complexity counts in this repository refer to **fully digital baseband architectures** where all $M \in \{4, 16, 64, 256\}$ antenna ports possess dedicated RF/ADC chains ($\mathbf{W}_{\mathrm{RF}} = \mathbf{I}_M$). Analog/RF subarray beamformers ($\mathbf{W}_{\mathrm{RF}} \in \mathbb{C}^{M_{\mathrm{phys}} \times M_{\mathrm{RF}}}$)—which precede the ADCs in hybrid FR1/FR2 panels, govern frequency-flat **spatial selection of co-scheduled users**, and compress the digital detector input to $M_{\mathrm{RF}} \times U$—are outside the scope of this benchmark (see Remark 2.1 of the accompanying report, to be released separately).

---

## Evaluated Detector Families

| Family | Detector(s) | Per-Tone Setup | Per-RE Detection | Key Hardware / Algorithmic Characteristic |
| :--- | :--- | :--- | :--- | :--- |
| **Exact Baseline** | `LMMSE` (Gram Cholesky) | $O(M U^2 + \tfrac{1}{3}U^3)$ | $O(M U + U^2)$ | Unbiased SINR-normalized Gram solve + separable 1-D PAM demapping |
| **Spatial Pre-Whitening / IRC** | `MMSE-IRC` (`RBLW`, `OAS+MSE`, `DD-Data+MSE`) | $O(\tfrac{1}{72}M^3 + M^2 U + M U^2)$ | $O(\tfrac{1}{2}M^2 + M U + U^2)$ | Per-PRB Cholesky whitening ($\bar{\mathbf{y}}=\mathbf{L}_w^{-1}\mathbf{y}$); universal front-end for all nonlinear detectors |
| **Inversion-Free Linear** | `CG-LMMSE`, `GS-LMMSE` ($T=3,4,8$) | $O(M U^2)$ | $O(M U + T U^2)$ | Zero $O(U^3)$ Cholesky; Padé-resummed 2nd-order Schur post-SINR |
| **Message Passing** | `EP` ($I=6$, `floor=0.01`) | $O(M U^2)$ | $O(M U + I U^3)$ | Per-layer Gaussian cavities; best at $U=M$ full load on QPSK |
| **Eigenspace Message Passing** | `SVD-OAMP` ($I=6$) | $O(M U^2 + U^3)$ | $O(M U + I U^2)$ | One Hermitian eigendecomposition per tone; zero per-RE inversions |
| **Matrix-Free Message Passing** | `AMP` ($I=6$, i.i.d. Onsager) | $O(M U)$ | $O(I M U)$ | Converges on i.i.d. Rayleigh; exhibits Onsager divergence on 3GPP channels |
| **Subspace Marginalization** | `SUMIS` ($n_s=3$, Woodbury $O(U^3)$) | $O(M U^2 + U^3)$ | $O(M U + U^3 + U|Q|^{3/2})$ | Singularity-free rank-$n_s$ Woodbury downdate in $2U$ real PAM space |
| **Fixed-Parallelism Tree** | `LFSD`, `FlexCore` ($P=128$), `K-best` ($K=32$) | $O(M U^2 + U^3)$ (`K-best`: $O(M U^2)$) | Deterministic list | Tested under `max-log`, exact `log-sum-exp`, and 8-entry `max*` LUT |
| **Depth-First Tree** | `STS-SD` ($B=256$ Stage C/D; $B=128$ Stage A) | $O(M U^2)$ (SQRD) | Variable ($\le B$ nodes) | Clipped counter-hypothesis radius; variable latency stalls at large $U$ |
| **Benchmark Ceiling** | `Exact APP` ($|Q|^U \le 4096$) | $O(M U^2 + U^2 |Q|^U)$ | $O(U |Q|^U)$ | Exact single-pass BICM posterior marginals on small arrays |

*Phase 1 diagnostic screening also documents and archives `Ordered MMSE-SIC`, `DARE`, `COIL`, and two-pass `Soft MMSE-PIC IDD`.*

---

## Repository Structure

```text
5gnr_uplink_mu-mimo/
├── README.md                     # Overview, architecture summary, and quick-start links
├── SETUP_AND_EVALUATION_GUIDE.md # From-scratch setup, simple & elaborated evaluation cookbook, and CLI reference
├── LICENSE.md                    # Dual-license overview (code vs. report/results)
├── LICENSES/                     # Full license texts (LICENSE-CODE.md, LICENSE-REPORT.txt, THIRD_PARTY_NOTICES.md)
├── native/                       # Standalone C++17 MU-MIMO uplink simulator (`include/nr_mimo/`, `src/`, `tools/`, `test/`, `generated/`)
├── scripts/
│   ├── campaigns/                # 12 Monte Carlo campaign drivers (`run_uplink_*.py`), 3GPP conformance checker, and cost guard
│   └── analysis/                 # 9 VLSI cost, bootstrap CI, precision, delay-prior, shrinkage, conditioning, and figure/table builders
└── results/
    ├── data/                     # Exported JSON summaries, `tables/` (LaTeX booktabs), and `diagnostic_sweeps_npeb/`
    └── figures/                  # Publication vector PDF figures
```

---

## Quick Start & Reproduction

For complete from-scratch toolchain installation (Windows, Linux, macOS), simple copy-paste evaluation examples, elaborated multi-stage campaigns, and the full CLI flag reference, see **[SETUP_AND_EVALUATION_GUIDE.md](SETUP_AND_EVALUATION_GUIDE.md)**.

### 1. Build the Standalone C++17 Native Simulator
Requires CMake $\ge 3.16$ and a C++17 compiler (MinGW-w64 GCC $\ge 12$, Clang, or MSVC):

```powershell
cmake -S native -B build_release -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DNR_MIMO_NATIVE_SIMD=ON
cmake --build build_release --parallel 4
ctest --test-dir build_release --output-on-failure
```

### 2. Reproduce Simulation Campaigns
Run from the repository root. All drivers use the simulator in `build_release/`
(then `build_zenodo/`, then `build/`); set `NR_UPLINK_SIM_EXE` to use another binary.
Rerunning reproduces counts only with the same build options and settings. The raw
campaign records and the DeepMIMO ray bank are not part of this repository.

The current zero-prior results were produced by one resumable orchestrator that runs all of the stages below
with `--estimator nonparametric_eb` (plus DeepMIMO) into new `*_2026-11-29_npeb`
folders, and by a bounded DeepMIMO known-PDP control:

```powershell
python -I scripts/campaigns/run_uplink_full_npeb.py --workers 2 --threads 4
python -I scripts/campaigns/run_uplink_deepmimo_known_pdp.py --workers 2 --threads 4
python -I scripts/campaigns/run_uplink_mmse_irc_study.py --workers 2 --threads 4
```

The paired complex-valued shrinkage-weight study (report §8.10.3) reruns selected
interference arms with `--shrinkage-moments complex` on the same seeds. Its
`regression` phase first checks that the default real weights reproduce stored counts:

```powershell
foreach ($phase in 'regression','linear','detectors','dd_detectors','psd_fix','summary') { python -I scripts/campaigns/run_uplink_complex_shrinkage_study.py $phase --workers 2 --threads 4 }
```

The channel condition numbers of the evaluated realizations (report §8.7) were recorded
after the campaigns. `records` regenerates each scenario's true channels with
`nr_uplink_sim --channel-only --condition-records` (no detection) and accepts them only
if the stored per-UE power statistics and Gaussian MAC capacity are reproduced to 1e-9;
`summary` (about 25 minutes, reading the per-UE records) splits every detector's outcomes
by kappa tercile and quintile:

```powershell
python -I scripts/campaigns/run_uplink_channel_condition.py records
python -I scripts/campaigns/run_uplink_channel_condition.py summary
```

The per-stage drivers below reproduce the first-release (known-PDP) campaigns:

```powershell
# Stage A: Algorithmic knobs, LLR clipping, EP cavity floor, and LDPC rules (SPA / NMS / OMS)
python -I scripts/campaigns/run_uplink_phase2.py stage-a --workers 2

# Stage B: Exact Jacobian log-sum-exp vs. 8-entry max* LUT vs. max-log across M = 4..256
python -I scripts/campaigns/run_uplink_phase2_stageB.py run --workers 2
python -I scripts/campaigns/run_uplink_phase2_stageB.py matrix --workers 2

# Stage C: Main scaling matrix (M in {4,16,64,256}, low/mid/high/full loads, CDL-C & UMa NLOS)
python -I scripts/campaigns/run_uplink_phase2_stageC.py run --workers 2 --max-m 256

# Stage D: Multipath & Ricean LOS sensitivity (CDL-A & CDL-D middle loads)
python -I scripts/campaigns/run_uplink_phase2_stageD.py run --workers 2 --max-m 256

# Phase 2 Additions: CG-LMMSE, GS-LMMSE, per-tone SVD-OAMP, AMP, and large-U O(U^3) SUMIS
python -I scripts/campaigns/run_uplink_phase2_additions.py run --workers 2

# Resolved 1,000-slot i.i.d. Rayleigh waterfall controls (64x8 and 64x16, 16-QAM & 64-QAM)
python -I scripts/campaigns/run_uplink_phase2_iid_knee.py pilot --workers 2
python -I scripts/campaigns/run_uplink_phase2_iid_knee.py main --workers 2
python -I scripts/campaigns/run_uplink_phase2_iid_knee.py summary
```

### 3. Regenerate Figures, Tables, VLSI Accounting & PDF Monograph

These scripts read the saved campaign results under `matlab/results/`, which this
repository does not contain; run the campaigns first.
`build_zenodo_assets.py` checks its inputs first, builds into a staging
folder, and replaces `results/figures/` and `results/data/tables/` only when all 16 figures
(PDF and PNG) and 15 tables were produced; otherwise it exits with an error.
It also writes `results/data/curve_sources.json` (9,630 entries): the selected JSON
record (file, failed blocks, transport blocks) for every merged-curve
detector/MCS/SNR point read across the 27 Stage B, Stage C, Stage D, Additions,
`iid_knee`, and DeepMIMO campaign folders (the separate Phase 1 and bundled
`results/data/diagnostic_sweeps_npeb/` loaders read single-pass folders directly and do not
append to `curve_sources.json`).
`results/data/diagnostic_sweeps_npeb/` holds the bundled zero-prior diagnostic records
(reproduced by `scripts/campaigns/run_uplink_full_npeb.py --only phase1`); `run_diagnostic_sweeps.py`
reproduces the first-release known-PDP records in `results/data/diagnostic_sweeps/`,
reusing a cached record only when its slots, SNR, array size and detector list
match, and writing each record atomically.
`compute_vlsi_cmacs.py` reports dynamic counts next to the provisioned worst-case costs
(`STS-SD`: Stage C node counts; `FlexCore`: distinct path prefixes on a synthetic correlated channel), and
lists zero-prior delay-profile learning and multi-cell covariance front-end
costs separately from the detector cost.
`run_uplink_kbest_ordering.py` compares the default SQRD column order of `K-best` with natural
user order (`--kbest-ordering natural`): on ill-conditioned channels, sorting gains up to
13.7 dB (`results/data/kbest_ordering.json`).
`paired_slot_bootstrap.py` resamples slots jointly across SNR points and detectors
to check the published confidence intervals (`results/data/paired_slot_bootstrap.json`).
`run_exact_cdl_prior_check.py` runs the simulator and compares the zero-prior estimator, the pooled CDL profile and the
exact CDL profile (`--estimator frequency_lmmse --cdl-prior exact`) on six Stage C/D configurations
(`results/data/exact_cdl_prior_check.json`).
`run_precision_sensitivity.py` runs every detector in the selected number format. In the reduced formats, `K-best`
uses the same rounded SQRD factorization and rounded path metrics as the other tree detectors.
`build_complex_shrinkage_table.py` copies the summary of the paired real- versus
complex-valued shrinkage-weight study (`scripts/campaigns/run_uplink_complex_shrinkage_study.py`,
results in `matlab/results/nr_uplink_complex_shrinkage_2026-12-11_npeb/`) to
`results/data/complex_shrinkage_summary.json` and writes `results/data/tables/tab_complex_shrinkage.tex`.
`build_channel_condition_assets.py` reads the channel-conditioning records (report §8.7)
and writes `results/data/channel_condition_summary.json`, `results/data/tables/tab_channel_condition.tex`,
`results/data/tables/tab_condition_terciles.tex`, and the figures `fig_condition_regimes` and
`fig_condition_quintiles`. Run both table builders after `build_zenodo_assets.py`, which
replaces `results/figures/` and `results/data/tables/`.

```powershell
python -I scripts/analysis/compute_vlsi_cmacs.py
python -I scripts/analysis/build_zenodo_assets.py
python -I scripts/analysis/compute_crossing_cis.py
python -I scripts/analysis/paired_slot_bootstrap.py
python -I scripts/analysis/run_exact_cdl_prior_check.py --workers 2 --threads 4
python -I scripts/analysis/run_precision_sensitivity.py --slots 400 --threads 8
python -I scripts/analysis/build_complex_shrinkage_table.py
python -I scripts/analysis/build_channel_condition_assets.py
Push-Location report
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
Pop-Location
```

---

## Licensing

Copyright (c) 2026 Panos N. Alevizos. See [LICENSE.md](LICENSE.md) for the details.

- **Software:** the scripts in `scripts/analysis/`, the campaign drivers `scripts/campaigns/run_uplink_phase2*.py`, `scripts/campaigns/run_uplink_full_npeb.py`, `scripts/campaigns/run_uplink_deepmimo_known_pdp.py`, `scripts/campaigns/run_uplink_mmse_irc_study.py`, `scripts/campaigns/run_uplink_complex_shrinkage_study.py`, `scripts/campaigns/run_uplink_channel_condition.py`, `scripts/campaigns/run_uplink_kbest_ordering.py`, the shared helpers `scripts/campaigns/campaign_common.py`, the specification checker `scripts/campaigns/nr_spec_conformance.py`, their cost guard `scripts/campaigns/uplink_cost_guard.py`, and the C++17 simulator sources in `native/`. They are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSES/LICENSE-CODE.md) (`PolyForm-Noncommercial-1.0.0`) and may be used for noncommercial purposes only.
- **Report and results:** `report/`, `results/figures/`, and `results/data/` are licensed under [CC BY-NC-ND 4.0](LICENSES/LICENSE-REPORT.txt). Unmodified copies may be shared noncommercially with credit; adapted versions may not be distributed.
- **Commercial use**, or distribution of adapted material, requires a separate license from the author. Request it through the contact details on the Zenodo record.
- **Third-party files** keep their own licenses: see [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md).

Required Notice: Copyright (c) 2026 Panos N. Alevizos
