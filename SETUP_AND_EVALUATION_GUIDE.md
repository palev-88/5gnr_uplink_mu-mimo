# Setup, Build, and Evaluation Guide

Complete from-scratch instructions for installing the toolchain, compiling the standalone C++17 5G NR uplink MU-MIMO simulator, running simple single-point or small-sweep experiments, executing the full multi-stage evaluation campaigns, and regenerating all figures, tables, VLSI cost models, and the PDF monograph (the report is released separately).

> **Architecture overview:** The repository has two layers:
> 1. **Compiled C++17 engine (`nr_uplink_sim`)** — simulates the 3GPP channel, DM-RS pilots, detectors, and QC-LDPC decoder. Build it once with the two CMake commands in Section 2, then invoke it directly or through the Python drivers.
> 2. **Python drivers and analysis scripts (`scripts/campaigns/`, `scripts/analysis/`)** — orchestrate parameter sweeps, parse JSON/CSV records, compute VLSI and statistical summaries, and generate publication figures and tables.

> **Directory layout note:** All commands below are run from the repository root (`<PROJECT_ROOT>`).

---

## Table of Contents

1. [Prerequisites and From-Scratch Toolchain Setup](#1-prerequisites-and-from-scratch-toolchain-setup)
2. [Building and Verifying the C++17 Native Simulator](#2-building-and-verifying-the-c17-native-simulator)
3. [Running Simple Evaluations (Seconds to Minutes)](#3-running-simple-evaluations-seconds-to-minutes)
4. [Running Elaborated Multi-Stage Evaluation Campaigns](#4-running-elaborated-multi-stage-evaluation-campaigns)
5. [Regenerating VLSI Models, Bootstrap CIs, Figures, Tables, and PDF Monograph](#5-regenerating-vlsi-models-bootstrap-cis-figures-tables-and-pdf-monograph)
6. [Complete Simulator CLI Reference](#6-complete-simulator-cli-reference)
7. [Troubleshooting and Performance Tuning](#7-troubleshooting-and-performance-tuning)

---

## 1. Prerequisites and From-Scratch Toolchain Setup

The simulator and campaign suite are **100% standalone C++17 + Python** (no MATLAB license or GPU runtime is required).

### 1.1 Required Software

| Component | Minimum Version | Purpose |
| :--- | :--- | :--- |
| **C++17 Compiler** | GCC $\ge 12$ (MinGW-w64 on Windows), Clang $\ge 15$, or MSVC 2022 | Compiles `nr_uplink_sim` and all verification tests (AVX2/FMA SIMD supported on x86-64) |
| **CMake** | $\ge 3.16$ | Configures out-of-source C++17 builds |
| **Python** | $\ge 3.10$ | Runs campaign drivers, VLSI cost accounting, bootstrap CIs, and figure/table builders |
| **Python Packages** | `numpy`, `scipy`, `matplotlib` | Numerical aggregation, Spearman/bootstrap statistics, and vector PDF/PNG plotting |
| **LaTeX (`pdflatex`)** | MiKTeX (Windows) or TeX Live $\ge 2022$ (Linux/macOS) | Compiles `report/report.tex` into `report.pdf` (optional if you only run simulations) |

### 1.2 Platform Setup Commands

#### Windows (PowerShell 5.1+ / Windows 10 or 11)

1. **Install C++17 (MinGW-w64), CMake, Python, and (optionally) MiKTeX** via `winget`:
   ```powershell
   # Run in PowerShell (Windows 10/11 includes winget by default)
   winget install -e --id Kitware.CMake
   winget install -e --id Python.Python.3.12
   winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT
   # Optional (only needed to recompile report/report.pdf):
   winget install -e --id MiKTeX.MiKTeX
   ```
   After installing, open a new PowerShell session so Windows reloads `PATH`, then verify the toolchain:
   ```powershell
   g++ --version
   cmake --version
   python --version
   pdflatex --version   # optional
   ```
   *(If `g++` or `cmake` says `"is not recognized"`, see [Section 7: Troubleshooting](#7-troubleshooting-and-performance-tuning) for the one-line `PATH` fix.)*

2. **Create and activate an isolated Python environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install numpy scipy matplotlib
   ```

#### Linux (Ubuntu / Debian)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake python3 python3-venv python3-pip
# Optional, for compiling the PDF monograph:
sudo apt-get install -y texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-science texlive-fonts-recommended

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy matplotlib
```

#### macOS (Homebrew)

```bash
brew install cmake python
# Optional, for compiling the PDF monograph:
brew install --cask mactex-no-gui

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy matplotlib
```

> **Note on DeepMIMO (`asu_campus_3p5`):** All 3GPP stochastic channels (`iid`, `cdl_a`, `cdl_c`, `cdl_d`, `uma_nlos`) are synthesized natively inside the C++ binary with zero external files. Only `--channel deepmimo_los` and `--channel deepmimo_nlos` require a pre-exported binary ray bank (`--ray-bank <path>/path_bank.bin`, default location `matlab/results/nr_realistic_array_2026-11-21/path_bank.bin`).

---

## 2. Building and Verifying the C++17 Native Simulator

### 2.1 Configure and Compile

From `<PROJECT_ROOT>`:

> **Build notes:** Always pass `-DCMAKE_BUILD_TYPE=Release` (an unoptimized Debug build runs 5–15× slower) and `-DNR_MIMO_NATIVE_SIMD=ON` on x86-64 hosts to enable AVX2/FMA kernels. Out-of-source builds (`-B build_release`) leave the source tree untouched; a full build takes ~30–60 s across 4 cores.

**Windows (PowerShell, MinGW-w64):**
```powershell
cmake -S native -B build_release -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DNR_MIMO_NATIVE_SIMD=ON
cmake --build build_release --parallel 4
```

**Linux / macOS (Bash):**
```bash
cmake -S native -B build_release -DCMAKE_BUILD_TYPE=Release -DNR_MIMO_NATIVE_SIMD=ON
cmake --build build_release --parallel 4
```

This builds the primary uplink simulator executable:
- Windows: `build_release\nr_uplink_sim.exe`
- Linux/macOS: `build_release/nr_uplink_sim`

along with all supporting libraries (`nr_mimo`, `nr_mimo_simulation`, `nr_uplink`, `nr_tx`) and unit tests.

### 2.2 Run the Automated C++ Verification Suite

```powershell
ctest --test-dir build_release --output-on-failure
```

Expected output: **`100% tests passed, 0 tests failed out of 5`** (`native_mimo`, `native_mimo_advanced`, `native_dmrs_pilots`, `native_cdl`, and `coded_cdl_paired_slot`, in ~5–10 seconds).

Check CLI help to verify the binary runs cleanly:
```powershell
.\build_release\nr_uplink_sim.exe --help
```

---

## 3. Running Simple Evaluations (Seconds to Minutes)

All examples below use Windows PowerShell syntax (`.\build_release\nr_uplink_sim.exe`). On Linux/macOS, replace `.\build_release\nr_uplink_sim.exe` with `./build_release/nr_uplink_sim` and line-continuation backticks `` ` `` with `\`.

### Example 3.1 — Quick Single-Point Smoke Test (`4x3 CDL-C`, 16-QAM, 100 Slots, ~2 seconds)

Compares linear `LMMSE`, message-passing `EP` and `SVD-OAMP` (`OAMP`), subspace `SUMIS`, parallel QR trees (`K-best`, `LFSD`, `FlexCore`), and the exhaustive `Exact APP` ceiling on identical slots with zero-prior DM-RS channel estimation and calibrated 3GPP QC-LDPC (`NMS 0.75`):

```powershell
New-Item -ItemType Directory -Force -Path runs\quick_4x3 | Out-Null

.\build_release\nr_uplink_sim.exe `
  --radio mu1_fixture --channel cdl_c `
  --estimator nonparametric_eb --noise estimated --csi estimated `
  --ray-power equalized --snr-reference received --channel-backend tiled `
  --antennas 4 --users 3 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
  --snr-db 12 --slots 100 --seed 19047623 --threads 4 `
  --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
  --tb-acceptance crc_only --ep-variance-floor 0.01 --ep-iterations 6 --oamp-iterations 6 `
  --kbest-list 32 --flexcore-paths 128 --fsd-full-levels 2 --sumis-subspace 3 --search-clip 8 `
  --transport-only `
  --methods "LMMSE,OAMP,EP,SUMIS,K-best,LFSD,FlexCore,Exact APP" `
  --output runs\quick_4x3\snr_12dB.json
```

**Inspecting the JSON output** (save as `inspect_result.py` and run `python inspect_result.py`, or run directly):
```python
import json
from pathlib import Path

doc = json.loads(Path("runs/quick_4x3/snr_12dB.json").read_text(encoding="utf-8"))
print(f"Channel: {doc['channel']} {doc['bs_antennas']}x{doc['users']} @ {doc['unit_symbol_noise_snr_db']} dB, slots={doc['frames']}")
for m in doc["methods"]:
    pooled_bler = m["failed_blocks"] / m["user_blocks"]
    by_mcs = {}
    for u in m["per_user"]:
        by_mcs.setdefault(u["mcs"], [0, 0])
        by_mcs[u["mcs"]][0] += u["failed_blocks"]
        by_mcs[u["mcs"]][1] += doc["frames"]
    per_mcs = {k: f"{100 * v[0] / v[1]:.1f}%" for k, v in sorted(by_mcs.items())}
    print(f"  {m['name']:12s}  pooled_BLER={100 * pooled_bler:5.1f}%  per_MCS={per_mcs}")
```

### Example 3.2 — Medium Array (`16x8 CDL-C` or Rician LOS `CDL-D`) with Per-User CSV and Channel Conditioning Audit

Adds `--user-records` (one row per slot and UE for bootstrap CIs or tercile/quintile stratification) and `--condition-records` (exact per-slot $\kappa(\mathbf{H}^H\mathbf{H})$ in dB across all 24 grant tones):

```powershell
New-Item -ItemType Directory -Force -Path runs\quick_16x8 | Out-Null

.\build_release\nr_uplink_sim.exe `
  --radio mu1_fixture --channel cdl_d `
  --estimator nonparametric_eb --noise estimated --csi estimated `
  --ray-power equalized --snr-reference received --channel-backend tiled `
  --antennas 16 --users 8 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
  --snr-db 14 --slots 200 --seed 19047623 --threads 4 `
  --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
  --tb-acceptance crc_only --ep-variance-floor 0.01 --ep-iterations 6 --oamp-iterations 6 `
  --kbest-list 32 --flexcore-paths 128 --fsd-full-levels 2 --search-clip 8 `
  --transport-only `
  --methods "LMMSE,OAMP,EP,K-best,LFSD,FlexCore" `
  --user-records runs\quick_16x8\users_14dB.csv `
  --condition-records runs\quick_16x8\kappa_14dB.csv `
  --output runs\quick_16x8\snr_14dB.json
```

> **Fast channel-only conditioning audit:** Add `--channel-only` alongside `--condition-records kappa.csv` to stop each slot right after channel synthesis and power normalization (skipping estimation, detection, and LDPC decoding).

### Example 3.3 — Small SNR Waterfall Sweep in PowerShell (`16x8 CDL-C`, 200 Slots/Step, ~1 minute)

Sweep `SNR = 4, 6, 8, 10, 12, 14 dB` and print the $10\%$-BLER crossing table:

```powershell
New-Item -ItemType Directory -Force -Path runs\sweep_16x8 | Out-Null

foreach ($snr in 4, 6, 8, 10, 12, 14) {
  .\build_release\nr_uplink_sim.exe `
    --radio mu1_fixture --channel cdl_c `
    --estimator nonparametric_eb --noise estimated --csi estimated `
    --ray-power equalized --snr-reference received --channel-backend tiled `
    --antennas 16 --users 8 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
    --snr-db $snr --slots 200 --seed 19047623 --threads 4 `
    --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
    --tb-acceptance crc_only --ep-variance-floor 0.01 --ep-iterations 6 `
    --kbest-list 32 --flexcore-paths 128 --fsd-full-levels 2 --search-clip 8 `
    --transport-only --methods "LMMSE,EP,K-best,FlexCore" `
    --output "runs\sweep_16x8\snr_${snr}dB.json"
}
```

### Example 3.3B — Driving the Simulator and Plotting a Custom BLER Curve from Python

To sweep custom array sizes, modulations, or SNR grids programmatically from Python, save the snippet below as `custom_sweep.py` in `<PROJECT_ROOT>` and run `python custom_sweep.py`:

```python
"""Minimal example: call the compiled C++ simulator from Python and plot a BLER curve."""
import json
import subprocess
from pathlib import Path
import matplotlib.pyplot as plt

EXE = Path("build_release/nr_uplink_sim.exe")  # Linux/macOS: Path("build_release/nr_uplink_sim")
OUT_DIR = Path("runs/custom_sweep")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNRS = [4, 6, 8, 10, 12, 14]
METHODS = ["LMMSE", "EP", "K-best", "FlexCore"]
bler = {m: [] for m in METHODS}

for snr in SNRS:
    out_json = OUT_DIR / f"snr_{snr}dB.json"
    subprocess.run([
        str(EXE),
        "--radio", "mu1_fixture", "--channel", "cdl_c",
        "--estimator", "nonparametric_eb", "--noise", "estimated", "--csi", "estimated",
        "--ray-power", "equalized", "--snr-reference", "received", "--channel-backend", "tiled",
        "--antennas", "16", "--users", "8", "--prbs", "2",
        "--mcs-table", "1", "--mcs-cycle", "10,13,16",
        "--snr-db", str(snr), "--slots", "200", "--seed", "19047623", "--threads", "4",
        "--ldpc-rule", "nms", "--min-sum-factor", "0.75", "--decoder-iterations", "10", "--decoder-early-stop",
        "--tb-acceptance", "crc_only", "--ep-variance-floor", "0.01", "--ep-iterations", "6",
        "--kbest-list", "32", "--flexcore-paths", "128", "--search-clip", "8", "--transport-only",
        "--methods", ",".join(METHODS),
        "--output", str(out_json),
    ], check=True)
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    for entry in doc["methods"]:
        # Pool users assigned to MCS 13 (middle 16-QAM code rate)
        mcs13 = [u for u in entry["per_user"] if u["mcs"] == 13]
        fail = sum(u["failed_blocks"] for u in mcs13)
        tot = len(mcs13) * doc["frames"]
        bler[entry["name"]].append(fail / tot)

for name, curve in bler.items():
    plt.semilogy(SNRS, [max(v, 1e-4) for v in curve], marker="o", label=name)
plt.axhline(0.1, color="gray", linestyle=":")
plt.xlabel("Per-RE SNR [dB]"); plt.ylabel("Coded BLER (MCS 13)")
plt.title("16x8 3GPP CDL-C, 16-QAM, Zero-Prior Estimated CSI")
plt.grid(True, which="both"); plt.legend(); plt.tight_layout()
plt.savefig(OUT_DIR / "custom_bler.png", dpi=200)
print(f"Saved plot to {OUT_DIR / 'custom_bler.png'}")
```

### Example 3.4 — Multi-Cell Co-Channel Interference, Complex Shrinkage, and Coherent Pilot Reuse (`64x16`)

**A. Uncoordinated interference ($J = 2$ external directional interferers at $0$~dB, in-band guard noise sensing, real vs. complex OAS shrinkage):**
```powershell
New-Item -ItemType Directory -Force -Path runs\intf_64x16 | Out-Null

# 1. Compare linear covariance front ends (real vs. complex shrinkage weights)
foreach ($mom in "real", "complex") {
  .\build_release\nr_uplink_sim.exe `
    --radio mu1_fixture --channel cdl_c `
    --estimator nonparametric_eb --noise guard_interfered --csi estimated `
    --ray-power equalized --snr-reference received --channel-backend tiled `
    --antennas 64 --users 16 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
    --snr-db 6 --slots 200 --seed 19047623 --threads 4 `
    --external-interferers 2 --interferer-power-db 0 --interferer-pilot-mode random `
    --shrinkage-moments $mom --prewhiten none `
    --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
    --tb-acceptance crc_only --transport-only `
    --methods "LMMSE,MMSE-IRC (OAS),MMSE-IRC (OAS+MSE),MMSE-IRC (DD-Data+MSE)" `
    --output "runs\intf_64x16\linear_${mom}_6dB.json"
}

# 2. Run nonlinear detectors unchanged behind universal OAS+MSE Cholesky pre-whitening
.\build_release\nr_uplink_sim.exe `
  --radio mu1_fixture --channel cdl_c `
  --estimator nonparametric_eb --noise guard_interfered --csi estimated `
  --ray-power equalized --snr-reference received --channel-backend tiled `
  --antennas 64 --users 16 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
  --snr-db 6 --slots 200 --seed 19047623 --threads 4 `
  --external-interferers 2 --interferer-power-db 0 --interferer-pilot-mode random `
  --shrinkage-moments complex --prewhiten oas_mse `
  --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
  --tb-acceptance crc_only --ep-variance-floor 0.01 --ep-iterations 6 --oamp-iterations 6 `
  --kbest-list 32 --flexcore-paths 128 --fsd-full-levels 2 --search-clip 8 --transport-only `
  --methods "LMMSE,OAMP,EP,K-best,FlexCore" `
  --output runs\intf_64x16\prew_oas_mse_6dB.json
```

**B. Coherent DM-RS pilot reuse ($J = 2$ interferers at $-4.5$~dB reusing ports $0$ and $1$, recovered via two-pass `DD-Data+MSE`):**
```powershell
.\build_release\nr_uplink_sim.exe `
  --radio mu1_fixture --channel cdl_c `
  --estimator nonparametric_eb --noise estimated --csi estimated `
  --ray-power equalized --snr-reference received --channel-backend tiled `
  --antennas 64 --users 16 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
  --snr-db 8 --slots 200 --seed 19047623 --threads 4 `
  --external-interferers 2 --interferer-power-db -4.5 --interferer-pilot-mode coherent `
  --shrinkage-moments complex --prewhiten dd_oas_mse `
  --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
  --tb-acceptance crc_only --ep-variance-floor 0.01 --ep-iterations 6 --oamp-iterations 6 `
  --kbest-list 32 --flexcore-paths 128 --search-clip 8 --transport-only `
  --methods "LMMSE,OAMP,EP,FlexCore" `
  --output runs\intf_64x16\coherent_dd_8dB.json
```

### Example 3.5 — Reduced-Precision Hardware Datapath Check (`FP64` vs. `FP16-SRAM+INT8` vs. `BF16` vs. `FP16 Pure`)

```powershell
New-Item -ItemType Directory -Force -Path runs\precision_16x8 | Out-Null

foreach ($prec in "fp64", "fp32", "fp16_mixed", "bf16", "fp16_pure") {
  .\build_release\nr_uplink_sim.exe `
    --radio mu1_fixture --channel cdl_d `
    --estimator nonparametric_eb --noise estimated --csi estimated `
    --ray-power equalized --snr-reference received --channel-backend tiled `
    --antennas 16 --users 8 --prbs 2 --mcs-table 1 --mcs-cycle 10,13,16 `
    --snr-db 14 --slots 200 --seed 26112197 --threads 4 `
    --detector-precision $prec `
    --ldpc-rule nms --min-sum-factor 0.75 --decoder-iterations 10 --decoder-early-stop `
    --tb-acceptance crc_only --ep-variance-floor 0.01 --ep-iterations 6 --oamp-iterations 6 `
    --kbest-list 32 --flexcore-paths 128 --fsd-full-levels 2 --search-clip 8 --transport-only `
    --methods "LMMSE,OAMP,EP,K-best,LFSD,FlexCore" `
    --output "runs\precision_16x8\${prec}_14dB.json"
}
```

### Example 3.6 — Fast Bundled Diagnostic Sweep (`64x16` i.i.d. vs. `CDL-C` & Krylov $T$-Sweep, ~3–5 minutes)

```powershell
python -I scripts/analysis/run_diagnostic_sweeps.py `
  --exe build_release/nr_uplink_sim.exe
```

---

## 4. Running Elaborated Multi-Stage Evaluation Campaigns

All elaborated Python campaign drivers are **resumable and atomic**: each completed SNR point writes to a temporary file and renames on completion, so interrupted runs resume cleanly without recomputing finished JSONs.

> **Executable path convention:** All drivers look for the simulator in `build_release/`, then `build_zenodo/`, then `build/`. Set the `NR_UPLINK_SIM_EXE` environment variable to use another binary; `run_uplink_mmse_irc_study.py`, `run_uplink_channel_condition.py`, `run_uplink_complex_shrinkage_study.py`, `run_precision_sensitivity.py`, and `run_diagnostic_sweeps.py` also accept `--exe`.

> **Data not in this repository:** The raw campaign records (`matlab/results/`) and the DeepMIMO ray bank (`path_bank.bin`) are not included. DeepMIMO runs need the ray bank; without it the full suite, the MMSE-IRC study and the K-best ordering ablation skip their DeepMIMO rows with a warning. The full suite copies its perfect-CSI and i.i.d. controls from first-release records and notes when they are absent. The channel-conditioning audit, the paired shrinkage study, and the builders in Section 5 read campaign records, so run the corresponding campaigns first.

### 4.1 Campaign Driver Inventory

| Study / Monograph Section | Driver Script | Output Folder | Typical Runtime (8-core CPU) |
| :--- | :--- | :--- | :--- |
| **Full Zero-Prior Single-Cell Suite** (Stages A–D, Additions, DeepMIMO, Phase 1; §§8.2–8.6, 8.8) | `scripts/campaigns/run_uplink_full_npeb.py` | `matlab/results/nr_uplink_phase2_*_2026-11-29_npeb/` | Multi-hour (run per step with `--only`) |
| **Multi-Cell Interference & Pilot Reuse** (Campaign B: `N1–N6`, `E1–E3`, PreW; §8.10) | `scripts/campaigns/run_uplink_mmse_irc_study.py` | `matlab/results/nr_uplink_phase2_interference_2026-12-07_npeb/` | ~1–2 hours |
| **Complex-Valued Shrinkage Weights** (Paired real vs. complex OAS/RBLW; §8.10.3) | `scripts/campaigns/run_uplink_complex_shrinkage_study.py` | `matlab/results/nr_uplink_complex_shrinkage_2026-12-11_npeb/` | ~1 hour |
| **Channel Conditioning Audit** (39 scenarios $\kappa(\mathbf{H}^H\mathbf{H})$ + tercile/quintile join; §8.7) | `scripts/campaigns/run_uplink_channel_condition.py` | `matlab/results/nr_uplink_channel_condition_2026-12-12/` | ~5 min (`records`) + ~25 min (`summary`) |
| **Reduced-Precision Silicon Sweep** (`FP64/FP32/FP16-SRAM+INT8/BF16/FP16-pure`; §7.5) | `scripts/analysis/run_precision_sensitivity.py` | `results/data/detector_precision_sensitivity.json` | ~15–25 min (`--slots 400`) |
| **DeepMIMO Known-PDP Control** (Bounded paired control; §8.8.2) | `scripts/campaigns/run_uplink_deepmimo_known_pdp.py` | `matlab/results/nr_uplink_phase2_deepmimo_2026-11-30_known_pdp/` | ~20–30 min |
| **Exact CDL Delay-Prior Check** (zero prior vs. pooled vs. exact profile; §8.8.2) | `scripts/analysis/run_exact_cdl_prior_check.py` | `results/data/exact_cdl_prior_check.json` | ~1.5–2 hours |
| **K-best Column-Order Ablation** (natural vs. SQRD order; §8.9.1) | `scripts/campaigns/run_uplink_kbest_ordering.py` | `results/data/kbest_ordering.json` | ~1 hour |
| **First-Release Known-PDP Campaigns** (Paired reference for the estimator-loss table; §8.8.2) | `scripts/campaigns/run_uplink_phase2*.py` | `matlab/results/nr_uplink_phase2_*` | Multi-hour |

### 4.2 Running Individual Elaborated Campaigns

Keep `--workers * --threads <= physical_cores` (e.g., `--workers 2 --threads 4` on an 8-core machine) to avoid RAM spikes and thread oversubscription.

1. **Zero-prior single-cell campaigns (full or stage-by-stage):**
   ```powershell
   # Full zero-prior campaign (the DeepMIMO stage needs the ray bank)
   python -I scripts/campaigns/run_uplink_full_npeb.py --workers 2 --threads 4

   # Or run one step: deepmimo, phase1, stage-a, stage-c, stage-d, stage-b (after a and c) or additions (after c and d):
   python -I scripts/campaigns/run_uplink_full_npeb.py --only phase1 --workers 2 --threads 4
   ```

2. **Multi-cell interference and coherent pilot contamination (Campaign B):**
   ```powershell
   python -I scripts/campaigns/run_uplink_mmse_irc_study.py --workers 2 --threads 4
   ```

3. **Paired complex-valued vs. real-valued shrinkage study (Section 8.10.3):**
   ```powershell
   foreach ($phase in "regression", "linear", "detectors", "dd_detectors", "psd_fix", "summary") {
     python -I scripts/campaigns/run_uplink_complex_shrinkage_study.py $phase `
       --exe build_release/nr_uplink_sim.exe --workers 2 --threads 4
   }
   ```
   > The `regression` phase first verifies that default `--shrinkage-moments real` reproduces stored Campaign B failure counts bit-exactly before launching the complex-weight arms.

4. **Channel condition-number audit and BLER-by-conditioning stratification (Section 8.7):**
   ```powershell
   python -I scripts/campaigns/run_uplink_channel_condition.py records --exe build_release/nr_uplink_sim.exe --threads 4
   python -I scripts/campaigns/run_uplink_channel_condition.py summary
   ```

5. **Reduced-precision hardware datapath sweep (Section 7.5):**
   ```powershell
   python -I scripts/analysis/run_precision_sensitivity.py `
     --exe build_release/nr_uplink_sim.exe --slots 400 --threads 8
   ```

---

## 5. Regenerating VLSI Models, Bootstrap CIs, Figures, Tables, and PDF Monograph

Once the campaign result folders exist under `matlab/results/`, run the asset builders in the **exact order below**.

> **Important ordering rule:** `build_zenodo_assets.py` stages and atomically replaces `results/figures/` and `results/data/tables/`. Therefore, `run_precision_sensitivity.py`, `build_complex_shrinkage_table.py`, and `build_channel_condition_assets.py` **must run after** `build_zenodo_assets.py` so their tables and figures remain in place.

```powershell
# 1. Analytic VLSI CMAC, SRAM, latency, and FR1-100M slot-load tables
python -I scripts/analysis/compute_vlsi_cmacs.py

# 2. Core monograph figures (16 PDF+PNG) and tables (15 .tex), plus curve_sources.json & report_audit.json
python -I scripts/analysis/build_zenodo_assets.py

# 3. Parametric bootstrap 95% confidence intervals across all 457 bracketed crossings
python -I scripts/analysis/compute_crossing_cis.py

# 4. Reduced-precision sensitivity table (reuses cached JSONs automatically if present)
python -I scripts/analysis/run_precision_sensitivity.py --slots 400 --threads 8

# 5. Real- vs. complex-valued shrinkage comparison table
python -I scripts/analysis/build_complex_shrinkage_table.py

# 6. Channel conditioning tables (tab_channel_condition.tex, tab_condition_terciles.tex) and figures
python -I scripts/analysis/build_channel_condition_assets.py

# Optional: exact paired slot bootstrap (needs the Stage C/D per-UE records)
python -I scripts/analysis/paired_slot_bootstrap.py

# Optional: zero-prior vs. pooled vs. exact CDL delay profile (runs the simulator; finished points are reused)
python -I scripts/analysis/run_exact_cdl_prior_check.py --workers 2 --threads 4

# 7. Compile the LaTeX monograph (when `report/` is present) (3 passes resolve TOC, cross-references, and citations)
Push-Location report
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
Pop-Location
```

The compiled monograph is written to `report/report.pdf` (0 Overfull boxes, 0 warnings).

---

## 6. Complete Simulator CLI Reference

Key options accepted by `nr_uplink_sim`. The values shown for detector knobs, estimator and channel are the **study settings**, which the campaign drivers pass explicitly. The binary's own defaults differ for: `--kbest-list 16`, `--flexcore-paths 64`, `--fsd-full-levels 1`, `--sphere-node-budget 128`, `--ep-variance-floor 0`, `--estimator iid_lmmse`, `--channel iid`, `--snr-db -12`, `--methods LMMSE,EP,Reliability partition`. Run `nr_uplink_sim --help` for the full list.

| Category | Flag | Values / Default | Description |
| :--- | :--- | :--- | :--- |
| **Array & Grant** | `--antennas`, `--users`, `--prbs`, `--first-prb` | ints (e.g., `64`, `16`, `2`, `10`) | Digital BS chains $M$, active UEs $U$, allocated PRBs ($F = 12 N_{\mathrm{PRB}}$), starting PRB |
| | `--radio` | `mu1_fixture`, `fr1_100`, `fr2_200_60`, `fr2_200_120`, `fr2_400` | Carrier bandwidth and numerology profile |
| | `--dmrs-symbols` | `auto\|2\|4\|8` | Type-1 DM-RS symbols ($8 S_{\mathrm{p}}$ orthogonal ports; `auto` selects `2` for $U \le 16$, `4` for $U \le 32$, `8` for $U \le 64$) |
| | `--mcs-table`, `--mcs-cycle` | `1\|2`; comma-separated MCSs | 3GPP TS 38.214 table (`1`: up to 64-QAM, `2`: up to 256-QAM) and cyclic per-UE MCS assignment |
| **Propagation & SNR** | `--channel` | `iid`, `cdl_a`, `cdl_c`, `cdl_d`, `uma_nlos`, `deepmimo_los`, `deepmimo_nlos` | Physical propagation environment |
| | `--channel-backend` | `direct\|tiled\|auto` | Exact ray sum or Taylor-tiled UPA synthesis (`< 10^{-15}` relative error, faster at large $M$) |
| | `--snr-db`, `--snr-reference`, `--ray-power` | float; `received\|average`; `equalized\|common` | Per-RE per-antenna SNR, per-slot vs. ensemble normalization, ray-power normalization |
| | `--ray-bank` | path to `path_bank.bin` | Required for `deepmimo_los` / `deepmimo_nlos` |
| **Front-End Estimation** | `--csi`, `--estimator` | `estimated\|perfect`; `nonparametric_eb`, `frequency_lmmse`, `cuphy_delay_sinc`, `uniform_cp`, `ls_linear`, `iid_lmmse` | Oracle vs. pilot-only channel estimation (`nonparametric_eb` is the monograph's zero-prior default) |
| | `--noise` | `estimated`, `perfect`, `unused_dmrs`, `guard_interfered`, `dmrs_residual` | Scalar noise variance source (use `unused_dmrs` or `guard_interfered` under in-band interference) |
| **Interference & Pre-Whitening** | `--external-interferers`, `--interferer-power-db` | int (default `0`); float [dB] | Number $J$ and per-interferer power of co-channel directional interferers |
| | `--interferer-pilot-mode` | `random\|coherent` | Uncoordinated collision (`random`) vs. reused Type-1 DM-RS ports (`coherent`) |
| | `--prewhiten` | `none`, `diag_dmrs`, `unshrunk`, `rblw`, `oas`, `rblw_mse`, `oas_mse`, `sigcov_oas[_mse]`, `dd_oas[_mse]`, `subspace_oas[_mse]` | Universal per-PRB Cholesky spatial pre-whitener ahead of all detectors |
| | `--shrinkage-moments` | `real\|complex` (default `real`) | Real-Gaussian (Chen et al. 2010) vs. circularly symmetric complex Wishart RBLW/OAS weights |
| **Detectors & Knobs** | `--methods` | Comma-separated list | Any subset of `LMMSE`, `CG-LMMSE`, `GS-LMMSE`, `MMSE-IRC (RBLW/OAS/OAS+MSE/DD-Data+MSE/...)`, `OAMP`, `AMP`, `EP`, `SUMIS`, `STS-SD`, `LFSD`, `FlexCore`, `K-best`, `Exact APP` |
| | `--ep-iterations`, `--ep-variance-floor`, `--oamp-iterations`, `--linear-iterations` | `6`, `0.01`, `6`, `3` (or `8`) | Message-passing and Krylov/GS iteration budgets and cavity variance floor |
| | `--kbest-list`, `--flexcore-paths`, `--fsd-full-levels`, `--sphere-node-budget`, `--search-clip`, `--tree-llr` | `32`, `128`, `2` (`1` for $\ge$64Q), `256`, `8`, `maxlog\|logsumexp\|maxstar_lut` | QR tree search widths, counter-hypothesis LLR clip, and soft-list marginalization rule |
| | `--kbest-ordering` | `natural\|sqrd` (default `sqrd`) | K-best column order; `sqrd` sorts columns as `STS-SD` and `FlexCore` do and is used in every campaign, `natural` serves the ordering ablation |
| | `--cdl-prior` | `pooled\|exact` (default `pooled`) | Profile given to `frequency_lmmse` on CDL channels: equal LOS/NLOS mixture, or the exact generating table (control experiment) |
| | `--detector-precision` | `fp64\|fp32\|fp16_mixed\|bf16\|fp16_pure` | Emulated hardware numerical precision regime (Section 7.5); reduced modes are rejected for `SUMIS`, `CG-/GS-LMMSE` and `AMP`, and for `K-best` with `--kbest-ordering natural` |
| **LDPC Decoding** | `--ldpc-rule`, `--min-sum-factor`, `--min-sum-offset`, `--decoder-iterations`, `--decoder-early-stop`, `--tb-acceptance` | `nms`, `0.75`, `0.5`, `10`, flag, `crc_only\|crc_and_parity` | 3GPP TS 38.212 row-layered QC-LDPC decoder configuration |
| **Execution & Logs** | `--slots`, `--first-block`, `--seed`, `--threads`, `--transport-only` | ints; flag | Monte Carlo length, sharding offset, SplitMix64 seed, worker threads, skip uncoded branch |
| | `--output`, `--user-records`, `--records`, `--condition-records`, `--channel-only` | file paths; flag | Summary JSON, per-UE CSV, per-slot CSV, per-slot $\kappa(\mathbf{H}^H\mathbf{H})$ CSV, and channel-only mode |

---

## 7. Troubleshooting and Performance Tuning

- **`'g++'` or `'cmake'` is not recognized (Windows):** After installing via `winget`, close and reopen PowerShell. If it is still not found, locate `g++.exe` (typically `C:\mingw64\bin` or `%LOCALAPPDATA%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs...\mingw64\bin`) and add it to the current terminal session:
  ```powershell
  $env:PATH = "C:\mingw64\bin;C:\Program Files\CMake\bin;" + $env:PATH
  ```
- **CMake fails with `CMAKE_CXX_COMPILER not set` or Visual Studio generator error (Windows):** Always pass `-G "MinGW Makefiles"` when using MinGW-w64 `g++`. If you previously ran `cmake` without `-G` and got an error, delete the partial `build_release` folder (`Remove-Item -Recurse -Force build_release`) and re-run the exact `cmake -S native -B build_release -G "MinGW Makefiles" ...` command.
- **Simulations feel unusually slow:** Make sure you configured CMake with `-DCMAKE_BUILD_TYPE=Release` (not Debug) and `-DNR_MIMO_NATIVE_SIMD=ON`, and pass `--channel-backend tiled` on `cdl_*` / `uma_nlos` channels plus `--transport-only` when you do not need uncoded BER.
- **Memory and CPU budgeting:** Large arrays (`256x48`) with `EP` or `SUMIS` allocate per-thread scratch buffers. On an 8-core / 16 GB laptop, prefer `--workers 2 --threads 4` (or `--workers 1 --threads 4` for `256x48`) instead of launching many concurrent Python workers.
- **Bit-exact reproducibility across runs:** Passing identical `--seed`, `--first-block`, `--slots`, and `--methods` produces deterministic slot draws via SplitMix64 stream separation regardless of `--threads` count (multi-threaded workers reduce into totals in deterministic slot order).
- **Windows encoding:** Run the scripts with `python -I` (isolated mode) as shown. The result files are plain ASCII JSON/CSV; if you add non-ASCII text to them, start Python with `-X utf8`, because some older campaign drivers use the system default encoding.
- **LaTeX package auto-install (Windows MiKTeX):** If `pdflatex` pauses on the first build to install `booktabs`, `tikz`, `rotating`, `placeins`, or `enumitem`, enable *"Always install missing packages on-the-fly"* in the MiKTeX Console before running in `-interaction=nonstopmode`.
