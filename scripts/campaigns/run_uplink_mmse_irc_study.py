"""Paired 1,000-slot evaluation of spatial covariance estimators, MMSE-IRC, and co-channel pilot contamination.

Executes two non-overwriting, resumable 5G NR PUSCH multi-user MIMO campaigns
using the standalone C++17 engine (`isac_nr_uplink_sim.exe`) under the exact
Stage C / Stage D / DeepMIMO protocol (`seed = 19047623`, zero-prior
`--estimator nonparametric_eb`, `--snr-reference received`, `NMS 0.75`):

1. **Campaign A (`matlab/results/nr_uplink_phase2_mmse_irc_2026-12-07_npeb/`)**:
   Paired single-cell sweeps (`1,000` slots on 3GPP `cdl_a`, `cdl_c`, `cdl_d`,
   `uma_nlos`; `960` slots across the 48 held-out `asu_campus_3p5` groups on
   `deepmimo_los` and `deepmimo_nlos`) across all 17 `(channel, M, U, qm)`
   configurations covering the 18 representative Pareto scenarios for:
   `LMMSE`, `Diag-MMSE (DMRS)`, `MMSE-IRC (RBLW)`, `MMSE-IRC (OAS)`, and
   `MMSE-IRC (OAS+MSE)`, plus a paired 1,000-slot ablation of fixed-regularizer
   delay-sinc MMSE (`--estimator cuphy_delay_sinc`, `N0 = 1e-3`) on `16x8` and
   `64x16` `cdl_c`. Verifies bit-exact `LMMSE` failure-count parity against the
   preserved `*_2026-11-29_npeb` records on every overlapping SNR point.

2. **Campaign B (`matlab/results/nr_uplink_phase2_interference_2026-12-07_npeb/`)**:
   Paired 1,000-slot co-channel directional interference, coherent pilot
   contamination, and spatial-covariance evaluation across:
   - `16x8` `cdl_c` 16-QAM (`2` uncoordinated external interferers at `-3 dB/UE`, `0 dB` SIR),
   - `64x16` `cdl_c` 16-QAM (`2` uncoordinated external interferers at `0 dB/UE`, `-3 dB` SIR, `T_p = 24 < M = 64`),
   - `64x16` `cdl_c` 16-QAM (`2` coherent pilot-contaminating external UEs reusing intra-cell Type-1 DM-RS ports 0 and 1 at `-4.5 dB/UE`),
   comparing quiet-guard noise, in-band scalar noise, per-antenna DM-RS diagonal
   noise, unshrunk `MMSE-IRC`, baseline DM-RS `RBLW`/`OAS` and `OAS+MSE`,
   signal-covariance subtraction (`SigCov-Sub+MSE`), blind signal-subspace
   projection (`Subspace-Ryy+MSE`), two-pass variance-corrected decision-directed
   data-residual shrinkage (`DD-Data+MSE`), and all 11 MIMO detectors behind
   universal Cholesky spatial pre-whitening.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage_a_mod  # noqa: E402
import run_uplink_phase2_stageC as stage_c_mod  # noqa: E402

ROOT = stage_a_mod.ROOT
DEFAULT_EXE = ROOT / "tmp" / "build_mmse_irc_2026-12-07" / "isac_nr_uplink_sim.exe"
RAY_BANK = ROOT / "matlab" / "results" / "nr_realistic_array_2026-11-21" / "path_bank.bin"
RESULTS = ROOT / "matlab" / "results"

STAGE_C_REF = RESULTS / "nr_uplink_phase2_stageC_2026-11-29_npeb"
STAGE_D_REF = RESULTS / "nr_uplink_phase2_stageD_2026-11-29_npeb"
DEEPMIMO_REF = RESULTS / "nr_uplink_phase2_deepmimo_2026-11-29_npeb"

OUT_IRC = RESULTS / "nr_uplink_phase2_mmse_irc_2026-12-07_npeb"
OUT_INTF = RESULTS / "nr_uplink_phase2_interference_2026-12-07_npeb"

# All 17 distinct configurations covering the 18 Pareto synthesis scenarios:
# (channel, M, U, qm, target_mcs_list, initial_snrs)
SINGLE_CELL_SPECS: list[tuple[str, int, int, int, list[int], list[int]]] = [
    ("cdl_c", 4, 3, 4, [13], list(range(15, 23))),
    ("cdl_a", 16, 8, 4, [13], list(range(0, 6))),
    ("cdl_c", 16, 8, 4, [13], list(range(11, 18))),
    ("cdl_d", 16, 8, 4, [13], list(range(19, 26))),
    ("cdl_c", 64, 16, 4, [10, 16], [-3, -2, -1, 0, 1, 4, 5, 6, 7, 8]),
    ("cdl_c", 64, 16, 6, [20], list(range(7, 13))),
    ("cdl_d", 64, 16, 6, [20], list(range(16, 23))),
    ("uma_nlos", 64, 16, 2, [6], list(range(-6, 1))),
    ("deepmimo_los", 64, 16, 4, [13], list(range(19, 26))),
    ("deepmimo_nlos", 64, 16, 4, [13], [28, 30, 32, 33, 36, 40]),
    ("deepmimo_nlos", 256, 16, 4, [13], list(range(5, 11))),
    ("cdl_c", 256, 24, 6, [20], list(range(-6, 0))),
    ("cdl_d", 256, 24, 4, [16], list(range(-1, 5))),
    ("uma_nlos", 256, 24, 4, [13], list(range(-10, -4))),
    ("cdl_c", 256, 48, 4, [16], list(range(-4, 2))),
    ("cdl_c", 16, 16, 2, [6], list(range(25, 32))),
    ("deepmimo_los", 16, 16, 2, [6], [28, 32, 34, 36]),
]

IRC_METHODS = [
    "LMMSE",
    "Diag-MMSE (DMRS)",
    "MMSE-IRC (RBLW)",
    "MMSE-IRC (OAS)",
    "MMSE-IRC (OAS+MSE)",
]

ALL_PREWHITENED_METHODS = [
    "LMMSE",
    "CG-LMMSE",
    "GS-LMMSE",
    "AMP",
    "OAMP",
    "EP",
    "SUMIS",
    "STS-SD",
    "K-best",
    "LFSD",
    "FlexCore",
]


def run_atomic_sim(label: str, out_json: Path, cmd: list[str]) -> float:
    """Execute `isac_nr_uplink_sim.exe` atomically unless `out_json` exists."""
    if out_json.exists():
        try:
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            if "methods" in doc and "frames" in doc:
                return 0.0
        except Exception:
            out_json.unlink(missing_ok=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".tmp.json")
    tmp_json.unlink(missing_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run([*cmd, "--output", str(tmp_json)], cwd=ROOT, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tmp_json.unlink(missing_ok=True)
        raise RuntimeError(f"{label} failed ({proc.returncode}): {proc.stderr.strip()[-1500:]}")
    tmp_json.replace(out_json)
    print(f"[{datetime.now():%H:%M:%S}] {label} -> {dt:.2f}s", flush=True)
    return dt


def build_single_cell_cmd(
    exe: Path,
    channel: str,
    M: int,
    U: int,
    qm: int,
    snr: int,
    methods: list[str],
    threads: int,
    estimator: str = "nonparametric_eb",
) -> list[str]:
    """Construct exact Stage C / Stage D / DeepMIMO simulator command."""
    table, cycle, _ = stage_c_mod.MODULATIONS[qm]
    is_dm = channel.startswith("deepmimo_")
    slots = 960 if is_dm else 1000
    cmd = [
        str(exe), "--radio", "mu1_fixture", "--channel", channel,
        "--estimator", estimator, "--noise", "estimated", "--csi", "estimated",
        "--ray-power", "equalized", "--snr-reference", "received",
        "--normal-priority", "--seed", stage_c_mod.SEED,
        "--tb-acceptance", "crc_only", "--ldpc-rule", "nms",
        "--min-sum-factor", "0.75", "--decoder-early-stop",
        "--ep-variance-floor", "0.01", "--transport-only",
        "--threads", str(threads), "--mcs-table", str(table),
        "--mcs-cycle", cycle, "--antennas", str(M), "--users", str(U),
        "--snr-db", str(snr), "--slots", str(slots),
        "--methods", ",".join(methods), *stage_c_mod.KNOBS,
        "--fsd-full-levels", str(stage_c_mod.lfsd_levels(qm)),
    ]
    if is_dm:
        cmd.extend(["--ray-bank", str(RAY_BANK)])
    else:
        cmd.extend(["--channel-backend", "tiled"])
    return cmd


def load_folder_method_curves(folder: Path) -> dict[str, dict[int, dict[int, float]]]:
    """Return `method -> snr_db -> mcs -> bler` across all JSON files in `folder`."""
    out: dict[str, dict[int, dict[int, float]]] = {}
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        snr = int(round(float(doc["unit_symbol_noise_snr_db"])))
        frames = int(doc["frames"])
        for m in doc["methods"]:
            m_map = out.setdefault(m["name"], {})
            by_mcs: dict[int, list[int]] = {}
            for u in m["per_user"]:
                acc = by_mcs.setdefault(int(u["mcs"]), [0, 0])
                acc[0] += int(u["failed_blocks"])
                acc[1] += frames
            m_map[snr] = {k: v[0] / v[1] for k, v in by_mcs.items()}
    return out


def verify_lmmse_parity() -> dict:
    """Verify bit-exact `LMMSE` failure counts against preserved 2026-11-29 records."""
    checked = 0
    mismatches = []
    for ch, M, U, qm, _, _ in SINGLE_CELL_SPECS:
        new_folder = OUT_IRC / ch / f"{M}x{U}_q{qm}"
        ref_root = (
            DEEPMIMO_REF if ch.startswith("deepmimo_")
            else STAGE_D_REF if ch in ("cdl_a", "cdl_d")
            else STAGE_C_REF
        )
        ref_folder = ref_root / ch / f"{M}x{U}_q{qm}"
        if not new_folder.exists() or not ref_folder.exists():
            continue
        ref_by_snr: dict[int, tuple[int, int]] = {}
        for rp in ref_folder.glob("main*dB.json"):
            rdoc = json.loads(rp.read_text(encoding="utf-8"))
            rsnr = int(round(float(rdoc["unit_symbol_noise_snr_db"])))
            rlm = next((m for m in rdoc["methods"] if m["name"] == "LMMSE"), None)
            if rlm is not None:
                ref_by_snr[rsnr] = (int(rdoc["frames"]), int(rlm["failed_blocks"]))
        for np in sorted(new_folder.glob("main_*dB.json")):
            ndoc = json.loads(np.read_text(encoding="utf-8"))
            nsnr = int(round(float(ndoc["unit_symbol_noise_snr_db"])))
            nlm = next((m for m in ndoc["methods"] if m["name"] == "LMMSE"), None)
            if nlm is not None and nsnr in ref_by_snr:
                r_frames, r_fail = ref_by_snr[nsnr]
                if int(ndoc["frames"]) == r_frames:
                    checked += 1
                    if int(nlm["failed_blocks"]) != r_fail:
                        mismatches.append(
                            f"{ch} {M}x{U}_q{qm} {nsnr}dB: new={nlm['failed_blocks']} vs ref={r_fail}"
                        )
    if mismatches:
        raise RuntimeError("LMMSE parity mismatch:\n" + "\n".join(mismatches))
    print(f"Verified bit-exact LMMSE parity across {checked} overlapping main SNR records (0 mismatches).", flush=True)
    return {"checked_overlapping_main_records": checked, "mismatches": 0}


def run_campaign_a(exe: Path, workers: int, threads: int) -> None:
    """Run 18-scenario single-cell MMSE-IRC sweeps + open-side extensions + ChEst ablation."""
    OUT_IRC.mkdir(parents=True, exist_ok=True)

    # Pass 0 + up to 2 adaptive 1-dB extensions if RBLW/OAS need slightly higher SNR to bracket 10%
    for ext in range(3):
        jobs: list[tuple[str, Path, list[str]]] = []
        for ch, M, U, qm, target_mcs, init_snrs in SINGLE_CELL_SPECS:
            folder = OUT_IRC / ch / f"{M}x{U}_q{qm}"
            if ext == 0:
                snrs = init_snrs
            else:
                curves = load_folder_method_curves(folder)
                ext_set: set[int] = set()
                for det in ("MMSE-IRC (RBLW)", "MMSE-IRC (OAS)", "MMSE-IRC (OAS+MSE)"):
                    dc = curves.get(det, {})
                    if not dc:
                        continue
                    max_s, min_s = max(dc), min(dc)
                    for mcs in target_mcs:
                        pts = {s: dc[s][mcs] for s in sorted(dc) if mcs in dc[s]}
                        if not pts:
                            continue
                        if stage_a_mod.crossing(pts) is None:
                            # Extend high side if still dropping and below 36 dB, or low side if already <10%
                            if pts[min_s] < 0.10 and min_s > -26:
                                ext_set.add(min_s - 1)
                            elif pts[max_s] > 0.10 and max_s < 36 and not (ch == "uma_nlos" and M == 64 and max_s >= 6):
                                ext_set.add(max_s + 1)
                                ext_set.add(max_s + 2)
                snrs = sorted(s for s in ext_set if not (folder / f"main_{s}dB.json").exists())
            for snr in snrs:
                out = folder / f"main_{snr}dB.json"
                if not out.exists():
                    jobs.append((
                        f"irc_sc/{ch}/{M}x{U}_q{qm}/{snr}dB",
                        out,
                        build_single_cell_cmd(exe, ch, M, U, qm, snr, IRC_METHODS, threads),
                    ))
        if not jobs:
            if ext > 0:
                break
            continue
        # Run larger M first so workers stay balanced
        jobs.sort(key=lambda item: ("256x" not in item[0], item[0]))
        print(f"Campaign A pass {ext}: {len(jobs)} pending jobs", flush=True)
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in futures.as_completed([pool.submit(run_atomic_sim, l, o, c) for l, o, c in jobs]):
                fut.result()

    # Paired 1,000-slot cuPHY DelaySinc(N0=1e-3) ChEst ablation on 16x8 and 64x16 CDL-C 16-QAM
    abl_jobs: list[tuple[str, Path, list[str]]] = []
    for M, U, snrs in [(16, 8, list(range(8, 19))), (64, 16, list(range(-2, 9)))]:
        folder = OUT_IRC / "cuphy_delay_sinc_ablation" / f"cdl_c_{M}x{U}_q4"
        for snr in snrs:
            out = folder / f"main_{snr}dB.json"
            if not out.exists():
                abl_jobs.append((
                    f"cuphy_chest/cdl_c/{M}x{U}/{snr}dB",
                    out,
                    build_single_cell_cmd(
                        exe, "cdl_c", M, U, 4, snr,
                        ["LMMSE", "MMSE-IRC (RBLW)", "MMSE-IRC (OAS)"],
                        threads, estimator="cuphy_delay_sinc",
                    ),
                ))
    if abl_jobs:
        print(f"Campaign A cuPHY ChEst ablation: {len(abl_jobs)} pending jobs", flush=True)
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in futures.as_completed([pool.submit(run_atomic_sim, l, o, c) for l, o, c in abl_jobs]):
                fut.result()

    parity = verify_lmmse_parity()

    # Summarize single-cell crossings into `mmse_irc_crossings.json`
    rows = []
    for ch, M, U, qm, _, _ in SINGLE_CELL_SPECS:
        folder = OUT_IRC / ch / f"{M}x{U}_q{qm}"
        curves = load_folder_method_curves(folder)
        cycle = [int(x) for x in stage_c_mod.MODULATIONS[qm][1].split(",")]
        for det in IRC_METHODS:
            dc = curves.get(det, {})
            row: dict = {"channel": ch, "M": M, "U": U, "qm": qm, "detector": det}
            for mcs in cycle:
                pts = {s: dc[s][mcs] for s in sorted(dc) if mcs in dc[s]}
                val = stage_a_mod.crossing(pts)
                row[f"mcs{mcs}_db"] = None if val is None else round(val, 2)
                if val is None and pts:
                    best_s = min(pts, key=lambda s: (pts[s], s))
                    row[f"mcs{mcs}_lowest_bler"] = round(pts[best_s], 4)
                    row[f"mcs{mcs}_lowest_snr"] = best_s
            rows.append(row)

    abl_rows = []
    for M, U in [(16, 8), (64, 16)]:
        folder = OUT_IRC / "cuphy_delay_sinc_ablation" / f"cdl_c_{M}x{U}_q4"
        curves = load_folder_method_curves(folder)
        # Compute mean ChEst NMSE per SNR too
        nmse_by_snr = {}
        for p in sorted(folder.glob("main_*dB.json")):
            doc = json.loads(p.read_text(encoding="utf-8"))
            s = int(round(float(doc["unit_symbol_noise_snr_db"])))
            nmses = [u["pilot_estimator_nmse_diagnostic"] for u in doc["methods"][0]["per_user"]]
            nmse_by_snr[s] = round(10.0 * math.log10(sum(nmses) / len(nmses)), 2)
        for det in ("LMMSE", "MMSE-IRC (RBLW)", "MMSE-IRC (OAS)"):
            dc = curves.get(det, {})
            row = {
                "channel": "cdl_c", "M": M, "U": U, "qm": 4,
                "estimator": "cuphy_delay_sinc_n0_1e-3", "detector": det,
                "nmse_db_by_snr": nmse_by_snr,
            }
            for mcs in (10, 13, 16):
                pts = {s: dc[s][mcs] for s in sorted(dc) if mcs in dc[s]}
                val = stage_a_mod.crossing(pts)
                row[f"mcs{mcs}_db"] = None if val is None else round(val, 2)
                if val is None and pts:
                    best_s = min(pts, key=lambda s: (pts[s], s))
                    row[f"mcs{mcs}_lowest_bler"] = round(pts[best_s], 4)
                    row[f"mcs{mcs}_lowest_snr"] = best_s
            abl_rows.append(row)

    (OUT_IRC / "mmse_irc_crossings.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (OUT_IRC / "cuphy_chest_ablation.json").write_text(
        json.dumps({"lmmse_parity": parity, "ablation_rows": abl_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} rows to {OUT_IRC / 'mmse_irc_crossings.json'}", flush=True)


def run_campaign_b(exe: Path, workers: int, threads: int) -> None:
    """Run 1,000-slot colored-interference & noise-evaluation all-methods benchmark."""
    OUT_INTF.mkdir(parents=True, exist_ok=True)

    def base_intf_cmd(
        M: int, U: int, snr: int, ipwr_db: float, noise_mode: str,
        prewhiten: str, methods: list[str], linear_iters: int = 8,
        pilot_mode: str = "random",
    ) -> list[str]:
        return [
            str(exe), "--radio", "mu1_fixture", "--channel", "cdl_c",
            "--estimator", "nonparametric_eb", "--noise", noise_mode,
            "--csi", "estimated", "--ray-power", "equalized",
            "--snr-reference", "received", "--normal-priority",
            "--seed", stage_c_mod.SEED, "--tb-acceptance", "crc_only",
            "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
            "--decoder-early-stop", "--ep-variance-floor", "0.01",
            "--transport-only", "--channel-backend", "tiled",
            "--threads", str(threads), "--mcs-table", "1",
            "--mcs-cycle", "10,13,16", "--antennas", str(M),
            "--users", str(U), "--snr-db", str(snr), "--slots", "1000",
            "--external-interferers", "2",
            "--interferer-power-db", str(ipwr_db),
            "--interferer-pilot-mode", pilot_mode,
            "--prewhiten", prewhiten,
            "--methods", ",".join(methods),
            *stage_c_mod.KNOBS,
            "--fsd-full-levels", "2",
            "--linear-iterations", str(linear_iters),
            "--oamp-iterations", "6",
        ]

    # Two uncoordinated colored-interference regimes + one coherent reused-DM-RS pilot-contamination regime:
    intf_scenarios = [
        ("16x8_2intf_m3dB", 16, 8, -3.0, "unused_dmrs", [6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24]),
        ("64x16_2intf_0dB", 64, 16, 0.0, "guard_interfered", [-2, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]),
    ]
    coherent_snrs = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

    jobs: list[tuple[str, Path, list[str]]] = []
    for tag, M, U, ipwr, inband_noise, snrs in intf_scenarios:
        sdir = OUT_INTF / tag
        for snr in snrs:
            # Group 1: Quiet-guard thermal noise (`--noise estimated`, unwhitened controls + raw DM-RS IRC)
            out_g1 = sdir / "quiet_guard" / f"main_{snr}dB.json"
            if not out_g1.exists():
                jobs.append((
                    f"intf/{tag}/quiet_guard/{snr}dB",
                    out_g1,
                    base_intf_cmd(
                        M, U, snr, ipwr, "estimated", "none",
                        ["LMMSE", "Diag-MMSE (DMRS)", "MMSE-IRC (Unshrunk)",
                         "MMSE-IRC (RBLW)", "MMSE-IRC (OAS)", "EP", "FlexCore"],
                    ),
                ))
            # Group 2: In-band scalar noise (`unused_dmrs` or `guard_interfered`) comparing pilot-residual models
            out_g2 = sdir / "inband_cov_models" / f"main_{snr}dB.json"
            if not out_g2.exists():
                jobs.append((
                    f"intf/{tag}/inband_cov/{snr}dB",
                    out_g2,
                    base_intf_cmd(
                        M, U, snr, ipwr, inband_noise, "none",
                        ["LMMSE", "Diag-MMSE (DMRS)", "MMSE-IRC (Unshrunk)",
                         "MMSE-IRC (RBLW)", "MMSE-IRC (OAS)",
                         "MMSE-IRC (RBLW+MSE)", "MMSE-IRC (OAS+MSE)"],
                    ),
                ))
            # Group 3: Universal `OAS+MSE` Cholesky spatial pre-whitening across ALL 11 MIMO detectors
            out_g3 = sdir / "prewhitened_all_methods" / f"main_{snr}dB.json"
            if not out_g3.exists():
                jobs.append((
                    f"intf/{tag}/prewhitened_all/{snr}dB",
                    out_g3,
                    base_intf_cmd(
                        M, U, snr, ipwr, inband_noise, "oas_mse",
                        ALL_PREWHITENED_METHODS, linear_iters=8,
                    ),
                ))
            # Group 4: Prior-art signal-covariance & decision-directed data-covariance extensions
            out_g4 = sdir / "prior_art_cov_models" / f"main_{snr}dB.json"
            if not out_g4.exists():
                jobs.append((
                    f"intf/{tag}/prior_art_cov/{snr}dB",
                    out_g4,
                    base_intf_cmd(
                        M, U, snr, ipwr, inband_noise, "none",
                        ["MMSE-IRC (SigCov-Sub+MSE)", "MMSE-IRC (DD-Data+MSE)", "MMSE-IRC (Subspace-Ryy+MSE)"],
                    ),
                ))

    # Scenario 3: Coherent reused-DM-RS pilot contamination on 64x16 CDL-C (-4.5 dB/interferer, J=2 reusing ports 0 & 1)
    coh_dir = OUT_INTF / "64x16_2intf_m4p5dB_coherent"
    for snr in coherent_snrs:
        out_c1 = coh_dir / "cov_models" / f"main_{snr}dB.json"
        if not out_c1.exists():
            jobs.append((
                f"intf/coherent_64x16/cov_models/{snr}dB",
                out_c1,
                base_intf_cmd(
                    64, 16, snr, -4.5, "estimated", "none",
                    ["LMMSE", "MMSE-IRC (OAS)", "MMSE-IRC (OAS+MSE)",
                     "MMSE-IRC (SigCov-Sub+MSE)", "MMSE-IRC (DD-Data+MSE)", "MMSE-IRC (Subspace-Ryy+MSE)"],
                    pilot_mode="coherent",
                ),
            ))
        out_c2 = coh_dir / "prew_dmrs_oas_mse" / f"main_{snr}dB.json"
        if not out_c2.exists():
            jobs.append((
                f"intf/coherent_64x16/prew_dmrs/{snr}dB",
                out_c2,
                base_intf_cmd(
                    64, 16, snr, -4.5, "estimated", "oas_mse",
                    ["LMMSE", "OAMP", "EP", "K-best", "LFSD", "FlexCore"],
                    pilot_mode="coherent",
                ),
            ))
        out_c3 = coh_dir / "prew_dd_oas_mse" / f"main_{snr}dB.json"
        if not out_c3.exists():
            jobs.append((
                f"intf/coherent_64x16/prew_dd/{snr}dB",
                out_c3,
                base_intf_cmd(
                    64, 16, snr, -4.5, "estimated", "dd_oas_mse",
                    ["LMMSE", "OAMP", "EP", "K-best", "LFSD", "FlexCore"],
                    pilot_mode="coherent",
                ),
            ))

    if jobs:
        print(f"Campaign B colored-interference & pilot-contamination benchmark: {len(jobs)} pending jobs", flush=True)
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in futures.as_completed([pool.submit(run_atomic_sim, l, o, c) for l, o, c in jobs]):
                fut.result()

    # Export clean summary `interference_summary.json`
    summary: dict = {"scenarios": {}}
    for tag, M, U, ipwr, inband_noise, snrs in intf_scenarios:
        sdir = OUT_INTF / tag
        scen_out: dict = {
            "channel": "cdl_c", "M": M, "U": U, "qm": 4,
            "external_interferers": 2, "interferer_power_db": ipwr,
            "interferer_pilot_mode": "random",
            "inband_scalar_noise_source": inband_noise,
            "snrs_db": snrs,
            "arms": {},
        }
        arm_sources = [
            ("Quiet-Guard Scalar + LMMSE", "quiet_guard", "LMMSE"),
            ("Quiet-Guard Scalar + EP (Unwhitened)", "quiet_guard", "EP"),
            ("Quiet-Guard Scalar + FlexCore (Unwhitened)", "quiet_guard", "FlexCore"),
            ("Quiet-Guard + cuPHY Diag-MMSE (DMRS)", "quiet_guard", "Diag-MMSE (DMRS)"),
            ("Quiet-Guard + cuPHY MMSE-IRC (Unshrunk)", "quiet_guard", "MMSE-IRC (Unshrunk)"),
            ("Quiet-Guard + cuPHY MMSE-IRC (RBLW)", "quiet_guard", "MMSE-IRC (RBLW)"),
            ("Quiet-Guard + cuPHY MMSE-IRC (OAS)", "quiet_guard", "MMSE-IRC (OAS)"),
            ("In-Band Scalar + LMMSE", "inband_cov_models", "LMMSE"),
            ("In-Band + cuPHY Diag-MMSE (DMRS)", "inband_cov_models", "Diag-MMSE (DMRS)"),
            ("In-Band + cuPHY MMSE-IRC (Unshrunk)", "inband_cov_models", "MMSE-IRC (Unshrunk)"),
            ("In-Band + cuPHY MMSE-IRC (RBLW)", "inband_cov_models", "MMSE-IRC (RBLW)"),
            ("In-Band + cuPHY MMSE-IRC (OAS)", "inband_cov_models", "MMSE-IRC (OAS)"),
            ("Calibrated MMSE-IRC (RBLW+MSE)", "inband_cov_models", "MMSE-IRC (RBLW+MSE)"),
            ("Calibrated MMSE-IRC (OAS+MSE)", "inband_cov_models", "MMSE-IRC (OAS+MSE)"),
            ("Signal-Cov Sub MMSE-IRC (SigCov-Sub+MSE)", "prior_art_cov_models", "MMSE-IRC (SigCov-Sub+MSE)"),
            ("Decision-Directed MMSE-IRC (DD-Data+MSE)", "prior_art_cov_models", "MMSE-IRC (DD-Data+MSE)"),
            ("Subspace-Ryy MMSE-IRC (Subspace-Ryy+MSE)", "prior_art_cov_models", "MMSE-IRC (Subspace-Ryy+MSE)"),
        ]
        for det in ALL_PREWHITENED_METHODS:
            disp = ("CG-LMMSE (T=8)" if det == "CG-LMMSE"
                    else "GS-LMMSE (T=8)" if det == "GS-LMMSE"
                    else "SVD-OAMP" if det == "OAMP"
                    else det)
            arm_sources.append((f"Prewhitened (OAS+MSE) + {disp}", "prewhitened_all_methods", det))

        curves_cache = {
            sub: load_folder_method_curves(sdir / sub)
            for sub in ("quiet_guard", "inband_cov_models", "prewhitened_all_methods", "prior_art_cov_models")
        }
        for arm_label, sub, raw_name in arm_sources:
            dc = curves_cache[sub].get(raw_name, {})
            entry: dict = {"curve_by_mcs": {}}
            for mcs in (10, 13, 16):
                pts = {s: round(dc[s][mcs], 4) for s in sorted(dc) if mcs in dc[s]}
                entry["curve_by_mcs"][str(mcs)] = pts
                val = stage_a_mod.crossing(pts)
                entry[f"mcs{mcs}_db"] = None if val is None else round(val, 2)
                if val is None and pts:
                    best_s = min(pts, key=lambda s: (pts[s], s))
                    entry[f"mcs{mcs}_lowest_bler"] = round(pts[best_s], 4)
                    entry[f"mcs{mcs}_lowest_snr"] = best_s
            scen_out["arms"][arm_label] = entry
        summary["scenarios"][tag] = scen_out

    # Summarize Scenario 3 (coherent pilot contamination, including contaminated vs uncontaminated UE splits)
    coh_curves = {
        sub: load_folder_method_curves(coh_dir / sub)
        for sub in ("cov_models", "prew_dmrs_oas_mse", "prew_dd_oas_mse")
    }
    coh_scen: dict = {
        "channel": "cdl_c", "M": 64, "U": 16, "qm": 4,
        "external_interferers": 2, "interferer_power_db": -4.5,
        "interferer_pilot_mode": "coherent",
        "snrs_db": coherent_snrs,
        "arms": {},
    }
    coh_arms = [
        ("Unwhitened LMMSE", "cov_models", "LMMSE"),
        ("Baseline DM-RS MMSE-IRC (OAS)", "cov_models", "MMSE-IRC (OAS)"),
        ("Calibrated DM-RS MMSE-IRC (OAS+MSE)", "cov_models", "MMSE-IRC (OAS+MSE)"),
        ("Subspace-Ryy MMSE-IRC (Subspace-Ryy+MSE)", "cov_models", "MMSE-IRC (Subspace-Ryy+MSE)"),
        ("Signal-Cov Sub MMSE-IRC (SigCov-Sub+MSE)", "cov_models", "MMSE-IRC (SigCov-Sub+MSE)"),
        ("Decision-Directed MMSE-IRC (DD-Data+MSE)", "cov_models", "MMSE-IRC (DD-Data+MSE)"),
        ("PreW (DM-RS OAS+MSE) + SVD-OAMP", "prew_dmrs_oas_mse", "OAMP"),
        ("PreW (DM-RS OAS+MSE) + EP", "prew_dmrs_oas_mse", "EP"),
        ("PreW (DM-RS OAS+MSE) + K-best", "prew_dmrs_oas_mse", "K-best"),
        ("PreW (DM-RS OAS+MSE) + LFSD", "prew_dmrs_oas_mse", "LFSD"),
        ("PreW (DM-RS OAS+MSE) + FlexCore", "prew_dmrs_oas_mse", "FlexCore"),
        ("PreW (DD-Data+MSE) + SVD-OAMP", "prew_dd_oas_mse", "OAMP"),
        ("PreW (DD-Data+MSE) + EP", "prew_dd_oas_mse", "EP"),
        ("PreW (DD-Data+MSE) + K-best", "prew_dd_oas_mse", "K-best"),
        ("PreW (DD-Data+MSE) + LFSD", "prew_dd_oas_mse", "LFSD"),
        ("PreW (DD-Data+MSE) + FlexCore", "prew_dd_oas_mse", "FlexCore"),
    ]
    for arm_label, sub, raw_name in coh_arms:
        dc = coh_curves[sub].get(raw_name, {})
        entry = {"curve_by_mcs": {}}
        for mcs in (10, 13, 16):
            pts = {s: round(dc[s][mcs], 4) for s in sorted(dc) if mcs in dc[s]}
            entry["curve_by_mcs"][str(mcs)] = pts
            val = stage_a_mod.crossing(pts)
            entry[f"mcs{mcs}_db"] = None if val is None else round(val, 2)
            if val is None and pts:
                best_s = min(pts, key=lambda s: (pts[s], s))
                entry[f"mcs{mcs}_lowest_bler"] = round(pts[best_s], 4)
                entry[f"mcs{mcs}_lowest_snr"] = best_s
        coh_scen["arms"][arm_label] = entry
    summary["scenarios"]["64x16_2intf_m4p5dB_coherent"] = coh_scen

    (OUT_INTF / "interference_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved interference summary to {OUT_INTF / 'interference_summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    if not args.exe.exists():
        raise FileNotFoundError(f"Simulator executable not found: {args.exe}")
    if not RAY_BANK.exists():
        raise FileNotFoundError(f"DeepMIMO ray bank not found: {RAY_BANK}")

    t0 = time.perf_counter()
    run_campaign_a(args.exe, args.workers, args.threads)
    run_campaign_b(args.exe, args.workers, args.threads)
    print(f"\nCompleted both 1,000-slot campaigns in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
