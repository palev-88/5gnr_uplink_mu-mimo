"""Master resumable orchestrator for the full zero-prior (`nonparametric_eb`) evaluation + DeepMIMO.

Executes the complete 5G NR Uplink MU-MIMO evaluation suite using the zero-prior
Non-Parametric Empirical-Bayes (`--estimator nonparametric_eb`) delay-tap Wiener
channel estimator, writing into new preserved `*_2026-11-29_npeb` directories
without modifying any historical result snapshots:

1. **DeepMIMO (`asu_campus_3p5`, 3.5 GHz, 48 held-out 16-UE groups)**:
   `deepmimo_los` and `deepmimo_nlos` across `16x16` (QPSK, 16-QAM),
   `64x16` (QPSK, 16-QAM, 64-QAM), and `256x16` (16-QAM, 64-QAM) for all 11
   single-pass / iterative detectors (`LMMSE`, `CG-LMMSE` T=3 & 8, `GS-LMMSE`
   T=3 & 8, `EP`, `SVD-OAMP`, `AMP`, `SUMIS`, `LFSD`, `K-best`, `FlexCore`,
   `STS-SD`), with 192-slot pilots (4x48 groups) and 960-slot main curves
   (20x48 balanced campus groups).
2. **Phase 1b + Diagnostic Sweeps**:
   `4x3` (including `Exact APP`) and `16x4` curves/anchors/ablations plus
   `64x16` Krylov/CSI/unscaled-MS diagnostic sweeps (copying unchanged
   `perfect`-CSI and flat `iid` controls).
3. **Stage A**: Decoder (`SPA`/`NMS`/`OMS`) and detector knob sweeps.
4. **Stage C**: Full `M in {4, 16, 64, 256}` load x modulation matrix on
   `cdl_c` and `uma_nlos` (`pilot` + `main` + adaptive open-side extensions).
5. **Stage D**: Middle-load `cdl_a` and `cdl_d` (Rician LOS) robustness.
6. **Stage B**: `logsumexp` and 8-entry `max*` LUT equivalence matrix.
7. **Phase 2 Additions**: Paired `CG-LMMSE`, `GS-LMMSE`, `SVD-OAMP`, `AMP`,
   and large-U `SUMIS` across `Stage C` and `Stage D` SNR grids.

Every step is atomic and resumable: completed JSON files are skipped on restart,
and progress heartbeats are logged to `status.json` in `STAGE_C_NPEB.parent`.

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
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage_a_mod  # noqa: E402
import run_uplink_phase2_stageB as stage_b_mod  # noqa: E402
import run_uplink_phase2_stageC as stage_c_mod  # noqa: E402
import run_uplink_phase2_stageD as stage_d_mod  # noqa: E402
import run_uplink_phase2_additions as add_mod  # noqa: E402

ROOT = stage_a_mod.ROOT
EXE = ROOT / "tmp" / "opt_build_npeb" / "isac_nr_uplink_sim.exe"
RAY_BANK = ROOT / "matlab" / "results" / "nr_realistic_array_2026-11-21" / "path_bank.bin"

RESULTS = ROOT / "matlab" / "results"
PHASE1B_OLD = RESULTS / "nr_uplink_review_2026-11-22_phase1b_nonlinear"
DIAG_OLD = ROOT / "results" / "data" / "diagnostic_sweeps"
STAGE_A_OLD = RESULTS / "nr_uplink_phase2_stageA_2026-11-22"
ADD_OLD = RESULTS / "nr_uplink_phase2_additions_2026-11-26"

PHASE1B_NPEB = RESULTS / "nr_uplink_review_2026-11-29_phase1b_npeb"
DIAG_NPEB = ROOT / "results" / "data" / "diagnostic_sweeps_npeb"
STAGE_A_NPEB = RESULTS / "nr_uplink_phase2_stageA_2026-11-29_npeb"
STAGE_B_NPEB = RESULTS / "nr_uplink_phase2_stageB_2026-11-29_npeb"
STAGE_C_NPEB = RESULTS / "nr_uplink_phase2_stageC_2026-11-29_npeb"
STAGE_D_NPEB = RESULTS / "nr_uplink_phase2_stageD_2026-11-29_npeb"
ADD_NPEB = RESULTS / "nr_uplink_phase2_additions_2026-11-29_npeb"
DEEPMIMO_NPEB = RESULTS / "nr_uplink_phase2_deepmimo_2026-11-29_npeb"
STATUS_FILE = RESULTS / "npeb_full_eval_status_2026-11-29.json"


def log_status(phase: str, detail: str, start_ts: float) -> None:
    """Write live progress heartbeat to STATUS_FILE and stdout."""
    elapsed_min = (time.perf_counter() - start_ts) / 60.0
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_minutes": round(elapsed_min, 2),
        "current_phase": phase,
        "detail": detail,
        "binary": str(EXE),
    }
    STATUS_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[{datetime.now():%H:%M:%S} | +{elapsed_min:6.1f}m] === {phase}: {detail} ===", flush=True)


def run_atomic_sim(label: str, out_json: Path, cmd: list[str], write_users_csv: bool = False) -> float:
    """Run `isac_nr_uplink_sim.exe` atomically unless `out_json` already exists."""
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
    full_cmd = list(cmd) + ["--output", str(tmp_json)]

    out_csv = out_json.with_name(f"{out_json.stem}_users.csv")
    tmp_csv = out_json.with_name(f"{out_json.stem}.tmp_users.csv")
    if write_users_csv:
        tmp_csv.unlink(missing_ok=True)
        full_cmd += ["--user-records", str(tmp_csv)]

    t0 = time.perf_counter()
    proc = subprocess.run(full_cmd, cwd=ROOT, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tmp_json.unlink(missing_ok=True)
        tmp_csv.unlink(missing_ok=True)
        raise RuntimeError(f"{label} failed ({proc.returncode}): {proc.stderr.strip()[-1500:]}")

    if write_users_csv:
        out_csv.unlink(missing_ok=True)
        tmp_csv.replace(out_csv)
    tmp_json.replace(out_json)
    print(f"{datetime.now():%H:%M:%S} {label}: {dt:.2f}s", flush=True)
    return dt


def copy_if_missing(src: Path, dst: Path) -> None:
    """Copy unchanged perfect-CSI or flat-iid reference records cleanly."""
    if not src.exists() or dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# =============================================================================
# 1. DEEPMIMO RAY-TRACING SUITE (`asu_campus_3p5`, 48 held-out 16-UE groups)
# =============================================================================
DEEPMIMO_CONFIGS = [
    ("deepmimo_los", 16, 16, 2), ("deepmimo_los", 16, 16, 4),
    ("deepmimo_los", 64, 16, 2), ("deepmimo_los", 64, 16, 4), ("deepmimo_los", 64, 16, 6),
    ("deepmimo_los", 256, 16, 4), ("deepmimo_los", 256, 16, 6),
    ("deepmimo_nlos", 16, 16, 2), ("deepmimo_nlos", 16, 16, 4),
    ("deepmimo_nlos", 64, 16, 2), ("deepmimo_nlos", 64, 16, 4), ("deepmimo_nlos", 64, 16, 6),
    ("deepmimo_nlos", 256, 16, 4), ("deepmimo_nlos", 256, 16, 6),
]
DEEPMIMO_PILOT_SLOTS = 192   # 4 exact passes over all 48 held-out campus groups
DEEPMIMO_MAIN_SLOTS = 960    # 20 exact passes over all 48 held-out campus groups
DEEPMIMO_MAIN_DETS = [
    "LMMSE", "CG-LMMSE", "GS-LMMSE", "EP", "OAMP", "AMP",
    "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD",
]


def deepmimo_cmd(channel: str, M: int, qm: int, snr: int, slots: int,
                 methods: list[str], threads: int, linear_iters: int = 3) -> list[str]:
    table, cycle, _ = stage_c_mod.MODULATIONS[qm]
    return [
        str(EXE), "--radio", "mu1_fixture", "--channel", channel,
        "--ray-bank", str(RAY_BANK), "--estimator", "nonparametric_eb",
        "--noise", "estimated", "--csi", "estimated", "--ray-power", "equalized",
        "--snr-reference", "received", "--normal-priority", "--seed", stage_c_mod.SEED,
        "--tb-acceptance", "crc_only", "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
        "--decoder-early-stop", "--ep-variance-floor", "0.01", "--transport-only",
        "--threads", str(threads), "--mcs-table", str(table), "--mcs-cycle", cycle,
        "--antennas", str(M), "--users", "16", "--snr-db", str(snr), "--slots", str(slots),
        "--methods", ",".join(methods), *stage_c_mod.KNOBS,
        "--fsd-full-levels", str(stage_c_mod.lfsd_levels(qm)),
        "--linear-iterations", str(linear_iters), "--oamp-iterations", "6",
    ]


def run_deepmimo_suite(workers: int, threads: int, start_ts: float) -> None:
    """Run pilot + adaptive main + T=8 Krylov sweeps on DeepMIMO LOS & NLOS."""
    log_status("Step 1/7: DeepMIMO", "Running pilot sweeps on held-out asu_campus_3p5", start_ts)
    DEEPMIMO_NPEB.mkdir(parents=True, exist_ok=True)

    # 1a. Pilot pass (4 dB grid + up to 3 open-side extensions)
    for ext in range(4):
        p_jobs = []
        for ch, M, U, qm in DEEPMIMO_CONFIGS:
            folder = DEEPMIMO_NPEB / ch / f"{M}x{U}_q{qm}"
            c_dict = {"channel": ch, "M": M, "U": U, "qm": qm, "folder": folder}
            if ext == 0:
                snrs = stage_c_mod.MODULATIONS[qm][2]
            else:
                data = stage_c_mod.curves(folder)
                snrs_set = set()
                for det in DEEPMIMO_MAIN_DETS:
                    if det in ("CG-LMMSE", "GS-LMMSE", "AMP"):
                        continue  # don't extend infinitely for floored iterative methods
                    curve = data.get(("pilot", det), {})
                    if not curve:
                        continue
                    for side in stage_c_mod.open_sides(curve, c_dict):
                        snrs_set.add(max(curve) + 4 if side == "high" else min(curve) - 4)
                snrs = sorted(s for s in snrs_set if -28 <= s <= 52)
            for snr in snrs:
                out = folder / f"pilot_{snr}dB.json"
                if not out.exists():
                    p_jobs.append((f"dm_pilot/{ch}/{M}x{U}_q{qm}/{snr}dB", out,
                                   deepmimo_cmd(ch, M, qm, snr, DEEPMIMO_PILOT_SLOTS, DEEPMIMO_MAIN_DETS, threads)))
        if not p_jobs:
            if ext > 0:
                break
            continue
        print(f"DeepMIMO pilot pass {ext}: {len(p_jobs)} pending jobs", flush=True)
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for f in futures.as_completed([pool.submit(run_atomic_sim, lbl, o, c) for lbl, o, c in p_jobs]):
                f.result()

    # 1b. Main 960-slot pass (1 dB grid around crossings + up to 2 open-side extensions)
    log_status("Step 1/7: DeepMIMO", "Running 960-slot main curves + T=8 Krylov", start_ts)
    core_dets = ["LMMSE", "EP", "OAMP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
    for ext in range(3):
        m_jobs = []
        for ch, M, U, qm in DEEPMIMO_CONFIGS:
            folder = DEEPMIMO_NPEB / ch / f"{M}x{U}_q{qm}"
            c_dict = {"channel": ch, "M": M, "U": U, "qm": qm, "folder": folder}
            data = stage_c_mod.curves(folder)
            if ext == 0:
                crossings = []
                for det in core_dets:
                    curve = data.get(("pilot", det), {})
                    for mcs in stage_c_mod.bracketed(c_dict, det):
                        val = stage_a_mod.crossing(stage_a_mod.per_class(curve, mcs))
                        if val is not None:
                            crossings.append(val)
                if not crossings:
                    # Fallback around lowest-BLER pilot region if all floored (e.g. 16x16 16-QAM)
                    pilot_snrs = sorted(data.get(("pilot", "FlexCore"), {}).keys())
                    span = pilot_snrs[-4:] if len(pilot_snrs) >= 4 else pilot_snrs
                else:
                    lo, hi = math.floor(min(crossings)) - 1, math.ceil(max(crossings)) + 1
                    if hi - lo + 1 > 14:
                        span = sorted({s for x in crossings for s in range(math.floor(x) - 1, math.ceil(x) + 2)})
                    else:
                        span = list(range(lo, hi + 1))
                for snr in span:
                    out = folder / f"main_{snr}dB.json"
                    if not out.exists():
                        m_jobs.append((f"dm_main/{ch}/{M}x{U}_q{qm}/{snr}dB", out,
                                       deepmimo_cmd(ch, M, qm, snr, DEEPMIMO_MAIN_SLOTS, DEEPMIMO_MAIN_DETS, threads)))
                    out_t8 = folder / "iter_t8" / f"main_{snr}dB.json"
                    if not out_t8.exists():
                        m_jobs.append((f"dm_t8/{ch}/{M}x{U}_q{qm}/{snr}dB", out_t8,
                                       deepmimo_cmd(ch, M, qm, snr, DEEPMIMO_MAIN_SLOTS, ["CG-LMMSE", "GS-LMMSE"], threads, linear_iters=8)))
            else:
                ext_snrs = set()
                for det in core_dets:
                    curve = data.get(("main", det), {})
                    if not curve:
                        continue
                    for side in stage_c_mod.open_sides(curve, c_dict, stage_c_mod.bracketed(c_dict, det)):
                        ext_snrs.add(max(curve) + 1 if side == "high" else min(curve) - 1)
                for snr in sorted(s for s in ext_snrs if -28 <= s <= 52):
                    out = folder / f"mainx{ext}_{snr}dB.json"
                    if not out.exists():
                        m_jobs.append((f"dm_mainx{ext}/{ch}/{M}x{U}_q{qm}/{snr}dB", out,
                                       deepmimo_cmd(ch, M, qm, snr, DEEPMIMO_MAIN_SLOTS, DEEPMIMO_MAIN_DETS, threads)))
        if not m_jobs:
            break
        print(f"DeepMIMO main pass {ext}: {len(m_jobs)} pending jobs", flush=True)
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for f in futures.as_completed([pool.submit(run_atomic_sim, lbl, o, c) for lbl, o, c in m_jobs]):
                f.result()

    summarize_deepmimo()


def summarize_deepmimo() -> None:
    """Write `deepmimo_crossings.json` summarizing all 14 DeepMIMO configurations."""
    rows = []
    for ch, M, U, qm in DEEPMIMO_CONFIGS:
        folder = DEEPMIMO_NPEB / ch / f"{M}x{U}_q{qm}"
        data = stage_c_mod.curves(folder)
        t8_curves, _ = add_mod.load_method_curves(folder / "iter_t8", suffix=" (T=8)")
        cycle = [int(x) for x in stage_c_mod.MODULATIONS[qm][1].split(",")]

        all_dets = [
            (d + (" (T=3)" if d in ("CG-LMMSE", "GS-LMMSE") else ""),
             data.get(("main", d), {}),
             {**data.get(("pilot", d), {}), **data.get(("main", d), {})})
            for d in DEEPMIMO_MAIN_DETS
        ]
        for det_t8, c_t8 in t8_curves.items():
            all_dets.append((det_t8, c_t8, c_t8))

        for label_det, main_c, both_c in all_dets:
            row: dict = {"channel": ch, "M": M, "U": U, "qm": qm, "detector": label_det}
            for mcs in cycle:
                val = stage_a_mod.crossing(stage_a_mod.per_class(main_c, mcs))
                row[f"mcs{mcs}_db"] = None if val is None else round(val, 2)
                per = stage_a_mod.per_class(both_c, mcs)
                if val is None and per:
                    best = min(per, key=lambda s: (per[s], s))
                    row[f"mcs{mcs}_lowest_bler"] = round(per[best], 4)
                    row[f"mcs{mcs}_lowest_snr"] = best
                    row[f"mcs{mcs}_floor"] = stage_c_mod.floored(per)
            rows.append(row)

    (DEEPMIMO_NPEB / "deepmimo_crossings.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} rows to {DEEPMIMO_NPEB / 'deepmimo_crossings.json'}", flush=True)


# =============================================================================
# 2. PHASE 1B + DIAGNOSTIC SWEEPS
# =============================================================================
def run_phase1b_and_diagnostics(workers: int, threads: int, start_ts: float) -> None:
    log_status("Step 2/7: Phase 1b & Diagnostics", "Running 4x3, 16x4, ablations, and 64x16 diagnostics", start_ts)

    # Copy unchanged perfect-CSI records into PHASE1B_NPEB
    for sub in ("diagnostic", "curves", "curves_16x4", "main", "main_16x4"):
        src_dir = PHASE1B_OLD / sub
        if src_dir.exists():
            for p in src_dir.iterdir():
                if p.name.startswith("perfect_") or p.name.startswith("rows_perfect"):
                    copy_if_missing(p, PHASE1B_NPEB / sub / p.name)

    base_common = [
        str(EXE), "--radio", "mu1_fixture", "--channel", "cdl_c",
        "--estimator", "nonparametric_eb", "--noise", "estimated", "--csi", "estimated",
        "--ray-power", "equalized", "--snr-reference", "received", "--normal-priority",
        "--tb-acceptance", "crc_only", "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
        "--decoder-early-stop", "--ep-variance-floor", "0.01", "--transport-only",
        "--threads", str(threads), "--channel-backend", "tiled",
    ]
    p1_dets_4x3 = ["LMMSE", "EP", "K-best", "STS-SD", "LFSD", "FlexCore", "SUMIS", "Exact APP"]
    p1_dets_16x4 = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]

    jobs: list[tuple[str, Path, list[str], bool]] = []
    # 4x3 curves (2,000 slots, seed 19047623, SNR 6..24 dB)
    for snr in range(6, 25):
        out = PHASE1B_NPEB / "curves" / f"estimated_{snr}dB.json"
        cmd = [*base_common, "--antennas", "4", "--users", "3", "--slots", "2000",
               "--seed", "19047623", "--snr-db", str(snr), "--mcs-cycle", "10,13,16",
               "--methods", ",".join(p1_dets_4x3)]
        jobs.append((f"p1b_4x3/estimated_{snr}dB", out, cmd, True))

    # 16x4 curves (2,000 slots, seed 19047623, SNR -4..8 dB — also feeds Stage A 16x4 defaults!)
    for snr in range(-4, 9):
        out = PHASE1B_NPEB / "curves_16x4" / f"estimated_{snr}dB.json"
        cmd = [*base_common, "--antennas", "16", "--users", "4", "--slots", "2000",
               "--seed", "19047623", "--snr-db", str(snr), "--mcs-cycle", "10,13,16",
               "--methods", ",".join(p1_dets_16x4)]
        jobs.append((f"p1b_16x4/estimated_{snr}dB", out, cmd, True))

    # 4x3 and 16x4 10,000-slot confirmatory anchors (seed 682903741)
    for snr in (12, 16, 20):
        out = PHASE1B_NPEB / "main" / f"estimated_{snr}dB.json"
        cmd = [*base_common, "--antennas", "4", "--users", "3", "--slots", "10000",
               "--seed", "682903741", "--snr-db", str(snr), "--mcs-cycle", "10,13,16",
               "--methods", ",".join(p1_dets_4x3)]
        jobs.append((f"p1b_main4x3/estimated_{snr}dB", out, cmd, False))
    for snr in (0, 2, 4):
        out = PHASE1B_NPEB / "main_16x4" / f"estimated_{snr}dB.json"
        cmd = [*base_common, "--antennas", "16", "--users", "4", "--slots", "10000",
               "--seed", "682903741", "--snr-db", str(snr), "--mcs-cycle", "10,13,16",
               "--methods", ",".join(p1_dets_16x4)]
        jobs.append((f"p1b_main16x4/estimated_{snr}dB", out, cmd, False))

    # Phase 1b 4x3 16 dB ablations (including known_pdp reference alongside nonparametric_eb)
    abl_variants = [
        ("reference", [], "10,13,16"),
        ("known_pdp_lmmse", ["--estimator", "frequency_lmmse"], "10,13,16"),
        ("ls_linear", ["--estimator", "ls_linear"], "10,13,16"),
        ("uniform_cp_prior", ["--estimator", "uniform_cp"], "10,13,16"),
        ("dmrs_residual_noise", ["--noise", "dmrs_residual"], "10,13,16"),
        ("near_far_0_m3_m6", ["--ue-power-db", "0,-3,-6"], "10,13,16"),
        ("near_far_m6_m3_0", ["--ue-power-db", "-6,-3,0"], "10,13,16"),
        ("timing_0_100_250ns", ["--timing-offset-ns", "0,100,250"], "10,13,16"),
        ("mcs_rotated_16_10_13", [], "16,10,13"),
        ("mcs_rotated_13_16_10", [], "13,16,10"),
        ("search_clip50", ["--search-clip", "50"], "10,13,16"),
    ]
    for name, extra, mcs in abl_variants:
        out = PHASE1B_NPEB / "ablation" / f"{name}.json"
        cmd = [*base_common, "--antennas", "4", "--users", "3", "--slots", "2000",
               "--seed", "19047623", "--snr-db", "16", "--mcs-cycle", mcs,
               "--methods", ",".join(p1_dets_4x3), *extra]
        jobs.append((f"p1b_abl/{name}", out, cmd, False))

    # Diagnostic sweeps (copy unchanged iid & perfect files, rerun selective estimated files)
    DIAG_NPEB.mkdir(parents=True, exist_ok=True)
    if DIAG_OLD.exists():
        for p in DIAG_OLD.glob("*.json"):
            if p.name.startswith("iid_") or p.name.startswith("krylov_iid_") or "perfect" in p.name:
                copy_if_missing(p, DIAG_NPEB / p.name)

    def diag_cmd(snr: int, methods: list[str], lin_t: int = 3, slots: int = 120,
                 radio: str = "fr1_100", snr_ref: str = "average", dec_it: int = 12,
                 ms_fac: str = "0.75", M: int = 64, U: int = 16, knobs: bool = True) -> list[str]:
        c = [
            str(EXE), "--antennas", str(M), "--users", str(U), "--slots", str(slots),
            "--seed", "19047623", "--snr-db", str(snr), "--snr-reference", snr_ref,
            "--channel", "cdl_c", "--csi", "estimated", "--noise", "estimated",
            "--estimator", "nonparametric_eb", "--mcs-table", "1", "--mcs-cycle", "10,13,16",
            "--prbs", "2", "--methods", ",".join(methods), "--ldpc-rule", "nms",
            "--min-sum-factor", ms_fac, "--decoder-iterations", str(dec_it),
            "--decoder-early-stop", "--ep-variance-floor", "0.01", "--transport-only",
            "--radio", radio, "--channel-backend", "tiled", "--threads", str(threads),
        ]
        if knobs:
            c += ["--ep-iterations", "6", "--oamp-iterations", "6", "--linear-iterations", str(lin_t),
                  "--sumis-subspace", "3", "--flexcore-paths", "128", "--kbest-list", "32", "--fsd-full-levels", "2"]
        return c

    base_dets = ["LMMSE", "CG-LMMSE", "GS-LMMSE", "EP", "OAMP", "AMP", "SUMIS"]
    for s in [-3, -2, -1, 0, 1, 2, 3, 4]:
        tag = f"m{abs(s)}" if s < 0 else f"p{s}"
        jobs.append((f"diag/cdl_c_64x16_t3_{tag}dB", DIAG_NPEB / f"cdl_c_64x16_t3_{tag}dB.json",
                     diag_cmd(s, base_dets, lin_t=3), False))
        jobs.append((f"diag/cdl_c_64x16_t8_{tag}dB", DIAG_NPEB / f"cdl_c_64x16_t8_{tag}dB.json",
                     diag_cmd(s, ["CG-LMMSE", "GS-LMMSE"], lin_t=8), False))
    for t_iter in [1, 2, 3, 4, 6, 8, 12]:
        dets = ["LMMSE", "CG-LMMSE", "GS-LMMSE"] if t_iter == 1 else ["CG-LMMSE", "GS-LMMSE"]
        jobs.append((f"diag/krylov_cdl_c_T{t_iter}", DIAG_NPEB / f"krylov_cdl_c_T{t_iter}.json",
                     diag_cmd(2, dets, lin_t=t_iter), False))
    csi_dets = ["LMMSE", "EP", "OAMP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
    for s in [-3, -2, -1, 0, 1, 2, 3]:
        tag = f"m{abs(s)}" if s < 0 else f"p{s}"
        jobs.append((f"diag/csi64x16_q4_estimated_{tag}dB", DIAG_NPEB / f"csi64x16_q4_estimated_{tag}dB.json",
                     diag_cmd(s, csi_dets), False))
    ms_slots = {-3: 2000, -2: 2000}
    for s in range(-3, 7):
        sl = ms_slots.get(s, 600)
        jobs.append((f"diag/estimated_dms10_{s}dB", DIAG_NPEB / f"estimated_dms10_{s}dB.json",
                     diag_cmd(s, p1_dets_16x4, slots=sl, radio="mu1_fixture", snr_ref="received",
                              dec_it=10, ms_fac="1.0", M=16, U=4, knobs=False), False))

    pending = [j for j in jobs if not j[1].exists()]
    print(f"Phase 1b + Diagnostics: {len(jobs)} total ({len(pending)} pending)", flush=True)
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for f in futures.as_completed([pool.submit(run_atomic_sim, l, o, c, w) for l, o, c, w in pending]):
            f.result()


# =============================================================================
# 3..7. CONFIGURE AND RUN STAGES A, C, D, B, AND ADDITIONS
# =============================================================================
def configure_phase2_modules(threads: int) -> None:
    """Point all Phase 2 campaign modules at `opt_build_npeb`, `nonparametric_eb`,
    `--threads`, and the preserved `*_2026-11-29_npeb` result directories."""
    stage_a_mod.EXE = EXE
    stage_a_mod.STAGE_A = STAGE_A_NPEB
    stage_a_mod.PHASE1B_16X4 = PHASE1B_NPEB / "curves_16x4"
    stage_a_mod.FIXTURE = [
        "--radio", "mu1_fixture", "--channel", "cdl_c", "--estimator", "nonparametric_eb",
        "--noise", "estimated", "--ray-power", "equalized", "--normal-priority",
        "--seed", stage_a_mod.SEED, "--mcs-cycle", stage_a_mod.MCS_CYCLE,
        "--tb-acceptance", "crc_only", "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
        "--decoder-early-stop", "--ep-variance-floor", "0.01", "--transport-only",
        "--snr-reference", "received", "--channel-backend", "tiled", "--threads", str(threads),
    ]

    stage_c_mod.EXE = EXE
    stage_c_mod.STAGE_C = STAGE_C_NPEB
    stage_c_mod.COMMON = [
        "--radio", "mu1_fixture", "--estimator", "nonparametric_eb", "--noise", "estimated",
        "--ray-power", "equalized", "--normal-priority", "--seed", stage_c_mod.SEED,
        "--tb-acceptance", "crc_only", "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
        "--decoder-early-stop", "--ep-variance-floor", "0.01", "--snr-reference", "received",
        "--csi", "estimated", "--channel-backend", "tiled", "--transport-only",
        "--threads", str(threads),
    ]

    stage_d_mod.EXE = EXE
    stage_d_mod.STAGE_D = STAGE_D_NPEB

    stage_b_mod.EXE = EXE
    stage_b_mod.MATRIX_EXE = EXE
    stage_b_mod.STAGE_B = STAGE_B_NPEB
    stage_b_mod.MATRIX = STAGE_B_NPEB / "matrix"

    add_mod.EXE = EXE
    add_mod.OUT_ROOT = ADD_NPEB
    for extra_uma in [("uma_nlos", 64, 16, 4), ("uma_nlos", 256, 24, 4)]:
        if extra_uma not in add_mod.SUMIS_ANCHORS:
            add_mod.SUMIS_ANCHORS.append(extra_uma)
        if extra_uma not in add_mod.ITERATIVE_ANCHORS:
            add_mod.ITERATIVE_ANCHORS.append(extra_uma)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if not EXE.exists():
        raise FileNotFoundError(f"Expected binary not found: {EXE}")
    if not RAY_BANK.exists():
        raise FileNotFoundError(f"Expected DeepMIMO ray bank not found: {RAY_BANK}")

    start_ts = time.perf_counter()
    configure_phase2_modules(args.threads)

    # Step 1: DeepMIMO LOS & NLOS ray-tracing benchmark
    run_deepmimo_suite(args.workers, args.threads, start_ts)

    # Step 2: Phase 1b + Diagnostic sweeps
    run_phase1b_and_diagnostics(args.workers, args.threads, start_ts)

    # Step 3: Stage A (copy unchanged 16x4 perfect records first)
    log_status("Step 3/7: Stage A", "Running decoder (SPA/NMS/OMS) and knob anchor sweeps", start_ts)
    if (STAGE_A_OLD / "16x4").exists():
        for p in (STAGE_A_OLD / "16x4").iterdir():
            if p.name.startswith("perfect_"):
                copy_if_missing(p, STAGE_A_NPEB / "16x4" / p.name)
    stage_a_mod.stage_a(list(stage_a_mod.ANCHORS), args.workers, plan=False)
    stage_a_mod.summary()

    # Step 4: Stage C (full M = 4..256 regime matrix on CDL-C & UMa NLOS)
    log_status("Step 4/7: Stage C", "Running full M=4..256 load x modulation matrix on CDL-C & UMa NLOS", start_ts)
    stage_c_mod.run(256, stage_c_mod.CHANNELS, tuple(stage_c_mod.MODULATIONS), args.workers, plan=False)
    stage_c_mod.summary()

    # Step 5: Stage D (CDL-A & CDL-D LOS middle loads)
    log_status("Step 5/7: Stage D", "Running CDL-A and CDL-D LOS robustness sweeps", start_ts)
    stage_d_mod.run(256, stage_d_mod.CHANNELS, stage_d_mod.MODULATIONS, args.workers, plan=False)
    stage_d_mod.summary()

    # Step 6: Stage B (logsumexp + 8-entry max* LUT matrix)
    log_status("Step 6/7: Stage B", "Running logsumexp and 8-entry max* LUT equivalence sweeps", start_ts)
    stage_b_mod.run(list(stage_a_mod.ANCHORS), args.workers, plan=False)
    stage_b_mod.summary()
    stage_b_mod.matrix(args.workers, plan=False)
    stage_b_mod.matrix_summary()

    # Step 7: Phase 2 Additions (copy unchanged iid controls first, then run paired selective jobs)
    log_status("Step 7/7: Additions", "Running CG/GS-LMMSE, SVD-OAMP, AMP, and large-U SUMIS", start_ts)
    if (ADD_OLD / "iid_control").exists():
        for p in (ADD_OLD / "iid_control").rglob("*"):
            if p.is_file():
                copy_if_missing(p, ADD_NPEB / "iid_control" / p.relative_to(ADD_OLD / "iid_control"))
    add_mod.run(args.workers, plan=False)
    add_mod.summary()

    log_status("COMPLETE", "All 7 evaluation suites finished successfully!", start_ts)


if __name__ == "__main__":
    main()
