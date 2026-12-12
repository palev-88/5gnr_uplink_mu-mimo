"""Paired test of complex-moment RBLW/OAS shrinkage weights on the interference campaign.

Re-runs selected arms of Campaign B from `run_uplink_mmse_irc_study.py`
(`matlab/results/nr_uplink_phase2_interference_2026-12-07_npeb/`) with
`--shrinkage-moments complex`, i.e. RBLW/OAS weights re-derived for circularly
symmetric complex Gaussian snapshots instead of the real-Gaussian closed forms of
Chen et al. (2010). Every other setting, seed and SNR grid is identical, so each
complex-moment record is slot-paired with the preserved real-moment record.

Phases (non-overwriting and resumable; outputs go to
`matlab/results/nr_uplink_complex_shrinkage_2026-12-11_npeb/`):

- `regression`: the new executable with the default `--shrinkage-moments real`
  must reproduce stored failure counts exactly on two interference points.
- `linear`: pilot-residual (RBLW, OAS, +MSE) and data-domain (SigCov-Sub, DD-Data,
  Subspace-Ryy) front ends with a linear detector, on all three scenarios.
- `detectors`: all detectors behind complex-moment `OAS+MSE` whitening
  (uncoordinated scenarios) and behind `DD-Data+MSE` whitening (pilot reuse).
- `dd_detectors`: massive-MIMO check (64x16, T_d = 144 > M = 64 > T_p = 24): six
  detectors behind `DD-Data+MSE` whitening under uncoordinated interference, run with
  both real and complex weights (no preserved counterpart exists for this arm).
- `psd_fix`: re-runs the 16x8 data-domain arms (real and complex) with the 12 Dec build
  that restores `n >= 2 * users` in the PSD clamp (`clamp_hermitian_psd_auto`). Only
  M = 2U reaches that branch, so 64x16 records are unaffected; the summary then uses the
  `psd_fix_2026-12-12/` records for 16x8 and keeps the pre-fix crossings for reference.
- `summary`: writes `complex_shrinkage_summary.json` comparing 10%-BLER crossings.

The data-domain arms (SigCov-Sub, DD-Data, Subspace-Ryy and DD-Data whitening) of the
preserved campaign were produced by a binary that predates the 11 Dec rebuild; the
current source reproduces the pilot-residual arms exactly but not those. Their real-moment
reference is therefore re-run with the same executable under `real_rerun/`, and the
summary reports the drift against the preserved records separately.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate license from the author.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_mmse_irc_study as irc  # noqa: E402

ROOT = irc.ROOT
DEFAULT_EXE = ROOT / "tmp" / "build_complex_shrink_2026-12-11" / "isac_nr_uplink_sim.exe"
# 12 Dec: restores `n >= 2 * users` in `clamp_hermitian_psd_auto` (M = 2U, i.e. 16x8 only).
PSD_FIX_EXE = ROOT / "tmp" / "build_psd_fix_2026-12-12" / "isac_nr_uplink_sim.exe"
REF = irc.OUT_INTF
OUT = irc.RESULTS / "nr_uplink_complex_shrinkage_2026-12-11_npeb"
PSD_FIX = OUT / "psd_fix_2026-12-12"

# (tag, M, U, interferer power dB, in-band noise source, SNR grid) as in Campaign B.
UNCOORDINATED = [
    ("16x8_2intf_m3dB", 16, 8, -3.0, "unused_dmrs", [6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24]),
    ("64x16_2intf_0dB", 64, 16, 0.0, "guard_interfered", [-2, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]),
]
COHERENT_TAG = "64x16_2intf_m4p5dB_coherent"
COHERENT_SNRS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

PILOT_ARMS = ["MMSE-IRC (RBLW)", "MMSE-IRC (OAS)", "MMSE-IRC (RBLW+MSE)", "MMSE-IRC (OAS+MSE)"]
DATA_ARMS = ["MMSE-IRC (SigCov-Sub+MSE)", "MMSE-IRC (DD-Data+MSE)", "MMSE-IRC (Subspace-Ryy+MSE)"]
COHERENT_LINEAR_ARMS = ["MMSE-IRC (OAS)", "MMSE-IRC (OAS+MSE)", *DATA_ARMS]
COHERENT_DETECTORS = ["LMMSE", "OAMP", "EP", "K-best", "LFSD", "FlexCore"]


def intf_cmd(exe: Path, M: int, U: int, snr: int, ipwr: float, noise: str, prewhiten: str,
             methods: list[str], moments: str, threads: int, pilot_mode: str = "random") -> list[str]:
    """Campaign B command line (identical knobs and seed) plus `--shrinkage-moments`."""
    return [
        str(exe), "--radio", "mu1_fixture", "--channel", "cdl_c",
        "--estimator", "nonparametric_eb", "--noise", noise,
        "--csi", "estimated", "--ray-power", "equalized",
        "--snr-reference", "received", "--normal-priority",
        "--seed", irc.stage_c_mod.SEED, "--tb-acceptance", "crc_only",
        "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
        "--decoder-early-stop", "--ep-variance-floor", "0.01",
        "--transport-only", "--channel-backend", "tiled",
        "--threads", str(threads), "--mcs-table", "1",
        "--mcs-cycle", "10,13,16", "--antennas", str(M),
        "--users", str(U), "--snr-db", str(snr), "--slots", "1000",
        "--external-interferers", "2",
        "--interferer-power-db", str(ipwr),
        "--interferer-pilot-mode", pilot_mode,
        "--prewhiten", prewhiten,
        "--methods", ",".join(methods),
        *irc.stage_c_mod.KNOBS,
        "--fsd-full-levels", "2",
        "--linear-iterations", "8",
        "--oamp-iterations", "6",
        "--shrinkage-moments", moments,
    ]


def run_jobs(jobs: list[tuple[str, Path, list[str]]], workers: int) -> None:
    pending = [j for j in jobs if not j[1].exists()]
    print(f"{len(pending)} pending of {len(jobs)} jobs", flush=True)
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in futures.as_completed([pool.submit(irc.run_atomic_sim, *j) for j in pending]):
            fut.result()


def failed_by_method(path: Path) -> dict[str, int]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {m["name"]: int(m["failed_blocks"]) for m in doc["methods"]}


def phase_regression(exe: Path, threads: int) -> None:
    checks = [
        ("64x16_2intf_0dB", 64, 16, 0.0, "guard_interfered", 7, "inband_cov_models",
         ["MMSE-IRC (RBLW)", "MMSE-IRC (OAS)", "MMSE-IRC (OAS+MSE)"]),
        ("64x16_2intf_0dB", 64, 16, 0.0, "guard_interfered", 5, "prior_art_cov_models",
         ["MMSE-IRC (DD-Data+MSE)", "MMSE-IRC (SigCov-Sub+MSE)"]),
    ]
    report = []
    for tag, M, U, ipwr, noise, snr, sub, methods in checks:
        out = OUT / "regression_real" / tag / sub / f"main_{snr}dB.json"
        irc.run_atomic_sim(f"regression/{tag}/{sub}/{snr}dB", out,
                           intf_cmd(exe, M, U, snr, ipwr, noise, "none", methods, "real", threads))
        new, ref = failed_by_method(out), failed_by_method(REF / tag / sub / f"main_{snr}dB.json")
        for name in methods:
            report.append({"point": f"{tag}/{sub}/{snr}dB", "method": name,
                           "stored": ref[name], "rerun": new[name], "match": ref[name] == new[name]})
    (OUT / "regression_real.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in report:
        print(r, flush=True)
    if not all(r["match"] for r in report):
        raise SystemExit("Default real-moment rerun does not reproduce stored failure counts")


def linear_jobs(exe: Path, threads: int) -> list[tuple[str, Path, list[str]]]:
    jobs = []
    for tag, M, U, ipwr, noise, snrs in UNCOORDINATED:
        for snr in snrs:
            for sub, methods in (("inband_cov_models", PILOT_ARMS), ("prior_art_cov_models", DATA_ARMS)):
                jobs.append((f"complex/{tag}/{sub}/{snr}dB", OUT / tag / sub / f"main_{snr}dB.json",
                             intf_cmd(exe, M, U, snr, ipwr, noise, "none", methods, "complex", threads)))
            jobs.append((f"real/{tag}/prior_art_cov_models/{snr}dB",
                         OUT / "real_rerun" / tag / "prior_art_cov_models" / f"main_{snr}dB.json",
                         intf_cmd(exe, M, U, snr, ipwr, noise, "none", DATA_ARMS, "real", threads)))
    for snr in COHERENT_SNRS:
        for moments in ("complex", "real"):
            base = OUT if moments == "complex" else OUT / "real_rerun"
            jobs.append((f"{moments}/{COHERENT_TAG}/cov_models/{snr}dB", base / COHERENT_TAG / "cov_models" / f"main_{snr}dB.json",
                         intf_cmd(exe, 64, 16, snr, -4.5, "estimated", "none", COHERENT_LINEAR_ARMS, moments,
                                  threads, pilot_mode="coherent")))
    return jobs


def detector_jobs(exe: Path, threads: int) -> list[tuple[str, Path, list[str]]]:
    jobs = []
    for tag, M, U, ipwr, noise, snrs in UNCOORDINATED:
        for snr in snrs:
            jobs.append((f"complex/{tag}/prewhitened_all_methods/{snr}dB",
                         OUT / tag / "prewhitened_all_methods" / f"main_{snr}dB.json",
                         intf_cmd(exe, M, U, snr, ipwr, noise, "oas_mse", irc.ALL_PREWHITENED_METHODS,
                                  "complex", threads)))
    for snr in COHERENT_SNRS:
        for moments in ("complex", "real"):
            base = OUT if moments == "complex" else OUT / "real_rerun"
            jobs.append((f"{moments}/{COHERENT_TAG}/prew_dd_oas_mse/{snr}dB",
                         base / COHERENT_TAG / "prew_dd_oas_mse" / f"main_{snr}dB.json",
                         intf_cmd(exe, 64, 16, snr, -4.5, "estimated", "dd_oas_mse", COHERENT_DETECTORS, moments,
                                  threads, pilot_mode="coherent")))
    return jobs


def dd_detector_jobs(exe: Path, threads: int) -> list[tuple[str, Path, list[str]]]:
    """Six detectors behind DD-Data+MSE whitening on uncoordinated 64x16, real and complex."""
    tag, M, U, ipwr, noise, snrs = UNCOORDINATED[1]
    jobs = []
    for snr in snrs:
        for moments in ("complex", "real"):
            base = OUT if moments == "complex" else OUT / "real_rerun"
            jobs.append((f"{moments}/{tag}/prew_dd_oas_mse/{snr}dB",
                         base / tag / "prew_dd_oas_mse" / f"main_{snr}dB.json",
                         intf_cmd(exe, M, U, snr, ipwr, noise, "dd_oas_mse", COHERENT_DETECTORS, moments, threads)))
    return jobs


def psd_fix_jobs(exe: Path, threads: int) -> list[tuple[str, Path, list[str]]]:
    """16x8 data-domain arms (the only M = 2U case), real and complex, with the PSD-clamp fix."""
    tag, M, U, ipwr, noise, snrs = UNCOORDINATED[0]
    return [(f"psd_fix/{moments}/{tag}/prior_art_cov_models/{snr}dB",
             PSD_FIX / moments / tag / "prior_art_cov_models" / f"main_{snr}dB.json",
             intf_cmd(exe, M, U, snr, ipwr, noise, "none", DATA_ARMS, moments, threads))
            for snr in snrs for moments in ("complex", "real")]


def crossing_entry(curve: dict[int, dict[int, float]], mcs: int) -> dict:
    pts = {s: curve[s][mcs] for s in sorted(curve) if mcs in curve[s]}
    val = irc.stage_a_mod.crossing(pts)
    entry: dict = {"snr_db": None if val is None else round(val, 2)}
    if val is None and pts:
        best = min(pts, key=lambda s: (pts[s], s))
        entry.update({"lowest_bler": round(pts[best], 4), "lowest_snr": best})
    return entry


def phase_summary() -> None:
    """Compare real-moment (preserved) and complex-moment crossings for every re-run arm."""
    tags = [t[0] for t in UNCOORDINATED] + [COHERENT_TAG]
    # Skip the real-moment re-run folders themselves when enumerating complex-moment groups.
    summary: dict = {"configuration": {
        "real_reference": str(REF.relative_to(ROOT)).replace("\\", "/"),
        "seed": irc.stage_c_mod.SEED, "slots_per_point": 1000, "mcs": [10, 13, 16],
        "change": "--shrinkage-moments complex (RBLW/OAS weights for circular complex snapshots)",
    }, "scenarios": {}}
    for tag in tags:
        scen: dict = {}
        cdir = OUT / tag
        if not cdir.exists():
            continue
        for sub in sorted(p.name for p in cdir.iterdir() if p.is_dir()):
            fixed = (PSD_FIX / "complex" / tag / sub).exists() and (PSD_FIX / "real" / tag / sub).exists()
            cplx = irc.load_folder_method_curves((PSD_FIX / "complex" / tag / sub) if fixed else cdir / sub)
            rerun_dir = (PSD_FIX / "real" / tag / sub) if fixed else OUT / "real_rerun" / tag / sub
            ref_dir = rerun_dir if rerun_dir.exists() else REF / tag / sub
            real = irc.load_folder_method_curves(ref_dir)
            stored = irc.load_folder_method_curves(REF / tag / sub)
            pre_fix = irc.load_folder_method_curves(OUT / "real_rerun" / tag / sub) if fixed else {}
            for name, ccurve in cplx.items():
                rcurve = real.get(name, {})
                common = sorted(set(ccurve) & set(rcurve))
                row: dict = {"group": sub, "snrs_compared": common,
                             "real_reference": ("psd_fix_rerun" if fixed else "real_rerun")
                             if ref_dir == rerun_dir else "preserved"}
                if name in pre_fix:
                    row["pre_fix_real_rerun"] = {f"mcs{m}": crossing_entry(
                        {s: pre_fix[name][s] for s in common if s in pre_fix[name]}, m) for m in (10, 13, 16)}
                if ref_dir == rerun_dir and name in stored:
                    drift = {}
                    for mcs in (10, 13, 16):
                        a = crossing_entry({s: stored[name][s] for s in common if s in stored[name]}, mcs)
                        b = crossing_entry({s: rcurve[s] for s in common}, mcs)
                        drift[f"mcs{mcs}"] = {"preserved": a, "real_rerun": b}
                    row["preserved_vs_rerun"] = drift
                for mcs in (10, 13, 16):
                    rc = crossing_entry({s: rcurve[s] for s in common}, mcs)
                    cc = crossing_entry({s: ccurve[s] for s in common}, mcs)
                    delta = (None if rc["snr_db"] is None or cc["snr_db"] is None
                             else round(cc["snr_db"] - rc["snr_db"], 2))
                    row[f"mcs{mcs}"] = {"real": rc, "complex": cc, "delta_db": delta}
                scen[f"{sub} :: {name}"] = row
        summary["scenarios"][tag] = scen
    path = OUT / "complex_shrinkage_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["regression", "linear", "detectors", "dd_detectors", "psd_fix", "summary"])
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "regression":
        phase_regression(args.exe, args.threads)
    elif args.phase == "linear":
        run_jobs(linear_jobs(args.exe, args.threads), args.workers)
        phase_summary()
    elif args.phase == "detectors":
        run_jobs(detector_jobs(args.exe, args.threads), args.workers)
        phase_summary()
    elif args.phase == "dd_detectors":
        run_jobs(dd_detector_jobs(args.exe, args.threads), args.workers)
        phase_summary()
    elif args.phase == "psd_fix":
        exe = PSD_FIX_EXE if args.exe == DEFAULT_EXE else args.exe
        run_jobs(psd_fix_jobs(exe, args.threads), args.workers)
        phase_summary()
    else:
        phase_summary()


if __name__ == "__main__":
    main()
