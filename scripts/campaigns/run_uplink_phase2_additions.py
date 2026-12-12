"""Phase 2 Additions runner: CG-LMMSE, GS-LMMSE, SVD-OAMP, AMP, and large-U SUMIS.

Scope:

1. **Singularity-free O(U^3) SUMIS (n_s = 3) at U in {16, 24}**:
   Eliminates the historical ``U <= 8`` cost cap by evaluating ``SUMIS`` on
   exact paired Stage C ``main`` SNR grids (seed 19047623, 1,000 slots/SNR) for
   ``16x16`` (QPSK, 16-QAM full-load immunity check), ``64x16`` (QPSK, 16-QAM,
   64-QAM), and ``256x24`` (QPSK, 16-QAM, 64-QAM) across ``cdl_c`` and ``uma_nlos``.
2. **Inversion-free Iterative Soft-LMMSE (CG-LMMSE, GS-LMMSE at T = 3, 4, 8) and
   Message-Passing Detectors (per-tone SVD-OAMP, matrix-free AMP at I = 6)**:
   Evaluated on paired Stage C / Stage D 1,000-slot SNR grids across array sizes
   ``4x3`` through ``256x48``, loads up to ``U = M`` (``16x16``), and channels
   ``cdl_c``, ``uma_nlos``, ``cdl_a``, and ``cdl_d``.
3. **Flat i.i.d. Rayleigh Control (``64x8``, ``64x16``; unpaired)**:
   Evaluates ``LMMSE,EP,OAMP,AMP,CG-LMMSE,GS-LMMSE`` on ``--channel iid``
   (``--estimator iid_lmmse``) to test side-by-side whether ``AMP``, which
   assumes i.i.d. (Marchenko-Pastur) channel statistics, converges there while
   diverging on spatially correlated 3GPP multipath channels, and how close
   ``SVD-OAMP`` comes to EP on each channel.

Usage (from the repository root)::

    python -I python/run_uplink_phase2_additions.py run --plan
    python -I python/run_uplink_phase2_additions.py run [--workers 2]
    python -I python/run_uplink_phase2_additions.py summary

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
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage  # noqa: E402
import run_uplink_phase2_stageC as stage_c  # noqa: E402
import run_uplink_phase2_stageD as stage_d  # noqa: E402

ROOT = stage.ROOT
EXE = ROOT / "tmp" / "opt_build_p7" / "isac_nr_uplink_sim.exe"
OUT_ROOT = ROOT / "matlab" / "results" / "nr_uplink_phase2_additions_2026-11-26"
SEED = stage_c.SEED
SLOTS = stage_c.SLOTS

SUMIS_ANCHORS = [
    ("cdl_c", 16, 16, 2), ("cdl_c", 16, 16, 4),
    ("cdl_c", 64, 16, 2), ("cdl_c", 64, 16, 4), ("cdl_c", 64, 16, 6),
    ("cdl_c", 256, 24, 2), ("cdl_c", 256, 24, 4), ("cdl_c", 256, 24, 6),
]

ITERATIVE_ANCHORS = [
    # CDL-C scaling + full-load sweep (M = 4 .. 256, low/mid/high/full loads)
    ("cdl_c", 4, 3, 4), ("cdl_c", 4, 3, 6),
    ("cdl_c", 16, 4, 4), ("cdl_c", 16, 4, 6),
    ("cdl_c", 16, 8, 4), ("cdl_c", 16, 8, 6),
    ("cdl_c", 16, 16, 2), ("cdl_c", 16, 16, 4),
    ("cdl_c", 64, 8, 4), ("cdl_c", 64, 8, 6),
    ("cdl_c", 64, 16, 4), ("cdl_c", 64, 16, 6),
    ("cdl_c", 64, 24, 4), ("cdl_c", 64, 24, 6),
    ("cdl_c", 256, 12, 4), ("cdl_c", 256, 12, 6),
    ("cdl_c", 256, 24, 4), ("cdl_c", 256, 24, 6),
    ("cdl_c", 256, 48, 4),
    # Cross-channel middle-load robustness (floor-free UMa NLOS 16x8 16-QAM, CDL-A, CDL-D;
    # floored UMa NLOS qm>=6 / U>=16 excluded due to beyond-CP & 4-FD-OCC pilot aliasing)
    ("uma_nlos", 16, 8, 4),
    ("cdl_a", 16, 8, 4), ("cdl_a", 16, 8, 6),
    ("cdl_a", 64, 16, 4), ("cdl_a", 64, 16, 6),
    ("cdl_d", 16, 8, 4), ("cdl_d", 16, 8, 6),
    ("cdl_d", 64, 16, 4), ("cdl_d", 64, 16, 6),
]

# Unfaded i.i.d. Rayleigh controls for AMP vs SVD-OAMP vs EP vs LMMSE
IID_CONTROLS = [
    ("iid", 64, 8, 4, list(range(-6, 5))),
    ("iid", 64, 8, 6, list(range(0, 11))),
    ("iid", 64, 16, 4, list(range(-4, 7))),
    ("iid", 64, 16, 6, list(range(2, 13))),
]


def reference_snrs(channel: str, M: int, U: int, qm: int) -> list[int]:
    """Read the exact 1 dB ``main_*.json`` SNR points used in Stage C or Stage D."""
    base = stage_d.STAGE_D if channel in ("cdl_a", "cdl_d") else stage_c.STAGE_C
    folder = base / f"{channel}/{M}x{U}_q{qm}"
    snrs = []
    for path in folder.glob("main_*dB.json"):
        m = re.fullmatch(r"main_(-?\d+)dB", path.stem)
        if m:
            snrs.append(int(m.group(1)))
    if snrs:
        return sorted(set(snrs))
    # Fallback default window if Stage D is still completing when planned
    table, _ = stage_c.MODULATIONS[qm][:2]
    center = int(round(8 + 3 * (qm - 4) - 8 * (M / U >= 4)))
    return list(range(center - 5, center + 6))


def build_cmd(out_json: Path, channel: str, M: int, U: int, qm: int, snr_db: int,
              methods: list[str], linear_iters: int = 3, oamp_iters: int = 6) -> list[str]:
    """Full simulator command for one additions case.

    Named channels reuse ``stage_c.args_for`` exactly, so every record pairs
    slot-by-slot with Stage C / Stage D; only the CG/GS-LMMSE iteration
    count T and the OAMP/AMP iteration count are added. ``channel == "iid"``
    builds the separate, unpaired flat i.i.d. Rayleigh control instead.
    """
    out_csv = out_json.with_name(f"{out_json.stem}_users.csv")
    if channel != "iid":
        # Exact Stage C / Stage D pairing via stage_c.args_for (mu1_fixture,
        # received SNR, 10 LDPC iterations, equalized ray power, crc_only, Stage C KNOBS).
        c_cfg = {"channel": channel, "M": M, "U": U, "qm": qm}
        return [
            str(EXE),
            *stage_c.args_for(c_cfg, snr_db, SLOTS, methods),
            "--linear-iterations", str(linear_iters),
            "--oamp-iterations", str(oamp_iters),
            "--output", str(out_json),
            "--user-records", str(out_csv),
        ]
    # Unpaired flat i.i.d. Rayleigh control (cannot use frequency_lmmse or a named radio)
    table, cycle = stage_c.MODULATIONS[qm][:2]
    return [
        str(EXE),
        "--channel", "iid",
        "--estimator", "iid_lmmse",
        "--noise", "estimated",
        "--csi", "estimated",
        "--snr-reference", "received",
        "--normal-priority",
        "--seed", str(SEED),
        "--tb-acceptance", "crc_only",
        "--ldpc-rule", "nms",
        "--min-sum-factor", "0.75",
        "--decoder-early-stop",
        "--ep-variance-floor", "0.01",
        "--transport-only",
        "--mcs-table", str(table),
        "--mcs-cycle", cycle,
        "--antennas", str(M),
        "--users", str(U),
        "--snr-db", str(snr_db),
        "--slots", str(SLOTS),
        "--methods", ",".join(methods),
        *stage_c.KNOBS,
        "--fsd-full-levels", str(stage_c.lfsd_levels(qm)),
        "--linear-iterations", str(linear_iters),
        "--oamp-iterations", str(oamp_iters),
        "--output", str(out_json),
        "--user-records", str(out_csv),
    ]


def verify_lmmse_pairing(channel: str, M: int, U: int, qm: int, snr: int, add_csv: Path) -> None:
    """Assert that coded LMMSE per-UE outcomes in an Additions anchor match Stage C/D."""
    base = stage_d.STAGE_D if channel in ("cdl_a", "cdl_d") else stage_c.STAGE_C
    ref_csv = base / channel / f"{M}x{U}_q{qm}" / f"main_{snr}dB_users.csv"
    if not ref_csv.exists() or not add_csv.exists():
        return

    def coded_fields(line: str) -> list[str]:
        # Column 8 (`uncoded_bit_errors`) is 0 under `--transport-only` (p5+) and
        # populated in pre-p5 Stage C runs; all 10 coded transport/CRC columns must match.
        """User-record CSV fields that must match for paired LMMSE (all except column 8)."""
        cols = line.split(",")
        return cols[:8] + cols[9:]

    add_lmmse = [coded_fields(ln) for ln in add_csv.read_text().splitlines() if ",LMMSE," in ln]
    ref_lmmse = [coded_fields(ln) for ln in ref_csv.read_text().splitlines() if ",LMMSE," in ln]
    if ref_lmmse and add_lmmse != ref_lmmse:
        raise RuntimeError(
            f"Pairing check FAILED for {channel} {M}x{U} q{qm} @ {snr} dB: "
            f"Additions coded LMMSE per-UE records differ from {ref_csv}"
        )


def run_one(label: str, out_json: Path, cmd: list[str],
            pair_check: tuple[str, int, int, int, int] | None = None) -> float:
    """Run one case atomically unless its JSON exists; return the wall seconds.

    The simulator writes temporary JSON/CSV files that are renamed only
    after success, so an interrupted run leaves no output that would be
    reused. With ``pair_check`` the LMMSE user records are then compared
    with the Stage C / Stage D record at the same configuration and SNR.
    """
    if out_json.exists():
        return 0.0
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv = out_json.with_name(f"{out_json.stem}_users.csv")
    tmp_json = out_json.with_suffix(".tmp.json")
    tmp_csv = out_json.with_name(f"{out_json.stem}.tmp_users.csv")
    tmp_json.unlink(missing_ok=True)
    tmp_csv.unlink(missing_ok=True)
    cmd_tmp = list(cmd)
    cmd_tmp[cmd_tmp.index("--output") + 1] = str(tmp_json)
    cmd_tmp[cmd_tmp.index("--user-records") + 1] = str(tmp_csv)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd_tmp, cwd=ROOT, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tmp_json.unlink(missing_ok=True)
        tmp_csv.unlink(missing_ok=True)
        raise RuntimeError(f"{label} failed ({proc.returncode}): {proc.stderr.strip()}")
    if out_csv.exists():
        out_csv.unlink()
    tmp_csv.replace(out_csv)
    tmp_json.replace(out_json)
    if pair_check is not None:
        verify_lmmse_pairing(*pair_check, out_csv)
    print(f"{time.strftime('%H:%M:%S')} {label}: {dt:.2f} s", flush=True)
    return dt


def collect_jobs() -> list[tuple[str, Path, list[str], tuple[str, int, int, int, int] | None]]:
    """All additions cases as (label, output JSON, command, pair_check) tuples:

    1. large-U SUMIS on the Stage C main grids,
    2. CG/GS-LMMSE at T = 3, 4 and 8 and SVD-OAMP/AMP at 6 iterations,
    3. the unpaired i.i.d. Rayleigh controls.

    LMMSE is added to the first SNR point of each paired set so that the
    pairing can be checked.
    """
    jobs: list[tuple[str, Path, list[str], tuple[str, int, int, int, int] | None]] = []
    # 1. Uncapped O(U^3) SUMIS at U in {16, 24} (paired with Stage C)
    for channel, M, U, qm in SUMIS_ANCHORS:
        folder = OUT_ROOT / "sumis_largeU" / channel / f"{M}x{U}_q{qm}"
        snrs = reference_snrs(channel, M, U, qm)
        for idx, snr in enumerate(snrs):
            out = folder / f"main_{snr}dB.json"
            # Include LMMSE on the first SNR point to verify per-UE record identity against Stage C
            methods = ["LMMSE", "SUMIS"] if idx == 0 else ["SUMIS"]
            pair_chk = (channel, M, U, qm, snr) if idx == 0 else None
            cmd = build_cmd(out, channel, M, U, qm, snr, methods)
            jobs.append((f"sumis/{channel}/{M}x{U}_q{qm}/{snr}dB", out, cmd, pair_chk))

    # 2. CG-LMMSE (T=3,4,8), GS-LMMSE (T=3,4,8), SVD-OAMP (I=6), AMP (I=6) (paired with Stage C / D)
    for channel, M, U, qm in ITERATIVE_ANCHORS:
        snrs = reference_snrs(channel, M, U, qm)
        folder_t3 = OUT_ROOT / "iter_t3" / channel / f"{M}x{U}_q{qm}"
        folder_t4 = OUT_ROOT / "iter_t4" / channel / f"{M}x{U}_q{qm}"
        folder_t8 = OUT_ROOT / "iter_t8" / channel / f"{M}x{U}_q{qm}"
        for idx, snr in enumerate(snrs):
            out3 = folder_t3 / f"main_{snr}dB.json"
            m3 = ["LMMSE", "CG-LMMSE", "GS-LMMSE", "OAMP", "AMP"] if idx == 0 else ["CG-LMMSE", "GS-LMMSE", "OAMP", "AMP"]
            pair_chk = (channel, M, U, qm, snr) if idx == 0 else None
            cmd3 = build_cmd(out3, channel, M, U, qm, snr, m3, linear_iters=3, oamp_iters=6)
            jobs.append((f"iter_t3/{channel}/{M}x{U}_q{qm}/{snr}dB", out3, cmd3, pair_chk))

            out4 = folder_t4 / f"main_{snr}dB.json"
            cmd4 = build_cmd(out4, channel, M, U, qm, snr,
                             ["CG-LMMSE", "GS-LMMSE"], linear_iters=4, oamp_iters=6)
            jobs.append((f"iter_t4/{channel}/{M}x{U}_q{qm}/{snr}dB", out4, cmd4, None))

            out8 = folder_t8 / f"main_{snr}dB.json"
            cmd8 = build_cmd(out8, channel, M, U, qm, snr,
                             ["CG-LMMSE", "GS-LMMSE"], linear_iters=8, oamp_iters=6)
            jobs.append((f"iter_t8/{channel}/{M}x{U}_q{qm}/{snr}dB", out8, cmd8, None))

    # 3. Separate unpaired flat i.i.d. Rayleigh control (AMP vs OAMP vs EP vs LMMSE vs CG/GS)
    for channel, M, U, qm, snrs in IID_CONTROLS:
        folder = OUT_ROOT / "iid_control" / channel / f"{M}x{U}_q{qm}"
        for snr in snrs:
            out = folder / f"main_{snr}dB.json"
            cmd = build_cmd(out, channel, M, U, qm, snr,
                            ["LMMSE", "EP", "OAMP", "AMP", "CG-LMMSE", "GS-LMMSE"],
                            linear_iters=3, oamp_iters=6)
            jobs.append((f"iid/{M}x{U}_q{qm}/{snr}dB", out, cmd, None))
    return jobs


def run(workers: int, plan: bool) -> None:
    """List the cases (``plan``) or run the pending ones with ``workers`` processes."""
    if not plan and not EXE.exists():
        raise FileNotFoundError(f"Build opt_build_p7 binary first: {EXE}")
    jobs = collect_jobs()
    pending = [j for j in jobs if not j[1].exists()]
    print(f"Phase 2 Additions: {len(jobs)} total cases ({len(pending)} pending)", flush=True)
    if plan or not pending:
        return
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_one, label, out, cmd, pchk) for label, out, cmd, pchk in pending]
        for fut in futures.as_completed(futs):
            fut.result()


def load_method_curves(folder: Path, suffix: str = "") -> tuple[dict[str, dict[float, dict]], dict[str, list[tuple[float, float]]]]:
    """Read ``main_*dB.json`` files in ``folder``.

    Returns ({method+suffix: {snr: {mcs: BLER}}}, {method+suffix: [(setup
    ms, detection ms), ...]}); the timings are host measurements, kept as
    context only.
    """
    per_out: dict[str, dict[float, dict]] = {}
    ms_out: dict[str, list[tuple[float, float]]] = {}
    if not folder.exists():
        return per_out, ms_out
    for path in sorted(folder.glob("main_*dB.json")):
        doc = json.loads(path.read_text())
        snr = float(doc["unit_symbol_noise_snr_db"])
        cper = stage.class_per(doc)
        for m in doc["methods"]:
            key = m["name"] + suffix
            if m["name"] in cper:
                per_out.setdefault(key, {})[snr] = cper[m["name"]]
            ms_out.setdefault(key, []).append((float(m["setup_ms_mean"]), float(m["coded_processing_ms_mean"])))
    return per_out, ms_out


def summarize_config(channel: str, M: int, U: int, qm: int,
                     curves: dict[str, dict[float, dict]],
                     timings: dict[str, list[tuple[float, float]]],
                     *, paired: bool = True) -> list[dict]:
    """Crossing rows for one configuration: per detector and MCS class the 10%
    crossing, or the lowest BLER, its SNR and the floor flag when the curve
    does not cross; plus the mean host setup and detection times.
    """
    cycle = [int(x) for x in stage_c.MODULATIONS[qm][1].split(",")]
    rows = []
    for det, curve in curves.items():
        if not curve:
            continue
        row: dict = {
            "channel": channel, "M": M, "U": U, "qm": qm,
            "detector": det, "paired_with_stage_cd": paired,
        }
        for mcs in cycle[:U]:
            per = stage.per_class(curve, mcs)
            val = stage.crossing(per)
            row[f"mcs{mcs}_db"] = None if val is None else round(val, 2)
            if val is None and per:
                best = min(per, key=lambda s: (per[s], s))
                row[f"mcs{mcs}_lowest_bler"] = round(per[best], 4)
                row[f"mcs{mcs}_lowest_snr"] = best
                row[f"mcs{mcs}_floor"] = stage_c.floored(per)
        ms_list = timings.get(det, [])
        row["setup_ms_mean"] = round(sum(x[0] for x in ms_list) / max(len(ms_list), 1), 3)
        row["detect_ms_mean"] = round(sum(x[1] for x in ms_list) / max(len(ms_list), 1), 3)
        rows.append(row)
    return rows


def summary() -> None:
    """Write ``additions_crossings.json`` and print it.

    Paired configurations merge the Stage C / Stage D references with the
    new detectors (CG/GS-LMMSE labelled by T); the i.i.d. controls are
    listed separately and flagged as unpaired.
    """
    all_rows: list[dict] = []
    # Merge baseline Stage C / Stage D references with new methods for direct comparison
    configs = sorted(set(SUMIS_ANCHORS + ITERATIVE_ANCHORS))
    for channel, M, U, qm in configs:
        base_root = stage_d.STAGE_D if channel in ("cdl_a", "cdl_d") else stage_c.STAGE_C
        merged: dict[str, dict[float, dict]] = {}
        merged_ms: dict[str, list[tuple[float, float]]] = {}
        base_curves, base_ms = load_method_curves(base_root / channel / f"{M}x{U}_q{qm}")
        for ref_det in ("LMMSE", "EP", "LFSD", "FlexCore", "STS-SD", "K-best"):
            if ref_det in base_curves:
                merged[ref_det] = base_curves[ref_det]
                merged_ms[ref_det] = base_ms.get(ref_det, [])
        sumis_c, sumis_ms = load_method_curves(OUT_ROOT / "sumis_largeU" / channel / f"{M}x{U}_q{qm}")
        for k, v in sumis_c.items():
            if k != "LMMSE":
                merged[k] = v
                merged_ms[k] = sumis_ms.get(k, [])
        t3, t3_ms = load_method_curves(OUT_ROOT / "iter_t3" / channel / f"{M}x{U}_q{qm}")
        for k, v in t3.items():
            if k == "LMMSE":
                continue
            label = f"{k} (T=3)" if k in ("CG-LMMSE", "GS-LMMSE") else k
            merged[label] = v
            merged_ms[label] = t3_ms.get(k, [])
        t4, t4_ms = load_method_curves(OUT_ROOT / "iter_t4" / channel / f"{M}x{U}_q{qm}")
        for k, v in t4.items():
            merged[f"{k} (T=4)"] = v
            merged_ms[f"{k} (T=4)"] = t4_ms.get(k, [])
        t8, t8_ms = load_method_curves(OUT_ROOT / "iter_t8" / channel / f"{M}x{U}_q{qm}")
        for k, v in t8.items():
            merged[f"{k} (T=8)"] = v
            merged_ms[f"{k} (T=8)"] = t8_ms.get(k, [])
        all_rows.extend(summarize_config(channel, M, U, qm, merged, merged_ms, paired=True))

    for channel, M, U, qm, _ in IID_CONTROLS:
        iid_curves, iid_ms = load_method_curves(OUT_ROOT / "iid_control" / channel / f"{M}x{U}_q{qm}")
        renamed = {
            (f"{k} (T=3)" if k in ("CG-LMMSE", "GS-LMMSE") else k): v
            for k, v in iid_curves.items()
        }
        renamed_ms = {
            (f"{k} (T=3)" if k in ("CG-LMMSE", "GS-LMMSE") else k): v
            for k, v in iid_ms.items()
        }
        all_rows.extend(summarize_config(channel, M, U, qm, renamed, renamed_ms, paired=False))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "additions_crossings.json").write_text(json.dumps(all_rows, indent=1) + "\n")
    for r in all_rows:
        vals = " ".join(
            f"{k[:-3].upper()}:{r[k]!s:>6s}"
            + (f" ({'floor' if r.get(k[:-3] + '_floor') else 'low'} {r[k[:-3] + '_lowest_bler']}@{r[k[:-3] + '_lowest_snr']:.0f}dB)"
               if k[:-3] + "_lowest_bler" in r else "")
            for k in r if k.endswith("_db")
        )
        tag = "" if r["paired_with_stage_cd"] else " [unpaired i.i.d. control]"
        print(f"{r['channel']:8s} {r['M']:3d}x{r['U']:<2d} q{r['qm']} {r['detector']:15s}{tag} "
              f"[setup {r['setup_ms_mean']:5.2f} ms, det {r['detect_ms_mean']:6.2f} ms] {vals}")


def main() -> None:
    """Command-line entry point: ``run`` (optionally ``--plan``) or ``summary``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["run", "summary"])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "summary":
        summary()
    else:
        run(args.workers, args.plan)


if __name__ == "__main__":
    main()
