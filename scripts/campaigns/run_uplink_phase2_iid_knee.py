"""Rerun the Phase 2 i.i.d. Rayleigh controls on a grid that resolves the waterfall.

The Additions i.i.d. controls (``run_uplink_phase2_additions.py``,
``IID_CONTROLS``) started at -4 dB (16-QAM) and +2 dB (64-QAM). Every detector
was already error-free there, so no 10% BLER threshold was resolved. This
runner keeps the same command line (``additions.build_cmd``: i.i.d. channel,
``iid_lmmse`` estimator, received SNR, NMS 0.75, 10 sweeps, seed 19047623,
build p7) and writes to a fresh directory:

1. ``pilot``: 200 slots per point on a 2 dB grid, wide enough to bracket every
   knee (16-QAM: -20..-4 dB, 64-QAM: -14..+2 dB).
2. ``main``: 1,000 slots per point at 1 dB, from 1 dB below the lowest pilot
   crossing to 1 dB above the highest, over every detector that crosses.
3. ``summary``: 10% BLER crossings per detector and MCS, written to
   ``iid_knee_crossings.json``.

Usage (from the repository root)::

    python -I scripts/campaigns/run_uplink_phase2_iid_knee.py pilot [--workers 2]
    python -I scripts/campaigns/run_uplink_phase2_iid_knee.py main [--workers 2]
    python -I scripts/campaigns/run_uplink_phase2_iid_knee.py summary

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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage  # noqa: E402
import run_uplink_phase2_additions as additions  # noqa: E402
import run_uplink_phase2_stageC as stage_c  # noqa: E402

ROOT = stage.ROOT
OUT = ROOT / "matlab" / "results" / "nr_uplink_phase2_iid_knee_2026-11-28"
METHODS = ["LMMSE", "EP", "OAMP", "AMP", "CG-LMMSE", "GS-LMMSE"]
CONFIGS = [(64, 8, 4), (64, 16, 4), (64, 8, 6), (64, 16, 6)]
PILOT_GRID = {4: list(range(-20, -3, 2)), 6: list(range(-14, 3, 2))}
PILOT_SLOTS = 200
MAIN_SLOTS = 1000


def folder(M: int, U: int, qm: int) -> Path:
    """Result folder of the i.i.d. control at M x U, qm bits per symbol."""
    return OUT / f"{M}x{U}_q{qm}"


def command(path: Path, M: int, U: int, qm: int, snr: int, slots: int) -> list[str]:
    """Simulator command of one i.i.d. case: the additions control command with ``slots`` slots."""
    cmd = additions.build_cmd(path, "iid", M, U, qm, snr, METHODS, linear_iters=3, oamp_iters=6)
    cmd[cmd.index("--slots") + 1] = str(slots)
    return cmd


def run_jobs(jobs: list[tuple[str, Path, list[str]]], workers: int) -> None:
    """Run the jobs whose JSON is missing, at most ``workers`` at a time (atomic writes via ``run_one``)."""
    pending = [j for j in jobs if not j[1].exists()]
    print(f"{len(jobs)} cases ({len(pending)} pending)", flush=True)
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in futures.as_completed([pool.submit(additions.run_one, *j) for j in pending]):
            fut.result()


def curves(path: Path, prefix: str) -> dict[str, dict[float, dict]]:
    """Read ``<prefix>_*dB.json`` files: {method: {snr: {mcs: BLER}}}."""
    out: dict[str, dict[float, dict]] = {}
    for p in sorted(path.glob(f"{prefix}_*dB.json")):
        doc = json.loads(p.read_text())
        snr = float(doc["unit_symbol_noise_snr_db"])
        for name, per_mcs in stage.class_per(doc).items():
            out.setdefault(name, {})[snr] = per_mcs  # {mcs: BLER}
    return out


def crossings(curve: dict[float, dict], qm: int) -> dict[int, float | None]:
    """10% BLER crossing of every MCS class of the qm cycle (None when not bracketed)."""
    cycle = [int(x) for x in stage_c.MODULATIONS[qm][1].split(",")]
    return {mcs: stage.crossing(stage.per_class(curve, mcs)) for mcs in cycle}


def main_window(M: int, U: int, qm: int) -> list[int]:
    """Main-pass SNR points: 1 dB steps from 1 dB below the lowest pilot
    crossing to 1 dB above the highest one, over all methods and classes.
    """
    found = [x for c in curves(folder(M, U, qm), "pilot").values()
             for x in crossings(c, qm).values() if x is not None]
    if not found:
        return []
    return list(range(math.floor(min(found)) - 1, math.ceil(max(found)) + 2))


def pilot(workers: int) -> None:
    """Run the pilot grid of every configuration (``PILOT_SLOTS`` slots per point)."""
    jobs = []
    for M, U, qm in CONFIGS:
        for snr in PILOT_GRID[qm]:
            out = folder(M, U, qm) / f"pilot_{snr}dB.json"
            jobs.append((f"pilot/{M}x{U}_q{qm}/{snr}dB", out, command(out, M, U, qm, snr, PILOT_SLOTS)))
    run_jobs(jobs, workers)


def main_pass(workers: int) -> None:
    """Run the main window of every configuration (``MAIN_SLOTS`` slots per point)."""
    jobs = []
    for M, U, qm in CONFIGS:
        window = main_window(M, U, qm)
        print(f"{M}x{U} q{qm}: main window {window}", flush=True)
        for snr in window:
            out = folder(M, U, qm) / f"main_{snr}dB.json"
            jobs.append((f"main/{M}x{U}_q{qm}/{snr}dB", out, command(out, M, U, qm, snr, MAIN_SLOTS)))
    run_jobs(jobs, workers)


def summary() -> None:
    """Write the crossings JSON and print one row per configuration and method.

    A class without a crossing reports its lowest BLER and that SNR.
    """
    rows = []
    for M, U, qm in CONFIGS:
        main = curves(folder(M, U, qm), "main")
        for method in METHODS:
            curve = main.get(method, {})
            row = {"M": M, "U": U, "qm": qm, "detector": method}
            for mcs, value in crossings(curve, qm).items():
                row[f"mcs{mcs}_db"] = None if value is None else round(value, 2)
                per = stage.per_class(curve, mcs)
                if value is None and per:
                    best = min(per, key=lambda s: (per[s], s))
                    row[f"mcs{mcs}_lowest_bler"] = round(per[best], 4)
                    row[f"mcs{mcs}_lowest_snr"] = best
            rows.append(row)
            print(f"{M:3d}x{U:<2d} q{qm} {method:9s} "
                  + " ".join(f"{k[:-3].upper()}:{v!s:>6s}" for k, v in row.items() if k.endswith("_db")))
    (OUT / "iid_knee_crossings.json").write_text(json.dumps(rows, indent=1) + "\n")


def run() -> None:
    """Command-line entry point: ``pilot``, ``main`` or ``summary``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["pilot", "main", "summary"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"pilot": lambda: pilot(args.workers), "main": lambda: main_pass(args.workers),
     "summary": summary}[args.stage]()


if __name__ == "__main__":
    run()
