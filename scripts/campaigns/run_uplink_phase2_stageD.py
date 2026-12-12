"""Phase 2 Stage D runner: channel robustness on CDL-A and CDL-D (middle loads).

Scope (docs/NR_UPLINK_PHASE2_PLAN.md, Stage D):

- Question: how sensitive is the detector ranking to rich NLOS scattering
  (CDL-A, 23 clusters, 100 ns delay spread) and strong Ricean LOS (CDL-D,
  model K = 9.0 dB from the unscaled TR 38.901 Table 7.7.1-4 powers, eq. 7.7.6-2;
  100 ns delay spread) relative to the CDL-C anchor and UMa NLOS?
- Configurations: middle load of each BS array size M <= 256
  (4x3, 16x8, 64x16, 256x24; 1024x48 if ``--max-m 1024``), on ``cdl_a`` and
  ``cdl_d``, with 16-QAM (MCS 10,13,16) and 64-QAM (MCS 17,20,23) -> 16
  configurations for M <= 256.
- Receivers, seed (19047623), adaptive 200-slot 4 dB pilot + 1,000-slot 1 dB
  main window + up to 3 open-side 1 dB extensions, cost guard, and executable
  (``tmp/opt_build_p5/nr_uplink_sim.exe`` with ``--transport-only`` and
  ``--channel-backend tiled``) match Stage C identically so crossings pair
  directly against ``Stage C`` ``cdl_c`` and ``uma_nlos``.

Usage (from the repository root)::

    python -I scripts/campaigns/run_uplink_phase2_stageD.py run --plan [--max-m 256]
    python -I scripts/campaigns/run_uplink_phase2_stageD.py run [--workers 2] [--max-m 256]
    python -I scripts/campaigns/run_uplink_phase2_stageD.py summary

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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage  # noqa: E402
import run_uplink_phase2_stageC as stage_c  # noqa: E402
import uplink_cost_guard as guard  # noqa: E402

ROOT = stage.ROOT
EXE = stage_c.EXE
STAGE_D = ROOT / "matlab" / "results" / "nr_uplink_phase2_stageD_2026-11-26"
CHANNELS = ("cdl_a", "cdl_d")
MODULATIONS = (4, 6)
MIDDLE_LOADS = {M: loads[1] for M, loads in stage_c.LOADS.items()}


def configurations(max_m: int, channels: tuple = CHANNELS, modulations: tuple = MODULATIONS) -> list[dict]:
    """Middle-load configurations across CDL-A and CDL-D for M <= max_m."""
    out = []
    for M, U in MIDDLE_LOADS.items():
        if M > max_m:
            continue
        for channel in channels:
            for qm in modulations:
                out.append({"channel": channel, "M": M, "U": U, "qm": qm})
    return out


def run(max_m: int, channels: tuple, modulations: tuple, workers: int, plan: bool) -> None:
    """Run (or with ``plan`` only predict) Stage D with the Stage C scheduler,
    job builders, guard check and slot counts; only the channels and the
    output folder differ.
    """
    stage.EXE = EXE
    model = guard.load_model("tiled")
    configs = configurations(max_m, channels, modulations)
    for c in configs:
        c["folder"] = STAGE_D / stage_c.config_name(c)
        c["folder"].mkdir(parents=True, exist_ok=True)

    total = 0.0
    for M in sorted({c["M"] for c in configs}):
        group = [c for c in configs if c["M"] == M]
        methods = {
            stage_c.config_name(c): stage_c.allowed(c, model, c["folder"] / "manifest.jsonl")
            for c in group
        }
        total += stage.run_config_group(
            f"Stage D M={M}", group, methods, stage_c.config_name,
            stage_c.pilot_jobs, stage_c.main_jobs, stage_c.check, stage_c.SLOTS, model, workers, plan
        )

    print(f"Predicted Stage D work: {total / 3600:.1f} guard CPU-hours "
          f"(about {total / 3600 / workers:.1f} h wall with {workers} workers before speedups)")


def summary() -> None:
    """Write stageD_crossings.json with paired CDL-C delta_db comparisons."""
    rows = []
    for folder in sorted(STAGE_D.glob("*/*x*_q*")):
        m = re.fullmatch(r"(\d+)x(\d+)_q(\d+)", folder.name)
        if not folder.is_dir() or not m:
            continue
        channel = folder.parent.name
        M, U, qm = map(int, m.groups())
        c = {"channel": channel, "M": M, "U": U, "qm": qm}
        if c not in configurations(max(stage_c.LOADS)):
            continue
        data = stage_c.curves(folder)
        cdlc_folder = stage_c.STAGE_C / f"cdl_c/{M}x{U}_q{qm}"
        cdlc_data = stage_c.curves(cdlc_folder) if cdlc_folder.exists() else {}
        cycle = [int(x) for x in stage_c.MODULATIONS[qm][1].split(",")]
        refused = {p.stem.removeprefix("refused-") for p in folder.glob("refused-*.json")}

        for method in stage_c.detectors_for(c):
            row = {"channel": channel, "M": M, "U": U, "qm": qm, "detector": method}
            if method.replace(" ", "") in refused:
                row["status"] = "not evaluated (cost)"
            else:
                curve = data.get(("main", method)) or {}
                both = {**data.get(("pilot", method), {}), **curve}
                ref_curve = cdlc_data.get(("main", method)) or {}
                for mcs in cycle[:U]:
                    value = stage.crossing(stage.per_class(curve, mcs))
                    ref_val = stage.crossing(stage.per_class(ref_curve, mcs))
                    row[f"mcs{mcs}_db"] = None if value is None else round(value, 2)
                    row[f"mcs{mcs}_vs_cdlc_db"] = (
                        None if (value is None or ref_val is None) else round(value - ref_val, 2)
                    )
                    per = stage.per_class(both, mcs)
                    if value is None and per:
                        best = min(per, key=lambda snr: (per[snr], snr))
                        row[f"mcs{mcs}_lowest_bler"] = round(per[best], 4)
                        row[f"mcs{mcs}_lowest_snr"] = best
                        row[f"mcs{mcs}_floor"] = stage_c.floored(per)
            rows.append(row)
        for method in stage_c.DETECTORS:
            if method not in stage_c.detectors_for(c):
                rows.append({"channel": channel, "M": M, "U": U, "qm": qm, "detector": method,
                             "status": "not evaluated (cost): SUMIS limited to U <= 8"})

    STAGE_D.mkdir(parents=True, exist_ok=True)
    (STAGE_D / "stageD_crossings.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows:
        values = row.get("status") or " ".join(
            f"{k[:-3].upper()}:{v!s:>6s}"
            + (f" (dCDLC {row[k[:-3] + '_vs_cdlc_db']:+.2f})"
               if row.get(k[:-3] + "_vs_cdlc_db") is not None else "")
            + (f" ({'floor' if row[k[:-3] + '_floor'] else 'lowest'} "
               f"{row[k[:-3] + '_lowest_bler']} at {row[k[:-3] + '_lowest_snr']} dB)"
               if k[:-3] + "_lowest_bler" in row else "")
            for k, v in row.items() if k.endswith("_db") and not k.endswith("_vs_cdlc_db")
        )
        print(f"{row['channel']:8s} {row['M']:4d}x{row['U']:<3d} q{row['qm']} {row['detector']:9s} {values}")


def main() -> None:
    """Command-line entry point: ``run`` (optionally ``--plan``, ``--root``) or ``summary``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["run", "summary"])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-m", type=int, default=256)
    parser.add_argument("--channels", default=",".join(CHANNELS))
    parser.add_argument("--modulations", default=",".join(str(q) for q in MODULATIONS))
    parser.add_argument("--root", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    global STAGE_D
    if args.root:
        STAGE_D = args.root.resolve()
    if args.stage == "summary":
        summary()
    else:
        run(args.max_m,
            tuple(args.channels.split(",")),
            tuple(int(q) for q in args.modulations.split(",")),
            args.workers,
            args.plan)


if __name__ == "__main__":
    main()
