"""Phase 2 Stage C runner: the (M, U, modulation, channel) regime matrix.

Matrix (docs/NR_UPLINK_PHASE2_PLAN.md, agreed 22 Nov 2026):

- M = 4, 16, 64, 256 (M = 1024 is decided later from the trend; ``--max-m``),
  loads 2,3,4 / 4,8,16 / 8,16,24 / 12,24,48 (and 24,48,64 at M = 1024).
- QPSK, 16-QAM and 64-QAM at every load; 256-QAM (MCS Table 2) at the low
  and middle load of each M.
- CDL-C and UMa NLOS here. Trimmed 23 Nov 2026 (user decision, run time):
  UMa NLOS 64-QAM only at the middle load of each M, which keeps every
  configuration of the max-log/Jacobian comparison available on both
  channels. CDL-A and CDL-D (middle load, 16/64-QAM) are
  Stage D.

Receivers at the Stage B/C settings (user decisions, 23 Nov 2026): LMMSE,
EP (6 iterations, floor 0.01), SUMIS (n_s = 3, U <= 8 only), LFSD p = 2
for QPSK and 16-QAM but p = 1 for 64- and 256-QAM (p = 2 expands Q^2 =
4,096 or 65,536 leaves per RE: about 140 of 411 guard CPU-hours, and
refused outright at 16 configurations),
K-best K = 32, FlexCore P = 128, STS-SD budget 256, all tree detectors
max-log; Exact APP where Q^U <= 4,096. Decoder NMS 0.75, at most 10
iterations, early stop. DM-RS estimated CSI, received-SNR convention,
2 PRB, seed 19047623.

Build ``tmp/opt_build_p7`` (per-UE CRC outcomes identical on the compared cases
3x4, 16x4, 16x8, and 256x48 against ``tmp/opt_build_p3`` / ``tmp/opt_build_p5``;
STS-SD and SUMIS LLRs equal to rounding), cost guard model ``tiled``.

Flow per configuration (each step resumable; existing JSONs are reused):

1. Pilot: 200 slots on a 4 dB grid per modulation; extended by 4 dB on an
   open side (up to 4 times) until every detector's lowest and highest MCS
   crossing is bracketed or the SNR limit is reached.
2. Main: 1,000 slots, 1 dB steps from each detector's lowest-MCS pilot
   crossing - 1 dB to its highest-MCS crossing + 1 dB. A case holds every
   detector whose window contains that SNR, so they share slots.
3. Extension: up to three passes add a 1 dB point on an open side.

Every case passes the cost guard first. A detector refused on its own is
recorded as "not evaluated (cost)" for that configuration. If a combined
case is refused, its detectors run as separate cases. Configurations run by
M ascending, two workers, longest case first within a step.

Usage (from the repository root)::

    python -I python/run_uplink_phase2_stageC.py run --plan [--max-m 256]
    python -I python/run_uplink_phase2_stageC.py run [--workers 2] [--max-m 256] [--channels cdl_c,uma_nlos] [--modulations 2,4,6]
    python -I python/run_uplink_phase2_stageC.py summary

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
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage  # noqa: E402
import uplink_cost_guard as guard  # noqa: E402

ROOT = stage.ROOT
EXE = ROOT / "tmp" / "opt_build_p7" / "isac_nr_uplink_sim.exe"
STAGE_C = ROOT / "matlab" / "results" / "nr_uplink_phase2_stageC_2026-11-23"
SEED = stage.SEED
SLOTS = 1000
PILOT_SLOTS = 200
CSI = "estimated"
MAX_CASE_SECONDS = 4 * 3600
SNR_LIMITS = (-30, 60)
WIDE_WINDOW_DB = 12  # windows wider than this keep only the points around each crossing

LOADS = {4: (2, 3, 4), 16: (4, 8, 16), 64: (8, 16, 24), 256: (12, 24, 48), 1024: (24, 48, 64)}
# qm -> (MCS table, MCS cycle, pilot grid)
MODULATIONS = {
    2: (1, "4,6,9", list(range(-24, 13, 4))),
    4: (1, "10,13,16", list(range(-16, 25, 4))),
    6: (1, "17,20,23", list(range(-8, 33, 4))),
    8: (2, "20,23,26", list(range(0, 45, 4))),
}
CHANNELS = ("cdl_c", "uma_nlos")
DETECTORS = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
KNOBS = ["--kbest-list", "32", "--flexcore-paths", "128",
         "--sphere-node-budget", "256", "--sumis-subspace", "3", "--ep-iterations", "6",
         "--tree-llr", "maxlog"]
GUARD_KNOBS = {"kbest_list": 32, "flexcore_paths": 128, "sphere_node_budget": 256,
               "sumis_subspace": 3, "ep_iterations": 6}
COMMON = ["--radio", "mu1_fixture", "--estimator", "frequency_lmmse", "--noise", "estimated",
          "--ray-power", "equalized", "--normal-priority", "--seed", SEED, "--tb-acceptance", "crc_only",
          "--ldpc-rule", "nms", "--min-sum-factor", "0.75", "--decoder-early-stop",
          "--ep-variance-floor", "0.01", "--snr-reference", "received", "--csi", CSI,
          "--channel-backend", "tiled", "--transport-only"]


def lfsd_levels(qm: int) -> int:
    """LFSD full-expansion levels: 2 up to 16-QAM, 1 for 64/256-QAM (bounds the 64^2 fan-out)."""
    return 2 if qm <= 4 else 1


def configurations(max_m: int, channels: tuple, modulations: tuple = tuple(MODULATIONS)) -> list:
    """Stage C configurations (channel, M, U, qm) up to ``max_m`` antennas.

    Three loads per array; 256-QAM only at the low and middle loads; UMa
    NLOS trimmed to the middle load at 64-QAM and dropped at 256-QAM (user
    decisions recorded in the comments below).
    """
    out = []
    for M, loads in LOADS.items():
        if M > max_m:
            continue
        for channel in channels:
            for qm in modulations:
                for index, U in enumerate(loads):
                    if qm == 8 and index == 2:
                        continue  # 256-QAM at the low and middle load only
                    if channel == "uma_nlos" and qm == 8:
                        continue  # trimmed (user decision, 27 Nov 2026): UMa NLOS floors at >=64-QAM due to beyond-CP power
                    if channel == "uma_nlos" and qm == 6 and index != 1:
                        continue  # trimmed (user decision, 23 Nov 2026): UMa 64-QAM at the middle load only
                    out.append({"channel": channel, "M": M, "U": U, "qm": qm})
    return out


def config_name(c: dict) -> str:
    """Result folder name of a configuration: ``<channel>/<M>x<U>_q<qm>``."""
    return f"{c['channel']}/{c['M']}x{c['U']}_q{c['qm']}"


def detectors_for(c: dict) -> list:
    """Detectors evaluated at configuration ``c``: SUMIS only for U <= 8, and
    Exact APP only while (2^qm)^U is within the guard's ``APP_LIMIT``.
    """
    chosen = [d for d in DETECTORS if d != "SUMIS" or c["U"] <= stage.SUMIS_MAX_USERS]
    if (2 ** c["qm"]) ** c["U"] <= guard.APP_LIMIT:
        chosen.append("Exact APP")
    return chosen


def classes(c: dict) -> tuple:
    # UE i gets cycle[i % 3]; with U = 2 the highest class has no UE.
    """Lowest and highest MCS class present at ``c`` (the classes that set the SNR window)."""
    cycle = [int(x) for x in MODULATIONS[c["qm"]][1].split(",")][:c["U"]]
    return cycle[0], cycle[-1]


def args_for(c: dict, snr: int, slots: int, methods: list) -> list:
    """Simulator arguments (without output paths) for configuration ``c`` at one SNR point."""
    table, cycle, _ = MODULATIONS[c["qm"]]
    return [*COMMON, "--channel", c["channel"], "--mcs-table", str(table), "--mcs-cycle", cycle,
            "--antennas", str(c["M"]), "--users", str(c["U"]), "--snr-db", str(snr),
            "--slots", str(slots), "--methods", ",".join(methods), *KNOBS,
            "--fsd-full-levels", str(lfsd_levels(c["qm"]))]


def check(c: dict, slots: int, methods: list, model: dict) -> dict:
    """Guard result for one Stage C case, using the fitted ``model``, with the
    timeout widened threefold (64-QAM cases ran up to 3x the prediction).
    """
    case = {"antennas": c["M"], "users": c["U"], "qm": c["qm"], "slots": slots, "methods": methods,
            "channel": c["channel"], **GUARD_KNOBS, "fsd_full_levels": lfsd_levels(c["qm"])}
    result = guard.check(case, max_seconds=MAX_CASE_SECONDS, model=model)
    # 64-QAM cases ran 1.5-3x the prediction (STS-SD at budget 256 and low
    # SNR), close to the guard's 4x timeout; widen it so they are not killed.
    result["timeout_seconds"] *= 3
    return result


NAME = re.compile(r"(?P<kind>pilot|main)(?:x\d+)?(?:-[A-Za-z]+)?_(?P<snr>-?\d+)dB")


def curves(folder: Path) -> dict:
    """{(kind, method): {snr: {mcs: per}}}; main files merge across passes and splits."""
    data = defaultdict(dict)
    for path in folder.glob("*.json"):
        match = NAME.fullmatch(path.stem)
        if not match:
            continue
        result = json.loads(path.read_text())
        for method, per in stage.class_per(result).items():
            data[(match["kind"], method)][int(match["snr"])] = per
    return data


def allowed(c: dict, model: dict, log: Path) -> list:
    """Detectors whose own main case passes the guard; refusals are logged once."""
    keep = []
    for method in detectors_for(c):
        result = check(c, SLOTS, [method], model)
        if result["refused"]:
            marker = c["folder"] / f"refused-{method.replace(' ', '')}.json"
            if not marker.exists():
                entry = {"name": method, "status": "not evaluated (cost)", "reasons": result["refused"]}
                marker.write_text(json.dumps(entry) + "\n")
                with log.open("a") as handle:
                    handle.write(json.dumps(entry) + "\n")
        else:
            keep.append(method)
    return keep


def jobs_at(c: dict, kind: str, snr: int, slots: int, methods: list, model: dict) -> list:
    """One case with all methods, or one case per method if the combined case is refused."""
    log = c["folder"] / "manifest.jsonl"
    combined = check(c, slots, methods, model)
    if not combined["refused"] or len(methods) == 1:
        return [(c["folder"], f"{kind}_{snr}dB", args_for(c, snr, slots, methods), combined, log)]
    return [(c["folder"], f"{kind}-{re.sub('[^A-Za-z]', '', m)}_{snr}dB", args_for(c, snr, slots, [m]),
             check(c, slots, [m], model), log) for m in methods]


def floored(per_snr: dict) -> bool:
    """BLER no longer falls with SNR above the target (an error floor).

    Found 23 Nov 2026 in UMa NLOS at small M: the DM-RS estimate's NMSE
    levels off at about 1-2% (power beyond the CP), so high-rate classes
    never reach 10% BLER. Such a class is reported with its floor instead of
    being extended indefinitely.
    """
    snrs = sorted(per_snr)
    if len(snrs) < 2:
        return False
    last, previous = per_snr[snrs[-1]], per_snr[snrs[-2]]
    # The curve must already have fallen to 0.5 or below: BLER near 1 at the
    # top of the grid is a waterfall not yet reached, not a floor.
    return min(per_snr.values()) <= 0.5 and last > stage.TARGET and last >= 0.8 * previous


def open_sides(curve: dict, c: dict, only: tuple | None = None) -> set:
    """Sides ("low"/"high") on which a curve still needs a point to bracket 10%.

    Checks the classes in ``only`` (default: the lowest and highest class).
    A curve that is still above 10% at its highest SNR but has floored is not
    extended upwards.
    """
    sides = set()
    for mcs in only or classes(c):
        per = stage.per_class(curve, mcs)
        side = stage.bracket_state(per)
        if side == "high" and floored(per):
            continue
        if side in ("high", "low"):
            sides.add(side)
    return sides


def pilot_jobs(c: dict, methods: list, model: dict, extension: int) -> list:
    """Pilot jobs for configuration ``c``: the modulation's pilot grid on pass 0,
    then 4 dB beyond the open side of each pilot curve on later passes,
    within ``SNR_LIMITS``. Cases whose JSON already exists are omitted.
    """
    folder = c["folder"]
    if extension == 0:
        snrs = MODULATIONS[c["qm"]][2]
    else:
        data = curves(folder)
        snrs = set()
        for method in methods:
            curve = data.get(("pilot", method), {})
            if not curve:
                continue
            for side in open_sides(curve, c):
                snrs.add(max(curve) + 4 if side == "high" else min(curve) - 4)
        snrs = sorted(s for s in snrs if SNR_LIMITS[0] <= s <= SNR_LIMITS[1])
    jobs = []
    for snr in snrs:
        jobs += jobs_at(c, "pilot", snr, PILOT_SLOTS, methods, model)
    return [j for j in jobs if not (j[0] / f"{j[1]}.json").exists()]


def bracketed(c: dict, method: str) -> tuple:
    """MCS classes whose pilot curve crosses the target (floors excluded)."""
    curve = curves(c["folder"]).get(("pilot", method), {})
    cycle = [int(x) for x in MODULATIONS[c["qm"]][1].split(",")][:c["U"]]
    return tuple(m for m in cycle if stage.crossing(stage.per_class(curve, m)) is not None)


def windows(c: dict, methods: list) -> dict:
    """1 dB window from the lowest to the highest crossing among the classes
    that cross; a detector with no crossing class gets no main points."""
    data = curves(c["folder"])
    out = {}
    for method in methods:
        curve = data.get(("pilot", method), {})
        found = [stage.crossing(stage.per_class(curve, m)) for m in bracketed(c, method)]
        if not found:
            continue  # floor or not bracketed within the SNR limits: reported as such
        span = list(range(math.floor(min(found)) - 1, math.ceil(max(found)) + 2))
        if len(span) > WIDE_WINDOW_DB:
            # Wide spread (a class crossing near a floor, or LMMSE at full
            # load): only the points around each crossing, to bound the cost.
            span = sorted({s for x in found for s in range(math.floor(x) - 1, math.ceil(x) + 2)})
        out[method] = span
    return out


def main_jobs(c: dict, methods: list, model: dict, extension: int) -> list:
    """Main jobs for configuration ``c``: the 1 dB windows from the pilot curves
    on pass 0, then one point beyond the open side of each main curve (for
    the classes that crossed in the pilot) on passes 1-3. Detectors that share
    an SNR point share one process.
    """
    window = windows(c, methods)
    points = defaultdict(list)
    if extension == 0:
        for method, snrs in window.items():
            for snr in snrs:
                points[snr].append(method)
    else:
        data = curves(c["folder"])
        for method in window:
            curve = data.get(("main", method), {})
            for side in open_sides(curve, c, bracketed(c, method)):
                points[max(curve) + 1 if side == "high" else min(curve) - 1].append(method)
    jobs = []
    kind = f"mainx{extension}" if extension else "main"
    for snr, inside in sorted(points.items()):
        if SNR_LIMITS[0] <= snr <= SNR_LIMITS[1]:
            jobs += jobs_at(c, kind, snr, SLOTS, inside, model)
    return [j for j in jobs if not (j[0] / f"{j[1]}.json").exists()]


def run(max_m: int, channels: tuple, modulations: tuple, workers: int, plan: bool) -> None:
    """Run (or with ``plan`` only predict) Stage C, one array size M at a time."""
    stage.EXE = EXE
    model = guard.load_model("tiled")
    configs = configurations(max_m, channels, modulations)
    for c in configs:
        c["folder"] = STAGE_C / config_name(c)
        c["folder"].mkdir(parents=True, exist_ok=True)
    total = 0.0
    for M in sorted({c["M"] for c in configs}):
        group = [c for c in configs if c["M"] == M]
        methods = {config_name(c): allowed(c, model, c["folder"] / "manifest.jsonl") for c in group}
        total += stage.run_config_group(
            f"M={M}", group, methods, config_name, pilot_jobs, main_jobs, check, SLOTS, model, workers, plan
        )
    print(f"Predicted work: {total / 3600:.1f} guard CPU-hours "
          f"(about {total / 3600 / workers:.1f} h wall with {workers} workers before the guard's over-prediction)")


def summary() -> None:
    """Write ``stageC_crossings.json`` and print the crossings of every configuration.

    A class without a crossing reports the lowest BLER seen (pilot and main
    points together), its SNR and whether it is a floor. Refused detectors
    and SUMIS above U = 8 are listed as "not evaluated (cost)". Trimmed
    configurations with partial data are skipped.
    """
    rows = []
    for folder in sorted(STAGE_C.glob("*/*x*_q*")):
        m = re.fullmatch(r"(\d+)x(\d+)_q(\d+)", folder.name)
        if not folder.is_dir() or not m:
            continue
        channel = folder.parent.name
        M, U, qm = map(int, m.groups())
        c = {"channel": channel, "M": M, "U": U, "qm": qm}
        if c not in configurations(max(LOADS), CHANNELS):
            continue  # trimmed configuration (partial data from before the trim)
        data = curves(folder)
        cycle = [int(x) for x in MODULATIONS[qm][1].split(",")]
        refused = {p.stem.removeprefix("refused-") for p in folder.glob("refused-*.json")}
        for method in detectors_for(c):
            row = {"channel": channel, "M": M, "U": U, "qm": qm, "detector": method}
            if method.replace(" ", "") in refused:
                row["status"] = "not evaluated (cost)"
            else:
                curve = data.get(("main", method)) or {}
                both = {**data.get(("pilot", method), {}), **curve}
                for mcs in cycle[:U]:
                    value = stage.crossing(stage.per_class(curve, mcs))
                    row[f"mcs{mcs}_db"] = None if value is None else round(value, 2)
                    per = stage.per_class(both, mcs)
                    if value is None and per:
                        # Not crossing: lowest BLER seen and its SNR (a floor, or a
                        # search that breaks down at this load), labelled as such.
                        best = min(per, key=lambda snr: (per[snr], snr))
                        row[f"mcs{mcs}_lowest_bler"] = round(per[best], 4)
                        row[f"mcs{mcs}_lowest_snr"] = best
                        row[f"mcs{mcs}_floor"] = floored(per)
            rows.append(row)
        for method in DETECTORS:
            if method not in detectors_for(c):
                rows.append({"channel": channel, "M": M, "U": U, "qm": qm, "detector": method,
                             "status": "not evaluated (cost): SUMIS limited to U <= 8"})
    STAGE_C.mkdir(parents=True, exist_ok=True)
    (STAGE_C / "stageC_crossings.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows:
        values = row.get("status") or " ".join(
            f"{k[:-3].upper()}:{v!s:>6s}" + (f" ({'floor' if row[k[:-3] + '_floor'] else 'lowest'} {row[k[:-3] + '_lowest_bler']} at {row[k[:-3] + '_lowest_snr']} dB)"
                                             if k[:-3] + "_lowest_bler" in row else "")
            for k, v in row.items() if k.endswith("_db"))
        print(f"{row['channel']:8s} {row['M']:4d}x{row['U']:<3d} q{row['qm']} {row['detector']:9s} {values}")


def main() -> None:
    """Command-line entry point: ``run`` (optionally ``--plan``, ``--smoke``, ``--root``) or ``summary``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["run", "summary"])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-m", type=int, default=256)
    parser.add_argument("--channels", default=",".join(CHANNELS))
    parser.add_argument("--modulations", default=",".join(str(q) for q in MODULATIONS),
                        help="bits per symbol, e.g. 2,4,6 (256-QAM is 8)")
    parser.add_argument("--smoke", type=Path, metavar="DIRECTORY",
                        help="exercise the flow with 20-slot cases in a scratch directory")
    parser.add_argument("--root", type=Path, metavar="DIRECTORY",
                        help="write to another directory at full slot counts (for --plan)")
    args = parser.parse_args()
    global STAGE_C, SLOTS, PILOT_SLOTS
    if args.root:
        STAGE_C = args.root.resolve()
    if args.smoke:
        STAGE_C, SLOTS, PILOT_SLOTS = args.smoke.resolve(), 20, 20
    if args.stage == "summary":
        summary()
    else:
        run(args.max_m, tuple(args.channels.split(",")), tuple(int(q) for q in args.modulations.split(",")),
            args.workers, args.plan)


if __name__ == "__main__":
    main()
