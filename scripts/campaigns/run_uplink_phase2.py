"""Phase 2 runner for the NR uplink detector study: Stage A (algorithm knobs).

Stage A asks what each detector buys per unit of complexity, and at which
knob setting it should run in the regime matrix (docs/NR_UPLINK_PHASE2_PLAN.md).
Outputs are the 10% PER required SNR per MCS class for every knob variant,
paired over identical slots, and the evaluations per RE.

Flow (each step is resumable; existing case JSONs are kept and reused):

1. Anchors 16x4, 16x8 and 64x16, CDL-C, MCS cycle 10,13,16 (the MCS 10 and
   MCS 16 crossings come from the same runs), the Phase 1b curve seed
   19047623, 2,000 slots per point. DM-RS CSI everywhere; perfect CSI also
   at 16x4.
2. Defaults. At 16x4 the Phase 1b curves (bit-identical simulator, same
   seed and fixture) are reused as the default knob points; nothing reruns.
   Other anchors first run a 200-slot pilot on a 2 dB grid, then the
   defaults at 2,000 slots on a 1 dB grid around the pilot crossings.
3. Knob variants run in rounds. A round puts one variant of several
   detectors in one process, so they share each slot's channel, pilots and
   training. Each variant runs only at the SNR points of its detector's
   window: 1 dB steps from the default's MCS 10 crossing - 1 dB to its
   MCS 16 crossing + 1 dB.
   The 16x4q2 anchor repeats the flow with QPSK (MCS 4/6/9) and Exact APP.
   Decoder variants (NMS factor 0.625/0.875, 5/20 sweeps, offset min-sum,
   sum-product) run at the 16x4 DM-RS anchor with all seven detectors.
4. Extension: a variant whose MCS 10 or MCS 16 crossing is not bracketed
   gets one more point on the open side, up to three times.
5. SUMIS runs only for U <= 8 (the small-U reference); at larger U it is
   recorded as "not evaluated (cost)".
6. Every case passes ``uplink_cost_guard.check`` first. Refused cases are
   recorded in the manifest as "not evaluated (cost)" and never launched.

At most ``--workers`` (default 2) single-threaded processes at normal
priority. Usage (from the repository root)::

    python -I scripts/campaigns/run_uplink_phase2.py stage-a --plan      # dry run: cases, predictions, refusals
    python -I scripts/campaigns/run_uplink_phase2.py stage-a [--workers 2] [--anchors 16x4,16x8,64x16]
    python -I scripts/campaigns/run_uplink_phase2.py summary             # crossings table from saved JSONs

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_common  # noqa: E402
import uplink_cost_guard as guard  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXE = campaign_common.default_sim_exe(ROOT)
STAGE_A = ROOT / "matlab" / "results" / "nr_uplink_phase2_stageA_2026-11-22"
PHASE1B_16X4 = ROOT / "matlab" / "results" / "nr_uplink_review_2026-11-22_phase1b_nonlinear" / "curves_16x4"
SEED = "19047623"
MCS_CYCLE = "10,13,16"
CLASSES = (10, 16)
TARGET = 0.1
# FR1: 3.5 GHz, 30 kHz SCS, 2-PRB grant. mu1_fixture is the 24-PRB carrier
# of Phase 1b (same physics as fr1_100 for a 2-PRB grant; only the grant's
# offset in the carrier differs), kept so that Stage A pairs with Phase 1b.
FIXTURE = ["--radio", "mu1_fixture", "--channel", "cdl_c", "--estimator", "frequency_lmmse", "--noise", "estimated",
           "--ray-power", "equalized", "--normal-priority", "--seed", SEED, "--mcs-cycle", MCS_CYCLE,
           "--tb-acceptance", "crc_only", "--ldpc-rule", "nms", "--min-sum-factor", "0.75",
           "--decoder-early-stop", "--ep-variance-floor", "0.01", "--transport-only",
           "--snr-reference", "received"]
ANCHORS = {"16x4": (16, 4), "16x8": (16, 8), "64x16": (64, 16), "16x4q2": (16, 4)}
CSI = {"16x4": ("estimated", "perfect"), "16x8": ("estimated",), "64x16": ("estimated",),
       "16x4q2": ("estimated",)}
# (bits per symbol, MCS cycle, classes whose crossings bound the window).
# 16x4q2 is the QPSK reference (user request, 22 Nov 2026): TS 38.214
# Table 5.1.3.1-1 MCS 4/6/9, with Exact APP as the oracle (4^4 = 256
# hypotheses per RE).
MODULATION = {anchor: (4, MCS_CYCLE, CLASSES) for anchor in ("16x4", "16x8", "64x16")}
MODULATION["16x4q2"] = (2, "4,6,9", (4, 9))
DETECTORS = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
SLOTS = 2000
PILOT_SLOTS = 200
PILOT_GRID = list(range(-8, 21, 2))
PILOT_GRIDS = {"16x4q2": list(range(-20, 9, 2))}  # QPSK crossings lie far lower
MARGIN_DB = 1

# Knob variants (detector, label, simulator flags). The default of each knob
# is the Phase 1b setting: K 16, node budget 128, 64 paths, p 1, n_s 3, EP 6
# iterations with floor 0.01, search clip 8.
ROUNDS = {
    "r1": [("K-best", "K4", ["--kbest-list", "4"]), ("STS-SD", "B32", ["--sphere-node-budget", "32"]),
           ("FlexCore", "P16", ["--flexcore-paths", "16"]), ("LFSD", "p2", ["--fsd-full-levels", "2"]),
           ("SUMIS", "ns2", ["--sumis-subspace", "2"]), ("EP", "I3", ["--ep-iterations", "3"])],
    "r2": [("K-best", "K8", ["--kbest-list", "8"]), ("STS-SD", "B64", ["--sphere-node-budget", "64"]),
           ("FlexCore", "P32", ["--flexcore-paths", "32"]), ("SUMIS", "ns4", ["--sumis-subspace", "4"]),
           ("EP", "I10", ["--ep-iterations", "10"])],
    "r3": [("K-best", "K32", ["--kbest-list", "32"]), ("STS-SD", "B256", ["--sphere-node-budget", "256"]),
           ("FlexCore", "P128", ["--flexcore-paths", "128"]), ("EP", "floor0", ["--ep-variance-floor", "0"])],
    # The search clip is shared by all tree detectors, so they move together.
    "clip16": [(d, "clip16", ["--search-clip", "16"]) for d in ("K-best", "STS-SD", "LFSD", "FlexCore")],
}
GUARD_KEYS = {"--kbest-list": "kbest_list", "--sphere-node-budget": "sphere_node_budget",
              "--flexcore-paths": "flexcore_paths", "--sumis-subspace": "sumis_subspace",
              "--fsd-full-levels": "fsd_full_levels", "--ep-iterations": "ep_iterations"}
GUARD_KEYS["--decoder-iterations"] = "ldpc_iterations"
# Decoder variants, all seven detectors at their default knobs, against the
# Phase 1b decoder (NMS 0.75, at most 10 sweeps, syndrome early stop). The
# decoder is shared by the detectors, so this is one round per variant.
# Run at the 16x4 DM-RS anchor only (cheap; the default round costs about
# 3 min per SNR point there).
DECODER_ANCHOR = ("16x4", "estimated")
DECODER_VARIANTS = {
    "dnms0625": ("NMS0.625", ["--min-sum-factor", "0.625"]),
    "dnms0875": ("NMS0.875", ["--min-sum-factor", "0.875"]),
    "dit5": ("it5", ["--decoder-iterations", "5"]),
    "dit20": ("it20", ["--decoder-iterations", "20"]),
    "doms": ("OMS0.5", ["--ldpc-rule", "oms", "--min-sum-offset", "0.5"]),
    "dspa": ("SPA", ["--ldpc-rule", "spa"]),
}
DECODER_ROUNDS = {name: [(d, label, flags) for d in DETECTORS] for name, (label, flags) in DECODER_VARIANTS.items()}
MAX_CASE_SECONDS = 4 * 3600
# SUMIS runs only up to this many UEs (user decision, 22 Nov 2026): it is the
# small-U reference; above it the cost is reported as "not evaluated (cost)"
# until a low-complexity SUMIS update exists.
SUMIS_MAX_USERS = 8


def detectors_for(users: int, anchor: str = "") -> list:
    """Stage A detector list for a load of ``users`` UEs at ``anchor``.

    SUMIS is dropped above ``SUMIS_MAX_USERS``; Exact APP is appended when the
    anchor is known and the joint hypothesis count (2^qm)^U is within the
    guard's ``APP_LIMIT``.
    """
    chosen = [d for d in DETECTORS if d != "SUMIS" or users <= SUMIS_MAX_USERS]
    qm = MODULATION[anchor][0] if anchor in MODULATION else 4
    if anchor in MODULATION and (2 ** qm) ** users <= guard.APP_LIMIT:
        chosen.append("Exact APP")
    return chosen

lock = threading.Lock()


# --- results ------------------------------------------------------------------
def class_per(result: dict) -> dict:
    """PER per (method, MCS class) from a simulator JSON."""
    out = {}
    for method in result["methods"]:
        blocks = method["user_blocks"] // len(method["per_user"])
        tally = defaultdict(lambda: [0, 0])
        for user in method["per_user"]:
            tally[user["mcs"]][0] += user["failed_blocks"]
            tally[user["mcs"]][1] += blocks
        out[method["name"]] = {mcs: failed / total for mcs, (failed, total) in tally.items()}
    return out


def crossing(curve: dict) -> float | None:
    """10% PER crossing by log-linear interpolation on the first downward pass."""
    points = sorted(curve.items())
    for (a, pa), (b, pb) in zip(points, points[1:]):
        if pa >= TARGET > pb:
            if pb <= 0:
                return float(b)
            return a + (math.log(pa) - math.log(TARGET)) / (math.log(pa) - math.log(pb)) * (b - a)
    return None


def bracket_state(curve: dict) -> str:
    """'ok' when bracketed, 'low' if every point is below target (extend down), 'high' otherwise."""
    if crossing(curve) is not None:
        return "ok"
    if not curve:
        return "empty"
    return "low" if all(p < TARGET for p in curve.values()) else "high"


def curves(folder: Path, stem_filter=None) -> dict:
    """{(csi, variant_key): {snr: {mcs: per}}} for every JSON in folder."""
    data = defaultdict(dict)
    for path in folder.glob("*.json"):
        match = re.fullmatch(r"(?P<csi>estimated|perfect)_(?P<round>[a-z0-9]+)_(?P<snr>-?\d+)dB", path.stem)
        if not match:
            match = re.fullmatch(r"(?P<csi>estimated|perfect)_(?P<snr>-?\d+)dB", path.stem)
            if not match:
                continue
        info = match.groupdict()
        round_name = re.sub(r"x\d+$", "", info.get("round") or "default")
        result = json.loads(path.read_text())
        for method, per in class_per(result).items():
            data[(info["csi"], round_name, method)][int(info["snr"])] = per
    return data


def per_class(curve_by_snr: dict, mcs: int) -> dict:
    """Slice a {snr: {mcs: PER}} curve down to one MCS class: {snr: PER}.

    SNR points that carry no result for ``mcs`` are left out.
    """
    return {snr: per[mcs] for snr, per in curve_by_snr.items() if mcs in per}


# --- cases --------------------------------------------------------------------
def member_flags(members: list) -> list:
    """Flags of all members, each (flag, value) pair once; later flags override the fixture."""
    pairs = []
    for _, _, flags in members:
        for pair in zip(flags[::2], flags[1::2]):
            if pair not in pairs:
                pairs.append(pair)
    return [item for pair in pairs for item in pair]


def case_args(anchor: str, M: int, U: int, csi: str, snr: int, slots: int, members: list) -> list:
    """Simulator command-line arguments (without output paths) for one case.

    ``members`` is a list of (detector, label, flags) tuples that run in the
    same process; their per-detector flags are merged by ``member_flags``.
    The 16-QAM anchors use the fixture MCS cycle unchanged, so their
    arguments stay identical to Phase 1b; other anchors override it.
    """
    cycle = MODULATION[anchor][1]
    # A later --mcs-cycle replaces the fixture one; 16-QAM anchors keep Phase 1b args.
    modulation = [] if cycle == MCS_CYCLE else ["--mcs-cycle", cycle]
    return [*FIXTURE, *modulation, "--antennas", str(M), "--users", str(U), "--csi", csi, "--snr-db", str(snr),
            "--slots", str(slots), "--methods", ",".join(m for m, _, _ in members), *member_flags(members)]


def guard_case(anchor: str, M: int, U: int, slots: int, members: list) -> dict:
    """Run ``uplink_cost_guard.check`` for one Stage A case.

    The knob flags of the members that the guard models (``GUARD_KEYS`` and
    the LDPC rule) are copied into the guard's case description. Returns the
    guard result: predicted seconds, timeout, warnings and refusal reasons.
    """
    case = {"antennas": M, "users": U, "qm": MODULATION[anchor][0], "slots": slots, "methods": [m for m, _, _ in members]}
    flags = member_flags(members)
    for flag, value in zip(flags[::2], flags[1::2]):
        if flag in GUARD_KEYS:
            case[GUARD_KEYS[flag]] = int(value)
        elif flag == "--ldpc-rule":
            case["ldpc_rule"] = value
    return guard.check(case, max_seconds=MAX_CASE_SECONDS)


def rounds_for(anchor: str, csi: str) -> dict:
    """Detector knob rounds everywhere; decoder rounds at the 16x4 DM-RS anchor only."""
    return {**ROUNDS, **DECODER_ROUNDS} if (anchor, csi) == DECODER_ANCHOR else dict(ROUNDS)


def run_case(folder: Path, name: str, args: list, check: dict, log: Path) -> dict:
    """Run one simulator case unless it is refused or already present.

    ``check`` is the guard result for the case. A refused case is logged as
    "not evaluated (cost)" and never launched; an existing JSON is reused
    and its SHA-256 recorded. Otherwise the simulator runs with the guard's
    timeout; on failure the partial JSON is removed. Every outcome is
    appended (under ``lock``) to the manifest ``log``. Returns that entry.
    """
    output = folder / f"{name}.json"
    entry = {"name": name, "args": args, "predicted_seconds": round(check["seconds"], 1),
             "warnings": check["warnings"]}
    if check["refused"]:
        entry.update(status="not evaluated (cost)", reasons=check["refused"])
    elif output.exists():
        entry.update(status="reused", summary_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    else:
        records = folder / f"{name}_users.csv"
        # A record file without its JSON is left by an interrupted run; the
        # simulator refuses existing output paths, so remove it first.
        if records.exists():
            records.unlink()
        command = [str(EXE), *args, "--output", str(output), "--user-records", str(records)]
        start = time.perf_counter()
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=check["timeout_seconds"])
            code, stderr = done.returncode, done.stderr.strip()
        except subprocess.TimeoutExpired:
            code, stderr = -1, f"timeout after {check['timeout_seconds']:.0f} s"
        wall = time.perf_counter() - start
        entry.update(wall_seconds=round(wall, 2))
        if code:
            entry.update(status="failed", stderr=stderr[-2000:])
            output.unlink(missing_ok=True)
        else:
            entry.update(status="ran", summary_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    with lock:
        with log.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
    print(f"{datetime.now():%H:%M:%S} {folder.name}/{name}: {entry['status']}"
          + (f" {entry.get('wall_seconds', '')} s (pred {entry['predicted_seconds']} s)"
             if entry["status"] == "ran" else ""), flush=True)
    return entry


def execute(jobs: list, workers: int, plan: bool) -> float:
    """Run (folder, name, args, check, log) jobs; return predicted seconds of new work."""
    pending = [j for j in jobs if not (j[0] / f"{j[1]}.json").exists() and not j[3]["refused"]]
    predicted = sum(j[3]["seconds"] for j in pending)
    if plan:
        for folder, name, _, check, _ in jobs:
            state = "refused: " + "; ".join(check["refused"]) if check["refused"] else (
                "exists" if (folder / f"{name}.json").exists() else f"{check['seconds']:.0f} s")
            print(f"  {folder.name}/{name}: {state}")
        return predicted
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        # Longest first, so the two workers finish together.
        ordered = sorted(jobs, key=lambda j: -j[3]["seconds"])
        list(pool.map(lambda j: run_case(*j), ordered))
    return predicted


def run_config_group(
    prefix: str,
    group: list[dict],
    methods: dict[str, list[str]],
    config_name_fn,
    pilot_jobs_fn,
    main_jobs_fn,
    check_fn,
    slots: int,
    model: dict,
    workers: int,
    plan: bool,
) -> float:
    """Shared adaptive pilot + barrier-free main/extension scheduler for Stage C and Stage D."""
    total = 0.0
    for extension in range(5):
        jobs = [
            j for c in group
            for j in pilot_jobs_fn(c, methods[config_name_fn(c)], model, extension)
        ]
        if not jobs:
            if extension == 0:
                continue
            break
        print(f"{prefix} pilot (pass {extension}): {len(jobs)} cases", flush=True)
        total += execute(jobs, workers, plan)
        if plan:
            break

    if plan:
        for c in group:
            found = methods[config_name_fn(c)]
            if found:
                total += 9 * check_fn(c, slots, found, model)["seconds"]
        return total

    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        in_flight: dict[futures.Future, str] = {}
        remaining_in_pass: dict[str, int] = {}
        current_pass: dict[str, int] = {}
        cfg_by_name = {config_name_fn(c): c for c in group}

        def enqueue_next_pass(cname: str, start_ext: int) -> float:
            """Submit the next non-empty main/extension pass of configuration ``cname``.

            Passes ``start_ext`` to 3 are tried in order and the first one with jobs
            is submitted, longest predicted case first. Returns the predicted seconds
            of the jobs that will actually run (not reused, not refused).
            """
            added_seconds = 0.0
            c_obj = cfg_by_name[cname]
            allowed_methods = methods[cname]
            for ext in range(start_ext, 4):
                c_jobs = main_jobs_fn(c_obj, allowed_methods, model, ext)
                if not c_jobs:
                    continue
                print(f"{prefix} {cname} main (pass {ext}): {len(c_jobs)} cases", flush=True)
                current_pass[cname] = ext
                remaining_in_pass[cname] = len(c_jobs)
                for job in sorted(c_jobs, key=lambda j: -j[3]["seconds"]):
                    if not (job[0] / f"{job[1]}.json").exists() and not job[3]["refused"]:
                        added_seconds += job[3]["seconds"]
                    fut = pool.submit(run_case, *job)
                    in_flight[fut] = cname
                break
            return added_seconds

        initial_batch: list[tuple[str, tuple]] = []
        for c in group:
            cname = config_name_fn(c)
            for ext in range(4):
                c_jobs = main_jobs_fn(c, methods[cname], model, ext)
                if not c_jobs:
                    continue
                current_pass[cname] = ext
                remaining_in_pass[cname] = len(c_jobs)
                print(f"{prefix} {cname} main (pass {ext}): {len(c_jobs)} cases", flush=True)
                for job in c_jobs:
                    if not (job[0] / f"{job[1]}.json").exists() and not job[3]["refused"]:
                        total += job[3]["seconds"]
                    initial_batch.append((cname, job))
                break

        for cname, job in sorted(initial_batch, key=lambda item: -item[1][3]["seconds"]):
            fut = pool.submit(run_case, *job)
            in_flight[fut] = cname

        while in_flight:
            done_set, _ = futures.wait(in_flight.keys(), return_when=futures.FIRST_COMPLETED)
            for fut in done_set:
                cname = in_flight.pop(fut)
                fut.result()
                remaining_in_pass[cname] -= 1
                if remaining_in_pass[cname] == 0:
                    next_ext = current_pass[cname] + 1
                    if next_ext < 4:
                        total += enqueue_next_pass(cname, next_ext)
    return total


# --- stage A ------------------------------------------------------------------
def windows_from(defaults: dict, csi: str, classes: tuple) -> dict:
    """Per detector: the 1 dB SNR window around its default crossings."""
    out = {}
    for detector in DETECTORS + ["Exact APP"]:
        curve = defaults.get((csi, "default", detector)) or defaults.get((csi, "pilot", detector))
        if not curve:
            continue
        low = crossing(per_class(curve, classes[0]))
        high = crossing(per_class(curve, classes[1]))
        if low is None or high is None:
            out[detector] = None  # the pilot grid did not bracket it
            continue
        out[detector] = list(range(math.floor(low) - MARGIN_DB, math.ceil(high) + MARGIN_DB + 1))
    return out


def stage_a(anchors: list, workers: int, plan: bool) -> None:
    """Run Stage A (knob variants) for ``anchors``; with ``plan`` only predict.

    Per anchor and CSI mode: pilot and defaults (skipped at 16x4, where the
    Phase 1b curves are reused), then each knob round on its detector's 1 dB
    window, then up to three extension passes that add one point on the open
    side of any unbracketed curve. Prints the predicted CPU-hours of new work.
    """
    STAGE_A.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for anchor in anchors:
        M, U = ANCHORS[anchor]
        folder = STAGE_A / anchor
        folder.mkdir(exist_ok=True)
        log = folder / "manifest.jsonl"
        if U > SUMIS_MAX_USERS and not plan:
            with log.open("a") as handle:
                handle.write(json.dumps({"name": "SUMIS", "status": "not evaluated (cost)",
                                         "reasons": [f"SUMIS limited to U <= {SUMIS_MAX_USERS} (user decision)"]}) + "\n")
        defaults = {}
        if anchor == "16x4":
            for key, curve in curves(PHASE1B_16X4).items():
                defaults[key] = curve
        for csi in CSI[anchor]:
            if anchor != "16x4":
                # Pilot, then defaults on the 1 dB window.
                members = [(d, "default", []) for d in detectors_for(U, anchor)]
                jobs = [(folder, f"{csi}_pilot_{snr}dB", case_args(anchor, M, U, csi, snr, PILOT_SLOTS, members),
                         guard_case(anchor, M, U, PILOT_SLOTS, members), log) for snr in PILOT_GRIDS.get(anchor, PILOT_GRID)]
                print(f"{anchor} {csi} pilot")
                total += execute(jobs, workers, plan)
                defaults.update(curves(folder))
                window = windows_from(defaults, csi, MODULATION[anchor][2])
                if plan and not window:
                    print(f"  {anchor}: default and variant windows follow from the pilot")
                    continue
                snrs = sorted({s for w in window.values() if w for s in w})
                jobs = []
                for snr in snrs:
                    inside = [(d, "default", []) for d in detectors_for(U, anchor) if window.get(d) and snr in window[d]]
                    if inside:
                        jobs.append((folder, f"{csi}_default_{snr}dB",
                                     case_args(anchor, M, U, csi, snr, SLOTS, inside), guard_case(anchor, M, U, SLOTS, inside), log))
                print(f"{anchor} {csi} defaults")
                total += execute(jobs, workers, plan)
                defaults.update(curves(folder))
            window = windows_from(defaults, csi, MODULATION[anchor][2])
            for extension in range(4):
                jobs = []
                state = curves(folder)
                for round_name, members in rounds_for(anchor, csi).items():
                    points = defaultdict(list)
                    for detector, label, flags in members:
                        if detector not in detectors_for(U, anchor):
                            continue
                        base = window.get(detector)
                        if not base:
                            continue
                        snrs = set(base)
                        if extension:
                            # Only new points beyond the open side of this variant's curve.
                            curve = state.get((csi, round_name, detector), {})
                            snrs = set()
                            for mcs in MODULATION[anchor][2]:
                                side = bracket_state(per_class(curve, mcs))
                                if side == "high":
                                    snrs.add(max(curve) + 1)
                                elif side == "low":
                                    snrs.add(min(curve) - 1)
                        for snr in snrs:
                            points[snr].append((detector, label, flags))
                    for snr, inside in sorted(points.items()):
                        # Extension points get their own files: a base file at the
                        # same SNR may hold only the round's other detectors.
                        suffix = f"x{extension}" if extension else ""
                        name = f"{csi}_{round_name}{suffix}_{snr}dB"
                        if (folder / f"{name}.json").exists():
                            continue
                        jobs.append((folder, name, case_args(anchor, M, U, csi, snr, SLOTS, inside),
                                     guard_case(anchor, M, U, SLOTS, inside), log))
                if not jobs:
                    break
                print(f"{anchor} {csi} variants (pass {extension})")
                total += execute(jobs, workers, plan)
                if plan:
                    break
    print(f"Predicted new work: {total / 3600:.1f} CPU-hours "
          f"(about {total / 3600 / workers:.1f} h wall with {workers} workers; the guard over-predicts)")


# --- summary ------------------------------------------------------------------
def summary() -> None:
    """Write ``stageA_crossings.json`` and print the 10% PER crossings.

    One row per anchor, CSI mode, detector and knob variant, with the
    crossing of each MCS class (None when the curve does not bracket 10%).
    Pilot records are excluded; 16x4 includes the reused Phase 1b defaults.
    """
    rows = []
    for anchor in ANCHORS:
        folder = STAGE_A / anchor
        if not folder.exists():
            continue
        data = curves(folder)
        if anchor == "16x4":
            data.update(curves(PHASE1B_16X4))
        labels = {(r, d): label for r, members in {**ROUNDS, **DECODER_ROUNDS}.items() for d, label, _ in members}
        for (csi, round_name, detector), curve in sorted(data.items()):
            if round_name == "pilot":
                continue
            label = "default" if round_name == "default" else labels.get((round_name, detector), round_name)
            row = {"anchor": anchor, "csi": csi, "detector": detector, "variant": label}
            for index, mcs in enumerate(int(x) for x in MODULATION[anchor][1].split(",")):
                value = crossing(per_class(curve, mcs))
                row[f"class{index}_mcs"] = mcs
                row[f"class{index}_db"] = None if value is None else round(value, 2)
            rows.append(row)
    STAGE_A.mkdir(parents=True, exist_ok=True)
    (STAGE_A / "stageA_crossings.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows:
        print(f"{row['anchor']:6s} {row['csi']:9s} {row['detector']:9s} {row['variant']:8s} "
              + " ".join(f"MCS{row[f'class{i}_mcs']}:{row[f'class{i}_db']!s:>6s}" for i in range(3)))


def main() -> None:
    """Command-line entry point: ``stage-a`` (optionally ``--plan``/``--smoke``) or ``summary``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["stage-a", "summary"])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--anchors", default=",".join(ANCHORS))
    parser.add_argument("--smoke", type=Path, metavar="DIRECTORY",
                        help="exercise the whole flow with 20-slot cases in a scratch directory")
    args = parser.parse_args()
    global STAGE_A, SLOTS, PILOT_SLOTS
    if args.smoke:
        STAGE_A, SLOTS, PILOT_SLOTS = args.smoke.resolve(), 20, 20
    if args.stage == "summary":
        summary()
    else:
        stage_a(args.anchors.split(","), args.workers, args.plan)


if __name__ == "__main__":
    main()
