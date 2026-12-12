"""Phase 2 Stage B runner: max-log against exact log-sum-exp tree LLRs.

Question (docs/NR_UPLINK_PHASE2_PLAN.md, Stage B): do the tree detectors
lose at low code rate because of the max-log LLR rule or because of the
search? Stage B reruns LFSD, K-best and FlexCore with ``--tree-llr
logsumexp``: the same search and visited leaf list, but the exact
log-sum-exp over that list instead of max-log. STS-SD keeps no leaf list and
stays max-log; LMMSE, EP and SUMIS do not use the tree LLR rule.

Settings (user decision, 23 Nov 2026): the Stage B/C operating points,
LFSD p = 2, K-best K = 32, FlexCore P = 128, decoder NMS 0.75 with at most
10 iterations. At 16x4 and 16x4q2 the default knobs (p = 1, K = 16,
P = 64) are also run, to show how the LLR rule interacts with list size.

Pairing: the max-log reference is the Stage A variant at the same anchor,
seed and SNR point (same slots). The Stage B build
(tmp/opt_build_p3, -fcx-limited-range, direct channel backend) gives
per-UE records identical to the Stage A build for max-log; ``verify``
reruns one Stage A case to confirm that before results are compared.

Every case passes the cost guard. The guard has no log-sum-exp term, so the
timeout is widened 3x; predictions are max-log costs.

Matrix extension (user request, 23 Nov 2026: how much max-log loses
against the Jacobian logarithm as the modulation order grows). After Stage C,
``matrix`` reruns LFSD, K-best and FlexCore at the Stage C settings on every
main SNR point of the middle load per M (4x3, 16x8, 64x16, 256x24), on both
Stage C channels, CDL-C and UMa NLOS (user decision, 23 Nov 2026), each
modulation Stage C ran, with two rules: exact log-sum-exp (the
Jacobian logarithm) and table max* (8-entry correction, the usual hardware
form). The max-log reference is the Stage C point itself (same slots). Build
``tmp/opt_build_p4`` (max-log output identical to the Stage C build).

Usage (from the repository root)::

    python -I python/run_uplink_phase2_stageB.py verify
    python -I python/run_uplink_phase2_stageB.py run [--plan] [--workers 2] [--anchors ...]
    python -I python/run_uplink_phase2_stageB.py summary
    python -I python/run_uplink_phase2_stageB.py matrix [--plan] [--workers 2]
    python -I python/run_uplink_phase2_stageB.py matrix-summary

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_uplink_phase2 as stage  # noqa: E402

ROOT = stage.ROOT
EXE = ROOT / "tmp" / "opt_build_p7" / "isac_nr_uplink_sim.exe"
STAGE_B = ROOT / "matlab" / "results" / "nr_uplink_phase2_stageB_2026-11-23"
CSI = "estimated"
LSE = ["--tree-llr", "logsumexp"]
# round name -> (detector, Stage A round holding its max-log reference, label, knob flags)
ROUNDS = {
    "lse": [("LFSD", "r1", "p2", ["--fsd-full-levels", "2"]),
            ("K-best", "r3", "K32", ["--kbest-list", "32"]),
            ("FlexCore", "r3", "P128", ["--flexcore-paths", "128"])],
    "lsedef": [("LFSD", "default", "default", []), ("K-best", "default", "default", []),
               ("FlexCore", "default", "default", [])],
}
ROUND_ANCHORS = {"lse": ("16x4", "16x8", "64x16", "16x4q2"), "lsedef": ("16x4", "16x4q2")}


def reference_curves(anchor: str) -> dict:
    """Max-log reference curves of an anchor: the Stage A records, plus the
    Phase 1b defaults at 16x4 (the same seed, fixture and simulator).
    """
    data = stage.curves(stage.STAGE_A / anchor)
    if anchor == "16x4":
        data.update(stage.curves(stage.PHASE1B_16X4))
    return data


def jobs_for(anchor: str) -> list:
    """Log-sum-exp jobs for one anchor: every SNR point of each member's
    max-log reference curve (extension points included), one process per
    round and SNR. The guard has no log-sum-exp term, so its timeout is
    tripled.
    """
    M, U = stage.ANCHORS[anchor]
    folder = STAGE_B / anchor
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "manifest.jsonl"
    reference = reference_curves(anchor)
    jobs = []
    for round_name, members in ROUNDS.items():
        if anchor not in ROUND_ANCHORS[round_name]:
            continue
        points = {}
        for detector, source, _, flags in members:
            # Every SNR point of the max-log reference, extension points included.
            for snr in reference.get((CSI, source, detector), {}):
                points.setdefault(snr, []).append((detector, round_name, flags + LSE))
        for snr, inside in sorted(points.items()):
            name = f"{CSI}_{round_name}_{snr}dB"
            check = stage.guard_case(anchor, M, U, stage.SLOTS, inside)
            check["timeout_seconds"] *= 3
            jobs.append((folder, name, stage.case_args(anchor, M, U, CSI, snr, stage.SLOTS, inside), check, log))
    return jobs


def run(anchors: list, workers: int, plan: bool) -> None:
    """Run (or with ``plan`` only predict) the Stage B log-sum-exp cases for ``anchors``."""
    stage.EXE = EXE
    total = 0.0
    for anchor in anchors:
        print(f"{anchor} log-sum-exp")
        total += stage.execute(jobs_for(anchor), workers, plan)
    print(f"Predicted new work (max-log cost): {total / 3600:.1f} CPU-hours "
          f"(about {total / 3600 / workers:.1f} h wall with {workers} workers)")


def verify() -> None:
    """Rerun one Stage A max-log case with the Stage B build; records must match."""
    reference = stage.STAGE_A / "16x4" / "estimated_r3_0dB.json"
    manifest = [json.loads(line) for line in (stage.STAGE_A / "16x4" / "manifest.jsonl").open()]
    args = next(e["args"] for e in manifest if e.get("name") == reference.stem)
    out = STAGE_B / "verify"
    out.mkdir(parents=True, exist_ok=True)
    for path in (out / "r3_0dB.json", out / "r3_0dB_users.csv"):
        path.unlink(missing_ok=True)
    subprocess.run([str(EXE), *args, "--output", str(out / "r3_0dB.json"),
                    "--user-records", str(out / "r3_0dB_users.csv")], check=True, capture_output=True)
    same = (out / "r3_0dB_users.csv").read_bytes() == reference.with_name(f"{reference.stem}_users.csv").read_bytes()
    print(f"Stage A 16x4 estimated_r3_0dB per-UE records {'identical' if same else 'DIFFER'} with the Stage B build")
    (out / "verify.txt").write_text(f"identical={same}\n")
    if not same:
        raise SystemExit(1)


def summary() -> None:
    """Write ``stageB_crossings.json`` and print max-log vs log-sum-exp crossings.

    Per anchor, detector and setting, each MCS class gets the max-log
    crossing, the log-sum-exp crossing and the gain (max-log minus
    log-sum-exp, in dB). Exact APP (already exact) is listed as a reference.
    """
    rows = []
    for anchor in stage.ANCHORS:
        folder = STAGE_B / anchor
        if not folder.exists():
            continue
        lse = stage.curves(folder)
        reference = reference_curves(anchor)
        cycle = [int(x) for x in stage.MODULATION[anchor][1].split(",")]
        for round_name, members in ROUNDS.items():
            if anchor not in ROUND_ANCHORS[round_name]:
                continue
            for detector, source, label, _ in members:
                row = {"anchor": anchor, "detector": detector, "setting": label}
                for mcs in cycle:
                    a = stage.crossing(stage.per_class(reference.get((CSI, source, detector), {}), mcs))
                    b = stage.crossing(stage.per_class(lse.get((CSI, round_name, detector), {}), mcs))
                    row[f"mcs{mcs}"] = {"maxlog_db": None if a is None else round(a, 2),
                                        "logsumexp_db": None if b is None else round(b, 2),
                                        "gain_db": None if a is None or b is None else round(a - b, 2)}
                rows.append(row)
        if (CSI, "default", "Exact APP") in reference:
            row = {"anchor": anchor, "detector": "Exact APP", "setting": "reference"}
            for mcs in cycle:
                a = stage.crossing(stage.per_class(reference[(CSI, "default", "Exact APP")], mcs))
                row[f"mcs{mcs}"] = {"maxlog_db": None, "logsumexp_db": None if a is None else round(a, 2), "gain_db": None}
            rows.append(row)
    STAGE_B.mkdir(parents=True, exist_ok=True)
    (STAGE_B / "stageB_crossings.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows:
        cells = []
        for key, value in row.items():
            if key.startswith("mcs"):
                cells.append(f"{key.upper()}: {value['maxlog_db']!s:>6s} -> {value['logsumexp_db']!s:>6s} "
                             f"({value['gain_db']!s:>5s})")
        print(f"{row['anchor']:6s} {row['detector']:9s} {row['setting']:8s} " + "  ".join(cells))


# --- matrix extension ------------------------------------------------------------
MATRIX_EXE = ROOT / "tmp" / "opt_build_p7" / "isac_nr_uplink_sim.exe"
MATRIX = STAGE_B / "matrix"
MATRIX_RULES = {"lse": "logsumexp", "lut": "maxstar_lut"}
MATRIX_DETECTORS = ("LFSD", "K-best", "FlexCore")
MIDDLE = {4: 3, 16: 8, 64: 16, 256: 24, 1024: 48}


def matrix_configs() -> list:
    """Both Stage C channels (user decision, 23 Nov 2026: the comparison of
    LLR rules runs on the two demanding channels, CDL-C and UMa NLOS)."""
    import run_uplink_phase2_stageC as stage_c
    out = []
    for channel in stage_c.CHANNELS:
        for M, U in MIDDLE.items():
            for qm in stage_c.MODULATIONS:
                if channel == "uma_nlos" and qm == 8:
                    continue  # trimmed (user decision, 27 Nov 2026): UMa NLOS 256-QAM excluded due to beyond-CP floor
                c = {"channel": channel, "M": M, "U": U, "qm": qm}
                c["source"] = stage_c.STAGE_C / stage_c.config_name(c)
                if c["source"].exists():
                    c["folder"] = MATRIX / stage_c.config_name(c)
                    out.append(c)
    return out


def matrix_jobs(c: dict, model: dict) -> list:
    """Log-sum-exp and max* LUT jobs for one Stage C configuration ``c``.

    Each rule reruns the tree detectors at every SNR point of their Stage C
    main curves, with the Stage C arguments and only ``--tree-llr`` changed.
    Existing outputs are skipped; the guard timeout is tripled.
    """
    import run_uplink_phase2_stageC as stage_c
    reference = stage_c.curves(c["source"])
    c["folder"].mkdir(parents=True, exist_ok=True)
    log = c["folder"] / "manifest.jsonl"
    jobs = []
    for tag, rule in MATRIX_RULES.items():
        points = {}
        for detector in MATRIX_DETECTORS:
            for snr in reference.get(("main", detector), {}):
                points.setdefault(snr, []).append(detector)
        for snr, methods in sorted(points.items()):
            name = f"{tag}_{snr}dB"
            if (c["folder"] / f"{name}.json").exists():
                continue
            args = stage_c.args_for(c, snr, stage_c.SLOTS, methods)
            args[args.index("--tree-llr") + 1] = rule
            check = stage_c.check(c, stage_c.SLOTS, methods, model)
            check["timeout_seconds"] *= 3  # the guard has no log-sum-exp term
            jobs.append((c["folder"], name, args, check, log))
    return jobs


def matrix(workers: int, plan: bool) -> None:
    """Run (or with ``plan`` only predict) the Stage B matrix extension over all ``matrix_configs``."""
    import uplink_cost_guard as guard
    stage.EXE = MATRIX_EXE
    model = guard.load_model("tiled")
    all_jobs = []
    for c in matrix_configs():
        jobs = matrix_jobs(c, model)
        print(f"{c['channel']} {c['M']}x{c['U']} q{c['qm']}: {len(jobs)} cases", flush=True)
        all_jobs.extend(jobs)
    total = stage.execute(all_jobs, workers, plan)
    print(f"Predicted new work (max-log cost): {total / 3600:.1f} CPU-hours")


def matrix_summary() -> None:
    """Write the matrix-extension crossings and print them.

    For each configuration, tree detector and MCS class: the Stage C max-log
    crossing, the log-sum-exp and LUT crossings, and their gains in dB.
    """
    import re
    import run_uplink_phase2_stageC as stage_c
    rows = []
    for c in matrix_configs():
        reference = stage_c.curves(c["source"])
        found = {}
        if c["folder"].exists():
            for path in c["folder"].glob("*.json"):
                match = re.fullmatch(r"(lse|lut)_(-?\d+)dB", path.stem)
                if match:
                    for method, per in stage.class_per(json.loads(path.read_text())).items():
                        found.setdefault((match[1], method), {})[int(match[2])] = per
        cycle = [int(x) for x in stage_c.MODULATIONS[c["qm"]][1].split(",")][:c["U"]]
        for detector in MATRIX_DETECTORS:
            row = {"channel": c["channel"], "M": c["M"], "U": c["U"], "qm": c["qm"], "detector": detector}
            for mcs in cycle:
                values = {"maxlog": stage.crossing(stage.per_class(reference.get(("main", detector), {}), mcs))}
                for tag in MATRIX_RULES:
                    values[tag] = stage.crossing(stage.per_class(found.get((tag, detector), {}), mcs))
                row[f"mcs{mcs}"] = {k: None if v is None else round(v, 2) for k, v in values.items()}
                for tag in MATRIX_RULES:
                    a, b = values["maxlog"], values[tag]
                    row[f"mcs{mcs}"][f"{tag}_gain_db"] = None if a is None or b is None else round(a - b, 2)
            rows.append(row)
    MATRIX.mkdir(parents=True, exist_ok=True)
    (MATRIX / "matrix_crossings.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows:
        cells = [f"{k.upper()}: max-log {v['maxlog']!s:>6s}, Jacobian gain {v['lse_gain_db']!s:>5s}, table {v['lut_gain_db']!s:>5s}"
                 for k, v in row.items() if k.startswith("mcs")]
        print(f"{row['channel']:8s} {row['M']:4d}x{row['U']:<3d} q{row['qm']} {row['detector']:9s} " + " | ".join(cells))


def main() -> None:
    """Command-line entry point: ``verify``, ``run``, ``summary``, ``matrix`` or ``matrix-summary``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["verify", "run", "summary", "matrix", "matrix-summary"])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--anchors", default=",".join(stage.ANCHORS))
    args = parser.parse_args()
    if args.stage == "verify":
        verify()
    elif args.stage == "summary":
        summary()
    elif args.stage == "matrix":
        matrix(args.workers, args.plan)
    elif args.stage == "matrix-summary":
        matrix_summary()
    else:
        run(args.anchors.split(","), args.workers, args.plan)


if __name__ == "__main__":
    main()
