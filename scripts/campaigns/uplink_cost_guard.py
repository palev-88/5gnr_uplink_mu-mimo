"""Cost guard for NR uplink detector campaigns (Phase 2 enabler 6, 22 Nov 2026).

Predicts the wall time and peak memory of one ``nr_uplink_sim`` case
from a structural complexity model and refuses cases over budget, so that a
Phase 2 runner never launches a run that would take hours or exceed the
2 GB native memory guard.

Model. Each detector is calibrated in its own process. Its wall time per
slot is ``sum_i a_i * f_i(case)``: the ``f_i`` are operation-count terms of
the shared slot work (ray channel, DM-RS training, LDPC decoding at the
maximum sweep count) and of the detector structure (below). The
``a_i >= 0`` are fitted by non-negative least squares on relative error.
The prediction is multiplied by the in-sample envelope
``max(measured / fitted)``, so it bounds every calibrated point.
Leave-one-configuration-out ratios are stored with the model as the
extrapolation check.

A case running several detectors draws one channel per slot and shares it
(``native/tools/nr_uplink_sim_cli.cpp``). The guard therefore keeps the
shared terms only in the costliest detector and removes each other
detector's fitted shared part. Validated against 22 independently measured
multi-detector runs (3x4 to 1024x16, QPSK to 256-QAM): measured/predicted
0.51-0.92 (one single-detector 12 ms point at 1.01). Summing the full
per-detector models instead over-predicts large-M cases by up to 5x. Peak
memory is the largest per-detector prediction.

Calibration runs one process at a time at 0 dB received SNR with DM-RS
CSI, CDL-C and the NMS decoder. Each run has six slots, so the per-slot
time includes a share of process start-up. Times are host wall times on
the calibration machine, not hardware cost estimates. The UMa population
prior (a one-off start-up cost) is not calibrated.

Cost depends on SNR, and 0 dB is not always the worst point. Against the
Phase 1b NMS runs (2,000 slots each, two worker processes sharing the
machine) measured/predicted is 0.39-1.72: highest near 6 dB at 3x4 and at
-4 dB at 16x4, lowest at high SNR. The budget test therefore uses
``margin`` (default 2) times the prediction; the subprocess timeout is a
further 2x above that. Sum-product decoding is outside the calibration
(up to 5.3x the NMS prediction) and is reported as a warning.

Refusals:

- Exact APP with Q^U > 4,096 (the simulator refuses it as well);
- ``margin`` x predicted wall time above ``--max-seconds`` (default 3,600 s);
- predicted peak memory above ``--max-memory-mb`` (default 1,500 MB;
  the simulator aborts at 2 GB).

Usage (from the repository root)::

    python -I scripts/campaigns/uplink_cost_guard.py --calibrate <simulator.exe>
    python -I scripts/campaigns/uplink_cost_guard.py --rebuild <calibration run directory>
    python -I scripts/campaigns/uplink_cost_guard.py --antennas 256 --users 48 --qm 4 --slots 1000 \\
        --methods LMMSE,EP,K-best [--max-seconds 3600]

Runners import ``predict`` and ``check``.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "matlab" / "results" / "nr_uplink_cost_calibration_2026-11-22"
# Fitted models ship with the scripts; `--calibrate` rewrites them for the local machine.
MODEL_DIR = Path(__file__).resolve().parent / "cost_models"
MODEL = MODEL_DIR / "cost_model.json"  # direct channel backend (Phase 1b build)
# Tiled channel backend (--channel-backend tiled, -fcx-limited-range build).
MODELS = {"direct": MODEL, "tiled": MODEL_DIR / "cost_model_tiled.json"}


def load_model(backend: str = "direct") -> dict:
    return json.loads(MODELS[backend].read_text())
METHODS = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD", "Exact APP"]
APP_LIMIT = 4096
SPA_FACTOR = 5.3  # measured Phase 1b SPA wall over the NMS prediction (worst case)
FIXTURE = ["--channel", "cdl_c", "--estimator", "frequency_lmmse", "--noise", "estimated",
           "--ray-power", "equalized", "--normal-priority", "--snr-reference", "received",
           "--ldpc-rule", "nms", "--min-sum-factor", "0.75", "--decoder-early-stop",
           "--tb-acceptance", "crc_only", "--ep-variance-floor", "0.01", "--csi", "estimated",
           "--snr-db", "0", "--seed", "40817"]
DEFAULTS = {"prbs": 2, "dmrs_symbols": 0, "kbest_list": 16, "sphere_node_budget": 128,
            "flexcore_paths": 64, "sumis_subspace": 3, "fsd_full_levels": 1, "ep_iterations": 6,
            "ldpc_iterations": 10, "rays": 480}


def normalize(case: dict) -> dict:
    """Fill defaults and derived sizes: Q, tones, data REs per UE."""
    c = {**DEFAULTS, **case}
    c["Q"] = 2 ** c["qm"]
    if not c["dmrs_symbols"]:  # simulator 'auto' rule
        c["dmrs_symbols"] = 2 if c["users"] <= 16 else 4 if c["users"] <= 32 else 8
    c["tones"] = 12 * c["prbs"]
    c["R"] = c["prbs"] * min(156, 12 * 14 - 12 * c["dmrs_symbols"])
    return c


# Operation-count terms per slot. M antennas, U users, Q constellation size,
# R data REs (per UE, shared by all UEs), T tones.
def terms(kind: str, c: dict) -> list[float]:
    if kind == "memory":  # MB: process base, received grid, per-tone channels
        M, U, T = c["antennas"], c["users"], c["tones"]
        return [1.0, M * T * 14, M * U * T * 8]
    return shared_terms(c) + detector_terms(kind, c)


def shared_terms(c: dict) -> list[float]:
    M, U, R, T = c["antennas"], c["users"], c["R"], c["tones"]
    return [1.0,                                      # process, slot loop, start-up share
            c["rays"] * M * T * U,                    # ray sum per antenna, tone and UE
            T * T * M * U,                            # frequency LMMSE per antenna and UE
            U * R * c["qm"] * c["ldpc_iterations"]]   # LDPC at the maximum sweep count


def detector_terms(method: str, c: dict) -> list[float]:
    M, U, Q, R, T = c["antennas"], c["users"], c["Q"], c["R"], c["tones"]
    llr = R * U * Q * c["qm"]                         # max-log LLRs over the constellation
    if method == "LMMSE":      # matched filter, per-tone filter
        return [R * U * M, llr, T * (M * U * U + U ** 3)]
    if method == "EP":         # per-RE iterations with U x U inverses
        I = c["ep_iterations"]
        return [R * U * M, R * I * U ** 3, R * I * U * Q, llr]
    if method == "K-best":     # K survivors x Q children per level
        return [R * U * M, R * U * c["kbest_list"] * Q, R * U * U * Q, llr, T * U ** 3]
    if method == "STS-SD":     # node budget x Q children (worst case)
        return [R * U * M, R * c["sphere_node_budget"] * Q, R * U * U * Q, llr, T * U ** 3]
    if method == "LFSD":       # Q^p full levels, single path below
        return [R * U * M, R * Q ** c["fsd_full_levels"] * U * U, R * U * U * Q, llr, T * U ** 3]
    if method == "FlexCore":   # P paths through U levels
        return [R * U * M, R * c["flexcore_paths"] * U * U, R * U * U * Q, llr, T * (U ** 3 + U * Q)]
    if method == "SUMIS":      # real model: 2U dims, sqrt(Q)^n_s candidates each
        n = c["sumis_subspace"]
        return [R * U * M, R * 2 * U * math.sqrt(Q) ** n * n * n, R * (2 * U) ** 2, T * (2 * U) ** 3, llr]
    if method == "Exact APP":  # Q^U hypotheses with an M x U residual each
        return [R * Q ** U * (M * U + U), R * U * c["qm"] * Q ** U]
    raise KeyError(method)


def nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Small active-set NNLS (Lawson-Hanson); avoids a SciPy dependency."""
    n = A.shape[1]
    x = np.zeros(n)
    passive = np.zeros(n, bool)
    for _ in range(10 * n):
        w = A.T @ (b - A @ x)
        if passive.all() or w[~passive].max(initial=-1) <= 1e-12 * max(1, abs(w).max()):
            break
        passive[np.argmax(np.where(passive, -np.inf, w))] = True
        while True:
            z = np.zeros(n)
            z[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if (z[passive] > 0).all():
                x = z
                break
            mask = passive & (z <= 0)
            alpha = np.min(x[mask] / (x[mask] - z[mask]))
            x = x + alpha * (z - x)
            passive &= x > 1e-15
    return x


def fit(rows: list[tuple[dict, float]], kind: str) -> dict:
    """Fit coefficients on relative error, then the in-sample envelope."""
    F = np.array([terms(kind, c) for c, _ in rows], float)
    y = np.array([t for _, t in rows], float)
    scale = F.max(axis=0)
    scale[scale == 0] = 1
    a = nnls(F / scale / y[:, None], np.ones(len(y))) / scale
    ratios = y / np.maximum(F @ a, 1e-12)
    return {"coefficients": a.tolist(), "envelope": max(1.0, float(ratios.max())),
            "fit_ratio_min": float(ratios.min()), "fit_ratio_max": float(ratios.max()), "points": len(y)}


def kind_of(component: str) -> str:
    return "memory" if component.startswith("memory") else component


def evaluate(entry: dict, component: str, c: dict) -> float:
    return entry["envelope"] * float(np.dot(entry["coefficients"], terms(kind_of(component), c)))


def predict(case: dict, model: dict | None = None) -> dict:
    """Predicted per-slot ms per detector, total wall seconds and peak MB."""
    model = model or json.loads(MODEL.read_text())
    c = normalize(case)
    per_slot = {m: evaluate(model["components"][m], m, c) for m in c["methods"]}
    # The shared slot work runs once: keep it in the costliest detector only and
    # take each other detector's own fitted shared part out (see module notes).
    count = len(shared_terms(c))
    shared = {m: model["components"][m]["envelope"]
              * float(np.dot(model["components"][m]["coefficients"][:count], shared_terms(c)))
              for m in c["methods"]}
    top = max(per_slot, key=per_slot.get)
    slot_ms = per_slot[top] + sum(per_slot[m] - shared[m] for m in per_slot if m != top)
    memory = max(evaluate(model["components"]["memory_" + m], "memory", c) for m in c["methods"])
    return {"per_slot_ms": per_slot, "slot_ms": slot_ms, "seconds": c["slots"] * slot_ms / 1000,
            "memory_mb": memory}


def check(case: dict, max_seconds: float = 3600, max_memory_mb: float = 1500,
          model: dict | None = None, margin: float = 2.0) -> dict:
    """Prediction plus refusal reasons; an empty list means the case may run."""
    c = normalize(case)
    reasons = []
    if "Exact APP" in c["methods"] and c["Q"] ** c["users"] > APP_LIMIT:
        reasons.append(f"Exact APP needs Q^U = {c['Q']}^{c['users']} > {APP_LIMIT} hypotheses per RE")
        c = {**c, "methods": [m for m in c["methods"] if m != "Exact APP"]}
    result = predict(c, model) if c["methods"] else {"per_slot_ms": {}, "slot_ms": 0, "seconds": 0,
                                                     "memory_mb": 0}
    if c.get("ldpc_rule", "nms") == "spa":
        # Uncalibrated: scale by the largest Phase 1b SPA/NMS-prediction ratio.
        result["seconds"] *= SPA_FACTOR
        result["slot_ms"] *= SPA_FACTOR
    result["budget_seconds"] = margin * result["seconds"]
    if result["budget_seconds"] > max_seconds:
        reasons.append(f"{margin:g} x predicted {result['seconds']:.0f} s exceeds {max_seconds:.0f} s")
    if result["memory_mb"] > max_memory_mb:
        reasons.append(f"predicted {result['memory_mb']:.0f} MB exceeds {max_memory_mb:.0f} MB")
    # Settings the calibration did not cover: the prediction is then not a bound.
    warnings = []
    if c.get("ldpc_rule", "nms") != "nms":
        warnings.append("decoder rule outside calibration (NMS only); prediction scaled by SPA_FACTOR (Phase 1b SPA runs reached 5.3x)")
    if c["ldpc_iterations"] > 10:
        warnings.append("more than 10 decoder sweeps: decoder term extrapolated linearly")
    if c.get("channel", "cdl_c") not in ("cdl_c", "cdl_a", "cdl_d"):
        warnings.append("channel outside calibration (CDL); UMa adds a one-off population-prior start-up")
    if c["prbs"] != 2:
        warnings.append("allocation other than 2 PRB extrapolated through R and T")
    # A subprocess timeout well above the prediction catches model failures.
    result.update(refused=reasons, warnings=warnings, timeout_seconds=max(120.0, 2 * result["budget_seconds"]))
    return result


# Calibration grid: (antennas, users, qm, methods, extra options). Methods are
# limited where a point would be slow; the model extrapolates from structure.
ALL7 = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
NO_SUMIS = [m for m in ALL7 if m != "SUMIS"]
GRID = [
    (4, 3, 4, ALL7 + ["Exact APP"], {}), (4, 2, 4, ["Exact APP"], {}), (4, 2, 6, ["Exact APP"], {}),
    (8, 6, 2, ["Exact APP"], {}), (16, 4, 4, ALL7, {}), (16, 8, 4, ALL7, {}), (16, 16, 4, ALL7, {}),
    (16, 4, 2, ALL7, {}), (16, 4, 6, ALL7, {}), (16, 4, 8, ALL7, {}), (64, 8, 4, ALL7, {}),
    (64, 24, 4, ALL7, {}), (64, 48, 4, NO_SUMIS, {}), (256, 16, 4, ALL7, {}), (256, 48, 4, NO_SUMIS, {}),
    (1024, 16, 4, NO_SUMIS, {}), (64, 16, 8, NO_SUMIS, {}),
    (16, 4, 4, ["K-best"], {"kbest_list": 32}), (16, 4, 4, ["STS-SD"], {"sphere_node_budget": 256}),
    (16, 4, 4, ["FlexCore"], {"flexcore_paths": 128}), (16, 4, 4, ["SUMIS"], {"sumis_subspace": 4}),
    (16, 4, 4, ["LFSD"], {"fsd_full_levels": 2}),
]
FLAGS = {"kbest_list": "--kbest-list", "sphere_node_budget": "--sphere-node-budget",
         "flexcore_paths": "--flexcore-paths", "sumis_subspace": "--sumis-subspace",
         "fsd_full_levels": "--fsd-full-levels"}
CAL_SLOTS = 6
# One shared modulation per case (the detectors use one constellation).
MCS = {2: ["--mcs-cycle", "5"], 4: ["--mcs-cycle", "10,13,16"], 6: ["--mcs-cycle", "20,24"],
       8: ["--mcs-table", "2", "--mcs-cycle", "22,25"]}


def calibrate(exe: Path, backend: str = "direct") -> None:
    """Time every detector in its own process, sequentially (one core)."""
    run = CALIBRATION / datetime.now().strftime("run_%Y%m%d_%H%M%S") if backend == "direct" else \
        CALIBRATION / datetime.now().strftime(f"run_{backend}_%Y%m%d_%H%M%S")
    run.mkdir(parents=True)
    records = []
    for index, (M, U, qm, methods, extra) in enumerate(GRID):
        for method in methods:
            stem = run / f"p{index:02d}_{M}x{U}_q{qm}_{method.replace(' ', '_')}"
            command = [str(exe), *FIXTURE, "--antennas", str(M), "--users", str(U), *MCS[qm],
                       "--slots", str(CAL_SLOTS), "--methods", method,
                       "--output", f"{stem}.json", "--user-records", f"{stem}.csv"]
            if backend != "direct":
                command += ["--channel-backend", backend]
            for key, value in extra.items():
                command += [FLAGS[key], str(value)]
            start = time.perf_counter()
            done = subprocess.run(command, capture_output=True, text=True)
            wall = time.perf_counter() - start
            if done.returncode:
                raise RuntimeError(f"{stem.name}: {done.stderr.strip()}")
            records.append({"point": stem.name, "antennas": M, "users": U, "qm": qm, "extra": extra,
                            "method": method, "slots": CAL_SLOTS, "wall_seconds": wall,
                            "command": command[1:], "result": f"{stem.name}.json"})
            print(f"{stem.name}: {wall:.2f} s", flush=True)
    (run / "calibration_runs.json").write_text(json.dumps(records, indent=1) + "\n")
    build_model(run, backend)


def load_rows(run: Path) -> dict:
    rows = {}
    for record in json.loads((run / "calibration_runs.json").read_text()):
        result = json.loads((run / record["result"]).read_text())
        case = normalize({"antennas": record["antennas"], "users": record["users"], "qm": record["qm"],
                          "dmrs_symbols": result["dmrs_symbols"], **record["extra"]})
        case["R"] = result["data_re_per_ue"]
        rows.setdefault(record["method"], []).append((case, 1000 * record["wall_seconds"] / record["slots"]))
        rows.setdefault("memory_" + record["method"], []).append((case, result["peak_working_set_bytes"] / 1e6))
    return rows


def configuration(case: dict) -> tuple:
    return tuple(case[k] for k in ("antennas", "users", "qm", *FLAGS))


def build_model(run: Path, backend: str = "direct") -> dict:
    rows = load_rows(run)
    model = {"scope": "Host wall time of nr_uplink_sim on the calibration machine, one process per "
                      "detector, 6 slots, 0 dB received SNR, DM-RS CSI, CDL-C, NMS decoder. "
                      "Not a hardware cost model.",
             "channel_backend": backend,
             "calibration_run": str(run.relative_to(ROOT)).replace("\\", "/"),
             "created": datetime.now().isoformat(timespec="seconds"), "components": {}, "holdout": {}}
    for component, data in rows.items():
        kind = kind_of(component)
        model["components"][component] = fit(data, kind)
        # Leave-one-configuration-out: refit without each configuration and predict it.
        worst, held_out = 1.0, None
        for held in {configuration(c) for c, _ in data}:
            train = [(c, t) for c, t in data if configuration(c) != held]
            if len(train) < len(terms(kind, data[0][0])):
                continue
            entry = fit(train, kind)
            for c, t in data:
                if configuration(c) == held:
                    ratio = t / max(evaluate(entry, kind, c), 1e-12)
                    if ratio > worst:
                        worst, held_out = ratio, held
        model["holdout"][component] = {"worst_measured_over_predicted": worst,
                                       "worst_configuration": held_out}
    MODELS[backend].write_text(json.dumps(model, indent=1) + "\n")
    for component, entry in model["components"].items():
        print(f"{component:20s} fit {entry['fit_ratio_min']:.2f}-{entry['fit_ratio_max']:.2f} "
              f"holdout {model['holdout'][component]['worst_measured_over_predicted']:.2f} "
              f"{model['holdout'][component]['worst_configuration']}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--calibrate", type=Path, metavar="SIMULATOR")
    parser.add_argument("--rebuild", type=Path, metavar="RUN_DIRECTORY")
    parser.add_argument("--backend", choices=sorted(MODELS), default="direct")
    parser.add_argument("--antennas", type=int)
    parser.add_argument("--users", type=int)
    parser.add_argument("--qm", type=int, default=4)
    parser.add_argument("--slots", type=int, default=1000)
    parser.add_argument("--methods", default=",".join(ALL7))
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--max-memory-mb", type=float, default=1500)
    parser.add_argument("--margin", type=float, default=2.0)
    for key in FLAGS:
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.calibrate.resolve(), args.backend)
        return
    if args.rebuild:
        build_model(args.rebuild.resolve(), args.backend)
        return
    if not (args.antennas and args.users):
        parser.error("give --antennas and --users, or --calibrate")
    case = {"antennas": args.antennas, "users": args.users, "qm": args.qm, "slots": args.slots,
            "methods": args.methods.split(",")}
    case.update({k: getattr(args, k) for k in FLAGS if getattr(args, k) is not None})
    result = check(case, args.max_seconds, args.max_memory_mb, model=load_model(args.backend), margin=args.margin)
    print(json.dumps(result, indent=1))
    sys.exit(1 if result["refused"] else 0)


if __name__ == "__main__":
    main()
