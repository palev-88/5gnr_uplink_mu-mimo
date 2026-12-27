"""Paired check of the zero-prior estimator against the exact CDL power-delay profile.

The known-PDP reference of the Stage C/D campaigns (`frequency_lmmse`) uses a pooled
CDL profile: an equal mixture of the CDL-D table and the evaluated NLOS table. This
script also runs it with the exact table that generates each slot (`--cdl-prior exact`)
and compares three receivers on identical slots:
  - `zero_prior` : `nonparametric_eb` (study default),
  - `pooled`     : `frequency_lmmse` with the pooled profile,
  - `exact`      : `frequency_lmmse` with the exact profile.
Seeds, slots and settings are those of the Stage C/D campaigns. Finished points are
reused, so an interrupted run can be restarted.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "campaigns"))
import campaign_common  # noqa: E402

RUNS = ROOT / "matlab" / "results" / "nr_uplink_exact_cdl_prior_2026-12-27"
OUT = ROOT / "results" / "data" / "exact_cdl_prior_check.json"
SEED, SLOTS = 19047623, 1000
DETECTORS = ("LMMSE", "EP", "FlexCore")
MCS_CYCLE = {4: "10,13,16", 6: "17,20,23"}
# (channel, M, U, bits per symbol, first and last SNR [dB] of the 1 dB grid)
CONFIGS = (
    ("cdl_c", 4, 3, 4, 8, 21),
    ("cdl_c", 16, 8, 4, 3, 18),
    ("cdl_c", 64, 16, 4, -5, 6),
    ("cdl_c", 64, 16, 6, 3, 13),
    ("cdl_a", 64, 16, 4, -9, -1),
    ("cdl_d", 16, 8, 4, 8, 26),
)
ARMS = {
    "zero_prior": ("--estimator", "nonparametric_eb"),
    "pooled": ("--estimator", "frequency_lmmse", "--cdl-prior", "pooled"),
    "exact": ("--estimator", "frequency_lmmse", "--cdl-prior", "exact"),
}


def users_path(arm: str, config: tuple, snr: int) -> Path:
    channel, m, u, qm = config[:4]
    return RUNS / arm / f"{channel}_{m}x{u}_q{qm}" / f"{snr}.csv"


def run_point(exe: Path, arm: str, config: tuple, snr: int, threads: int) -> None:
    """Run one SNR point of one receiver unless its per-user records exist."""
    path = users_path(arm, config, snr)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv, tmp_json = path.with_suffix(".tmp.csv"), path.with_suffix(".tmp.json")
    for tmp in (tmp_csv, tmp_json):
        tmp.unlink(missing_ok=True)
    channel, m, u, qm = config[:4]
    subprocess.run([
        str(exe), "--output", str(tmp_json), "--user-records", str(tmp_csv),
        "--radio", "mu1_fixture", "--channel", channel, "--channel-backend", "tiled",
        "--antennas", str(m), "--users", str(u), "--slots", str(SLOTS), "--seed", str(SEED),
        "--snr-db", str(snr), "--snr-reference", "received", "--ray-power", "equalized",
        "--csi", "estimated", "--noise", "estimated", *ARMS[arm],
        "--mcs-table", "1", "--mcs-cycle", MCS_CYCLE[qm], "--methods", ",".join(DETECTORS),
        "--tb-acceptance", "crc_only", "--ldpc-rule", "nms", "--min-sum-factor", "0.75", "--decoder-early-stop",
        "--ep-variance-floor", "0.01", "--ep-iterations", "6", "--flexcore-paths", "128", "--tree-llr", "maxlog",
        "--transport-only", "--normal-priority", "--threads", str(threads),
    ], check=True, stdout=subprocess.DEVNULL)
    tmp_json.unlink()
    tmp_csv.replace(path)


def failures(path: Path) -> dict[tuple[str, int], list[int]]:
    """Map (detector, MCS) to [failed blocks, transport blocks]."""
    counts: dict[tuple[str, int], list[int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            entry = counts.setdefault((row["method"], int(row["mcs"])), [0, 0])
            entry[0] += int(row["failed"])
            entry[1] += 1
    return counts


def crossing_10pct(points: list[tuple[int, float]]) -> float | None:
    """First downward log-linear 10%-BLER crossing (campaign convention)."""
    for (s0, b0), (s1, b1) in zip(points, points[1:]):
        if b0 >= 0.1 > b1:
            return float(s1) if b1 <= 0 else s0 + math.log(b0 / 0.1) / math.log(b0 / b1) * (s1 - s0)
    return None


def statistics(curves: list[dict], arm: str, reference: str) -> dict[str, float]:
    delta = np.array([c[f"{arm}_snr_10pct_db"] - c[f"{reference}_snr_10pct_db"] for c in curves])
    values = (delta.min(), *np.percentile(delta, [10, 50, 90]), delta.max())
    return {name: round(float(v), 3) for name, v in zip(("min", "p10", "median", "p90", "max"), values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exe", type=Path, default=campaign_common.default_sim_exe(ROOT))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    jobs = [(arm, c, snr) for c in CONFIGS for arm in ARMS for snr in range(c[4], c[5] + 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda job: run_point(args.exe, *job, args.threads), jobs))

    curves = []
    for config in CONFIGS:
        channel, m, u, qm, first, last = config
        grid = range(first, last + 1)
        counts = {arm: {snr: failures(users_path(arm, config, snr)) for snr in grid} for arm in ARMS}
        for detector in DETECTORS:
            for mcs in map(int, MCS_CYCLE[qm].split(",")):
                key = (detector, mcs)
                curve = {"channel": channel, "M": m, "U": u, "qm": qm, "detector": detector, "mcs": mcs}
                for arm in ARMS:
                    value = crossing_10pct([(s, counts[arm][s][key][0] / counts[arm][s][key][1]) for s in grid])
                    curve[f"{arm}_snr_10pct_db"] = None if value is None else round(value, 4)
                curve["points"] = [{"snr_db": s, "transport_blocks": counts["exact"][s][key][1],
                                    **{f"{arm}_failed": counts[arm][s][key][0] for arm in ARMS}} for s in grid]
                curves.append(curve)
    bracketed = [c for c in curves if all(c[f"{arm}_snr_10pct_db"] is not None for arm in ARMS)]
    document = {
        "description": "Required SNR at 10% BLER with the zero-prior estimator (nonparametric_eb), the pooled LOS/NLOS "
                       "CDL profile (frequency_lmmse) and the exact generating CDL profile (frequency_lmmse "
                       "--cdl-prior exact) on identical slots, with the Stage C/D settings.",
        "seed": SEED, "slots": SLOTS, "thresholds": len(curves), "bracketed": len(bracketed),
        "delta_db": {
            "zero_prior_minus_exact": statistics(bracketed, "zero_prior", "exact"),
            "pooled_minus_exact": statistics(bracketed, "pooled", "exact"),
            "zero_prior_minus_pooled": statistics(bracketed, "zero_prior", "pooled"),
        },
        "curves": curves,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: document[k] for k in ("thresholds", "bracketed", "delta_db")}, indent=1))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
