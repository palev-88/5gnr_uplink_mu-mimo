"""Exact paired slot bootstrap of the 10% BLER thresholds (Stage C and Stage D).

The published intervals (``compute_crossing_cis.py``) draw parametric binomial
counts independently at every SNR point. The campaign, however, reuses the same
slots at all SNR points and for all detectors. This script resamples slot
indices jointly (2,000 draws) over the per-UE failure records, so both
dependencies are kept, and reports marginal half-widths and the resolution of
threshold differences between detectors that are adjacent in rank.

Reads ``main*_users.csv`` under ``--results`` and writes
``results/data/paired_slot_bootstrap.json``. The raw records are not part of the
public repository.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "data"
STAGES = ("nr_uplink_phase2_stageC_2026-11-29_npeb", "nr_uplink_phase2_stageD_2026-11-29_npeb")
TARGET, DRAWS, SEED = 0.1, 2000, 1
NAME = re.compile(r"main(?:x\d+)?(?:-[A-Za-z]+)?_(-?\d+)dB_users")


def crossings(snr: list[int], bler: np.ndarray) -> np.ndarray:
    """First downward 10% crossing of each row of ``bler`` (draws x SNR), log-linear in BLER."""
    out = np.full(bler.shape[0], np.nan)
    pending = np.ones(bler.shape[0], bool)
    for k in range(len(snr) - 1):
        a, b = bler[:, k], bler[:, k + 1]
        hit = pending & (a >= TARGET) & (b < TARGET)
        inner = hit & (b > 0)
        out[hit & (b <= 0)] = snr[k + 1]
        out[inner] = snr[k] + np.log(a[inner] / TARGET) / np.log(a[inner] / b[inner]) * (snr[k + 1] - snr[k])
        pending[hit] = False
    return out


def load(folder: Path) -> dict:
    """{(detector, mcs): {snr: {slot: [failed, UEs]}}} from the per-UE records of one configuration."""
    data: dict = {}
    for path in folder.glob("main*_users.csv"):
        match = NAME.fullmatch(path.stem)
        if not match:
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                slots = data.setdefault((row["method"], int(row["mcs"])), {}).setdefault(int(match[1]), {})
                entry = slots.setdefault(int(row["block"]), [0, 0])
                entry[0] += int(row["failed"])
                entry[1] += 1
    return data


def percentiles(values) -> dict:
    q = np.percentile(values, [10, 25, 50, 75, 90, 100])
    return dict(zip(("p10", "p25", "median", "p75", "p90", "max"), np.round(q, 3).tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "matlab" / "results", help="raw campaign record root")
    args = parser.parse_args()
    folders = [f for stage in STAGES for f in sorted({p.parent for p in (args.results / stage).rglob("main_*_users.csv")})]
    if not folders:
        raise SystemExit(f"No Stage C/D per-UE records under {args.results}")
    published = {(r["folder"], r["detector"], r["mcs"]): r for r in json.loads(
        (DATA / "crossing_confidence_intervals.json").read_text(encoding="utf-8"))["crossings"]}
    rng = np.random.default_rng(SEED)
    single, pairs = [], []
    for folder in folders:
        weights, kept = None, {}
        for (detector, mcs), by_snr in load(folder).items():
            snr = sorted(by_snr)
            slots = max(max(d) for d in by_snr.values()) + 1
            if any(len(d) != slots for d in by_snr.values()):
                continue
            fail = np.array([[by_snr[s][b][0] / by_snr[s][b][1] for b in range(slots)] for s in snr])
            if weights is None or weights.shape[1] != slots:
                weights = rng.multinomial(slots, np.ones(slots) / slots, size=DRAWS).astype(np.float64)
            draws = crossings(snr, weights @ fail.T / slots)
            point = crossings(snr, fail.mean(1)[None])[0]
            if np.isnan(point) or np.isfinite(draws).mean() < 0.9:
                continue
            kept[(detector, mcs)] = (point, draws)
            record = published.get(("matlab/results/" + folder.relative_to(args.results).as_posix(), detector, mcs))
            if record:
                low, high = np.nanpercentile(draws, [2.5, 97.5])
                single.append((by_snr[snr[0]][0][1], 0.5 * (high - low),
                               record["block_halfwidth_db"], record["slot_halfwidth_db"]))
        for mcs in {key[1] for key in kept}:
            ranked = sorted((value[0], key) for key, value in kept.items() if key[1] == mcs)
            for (p0, a), (p1, b) in zip(ranked, ranked[1:]):
                low, high = np.nanpercentile(kept[b][1] - kept[a][1], [2.5, 97.5])
                pairs.append((p1 - p0, 0.5 * (high - low), low > 0))
        print(f"{folder.relative_to(args.results).as_posix()}: {len(single)} thresholds, {len(pairs)} pairs", flush=True)
    s, p = np.array(single), np.array(pairs, dtype=float)
    edges = [0, 0.05, 0.1, 0.2, 0.5, np.inf]
    document = {
        "scope": "Stage C/D zero-prior campaigns; joint resampling of slot indices across SNR points and detectors",
        "draws": DRAWS, "seed": SEED,
        "marginal": {
            "thresholds": len(s), "halfwidth_db": percentiles(s[:, 1]),
            "published_block_halfwidth_db": percentiles(s[:, 2]), "published_slot_halfwidth_db": percentiles(s[:, 3]),
            "ratio_to_block": percentiles(s[:, 1] / s[:, 2]), "ratio_to_slot": percentiles(s[:, 1] / s[:, 3]),
            "fraction_above_slot": round(float(np.mean(s[:, 1] > s[:, 3])), 3),
            "median_ratio_to_slot_by_ues_per_mcs": {
                str(int(k)): round(float(np.median((s[:, 1] / s[:, 3])[s[:, 0] == k])), 2) for k in np.unique(s[:, 0])},
        },
        "adjacent_pairs": {
            "pairs": len(p), "halfwidth_db": percentiles(p[:, 1]),
            "significant_fraction_by_difference_db": {
                f"{lo}-{hi}": {"pairs": int(m.sum()), "significant": round(float(p[m, 2].mean()), 3)}
                for lo, hi in zip(edges, edges[1:]) for m in [(p[:, 0] >= lo) & (p[:, 0] < hi)]},
        },
    }
    out = DATA / "paired_slot_bootstrap.json"
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
