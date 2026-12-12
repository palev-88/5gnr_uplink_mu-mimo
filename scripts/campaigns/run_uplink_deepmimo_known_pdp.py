"""Paired DeepMIMO control: known-PDP `frequency_lmmse` against the zero-prior estimator.

The full zero-prior campaign (`run_uplink_full_npeb.py`) ran DeepMIMO only with
`--estimator nonparametric_eb`. This driver reruns a bounded subset with the
ray bank's calibration power-delay profile (`--estimator frequency_lmmse`),
keeping every other option, the seed, the slot count and the SNR points equal
to the saved zero-prior main records, so both estimators see identical
geometries, noise and payloads. Output goes to a new preserved directory.

Subset: `deepmimo_los` and `deepmimo_nlos`, `64x16` and `256x16`, 16-QAM,
detectors LMMSE, EP, LFSD and FlexCore, 960 slots (20 passes over the 48
held-out campus groups), SNR points within 2 dB of the zero-prior crossings.

Usage: python -I scripts/campaigns/run_uplink_deepmimo_known_pdp.py [--workers 2] [--threads 4] [--summary-only]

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
import run_uplink_full_npeb as npeb  # noqa: E402

OUT = npeb.RESULTS / "nr_uplink_phase2_deepmimo_2026-11-30_known_pdp"
CONFIGS = [("deepmimo_los", 64, 16, 4), ("deepmimo_los", 256, 16, 4),
           ("deepmimo_nlos", 64, 16, 4), ("deepmimo_nlos", 256, 16, 4)]
DETS = ["LMMSE", "EP", "LFSD", "FlexCore"]
MARGIN_DB = 2


def known_pdp_cmd(channel: str, M: int, qm: int, snr: int, slots: int, threads: int) -> list[str]:
    """Zero-prior DeepMIMO command with only the estimator switched to the calibrated PDP."""
    cmd = npeb.deepmimo_cmd(channel, M, qm, snr, slots, DETS, threads)
    cmd[cmd.index("--estimator") + 1] = "frequency_lmmse"
    return cmd


def snr_points(channel: str, M: int, U: int, qm: int) -> list[int]:
    """Zero-prior main SNRs within MARGIN_DB of any of the DETS crossings."""
    folder = npeb.DEEPMIMO_NPEB / channel / f"{M}x{U}_q{qm}"
    rows = json.loads((npeb.DEEPMIMO_NPEB / "deepmimo_crossings.json").read_text(encoding="utf-8"))
    xs = [v for r in rows if (r["channel"], r["M"], r["U"], r["qm"]) == (channel, M, U, qm)
          and r["detector"] in DETS for k, v in r.items() if k.endswith("_db") and v is not None]
    lo, hi = min(xs) - MARGIN_DB, max(xs) + MARGIN_DB
    snrs = set()
    for f in folder.glob("main*_*dB.json"):
        m = re.search(r"_(-?\d+)dB\.json$", f.name)
        if m and lo <= int(m.group(1)) <= hi:
            snrs.add(int(m.group(1)))
    return sorted(snrs)


def summarize() -> None:
    """Write paired crossings (known PDP, zero prior, delta) to `known_pdp_crossings.json`."""
    npeb_rows = json.loads((npeb.DEEPMIMO_NPEB / "deepmimo_crossings.json").read_text(encoding="utf-8"))
    rows = []
    for ch, M, U, qm in CONFIGS:
        data = npeb.stage_c_mod.curves(OUT / ch / f"{M}x{U}_q{qm}")
        cycle = [int(x) for x in npeb.stage_c_mod.MODULATIONS[qm][1].split(",")]
        for det in DETS:
            ref = next(r for r in npeb_rows if (r["channel"], r["M"], r["U"], r["qm"], r["detector"])
                       == (ch, M, U, qm, det))
            row = {"channel": ch, "M": M, "U": U, "qm": qm, "detector": det}
            for mcs in cycle:
                val = npeb.stage_a_mod.crossing(npeb.stage_a_mod.per_class(data.get(("main", det), {}), mcs))
                known = None if val is None else round(val, 2)
                zero = ref.get(f"mcs{mcs}_db")
                row[f"mcs{mcs}_known_pdp_db"] = known
                row[f"mcs{mcs}_zero_prior_db"] = zero
                row[f"mcs{mcs}_delta_db"] = None if known is None or zero is None else round(zero - known, 2)
            rows.append(row)
    (OUT / "known_pdp_crossings.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} rows to {OUT / 'known_pdp_crossings.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        jobs = []
        for ch, M, U, qm in CONFIGS:
            for snr in snr_points(ch, M, U, qm):
                out = OUT / ch / f"{M}x{U}_q{qm}" / f"main_{snr}dB.json"
                jobs.append((f"known_pdp/{ch}/{M}x{U}_q{qm}/{snr}dB", out,
                             known_pdp_cmd(ch, M, qm, snr, npeb.DEEPMIMO_MAIN_SLOTS, a.threads)))
        print(f"{len(jobs)} jobs", flush=True)
        with futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for f in futures.as_completed([pool.submit(npeb.run_atomic_sim, *j) for j in jobs]):
                f.result()
    summarize()


if __name__ == "__main__":
    main()
