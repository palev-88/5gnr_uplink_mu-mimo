"""K-best column-order ablation: natural UE order versus SQRD order (study default).

The campaign's K-best detector (K = 32) sorts columns with Wubben SQRD, as
STS-SD and FlexCore do. To isolate the value of sorting, this script reruns
K-best with ``--kbest-ordering natural`` and ``--kbest-ordering sqrd`` on
identical slots, channels and noise (campaign seed) and writes the 10% BLER
thresholds of both to ``results/data/kbest_ordering.json``.

Each order is evaluated on an integer-dB grid that is walked until every MCS is
bracketed. The DeepMIMO rows need the external ray bank and are skipped, with a
message, when it is absent.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_common  # noqa: E402
import run_uplink_full_npeb as full  # noqa: E402
import run_uplink_phase2 as stage  # noqa: E402
import run_uplink_phase2_stageC as stage_c  # noqa: E402

OUT = full.ROOT / "results" / "data" / "kbest_ordering.json"
WORK = full.RESULTS / "nr_uplink_kbest_ordering"
SNR_RANGE = (-28, 40)
# (channel, M, U, bits per symbol, first SNR point)
CONFIGS = [
    ("cdl_c", 4, 3, 4, 10), ("cdl_c", 4, 4, 4, 16),
    ("cdl_c", 16, 8, 2, -2), ("cdl_c", 16, 8, 4, 7), ("cdl_c", 16, 8, 6, 15),
    ("cdl_c", 16, 16, 2, 16), ("cdl_c", 64, 16, 4, 0), ("cdl_c", 64, 16, 6, 7),
    ("cdl_c", 64, 24, 4, 4), ("cdl_c", 256, 24, 4, -10), ("cdl_c", 256, 24, 6, -4),
    ("cdl_a", 16, 8, 4, 1), ("cdl_a", 64, 16, 4, -5),
    ("cdl_d", 16, 8, 4, 12), ("cdl_d", 64, 16, 4, 5), ("cdl_d", 64, 16, 6, 13), ("cdl_d", 256, 24, 6, 2),
    ("uma_nlos", 16, 8, 4, 10), ("uma_nlos", 64, 16, 4, 2),
    ("deepmimo_los", 16, 16, 2, 16), ("deepmimo_los", 64, 16, 4, 13), ("deepmimo_los", 64, 16, 6, 20),
    ("deepmimo_los", 256, 16, 4, 0),
    ("deepmimo_nlos", 64, 16, 4, 22), ("deepmimo_nlos", 64, 16, 6, 28), ("deepmimo_nlos", 256, 16, 4, 8),
]


def evaluate(config: tuple, order: str, threads: int) -> dict:
    """Walk the SNR grid for one configuration and order; return {mcs: (crossing, lowest BLER)}."""
    channel, M, U, qm, start = config
    mcs_list = [int(x) for x in stage_c.MODULATIONS[qm][1].split(",")][:U]
    folder = WORK / f"{channel}_{M}x{U}_q{qm}_{order}"
    per: dict[int, dict] = {}

    def point(snr: int) -> None:
        if channel.startswith("deepmimo"):
            cmd = full.deepmimo_cmd(channel, M, qm, snr, full.DEEPMIMO_MAIN_SLOTS, ["K-best"], threads)
        else:
            args = stage_c.args_for({"channel": channel, "M": M, "U": U, "qm": qm}, snr, stage_c.SLOTS, ["K-best"])
            cmd = [str(full.EXE), *args]
        out = folder / f"main_{snr}dB.json"
        campaign_common.run_atomic_sim(f"{folder.name}/{snr}dB", out, [*cmd, "--kbest-ordering", order], cwd=full.ROOT)
        per[snr] = stage.class_per(json.loads(out.read_text(encoding="utf-8")))["K-best"]

    point(start)
    for mcs in mcs_list:
        while True:
            curve = stage.per_class(per, mcs)
            above = [s for s in curve if curve[s] >= stage.TARGET]
            below = [s for s in curve if curve[s] < stage.TARGET]
            if not above:
                nxt = min(below) - 2
            elif not below:
                nxt = max(above) + 2
            else:
                low, high = max(above), min((s for s in below if s > max(above)), default=None)
                if high is None:
                    nxt = low + 1
                elif high - low == 1:
                    break
                else:
                    nxt = (low + high) // 2
            if not SNR_RANGE[0] <= nxt <= SNR_RANGE[1]:
                break
            point(nxt)
    result = {}
    for mcs in mcs_list:
        curve = stage.per_class(per, mcs)
        value = None
        points = sorted(curve)
        top = max((s for s in points if curve[s] >= stage.TARGET), default=None)
        if top is not None and top + 1 in curve:
            value = stage.crossing({top: curve[top], top + 1: curve[top + 1]})
        result[mcs] = (value, min(curve.values()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    full.configure_phase2_modules(args.threads)
    configs = [c for c in CONFIGS if not c[0].startswith("deepmimo") or full.RAY_BANK.exists()]
    if len(configs) < len(CONFIGS):
        print(f"Skipping {len(CONFIGS) - len(configs)} DeepMIMO rows: ray bank not found at {full.RAY_BANK}")
    jobs = [(c, order) for c in configs for order in ("natural", "sqrd")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        found = dict(zip(jobs, pool.map(lambda job: evaluate(*job, args.threads), jobs)))
    rows = []
    for c in configs:
        for mcs, (natural, natural_low) in found[(c, "natural")].items():
            sqrd, sqrd_low = found[(c, "sqrd")][mcs]
            rows.append({
                "channel": c[0], "M": c[1], "U": c[2], "qm": c[3], "mcs": mcs,
                "natural_db": None if natural is None else round(natural, 3),
                "sqrd_db": None if sqrd is None else round(sqrd, 3),
                "gain_db": None if None in (natural, sqrd) else round(natural - sqrd, 3),
                "natural_lowest_bler": round(natural_low, 4), "sqrd_lowest_bler": round(sqrd_low, 4),
            })
    document = {"scope": "K-best K=32, 10% BLER thresholds [dB], paired slots, zero-prior CSI; "
                         "natural = UE index order, sqrd = Wubben sorted order (study default)",
                "seed": stage_c.SEED, "slots": stage_c.SLOTS, "deepmimo_slots": full.DEEPMIMO_MAIN_SLOTS, "rows": rows}
    OUT.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
