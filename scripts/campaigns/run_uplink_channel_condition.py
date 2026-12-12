"""Channel condition numbers of the Phase 2 uplink campaigns, and BLER by conditioning regime.

The Phase 2 campaigns never stored the conditioning of their channel realizations. This
script regenerates the exact same true channels (same executable source, seed 19047623,
block IDs 0..N-1, `--snr-reference received`, equalized ray power, tiled/direct backend)
with `nr_uplink_sim --channel-only --condition-records`, which stops each slot after
channel synthesis and normalization. Each record is accepted only if the run reproduces
the campaign JSON's per-UE power statistics and Gaussian MAC capacity to 1e-9 relative,
which pins the realizations to those that produced the stored BLER.

Per slot (24 tones of the 2-PRB grant) the CSV holds the median, minimum and maximum over
tones of kappa(G) = lambda_max / lambda_min of G = H^H H (dB; equal to 20 log10 of the
singular-value ratio kappa(H)), the median regularized kappa(G + sigma^2 I) at the
reference SNR, and the median extreme eigenvalues divided by M.

Phases (non-overwriting and resumable; outputs in
`matlab/results/nr_uplink_channel_condition_2026-12-12/`):

- `records`: one channel-only run per scenario (channel, M, U) found in the campaigns.
- `summary`: kappa distribution per scenario, and for every campaign folder with per-UE
  records (`main_*_users.csv`) the 10%-BLER crossing of each detector and MCS restricted
  to the slots in each kappa tercile of that scenario (log-linear interpolation, as in
  `run_uplink_phase2.crossing`), plus the failed/total block counts per SNR for each
  tercile and quintile of kappa, so BLER can be read against kappa at a fixed SNR.
   Writes `condition_summary.json`.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate license from the author.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_common  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "matlab" / "results"
OUT = RESULTS / "nr_uplink_channel_condition_2026-12-12"
EXE = campaign_common.default_sim_exe(ROOT)
RAY_BANK = RESULTS / "nr_realistic_array_2026-11-21" / "path_bank.bin"
CAMPAIGNS = [
    "nr_uplink_phase2_stageC_2026-11-29_npeb",
    "nr_uplink_phase2_stageD_2026-11-29_npeb",
    "nr_uplink_phase2_additions_2026-11-29_npeb",
    "nr_uplink_phase2_deepmimo_2026-11-29_npeb",
    "nr_uplink_phase2_iid_knee_2026-11-28",
]
TARGET = 0.1
TERCILES = ("low", "mid", "high")


def campaign_folders() -> dict:
    """{(channel, M, U): [folder, ...]} for every folder holding `main_*.json` records."""
    found = defaultdict(list)
    for campaign in CAMPAIGNS:
        for first in sorted((RESULTS / campaign).rglob("main_*.json")):
            folder = first.parent
            if folder in [f for fs in found.values() for f in fs]:
                continue
            record = json.loads(first.read_text(encoding="utf-8"))
            found[(record["channel"], record["bs_antennas"], record["users"])].append(folder)
    return found


def reference_json(folders: list) -> Path:
    """Main record with the most slots (the full campaign length) for validation."""
    files = [f for folder in folders for f in sorted(folder.glob("main_*.json"))]
    return max(files, key=lambda f: (json.loads(f.read_text(encoding="utf-8"))["frames"], str(f)))


def scenario_dir(key) -> Path:
    """Output sub-folder `OUT/<channel>/<M>x<U>` for a scenario tuple."""
    channel, antennas, users = key
    return OUT / channel / f"{antennas}x{users}"


def run_records(found: dict, threads: int, exe: Path = EXE) -> None:
    """Run `--channel-only --condition-records` per scenario and verify against stored JSON metrics."""
    for key, folders in sorted(found.items()):
        target = scenario_dir(key)
        kappa_csv, summary = target / "kappa.csv", target / "channel_only.json"
        reference = reference_json(folders)
        ref = json.loads(reference.read_text(encoding="utf-8"))
        if not kappa_csv.exists():
            target.mkdir(parents=True, exist_ok=True)
            cycle = sorted({u["mcs"] for u in ref["methods"][0]["per_user"]})
            cmd = [
                str(exe), "--radio", ref["radio_profile"], "--channel", key[0],
                "--estimator", ref["channel_estimator"], "--noise", "estimated", "--csi", "estimated",
                "--ray-power", "equalized", "--snr-reference", "received", "--normal-priority",
                "--seed", str(ref["seed"]), "--first-block", str(ref["first_block"]),
                "--channel-backend", ref["channel_backend"], "--transport-only",
                "--threads", str(threads), "--mcs-table", str(ref["mcs_table"]),
                "--mcs-cycle", ",".join(str(m) for m in cycle),
                "--antennas", str(key[1]), "--users", str(key[2]),
                "--snr-db", str(ref["unit_symbol_noise_snr_db"]), "--slots", str(ref["frames"]),
                "--methods", "LMMSE", "--channel-only",
                "--condition-records", str(kappa_csv), "--output", str(summary),
            ]
            if key[0].startswith("deepmimo"):
                cmd[cmd.index("--estimator"):cmd.index("--estimator")] = ["--ray-bank", str(RAY_BANK)]
            print("records", key, flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        got = json.loads(summary.read_text(encoding="utf-8"))
        for field in ("mean_ue_received_power_db_before_scaling", "std_ue_received_power_db_before_scaling",
                      "gaussian_perfect_csir_sum_mbps"):
            a, b = got[field], ref[field]
            if abs(a - b) > 1e-9 * max(1.0, abs(b)):
                raise RuntimeError(f"{key}: {field} {a} differs from {reference} ({b})")


def read_kappa(key) -> dict:
    """Load per-slot conditioning metrics keyed by integer `block` index."""
    with open(scenario_dir(key) / "kappa.csv", newline="", encoding="utf-8") as handle:
        return {int(r["block"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(handle)}


def quantile(values: list, q: float) -> float:
    """Linearly interpolated empirical quantile `q` in `[0, 1]`."""
    values = sorted(values)
    position = q * (len(values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (position - low) * (values[high] - values[low])


def crossing(curve: dict) -> float | None:
    """10% BLER crossing by log-linear interpolation on the first downward pass."""
    points = sorted(curve.items())
    for (a, pa), (b, pb) in zip(points, points[1:]):
        if pa >= TARGET > pb:
            if pb <= 0:
                return float(b)
            return a + (math.log(pa) - math.log(TARGET)) / (math.log(pa) - math.log(pb)) * (b - a)
    return None


def group_outcomes(folder: Path, groups_of: dict) -> tuple[dict, dict]:
    """Per-UE records of one folder, split by kappa group.

    Returns ({detector: {mcs: {group: crossing_db}}} for the tercile groups and `all`, and
    {detector: {mcs: {group: {snr: [failed, blocks]}}}} for every group, quintiles included).
    """
    tally = defaultdict(lambda: [0, 0])  # (method, mcs, group, snr) -> [failed, blocks]
    for users_csv in sorted(folder.glob("main_*_users.csv")):
        snr = float(users_csv.name[len("main_"):-len("dB_users.csv")])
        with open(users_csv, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            b, m, q, f = (header.index(name) for name in ("block", "method", "mcs", "failed"))
            for row in reader:
                failed = int(row[f])
                for group in groups_of[int(row[b])]:
                    entry = tally[(row[m], int(row[q]), group, snr)]
                    entry[0] += failed
                    entry[1] += 1
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for (method, mcs, group, snr), pair in tally.items():
        counts[method][str(mcs)][group][snr] = pair
    crossings = {method: {mcs: {group: crossing({s: fb[0] / fb[1] for s, fb in curve.items()})
                                for group, curve in by_group.items() if not group.startswith("q")}
                          for mcs, by_group in by_mcs.items()}
                 for method, by_mcs in counts.items()}
    curves = {method: {mcs: {group: {f"{s:g}": fb for s, fb in sorted(curve.items())}
                             for group, curve in by_group.items()}
                       for mcs, by_group in by_mcs.items()}
              for method, by_mcs in counts.items()}
    return crossings, curves


def run_summary(found: dict) -> None:
    """Aggregate per-scenario kappa quantiles and split per-UE BLER curves by tercile and quintile."""
    summary = {"description": __doc__.split("\n\n")[0], "target_bler": TARGET, "scenarios": []}
    for key, folders in sorted(found.items()):
        kappa = read_kappa(key)
        slot_db = [r["kappa_db_median"] for r in kappa.values()]
        cut1, cut2 = quantile(slot_db, 1 / 3), quantile(slot_db, 2 / 3)
        fifths = [quantile(slot_db, p / 5) for p in range(1, 5)]
        groups_of = {}
        for block, r in kappa.items():
            k = r["kappa_db_median"]
            tercile = "low" if k <= cut1 else "mid" if k <= cut2 else "high"
            groups_of[block] = (tercile, f"q{1 + sum(k > e for e in fifths)}", "all")
        entry = {
            "channel": key[0], "M": key[1], "U": key[2], "slots": len(slot_db),
            "kappa_db": {q: quantile(slot_db, p) for q, p in
                         (("p10", 0.1), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p90", 0.9))},
            "kappa_db_tercile_edges": [cut1, cut2],
            "kappa_db_quintile_edges": fifths,
            "kappa_db_quintile_medians": [quantile([k for k in slot_db if (1 + sum(k > e for e in fifths)) == g], 0.5)
                                          for g in range(1, 6)],
            "tone_spread_db_median": quantile([r["kappa_db_max"] - r["kappa_db_min"] for r in kappa.values()], 0.5),
            "lambda_min_over_m_median": quantile([r["lambda_min_over_m_median"] for r in kappa.values()], 0.5),
            "lambda_max_over_m_median": quantile([r["lambda_max_over_m_median"] for r in kappa.values()], 0.5),
            "folders": {},
            "curves": {},
        }
        for folder in folders:
            if any(folder.glob("main_*_users.csv")):
                print("summary", folder.relative_to(RESULTS), flush=True)
                name = folder.relative_to(RESULTS).as_posix()
                entry["folders"][name], entry["curves"][name] = group_outcomes(folder, groups_of)
        summary["scenarios"].append(entry)
    (OUT / "condition_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("phase", choices=["records", "summary", "all"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--exe", type=Path, default=EXE, help="nr_uplink_sim with --channel-only")
    args = parser.parse_args()
    found = campaign_folders()
    if args.phase in ("records", "all"):
        run_records(found, args.threads, args.exe)
    if args.phase in ("summary", "all"):
        run_summary(found)
    return 0


if __name__ == "__main__":
    sys.exit(main())
