"""Compute parametric bootstrap 95% confidence intervals for 10%-BLER SNR thresholds.

Reads the selected Monte Carlo `(failed_blocks, transport_blocks)` counts from
`results/data/curve_sources.json` alongside the single-cell and multi-cell interference
records in `matlab/results/nr_uplink_phase2_{mmse_irc,interference}_2026-12-07_npeb`,
and quantifies statistical sampling uncertainty on the campaign's log-linear
10%-BLER crossing estimator without cluttering the waterfall or Pareto plots.

Two complementary binomial resampling models are evaluated at every strictly
bracketed 10%-BLER crossing (`B = 10,000` deterministic Monte Carlo draws):
  1. Independent transport-block resampling (`N_blk = K_mcs * N_slot`):
     Assumes independent codeword failures across the `K_mcs` co-scheduled users
     sharing an MCS within each slot (`rho_slot = 0`).
  2. Conservative slot-cluster resampling (`N_slot = frames`):
     Uses the independent slot count (`frames`) as the effective sample size,
     bounding the worst-case intra-slot correlation (`rho_slot = 1`) induced by
     a shared slot channel matrix `H`.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
DATA_DIR = ZENODO / "data"
RESULTS_DIR = ROOT / "matlab" / "results"

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261211
TARGET_BLER = 0.10

RECORD_NAME = re.compile(r"(?P<kind>pilot|main)(?:x\d+)?(?:-[A-Za-z]+)?_(?P<snr>-?\d+)dB")


def load_slot_counts_by_record(folders: set[str]) -> dict[tuple[str, str], int]:
    """Read `frames` (independent Monte Carlo slots) for each referenced JSON file."""
    slot_counts: dict[tuple[str, str], int] = {}
    for rel_folder in sorted(folders):
        folder_path = ROOT / rel_folder
        if not folder_path.exists():
            continue
        for json_path in sorted(folder_path.glob("*dB.json")):
            text = json_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            doc = json.loads(text)
            slot_counts[(rel_folder, json_path.name)] = int(doc["frames"])
    return slot_counts


def load_extra_campaign_curves(base_dir: Path) -> tuple[list[dict], dict[tuple[str, str], int]]:
    """Load `(failed, blocks, frames)` curves from campaign folders outside `curve_sources.json`."""
    entries: list[dict] = []
    slot_counts: dict[tuple[str, str], int] = {}
    if not base_dir.exists():
        return entries, slot_counts

    leaf_folders = sorted({p.parent for p in base_dir.rglob("*dB.json")})
    for folder in leaf_folders:
        rel_folder = str(folder.relative_to(ROOT)).replace("\\", "/")
        chosen: dict[tuple[str, int, float], dict] = {}
        for json_path in sorted(folder.glob("*dB.json")):
            match = RECORD_NAME.fullmatch(json_path.stem)
            if not match:
                continue
            text = json_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            doc = json.loads(text)
            snr_db = float(doc["unit_symbol_noise_snr_db"])
            slots = int(doc["frames"])
            slot_counts[(rel_folder, json_path.name)] = slots
            for method_doc in doc["methods"]:
                tally: dict[int, list[int]] = defaultdict(lambda: [0, 0])
                for user_doc in method_doc["per_user"]:
                    tally[int(user_doc["mcs"])][0] += int(user_doc["failed_blocks"])
                    tally[int(user_doc["mcs"])][1] += slots
                for mcs, (failed, blocks) in tally.items():
                    rec = {
                        "folder": rel_folder,
                        "detector": method_doc["name"],
                        "mcs": mcs,
                        "snr_db": snr_db,
                        "kind": match["kind"],
                        "file": json_path.name,
                        "failed": failed,
                        "blocks": blocks,
                    }
                    key = (method_doc["name"], mcs, snr_db)
                    prev = chosen.get(key)
                    if prev is None or (prev["kind"] == "pilot" and rec["kind"] == "main"):
                        chosen[key] = rec
        entries.extend(chosen.values())
    return entries, slot_counts


def find_first_downward_bracket(points: list[dict], target: float = TARGET_BLER) -> tuple[int, float] | None:
    """Locate the SNR pair `(idx, idx + 1)` of the first strict downward pass through `target`.

    Matches `crossing_10pct` in `build_zenodo_assets.py`: returns `(idx, snr_star)`
    for strict interior log-linear crossings (`b0 >= target > b1 > 0`). Upper-bound
    points with `b1 == 0` are counted separately and excluded from interior log-slope CIs.
    """
    if len(points) < 2:
        return None
    log_target = math.log10(target)
    for idx in range(len(points) - 1):
        p0 = points[idx]
        p1 = points[idx + 1]
        b0 = p0["failed"] / max(p0["blocks"], 1)
        b1 = p1["failed"] / max(p1["blocks"], 1)
        if b0 >= target > b1:
            if b1 <= 0.0:
                return None
            lb0 = math.log10(b0)
            lb1 = math.log10(b1)
            snr_star = p0["snr_db"] + (log_target - lb0) / (lb1 - lb0) * (p1["snr_db"] - p0["snr_db"])
            return idx, float(snr_star)
    return None


def bootstrap_curve_crossing(
    points: list[dict],
    sample_key: str,
    rng: np.random.Generator,
    replicates: int = BOOTSTRAP_REPLICATES,
    target: float = TARGET_BLER,
) -> dict[str, float]:
    """Vectorized parametric binomial bootstrap of the full-curve first downward 10%-BLER crossing.

    Resamples the entire SNR sweep simultaneously so occasional non-monotone fluctuations
    near 10% BLER are captured faithfully rather than conditioning on a fixed bracket.
    """
    n_pts = len(points)
    snrs = np.array([p["snr_db"] for p in points], dtype=np.float64)
    probs = np.array([p["failed"] / max(p["blocks"], 1) for p in points], dtype=np.float64)
    trials = np.array([max(int(p[sample_key]), 1) for p in points], dtype=np.int64)

    # Draw `(replicates, n_pts)` resampled BLER curves in one vectorized call.
    counts = rng.binomial(trials[None, :], probs[None, :], size=(replicates, n_pts))
    blers = counts / trials[None, :]

    log_target = math.log10(target)
    crossings = np.full(replicates, np.nan, dtype=np.float64)
    unresolved = np.ones(replicates, dtype=bool)

    for k in range(n_pts - 1):
        b0 = blers[:, k]
        b1 = blers[:, k + 1]
        hit = unresolved & (b0 >= target) & (b1 < target)
        if not np.any(hit):
            continue
        pos = hit & (b1 > 0.0)
        zero_hi = hit & (b1 <= 0.0)
        if np.any(pos):
            lb0 = np.log10(b0[pos])
            lb1 = np.log10(b1[pos])
            crossings[pos] = snrs[k] + (log_target - lb0) / (lb1 - lb0) * (snrs[k + 1] - snrs[k])
        if np.any(zero_hi):
            crossings[zero_hi] = snrs[k + 1]
        unresolved[hit] = False

    valid = crossings[np.isfinite(crossings)]
    if valid.size < replicates // 2:
        return {"valid_fraction": float(valid.size / replicates)}

    lo, med, hi = np.percentile(valid, [2.5, 50.0, 97.5])
    return {
        "ci95_low_db": round(float(lo), 4),
        "ci95_median_db": round(float(med), 4),
        "ci95_high_db": round(float(hi), 4),
        "ci95_halfwidth_db": round(0.5 * float(hi - lo), 4),
        "std_db": round(float(np.std(valid, ddof=1)), 4),
        "valid_fraction": round(float(valid.size / replicates), 4),
    }


def summarize_halfwidths(records: list[dict], key: str) -> dict[str, float]:
    """Compute distribution quantiles of 95%-CI half-widths (in dB) across a cohort."""
    vals = np.array([r[key] for r in records if key in r and np.isfinite(r[key])], dtype=np.float64)
    if vals.size == 0:
        return {"count": 0}
    q10, q25, q50, q75, q90, q95 = np.percentile(vals, [10, 25, 50, 75, 90, 95])
    return {
        "count": int(vals.size),
        "min_db": round(float(np.min(vals)), 3),
        "p10_db": round(float(q10), 3),
        "p25_db": round(float(q25), 3),
        "median_db": round(float(q50), 3),
        "p75_db": round(float(q75), 3),
        "p90_db": round(float(q90), 3),
        "p95_db": round(float(q95), 3),
        "max_db": round(float(np.max(vals)), 3),
    }


def classify_campaign(folder: str) -> str:
    """Assign each curve folder to its monograph campaign group."""
    if "stageC_" in folder:
        return "Stage C"
    if "stageD_" in folder:
        return "Stage D"
    if "additions_" in folder:
        return "Additions"
    if "deepmimo_" in folder:
        return "DeepMIMO"
    if "stageB_" in folder:
        return "Stage B"
    if "iid_knee_" in folder:
        return "i.i.d. Rayleigh"
    if "mmse_irc_" in folder or "interference_" in folder:
        return "Multi-Cell Interference & IRC"
    return "Other"


def main() -> None:
    """Evaluate and save bootstrap 95% confidence intervals across all campaign curves."""
    curve_sources = json.loads((DATA_DIR / "curve_sources.json").read_text(encoding="utf-8"))
    base_folders = {entry["folder"] for entry in curve_sources}
    needed = sorted(base_folders | {
        str((RESULTS_DIR / name).relative_to(ROOT)).replace("\\", "/")
        for name in ("nr_uplink_phase2_mmse_irc_2026-12-07_npeb", "nr_uplink_phase2_interference_2026-12-07_npeb")})
    missing = [folder for folder in needed if not (ROOT / folder).exists()]
    if missing:
        raise SystemExit("Raw campaign records are missing, so the published confidence intervals were left unchanged:\n  "
                         + "\n  ".join(missing))
    slot_counts = load_slot_counts_by_record(base_folders)

    extra_irc, slots_irc = load_extra_campaign_curves(RESULTS_DIR / "nr_uplink_phase2_mmse_irc_2026-12-07_npeb")
    extra_int, slots_int = load_extra_campaign_curves(RESULTS_DIR / "nr_uplink_phase2_interference_2026-12-07_npeb")
    slot_counts.update(slots_irc)
    slot_counts.update(slots_int)

    all_entries = list(curve_sources) + extra_irc + extra_int

    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for entry in all_entries:
        rel_folder = entry["folder"]
        slots = slot_counts.get((rel_folder, entry["file"]), int(entry["blocks"]))
        enriched = dict(entry)
        enriched["slots"] = slots
        grouped[(rel_folder, entry["detector"], int(entry["mcs"]))].append(enriched)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    evaluated_crossings: list[dict] = []
    zero_upper_bounds = 0

    for (folder, detector, mcs), pts in sorted(grouped.items()):
        pts_sorted = sorted(pts, key=lambda item: item["snr_db"])
        # Check if upper bracketing point hit 0 errors (reported as bound, not interior interpolation).
        for idx in range(len(pts_sorted) - 1):
            b0 = pts_sorted[idx]["failed"] / max(pts_sorted[idx]["blocks"], 1)
            b1 = pts_sorted[idx + 1]["failed"] / max(pts_sorted[idx + 1]["blocks"], 1)
            if b0 >= TARGET_BLER > b1:
                if b1 <= 0.0:
                    zero_upper_bounds += 1
                break

        bracket = find_first_downward_bracket(pts_sorted, TARGET_BLER)
        if bracket is None:
            continue
        b_idx, point_est = bracket
        p_lo = pts_sorted[b_idx]
        p_hi = pts_sorted[b_idx + 1]

        ci_block = bootstrap_curve_crossing(pts_sorted, "blocks", rng)
        ci_slot = bootstrap_curve_crossing(pts_sorted, "slots", rng)
        if "ci95_halfwidth_db" not in ci_block or "ci95_halfwidth_db" not in ci_slot:
            continue

        evaluated_crossings.append({
            "campaign": classify_campaign(folder),
            "folder": folder,
            "detector": detector,
            "mcs": mcs,
            "point_snr_db": round(point_est, 4),
            "bracket_snr_db": [p_lo["snr_db"], p_hi["snr_db"]],
            "bracket_bler": [
                round(p_lo["failed"] / p_lo["blocks"], 5),
                round(p_hi["failed"] / p_hi["blocks"], 5),
            ],
            "bracket_blocks": [p_lo["blocks"], p_hi["blocks"]],
            "bracket_slots": [p_lo["slots"], p_hi["slots"]],
            "users_sharing_mcs": round(p_lo["blocks"] / max(p_lo["slots"], 1), 2),
            "block_bootstrap": ci_block,
            "slot_bootstrap": ci_slot,
            "block_halfwidth_db": ci_block["ci95_halfwidth_db"],
            "slot_halfwidth_db": ci_slot["ci95_halfwidth_db"],
        })

    # Filter main (~1000-slot / 960-slot) primary campaign crossings vs. 120-300 slot diagnostic sweeps.
    primary_main = [
        r for r in evaluated_crossings
        if min(r["bracket_slots"]) >= 900
        and r["campaign"] in ("Stage C", "Stage D", "Additions", "DeepMIMO", "i.i.d. Rayleigh")
    ]
    multicell_300 = [
        r for r in evaluated_crossings
        if r["campaign"] == "Multi-Cell Interference & IRC"
    ]

    by_campaign: dict[str, dict] = {}
    for camp in sorted({r["campaign"] for r in evaluated_crossings}):
        sub = [r for r in evaluated_crossings if r["campaign"] == camp]
        by_campaign[camp] = {
            "independent_block_ci95_halfwidth": summarize_halfwidths(sub, "block_halfwidth_db"),
            "conservative_slot_ci95_halfwidth": summarize_halfwidths(sub, "slot_halfwidth_db"),
        }

    # Flagship crossovers quoted directly in the Abstract / Section 8 tables.
    flagship_specs = [
        ("16x8 CDL-C MCS 13", "matlab/results/nr_uplink_phase2_stageC_2026-11-29_npeb/cdl_c/16x8_q4", 13),
        ("16x8 CDL-D MCS 13", "matlab/results/nr_uplink_phase2_stageD_2026-11-29_npeb/cdl_d/16x8_q4", 13),
        ("64x16 CDL-C MCS 20", "matlab/results/nr_uplink_phase2_stageC_2026-11-29_npeb/cdl_c/64x16_q6", 20),
        ("256x24 CDL-C MCS 20", "matlab/results/nr_uplink_phase2_stageC_2026-11-29_npeb/cdl_c/256x24_q6", 20),
        ("16x16 CDL-C MCS 6", "matlab/results/nr_uplink_phase2_stageC_2026-11-29_npeb/cdl_c/16x16_q2", 6),
        ("64x16 DeepMIMO NLOS MCS 13", "matlab/results/nr_uplink_phase2_deepmimo_2026-11-29_npeb/deepmimo_nlos/64x16_q4", 13),
    ]
    flagship_examples: dict[str, list[dict]] = {}
    for label, folder_prefix, mcs in flagship_specs:
        matches = [
            {
                "detector": r["detector"],
                "point_snr_db": round(r["point_snr_db"], 2),
                "block_ci95_halfwidth_db": round(r["block_halfwidth_db"], 3),
                "slot_ci95_halfwidth_db": round(r["slot_halfwidth_db"], 3),
                "slots": min(r["bracket_slots"]),
                "blocks": min(r["bracket_blocks"]),
            }
            for r in evaluated_crossings
            if r["folder"].startswith(folder_prefix) and r["mcs"] == mcs
        ]
        flagship_examples[label] = sorted(matches, key=lambda x: x["point_snr_db"])

    output = {
        "methodology": {
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "target_bler": TARGET_BLER,
            "independent_block_model": "Parametric Binomial(N_blocks, p_hat) per SNR point; exact under zero intra-slot failure correlation across co-scheduled UEs sharing an MCS.",
            "conservative_slot_model": "Parametric Binomial(N_slots, p_hat) per SNR point; conservative upper bound corresponding to worst-case full intra-slot correlation (rho_slot = 1).",
            "common_random_numbers_note": "All detectors within a folder evaluate identical slot realizations (paired common random numbers), so pairwise detector SNR differences exhibit smaller variance than independent marginal CIs.",
        },
        "summary": {
            "total_interior_crossings": len(evaluated_crossings),
            "zero_error_upper_bound_crossings": zero_upper_bounds,
            "primary_960_1000_slot_campaigns": {
                "independent_block_ci95_halfwidth": summarize_halfwidths(primary_main, "block_halfwidth_db"),
                "conservative_slot_ci95_halfwidth": summarize_halfwidths(primary_main, "slot_halfwidth_db"),
            },
            "multicell_interference_300_1000_slot": {
                "independent_block_ci95_halfwidth": summarize_halfwidths(multicell_300, "block_halfwidth_db"),
                "conservative_slot_ci95_halfwidth": summarize_halfwidths(multicell_300, "slot_halfwidth_db"),
            },
            "by_campaign": by_campaign,
        },
        "flagship_examples": flagship_examples,
        "crossings": evaluated_crossings,
    }

    out_path = DATA_DIR / "crossing_confidence_intervals.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(evaluated_crossings)} interior crossings)")
    print("Primary (>=960 slots) independent-block 95% CI half-width [dB]:",
          output["summary"]["primary_960_1000_slot_campaigns"]["independent_block_ci95_halfwidth"])
    print("Primary (>=960 slots) conservative-slot 95% CI half-width [dB]:",
          output["summary"]["primary_960_1000_slot_campaigns"]["conservative_slot_ci95_halfwidth"])
    print("Multi-cell interference 95% CI half-width [dB]:",
          output["summary"]["multicell_interference_300_1000_slot"])


if __name__ == "__main__":
    main()
