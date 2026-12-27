"""Bounded VLSI detector reduced-precision (`FP32`, `FP16`, `BF16`, `INT8`) sensitivity study.

Evaluates the coded 10%-BLER SNR threshold shift (and high-SNR error-floor stability)
across five hardware numerical precision regimes on identical Monte Carlo slot draws:
  1. `fp64`       : IEEE-754 binary64 scientific reference.
  2. `fp32`       : IEEE-754 binary32 single-precision datapath.
  3. `fp16_mixed` : Section 7 reference silicon tile (FP16 input/factor SRAM +
                    unnormalized FP16 Gram storage + FP32 MAC/pivot accumulators +
                    signed Q5.3 INT8 output LLRs entering QC-LDPC decoding).
  4. `bf16`       : 16-bit bfloat16 (8-bit exponent, 7-bit mantissa) core + Q5.3 INT8 LLRs.
  5. `fp16_pure`  : Pure saturating IEEE-754 binary16 (5-bit exponent, 10-bit mantissa,
                    +/-65504 clamp) core + Q5.3 INT8 LLRs.

Four physically distinct conditioning and dynamic-range regimes are tested:
  - `16x8_cdl_c_16qam` : Moderate load, urban NLOS (`CDL-C`), 16-QAM (MCS 10, 13, 16).
  - `16x8_cdl_d_16qam` : Rician LOS (`CDL-D`, K = 9 dB) spatial collinearity, 16-QAM.
  - `64x16_cdl_c_64qam`: Large M = 64 inner products + dense 64-QAM (MCS 17, 20, 23).
  - `16x16_cdl_c_qpsk` : 100% full spatial load (U = M = 16), QPSK (MCS 4, 6, 9).

On `16x8_cdl_c_16qam` (`fp64`), per-slot/per-UE outcomes (`--user-records`) are also
recorded to measure the empirical intra-slot block-error correlation across co-scheduled
users and the paired common-random-number bootstrap confidence interval on detector
SNR differences.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
DATA_DIR = ZENODO / "data"
TAB_DIR = DATA_DIR / "tables"
sys.path.insert(0, str(ROOT / "scripts" / "campaigns"))
import campaign_common  # noqa: E402

DEFAULT_EXE = campaign_common.default_sim_exe(ROOT)
OUT_ROOT = ROOT / "matlab" / "results" / "nr_uplink_precision_check_2026-12-11_npeb"

PRECISION_MODES = ("fp64", "fp32", "fp16_mixed", "bf16", "fp16_pure")
DETECTORS = ("LMMSE", "EP", "OAMP", "K-best", "FlexCore", "LFSD", "STS-SD")

REGIMES = (
    {
        "key": "16x8_cdl_c_16qam",
        "label": r"$16\times 8$ \texttt{CDL-C} 16Q (MCS 13)",
        "antennas": 16,
        "users": 8,
        "channel": "cdl_c",
        "mcs_cycle": "10,13,16",
        "target_mcs": 13,
        "fsd_levels": 2,
        "snrs_db": [5, 6, 7, 8, 9, 10, 12, 14],
        "high_snr_db": 22,
        "record_users_fp64": True,
    },
    {
        "key": "16x8_cdl_d_16qam",
        "label": r"$16\times 8$ \texttt{CDL-D} LOS 16Q (MCS 13)",
        "antennas": 16,
        "users": 8,
        "channel": "cdl_d",
        "mcs_cycle": "10,13,16",
        "target_mcs": 13,
        "fsd_levels": 2,
        "snrs_db": [9, 10, 11, 13, 15, 17, 20, 23],
        "high_snr_db": 26,
        "record_users_fp64": False,
    },
    {
        "key": "64x16_cdl_c_64qam",
        "label": r"$64\times 16$ \texttt{CDL-C} 64Q (MCS 20)",
        "antennas": 64,
        "users": 16,
        "channel": "cdl_c",
        "mcs_cycle": "17,20,23",
        "target_mcs": 20,
        "fsd_levels": 1,
        "snrs_db": [5, 6, 7, 8, 9, 10, 12],
        "high_snr_db": 24,
        "record_users_fp64": False,
    },
    {
        "key": "16x16_cdl_c_qpsk",
        "label": r"$16\times 16$ \texttt{CDL-C} QPSK (MCS 6)",
        "antennas": 16,
        "users": 16,
        "channel": "cdl_c",
        "mcs_cycle": "4,6,9",
        "target_mcs": 6,
        "fsd_levels": 2,
        "snrs_db": [8, 10, 12, 14, 16, 18, 20, 22, 26, 30],
        "high_snr_db": 30,
        "record_users_fp64": False,
    },
)


def crossing_10pct(pts: list[tuple[float, float]], target: float = 0.10) -> float | None:
    """First strict downward log-linear 10%-BLER crossing (matching campaign convention)."""
    if len(pts) < 2:
        return None
    pts_sorted = sorted(pts)
    lt = math.log10(target)
    for (s0, b0), (s1, b1) in zip(pts_sorted, pts_sorted[1:]):
        if b0 >= target > b1:
            if b1 <= 0.0:
                return float(s1)
            return float(s0 + (lt - math.log10(b0)) / (math.log10(b1) - math.log10(b0)) * (s1 - s0))
    return None


def run_one_point(
    exe: Path,
    regime: dict,
    precision: str,
    snr_db: int,
    slots: int,
    threads: int,
) -> Path:
    """Execute (or reuse cached) `nr_uplink_sim` run for one `(regime, precision, snr)`."""
    out_dir = OUT_ROOT / regime["key"] / precision
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"m{abs(snr_db)}" if snr_db < 0 else f"{snr_db}"
    json_out = out_dir / f"prec_{tag}dB.json"
    user_csv = out_dir / f"users_{tag}dB.csv"

    need_csv = bool(regime["record_users_fp64"] and precision == "fp64")
    if json_out.exists() and json_out.stat().st_size > 200 and (not need_csv or user_csv.exists()):
        doc = json.loads(json_out.read_text(encoding="utf-8"))
        if int(doc.get("frames", 0)) == slots and doc.get("detector_precision") == precision:
            return json_out

    if json_out.exists():
        json_out.unlink()
    if user_csv.exists():
        user_csv.unlink()

    cmd = [
        str(exe),
        "--output", str(json_out),
        "--antennas", str(regime["antennas"]),
        "--users", str(regime["users"]),
        "--slots", str(slots),
        "--threads", str(threads),
        "--seed", "26112197",
        "--snr-db", str(snr_db),
        "--channel", regime["channel"],
        "--channel-backend", "auto",
        "--snr-reference", "received",
        "--csi", "estimated",
        "--noise", "estimated",
        "--estimator", "nonparametric_eb",
        "--mcs-table", "1",
        "--mcs-cycle", regime["mcs_cycle"],
        "--methods", ",".join(DETECTORS),
        "--ldpc-rule", "nms",
        "--min-sum-factor", "0.75",
        "--decoder-iterations", "10",
        "--decoder-clip", "50",
        "--decoder-early-stop",
        "--ep-variance-floor", "0.01",
        "--ep-iterations", "6",
        "--oamp-iterations", "6",
        "--sphere-node-budget", "256",
        "--flexcore-paths", "128",
        "--kbest-list", "32",
        "--fsd-full-levels", str(regime["fsd_levels"]),
        "--search-clip", "8",
        "--detector-precision", precision,
        "--transport-only",
        "--normal-priority",
    ]
    if need_csv:
        cmd.extend(["--user-records", str(user_csv)])

    subprocess.run(cmd, check=True)
    return json_out


def analyze_paired_slot_correlation(regime_dir: Path, target_mcs: int, snrs_db: list[int]) -> dict:
    """Compute empirical intra-slot failure correlation and paired slot-bootstrap CIs on Delta-SNR."""
    # Map `(snr_db, detector, slot_block) -> [failures, users_on_mcs]`
    per_slot: dict[tuple[int, str], dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    all_slots_set: set[int] = set()

    for snr_db in snrs_db:
        tag = f"m{abs(snr_db)}" if snr_db < 0 else f"{snr_db}"
        csv_path = regime_dir / "fp64" / f"users_{tag}dB.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if int(row["mcs"]) != target_mcs:
                    continue
                blk = int(row["block"])
                det = "SVD-OAMP" if row["method"] == "OAMP" else row["method"]
                failed = int(row["failed"])
                entry = per_slot[(snr_db, det)][blk]
                entry[0] += failed
                entry[1] += 1
                all_slots_set.add(blk)

    slot_ids = sorted(all_slots_set)
    n_slots = len(slot_ids)
    if n_slots == 0:
        return {}

    # Estimate intra-slot correlation rho_slot near 10% BLER across detectors:
    # Var(F_slot) = K p (1 - p) [1 + (K - 1) rho_slot]  =>  design_effect = Var(F_slot) / (K p (1 - p)).
    rho_estimates: list[float] = []
    deff_estimates: list[float] = []
    for (snr_db, det), slot_map in sorted(per_slot.items()):
        counts = np.array([slot_map[s][0] for s in slot_ids], dtype=np.float64)
        k_users = float(slot_map[slot_ids[0]][1])
        p_hat = float(np.mean(counts) / max(k_users, 1.0))
        if 0.03 <= p_hat <= 0.35 and k_users > 1.0:
            binom_var = k_users * p_hat * (1.0 - p_hat)
            emp_var = float(np.var(counts, ddof=1))
            deff = emp_var / max(binom_var, 1e-12)
            rho = (deff - 1.0) / (k_users - 1.0)
            rho_estimates.append(rho)
            deff_estimates.append(deff)

    # Paired nonparametric slot-cluster bootstrap (resampling the exact same slot indices
    # across all detectors and SNRs simultaneously!)
    rng = np.random.default_rng(20261211)
    n_boot = 5_000
    # Pre-pack `fail_matrix[det_idx, snr_idx, slot_idx]`
    snrs_sorted = sorted(snrs_db)
    det_list = ["SVD-OAMP" if d == "OAMP" else d for d in DETECTORS]
    k_mcs = float(next(iter(per_slot.values()))[slot_ids[0]][1])
    mat = np.zeros((len(det_list), len(snrs_sorted), n_slots), dtype=np.float64)
    for d_i, det in enumerate(det_list):
        for s_i, snr_db in enumerate(snrs_sorted):
            smap = per_slot[(snr_db, det)]
            for b_i, blk in enumerate(slot_ids):
                mat[d_i, s_i, b_i] = smap[blk][0] / k_mcs

    boot_crossings = np.full((len(det_list), n_boot), np.nan, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_slots, size=n_slots)
        blers = np.mean(mat[:, :, idx], axis=2)
        for d_i in range(len(det_list)):
            pts = list(zip(snrs_sorted, blers[d_i].tolist()))
            c = crossing_10pct(pts)
            if c is not None:
                boot_crossings[d_i, b] = c

    # Compare marginal vs. paired difference 95% CI half-widths against FlexCore (index 4).
    flex_idx = det_list.index("FlexCore")
    paired_vs_flexcore: dict[str, dict] = {}
    for d_i, det in enumerate(det_list):
        valid_self = boot_crossings[d_i][np.isfinite(boot_crossings[d_i])]
        both = np.isfinite(boot_crossings[d_i]) & np.isfinite(boot_crossings[flex_idx])
        if valid_self.size < n_boot // 2 or int(np.sum(both)) < n_boot // 2:
            continue
        lo_m, hi_m = np.percentile(valid_self, [2.5, 97.5])
        diffs = boot_crossings[d_i, both] - boot_crossings[flex_idx, both]
        lo_d, med_d, hi_d = np.percentile(diffs, [2.5, 50.0, 97.5])
        # Unpaired sum-of-variances half-width if slot draws had been independent:
        flex_valid = boot_crossings[flex_idx][np.isfinite(boot_crossings[flex_idx])]
        lo_f, hi_f = np.percentile(flex_valid, [2.5, 97.5])
        unpaired_hw = math.hypot(0.5 * float(hi_m - lo_m), 0.5 * float(hi_f - lo_f))
        paired_vs_flexcore[det] = {
            "marginal_slot_ci95_halfwidth_db": round(0.5 * float(hi_m - lo_m), 3),
            "paired_diff_vs_flexcore_median_db": round(float(med_d), 3),
            "paired_diff_ci95_halfwidth_db": round(0.5 * float(hi_d - lo_d), 3),
            "unpaired_diff_ci95_halfwidth_db": round(unpaired_hw, 3),
        }

    return {
        "slots": n_slots,
        "users_on_target_mcs_per_slot": int(k_mcs),
        "intra_slot_correlation_rho_median": round(float(np.median(rho_estimates)), 3) if rho_estimates else None,
        "intra_slot_design_effect_median": round(float(np.median(deff_estimates)), 3) if deff_estimates else None,
        "paired_vs_flexcore": paired_vs_flexcore,
    }


def fmt_cell(snr: float | None, min_bler: float, min_snr: int, ref_snr: float | None, is_ref: bool) -> str:
    """Format table cell as threshold (or Delta dB vs FP64) or floor BLER at its attaining SNR."""
    if snr is None:
        return rf"\textit{{{100.0 * min_bler:.1f}\%@{min_snr}}}"
    if is_ref or ref_snr is None:
        rval = 0.0 if abs(round(snr, 2)) == 0.0 else snr
        return rf"${rval:.2f}$"
    delta = snr - ref_snr
    if abs(round(delta, 2)) == 0.0:
        delta = 0.0
    return rf"${delta:+.2f}$"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--slots", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    if not args.exe.exists():
        raise FileNotFoundError(f"Simulator binary not found: {args.exe}")

    summary: dict[str, dict] = {
        "configuration": {
            "slots_per_point": args.slots,
            "seed": 26112197,
            "estimator": "nonparametric_eb",
            "snr_reference": "received",
            "llr_quantization_16bit_modes": "signed Q5.3 INT8 (step 0.125 nats, range [-16.0, +15.875])",
            "precision_modes": list(PRECISION_MODES),
            "detectors": list(DETECTORS),
        },
        "regimes": {},
    }

    for regime in REGIMES:
        all_snrs = sorted(set(regime["snrs_db"] + [regime["high_snr_db"]]))
        print(f"=== Running precision sensitivity: {regime['key']} ({len(all_snrs)} SNRs x {len(PRECISION_MODES)} modes) ===")
        curves: dict[str, dict[str, list[tuple[float, float]]]] = {
            p: defaultdict(list) for p in PRECISION_MODES
        }
        high_snr_blers: dict[str, dict[str, float]] = {p: {} for p in PRECISION_MODES}

        tasks = [(precision, snr_db) for precision in PRECISION_MODES for snr_db in all_snrs]
        worker_threads = max(1, args.threads // 2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = list(pool.map(
                lambda item: run_one_point(args.exe, regime, item[0], item[1], args.slots, worker_threads),
                tasks,
            ))

        for (precision, snr_db), json_path in zip(tasks, paths):
            doc = json.loads(json_path.read_text(encoding="utf-8"))
            slots = int(doc["frames"])
            for m_doc in doc["methods"]:
                dname = "SVD-OAMP" if m_doc["name"] == "OAMP" else m_doc["name"]
                failed = 0
                blocks = 0
                for u_doc in m_doc["per_user"]:
                    if int(u_doc["mcs"]) == int(regime["target_mcs"]):
                        failed += int(u_doc["failed_blocks"])
                        blocks += slots
                bler = failed / max(blocks, 1)
                curves[precision][dname].append((float(snr_db), bler))
                if snr_db == regime["high_snr_db"]:
                    high_snr_blers[precision][dname] = round(bler, 5)

        det_display = ["LMMSE", "EP", "SVD-OAMP", "K-best", "FlexCore", "LFSD", "STS-SD"]
        regime_res: dict[str, dict] = {}
        for dname in det_display:
            ref_pts = sorted(curves["fp64"][dname])
            ref_cross = crossing_10pct(ref_pts)
            det_entry: dict[str, dict] = {}
            for precision in PRECISION_MODES:
                pts = sorted(curves[precision][dname])
                cross = crossing_10pct(pts)
                min_snr_f, min_b = min(pts, key=lambda item: item[1])
                det_entry[precision] = {
                    "snr_10pct_db": round(cross, 3) if cross is not None else None,
                    "delta_vs_fp64_db": round(cross - ref_cross, 3) if (cross is not None and ref_cross is not None) else None,
                    "high_snr_bler": high_snr_blers[precision].get(dname),
                    "min_bler": round(min_b, 5),
                    "min_bler_snr_db": int(round(min_snr_f)),
                }
            regime_res[dname] = det_entry

        paired_stats = {}
        if regime["record_users_fp64"]:
            paired_stats = analyze_paired_slot_correlation(
                OUT_ROOT / regime["key"], int(regime["target_mcs"]), all_snrs
            )

        summary["regimes"][regime["key"]] = {
            "label": regime["label"],
            "target_mcs": regime["target_mcs"],
            "high_snr_db": regime["high_snr_db"],
            "detectors": regime_res,
            "paired_slot_statistics": paired_stats,
        }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    json_dest = DATA_DIR / "detector_precision_sensitivity.json"
    json_dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build clean LaTeX booktabs table `tab_precision_sensitivity.tex`
    tex_lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Regime (Target MCS) & Detector & \texttt{FP64} & \texttt{FP32} & \texttt{FP16-SRAM+INT8} & \texttt{BF16} Core & \texttt{FP16} Pure \\",
        r" &  & [SNR, dB] & [$\Delta$ dB] & [$\Delta$ dB] & [$\Delta$ dB] & [$\Delta$ dB] \\",
        r"\midrule",
    ]
    det_display = ["LMMSE", "EP", "SVD-OAMP", "K-best", "FlexCore", "LFSD", "STS-SD"]
    for r_idx, regime in enumerate(REGIMES):
        if r_idx > 0:
            tex_lines.append(r"\midrule")
        r_data = summary["regimes"][regime["key"]]["detectors"]
        hi_snr = int(regime["high_snr_db"])
        for d_idx, dname in enumerate(det_display):
            head = regime["label"] if d_idx == 0 else ""
            row_d = r_data[dname]
            ref_snr = row_d["fp64"]["snr_10pct_db"]
            cells = [
                fmt_cell(
                    row_d[p]["snr_10pct_db"],
                    row_d[p]["min_bler"],
                    int(row_d[p]["min_bler_snr_db"]),
                    ref_snr,
                    p == "fp64",
                )
                for p in PRECISION_MODES
            ]
            tex_lines.append(f"    {head} & \\texttt{{{dname}}} & " + " & ".join(cells) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    tab_dest = TAB_DIR / "tab_precision_sensitivity.tex"
    tab_dest.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_dest} and {tab_dest}")


if __name__ == "__main__":
    main()
