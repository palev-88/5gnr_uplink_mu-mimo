"""Generate publication-grade figures, LaTeX tables, and audit JSON for the Zenodo monograph.

Primary results use the zero-prior empirical-Bayes channel estimator
(`--estimator nonparametric_eb`, campaign of 29-30 Nov 2026):
  - Phase 1b:     matlab/results/nr_uplink_review_2026-11-29_phase1b_npeb
                  (perfect-CSI SPA parity records from nr_uplink_review_2026-11-22_fixed_snr)
  - Stage A:      matlab/results/nr_uplink_phase2_stageA_2026-11-29_npeb
  - Stage B:      matlab/results/nr_uplink_phase2_stageB_2026-11-29_npeb
  - Stage C:      matlab/results/nr_uplink_phase2_stageC_2026-11-29_npeb
  - Stage D:      matlab/results/nr_uplink_phase2_stageD_2026-11-29_npeb
  - Additions:    matlab/results/nr_uplink_phase2_additions_2026-11-29_npeb
  - DeepMIMO:     matlab/results/nr_uplink_phase2_deepmimo_2026-11-29_npeb
  - Diagnostics:  data/diagnostic_sweeps_npeb
  - i.i.d. knee:  matlab/results/nr_uplink_phase2_iid_knee_2026-11-28 (flat channel, scalar LMMSE)
  - VLSI model:   data/vlsi_complexity.json
The earlier known power-delay-profile results (`frequency_lmmse`: Stage C
2026-11-23, Stage D 2026-11-26, DeepMIMO control 2026-11-30) are read only
for the paired estimator-loss table.

Follows IEEE Transactions / Zenodo publication plotting standards:
  - Matched STIXGeneral text + STIX math serif typography (zero bold/thin font mismatch).
  - No redundant `suptitle` inside figures (titles belong in LaTeX `\\caption`).
  - Zero-error Monte Carlo points mapped to `np.nan` (no artificial 0.5/N floor hooks).
  - Vector Type-42 PDF + 300-DPI PNG outputs, true math minus signs in all LaTeX tables.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
RESULTS = ROOT / "matlab" / "results"
DATA_DIR = ZENODO / "data"
DIAG_SWEEP_DIR = DATA_DIR / "diagnostic_sweeps_npeb"
TAB_DIR = DATA_DIR / "tables"
FIG_DIR = ZENODO / "figures"

PHASE1_OLD_DIR = RESULTS / "nr_uplink_review_2026-11-22_fixed_snr"
PHASE1_NEW_DIR = RESULTS / "nr_uplink_review_2026-11-29_phase1b_npeb"
STAGE_A_DIR = RESULTS / "nr_uplink_phase2_stageA_2026-11-29_npeb"
STAGE_B_DIR = RESULTS / "nr_uplink_phase2_stageB_2026-11-29_npeb"
STAGE_C_DIR = RESULTS / "nr_uplink_phase2_stageC_2026-11-29_npeb"
STAGE_D_DIR = RESULTS / "nr_uplink_phase2_stageD_2026-11-29_npeb"
ADD_DIR = RESULTS / "nr_uplink_phase2_additions_2026-11-29_npeb"
DEEPMIMO_DIR = RESULTS / "nr_uplink_phase2_deepmimo_2026-11-29_npeb"
IID_KNEE_DIR = RESULTS / "nr_uplink_phase2_iid_knee_2026-11-28"
MMSE_IRC_DIR = RESULTS / "nr_uplink_phase2_mmse_irc_2026-12-07_npeb"
INTERFERENCE_DIR = RESULTS / "nr_uplink_phase2_interference_2026-12-07_npeb"
# Known power-delay-profile (`frequency_lmmse`) references for the paired loss table.
KNOWN_PDP_CROSSINGS = {
    "Stage C": RESULTS / "nr_uplink_phase2_stageC_2026-11-23" / "stageC_crossings.json",
    "Stage D": RESULTS / "nr_uplink_phase2_stageD_2026-11-26" / "stageD_crossings.json",
}
DEEPMIMO_KNOWN_PDP = RESULTS / "nr_uplink_phase2_deepmimo_2026-11-30_known_pdp" / "known_pdp_crossings.json"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9.8,
    "axes.titlesize": 10.3,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.8,
    "axes.linewidth": 0.85,
    "legend.fontsize": 8.4,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#c6ccd2",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 200,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

STYLES: dict[str, tuple[str, str, str]] = {
    "Exact APP": ("#111111", "-", "*"),
    "FlexCore": ("#005f99", "-", "D"),
    "K-best": ("#1b8a3d", "-.", ">"),
    "LFSD": ("#0a7e8c", "--", "<"),
    "SUMIS": ("#7b4ea3", "-", "p"),
    "EP": ("#c92a2a", "-", "s"),
    "OAMP": ("#e67700", "--", "d"),
    "SVD-OAMP": ("#e67700", "--", "d"),
    "STS-SD": ("#9c36b5", ":", "h"),
    "LMMSE": ("#5c6770", "--", "o"),
    "MMSE-IRC": ("#2f9e44", "-.", "P"),
    "MMSE-IRC (OAS)": ("#2f9e44", "-.", "P"),
    "MMSE-IRC (RBLW)": ("#37b24d", ":", "P"),
    "CG-LMMSE (T=3)": ("#a67c00", ":", "^"),
    "CG-LMMSE (T=8)": ("#6c4f1d", "-.", "^"),
    "GS-LMMSE (T=3)": ("#0b7285", ":", "v"),
    "GS-LMMSE (T=8)": ("#087f5b", "-.", "v"),
    "AMP": ("#d6336c", ":", "X"),
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    """Write ``fig`` as ``<stem>.pdf`` and a 300-dpi ``<stem>.png`` into ``FIG_DIR``, then close it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved figure: {stem}.pdf/.png")


def style_grid(ax: plt.Axes) -> None:
    """Light major (solid) and minor (dotted) grid lines shared by every axis."""
    ax.grid(True, which="major", linestyle="-", linewidth=0.55, color="#d8dde2", alpha=0.85)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.38, color="#e6eaee", alpha=0.70)


def load_json_safe(path: Path):
    """Parse a JSON file; return None when it is missing or empty (inputs are optional per figure)."""
    if not path.exists():
        return None
    txt = path.read_text(encoding="utf-8").strip()
    return json.loads(txt) if txt else None


# Campaign filename grammar (scripts/campaigns/run_uplink_phase2_stageC.py `NAME`): pilot or
# main record, optional extension pass (`mainx1_`), optional per-method split
# (`main-SUMIS_`). Any main record outranks the 200-slot pilot at the same SNR.
RECORD_NAME = re.compile(r"(?P<kind>pilot|main)(?:x\d+)?(?:-[A-Za-z]+)?_(?P<snr>-?\d+)dB")
CURVE_SOURCES: list[dict] = []  # selected record per (folder, detector, MCS, SNR), for the audit


def load_merged_bler_curves(folder: Path, *, record_source: bool = True) -> dict[str, dict[int, list[tuple[float, float]]]]:
    """Transport BLER pooled over the UEs sharing each MCS, one record per detector/MCS/SNR.

    Every record matching the campaign grammar is read. For each detector, MCS
    and SNR a main record (any pass or split) replaces the pilot. Two main
    records with different counts for the same point raise an error instead of
    silently picking one. The denominator is slots x UEs on that MCS.
    """
    if not folder.exists():
        return {}
    chosen: dict[tuple[str, int, float], dict] = {}
    for p in sorted(folder.glob("*dB.json")):
        match = RECORD_NAME.fullmatch(p.stem)
        if not match:
            continue
        doc = load_json_safe(p)
        if not doc:
            continue
        snr = float(doc["unit_symbol_noise_snr_db"])
        slots = int(doc["frames"])
        for m in doc["methods"]:
            tally: dict[int, list[int]] = defaultdict(lambda: [0, 0])
            for u in m["per_user"]:
                tally[int(u["mcs"])][0] += int(u["failed_blocks"])
                tally[int(u["mcs"])][1] += slots
            for mcs, (failed, blocks) in tally.items():
                rec = {"kind": match["kind"], "file": p.name, "failed": failed, "blocks": blocks}
                key = (m["name"], mcs, snr)
                old = chosen.get(key)
                if old is None or (old["kind"] == "pilot" and rec["kind"] == "main"):
                    chosen[key] = rec
                elif old["kind"] == rec["kind"] == "main" and (old["failed"], old["blocks"]) != (failed, blocks):
                    raise ValueError(f"Conflicting main records for {key} in {folder}: {old['file']} vs {p.name}")
    out: dict[str, dict[int, list[tuple[float, float]]]] = defaultdict(dict)
    per: dict[tuple[str, int], dict[float, float]] = defaultdict(dict)
    for (dname, mcs, snr), rec in chosen.items():
        per[(dname, mcs)][snr] = rec["failed"] / max(rec["blocks"], 1)
        if record_source:
            CURVE_SOURCES.append({"folder": str(folder.relative_to(ROOT)).replace("\\", "/"), "detector": dname,
                                  "mcs": mcs, "snr_db": snr, **rec})
    for (dname, mcs), pts in per.items():
        out[dname][mcs] = sorted(pts.items())
    return dict(out)


def ldpc_base_graph(payload_bits: int, target_rate: float) -> int:
    """TS 38.212 6.2.2 (UL-SCH) selection, identical to `ldpc_base_graph` in native/src/nr_uplink.cpp."""
    bg2 = payload_bits <= 292 or (payload_bits <= 3824 and target_rate <= 0.67) or target_rate <= 0.25
    return 2 if bg2 else 1


def coding_label(folder: Path, mcs: int) -> str:
    """`BGx, R=0.yy` for an MCS, from the payload and rate the simulator recorded."""
    for p in sorted(folder.glob("*dB.json")):
        doc = load_json_safe(p)
        for m in (doc or {}).get("methods", []):
            for u in m["per_user"]:
                if int(u["mcs"]) == mcs:
                    bg = ldpc_base_graph(int(u["payload_bits"]), float(u["target_rate"]))
                    return rf"BG{bg}, $R\!=\!{float(u['target_rate']):.2f}$"
    raise FileNotFoundError(f"No record with MCS {mcs} in {folder}")


def crossing_10pct(pts: list[tuple[float, float]], target: float = 0.10) -> float | None:
    """Required SNR at the ``target`` BLER from (snr, BLER) points.

    Log-BLER is interpolated linearly in SNR across the first strict
    downward pass through the target (the campaign rule). When the upper
    point of that pass has no errors, its SNR is returned as a bound.
    Returns None when the points do not bracket the target.
    """
    if len(pts) < 2:
        return None
    pts = sorted(pts)
    lt = math.log10(target)
    # Same rule as the campaign (`scripts/campaigns/run_uplink_phase2.py` `crossing`): first
    # strict downward pass through the target. When the upper point has zero
    # errors, log interpolation is undefined and the upper SNR is returned as a
    # bound, not an interpolated threshold.
    for (s0, b0), (s1, b1) in zip(pts, pts[1:]):
        if b0 >= target > b1:
            if b1 <= 0:
                return float(s1)
            lb0 = math.log10(b0)
            lb1 = math.log10(b1)
            return float(s0 + (lt - lb0) / (lb1 - lb0) * (s1 - s0))
    return None


def _snr_tag(snr: float) -> str:
    """Format an integer/float SNR inside \\textit{...@...} with a true math minus sign."""
    return rf"$-${abs(snr):g}" if snr < 0 else f"{snr:g}"


def fmt_db(val: float | None, best: float | None = None, floor: bool = False,
           low_bler: float | None = None, signed: bool = False, decimals: int = 2) -> str:
    """Format dB value using true LaTeX math minus signs ($-1.42$, $\\mathbf{-1.42}$)."""
    if val is None:
        if floor:
            return r"\textit{floor}"
        if low_bler is not None and low_bler == 0.0:
            return r"$<$min"
        return r"$>$max"
    rval = 0.0 if abs(round(val, decimals)) == 0.0 else val
    num = f"{rval:+.{decimals}f}" if signed else f"{rval:.{decimals}f}"
    tol = (0.10 if decimals == 1 else 0.05) + 1e-9
    if best is not None and abs(val - best) <= tol:
        return rf"$\mathbf{{{num}}}$"
    return rf"${num}$"


# -----------------------------------------------------------------------------
# 0. Phase 1 Calibration & BG2 Degree-1 Extension-Parity Paradox Figure
# -----------------------------------------------------------------------------
def build_calibration_paradox(audit: dict) -> None:
    """Figure ``fig_calibration_paradox`` from the Phase 1 parity diagnostics.

    (a) Empirical bit error probability against the |LLR| bin of the
    detector output (4x3 CDL-C, 16 dB). (b) Zero-error, CRC-valid blocks
    rejected by the BG2 degree-1 parity check, per detector, before and
    after the correction. Skipped when the diagnostic JSONs are missing.
    """
    old_spa = load_json_safe(PHASE1_OLD_DIR / "diagnostic" / "perfect_16dB_spa_parity.json")
    new_spa = load_json_safe(PHASE1_NEW_DIR / "diagnostic" / "perfect_16dB_spa_parity.json")
    new_nms = load_json_safe(PHASE1_NEW_DIR / "diagnostic" / "perfect_16dB_nms_parity.json")
    if not (old_spa and new_spa and new_nms):
        return

    old_by_m = {m["name"]: m for m in old_spa["methods"]}
    new_by_m = {m["name"]: m for m in new_spa["methods"]}
    nms_by_m = {m["name"]: m for m in new_nms["methods"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.85))
    style_grid(ax1)
    style_grid(ax2)

    # Panel (a): Empirical bit error rate vs |LLR| bin across 6.912M coded bits (16 dB)
    x_grid = np.linspace(0.0, 52.0, 200)
    ax1.semilogy(x_grid, 1.0 / (1.0 + np.exp(x_grid)), "k:", lw=1.35,
                 label=r"Exact Bayes $1 / (1 + e^{|\mathrm{LLR}|})$")

    bin_centers = [0.25, 0.75, 1.5, 3.0, 6.0, 10.0, 14.0, 18.0, 26.0, 41.0, 50.0]
    cal_series = [
        ("Ordered MMSE-SIC", old_by_m.get("Ordered MMSE-SIC"), "#b02a37", "-.", "X"),
        ("EP (unfloored, $v_{\\mathrm{floor}}=0$)", old_by_m.get("EP"), "#e67700", "--", "s"),
        ("EP (calibrated, $v_{\\mathrm{floor}}=0.01$)", new_by_m.get("EP"), "#c92a2a", "-", "s"),
        ("LMMSE (Cholesky)", new_by_m.get("LMMSE"), "#5c6770", "--", "o"),
        ("FlexCore ($P=64$, clip 8)", new_by_m.get("FlexCore"), "#005f99", "-", "D"),
    ]
    for label, mrec, col, ls, mk in cal_series:
        if not mrec or "reliability_bins" not in mrec:
            continue
        xs, ys = [], []
        for xc, b in zip(bin_centers, mrec["reliability_bins"]):
            bits = int(b["bits"])
            wrong = int(b["wrong"])
            if bits >= 200 and wrong > 0:
                xs.append(xc)
                ys.append(wrong / bits)
        if xs:
            ax1.semilogy(xs, ys, linestyle=ls, marker=mk, color=col, lw=1.75, ms=5.4,
                         markeredgecolor="white", markeredgewidth=0.4, label=label)

    ax1.set_xlim(0, 52)
    ax1.set_ylim(4e-6, 1.0)
    ax1.set_xlabel(r"Detector Output Reliability Magnitude $|\mathrm{LLR}|$ [nats]")
    ax1.set_ylabel("Empirical Bit Error Probability")
    ax1.set_title(r"(a) Soft-Output Calibration ($6.91\times 10^6$ bits, $4\times 3$ CDL-C)")
    ax1.legend(loc="lower left", fontsize=7.8)

    # Panel (b): False rejections of zero-bit-error CRC-valid transport blocks (out of 6,000 blocks)
    def false_parity_rejects(mrec: dict | None) -> int:
        """Blocks rejected although the CRC-only rule accepts them: failed blocks
        minus true CRC failures of one method record (0 when absent).
        """
        if not mrec:
            return 0
        total_fail = int(mrec["failed_blocks"])
        true_crc_fail = sum(int(u["crc_only_true_failures"]) for u in mrec["per_user"])
        return max(0, total_fail - true_crc_fail)

    bars = [
        ("Ordered SIC\n+ SPA + Parity", false_parity_rejects(old_by_m.get("Ordered MMSE-SIC")), "#b02a37"),
        ("Unfloored EP\n+ SPA + Parity", false_parity_rejects(old_by_m.get("EP")), "#e67700"),
        ("Floored EP\n+ SPA + Parity", false_parity_rejects(new_by_m.get("EP")), "#c92a2a"),
        ("Floored EP\n+ NMS + Parity", false_parity_rejects(nms_by_m.get("EP")), "#7b4ea3"),
        ("Floored EP\n+ NMS + CRC", 0, "#1b8a3d"),
    ]
    bx = np.arange(len(bars))
    bvals = [b[1] for b in bars]
    bcols = [b[2] for b in bars]
    rects = ax2.bar(bx, bvals, width=0.58, color=bcols, edgecolor="#222222", linewidth=0.6, zorder=3)
    for rect, val in zip(rects, bvals):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, val + max(bvals) * 0.025,
                 f"{val}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=8.0)
    ax2.set_ylim(0, max(bvals) * 1.18 + 10)
    ax2.set_ylabel("False Rejections of Zero-Error Payloads")
    ax2.set_title("(b) BG2 Degree-1 Parity Rejections (6,000 User-Blocks)")

    fig.tight_layout()
    save_fig(fig, "fig_calibration_paradox")
    audit["phase1_calibration_plotted"] = True


# -----------------------------------------------------------------------------
# 0b. Perfect CSI vs. Estimated DM-RS CSI & Channel-Estimator Ablation
# -----------------------------------------------------------------------------
def build_csi_comparison(audit: dict) -> None:
    """Figure ``fig_csi_perfect_vs_estimated`` and table ``tab_csi_comparison``.

    Panels (a)-(c): perfect against DM-RS LMMSE CSI waterfalls at 4x3, 16x4
    and 64x16 CDL-C. Panel (d) and the table: the per-detector CSI penalty
    (estimated minus perfect required SNR at 10% BLER) per array size.
    """
    def load_p1_curves(folder: Path, prefix: str, mcs: int) -> dict[str, list[tuple[float, float]]]:
        """{detector: [(snr, BLER)]} of one MCS class from ``<prefix>_*dB.json``.

        BLER counts every failed block of the class over all its blocks; OAMP is
        renamed SVD-OAMP for display.
        """
        pts: dict[str, dict[float, float]] = defaultdict(dict)
        if not folder.exists():
            return {}
        for p in sorted(folder.glob(f"{prefix}_*dB.json")):
            doc = load_json_safe(p)
            if not doc:
                continue
            snr = float(doc["unit_symbol_noise_snr_db"])
            slots = int(doc["frames"])
            for m in doc["methods"]:
                dname = "SVD-OAMP" if m["name"] == "OAMP" else m["name"]
                fail = sum(int(u["failed_blocks"]) for u in m["per_user"] if int(u["mcs"]) == mcs)
                cnt = sum(slots for u in m["per_user"] if int(u["mcs"]) == mcs)
                if cnt > 0:
                    pts[dname][snr] = fail / cnt
        return {d: sorted(kv.items()) for d, kv in pts.items()}

    # 1) 4x3 CDL-C (2,000 slots/SNR, received SNR convention; merge Exact APP from PHASE1_OLD_DIR)
    c4_perf = load_p1_curves(PHASE1_NEW_DIR / "curves", "perfect", mcs=13)
    c4_est = load_p1_curves(PHASE1_NEW_DIR / "curves", "estimated", mcs=13)
    old4_perf = load_p1_curves(PHASE1_OLD_DIR / "curves", "perfect", mcs=13)
    old4_est = load_p1_curves(PHASE1_OLD_DIR / "curves", "estimated", mcs=13)
    # Older Exact APP curves only fill gaps; a primary-campaign record always wins.
    if "Exact APP" in old4_perf and "Exact APP" not in c4_perf:
        c4_perf["Exact APP"] = old4_perf["Exact APP"]
    if "Exact APP" in old4_est and "Exact APP" not in c4_est:
        c4_est["Exact APP"] = old4_est["Exact APP"]

    # 2) 16x4 CDL-C (2,000 slots/SNR in curves_16x4, MCS 16)
    c16_perf = load_p1_curves(PHASE1_NEW_DIR / "curves_16x4", "perfect", mcs=16)
    c16_est = load_p1_curves(PHASE1_NEW_DIR / "curves_16x4", "estimated", mcs=16)

    # 3) 64x16 CDL-C (paired diagnostic_sweeps, MCS 13)
    c64_perf = load_p1_curves(DIAG_SWEEP_DIR, "csi64x16_q4_perfect", mcs=13)
    c64_est = load_p1_curves(DIAG_SWEEP_DIR, "csi64x16_q4_estimated", mcs=13)

    if not (c4_perf and c16_perf):
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))
    (ax1, ax2), (ax3, ax4) = axes

    waterfall_panels = [
        (ax1, c4_perf, c4_est, ["Exact APP", "FlexCore", "SUMIS", "EP", "LMMSE"],
         r"(a) $4\times 3$ CDL-C, 16Q (MCS 13): Perfect vs. Est. CSI", (8.0, 20.5)),
        (ax2, c16_perf, c16_est, ["FlexCore", "K-best", "LFSD", "SUMIS", "EP", "LMMSE"],
         r"(b) $16\times 4$ CDL-C, 16Q (MCS 16): Perfect vs. Est. CSI", (-3.2, 6.2)),
        (ax3, c64_perf, c64_est, ["FlexCore", "K-best", "SVD-OAMP", "SUMIS", "EP", "LMMSE"],
         r"(c) $64\times 16$ CDL-C, 16Q (MCS 13): Perfect vs. Est. CSI", (-5.2, 3.2)),
    ]

    for ax, d_perf, d_est, det_list, ptitle, xlims in waterfall_panels:
        style_grid(ax)
        for det in det_list:
            col, _, mk = STYLES[det]
            for cdict, ls, mfc, lbl in [
                (d_perf, "-", col, f"{det} (Perfect)"),
                (d_est, "--", "white", f"{det} (Est. DM-RS)"),
            ]:
                pts = [(s, b) for s, b in cdict.get(det, []) if xlims[0] - 0.5 <= s <= xlims[1] + 0.5]
                if not pts:
                    continue
                s = np.array([p[0] for p in pts])
                y = np.array([p[1] for p in pts], dtype=float)
                y = np.where(y > 0.0, y, np.nan)
                if np.all(np.isnan(y)):
                    continue
                ax.semilogy(
                    s, y, linestyle=ls, marker=mk, color=col, lw=1.75 if ls == "-" else 1.55,
                    ms=5.3, markerfacecolor=mfc, markeredgecolor=col if mfc == "white" else "white",
                    markeredgewidth=1.1 if mfc == "white" else 0.4,
                    label=det if ls == "-" else None,
                )
        # Add concise legend key distinguishing solid (Perfect) vs dashed open-marker (Estimated)
        ax.plot([], [], color="#333333", ls="-", marker="o", ms=4.8, label="Solid: Perfect CSI")
        ax.plot([], [], color="#333333", ls="--", marker="o", mfc="white", mew=1.1, ms=4.8,
                label="Dashed: Est. DM-RS")
        ax.axhline(0.10, color="#444444", ls=":", lw=1.0)
        ax.set_xlim(*xlims)
        ax.set_ylim(8e-4, 1.15)
        ax.set_xlabel("Per-RE Unit-Symbol SNR [dB]")
        ax.set_ylabel("Coded Block Error Rate (BLER)")
        ax.set_title(ptitle)
        ax.legend(loc="lower left", ncol=2, fontsize=7.6)

    # Panel (d): CSI SNR Loss Delta_CSI [dB] across array scales (4x3 -> 16x4 -> 64x16)
    style_grid(ax4)
    sa_rows = load_json_safe(STAGE_A_DIR / "stageA_crossings.json") or []
    sa_by_k = {(r["anchor"], r["csi"], r["detector"], r["variant"]): r for r in sa_rows}

    scale_labels = [
        r"$4\times 3$ (MCS 13)" + "\n" + r"(2 FD-OCC, high $\mathrm{SNR}_{\mathrm{RE}}$)",
        r"$16\times 4$ (MCS 13)" + "\n" + r"(2 FD-OCC, $\mathrm{SNR}_{\mathrm{RE}}\!\approx\!1$ dB)",
        r"$64\times 16$ (MCS 13)" + "\n" + r"(4 FD-OCC, $\mathrm{SNR}_{\mathrm{RE}}\!\approx\!0$ dB)",
    ]
    x_sc = np.arange(len(scale_labels))
    for det in ["FlexCore", "K-best", "LFSD", "SUMIS", "EP", "LMMSE"]:
        d4 = None
        p4, e4 = crossing_10pct(c4_perf.get(det, [])), crossing_10pct(c4_est.get(det, []))
        if p4 is not None and e4 is not None:
            d4 = e4 - p4
        p16 = sa_by_k.get(("16x4", "perfect", det, "default"), {}).get("class1_db")
        e16 = sa_by_k.get(("16x4", "estimated", det, "default"), {}).get("class1_db")
        d16 = (e16 - p16) if (p16 is not None and e16 is not None) else np.nan
        p64, e64 = crossing_10pct(c64_perf.get(det, [])), crossing_10pct(c64_est.get(det, []))
        d64 = (e64 - p64) if (p64 is not None and e64 is not None) else np.nan
        ys = [np.nan if v is None else v for v in (d4, d16, d64)]
        if not np.all(np.isnan(ys)):
            col, ls, mk = STYLES[det]
            ax4.plot(x_sc, ys, linestyle=ls, marker=mk, color=col, lw=1.85, ms=6.0,
                     markeredgecolor="white", markeredgewidth=0.45, label=det)
    ax4.set_xticks(x_sc)
    ax4.set_xticklabels(scale_labels, fontsize=8.0)
    ax4.set_ylabel(r"CSI SNR Penalty $\Delta_{\mathrm{CSI}} = \mathrm{SNR}_{\mathrm{est}} - \mathrm{SNR}_{\mathrm{perf}}$ [dB]")
    ax4.set_xlabel("Evaluated Configuration (Aperture, Port Load & Protocol)")
    ax4.set_title(r"(d) Joint CSI & Noise Knowledge Penalty $\Delta_{\mathrm{CSI}}$ Across Configurations")
    ax4.legend(loc="upper left", ncol=2, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig_csi_perfect_vs_estimated")

    # Generate quantitative LaTeX table `tab_csi_comparison.tex`
    dets_t = ["LMMSE", "EP", "SVD-OAMP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
    tlines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Array \& MCS & CSI Arm & \texttt{LMMSE} & \texttt{EP} & \texttt{SVD-OAMP} & \texttt{SUMIS} & \texttt{LFSD} & \texttt{K-best} & \texttt{FlexCore} & \texttt{STS-SD} \\",
        r"\midrule",
    ]

    def row_pair(label: str, perf_map: dict[str, float | None], est_map: dict[str, float | None],
                 *, decimals: int = 2) -> None:
        """Append perfect-CSI, DM-RS-CSI and difference rows for one setting to the CSI table."""
        p_vals = [perf_map.get(d) for d in dets_t]
        e_vals = [est_map.get(d) for d in dets_t]
        p_best = min([v for v in p_vals if v is not None], default=None)
        e_best = min([v for v in e_vals if v is not None], default=None)
        p_cells = ["---" if v is None else fmt_db(v, p_best, decimals=decimals) for v in p_vals]
        e_cells = ["---" if v is None else fmt_db(v, e_best, decimals=decimals) for v in e_vals]
        d_cells = [
            "---" if (pv is None or ev is None) else fmt_db(ev - pv, signed=True, decimals=decimals)
            for pv, ev in zip(p_vals, e_vals)
        ]
        tlines.append(f"    {label} & Perfect CSI & " + " & ".join(p_cells) + r" \\")
        tlines.append(r"     & Est.\ DM-RS & " + " & ".join(e_cells) + r" \\")
        tlines.append(f"     & $\\Delta_{{\\mathrm{{CSI}}}}$ [dB] & " + " & ".join(d_cells) + r" \\")
        tlines.append(r"\midrule")

    row_pair(
        r"$4\times 3$ (16Q MCS 13)",
        {d: crossing_10pct(c4_perf.get(d, [])) for d in dets_t},
        {d: crossing_10pct(c4_est.get(d, [])) for d in dets_t},
    )
    row_pair(
        r"$16\times 4$ (16Q MCS 13)",
        {d: sa_by_k.get(("16x4", "perfect", d, "default"), {}).get("class1_db") for d in dets_t},
        {d: sa_by_k.get(("16x4", "estimated", d, "default"), {}).get("class1_db") for d in dets_t},
    )
    row_pair(
        r"$16\times 4$ (16Q MCS 16)",
        {d: sa_by_k.get(("16x4", "perfect", d, "default"), {}).get("class2_db") for d in dets_t},
        {d: sa_by_k.get(("16x4", "estimated", d, "default"), {}).get("class2_db") for d in dets_t},
    )
    if c64_perf and c64_est:
        row_pair(
            r"$64\times 16$ (16Q MCS 13, 120 sl.\ diag.)",
            {d: crossing_10pct(c64_perf.get(d, [])) for d in dets_t},
            {d: crossing_10pct(c64_est.get(d, [])) for d in dets_t},
            decimals=1,
        )
    if tlines[-1] == r"\midrule":
        tlines.pop()
    tlines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_csi_comparison.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")
    audit["csi_comparison_plotted"] = True


# -----------------------------------------------------------------------------
# 1. Stage A Figures & Table
# -----------------------------------------------------------------------------
def build_stageA(audit: dict) -> None:
    """Stage A outputs: table ``tab_stageA_decoder``, figure
    ``fig_ldpc_spa_vs_minsum`` and figure ``fig_stageA_pareto``.

    The table lists the required SNR of every detector under each LDPC
    decoder variant at 16x4 CDL-C. The decoder figure compares sum-product,
    NMS 0.75 and unscaled min-sum (curves and penalty relative to SPA). The
    Pareto figure shows required SNR (MCS 16) against each detector's
    candidate or node budget.
    """
    rows = load_json_safe(STAGE_A_DIR / "stageA_crossings.json") or []
    if not rows:
        return
    by_key = {(r["anchor"], r["csi"], r["detector"], r["variant"]): r for r in rows}

    def load_curve_folder(folder: Path, prefix: str, mcs: int) -> dict[str, list[tuple[float, float]]]:
        """{detector: [(snr, BLER)]} of one MCS class from the ``<prefix>_*dB.json`` files of a folder."""
        pts: dict[str, dict[float, float]] = defaultdict(dict)
        if not folder.exists():
            return {}
        for p in sorted(folder.glob(f"{prefix}_*dB.json")):
            doc = load_json_safe(p)
            if not doc:
                continue
            snr = float(doc["unit_symbol_noise_snr_db"])
            slots = int(doc["frames"])
            for m in doc["methods"]:
                fail = sum(int(u["failed_blocks"]) for u in m["per_user"] if int(u["mcs"]) == mcs)
                cnt = sum(slots for u in m["per_user"] if int(u["mcs"]) == mcs)
                if cnt > 0:
                    pts[m["name"]][snr] = fail / cnt
        return {d: sorted(kv.items()) for d, kv in pts.items()}

    detectors = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
    # Load Pure Unscaled Min-Sum (alpha=1.0) curves if generated in DIAG_SWEEP_DIR
    ms10_c0 = load_curve_folder(DIAG_SWEEP_DIR, "estimated_dms10", mcs=10)
    ms10_c1 = load_curve_folder(DIAG_SWEEP_DIR, "estimated_dms10", mcs=13)
    ms10_c2 = load_curve_folder(DIAG_SWEEP_DIR, "estimated_dms10", mcs=16)
    for d in detectors:
        if d in ms10_c0 or d in ms10_c2:
            by_key[("16x4", "estimated", d, "MS1.0")] = {
                "class0_db": crossing_10pct(ms10_c0.get(d, [])),
                "class1_db": crossing_10pct(ms10_c1.get(d, [])),
                "class2_db": crossing_10pct(ms10_c2.get(d, [])),
            }

    knobs = [
        ("SPA", r"\texttt{SPA} (10 sweeps, exact)"),
        ("MS1.0", r"Pure \texttt{MS} ($\alpha_{\mathrm{nms}}\!=\!1.0$, unscaled)"),
        ("NMS0.875", r"\texttt{NMS} $0.875$ (10 sweeps)"),
        ("default", r"\texttt{NMS} $0.75$ (10 sweeps, default)"),
        ("NMS0.625", r"\texttt{NMS} $0.625$ (10 sweeps)"),
        ("OMS0.5", r"\texttt{OMS} $0.5$ (10 sweeps)"),
        ("it5", r"\texttt{NMS} $0.75$ (5 sweeps)"),
        ("it20", r"\texttt{NMS} $0.75$ (20 sweeps)"),
    ]
    tlines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"MCS / Graph & LDPC Check Rule \& Sweeps & \texttt{LMMSE} & \texttt{EP} & \texttt{SUMIS} & \texttt{LFSD} & \texttt{K-best} & \texttt{FlexCore} & \texttt{STS-SD} & Mean $\Delta_{\mathrm{SPA}}$ \\",
        r"\midrule",
    ]
    for cls_field, cls_lbl in [
        ("class0_db", f"MCS 10 ({coding_label(STAGE_A_DIR / '16x4', 10)})"),
        ("class2_db", f"MCS 16 ({coding_label(STAGE_A_DIR / '16x4', 16)})"),
    ]:
        spa_vals = [by_key.get(("16x4", "estimated", d, "SPA"), {}).get(cls_field) for d in detectors]
        first_row = True
        for kcode, klabel in knobs:
            vals = [by_key.get(("16x4", "estimated", d, kcode), {}).get(cls_field) for d in detectors]
            if all(v is None for v in vals):
                continue
            finite_v = [v for v in vals if v is not None]
            best = min(finite_v) if finite_v else None
            cells = " & ".join(fmt_db(v, best) for v in vals)
            diffs = [v - sv for v, sv in zip(vals, spa_vals) if v is not None and sv is not None]
            d_str = "$0.00$" if kcode == "SPA" else (fmt_db(float(np.mean(diffs)), signed=True) if diffs else "---")
            mlbl = cls_lbl if first_row else ""
            first_row = False
            tlines.append(f"    {mlbl} & {klabel} & {cells} & {d_str} \\\\")
        tlines.append(r"\midrule")
    if tlines[-1] == r"\midrule":
        tlines.pop()
    tlines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_stageA_decoder.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # Build dedicated 2-panel SPA vs. Min-Sum figure (`fig_ldpc_spa_vs_minsum`)
    spa_c0 = load_curve_folder(STAGE_A_DIR / "16x4", "estimated_dspa", mcs=10)
    def_c0 = load_curve_folder(PHASE1_NEW_DIR / "curves_16x4", "estimated", mcs=10)
    spa_c2 = load_curve_folder(STAGE_A_DIR / "16x4", "estimated_dspa", mcs=16)
    def_c2 = load_curve_folder(PHASE1_NEW_DIR / "curves_16x4", "estimated", mcs=16)
    if spa_c2 and def_c2:
        fig_d, (axd1, axd2) = plt.subplots(1, 2, figsize=(11.4, 4.15))
        style_grid(axd1)
        for det in ["FlexCore", "EP", "LMMSE"]:
            col, _, mk = STYLES[det]
            rule_curves = [
                (spa_c2, "-", col, 1.85, f"{det} (SPA)"),
                (def_c2, "--", col, 1.55, None),
                (ms10_c2, ":", "white", 1.55, None),
            ]
            for cdict, ls, mfc, lw_v, lbl in rule_curves:
                pts = [(s, b) for s, b in cdict.get(det, []) if -0.5 <= s <= 7.2]
                if not pts:
                    continue
                sx = np.array([p[0] for p in pts])
                sy = np.array([p[1] for p in pts], dtype=float)
                sy = np.where(sy > 0.0, sy, np.nan)
                if np.all(np.isnan(sy)):
                    continue
                axd1.semilogy(
                    sx, sy, linestyle=ls, marker=mk, color=col, lw=lw_v, ms=5.4,
                    markerfacecolor=mfc, markeredgecolor=col if mfc == "white" else "white",
                    markeredgewidth=1.15 if mfc == "white" else 0.4,
                    label=det if ls == "-" else None,
                )
        axd1.plot([], [], color="#333333", ls="-", marker="o", ms=4.8, label="Solid: Exact SPA")
        axd1.plot([], [], color="#333333", ls="--", marker="o", ms=4.8, label="Dashed: NMS 0.75")
        axd1.plot([], [], color="#333333", ls=":", marker="o", mfc="white", mew=1.15, ms=4.8,
                  label="Dotted: Pure MS (1.0)")
        axd1.axhline(0.10, color="#444444", ls=":", lw=1.0)
        axd1.set_xlim(0.0, 7.1)
        axd1.set_ylim(8e-4, 1.15)
        axd1.set_xlabel("Per-RE Unit-Symbol SNR [dB]")
        axd1.set_ylabel("Coded Block Error Rate (BLER)")
        axd1.set_title(r"(a) $16\times 4$ CDL-C (MCS 16, " + coding_label(STAGE_A_DIR / '16x4', 16).split(",")[0] + "): SPA vs. NMS 0.75 vs. Pure MS")
        axd1.legend(loc="lower left", ncol=2, fontsize=7.8)

        style_grid(axd2)
        rule_order = [
            ("NMS0.625", "NMS\n0.625"),
            ("default", "NMS\n0.75"),
            ("OMS0.5", "OMS\n0.5"),
            ("NMS0.875", "NMS\n0.875"),
            ("MS1.0", "Pure MS\n(1.0)"),
        ]
        rx = np.arange(len(rule_order))
        mcs_styles = [
            ("class0_db", f"Low-Rate MCS 10 ({coding_label(STAGE_A_DIR / '16x4', 10)})", "#005f99", "-", "D"),
            ("class1_db", f"Mid-Rate MCS 13 ({coding_label(STAGE_A_DIR / '16x4', 13)})", "#1b8a3d", "-.", "s"),
            ("class2_db", f"High-Rate MCS 16 ({coding_label(STAGE_A_DIR / '16x4', 16)})", "#c92a2a", "--", "o"),
        ]
        axd2.axhline(0.0, color="#222222", ls=":", lw=1.1, label="Exact SPA Baseline (0 dB)")
        for cfield, clbl, ccol, cls_s, cmk in mcs_styles:
            means, mins, maxs = [], [], []
            for rcode, _ in rule_order:
                ds = []
                for d in detectors:
                    v = by_key.get(("16x4", "estimated", d, rcode), {}).get(cfield)
                    sv = by_key.get(("16x4", "estimated", d, "SPA"), {}).get(cfield)
                    if v is not None and sv is not None:
                        ds.append(v - sv)
                if ds:
                    means.append(float(np.mean(ds)))
                    mins.append(float(np.min(ds)))
                    maxs.append(float(np.max(ds)))
                else:
                    means.append(np.nan)
                    mins.append(np.nan)
                    maxs.append(np.nan)
            means_a = np.array(means)
            axd2.plot(rx, means_a, color=ccol, ls=cls_s, marker=cmk, lw=1.85, ms=5.8,
                      markeredgecolor="white", markeredgewidth=0.45, label=clbl, zorder=4)
            axd2.fill_between(rx, mins, maxs, color=ccol, alpha=0.11, zorder=2)
        axd2.set_xticks(rx)
        axd2.set_xticklabels([rl for _, rl in rule_order], fontsize=8.5)
        axd2.set_ylabel(r"SNR Penalty vs. Exact SPA $\Delta_{\mathrm{SPA}}$ [dB] (Shaded: 7-Det. Min–Max)")
        axd2.set_xlabel(r"LDPC Check-Node Rule (10 Layered Sweeps, $16\times 4$ CDL-C)")
        axd2.set_title(r"(b) Simulated Min-Sum Penalty Relative to Exact SPA")
        axd2.legend(loc="upper left", fontsize=7.9)
        fig_d.tight_layout()
        save_fig(fig_d, "fig_ldpc_spa_vs_minsum")
        audit["ldpc_spa_vs_minsum_plotted"] = True

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.55), sharey=False)
    cases = [
        ("16x4", r"(a) CDL-C $16 \times 4$ ($25\%$ load)"),
        ("16x8", r"(b) CDL-C $16 \times 8$ ($50\%$ load)"),
        ("64x16", r"(c) CDL-C $64 \times 16$ ($25\%$ load)"),
    ]
    knob_series = [
        ("FlexCore", [("P16", 16), ("P32", 32), ("default", 64), ("P128", 128)]),
        ("K-best", [("K4", 4), ("K8", 8), ("default", 16), ("K32", 32)]),
        ("LFSD", [("default", 16), ("p2", 256)]),
        ("STS-SD", [("B32", 32), ("B64", 64), ("default", 128), ("B256", 256)]),
    ]
    for ax, (ckey, ctitle) in zip(axes, cases):
        style_grid(ax)
        for ref_det, ref_lbl in [("LMMSE", "LMMSE (Cholesky)"), ("EP", "EP ($I=6$)"), ("SUMIS", "SUMIS ($n_s=3$)")]:
            v = by_key.get((ckey, "estimated", ref_det, "default"), {}).get("class2_db")
            if v is not None:
                col, ls, _ = STYLES[ref_det]
                ax.axhline(v, color=col, linestyle=ls, lw=1.35, alpha=0.85, label=ref_lbl, zorder=2)
        for det, kpts in knob_series:
            xs, ys = [], []
            for kname, budget in kpts:
                v = by_key.get((ckey, "estimated", det, kname), {}).get("class2_db")
                if v is not None:
                    xs.append(budget)
                    ys.append(v)
            if xs:
                col, ls, mk = STYLES[det]
                ax.semilogx(xs, ys, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5.8,
                            markeredgecolor="white", markeredgewidth=0.45, label=det, base=2, zorder=4)
        ax.set_title(ctitle)
        ax.set_xlabel(r"Candidate / Node Budget ($P,\, K,\, |\mathcal{Q}|^{L_f},\, B$)")
        ax.set_xticks([4, 8, 16, 32, 64, 128, 256])
        ax.set_xticklabels(["4", "8", "16", "32", "64", "128", "256"])
    axes[0].set_ylabel(r"Required SNR @ $10\%$ BLER, MCS 16 [dB]")

    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.09),
               frameon=True, columnspacing=1.1, handletextpad=0.5)
    fig.tight_layout()
    save_fig(fig, "fig_stageA_pareto")
    audit["stageA_rows"] = len(rows)


# -----------------------------------------------------------------------------
# 2. Stage B Jacobian vs. 8-entry max* LUT Figure & Table
# -----------------------------------------------------------------------------
def build_stageB(audit: dict) -> None:
    """Stage B outputs: table ``tab_stageB_jacobian`` and figure ``fig_stageB_jacobian``.

    (a) Exact log-sum-exp gain over max-log per array and load. (b) 8-entry
    max* LUT gain against the exact gain. The audit records the largest
    LUT-to-exact difference and the mean gain per U.
    """
    mrows = load_json_safe(STAGE_B_DIR / "matrix" / "matrix_crossings.json") or []
    if not mrows:
        return

    lut_diffs = []
    gains_by_u: dict[int, list[float]] = defaultdict(list)
    exact_pts, lut_pts = [], []
    for r in mrows:
        u = int(r["U"])
        for k, v in r.items():
            if k.startswith("mcs") and isinstance(v, dict):
                jg = v.get("lse_gain_db")
                tg = v.get("lut_gain_db")
                if jg is not None:
                    gains_by_u[u].append(float(jg))
                if jg is not None and tg is not None:
                    lut_diffs.append(abs(float(jg) - float(tg)))
                    exact_pts.append(float(jg))
                    lut_pts.append(float(tg))

    audit["stageB_matrix_rows"] = len(mrows)
    audit["stageB_evaluated_pairs"] = len(exact_pts)
    audit["stageB_max_lut_vs_exact_db"] = round(max(lut_diffs), 3) if lut_diffs else None
    audit["stageB_mean_gain_by_U"] = {
        str(u): round(float(np.mean(vs)), 3) for u, vs in sorted(gains_by_u.items())
    }

    tlines = [
        r"\begin{tabular}{lllcrrrrrr}",
        r"\toprule",
        r"Channel & $M\times U$ & Mod. & Detector & \multicolumn{3}{c}{Low-Rate MCS [dB]} & \multicolumn{3}{c}{High-Rate MCS [dB]} \\",
        r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r" &  &  &  & Max-Log & $\Delta_{\mathrm{LSE}}$ & $\Delta_{\mathrm{LUT}}$ & Max-Log & $\Delta_{\mathrm{LSE}}$ & $\Delta_{\mathrm{LUT}}$ \\",
        r"\midrule",
    ]
    by_cfg = {(r["channel"], r["M"], r["U"], r["qm"], r["detector"]): r for r in mrows}
    sel_cfgs = [
        ("cdl_c", 4, 3, 4, "16Q", 10, 16),
        ("cdl_c", 16, 8, 4, "16Q", 10, 16),
        ("cdl_c", 64, 16, 4, "16Q", 10, 16),
        ("cdl_c", 64, 16, 6, "64Q", 17, 23),
        ("cdl_c", 256, 24, 4, "16Q", 10, 16),
        ("cdl_c", 256, 24, 6, "64Q", 17, 23),
        ("uma_nlos", 4, 3, 4, "16Q", 10, 16),
        ("uma_nlos", 16, 8, 4, "16Q", 10, 13),
        ("uma_nlos", 256, 24, 4, "16Q", 10, 16),
    ]
    for ch, M, U, qm, qdisp, m_lo, m_hi in sel_cfgs:
        ch_disp = "CDL-C" if ch == "cdl_c" else "UMa"
        for idx, det in enumerate(["LFSD", "K-best", "FlexCore"]):
            r = by_cfg.get((ch, M, U, qm, det))
            if not r:
                continue
            def cell_triplet(m_idx: int) -> str:
                """Table cells for one MCS class: max-log SNR, log-sum-exp gain and LUT gain."""
                sub = r.get(f"mcs{m_idx}") or {}
                ml = sub.get("maxlog")
                jg = sub.get("lse_gain_db")
                tg = sub.get("lut_gain_db")
                s_ml = "---" if ml is None else fmt_db(ml)
                s_jg = "---" if jg is None else fmt_db(jg, signed=True)
                s_tg = "---" if tg is None else fmt_db(tg, signed=True)
                return f"{s_ml} & {s_jg} & {s_tg}"
            h0 = ch_disp if idx == 0 else ""
            h1 = rf"${M}\times {U}$" if idx == 0 else ""
            h2 = qdisp if idx == 0 else ""
            tlines.append(f"    {h0} & {h1} & {h2} & \\texttt{{{det}}} & {cell_triplet(m_lo)} & {cell_triplet(m_hi)} \\\\")
        tlines.append(r"\midrule")
    if tlines[-1] == r"\midrule":
        tlines.pop()
    tlines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_stageB_jacobian.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.75))
    style_grid(ax1)
    style_grid(ax2)
    configs_order = [(4, 3), (16, 8), (64, 16), (256, 24)]
    x_pos = np.arange(len(configs_order))
    for det in ("LFSD", "FlexCore", "K-best"):
        col, _, mk = STYLES[det]
        ys_cdl = [(by_cfg.get(("cdl_c", M, U, 4, det), {}).get("mcs10") or {}).get("lse_gain_db", np.nan)
                  for M, U in configs_order]
        ys_uma = [(by_cfg.get(("uma_nlos", M, U, 4, det), {}).get("mcs10") or {}).get("lse_gain_db", np.nan)
                  for M, U in configs_order]
        ax1.plot(x_pos, ys_cdl, linestyle="-", marker=mk, color=col, lw=1.8, ms=6.0,
                 markeredgecolor="white", markeredgewidth=0.45, label=f"{det} (CDL-C)")
        ax1.plot(x_pos, ys_uma, linestyle="--", marker=mk, color=col, lw=1.35, ms=5.2,
                 markerfacecolor="white", markeredgewidth=1.2, alpha=0.88, label=f"{det} (UMa)")
    ax1.axhline(0.0, color="#555555", lw=0.9, ls=":")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([rf"${M}\times {U}$" for M, U in configs_order])
    ax1.set_ylabel("Jacobian Gain over Max-Log [dB]")
    ax1.set_xlabel(r"Array & User Scale ($M \times U$, 16-QAM MCS 10)")
    ax1.set_title("(a) List-Marginalization Gain vs. Array Dimension")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.9)

    lim_lo, lim_hi = -0.10, 0.52
    ax2.fill_between([lim_lo, lim_hi], [lim_lo - 0.04, lim_hi - 0.04],
                     [lim_lo + 0.04, lim_hi + 0.04], color="#99b8d9", alpha=0.25, label=r"$\pm 0.04$ dB max envelope")
    ax2.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1.15, label=r"Exact parity ($y = x$)")
    ax2.scatter(exact_pts, lut_pts, s=30, alpha=0.84, color="#005f99", edgecolors="white", linewidth=0.35,
                label=rf"Evaluated $(M,U,Q_m)$ pairs ($N={len(exact_pts)}$)", zorder=4)
    ax2.set_xlim(lim_lo, lim_hi)
    ax2.set_ylim(lim_lo, lim_hi)
    ax2.set_xlabel("Exact Log-Sum-Exp Gain [dB]")
    ax2.set_ylabel(r"8-Entry $\mathrm{max}^*$ LUT Gain [dB]")
    ax2.set_title(r"(b) 8-Entry $\mathrm{max}^*$ LUT vs. Exact Jacobian Log")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig_stageB_jacobian")


# -----------------------------------------------------------------------------
# 3. Stage C Main Scaling Matrix Figures & Tables
# -----------------------------------------------------------------------------
def build_stageC(audit: dict) -> None:
    """Stage C outputs: tables ``tab_stageC_cdlc`` and ``tab_stageC_uma``, and
    figures ``fig_stageC_waterfalls`` and ``fig_stageC_scaling_gain``.

    The tables give the required SNR of each detector and MCS class (best
    in bold; no-crossing cells show the lowest BLER and its SNR). The
    waterfalls show six representative regimes; the scaling figure shows
    each detector's gain over LMMSE from M = 4 to 256. Large-U SUMIS rows
    come from the additions campaign.
    """
    crows = load_json_safe(STAGE_C_DIR / "stageC_crossings.json") or []
    add_rows = load_json_safe(ADD_DIR / "additions_crossings.json") or []
    if not crows:
        return
    by_key = {(r["channel"], r["M"], r["U"], r["qm"], r["detector"]): r for r in crows}
    for r in add_rows:
        if r["detector"] == "SUMIS":
            by_key[(r["channel"], r["M"], r["U"], r["qm"], "SUMIS")] = r

    detectors = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
    for ch, ch_title, fname in [
        ("cdl_c", "CDL-C NLOS", "tab_stageC_cdlc.tex"),
        ("uma_nlos", "UMa NLOS", "tab_stageC_uma.tex"),
    ]:
        qms_present = sorted({r["qm"] for r in crows if r["channel"] == ch})
        mcs_Mid = {2: 6, 4: 13, 6: 20, 8: 23}
        q_names = {2: "QPSK", 4: "16Q", 6: "64Q", 8: "256Q"}
        tlines = [
            r"\begin{tabular}{lcrrrrrrr}",
            r"\toprule",
            rf"$M\times U$ ({ch_title}) & Mod.\ (MCS) & \texttt{{LMMSE}} & \texttt{{EP}} & \texttt{{SUMIS}} & \texttt{{LFSD}} & \texttt{{K-best}} & \texttt{{FlexCore}} & \texttt{{STS-SD}} \\",
            r"\midrule",
        ]
        loads = [(4, 2), (4, 3), (4, 4), (16, 4), (16, 8), (16, 16),
                 (64, 8), (64, 16), (64, 24), (256, 12), (256, 24), (256, 48)]
        for M, U in loads:
            first_in_mu = True
            for qm in qms_present:
                if not any((ch, M, U, qm, d) in by_key for d in detectors):
                    continue  # skip high-load 256-QAM / trimmed UMa configurations not in scope
                mcs = mcs_Mid[qm]
                vals, cells = [], []
                for d in detectors:
                    r = by_key.get((ch, M, U, qm, d), {})
                    vals.append(r.get(f"mcs{mcs}_db"))
                finite_v = [v for v in vals if v is not None]
                best = min(finite_v) if finite_v else None
                for d, v in zip(detectors, vals):
                    r = by_key.get((ch, M, U, qm, d), {})
                    lowest = r.get(f"mcs{mcs}_lowest_bler")
                    if "status" in r and v is None:
                        cells.append(r"\textit{n/e}")
                    elif v is None and lowest is not None and lowest > 0:
                        cells.append(rf"\textit{{{100 * lowest:.1f}\%@{_snr_tag(r[f'mcs{mcs}_lowest_snr'])}}}")
                    else:
                        cells.append(fmt_db(v, best, low_bler=lowest))
                head = rf"${M}\times {U}$" if first_in_mu else ""
                first_in_mu = False
                tlines.append(f"    {head} & {q_names[qm]} ({mcs}) & " + " & ".join(cells) + r" \\")
            tlines.append(r"\midrule")
        if tlines[-1] == r"\midrule":
            tlines.pop()
        tlines.extend([r"\bottomrule", r"\end{tabular}"])
        (TAB_DIR / fname).write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # 6-panel floor-free BLER waterfall figure across representative regimes
    panels = [
        (STAGE_C_DIR, "cdl_c", 4, 3, 4, 13, r"(a) CDL-C $4\times 3$, 16-QAM (MCS 13)", (6, 22)),
        (STAGE_C_DIR, "cdl_c", 16, 8, 4, 13, r"(b) CDL-C $16\times 8$, 16-QAM (MCS 13)", (2, 19)),
        (STAGE_C_DIR, "cdl_c", 16, 16, 2, 6, r"(c) CDL-C $16\times 16$ Full Load, QPSK (MCS 6)", (4, 52)),
        (STAGE_C_DIR, "cdl_c", 64, 16, 6, 20, r"(d) CDL-C $64\times 16$, 64-QAM (MCS 20)", (2, 14)),
        (STAGE_C_DIR, "cdl_c", 256, 24, 6, 20, r"(e) CDL-C $256\times 24$, 64-QAM (MCS 20)", (-9.5, 0.8)),
        (STAGE_D_DIR, "cdl_d", 16, 8, 4, 13, r"(f) CDL-D LOS $16\times 8$, 16-QAM (MCS 13)", (6, 25)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.4), sharey=True)
    for idx, (ax, (src_root, ch, M, U, qm, mcs, title, xlims)) in enumerate(zip(axes.flat, panels)):
        style_grid(ax)
        curves = load_merged_bler_curves(src_root / ch / f"{M}x{U}_q{qm}")
        for sub, extra_dets in [("sumis_largeU", ["SUMIS"]), ("iter_t3", ["OAMP"])]:
            extra = load_merged_bler_curves(ADD_DIR / sub / ch / f"{M}x{U}_q{qm}")
            for ed in extra_dets:
                if ed in extra:
                    curves["SVD-OAMP" if ed == "OAMP" else ed] = extra[ed]

        for det in ["Exact APP", "FlexCore", "K-best", "LFSD", "SUMIS", "EP", "SVD-OAMP", "STS-SD", "LMMSE"]:
            pts = [(s, b) for s, b in curves.get(det, {}).get(mcs, []) if xlims[0] - 0.5 <= s <= xlims[1] + 0.5]
            if not pts:
                continue
            s = np.array([p[0] for p in pts])
            y = np.array([p[1] for p in pts], dtype=float)
            y = np.where(y > 0.0, y, np.nan)
            if np.all(np.isnan(y)):
                continue
            col, ls, mk = STYLES.get(det, ("black", "-", "o"))
            ax.semilogy(s, y, linestyle=ls, marker=mk, color=col, lw=1.65, ms=4.9,
                        markeredgecolor="white", markeredgewidth=0.4, label=det)
        ax.axhline(0.10, color="#444444", ls=":", lw=1.0)
        ax.set_xlim(*xlims)
        ax.set_ylim(8e-4, 1.15)
        ax.set_title(title, fontsize=9.8)
    for ax in axes[1, :]:
        ax.set_xlabel("Per-RE Unit-Symbol SNR [dB]")
    axes[0, 0].set_ylabel("Coded Block Error Rate (BLER)")
    axes[1, 0].set_ylabel("Coded Block Error Rate (BLER)")

    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9.0,
               bbox_to_anchor=(0.5, 1.08), frameon=True, columnspacing=1.15)
    fig.tight_layout()
    save_fig(fig, "fig_stageC_waterfalls")

    # Scaling gain over LMMSE figure across M = 4 .. 256
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), sharey=True)
    mid_cfgs = [(4, 3), (16, 8), (64, 16), (256, 24)]
    x_idx = np.arange(len(mid_cfgs))
    for ax, (qm, mcs, qlabel) in [
        (ax1, (4, 16, r"(a) CDL-C Middle Loads: 16-QAM, MCS 16 ($r = 0.643$)")),
        (ax2, (6, 23, r"(b) CDL-C Middle Loads: 64-QAM, MCS 23 ($r = 0.754$)")),
    ]:
        style_grid(ax)
        ax.axhline(0.0, color="#5c6770", ls="--", lw=1.2, label="Exact LMMSE baseline")
        for det in ["FlexCore", "K-best", "LFSD", "SUMIS", "EP", "STS-SD"]:
            gains = []
            for M, U in mid_cfgs:
                lmmse_v = by_key.get(("cdl_c", M, U, qm, "LMMSE"), {}).get(f"mcs{mcs}_db")
                det_v = by_key.get(("cdl_c", M, U, qm, det), {}).get(f"mcs{mcs}_db")
                gains.append((lmmse_v - det_v) if (lmmse_v is not None and det_v is not None) else np.nan)
            if not np.all(np.isnan(gains)):
                col, ls, mk = STYLES[det]
                ax.plot(x_idx, gains, linestyle=ls, marker=mk, color=col, lw=1.85, ms=6.2,
                        markeredgecolor="white", markeredgewidth=0.45, label=det)
        ax.set_xticks(x_idx)
        ax.set_xticklabels([rf"${M}\times {U}$" + f"\n($\\beta={U/M:.2f}$)" for M, U in mid_cfgs])
        ax.set_title(qlabel)
        ax.set_xlabel(r"Antenna Array & Active UEs ($M \times U$)")
    ax1.set_ylabel("SNR Gain over Cholesky LMMSE [dB]")
    ax1.legend(loc="upper right", ncol=2, fontsize=8.2)
    fig.tight_layout()
    save_fig(fig, "fig_stageC_scaling_gain")
    audit["stageC_rows"] = len(crows)


# -----------------------------------------------------------------------------
# 4. Stage D Channel Sensitivity (4x3..256x24) + Diagnostic & i.i.d.-Knee Tables
# -----------------------------------------------------------------------------
def build_stageD_and_additions(audit: dict) -> None:
    """Stage D, i.i.d. and additions outputs.

    Writes table ``tab_stageD_channels`` and figure ``fig_stageD_channels``
    (required SNR across CDL-A, CDL-C and CDL-D), table ``tab_iid_knee``
    (resolved i.i.d. Rayleigh against paired CDL-C), figure
    ``fig_correlation_breakdown`` (i.i.d. against CDL-C waterfalls and the
    CG/GS iteration sweep) and table ``tab_additions_summary`` (diagnostic
    rows, then the 1,000-slot paired additions rows when available).
    """
    drows = load_json_safe(STAGE_D_DIR / "stageD_crossings.json") or []
    audit["stageD_rows_available"] = len(drows)
    crows = load_json_safe(STAGE_C_DIR / "stageC_crossings.json") or []
    arows_all = load_json_safe(ADD_DIR / "additions_crossings.json") or []
    by_c = {(r["channel"], r["M"], r["U"], r["qm"], r["detector"]): r for r in crows}
    for r in arows_all:
        if r["detector"] == "SUMIS":
            by_c[(r["channel"], r["M"], r["U"], r["qm"], "SUMIS")] = r
    by_d = {(r["channel"], r["M"], r["U"], r["qm"], r["detector"]): r for r in drows}

    if drows:
        dets = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
        tlines = [
            r"\begin{tabular}{llcrrrrrrr}",
            r"\toprule",
            r"$M\times U$ & Channel Profile & Mod.\ (MCS) & \texttt{LMMSE} & \texttt{EP} & \texttt{SUMIS} & \texttt{LFSD} & \texttt{K-best} & \texttt{FlexCore} & \texttt{STS-SD} \\",
            r"\midrule",
        ]
        table_blocks = [
            (4, 3, 4, 13, "16Q (13)"),
            (16, 8, 4, 13, "16Q (13)"),
            (16, 8, 6, 20, "64Q (20)"),
            (64, 16, 6, 20, "64Q (20)"),
            (256, 24, 4, 13, "16Q (13)"),
            (256, 24, 6, 20, "64Q (20)"),
        ]
        for M, U, qm, mcs, mlabel in table_blocks:
            for idx, (ch, clabel, src) in enumerate([
                ("cdl_a", "CDL-A (Rich NLOS)", by_d),
                ("cdl_c", "CDL-C (Urban NLOS)", by_c),
                ("cdl_d", "CDL-D (Rician LOS)", by_d),
            ]):
                vals = [src.get((ch, M, U, qm, d), {}).get(f"mcs{mcs}_db") for d in dets]
                finite_v = [v for v in vals if v is not None]
                best = min(finite_v) if finite_v else None
                cells = []
                for d, v in zip(dets, vals):
                    rec = src.get((ch, M, U, qm, d), {})
                    if not rec or ("status" in rec and v is None):
                        cells.append(r"\textit{n/e}")
                    else:
                        cells.append(fmt_db(v, best, floor=bool(rec.get(f"mcs{mcs}_floor")),
                                            low_bler=rec.get(f"mcs{mcs}_lowest_bler")))
                head = rf"${M}\times {U}$" if idx == 0 else ""
                mcol = mlabel if idx == 0 else ""
                tlines.append(f"    {head} & {clabel} & {mcol} & " + " & ".join(cells) + r" \\")
            tlines.append(r"\midrule")
        if tlines[-1] == r"\midrule":
            tlines.pop()
        tlines.extend([r"\bottomrule", r"\end{tabular}"])
        (TAB_DIR / "tab_stageD_channels.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

        # 4-panel (2x2) continuous Stage D figure across CDL-A -> CDL-C -> CDL-D (4x3, 16x8, 64x16, 256x24)
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4), sharey=False)
        ch_order = [
            ("cdl_a", "CDL-A\n(23-cl. NLOS)", by_d),
            ("cdl_c", "CDL-C\n(Urban NLOS)", by_c),
            ("cdl_d", "CDL-D\n($K_{\\mathrm{Rice}}=9.0$ dB)", by_d),
        ]
        x_ch = np.arange(len(ch_order))
        panel_specs = [
            (axes[0, 0], 4, 3, 4, 13, r"(a) $4\times 3$, 16-QAM (MCS 13)"),
            (axes[0, 1], 16, 8, 4, 13, r"(b) $16\times 8$, 16-QAM (MCS 13)"),
            (axes[1, 0], 64, 16, 6, 20, r"(c) $64\times 16$, 64-QAM (MCS 20)"),
            (axes[1, 1], 256, 24, 6, 20, r"(d) $256\times 24$, 64-QAM (MCS 20)"),
        ]
        for ax, M, U, qm, mcs, ptitle in panel_specs:
            style_grid(ax)
            for det in ["FlexCore", "LFSD", "K-best", "SUMIS", "EP", "STS-SD", "LMMSE"]:
                ys = [src.get((ch, M, U, qm, det), {}).get(f"mcs{mcs}_db", np.nan)
                      for ch, _, src in ch_order]
                ys = [np.nan if v is None else v for v in ys]
                if not np.all(np.isnan(ys)):
                    col, ls, mk = STYLES[det]
                    ax.plot(x_ch, ys, linestyle=ls, marker=mk, color=col, lw=1.85, ms=5.8,
                            markeredgecolor="white", markeredgewidth=0.45, label=det)
            ax.set_xticks(x_ch)
            ax.set_xticklabels([lbl for _, lbl, _ in ch_order])
            ax.set_title(ptitle)
        for ax in axes[1, :]:
            ax.set_xlabel("3GPP TR 38.901 Multipath Profile")
        for ax in axes[:, 0]:
            ax.set_ylabel(r"Required SNR @ $10\%$ BLER [dB]")

        handles, labels = [], []
        for ax in axes.flat:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
        fig.legend(handles, labels, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.05),
                   frameon=True, columnspacing=1.15)
        fig.tight_layout()
        save_fig(fig, "fig_stageD_channels")

    # Build resolved 1,000-slot i.i.d. Rayleigh vs. paired CDL-C table `tab_iid_knee.tex`
    iid_rows = load_json_safe(IID_KNEE_DIR / "iid_knee_crossings.json") or []
    if iid_rows and arows_all:
        audit["iid_knee_rows"] = len(iid_rows)
        iid_by = {(r["M"], r["U"], r["qm"], r["detector"]): r for r in iid_rows}
        cdl_by = {(r["M"], r["U"], r["qm"], r["detector"]): r for r in arows_all if r["channel"] == "cdl_c"}
        dets_iid = [
            ("LMMSE", "LMMSE", r"\texttt{LMMSE}"),
            ("EP", "EP", r"\texttt{EP}"),
            ("OAMP", "OAMP", r"\texttt{SVD-OAMP}"),
            ("AMP", "AMP", r"\texttt{AMP}"),
            ("CG-LMMSE", "CG-LMMSE (T=3)", r"\texttt{CG ($T=3$)}"),
            ("GS-LMMSE", "GS-LMMSE (T=3)", r"\texttt{GS ($T=3$)}"),
        ]
        itlines = [
            r"\begin{tabular}{@{}llrrrrrr@{}}",
            r"\toprule",
            r" & & \multicolumn{3}{c}{i.i.d.\ Rayleigh ($1{,}000$ sl.)} & \multicolumn{3}{c}{\texttt{CDL-C} ($1{,}000$ sl.\ paired)} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"Modulation & Detector & Low MCS & Mid MCS & High MCS & Low MCS & Mid MCS & High MCS \\",
            r"\midrule",
        ]
        for qm_i, qlabel_i, mcs_t in [
            (4, "16-QAM", [10, 13, 16]),
            (6, "64-QAM", [17, 20, 23]),
        ]:
            best_iid = {}
            best_cdl = {}
            for mcs in mcs_t:
                vi = [iid_by.get((64, 16, qm_i, ki), {}).get(f"mcs{mcs}_db") for ki, _, _ in dets_iid]
                vc = [cdl_by.get((64, 16, qm_i, kc), {}).get(f"mcs{mcs}_db") for _, kc, _ in dets_iid]
                best_iid[mcs] = min((v for v in vi if v is not None), default=None)
                best_cdl[mcs] = min((v for v in vc if v is not None), default=None)
            for idx, (ki, kc, dlbl) in enumerate(dets_iid):
                ri = iid_by.get((64, 16, qm_i, ki), {})
                rc = cdl_by.get((64, 16, qm_i, kc), {})
                cells_i = [fmt_db(ri.get(f"mcs{m}_db"), best_iid[m], decimals=1) for m in mcs_t]
                cells_c = []
                for m in mcs_t:
                    vc_m = rc.get(f"mcs{m}_db")
                    if vc_m is not None:
                        cells_c.append(fmt_db(vc_m, best_cdl[m], decimals=1))
                    else:
                        lb = rc.get(f"mcs{m}_lowest_bler")
                        if lb is not None:
                            pct = 100.0 * float(lb)
                            pstr = f"{pct:.2f}\\%" if pct >= 99.5 else f"{pct:.0f}\\%"
                            cells_c.append(rf"\textit{{({pstr})}}")
                        else:
                            cells_c.append("---")
                h0 = qlabel_i if idx == 0 else ""
                itlines.append(f"{h0} & {dlbl} & " + " & ".join(cells_i + cells_c) + r" \\")
            itlines.append(r"\midrule")
        if itlines[-1] == r"\midrule":
            itlines.pop()
        itlines.extend([r"\bottomrule", r"\end{tabular}"])
        (TAB_DIR / "tab_iid_knee.tex").write_text("\n".join(itlines) + "\n", encoding="utf-8")

    # Build 3-panel Correlation Breakdown Figure + Summary Table from diagnostic_sweeps/
    if DIAG_SWEEP_DIR.exists() and any(DIAG_SWEEP_DIR.glob("*.json")):
        def load_diag_series(prefix: str, det_map: dict[str, str], mcs: int = 13) -> dict[str, list[tuple[float, float]]]:
            """{display name: [(snr, BLER)]} of one MCS class from the diagnostic sweep files ``<prefix>_*dB.json``."""
            pts_by_d: dict[str, dict[float, float]] = defaultdict(dict)
            for p in sorted(DIAG_SWEEP_DIR.glob(f"{prefix}_*dB.json")):
                doc = load_json_safe(p)
                if not doc:
                    continue
                snr = float(doc["unit_symbol_noise_snr_db"])
                slots = int(doc["frames"])
                for m in doc["methods"]:
                    disp = det_map.get(m["name"])
                    if not disp:
                        continue
                    fail = sum(int(u["failed_blocks"]) for u in m["per_user"] if int(u["mcs"]) == mcs)
                    cnt = sum(slots for u in m["per_user"] if int(u["mcs"]) == mcs)
                    if cnt > 0:
                        pts_by_d[disp][snr] = fail / cnt
            return {d: sorted(kv.items()) for d, kv in pts_by_d.items()}

        map_t3 = {
            "LMMSE": "LMMSE",
            "CG-LMMSE": "CG-LMMSE (T=3)",
            "GS-LMMSE": "GS-LMMSE (T=3)",
            "EP": "EP",
            "OAMP": "SVD-OAMP",
            "AMP": "AMP",
            "SUMIS": "SUMIS",
        }
        map_t8 = {"CG-LMMSE": "CG-LMMSE (T=8)", "GS-LMMSE": "GS-LMMSE (T=8)"}
        iid_curves = load_diag_series("iid_64x16_t3", map_t3, mcs=13)
        cdl_curves = load_diag_series("cdl_c_64x16_t3", map_t3, mcs=13)
        cdl_curves.update(load_diag_series("cdl_c_64x16_t8", map_t8, mcs=13))

        fig = plt.figure(figsize=(9.0, 6.3))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.95], hspace=0.42, wspace=0.20)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
        ax3 = fig.add_subplot(gs[1, :])
        for ax, cdict, title, xlims in [
            (ax1, iid_curves, r"(a) $64\times 16$ i.i.d. Rayleigh, 16Q (MCS 13)", (-10.3, -6.6)),
            (ax2, cdl_curves, r"(b) $64\times 16$ 3GPP CDL-C, 16Q (MCS 13)", (-3.3, 4.3)),
        ]:
            style_grid(ax)
            for det in ["SUMIS", "EP", "SVD-OAMP", "LMMSE", "CG-LMMSE (T=8)", "CG-LMMSE (T=3)", "GS-LMMSE (T=3)", "AMP"]:
                pts = [(s, b) for s, b in cdict.get(det, []) if xlims[0] - 0.5 <= s <= xlims[1] + 0.5]
                if not pts:
                    continue
                s = np.array([p[0] for p in pts])
                y = np.array([p[1] for p in pts], dtype=float)
                y = np.where(y > 0.0, y, np.nan)
                if np.all(np.isnan(y)):
                    continue
                col, ls, mk = STYLES[det]
                ax.semilogy(s, y, linestyle=ls, marker=mk, color=col, lw=1.7, ms=5.2,
                            markeredgecolor="white", markeredgewidth=0.4, label=det)
            ax.axhline(0.10, color="#444444", ls=":", lw=1.0)
            ax.set_xlim(*xlims)
            ax.set_ylim(2e-3, 1.15)
            ax.set_xlabel("Per-RE Unit-Symbol SNR [dB]")
            ax.set_title(title, fontsize=9.8)
        ax1.set_ylabel("Coded Block Error Rate (BLER)")

        # Panel (c): Krylov / Gauss-Seidel iteration sweep T in {1..12}
        style_grid(ax3)
        t_vals = [1, 2, 3, 4, 6, 8, 12]
        for ch, fstem, snr_lbl, ls_base in [
            ("iid", "krylov_iid_m6", "i.i.d. ($-6$ dB)", "--"),
            ("cdl_c", "krylov_cdl_c", "CDL-C ($+2$ dB)", "-"),
        ]:
            lmmse_ref = None
            cg_y, gs_y = [], []
            for t in t_vals:
                doc = load_json_safe(DIAG_SWEEP_DIR / f"{fstem}_T{t}.json")
                if not doc:
                    cg_y.append(np.nan)
                    gs_y.append(np.nan)
                    continue
                by_m = {m["name"]: m for m in doc["methods"]}
                if t == 1 and "LMMSE" in by_m:
                    lmmse_ref = by_m["LMMSE"]["failed_blocks"] / max(by_m["LMMSE"]["user_blocks"], 1)
                for mname, arr in [("CG-LMMSE", cg_y), ("GS-LMMSE", gs_y)]:
                    if mname in by_m:
                        val = by_m[mname]["failed_blocks"] / max(by_m[mname]["user_blocks"], 1)
                        arr.append(val if val > 0 else np.nan)
                    else:
                        arr.append(np.nan)
            ax3.semilogy(t_vals, cg_y, linestyle=ls_base, marker="^", color="#6c4f1d" if ch == "cdl_c" else "#a67c00",
                         lw=1.75, ms=5.4, label=f"CG-LMMSE, {snr_lbl}")
            ax3.semilogy(t_vals, gs_y, linestyle=ls_base, marker="v", color="#087f5b" if ch == "cdl_c" else "#0b7285",
                         lw=1.55, ms=5.0, label=f"GS-LMMSE, {snr_lbl}")
            if lmmse_ref is not None and lmmse_ref > 0:
                ax3.axhline(lmmse_ref, color="#5c6770" if ch == "cdl_c" else "#868e96", ls=":" if ch == "cdl_c" else "-.",
                            lw=1.15, label=f"Exact LMMSE, {snr_lbl}")
        ax3.set_xticks(t_vals)
        ax3.set_ylim(2e-3, 1.15)
        ax3.set_xlabel(r"Linear Solver Iterations $T$")
        ax3.set_ylabel("Aggregate Coded BLER")
        ax3.set_title("(c) Krylov / GS Convergence vs. $T$", fontsize=9.8)
        ax3.legend(loc="lower left", ncol=2, fontsize=8.8, columnspacing=1.1)

        handles, labels = [], []
        for ax in (ax1, ax2):
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9.0, bbox_to_anchor=(0.5, 1.07),
                   frameon=True, columnspacing=1.15)
        save_fig(fig, "fig_correlation_breakdown")

        # Write diagnostic / paired table `tab_additions_summary.tex`
        # Per F2: 120-slot diagnostic sweeps (`fr1_100`, average SNR, 12 sweeps) are quoted
        # to 0.1 dB (±0.2 dB SE) and labelled explicitly; 1,000-slot paired Additions rows
        # (`mu1_fixture`, received SNR, 10 sweeps) are appended automatically once generated.
        dets_tab = ["LMMSE", "CG-LMMSE (T=3)", "CG-LMMSE (T=8)", "GS-LMMSE (T=3)", "EP", "SVD-OAMP", "AMP", "SUMIS"]
        tlines = [
            r"\begin{tabular}{llcrrrrrrrr}",
            r"\toprule",
            r"Setting / Channel & $M\times U$ & MCS & \texttt{LMMSE} & \texttt{CG-3} & \texttt{CG-8} & \texttt{GS-3} & \texttt{EP} & \texttt{SVD-OAMP} & \texttt{AMP} & \texttt{SUMIS} \\",
            r"\midrule",
        ]

        def fmt_diag_1dp(val: float | None, best_val: float | None = None, *, low_bler: float | None = None, low_snr: float | None = None) -> str:
            """Diagnostic table cell to 0.1 dB (bold within 0.1 dB of the best),
            or empirical lowest BLER@SNR when >10%, or "n/r" when already <10% at lowest SNR.
            """
            if val is None:
                if low_bler is not None and low_bler > 0.10 and low_snr is not None:
                    return rf"\textit{{{100 * low_bler:.1f}\%@{_snr_tag(low_snr)}}}"
                return r"\textit{n/r}"
            rval = 0.0 if abs(round(val, 1)) == 0.0 else val
            s = f"{rval:.1f}"
            if best_val is not None and abs(val - best_val) <= 0.10 + 1e-9:
                return rf"$\mathbf{{{s}}}$"
            return f"${s}$"

        for ch_code, ch_disp, mcs_list in [
            ("iid", "Diag. i.i.d. (120 sl.)", [10, 13, 16]),
            ("cdl_c", "Diag. CDL-C (120 sl.)", [10, 13, 16]),
        ]:
            for idx, mcs in enumerate(mcs_list):
                cm = load_diag_series(f"{ch_code}_64x16_t3", map_t3, mcs=mcs)
                if ch_code == "cdl_c":
                    cm.update(load_diag_series("cdl_c_64x16_t8", map_t8, mcs=mcs))
                vals = [crossing_10pct(cm.get(d, [])) for d in dets_tab]
                finite_v = [v for v in vals if v is not None]
                best = min(finite_v) if finite_v else None
                cells = []
                for d, v in zip(dets_tab, vals):
                    pts = cm.get(d, [])
                    if not pts:
                        cells.append("---")
                    else:
                        s_min, min_b = min(pts, key=lambda sb: (sb[1], sb[0]))
                        cells.append(fmt_diag_1dp(v, best, low_bler=min_b, low_snr=s_min))
                h0 = ch_disp if idx == 0 else ""
                h1 = r"$64\times 16$" if idx == 0 else ""
                tlines.append(f"    {h0} & {h1} & 16Q ({mcs}) & " + " & ".join(cells) + r" \\")
            tlines.append(r"\midrule")

        # Append 1,000-slot Stage-C-paired Additions rows automatically when available
        arows = load_json_safe(ADD_DIR / "additions_crossings.json") or []
        if arows:
            a_by = {(r["channel"], r["M"], r["U"], r["qm"], r["detector"]): r for r in arows}
            q_lbl = {2: "QPSK", 4: "16Q", 6: "64Q"}
            for ch_p, m_p, u_p, qm_p, mcs_p, disp_p in [
                ("cdl_c", 16, 16, 2, [4, 6, 9], "Paired CDL-C (1k sl.)"),
                ("cdl_c", 64, 16, 4, [10, 13, 16], "Paired CDL-C (1k sl.)"),
                ("cdl_c", 64, 16, 6, [17, 20, 23], "Paired CDL-C (1k sl.)"),
                ("cdl_c", 256, 24, 4, [10, 13, 16], "Paired CDL-C (1k sl.)"),
                ("cdl_c", 256, 24, 6, [17, 20, 23], "Paired CDL-C (1k sl.)"),
            ]:
                if not any((ch_p, m_p, u_p, qm_p, "OAMP") == k[:5] or (ch_p, m_p, u_p, qm_p, "CG-LMMSE (T=3)") == k[:5] for k in a_by):
                    continue
                for idx, mcs in enumerate(mcs_p):
                    vals_p = []
                    for d in dets_tab:
                        key_d = "OAMP" if d == "SVD-OAMP" else d
                        rec_d = a_by.get((ch_p, m_p, u_p, qm_p, key_d)) or a_by.get((ch_p, m_p, u_p, qm_p, d))
                        vals_p.append(None if not rec_d else rec_d.get(f"mcs{mcs}_db"))
                    fin_p = [v for v in vals_p if v is not None]
                    best_p = min(fin_p) if fin_p else None
                    cells_p = []
                    for d, v in zip(dets_tab, vals_p):
                        key_d = "OAMP" if d == "SVD-OAMP" else d
                        rec_d = a_by.get((ch_p, m_p, u_p, qm_p, key_d)) or a_by.get((ch_p, m_p, u_p, qm_p, d))
                        if not rec_d:
                            cells_p.append("---")
                        else:
                            lb = rec_d.get(f"mcs{mcs}_lowest_bler")
                            lsnr = rec_d.get(f"mcs{mcs}_lowest_snr")
                            if v is None and lb is not None and lb > 0 and lsnr is not None:
                                cells_p.append(rf"\textit{{{100 * lb:.1f}\%@{_snr_tag(lsnr)}}}")
                            else:
                                cells_p.append(fmt_db(v, best_p, low_bler=lb))
                    h0 = disp_p if idx == 0 else ""
                    h1 = rf"${m_p}\times {u_p}$" if idx == 0 else ""
                    tlines.append(f"    {h0} & {h1} & {q_lbl[qm_p]} ({mcs}) & " + " & ".join(cells_p) + r" \\")
                tlines.append(r"\midrule")

        if tlines[-1] == r"\midrule":
            tlines.pop()
        tlines.extend([r"\bottomrule", r"\end{tabular}"])
        (TAB_DIR / "tab_additions_summary.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")
        audit["correlation_breakdown_plotted"] = True


# -----------------------------------------------------------------------------
# 5. VLSI Complexity vs. Performance Pareto Figures & Multi-Regime Frontier Table
# -----------------------------------------------------------------------------
PARETO_SHORT = {
    "LMMSE": "LMMSE", "MMSE-IRC": "MMSE-IRC", "CG-LMMSE (T=3)": "CG-3", "CG-LMMSE (T=8)": "CG-8",
    "GS-LMMSE (T=3)": "GS-3", "GS-LMMSE (T=8)": "GS-8", "SVD-OAMP": "SVD-OAMP",
    "EP": "EP", "SUMIS": "SUMIS", "STS-SD": "STS-SD", "K-best": "K-best",
    "LFSD": "LFSD", "FlexCore": "FlexCore", "Exact APP": "Exact APP", "AMP": "AMP",
}


def _fmt_k(x: float, _pos: int = 0) -> str:
    """Axis tick label with a 'k' suffix for thousands."""
    if x >= 1000:
        val = x / 1000.0
        return f"{int(val)}k" if abs(val - round(val)) < 1e-6 else f"{val:.1f}k"
    return f"{int(round(x))}"


def _pareto_frontier(pts: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Non-dominated (cost, snr_db, detector) sequence sorted by increasing cost."""
    out: list[tuple[float, float, str]] = []
    best_y = float("inf")
    for cx, cy, name in sorted(pts, key=lambda x: (x[0], x[1])):
        if cy < best_y - 1e-6:
            out.append((cx, cy, name))
            best_y = cy
    return out


def _load_all_crossings_map() -> dict[tuple, dict]:
    """Unified lookup `(channel, M, U, qm, detector) -> crossing row` across Stages C, D, Additions & DeepMIMO."""
    by: dict[tuple, dict] = {}
    for p in (STAGE_C_DIR / "stageC_crossings.json", STAGE_D_DIR / "stageD_crossings.json"):
        for r in load_json_safe(p) or []:
            by[(r["channel"], r["M"], r["U"], r["qm"], r["detector"])] = r
    for p in (ADD_DIR / "additions_crossings.json", DEEPMIMO_DIR / "deepmimo_crossings.json"):
        for r in load_json_safe(p) or []:
            dname = "SVD-OAMP" if r["detector"] == "OAMP" else r["detector"]
            by[(r["channel"], r["M"], r["U"], r["qm"], dname)] = r
    for r in load_json_safe(MMSE_IRC_DIR / "mmse_irc_crossings.json") or []:
        if r["detector"] == "LMMSE":
            continue  # keep full-grid Stage C/D/DeepMIMO LMMSE record
        by[(r["channel"], r["M"], r["U"], r["qm"], r["detector"])] = r
        if r["detector"] == "MMSE-IRC (OAS)":
            r_alias = dict(r)
            r_alias["detector"] = "MMSE-IRC"
            by[(r["channel"], r["M"], r["U"], r["qm"], "MMSE-IRC")] = r_alias
    return by


def _plot_pareto_panel(ax: plt.Axes, sc_methods: dict, by_map: dict, ctuple: tuple, mcs: int,
                       title: str, xticks: list[float], offsets: dict[str, tuple[int, int]]) -> list[tuple[float, float, str]]:
    """Plot one (Required SNR vs. Provisioned CMAC/RE) Pareto panel; return frontier points."""
    style_grid(ax)
    pts: list[tuple[float, float, str]] = []
    for mname, mdata in sc_methods.items():
        lookup = "SVD-OAMP" if mname == "OAMP" else ("CG-LMMSE (T=3)" if mname == "CG-LMMSE"
                  else ("GS-LMMSE (T=3)" if mname == "GS-LMMSE" else mname))
        rec = by_map.get((*ctuple, lookup)) or by_map.get((*ctuple, mname)) or {}
        snr_req = rec.get(f"mcs{mcs}_db")
        if snr_req is None:
            continue
        cmacs = float(mdata.get("total_worst_cmacs_per_re", mdata["total_cmacs_per_re"]))
        pts.append((cmacs, float(snr_req), lookup))

    front = _pareto_frontier(pts)
    front_names = {n for _, _, n in front}
    for cmacs, snr_req, lookup in pts:
        on_front = lookup in front_names
        col, _, mk = STYLES.get(lookup, ("#333333", "-", "o"))
        ax.scatter(
            cmacs, snr_req,
            s=86 if on_front else 56,
            facecolors=col if on_front else "white",
            edgecolors=col,
            marker=mk,
            linewidth=1.15 if not on_front else 0.75,
            alpha=1.0 if on_front else 0.80,
            zorder=6 if on_front else 4,
            label=PARETO_SHORT.get(lookup, lookup),
        )
        if lookup in offsets:
            dx, dy = offsets[lookup]
            ax.annotate(
                PARETO_SHORT.get(lookup, lookup), (cmacs, snr_req),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=8.8 if on_front else 8.2,
                fontweight="bold" if on_front else "normal",
                color=col if on_front else "#495057",
            )

    if len(front) >= 2:
        ax.step([p[0] for p in front], [p[1] for p in front], where="post",
                color="#1f2933", linestyle="-", lw=1.35, alpha=0.85, zorder=3)
    if pts:
        xs_all = [p[0] for p in pts]
        ys_all = [p[1] for p in pts]
        ax.set_xlim(min(min(xs_all) * 0.65, xticks[0] * 0.84), max(max(xs_all) * 1.56, xticks[-1] * 1.10))
        yrange = max(ys_all) - min(ys_all)
        ax.set_ylim(min(ys_all) - 0.26 * max(yrange, 1.0), max(ys_all) + 0.26 * max(yrange, 1.0))

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_k))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.set_title(title, fontsize=9.8)
    return front


def build_vlsi_pareto(audit: dict) -> None:
    """Figure ``fig_vlsi_pareto``: 4-panel (2x2) array-scale Pareto frontiers across M = 4..256 on CDL-C."""
    vlsi = load_json_safe(DATA_DIR / "vlsi_complexity.json")
    if not vlsi:
        return
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts" / "campaigns"))
    import run_uplink_phase2_stageC as _sc
    assert vlsi.get("campaign_knobs") == _sc.GUARD_KNOBS, (
        f"VLSI complexity knobs {vlsi.get('campaign_knobs')} do not match Stage C {_sc.GUARD_KNOBS}; "
        f"re-run compute_vlsi_cmacs.py first."
    )
    by_all = _load_all_crossings_map()

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.3))
    panels = [
        (
            axes[0, 0], "4x3", ("cdl_c", 4, 3, 4), 13,
            r"(a) Compact CDL-C $4 \times 3$, 16-QAM (MCS 13)",
            [30, 100, 300, 1000, 3000, 10000],
            {"LMMSE": (6, -12), "EP": (8, 5), "SVD-OAMP": (6, 4), "K-best": (-38, -13),
             "STS-SD": (-18, 9), "Exact APP": (-54, 8), "SUMIS": (6, 4)},
        ),
        (
            axes[0, 1], "16x8", ("cdl_c", 16, 8, 4), 13,
            r"(b) Moderate CDL-C $16 \times 8$, 16-QAM (MCS 13)",
            [300, 600, 1500, 3000, 6000, 10000],
            {"LMMSE": (6, -11), "CG-LMMSE (T=8)": (6, 3), "SVD-OAMP": (7, 3),
             "EP": (-22, -11), "K-best": (-40, -11), "FlexCore": (-24, -14), "LFSD": (-16, 7), "SUMIS": (6, 3)},
        ),
        (
            axes[1, 0], "64x16_q6", ("cdl_c", 64, 16, 6), 20,
            r"(c) Moderate CDL-C $64 \times 16$, 64-QAM (MCS 20)",
            [2000, 4000, 8000, 15000, 30000, 60000],
            {"LMMSE": (7, -10), "STS-SD": (-42, -3), "MMSE-IRC": (7, 2), "SVD-OAMP": (7, 2), "LFSD": (6, 3),
             "K-best": (-40, -11), "EP": (-8, -13), "FlexCore": (-26, -13), "SUMIS": (-24, 7)},
        ),
        (
            axes[1, 1], "256x24_q6", ("cdl_c", 256, 24, 6), 20,
            r"(d) Massive CDL-C $256 \times 24$, 64-QAM (MCS 20)",
            [15000, 25000, 40000, 70000, 140000],
            {"LMMSE": (7, -10), "CG-LMMSE (T=8)": (-30, 7), "STS-SD": (7, 3),
             "SVD-OAMP": (-54, -12), "EP": (-18, -13), "FlexCore": (-24, 7), "SUMIS": (-18, 8),
             "K-best": (8, -4), "LFSD": (7, 2)},
        ),
    ]
    for ax, vkey, ctuple, mcs, title, xticks, offsets in panels:
        _plot_pareto_panel(ax, vlsi["scenarios"][vkey]["methods"], by_all, ctuple, mcs, title, xticks, offsets)
    for ax in axes[1, :]:
        ax.set_xlabel("Provisioned Setup + Detection Cost [CMACs / Data RE]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Required Per-RE SNR @ $10\%$ BLER [dB]")

    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=9.2,
               bbox_to_anchor=(0.5, 1.09), frameon=True, columnspacing=1.1)
    fig.tight_layout()
    save_fig(fig, "fig_vlsi_pareto")
    audit["vlsi_scenarios"] = list(vlsi["scenarios"].keys())


def build_regime_pareto_atlas(audit: dict) -> None:
    """Figures ``fig_pareto_regimes`` (3-panel propagation & site collinearity Pareto frontiers)
    and ``fig_pareto_extremes`` (3-panel dispersion & extreme-load Pareto frontiers),
    rendered at native text-width scale (~6.55 in wide) for ~9 pt print legibility,
    plus Table ``tab_pareto_frontiers`` + ``results/data/pareto_frontiers.json``.
    """
    vlsi = load_json_safe(DATA_DIR / "vlsi_complexity.json")
    if not vlsi:
        return
    by_all = _load_all_crossings_map()

    # ── Figure A (`fig_pareto_regimes`): Propagation & Ray-Traced Site Collinearity (3x1 native width) ──
    fig1, axes1 = plt.subplots(3, 1, figsize=(6.55, 7.65))

    # Panel (a): 16x8 16Q MCS 13 across CDL-A vs CDL-C vs CDL-D (SNR penalty above channel best)
    ax_a = axes1[0]
    style_grid(ax_a)
    sc_16x8 = vlsi["scenarios"]["16x8"]["methods"]
    ch_styles = [
        ("cdl_a", "CDL-A (23-cl. NLOS)", "#0b7285", "--", "o"),
        ("cdl_c", "CDL-C (Urban NLOS)", "#5c6770", "-.", "s"),
        ("cdl_d", "CDL-D ($K=9$ dB LOS)", "#c92a2a", "-", "D"),
    ]
    rel_by_ch_det: dict[tuple[str, str], tuple[float, float]] = {}
    for ch, clbl, col, ls, mk in ch_styles:
        pts_ch = []
        for mname, mdata in sc_16x8.items():
            lookup = "SVD-OAMP" if mname == "OAMP" else mname
            if lookup in ("CG-LMMSE", "GS-LMMSE"):
                lookup += " (T=3)"
            rec = by_all.get((ch, 16, 8, 4, lookup)) or by_all.get((ch, 16, 8, 4, mname)) or {}
            snr_req = rec.get("mcs13_db")
            if snr_req is not None:
                cmacs = float(mdata.get("total_worst_cmacs_per_re", mdata["total_cmacs_per_re"]))
                pts_ch.append((cmacs, float(snr_req), lookup))
        if not pts_ch:
            continue
        best_ch = min(p[1] for p in pts_ch)
        rel_pts = [(c, s - best_ch, n) for c, s, n in pts_ch]
        for c, ds, n in rel_pts:
            rel_by_ch_det[(ch, n)] = (c, ds)
        front_ch = _pareto_frontier(rel_pts)
        fnames = {n for _, _, n in front_ch}
        for c, ds, n in rel_pts:
            on_f = n in fnames
            ax_a.scatter(c, ds, s=74 if on_f else 48, facecolors=col if on_f else "white",
                         edgecolors=col, marker=mk, lw=1.1, alpha=0.96 if on_f else 0.72, zorder=5 if on_f else 3)
        ax_a.step([p[0] for p in front_ch], [p[1] for p in front_ch], where="post",
                  color=col, linestyle=ls, lw=1.6, label=clbl, zorder=4)
    for ch_key, det_key, off in [("cdl_d", "LMMSE", (8, 5)), ("cdl_d", "SVD-OAMP", (8, 4)),
                                 ("cdl_d", "EP", (8, 4)), ("cdl_d", "K-best", (-40, -3)),
                                 ("cdl_d", "FlexCore", (-16, 9)), ("cdl_d", "LFSD", (0, 9))]:
        if (ch_key, det_key) in rel_by_ch_det:
            ax_a.annotate(det_key, rel_by_ch_det[(ch_key, det_key)], textcoords="offset points",
                          xytext=off, fontsize=8.9, fontweight="bold", color="#222222")
    ax_a.set_xscale("log")
    ax_a.xaxis.set_major_locator(FixedLocator([300, 600, 1500, 3000, 6000, 10000]))
    ax_a.xaxis.set_major_formatter(FuncFormatter(_fmt_k))
    ax_a.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax_a.set_xlim(210, 12000)
    ax_a.set_ylim(-0.8, 15.2)
    ax_a.set_ylabel("SNR Penalty vs. Best [dB]", fontsize=9.2)
    ax_a.set_title(r"(a) Channel Collinearity Shift: $16\times 8$, 16-QAM (MCS 13)", fontsize=9.8)
    ax_a.legend(loc="upper right", fontsize=8.6, frameon=True)

    # Panel (b): Massive Rician LOS CDL-D 256x24, 16Q MCS 16
    _plot_pareto_panel(
        axes1[1], vlsi["scenarios"]["256x24"]["methods"], by_all, ("cdl_d", 256, 24, 4), 16,
        r"(b) Massive Rician LOS: CDL-D $256\times 24$, 16-QAM (MCS 16)",
        [15000, 25000, 50000, 100000],
        {"LMMSE": (8, -11), "STS-SD": (8, 4), "EP": (8, 4), "K-best": (-46, -11),
         "FlexCore": (-34, -13), "LFSD": (-34, 7)},
    )
    axes1[1].set_ylabel(r"Required SNR @ $10\%$ BLER [dB]", fontsize=9.2)

    # Panel (c): Ray-Traced Campus DeepMIMO LOS & NLOS 64x16, 16-QAM MCS 13
    ax_c = axes1[2]
    style_grid(ax_c)
    sc_64 = vlsi["scenarios"]["64x16"]["methods"]
    dm_by_ch_det: dict[tuple[str, str], tuple[float, float]] = {}
    for ch, clbl, ls, line_col in [("deepmimo_los", "LOS frontier", "-", "#1f2933"),
                                   ("deepmimo_nlos", "NLOS frontier (LMMSE >10%)", "--", "#c92a2a")]:
        pts_dm = []
        for mname, mdata in sc_64.items():
            lookup = "SVD-OAMP" if mname == "OAMP" else mname
            if lookup in ("CG-LMMSE", "GS-LMMSE"):
                lookup += " (T=3)"
            rec = by_all.get((ch, 64, 16, 4, lookup)) or by_all.get((ch, 64, 16, 4, mname)) or {}
            snr_req = rec.get("mcs13_db")
            if snr_req is not None:
                cmacs = float(mdata.get("total_worst_cmacs_per_re", mdata["total_cmacs_per_re"]))
                pts_dm.append((cmacs, float(snr_req), lookup))
                dm_by_ch_det[(ch, lookup)] = (cmacs, float(snr_req))
        front_dm = _pareto_frontier(pts_dm)
        fnames_dm = {n for _, _, n in front_dm}
        for c, s, n in pts_dm:
            col, _, mk = STYLES.get(n, ("#333333", "-", "o"))
            on_f = n in fnames_dm
            ax_c.scatter(c, s, s=84 if on_f else 52,
                         facecolors=col if on_f else "white",
                         edgecolors="white" if on_f else col,
                         marker=mk, lw=0.8 if on_f else 1.2,
                         alpha=1.0 if on_f else 0.74, zorder=6 if on_f else 3)
        if len(front_dm) >= 2:
            ax_c.step([p[0] for p in front_dm], [p[1] for p in front_dm], where="post",
                      color=line_col, linestyle=ls, lw=1.55, label=clbl, zorder=4)
    dm_labels = [
        ("deepmimo_los", "LMMSE", "LMMSE (LOS)", (8, -10)),
        ("deepmimo_los", "STS-SD", "STS-SD (LOS)", (-58, -11)),
        ("deepmimo_los", "FlexCore", "FlexCore (LOS)", (-68, -11)),
        ("deepmimo_nlos", "STS-SD", "STS-SD (NLOS)", (8, -11)),
        ("deepmimo_nlos", "K-best", "K-best", (7, -11)),
        ("deepmimo_nlos", "EP", "EP (NLOS)", (8, 3)),
        ("deepmimo_nlos", "FlexCore", "FlexCore (NLOS)", (-82, 5)),
        ("deepmimo_nlos", "LFSD", "LFSD", (-18, 8)),
    ]
    for ch_k, det_k, txt_lbl, off in dm_labels:
        if (ch_k, det_k) in dm_by_ch_det:
            ax_c.annotate(txt_lbl, dm_by_ch_det[(ch_k, det_k)], textcoords="offset points",
                          xytext=off, fontsize=8.8, fontweight="bold", color="#222222")
    ax_c.set_xscale("log")
    ax_c.xaxis.set_major_locator(FixedLocator([2000, 5000, 10000, 20000, 40000]))
    ax_c.xaxis.set_major_formatter(FuncFormatter(_fmt_k))
    ax_c.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax_c.set_xlim(1550, 54000)
    ax_c.set_ylim(7.0, 34.2)
    ax_c.set_ylabel(r"Required SNR @ $10\%$ BLER [dB]", fontsize=9.2)
    ax_c.set_xlabel("Provisioned Setup + Detection Cost [CMACs / Data RE]", fontsize=9.4)
    ax_c.set_title(r"(c) Ray-Traced Campus: DeepMIMO $64\times 16$, 16-QAM (MCS 13)", fontsize=9.8)
    ax_c.legend(loc="upper right", fontsize=8.6, frameon=True)

    fig1.tight_layout()
    save_fig(fig1, "fig_pareto_regimes")

    # ── Figure B (`fig_pareto_extremes`): Macrocell Dispersion & Extreme Spatial Loads (3x1 native width) ──
    fig2, axes2 = plt.subplots(3, 1, figsize=(6.55, 7.65))
    extreme_panels = [
        (
            axes2[0], "256x24", ("uma_nlos", 256, 24, 4), 13,
            r"(a) Heavy Delay Spread: UMa NLOS $256\times 24$, 16-QAM (MCS 13)",
            [15000, 25000, 50000, 100000],
            {"LMMSE": (8, -12), "STS-SD": (8, 3), "SVD-OAMP": (-58, -12), "EP": (-18, -14),
             "FlexCore": (8, -8), "K-best": (-40, 6), "SUMIS": (-18, 8)},
        ),
        (
            axes2[1], "256x48", ("cdl_c", 256, 48, 4), 16,
            r"(b) High User Count: CDL-C $256\times 48$, 16-QAM (MCS 16)",
            [70000, 120000, 220000, 400000],
            {"LMMSE": (8, -11), "STS-SD": (8, 3), "SVD-OAMP": (8, 2), "FlexCore": (-32, 8),
             "K-best": (-44, -4), "EP": (-24, -13), "LFSD": (-34, 7)},
        ),
        (
            axes2[2], "16x16_q2", ("cdl_c", 16, 16, 2), 6,
            r"(c) $100\%$ Full Load ($U\!=\!M$): CDL-C $16\times 16$, QPSK (MCS 6)",
            [800, 2000, 5000, 12000, 25000],
            {"LMMSE": (8, -11), "LFSD": (8, 5), "K-best": (8, 4), "SVD-OAMP": (-58, -12),
             "EP": (-24, -13), "FlexCore": (8, 3), "SUMIS": (-40, 8)},
        ),
    ]
    for ax, vkey, ctuple, mcs, title, xticks, offsets in extreme_panels:
        _plot_pareto_panel(ax, vlsi["scenarios"][vkey]["methods"], by_all, ctuple, mcs, title, xticks, offsets)
        ax.set_ylabel(r"Required SNR @ $10\%$ BLER [dB]", fontsize=9.2)
    axes2[2].set_xlabel("Provisioned Setup + Detection Cost [CMACs / Data RE]", fontsize=9.4)

    fig2.tight_layout()
    save_fig(fig2, "fig_pareto_extremes")

    # Screen all configuration/MCS combinations across the 6 propagation classes
    # that have at least one finite crossing and a matching exported VLSI scenario.
    scen_by_muq = {(s["M"], s["U"], s["qm"]): k for k, s in vlsi["scenarios"].items()}
    all_combos = set()
    for (ch, M, U, qm, _), rec in by_all.items():
        if ch == "iid" or (M, U, qm) not in scen_by_muq:
            continue
        for fk, fv in rec.items():
            if fk.startswith("mcs") and fk.endswith("_db") and "_vs_" not in fk and fv is not None:
                all_combos.add((ch, M, U, qm, int(fk[3:-3])))
    cg_gs_front = 0
    amp_front = 0
    for ch, M, U, qm, mcs in sorted(all_combos):
        vkey = scen_by_muq[(M, U, qm)]
        pts_c = []
        for mname, mdata in vlsi["scenarios"][vkey]["methods"].items():
            lookup = "SVD-OAMP" if mname == "OAMP" else ("CG-LMMSE (T=3)" if mname == "CG-LMMSE"
                      else ("GS-LMMSE (T=3)" if mname == "GS-LMMSE" else mname))
            rec = by_all.get((ch, M, U, qm, lookup)) or by_all.get((ch, M, U, qm, mname)) or {}
            sv = rec.get(f"mcs{mcs}_db")
            if sv is not None:
                pts_c.append((float(mdata.get("total_worst_cmacs_per_re", mdata["total_cmacs_per_re"])), float(sv), lookup))
        f_names = {n for _, _, n in _pareto_frontier(pts_c)}
        if any(n.startswith(("CG-LMMSE", "GS-LMMSE")) for n in f_names):
            cg_gs_front += 1
        if "AMP" in f_names:
            amp_front += 1

    # Build readable 18-scenario Pareto selection table `tab_pareto_frontiers.tex` + JSON
    # Decision rule (explicit, reproducible, zero hand-picking): among finite crossings of
    # fixed-schedule detectors (excluding exhaustive `Exact APP` and variable-latency `STS-SD`),
    # select the lowest-cost detector within delta = 0.50 dB of the best fixed-schedule crossing.
    table_specs = [
        ("CDL-C", "cdl_c", "4x3", 4, 3, 4, 13, "16Q (13)"),
        ("CDL-A", "cdl_a", "16x8", 16, 8, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "16x8", 16, 8, 4, 13, "16Q (13)"),
        ("CDL-D", "cdl_d", "16x8", 16, 8, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "64x16", 64, 16, 4, 10, "16Q (10)"),
        ("CDL-C", "cdl_c", "64x16", 64, 16, 4, 16, "16Q (16)"),
        ("CDL-C", "cdl_c", "64x16_q6", 64, 16, 6, 20, "64Q (20)"),
        ("CDL-D", "cdl_d", "64x16_q6", 64, 16, 6, 20, "64Q (20)"),
        ("UMa", "uma_nlos", "64x16_q2", 64, 16, 2, 6, "QPSK (6)"),
        ("DeepMIMO LOS", "deepmimo_los", "64x16", 64, 16, 4, 13, "16Q (13)"),
        ("DeepMIMO NLOS", "deepmimo_nlos", "64x16", 64, 16, 4, 13, "16Q (13)"),
        ("DeepMIMO NLOS", "deepmimo_nlos", "256x16", 256, 16, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "256x24_q6", 256, 24, 6, 20, "64Q (20)"),
        ("CDL-D", "cdl_d", "256x24", 256, 24, 4, 16, "16Q (16)"),
        ("UMa", "uma_nlos", "256x24", 256, 24, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "256x48", 256, 48, 4, 16, "16Q (16)"),
        ("CDL-C", "cdl_c", "16x16_q2", 16, 16, 2, 6, "QPSK (6)"),
        ("DeepMIMO LOS", "deepmimo_los", "16x16_q2", 16, 16, 2, 6, "QPSK (6)"),
    ]
    tl = [
        r"\begin{tabular}{@{}llllrrrrrl@{}}",
        r"\toprule",
        r"Channel & $M\times U$ & Mod.\ (MCS) & Choice ($\delta\!=\!0.5$) & SNR & $\Delta_{\mathrm{opt}}$ & Gain vs.\ \texttt{LMMSE} & Det.+Setup & Det.+Interp. & Adjacent Fixed Step \\",
        r" &  &  &  & [dB] & [dB] & [dB] & [CMAC/RE] & [GCMAC/sl] & ($\Delta$SNR, Cost/RE) \\",
        r"\midrule",
    ]
    pareto_json = []
    sts_on_front_count = 0
    near_tie_steps = 0
    total_adj_steps = 0
    for ch_disp, ch, vkey, M, U, qm, mcs, mlbl in table_specs:
        sc_m = vlsi["scenarios"][vkey]["methods"]
        pts_row = []
        unbracketed_row = []
        not_evaluated_row = []
        cost_by_det: dict[str, tuple[float, float, float]] = {}
        for mname, mdata in sc_m.items():
            lookup = "SVD-OAMP" if mname == "OAMP" else ("CG-LMMSE (T=3)" if mname == "CG-LMMSE"
                      else ("GS-LMMSE (T=3)" if mname == "GS-LMMSE" else mname))
            cmacs = float(mdata.get("total_worst_cmacs_per_re", mdata["total_cmacs_per_re"]))
            gmac = float(mdata.get("fr1_100mhz_worst_gmac_per_slot", mdata["fr1_100mhz_gmac_per_slot"]))
            gmac_learn = float(mdata.get("fr1_100mhz_with_learning_gmac_per_slot", gmac))
            cost_by_det[lookup] = (cmacs, gmac, gmac_learn)
            rec = by_all.get((ch, M, U, qm, lookup)) or by_all.get((ch, M, U, qm, mname))
            if rec is None:
                not_evaluated_row.append(lookup)
                continue
            snr_req = rec.get(f"mcs{mcs}_db")
            if snr_req is not None:
                pts_row.append((cmacs, float(snr_req), lookup))
            else:
                unbracketed_row.append({
                    "detector": lookup,
                    "lowest_bler": rec.get(f"mcs{mcs}_lowest_bler"),
                    "lowest_snr": rec.get(f"mcs{mcs}_lowest_snr"),
                })
        front_row = _pareto_frontier(pts_row)
        if any(n == "STS-SD" for _, _, n in front_row):
            sts_on_front_count += 1
        for (_, s0, _), (_, s1, _) in zip(front_row, front_row[1:]):
            total_adj_steps += 1
            if s0 - s1 <= 0.10 + 1e-9:
                near_tie_steps += 1
        dom_row = [n for _, _, n in sorted(pts_row) if n not in {f[2] for f in front_row}]

        # Fixed-schedule eligible set (exclude Exhaustive Exact APP and variable-length STS-SD)
        elig = [(c, s, n) for c, s, n in sorted(pts_row) if n not in ("Exact APP", "STS-SD")]
        fixed_front = _pareto_frontier(elig)
        best_fixed_snr = min(s for _, s, _ in fixed_front)
        choices_by_delta = {}
        for d_tol in (0.25, 0.50, 1.00):
            choices_by_delta[f"{d_tol:.2f}"] = next(
                n for _, s, n in fixed_front if s <= best_fixed_snr + d_tol + 1e-9
            )
        choice = choices_by_delta["0.50"]
        choice_idx = [n for _, _, n in fixed_front].index(choice)
        choice_cmac, choice_snr, _ = fixed_front[choice_idx]
        _, choice_gmac, choice_gmac_learn = cost_by_det[choice]
        loss_best = round(choice_snr - best_fixed_snr, 2)
        loss_str = "$0.00$" if loss_best < 0.005 else (
            f"${loss_best:.2f}^\\approx$" if loss_best <= 0.10 else f"${loss_best:.2f}$"
        )

        # Adjacent fixed-schedule frontier alternative (next stronger if available, else next cheaper)
        if choice_idx + 1 < len(fixed_front):
            nc, ns, nn = fixed_front[choice_idx + 1]
            ds = round(choice_snr - ns, 2)
            tie_mark = r"^\approx" if ds <= 0.10 else ""
            adj_tex = rf"\texttt{{{PARETO_SHORT.get(nn, nn)}}} ($-{ds:.2f}{tie_mark}$, {_fmt_k(nc)})"
        elif choice_idx > 0:
            pc, ps, pn = fixed_front[choice_idx - 1]
            ds = round(ps - choice_snr, 2)
            tie_mark = r"^\approx" if ds <= 0.10 else ""
            adj_tex = rf"\texttt{{{PARETO_SHORT.get(pn, pn)}}} ($+{ds:.2f}{tie_mark}$, {_fmt_k(pc)})"
        else:
            adj_tex = r"\textit{sole fixed}"

        lmmse_snr = next((s for _, s, n in pts_row if n == "LMMSE"), None)
        if lmmse_snr is None:
            lmmse_rec = by_all.get((ch, M, U, qm, "LMMSE")) or {}
            lb = lmmse_rec.get(f"mcs{mcs}_lowest_bler")
            lsnr = lmmse_rec.get(f"mcs{mcs}_lowest_snr")
            if lb is not None and lsnr is not None:
                gain_str = rf"\textit{{{100*lb:.1f}\%@{_snr_tag(lsnr)}}}"
            else:
                gain_str = r"\textit{unbr.}"
            gain_val = None
        elif choice == "LMMSE":
            gain_str = "$0.00$ (base)"
            gain_val = 0.0
        else:
            gain_val = round(lmmse_snr - choice_snr, 2)
            gain_str = f"$+{gain_val:.2f}$"

        snr_tex = fmt_db(choice_snr, None, decimals=2)
        tl.append(
            f"    {ch_disp} & ${M}\\times {U}$ & {mlbl} & \\textbf{{\\texttt{{{choice}}}}} & "
            f"{snr_tex} & {loss_str} & {gain_str} & {choice_cmac:,.0f} & {choice_gmac:.2f} & {adj_tex} \\\\"
        )
        pareto_json.append({
            "channel": ch, "M": M, "U": U, "qm": qm, "mcs": mcs,
            "two_axis_frontier": [{"detector": n, "snr_db": round(s, 2), "provisioned_cmacs_per_re": round(c, 1)}
                                  for c, s, n in front_row],
            "fixed_schedule_frontier": [{"detector": n, "snr_db": round(s, 2), "provisioned_cmacs_per_re": round(c, 1)}
                                        for c, s, n in fixed_front],
            "finite_dominated": dom_row,
            "evaluated_unbracketed": unbracketed_row,
            "outside_evaluation_scope": not_evaluated_row,
            "selection_rule": "lowest-cost fixed-schedule finite detector within delta_db of best fixed-schedule crossing",
            "choices_by_allowance_db": choices_by_delta,
            "selected_detector_0p5db": choice,
            "selected_snr_db": round(choice_snr, 2),
            "loss_to_best_fixed_db": loss_best,
            "lmmse_snr_db": round(lmmse_snr, 2) if lmmse_snr is not None else None,
            "gain_over_lmmse_db": gain_val,
            "selected_cmacs_per_re": round(choice_cmac, 1),
            "selected_fr1_100mhz_det_plus_interp_gmac_per_slot": round(choice_gmac, 3),
            "selected_fr1_100mhz_with_learning_gmac_per_slot": round(choice_gmac_learn, 3),
        })
    tl.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_pareto_frontiers.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")
    (DATA_DIR / "pareto_frontiers.json").write_text(json.dumps(pareto_json, indent=2) + "\n", encoding="utf-8")
    audit["pareto_frontiers_scenarios"] = len(pareto_json)
    audit["pareto_screening"] = {
        "screened_combinations_with_crossing_and_cost": len(all_combos),
        "cg_gs_finite_on_frontier": cg_gs_front,
        "amp_finite_on_frontier": amp_front,
        "sts_sd_on_18_two_axis_frontiers": sts_on_front_count,
        "adjacent_steps_le_0p10db": near_tie_steps,
        "total_adjacent_steps_in_18_frontiers": total_adj_steps,
    }

# -----------------------------------------------------------------------------
# Zero-prior estimator loss against the known power-delay profile, and DeepMIMO
# -----------------------------------------------------------------------------
LOSS_DETECTORS = ("LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD", "Exact APP")


def paired_estimator_deltas() -> tuple[list[dict], list[dict]]:
    """Pair zero-prior and known-PDP crossings on identical configurations.

    Returns (pairs, unpaired). Each pair holds channel, M, U, qm, detector,
    MCS, both thresholds and delta = zero prior - known PDP (positive: the
    zero-prior estimator needs more SNR). `unpaired` lists crossings bracketed
    ``unpaired`` lists Stage C/D thresholds that cross 10 % BLER in the table
    under one estimator only, with the other run's lowest BLER, the SNR at
    which that lowest BLER occurred, and the highest SNR actually tested on
    that detector/MCS curve (``other_max_snr``).
    """
    pairs, unpaired = [], []
    new_paths = {"Stage C": STAGE_C_DIR / "stageC_crossings.json",
                 "Stage D": STAGE_D_DIR / "stageD_crossings.json"}
    curve_cache: dict[Path, dict[str, dict[int, list[tuple[float, float]]]]] = {}

    def max_tested_snr(stage: str, estimator: str, ch: str, M: int, U: int, qm: int,
                       detector: str, mcs: int) -> float | None:
        if stage == "Stage C":
            base = STAGE_C_DIR if estimator == "zero_prior" else KNOWN_PDP_CROSSINGS["Stage C"].parent
        else:
            base = STAGE_D_DIR if estimator == "zero_prior" else KNOWN_PDP_CROSSINGS["Stage D"].parent
        folder = base / ch / f"{M}x{U}_q{qm}"
        if folder not in curve_cache:
            curve_cache[folder] = load_merged_bler_curves(folder, record_source=False)
        pts = curve_cache[folder].get(detector, {}).get(mcs, [])
        return max(s for s, _ in pts) if pts else None

    def key(r: dict) -> tuple:
        return (r["channel"], r["M"], r["U"], r["qm"], r["detector"])

    for stage, known_path in KNOWN_PDP_CROSSINGS.items():
        known = {key(r): r for r in load_json_safe(known_path) or [] if r["detector"] in LOSS_DETECTORS}
        zero = {key(r): r for r in load_json_safe(new_paths[stage]) or [] if r["detector"] in LOSS_DETECTORS}
        for k in sorted(known.keys() & zero.keys()):
            a, b = known[k], zero[k]
            for f in a:
                if not (f.startswith("mcs") and f.endswith("_db")) or "_vs_" in f:
                    continue
                mcs = int(f[3:-3])
                base = dict(zip(("channel", "M", "U", "qm", "detector"), k), mcs=mcs, stage=stage)
                va, vb = a[f], b.get(f)
                if va is not None and vb is not None:
                    pairs.append({**base, "known_pdp_db": va, "zero_prior_db": vb, "delta_db": round(vb - va, 2)})
                elif (va is None) != (vb is None):
                    other = a if va is None else b
                    other_est = "known_pdp" if va is None else "zero_prior"
                    unpaired.append({
                        **base,
                        "bracketed_by": "known_pdp" if vb is None else "zero_prior",
                        "bracketed_db": va if vb is None else vb,
                        "other_lowest_bler": other.get(f[:-3] + "_lowest_bler"),
                        "other_lowest_snr": other.get(f[:-3] + "_lowest_snr"),
                        "other_max_snr": max_tested_snr(stage, other_est, k[0], k[1], k[2], k[3], k[4], mcs),
                    })
    for r in load_json_safe(DEEPMIMO_KNOWN_PDP) or []:
        for f in r:
            if f.endswith("_delta_db") and r[f] is not None:
                mcs = int(f[3:].split("_")[0])
                pairs.append({"channel": r["channel"], "M": r["M"], "U": r["U"], "qm": r["qm"],
                              "detector": r["detector"], "mcs": mcs, "stage": "DeepMIMO",
                              "known_pdp_db": r[f"mcs{mcs}_known_pdp_db"],
                              "zero_prior_db": r[f"mcs{mcs}_zero_prior_db"], "delta_db": r[f]})
    return pairs, unpaired


def build_estimator_loss(audit: dict) -> None:
    """Table ``tab_estimator_loss``: SNR change at 10 % BLER from replacing the
    known power-delay-profile covariance by the zero-prior estimate.

    One row per channel and load M x U, paired crossings only (same seed,
    slots, detector and MCS). "Lost"/"Gained" count crossings that only the
    known-PDP/zero-prior run brackets while the other run stays at or above
    10 % BLER on a grid whose highest tested SNR reaches or exceeds that
    crossing. "Beyond grid" counts crossings where the other run stayed at or
    above 10 % BLER but its highest tested SNR stopped below the crossing.
    "Sub-10 % unbr." counts unbracketed curves whose lowest observed BLER fell
    below 10 % without a strict downward bracket on the grid.
    """
    pairs, unpaired = paired_estimator_deltas()
    names = {"cdl_a": "CDL-A", "cdl_c": "CDL-C", "cdl_d": "CDL-D (LOS)", "uma_nlos": "UMa NLOS",
             "deepmimo_los": r"DeepMIMO LOS$^\dagger$", "deepmimo_nlos": r"DeepMIMO NLOS$^\dagger$"}
    order = ["cdl_c", "cdl_a", "cdl_d", "uma_nlos", "deepmimo_los", "deepmimo_nlos"]
    groups: dict[tuple, list[float]] = defaultdict(list)
    for p in pairs:
        groups[(p["channel"], p["M"], p["U"])].append(p["delta_db"])
    lost: dict[tuple, int] = defaultdict(int)
    gained: dict[tuple, int] = defaultdict(int)
    beyond: dict[tuple, int] = defaultdict(int)
    sub10: dict[tuple, int] = defaultdict(int)
    for u in unpaired:
        low, hi = u["other_lowest_bler"], u["other_max_snr"]
        grp = (u["channel"], u["M"], u["U"])
        if low is None or low < 0.10:
            sub10[grp] += 1
        elif hi is not None and hi >= u["bracketed_db"]:
            (lost if u["bracketed_by"] == "known_pdp" else gained)[grp] += 1
        else:
            beyond[grp] += 1

    def sgn(x: float) -> str:
        return "$0.00$" if abs(x) < 0.005 else f"${x:+.2f}$"

    tl = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
          r"Channel & $M\times U$ & Pairs & Median & $10$--$90\%$ range & Min / max & Lost & Gained & Beyond grid & Sub-$10\%$ unbr. \\",
          r"\midrule"]
    summary = {}
    for ch in order:
        Ms = sorted((M, U) for (c, M, U) in groups if c == ch)
        for i, (M, U) in enumerate(Ms):
            v = np.array(sorted(groups[(ch, M, U)]))
            p10, p50, p90 = np.percentile(v, [10, 50, 90])
            s = {"pairs": int(v.size), "median": round(float(p50), 2), "p10": round(float(p10), 2),
                 "p90": round(float(p90), 2), "min": round(float(v[0]), 2), "max": round(float(v[-1]), 2),
                 "lost": lost[(ch, M, U)], "gained": gained[(ch, M, U)],
                 "beyond_grid": beyond[(ch, M, U)], "sub10_unbracketed": sub10[(ch, M, U)]}
            summary[f"{ch}_{M}x{U}"] = s
            tl.append(f"    {names[ch] if i == 0 else ''} & ${M}\\times {U}$ & {s['pairs']} & {sgn(s['median'])} & "
                      f"{sgn(s['p10'])} to {sgn(s['p90'])} & {sgn(s['min'])} / {sgn(s['max'])} & "
                      f"{s['lost']} & {s['gained']} & {s['beyond_grid']} & {s['sub10_unbracketed']} \\\\")
        if Ms:
            tl.append(r"\midrule")
    if tl[-1] == r"\midrule":
        tl.pop()
    tl += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "tab_estimator_loss.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")
    allv = np.array([p["delta_db"] for p in pairs if p["stage"] != "DeepMIMO"])
    audit["estimator_loss"] = {
        "groups": summary,
        "pairs_stage_cd": int(allv.size),
        "median_stage_cd": round(float(np.median(allv)), 3),
        "unpaired_totals": {
            "total": len(unpaired),
            "lost": sum(lost.values()),
            "gained": sum(gained.values()),
            "beyond_grid": sum(beyond.values()),
            "sub10_unbracketed": sum(sub10.values()),
        },
        "unpaired": unpaired,
    }
    (DATA_DIR / "estimator_loss_pairs.json").write_text(json.dumps(pairs, indent=0) + "\n", encoding="utf-8")


DEEPMIMO_DETECTORS = ["LMMSE", "CG-LMMSE (T=3)", "CG-LMMSE (T=8)", "GS-LMMSE (T=3)", "GS-LMMSE (T=8)",
                      "EP", "OAMP", "AMP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]


def build_deepmimo(audit: dict) -> None:
    """Tables ``tab_deepmimo_los`` and ``tab_deepmimo_nlos``: required SNR at 10 % BLER
    for all 13 detector rows on the ray-traced campus (mid-rate MCS of each cycle).

    A non-bracketed cell gives the lowest BLER on the merged pilot/main grid and its SNR.
    """
    rows = load_json_safe(DEEPMIMO_DIR / "deepmimo_crossings.json") or []
    by = {(r["channel"], r["M"], r["qm"], r["detector"]): r for r in rows}
    mid = {2: 6, 4: 13, 6: 20}
    qn = {2: "QPSK", 4: "16Q", 6: "64Q"}
    label = {"OAMP": "SVD-OAMP", "CG-LMMSE (T=3)": "CG-3", "CG-LMMSE (T=8)": "CG-8",
             "GS-LMMSE (T=3)": "GS-3", "GS-LMMSE (T=8)": "GS-8"}
    for ch in ("deepmimo_los", "deepmimo_nlos"):
        cols = sorted({(r["M"], r["qm"]) for r in rows if r["channel"] == ch})
        best = {}
        for M, qm in cols:
            v = [by[(ch, M, qm, d)].get(f"mcs{mid[qm]}_db") for d in DEEPMIMO_DETECTORS if (ch, M, qm, d) in by]
            v = [x for x in v if x is not None]
            best[(M, qm)] = min(v) if v else None
        tl = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
              "Detector & " + " & ".join(rf"${M}\times 16$" for M, _ in cols) + r" \\",
              " & " + " & ".join(f"{qn[qm]} ({mid[qm]})" for _, qm in cols) + r" \\", r"\midrule"]
        for d in DEEPMIMO_DETECTORS:
            cells = []
            for M, qm in cols:
                r = by.get((ch, M, qm, d), {})
                v = r.get(f"mcs{mid[qm]}_db")
                low = r.get(f"mcs{mid[qm]}_lowest_bler")
                if v is None and low is not None and low > 0:
                    pct = f"{100 * low:.1f}" if low < 0.12 else f"{100 * low:.0f}"
                    cells.append(rf"\textit{{{pct}\%@{_snr_tag(r[f'mcs{mid[qm]}_lowest_snr'])}}}")
                else:
                    cells.append(fmt_db(v, best[(M, qm)], low_bler=low, decimals=1))
            tl.append(rf"    \texttt{{{label.get(d, d)}}} & " + " & ".join(cells) + r" \\")
        tl += [r"\bottomrule", r"\end{tabular}"]
        (TAB_DIR / f"tab_{ch}.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")
    audit["deepmimo_rows"] = len(rows)


def load_deepmimo_curves(ch: str, M: int, qm: int) -> dict[str, dict[int, list[tuple[float, float]]]]:
    """Merged BLER curves of one DeepMIMO configuration, with detector names as in the crossings file.

    The main folder holds the T = 3 CG/GS rows and every other detector; the
    ``iter_t8`` subfolder holds the T = 8 CG/GS rows.
    """
    folder = DEEPMIMO_DIR / ch / f"{M}x16_q{qm}"
    out: dict[str, dict[int, list[tuple[float, float]]]] = {}
    for sub, suffix in [(folder, " (T=3)"), (folder / "iter_t8", " (T=8)")]:
        for name, curves in load_merged_bler_curves(sub).items():
            out[name + suffix if name in ("CG-LMMSE", "GS-LMMSE") else name] = curves
    return out


DEEPMIMO_FIG_DETECTORS = ["FlexCore", "K-best", "LFSD", "SUMIS", "EP", "OAMP", "STS-SD", "LMMSE",
                          "CG-LMMSE (T=8)"]
DEEPMIMO_FIG_LABEL = {"OAMP": "SVD-OAMP", "CG-LMMSE (T=8)": "CG-8"}


def build_deepmimo_figures(audit: dict) -> None:
    """DeepMIMO figures from the zero-prior campaign and its known-PDP control.

    ``fig_deepmimo_waterfalls``: BLER versus SNR, LOS and NLOS rows, at 16x16
    QPSK MCS 6, 64x16 16-QAM MCS 13 and 256x16 64-QAM MCS 20.
    ``fig_deepmimo_required_snr``: required SNR at 10 % BLER for every
    evaluated MCS at 64x16 and 256x16; a missing marker means no crossing.
    ``fig_deepmimo_estimator``: paired threshold change, zero prior minus
    known (pooled-site) power-delay profile, for the four control detectors.
    """
    rows = load_json_safe(DEEPMIMO_DIR / "deepmimo_crossings.json") or []
    by = {(r["channel"], r["M"], r["qm"], r["detector"]): r for r in rows}
    chans = [("deepmimo_los", "LOS"), ("deepmimo_nlos", "NLOS")]

    # 1. Waterfalls (2 x 3)
    cols = [(16, 2, 6, "QPSK"), (64, 4, 13, "16-QAM"), (256, 6, 20, "64-QAM")]
    xlims = {("deepmimo_los", 16): (4, 37), ("deepmimo_los", 64): (-6, 30), ("deepmimo_los", 256): (-8, 25),
             ("deepmimo_nlos", 16): (4, 40), ("deepmimo_nlos", 64): (-6, 40), ("deepmimo_nlos", 256): (-8, 25)}
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.2), sharey=True)
    tag = iter("abcdef")
    plotted = 0
    for i, (ch, cname) in enumerate(chans):
        for j, (M, qm, mcs, mod) in enumerate(cols):
            ax = axes[i, j]
            xl = xlims[(ch, M)]
            style_grid(ax)
            curves = load_deepmimo_curves(ch, M, qm)
            for det in DEEPMIMO_FIG_DETECTORS:
                pts = [(s, v) for s, v in curves.get(det, {}).get(mcs, []) if xl[0] - 0.5 <= s <= xl[1] + 0.5]
                if not pts:
                    continue
                s = np.array([p[0] for p in pts])
                y = np.array([p[1] for p in pts], dtype=float)
                y = np.where(y > 0.0, y, np.nan)
                if np.all(np.isnan(y)):
                    continue
                col, ls, mk = STYLES[det]
                ax.semilogy(s, y, linestyle=ls, marker=mk, color=col, lw=1.55, ms=4.5,
                            markeredgecolor="white", markeredgewidth=0.4, label=DEEPMIMO_FIG_LABEL.get(det, det))
                plotted += 1
            ax.axhline(0.10, color="#444444", ls=":", lw=1.0)
            ax.set_xlim(*xl)
            ax.set_ylim(8e-4, 1.15)
            ax.set_title(rf"({next(tag)}) {cname} ${M}\times 16$, {mod} (MCS {mcs})", fontsize=9.6)
    for ax in axes[1, :]:
        ax.set_xlabel("Per-RE Unit-Symbol SNR [dB]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Coded Block Error Rate (BLER)")
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9.4, bbox_to_anchor=(0.5, 1.09),
               frameon=True, columnspacing=1.15)
    fig.tight_layout()
    save_fig(fig, "fig_deepmimo_waterfalls")

    # 2. Required SNR at every evaluated MCS (2 x 2)
    mods = {2: ("QPSK", [4, 6, 9]), 4: ("16-QAM", [10, 13, 16]), 6: ("64-QAM", [17, 20, 23])}
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.9), sharey=True)
    tag = iter("abcd")
    crossings_plotted = 0
    for i, (ch, cname) in enumerate(chans):
        for j, M in enumerate((64, 256)):
            ax = axes[i, j]
            style_grid(ax)
            qms = sorted({r["qm"] for r in rows if r["channel"] == ch and r["M"] == M})
            ticks = [(qm, m) for qm in qms for m in mods[qm][1]]
            pos = {t: k for k, t in enumerate(ticks)}
            for det in DEEPMIMO_FIG_DETECTORS:
                col, ls, mk = STYLES[det]
                first = True
                for qm in qms:
                    r = by.get((ch, M, qm, det), {})
                    xs = [pos[(qm, m)] for m in mods[qm][1]]
                    ys = [r.get(f"mcs{m}_db") for m in mods[qm][1]]
                    ys = [np.nan if v is None else v for v in ys]
                    if np.all(np.isnan(ys)):
                        continue
                    crossings_plotted += int(np.sum(~np.isnan(ys)))
                    ax.plot(xs, ys, linestyle=ls, marker=mk, color=col, lw=1.6, ms=5.2,
                            markeredgecolor="white", markeredgewidth=0.4,
                            label=DEEPMIMO_FIG_LABEL.get(det, det) if first else None)
                    first = False
            for k in range(1, len(qms)):
                ax.axvline(3 * k - 0.5, color="#9aa3ab", lw=0.8)
            for k, qm in enumerate(qms):
                ax.text(3 * k + 1, 1.0, mods[qm][0], transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=9.2)
            ax.set_xticks(range(len(ticks)))
            ax.set_xticklabels([str(m) for _, m in ticks])
            ax.set_xlim(-0.5, len(ticks) - 0.5)
            ax.set_title(rf"({next(tag)}) {cname} ${M}\times 16$", pad=15, fontsize=9.8)
    for ax in axes[1, :]:
        ax.set_xlabel("MCS index (TS 38.214 Table 5.1.3.1-1)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Required SNR at $10\%$ BLER [dB]")
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9.4, bbox_to_anchor=(0.5, 1.09),
               frameon=True, columnspacing=1.15)
    fig.tight_layout()
    save_fig(fig, "fig_deepmimo_required_snr")

    # 3. Paired estimator change (1 x 2)
    known = load_json_safe(DEEPMIMO_KNOWN_PDP) or []
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    dets = ["LMMSE", "EP", "LFSD", "FlexCore"]
    mcs_list = [10, 13, 16]
    pairs_plotted = 0
    for ax, (ch, cname), t in zip(axes, chans, "ab"):
        style_grid(ax)
        ax.axhline(0.0, color="#444444", lw=0.9)
        for d_i, det in enumerate(dets):
            col, _, mk = STYLES[det]
            for M, filled in ((64, True), (256, False)):
                r = next((x for x in known if x["channel"] == ch and x["M"] == M and x["detector"] == det), None)
                if r is None:
                    continue
                xs, ys = [], []
                for k, m in enumerate(mcs_list):
                    v = r.get(f"mcs{m}_delta_db")
                    if v is not None:
                        xs.append(k + (d_i - 1.5) * 0.14 + (0.03 if M == 256 else -0.03))
                        ys.append(v)
                pairs_plotted += len(ys)
                ax.plot(xs, ys, linestyle="none", marker=mk, ms=6.2, color=col,
                        markerfacecolor=col if filled else "white", markeredgewidth=1.2,
                        label=f"{det}, ${M}\\times 16$")
        ax.set_xticks(range(len(mcs_list)))
        ax.set_xticklabels([f"16-QAM MCS {m}" for m in mcs_list])
        ax.set_xlim(-0.6, len(mcs_list) - 0.4)
        ax.set_title(f"({t}) {cname} groups", fontsize=9.8)
    axes[0].set_ylabel(r"$\Delta_{\mathrm{est}}$ = zero prior $-$ known PDP [dB]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9.2, bbox_to_anchor=(0.5, 1.15), frameon=True,
               columnspacing=1.15)
    fig.tight_layout()
    save_fig(fig, "fig_deepmimo_estimator")
    audit["deepmimo_figures"] = {"waterfall_curves": plotted, "required_snr_points": crossings_plotted,
                                 "estimator_pairs": pairs_plotted}


def _fmt_thresh_or_floor(rec: dict, mcs: int, best: float | None = None) -> str:
    """Format a 10% BLER threshold in dB, or italic lowest observed BLER@SNR if unbracketed."""
    val = rec.get(f"mcs{mcs}_db")
    if val is not None:
        return fmt_db(float(val), best, decimals=2)
    lb = rec.get(f"mcs{mcs}_lowest_bler")
    ls = rec.get(f"mcs{mcs}_lowest_snr")
    if lb is not None and ls is not None:
        if lb == 0.0:
            return rf"$<${_snr_tag(float(ls))}"
        return rf"\textit{{{100.0 * float(lb):.1f}\%@{_snr_tag(float(ls))}}}"
    return r"\textit{---}"


def build_mmse_irc_and_interference(audit: dict) -> None:
    """Build single-cell MMSE-IRC comparison table + colored-interference all-methods figure & table."""
    vlsi = load_json_safe(DATA_DIR / "vlsi_complexity.json") or {}
    irc_rows = load_json_safe(MMSE_IRC_DIR / "mmse_irc_crossings.json") or []
    intf_doc = load_json_safe(INTERFERENCE_DIR / "interference_summary.json") or {}
    by_all = _load_all_crossings_map()
    by_irc = {(r["channel"], r["M"], r["U"], r["qm"], r["detector"]): r for r in irc_rows}

    # 1. Paired 18-scenario single-cell comparison table `tab_mmse_irc_singlecell.tex`
    sc_specs = [
        ("CDL-C", "cdl_c", "4x3", 4, 3, 4, 13, "16Q (13)"),
        ("CDL-A", "cdl_a", "16x8", 16, 8, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "16x8", 16, 8, 4, 13, "16Q (13)"),
        ("CDL-D", "cdl_d", "16x8", 16, 8, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "64x16", 64, 16, 4, 10, "16Q (10)"),
        ("CDL-C", "cdl_c", "64x16", 64, 16, 4, 16, "16Q (16)"),
        ("CDL-C", "cdl_c", "64x16_q6", 64, 16, 6, 20, "64Q (20)"),
        ("CDL-D", "cdl_d", "64x16_q6", 64, 16, 6, 20, "64Q (20)"),
        ("UMa", "uma_nlos", "64x16_q2", 64, 16, 2, 6, "QPSK (6)"),
        ("DeepMIMO LOS", "deepmimo_los", "64x16", 64, 16, 4, 13, "16Q (13)"),
        ("DeepMIMO NLOS", "deepmimo_nlos", "64x16", 64, 16, 4, 13, "16Q (13)"),
        ("DeepMIMO NLOS", "deepmimo_nlos", "256x16", 256, 16, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "256x24_q6", 256, 24, 6, 20, "64Q (20)"),
        ("CDL-D", "cdl_d", "256x24", 256, 24, 4, 16, "16Q (16)"),
        ("UMa", "uma_nlos", "256x24", 256, 24, 4, 13, "16Q (13)"),
        ("CDL-C", "cdl_c", "256x48", 256, 48, 4, 16, "16Q (16)"),
        ("CDL-C", "cdl_c", "16x16_q2", 16, 16, 2, 6, "QPSK (6)"),
        ("DeepMIMO LOS", "deepmimo_los", "16x16_q2", 16, 16, 2, 6, "QPSK (6)"),
    ]
    tl = [
        r"\begin{tabular}{@{}lllrrrrrrr@{}}",
        r"\toprule",
        r"Channel & $M\times U$ & Mod.\ (MCS) & \texttt{LMMSE} & \texttt{Diag-DMRS} & \texttt{IRC (RBLW)} & \texttt{IRC (OAS)} & \texttt{IRC (OAS+MSE)} & $\Delta_{\mathrm{OAS-LMMSE}}$ & Cost (\texttt{IRC}/\texttt{LMMSE}) \\",
        r" &  &  & [dB] & [dB] & [dB] & [dB] & [dB] & [dB] & [CMAC/RE] \\",
        r"\midrule",
    ]
    penalties_oas = []
    penalties_cal = []
    for ch_disp, ch, vkey, M, U, qm, mcs, mlbl in sc_specs:
        r_lm = by_all.get((ch, M, U, qm, "LMMSE")) or by_irc.get((ch, M, U, qm, "LMMSE")) or {}
        r_dg = by_irc.get((ch, M, U, qm, "Diag-MMSE (DMRS)")) or {}
        r_rb = by_irc.get((ch, M, U, qm, "MMSE-IRC (RBLW)")) or {}
        r_oa = by_irc.get((ch, M, U, qm, "MMSE-IRC (OAS)")) or {}
        r_cm = by_irc.get((ch, M, U, qm, "MMSE-IRC (OAS+MSE)")) or {}
        vals = [r.get(f"mcs{mcs}_db") for r in (r_lm, r_dg, r_rb, r_oa, r_cm) if r.get(f"mcs{mcs}_db") is not None]
        best = min(vals) if vals else None
        s_lm = r_lm.get(f"mcs{mcs}_db")
        s_oa = r_oa.get(f"mcs{mcs}_db")
        s_cm = r_cm.get(f"mcs{mcs}_db")
        if s_lm is not None and s_oa is not None:
            pen = round(float(s_oa) - float(s_lm), 2)
            penalties_oas.append(pen)
            d_str = fmt_db(pen, signed=True, decimals=2)
        else:
            d_str = r"\textit{unbr.}"
        if s_lm is not None and s_cm is not None:
            penalties_cal.append(round(float(s_cm) - float(s_lm), 2))
        sc_v = vlsi.get("scenarios", {}).get(vkey, {}).get("methods", {})
        c_lm = sc_v.get("LMMSE", {}).get("total_cmacs_per_re", 0.0)
        c_irc = sc_v.get("MMSE-IRC", {}).get("total_cmacs_per_re", 0.0)
        ratio = (c_irc / c_lm) if c_lm > 0 else 0.0
        cost_str = f"{_fmt_k(c_irc)} / {_fmt_k(c_lm)} (${ratio:.1f}\\times$)"
        tl.append(
            f"    {ch_disp} & ${M}\\times {U}$ & {mlbl} & "
            f"{_fmt_thresh_or_floor(r_lm, mcs, best)} & {_fmt_thresh_or_floor(r_dg, mcs, best)} & "
            f"{_fmt_thresh_or_floor(r_rb, mcs, best)} & {_fmt_thresh_or_floor(r_oa, mcs, best)} & "
            f"{_fmt_thresh_or_floor(r_cm, mcs, best)} & {d_str} & {cost_str} \\\\"
        )
    tl.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_mmse_irc_singlecell.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")

    # 2. Colored-interference & noise-model figure `fig_interference_all_methods` + table `tab_interference_all_methods`
    scens = intf_doc.get("scenarios", {})
    s16 = scens.get("16x8_2intf_m3dB", {})
    s64 = scens.get("64x16_2intf_0dB", {})
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.3))

    def _plot_intf_curves(ax: plt.Axes, scen: dict, series: list[tuple[str, str, str, str, str]], mcs: int = 13) -> None:
        style_grid(ax)
        ax.axhline(0.10, color="#6c757d", linestyle=":", lw=1.0, zorder=1)
        arms = scen.get("arms", {})
        for arm_key, label, col, ls, mk in series:
            pts_map = arms.get(arm_key, {}).get("curve_by_mcs", {}).get(str(mcs), {})
            if not pts_map:
                continue
            pts_norm = {float(k): float(v) for k, v in pts_map.items()}
            xs = sorted(pts_norm)
            ys = [np.nan if pts_norm[x] <= 0.0 else pts_norm[x] for x in xs]
            ax.semilogy(xs, ys, color=col, linestyle=ls, marker=mk, ms=4.8, lw=1.45, label=label)
        ax.set_ylim(2e-3, 1.15)
        ax.set_yticks([1e-2, 1e-1, 1.0])
        ax.set_yticklabels([r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$"])

    noise_series = [
        ("Quiet-Guard Scalar + LMMSE", "Quiet-Guard + LMMSE (N1)", "#868e96", "--", "o"),
        ("In-Band Scalar + LMMSE", "In-Band Scalar + LMMSE (N2)", "#495057", "-.", "s"),
        ("In-Band + cuPHY Diag-MMSE (DMRS)", "Diag-MMSE DMRS (N3)", "#a67c00", ":", "v"),
        ("Quiet-Guard + cuPHY MMSE-IRC (OAS)", "Quiet-Guard + IRC OAS", "#e67700", "--", "^"),
        ("In-Band + cuPHY MMSE-IRC (Unshrunk)", "In-Band + IRC Unshrunk (N4)", "#d6336c", ":", "X"),
        ("In-Band + cuPHY MMSE-IRC (OAS)", "In-Band + IRC OAS (N5)", "#2b8a3e", "--", "P"),
        ("Calibrated MMSE-IRC (OAS+MSE)", "Pilot IRC OAS+MSE (N6)", "#0b7285", "-", "D"),
        ("Decision-Directed MMSE-IRC (DD-Data+MSE)", "Data IRC DD-Data+MSE (E3)", "#1864ab", "-.", "*"),
    ]
    det_series = [
        ("Quiet-Guard Scalar + FlexCore (Unwhitened)", "Unwhitened FlexCore", "#adb5bd", ":", "D"),
        ("Prewhitened (OAS+MSE) + AMP", "PreW + AMP", "#d6336c", ":", "X"),
        ("Prewhitened (OAS+MSE) + GS-LMMSE (T=8)", "PreW + GS-8", "#087f5b", "-.", "v"),
        ("Prewhitened (OAS+MSE) + CG-LMMSE (T=8)", "PreW + CG-8", "#6c4f1d", "-.", "^"),
        ("Prewhitened (OAS+MSE) + LMMSE", "PreW + LMMSE (IRC)", "#2b8a3e", "--", "o"),
        ("Prewhitened (OAS+MSE) + STS-SD", "PreW + STS-SD", "#9c36b5", ":", "h"),
        ("Prewhitened (OAS+MSE) + SVD-OAMP", "PreW + SVD-OAMP", "#e67700", "--", "d"),
        ("Prewhitened (OAS+MSE) + EP", "PreW + EP", "#c92a2a", "-", "s"),
        ("Prewhitened (OAS+MSE) + SUMIS", "PreW + SUMIS", "#7b4ea3", "-", "p"),
        ("Prewhitened (OAS+MSE) + K-best", "PreW + K-best", "#1b8a3d", "-.", ">"),
        ("Prewhitened (OAS+MSE) + LFSD", "PreW + LFSD", "#0a7e8c", "--", "<"),
        ("Prewhitened (OAS+MSE) + FlexCore", "PreW + FlexCore", "#005f99", "-", "D"),
    ]

    _plot_intf_curves(axes[0, 0], s16, noise_series, mcs=13)
    axes[0, 0].set_title(r"(a) Noise/Cov. Models: $16\times 8$ CDL-C ($2$ Intf., $\mathrm{SIR}\!=\!0$ dB)", fontsize=9.5)
    axes[0, 0].set_ylabel("Coded BLER (16-QAM MCS 13)")
    axes[0, 0].legend(loc="lower left", fontsize=7.3, ncol=1)

    _plot_intf_curves(axes[0, 1], s16, det_series, mcs=13)
    axes[0, 1].set_title(r"(b) All Detectors (OAS+MSE PreW): $16\times 8$ CDL-C ($\mathrm{SIR}\!=\!0$ dB)", fontsize=9.5)
    axes[0, 1].legend(loc="lower left", fontsize=7.1, ncol=2, columnspacing=0.8)

    _plot_intf_curves(axes[1, 0], s64, noise_series, mcs=13)
    axes[1, 0].set_title(r"(c) Noise/Cov. Models ($T_{\mathrm{p}}\!=\!24\!<\!M\!=\!64$): $64\times 16$ ($\mathrm{SIR}\!=\!-3$ dB)", fontsize=9.5)
    axes[1, 0].set_ylabel("Coded BLER (16-QAM MCS 13)")
    axes[1, 0].set_xlabel("Desired Per-UE Thermal SNR [dB]")

    _plot_intf_curves(axes[1, 1], s64, det_series, mcs=13)
    axes[1, 1].set_title(r"(d) All Detectors (OAS+MSE PreW): $64\times 16$ CDL-C ($\mathrm{SIR}\!=\!-3$ dB)", fontsize=9.5)
    axes[1, 1].set_xlabel("Desired Per-UE Thermal SNR [dB]")

    fig.tight_layout()
    save_fig(fig, "fig_interference_all_methods")

    # Build combined LaTeX table `tab_interference_all_methods.tex`
    table_arms = [
        ("Quiet-Guard Scalar + LMMSE", r"N1: Quiet-Guard + \texttt{LMMSE} (Unwhitened)"),
        ("Quiet-Guard Scalar + EP (Unwhitened)", r"N1: Quiet-Guard + \texttt{EP} (Unwhitened)"),
        ("Quiet-Guard Scalar + FlexCore (Unwhitened)", r"N1: Quiet-Guard + \texttt{FlexCore} (Unwhitened)"),
        ("Quiet-Guard + cuPHY MMSE-IRC (OAS)", r"N1+N5: Quiet-Guard SBL + \texttt{MMSE-IRC (OAS)}"),
        ("In-Band Scalar + LMMSE", r"N2: In-Band Scalar + \texttt{LMMSE} (Unwhitened)"),
        ("In-Band + cuPHY Diag-MMSE (DMRS)", r"N3: In-Band + \texttt{Diag-MMSE (DMRS)}"),
        ("In-Band + cuPHY MMSE-IRC (Unshrunk)", r"N4: In-Band + \texttt{MMSE-IRC (Unshrunk)}"),
        ("In-Band + cuPHY MMSE-IRC (RBLW)", r"N5: In-Band + \texttt{MMSE-IRC (RBLW)}"),
        ("In-Band + cuPHY MMSE-IRC (OAS)", r"N5: In-Band + \texttt{MMSE-IRC (OAS)}"),
        ("Calibrated MMSE-IRC (OAS+MSE)", r"N6: Calibrated \texttt{MMSE-IRC (OAS+MSE)}"),
        ("Signal-Cov Sub MMSE-IRC (SigCov-Sub+MSE)", r"E1: Signal-Cov.\ \texttt{MMSE-IRC (SigCov-Sub+MSE)}"),
        ("Subspace-Ryy MMSE-IRC (Subspace-Ryy+MSE)", r"E2: Blind Subspace \texttt{MMSE-IRC (Subspace-Ryy+MSE)}"),
        ("Decision-Directed MMSE-IRC (DD-Data+MSE)", r"E3: Data-Aided \texttt{MMSE-IRC (DD-Data+MSE)}"),
        ("MIDRULE", ""),
        ("Prewhitened (OAS+MSE) + AMP", r"PreW (\texttt{OAS+MSE}) + \texttt{AMP} ($I\!=\!6$)"),
        ("Prewhitened (OAS+MSE) + GS-LMMSE (T=8)", r"PreW (\texttt{OAS+MSE}) + \texttt{GS-LMMSE} ($T\!=\!8$)"),
        ("Prewhitened (OAS+MSE) + CG-LMMSE (T=8)", r"PreW (\texttt{OAS+MSE}) + \texttt{CG-LMMSE} ($T\!=\!8$)"),
        ("Prewhitened (OAS+MSE) + LMMSE", r"PreW (\texttt{OAS+MSE}) + \texttt{LMMSE} ($\equiv$ N6)"),
        ("Prewhitened (OAS+MSE) + STS-SD", r"PreW (\texttt{OAS+MSE}) + \texttt{STS-SD} ($B\!=\!256$)"),
        ("Prewhitened (OAS+MSE) + SVD-OAMP", r"PreW (\texttt{OAS+MSE}) + \texttt{SVD-OAMP} ($I\!=\!6$)"),
        ("Prewhitened (OAS+MSE) + EP", r"PreW (\texttt{OAS+MSE}) + \texttt{EP} ($I\!=\!6$)"),
        ("Prewhitened (OAS+MSE) + SUMIS", r"PreW (\texttt{OAS+MSE}) + \texttt{SUMIS} ($n_s\!=\!3$)"),
        ("Prewhitened (OAS+MSE) + K-best", r"PreW (\texttt{OAS+MSE}) + \texttt{K-best} ($K\!=\!32$)"),
        ("Prewhitened (OAS+MSE) + LFSD", r"PreW (\texttt{OAS+MSE}) + \texttt{LFSD} ($L_f\!=\!2$)"),
        ("Prewhitened (OAS+MSE) + FlexCore", r"PreW (\texttt{OAS+MSE}) + \texttt{FlexCore} ($P\!=\!128$)"),
    ]
    a16 = s16.get("arms", {})
    a64 = s64.get("arms", {})
    best16 = {
        m: min((float(a16[k][f"mcs{m}_db"]) for k, _ in table_arms if k in a16 and a16[k].get(f"mcs{m}_db") is not None), default=None)
        for m in (10, 13, 16)
    }
    best64 = {
        m: min((float(a64[k][f"mcs{m}_db"]) for k, _ in table_arms if k in a64 and a64[k].get(f"mcs{m}_db") is not None), default=None)
        for m in (10, 13, 16)
    }
    itl = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{$16\times 8$ \texttt{CDL-C} ($2$ Intf., $\mathrm{SIR}\!=\!0$~dB)} & \multicolumn{3}{c}{$64\times 16$ \texttt{CDL-C} ($2$ Intf., $\mathrm{SIR}\!=\!-3$~dB, $T_{\mathrm{p}}\!<\!M$)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Noise Model / Pre-Whitened Detector & MCS~10 & MCS~13 & MCS~16 & MCS~10 & MCS~13 & MCS~16 \\",
        r"\midrule",
    ]
    for k, disp in table_arms:
        if k == "MIDRULE":
            itl.append(r"\midrule")
            continue
        r16 = a16.get(k, {})
        r64 = a64.get(k, {})
        c16 = [_fmt_thresh_or_floor(r16, m, best16[m]) for m in (10, 13, 16)]
        c64 = [_fmt_thresh_or_floor(r64, m, best64[m]) for m in (10, 13, 16)]
        itl.append(f"    {disp} & {c16[0]} & {c16[1]} & {c16[2]} & {c64[0]} & {c64[1]} & {c64[2]} \\\\")
    itl.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_interference_all_methods.tex").write_text("\n".join(itl) + "\n", encoding="utf-8")

    # 3. Coherent pilot-contamination table `tab_pilot_contamination.tex`
    scoh = scens.get("64x16_2intf_m4p5dB_coherent", {})
    acoh = scoh.get("arms", {})
    coh_table_arms = [
        ("Unwhitened LMMSE", r"N1: Unwhitened \texttt{LMMSE} (Scalar Noise)"),
        ("Baseline DM-RS MMSE-IRC (OAS)", r"N5: Baseline Pilot-Residual \texttt{MMSE-IRC (OAS)}"),
        ("Calibrated DM-RS MMSE-IRC (OAS+MSE)", r"N6: Calibrated Pilot-Residual \texttt{MMSE-IRC (OAS+MSE)}"),
        ("Subspace-Ryy MMSE-IRC (Subspace-Ryy+MSE)", r"E2: Blind Subspace \texttt{MMSE-IRC (Subspace-Ryy+MSE)}"),
        ("Signal-Cov Sub MMSE-IRC (SigCov-Sub+MSE)", r"E1: Signal-Cov.\ Sub.\ \texttt{MMSE-IRC (SigCov-Sub+MSE)}"),
        ("Decision-Directed MMSE-IRC (DD-Data+MSE)", r"E3: Two-Pass Data-Aided \texttt{MMSE-IRC (DD-Data+MSE)}"),
        ("MIDRULE", ""),
        ("PreW (DM-RS OAS+MSE) + SVD-OAMP", r"PreW (\texttt{DM-RS OAS+MSE}) + \texttt{SVD-OAMP} ($I\!=\!6$)"),
        ("PreW (DM-RS OAS+MSE) + EP", r"PreW (\texttt{DM-RS OAS+MSE}) + \texttt{EP} ($I\!=\!6$)"),
        ("PreW (DM-RS OAS+MSE) + K-best", r"PreW (\texttt{DM-RS OAS+MSE}) + \texttt{K-best} ($K\!=\!32$)"),
        ("PreW (DM-RS OAS+MSE) + LFSD", r"PreW (\texttt{DM-RS OAS+MSE}) + \texttt{LFSD} ($L_f\!=\!2$)"),
        ("PreW (DM-RS OAS+MSE) + FlexCore", r"PreW (\texttt{DM-RS OAS+MSE}) + \texttt{FlexCore} ($P\!=\!128$)"),
        ("MIDRULE", ""),
        ("PreW (DD-Data+MSE) + SVD-OAMP", r"PreW (\texttt{DD-Data+MSE}) + \texttt{SVD-OAMP} ($I\!=\!6$)"),
        ("PreW (DD-Data+MSE) + EP", r"PreW (\texttt{DD-Data+MSE}) + \texttt{EP} ($I\!=\!6$)"),
        ("PreW (DD-Data+MSE) + K-best", r"PreW (\texttt{DD-Data+MSE}) + \texttt{K-best} ($K\!=\!32$)"),
        ("PreW (DD-Data+MSE) + LFSD", r"PreW (\texttt{DD-Data+MSE}) + \texttt{LFSD} ($L_f\!=\!2$)"),
        ("PreW (DD-Data+MSE) + FlexCore", r"PreW (\texttt{DD-Data+MSE}) + \texttt{FlexCore} ($P\!=\!128$)"),
    ]
    best_coh = {
        m: min((float(acoh[k][f"mcs{m}_db"]) for k, _ in coh_table_arms if k in acoh and acoh[k].get(f"mcs{m}_db") is not None), default=None)
        for m in (10, 13, 16)
    }
    ctl = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Covariance Estimator / Pre-Whitened Detector & MCS~10 [dB] & MCS~13 [dB] & MCS~16 [dB] \\",
        r"\midrule",
    ]
    for k, disp in coh_table_arms:
        if k == "MIDRULE":
            ctl.append(r"\midrule")
            continue
        rc = acoh.get(k, {})
        cc = [_fmt_thresh_or_floor(rc, m, best_coh[m]) for m in (10, 13, 16)]
        ctl.append(f"    {disp} & {cc[0]} & {cc[1]} & {cc[2]} \\\\")
    ctl.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_pilot_contamination.tex").write_text("\n".join(ctl) + "\n", encoding="utf-8")

    audit["mmse_irc_singlecell"] = {
        "paired_scenarios": len(sc_specs),
        "oas_vs_lmmse_penalty_db_min_median_max": (
            [round(min(penalties_oas), 2), round(float(np.median(penalties_oas)), 2), round(max(penalties_oas), 2)]
            if penalties_oas else []
        ),
        "oas_mse_vs_lmmse_penalty_db_min_median_max": (
            [round(min(penalties_cal), 2), round(float(np.median(penalties_cal)), 2), round(max(penalties_cal), 2)]
            if penalties_cal else []
        ),
    }


EXPECTED_FIGURES = [
    "fig_calibration_paradox", "fig_correlation_breakdown", "fig_csi_perfect_vs_estimated",
    "fig_ldpc_spa_vs_minsum", "fig_stageA_pareto", "fig_stageB_jacobian", "fig_stageC_scaling_gain",
    "fig_stageC_waterfalls", "fig_stageD_channels", "fig_vlsi_pareto", "fig_pareto_regimes",
    "fig_pareto_extremes", "fig_deepmimo_waterfalls", "fig_deepmimo_required_snr", "fig_deepmimo_estimator",
    "fig_interference_all_methods",
]
EXPECTED_TABLES = [
    "tab_additions_summary", "tab_csi_comparison", "tab_iid_knee", "tab_stageA_decoder",
    "tab_stageB_jacobian", "tab_stageC_cdlc", "tab_stageC_uma", "tab_stageD_channels",
    "tab_estimator_loss", "tab_deepmimo_los", "tab_deepmimo_nlos", "tab_pareto_frontiers",
    "tab_mmse_irc_singlecell", "tab_interference_all_methods", "tab_pilot_contamination",
]
REQUIRED_INPUTS = [
    PHASE1_OLD_DIR, PHASE1_NEW_DIR, STAGE_A_DIR / "stageA_crossings.json",
    STAGE_B_DIR, STAGE_C_DIR / "stageC_crossings.json", STAGE_D_DIR / "stageD_crossings.json",
    ADD_DIR / "additions_crossings.json", IID_KNEE_DIR / "iid_knee_crossings.json",
    DIAG_SWEEP_DIR, DATA_DIR / "vlsi_complexity.json", DEEPMIMO_DIR / "deepmimo_crossings.json",
    MMSE_IRC_DIR / "mmse_irc_crossings.json", INTERFERENCE_DIR / "interference_summary.json",
    *KNOWN_PDP_CROSSINGS.values(), DEEPMIMO_KNOWN_PDP,
]


def main() -> None:
    """Build every figure and table into a staging directory, verify, then publish.

    Missing inputs stop the build before anything is written. If any expected
    figure (PDF and PNG) or table is not produced, the build fails and the
    published figures/tables are left unchanged.
    """
    global FIG_DIR, TAB_DIR
    missing = [str(p.relative_to(ROOT)) for p in REQUIRED_INPUTS
               if not p.exists() or (p.is_dir() and not any(p.iterdir()))]
    if missing:
        sys.exit("Missing required inputs (run from the full workspace):\n  " + "\n  ".join(missing))
    final_fig, final_tab = FIG_DIR, TAB_DIR
    with tempfile.TemporaryDirectory(dir=ZENODO, prefix="build_staging_") as staging:
        FIG_DIR, TAB_DIR = Path(staging) / "figures", Path(staging) / "tables"
        FIG_DIR.mkdir()
        TAB_DIR.mkdir()
        CURVE_SOURCES.clear()
        audit: dict = {}
        try:
            build_calibration_paradox(audit)
            build_csi_comparison(audit)
            build_stageA(audit)
            build_stageB(audit)
            build_stageC(audit)
            build_stageD_and_additions(audit)
            build_vlsi_pareto(audit)
            build_regime_pareto_atlas(audit)
            build_estimator_loss(audit)
            build_deepmimo(audit)
            build_deepmimo_figures(audit)
            build_mmse_irc_and_interference(audit)
        finally:
            FIG_DIR, TAB_DIR = final_fig, final_tab
        staged_fig, staged_tab = Path(staging) / "figures", Path(staging) / "tables"
        absent = [f"{f}.{ext}" for f in EXPECTED_FIGURES for ext in ("pdf", "png")
                  if not (staged_fig / f"{f}.{ext}").exists()]
        absent += [f"{t}.tex" for t in EXPECTED_TABLES if not (staged_tab / f"{t}.tex").exists()]
        if absent:
            sys.exit("Incomplete build; published assets left unchanged. Not produced:\n  " + "\n  ".join(absent))
        final_fig.mkdir(parents=True, exist_ok=True)
        final_tab.mkdir(parents=True, exist_ok=True)
        for src in staged_fig.iterdir():
            shutil.copy2(src, final_fig / src.name)
        for src in staged_tab.iterdir():
            shutil.copy2(src, final_tab / src.name)
    audit["curve_records_selected"] = len(CURVE_SOURCES)
    (DATA_DIR / "curve_sources.json").write_text(json.dumps(
        sorted(CURVE_SOURCES, key=lambda r: (r["folder"], r["detector"], r["mcs"], r["snr_db"])), indent=0) + "\n",
        encoding="utf-8")
    (DATA_DIR / "report_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Completed: {len(EXPECTED_FIGURES)} figures and {len(EXPECTED_TABLES)} tables verified and published.")


if __name__ == "__main__":
    main()
