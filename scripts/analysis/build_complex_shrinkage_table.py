"""Export the paired real- vs complex-moment RBLW/OAS shrinkage comparison.

Reads `matlab/results/nr_uplink_complex_shrinkage_2026-12-11_npeb/complex_shrinkage_summary.json`
(written by `scripts/campaigns/run_uplink_complex_shrinkage_study.py`), copies it to
`results/data/complex_shrinkage_summary.json`, and writes `results/data/tables/tab_complex_shrinkage.tex`
for uncoordinated interference (16x8, 64x16): linear front ends, all detectors behind
`OAS+MSE` pre-whitening, and (64x16 only) six detectors behind `DD-Data+MSE` pre-whitening.
The coherent pilot-reuse comparison is reported in the text from the same JSON.

Each cell reads `real / complex`: a 10%-BLER SNR threshold in dB, or, in italics, the
lowest BLER observed on the tested grid when 10% is never reached. The complex entry is
bold when it improves on the real one by at least 0.10 dB (or lowers the floor by at
least one percentage point, or newly reaches 10% BLER).

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate license from the author.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
SOURCE = ROOT / "matlab" / "results" / "nr_uplink_complex_shrinkage_2026-12-11_npeb" / "complex_shrinkage_summary.json"
DATA_DIR = ZENODO / "data"
TABLES = DATA_DIR / "tables"

UNCOORDINATED = ["16x8_2intf_m3dB", "64x16_2intf_0dB"]

LINEAR_ROWS = [
    ("inband_cov_models", "MMSE-IRC (RBLW)", r"N5: \texttt{MMSE-IRC (RBLW)}"),
    ("inband_cov_models", "MMSE-IRC (OAS)", r"N5: \texttt{MMSE-IRC (OAS)}"),
    ("inband_cov_models", "MMSE-IRC (RBLW+MSE)", r"N6: \texttt{MMSE-IRC (RBLW+MSE)}"),
    ("inband_cov_models", "MMSE-IRC (OAS+MSE)", r"N6: \texttt{MMSE-IRC (OAS+MSE)}"),
    ("prior_art_cov_models", "MMSE-IRC (SigCov-Sub+MSE)", r"E1: \texttt{MMSE-IRC (SigCov-Sub+MSE)}"),
    ("prior_art_cov_models", "MMSE-IRC (Subspace-Ryy+MSE)", r"E2: \texttt{MMSE-IRC (Subspace-Ryy+MSE)}"),
    ("prior_art_cov_models", "MMSE-IRC (DD-Data+MSE)", r"E3: \texttt{MMSE-IRC (DD-Data+MSE)}"),
]
DETECTOR_LABELS = {
    "LMMSE": r"\texttt{LMMSE}",
    "CG-LMMSE": r"\texttt{CG-LMMSE} ($T\!=\!8$)",
    "GS-LMMSE": r"\texttt{GS-LMMSE} ($T\!=\!8$)",
    "AMP": r"\texttt{AMP} ($I\!=\!6$)",
    "OAMP": r"\texttt{SVD-OAMP} ($I\!=\!6$)",
    "EP": r"\texttt{EP} ($I\!=\!6$)",
    "SUMIS": r"\texttt{SUMIS}",
    "STS-SD": r"\texttt{STS-SD} ($B\!=\!256$)",
    "K-best": r"\texttt{K-best}",
    "LFSD": r"\texttt{LFSD}",
    "FlexCore": r"\texttt{FlexCore}",
}
DETECTOR_ORDER = ["LMMSE", "CG-LMMSE", "GS-LMMSE", "AMP", "OAMP", "EP", "SUMIS", "STS-SD", "K-best", "LFSD", "FlexCore"]


def fmt(entry: dict) -> str:
    if entry.get("snr_db") is not None:
        return f"{entry['snr_db']:.2f}"
    if "lowest_bler" in entry:
        return rf"\textit{{{100 * entry['lowest_bler']:.1f}\%}}"
    return "--"


def improved(real: dict, cplx: dict) -> bool:
    r, c = real.get("snr_db"), cplx.get("snr_db")
    if r is not None and c is not None:
        return c <= r - 0.10
    if r is None and c is not None:
        return True
    if r is None and c is None and "lowest_bler" in real and "lowest_bler" in cplx:
        return cplx["lowest_bler"] <= real["lowest_bler"] - 0.01
    return False


def cell(row: dict | None, mcs: int) -> str:
    if row is None:
        return "--"
    item = row[f"mcs{mcs}"]
    c = fmt(item["complex"])
    if improved(item["real"], item["complex"]):
        c = rf"\textbf{{{c}}}" if not c.startswith(r"\textit") else rf"\textbf{{\textit{{{c[8:-1]}}}}}"
    return f"{fmt(item['real'])} / {c}"


def build_tables(summary: dict) -> None:
    scen = summary["scenarios"]
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{$16\times 8$, $T_{\mathrm{p}} = 24 > M$} & \multicolumn{3}{c}{$64\times 16$, $T_{\mathrm{p}} = 24 < M$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Front End / Pre-Whitened Detector & MCS~10 & MCS~13 & MCS~16 & MCS~10 & MCS~13 & MCS~16 \\",
        r"\midrule",
    ]
    for group, name, label in LINEAR_ROWS:
        rows = [scen.get(t, {}).get(f"{group} :: {name}") for t in UNCOORDINATED]
        cells = [cell(r, m) for r in rows for m in (10, 13, 16)]
        lines.append("    " + label + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for det in DETECTOR_ORDER:
        rows = [scen.get(t, {}).get(f"prewhitened_all_methods :: {det}") for t in UNCOORDINATED]
        if all(r is None for r in rows):
            continue
        cells = [cell(r, m) for r in rows for m in (10, 13, 16)]
        lines.append(r"    PreW (\texttt{OAS+MSE}) + " + DETECTOR_LABELS[det] + " & " + " & ".join(cells) + r" \\")
    dd_dets = ["LMMSE", "OAMP", "EP", "K-best", "LFSD", "FlexCore"]
    dd_rows = [scen.get(UNCOORDINATED[1], {}).get(f"prew_dd_oas_mse :: {det}") for det in dd_dets]
    if any(r is not None for r in dd_rows):
        lines.append(r"\midrule")
        for det, r in zip(dd_dets, dd_rows):
            if r is None:
                continue
            cells = ["--"] * 3 + [cell(r, m) for m in (10, 13, 16)]
            lines.append(r"    PreW (\texttt{DD-Data+MSE}) + " + DETECTOR_LABELS[det] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (TABLES / "tab_complex_shrinkage.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    summary = json.loads(SOURCE.read_text(encoding="utf-8"))
    shutil.copyfile(SOURCE, DATA_DIR / "complex_shrinkage_summary.json")
    build_tables(summary)
    print("Wrote results/data/complex_shrinkage_summary.json and results/data/tables/tab_complex_shrinkage.tex")


if __name__ == "__main__":
    main()
