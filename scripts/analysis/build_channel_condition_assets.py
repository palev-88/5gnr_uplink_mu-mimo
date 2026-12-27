"""Export channel condition numbers of the evaluated realizations and the detector regimes.

Reads `matlab/results/nr_uplink_channel_condition_2026-12-12/condition_summary.json`
(written by `scripts/campaigns/run_uplink_channel_condition.py`, which regenerates the campaigns'
exact true channels and verifies them against the stored diagnostics), copies it to
`results/data/channel_condition_summary.json`, and writes:

- `results/data/tables/tab_channel_condition.tex`: median and 10th-90th percentile of the per-slot
  kappa(H^H H) in dB (median over the 24 grant tones) for every evaluated scenario.
- `results/data/tables/tab_condition_terciles.tex`: for representative scenarios at the MCS where most detectors reach 10% BLER,
  each detector's 10%-BLER threshold on all slots and its shift between the
  best-conditioned and worst-conditioned third of the same slots.
- `results/figures/fig_condition_regimes.pdf/.png`: the SNR loss of each detector family to the
  best tested detector at 10% BLER (the campaigns' published crossings, every scenario and
  MCS), against the scenario's median kappa(H^H H).
- `results/figures/fig_condition_quintiles.pdf/.png`: for four scenarios, each detector's BLER on
  the slots of each kappa quintile at one SNR (the grid point simulated for most detectors).

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate license from the author.
"""
from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
SOURCE = ROOT / "matlab" / "results" / "nr_uplink_channel_condition_2026-12-12" / "condition_summary.json"
DATA_DIR = ZENODO / "data"
TABLES = DATA_DIR / "tables"
FIG_DIR = ZENODO / "figures"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.8,
    "axes.labelsize": 9.8, "axes.titlesize": 10.3, "axes.linewidth": 0.85,
    "legend.fontsize": 8.0, "legend.framealpha": 0.94, "legend.edgecolor": "#c6ccd2",
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "figure.dpi": 200, "pdf.fonttype": 42, "ps.fonttype": 42,
})

CHANNELS = [  # (key, column label, marker colour, marker)
    ("iid", r"i.i.d.", "#5c6770", "o"),
    ("cdl_a", r"\texttt{CDL-A}", "#1b8a3d", "^"),
    ("uma_nlos", r"UMa", "#7b4ea3", "v"),
    ("cdl_c", r"\texttt{CDL-C}", "#005f99", "s"),
    ("cdl_d", r"\texttt{CDL-D}", "#c92a2a", "D"),
    ("deepmimo_los", r"DM LOS", "#e67700", "P"),
    ("deepmimo_nlos", r"DM NLOS", "#a67c00", "X"),
]
PLAIN = {"iid": "i.i.d.", "cdl_a": "CDL-A", "uma_nlos": "UMa NLOS", "cdl_c": "CDL-C", "cdl_d": "CDL-D",
         "deepmimo_los": "DeepMIMO LOS", "deepmimo_nlos": "DeepMIMO NLOS"}
SIZES = ["4x2", "4x3", "4x4", "16x4", "16x8", "16x16", "64x8", "64x16", "64x24",
         "256x12", "256x16", "256x24", "256x48"]
# Detector families for the regime figure (best member of each family at each point).
FAMILIES = [
    ("LMMSE", ["LMMSE"], None, None),
    ("CG/GS-LMMSE (best of T = 3, 4, 8)", ["CG-LMMSE (T=3)", "CG-LMMSE (T=4)", "CG-LMMSE (T=8)",
                                            "GS-LMMSE (T=3)", "GS-LMMSE (T=4)", "GS-LMMSE (T=8)",
                                            "CG-LMMSE", "GS-LMMSE"], None, None),
    ("SVD-OAMP", ["OAMP", "SVD-OAMP"], None, None),
    ("EP", ["EP"], None, None),
    ("STS-SD", ["STS-SD"], None, None),
    ("Best fixed tree (K-best, LFSD, FlexCore)", ["K-best", "LFSD", "FlexCore"], None, None),
]
RESULTS = ROOT / "matlab" / "results"
CROSSING_FILES = [  # (crossing JSON, channel when the records omit it)
    ("nr_uplink_phase2_stageC_2026-11-29_npeb/stageC_crossings.json", None),
    ("nr_uplink_phase2_stageD_2026-11-29_npeb/stageD_crossings.json", None),
    ("nr_uplink_phase2_iid_knee_2026-11-28/iid_knee_crossings.json", "iid"),
    ("nr_uplink_phase2_deepmimo_2026-11-29_npeb/deepmimo_crossings.json", None),
    ("nr_uplink_phase2_additions_2026-11-29_npeb/additions_crossings.json", None),
]
QUINTILE_PANELS = [("cdl_c", "16x8", "13"), ("cdl_c", "64x16", "13"), ("cdl_d", "64x16", "13"),
                   ("uma_nlos", "16x8", "13")]
STYLES = {  # row label -> (colour, line style, marker), matching build_zenodo_assets.STYLES
    r"\texttt{LMMSE}": ("#5c6770", "--", "o"),
    r"\texttt{CG-LMMSE} ($T\!=\!3$)": ("#a67c00", ":", "^"),
    r"\texttt{CG-LMMSE} ($T\!=\!8$)": ("#6c4f1d", "-.", "^"),
    r"\texttt{GS-LMMSE} ($T\!=\!3$)": ("#0b7285", ":", "v"),
    r"\texttt{GS-LMMSE} ($T\!=\!8$)": ("#087f5b", "-.", "v"),
    r"\texttt{AMP}": ("#d6336c", ":", "X"),
    r"\texttt{SVD-OAMP}": ("#e67700", "--", "d"),
    r"\texttt{EP}": ("#c92a2a", "-", "s"),
    r"\texttt{SUMIS}": ("#7b4ea3", "-", "p"),
    r"\texttt{STS-SD}": ("#9c36b5", ":", "h"),
    r"\texttt{K-best}": ("#1b8a3d", "-.", ">"),
    r"\texttt{LFSD}": ("#0a7e8c", "--", "<"),
    r"\texttt{FlexCore}": ("#005f99", "-", "D"),
}
DETECTOR_ORDER = ["LMMSE", "CG-LMMSE", "GS-LMMSE", "AMP", "OAMP", "EP", "SUMIS", "STS-SD",
                  "K-best", "LFSD", "FlexCore", "Exact APP"]
LABEL = {"OAMP": "SVD-OAMP"}
# Folders whose detector sets and SNR grids define the primary single-cell results.
PRIMARY = ("nr_uplink_phase2_stageC_2026-11-29_npeb", "nr_uplink_phase2_stageD_2026-11-29_npeb",
           "nr_uplink_phase2_iid_knee_2026-11-28")
TERCILE_SCENARIOS = [("iid", "64x16"), ("cdl_c", "16x8"), ("uma_nlos", "16x8"), ("cdl_c", "64x16"),
                     ("cdl_d", "64x16"), ("cdl_c", "256x48"), ("cdl_c", "16x16")]
TERCILE_MCS = "13"  # preferred 16-QAM middle MCS when several MCSs bracket equally many detectors
# (row label, detector key, campaign sub-folders tried in order); `stage` is the Stage C/D or
# i.i.d.-knee folder, the others are the slot-paired Phase 2 additions arms.
TERCILE_ROWS = [
    (r"\texttt{LMMSE}", "LMMSE", ["stage", "iter_t3", "sumis_largeU"]),
    (r"\texttt{CG-LMMSE} ($T\!=\!3$)", "CG-LMMSE", ["iter_t3", "stage"]),
    (r"\texttt{CG-LMMSE} ($T\!=\!8$)", "CG-LMMSE", ["iter_t8"]),
    (r"\texttt{GS-LMMSE} ($T\!=\!3$)", "GS-LMMSE", ["iter_t3", "stage"]),
    (r"\texttt{GS-LMMSE} ($T\!=\!8$)", "GS-LMMSE", ["iter_t8"]),
    (r"\texttt{AMP}", "AMP", ["iter_t3", "stage"]),
    (r"\texttt{SVD-OAMP}", "OAMP", ["iter_t3", "stage"]),
    (r"\texttt{EP}", "EP", ["stage"]),
    (r"\texttt{SUMIS}", "SUMIS", ["stage", "sumis_largeU"]),
    (r"\texttt{STS-SD}", "STS-SD", ["stage"]),
    (r"\texttt{K-best}", "K-best", ["stage"]),
    (r"\texttt{LFSD}", "LFSD", ["stage"]),
    (r"\texttt{FlexCore}", "FlexCore", ["stage"]),
]


def times(size: str) -> str:
    """LaTeX form of an ``MxU`` array size (kept out of f-strings for Python < 3.12)."""
    return size.replace('x', r' \times ')


def primary_folders(entry: dict) -> list:
    return [(f, v) for f, v in sorted(entry["folders"].items()) if f.startswith(PRIMARY)]


def middle_mcs(by_detector: dict) -> str:
    values = sorted({int(m) for d in by_detector.values() for m in d})
    return str(values[len(values) // 2])


def condition_table(summary: dict) -> None:
    """Write `tab_channel_condition.tex` (median and 10th-90th percentile of kappa(H^H H) [dB])."""
    cells = {(s["channel"], f'{s["M"]}x{s["U"]}'): s["kappa_db"] for s in summary["scenarios"]}
    lines = [
        r"\begin{tabular}{@{}l" + "c" * len(CHANNELS) + "@{}}", r"\toprule",
        r"$M \times U$ & " + " & ".join(label for _, label, _, _ in CHANNELS) + r" \\", r"\midrule",
    ]
    for size in SIZES:
        row = []
        for key, *_ in CHANNELS:
            k = cells.get((key, size))
            row.append("--" if k is None else
                       rf"${k['median']:.1f}$\,{{\scriptsize $[{k['p10']:.0f}, {k['p90']:.0f}]$}}")
        lines.append(rf"${times(size)}$ & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tab_channel_condition.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def arm_of(folder: str) -> str:
    """Name the campaign arm a result folder belongs to (`stage` for the primary runs)."""
    if folder.startswith(PRIMARY):
        return "stage"
    for arm in ("iter_t3", "iter_t8", "sumis_largeU"):
        if f"/{arm}/" in folder:
            return arm
    return "other"


def tercile_table(summary: dict) -> None:
    """Write `tab_condition_terciles.tex` (all-slot 10%-BLER SNR and worst-vs.-best tercile shift)."""
    by_key = {(s["channel"], f'{s["M"]}x{s["U"]}'): s for s in summary["scenarios"]}
    columns = []
    for channel, size in TERCILE_SCENARIOS:
        entry = by_key[(channel, size)]
        by_mcs_arms = defaultdict(lambda: defaultdict(dict))  # mcs -> arm -> detector -> values
        for folder, data in sorted(entry["folders"].items()):
            for detector, by_mcs in data.items():
                for mcs, values in by_mcs.items():
                    by_mcs_arms[mcs][arm_of(folder)].setdefault(detector, values)

        def reached(mcs: str) -> int:
            arms = by_mcs_arms[mcs]
            return sum(next((arms[a][d] for a in src if d in arms.get(a, {})), {}).get("all") is not None
                       for _, d, src in TERCILE_ROWS)

        # MCS at which the most rows reach 10% BLER; ties prefer 16-QAM MCS 13, then higher rate.
        mcs = max(by_mcs_arms, key=lambda m: (reached(m), m == TERCILE_MCS, int(m)))
        columns.append((channel, size, mcs, by_mcs_arms[mcs], entry["kappa_db_tercile_edges"]))
    head = " & ".join(rf"\begin{{tabular}}[c]{{@{{}}c@{{}}}}{PLAIN[c]}\\${times(s)}$, MCS~{m}"
                      r"\end{tabular}"
                      for c, s, m, _, _ in columns)
    lines = [r"\begin{tabular}{@{}l" + "c" * len(columns) + "@{}}", r"\toprule",
             r"Detector & " + head + r" \\", r"\midrule"]
    for label, detector, sources in TERCILE_ROWS:
        row = []
        for _, _, _, arms, _ in columns:
            values = next((arms[a][detector] for a in sources if detector in arms.get(a, {})), None)
            if values is None:
                row.append("--")
                continue
            low, high, overall = values.get("low"), values.get("high"), values.get("all")
            if overall is not None:
                overall = round(overall, 1) + 0.0  # avoid printing -0.0
            if overall is None:
                row.append(r"\textit{no 10\%}")
            elif low is None or high is None:
                row.append(rf"${overall:.1f}$ / \textit{{n.b.}}")
            else:
                row.append(rf"${overall:.1f}$ / ${high - low:+.1f}$")
        lines.append(label + " & " + " & ".join(row) + r" \\")
    edges = " & ".join(rf"${e[0]:.1f}$, ${e[1]:.1f}$" for *_, e in columns)
    lines += [r"\midrule", r"$\kappa$ tercile edges (dB) & " + edges + r" \\", r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tab_condition_terciles.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def stored_crossings() -> dict:
    """{(channel, M, U, qm, mcs): {detector: 10%-BLER dB or None}} from the crossing files.

    These are the report's published thresholds (pilot and main points combined). Stage C/D
    and the i.i.d. knee take precedence over the slot-paired additions re-runs of a detector.
    The key needs `qm`: 64-QAM and 256-QAM (MCS tables 1 and 2) share the indices 20 and 23.
    """
    table = defaultdict(dict)
    for path, default_channel in CROSSING_FILES:
        for record in json.loads((RESULTS / path).read_text(encoding="utf-8")):
            channel = record.get("channel", default_channel)
            for key, value in record.items():
                if key.startswith("mcs") and key.endswith("_db") and key[3:-3].isdigit():
                    mcs = int(key[3:-3])
                    table[(channel, record["M"], record["U"], record["qm"], mcs)].setdefault(
                        record["detector"], value)
    return table


def regime_points(summary: dict) -> list:
    """(channel, median kappa dB, {family: penalty dB, or None when no member reaches 10%})."""
    kappa = {(s["channel"], s["M"], s["U"]): s["kappa_db"]["median"] for s in summary["scenarios"]}
    points = []
    for (channel, antennas, users, *_), crossings in sorted(stored_crossings().items()):
        reached = [x for d, x in crossings.items() if x is not None and d != "Exact APP"]
        if not reached or (channel, antennas, users) not in kappa:
            continue
        best = min(reached)
        penalty = {}
        for name, members, *_ in FAMILIES:
            values = [crossings[m] for m in members if m in crossings]
            if values:
                hit = [v for v in values if v is not None]
                penalty[name] = min(hit) - best if hit else None
        points.append((channel, kappa[(channel, antennas, users)], penalty))
    return points


def regime_figure(summary: dict) -> None:
    """Render `fig_condition_regimes` (detector family SNR loss to best vs. median kappa(H^H H))."""
    points = regime_points(summary)
    ceiling = 21.0
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for ax, (name, _, _, _) in zip(axes.flat, FAMILIES):
        for key, _, colour, marker in CHANNELS:
            mine = [(k, pen[name]) for c, k, pen in points if c == key and name in pen]
            hit = [(k, min(p, ceiling - 1.5)) for k, p in mine if p is not None]
            miss = [k for k, p in mine if p is None]
            ax.scatter([k for k, _ in hit], [p for _, p in hit], s=15, color=colour, marker=marker,
                       linewidths=0.3, edgecolors="white", label=PLAIN[key], zorder=3)
            ax.scatter(miss, [ceiling] * len(miss), s=17, marker=marker, facecolors="none",
                       edgecolors=colour, linewidths=0.8, zorder=3)
        ax.axhline(ceiling - 0.75, color="#adb5bd", linewidth=0.6, linestyle=":")
        ax.set_title(name, fontsize=9.6)
        ax.grid(True, linestyle="-", linewidth=0.5, color="#d8dde2")
        ax.set_ylim(-1, ceiling + 1.2)
        ax.set_xlim(0, 135)
    for ax in axes[1]:
        ax.set_xlabel(r"median $\kappa(\mathbf{H}^H\mathbf{H})$ [dB]")
    for ax in axes[:, 0]:
        ax.set_ylabel("SNR loss to best [dB]")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                              markeredgecolor="#495057", markersize=4.5))
    labels.append("never 10% BLER")
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07),
               frameon=False, fontsize=7.8, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "fig_condition_regimes")


def quintile_figure(summary: dict) -> list:
    """BLER of each detector against the kappa quintile of the slots, at one SNR per panel."""
    by_key = {(s["channel"], f'{s["M"]}x{s["U"]}'): s for s in summary["scenarios"]}
    fig, axes = plt.subplots(1, len(QUINTILE_PANELS), figsize=(7.2, 2.55), sharey=True)
    chosen = []
    for ax, (channel, size, mcs) in zip(axes, QUINTILE_PANELS):
        entry = by_key[(channel, size)]
        arms = defaultdict(dict)
        for folder, data in sorted(entry["curves"].items()):
            for detector, by_mcs in data.items():
                if mcs in by_mcs:
                    arms[arm_of(folder)].setdefault(detector, by_mcs[mcs])
        rows = []
        for label, detector, sources in TERCILE_ROWS:
            curve = next((arms[a][detector] for a in sources if detector in arms.get(a, {})), None)
            if curve is not None:
                rows.append((label, detector, curve))
        # SNR (dB) simulated for the most detectors; ties prefer the median all-slot crossing.
        snrs = defaultdict(int)
        for _, _, curve in rows:
            for snr in curve["all"]:
                snrs[snr] += 1
        crossings = sorted(x for d, x in ((d, by_mcs_all(entry, d, mcs)) for _, d, _ in rows) if x is not None)
        anchor = crossings[len(crossings) // 2] if crossings else 0.0
        snr = max(snrs, key=lambda s: (snrs[s], -abs(float(s) - anchor)))
        chosen.append((channel, size, mcs, snr))
        x = entry["kappa_db_quintile_medians"]
        for label, detector, curve in rows:
            if snr not in curve["all"]:
                continue
            bler = [curve[f"q{g}"][snr][0] / curve[f"q{g}"][snr][1] for g in range(1, 6)]
            colour, line, marker = STYLES[label]
            ax.semilogy(x, [max(b, 2e-4) for b in bler], color=colour, linestyle=line, marker=marker,
                        markersize=3.6, linewidth=1.0, label=plain_label(label))
        ax.axhline(0.1, color="#adb5bd", linewidth=0.6, linestyle=":")
        ax.set_title(f"{PLAIN[channel]} ${times(size)}$, MCS {mcs}, {snr} dB", fontsize=8.6)
        ax.set_xlabel(r"quintile median $\kappa$ [dB]")
        ax.grid(True, which="both", linestyle="-", linewidth=0.4, color="#e2e6ea")
        ax.set_ylim(1.5e-4, 1.2)
    axes[0].set_ylabel("BLER")
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=6,
               bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=7.4, handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(w_pad=0.3)
    save(fig, "fig_condition_quintiles")
    return chosen


def by_mcs_all(entry: dict, detector: str, mcs: str) -> float | None:
    """All-slot crossing of `detector` at `mcs` from the first folder that bracketed it."""
    for data in entry["folders"].values():
        value = data.get(detector, {}).get(mcs, {}).get("all")
        if value is not None:
            return value
    return None


def save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plain_label(label: str) -> str:
    """Matplotlib text for a LaTeX row label, e.g. `CG-LMMSE (T=3)`."""
    for token in ("\\texttt{", "}", "$", "\\!"):
        label = label.replace(token, "")
    return label


def main() -> None:
    summary = json.loads(SOURCE.read_text(encoding="utf-8"))
    TABLES.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, DATA_DIR / "channel_condition_summary.json")
    condition_table(summary)
    tercile_table(summary)
    regime_figure(summary)
    for channel, size, mcs, snr in quintile_figure(summary):
        print(f"quintile panel {channel} {size} MCS {mcs}: {snr} dB")
    print("Wrote results/data/channel_condition_summary.json, tab_channel_condition.tex, tab_condition_terciles.tex, "
          "results/figures/fig_condition_regimes.pdf/.png and results/figures/fig_condition_quintiles.pdf/.png")


if __name__ == "__main__":
    main()
