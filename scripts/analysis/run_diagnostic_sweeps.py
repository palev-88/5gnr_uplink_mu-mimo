"""Generate fast, deterministic diagnostic sweeps for the Zenodo monograph.

Evaluates the correlation-induced breakdown of standard Massive-MIMO approximations
(`CG-LMMSE`, `GS-LMMSE`, matrix-free `AMP`) vs. exact `LMMSE`, `EP`, per-tone
`SVD-OAMP`, and `O(U^3) SUMIS` across paired `64 x 16` i.i.d. Rayleigh and 3GPP
`CDL-C` planar-array channels. The published records were produced with
`tmp/opt_build_p6/isac_nr_uplink_sim.exe`; pass `--exe` (or set
`NR_UPLINK_SIM_EXE`) to use another build, e.g. `build_zenodo/isac_nr_uplink_sim.exe`.

A cached record is reused only when it parses and matches the requested slots,
SNR, array size and detector list; otherwise the point is rerun. Each record is
written to a temporary name and renamed when the simulator succeeds.

Outputs deterministic JSON records into `data/diagnostic_sweeps/`
without touching active background Stage D / Phase 2 Additions campaign directories.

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
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
OUT_DIR = ZENODO / "data" / "diagnostic_sweeps"
EXE = Path(os.environ.get("NR_UPLINK_SIM_EXE", ROOT / "tmp" / "opt_build_p6" / "isac_nr_uplink_sim.exe"))


def cached(out_json: Path, *, slots: int, snr_db: int, antennas: int, users: int, methods: list[str]) -> bool:
    """True when an existing record is complete and was run with these settings."""
    try:
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        return (int(doc["frames"]) == slots and float(doc["unit_symbol_noise_snr_db"]) == float(snr_db)
                and int(doc["bs_antennas"]) == antennas and int(doc["users"]) == users
                and [m["name"] for m in doc["methods"]] == list(methods))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_atomic(cmd: list[str], out_json: Path) -> None:
    """Run the simulator into a temporary file and rename it on success."""
    partial = out_json.with_name(out_json.stem + ".partial.json")
    cmd = [partial.as_posix() if part == str(out_json) else part for part in cmd]
    partial.unlink(missing_ok=True)
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    os.replace(partial, out_json)


def run_cli(
    out_json: Path,
    channel: str,
    snr_db: int,
    methods: list[str],
    *,
    csi: str = "estimated",
    mcs_cycle: str = "10,13,16",
    linear_iters: int = 3,
    slots: int = 120,
    flexcore_p: int = 128,
    kbest_k: int = 32,
    fsd_lf: int = 2,
) -> None:
    """Run one 64x16 diagnostic case (2 PRBs, average-SNR reference) unless cached.

    ``channel`` "iid" uses the flat i.i.d. LMMSE estimator; any other channel
    uses frequency LMMSE with the ``fr1_100`` radio and the tiled backend.
    The decoder is NMS 0.75 with 12 sweeps and early stop; ``slots``
    defaults to 120.
    """
    if cached(out_json, slots=slots, snr_db=snr_db, antennas=64, users=16, methods=methods):
        return
    out_json.parent.mkdir(parents=True, exist_ok=True)
    is_selective = channel != "iid"
    cmd = [
        str(EXE),
        "--output", str(out_json),
        "--antennas", "64",
        "--users", "16",
        "--slots", str(slots),
        "--seed", "19047623",
        "--snr-db", str(snr_db),
        "--snr-reference", "average",
        "--channel", channel,
        "--csi", csi,
        "--noise", "perfect" if csi == "perfect" else "estimated",
        "--estimator", "frequency_lmmse" if is_selective else "iid_lmmse",
        "--mcs-table", "1",
        "--mcs-cycle", mcs_cycle,
        "--prbs", "2",
        "--methods", ",".join(methods),
        "--ldpc-rule", "nms",
        "--min-sum-factor", "0.75",
        "--decoder-iterations", "12",
        "--decoder-early-stop",
        "--ep-variance-floor", "0.01",
        "--ep-iterations", "6",
        "--oamp-iterations", "6",
        "--linear-iterations", str(linear_iters),
        "--sumis-subspace", "3",
        "--flexcore-paths", str(flexcore_p),
        "--kbest-list", str(kbest_k),
        "--fsd-full-levels", str(fsd_lf),
        "--transport-only",
    ]
    if is_selective:
        cmd.extend(["--radio", "fr1_100", "--channel-backend", "tiled"])
    run_atomic(cmd, out_json)


def main() -> None:
    """Run all diagnostic sweeps (cached points are skipped):

    1. paired 64x16 SNR sweeps, i.i.d. Rayleigh against CDL-C;
    2. the CG/GS-LMMSE iteration sweep, T = 1 to 12;
    3. 64x16 CDL-C perfect against DM-RS CSI;
    4. unscaled min-sum (factor 1.0) at the 16x4 Stage A fixture.
    """
    global EXE
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exe", type=Path, default=EXE, help="simulator executable")
    EXE = parser.parse_args().exe.resolve()
    if not EXE.exists():
        raise FileNotFoundError(f"Expected binary not found: {EXE}")

    base_dets = ["LMMSE", "CG-LMMSE", "GS-LMMSE", "EP", "OAMP", "AMP", "SUMIS"]
    # 1. Paired SNR sweeps: 64x16 i.i.d. Rayleigh vs. 64x16 3GPP CDL-C
    for ch, snrs in [
        ("iid", [-10, -9, -8, -7, -6, -5, -4]),
        ("cdl_c", [-3, -2, -1, 0, 1, 2, 3, 4]),
    ]:
        for s in snrs:
            tag = f"m{abs(s)}" if s < 0 else f"p{s}"
            run_cli(
                OUT_DIR / f"{ch}_64x16_t3_{tag}dB.json",
                ch, s, base_dets, linear_iters=3, slots=120,
            )
            if ch == "cdl_c":
                run_cli(
                    OUT_DIR / f"{ch}_64x16_t8_{tag}dB.json",
                    ch, s, ["CG-LMMSE", "GS-LMMSE"], linear_iters=8, slots=120,
                )

    # 2. Krylov / Gauss-Seidel iteration sweep T in {1, 2, 3, 4, 6, 8, 12}
    for ch, snr in [("iid", -6), ("cdl_c", 2)]:
        for t_iter in [1, 2, 3, 4, 6, 8, 12]:
            dets = ["LMMSE", "CG-LMMSE", "GS-LMMSE"] if t_iter == 1 else ["CG-LMMSE", "GS-LMMSE"]
            run_cli(
                OUT_DIR / f"krylov_{ch}_m6_T{t_iter}.json" if ch == "iid" else OUT_DIR / f"krylov_{ch}_T{t_iter}.json",
                ch, snr, dets, linear_iters=t_iter, slots=120,
            )

    # 3. Paired 64x16 CDL-C Perfect CSI vs. Estimated DM-RS CSI (16-QAM across all key detectors)
    csi_dets = ["LMMSE", "EP", "OAMP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]
    for csi_mode, snrs in [
        ("perfect", [-5, -4, -3, -2, -1, 0, 1]),
        ("estimated", [-3, -2, -1, 0, 1, 2, 3]),
    ]:
        for s in snrs:
            tag = f"m{abs(s)}" if s < 0 else f"p{s}"
            run_cli(
                OUT_DIR / f"csi64x16_q4_{csi_mode}_{tag}dB.json",
                "cdl_c", s, csi_dets, csi=csi_mode, mcs_cycle="10,13,16", slots=120,
            )

    # 4. Pure Unscaled Min-Sum (alpha=1.0) paired sweep on 16x4 CDL-C (Stage A fixture)
    sa_dets = ["LMMSE", "EP", "SUMIS", "LFSD", "K-best", "FlexCore", "STS-SD"]

    # The published -3 and -2 dB points were extended to 2,000 slots (more
    # failures to resolve at low SNR); every other point uses 600.
    ms_slots = {-3: 2000, -2: 2000}

    def run_ms_point(s: int) -> None:
        """One unscaled min-sum point at 16x4 CDL-C with the Stage A arguments;
        2,000 slots at -3 and -2 dB, 600 elsewhere.
        """
        out_ms = OUT_DIR / f"estimated_dms10_{s}dB.json"
        slots_ms = ms_slots.get(s, 600)
        if cached(out_ms, slots=slots_ms, snr_db=s, antennas=16, users=4, methods=sa_dets):
            return
        cmd_ms = [
            str(EXE),
            "--output", str(out_ms),
            "--radio", "mu1_fixture",
            "--channel", "cdl_c",
            "--channel-backend", "tiled",
            "--antennas", "16",
            "--users", "4",
            "--slots", str(slots_ms),
            "--seed", "19047623",
            "--snr-db", str(s),
            "--snr-reference", "received",
            "--csi", "estimated",
            "--noise", "estimated",
            "--estimator", "frequency_lmmse",
            "--ray-power", "equalized",
            "--mcs-table", "1",
            "--mcs-cycle", "10,13,16",
            "--prbs", "2",
            "--methods", ",".join(sa_dets),
            "--tb-acceptance", "crc_only",
            "--ldpc-rule", "nms",
            "--min-sum-factor", "1.0",
            "--decoder-iterations", "10",
            "--decoder-early-stop",
            "--ep-variance-floor", "0.01",
            "--ep-iterations", "6",
            "--sumis-subspace", "3",
            "--flexcore-paths", "64",
            "--kbest-list", "16",
            "--fsd-full-levels", "1",
            "--sphere-node-budget", "128",
            "--search-clip", "8",
            "--transport-only",
        ]
        run_atomic(cmd_ms, out_ms)

    with futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_ms_point, range(-3, 8)))

    print(f"Completed diagnostic sweeps in {OUT_DIR}")


if __name__ == "__main__":
    main()
