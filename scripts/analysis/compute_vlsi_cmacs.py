"""Exact VLSI / silicon operation count, SRAM working-set, and critical-path model.

Computes per-slot and per-RE complex-equivalent multiply-accumulates (CMACs),
real divisions / reciprocal square roots, nonlinear exp/LUT lookups, breadth-first
compare-select operations, on-chip SRAM working sets, and deterministic vs.
variable pipeline latency across 5G NR FR1 PUSCH operating points (both the 2-PRB
link-level fixture and a full 100 MHz 273-PRB FR1 carrier at mu = 1, 0.5 ms slot
duration, 78.624 M data RE/s).

Conventions (matching Section 7 of the monograph):
- 1 complex MAC (CMAC) = 4 real multiplications + 4 real additions (`complex * complex`).
- `real * complex` scaling or complex squared modulus `|z|^2 = (Re z)^2 + (Im z)^2`
  uses 2 real multiplications = 0.50 CMAC.
- Purely real multiplications (`real * real`, e.g. 2U x 2U real SUMIS matrices,
  `|V_uk|^2 c_k` in SVD-OAMP, or 1-D PAM squared distances) count as 0.25 CMAC.
- Reciprocal square root `1 / sqrt(x)` on positive Cholesky / QR pivots counts as
  1 special-function (`div/sqrt`) operation in hardware.
- Channel estimation and per-subcarrier / per-PRB preprocessing are amortized
  explicitly over the S_d data OFDM symbols per slot (S_d = 12 for U <= 16 with
  2 DM-RS symbols; S_d = 10 for 17 <= U <= 32 with 4 DM-RS symbols; S_d = 6 for
  33 <= U <= 64 with 8 DM-RS symbols).
- Zero-prior delay-profile learning (`npeb_learning_cost_per_bundle`) is counted
  separately and reported next to, not inside, the detector totals and the
  100 MHz GMAC/slot figures.

Copyright (c) 2026 Panos N. Alevizos
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
Licensed under the PolyForm Noncommercial License 1.0.0:
https://polyformproject.org/licenses/noncommercial/1.0.0
Noncommercial use only; commercial use requires a separate licence from the author.
"""
from __future__ import annotations

import functools
import heapq
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "results"
DATA_DIR = ZENODO / "data"
TAB_DIR = DATA_DIR / "tables"
STAGE_C_DIR = ROOT / "matlab" / "results" / "nr_uplink_phase2_stageC_2026-11-29_npeb"

# Operating point at which variable-cost searches are evaluated: the middle MCS
# of each modulation cycle in Stage C (the Pareto figure uses MCS 20 at 64-QAM).
REFERENCE_MCS = {2: 6, 4: 13, 6: 20, 8: 23}
RECORD_NAME = re.compile(r"(?P<kind>pilot|main)(?:x\d+)?(?:-[A-Za-z]+)?_(?P<snr>-?\d+)dB")


def measured_sts_nodes(M: int, U: int, qm: int, channel: str = "cdl_c") -> dict | None:
    """Counted STS-SD visited nodes per data RE at the reference-MCS threshold.

    The simulator records `coded_search_distance_evaluations` (one per visited
    node, summed over every RE search) and `coded_search_fallback_re` (REs
    whose search stopped at the node budget). Nodes per RE are evaluated at the
    two integer-SNR records that bracket the Stage C 10% BLER threshold and
    combined by linear interpolation in SNR. Returns None when the threshold
    or a bracketing record is missing.
    """
    mcs = REFERENCE_MCS[qm]
    crossings = json.loads((STAGE_C_DIR / "stageC_crossings.json").read_text(encoding="utf-8"))
    row = next((r for r in crossings if (r["channel"], r["M"], r["U"], r["qm"], r["detector"])
                == (channel, M, U, qm, "STS-SD")), None)
    threshold = None if row is None else row.get(f"mcs{mcs}_db")
    if threshold is None:
        return None
    points: dict[int, dict] = {}
    for path in sorted((STAGE_C_DIR / channel / f"{M}x{U}_q{qm}").glob("*dB.json")):
        match = RECORD_NAME.fullmatch(path.stem)
        if not match:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        method = next((m for m in doc["methods"] if m["name"] == "STS-SD"), None)
        if method is None or "coded_search_distance_evaluations" not in method:
            continue
        snr = int(match["snr"])
        if snr in points and points[snr]["kind"] == "main" and match["kind"] == "pilot":
            continue
        searches = int(doc["data_re_per_ue"]) * int(doc["frames"])
        points[snr] = {
            "kind": match["kind"], "file": path.name,
            "nodes_per_re": method["coded_search_distance_evaluations"] / searches,
            "at_budget": method.get("coded_search_fallback_re", 0) / searches,
        }
    lo, hi = math.floor(threshold), math.ceil(threshold)
    if lo not in points or hi not in points:
        return None
    w = 0.0 if hi == lo else (threshold - lo) / (hi - lo)
    mix = lambda key: (1 - w) * points[lo][key] + w * points[hi][key]  # noqa: E731
    return {
        "mcs": mcs, "threshold_db": threshold,
        "records": [points[lo]["file"], points[hi]["file"]] if hi != lo else [points[lo]["file"]],
        "nodes_per_re": round(mix("nodes_per_re"), 2),
        "fraction_at_budget": round(mix("at_budget"), 4),
        "combination": "linear interpolation in SNR between the bracketing integer-SNR records",
    }


@functools.lru_cache(maxsize=64)
def measured_flexcore_prefix_cmacs(M: int, U: int, qm: int, flexcore_p: int = 128) -> dict[str, float]:
    """Deterministic prefix-shared dynamic tree CMACs/RE of `flexcore()` (`mimo_advanced.cpp`).

    Simulates Wuebben SQRD + Husmann et al.'s `flexcore_plan` priority queue across
    32 correlated spatial realizations (rho = 0.5 exponential user correlation at
    operating SNR ~ 10 * log10(U / M) + 2.5 * qm dB) and counts exact interference-
    cancellation CMACs plus 1-D PAM axis distances when shared prefixes above
    `diverge_level` are clock-gated / reused (`needed[k] == 1` uses O(1) PAM slicing).
    """
    q_size = 1 << qm
    side = 1 << (qm // 2)
    snr_db = 10.0 * math.log10(max(U, 1) / max(M, 1)) + 2.5 * qm + 4.0
    noise = 10.0 ** (-snr_db / 10.0)
    rng = np.random.default_rng(20261210 + M * 1009 + U * 97 + qm * 13 + flexcore_p)
    corr = 0.5 ** np.abs(np.arange(U)[:, None] - np.arange(U)[None, :])
    chol_corr = np.linalg.cholesky(corr)

    tree_cmacs_trials: list[float] = []
    cancel_frac_trials: list[float] = []
    for _ in range(32):
        Ht = ((rng.standard_normal((M, U)) + 1j * rng.standard_normal((M, U))) / math.sqrt(2.0)) @ chol_corr
        Q = Ht.copy()
        R = np.zeros((U, U), dtype=np.complex128)
        norms = np.sum(np.abs(Q) ** 2, axis=0)
        for i in range(U):
            best = i + int(np.argmin(norms[i:]))
            if best != i:
                Q[:, [i, best]] = Q[:, [best, i]]
                R[:i, [i, best]] = R[:i, [best, i]]
                norms[[i, best]] = norms[[best, i]]
            r_ii = math.sqrt(float(np.sum(np.abs(Q[:, i]) ** 2)))
            R[i, i] = r_ii
            Q[:, i] /= r_ii
            for j in range(i + 1, U):
                proj = np.vdot(Q[:, i], Q[:, j])
                R[i, j] = proj
                Q[:, j] -= proj * Q[:, i]
                norms[j] = float(np.sum(np.abs(Q[:, j]) ** 2))
        r_diag = np.real(np.diag(R))
        log_pe = []
        all_zero = 0.0
        for r_kk in r_diag:
            arg = math.sqrt(3.0 * r_kk * r_kk / (2.0 * (q_size - 1.0) * noise))
            pe = min(max(2.0 * (1.0 - 1.0 / math.sqrt(q_size)) * math.erfc(arg), 1e-300), 0.999)
            log_pe.append(math.log(pe))
            all_zero += math.log1p(-pe)
        pq = [(-all_zero, 0, [0] * U, U - 1)]
        tie = 1
        positions = []
        while len(positions) < flexcore_p and pq:
            neg_lp, _, ranks, max_inc = heapq.heappop(pq)
            lp = -neg_lp
            for w in range(max_inc + 1):
                if ranks[w] + 1 >= q_size:
                    continue
                child = list(ranks)
                child[w] += 1
                heapq.heappush(pq, (-(lp + log_pe[w]), tie, child, w))
                tie += 1
            positions.append(ranks)
        positions.sort(key=lambda r: tuple(reversed(r)))
        needed = [1] * U
        for r in positions:
            for k in range(U):
                needed[k] = max(needed[k], r[k] + 1)

        cancel_cmacs = 0
        pam_real_muls = sum(side for k in range(U) if needed[k] > 1)  # r_kk * axis_levels once per multi-rank level
        prev = None
        for ranks in positions:
            div = U - 1
            if prev is not None:
                while prev[div] == ranks[div]:
                    div -= 1
            for k in range(div, -1, -1):
                if prev is None or k < div:
                    cancel_cmacs += (U - 1 - k)
                    pam_real_muls += 4 if needed[k] == 1 else (2 * side)
            prev = ranks
        tree_cmacs_trials.append(cancel_cmacs + 0.25 * pam_real_muls)
        cancel_frac_trials.append(cancel_cmacs / max(flexcore_p * 0.5 * U * (U - 1), 1.0))

    return {
        "prefix_tree_cmacs_per_re": float(np.mean(tree_cmacs_trials)),
        "prefix_cancel_fraction": round(float(np.mean(cancel_frac_trials)), 4),
    }


def dmrs_symbols_for_users(U: int) -> int:
    """3GPP NR Type-1 enhanced DM-RS symbols needed for U orthogonal ports."""
    if U <= 16:
        return 2
    if U <= 32:
        return 4
    return 8


def data_symbols_for_users(U: int) -> int:
    """Number of PUSCH data OFDM symbols in a 14-symbol slot."""
    return 14 - dmrs_symbols_for_users(U)


def estimation_cost_per_prb(M: int, U: int) -> dict[str, float]:
    """Connected-component + Walsh-decoupled DM-RS Wiener interpolation per PRB.

    In the evaluated 2-PRB allocation (`native/src/spatial_channel.cpp`,
    "Apply conjugate Wiener weights across all M antennas"), each de-spun comb
    has S = 12 pilot tones and produces 24 output tones per user. Applying a
    length-12 complex Wiener weight vector across M antennas for each of U
    users and 24 output tones takes 24 * 12 * M * U = 288 * M * U CMACs per
    2-PRB bundle, or 144 * M * U CMACs per PRB (= 12 * M * U / S_d per data RE).
    Uniform extrapolation to 273 PRBs scales this per-RE rate across 273 * 12 * S_d
    data REs (a deployment would specify an edge rule for the final unpaired PRB).
    """
    cmacs_prb = 144.0 * M * U
    s_d = data_symbols_for_users(U)
    n_re_prb = 12 * s_d
    return {
        "cmacs_per_prb": cmacs_prb,
        "cmacs_per_data_re": cmacs_prb / n_re_prb,
    }


def detector_costs_per_tone(
    method: str,
    M: int,
    U: int,
    qm: int,
    *,
    linear_iters: int = 3,
    ep_iters: int = 6,
    oamp_iters: int = 6,
    kbest_k: int = 32,
    flexcore_p: int = 128,
    sts_mean_nodes: float | None = None,
    sts_budget: int = 256,
    lfsd_full: int | None = None,
    sumis_ns: int = 3,
) -> dict[str, float | str]:
    """Compute silicon-accurate leading + second-order CMACs, special ops, SRAM, and latency class.

    Defaults match Stage C / Stage D campaign settings (`scripts/campaigns/run_uplink_phase2_stageC.py`).
    Returns counts for ONE subcarrier across S_d data OFDM symbols, plus
    amortized per-data-RE counts.
    """
    s_d = data_symbols_for_users(U)
    q_size = 1 << qm
    side = 1 << (qm // 2)
    if lfsd_full is None:
        lfsd_full = 2 if qm <= 4 else 1
    if sts_mean_nodes is None:
        sts_mean_nodes = min(float(sts_budget), float(U + 2 * qm))

    # Common silicon primitives on one tone:
    # - Hermitian Gram G_raw = H^H H (lower triangle on complex MAC array): 0.5 * M * U * (U + 1) CMACs
    gram_cmacs = 0.5 * M * U * (U + 1)
    # - Noise-normalize lower triangle G = G_raw * (1 / sigma^2): 0.5 * U * (U + 1) real*complex = 0.25 * U * (U + 1) CMACs
    gram_scale_cmacs = 0.25 * U * (U + 1)
    # - Matched filter z_tilde = (H^H y) * (1 / sigma^2): M * U + 0.5 * U CMACs per data RE
    mf_re_cmacs = float(M * U) + 0.5 * U
    # - Single-pass Modified Gram-Schmidt QR / Wuebben SQRD (H * Pi = Q * R, R_kk > 0): M * U^2 CMACs
    qr_cmacs = float(M * U * U)
    # - Orthonormal projection y_tilde = Q^H y: M * U CMACs per data RE
    proj_re_cmacs = float(M * U)
    # - U x U Hermitian Cholesky P = L * L^H: (1/6) * (U^3 - U) CMACs, U rsqrt pivots
    chol_cmacs = (1.0 / 6.0) * (U ** 3 - U)
    # - Lower-triangular inversion M = L^-1 (using reciprocal pivots 1/L_uu): (1/6) * (U^3 - U) CMACs
    linv_cmacs = (1.0 / 6.0) * (U ** 3 - U)
    # - Diagonal squared column norms C_uu = sum_{k=u}^{U-1} |M_ku|^2 (LMMSE): 0.25 * U^2 CMACs
    lmmse_chol_diag_cmacs = chol_cmacs + linv_cmacs + 0.25 * (U ** 2)
    # - Full Hermitian SPD inverse C = M^H * M (Cholesky + L^-1 + lower-tri outer product, used by EP & LFSD):
    #   (1/6)(U^3 - U) + (1/6)(U^3 - U) + ((1/6)U^3 + (1/12)U) = 0.5 * U^3 - 0.25 * U CMACs
    full_spd_inv_cmacs = 0.5 * (U ** 3) - 0.25 * U

    setup_cmacs = 0.0
    det_re_cmacs = 0.0
    det_re_worst_cmacs: float | None = None
    setup_div_sqrt = 0.0
    re_div_sqrt = 0.0
    re_lut_exp = 0.0
    re_compare_select = 0.0
    latency_class = "Fixed streaming"
    critical_serial_steps = 0
    extra_fields: dict[str, float] = {}

    if method == "LMMSE":
        # Setup: Gram + 1/sigma^2 scale + Cholesky (1/6 U^3) + L^-1 (1/6 U^3) + diag column norms (0.25 U^2)
        setup_cmacs = gram_cmacs + gram_scale_cmacs + lmmse_chol_diag_cmacs
        setup_div_sqrt = 2.0 * U  # U Cholesky rsqrt pivots + U post-SINR reciprocals
        # Per RE: z_tilde (M*U + 0.5*U) + L L^H solve (U^2) + unbiased scale (0.5*U)
        #         + separable 1-D PAM max-log (2*U*side real squares = 0.5*U*side + U*qm bit scales = 0.25*U*qm)
        det_re_cmacs = mf_re_cmacs + float(U * U) + 0.5 * U + 0.5 * U * side + 0.25 * U * qm
        critical_serial_steps = 2 * U

    elif method in ("MMSE-IRC", "MMSE-IRC (RBLW)", "MMSE-IRC (OAS)", "MMSE-IRC (OAS+MSE)"):
        # Per-PRB (12 tones) spatial covariance + RBLW/OAS(/OAS+MSE) shrinkage + M x M Cholesky L_w,
        # amortized across 12 tones per PRB, followed by per-tone channel whitening L_w^-1 H
        # and Gram Cholesky setup (`OAS+MSE` adds only O(U) scalar pilot-MSE averaging per PRB):
        s_p = dmrs_symbols_for_users(U)
        prb_cov_setup_per_tone = (
            0.5 * s_p * M * U                  # DM-RS pilot subtraction on comb-2 active tones
            + 0.5 * s_p * M * (M + 1)          # Hermitian outer product R_ww across 12 * S_p REs
            + (1.0 / 12.0) * (M ** 2)          # Frobenius norm ||R_ww||_F^2 + shrinkage convex mix
            + (1.0 / 72.0) * (M ** 3 - M)      # M x M Cholesky factorization ((1/6)(M^3 - M) per 12-tone PRB)
        )
        whiten_h_cmacs = 0.5 * (M ** 2) * U    # Forward triangular solve L_w^-1 H across U columns
        setup_cmacs = prb_cov_setup_per_tone + whiten_h_cmacs + gram_cmacs + gram_scale_cmacs + lmmse_chol_diag_cmacs
        setup_div_sqrt = (M + 1.0) / 12.0 + 2.0 * U
        # Per RE: forward-substitution whitening L_w^-1 y (0.5 M^2) + LMMSE solve + 1-D PAM demap
        det_re_cmacs = 0.5 * (M ** 2) + mf_re_cmacs + float(U * U) + 0.5 * U + 0.5 * U * side + 0.25 * U * qm
        latency_class = "Fixed PRB-whitened"
        critical_serial_steps = M + 2 * U

    elif method in ("CG-LMMSE", "GS-LMMSE"):
        # Setup: Gram + 1/sigma^2 scale + symmetric [0/1] Pade-Schur post-SINR diagonal (0.5 * U * (U - 1), zero Cholesky)
        setup_cmacs = gram_cmacs + gram_scale_cmacs + 0.5 * U * (U - 1)
        setup_div_sqrt = 3.0 * U  # 1/A_uu, G_eff, and 1/gamma_tilde once per tone
        if method == "CG-LMMSE":
            # Per RE: z_tilde + init precond/dot (1.0*U) + T * (A*p + p^H q + mu update) + (T-1) * (r, z, rho, p updates) + demap
            iter_cmacs = 1.0 * U + linear_iters * (U * U + 1.0 * U) + max(0, linear_iters - 1) * (2.0 * U)
            det_re_cmacs = mf_re_cmacs + iter_cmacs + 0.5 * U + 0.5 * U * side + 0.25 * U * qm
            # Early halt at step T - 1 skips beta_{T-1}, leaving 2*T - 1 scalar divisions per RE
            re_div_sqrt = float(max(0, 2 * linear_iters - 1))
            critical_serial_steps = 2 * linear_iters
        else:
            # GS-LMMSE: z_tilde + warm-start D^-1 z_tilde (0.5*U) + T sweeps of (U*(U-1) off-diag CMACs + 0.5*U diag scales) + demap
            iter_cmacs = 0.5 * U + linear_iters * (U * (U - 1) + 0.5 * U)
            det_re_cmacs = mf_re_cmacs + iter_cmacs + 0.5 * U + 0.5 * U * side + 0.25 * U * qm
            re_div_sqrt = 0.0
            critical_serial_steps = linear_iters * U

    elif method == "EP":
        # Setup: Gram + 1/sigma^2 scale
        setup_cmacs = gram_cmacs + gram_scale_cmacs
        # Per RE (`ep_cavity` + `ep_moments_uniform_pam` in `native/src/mimo_detector.cpp`):
        #   - z_tilde = (H^H y) / sigma^2: M*U + 0.5*U
        #   - (I + 1) passes of 3-step SPD inversion (Cholesky + L^-1 + L^-H L^-1 = 0.5 U^3 - 0.25 U)
        #     plus analytic site-cancelled cavity mean sum_{j != u} C_uj (z_j + gamma_j) + C_uu z_u (U^2)
        #   - I passes of separable 1-D PAM KL moment matching (2 axes * 4 real muls/level = 2.0 * U * side CMACs)
        #     + damped site update (1.5 * U CMACs)
        #   - Final 1-D PAM log-sum-exp LLR weights (2 axes * 2 real muls/level = 1.0 * U * side CMACs)
        passes = ep_iters + 1
        det_re_cmacs = (
            mf_re_cmacs
            + passes * (full_spd_inv_cmacs + float(U * U))
            + ep_iters * (2.0 * U * side + 1.5 * U)
            + 1.0 * U * side
        )
        re_div_sqrt = float(passes * (2 * U) + ep_iters * (3 * U))  # U rsqrt + U 1/C_uu per pass; 2U softmax + U 1/v_tilde per iter
        re_lut_exp = float((ep_iters + 1) * 2 * U * side)
        latency_class = "Fixed iterative (cubic/RE)"
        critical_serial_steps = passes * (2 * U)

    elif method == "OAMP":
        # Per-tone SVD-OAMP (`prepare_oamp` + `detect_oamp` in `native/src/mimo_advanced.cpp`):
        #   - Setup: Gram + U x U Hermitian eigendecomposition WITH unitary eigenvectors V:
        #     Householder tridiagonalization ((4/3) U^3) + V accumulation ((4/3) U^3) + implicit QR sweeps ((2/3) U^3)
        #     = (10/3) U^3 CMACs, plus |V_uk|^2 table (0.5 U^2 CMACs).
        #     (C++ host executes 6-8 cyclic Rutishauser Jacobi sweeps ~ 11-19 U^3 CMACs, or CORDIC rotations in hardware.)
        setup_cmacs = gram_cmacs + (10.0 / 3.0) * (U ** 3) + 0.5 * (U ** 2)
        setup_div_sqrt = 4.0 * U * U  # Householder + tridiagonal QR Givens rsqrts amortized across S_d REs
        #   - Per RE: H^H y (M*U) + V^H z_mf (U^2) + I * (V^H x_A: U^2, skipping x_A^(0) = 0)
        #             + (I + 1) * (V * tilde_delta: U^2 + |V|^2 c_k: 0.25 U^2 + |V|^2 alpha_k: 0.25 U^2 + 2.0 U)
        #             Notice U^2 + I*U^2 + 1.5*(I+1)*U^2 = 2.5 * (I + 1) * U^2!
        passes = oamp_iters + 1
        det_re_cmacs = (
            float(M * U)
            + passes * (2.5 * U * U + 2.0 * U)
            + oamp_iters * (2.0 * U * side + 1.5 * U)
            + 1.0 * U * side
        )
        re_div_sqrt = float(passes * (2 * U + 1) + oamp_iters * (3 * U + 2))
        re_lut_exp = float((oamp_iters + 1) * 2 * U * side)
        latency_class = "Fixed iterative (quadratic/RE)"
        critical_serial_steps = 2 * passes

    elif method == "AMP":
        # Matrix-free (`prepare_amp` + `detect_amp` in `native/src/mimo_advanced.cpp`):
        #   - Setup: column squared norms sum_m |H_mu|^2 = M*U norm-squares = 2*M*U real muls = 0.5 * M * U CMACs
        setup_cmacs = 0.5 * M * U
        setup_div_sqrt = float(U)  # 1 / ||h_u||_2^2
        #   - Per RE: iter 0 has s_hat^(0) = 0 so z_res^(0) = y requires 0 forward MACs in silicon -> (2*I - 1)*M*U CMACs;
        #             pam_gaussian_moments executes on I - 1 iterations + 1 final LLR weight pass
        det_re_cmacs = (
            float((2 * oamp_iters - 1) * M * U)
            + oamp_iters * (1.5 * U)
            + max(0, oamp_iters - 1) * (2.0 * U * side)
            + 1.0 * U * side
        )
        re_div_sqrt = float(oamp_iters + max(0, oamp_iters - 1) * 2 * U)
        re_lut_exp = float(oamp_iters * 2 * U * side)
        latency_class = "Fixed matrix-free"
        critical_serial_steps = 2 * oamp_iters

    elif method == "SUMIS":
        # Real 2U PAM model (`prepare_sumis` + `sumis` in `native/src/mimo_advanced.cpp`, 1 real mul = 0.25 CMAC):
        #   - Setup: Complex Gram + 2U real SPD inverse (Cholesky + L^-1 + L^-T L^-1 = 0.5*(2U)^3 * 0.25 = 1.0 U^3 CMACs)
        #            + F_1^-1 product ((2U)^3 * 0.25 = 2.0 U^3 CMACs)
        #            + symmetric Psi_1 lower-triangle product (0.5*(2U)^3 * 0.25 = 1.0 U^3 CMACs)
        #            + 2U rank-ns Woodbury downdates (ns^2 * U^2 CMACs).
        dims = 2 * U
        sub_pts = side ** sumis_ns
        setup_cmacs = gram_cmacs + 4.0 * (U ** 3) + float((sumis_ns ** 2) * (U ** 2))
        setup_div_sqrt = float(dims + dims * sumis_ns)
        #   - Per RE: H^H y (M*U) + Stage-I projections (ns * U^2)
        #             + Stage-II global 2U SPD inverse (1.0 U^3) + gain product (2.0 U^3) + symmetric Psi_all (1.0 U^3) + O(U^2)
        #             + 2 * dims factored concave-parabola marginalizations (`subspace_marginal`: 2 real muls per inner point
        #               in unpruned worst case -> 2.0 * U * side^ns + 5.0 * U * side^2 CMACs).
        stage1_proj = float(sumis_ns * (U ** 2))
        stage2_global = 4.0 * (U ** 3) + 4.0 * (U ** 2)
        enum_cmacs = 2.0 * U * sub_pts + 5.0 * U * (side ** 2)
        det_re_cmacs = float(M * U) + stage1_proj + stage2_global + enum_cmacs
        re_div_sqrt = float(dims + dims * sumis_ns + 2 * dims)
        re_lut_exp = float(2 * dims * sub_pts)
        latency_class = "Fixed two-stage"
        critical_serial_steps = 2 * dims

    elif method == "LFSD":
        # Setup (`fsd_ordered_qr`): Gram + full SPD inverse (0.5 U^3) + Hermitian rank-1 Schur downdates ((1/6) U^3) + ordered QR (M U^2)
        schur_downdate_cmacs = sum(0.5 * m + 0.5 * m * (m + 1) for m in range(1, U))
        setup_cmacs = gram_cmacs + full_spd_inv_cmacs + schur_downdate_cmacs + qr_cmacs
        setup_div_sqrt = 4.0 * U - 1.0  # U Cholesky rsqrt + (U-1) Schur 1/C_pp + U QR rsqrt + U 1/R_kk
        leaves = q_size ** lfsd_full
        # Per RE (`lfsd`): Q^H y + shared root fan-out across top L_f levels + (U - L_f) O(1)-sliced levels across |Q|^{L_f} paths
        root_cancel = sum((q_size ** r) * r for r in range(lfsd_full))
        root_pam = sum((q_size ** r) * side for r in range(lfsd_full))
        sliced_cancel = leaves * (0.5 * U * (U - 1) - 0.5 * lfsd_full * (lfsd_full - 1))
        sliced_pam = leaves * (U - lfsd_full) * 1.0
        det_re_cmacs = proj_re_cmacs + float(root_cancel + root_pam + sliced_cancel + sliced_pam)
        re_lut_exp = float(leaves * U * qm)  # optional 8-entry max* LUT folds (0 for max-log)
        latency_class = "Fixed pipelined tree"
        critical_serial_steps = U

    elif method == "FlexCore":
        # Setup: single-pass SQRD (M U^2) + U erfc/log level scores
        setup_cmacs = qr_cmacs + 4.0 * U
        setup_div_sqrt = 2.0 * U
        # Mean / dynamic clock-gated prefix-shared cost vs. provisioned parallel P-PE datapath worst case:
        fc_emp = measured_flexcore_prefix_cmacs(M, U, qm, flexcore_p)
        det_re_cmacs = proj_re_cmacs + fc_emp["prefix_tree_cmacs_per_re"]
        det_re_worst_cmacs = proj_re_cmacs + flexcore_p * (0.5 * U * (U - 1) + 0.5 * U * side)
        extra_fields["prefix_cancel_fraction"] = fc_emp["prefix_cancel_fraction"]
        re_lut_exp = float(flexcore_p * U * qm)
        latency_class = "Fixed parallel-PE tree"
        critical_serial_steps = U

    elif method == "K-best":
        # Setup: unified silicon MGS/SQRD QR engine (M U^2), mathematical equivalent of C++ two-pass Householder QR + Q^H
        setup_cmacs = qr_cmacs
        cpp_hh_setup_cmacs = 2.0 * M * (U ** 2) - (2.0 / 3.0) * (U ** 3) + 2.5 * M * U
        extra_fields["setup_cpp_householder_cmacs_per_re"] = round(cpp_hh_setup_cmacs / s_d, 1)
        setup_div_sqrt = 2.0 * U
        # Per RE (`Search::kbest` in `native/src/mimo_study.cpp`):
        #   - Q^H y: M * U CMACs
        #   - At level k, `min(K, |Q|^{U-1-k})` surviving parents cancel (U - 1 - k) upper layers
        #     and evaluate 2*side 1-D PAM squared errors against pre-scaled R_kk * axis_levels (0.25*side once/level + 0.5*side/parent)
        parents_by_k = [min(kbest_k, q_size ** (U - 1 - k)) for k in range(U)]
        cancel_cmacs = sum(parents_by_k[k] * (U - 1 - k) for k in range(U))
        pam_cmacs = sum(0.25 * side + parents_by_k[k] * (0.5 * side) for k in range(U))
        det_re_cmacs = proj_re_cmacs + float(cancel_cmacs + pam_cmacs)
        # Breadth-first odd-even / bitonic top-K merge-select comparator operations across U - 1 interior/leaf levels
        # (selecting K survivors out of 2*K Young-tableau candidates per stage):
        lg = int(math.ceil(math.log2(max(2 * kbest_k, 2))))
        re_compare_select = float(max(U - 1, 1) * (2 * kbest_k) * lg * (lg + 1) // 2)
        re_lut_exp = float(kbest_k * U * qm)
        latency_class = "Fixed breadth-first (select-K)"
        critical_serial_steps = U * int(math.ceil(math.log2(max(2 * kbest_k, 2))))

    elif method == "STS-SD":
        # Setup: single-pass SQRD (M U^2) + U reciprocal pivots 1/R_kk
        setup_cmacs = qr_cmacs
        setup_div_sqrt = 2.0 * U
        # Per RE: Q^H y + visited_nodes * (0.5*(U - 1) average interference MACs + 0.5*side 1-D PAM squares)
        det_re_cmacs = proj_re_cmacs + sts_mean_nodes * (0.5 * (U - 1) + 0.5 * side)
        det_re_worst_cmacs = proj_re_cmacs + sts_budget * (0.5 * (U - 1) + 0.5 * side)
        latency_class = f"Variable sequential (<= {sts_budget} nodes)"
        critical_serial_steps = sts_budget

    elif method == "Exact APP":
        # Exhaustive BICM benchmark (`Detector::exhaustive()` in `native/src/mimo_detector.cpp`, |Q|^U <= 4,096):
        q_u = q_size ** U
        setup_cmacs = gram_cmacs + gram_scale_cmacs + 0.5 * U * (U + 1) * q_u
        setup_div_sqrt = 0.0
        det_re_cmacs = mf_re_cmacs + 0.5 * U * q_size + 0.5 * U * q_u
        re_div_sqrt = 1.0
        re_lut_exp = float(q_u + U * q_size)
        latency_class = "Exhaustive benchmark"
        critical_serial_steps = int(math.ceil(math.log2(max(q_u, 2))))

    else:
        raise ValueError(f"Unknown detector: {method}")

    if det_re_worst_cmacs is None:
        det_re_worst_cmacs = det_re_cmacs

    res: dict[str, float | str] = {
        "setup_cmacs_per_tone": setup_cmacs,
        "setup_cmacs_per_re": setup_cmacs / s_d,
        "det_cmacs_per_re": det_re_cmacs,
        "det_worst_cmacs_per_re": det_re_worst_cmacs,
        "total_cmacs_per_re": setup_cmacs / s_d + det_re_cmacs,
        "div_sqrt_per_re": setup_div_sqrt / s_d + re_div_sqrt,
        "lut_exp_per_re": re_lut_exp,
        "compare_selects_per_re": re_compare_select,
        "sram_kb_273prb": round(sram_working_set_kb(method, M, U, carrier_prbs=273), 1),
        "latency_class": latency_class,
        "critical_serial_steps": critical_serial_steps,
    }
    res.update(extra_fields)
    return res


def sram_working_set_kb(method: str, M: int, U: int, carrier_prbs: int = 273) -> float:
    """On-chip SRAM working set (kB, FP16 complex = 4 B/complex, 2 B/real) for:
    - 16-PRB streaming OFDM symbol antenna buffer (`sym_buf_bytes`),
    - 16-PRB streaming int8 output LLR tile buffer (`llr_tile_bytes`, up to Q_m = 8 bits/sym), and
    - 546 half-PRB (6-tone) prepared factor blocks across the 273-PRB carrier, packing
      Hermitian / triangular U x U matrices consistently in U*(U + 1)/2 complex FP16 words
      (`2 * U * (U + 1)` bytes).
    """
    n_blocks = 2 * carrier_prbs  # 546 half-PRB (6-tone) factor blocks across 273 PRBs
    sym_buf_bytes = 4 * M * 12 * 16  # 16-PRB streaming input tile buffer in L1 baseband SRAM
    llr_tile_bytes = 16 * 12 * 12 * U * 8  # 16-PRB x 12 data sym x U layers x 8 int8 LLR bytes
    packed_tri_bytes = 2 * U * (U + 1)  # U*(U+1)/2 complex FP16 entries (4 B each)

    if method == "LMMSE":
        state_bytes = n_blocks * (packed_tri_bytes + 4 * U)  # Lower Cholesky L + inv_gain/inv_var
    elif method in ("MMSE-IRC", "MMSE-IRC (RBLW)", "MMSE-IRC (OAS)", "MMSE-IRC (OAS+MSE)"):
        # Per-block U x U Cholesky L + 16-PRB tile of M x M lower-triangular L_w + 32-block whitened H tile
        prb_lw_tile_bytes = 16 * (2 * M * (M + 1)) + 32 * (4 * M * U)
        state_bytes = prb_lw_tile_bytes + n_blocks * (packed_tri_bytes + 4 * U)
    elif method in ("CG-LMMSE", "GS-LMMSE"):
        state_bytes = n_blocks * (packed_tri_bytes + 6 * U)  # Packed Hermitian A + inv_diag + SINR
    elif method == "EP":
        state_bytes = n_blocks * packed_tri_bytes  # Packed Hermitian Gram G (cavities in tile registers)
    elif method == "OAMP":
        state_bytes = n_blocks * (4 * U * U + 2 * U * U + 2 * U)  # Full unitary V + real |V|^2 + eigvals
    elif method == "AMP":
        state_bytes = 32 * (4 * M * U + 4 * U)  # Streamed 16-PRB (32 half-PRB) tile of H + col norms
    elif method == "SUMIS":
        dims = 2 * U
        state_bytes = n_blocks * (2 * (dims * (dims + 1) // 2 + dims * 3 * dims))  # Packed real Gram + Stage-I F_1
    elif method in ("STS-SD", "LFSD", "K-best"):
        state_bytes = n_blocks * packed_tri_bytes + 32 * (4 * M * U)  # Packed upper R + 16-PRB tile Q^H
    elif method == "FlexCore":
        state_bytes = n_blocks * (packed_tri_bytes + 128 * U) + 32 * (4 * M * U)  # Packed R + 128xU uint8 plan + tile Q^H
    elif method == "Exact APP":
        q_u = min(4096, 16 ** U)
        state_bytes = n_blocks * (packed_tri_bytes + 2 * q_u)
    else:
        raise ValueError(f"Unknown detector for SRAM model: {method}")

    return (sym_buf_bytes + state_bytes + llr_tile_bytes) / 1024.0


def spatial_covariance_frontend_costs(M: int, U: int, qm: int) -> dict[str, dict[str, float]]:
    """Compare single-pass and multi-pass multi-cell spatial covariance front-ends + linear LMMSE.

    Matches `native/src/spatial_channel.cpp` and `native/tools/nr_uplink_sim_cli.cpp`
    across N5/N6 (`OAS` / `OAS+MSE`), E1 (`SigCov-Sub+MSE`), E2 (`Subspace-Ryy+MSE`),
    and two-refinement-pass E3 (`DD-Data+MSE`).
    """
    s_p = dmrs_symbols_for_users(U)
    s_d = data_symbols_for_users(U)
    side = 1 << (qm // 2)
    lmmse_re = float(detector_costs_per_tone("LMMSE", M, U, qm)["total_cmacs_per_re"])
    oas_irc = detector_costs_per_tone("MMSE-IRC", M, U, qm)
    oas_re = float(oas_irc["total_cmacs_per_re"])
    oas_sram = float(oas_irc["sram_kb_273prb"])

    # Per-PRB (12-tone) PSD cone projection `clamp_hermitian_psd_auto` (M x M Hermitian eigendecomposition
    # + clamped outer-product reconstruction: ((10/3) M^3 + 0.5 M^2(M+1)) / 12 per tone):
    psd_clamp_per_tone = ((10.0 / 3.0) * (M ** 3) + 0.5 * (M ** 2) * (M + 1)) / 12.0

    # E1 (`SigCov-Sub+MSE`): data-RE R_yy outer product across 12*S_d REs/PRB + sum_u h_u h_u^H across 12 tones
    # + PSD cone clamp + OAS shrinkage + M x M Cholesky + whiten H + whiten y + LMMSE:
    e1_cov_tone = (
        0.5 * s_d * M * (M + 1)
        + 0.5 * U * M * (M + 1)
        + psd_clamp_per_tone
        + (1.0 / 12.0) * (M ** 2)
        + (1.0 / 72.0) * (M ** 3 - M)
    )
    e1_re = (e1_cov_tone + 0.5 * (M ** 2) * U) / s_d + 0.5 * (M ** 2) + lmmse_re
    tile_slot_y_kb = (4 * M * 12 * 16 * s_d) / 1024.0
    full_slot_y_kb = (4 * M * 12 * 273 * s_d) / 1024.0

    # E2 (`Subspace-Ryy+MSE`): data R_yy + M x M Hermitian eigendecomposition + rank-U signal projection
    # + noise-complement reconstruction + OAS + Cholesky + whiten H + whiten y + LMMSE:
    e2_cov_tone = (
        0.5 * s_d * M * (M + 1)
        + psd_clamp_per_tone
        + M * (U ** 2)
        + (1.0 / 12.0) * (M ** 2)
        + (1.0 / 72.0) * (M ** 3 - M)
    )
    e2_re = (e2_cov_tone + 0.5 * (M ** 2) * U) / s_d + 0.5 * (M ** 2) + lmmse_re

    # E3 (`DD-Data+MSE`, bootstrap pilot OAS+MSE + 2 soft decision-directed refinement passes + final LMMSE):
    # - Pilot bootstrap cov + Cholesky:
    pilot_cov_re = (
        0.5 * s_p * M * U + 0.5 * s_p * M * (M + 1) + (1.0 / 12.0) * (M ** 2) + (1.0 / 72.0) * (M ** 3 - M)
    ) / s_d
    # - Each DD refinement pass (`dd_pass = 0, 1` in `nr_uplink_sim_cli.cpp`):
    #   * Whiten H + LMMSE Cholesky setup + whiten y + LMMSE solve + 1-D PAM soft moments (`2.0 * U * side` CMAC/RE)
    #   * Unwhitened residual r = y - H s_bar (M*U/RE) + r r^H (0.5*M*(M+1)/RE)
    #   * Tone-averaged variance correction -H diag(v_bar) H^H (0.5*U*M*(M+1) per tone, averaging v_u[f,s] first in silicon)
    #   * Per-PRB PSD clamp + OAS + M x M Cholesky
    one_dd_pass_re = (
        (0.5 * (M ** 2) * U) / s_d
        + 0.5 * (M ** 2)
        + lmmse_re
        + 2.0 * U * side
        + float(M * U)
        + 0.5 * M * (M + 1)
        + (0.5 * U * M * (M + 1) + psd_clamp_per_tone + (1.0 / 12.0) * (M ** 2) + (1.0 / 72.0) * (M ** 3 - M)) / s_d
    )
    e3_whitener_only_re = pilot_cov_re + 2.0 * one_dd_pass_re + (0.5 * (M ** 2) * U) / s_d + 0.5 * (M ** 2)
    e3_re = e3_whitener_only_re + lmmse_re

    return {
        "scalar_lmmse": {"cmacs_per_re": round(lmmse_re, 1), "ratio_vs_lmmse": 1.0},
        "N5_N6_pilot_oas_mse": {
            "cmacs_per_re": round(oas_re, 1),
            "ratio_vs_lmmse": round(oas_re / lmmse_re, 2),
            "sram_16prb_tile_kb": round(oas_sram, 1),
        },
        "E1_sigcov_sub_mse": {
            "cmacs_per_re": round(e1_re, 1),
            "ratio_vs_lmmse": round(e1_re / lmmse_re, 2),
            "ratio_vs_oas_mse": round(e1_re / oas_re, 2),
            "sram_16prb_tile_kb": round(oas_sram + tile_slot_y_kb, 1),
            "full_273prb_slot_y_buffer_kb": round(full_slot_y_kb, 1),
        },
        "E2_subspace_ryy_mse": {
            "cmacs_per_re": round(e2_re, 1),
            "ratio_vs_lmmse": round(e2_re / lmmse_re, 2),
            "ratio_vs_oas_mse": round(e2_re / oas_re, 2),
        },
        "E3_dd_data_mse_two_pass": {
            "cmacs_per_re": round(e3_re, 1),
            "whitener_front_end_cmacs_per_re": round(e3_whitener_only_re, 1),
            "ratio_vs_lmmse": round(e3_re / lmmse_re, 2),
            "ratio_vs_oas_mse": round(e3_re / oas_re, 2),
            "sram_16prb_tile_kb": round(oas_sram + tile_slot_y_kb, 1),
            "full_273prb_slot_y_buffer_kb": round(full_slot_y_kb, 1),
        },
    }


def npeb_learning_cost_per_bundle(M: int, U: int, n_iter: int = 10, n_taps: int = 25) -> dict[str, float]:
    """Operation count of the zero-prior (sparse-Bayesian) delay-profile learning.

    Reports both:
    1. The unoptimized dense upper bound (`cmacs_per_data_re`, without exploiting
       Toeplitz structure or Cholesky pre-whitening), and
    2. The actual Cholesky-whitened count implemented in `native/src/spatial_channel.cpp`
       (`chol_whitened_cmacs_per_data_re`, where `W = L^-1 S_hat L^-H` is formed once
       per MM iteration in S^3 = 1,728 CMACs so each atom solves only a forward
       triangular system `z = L^-1 v` in 0.5*S^2 = 72 CMACs plus `W*z` in 144 CMACs).
    """
    S = 12
    n_c = 2 * dmrs_symbols_for_users(U)
    n_occ = min(n_c, U)
    u_c = math.ceil(U / n_c)
    k_atoms = u_c * n_taps

    # 1. Unoptimized dense upper bound
    inv = (2.0 / 3.0) * S ** 3
    per_iter = S * (S + 1) / 2 * k_atoms + inv + 2 * S * S * k_atoms + 2 * S * k_atoms
    final = inv + u_c * (2 * 2 * S * n_taps + 2 * S * S * S + 2 * S * S)
    per_subsystem = M * S * (S + 1) / 2 + n_iter * per_iter + final
    cmacs_bundle = n_occ * per_subsystem

    # 2. Actual Cholesky-whitened implementation in `spatial_channel.cpp`
    chol_s = (1.0 / 6.0) * (S ** 3)  # 288
    whiten_s = float(S ** 3)         # 1,728 (two 12x12 triangular solves once per iter)
    per_iter_chol = (S * (S + 1) / 2) * k_atoms + chol_s + whiten_s + (0.5 * S * S + S * S + S) * k_atoms
    final_chol = (S * (S + 1) / 2) * k_atoms + chol_s + u_c * (35 * n_taps + 2 * S * S * S + 2 * S * S)
    cmacs_bundle_chol = n_occ * (M * S * (S + 1) / 2 + n_iter * per_iter_chol + final_chol)

    n_re_bundle = 2 * 12 * data_symbols_for_users(U)
    return {
        "subsystems": n_occ,
        "users_per_subsystem": u_c,
        "cmacs_per_bundle": cmacs_bundle,
        "cmacs_per_data_re": cmacs_bundle / n_re_bundle,
        "chol_whitened_cmacs_per_data_re": cmacs_bundle_chol / n_re_bundle,
    }


def build_vlsi_report_data() -> dict:
    """Compute the provisioned complexity of every detector and scenario.

    Writes ``results/data/vlsi_complexity.json`` (setup, mean and worst-case
    detection CMACs per data RE, SRAM working set, multi-cell covariance
    front-end costs, and derived 100 MHz FR1 throughput and latency estimates)
    and ``results/data/tables/tab_vlsi_numeric.tex``. Asserts that Stage C knobs match.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts" / "campaigns"))
    import run_uplink_phase2_stageC as _sc
    assert _sc.GUARD_KNOBS == {
        "kbest_list": 32, "flexcore_paths": 128,
        "sphere_node_budget": 256, "sumis_subspace": 3, "ep_iterations": 6,
    }, f"Stage C knobs changed: {_sc.GUARD_KNOBS}"
    scenarios = [
        ("4x3", 4, 3, 4),
        ("16x4", 16, 4, 4),
        ("16x8_q2", 16, 8, 2),
        ("16x8", 16, 8, 4),
        ("16x8_q6", 16, 8, 6),
        ("16x16_q2", 16, 16, 2),
        ("16x16", 16, 16, 4),
        ("64x16_q2", 64, 16, 2),
        ("64x16", 64, 16, 4),
        ("64x16_q6", 64, 16, 6),
        ("64x24", 64, 24, 4),
        ("64x24_q6", 64, 24, 6),
        ("256x16", 256, 16, 4),
        ("256x16_q6", 256, 16, 6),
        ("256x24", 256, 24, 4),
        ("256x24_q6", 256, 24, 6),
        ("256x48", 256, 48, 4),
    ]
    methods = [
        "LMMSE", "MMSE-IRC", "CG-LMMSE", "GS-LMMSE", "OAMP", "EP",
        "SUMIS", "LFSD", "FlexCore", "K-best", "STS-SD", "AMP",
    ]
    out: dict = {
        "campaign_knobs": dict(_sc.GUARD_KNOBS),
        "cost_boundary": {
            "included_in_gmac_per_slot": "detector setup + provisioned worst-case per-RE detection + 12-tap applied Wiener interpolation (uniform 273-PRB extrapolation)",
            "reported_separately": "10-iteration SBL covariance learning (`npeb_learning_cmacs_per_re` dense upper bound & `npeb_learning_chol_cmacs_per_re` Cholesky-whitened implementation)",
            "excluded_from_model": ["OFDM FFT", "rate recovery / de-scrambling", "QC-LDPC decoding", "off-chip memory traffic & physical I/O"],
            "assumed_64pe_16cmac_1ghz_slot_capacity_gmac": 0.512,
            "kernel_architecture_assumptions": {
                "ep_spd_inverse_cubic_factor": {"modeled": 0.5, "note": "Cholesky (1/6 U^3) + L^-1 (1/6 U^3) + Hermitian outer product L^-H L^-1 (1/6 U^3) for analytic site cancellation"},
                "kbest_qr_setup": {"modeled_silicon_mgs": "M * U^2", "cpp_host_householder": "2 * M * U^2 - (2/3) * U^3 + 2.5 * M * U"},
                "flexcore_execution": {"mean_total_re": "measured prefix-shared dynamic clock-gated schedule", "worst_re": "provisioned unshared parallel P-PE datapath P * (0.5 * U * (U - 1) + 0.5 * U * |A|)"},
                "svd_oamp_eig_cubic_factor": {"modeled": round(10.0 / 3.0, 4), "note": "Householder tridiagonalization + unitary V accumulation + implicit QR sweeps", "cordic_jacobi_range": [3.3333, 12.0]},
            },
        },
        "scenarios": {},
    }
    for label, M, U, qm in scenarios:
        s_d = data_symbols_for_users(U)
        re_per_slot_273 = 273 * 12 * s_d
        slot_sec = 0.5e-3  # mu = 1 (30 kHz) 0.5 ms slot
        est = estimation_cost_per_prb(M, U)
        npeb = npeb_learning_cost_per_bundle(M, U)
        scen_entry = {
            "M": M, "U": U, "qm": qm, "data_symbols": s_d,
            "data_re_273prb": re_per_slot_273,
            "dmrs_est_cmacs_per_re": round(est["cmacs_per_data_re"], 1),
            "npeb_learning_cmacs_per_re": round(npeb["cmacs_per_data_re"], 1),
            "npeb_learning_chol_cmacs_per_re": round(npeb["chol_whitened_cmacs_per_data_re"], 1),
            "spatial_covariance_frontends": spatial_covariance_frontend_costs(M, U, qm),
            "methods": {},
        }
        sts = measured_sts_nodes(M, U, qm)
        scen_entry["sts_nodes"] = sts or {
            "nodes_per_re": min(float(_sc.GUARD_KNOBS["sphere_node_budget"]), float(U + 2 * qm)),
            "combination": "assumed min(B, U + 2 Qm); no bracketing Stage C record",
        }
        scen_methods = list(methods) + (["Exact APP"] if (1 << qm) ** U <= 4096 else [])
        for m in scen_methods:
            c = detector_costs_per_tone(
                m, M, U, qm,
                flexcore_p=_sc.GUARD_KNOBS["flexcore_paths"],
                kbest_k=_sc.GUARD_KNOBS["kbest_list"],
                sts_mean_nodes=scen_entry["sts_nodes"]["nodes_per_re"],
                sts_budget=_sc.GUARD_KNOBS["sphere_node_budget"],
                ep_iters=_sc.GUARD_KNOBS["ep_iterations"],
                sumis_ns=_sc.GUARD_KNOBS["sumis_subspace"],
                lfsd_full=_sc.lfsd_levels(qm),
            )
            c["total_worst_cmacs_per_re"] = float(c["setup_cmacs_per_re"]) + float(c["det_worst_cmacs_per_re"])
            learn_re = scen_entry["npeb_learning_cmacs_per_re"]
            mean_re = float(c["total_cmacs_per_re"]) + est["cmacs_per_data_re"]
            worst_re = float(c["total_worst_cmacs_per_re"]) + est["cmacs_per_data_re"]
            gmac_mean_per_slot = (mean_re * re_per_slot_273) / 1e9
            gmac_worst_per_slot = (worst_re * re_per_slot_273) / 1e9
            tmac_per_sec = gmac_worst_per_slot / slot_sec / 1e3
            c_round = {
                k: (round(v, 1) if isinstance(v, float) else v)
                for k, v in c.items()
            }
            c_round["fr1_100mhz_gmac_per_slot"] = round(gmac_mean_per_slot, 3)
            c_round["fr1_100mhz_worst_gmac_per_slot"] = round(gmac_worst_per_slot, 3)
            c_round["fr1_100mhz_tmac_per_s"] = round(tmac_per_sec, 3)
            c_round["fr1_100mhz_with_learning_gmac_per_slot"] = round(((worst_re + learn_re) * re_per_slot_273) / 1e9, 3)
            cycles_per_tone_batch = math.ceil((273 * 12) / 64)
            engine_cmac_cycles = (float(c["setup_cmacs_per_tone"]) + s_d * float(c["det_worst_cmacs_per_re"])) / 16.0
            symbol_batch_cycles = cycles_per_tone_batch * (engine_cmac_cycles / s_d + int(c["critical_serial_steps"]))
            c_round["amortized_symbol_batch_us_64pe_1ghz"] = round(symbol_batch_cycles / 1e3, 1)
            ideal_det_slot_us = (re_per_slot_273 * float(c["total_worst_cmacs_per_re"])) / (64.0 * 16.0 * 1e3)
            c_round["ideal_slot_det_compute_us_64pe_1ghz"] = round(ideal_det_slot_us, 1)
            scen_entry["methods"][m] = c_round
        # Also include T=8 CG/GS variants for Pareto diagnostics
        for m_base, disp_t8 in (("CG-LMMSE", "CG-LMMSE (T=8)"), ("GS-LMMSE", "GS-LMMSE (T=8)")):
            c8 = detector_costs_per_tone(m_base, M, U, qm, linear_iters=8)
            c8["total_worst_cmacs_per_re"] = float(c8["setup_cmacs_per_re"]) + float(c8["det_worst_cmacs_per_re"])
            worst_re8 = float(c8["total_worst_cmacs_per_re"]) + est["cmacs_per_data_re"]
            c8_round = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in c8.items()}
            c8_round["fr1_100mhz_gmac_per_slot"] = round((worst_re8 * re_per_slot_273) / 1e9, 3)
            c8_round["fr1_100mhz_worst_gmac_per_slot"] = c8_round["fr1_100mhz_gmac_per_slot"]
            c8_round["fr1_100mhz_with_learning_gmac_per_slot"] = round(((worst_re8 + scen_entry["npeb_learning_cmacs_per_re"]) * re_per_slot_273) / 1e9, 3)
            scen_entry["methods"][disp_t8] = c8_round
        out["scenarios"][label] = scen_entry

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "vlsi_complexity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Write clean LaTeX booktabs table for 16x8 (16-QAM), 64x16 (64-QAM), and 256x24 (64-QAM)
    lines = [
        r"\begin{tabular}{llrrrrrrrl}",
        r"\toprule",
        r"Config & Detector & Setup/RE & Detect/RE & Total/RE & Worst/RE & $\div/\sqrt{\cdot}$ & $\exp$/LUT & SRAM & FR1-100M \\",
        r" &  & [CMAC] & [CMAC] & [CMAC] & [CMAC] & [/RE] & [/RE] & [kB] & [GCMAC/slot] \\",
        r"\midrule",
    ]
    for idx, (scen_key, scen_disp) in enumerate([
        ("16x8", r"$16\times 8$ 16Q"),
        ("64x16_q6", r"$64\times 16$ 64Q"),
        ("256x24_q6", r"$256\times 24$ 64Q"),
    ]):
        if idx > 0:
            lines.append(r"\midrule")
        sc = out["scenarios"][scen_key]
        for j, m in enumerate(methods):
            mc = sc["methods"][m]
            head = scen_disp if j == 0 else ""
            name = "SVD-OAMP" if m == "OAMP" else (f"{m}$^\\dagger$" if m == "STS-SD" and "threshold_db" in sc["sts_nodes"] else m)
            lines.append(
                f"    {head} & {name} & {mc['setup_cmacs_per_re']:,.0f} & "
                f"{mc['det_cmacs_per_re']:,.0f} & \\textbf{{{mc['total_cmacs_per_re']:,.0f}}} & "
                f"{mc['total_worst_cmacs_per_re']:,.0f} & "
                f"{mc['div_sqrt_per_re']:.1f} & {mc['lut_exp_per_re']:,.0f} & "
                f"{mc['sram_kb_273prb']:,.0f} & {mc['fr1_100mhz_worst_gmac_per_slot']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_vlsi_numeric.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {DATA_DIR / 'vlsi_complexity.json'} and {TAB_DIR / 'tab_vlsi_numeric.tex'}")
    return out


if __name__ == "__main__":
    build_vlsi_report_data()
