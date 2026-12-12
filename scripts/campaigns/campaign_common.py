"""Shared executable discovery and atomic simulator runner for MU-MIMO campaigns."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def default_sim_exe(root: Path) -> Path:
    """Resolve the default `nr_uplink_sim` binary path.

    Honors the `NR_UPLINK_SIM_EXE` environment variable first, then probes
    standard local build directories (`build_release/`, `build_zenodo/`,
    `build/`), falling back to `build_release/nr_uplink_sim(.exe)`.
    """
    env_override = os.environ.get("NR_UPLINK_SIM_EXE")
    if env_override:
        return Path(env_override)
    suffix = ".exe" if sys.platform.startswith("win") else ""
    binary = f"nr_uplink_sim{suffix}"
    for build_dir in ("build_release", "build_zenodo", "build"):
        candidate = root / build_dir / binary
        if candidate.exists():
            return candidate
    return root / "build_release" / binary


def run_atomic_sim(
    label: str,
    out_json: Path,
    cmd: list[str],
    *,
    cwd: Path,
    write_users_csv: bool = False,
) -> float:
    """Execute `nr_uplink_sim` atomically unless a valid `out_json` already exists."""
    if out_json.exists():
        try:
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            if "methods" in doc and "frames" in doc:
                return 0.0
        except Exception:
            out_json.unlink(missing_ok=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".tmp.json")
    tmp_json.unlink(missing_ok=True)
    full_cmd = list(cmd) + ["--output", str(tmp_json)]

    out_csv = out_json.with_name(f"{out_json.stem}_users.csv")
    tmp_csv = out_json.with_name(f"{out_json.stem}.tmp_users.csv")
    if write_users_csv:
        tmp_csv.unlink(missing_ok=True)
        full_cmd += ["--user-records", str(tmp_csv)]

    t0 = time.perf_counter()
    proc = subprocess.run(full_cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tmp_json.unlink(missing_ok=True)
        tmp_csv.unlink(missing_ok=True)
        raise RuntimeError(f"{label} failed ({proc.returncode}): {proc.stderr.strip()[-1500:]}")

    if write_users_csv:
        out_csv.unlink(missing_ok=True)
        tmp_csv.replace(out_csv)
    tmp_json.replace(out_json)
    print(f"[{datetime.now():%H:%M:%S}] {label} -> {dt:.2f}s", flush=True)
    return dt
