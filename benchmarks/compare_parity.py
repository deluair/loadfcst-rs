#!/usr/bin/env python3
"""Parity & speedup comparator between Rust `--release` `loadfcst` CLI and Python reference.

Runs both Rust (`loadfcst parity` / `loadfcst bench`) and Python (`bench_python.py`)
on `benchmarks/data/parity.csv` and `benchmarks/data/scale.csv` (plus real EIA panel
`benchmarks/data/eia_state_monthly_panel_real.csv` if present), checks every numerical
output against `1e-9` tolerance (relative-scaled by `max(1.0, |expected|)` for large
MW/MWh quantities, AND tracks raw `max_abs_diff`), and prints a clean JSON summary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TOLERANCE = 1e-9


def find_rust_binary(repo_root: Path) -> Path:
    candidates = []
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "loadfcst")
    candidates.append(repo_root / "target" / "release" / "loadfcst")
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Compiled Rust release binary `loadfcst` not found; checked: "
        + ", ".join(str(c) for c in candidates)
    )


def run_rust_cmd(binary: Path, subcmd: str, csv_path: Path, extra_args: list[str] | None = None) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [str(binary), subcmd, "--input", str(csv_path), "--output", str(out_path)]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rust command failed ({proc.returncode}): {' '.join(cmd)}\n"
                f"stderr: {proc.stderr.strip()}"
            )
        with out_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    finally:
        out_path.unlink(missing_ok=True)


def compare_values(
    rust_val: Any,
    py_val: Any,
    prefix: str,
    records: list[dict[str, Any]],
    skip_keys: set[str] | None = None,
) -> None:
    skip = skip_keys or set()
    if isinstance(rust_val, dict) and isinstance(py_val, dict):
        for key in py_val:
            if key in skip or key not in rust_val:
                continue
            path = f"{prefix}.{key}" if prefix else key
            compare_values(rust_val[key], py_val[key], path, records, skip)
        return

    if isinstance(rust_val, list) and isinstance(py_val, list):
        if len(rust_val) != len(py_val):
            records.append(
                {
                    "field": prefix,
                    "status": "FAIL",
                    "reason": f"length mismatch: rust={len(rust_val)} python={len(py_val)}",
                    "max_abs_diff": math.inf,
                    "max_rel_diff": math.inf,
                }
            )
            return
        if not py_val:
            return
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in py_val):
            abs_diffs = [abs(float(a) - float(b)) for a, b in zip(rust_val, py_val)]
            rel_diffs = [
                abs(float(a) - float(b)) / max(1.0, abs(float(b)))
                for a, b in zip(rust_val, py_val)
            ]
            max_abs = max(abs_diffs)
            max_rel = max(rel_diffs)
            idx_max = rel_diffs.index(max_rel)
            records.append(
                {
                    "field": prefix,
                    "n": len(py_val),
                    "max_abs_diff": max_abs,
                    "max_rel_diff": max_rel,
                    "worst_index": idx_max,
                    "rust_val": float(rust_val[idx_max]),
                    "py_val": float(py_val[idx_max]),
                    "pass": max_rel <= TOLERANCE,
                }
            )
            return
        for i, (ra, pb) in enumerate(zip(rust_val, py_val)):
            compare_values(ra, pb, f"{prefix}[{i}]", records, skip)
        return

    if isinstance(py_val, bool) or isinstance(rust_val, bool):
        ok = bool(rust_val) == bool(py_val)
        records.append(
            {
                "field": prefix,
                "max_abs_diff": 0.0 if ok else 1.0,
                "max_rel_diff": 0.0 if ok else 1.0,
                "rust_val": bool(rust_val),
                "py_val": bool(py_val),
                "pass": ok,
            }
        )
        return

    if isinstance(py_val, (int, float)) and isinstance(rust_val, (int, float)):
        a = float(rust_val)
        b = float(py_val)
        abs_diff = abs(a - b)
        rel_diff = abs_diff / max(1.0, abs(b))
        records.append(
            {
                "field": prefix,
                "max_abs_diff": abs_diff,
                "max_rel_diff": rel_diff,
                "rust_val": a,
                "py_val": b,
                "pass": rel_diff <= TOLERANCE,
            }
        )
        return

    if isinstance(py_val, str) and isinstance(rust_val, str):
        ok = rust_val == py_val
        records.append(
            {
                "field": prefix,
                "max_abs_diff": 0.0 if ok else 1.0,
                "max_rel_diff": 0.0 if ok else 1.0,
                "rust_val": rust_val,
                "py_val": py_val,
                "pass": ok,
            }
        )


def summarize_parity(records: list[dict[str, Any]], tol: float) -> dict[str, Any]:
    # Ignore non-parity diagnostic metrics (e.g., duality_gap is solver-internal residual).
    checked = [r for r in records if not r["field"].endswith(".duality_gap")]
    failures = [r for r in checked if not r.get("pass", False)]
    max_abs = max((r["max_abs_diff"] for r in checked), default=0.0)
    max_rel = max((r["max_rel_diff"] for r in checked), default=0.0)
    worst_abs = max(checked, key=lambda r: r["max_abs_diff"], default=None)
    worst_rel = max(checked, key=lambda r: r["max_rel_diff"], default=None)
    return {
        "pass": len(failures) == 0,
        "tolerance": tol,
        "fields_checked": len(checked),
        "fields_failed": len(failures),
        "max_abs_diff": max_abs,
        "max_abs_field": worst_abs["field"] if worst_abs else None,
        "max_rel_diff": max_rel,
        "max_rel_field": worst_rel["field"] if worst_rel else None,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Rust vs Python parity and benchmark speedups.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--python-json",
        type=Path,
        default=Path(__file__).resolve().parent / "python_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to also save JSON summary.",
    )
    parser.add_argument("--runs", type=int, default=3, help="Benchmark warm repetitions.")
    parser.add_argument("--threads", type=int, default=0, help="Rust worker thread count (0 = auto).")
    parser.add_argument(
        "--reuse-python",
        action="store_true",
        help="Reuse existing benchmarks/python_results.json instead of re-running bench_python.py.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    binary = find_rust_binary(repo_root)

    if not args.reuse_python or not args.python_json.exists():
        bench_py = Path(__file__).resolve().parent / "bench_python.py"
        cmd = [
            sys.executable,
            str(bench_py),
            "--data-dir",
            str(args.data_dir),
            "--output",
            str(args.python_json),
            "--runs",
            str(args.runs),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"bench_python.py failed with exit code {proc.returncode}")

    with args.python_json.open("r", encoding="utf-8") as fh:
        py_data = json.load(fh)

    skip_meta = {
        "command",
        "version",
        "source",
        "elapsed_ms",
        "load_ms",
        "duality_gap",
    }

    parity_summary: dict[str, Any] = {}
    bench_summary: dict[str, Any] = {}
    all_pass = True

    datasets: list[tuple[str, Path]] = [
        ("parity_csv", args.data_dir / "parity.csv"),
        ("scale_csv", args.data_dir / "scale.csv"),
    ]
    eia_csv = args.data_dir / "eia_state_monthly_panel_real.csv"
    if eia_csv.exists() and "eia_panel" in py_data.get("parity", {}):
        datasets.append(("eia_panel", eia_csv))

    for key, csv_path in datasets:
        rust_par = run_rust_cmd(binary, "parity", csv_path, ["--threads", str(args.threads)])
        py_par = py_data["parity"][key]
        recs: list[dict[str, Any]] = []
        compare_values(rust_par, py_par, "", recs, skip_keys=skip_meta)
        summ = summarize_parity(recs, TOLERANCE)
        summ["n_obs"] = rust_par.get("n_obs")
        summ["rust_parity_ms"] = rust_par.get("elapsed_ms")
        summ["python_parity_ms"] = py_par.get("elapsed_ms")
        parity_summary[key] = summ
        if not summ["pass"]:
            all_pass = False

    for key, csv_path in [
        ("parity_csv", args.data_dir / "parity.csv"),
        ("scale_csv", args.data_dir / "scale.csv"),
    ]:
        rust_b = run_rust_cmd(
            binary,
            "bench",
            csv_path,
            ["--runs", str(args.runs), "--threads", str(args.threads)],
        )
        py_b = py_data["bench"][key]
        rust_med = float(rust_b["median_ms"])
        py_med = float(py_b["median_ms"])
        comp_speedup = {}
        for ck, py_ms in py_b.get("component_median_ms", {}).items():
            r_ms = rust_b.get("component_median_ms", {}).get(ck)
            if r_ms and r_ms > 0:
                comp_speedup[ck] = {
                    "rust_ms": float(r_ms),
                    "python_ms": float(py_ms),
                    "speedup_x": float(py_ms) / float(r_ms),
                }
        bench_summary[key] = {
            "n_obs": rust_b.get("n_obs"),
            "rust_threads": rust_b.get("threads"),
            "runs": args.runs,
            "rust_cold_ms": float(rust_b["cold_ms"]),
            "rust_median_ms": rust_med,
            "python_cold_ms": float(py_b["cold_ms"]),
            "python_median_ms": py_med,
            "speedup_x": py_med / rust_med if rust_med > 0 else math.inf,
            "python_peak_rss_mb": py_data.get("peak_rss_mb"),
            "components": comp_speedup,
        }

    report = {
        "binary": str(binary),
        "tolerance": TOLERANCE,
        "all_parity_pass": all_pass,
        "parity": parity_summary,
        "bench": bench_summary,
    }

    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
