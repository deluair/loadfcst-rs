"""Zero-extra-dependency Python wrapper for the compiled Rust ``loadfcst`` CLI.

Marshals tabular inputs (CSV paths, NumPy/dict column mappings, row dicts, or
duck-typed pandas DataFrames) to temporary CSV files, invokes the compiled
``loadfcst`` binary (crate ``loadfcst-cli``), parses its structured JSON output,
and converts numeric vectors to ``numpy.ndarray`` (``float64``).

Only Python's standard library and ``numpy`` are required.

Quick doctest (runs against the compiled ``loadfcst`` binary):

>>> meta = info()
>>> meta["crate"], meta["external_dependencies"]
('loadfcst', 0)
>>> res = estimate(synthetic=720, threads=2)
>>> res["dataset_kind"], res["n_obs"]
('hourly_load_temp', 720)
>>> isinstance(res["tao_hong"]["coefficients"], np.ndarray)
True
>>> res["tao_hong"]["coefficients"].shape
(285,)
>>> res["tao_hong"]["r_squared"] > 0.85
True
>>> curve = table_to_arrays(res["penalized_spline"]["response_curve"])
>>> isinstance(curve["temp_c"], np.ndarray) and curve["temp_c"].ndim == 1
True
>>> # In-memory NumPy dict marshaling round-trip (hourly load + temperature)
>>> n = 720
>>> idx = np.arange(n, dtype=np.int64)
>>> hours = idx % 24
>>> days = (idx // 24) + 1
>>> temp = 12.0 + 6.0 * np.sin(2.0 * np.pi * hours / 24.0) + 4.0 * np.cos(2.0 * np.pi * idx / 720.0)
>>> load = 12000.0 + 40.0 * np.maximum(0.0, 18.3333 - temp) + 55.0 * np.maximum(0.0, temp - 18.3333) + 600.0 * np.sin(2.0 * np.pi * (hours - 8) / 24.0)
>>> sample = {
...     "time_index": idx + 1,
...     "year": np.full(n, 2024, dtype=np.int64),
...     "month": np.full(n, 1, dtype=np.int64),
...     "day": days,
...     "day_of_week": ((idx // 24) % 7),
...     "hour": hours,
...     "is_holiday": np.zeros(n, dtype=np.int64),
...     "load_mw": load,
...     "temp_c": temp,
... }
>>> dshw_res = dshw(sample, horizon=12, threads=2)
>>> isinstance(dshw_res["forecast_point"], np.ndarray) and dshw_res["forecast_point"].shape == (12,)
True
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "Loadfcst",
    "LoadfcstError",
    "backtest",
    "bench",
    "climate_stress",
    "demo",
    "dshw",
    "estimate",
    "find_binary",
    "hdd_cdd",
    "info",
    "parity",
    "quantile",
    "run_cli",
    "spline",
    "table_to_arrays",
    "tao_hong",
    "temp_bins",
]

# Commands that accept `--json` to suppress human-readable stdout formatting.
_JSON_FLAG_COMMANDS = frozenset(
    {
        "info",
        "demo",
        "tao-hong",
        "spline",
        "temp-bins",
        "hdd-cdd",
        "dshw",
        "quantile",
        "climate-stress",
        "backtest",
    }
)

# JSON keys representing numeric vectors even when returned empty (`[]`).
_NUMERIC_VECTOR_KEYS = frozenset(
    {
        "beta",
        "beta_ols",
        "coefficients",
        "forecast_24h",
        "forecast_point",
        "hdd_coefficients",
        "se_cluster_state",
        "se_dk_L2",
        "se_hc0",
        "se_hc1",
        "se_hc2",
        "se_hc3",
        "se_nw_bart_L4",
        "se_nw_parz_L4",
        "se_nw_qs_L4",
        "se_ols",
        "se_twoway_cluster",
        "spline_coefficients",
        "std_errors_cluster_state",
        "std_errors_driscoll_kraay_l2",
        "std_errors_hac",
        "std_errors_hac_bartlett_l24",
        "std_errors_hac_l24",
        "std_errors_hc1",
        "std_errors_ols",
        "warm_runs_ms",
    }
)


class LoadfcstError(RuntimeError):
    """Raised when the ``loadfcst`` binary cannot be located or exits with an error."""


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``loadfcst`` binary (crate ``loadfcst-cli``).

    Search order:
      1. Explicit ``binary`` argument.
      2. ``LOADFCST_BIN`` environment variable.
      3. ``CARGO_TARGET_DIR/{release,debug}/loadfcst[.exe]``.
      4. Repository-relative and CWD-relative ``target/{release,debug}/loadfcst[.exe]``.
      5. ``PATH`` lookup for ``loadfcst`` (or ``loadfcst-cli``).
    """
    if binary is not None:
        explicit = Path(binary).expanduser()
        if _is_executable(explicit):
            return explicit.resolve()
        raise LoadfcstError(f"loadfcst binary not found or not executable: {explicit}")

    env_bin = os.environ.get("LOADFCST_BIN")
    if env_bin:
        cand = Path(env_bin).expanduser()
        if _is_executable(cand):
            return cand.resolve()
        raise LoadfcstError(f"LOADFCST_BIN is set but not executable: {cand}")

    exe_names = ("loadfcst.exe", "loadfcst-cli.exe") if os.name == "nt" else ("loadfcst", "loadfcst-cli")
    candidates: list[Path] = []

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(tdir / profile / name)

    here = Path(__file__).resolve()
    roots: list[Path] = []
    if len(here.parents) >= 3:
        roots.append(here.parents[2])
    cwd = Path.cwd().resolve()
    if cwd not in roots:
        roots.append(cwd)

    for root in roots:
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(root / "target" / profile / name)

    for cand in candidates:
        if _is_executable(cand):
            return cand.resolve()

    for name in ("loadfcst", "loadfcst-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    checked = ", ".join(str(c) for c in candidates[:6])
    raise LoadfcstError(
        "Compiled Rust binary `loadfcst` not found. Build it with "
        "`cargo build --release --workspace` or set LOADFCST_BIN. "
        f"Checked: {checked}"
    )


def _format_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not np.isfinite(fval):
            raise ValueError(f"Non-finite value {value!r} cannot be passed to loadfcst CSV input")
        return repr(fval)
    return str(value)


def _write_columns_csv(columns: Mapping[str, Any], csv_path: Path) -> None:
    if not columns:
        raise ValueError("Input column mapping cannot be empty")
    headers = [str(k) for k in columns]
    col_values: list[list[Any]] = []
    n_rows: int | None = None
    for key, col in columns.items():
        if isinstance(col, np.ndarray):
            if col.ndim != 1:
                raise ValueError(f"Column '{key}' must be 1D, got shape {col.shape}")
            vals = col.tolist()
        elif isinstance(col, (str, bytes)):
            raise TypeError(f"Column '{key}' must be a sequence of values, not {type(col).__name__}")
        else:
            vals = list(col)
        if n_rows is None:
            n_rows = len(vals)
        elif len(vals) != n_rows:
            raise ValueError(f"Column '{key}' length ({len(vals)}) does not match first column ({n_rows})")
        col_values.append(vals)

    if not n_rows:
        raise ValueError("Input data has zero rows")

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for row_idx in range(n_rows):
            writer.writerow([_format_csv_cell(col[row_idx]) for col in col_values])


@contextlib.contextmanager
def _materialize_input_csv(data: Any) -> Iterator[Path | None]:
    """Yield an input CSV path for ``data``, cleaning up any temporary file on exit."""
    if data is None:
        yield None
        return

    if isinstance(data, (str, os.PathLike)):
        path = Path(data).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {path}")
        yield path
        return

    with tempfile.TemporaryDirectory(prefix="loadfcst_in_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"

        # Duck-typed pandas / polars DataFrame (no import required).
        to_csv = getattr(data, "to_csv", None)
        write_csv = getattr(data, "write_csv", None)
        if callable(to_csv):
            to_csv(csv_path, index=False)
        elif callable(write_csv):
            write_csv(csv_path)
        elif isinstance(data, np.ndarray) and data.dtype.names is not None:
            if data.ndim != 1 or len(data) == 0:
                raise ValueError("Structured NumPy array input must be non-empty and 1D")
            cols = {name: data[name] for name in data.dtype.names}
            _write_columns_csv(cols, csv_path)
        elif isinstance(data, Mapping):
            _write_columns_csv(data, csv_path)
        elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            if not data or not isinstance(data[0], Mapping):
                raise TypeError(
                    "Sequence input must be a non-empty sequence of row dictionaries"
                )
            headers = [str(k) for k in data[0]]
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
                for row in data:
                    writer.writerow([_format_csv_cell(row.get(h, "")) for h in headers])
        else:
            raise TypeError(
                "Unsupported `data` type: expected CSV path, dict of 1D arrays, "
                "structured NumPy array, sequence of row dicts, or DataFrame; "
                f"got {type(data).__name__}"
            )

        yield csv_path


def _is_json_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _marshal_json(obj: Any, *, key: str | None = None) -> Any:
    """Recursively convert numeric JSON lists to 1D ``np.ndarray`` (``float64``)."""
    if isinstance(obj, dict):
        return {k: _marshal_json(v, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        if not obj:
            if key in _NUMERIC_VECTOR_KEYS:
                return np.empty(0, dtype=np.float64)
            return []
        if all(_is_json_number(item) for item in obj):
            return np.asarray(obj, dtype=np.float64)
        return [_marshal_json(item) for item in obj]
    return obj


def table_to_arrays(records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Convert a list of record dicts (e.g., ``response_curve``, ``bins``, ``impacts``)
    into a dictionary of aligned 1D NumPy arrays.

    >>> rows = [{"temp_c": 10.0, "mw": 100.5}, {"temp_c": 20.0, "mw": 120.0}]
    >>> cols = table_to_arrays(rows)
    >>> cols["temp_c"].dtype == np.float64 and cols["mw"].tolist() == [100.5, 120.0]
    True
    """
    if not records:
        return {}
    keys = list(records[0].keys())
    out: dict[str, np.ndarray] = {}
    for k in keys:
        vals = [row.get(k) for row in records]
        if all(isinstance(v, bool) for v in vals):
            out[k] = np.asarray(vals, dtype=bool)
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            out[k] = np.asarray(vals, dtype=np.int64)
        elif all(v is None or _is_json_number(v) for v in vals):
            out[k] = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
        else:
            out[k] = np.asarray(vals)
    return out


def run_cli(
    command: str,
    data: Any = None,
    *,
    threads: int = 0,
    synthetic: int | None = None,
    extra_args: Sequence[str] | None = None,
    binary: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> dict[str, Any]:
    """Invoke any ``loadfcst`` CLI subcommand with automatic CSV/JSON marshaling.

    Parameters
    ----------
    command:
        Subcommand name (e.g., ``"estimate"``, ``"tao-hong"``, ``"spline"``,
        ``"temp-bins"``, ``"hdd-cdd"``, ``"dshw"``, ``"quantile"``,
        ``"climate-stress"``, ``"backtest"``, ``"parity"``, ``"bench"``,
        ``"demo"``, ``"info"``).
    data:
        Optional input dataset: CSV file path, dict of 1D arrays/sequences,
        structured NumPy array, sequence of row dicts, or pandas/polars DataFrame.
        Omit when using ``synthetic`` or ``command="info"``.
    threads:
        Worker thread count for ``std::thread::scope`` (``0`` = auto).
    synthetic:
        Optional synthetic hourly length passed via ``--synthetic <N>``.
    extra_args:
        Additional CLI flags passed directly to ``loadfcst``.
    binary:
        Optional explicit path to the compiled ``loadfcst`` binary.
    as_numpy:
        If ``True`` (default), convert numeric vectors in the parsed JSON into
        ``numpy.ndarray`` (``dtype=np.float64``).
    """
    bin_path = find_binary(binary)
    if data is not None and synthetic is not None:
        raise ValueError("Pass either `data` or `synthetic`, not both")

    with _materialize_input_csv(data) as input_csv, tempfile.TemporaryDirectory(
        prefix="loadfcst_out_"
    ) as out_dir:
        out_json = Path(out_dir) / "result.json"
        cmd: list[str] = [str(bin_path), command]
        if input_csv is not None:
            cmd.extend(["--input", str(input_csv)])
        elif synthetic is not None:
            cmd.extend(["--synthetic", str(int(synthetic))])

        if command != "info" and threads is not None:
            cmd.extend(["--threads", str(int(threads))])
        if extra_args:
            cmd.extend(str(a) for a in extra_args)
        if command in _JSON_FLAG_COMMANDS:
            cmd.append("--json")
        cmd.extend(["--output", str(out_json)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or proc.stdout.strip()
            raise LoadfcstError(
                f"loadfcst {command} failed (exit {proc.returncode}): {stderr}"
            )
        if not out_json.is_file():
            raise LoadfcstError(
                f"loadfcst {command} succeeded but did not write expected JSON file: {out_json}"
            )

        raw = json.loads(out_json.read_text(encoding="utf-8"))
        return _marshal_json(raw) if as_numpy else raw


def info(*, binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return build metadata, CPU parallelism, and core CMIP6 presets."""
    return run_cli("info", binary=binary)


def estimate(
    data: Any = None,
    *,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the full ``loadfcst estimate`` suite on hourly, daily, or EIA panel data."""
    return run_cli("estimate", data, threads=threads, synthetic=synthetic, binary=binary)


def parity(
    data: Any = None,
    *,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the fixed-hyperparameter ``loadfcst parity`` verification suite."""
    return run_cli("parity", data, threads=threads, synthetic=synthetic, binary=binary)


def bench(
    data: Any = None,
    *,
    runs: int = 3,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the cold + warm multi-core timing benchmark (``loadfcst bench``)."""
    return run_cli(
        "bench",
        data,
        threads=threads,
        synthetic=synthetic,
        extra_args=["--runs", str(int(runs))],
        binary=binary,
    )


def demo(
    *,
    synthetic: int = 8_760,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the self-contained synthetic demonstration (``loadfcst demo --json``)."""
    return run_cli("demo", threads=threads, synthetic=synthetic, binary=binary)


def tao_hong(
    data: Any = None,
    *,
    lag_hours: int = 0,
    ma_days: int = 0,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fit the Tao Hong (2014/2016) hourly load regression with Newey-West HAC."""
    return run_cli(
        "tao-hong",
        data,
        threads=threads,
        synthetic=synthetic,
        extra_args=["--lag-hours", str(int(lag_hours)), "--ma-days", str(int(ma_days))],
        binary=binary,
    )


def spline(
    data: Any = None,
    *,
    knots: int = 8,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fit a penalized cubic B-spline temperature-response curve (REML + HAC)."""
    return run_cli(
        "spline",
        data,
        threads=threads,
        synthetic=synthetic,
        extra_args=["--knots", str(int(knots))],
        binary=binary,
    )


def temp_bins(
    data: Any = None,
    *,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fit the Deschenes-Greenstone (2011) temperature-bin response model."""
    return run_cli("temp-bins", data, threads=threads, synthetic=synthetic, binary=binary)


def hdd_cdd(
    data: Any = None,
    *,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fit the Auffhammer-Mansur (2014) nonlinear quadratic HDD/CDD model."""
    return run_cli("hdd-cdd", data, threads=threads, synthetic=synthetic, binary=binary)


def dshw(
    data: Any = None,
    *,
    horizon: int = 24,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fit Taylor (2003) Double-Seasonal Holt-Winters (24h + 168h) and forecast."""
    return run_cli(
        "dshw",
        data,
        threads=threads,
        synthetic=synthetic,
        extra_args=["--horizon", str(int(horizon))],
        binary=binary,
    )


def quantile(
    data: Any = None,
    *,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fit 19-quantile Pinball-Loss regression via Frisch-Newton IPM."""
    return run_cli("quantile", data, threads=threads, synthetic=synthetic, binary=binary)


def climate_stress(
    data: Any = None,
    *,
    scenarios: int = 3,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run CMIP6 warming stress projections (3 core or 20 extreme-heat scenarios)."""
    return run_cli(
        "climate-stress",
        data,
        threads=threads,
        synthetic=synthetic,
        extra_args=["--scenarios", str(int(scenarios))],
        binary=binary,
    )


def backtest(
    data: Any = None,
    *,
    folds: int = 30,
    horizon: int = 24,
    threads: int = 0,
    synthetic: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run parallel rolling hourly load backtests across CPU cores."""
    return run_cli(
        "backtest",
        data,
        threads=threads,
        synthetic=synthetic,
        extra_args=["--folds", str(int(folds)), "--horizon", str(int(horizon))],
        binary=binary,
    )


class Loadfcst:
    """Reusable client binding a resolved ``loadfcst`` binary path and default thread count.

    >>> client = Loadfcst(threads=2)
    >>> out = client.hdd_cdd(synthetic=720)
    >>> out["model"], out["n_obs"]
    ('hdd_cdd', 720)
    """

    def __init__(self, binary: str | os.PathLike[str] | None = None, *, threads: int = 0) -> None:
        self.binary = find_binary(binary)
        self.threads = int(threads)

    def info(self) -> dict[str, Any]:
        return info(binary=self.binary)

    def estimate(self, data: Any = None, *, synthetic: int | None = None, threads: int | None = None) -> dict[str, Any]:
        return estimate(
            data,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def parity(self, data: Any = None, *, synthetic: int | None = None, threads: int | None = None) -> dict[str, Any]:
        return parity(
            data,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def bench(
        self,
        data: Any = None,
        *,
        runs: int = 3,
        synthetic: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        return bench(
            data,
            runs=runs,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def demo(self, *, synthetic: int = 8_760, threads: int | None = None) -> dict[str, Any]:
        return demo(
            synthetic=synthetic,
            threads=self.threads if threads is None else threads,
            binary=self.binary,
        )

    def tao_hong(
        self,
        data: Any = None,
        *,
        lag_hours: int = 0,
        ma_days: int = 0,
        synthetic: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        return tao_hong(
            data,
            lag_hours=lag_hours,
            ma_days=ma_days,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def spline(
        self,
        data: Any = None,
        *,
        knots: int = 8,
        synthetic: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        return spline(
            data,
            knots=knots,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def temp_bins(self, data: Any = None, *, synthetic: int | None = None, threads: int | None = None) -> dict[str, Any]:
        return temp_bins(
            data,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def hdd_cdd(self, data: Any = None, *, synthetic: int | None = None, threads: int | None = None) -> dict[str, Any]:
        return hdd_cdd(
            data,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def dshw(
        self,
        data: Any = None,
        *,
        horizon: int = 24,
        synthetic: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        return dshw(
            data,
            horizon=horizon,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def quantile(self, data: Any = None, *, synthetic: int | None = None, threads: int | None = None) -> dict[str, Any]:
        return quantile(
            data,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def climate_stress(
        self,
        data: Any = None,
        *,
        scenarios: int = 3,
        synthetic: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        return climate_stress(
            data,
            scenarios=scenarios,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )

    def backtest(
        self,
        data: Any = None,
        *,
        folds: int = 30,
        horizon: int = 24,
        synthetic: int | None = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        return backtest(
            data,
            folds=folds,
            horizon=horizon,
            threads=self.threads if threads is None else threads,
            synthetic=synthetic,
            binary=self.binary,
        )


if __name__ == "__main__":
    client = Loadfcst(threads=2)
    meta = client.info()
    print(
        f"loadfcst v{meta['version']} ({meta['external_dependencies']} external crates, "
        f"{meta['available_threads']} CPUs) -> {client.binary}"
    )

    repo_root = Path(__file__).resolve().parents[2]
    eia_csv = repo_root / "benchmarks" / "data" / "eia_state_monthly_panel_real.csv"
    if eia_csv.is_file():
        eia_res = client.estimate(eia_csv)
        print(
            f"[EIA Panel] n={eia_res['n_obs']}, R2={eia_res['r_squared']:.5f}, "
            f"elapsed={eia_res['elapsed_ms']:.2f} ms"
        )
        print("  beta_ols       :", np.round(eia_res["coefficients"], 4))
        print("  se_driscoll_kr :", np.round(eia_res["std_errors_driscoll_kraay_l2"], 4))

    hourly_res = client.estimate(synthetic=720)
    th = hourly_res["tao_hong"]
    curve_arr = table_to_arrays(hourly_res["penalized_spline"]["response_curve"])
    print(
        f"[Hourly Suite] n={hourly_res['n_obs']}, Tao Hong p={th['n_features']} "
        f"R2={th['r_squared']:.5f}, MAPE={th['mape_pct']:.3f}%, "
        f"elapsed={hourly_res['elapsed_ms']:.2f} ms"
    )
    print("  spline grid (C):", curve_arr["temp_c"])
    print("  response (MW)  :", np.round(curve_arr["response_mw"], 1))
