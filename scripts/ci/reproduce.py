#!/usr/bin/env python3
"""
reproduce.py: rebuild the committed artifacts from the committed captures and
diff them against what is committed (`make reproduce`).

    python scripts/ci/reproduce.py                 # fast set, ~3-5 min on 4 cores
    python scripts/ci/reproduce.py --full          # + beta grid, C22 waterfall, S3 null
    python scripts/ci/reproduce.py --only greeks,c7
    python scripts/ci/reproduce.py --status data_store/reproduce/status.json

The pattern is the Open Source Risk Engine's (ORE) Output vs ExpectedOutput:
every step runs the same command the README lists for regenerating an
artifact, inside a throwaway copy of the repository (the tracked files, i.e.
the code, the captures under data_store/ and the committed artifacts), so the
real data_store/ is never written. The regenerated files are then compared
with the committed ones under a per-artifact tolerance, and a report
(<out>/report.md, <out>/report.json) lists the largest deviation found for
every artifact. The exit status is 1 if any artifact is outside tolerance.

Tolerances (TOLERANCES below) are relative to each column's (or value's)
scale. The backtest, Greeks surface and C7 study use 1e-10, the tolerance
the suite already applies to CPU-dependent last bits
(tests/artifact_tolerance.py). Calibrations use 1e-6: differential evolution
re-runs its whole trajectory, and a last-bit difference in one loss
evaluation on another CPU can move the optimum by ~1e-8 relative. The
committed refit is bit for bit on the machine that wrote it (README).

Determinism: the steps run with PYTHONHASHSEED=0 and one BLAS/OpenMP thread.

--status PATH also writes the run's result as one small JSON (status_record:
the commit, the Actions run, when it finished, how many artifacts were
checked, within tolerance and exact (deviation 0), the largest deviation and
every failure), whatever the outcome. The weekly workflow
(.github/workflows/reproduce.yml) commits it as data_store/reproduce/status.json
and Model Risk prints 'Last reproduced <date>: k of n artifacts within
tolerance (b exact)' from it (FUND_GRADE_PLAN 0.3).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = "data_store"
# The pickled results hold project objects (TradeRecord, ...): unpickling them
# here needs the package importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keys of a calibration pickle that legitimately differ run to run.
VOLATILE_KEYS = {"fit_time", "fit_cpu_time", "run_utc"}
# save() adds the pre-C22 'losses' alias; the daily pipeline's pickles omit it.
OPTIONAL_KEYS = {"losses"}
# Provenance in a calibration pickle: how T, carry and anchors were chosen
# ("methods") and counts describing the input chain ("chain_diagnostics").
# They are compared and every difference is reported, but only the model's
# outputs can fail a check: the committed pickles predate later provenance
# fields, and a fit made from the live download records the raw download's
# line counts where a refit from the stored chain (two-sided lines only)
# records its own.
PROVENANCE_KEYS = {"methods", "chain_diagnostics",
                   # C23 records of how a fit was made, absent from every earlier
                   # pickle: the optimiser and its multi-start runs (with timings),
                   # the identifiability report, the VVIX check and the rate reference
                   "optimizer", "optimizer_message", "multistart", "identifiability",
                   "vvix_check", "de_check", "rate_reference"}
# A multi-start TRF fit's n_evals is the sum of its runs' evaluation counts
# (multistart.n_residual_evals + n_jacobian_evals, provenance above): a start
# that does not win can stop one iteration apart across machines while the
# accepted fit agrees to ~1e-13, so for those fits it is reported, not failed.
# Likewise de_message, which for those fits is the winning start's TRF stop
# reason (ftol or xtol, whichever it met first).
TRF_PROVENANCE_KEYS = PROVENANCE_KEYS | {"n_evals", "de_message"}

TOLERANCES = {
    "backtest": 1e-10,
    "greeks": 1e-10,
    "scenario": 1e-10,
    "c7": 1e-10,
    "calibration": 1e-6,
    "beta_grid": 1e-9,      # CSV written at 10 significant digits
    "bridge": 1e-9,
    "s3_null": 0.0,         # a 200-path p-value (1 + k)/201: exact
}

ENV = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1", "BROWSER": "true", "MPLBACKEND": "Agg"}

_BACKTEST = ("from joint_vol_calibration.backtest.run_backtest import _load_data, load_pdv_vol\n"
             "from joint_vol_calibration.backtest.backtest_engine import BacktestEngine\n"
             "spx, vix = _load_data()\n"
             "eng = BacktestEngine(pdv_vol_series=load_pdv_vol())\n"
             "eng.run(spx, vix)\n"
             "eng.compute_metrics()\n"
             "eng.save()\n")
# A committed fit is refitted on the inputs it recorded: its VIX targets (C23
# restated the database's VIX family as Cboe's closes) and its rate reference
# (joint_calibrator.recorded_inputs), with the optimiser that made it: every fit
# before C23 is differential evolution (no 'optimizer' key; one worker, so the
# refit is bit for bit), the daily bot's since then multi-start TRF warmed from
# the previous accepted fit. They are read from the COMMITTED pickle in the
# checkout ({ref}): run_step deletes the copy's pickle before the refit.
# A TRF fit is refitted with the settings it recorded (methods.optimizer): the
# warm start's parameters (warm_start="auto" would read the previous fit from
# the scratch copy, which a parallel step may be deleting or rewriting), the
# number of Sobol starts, the Jacobian and the DE check. And with the inputs
# the bot had when it fitted, which the record has gained since: the Treasury
# curve of the date it recorded (curve_date; the bot can fit before Treasury
# publishes the session's curve, which a later run then stores), and no VX
# futures when it recorded none (their capture began on 2026-10-30, and the
# record was backfilled; they are scored out of sample only).
_REFIT = ("import pickle\n"
          "from joint_vol_calibration.calibration.joint_calibrator import (\n"
          "    JointCalibrator, recorded_inputs)\n"
          "from joint_vol_calibration.data import rates\n"
          "with open({ref!r}, 'rb') as f:\n"
          "    ref = pickle.load(f)\n"
          "rr = ref.get('rate_reference') if isinstance(ref.get('rate_reference'), dict) else {{}}\n"
          "cd = rr.get('curve_date') if rr.get('kind') == 'treasury_curve' else None\n"
          "get_zero_curve = rates.get_zero_curve\n"
          "if cd:\n"
          "    rates.get_zero_curve = lambda as_of, **kw: get_zero_curve(\n"
          "        cd if as_of == {session!r} else as_of, **kw)\n"
          "try:\n"
          "    c = JointCalibrator(as_of_date={session!r}, **recorded_inputs(ref))\n"
          "finally:\n"
          "    rates.get_zero_curve = get_zero_curve\n"
          "if ref.get('n_vx_futures') == 0 and len(getattr(c, 'vx_futures', ())):\n"
          "    c.vx_futures = c.vx_futures.iloc[:0]\n"
          "opt = 'de' if ref.get('optimizer', 'de') == 'de' else 'trf'\n"
          "kw = {{}}\n"
          "if opt == 'trf':\n"
          "    m = ref['methods']['optimizer']\n"
          "    ws = m.get('warm_start')\n"
          "    kw = dict(warm_start=ws['params'] if isinstance(ws, dict) else None,\n"
          "              n_starts=m['n_sobol_starts'], jacobian=m['jacobian'],\n"
          "              de_check=bool(m.get('de_check')))\n"
          "c.calibrate(verbose=False, optimizer=opt, **kw)\n"
          "c.save()\n")


# ── comparison ───────────────────────────────────────────────────────────────

@dataclass
class Check:
    artifact: str
    tolerance: float
    deviation: float = 0.0          # largest relative deviation found
    where: str = ""
    problems: list[str] = field(default_factory=list)   # structural mismatches
    notes: list[str] = field(default_factory=list)      # provenance differences (reported, not failed)

    @property
    def ok(self) -> bool:
        return not self.problems and self.deviation <= self.tolerance

    def note(self, dev: float, where: str) -> None:
        if not (dev <= self.deviation):     # NaN-safe: a NaN deviation is recorded
            self.deviation, self.where = dev, where


def rel_dev(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """max |a - b| / max |b| over finite b (scale of the expected column);
    NaN must meet NaN, an all-zero column must match exactly. Returns
    (deviation, index of the worst element)."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        return math.inf, -1
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if (nan_a != nan_b).any():
        return math.inf, int(np.argmax(nan_a != nan_b))
    fin = ~nan_b
    if not fin.any():
        return 0.0, -1
    diff = np.abs(a[fin] - b[fin])
    if not np.all(np.isfinite(diff)):
        bad = ~np.isfinite(diff)
        same = (a[fin] == b[fin])          # +-inf on both sides is a match
        if (bad & ~same).any():
            return math.inf, int(np.flatnonzero(fin)[np.argmax(bad & ~same)])
        diff = np.where(bad, 0.0, diff)
    scale = float(np.max(np.abs(np.where(np.isfinite(b[fin]), b[fin], 0.0))))
    worst = int(np.argmax(diff))
    if scale == 0.0:
        return (0.0 if diff[worst] == 0.0 else math.inf), int(np.flatnonzero(fin)[worst])
    return float(diff[worst] / scale), int(np.flatnonzero(fin)[worst])


def compare_frames(got: pd.DataFrame, exp: pd.DataFrame, check: Check, prefix: str = "") -> None:
    if list(got.columns) != list(exp.columns):
        check.problems.append(f"{prefix}columns differ: {sorted(set(got.columns) ^ set(exp.columns))}")
        return
    if len(got) != len(exp) or not got.index.equals(exp.index):
        check.problems.append(f"{prefix}index differs ({len(got)} vs {len(exp)} rows)")
        return
    for col in exp.columns:
        g, e = got[col], exp[col]
        if pd.api.types.is_numeric_dtype(e) and not pd.api.types.is_bool_dtype(e):
            dev, i = rel_dev(g.to_numpy(dtype=float, na_value=np.nan),
                             e.to_numpy(dtype=float, na_value=np.nan))
            check.note(dev, f"{prefix}{col}[{i}]")
        elif not g.equals(e):
            check.problems.append(f"{prefix}column {col!r} differs")


def compare_objects(got: Any, exp: Any, check: Check, path: str = "",
                    skip: Iterable[str] = (), optional: Iterable[str] = ()) -> None:
    """Recursive comparison of pickled results: numbers by relative deviation,
    frames column by column, everything else exactly. ``skip`` and
    ``optional`` hold dotted key paths ('fit_time', 'metrics.s3_null_p_value'):
    skipped keys are not compared, optional ones may be absent on either side."""
    skip, optional = frozenset(skip), frozenset(optional)

    def sub(g: Any, e: Any, p: str) -> None:
        compare_objects(g, e, check, p, skip, optional)

    if is_dataclass(exp) and not isinstance(exp, type):
        sub(asdict(got) if is_dataclass(got) and not isinstance(got, type) else got, asdict(exp), path)
        return
    if isinstance(exp, pd.DataFrame):
        if not isinstance(got, pd.DataFrame):
            check.problems.append(f"{path}: expected a DataFrame")
        else:
            compare_frames(got, exp, check, prefix=f"{path}.")
        return
    if isinstance(exp, pd.Series):
        sub(got.to_frame() if isinstance(got, pd.Series) else got, exp.to_frame(), path)
        return
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            check.problems.append(f"{path}: expected a dict")
            return

        def kp(k: Any) -> str:
            return f"{path}.{k}" if path else str(k)
        missing = [k for k in exp if k not in got and kp(k) not in skip | optional]
        extra = [k for k in got if k not in exp and kp(k) not in skip | optional]
        if missing or extra:
            check.problems.append(f"{path or 'top level'}: keys missing {sorted(map(str, missing))} "
                                  f"extra {sorted(map(str, extra))}")
        for k in exp:
            if kp(k) in skip or k not in got:
                continue
            sub(got[k], exp[k], kp(k))
        return
    if isinstance(exp, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(exp):
            check.problems.append(f"{path}: length {len(got) if hasattr(got, '__len__') else '?'} "
                                  f"vs {len(exp)}")
            return
        if exp and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in exp):
            dev, i = rel_dev(np.asarray(got, float), np.asarray(exp, float))
            check.note(dev, f"{path}[{i}]")
            return
        for i, (g, e) in enumerate(zip(got, exp)):
            sub(g, e, f"{path}[{i}]")
        return
    if isinstance(exp, np.ndarray) and exp.dtype.kind in "fiuc":
        dev, i = rel_dev(np.asarray(got), exp)
        check.note(dev, f"{path}[{i}]")
        return
    if isinstance(exp, (float, np.floating)) or (isinstance(exp, (int, np.integer))
                                                 and not isinstance(exp, bool)
                                                 and isinstance(got, (float, np.floating))):
        dev, _ = rel_dev(np.array([got], dtype=float), np.array([exp], dtype=float))
        check.note(dev, path)
        return
    if hasattr(exp, "__dict__") and not isinstance(exp, type):
        sub(vars(got) if hasattr(got, "__dict__") else got, vars(exp), path)
        return
    try:
        equal = bool(got == exp)
    except (ValueError, TypeError):
        equal = False
    if not equal:
        check.problems.append(f"{path}: {got!r} != {exp!r}")


def _read(path: Path) -> Any:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _at(obj: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        obj = obj[part]
    return obj


def compare_file(got_path: Path, exp_path: Path, artifact: str, tolerance: float,
                 skip: Iterable[str] = (), optional: Iterable[str] = (),
                 only: Iterable[str] = (), provenance: Iterable[str] = ()) -> Check:
    """``only``: compare just these dotted key paths of a pickled dict.
    ``provenance``: top-level keys of a pickled dict that describe inputs and
    methods (PROVENANCE_KEYS): compared, but a difference there is reported
    as a note, not a failure."""
    check = Check(artifact, tolerance)
    if not got_path.exists():
        check.problems.append("not regenerated")
        return check
    got, exp = _read(got_path), _read(exp_path)
    meta = [k for k in provenance if isinstance(got, dict) and isinstance(exp, dict)]
    if meta:
        side = Check(artifact, tolerance)
        for k in meta:
            if k in got and k in exp:
                compare_objects(got[k], exp[k], side, k)
            elif (k in got) != (k in exp):
                side.problems.append(f"{k}: present on one side only")
        check.notes.extend(side.problems)
        got = {k: v for k, v in got.items() if k not in meta}
        exp = {k: v for k, v in exp.items() if k not in meta}
    if only:
        for dotted in only:
            try:
                compare_objects(_at(got, dotted), _at(exp, dotted), check, dotted)
            except (KeyError, TypeError):
                check.problems.append(f"{dotted}: missing")
        return check
    if isinstance(exp, pd.DataFrame):
        compare_frames(got, exp, check)
    else:
        compare_objects(got, exp, check, skip=skip, optional=optional)
    return check


# ── steps ────────────────────────────────────────────────────────────────────

@dataclass
class Step:
    name: str
    argv: list[str]
    outputs: list[tuple[str, str, dict[str, Any]]]     # (path, tolerance key, compare kwargs)
    full_only: bool = False
    # why the step cannot run (its input could not be determined): reported as a
    # failed check by main(), never raised while the steps are being built
    error: str = ""
    # the scratch copy it runs in: TREE (the checkout as committed) or
    # RECORD_TREE (the database rebuilt from the committed record first)
    tree: str = "tree"


TREE, RECORD_TREE = "tree", "tree-record"


def v2_fits(root: Path) -> dict[str, str]:
    """Session -> optimiser ('de' when the pickle records none) of the
    committed model_version 2 Heston fits."""
    out = {}
    for p in sorted((root / DS / "calibrations").glob("joint_cal_*.pkl")):
        with open(p, "rb") as fh:
            ref = pickle.load(fh)
        if ref.get("model_version") == 2:
            out[p.stem.removeprefix("joint_cal_")] = ref.get("optimizer", "de")
    return out


def v2_sessions(root: Path) -> list[str]:
    """Sessions of the committed model_version 2 Heston fits."""
    return list(v2_fits(root))


def source_calibration(root: Path, artifact: str, key: bytes) -> tuple[str | None, str]:
    """The calibration a committed parquet artifact names in its provenance
    (metadata ``key``, source.calibration_file): the headline fit it was built
    from. The daily bot rebuilds the Greeks surface and the scenario grid from
    each new headline fit, so the input is read, not typed.

    Returns (path, "") or (None, why) when the artifact is missing, unreadable
    or names no source: the bot writes these files, and building the list of
    steps (which the data gate's test of the refit steps does) must not fail
    on a derived file. The step is then reported as failed by main()."""
    import pyarrow.parquet as pq
    try:
        meta = pq.read_schema(root / DS / artifact).metadata or {}
        return str(root / json.loads(meta[key])["source"]["calibration_file"]), ""
    except (OSError, KeyError, ValueError, TypeError) as exc:   # ArrowInvalid is a ValueError
        return None, f"{DS}/{artifact} names no source calibration ({type(exc).__name__}: {exc})"


def _derived_step(name: str, module: str, artifact: str, key: bytes, tol: str, root: Path) -> Step:
    py = sys.executable
    cal, why = source_calibration(root, artifact, key)
    # input: the COMMITTED fit the artifact names (the refit step may be rewriting the copy)
    return Step(name, [py, "-m", module, "--calibration", cal] if cal else [],
                [(f"{DS}/{artifact}", tol, {})], error=why)


def build_steps(root: Path, parts: Iterable[str] | None = None) -> list[Step]:
    """The reproduction steps. ``parts``: step-name prefixes to build (e.g.
    ("calibration",) for the refits only, which read nothing derived);
    None builds every step."""
    want = tuple(parts) if parts is not None else None

    def wanted(name: str) -> bool:
        # a part names a step or a prefix of its name ("calibration",
        # "calibration-2026-11")
        return want is None or name.startswith(want)

    py = sys.executable
    bt = f"{DS}/backtest"
    steps = []
    if wanted("backtest"):
        steps.append(Step("backtest", [py, "-c", _BACKTEST],
                          [(f"{bt}/full_results.parquet", "backtest", {}),
                           # the 200-path S3 null test is the --full step "s3_null"
                           (f"{bt}/full_results.pkl", "backtest", {"skip": {"metrics.s3_null_p_value"}})]))
    if wanted("greeks"):
        steps.append(_derived_step("greeks", "joint_vol_calibration.greeks.risk_monitor",
                                   "greeks/greeks_surface.parquet", b"greeks_provenance", "greeks", root))
    if wanted("c7"):
        steps.append(Step("c7", [py, "-m", "joint_vol_calibration.backtest.run_backtest", "--c7"],
                          [(f"{bt}/delta_hedge_2020.parquet", "c7", {})]))
    if wanted("scenario") and (root / DS / "greeks" / "scenario_grid.parquet").exists():
        steps.append(_derived_step("scenario", "joint_vol_calibration.greeks.scenario_grid",
                                   "greeks/scenario_grid.parquet", b"scenario_provenance", "scenario", root))
    # The daily bot's fits (multi-start TRF) were made from chains and market
    # rows it commits as files (data_store/options, data_store/market), not in
    # the committed database, which the bot does not update: they are refitted
    # in RECORD_TREE, whose database main() rebuilds from that record first
    # (pipeline resync-db). The DE fits before them were made from the
    # committed database and are refitted on it, bit for bit.
    steps.extend(Step(f"calibration-{s}", [py, "-c", _REFIT.format(
                          session=s, ref=str(root / DS / "calibrations" / f"joint_cal_{s}.pkl"))],
                      [(f"{DS}/calibrations/joint_cal_{s}.pkl", "calibration",
                        {"skip": VOLATILE_KEYS, "optional": OPTIONAL_KEYS,
                         "provenance": PROVENANCE_KEYS if opt == "de" else TRF_PROVENANCE_KEYS})],
                      tree=TREE if opt == "de" else RECORD_TREE)
                 for s, opt in v2_fits(root).items() if wanted(f"calibration-{s}"))
    rest = [
        Step("beta_grid", [py, "-m", "joint_vol_calibration.backtest.run_backtest", "--beta-sensitivity",
                           "--csv", f"{bt}/beta_sensitivity.csv"],
             [(f"{bt}/beta_sensitivity.csv", "beta_grid", {})], full_only=True),
        Step("bridge", [py, "-m", "joint_vol_calibration.backtest.c22_bridge",
                        "--csv", f"{bt}/c22_bridge.csv"],
             [(f"{bt}/c22_bridge.csv", "bridge", {})], full_only=True),
        # C23 data-correction waterfall: 4 backtests, about 20 s
        Step("c23_bridge", [py, "-m", "joint_vol_calibration.backtest.c23_bridge",
                            "--csv", f"{bt}/c23_bridge.csv"],
             [(f"{bt}/c23_bridge.csv", "bridge", {})]),
        Step("s3_null", [py, "-m", "joint_vol_calibration.backtest.run_backtest", "--no-wf"],
             [(f"{bt}/full_results.pkl", "s3_null", {"only": ["metrics.s3_null_p_value"]})],
             full_only=True),
    ]
    steps += [s for s in rest if wanted(s.name)]
    return steps


def copy_tree(src: Path, dst: Path) -> None:
    """The tracked files of the checkout (code, captures, committed artifacts)."""
    files = subprocess.run(["git", "ls-files", "-z"], cwd=src, capture_output=True, check=True).stdout
    for rel in filter(None, files.decode().split("\0")):
        s = src / rel
        if s.is_file():
            d = dst / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)


def rebuild_record_database(tree: Path, log_dir: Path) -> int:
    """Rebuild the scratch copy's database from the committed record, offline
    (python -m joint_vol_calibration.data.pipeline resync-db): the market
    partitions and every committed chain, as the daily bot stored them."""
    env = {**os.environ, **ENV, "PYTHONPATH": str(tree)}
    with open(log_dir / "resync-db.log", "w") as log:
        r = subprocess.run([sys.executable, "-m", "joint_vol_calibration.data.pipeline", "resync-db"],
                           cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    return r.returncode


def run_step(step: Step, tree: Path, log_dir: Path) -> tuple[int, float]:
    """Run one step in the scratch tree. Its outputs are deleted first, so a
    step that exits 0 without writing them fails as "not regenerated" instead
    of comparing the committed copy with itself."""
    for rel, _, _ in step.outputs:
        (tree / rel).unlink(missing_ok=True)
    t0 = time.time()
    env = {**os.environ, **ENV, "PYTHONPATH": str(tree)}
    with open(log_dir / f"{step.name}.log", "w") as log:
        r = subprocess.run(step.argv, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    return r.returncode, time.time() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / ".reproduce")
    ap.add_argument("--full", action="store_true", help="also the beta grid, C22 waterfall and S3 null test")
    ap.add_argument("--only", help="comma-separated step names (prefix match, e.g. calibration)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--keep", action="store_true", help="keep the scratch tree")
    ap.add_argument("--status", type=Path, default=None,
                    help="also write the result as a status JSON here (status_record)")
    args = ap.parse_args(argv)

    want = [w.strip() for w in args.only.split(",") if w.strip()] if args.only else None
    steps = [s for s in build_steps(ROOT, parts=want) if args.full or not s.full_only]
    out = args.out.resolve()
    logs = out / "logs"
    trees = {name: out / name for name in sorted({s.tree for s in steps} | {TREE})}
    for t in trees.values():
        if t.exists():
            shutil.rmtree(t)
    logs.mkdir(parents=True, exist_ok=True)
    # The default output (.reproduce/) is inside the checkout: keep it out of git status.
    if out.is_relative_to(ROOT.resolve()) and not (out / ".gitignore").exists():
        (out / ".gitignore").write_text("*\n")
    tree_error: dict[str, str] = {}
    for name, t in trees.items():
        print(f"copying the tracked files to {t} ...", flush=True)
        copy_tree(ROOT, t)
        if name == RECORD_TREE:
            print("rebuilding its database from the committed record (resync-db) ...", flush=True)
            code = rebuild_record_database(t, logs)
            if code != 0:
                tree_error[name] = (f"rebuilding the database from the record failed (exit {code}); "
                                    "see logs/resync-db.log")

    # the S3 null step rewrites full_results.pkl; run it after the backtest check
    ordered = [s for s in steps if s.name != "s3_null"]
    late = [s for s in steps if s.name == "s3_null"]
    checks: list[Check] = []
    timings: dict[str, float] = {}

    def do(step: Step) -> list[Check]:
        error = step.error or tree_error.get(step.tree, "")
        if error:
            c = Check(step.name, 0.0)
            c.problems.append(f"not run: {error}")
            print(f"  {step.name:<26} not run: {error}", flush=True)
            return [c]
        tree = trees[step.tree]
        code, secs = run_step(step, tree, logs)
        timings[step.name] = secs
        print(f"  {step.name:<26} exit {code}  {secs:6.1f} s", flush=True)
        if code != 0:
            c = Check(step.name, 0.0)
            c.problems.append(f"command failed (exit {code}); see logs/{step.name}.log")
            return [c]
        out = []
        for rel, tol, kw in step.outputs:
            try:
                out.append(compare_file(tree / rel, ROOT / rel, f"{step.name}: {rel}", TOLERANCES[tol], **kw))
            except Exception as exc:          # a broken artifact is a failed check, not a crash  # noqa: BLE001
                c = Check(f"{step.name}: {rel}", TOLERANCES[tol])
                c.problems.append(f"comparison failed: {exc!r}")
                out.append(c)
        return out

    print(f"running {len(ordered) + len(late)} step(s) with {args.jobs} job(s) ...", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for res in pool.map(do, ordered):
            checks.extend(res)
    for step in late:
        checks.extend(do(step))

    report(checks, timings, out)
    if args.status:
        write_status(args.status, status_record(checks, commit=_git("rev-parse", "HEAD"), run_url=_run_url(),
                                                full=args.full))
        print(f"status: {args.status}", flush=True)
    if not args.keep:
        for t in trees.values():
            shutil.rmtree(t, ignore_errors=True)
    bad = [c for c in checks if not c.ok]
    print(f"\n{len(checks) - len(bad)}/{len(checks)} artifacts reproduce within tolerance"
          f" (report: {out / 'report.md'})")
    return 1 if bad else 0


def report(checks: list[Check], timings: dict[str, float], out: Path) -> None:
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    header = (f"Commit `{_git('rev-parse', '--short', 'HEAD')}`, {when}, Python {sys.version.split()[0]}, "
              f"numpy {np.__version__}, pandas {pd.__version__}.")
    lines = ["# Reproduction report", "", header, "",
             "| Artifact | Largest relative deviation | Where | Tolerance | Result |",
             "|---|---|---|---|---|"]
    for c in checks:
        res = "ok" if c.ok else ("FAIL: " + "; ".join(c.problems) if c.problems else "FAIL")
        if c.notes:
            text = "; ".join(n.replace("|", "/") for n in c.notes)
            res += f" (provenance differs: {text[:240]}{'...' if len(text) > 240 else ''}; see report.json)"
        lines.append(f"| {c.artifact} | {c.deviation:.2e} | {c.where or '-'} | {c.tolerance:.0e} | {res} |")
    lines += ["", "Step times (s): " + ", ".join(f"{k} {v:.1f}" for k, v in timings.items())]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "report.json").write_text(json.dumps(
        [{"artifact": c.artifact, "deviation": c.deviation, "where": c.where, "tolerance": c.tolerance,
          "ok": c.ok, "problems": c.problems, "notes": c.notes} for c in checks], indent=1) + "\n")
    print("\n".join(lines[4:]))


STATUS_SCHEMA = "reproduce_status/1"


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def status_record(checks: list[Check], commit: str, run_url: str | None, full: bool = False,
                  finished_utc: str | None = None) -> dict:
    """The run's result for data_store/reproduce/status.json: counts derived
    from the checks (n_exact: within tolerance with deviation exactly 0), the
    largest finite deviation and the artifact it is in, and every failure with
    its deviation, tolerance and problems. A NaN deviation (always a failure)
    is written as null."""
    ok = [c for c in checks if c.ok]
    finite = [c for c in checks if math.isfinite(c.deviation)]
    worst = max(finite, key=lambda c: c.deviation, default=None)
    return {
        "schema": STATUS_SCHEMA,
        "commit": commit,
        "run_url": run_url or None,
        "finished_utc": finished_utc or datetime.now(UTC).isoformat(timespec="seconds"),
        "full": bool(full),
        "n_checks": len(checks),
        "n_ok": len(ok),
        "n_exact": sum(1 for c in ok if c.deviation == 0.0),
        "max_deviation": worst.deviation if worst else None,
        "max_deviation_artifact": worst.artifact if worst else None,
        "failed": [{"artifact": c.artifact, "deviation": _finite(c.deviation), "tolerance": c.tolerance,
                    "problems": list(c.problems)} for c in checks if not c.ok],
    }


def write_status(path: Path, rec: dict) -> None:
    """Write the status JSON atomically (a temporary file, then a rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def _run_url() -> str | None:
    """The GitHub Actions run, when this runs in one."""
    server, repo, run = (os.environ.get(k)
                         for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    return f"{server}/{repo}/actions/runs/{run}" if server and repo and run else None


def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.stdout.strip() or "unknown"


if __name__ == "__main__":
    sys.exit(main())
