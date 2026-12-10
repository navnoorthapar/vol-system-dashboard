#!/usr/bin/env python3
"""
Daily auto-refresh for GitHub Actions.

Steps (run all, or a subset with --steps):
  market     Download the last 400 days of market data -> SQLite DB, through the
             last CLOSED NYSE session (never an in-progress bar): SPX and ^IRX
             from Yahoo; the VIX index family from Cboe's official files (Yahoo
             only as the provisional row of a session Cboe has not posted);
             the Treasury bill/par files and NY Fed SOFR (the discount curve);
             Cboe's VX futures settlements of each session since the newest
             stored (refresh_vx_futures; fail-soft)
  labels     Extend regime_labels.parquet with new trading days (rule labels),
             as of the last closed session
  calibrate  Download the SPX option chain for the last CLOSED NYSE session,
             clean it (data/option_chain.py), fit the joint Heston model and,
             if the quality gate accepts it, save joint_cal_<session>.pkl and
             only then store the chain (with its quote time) as that
             session's options snapshot. Refused ("skipped") when the live
             book cannot be that session's: during the next session (09:30
             ET to the 16:15 cutoff) or after an NYSE holiday (session_guard)
  capture    Capture Cboe's delayed-quotes SPX and VIX chains of the last CLOSED
             session (every line, timestamped) under data_store/options/cboe/,
             independent of the calibration and its gate (capture_cboe_chains)
  closebook  The same capture, of the session's closing books only: the
             regular session's last quotes, which Cboe's delayed feed can show
             from the 16:15 ET close until Global Trading Hours open at 20:15
             ET. Skipped when the feed shows another book. The session's
             surface and VIX replication are built from this book when it is
             stored and passes the quote-state gates
             (surface.quotes.select_session_chain), so the replicated VIX is
             set against the official 16:15 ET close at the instant that close
             is computed; no forward ledger (it trades on the book slot's book)
  freeze     Freeze the Flask app to static HTML -> .site-build/

Whenever capture or calibrate runs and the DB holds the last closed session,
the run records that session in the forward ledger (data_store/forward/
ledger_<session>.json, record_forward_ledger), whatever the calibration does:
on the session's full Cboe SPX capture when one is stored (every listed
expiry, so every open straddle can be marked), else on the Yahoo chain the
calibrate step downloaded plus the expiries of the open positions; never on a
book that fails the quote-state gate or predates the 16:00 ET close. After an
ACCEPTED calibration it also rebuilds what is derived from the new fit: the
session's surface report (data_store/surface/<session>/), its calibration diagnostics
(data_store/calibrations/diagnostics/<session>.json), and the Greeks surface
and scenario grid of the new headline fit (data_store/greeks/). Each is
fail-soft: a failure is reported (exit 1) but never undoes what was captured,
and the workflow commits captures and derived artifacts behind separate test
gates (refresh_session_artifacts). Every run with the calibrate step then
backfills what an earlier run failed to build or commit: a committed accepted
fit without its surface report or diagnostics, a session whose stored Cboe
book passes the quote-state gates and has no surface report (fit accepted or
not: the market surface does not wait for the Heston gate), a surface report written
under an older method (surface.report.REPORT_VERSION), or a Greeks surface /
scenario grid built from another fit than the headline
(backfill_session_artifacts, at most MAX_BACKFILL_SESSIONS sessions a run).

Persistence (unless --no-persist): the SQLite DB is a rebuildable cache and
is not what the bot commits. At the start of every run (freeze-only
re-renders included, before any download) the committed captures are
upserted into it: yearly market partitions under data_store/market/ and the
per-session SPX chains under data_store/options/ (the data layer's import_*
helpers). After the market/calibrate steps, what they captured is exported
back to those files (the export_* helpers merge and never drop a stored
row). The workflow commits both directories, so a session Yahoo later drops,
or a chain that is only quoted once, survives later runs and clean clones.

The calibrate step needs a book with live two-sided quotes, and Yahoo's chain
has none once the session has closed and no Global Trading Hours session is
open (after a Friday: on 2026-10-23 and 2026-10-30 the Saturday book slot found
1% of near-ATM lines two-sided). So the workflow runs `market,labels,closebook`
after the close and `calibrate` in the Global Trading Hours book slots (20:15
ET to 09:15 ET); a mistimed run fails closed at the quote-state gate instead
of fitting a stale/empty book. Cboe's delayed feed kept the regular session's
closing quotes on the Friday evening of 2026-10-30 (its book generated at 20:04
ET: 27,269 of 27,760 lines two-sided); the closebook step stores that book, and
on a weekday it can stand only until Global Trading Hours open (not yet
observed: a closing book that fails the quote-state gates is not used). The
Mon-Thu book slots see the Global Trading Hours book, which trades
for the NEXT session: T is measured from the quote time for such a book and
from the 16:00 ET close for a closing book (option_chain.t_origin); the VIX
index leg still uses the session's 16:15 ET closes.

Exit status (main() returns it):
  0  success, or a calibration REJECTED/SKIPPED while the newest accepted
     calibration is at most --max-calibration-age sessions old
  1  hard failure: empty SPX download, the expected NYSE session missing from
     the DB, a step that crashed, freeze failure, or a rejected/skipped
     calibration while the newest accepted one is too old

Publishable (status "publishable", $GITHUB_OUTPUT publishable=true|false) is
separate from the exit status: true when "freeze" ran and succeeded and no
publish-blocking failure happened (restore/persist failure, market-data hard
failure, expected session missing, labels step crash, freeze failure). A
rejected, skipped or stale calibration alone fails the job but does not block
publishing: the site then shows the last accepted fit with its staleness
banner, with current market data and labels.

Every run writes a machine-readable status JSON (--status-file, default
.refresh-status.json at the repo root) with the session, the steps run, the
calibration outcome and reason, the headline calibration's date and age and
the publishable flag; a Markdown summary goes to $GITHUB_STEP_SUMMARY and
key=value pairs to $GITHUB_OUTPUT when those are set. When the workflow names
the slot ($REFRESH_SLOT: close, book or manual), the run also writes its record,
committed with the captures: data_store/runs/run_<run_utc>_<slot>.json (what
ran, what the calibration did and why, the chain's quote state, the captures,
the forward ledger, the exit code, publishable and its blockers, step timings,
GITHUB_SHA and GITHUB_RUN_ID; run_record).

Importing this module has no side effects (no chdir, no logging setup, no
frozen date): everything happens in main().
"""
import argparse
import json
import logging
import os
import pathlib
import pickle
import subprocess
import sys
import time
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data_store"
DEFAULT_STATUS_FILE = ROOT / ".refresh-status.json"

log = logging.getLogger("cloud_refresh")

# Calendar days of history fetched before relabelling. The R2 gate is a rolling
# 252-TRADING-day quantile, so this must comfortably exceed 252 business days.
LABEL_LOOKBACK_DAYS = 900
_ADAPTIVE_WINDOW = 252
DEFAULT_MAX_CAL_AGE_SESSIONS = 3
ALL_STEPS = ("market", "labels", "capture", "closebook", "calibrate", "freeze")
# The calibration diagnostics of a new session (scripts/calibration_diagnostics.py:
# multi-start TRF, DE check, identifiability, sigma profile, rough Heston) take
# about 3 min on 4 idle CPUs; this bounds them so the job keeps its time budget.
DIAGNOSTICS_TIMEOUT_S = 20 * 60
# What derives from a fit (refresh_session_artifacts), in build order.
ARTIFACT_PARTS = ("surface", "diagnostics", "greeks", "scenario")
# Sessions whose missing artifacts one run rebuilds (backfill_session_artifacts):
# the diagnostics take ~4 min a session, the job has 45 (an accepted fit ~5).
MAX_BACKFILL_SESSIONS = 2
# The backfill's share of the 45-minute job, and how long the whole refresh may
# have run before the backfill gives way: the gates, the commits and the deploy
# come after it, and a job that hits its timeout is cancelled before the step
# that uploads the captures. A diagnostics part gets at most what is left.
BACKFILL_BUDGET_S = 12 * 60
REFRESH_BUDGET_S = 25 * 60


def _bootstrap_path() -> None:
    """Make the repo importable when run as a script (called from main())."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def latest_session_date(spx_df, now_utc: "datetime | None" = None) -> "str | None":
    """Date (YYYY-MM-DD) of the most recent CLOSED SPX session in ``spx_df``.

    This is what a calibration describes. yfinance's daily history includes
    the in-progress bar during the session, so a last row dated today (New
    York) is dropped until 16:15 ET (a workflow_dispatch at 14:00 ET must not
    label an intraday bar as the close). With ``now_utc`` None the wall clock
    is used.
    """
    if spx_df is None or len(spx_df) == 0:
        return None
    from joint_vol_calibration.data import option_chain as oc
    dates = [str(d)[:10] for d in spx_df["date"]]
    closed = oc.last_closed_session(now_utc).isoformat()
    dates = [d for d in dates if d <= closed]
    return dates[-1] if dates else None


def calibration_path(session_date: str) -> pathlib.Path:
    """Canonical location of the joint calibration for one closed session."""
    return DATA / "calibrations" / f"joint_cal_{session_date}.pkl"


def _annotate(level: str, title: str, message: str) -> None:
    """GitHub Actions workflow command (shows as an annotation on the run)."""
    msg = str(message).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::{level} title={title}::{msg}", flush=True)


class _Group:
    """::group:: / ::endgroup:: around one step's log lines; with ``timings``,
    the step's wall time in seconds goes to ``timings[key]`` (the run record)."""

    def __init__(self, name: str, timings: "dict | None" = None, key: "str | None" = None):
        self.name = name
        self.timings = timings
        self.key = key or name
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = time.monotonic()
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::group::{self.name}", flush=True)
        return self

    def __exit__(self, *exc):
        if self.timings is not None:
            self.timings[self.key] = round(time.monotonic() - self.t0, 1)
        if os.environ.get("GITHUB_ACTIONS"):
            print("::endgroup::", flush=True)
        return False


# -- Step 1: Market data -------------------------------------------------------

def download_start(today: date, last_stored: "str | None") -> date:
    """First date to download: 400 days back, or earlier when the newest stored
    session is older than that, so no gap can open between what is stored
    (DB + persisted partitions) and the download window."""
    start = today - timedelta(days=400)
    if last_stored:
        start = min(start, date.fromisoformat(last_stored[:10]) - timedelta(days=10))
    return start


def refresh_market_data(today: "date | None" = None, end: "date | None" = None) -> dict:
    """Download the market series into the SQLite DB, from download_start()
    through ``end`` (inclusive; main() passes the last CLOSED NYSE session, so
    a run during the session never stores the in-progress daily bar).

    Sources:
      spx_ohlcv, tbill_rates   Yahoo (^GSPC, ^IRX)
      VIX index family         Cboe's official files are the primary source
                               (pipeline.refresh_vix_index_family): ^VIX9D,
                               ^VIX, ^VIX3M, ^VIX6M, ^VVIX into
                               vix_term_structure and the VIX OHLC into
                               vix_daily. Yahoo's rows are stored first and
                               survive only for a session Cboe's files do not
                               have yet (source 'yfinance', "provisional"); the
                               first run after Cboe posts the print replaces
                               them, and a Yahoo row never replaces a Cboe one.
                               Sessions both sources print are cross-checked;
                               a difference above 0.25 pts is reported, not a
                               failure (Cboe's value is the one stored).
      rates_daily              the Treasury bill and par-yield files and the NY
                               Fed SOFR (rates.refresh_rates) for the years of
                               the last 10 days of the window: the discount
                               curve the calibrator, the Greeks surface and the
                               surface layer read (rates.get_zero_curve refuses
                               a curve more than 7 days old, so a feed outage
                               shows up as a fallback to ^IRX, recorded).
      vix_futures_daily        Cboe's VX daily settlements, monthly contracts,
                               of every session after the newest stored one
                               (refresh_vx_futures).

    Returns {"ok", "hard_failure", "reason", "rows", "start", "vix_family",
    "rates", "vx_futures"}; an empty or failed SPX download is a hard failure
    (the run must not publish the committed DB's stale close as current).
    VIX-family, rate and VX failures are warnings (main() annotates them).
    """
    from joint_vol_calibration.data import yf_downloader as dl
    from joint_vol_calibration.data.database import (
        get_latest_date,
        insert_spx_ohlcv,
        insert_tbill_rates,
    )

    today = today or date.today()
    start = download_start(today, get_latest_date("spx_ohlcv")).isoformat()
    end_d = end or today
    end_s = end_d.isoformat()
    log.info("[market] Downloading market data from %s -> %s", start, end_s)
    rows: dict[str, Any] = {}
    out: dict[str, Any] = {"ok": True, "hard_failure": False, "reason": "ok", "rows": rows,
                           "start": start}

    try:
        spx = dl.download_spx_ohlcv(start=start, end=end_s)
        if spx is not None and not spx.empty:
            out["rows"]["spx_ohlcv"] = insert_spx_ohlcv(spx)
            log.info("  SPX OHLCV: %d rows", out["rows"]["spx_ohlcv"])
        else:
            out.update(ok=False, hard_failure=True, reason="SPX OHLCV download returned no rows")
            log.error("  SPX OHLCV: empty download")
    except Exception as e:
        out.update(ok=False, hard_failure=True, reason=f"SPX OHLCV download failed: {e}")
        log.error("  SPX OHLCV failed: %s", e)

    try:
        df = dl.download_tbill_rate(start=start, end=end_s)
        if df is not None and not df.empty:
            out["rows"]["tbill_rates"] = insert_tbill_rates(df)
            log.info("  tbill_rates: %d rows", out["rows"]["tbill_rates"])
        else:
            log.warning("  tbill_rates: empty download")
    except Exception as e:
        log.warning("  tbill_rates failed: %s", e)

    fam = refresh_vix_family(start, end_s)
    rows.update(fam["rows"])
    out["vix_family"] = fam
    out["rates"] = refresh_discount_curve(end_d)
    out["vx_futures"] = vx = refresh_vx_futures(end_d)
    rows["vix_futures_daily"] = vx["rows"]
    return out


# A longer gap than this is a backfill (pipeline.py, the per-contract files), not
# the daily job's: the settlement file is one request per session.
VX_MAX_SESSIONS = 30


def refresh_vx_futures(end: date) -> dict:
    """VX futures (FUND_GRADE_PLAN 1.12): Cboe's daily settlements of every NYSE
    session after the newest one stored, through ``end`` (at most VX_MAX_SESSIONS),
    into vix_futures_daily; persist_captures exports them to data_store/market/
    vix_futures_daily/, so the record, not only the cache, holds them.

    Source: the session's CFE settlement file (cboe_downloader.download_vx_settlements,
    which refuses a file Cboe names for another session); a session it does not
    give is looked for in the monthly contracts' own files (cdn.cboe.com, one per
    contract, dated by row; they trail the settlement file by a session or more).
    Each session is checked before anything is stored (cboe_downloader.check_vx_session:
    monthly contracts, standard expiries, settlements in bounds, at least two still
    trading, not a repeat of the session before).

    Never raises. The VX leg is reference data (the Overview's VX panel, the fits'
    out-of-sample VX score), so a failed or late download is reported (``errors``,
    ``missing``; main() annotates it) and the slot's other steps carry on; the next
    slot retries from the newest stored session. ``ok``: the table holds ``end``."""
    import pandas as pd

    from joint_vol_calibration.data import cboe_downloader as cboe
    from joint_vol_calibration.data import database as dbm

    out: dict[str, Any] = {"ok": False, "sessions": [], "stored": [], "rows": 0, "missing": [],
                           "rejected": {}, "errors": [], "last": None, "source": {}}
    try:
        last = dbm.get_latest_date("vix_futures_daily")
        last = str(last)[:10] if last else None
        first = date.fromisoformat(last) + timedelta(days=1) if last else end
        todo = [str(t.date()) for t in dbm.nyse_sessions(first, end)]
        if len(todo) > VX_MAX_SESSIONS:
            out["errors"].append(f"the VX table ends {last}, {len(todo)} sessions before {end}; only the "
                                 f"newest {VX_MAX_SESSIONS} are fetched (backfill the rest: pipeline.py)")
            todo = todo[-VX_MAX_SESSIONS:]
        out["sessions"] = todo
        prev = dbm.get_vix_futures_curve(last) if last else None
        good: dict[str, pd.DataFrame] = {}
        for s in todo:
            try:
                rows = cboe.download_vx_settlements(s)
            except Exception as e:  # noqa: BLE001 (fail-soft: reported, the next source is tried)
                out["errors"].append(f"{s} settlement file: {type(e).__name__}: {e}")
                continue
            if rows.empty:                          # not posted (or another session's file)
                continue
            kept, why = cboe.check_vx_session(rows, s, previous=prev)
            if why:
                out["rejected"][s] = why
            if not kept.empty:
                good[s], prev = kept, kept
                out["source"][s] = "settlement file"
        missing = [s for s in todo if s not in good]
        if missing:
            try:
                hist = cboe.download_vix_futures_daily_history(start=missing[0], end=end.isoformat())
            except Exception as e:  # noqa: BLE001 (fail-soft)
                hist = pd.DataFrame()
                out["errors"].append(f"contract files: {type(e).__name__}: {e}")
            for s in missing:
                rows = hist[hist["date"] == s] if not hist.empty else hist
                if rows.empty:
                    continue
                kept, why = cboe.check_vx_session(rows, s)
                if why:
                    out["rejected"].setdefault(s, []).extend(why)
                if not kept.empty:
                    good[s] = kept
                    out["source"][s] = "contract files"
        if good:
            out["rows"] = dbm.insert_vix_futures_daily(pd.concat([good[s] for s in sorted(good)],
                                                                 ignore_index=True))
        out["stored"] = sorted(good)
        out["missing"] = [s for s in todo if s not in good]
        newest = dbm.get_latest_date("vix_futures_daily")
        out["last"] = str(newest)[:10] if newest else None
        out["ok"] = out["last"] is not None and out["last"] >= end.isoformat()
    except Exception as e:  # noqa: BLE001 (fail-soft: the slot's other steps must run)
        log.warning("  VX futures refresh failed: %s", e)
        out["errors"].append(f"VX futures refresh failed: {type(e).__name__}: {e}")
    log.info("  VX futures: stored %s (%d rows); missing %s; table ends %s", out["stored"] or "nothing",
             out["rows"], out["missing"] or "none", out["last"])
    return out


def refresh_vix_family(start: str, end: str) -> dict:
    """The VIX index family with Cboe primary (pipeline.refresh_vix_index_family),
    summarised for the status file. Yahoo's ^VIX has had bad closes (2026-02-06:
    Yahoo 20.37, Cboe 17.76) and float32 copies of every print; before C23 the
    bot overlaid Cboe on vix_daily only, while every consumer reads the term
    structure. Never raises: a failure is returned in ``errors``."""
    from joint_vol_calibration.data import pipeline
    try:
        fam = pipeline.refresh_vix_index_family(start, end)
    except Exception as e:  # noqa: BLE001 (fail-soft: the SPX close and the rest of the run stand)
        log.warning("  VIX index family refresh failed: %s", e)
        return {"ok": False, "rows": {}, "n_provisional": 0, "provisional": [],
                "n_mismatches": 0, "mismatches": [], "errors": [f"VIX index family: {e}"]}
    mm = fam["mismatches"]
    mism = [{"date": str(r.date), "ticker": str(r.ticker), "cboe": float(r.cboe),
             "yfinance": float(r.yfinance), "diff": float(r.diff)}
            for r in mm.head(20).itertuples()]
    prov = [f"{d} {t}" for d, t in fam["provisional"]]
    out: dict[str, Any] = {"ok": bool(fam["ok"]), "rows": dict(fam["rows"]), "n_provisional": len(prov),
           "provisional": prov[:20], "n_mismatches": len(mm), "mismatches": mism,
           "errors": list(fam["errors"])}
    log.info("  VIX family: %s Cboe term-structure rows, %s Yahoo; %d provisional (Yahoo only), "
             "%d cross-source mismatch(es) > 0.25 pts", out["rows"].get("vix_term_structure_cboe"),
             out["rows"].get("vix_term_structure_yfinance"), len(prov), len(mm))
    return out


def refresh_discount_curve(end: date) -> dict:
    """Treasury bills + par curve and SOFR for the years of [end - 10 days, end]
    into rates_daily (rates.refresh_rates: 2 Treasury requests a year + 1 NY
    Fed), then the curve the calibrator will use for session ``end``. Never
    raises: failures are returned in ``errors``; a missing or stale curve is
    reported in ``curve`` (the calibrator then falls back to ^IRX and records
    why)."""
    from joint_vol_calibration.data import rates
    years = ((end - timedelta(days=10)).year, end.year)
    try:
        rr = rates.refresh_rates(start_year=years[0], end_year=years[1])
    except Exception as e:  # noqa: BLE001 (fail-soft: reported; the calibrator falls back to ^IRX)
        rr = {"treasury": 0, "nyfed": 0, "fred": 0, "errors": [f"rates refresh: {e}"]}
    counts = {"treasury": rr.get("treasury", 0), "nyfed": rr.get("nyfed", 0)}
    out: dict[str, Any] = {"years": list(years), "rows": counts,
                           "errors": list(rr.get("errors") or [])}
    try:
        zc = rates.get_zero_curve(end.isoformat())
        out["curve"] = {"ok": True, "curve_date": str(zc.curve_date),
                        "r_91d": float(zc.zero_rate(91 / 365)), "r_1y": float(zc.zero_rate(1.0))}
    except Exception as e:  # noqa: BLE001 (LookupError / StaleDataError / a bad quote: reported)
        out["curve"] = {"ok": False, "reason": str(e)}
    log.info("  rates_daily: %s Treasury, %s NY Fed rows; curve for %s: %s", counts["treasury"],
             counts["nyfed"], end, out["curve"])
    return out


def market_warnings(m: dict) -> list:
    """(title, message) annotations for the soft failures of refresh_market_data:
    VIX-family cross-source mismatches (Cboe's value is stored either way), a
    failed Cboe download (Yahoo's rows stored as provisional), rate-feed errors
    and a missing or stale discount curve."""
    out = []
    fam = m.get("vix_family") or {}
    if fam.get("n_mismatches"):
        ex = "; ".join(f"{x['date']} {x['ticker']} Cboe {x['cboe']:.2f} vs Yahoo {x['yfinance']:.2f}"
                       for x in fam.get("mismatches", [])[:5])
        out.append(("VIX family cross-check",
                    (f"{fam['n_mismatches']} VIX-family print(s) differ between Cboe and Yahoo by "
                     f"more than 0.25 pts; Cboe's values are stored ({ex})")))
    if fam.get("errors"):
        out.append(("VIX family download",
                    f"{'; '.join(fam['errors'])}"
                    + ("" if fam.get("ok") else " -- Yahoo's rows stored as provisional (source "
                       "'yfinance') until Cboe's files carry those sessions")))
    vx = m.get("vx_futures") or {}
    if vx and not vx.get("ok"):
        why = "; ".join([*vx.get("errors", []),
                         *(f"{s}: {', '.join(w)}" for s, w in (vx.get("rejected") or {}).items())])
        out.append(("VX settlements",
                    f"the VX futures table ends {vx.get('last') or 'nowhere'}"
                    + (f"; not stored: {', '.join(vx['missing'])}" if vx.get("missing") else "")
                    + (f" ({why})" if why else " (Cboe has not posted them yet)")
                    + "; the next slot retries"))
    elif vx.get("rejected"):
        out.append(("VX settlements", "rows left out: " + "; ".join(
            f"{s}: {', '.join(w)}" for s, w in vx["rejected"].items())))
    rt = m.get("rates") or {}
    if rt.get("errors"):
        out.append(("Rates download", "; ".join(rt["errors"])))
    curve = rt.get("curve") or {}
    if curve and not curve.get("ok"):
        out.append(("Discount curve", (f"no usable Treasury zero curve ({curve.get('reason')}); "
                                       "the calibrator falls back to ^IRX and records it")))
    return out


def check_expected_session(now_utc: datetime) -> dict:
    """The DB must contain the last closed NYSE session (by the calendar)."""
    from joint_vol_calibration.data import option_chain as oc
    from joint_vol_calibration.data.database import get_spx_ohlcv

    expected = oc.last_closed_session(now_utc).isoformat()
    session = latest_session_date(get_spx_ohlcv(as_of_date=expected), now_utc)
    if session != expected:
        return {"ok": False, "expected": expected, "session": session,
                "reason": (f"expected NYSE session {expected} is missing from the DB "
                           f"(latest SPX row: {session})")}
    return {"ok": True, "expected": expected, "session": session, "reason": "ok"}


# -- Step 2: Regime labels -----------------------------------------------------

def extend_regime_labels(today: "date | None" = None) -> int:
    """Extend regime_labels.parquet with DETERMINISTIC RULE labels, and repair
    any stored label that disagrees with the rule. Returns rows added.

    ``today`` is the as-of session (main() passes the last closed NYSE
    session). Rows come from regime_classifier.build_rule_label_frame: each
    session's same-day features next to the rule label they produced, plus the
    pdv_iv_spread_source tag (label files are built by appending, so rows made
    under a different spread definition stay distinguishable). A missing
    observable is stored as NaN: the forward-fill this function used to apply
    stored the previous session's value under a later date (a missing ^VIX3M
    print on 2 sessions stored the 3rd-last session's ts_slope on both).

    This used to append ``clf.predict(...)`` — the XGBoost classifier's output.
    That is the model C16/C17 demoted: it loses to the "predict-yesterday"
    baseline (adaptive labels, C23 record: 74.9% vs 87.0% out of sample), so it is research-only and is not
    supposed to drive anything. But dashboard/app.py headlines the LAST ROW of
    this parquet as "the deterministic rule label, the label the backtest
    trades on", so every day the bot appended a prediction, the front page
    published the demoted model under a caption saying it was the rule.

    Two details matter for reproducing the historical labels exactly:
      * the R2 gate is ADAPTIVE (rolling 252-day 80th percentile of VVIX),
        i.e. ``vvix_threshold=None``. The fixed 100.0 default disagrees with
        the shipped history on 19.7% of days; adaptive reproduces all 4,125
        of them exactly.
      * that rolling gate therefore needs >= 252 trading days of VVIX history
        before it is meaningful, so the fetch window is ~900 calendar days
        rather than the 60 days the feature builder alone would need.
    """
    import pandas as pd

    from joint_vol_calibration.data.database import get_spx_ohlcv, get_vix_term_structure_wide
    from joint_vol_calibration.signals.regime_classifier import (
        FEATURE_COLS,
        build_rule_label_frame,
    )

    today_s = (today or date.today()).isoformat()
    rl_path = DATA / "signals" / "regime_labels.parquet"
    rl      = pd.read_parquet(rl_path)
    last_dt = rl.index.max()
    log.info("[labels] Regime labels last date: %s -- extending to %s", last_dt.date(), today_s)

    # Long enough that the trailing dates get a FULL 252-day adaptive window.
    lookback_start = str((last_dt - timedelta(days=LABEL_LOOKBACK_DAYS)).date())
    spx = get_spx_ohlcv(as_of_date=today_s, start_date=lookback_start)
    vix = get_vix_term_structure_wide(as_of_date=today_s, start_date=lookback_start)

    if spx.empty or vix.empty:
        log.warning("  Insufficient market data for feature computation; skipping")
        return 0

    frame = build_rule_label_frame(spx, vix, vvix_threshold=None)
    if frame.empty:
        log.warning("  Rule labels could not be computed; skipping")
        return 0

    # Only trust dates whose adaptive gate saw a full 252-day window inside
    # this fetch; earlier ones would be computed from a truncated history.
    if len(frame) <= _ADAPTIVE_WINDOW:
        log.warning("  Only %d labelled days fetched (< %d needed for the adaptive "
                    "gate); skipping to avoid rewriting history from a short window",
                    len(frame), _ADAPTIVE_WINDOW)
        return 0
    safe_from = frame.index[_ADAPTIVE_WINDOW]
    truth_all = frame["regime"].astype(int)

    new_idx = frame.index[frame.index > last_dt]
    n = 0
    if len(new_idx):
        new_rows = frame.loc[new_idx, list(FEATURE_COLS) + ["regime", "pdv_iv_spread_source"]].copy()
        new_rows["regime"] = new_rows["regime"].astype(int)
        rl = pd.concat([rl, new_rows])
        rl = rl[~rl.index.duplicated(keep="last")].sort_index()
        n = len(new_rows)
    else:
        log.info("  No new dates to label; regime labels already current")

    # Self-heal: overwrite any stored label in the trustworthy window that the
    # rule disagrees with. This is what repairs the rows the classifier wrote.
    repair_idx = rl.index[(rl.index >= safe_from) & rl.index.isin(frame.index)]
    if len(repair_idx):
        stored = rl.loc[repair_idx, "regime"].astype(int)
        truth  = truth_all.reindex(repair_idx)
        differ = stored != truth
        if differ.any():
            rl.loc[repair_idx[differ], "regime"] = truth[differ]
            log.info("  Repaired %d stored label(s) that disagreed with the rule "
                     "(%s → %s)", int(differ.sum()),
                     repair_idx[differ][0].date(), repair_idx[differ][-1].date())

    rl.to_parquet(rl_path)
    log.info("  Added %d new rows -> regime_labels now at %s", n, rl.index.max().date())
    return n


def rebuild_regime_labels(today: date) -> dict:
    """Recompute EVERY stored rule label and its features from the database.

    extend_regime_labels only appends and heals the trailing window its
    900-day fetch can label with a full adaptive gate. After the record
    itself is restated further back (C23: Cboe's official VIX family in place
    of Yahoo's copies, back to 2010) every row must be rebuilt from the
    restated data with the same rule (build_rule_label_frame, adaptive gate).
    The rebuilt frame must cover every stored date (nothing is dropped);
    rows after the last stored date are appended as extend would. Returns
    {"rows", "labels_changed", "changed": [(date, old, new)], "features_changed"}.
    """
    import pandas as pd

    from joint_vol_calibration.data.database import get_spx_ohlcv, get_vix_term_structure_wide
    from joint_vol_calibration.signals.regime_classifier import (
        FEATURE_COLS,
        build_rule_label_frame,
    )

    today_s = today.isoformat()
    rl_path = DATA / "signals" / "regime_labels.parquet"
    rl = pd.read_parquet(rl_path)
    spx = get_spx_ohlcv(as_of_date=today_s, start_date="2009-01-01")
    vix = get_vix_term_structure_wide(as_of_date=today_s, start_date="2009-01-01")
    frame = build_rule_label_frame(spx, vix, vvix_threshold=None)
    missing = rl.index.difference(frame.index)
    if len(missing):
        raise ValueError(f"the database cannot rebuild {len(missing)} stored label date(s) "
                         f"({missing[0].date()} ... {missing[-1].date()}); nothing written")
    cols = [*FEATURE_COLS, "regime", "pdv_iv_spread_source"]
    new = frame.loc[frame.index >= rl.index.min(), cols].copy()
    new["regime"] = new["regime"].astype(int)
    common = rl.index
    old_lab = rl["regime"].astype(int)
    new_lab = new.loc[common, "regime"]
    differ = old_lab != new_lab
    feats = new.loc[common, list(FEATURE_COLS)].astype(float)
    olds = rl[list(FEATURE_COLS)].astype(float)
    fchg = int((((feats - olds).abs() > 1e-12) | (feats.isna() ^ olds.isna())).any(axis=1).sum())
    new.attrs = dict(rl.attrs) | dict(frame.attrs)
    new.to_parquet(rl_path)
    out = {"rows": len(new), "labels_changed": int(differ.sum()),
           "changed": [(str(d.date()), int(old_lab[d]), int(new_lab[d])) for d in common[differ]],
           "features_changed": fchg, "rows_added": int((new.index > rl.index.max()).sum())}
    log.info("[labels] Rebuilt %d rows from the database: %d label(s) changed %s, features "
             "changed on %d row(s), %d row(s) added", out["rows"], out["labels_changed"],
             out["changed"], fchg, out["rows_added"])
    return out


# -- Step 3: Heston recalibration ----------------------------------------------

def session_guard(now_utc: datetime, expected: str) -> "str | None":
    """Why the live option book at ``now_utc`` cannot be session ``expected``'s
    (the last closed session), or None when it can.

    The calibrate step labels whatever book Yahoo serves as ``expected``.
    That is wrong in two cases, both refused:
      * the book belongs to a later session: from the 09:30 ET open to the
        16:15 ET cutoff (database.quote_session(now) != expected), e.g. a
        manual dispatch at 14:00 ET would store today's intraday chain as
        yesterday's calibration and snapshot;
      * an NYSE holiday (a weekday) lies between ``expected`` and today in
        New York: after a Monday holiday the Monday-evening Global Trading
        Hours book trades for Tuesday, not for Friday.
    """
    from joint_vol_calibration.data import database as dbm
    from joint_vol_calibration.data import option_chain as oc

    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    ny = now_utc.astimezone(oc.NY_TZ)
    shown = dbm.quote_session(now_utc)
    if shown != expected:
        return (f"the live option book at {ny:%Y-%m-%d %H:%M} ET holds session {shown}'s "
                f"quotes, not the last closed session {expected}: refusing to store them "
                f"as {expected} (calibrate after the 16:15 ET cutoff)")
    after = (date.fromisoformat(expected) + timedelta(days=1)).isoformat()
    hol = dbm.nyse_holidays(after, oc.ny_date(now_utc).isoformat())
    if hol:
        return (f"NYSE holiday {', '.join(hol)} lies between session {expected} and "
                f"{ny:%Y-%m-%d %H:%M} ET: the live book is not session {expected}'s (Global "
                f"Trading Hours after a holiday trade for the next session); refusing to "
                f"store it as {expected}")
    return None


CAPTURE_UNDERLYINGS = ("SPX", "VIX")


def capture_dir() -> pathlib.Path:
    return DATA / "options" / "cboe"


CLOSING_BOOK = "closing"         # cboe_downloader.book_state_at: the session's closing book


def capture_cboe_chains(now_utc: datetime, expected: str, out_dir=None,
                        closing_only: bool = False) -> dict:
    """Capture Cboe's delayed-quotes SPX and VIX chains for session ``expected``
    (cboe_downloader.capture_option_chain) and store them, timestamped, under
    data_store/options/cboe/: <und>_<session>_<HHMMSS>Z.parquet (every line of
    the chain: the options_snapshots schema, quote_time = payload timestamp
    minus the 15-minute delay, source 'cboe') and <stem>.json (timestamps,
    book state, row counts, the sha256 of the raw response).

    Independent of the Yahoo chain, the calibration and its gate: the book can
    only be fetched while it is live (the next session's Global Trading Hours
    book replaces it), so it is stored whether or not a fit is accepted.
    Refused, like the calibration, when the live book cannot be ``expected``'s
    (session_guard); a capture whose own session (the underlying's last
    trade) is not ``expected`` is not stored. One capture per underlying,
    session and book state: the retry slot skips an underlying already
    captured in the state the feed shows now (cboe_downloader.feed_book_state),
    and the closing book the close slot stores does not stop the book slot
    capturing the Global Trading Hours book after it.

    ``closing_only`` (the closebook step): capture only the session's closing
    book, the regular session's last quotes, which the feed can show from the
    16:15 ET close until Global Trading Hours open at 20:15 ET (all weekend
    after a Friday): "skipped" when the clock says the feed shows another
    book, and a download that turns out to be another book is not stored. A
    closing book that fails the quote-state gate (_live_book_refusal: emptied
    or one-sided) is "rejected" with the reason and not stored.

    Returns {"status": captured|exists|partial|skipped|failed, "reason",
    "session", "files", "captures": {und: {...}}}. Never raises: a failure
    while summarising or writing one underlying's capture (a full disk, a
    permission or pyarrow error) is that underlying's "failed", and whatever
    it left of that capture (a temporary file, a parquet without its JSON) is
    removed, so a capture is stored whole or not at all and the retry slot,
    still inside the live book, captures it again.
    """
    d = pathlib.Path(out_dir) if out_dir is not None else capture_dir()
    st: dict = {"status": "skipped", "reason": "", "session": expected, "files": [],
                "captures": {}}
    try:
        refused = session_guard(now_utc, expected)
    except Exception as e:  # noqa: BLE001 (reported; the calibration step decides for itself)
        refused = f"session check failed: {e}"
    if refused:
        st["reason"] = refused
        return st
    from joint_vol_calibration.data import cboe_downloader as cboe
    from joint_vol_calibration.data import option_chain as oc
    state = cboe.feed_book_state(now_utc, expected)
    if closing_only and state != CLOSING_BOOK:
        shown = (now_utc - cboe.QUOTE_DELAY).astimezone(oc.NY_TZ)
        st["reason"] = (f"the delayed feed shows the {state} book of {expected} (quotes of "
                        f"{shown:%Y-%m-%d %H:%M} ET), not its closing book: that stands from the "
                        "16:15 ET close to the 20:15 ET Global Trading Hours open; the book slot "
                        "captures the book it finds")
        return st
    for und in CAPTURE_UNDERLYINGS:
        # stored here, in the private store (CBOE_BOOKS_DIR) or recorded by a
        # manifest of a book moved there, in the state the feed shows now: the
        # retry slot does not capture it again
        if out_dir is None:
            found = cboe.book_captured(und, expected, data_dir=DATA, book_state=state)
        else:
            have = [p for p in sorted(d.glob(f"{und.lower()}_{expected}_*.parquet"))
                    if cboe.recorded_book_state(p) in (None, state)]
            found = str(have[-1]) if have else None
        if found:
            st["captures"][und] = {"status": "exists", "file": found}
            continue
        try:
            cap = cboe.capture_option_chain(und)
        except Exception as e:  # noqa: BLE001 (one underlying's failure must not lose the other's)
            st["captures"][und] = {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
            log.warning("  Cboe %s capture failed: %s", und, e)
            continue
        try:
            summ = cap.summary()
            if cap.frame.empty or cap.session != expected:
                why = ("empty chain" if cap.frame.empty else
                       f"the live {und} book is session {cap.session}'s, not {expected}'s")
                st["captures"][und] = {"status": "rejected", "reason": why, "summary": summ}
                log.warning("  Cboe %s capture not stored: %s", und, why)
                continue
            if closing_only and cap.book_state != CLOSING_BOOK:
                # the payload is newer than the clock said: left to the book slot
                why = (f"the feed's {und} book is the {cap.book_state} book (quoted "
                       f"{cap.quote_time}), not the session's closing book")
                st["captures"][und] = {"status": "skipped", "reason": why, "summary": summ}
                log.info("  Cboe %s capture not stored: %s", und, why)
                continue
            dead = _live_book_refusal(cap, expected) if closing_only else None
            if dead:
                # an emptied or one-sided closing book: never used, so never committed
                st["captures"][und] = {"status": "rejected", "reason": dead, "summary": summ}
                log.warning("  Cboe %s closing book not stored: %s", und, dead)
                continue
            pq_path, js_path = cboe.save_capture(cap, d)
            st["captures"][und] = {"status": "captured", "file": str(pq_path),
                                   **{k: summ[k] for k in ("quote_time", "book_state", "rows",
                                                           "two_sided_rows", "expiries", "n_bytes",
                                                           "sha256", "underlying_price")}}
        except Exception as e:  # noqa: BLE001 (one underlying's write must not lose the run)
            st["captures"][und] = {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
            log.warning("  Cboe %s capture could not be stored: %s", und, e)
            _discard_partial_capture(d, cap, cboe)
            continue
        st["files"] += [str(pq_path), str(js_path)]
        log.info("  Cboe %s chain: %d rows (%d two-sided, %d expiries), quote time %s, book %s -> %s",
                 und, summ["rows"], summ["two_sided_rows"], summ["expiries"], summ["quote_time"],
                 summ["book_state"], pq_path.name)
    kinds = {c["status"] for c in st["captures"].values()}
    if kinds == {"exists"}:
        st["status"] = "exists"
    elif kinds <= {"captured", "exists"}:
        st["status"] = "captured"
    elif kinds & {"captured", "exists"}:
        st["status"] = "partial"
    elif kinds == {"skipped"}:
        st["status"] = "skipped"
    else:
        st["status"] = "failed"
    st["reason"] = "; ".join(f"{u} {c['status']}" + (f" ({c['reason']})" if c.get("reason") else "")
                             for u, c in st["captures"].items())
    return st


def _live_book_refusal(cap, session: str) -> "str | None":
    """Why the closebook step does not store ``cap`` (None: it stores it): the
    quote-state gate a book must pass to build the session's surface or trade
    the forward ledger (option_chain.clean_option_chain's near-ATM two-sided
    share, forward_ledger.book_share_refusal: at least
    option_chain.MIN_TWO_SIDED_SHARE of the lines within 3% of the underlying's
    price two-sided), applied to the capture before it is written. Whether the
    weekday closing book stays two-sided until Global Trading Hours open is not
    yet observed; one that has emptied would only add about 0.9 MB of unusable
    quotes to the public record every weekday. A book the gate cannot be
    applied to is not stored either: the book slot's book is the session's
    fallback."""
    from joint_vol_calibration.backtest import forward_ledger as fl
    from joint_vol_calibration.data import option_chain as oc
    try:
        clean = oc.clean_option_chain(cap.frame, session, float(cap.underlying_price),
                                      quote_time=cap.quote_time, fetched_at=cap.fetched_at)
    except Exception as e:  # noqa: BLE001 (reported as the refusal)
        return f"the quote-state gate could not be applied to it ({type(e).__name__}: {e})"
    why = fl.book_share_refusal(clean)
    if why is None:
        return None
    n = (clean.diagnostics or {}).get("n_near_atm")
    return (f"{why}: {n} near-ATM lines, the quote-state gate needs "
            f"{oc.MIN_TWO_SIDED_SHARE:.0%} two-sided")


def _discard_partial_capture(d: pathlib.Path, cap, cboe) -> None:
    """Remove what a failed save_capture left of ``cap``: its temporary files,
    and a parquet whose JSON was never written (the pair is the capture)."""
    try:
        stem = cboe.capture_stem(cap)
    except Exception:  # noqa: BLE001 (no stem: nothing of this capture was written)
        return
    for p in (d / f".{stem}.parquet.tmp", d / f".{stem}.json.tmp"):
        p.unlink(missing_ok=True)
    pq_path, js_path = d / f"{stem}.parquet", d / f"{stem}.json"
    if pq_path.exists() != js_path.exists():
        pq_path.unlink(missing_ok=True)
        js_path.unlink(missing_ok=True)


def _ledger_books(session: str, yahoo: "dict | None"):
    """Candidate books for the session's forward ledger, best first: every
    stored Cboe SPX capture of the session (the full listing: each expiry an
    open straddle can have), oldest first, wherever it is stored
    (cboe_downloader.find_books: the private store named by CBOE_BOOKS_DIR,
    then data_store/options/cboe), then the Yahoo chain the calibrate step
    downloaded (``yahoo``: recalibrate_heston's ``book_out``).

    The ledger's pre-registered protocol trades on the book slot's book: its
    Cboe capture, else its Yahoo download. After a Monday-Thursday session that
    capture is the overnight (Global Trading Hours) book, which opens at 20:15 ET
    that evening; the closing book the close slot stores for the session's
    surface and VIX replication is a different book, so it comes after the Yahoo
    chain, used only when neither of the book slot's books is (FUND_GRADE_PLAN
    0.8). After a Friday or a holiday eve the feed still shows the closing book
    when the book slot runs (the next overnight book opens only on the evening
    before the next session): there the closing book is the book slot's book and
    keeps its place before the Yahoo chain."""
    import pandas as pd

    from joint_vol_calibration.data import cboe_downloader as cboe
    from joint_vol_calibration.data import option_chain as oc

    def cboe_book(pq_path):
        js = pq_path.with_suffix(".json")
        side = json.loads(js.read_text()) if js.exists() else {}
        raw = pd.read_parquet(pq_path)
        qt = side.get("quote_time")
        if not qt and "quote_time" in raw.columns and raw["quote_time"].notna().any():
            qt = str(raw["quote_time"].dropna().iloc[0])
        return {"raw": raw, "quote_time": qt, "symbol": None,
                "meta": {"source": "cboe", "file": f"options/cboe/{pq_path.name}",
                         "raw_sha256": side.get("sha256"), "book_state": side.get("book_state"),
                         "rows": len(raw)}}

    books = cboe.find_books("SPX", session, data_dir=DATA)
    overnight_opens_tonight = oc.gth_window(oc.next_session(session))[0].date().isoformat() == session
    after_yahoo = [p for p in books
                   if overnight_opens_tonight and cboe.recorded_book_state(p) == CLOSING_BOOK]
    for pq_path in books:
        if pq_path not in after_yahoo:
            yield cboe_book(pq_path)
    if yahoo and yahoo.get("raw") is not None and len(yahoo["raw"]):
        yield {"raw": yahoo["raw"], "quote_time": yahoo.get("quote_time"), "symbol": yahoo.get("symbol"),
               "meta": {"source": "yahoo", "symbol": yahoo.get("symbol"), "rows": len(yahoo["raw"]),
                        "fetched_at": yahoo.get("fetched_at")}}
    for pq_path in after_yahoo:
        yield cboe_book(pq_path)


def _with_open_expiries(raw, expiries, symbol, ticker_factory, attempts: int = 3, pause: float = 2.0):
    """``raw`` (a Yahoo chain) plus the listed expiries in ``expiries`` it
    lacks, downloaded the way option_chain.fetch_spx_chain downloads one, so
    an open straddle whose expiry is not a calibration expiry can still be
    marked. Returns (raw, {"extra_expiries", "extra_expiries_failed"})."""
    import functools
    import time

    import pandas as pd

    from joint_vol_calibration.backtest import forward_ledger as fl
    from joint_vol_calibration.data import option_chain as oc

    have = set(fl.listed_book(raw)["expiry"])
    missing = [e for e in expiries if e not in have]
    info: dict = {"extra_expiries": [], "extra_expiries_failed": []}
    if not missing:
        return raw, info
    if ticker_factory is None:
        import yfinance as yf
        ticker_factory = yf.Ticker
    tk = ticker_factory(symbol or "^SPX")
    frames = [raw]
    for exp in missing:
        try:
            chain = oc._with_retries(functools.partial(tk.option_chain, exp), f"expiry {exp}",
                                     attempts, pause, time.sleep)
        except Exception as e:  # noqa: BLE001 (recorded; the straddle stays unmarked, with that reason)
            log.warning("  forward ledger: open expiry %s not downloaded: %s", exp, e)
            info["extra_expiries_failed"].append(exp)
            continue
        for side, legs in (("call", chain.calls), ("put", chain.puts)):
            part = legs.copy()
            part["expiration"] = exp
            part["option_type"] = side
            part["source"] = "yfinance"        # as option_chain.fetch_spx_chain labels it
            frames.append(part)
        info["extra_expiries"].append(exp)
    return pd.concat(frames, ignore_index=True), info


def record_forward_ledger(session: str, yahoo: "dict | None" = None, directory=None,
                          ticker_factory=None) -> dict:
    """forward_ledger.record_session for ``session``, whatever its calibration
    did: the session's signals turned into listed straddles at the captured
    book's bid/ask, the open ones marked, hash-chained to the previous ledger
    (data_store/forward/ledger_<session>.json).

    The book is the first of _ledger_books (the book slot's full Cboe capture,
    else the Yahoo chain plus the open positions' expiries, else a weekday's
    closing book from the close slot) that is quoted at
    or after the 16:00 ET close (a Yahoo chain records no quote time: it must
    have been downloaded after the close) and passes the calibration's own quote-state
    gate (near-ATM two-sided share >= option_chain.MIN_TWO_SIDED_SHARE). The
    caller has checked that ``session`` is the last closed session and that
    the DB holds it; the capture and the calibrate step only store or hand on
    a book that session_guard accepted as that session's.

    Returns {"ok", "status": recorded|exists|no_live_book|failed, ...}; ok is
    True when the session's ledger is on disk. "no_live_book" records nothing,
    so a later slot can still record the session. Never raises."""
    try:
        from joint_vol_calibration.backtest import forward_ledger as fl
        from joint_vol_calibration.calibration.joint_calibrator import reference_rate
        from joint_vol_calibration.data import option_chain as oc
        from joint_vol_calibration.data.database import get_spx_ohlcv

        d = pathlib.Path(directory) if directory else DATA / "forward"
        path = fl.ledger_path(d, session)
        if path.exists():
            return {"ok": True, "status": "exists", "path": str(path),
                    "reason": f"a ledger for {session} is already registered"}
        spx = get_spx_ohlcv(as_of_date=session)
        if spx.empty or str(spx["date"].iloc[-1])[:10] != session:
            raise ValueError(f"no SPX close for {session} in the DB")
        spot = float(spx["close"].iloc[-1])
        ref = reference_rate(session)
        prev = fl.latest_ledger(d, before=session)
        open_exps = sorted({p["contract"]["expiry"] for p in (prev or {}).get("positions", [])
                            if p["contract"]["expiry"] > session})
        refused = []
        for cand in _ledger_books(session, yahoo):
            meta, raw = dict(cand["meta"]), cand["raw"]
            label = meta.get("file") or meta["source"]
            # the quote-state gates (forward_ledger.book_time_refusal and
            # book_share_refusal), which the session's surface applies alike
            why = fl.book_time_refusal(session, cand["quote_time"], meta.get("fetched_at"))
            if why:
                refused.append(f"{label}: {why}")
                continue
            if meta["source"] == "yahoo":
                raw, extra = _with_open_expiries(raw, open_exps, cand["symbol"], ticker_factory)
                meta.update(extra)
            clean = oc.clean_option_chain(raw, session, spot, r_ref=ref.for_clean(),
                                          quote_time=cand["quote_time"],
                                          fetched_at=meta.get("fetched_at"))
            why = fl.book_share_refusal(clean)
            if why:
                refused.append(f"{label}: {why}")
                continue
            meta["near_atm_two_sided_share"] = float(clean.diagnostics["near_atm_two_sided_share"])
            out = fl.record_session(session, raw, clean=clean, spot=spot, r_ref=ref.r_91d,
                                    quote_time=cand["quote_time"], directory=d, book_meta=meta)
            led = fl.load_ledger(out)
            unmarked = [f"{p['sleeve']} {p['mark'].get('reason_code')}" for p in led.get("positions", [])
                        if (p.get("mark") or {}).get("status") == "unmarked"]
            return {"ok": True, "status": "recorded", "path": str(out), "book": meta["source"],
                    "book_file": meta.get("file"),
                    "actions": [f"{a['sleeve']} {a['action']}" for a in led.get("actions", [])],
                    "n_open": len(led.get("positions", [])), "unmarked": unmarked,
                    "refused_books": refused}
        return {"ok": False, "status": "no_live_book",
                "reason": ("no captured book of the session is usable: " + "; ".join(refused)) if refused
                else f"no Cboe capture or Yahoo chain of {session} in this run"}
    except Exception as e:  # noqa: BLE001 (reported loudly by main(); the fit and the captures stand)
        log.error("  forward ledger for %s failed: %s", session, e)
        return {"ok": False, "status": "failed", "error": f"{type(e).__name__}: {e}"}


def _run_diagnostics(session: str, out_dir: pathlib.Path, timeout: float) -> None:
    """scripts/calibration_diagnostics.py --session ``session`` (both parts) in
    a child process; raises on a non-zero exit or the timeout."""
    r = subprocess.run(  # noqa: S603 (fixed argv: this interpreter and a repo script)
        [sys.executable, str(ROOT / "scripts" / "calibration_diagnostics.py"), "--session", session,
         "--out-dir", str(out_dir)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=timeout, check=False)
    for line in (r.stdout + r.stderr).splitlines()[-20:]:
        log.info("  [diagnostics] %s", line)
    if r.returncode != 0:
        raise RuntimeError(f"calibration_diagnostics.py exited {r.returncode}: "
                           f"{(r.stderr or r.stdout).strip().splitlines()[-1:] or ''}")


def refresh_session_artifacts(session: str, headline_path: "str | None",
                              diagnostics_timeout: float = DIAGNOSTICS_TIMEOUT_S,
                              parts=ARTIFACT_PARTS) -> dict:
    """Rebuild what derives from an accepted session's fit (``parts``, default
    all four, in this order; the surface alone for a session with a stored Cboe
    book and no accepted fit, artifact_gaps), each part fail-soft:

      surface      data_store/surface/<session>/ (residuals, surface, scorecard,
                   VIX replication) and index.json (surface.report)
      diagnostics  data_store/calibrations/diagnostics/<session>.json and
                   summary.json (scripts/calibration_diagnostics.py)
      greeks       data_store/greeks/greeks_surface.parquet of the headline fit
                   (risk_monitor.build_surface_from_calibration)
      scenario     data_store/greeks/scenario_grid.parquet of the headline fit
                   (greeks.scenario_grid)

    Needs the session's stored chain (persist_captures runs first). Returns
    {part: {"ok": bool, ...}}; a failed part leaves the previous file in place.
    """
    import time as _time
    out: dict = {}

    def part(name, fn):
        t0 = _time.perf_counter()
        try:
            res = fn() or {}
            out[name] = {"ok": True, **res}
        except Exception as e:                # fail-soft: logged and reported, the captures stand
            log.exception("  %s for %s failed", name, session)
            out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out[name]["seconds"] = round(_time.perf_counter() - t0, 1)

    def surface():
        from joint_vol_calibration.surface import report
        root = DATA / "surface"
        row = report.write_session(session, root, calibrations_dir=DATA / "calibrations")
        idx = root / "index.json"
        rows = [r for r in json.loads(idx.read_text())["sessions"] if r["session"] != session] \
            if idx.exists() else []
        report.write_index([*rows, row], root)
        return {"dir": str(root / session), "n_quotes": row.get("n_quotes"),
                "vix_replicated": row.get("vix_replicated"), "vix_official": row.get("vix_official")}

    def diagnostics():
        d = DATA / "calibrations" / "diagnostics"
        _run_diagnostics(session, d, diagnostics_timeout)
        return {"file": str(d / f"{session}.json")}

    def greeks():
        from joint_vol_calibration.greeks.risk_monitor import build_surface_from_calibration
        if not headline_path:
            raise ValueError("no headline calibration")
        # written under a temporary name and renamed into place (save_greeks_surface
        # writes in place): a crash mid-write leaves the previous, valid surface
        dest = DATA / "greeks" / "greeks_surface.parquet"
        tmp = dest.with_name(f".{dest.name}.tmp")
        try:
            df = build_surface_from_calibration(headline_path, tmp)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        return {"from": headline_path, "n_nodes": len(df),
                "n_unstable": int(df["is_unstable"].sum())}

    def scenario():
        from joint_vol_calibration.greeks import scenario_grid as sg
        if not headline_path:
            raise ValueError("no headline calibration")
        df = sg.build_from_calibration(headline_path, DATA / "greeks" / "scenario_grid.parquet")
        return {"from": headline_path, "cells": len(df)}

    fns = {"surface": surface, "diagnostics": diagnostics, "greeks": greeks, "scenario": scenario}
    unknown = set(parts) - set(fns)
    if unknown:
        raise ValueError(f"unknown artifact part(s) {sorted(unknown)}")
    for name in ARTIFACT_PARTS:
        if name in parts:
            part(name, fns[name])
    return out


def accepted_sessions() -> dict:
    """{session: pickle path} of every committed calibration that passes the
    CURRENT gate (what headline_calibration chooses from)."""
    from joint_vol_calibration.calibration.joint_calibrator import is_acceptable_calibration
    out = {}
    for path in sorted((DATA / "calibrations").glob("joint_cal_*.pkl")):
        try:
            with open(path, "rb") as f:
                cal = pickle.load(f)  # noqa: S301 (the repository's own calibration pickles)
        except Exception as e:  # noqa: BLE001 (an unreadable pickle is not an accepted fit)
            log.debug("  %s is not readable (%s): not an accepted fit", path.name, e)
            continue
        if isinstance(cal, dict) and is_acceptable_calibration(cal)[0]:
            out[str(cal.get("spot_date") or cal.get("as_of_date") or path.stem[-10:])[:10]] = str(path)
    return out


def _artifact_source(path: pathlib.Path, key: bytes) -> "str | None":
    """source.calibration_file in a derived parquet's provenance (None: the
    file is missing, unreadable or names none)."""
    import pyarrow.parquet as pq
    try:
        meta = pq.read_schema(path).metadata or {}
        return str(json.loads(meta[key])["source"]["calibration_file"])
    except (OSError, KeyError, ValueError, TypeError):
        return None


# How far a VIX-family close stored in a surface report may sit from the market
# DB's close of the same session before the report counts as stale (closes print
# to the cent, so anything above rounding noise is a different print).
OFFICIAL_CLOSE_TOL = 0.005


def _official_closes_changed(sess: str, vix_doc: dict) -> list[str]:
    """The VIX-family indices whose official close stored in a session's
    vix_replication.json differs from the market DB's close of that session now.

    The report records the closes the DB held when it was built. Cboe revises
    its published closes (the 2026-11-27 VIX close went from 23.81 to 23.76 and
    the 2026-12-02 one from 18.38 to 18.21 between the 2026-12-05 and 2026-12-08
    runs), and a provisional Yahoo row is replaced by Cboe's print a slot later.
    Nothing rebuilt the report, so the Surface page's 'VIX rep. − close' and
    'VIX-term ATM / VIX' columns kept the old close, the recompute audit (which
    reads the DB) disagreed, and the presentation gate failed every run from
    then on. Only indices with a close on both sides are compared: a DB without
    the session (not restored) says nothing about the report."""
    from joint_vol_calibration.surface import vix as vx
    stored: dict[str, float] = {}
    for name, row in (vix_doc.get("indices") or {}).items():
        close = (row.get("official") or {}).get("close") if isinstance(row, dict) else None
        if isinstance(close, (int, float)):
            stored[name] = float(close)
    if not stored:
        return []
    try:
        now = vx.official_closes(sess)
    except Exception as e:  # noqa: BLE001 (a DB that cannot answer is no reason to rebuild; logged)
        log.info("  %s: official closes not readable (%s: %s)", sess, type(e).__name__, e)
        return []
    out = []
    for name, close in sorted(stored.items()):
        cur = (now.get(name) or {}).get("close")
        if isinstance(cur, (int, float)) and abs(float(cur) - close) > OFFICIAL_CLOSE_TOL:
            out.append(f"{name} {close:.2f} -> {float(cur):.2f}")
    return out


def _stale_surface(sess: str) -> bool:
    """True when data_store/surface/<sess>/ was written under an older method
    than surface.report.REPORT_VERSION (or its surface.json or
    vix_replication.json cannot be read), or when an official VIX-family close
    it stored is no longer the market DB's close of that session
    (_official_closes_changed): the backfill rebuilds it."""
    from joint_vol_calibration.surface import report
    for name in ("surface.json", "vix_replication.json"):
        try:
            doc = json.loads((DATA / "surface" / sess / name).read_text())
        except (OSError, ValueError):
            return True
        if report.stored_report_version(doc) < report.REPORT_VERSION:
            return True
        if name == "vix_replication.json" and isinstance(doc, dict):
            changed = _official_closes_changed(sess, doc)
            if changed:
                log.info("  %s: official close revised since its surface report (%s)",
                         sess, ", ".join(changed))
                return True
    return False


def artifact_gaps(headline_path: "str | None") -> dict:
    """What is missing or stale among the artifacts derived from the committed
    accepted fits: {session: [parts]}, newest session first.

      surface      data_store/surface/<s>/surface.json missing, index.json
                   does not list <s>, or its surface.json / vix_replication.json
                   was written under an older report_version than
                   surface.report.REPORT_VERSION (a method change: the
                   backfill rebuilds the committed record over its next runs),
                   or a VIX-family close it stored is no longer the DB's close
                   of the session (a Cboe revision: _official_closes_changed)
      diagnostics  data_store/calibrations/diagnostics/<s>.json missing
      greeks,      (the headline session) the parquet is missing, unreadable,
      scenario     or its provenance names another calibration than the
                   headline fit (the Greeks surface and scenario grid of the
                   previous headline next to a new one)

    Only sessions whose SPX chain is stored (data_store/options/spx_<s>.parquet)
    are checked: the surface report and the diagnostics are built from it.

    The surface does not wait for the Heston fit (CITSEC-05): a session with a
    stored Cboe SPX capture that passes the quote-state gates
    (surface.quotes.cboe_book_refusal) needs 'surface' when its report is
    missing or stale, accepted fit or not (its scorecard then has no Heston
    row and says why). Diagnostics need a fit and are asked for only for
    accepted ones."""
    from joint_vol_calibration.data import database as dbm
    gaps: dict = {}
    idx = DATA / "surface" / "index.json"
    try:
        listed = {r["session"] for r in json.loads(idx.read_text())["sessions"]} if idx.exists() else set()
    except (OSError, ValueError, KeyError, TypeError):
        listed = set()
    acc = accepted_sessions()
    for sess in sorted(acc, reverse=True):
        if not dbm.options_snapshot_path(sess, "SPX").exists():
            continue
        need = []
        if (sess not in listed or not (DATA / "surface" / sess / "surface.json").exists()
                or _stale_surface(sess)):
            need.append("surface")
        if not (DATA / "calibrations" / "diagnostics" / f"{sess}.json").exists():
            need.append("diagnostics")
        if need:
            gaps[sess] = need
    from joint_vol_calibration.surface import quotes as sqm
    for sess in sqm.captured_sessions():
        if sess in gaps or (sess in acc and dbm.options_snapshot_path(sess, "SPX").exists()):
            continue                          # checked above, with its diagnostics
        if (sess in listed and (DATA / "surface" / sess / "surface.json").exists()
                and not _stale_surface(sess)):
            continue
        try:
            why = sqm.cboe_book_refusal(sess)
        except Exception as e:  # noqa: BLE001 (a session whose book cannot be checked is no gap; logged)
            why = f"{type(e).__name__}: {e}"
        if why is None:
            gaps[sess] = ["surface"]
        else:
            log.info("  %s: no surface report (%s)", sess, why)
    if headline_path:
        head = pathlib.Path(headline_path)
        sess = next((s_ for s_, p_ in acc.items() if pathlib.Path(p_).name == head.name), None)
        stale = [name for name, fname, key in (
            ("greeks", "greeks_surface.parquet", b"greeks_provenance"),
            ("scenario", "scenario_grid.parquet", b"scenario_provenance"))
            if pathlib.Path(_artifact_source(DATA / "greeks" / fname, key) or "").name != head.name]
        if stale and sess:
            gaps[sess] = [*gaps.get(sess, []), *stale]
    return dict(sorted(gaps.items(), reverse=True))


def backfill_session_artifacts(headline_path: "str | None", skip=(),
                               max_sessions: int = MAX_BACKFILL_SESSIONS,
                               budget_s: float = BACKFILL_BUDGET_S, clock=time.monotonic) -> dict:
    """Rebuild what artifact_gaps finds missing or stale, newest session first,
    at most ``max_sessions`` sessions a run and within ``budget_s`` seconds (a
    session is started only with a minute left, and its diagnostics get at most
    what is left); the rest are 'deferred' to the next run. ``skip``: sessions
    this run already rebuilt (an accepted fit's failed part is not retried in
    the same run).

    The artifacts used to be built only by the run that accepted the fit: when
    a part failed there (the diagnostics' 20-minute timeout), or the artifact
    gate failed and the commit dropped them, the retry slot and every later
    run found the pickle ('exists') and rebuilt nothing, and the next deploy
    showed the new headline fit next to the previous fit's Greeks surface and
    scenario grid. Every run with the calibrate step now repairs them.

    Returns {"gaps": {session: [parts]}, "rebuilt": {session: {part: result}},
    "deferred": [sessions]}."""
    gaps = {s: p for s, p in artifact_gaps(headline_path).items() if s not in set(skip)}
    out: dict = {"gaps": gaps, "rebuilt": {}, "deferred": []}
    t0 = clock()
    for i, sess in enumerate(gaps):
        left = budget_s - (clock() - t0)
        if i >= max_sessions or left < 60:
            out["deferred"].append(sess)
            continue
        log.info("  backfill: %s for %s (%.0f s left)", ", ".join(gaps[sess]), sess, left)
        out["rebuilt"][sess] = refresh_session_artifacts(
            sess, headline_path, parts=tuple(gaps[sess]),
            diagnostics_timeout=min(DIAGNOSTICS_TIMEOUT_S, left))
    return out


def _persist_snapshot(raw, clean, session: str, spot: float,
                      quote_time: "str | None" = None) -> int:
    """Store an ACCEPTED session's observed two-sided quotes as its SPX snapshot.

    Called only after the quality gate accepted the fit, so a rejected or
    empty-book chain never becomes "the most recent snapshot <= as_of" for a
    later caller. What is stored is option_chain.observed_quotes(): every
    two-sided line (no lastPrice, no Yahoo IV), not the cleaned subset, so
    cleaning the stored snapshot again reproduces the live clean exactly and
    a refit from data_store/options/spx_<session>.parquet reproduces the
    committed pickle. insert_options_snapshot replaces any chain already
    stored for the session in one transaction (re-runs never duplicate).
    ``quote_time`` (ISO UTC, database.utc_iso) is stored with every row: it
    sets the T origin when the snapshot is cleaned again (option_chain.t_origin),
    so it must be the exact value the live clean used. A Yahoo chain has none
    (None, the default): its download instant is ``fetched_at`` in the fit's
    chain_diagnostics and the run status, and no T is measured from it.
    (options_snapshots has no fetched_at column: adding one migrates the
    shipped database, which the bot never commits.)
    """
    from joint_vol_calibration.data import database as dbm
    from joint_vol_calibration.data import option_chain as oc

    opts = oc.observed_quotes(raw, clean, spot=spot)
    opts["snapshot_date"] = session
    opts["quote_time"] = quote_time
    return dbm.insert_options_snapshot(opts, "SPX")


def _save_rejected_chain(raw, session: str, reason: str) -> "str | None":
    """Keep a rejected raw chain for post-mortems, OUTSIDE options_snapshots
    (data_store/parquet/ is gitignored and nothing reads diag_* files)."""
    try:
        d = DATA / "parquet"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"diag_options_spx_{session}_rejected.parquet"
        df = raw.copy()
        df["rejection_reason"] = reason
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str)
        df.to_parquet(path, index=False)
        return str(path)
    except Exception as e:
        log.warning("  could not save the rejected chain for diagnostics: %s", e)
        return None


def recalibrate_heston(now_utc: "datetime | None" = None, ticker_factory=None,
                       calibrate_kwargs: "dict | None" = None, book_out: "dict | None" = None,
                       clock=None) -> dict:
    """Download the SPX chain for the last closed session and fit the joint model.

    Returns a status dict: {"status": accepted|rejected|skipped|exists|failed,
    "reason", "session", "path", "summary" (fit numbers), "chain" (quote-state
    diagnostics)}. Nothing is written to options_snapshots unless accepted.
    A run whose live book cannot be the last closed session's (session_guard)
    is "skipped" before anything is downloaded.

    ``book_out`` (a dict), when given, receives the downloaded chain as soon
    as it is in hand, whatever the fit then does: {"source": "yahoo", "raw",
    "quote_time" (None: Yahoo records none), "fetched_at", "symbol"} — the
    forward ledger's fallback book (record_forward_ledger), which does not
    depend on the calibration.

    ``clock`` () -> datetime: the run's clock, read when the download
    returns (``fetched_at``); default ``now_utc``. A Yahoo chain carries no
    quote time, so its T runs from the session's 16:00 ET close
    (option_chain.t_origin) and the download instant is recorded as
    ``fetched_at`` (status, the fit's chain_diagnostics), never stored as
    ``quote_time`` (the 2026-10-26 chain carried the run's start as its quote
    time and was labelled a GTH book).
    """
    import pandas as pd

    from joint_vol_calibration.calibration.joint_calibrator import (
        JointCalibrator,
        is_acceptable_calibration,
        reference_rate,
    )
    from joint_vol_calibration.data import option_chain as oc
    from joint_vol_calibration.data.database import get_spx_ohlcv, utc_iso

    now_utc = now_utc or _utcnow()
    expected = oc.last_closed_session(now_utc).isoformat()
    spot_date = latest_session_date(get_spx_ohlcv(as_of_date=expected), now_utc)
    st = {"status": "skipped", "reason": "", "session": spot_date, "path": None,
          "summary": {}, "chain": {}}
    if spot_date is None:
        st["reason"] = "no SPX sessions in DB"
        return st
    if spot_date != expected:
        st["reason"] = (f"DB's latest session {spot_date} is not the last closed NYSE "
                        f"session {expected}; refusing to label today's chain as {spot_date}")
        return st
    log.info("[calibrate] SPX options for session %s (run %s UTC)", spot_date,
             now_utc.strftime("%Y-%m-%d %H:%M"))

    out = calibration_path(spot_date)
    st["path"] = str(out)
    if out.exists():
        st.update(status="exists", reason=f"calibration for session {spot_date} already exists")
        log.info("  %s; skipping", st["reason"])
        return st
    refused = session_guard(now_utc, expected)
    if refused:
        st["reason"] = refused
        log.warning("  %s", refused)
        return st

    spx = get_spx_ohlcv(as_of_date=spot_date)
    S = float(spx["close"].iloc[-1])
    # The calibrator's default reference: the Treasury zero curve r(T) of the
    # session (^IRX when the curve is missing or stale; recorded in the fit).
    ref = reference_rate(spot_date)

    try:
        raw, meta = oc.fetch_spx_chain(spot_date, ticker_factory=ticker_factory)
    except Exception as e:
        st.update(status="failed", reason=f"option chain download failed: {e}")
        return st
    # One string for the live clean and the stored snapshot. Yahoo records no
    # quote time: T runs from the close, and this is when the chain arrived.
    fetched_at = utc_iso((clock or (lambda: now_utc))())
    st["chain"] = {"symbol": meta.get("symbol"), "n_listed": len(meta.get("listed", [])),
                   "requested": meta.get("requested", []), "failed": meta.get("failed", [])}
    if raw.empty:
        st["reason"] = "no SPX option chain returned"
        return st
    if book_out is not None:
        book_out.update(source="yahoo", raw=raw, quote_time=None, fetched_at=fetched_at,
                        symbol=meta.get("symbol"))

    clean = oc.clean_option_chain(raw, spot_date, S, r_ref=ref.for_clean(), fetched_at=fetched_at)
    d = clean.diagnostics
    st["chain"].update({k: d.get(k) for k in ("n_raw", "n_two_sided", "n_near_atm",
                                              "near_atm_two_sided_share", "n_clean",
                                              "n_expiries_with_carry", "source", "quote_time",
                                              "fetched_at", "t_origin", "t_origin_basis")})
    log.info("  Chain hygiene: %s raw -> %s two-sided -> %s clean rows; near-ATM two-sided "
             "share %.0f%%; T from %s (%s)", d.get("n_raw"), d.get("n_two_sided"),
             d.get("n_clean", 0), 100 * (d.get("near_atm_two_sided_share") or 0),
             d.get("t_origin"), d.get("t_origin_basis"))
    if not clean.ok:
        st.update(status="skipped", reason=clean.reason)
        st["diagnostic_chain"] = _save_rejected_chain(raw, spot_date, clean.reason)
        return st

    try:
        # r=None: the calibrator builds the same reference and records it
        cal = JointCalibrator(as_of_date=spot_date, spx_chain=clean)
        result = cal.calibrate(**(calibrate_kwargs or {}))
    except Exception as e:
        st.update(status="failed", reason=f"calibration failed: {e}")
        log.error("  %s", st["reason"])
        return st

    result["as_of_date"] = spot_date              # the session the fit describes
    result["run_utc"] = now_utc.isoformat(timespec="seconds")
    p, ll = result["params"], result["leg_losses"]
    st["summary"] = {
        "params": p, "spx_iv_rmse": ll.get("spx_iv_rmse"),
        "spx_iv_rmse_exact": ll.get("spx_iv_rmse_exact"),
        "spx_oos_iv_rmse": ll.get("spx_oos_iv_rmse"),
        "spx_oos_put_wing_rmse": ll.get("spx_oos_put_wing_rmse"),
        "vix_index_rmse": ll.get("vix_index_rmse"),
        "n_spx_expiries": result.get("n_spx_expiries"),
        "n_spx_options": result.get("n_spx_options"),
        "n_spx_puts": result.get("n_spx_puts"), "n_spx_calls": result.get("n_spx_calls"),
        "n_put_wing_expiries": result.get("n_put_wing_expiries"),
        "n_spx_oos": (result.get("oos") or {}).get("n_spx_oos"),
        "n_vix_tenors": result.get("n_vix_tenors"),
        "feller_state": result.get("feller_state"), "feller_margin": result.get("feller_margin"),
        "active_constraints": result.get("active_constraints"),
        "r": result.get("r"), "q": result.get("q"), "r_reference": result.get("r_reference"),
        "r_reference_source": result.get("r_reference_source"),
    }

    ok, reason = is_acceptable_calibration(result)
    if not ok:
        st.update(status="rejected", reason=reason)
        st["diagnostic_chain"] = _save_rejected_chain(raw, spot_date, reason)
        log.warning("  Calibration REJECTED (%s): kappa=%.4f sigma=%.4f rho=%.4f "
                    "SPX RMSE=%.3f vp -- keeping previous good calibration",
                    reason, p["kappa"], p["sigma"], p["rho"], ll.get("spx_iv_rmse", -1))
        return st

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(result, f)
    try:
        n_opt = _persist_snapshot(raw, clean, spot_date, S)       # Yahoo: no quote time
        log.info("  Saved %d observed two-sided quotes as the %s SPX snapshot", n_opt, spot_date)
    except Exception as e:     # the fit stands, but its input record is missing
        st["snapshot_error"] = f"could not store the accepted {spot_date} chain: {e}"
        log.error("  %s", st["snapshot_error"])
    st.update(status="accepted", reason="ok")
    log.info("  Done (accepted): kappa=%.4f sigma=%.4f rho=%.4f | SPX RMSE %.3f vp "
             "(OOS %.3f) | VIX index RMSE %.3f | %d opts / %d expiries, %d VIX tenors | "
             "Feller %s | session %s", p["kappa"], p["sigma"], p["rho"],
             ll["spx_iv_rmse"], ll["spx_oos_iv_rmse"], ll["vix_index_rmse"],
             result["n_spx_options"], result["n_spx_expiries"], result["n_vix_tenors"],
             result["feller_state"], spot_date)
    return st


# -- Persistence of captures -----------------------------------------------------

def restore_captures() -> dict:
    """Upsert the committed captures (market partitions, SPX/VIX chains) into the DB."""
    from joint_vol_calibration.data import database as dbm
    out = {"market": dbm.import_market_partitions(), "options_rows": dbm.import_options_snapshots()}
    log.info("[persist] Restored committed captures into the DB: market %s, option rows %d",
             out["market"], out["options_rows"])
    return out


def persist_captures(market_since: "str | None", chain_sessions=()) -> list:
    """Export what this run captured to the committed parquet files.

    Market partitions (MARKET_TABLES, plus rates_daily: the Treasury/NY Fed
    quotes the discount curve is built from) are merged for every year >=
    ``market_since`` (None: skip), every year of a MARKET_TABLES table with no
    partition yet; each session in ``chain_sessions`` gets its
    stored SPX chain written to data_store/options/spx_<session>.parquet.
    Returns the paths that changed.
    """
    from joint_vol_calibration.data import database as dbm
    written = []
    if market_since:
        # a market table the record holds no partition of yet (vix_futures_daily on
        # the first run after FUND_GRADE_PLAN 1.12) is exported whole, once: the
        # record then holds its history, not only the download window's years
        new = [t for t in dbm.MARKET_TABLES if not any((dbm.MARKET_DIR / t).glob(f"{t}_*.parquet"))]
        written += dbm.export_market_partitions(since=market_since)
        if new:
            written += dbm.export_market_partitions(tables=new)
        written += dbm.export_market_partitions(since=market_since, tables=("rates_daily",))
    for s in chain_sessions:
        p = dbm.export_options_snapshot(s, "SPX")
        if p is not None:
            written.append(p)
    written = [str(p) for p in written]
    log.info("[persist] %d capture file(s) changed%s", len(written),
             "".join(f"\n  {p}" for p in written))
    return written


def rederive_records(steps, closed: date, today: date) -> dict:
    """Rebuild the re-derivable committed files from this run's database over
    the versions now in the working tree (main's, when the commit step hit a
    rebase conflict on them: scripts/ci/commit_and_push.sh REDERIVE).

      market  export_market_partitions over the download window: it MERGES
              the database into each file (the database wins a key clash,
              the file's other rows are kept), so main's rows and this run's
              both survive
      labels  extend_regime_labels: appends the sessions the file lacks and
              heals the trailing window, from this run's database

    Nothing is downloaded and the committed captures are NOT restored first
    (that would let main's copy of a row replace what this run downloaded)."""
    out: dict = {}
    if "market" in steps:
        out["persisted"] = persist_captures(download_start(today, None).isoformat())
    if "labels" in steps:
        out["labels_added"] = extend_regime_labels(closed)
    log.info("[rederive] %s", out)
    return out


def headline_calibration(session: "str | None") -> dict:
    """Newest calibration that passes the CURRENT gate, and its age in NYSE
    sessions relative to ``session``. Legacy (pre-C22) pickles do not count."""
    from joint_vol_calibration.data import option_chain as oc

    acc = accepted_sessions()
    if not acc:
        return {"date": None, "path": None, "age_sessions": None}
    d = max(acc)
    return {"date": d, "path": acc[d],
            "age_sessions": oc.sessions_between(d, session) if session else None}


# -- Step 4: Freeze static site ------------------------------------------------

def freeze_site() -> dict:
    log.info("[freeze] Freezing static site -> .site-build/")
    result = subprocess.run(
        [sys.executable, "dashboard/freeze_site.py"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    for line in result.stdout.splitlines():
        log.info("  %s", line)
    for line in result.stderr.splitlines():          # warnings matter on success too
        log.warning("  [freeze stderr] %s", line)
    if result.returncode != 0:
        return {"ok": False, "reason": f"freeze_site.py exited {result.returncode}"}
    return {"ok": True, "reason": "ok"}


# -- The run record (data_store/runs/) -----------------------------------------
#
# The status JSON above went only to a gitignored file and a 30-day artifact, so
# the bot's history of what it attempted and why the gate said no lived in
# Actions logs that expire (FUND_GRADE_PLAN 0.9, VALIDATOR-15). Each workflow
# run (REFRESH_SLOT set by daily_refresh.yml's "Choose steps") now writes one
# record, committed with the captures: data_store/runs/run_<run_utc>_<slot>.json.
# It is written twice: before the freeze (so the site rendered by this run
# already reads it: app.calibration_stale_cause) and at the end, complete. The
# gates, the commits and the deploy come after this script in the workflow and
# are not in it (the deploy is in gh-pages history: scripts/ci/deploy_streak.py).

RUN_SCHEMA = "run_ledger/1"
RUN_SLOTS = ("close", "book", "manual")
_CHAIN_KEYS = ("symbol", "n_listed", "n_raw", "n_two_sided", "n_near_atm", "near_atm_two_sided_share",
               "n_clean", "n_expiries_with_carry", "quote_time", "t_origin", "t_origin_basis")
_CAPTURE_KEYS = ("status", "reason", "rows", "two_sided_rows", "expiries", "book_state", "quote_time",
                 "sha256")
_GITHUB_KEYS = {"sha": "GITHUB_SHA", "run_id": "GITHUB_RUN_ID", "run_attempt": "GITHUB_RUN_ATTEMPT",
                "event": "GITHUB_EVENT_NAME", "ref": "GITHUB_REF"}


def runs_dir() -> pathlib.Path:
    return DATA / "runs"


def run_record_name(run_utc: str, slot: str) -> str:
    """run_<YYYYmmddTHHMMSSZ>_<slot>.json for a run started at ``run_utc``."""
    t = datetime.fromisoformat(run_utc).astimezone(UTC)
    return f"run_{t:%Y%m%dT%H%M%SZ}_{slot}.json"


def _first_line(x) -> "str | None":
    return str(x).splitlines()[0] if x not in (None, "") else None


def run_record(status: dict, slot: str, env=None, complete: bool = True) -> dict:
    """The committed record of one run, from main()'s status dict: what ran,
    what the calibration did and why, the quote state of the chain it fitted,
    the captures, the forward ledger, the derived artifacts, the exit code,
    whether the site was publishable and what blocked it, the step timings and
    the GitHub commit and run that produced it."""
    env = os.environ if env is None else env
    cal = status.get("calibration") or {}
    capt = status.get("capture") or {}
    led = status.get("forward_ledger") or {}
    head = status.get("headline_calibration") or {}
    bf = status.get("artifact_backfill") or {}
    rec: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "run_utc": status["run_utc"],
        "slot": slot,
        "complete": complete,
        "steps": list(status.get("steps") or []),
        "expected_session": status.get("expected_session"),
        "session": status.get("session"),
        "calibration": None,
        "capture": None,
        "forward_ledger": None,
        "artifacts": {name: {"ok": bool(r.get("ok")), "error": _first_line(r.get("error"))}
                      for name, r in (status.get("artifacts") or {}).items()},
        "backfill": {"rebuilt": {s: {n: bool(r.get("ok")) for n, r in arts.items()}
                                 for s, arts in (bf.get("rebuilt") or {}).items()},
                     "deferred": list(bf.get("deferred") or [])} if bf else None,
        "headline_calibration": {"session": head.get("date"), "age_sessions": head.get("age_sessions")},
        "freeze": status.get("freeze"),
        "exit_code": status.get("exit_code"),
        "publishable": status.get("publishable"),
        "publish_blockers": list(status.get("publish_blockers") or []),
        "errors": [str(e) for e in status.get("errors") or []],
        "warnings": [str(w) for w in status.get("warnings") or []],
        "timings_s": dict(status.get("timings_s") or {}),
        "github": {k: env.get(v) or None for k, v in _GITHUB_KEYS.items()},
    }
    if cal:
        ch = cal.get("chain") or {}
        rec["calibration"] = {"status": cal.get("status"), "reason": _first_line(cal.get("reason")),
                              "session": cal.get("session"),
                              "chain": {k: ch[k] for k in _CHAIN_KEYS if k in ch}}
    if capt:
        caps = {}
        for u, c in (capt.get("captures") or {}).items():
            caps[u] = {k: c[k] for k in _CAPTURE_KEYS if k in c}
            if c.get("file"):
                caps[u]["file"] = pathlib.Path(c["file"]).name
        rec["capture"] = {"status": capt.get("status"), "reason": capt.get("reason"),
                          "session": capt.get("session"), "captures": caps}
    if led:
        rec["forward_ledger"] = {"status": led.get("status"),
                                 "reason": _first_line(led.get("reason") or led.get("error")),
                                 "file": pathlib.Path(led["path"]).name if led.get("path") else None,
                                 "book": led.get("book_file") or led.get("book")}
    return rec


def _json_default(x):
    item = getattr(x, "item", None)                  # numpy scalars
    return item() if callable(item) else str(x)


def write_run_record(status: dict, slot: str, complete: bool = True, directory=None) -> pathlib.Path:
    """Write (or rewrite) this run's record; returns its path."""
    d = pathlib.Path(directory) if directory is not None else runs_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / run_record_name(status["run_utc"], slot)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(run_record(status, slot, complete=complete), indent=2, sort_keys=True,
                              default=_json_default) + "\n")
    tmp.replace(path)
    return path


def _record_run(status: dict, slot: "str | None", complete: bool) -> None:
    """write_run_record for main(): reported, never fatal (the record must not cost the data)."""
    if not slot:
        return
    try:
        path = write_run_record(status, slot, complete=complete)
        status["run_record"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    except Exception as e:  # noqa: BLE001 (record-keeping must never fail the run)
        msg = f"could not write the run record: {type(e).__name__}: {e}"
        status["warnings"].append(msg)
        _annotate("warning", "Run record", msg)


# -- Reporting -----------------------------------------------------------------

def _fmt(x, spec: str = ".3f", none: str = "—") -> str:
    """Number for the step summary (``none`` when missing or not numeric)."""
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return none


def _write_reports(status: dict, status_file: "pathlib.Path | None") -> None:
    if status_file is not None:
        status_file = pathlib.Path(status_file)
        status_file.parent.mkdir(parents=True, exist_ok=True)
        status_file.write_text(json.dumps(status, indent=2, default=str))
        log.info("Status written to %s", status_file)

    cal = status.get("calibration") or {}
    head = status.get("headline_calibration") or {}
    publishable = "true" if status.get("publishable") else "false"
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a") as f:
            f.write(f"session={status.get('session') or ''}\n")
            f.write(f"run_utc={status.get('run_utc') or ''}\n")
            f.write(f"calibration={cal.get('status', 'not-run')}\n")
            f.write(f"reason={str(cal.get('reason', '')).splitlines()[0] if cal.get('reason') else ''}\n")
            f.write(f"labels_added={status.get('labels_added', 0)}\n")
            f.write(f"persisted={len(status.get('persisted') or [])}\n")
            f.write(f"headline_calibration={head.get('date') or ''}\n")
            f.write(f"publishable={publishable}\n")
            f.write(f"exit_code={status.get('exit_code')}\n")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        s = cal.get("summary") or {}
        ch = cal.get("chain") or {}
        p = s.get("params") or {}
        lines = [
            f"## Daily refresh — session {status.get('session')}",
            "",
            "| item | value |", "|---|---|",
            f"| steps | {', '.join(status.get('steps', []))} |",
            f"| exit code | {status.get('exit_code')} |",
            f"| publishable | {publishable}"
            + (f" (blocked: {'; '.join(status.get('publish_blockers') or [])})"
               if status.get("publish_blockers") else "") + " |",
            f"| market rows | {status.get('market', {}).get('rows', {})} |",
        ]
        vx = (status.get("market") or {}).get("vx_futures")
        if vx:
            lines.append(f"| VX futures | table ends {vx.get('last') or '—'}; stored "
                         f"{', '.join(vx.get('stored') or []) or 'nothing'}"
                         + (f"; **not stored** {', '.join(vx['missing'])}" if vx.get("missing") else "")
                         + " |")
        fam = (status.get("market") or {}).get("vix_family")
        if fam:
            lines.append(f"| VIX family | Cboe primary; {fam.get('n_provisional', 0)} provisional "
                         f"Yahoo row(s); {fam.get('n_mismatches', 0)} cross-source mismatch(es) "
                         f"> 0.25 pts{'; download error' if fam.get('errors') else ''} |")
        curve = ((status.get("market") or {}).get("rates") or {}).get("curve")
        if curve:
            lines.append("| discount curve | " + (
                f"Treasury {curve['curve_date']}: r(91d) {_fmt(curve.get('r_91d'), '.3%')}, "
                f"r(1y) {_fmt(curve.get('r_1y'), '.3%')} |" if curve.get("ok")
                else f"unavailable ({curve.get('reason')}); fits fall back to ^IRX |"))
        lines += [
            f"| labels added | {status.get('labels_added', '—')} |",
            f"| capture files changed | {len(status.get('persisted') or [])} |",
        ]
        capt = status.get("capture")
        if capt:
            parts = [f"{u} {c['status']}" + (f" ({c['rows']:,} rows, {c['book_state']} book, quotes "
                                             f"{c['quote_time']})" if c["status"] == "captured" else "")
                     for u, c in (capt.get("captures") or {}).items()]
            lines.append(f"| Cboe chains | **{capt['status']}** "
                         f"{'; '.join(parts) or capt.get('reason', '')} |")
        if "calibrate" in status.get("steps", []):
            lines += [
                f"| calibration | **{cal.get('status', 'not run')}** {cal.get('reason', '')} |",
                f"| chain | {ch.get('n_raw', '—')} raw lines; {ch.get('n_two_sided', '—')} two-sided "
                f"(requested expiries, one settlement root); near-ATM two-sided "
                f"{_fmt(ch.get('near_atm_two_sided_share'), '.0%')} of {ch.get('n_near_atm', '—')}; "
                f"{ch.get('n_clean', '—')} clean |",
            ]
            if ch.get("t_origin"):
                lines.append(f"| T origin | {ch.get('t_origin')} ({ch.get('t_origin_basis')}) |")
            if s:
                lines += [
                    f"| fit data | {s.get('n_spx_options', '—')} SPX anchors / "
                    f"{s.get('n_spx_expiries', '—')} expiries ({s.get('n_spx_puts', '—')} puts, "
                    f"{s.get('n_spx_calls', '—')} calls); {s.get('n_vix_tenors', '—')} VIX indices |",
                    f"| params | κ {_fmt(p.get('kappa'))}, θ {_fmt(p.get('theta'), '.4f')}, "
                    f"σ {_fmt(p.get('sigma'))}, ρ {_fmt(p.get('rho'))}, v₀ {_fmt(p.get('v0'), '.4f')} |",
                    f"| SPX IV RMSE | in-sample {_fmt(s.get('spx_iv_rmse'))} vp; out-of-sample "
                    f"{_fmt(s.get('spx_oos_iv_rmse'))} vp over {s.get('n_spx_oos', '—')} quotes "
                    f"(put wing {_fmt(s.get('spx_oos_put_wing_rmse'))}) |",
                    f"| VIX index RMSE | {_fmt(s.get('vix_index_rmse'))} pts |",
                    f"| Feller | {s.get('feller_state', '—')} (margin {_fmt(s.get('feller_margin'), '+.3g')}); "
                    f"active constraints: {', '.join(s.get('active_constraints') or []) or 'none'} |",
                    f"| carry | parity medians r {_fmt(s.get('r'), '.2%')}, q {_fmt(s.get('q'), '.2%')}; "
                    f"reference {s.get('r_reference_source') or _fmt(s.get('r_reference'), '.2%')} |",
                ]
        led = status.get("forward_ledger")
        if led and led.get("status") == "recorded":
            acts = "; ".join(led.get("actions") or []) or "no action"
            lines.append(f"| forward ledger | {pathlib.Path(led['path']).name} on the {led.get('book')} "
                         f"book: {acts} ({led.get('n_open', 0)} open"
                         + (f"; unmarked: {', '.join(led['unmarked'])}" if led.get("unmarked") else "")
                         + ") |")
        elif led:
            lines.append(f"| forward ledger | **{led.get('status')}**: "
                         f"{led.get('error') or led.get('reason') or led.get('path')} |")
        for name, res in (status.get("artifacts") or {}).items():
            lines.append(f"| {name} artifact | "
                         + ("ok" if res.get("ok") else f"**failed**: {res.get('error')}")
                         + f" ({res.get('seconds', '—')} s) |")
        bf = status.get("artifact_backfill") or {}
        for sess, arts in (bf.get("rebuilt") or {}).items():
            lines.append(f"| backfill {sess} | " + "; ".join(
                f"{n} " + ("ok" if r.get("ok") else f"**failed**: {r.get('error')}")
                for n, r in arts.items()) + " |")
        if bf.get("deferred"):
            lines.append(f"| backfill deferred | {', '.join(bf['deferred'])} (next run) |")
        lines.append(f"| headline calibration | {head.get('date') or 'none'}"
                     + (f" ({head.get('age_sessions')} sessions old)" if head.get("date") else "")
                     + " |")
        for e in status.get("errors", []):
            lines.append(f"| error | {e} |")
        with open(summary_path, "a") as f:
            f.write("\n".join(lines) + "\n")


# -- Entry point ---------------------------------------------------------------

def _parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--steps", default=",".join(ALL_STEPS),
                    help="comma-separated subset of: " + ",".join(ALL_STEPS))
    ap.add_argument("--status-file", default=str(DEFAULT_STATUS_FILE),
                    help="machine-readable status JSON ('' to disable)")
    ap.add_argument("--max-calibration-age", type=int, default=DEFAULT_MAX_CAL_AGE_SESSIONS,
                    help="sessions a rejected/skipped run tolerates before failing")
    ap.add_argument("--no-persist", action="store_true",
                    help="do not restore/export the committed parquet captures")
    ap.add_argument("--now", default=None,
                    help="override the clock (ISO UTC, e.g. 2026-10-17T01:30:00Z)")
    ap.add_argument("--rebuild-labels", action="store_true",
                    help="labels step: rebuild every stored rule label from the database "
                         "(after a restatement of the record) instead of extending")
    ap.add_argument("--rederive", action="store_true",
                    help="no download, no restore: re-export the market partitions ('market' in "
                         "--steps) and re-extend the labels ('labels') from this run's database over "
                         "the files now in the tree (scripts/ci/commit_and_push.sh REDERIVE, after it "
                         "took main's version of a conflicting file); pass the run's --now")
    args = ap.parse_args(argv)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in ALL_STEPS]
    if bad:
        ap.error(f"unknown step(s): {bad}")
    return args, steps


def main(argv=None, now_utc: "datetime | None" = None, ticker_factory=None,
         calibrate_kwargs: "dict | None" = None) -> int:
    """Run the selected steps; return the process exit status."""
    run_t0 = time.monotonic()
    args, steps = _parse_args(argv if argv is not None else sys.argv[1:])
    _bootstrap_path()
    os.chdir(ROOT)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                            format="%(asctime)s %(levelname)s %(message)s",
                            datefmt="%H:%M:%S")
    if args.now:
        now_utc = datetime.fromisoformat(args.now.replace("Z", "+00:00"))
    now_utc = now_utc or _utcnow()
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    from joint_vol_calibration.data import option_chain as oc
    today = oc.ny_date(now_utc)
    # The newest session whose close is final. Market downloads end here and
    # labels are computed as of it, so a run during the session (a manual
    # dispatch at 14:00 ET) never stores or labels the in-progress daily bar.
    closed = oc.last_closed_session(now_utc)
    status = {"run_utc": now_utc.isoformat(timespec="seconds"), "steps": steps,
              "expected_session": closed.isoformat(),
              "session": None, "errors": [], "warnings": []}
    if args.rederive:
        try:
            status["rederived"] = rederive_records(steps, closed, today)
            status["exit_code"] = 0
        except Exception as e:
            log.exception("rederive failed")
            status["errors"].append(f"rederive failed: {e}")
            status["exit_code"] = 1
        # the run's own status file (.refresh-status.json) is left as the run wrote it
        log.info("Rederive %s", "complete" if status["exit_code"] == 0 else f"FAILED: {status['errors']}")
        return status["exit_code"]
    hard_fail = False
    # Failures after which the rendered site must not be published (the data
    # it would show is wrong or incomplete). A rejected, skipped or stale
    # calibration is NOT one of them: it fails the job (exit 1) but the site
    # still deploys, with the dashboard's staleness banner on the old fit.
    blockers = []
    # The run record (data_store/runs/): written when the workflow names the
    # slot, so a local run leaves the store as it was.
    timings: dict = {}
    status["timings_s"] = timings
    slot = os.environ.get("REFRESH_SLOT", "").strip() or None
    if slot and slot not in RUN_SLOTS:
        status["warnings"].append(f"REFRESH_SLOT {slot!r} is not one of {RUN_SLOTS}: no run record")
        slot = None
    log.info("=" * 60)
    log.info("Daily auto-refresh -- %s UTC -- steps: %s", status["run_utc"], ",".join(steps))
    log.info("=" * 60)

    # Restore for every step (a freeze-only re-render must see the captured
    # history, not the stale committed DB); export only what a step captured.
    persist = not args.no_persist
    if persist:
        with _Group("restore committed captures", timings, "restore"):
            try:
                status["restored"] = restore_captures()
            except Exception as e:
                hard_fail = True
                msg = f"could not restore the committed captures: {e}"
                status["errors"].append(msg)
                blockers.append(msg)
                _annotate("error", "Persistence", msg)
                log.exception(msg)

    # First, before anything slower: the Cboe book can only be fetched while it is
    # live, and it is captured whatever the Yahoo chain or the fit do later. The
    # closebook step (the close slot) stores only the session's closing book.
    if "capture" in steps or "closebook" in steps:
        with _Group("Cboe option-chain capture", timings, "capture"):
            try:
                capt = capture_cboe_chains(now_utc, closed.isoformat(),
                                           closing_only="capture" not in steps)
            except Exception as e:  # it should not raise; the market and fit steps must run
                log.exception("capture step crashed")
                capt = {"status": "failed", "reason": f"capture step crashed: {type(e).__name__}: {e}",
                        "session": closed.isoformat(), "files": [], "captures": {}}
            status["capture"] = capt
            if capt["status"] in ("failed", "partial"):
                msg = f"Cboe chain capture {capt['status']}: {capt['reason']}"
                status["warnings"].append(msg)
                _annotate("warning", "Cboe capture", msg)

    market_ok = True
    if "market" in steps:
        with _Group("market data", timings, "market"):
            m = refresh_market_data(today, end=closed)
            status["market"] = m
            if m["hard_failure"]:
                hard_fail, market_ok = True, False
                status["errors"].append(m["reason"])
                blockers.append(m["reason"])
                _annotate("error", "Market data", m["reason"])
            for title, msg in market_warnings(m):
                status["warnings"].append(msg)
                _annotate("warning", title, msg)

    sess = None
    if market_ok:
        try:
            chk = check_expected_session(now_utc)
        except Exception as e:
            chk = {"ok": False, "session": None, "reason": f"session check failed: {e}"}
        sess = chk.get("session")
        status["session"] = sess
        if not chk["ok"] and any(s in steps for s in ("market", "calibrate")):
            hard_fail, market_ok = True, False
            status["errors"].append(chk["reason"])
            blockers.append(chk["reason"])
            _annotate("error", "Missing session", chk["reason"])

    if "labels" in steps:
        with _Group("regime labels", timings, "labels"):
            if market_ok:
                try:
                    if args.rebuild_labels:
                        status["labels_rebuilt"] = rebuild_regime_labels(closed)
                        status["labels_added"] = status["labels_rebuilt"]["rows_added"]
                    else:
                        status["labels_added"] = extend_regime_labels(closed)
                except Exception as e:
                    hard_fail = True
                    msg = f"labels step failed: {e}"
                    status["errors"].append(msg)
                    blockers.append(msg)
                    log.exception("labels step failed")
            else:
                status["labels_added"] = 0
                log.warning("  skipped: market data is not current")

    yahoo_book: dict = {}
    if "calibrate" in steps:
        with _Group("option chain + joint calibration", timings, "calibrate"):
            if market_ok:
                try:
                    run_start = now_utc
                    cal = recalibrate_heston(now_utc, ticker_factory, calibrate_kwargs,
                                             book_out=yahoo_book,
                                             clock=lambda: run_start + timedelta(
                                                 seconds=time.monotonic() - run_t0))
                except Exception as e:
                    cal = {"status": "failed", "reason": f"calibrate step crashed: {e}"}
                    log.exception("calibrate step crashed")
            else:
                cal = {"status": "skipped", "reason": "market data is not current"}
            status["calibration"] = cal
            if cal.get("snapshot_error"):          # accepted fit without its committed chain
                hard_fail = True
                status["errors"].append(cal["snapshot_error"])
                _annotate("error", "Persistence", cal["snapshot_error"])
            head = headline_calibration(sess or status["expected_session"])
            status["headline_calibration"] = head
            if cal["status"] in ("rejected", "skipped", "failed"):
                _annotate("warning", f"Calibration {cal['status']}", cal["reason"])
                status["warnings"].append(f"calibration {cal['status']}: {cal['reason']}")
                age = head.get("age_sessions")
                if head.get("date") is None or age is None or age > args.max_calibration_age:
                    hard_fail = True
                    msg = (f"newest accepted calibration is {head.get('date')} "
                           f"({age} sessions old > {args.max_calibration_age})"
                           if head.get("date") else "no calibration passes the current gate")
                    status["errors"].append(msg)
                    _annotate("error", "Calibration stale", msg)

    # The forward test at executable prices, on every session with a live
    # captured book: after the calibrate step (its Yahoo chain is the fallback
    # book) but independent of its outcome, so the strategy's trades do not
    # depend on whether a Heston fit was accepted. A failure is loud but costs
    # neither the fit nor the captures.
    if any(s in steps for s in ("capture", "calibrate")):
        with _Group("forward ledger", timings, "forward_ledger"):
            expected = closed.isoformat()
            if market_ok and sess == expected:
                led = record_forward_ledger(expected, yahoo_book or None, ticker_factory=ticker_factory)
            else:
                led = {"ok": False, "status": "skipped",
                       "reason": f"the DB does not hold session {expected} (latest {sess})"}
            yahoo_book.clear()
            status["forward_ledger"] = led
            if led["status"] == "failed":
                hard_fail = True
                msg = f"forward ledger for {expected} not recorded: {led.get('error')}"
                status["errors"].append(msg)
                _annotate("error", "Forward ledger", msg)
            elif not led["ok"]:
                msg = f"forward ledger for {expected} not recorded: {led.get('reason')}"
                status["warnings"].append(msg)
                _annotate("warning", "Forward ledger", msg)

    accepted = (status.get("calibration") or {}).get("status") == "accepted"
    if persist and any(s in steps for s in ("market", "calibrate")):
        with _Group("persist captures", timings, "persist"):
            since = status.get("market", {}).get("start") if "market" in steps else None
            chains = [status["calibration"]["session"]] if accepted else []
            try:
                status["persisted"] = persist_captures(since, chains)
            except Exception as e:
                hard_fail = True
                msg = f"could not export the captures: {e}"
                status["errors"].append(msg)
                blockers.append(msg)
                _annotate("error", "Persistence", msg)
                log.exception(msg)
    if (status.get("capture") or {}).get("files"):    # written in place by the capture step
        status["persisted"] = [*status.get("persisted", []), *status["capture"]["files"]]

    # What derives from the new fit; after the persist step (the surface report
    # reads the stored chain). Fail-soft: exit 1 and an annotation, but the site
    # still publishes and the workflow still commits the captures.
    if accepted:
        with _Group("session artifacts", timings, "artifacts"):
            head = status.get("headline_calibration") or {}
            arts = refresh_session_artifacts(status["calibration"]["session"], head.get("path"))
            status["artifacts"] = arts
            for name, res in arts.items():
                if not res.get("ok"):
                    hard_fail = True
                    msg = f"{name} artifact for {status['calibration']['session']} failed: {res.get('error')}"
                    status["errors"].append(msg)
                    _annotate("error", "Session artifacts", msg)

    # Every book run: rebuild what derives from the committed accepted fits and is
    # missing or stale (a part that failed, or an artifact commit the gate dropped,
    # on an earlier run). Without this the retry slot found the pickle and stopped.
    if "calibrate" in steps:
        with _Group("artifact backfill", timings, "backfill"):
            try:
                head = status.get("headline_calibration") or {}
                done = [status["calibration"]["session"]] if accepted else []
                budget = min(BACKFILL_BUDGET_S, REFRESH_BUDGET_S - (time.monotonic() - run_t0))
                bf = backfill_session_artifacts(head.get("path"), skip=done, budget_s=budget)
            except Exception as e:  # reported; the captures and the fit stand
                log.exception("artifact backfill crashed")
                bf = {"gaps": {}, "rebuilt": {}, "deferred": [], "error": f"{type(e).__name__}: {e}"}
                hard_fail = True
                status["errors"].append(f"artifact backfill crashed: {bf['error']}")
                _annotate("error", "Artifact backfill", bf["error"])
            status["artifact_backfill"] = bf
            for sess, arts in bf["rebuilt"].items():
                for name, res in arts.items():
                    if not res.get("ok"):
                        hard_fail = True
                        msg = f"backfill: {name} artifact for {sess} failed: {res.get('error')}"
                        status["errors"].append(msg)
                        _annotate("error", "Session artifacts", msg)
            if bf["gaps"]:
                log.info("  artifact gaps %s; rebuilt %s; deferred %s", bf["gaps"], list(bf["rebuilt"]),
                         bf["deferred"])

    if "freeze" in steps:
        # the site this run renders reads this run's record too (the stale banner)
        _record_run(status, slot, complete=False)
        with _Group("freeze site", timings, "freeze"):
            fz = freeze_site()
            status["freeze"] = fz
            if not fz["ok"]:
                hard_fail = True
                status["errors"].append(fz["reason"])
                blockers.append(fz["reason"])
                _annotate("error", "Freeze", fz["reason"])

    if "headline_calibration" not in status:      # commit messages name it on every slot
        try:
            status["headline_calibration"] = headline_calibration(sess or status["expected_session"])
        except Exception as e:                     # reporting only
            log.warning("could not determine the headline calibration: %s", e)
    status["publish_blockers"] = blockers
    status["publishable"] = bool("freeze" in steps and (status.get("freeze") or {}).get("ok")
                                 and not blockers)
    status["exit_code"] = 1 if hard_fail else 0
    timings["total"] = round(time.monotonic() - run_t0, 1)
    _record_run(status, slot, complete=True)
    _write_reports(status, pathlib.Path(args.status_file) if args.status_file else None)
    log.info("=" * 60)
    log.info("Refresh %s (exit %d; site %s)", "FAILED" if hard_fail else "complete",
             status["exit_code"], "publishable" if status["publishable"] else "not publishable")
    log.info("=" * 60)
    return status["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
