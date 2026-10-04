#!/usr/bin/env python
"""paper_swing -- the forward paper rail for DC_n100.

Registration: reports/prereg/paper_swing_fidelity_2027.json  (graded 2027-08-27)
Engine:       swing_lib.run_family (NOT reimplemented here -- see below)

WHAT THIS IS
------------
Real prices, fake money. A $2,000 nominal sleeve, 4 slots, 10bp round trip,
T+1 modelled -- the same configuration the spent slate registered -- run forward
on data that did not exist when DC_n100 was picked out of 16 cells. That is the
one thing forward data buys: a post-hoc pick is not testable on the window it
was picked from, and it is testable here.

It is NOT an edge test and cannot become one. The registration's own arithmetic:
separating DC_n100's 0.73 Sharpe from zero needs 7.5 years, and the slate's 0.10
Sharpe bar needs 400. What 12 months CAN settle is whether the live path still
LOOKS like the backtested one -- volatility, beta and trade frequency are point
predictions, so they converge. Those three, and only those three, are registered.

THE DESIGN RULE THAT MATTERS MOST
---------------------------------
This module does NOT carry a bar loop. It calls swing_lib.run_family over
history-to-date and reads the state the engine produces through the `journal=`
hook. A parallel incremental implementation -- "just settle yesterday's fills
and mark today" -- is exactly how a live rail and its backtest quietly stop
agreeing, and there is no test that catches that divergence except not writing
the second copy. If a future session finds itself adding a settlement or fill
loop in this file, the answer is already in swing_lib and already tested.

Everything else here is reuse too, deliberately:
  swing_lib.build_families  the DC_n100 signal (Donchian n=100, no time-stop)
  swing_lib.daily_cash_rate cash on ^IRX
  swing_lab.benchmark       the equal-weight POINT-IN-TIME benchmark
  swing_lab._download_chunk the missing-subset download retry
  universe.sp500_union      the download list  ) both halves, or neither --
  universe.pit_filter       the ranking gate   ) the union alone lets a 2012
                                                 portfolio hold a 2019 joiner
  exit_lib.atomic_write_text  temp-then-os.replace

BECAUSE THE WHOLE HISTORY IS RECOMPUTED EVERY RUN, IDEMPOTENCE IS STRUCTURAL.
There is no incremental state to double-count. A run appends only the sessions
the ledger does not already carry, so running twice in one day adds nothing and
running after a week away backfills every session that was missed. Rows already
written are never rewritten: this is a forward record, and a rail that restates
its own past on a data revision cannot be graded. Drift against a recomputed
value is REPORTED, loudly, and left alone -- across every field the grade reads
(DRIFT_FIELDS, not equity alone), into a durable log beside the ledger
(reports/paper_swing_drift.csv), and out through a non-zero exit code. It does
not block the append; see update() for why blocking would be worse.

WHAT IT MUST NEVER TOUCH
------------------------
paper_trades.csv is the owner's HAND-KEPT log with its own schema and its own
reader (paper_trader.py). This rail has its own ledger and writes nothing but
reports/paper_swing_*. No broker call, no order, no orders_planned.json. The
queued orders it prints are INFORMATION ONLY and are labelled as such.

TWO CONSUMERS, ONE SIGNAL, TWO SEPARATE BOOKS
---------------------------------------------
Since 2026-08-31 the same journal record feeds a SECOND consumer: a PROPOSAL
path gated by placer_lib (see build_proposal). The signal is computed ONCE --
one run_family call, one journal -- and read twice. What must never merge is the
MONEY:

  the PAPER LEDGER   a $2,000 nominal sleeve, fake money, an append-only
                     forward record graded on 2027-08-27 against a committed
                     bar (reports/prereg/paper_swing_fidelity_2027r.json).
  the PROPOSAL       sized against the REAL account snapshot, through every
                     placer_lib refusal, and written only to
                     reports/placer_proposal.json.

Two different books. Sizing the paper sleeve off real cash, or the proposal off
paper equity, corrupts a registered record that is already running -- so the
ledger path below is UNCHANGED by the proposal path, the proposal never reads
the ledger, and no share count crosses between them. The proposal path also
cannot change the exit code: 0 clean / RC_DRIFT on drift, exactly as before. A
refusal is a NORMAL OUTCOME of the proposal path (it refuses on every run
today), and a normal outcome must not be reported to the scheduler as a failure
of the paper rail, which did its job.

TWO refusals are live and the artifact names WHICH ONE FIRED, in `blocking_gate`.
They have different owners and different fixes, and collapsing them sent the
operator to the wrong one:

  snapshot / staleness  transient, fixed by running the broker sync. This is
                        the one that actually fires today, so the settlement
                        gate BEHIND it has never executed on the real file.
  settlement            the snapshot records total `cash` and says nothing
                        about what is settled. Permanent until the MCP-side
                        writer changes; a fresh sync does not clear it.

NOTHING SUBMITS. placer_lib.submit_order raises by construction and is not
called, named or reachable from this file; test_paper_swing_proposal walks this
file's AST to prove it rather than grepping for the string.

Console output is ASCII only; every write passes encoding="utf-8" and goes
through an atomic temp-then-replace.

    python paper_swing.py              # update the ledger, print today's paper queue
    python paper_swing.py --dry-run    # compute and print, write nothing
    python paper_swing.py --no-proposal  # paper ledger only, skip the proposal block
"""

import argparse
import csv
import datetime as dt
import io
import json
import os
import shutil
import sys
import warnings
from zoneinfo import ZoneInfo

import pandas as pd

import exit_lib
import panel_freeze
import swing_lab
import swing_lib as sl
import universe

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
LEDGER = os.path.join(REPORTS, "paper_swing_ledger.csv")

# Drift is recorded, not just printed. A console line scrolls past in a
# scheduled-task log nobody reads; twelve months later the ledger is a SPLICE of
# two engine executions and nothing in reports/ says so. See merge_rows.
DRIFT_LOG = os.path.join(REPORTS, "paper_swing_drift.csv")
DRIFT_COLUMNS = ("detected_utc", "date", "field", "recorded", "recomputed")

# Exit code when a recorded session no longer reproduces. NOT a failure to
# write -- the rows still append, because a rail that stops recording on the
# first retroactive dividend adjustment truncates its own 12-month window and
# fails the entries floor for a data-vendor reason. It is a signal the operator
# has to see, so it leaves the process with a non-zero status.
RC_DRIFT = 3

PREREG = "paper_swing_fidelity_2027"
CELL = "DC_n100"

# The sleeve the slate registered. Do not tune these: the registered point
# predictions (13.78% vol, 0.3238 beta, 9.6 entries/yr) were measured on THIS
# configuration, and changing one makes the bands meaningless rather than wrong.
SLEEVE = 2000.0
MAX_POSITIONS = 4
COST_BPS = 10.0

# RESTRICTED SECURITIES -- never entered, never ranked, at any sleeve size, paper or
# live. The list holds symbols the account owner may not trade under a compliance
# or personal-trading policy. The shipped entry is a PLACEHOLDER: "RSTRCT" is six
# letters, so it cannot be a listed US ticker, and it exists so the control is
# exercised by the tests. Replace it with the symbols your own policy restricts.
#
# A restricted name may well sit outside the current S&P 500 and outside the
# 15-year union, in which case this list changes nothing today -- and that is
# exactly why it is here. A rail that is clean by accident of index membership is
# not controlled: index membership is not a safety control, and a future
# reconstitution would make a restricted position tradeable with no code change
# and no alarm.
#
# The restriction binds buys AND sells alike, so the exit side carries the same
# check (placer_lib.restricted_blocked). This is the entry half, applied to an
# automated signal source that cannot be asked to use judgment.
RESTRICTED_DENYLIST = ("RSTRCT",)


def deny_restricted(tickers):
    """Drop restricted securities from any candidate list. Applied at the UNIVERSE
    step, not at the order step, so a denied name can never rank, never queue and
    never appear in a proposal -- there is no later stage at which someone has to
    remember to check."""
    denied = [t for t in tickers if t in RESTRICTED_DENYLIST]
    if denied:
        print("  RESTRICTED LIST: dropped %s" % ", ".join(sorted(denied)))
    return [t for t in tickers if t not in RESTRICTED_DENYLIST]

# First forward session. The graded backtest's last bar was 2026-08-24, so
# 2026-08-25 is the first day of genuinely out-of-sample operation and there is
# no overlap between the spent registration's window and this one.
INCEPTION = "2026-08-25"

# History fetched before INCEPTION so the signal is warm on day one. DC_n100
# needs 101 prior closes (prior_high excludes today) and its exit needs 50;
# build_families also computes a 252-day volatility percentile for the VC cells,
# which this rail does not trade but does construct. 3 years covers all of it
# with room to spare, and a rolling window is fully determined by its own last
# N bars -- a longer warmup would produce identical signals, not better ones.
WARMUP_YEARS = 3

# Coverage floor for the download, deliberately far above universe.py's 0.70
# default. MEASURED 2026-08-27, minutes apart: a contended run priced 464 of the
# 568-name union (81.7%) and listed BAC, BK and ARE among the "unpriceable" --
# names that plainly still trade -- while a clean sequential run priced 541
# (95.2%) and its residue was genuinely dead (ABC, ATVI, CDAY, WBA, WRK). 0.70
# would have waved the degraded one through, and this rail would have written a
# permanent, never-restated ledger row whose four entries were ranked against a
# universe missing 77 live names. The floor sits between the two, so a thin
# download REFUSES instead of recording. Raise it if delisting attrition ever
# pushes a clean run below it -- do not lower it to make a bad morning pass.
PANEL_MIN_COVERAGE = 0.90

# What a clean run actually achieves (95.2% and 95.6% on two measured passes),
# so a pass below this is retried rather than accepted. The gap between target
# and floor is the room delisting attrition is allowed to eat over the 12-month
# run before anyone has to look at it again.
PANEL_TARGET_COVERAGE = 0.94
DOWNLOAD_ATTEMPTS = 3

# A daily bar is not final until the session has closed and Yahoo has stamped
# the settle. Reading a partial intraday bar into an append-only ledger records
# a number that will never be corrected, because this rail does not restate.
CLOSE_HOUR, CLOSE_MINUTE = 16, 15
ET = ZoneInfo("America/New_York")

COLUMNS = ("date", "equity", "ret", "bench_ret", "n_positions",
           "entries_today", "exits_today", "held", "entered", "exited",
           "coverage")

# THE PROVENANCE ADDED 2026-09-02 IS DELIBERATELY *NOT* IN COLUMNS, and the
# reason is worth keeping. The first cut of this change added `drift_seen` and
# `panel_sha` here, on the precedent that `coverage` is per-row provenance and
# not a graded quantity. That precedent holds for the CONTENT and fails on the
# MECHANICS: render_csv rewrites the whole file from COLUMNS every write, so two
# new columns append `,,` to every historical row. This ledger is append-only and
# backs a bar graded 2027-08-27 whose window is already running; rewriting the
# bytes of sessions recorded months earlier is a worse act than the seam it was
# meant to document. test_paper_swing_proposal [1] pins those bytes against a
# hash measured on pre-change code and it caught this -- the guard worked.
#
# So the seam goes where operators already look and where the grader already
# reads: the drift log. `drift_seen` still rides on the in-memory row for
# callers, and render_csv's extrasaction="ignore" drops it on the way to disk.
PANEL_DIR_CURRENT = "frozen_panel_paper_swing_current"
PANEL_DIR_PREVIOUS = "frozen_panel_paper_swing_previous"


# --------------------------------------------------------------------------
# session finality
# --------------------------------------------------------------------------

def now_et():
    return dt.datetime.now(ET)


def is_session_final(bar_date, when):
    """Is the daily bar dated `bar_date` complete as of `when` (an ET datetime)?

    Any earlier calendar day is done. Today's bar is done only once the session
    has closed with a settle margin. Everything else is a live intraday print.
    """
    bar = pd.Timestamp(bar_date).date()
    today = when.date()
    if bar < today:
        return True
    if bar > today:
        return False
    return (when.hour, when.minute) >= (CLOSE_HOUR, CLOSE_MINUTE)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def _download_prices(tickers, start, end_excl):
    """One full pass over the union. Returns (raw_frame, priced_count).

    Chunking and the missing-subset retry are swing_lab's, not a second copy:
    the 2026-08-19 incident dropped 352-803 tickers per run while every
    yf.download call still returned a non-empty frame, and _download_chunk is
    the function that was hardened against it.
    """
    syms = sorted(tickers) + ["SPY"]
    frames = []
    for i in range(0, len(syms), 100):
        chunk = syms[i:i + 100]
        got, missing = swing_lab._download_chunk(chunk, start, end_excl)
        if got is not None and not got.empty:
            frames.append(got)
        print("  chunk %d-%d: %d columns, %d missing"
              % (i, i + len(chunk), 0 if got is None else got.shape[1], len(missing)))
    raw = pd.concat(frames, axis=1)
    priced = set(raw["Close"].dropna(axis=1, how="all").columns) & set(tickers)
    return raw, len(priced)


def load_panel(inception=INCEPTION, end=None, warmup_years=WARMUP_YEARS,
               attempts=DOWNLOAD_ATTEMPTS):
    """Point-in-time panel from inception-minus-warmup to `end`, plus ^IRX.

    RETRIES THE WHOLE PANEL UNTIL COVERAGE IS GOOD, NOT MERELY ACCEPTABLE, and
    that is not belt-and-braces. Measured on the 2026-08-27 bootstrap: a
    contended pass priced 81.7% of the union and the sleeve bought
    FCX/JKHY/MRK/NEM; a clean pass priced 95.6% and bought FCX/DASH/MRK/NEM.
    DASH was simply absent from the thin download, so JKHY won a slot it should
    never have competed for. The thin pass did not produce a slightly worse
    number -- it produced a DIFFERENT PORTFOLIO, permanently, because this
    ledger never restates. So: retry toward the target, and refuse below the
    floor rather than record.
    """
    import yfinance as yf

    inception = pd.Timestamp(inception)
    end = pd.Timestamp(end) if end is not None else pd.Timestamp(now_et().date())
    end_excl = end + pd.Timedelta(days=1)          # yfinance `end` is exclusive
    start = inception - pd.DateOffset(years=int(warmup_years))

    tickers = deny_restricted(universe.sp500_union(start, end))
    print("universe union: %d tickers, %s -> %s (warmup from %s)"
          % (len(tickers), inception.date(), end.date(), start.date()))

    best, best_n = None, -1
    for attempt in range(1, int(attempts) + 1):
        raw, n_priced = _download_prices(tickers, start, end_excl)
        frac = n_priced / float(len(tickers)) if tickers else 0.0
        print("  attempt %d/%d: %d of %d priced (%.1f%%)"
              % (attempt, attempts, n_priced, len(tickers), 100.0 * frac))
        if n_priced > best_n:
            best, best_n = raw, n_priced
        if frac >= PANEL_TARGET_COVERAGE:
            break
        if attempt < attempts:
            print("  below the %.0f%% target; retrying the whole panel "
                  "(yfinance partial failures are transient)"
                  % (100.0 * PANEL_TARGET_COVERAGE))
    raw = best

    universe.assert_download(raw, required=("SPY",), min_frac=PANEL_MIN_COVERAGE,
                             label="paper swing panel")

    closes = raw["Close"].dropna(axis=1, how="all")
    opens = raw["Open"].reindex(columns=closes.columns)
    volumes = raw["Volume"].reindex(columns=closes.columns)
    # assert_coverage prints the report AND enforces the floor. The retry loop
    # above never raises on its own -- enforcement stays in universe.py, where
    # it is tested, rather than being duplicated here.
    frac = universe.assert_coverage(closes, min_frac=PANEL_MIN_COVERAGE,
                                    label="paper swing panel", union=tickers)

    irx_raw = yf.download("^IRX", start=start, end=end_excl, auto_adjust=False,
                          progress=False)
    irx = irx_raw["Close"].squeeze().reindex(closes.index).ffill().fillna(0.0)
    print("cash rate: ^IRX %d obs, mean %.2f pct"
          % (len(irx.dropna()), float(irx.mean())))

    return dict(opens=opens, closes=closes, volumes=volumes, irx=irx,
                coverage=float(frac), union=list(tickers))


def members_for(closes, dates):
    """{date: set(members)} for `dates`. pit_filter is the other half of the
    survivorship fix; sp500_union without it is a different bug, not a fix."""
    out = {}
    row = pd.Series(1.0, index=closes.columns)
    for d in dates:
        out[d] = set(universe.pit_filter(row, d).index)
    return out


def row_coverage(closes, dates, union=None, members=None):
    """{date: coverage} -- PER ROW, computed from that row's own bar.

    coverage[d] = (point-in-time members priced ON d) / (point-in-time members
    on d). A pure function of the panel and the date, so the same trading day
    records the same number no matter which run first observed it.

    IT USED TO BE A WHOLE-RUN SCALAR, and that was the bug. `panel["coverage"]`
    is one number for the entire download; stamping it on every appended row
    attributed the download quality of a catch-up morning to sessions weeks
    earlier. A run on 2026-09-15 backfilling seven missed sessions wrote its own
    91.2% onto 09-04, 09-08 and 09-14 alike, while 09-03 -- recorded by the
    earlier run -- kept 95.6%. The field exists so a thin day is visible in the
    ledger a year later; a number that depends on when the rail happened to run
    cannot do that job, and at the 2027 grade a low value could not be traced to
    the day it degraded.

    `panel["coverage"]` is still the number the PANEL_MIN_COVERAGE floor
    enforces in load_panel -- whole-panel is the right shape for a whole-panel
    gate. It is simply not per-row provenance, and no longer pretends to be.

    THE TWO NUMBERS ARE NOT THE SAME QUANTITY, and the gap is not noise.
    Measured on the real panel 2026-08-27: the whole-run scalar is 0.9560,
    because it divides by the 568-name EVER-A-MEMBER union and 25 of those
    (ABC, ATVI, CDAY, WBA, WRK ...) are long dead and unpriceable at any date.
    Per row the same panel is 0.9940: of the names that were actually index
    members on that bar, 99.4% had a price and competed in the ranking. The
    per-row figure is the one the comment beside the ledger column always
    claimed to be recording.

    CONSEQUENCE FOR THE LEDGER, stated here because it cannot be repaired: rows
    2026-08-25 and 2026-08-26 were written before this fix and carry the old
    union-based 0.9560. This rail does not restate, so they keep it, and the
    column steps up around 2026-08-27 for a reason that is a definition change
    and not a data event. `coverage` is deliberately excluded from DRIFT_FIELDS,
    so those two rows do not raise drift on every run for the rest of the year.
    """
    out = {}
    cols = set(closes.columns)
    row = pd.Series(1.0, index=list(union)) if union else None
    for d in dates:
        if row is not None:
            pit = list(universe.pit_filter(row, d).index)
        elif members is not None:
            pit = [t for t in members.get(d, ()) if t in cols]
        else:
            out[d] = float("nan")
            continue
        if not pit:
            out[d] = float("nan")
            continue
        priced = sum(1 for t in pit
                     if t in cols and pd.notna(closes.at[d, t]))
        out[d] = priced / float(len(pit))
    return out


# --------------------------------------------------------------------------
# the run -- engine state in, ledger rows out
# --------------------------------------------------------------------------

def _fmt_cov(v):
    if v is None:
        return ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if v != v else "%.4f" % v          # NaN -> blank


def compute(panel, inception=INCEPTION, when=None, sleeve=SLEEVE,
            max_positions=MAX_POSITIONS, cost_bps=COST_BPS, cell=CELL,
            allow_partial=False):
    """Run the engine over history-to-date and return (rows, tail, journal).

    `rows` is one dict per COMPLETE session from `inception` onward.
    `tail`  carries the orders the NEXT open would fill -- print only.

    Signals are built on the FULL panel (warmup included) and the engine is then
    handed the live slice. run_family indexes its signal frames by label, so a
    superset index is exactly right: the sleeve starts flat with $2,000 on the
    inception bar while the Donchian window behind that bar is already warm.
    """
    opens, closes = panel["opens"], panel["closes"]
    volumes, irx = panel["volumes"], panel["irx"]
    when = when or now_et()

    fams = {f.key: f for f in sl.build_families(closes, volumes)}
    if cell not in fams:
        raise KeyError("no such cell %r in the registered slate" % cell)
    fam = fams[cell]

    live = closes.index[closes.index >= pd.Timestamp(inception)]
    if not len(live):
        raise SystemExit("no sessions at or after inception %s in the panel" % inception)

    # One bar of lead-in for the benchmark, so the first live day's benchmark
    # return is measured against the prior session's close rather than zero.
    prev_i = max(0, closes.index.get_loc(live[0]) - 1)
    bench_idx = closes.index[prev_i:]
    members = panel.get("members") or members_for(closes, bench_idx)

    journal = []
    stats = {}
    eq = sl.run_family(opens.loc[live], closes.loc[live], volumes.loc[live], irx,
                       fam, sleeve=sleeve, max_positions=max_positions,
                       cost_bps=cost_bps, members=members, stats=stats,
                       journal=journal)

    bench = swing_lab.benchmark(closes.loc[bench_idx], members).reindex(live).fillna(0.0)

    cov_by_date = row_coverage(closes, [rec["date"] for rec in journal],
                               union=panel.get("union"), members=members)
    rows = []
    prev_eq = float(sleeve)
    for rec in journal:
        d = rec["date"]
        equity = float(rec["equity"])
        ret = equity / prev_eq - 1.0 if prev_eq else 0.0
        prev_eq = equity
        if not (allow_partial or is_session_final(d, when)):
            continue
        rows.append({
            "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
            "equity": "%.6f" % equity,
            "ret": "%.10f" % ret,
            "bench_ret": "%.10f" % float(bench.loc[d]),
            "n_positions": "%d" % rec["n_positions"],
            "entries_today": "%d" % rec["entries_today"],
            "exits_today": "%d" % rec["exits_today"],
            "held": "|".join(rec["held"]),
            "entered": "|".join(rec["entered"]),
            "exited": "|".join(rec["exited"]),
            # Provenance: what fraction of the point-in-time union THIS ROW's
            # ranking actually had prices for, measured on this row's own bar.
            # Recorded rather than assumed, so a thin day is visible in the
            # ledger a year later instead of being reconstructed from memory --
            # and traceable to the day it degraded, which a whole-run scalar
            # stamped on backfilled rows was not.
            "coverage": _fmt_cov(cov_by_date.get(d)),
        })

    tail = dict(journal[-1]) if journal else {}
    tail["final"] = bool(journal) and is_session_final(journal[-1]["date"], when)
    tail["stats"] = stats
    tail["equity"] = float(eq.iloc[-1]) if len(eq) else float(sleeve)
    return rows, tail, journal


# --------------------------------------------------------------------------
# ledger I/O -- append-only, atomic
# --------------------------------------------------------------------------

def read_ledger(path=LEDGER):
    if not os.path.exists(path):
        return []
    with io.open(path, "r", encoding="utf-8", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


# Every field a recorded row is checked against on a recompute, and the
# tolerance each is checked at. `None` means compare the strings exactly.
#
# IT USED TO BE `equity` ALONE, and two of the three GRADED quantities were
# therefore never drift-checked at all: `bench_ret` is the sole input to
# beta_live_vs_ew and `entries_today` is summed into entries_12mo
# (grade_paper_swing.py:89,99,101). A revision to the point-in-time membership
# file, a split adjustment on a name the sleeve does not hold, or a change in
# the signal code moves the benchmark series and the entry count while leaving
# sleeve equity untouched -- and the rail reported nothing while two of the
# three registered numbers had quietly stopped reproducing. "Drift is REPORTED,
# loudly, and left alone" is only defensible if it is actually visible.
#
# `coverage` is deliberately NOT here. It is per-row provenance, not a graded
# quantity, and it moves whenever yfinance retires a delisted ticker -- a drift
# signal that fires every few weeks for a reason nobody can act on is how a rail
# gets ignored, which is the failure mode the exit rail already documents.
# bench_ret's tolerance is 1e-3 and NOT 1e-9, and the number is measured rather
# than chosen by taste. `ret` and `equity` are the sleeve's own deterministic
# path and must reproduce bit for bit, so they stay tight. `bench_ret` is the
# cross-sectional mean over whichever point-in-time members yfinance prices on
# the day, and that set wobbles run to run (95.2% vs 95.6% coverage observed).
# On 2026-08-27 the first scheduled run drifted bench_ret by 5.65e-05 on both
# recorded sessions -- 0.5% of one benchmark daily standard deviation (1.12e-02)
# -- purely from coverage jitter, and exited 3.
#
# At 1e-9 that recurs EVERY run: the task reports failure daily, and a rail that
# cries wolf daily is one nobody reads, which is the same failure mode the
# comment above gives for excluding `coverage`, and the one the exit rail
# already documents.
#
# 1e-3 is ~18x the observed jitter and ~9% of a benchmark daily sd. Measured
# impact on the only graded quantity bench_ret feeds: noise at the observed
# scale moves beta_live_vs_ew by 0.00006 (worst case 0.0002) against a 0.3268
# margin to the nearest registered band edge, and even noise at the full 1e-3
# tolerance moves it by roughly 0.001 -- 0.3% of that margin. A REAL splice, a
# different member set or a changed construction, moves bench_ret by
# percent-scale amounts and still trips this instantly.
#
# HONEST ABOUT WHAT THE TOLERANCE COSTS: a deviation BELOW it is not logged at
# all, because write_drift_log only ever sees what _field_drifted returns. So
# this does not merely soften an exit code -- it makes sub-1e-3 benchmark
# movement invisible in reports/paper_swing_drift.csv. That is acceptable only
# because the thing it would have told us is already recorded elsewhere and
# per-row: `coverage` is in the ledger on every session, so a benchmark drifting
# because yfinance is pricing fewer names shows up there, in the field that
# actually names the cause, rather than as an unexplained numeric wobble.
DRIFT_FIELDS = (
    ("equity", 1e-4),
    ("ret", 1e-9),
    ("bench_ret", 1e-3),
    ("n_positions", 0),
    ("entries_today", 0),
    ("exits_today", 0),
    ("held", None),
    ("entered", None),
    ("exited", None),
)


def _field_drifted(old, new, tol):
    if tol is None:
        return (old or "") != (new or "")
    try:
        return abs(float(old) - float(new)) > float(tol)
    except (TypeError, ValueError):
        return (old or "") != (new or "")


PANEL_LOG_COLUMNS = ("run_utc", "panel_sha", "appended", "drift_seen")


def panel_log_for(ledger_path):
    return os.path.join(os.path.dirname(os.path.abspath(ledger_path)),
                        "paper_swing_panels.csv")


def write_panel_provenance(ledger_path, panel_sha, added, drift, when=None):
    """Append one row per run: which panel produced which sessions.

    Small, tracked, and beside the ledger rather than inside it. It answers the
    question the 2026-09-01 drift could not be asked: WHICH DATA produced this
    row. Written every run, including clean ones -- provenance that only appears
    when something goes wrong tells you nothing about the run before it.
    """
    if not added and not drift:
        return ""
    when = when or dt.datetime.now(dt.timezone.utc)
    path = panel_log_for(ledger_path)
    row = {"run_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "panel_sha": panel_sha or "",
           "appended": "|".join(r["date"] for r in added),
           "drift_seen": "|".join(sorted({d["date"] for d in drift}))}
    new = not os.path.exists(path)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(PANEL_LOG_COLUMNS),
                       lineterminator="\n", extrasaction="ignore")
    if new:
        w.writeheader()
    w.writerow(row)
    with io.open(path, "a", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    return path


def freeze_panel(panel, base_dir=None):
    """Freeze this run's panel, rotate the prior one aside, return the SHA.

    A drift asks what CHANGED, and the current panel alone cannot answer that --
    which is why the prior run's panel is kept rather than overwritten. Two
    panels is the steady-state cost; preserve_panels() makes a dated copy when a
    drift actually fires, because rotation alone loses the evidence two runs
    later.

    The directories are named `frozen_panel_*` deliberately: .gitignore already
    carries `reports/frozen_panel_*/*.csv` ignored with `manifest.json` tracked,
    so the SHA contract syncs between machines and the price data stays a local
    cache. That rule was written for the 126MB 20-year panel and applies here
    unchanged.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(LEDGER))
    cur = os.path.join(base_dir, PANEL_DIR_CURRENT)
    prev = os.path.join(base_dir, PANEL_DIR_PREVIOUS)
    if os.path.isdir(cur):
        shutil.rmtree(prev, ignore_errors=True)
        try:
            os.replace(cur, prev)
        except OSError:                      # cross-device, or a stubborn prev
            shutil.move(cur, prev)
    panel_freeze.freeze(panel["opens"], panel["closes"], panel["volumes"],
                        panel["irx"], cur)
    return panel_freeze.panel_sha(cur)


def preserve_panels(base_dir=None, tag=""):
    """Copy the current and previous panels aside so a drift stays answerable.

    Rotation keeps one run of history; two more runs and the panel that produced
    a drift is gone. This is called only when drift actually fires, so the copies
    accumulate at the rate drift happens rather than daily.

    Returns the directory written, or "" if there was nothing to preserve.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(LEDGER))
    cur = os.path.join(base_dir, PANEL_DIR_CURRENT)
    if not os.path.isdir(cur):
        return ""
    out = os.path.join(base_dir, "frozen_panel_paper_swing_drift_%s" % (tag or "run"))
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    shutil.copytree(cur, os.path.join(out, "after"))
    prev = os.path.join(base_dir, PANEL_DIR_PREVIOUS)
    if os.path.isdir(prev):
        shutil.copytree(prev, os.path.join(out, "before"))
    return out


def merge_rows(existing, computed):
    """Append the sessions the ledger does not carry. Never rewrite one it does.

    Returns (merged, added, drift). `drift` is a list of dicts
    {date, field, recorded, recomputed} for every MATERIAL field whose
    recomputed value disagrees with what was recorded -- reported, not
    corrected. A forward record that restates its own past cannot be graded
    against a bar set before it started, so a data revision is news, not a
    repair job. What the news has to be is VISIBLE (see DRIFT_FIELDS) and
    DURABLE (see write_drift_log): the caller records it and exits non-zero.
    """
    have = {r["date"]: r for r in existing}
    added, drift = [], []
    for r in computed:
        old = have.get(r["date"])
        if old is None:
            added.append(r)
            continue
        for field, tol in DRIFT_FIELDS:
            if field not in old:                 # a row from an older schema
                continue
            if _field_drifted(old.get(field), r.get(field), tol):
                drift.append({"date": r["date"], "field": field,
                              "recorded": old.get(field),
                              "recomputed": r.get(field)})

    # Stamp the seam onto the rows being ADDED. The drift loop above only ever
    # looked at rows the ledger already had, which is how 2026-08-31 was appended
    # carrying a return measured against an 08-28 equity this ledger does not
    # contain. The append is still unconditional -- see update() for why refusing
    # would truncate the registered window -- but it is no longer silent.
    seam = "|".join(sorted({d["date"] for d in drift}))
    for r in added:
        r["drift_seen"] = seam

    merged = sorted(existing + added, key=lambda r: r["date"])
    return merged, added, drift


def render_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(COLUMNS), lineterminator="\n",
                       extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def read_drift_log(path=DRIFT_LOG):
    if not os.path.exists(path):
        return []
    with io.open(path, "r", encoding="utf-8", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def write_drift_log(drift, path=DRIFT_LOG, when=None, existing=None):
    """Append drift events to their own append-only, atomic log.

    WHY A FILE AND NOT A PRINT. This rail is run by a Scheduled Task
    (run_paper_swing.cmd) whose console output goes to a log nobody reads; the
    2027 grade is computed twelve months later by a script that never sees it.
    Without this file the graded volatility and beta can be a concatenation of
    returns from two different portfolios with nothing in reports/ saying so.
    grade_paper_swing reads this log and states the ledger's provenance on the
    grade artifact itself.

    Returns the rows actually appended. Re-observing the same drift on the next
    run is not news, so identical (date, field, recorded, recomputed) tuples are
    written once.
    """
    if not drift:
        return []
    when = when or dt.datetime.now(dt.timezone.utc)
    prior = read_drift_log(path) if existing is None else list(existing)
    seen = {(r.get("date"), r.get("field"), r.get("recorded"), r.get("recomputed"))
            for r in prior}
    stamp = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    fresh = []
    for ev in drift:
        key = (ev["date"], ev["field"],
               "" if ev["recorded"] is None else str(ev["recorded"]),
               "" if ev["recomputed"] is None else str(ev["recomputed"]))
        if key in seen:
            continue
        seen.add(key)
        fresh.append({"detected_utc": stamp, "date": key[0], "field": key[1],
                      "recorded": key[2], "recomputed": key[3]})
    if not fresh:
        return []
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(DRIFT_COLUMNS), lineterminator="\n",
                       extrasaction="ignore")
    w.writeheader()
    for r in prior + fresh:
        w.writerow(r)
    # `path` is derived from --ledger (update() builds it from that directory)
    # and can also be passed straight in as drift_path=, so it is caller-supplied
    # by two routes and gets the same guard as the ledger itself.
    _refuse_protected_path(path, allow=("paper_swing_drift.csv",))
    exit_lib.atomic_write_text(path, buf.getvalue())
    return fresh


class ProtectedPathRefused(RuntimeError):
    """A write was aimed at live state or at another rail's registered artifact.

    Deliberately NOT placer_lib.LivePathRefused. The ledger path must not import
    placer_lib -- see _placer() -- so it raises its own type; the NAMES and the
    normalization both come from exit_lib, which is where they have one
    definition.
    """


def _refuse_protected_path(path, allow=()):
    """Raise ProtectedPathRefused unless `path` is safe for this module to write.

    THE LEDGER PATH DOES NOT IMPORT placer_lib, on purpose (see _placer): an
    ImportError in the scaffolding must not stop a scheduled session being
    recorded. So the check goes through exit_lib, which this module already
    imports unconditionally, rather than through placer_lib's copy of it.

    `allow` names the caller's OWN file. write_ledger is the one legitimate
    writer of paper_swing_ledger.csv and must be able to write it; what it must
    refuse is every OTHER protected name, which is what an operator typing
    `--ledger reports/placer_positions.json` or `--ledger config.json` supplies.
    Before 2026-08-31 --ledger had no guard at all: the plain, un-obfuscated
    filename was enough, and write_ledger([], "config.json") replaced the single
    source of truth for limits, floors and stops with a CSV header.
    """
    blocked = ((set(exit_lib.LIVE_STATE_FILENAMES)
                | set(exit_lib.PROTECTED_ARTIFACT_FILENAMES))
               - {str(a) for a in allow})
    reason = exit_lib.check_write_path(path, blocked_names=blocked)
    if reason is not None:
        raise ProtectedPathRefused("paper_swing %s" % reason)
    return path


def write_ledger(rows, path=LEDGER):
    """Atomic, always, and refused if aimed at anything but a ledger.

    exit_lib.atomic_write_text writes a sibling temp file and os.replace()s it
    in, so a failure leaves the ledger byte-identical. io.open(path, "w")
    TRUNCATES BEFORE IT VALIDATES ITS ARGUMENTS -- that is how a 1,531-line plan
    file in this repo was destroyed on 2026-08-25 -- and it is never called on
    this path.

    Atomicity is not authorization, though, and that distinction is what was
    missing: an atomic write to the wrong file destroys it just as completely.
    `path` arrives from --ledger, an operator-supplied argument, so it is
    checked before the write the same way --proposal is.
    """
    _refuse_protected_path(path, allow=("paper_swing_ledger.csv",))
    exit_lib.atomic_write_text(path, render_csv(rows))


# --------------------------------------------------------------------------
# one update
# --------------------------------------------------------------------------

def update(panel, path=LEDGER, inception=INCEPTION, when=None, dry_run=False,
           allow_partial=False, drift_path=None, panel_sha="", **kw):
    """One update. Appends new sessions; records drift durably beside them.

    DRIFT DOES NOT BLOCK THE APPEND, and that is a decision rather than an
    oversight. yfinance downloads with auto_adjust=True (swing_lab.py:58), so a
    dividend on any held name retroactively moves past closes and drift is not
    hypothetical over a 12-month run. A rail that refuses to record after the
    first such event truncates its own registered window, and a truncated window
    breaches the entries_12mo floor for a data-vendor reason indistinguishable
    in the output from the sleeve genuinely ceasing to trade -- the exact
    confusion grade_paper_swing's completeness gate exists to prevent. So the
    forward record continues, the seam is written to reports/paper_swing_drift.csv,
    and main() exits RC_DRIFT so the operator and the scheduler both see it.
    """
    if drift_path is None:
        drift_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                  os.path.basename(DRIFT_LOG))
    rows, tail, journal = compute(panel, inception=inception, when=when,
                                  allow_partial=allow_partial, **kw)
    for r in rows:
        r.setdefault("panel_sha", panel_sha or "")
    existing = read_ledger(path)
    merged, added, drift = merge_rows(existing, rows)
    wrote = False
    if added and not dry_run:
        write_ledger(merged, path)
        wrote = True
    # THE SEAM, RECORDED WHERE IT WILL BE READ. `drift` above covers rows the
    # ledger already had. These cover the rows being ADDED on the same panel --
    # the case that put a 2026-08-31 row in this ledger whose return was measured
    # against an 08-28 equity the ledger does not contain. grade_paper_swing's
    # drift_note() counts events by session date, so a spliced row now says so on
    # the 2027 grade artifact instead of looking ordinary.
    seams = [{"date": r["date"], "field": "appended_on_drifted_panel",
              "recorded": "", "recomputed": r.get("drift_seen", "")}
             for r in added if r.get("drift_seen")]
    logged = ([] if dry_run
              else write_drift_log(drift + seams, drift_path, when=None))
    if not dry_run:
        write_panel_provenance(path, panel_sha, added, drift)
    return dict(rows=rows, added=added, drift=drift, merged=merged,
                tail=tail, journal=journal, wrote=wrote, path=path,
                existing_n=len(existing), drift_path=drift_path,
                drift_logged=logged)


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

def report(res, when=None):
    when = when or now_et()
    out = []
    out.append("paper swing rail -- cell %s, $%.0f nominal, %d slots, %.1fbp round trip"
               % (CELL, SLEEVE, MAX_POSITIONS, COST_BPS))
    out.append("as of %s ET   inception %s" % (when.strftime("%Y-%m-%d %H:%M"), INCEPTION))
    out.append("")
    if res["drift"]:
        dates = sorted({e["date"] for e in res["drift"]})
        fields = sorted({e["field"] for e in res["drift"]})
        out.append("[!] DRIFT: %d field(s) across %d recorded session(s) no longer match a"
                   % (len(res["drift"]), len(dates)))
        out.append("    recompute. NOT rewritten; a forward record that restates its own")
        out.append("    past cannot be graded. Fields affected: %s" % ", ".join(fields))
        for e in res["drift"][:5]:
            out.append("      %s %-13s recorded %s, recomputes %s"
                       % (e["date"], e["field"], e["recorded"], e["recomputed"]))
        if len(res["drift"]) > 5:
            out.append("      ... and %d more" % (len(res["drift"]) - 5))
        out.append("    THE LEDGER IS NOW A SPLICE of more than one engine execution.")
        out.append("    Recorded in %s" % res.get("drift_path"))
        out.append("    (%d new event(s) logged); this run exits %d."
                   % (len(res.get("drift_logged") or []), RC_DRIFT))
    if res["added"]:
        verb = "would append" if not res["wrote"] else "appended"
        out.append("%s %d session(s): %s"
                   % (verb, len(res["added"]),
                      ", ".join(r["date"] for r in res["added"][:8])
                      + (" ..." if len(res["added"]) > 8 else "")))
    else:
        out.append("no new complete sessions; ledger already current "
                   "(%d rows)" % res["existing_n"])
    out.append("ledger: %s (%d rows)" % (res["path"], len(res["merged"])))
    out.append("")

    if res["merged"]:
        last = res["merged"][-1]
        out.append("last recorded session %s: equity $%.2f, %s position(s) %s"
                   % (last["date"], float(last["equity"]), last["n_positions"],
                      last["held"] or "(none)"))
        eq0, eqN = SLEEVE, float(last["equity"])
        n_ent = sum(int(r["entries_today"]) for r in res["merged"])
        n_ext = sum(int(r["exits_today"]) for r in res["merged"])
        out.append("since inception: %+.2f%% over %d session(s), %d entries, %d exits"
                   % (100.0 * (eqN / eq0 - 1.0), len(res["merged"]), n_ent, n_ext))
    out.append("")

    tail = res["tail"]
    out.append("PAPER ORDERS FOR THE NEXT OPEN -- INFORMATION ONLY.")
    out.append("  Fake money. Nothing is staged, nothing is placed, and this rail")
    out.append("  never writes orders_planned.json or paper_trades.csv.")
    q_in = tail.get("queued_entries_next_open") or []
    q_out = tail.get("queued_exits_next_open") or []
    if not tail.get("final"):
        out.append("  (queue read off a session that has not settled yet -- it can still move)")
    out.append("  paper BUY : %s" % (", ".join(q_in) if q_in else "(none)"))
    out.append("  paper SELL: %s" % (", ".join(q_out) if q_out else "(none)"))
    return "\n".join(out)


# --------------------------------------------------------------------------
# the PROPOSAL path -- the SAME signal, a DIFFERENT BOOK
# --------------------------------------------------------------------------
#
# Everything below reads `tail`, which is the LAST RECORD OF THE SAME JOURNAL
# the ledger rows came from. There is no second engine run, no second signal
# implementation and no second Donchian window -- that is the whole design rule
# at the top of this file, applied to the second consumer.
#
# What is NOT shared is the money. The ledger's share counts belong to a $2,000
# make-believe sleeve; the proposal's belong to the real account in
# reports/broker_snapshot.json. Only the TICKER LIST and the PRICES cross the
# line, and prices are the one thing that is genuinely the same in both books.

PROPOSAL_PATH = os.path.join(REPORTS, "placer_proposal.json")

# Where the proposal gates read their INPUTS: the broker snapshot, the halt
# file, the rail's provenance record. None means "placer_lib's own defaults".
# A test points these at a temp directory. They are inputs, never outputs, and
# none of them is a route to placer_lib.submit_order -- there is no such route
# from this file, by construction and by an AST test.
PROPOSAL_PATHS = None


def _placer():
    """placer_lib, imported LAZILY, for two reasons that are both load-bearing.

    1. THE IMPORT IS CIRCULAR. placer_lib does
       `from paper_swing import RESTRICTED_DENYLIST, deny_restricted` -- deliberately,
       so the restricted list has exactly one definition. Under
       `python paper_swing.py` this module is `__main__`, so placer_lib's import
       of `paper_swing` would execute this file a SECOND time as a separate
       module object, giving every constant here two copies. Importing inside
       the one function that needs it means the cycle never forms.

    2. A BROKEN placer_lib MUST NOT TAKE THE PAPER RAIL DOWN. This rail is
       scheduled (PaperSwingRail, weekdays 08:30) and its ledger is a registered
       12-month forward record; the proposal is scaffolding beside it. Nothing
       on the ledger path calls this function, so an ImportError here cannot
       stop a session from being recorded.
    """
    import placer_lib
    return placer_lib


def _last_price(panel, ticker):
    """Last known close for `ticker` in the panel, or None.

    An ESTIMATE for the ticket, and named as one. The proposal is not an order;
    the price it carries is the last settled close the signal itself saw, which
    is the only price this process has. It is not a quote.
    """
    closes = panel["closes"]
    if ticker not in closes.columns:
        return None
    s = closes[ticker].dropna()
    if not len(s):
        return None
    px = float(s.iloc[-1])
    return px if px > 0 else None


def build_proposal(tail, panel, when=None, paths=None, account=None,
                   max_positions=MAX_POSITIONS):
    """Turn the signal's queued orders into a gated PROPOSAL for the REAL book.

    Returns a dict. Writes nothing, places nothing, and cannot: every path out
    of this function is either a ticket dict or a refusal string.

    REFUSAL IS THE EXPECTED OUTCOME TODAY, and the artifact says WHICH refusal
    rather than hiding it behind a settlement-shaped label. TWO are live and
    they are fixed by different people:

      snapshot     the file is stale (or missing, or unparseable). MEASURED on
                   the real file: load_snapshot refuses on age, so the
                   settlement gate BEHIND it has never executed on the real
                   path. Transient; a sync clears it and the next gate fires.
      settlement   reports/broker_snapshot.json records total `cash` and says
                   NOTHING about settlement, so placer_lib.settled_cash raises
                   SnapshotUnusable -- correctly. This is a CASH account:
                   proceeds settle T+1, and "assume it is all settled" is the
                   assumption that trips a Good Faith Violation and restricts
                   the account for 90 days. Permanent until the MCP-side writer
                   records unsettled proceeds. There is no default, no fallback
                   to `cash`, and no flag that supplies one.

    `blocking_gate` in the returned doc names the one that fired. It was a
    single field called settled_cash_refusal until 2026-08-31, holding whichever
    text came last, and the live artifact was reporting a STALENESS failure
    under the settlement name -- sending the operator to run a sync that would
    not have unblocked anything.

    Gate order, and why:
      1. kill switch     -- overrides everything, including a signal that fired
      2. restricted list -- both sides, any size, before any sizing
      3. snapshot        -- BOTH sides. A sell needs it to confirm the shares
                            exist; a buy needs it to size. SnapshotUnusable was
                            downgraded to a doc field and only the buy path read
                            it, so a sell was proposed with "snapshot: UNUSABLE"
                            printed two lines above the ticket.
      4. provenance      -- a sell of something the rail did not open is invisible
      5. broker position -- ...and a sell of something the BROKER does not report
                            is a rejected order or, in a cash account, a short.
                            Provenance says what the rail INTENDED; nothing
                            reconciles it against reality.
      6. settled cash    -- a buy funded from unsettled proceeds is a GFV, and
                            the balance is tracked as a RUNNING one across the
                            whole run: N individually-fundable tickets could
                            otherwise collectively overdraw.
      7. check_ticket    -- placer_lib re-runs all of the above on the built
                            ticket
    Step 7 is not redundant: it is the gate an order would actually pass
    through, and running it here means the loop above cannot quietly disagree
    with it.
    """
    pl = _placer()
    paths = dict(paths if paths is not None else (PROPOSAL_PATHS or {}))
    snap_path = paths.get("snapshot", pl.SNAPSHOT_PATH)
    kill_path = paths.get("kill", pl.KILL_SWITCH_PATH)
    prov_path = paths.get("positions", pl.POSITIONS_PATH)
    account = account or pl.ACCOUNT
    when = when or now_et()
    tail = tail or {}

    buys = [str(t) for t in (tail.get("queued_entries_next_open") or [])]
    sells = [str(t) for t in (tail.get("queued_exits_next_open") or [])]
    sig_date = tail.get("date")

    doc = {
        "as_of_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of_et": when.strftime("%Y-%m-%d %H:%M"),
        "rail": "paper_swing / %s" % CELL,
        "account": account,
        "book": ("REAL account %s from reports/broker_snapshot.json. NOT the "
                 "$%.0f paper sleeve -- the ledger and this file are two "
                 "different books and no share count crosses between them."
                 % (account, SLEEVE)),
        "signal_date": (pd.Timestamp(sig_date).strftime("%Y-%m-%d")
                        if sig_date is not None else None),
        "signal_session_final": bool(tail.get("final")),
        "signal_buy": buys,
        "signal_sell": sells,
        "status": None,
        "tickets": [],
        "refusals": [],
        "_note": ("PROPOSALS ONLY. Nothing here has been placed, staged or "
                  "submitted, and this rail cannot place it: "
                  "placer_lib.submit_order raises by construction and is not "
                  "called from paper_swing.py. A human places every "
                  "trade."),
    }

    def refuse(gate, reason, ticker=None):
        doc["refusals"].append({"ticker": ticker, "gate": gate,
                                "reason": str(reason)})

    # ---- 1. the halt file overrides everything ------------------------------
    ks = pl.kill_switch(kill_path)
    doc["kill_switch"] = ks.reason
    if ks.engaged:
        doc["status"] = "HALTED"
        refuse("kill_switch", ks.reason)
        return doc

    # ---- the snapshot, and the cash that may actually fund a buy ------------
    #
    # TWO REFUSALS, TWO FIELDS, TWO OWNERS. They were collapsed into one key
    # until 2026-08-31 and the artifact then attributed a STALENESS failure to a
    # field named settled_cash_refusal. That is not cosmetic: the two are fixed
    # by different people and the wrong one trains the wrong response.
    #
    #   snapshot_refusal        the file is missing, unparseable or STALE.
    #                           Transient. Fixed by running the sync.
    #   settled_cash_refusal    the file records total `cash` and says NOTHING
    #                           about what is settled. PERMANENT until the
    #                           MCP-side writer records unsettled proceeds, and
    #                           it SURVIVES a fresh sync.
    #
    # On the real file today the first fires and the second has therefore never
    # executed -- load_snapshot refuses on age before settled_cash is reached.
    # An operator reading "settled_cash_refusal: broker snapshot is stale"
    # concludes a sync unblocks the rail. It does not; it swaps which gate
    # fires. So the artifact now names the blocking gate outright.
    snapshot, settled, settled_why, snap_why = None, None, None, None
    try:
        snapshot = pl.load_snapshot(snap_path, account=account)
        doc["snapshot"] = {"usable": True, "as_of": snapshot.get("as_of")}
    except pl.SnapshotUnusable as exc:
        snap_why = str(exc)
        doc["snapshot"] = {"usable": False, "reason": snap_why}
    if snapshot is not None:
        try:
            settled = pl.settled_cash(snapshot, account=account)
        except pl.SnapshotUnusable as exc:
            settled_why = str(exc)
    doc["settled_cash"] = settled
    doc["snapshot_refusal"] = snap_why
    doc["settled_cash_refusal"] = settled_why
    if snap_why is not None:
        doc["blocking_gate"] = "snapshot"
        doc["blocking_reason"] = snap_why
        doc["blocking_owner"] = ("TRANSIENT -- run the broker sync. Note this "
                                 "does NOT reach the settlement gate, which is "
                                 "still unexercised behind it.")
    elif settled_why is not None:
        doc["blocking_gate"] = "settlement"
        doc["blocking_reason"] = settled_why
        doc["blocking_owner"] = ("PERMANENT until the MCP-side snapshot writer "
                                 "records unsettled proceeds. A fresh sync does "
                                 "not clear it.")
    else:
        doc["blocking_gate"] = None
        doc["blocking_reason"] = None
        doc["blocking_owner"] = None

    # ---- provenance: what the RAIL opened, and nothing else -----------------
    provenance, prov_why = None, None
    try:
        provenance = pl.load_provenance(prov_path)
    except pl.ProvenanceUnusable as exc:
        prov_why = str(exc)
    doc["provenance"] = {"usable": provenance is not None,
                         "n_positions": len(provenance or {}),
                         "reason": prov_why}

    # ---- 2. sells ------------------------------------------------------------
    for t in sells:
        blocked, why = pl.restricted_blocked(t, "sell")
        if blocked:
            refuse("restricted_denylist", why, t)
            continue
        # THE SELL PATH REFUSES ON AN UNUSABLE SNAPSHOT, and until 2026-08-31 it
        # did not. SnapshotUnusable was caught above and downgraded to a doc
        # field, and only the BUY path consulted it; a sell then walked every
        # remaining gate and emitted a live ticket with the printed block
        # reading "snapshot: UNUSABLE" and "settled cash: UNKNOWABLE" two lines
        # above "PROPOSED (not placed): SELL 7 sh AAA". Zero refusals recorded.
        # The one artifact an operator would act on said PROPOSED at the exact
        # moment the rail had admitted it could not trust the broker state.
        #
        # Provenance is not a substitute. It records what the rail INTENDED to
        # open; nothing reconciles it against the broker, so a manual sale or a
        # partial fill leaves it asserting shares that are not there.
        if snapshot is None:
            refuse("snapshot", ("cannot confirm %s against the broker: %s. A "
                                "sell is not proposed on provenance alone."
                                % (t, snap_why)), t)
            continue
        if provenance is None:
            refuse("provenance", prov_why, t)
            continue
        ok, why = pl.can_propose_sell(t, provenance)
        if not ok:
            refuse("provenance", why, t)
            continue
        held = float((provenance.get(t.upper()) or {}).get("shares", 0.0))
        # And the size comes from provenance, so it is reconciled against the
        # broker BEFORE a ticket is built rather than only inside check_ticket.
        ok, why = pl.can_sell_against_broker(t, snapshot, held, account=account)
        if not ok:
            refuse("broker_position", why, t)
            continue
        px = _last_price(panel, t)
        if px is None:
            refuse("price", "no usable close for %s in the panel" % t, t)
            continue
        ticket = pl.build_ticket(
            t, "sell", held, "market", px,
            # NOT tagged with the module-level PREREG constant, which still
            # names paper_swing_fidelity_2027 -- the registration SUPERSEDED
            # the day it was written. The live bar is ...2027r, and a
            # proposal reason is not the place to cite a spent registration
            # at all: this rail is a fidelity check, not a grade of the
            # trade being proposed.
            reason="%s exit signal on the paper_swing forward rail, session %s"
                   % (CELL, doc["signal_date"]),
            account=account)
        ok, reasons = pl.check_ticket(ticket, snapshot, provenance,
                                      kill_path=kill_path)
        if not ok:
            refuse("check_ticket", "; ".join(reasons), t)
            continue
        ticket["gate_notes"] = reasons
        doc["tickets"].append(ticket)

    # ---- 3. buys -------------------------------------------------------------
    #
    # ONE RUNNING BALANCE ACROSS THE WHOLE RUN. Each buy used to be sized
    # settled/max_positions and then checked INDEPENDENTLY against the FULL
    # settled balance, so N tickets that were each individually fundable could
    # collectively overdraw: settled=1000 with four queued names and
    # max_positions=1 produced four tickets of 1000.00 each, 4000.00 against
    # 1000.00 of settled cash, all four passing check_ticket. At the shipped
    # MAX_POSITIONS=4 the total happens to land at or under settled -- but only
    # because the same constant is reused as swing_lib's `free` cap, and that
    # cap counts the PAPER sleeve's positions, which this design explicitly
    # decouples from the real book. A real book already holding three rail
    # positions while the paper sleeve is flat got four more tickets against the
    # whole balance. Prevention by a coincidence of two constants in two
    # decoupled books is not prevention; a running balance is.
    committed = 0.0
    for t in buys:
        blocked, why = pl.restricted_blocked(t, "buy")
        if blocked:
            refuse("restricted_denylist", why, t)
            continue
        if settled is None:
            refuse(doc["blocking_gate"] or "settled_cash",
                   settled_why if settled_why is not None else snap_why, t)
            continue
        px = _last_price(panel, t)
        if px is None:
            refuse("price", "no usable close for %s in the panel" % t, t)
            continue
        # ONE SLOT OF SETTLED CASH, whole shares. This is a placeholder sizing
        # rule and is labelled one: the real book's sizing lives in config.json,
        # which this module does not read and must not. It has never executed --
        # `settled` is None on every real run -- and it must be replaced by the
        # live sizing rule before a proposal from this path could ever be acted
        # on. It is written as division rather than left blank so the refusal
        # above is provably the thing standing in the way, not a missing branch.
        #
        # A slot is capped by what is LEFT, not by the opening balance. The
        # min() is what makes the last ticket in a run refuse instead of being
        # the fourth one to spend the same dollars.
        remaining = settled - committed
        slot = min(settled / float(max_positions), remaining)
        shares = float(int(slot / px)) if slot > 0 else 0.0
        if shares < 1.0:
            refuse("sizing", "one slot of %.2f settled cash (%.2f still "
                             "uncommitted after %d earlier ticket(s) this run) "
                             "does not buy a whole share of %s at %.2f"
                             % (settled / float(max_positions), remaining,
                                len(doc["tickets"]), t, px), t)
            continue
        ticket = pl.build_ticket(
            t, "buy", shares, "market", px,
            reason="%s entry signal on the paper_swing forward rail, session %s"
                   % (CELL, doc["signal_date"]),
            account=account)
        # `buffer=committed` is what makes check_ticket's funding gate
        # CUMULATIVE: can_fund tests `notional + buffer <= settled`, so every
        # ticket is checked against the balance net of the ones already
        # proposed on this run. Without it each ticket was checked against the
        # full balance and N of them could overdraw -- the Good Faith Violation
        # this whole layer exists to prevent.
        ok, why = pl.can_fund(ticket, snapshot, account=account,
                              buffer=committed)
        if not ok:
            refuse("cumulative_funding", why, t)
            continue
        ok, reasons = pl.check_ticket(ticket, snapshot, provenance,
                                      kill_path=kill_path)
        if not ok:
            refuse("check_ticket", "; ".join(reasons), t)
            continue
        committed += float(ticket["est_notional"])
        ticket["gate_notes"] = reasons + [
            "cumulative: %.2f of %.2f settled cash committed by this run"
            % (committed, settled)]
        doc["tickets"].append(ticket)

    if not buys and not sells:
        doc["status"] = "NO SIGNAL"
    elif doc["tickets"]:
        doc["status"] = "PROPOSED"
    else:
        doc["status"] = "REFUSED"
    return doc


def write_proposal(doc, path=None):
    """Atomic, utf-8, and refused if aimed at live state OR a registered artifact.

    _refuse_live_path is placer_lib's, checked on the basename, normalized for
    all three Windows path-equivalence rules -- NTFS resolves Config.json,
    config.json, "config.json." and "config.json " to the SAME FILE, and the
    first of those was the whole distance between the scaffolding and the live
    book when the placer audit reproduced it. The other two were still open
    until 2026-08-31 and clobbered decoy copies of all six live-state files.

    `extra` is the second half, and it is what makes the docstring above true
    for THIS caller. `path` comes from --proposal, which is arbitrary operator
    input; the default block covers the live book but not the rail's own
    registered artifacts, so `--proposal reports/paper_swing_ledger.csv`
    atomically replaced the 12-month forward record -- graded 2027-08-27,
    append-only, never restated, no backup after os.replace -- with a five-line
    JSON document, and still exited 0. Reproduced end to end before this line
    existed.
    """
    path = path or PROPOSAL_PATH
    pl = _placer()
    pl._refuse_live_path(path, extra=pl.PROTECTED_ARTIFACT_FILENAMES)
    exit_lib.atomic_write_text(path, json.dumps(doc, indent=2) + "\n")
    return path


def report_proposal(doc, written=None):
    """The printed block. ASCII only, and labelled so it cannot be misread as
    the paper queue above it or as a staged order."""
    out = []
    out.append("PLACER PROPOSAL -- REAL BOOK, GATED. NOTHING IS PLACED.")
    out.append("  A separate book from the paper ledger above: that sleeve is")
    out.append("  $%.0f of fake money; this is account %s. A human places every"
               % (SLEEVE, doc.get("account")))
    out.append("  trade -- placer_lib.submit_order raises and is never called.")
    out.append("  status: %s" % doc.get("status"))
    out.append("  signal %s  buy %s  sell %s"
               % (doc.get("signal_date"),
                  ", ".join(doc.get("signal_buy") or []) or "(none)",
                  ", ".join(doc.get("signal_sell") or []) or "(none)"))
    if doc.get("kill_switch"):
        out.append("  kill switch: %s" % doc["kill_switch"])
    snap = doc.get("snapshot") or {}
    out.append("  snapshot: %s" % ("as of %s" % snap.get("as_of") if snap.get("usable")
                                   else "UNUSABLE"))
    settled = doc.get("settled_cash")
    out.append("  settled cash: %s"
               % ("%.2f" % settled if settled is not None else "UNKNOWABLE"))
    # THE REASON, EVERY RUN, EVEN ON A DAY WITH NO SIGNAL. A day with nothing to
    # propose still has to say why it could not have proposed anything, or the
    # standing refusal only becomes visible on the day the signal fires -- which
    # is the day nobody wants to be reading it for the first time.
    # NAMED BY GATE. "why:" alone reported a staleness failure under a
    # settlement-shaped heading and sent the operator to run a sync that would
    # not have unblocked anything.
    if doc.get("blocking_gate"):
        out.append("    blocked at the %s gate: %s"
                   % (doc["blocking_gate"], doc.get("blocking_reason")))
        if doc.get("blocking_owner"):
            out.append("    %s" % doc["blocking_owner"])
    prov = doc.get("provenance") or {}
    if not prov.get("usable"):
        out.append("  provenance: UNUSABLE -- no sell can be proposed")
        out.append("    why: %s" % prov.get("reason"))
    for t in doc.get("tickets") or []:
        out.append("  PROPOSED (not placed): %s %g sh %s ~%.2f, est notional %.2f"
                   % (t["side"].upper(), t["shares"], t["ticker"],
                      t["est_price"], t["est_notional"]))
    for r in doc.get("refusals") or []:
        who = r.get("ticker") or "(all)"
        out.append("  REFUSED %-6s [%s] %s" % (who, r.get("gate"), r.get("reason")))
    if not (doc.get("tickets") or doc.get("refusals")):
        out.append("  no queued orders on this session -- nothing to propose.")
    out.append("  artifact: %s" % (written or "(not written -- dry run)"))
    return "\n".join(out)


def run_proposal(tail, panel, when=None, path=None, paths=None, dry_run=False):
    """Build, write and render the proposal. Returns (doc, text).

    CATCHES EVERYTHING, DELIBERATELY. This rail is scheduled and its ledger is a
    registered forward record; the proposal is scaffolding bolted beside it. A
    defect in the scaffolding must not stop a session being recorded, and must
    not change the exit code the scheduler reads -- 0 clean, RC_DRIFT on drift,
    both decided by the LEDGER alone in main(). A failure here is loud in the
    printed block and in the log, which is where an operator can act on it; the
    exit code is not a second, worse channel for the same news.
    """
    try:
        doc = build_proposal(tail, panel, when=when, paths=paths)
        written = None if dry_run else write_proposal(doc, path)
        return doc, report_proposal(doc, written)
    except Exception as exc:                    # deliberately broad -- see above
        note = _mark_proposal_failed(exc, path, dry_run)
        return None, ("PLACER PROPOSAL -- PATH FAILED (%s: %s)\n"
                      "  No proposal was produced and NOTHING was placed. The "
                      "paper ledger above is unaffected:\n"
                      "  it is written before this runs and does not depend on "
                      "it. Exit code unchanged.\n"
                      "  %s"
                      % (type(exc).__name__, exc, note))


def _mark_proposal_failed(exc, path, dry_run):
    """Replace the artifact with a FAILED document. Returns a one-line note.

    THE ARTIFACT IS THE DURABLE CHANNEL AND IT WAS LYING ON FAILURE. run_proposal
    catches everything by design -- a defect in the scaffolding must not stop a
    session being recorded or change the exit code -- but the broad catch left
    the PREVIOUS run's file on disk untouched. Reproduced: run 1 wrote
    status=PROPOSED; run 2 raised and printed "PATH FAILED"; the file was
    byte-identical to run 1 and still read status=PROPOSED with run 1's
    as_of_et stamp.

    The console is not a substitute. It goes to an append-only log this repo's
    own history says nobody reads a year later; the JSON is what gets read. A
    failed run that leaves yesterday's PROPOSED ticket standing is this repo's
    documented silent-success failure (0x800710E0) in a new hat.

    THIS FUNCTION CANNOT RAISE. It is called from inside an except block on the
    scaffolding path; a failure here would escape run_proposal's contract and
    reach main(), which is the one thing that path must never do. A refused
    path (--proposal aimed at live state) lands here too, and the correct
    behaviour is to leave that file alone and say so.
    """
    if dry_run:
        return "dry run: no artifact written, and none was overwritten."
    target = path or PROPOSAL_PATH
    doc = {
        "as_of_utc": dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "status": "FAILED",
        "tickets": [],
        "refusals": [],
        "error": "%s: %s" % (type(exc).__name__, exc),
        "_note": ("The proposal path raised before it could produce a document. "
                  "NOTHING was proposed and nothing was placed. This file "
                  "deliberately REPLACES any earlier proposal: a stale "
                  "status=PROPOSED left standing by a failed run is a ticket "
                  "nobody decided to make. The paper ledger is unaffected -- it "
                  "is written first and does not depend on this path."),
    }
    try:
        write_proposal(doc, target)
        return "artifact replaced with status=FAILED: %s" % target
    except Exception as exc2:
        return ("could not record the failure to %s (%s: %s) -- any earlier "
                "proposal artifact there is STALE and must not be acted on."
                % (target, type(exc2).__name__, exc2))


def main(argv=None):
    ap = argparse.ArgumentParser(description="forward paper rail for DC_n100")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute and print; write nothing")
    ap.add_argument("--allow-partial", action="store_true",
                    help="record today's unsettled bar too (testing only)")
    ap.add_argument("--ledger", default=LEDGER)
    ap.add_argument("--proposal", default=None,
                    help="where to write the gated proposal artifact "
                         "(default reports/placer_proposal.json)")
    ap.add_argument("--no-proposal", action="store_true",
                    help="paper ledger only; skip the proposal path entirely")
    a = ap.parse_args(argv)

    when = now_et()
    panel = load_panel()
    # Freeze BEFORE computing, so the sha stamped on the rows is the sha of the
    # data they were actually computed from and not of a second download.
    panel_sha = ""
    if not a.dry_run:
        try:
            panel_sha = freeze_panel(
                panel, base_dir=os.path.dirname(os.path.abspath(a.ledger)))
            print("panel frozen: %s" % panel_sha[:16])
        except Exception as exc:                 # noqa: BLE001
            # Freezing is provenance, not the record. Losing it must not cost a
            # session -- a missed session breaches the entries floor, which is a
            # far worse outcome than an unstamped row.
            print("panel freeze FAILED (%s: %s) -- rows will carry no sha"
                  % (type(exc).__name__, exc))
    res = update(panel, path=a.ledger, when=when, dry_run=a.dry_run,
                 allow_partial=a.allow_partial, panel_sha=panel_sha)
    if res["drift"] and not a.dry_run:
        kept = preserve_panels(
            base_dir=os.path.dirname(os.path.abspath(a.ledger)),
            tag=str(when.date()))
        if kept:
            print("drift: panels preserved at %s" % kept)
    print("")
    print(report(res, when))

    # The SECOND consumer of the same signal, run AFTER the ledger is written
    # and holding no power over it. It reads res["tail"] -- the last record of
    # the journal the rows came from -- and the real broker snapshot, which is a
    # different book. It cannot raise (run_proposal catches) and it cannot vote
    # on the exit code below.
    if not a.no_proposal:
        _doc, text = run_proposal(res["tail"], panel, when=when,
                                  path=a.proposal, dry_run=a.dry_run)
        print("")
        print(text)

    # Non-zero on drift. The rows were still appended -- see update() -- but a
    # run whose ledger stopped reproducing must not report success to the
    # Scheduled Task that invoked it.
    #
    # A REFUSED PROPOSAL IS NOT DRIFT AND MUST NOT SHOW UP HERE. 0 and
    # RC_DRIFT keep their existing meanings -- the scheduled task's alerting is
    # built on them -- and the refusal is visible in the printed block and the
    # artifact, which is where an operator can read the reason. Overloading the
    # exit code with a second, permanent condition (the snapshot has no
    # settlement data and will not until the MCP writer changes) would make
    # every run look failed and train the operator to ignore the one that is.
    return RC_DRIFT if res["drift"] else 0


if __name__ == "__main__":
    sys.exit(main())
