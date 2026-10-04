#!/usr/bin/env python
"""swing_blend_2026_08 -- are any of the 16 swing cells useful LOW-BETA DIVERSIFIERS?

Registration: reports/prereg/swing_blend_2026_08.json  (READ ONLY -- committed and fixed
before this file existed). Three registered metrics, nothing else is graded:

    best_blend_sharpe_edge      >= 0.05
    best_ir_t_stat              >= 2.0
    spa_p_blend_vs_benchmark    <  0.05

This lab does NOT grade. It writes the metrics; the controller grades them.

WHAT IS BEING TESTED, AND WHY IT IS NOT THE SLATE AGAIN
------------------------------------------------------
swing_slate_2026_08 graded on sharpe_edge -- a STANDALONE comparison, structurally blind
to a sleeve that loses on its own and still improves the portfolio it is blended into.
Here every cell is graded as a 50/50 BLEND with the equal-weight point-in-time S&P 500
benchmark, over the same fixed window the saved matrix covers.

All sixteen cells are graded. The selection was already spent on this data (DC_n100 was
picked from 16), so n_trials stays 16 and no fresh post-hoc pick is made.

THE BLEND IS THE TRADABLE ONE, AND THAT IS THE POINT
----------------------------------------------------
  * CONSTANT SHARES between rebalances. Each sleeve's dollar value compounds at its own
    return and the WEIGHTS DRIFT -- after a strong benchmark year a 50/50 is a 56/44 until
    somebody trades it back.
  * Back to 50/50 on the LAST TRADING DAY OF EACH CALENDAR YEAR, paying 10bp on the
    turnover, the same 10bp round-trip the slate was registered at.

A costless daily-rebalanced constant mix (0.5*cell + 0.5*bench, elementwise) is NOT what is
registered and is not what this builds. simple_vs_policy_2026_08 measured the difference and
it was not zero: the free daily rebalance silently harvests a premium nobody can trade.
test_swing_blend_lab.py proves this construction drifts and pays.

THAT CLAIM IS ABOUT THE OUTER WRAPPER ONLY. READ THE NEXT SECTION.

WHAT THE BENCHMARK LEG ACTUALLY IS, AND WHY THE COMPARISON IS ASYMMETRIC
-----------------------------------------------------------------------
The `equal_weight` column in the saved slate matrix is itself a COSTLESS, DAILY-REBALANCED
equal-weight portfolio over ~500 point-in-time names. swing_lab.benchmark() takes the
cross-sectional MEAN of each day's member returns, which is arithmetically a reset to equal
weights at every close, and it charges nothing -- no expense ratio, no commission, no spread
(swing_lab.py, benchmark(); it has no cost_bps argument at all).

So the very construction this lab rejects as untradable is sitting inside BOTH sides of the
graded comparison: it is 100% of the benchmark series and 50% of every blend. The outer
2-asset wrapper drifts and pays 10bp; the inner ~500-name leg neither drifts nor pays.

THE ASYMMETRY RUNS AGAINST THE BLEND, AND IS MEASURED HERE RATHER THAN ASSUMED. The
disclosures block below reports what best_blend_sharpe_edge becomes when the benchmark is
charged a holding cost. It is a DISCLOSURE, never a substitution: the registered comparison
series is the saved column exactly as it stands, and a spent bar does not get re-graded to
reach a threshold. If the disclosure shows the graded metric would have cleared its bar
under a fairer benchmark, that is reported as a limitation of the test, not as a pass.

WHAT CANNOT BE FIXED FROM THIS FILE. Undoing the benchmark's free daily rebalancing needs
the PER-NAME returns, and the slate saved only the aggregate series. The blend, being half
benchmark, would give back roughly half of whatever the benchmark gives back, so the net
sign is toward a LARGER edge -- but the magnitude is not recoverable from this artifact and
is not claimed. Only a rerun of swing_lab.py against a buy-and-hold benchmark could measure
it, and that registration is spent.

WHAT THE 10bp IS AND IS NOT
---------------------------
It is charged, on real turnover, and the tests prove it. It is also ECONOMICALLY NULL: an
annual rebalance of a 2-asset book turns over so little that the lifetime bill is single- to
low-double-digit basis points, and the Sharpe it costs shows up in the fourth decimal. The
registration says the tradable blend "will come in LOWER" than the costless 0.957 figure and
attributes that to costs. It is almost entirely NOT costs -- it is the cadence and the drift.
The disclosures block reports the split so no reader mistakes 10bp for material friction.

CADENCE IS A FREE PARAMETER AND IT MOVES THE GRADED NUMBER
----------------------------------------------------------
Annual was pre-registered before any of this ran, so annual is what is graded and nothing
here changes that. But the edge is monotone in rebalance frequency -- the signature of
harvesting a rebalancing premium -- and the spread across plausible cadences is several
times the margin by which criterion 1 fails. The disclosures block reports every cadence so
best_blend_sharpe_edge is read as a statement about an ANNUAL schedule, not about the cell.

THE RISK-FREE RATE IS PINNED
----------------------------
Every Sharpe here -- blends and benchmark alike -- is excess of the CONTEMPORANEOUS ^IRX
series via swing_lib.daily_cash_rate, passed through stats_lib.sharpe's risk_free argument.
rf=0 appears in no graded number. simple_vs_policy_2026_08 named no rate and rf=0 vs realised
cash then gave OPPOSITE verdicts on two of three criteria; the registration pins it so that
cannot recur.

THE SAVED MATRIX IS READ, NEVER REGENERATED
-------------------------------------------
reports/swing_slate_2026_08_returns.csv exactly as it stands. That registration is SPENT.
Nothing here re-runs swing_lab.py and nothing re-downloads price data; the only download is
^IRX, which is not part of the slate's artifacts.

Console output is ASCII only; every file write passes encoding="utf-8".
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import stats_lib
import swing_lib

# --------------------------------------------------------------------------------------
# pinned constants -- the registered construction, not knobs
# --------------------------------------------------------------------------------------
NAME = "swing_blend_2026_08"
REPORTS = "reports"
SLATE_RETURNS_CSV = os.path.join(REPORTS, "swing_slate_2026_08_returns.csv")
PREREG_JSON = os.path.join(REPORTS, "prereg", "%s.json" % NAME)

OUT_METRICS = os.path.join(REPORTS, "%s_metrics.json" % NAME)
OUT_RETURNS = os.path.join(REPORTS, "%s_returns.csv" % NAME)
OUT_TABLE = os.path.join(REPORTS, "%s_table.md" % NAME)

BENCH_COL = "equal_weight"

# Two registered questions share this lab. The synthetic profile is the SPENT
# blend registration and is the default, so every existing caller, test and
# committed artifact path reaches it unchanged. The tradable profile blends
# against RSP instead, for the retry registered as swing_slate_tradable_2027.
BLEND_PROFILES = {
    "synthetic": {
        "bench_col": "equal_weight",
        "returns_csv": os.path.join(REPORTS, "swing_slate_2026_08_returns.csv"),
        "window_start": "2011-08-25",
        "window_end": "2026-08-24",
        "prereg_path": os.path.join(REPORTS, "prereg", "swing_blend_2026_08.json"),
    },
    "tradable": {
        "bench_col": "rsp_total_return",
        "returns_csv": os.path.join(REPORTS, "swing_slate_tradable_2027_returns.csv"),
        "window_start": "2003-08-25",
        "window_end": "2026-08-25",
        "prereg_path": os.path.join(REPORTS, "prereg", "swing_slate_tradable_2027.json"),
    },
}


def blend_profile(name="synthetic"):
    try:
        return BLEND_PROFILES[name]
    except KeyError:
        raise ValueError("bench must be one of %s, got %r"
                         % (sorted(BLEND_PROFILES), name))
TARGET = 0.5                       # 50/50 cell / benchmark
COST_BPS_ROUND_TRIP = 10.0         # the slate's registered cost
WINDOW_START = "2011-08-25"
WINDOW_END = "2026-08-24"

IRX_TICKER = "^IRX"
IRX_DL_START = "2011-06-01"        # a run-up so the first bar is never a forward-fill gap
TRADING_DAYS = 252

BOOT_REPS = 20000                  # MC error on the SPA p ~0.002 near 0.05
BLOCK_SIZE = 10
SEED = 42


# --------------------------------------------------------------------------------------
# the spent slate matrix
# --------------------------------------------------------------------------------------
def load_slate_returns(path=SLATE_RETURNS_CSV, bench_col=BENCH_COL):
    """Read the saved 16-cell + benchmark daily-return matrix. Never regenerated.

    Returns (cells_df, bench_series). Column order is preserved so the per-cell table and
    the SPA candidate matrix line up with the slate's own artifact.
    """
    if not os.path.exists(path):
        raise SystemExit("ABORT: slate return matrix not found at %s" % path)
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date").astype(float)
    if bench_col not in df.columns:
        raise SystemExit("ABORT: benchmark column %r not in %s (have %s)"
                         % (bench_col, path, ", ".join(df.columns)))
    if df.isna().any().any():
        raise SystemExit("ABORT: %d NaN cells in %s. A gap is not a zero-return day."
                         % (int(df.isna().sum().sum()), path))
    bench = df[bench_col].rename(bench_col)
    cells = df.drop(columns=[bench_col])
    if cells.shape[1] != 16:
        raise SystemExit("ABORT: expected 16 cells beside %r, found %d"
                         % (bench_col, cells.shape[1]))
    return cells, bench


def assert_window_pin(index, start=WINDOW_START, end=WINDOW_END, prereg_path=PREREG_JSON):
    """The saved matrix must cover the window the bar was registered against.

    prereg.grade() checks only that the registration file is committed -- nothing otherwise
    ties this lab's window to the one in the hypothesis. This is that tie. It reads the
    registration; it never writes it.
    """
    idx = pd.DatetimeIndex(index)
    got = (str(idx[0].date()), str(idx[-1].date()))
    if got != (start, end):
        raise SystemExit("WINDOW MISMATCH: matrix runs %s to %s, expected %s to %s."
                         % (got[0], got[1], start, end))
    if os.path.exists(prereg_path):
        with open(prereg_path, "r", encoding="utf-8") as fh:
            reg = json.load(fh)
        hyp = "%s" % reg.get("hypothesis", "")
        if start not in hyp or end not in hyp:
            raise SystemExit("WINDOW MISMATCH: the committed registration names a "
                             "different window than %s to %s. Refusing to run."
                             % (start, end))
        print("window pin OK: %s to %s matches the committed registration" % (start, end))
    return True


# --------------------------------------------------------------------------------------
# the risk-free series -- pinned, never defaulted to zero
# --------------------------------------------------------------------------------------
def load_cash_rate(index, irx_csv=None, dl_start=IRX_DL_START, window_end=WINDOW_END):
    """A PER-DAY risk-free series on `index`, from contemporaneous ^IRX.

    ^IRX is the 13-week T-bill discount rate quoted as an annualised PERCENT.
    swing_lib.daily_cash_rate is the repo's one conversion (and clamps the handful of
    negative prints in 2015 and 2020 -- no sweep account ever paid a negative rate). Using
    it rather than a fresh formula is what makes this lab's Sharpes reconcile with
    bucket_policy_2026_08's and simple_vs_policy_2026_08's.

    Forward-filled onto the return index: ^IRX has occasional missing prints and a gap is
    not a zero-rate day.
    """
    idx = pd.DatetimeIndex(index)
    if irx_csv:
        raw = pd.read_csv(irx_csv, parse_dates=[0], index_col=0).iloc[:, 0].astype(float)
    else:
        import yfinance as yf
        end = str((pd.Timestamp(window_end) + pd.Timedelta(days=1)).date())
        print("downloading %s %s -> %s ..." % (IRX_TICKER, dl_start, window_end))
        dl = yf.download(IRX_TICKER, start=dl_start, end=end, auto_adjust=False,
                         progress=False)
        if dl is None or dl.empty:
            raise SystemExit("ABORT: %s download returned nothing. The risk-free rate is "
                             "part of the definition of Sharpe here -- it is not defaulted "
                             "to zero behind your back." % IRX_TICKER)
        raw = dl["Close"]
        if isinstance(raw, pd.DataFrame):
            raw = raw.iloc[:, 0]
        raw = raw.astype(float)
    cash = raw.reindex(raw.index.union(idx)).ffill().reindex(idx)
    cash = cash.apply(swing_lib.daily_cash_rate).astype(float)
    if cash.isna().any():
        raise SystemExit("ABORT: %d bars have no cash rate (first %s). Backfilling those "
                         "with zero would flatter every low-vol series here."
                         % (int(cash.isna().sum()), cash.index[cash.isna()][0].date()))
    return cash.rename("cash")


# --------------------------------------------------------------------------------------
# the tradable 50/50 blend
# --------------------------------------------------------------------------------------
def year_end_rebalance_dates(index):
    """Last trading day of each calendar year IN the index.

    The first bar is excluded (nothing has drifted yet) and so is the LAST bar of the whole
    series: the window stops 2026-08-24, which is the end of the data, not a year end.
    Treating it as one would charge a rebalance nobody would have made, on the final bar,
    where it can only subtract. Same rule as simple_vs_policy_lab.year_end_rebalance_dates.
    """
    idx = pd.DatetimeIndex(index)
    if len(idx) < 2:
        return []
    lasts = pd.Series(idx, index=idx).groupby(idx.year).max()
    return [d for d in sorted(lasts.to_list()) if d != idx[0] and d != idx[-1]]


def blend_constant_shares(cell, bench, cost_bps=COST_BPS_ROUND_TRIP, rebal_dates=None,
                          target=TARGET, initial=1.0):
    """50/50 by value at each rebalance, CONSTANT SHARES in between, cost charged.

    Holding constant shares is exactly "let each sleeve's dollar value compound at its own
    return and touch nothing": value_i(t)/value_i(t-1) = 1 + r_i(t) whether you track shares
    or dollars. So the weights DRIFT with relative performance -- which is the one thing a
    daily-rebalanced constant mix throws away.

    On a rebalance date, at that day's close: reset to target and charge one-way turnover
    0.5*sum|new - old| at cost_bps/1e4 -- byte-for-byte the cost rule
    simple_vs_policy_lab.run_constant_share_mix and bucket_policy_lab.run_policy apply. The
    cost lands inside that day's return, so it shows up in the Sharpe.

    The first bar carries return 0.0 by construction (it is the starting point, not a
    return). The slate matrix's own first row is all zeros, so nothing is dropped; that is
    asserted rather than assumed.
    """
    r = pd.concat([pd.Series(cell).astype(float).rename("cell"),
                   pd.Series(bench).astype(float).rename("bench")], axis=1)
    if r.isna().any().any():
        raise ValueError("cell and benchmark must align with no gaps")
    idx = r.index
    if len(idx) < 2:
        raise ValueError("need at least two bars")
    if float(abs(r.iloc[0]).max()) > 1e-12:
        raise ValueError("first bar is not zero (%r); it is treated as the starting point "
                         "and its return would be silently dropped" % list(r.iloc[0]))
    if rebal_dates is None:
        rebal_dates = year_end_rebalance_dates(idx)
    rebset = set(pd.DatetimeIndex(rebal_dates))
    cost_rate = float(cost_bps) / 1e4

    v_cell = target * initial
    v_bench = (1.0 - target) * initial
    n = len(idx)
    eq = np.empty(n, dtype=float)
    w_cell = np.empty(n, dtype=float)
    turn = np.zeros(n, dtype=float)
    eq[0] = v_cell + v_bench
    w_cell[0] = v_cell / eq[0]

    rc = r["cell"].to_numpy()
    rb = r["bench"].to_numpy()
    n_rebal = 0
    total_cost = 0.0
    for i in range(1, n):
        # 1) constant shares: both sleeves just compound. Nothing is traded.
        v_cell *= (1.0 + rc[i])
        v_bench *= (1.0 + rb[i])
        total = v_cell + v_bench
        # 2) the annual rebalance, at the close of the last trading day of the year
        if idx[i] in rebset and total > 0:
            n_cell = target * total
            n_bench = (1.0 - target) * total
            traded = 0.5 * (abs(n_cell - v_cell) + abs(n_bench - v_bench))
            cost = traded * cost_rate
            scale = (total - cost) / total
            v_cell, v_bench = n_cell * scale, n_bench * scale
            turn[i] = traded / total
            total = v_cell + v_bench
            total_cost += cost
            n_rebal += 1
        eq[i] = total
        w_cell[i] = v_cell / total if total > 0 else 0.0

    equity = pd.Series(eq, index=idx, name="equity")
    rets = equity.pct_change()
    rets.iloc[0] = 0.0
    return {
        "equity": equity,
        "returns": rets,
        "weight_cell": pd.Series(w_cell, index=idx, name="w_cell"),
        "turnover": pd.Series(turn, index=idx, name="turnover"),
        "n_rebalances": int(n_rebal),
        "total_turnover": float(turn.sum()),
        "total_cost": float(total_cost),
        "rebal_dates": [pd.Timestamp(d) for d in sorted(rebset)],
        "max_weight_drift": float(np.abs(w_cell - target).max()),
    }


def daily_constant_mix(cell, bench, target=TARGET):
    """The COSTLESS daily-rebalanced mix. NOT what is registered -- kept only so the tests
    can prove the graded construction is a different series."""
    c = pd.Series(cell).astype(float)
    b = pd.Series(bench).astype(float)
    return (target * c + (1.0 - target) * b).rename("daily_constant_mix")


# --------------------------------------------------------------------------------------
# DISCLOSURES -- measured, reported, and never graded
# --------------------------------------------------------------------------------------
# Everything below exists because three things about the graded number are true and were
# not being said: the benchmark leg is costless and daily-rebalanced, the 10bp is
# economically null, and the rebalance cadence -- a free construction parameter -- moves the
# graded metric by several times its margin of failure. None of it touches the three
# registered metrics. run() asserts that, rather than trusting it.

def month_end_rebalance_dates(index):
    """Last trading day of each calendar month. Disclosure only, never the graded cadence."""
    idx = pd.DatetimeIndex(index)
    if len(idx) < 2:
        return []
    lasts = pd.Series(idx, index=idx).groupby([idx.year, idx.month]).max()
    return [d for d in sorted(lasts.to_list()) if d != idx[0] and d != idx[-1]]


def quarter_end_rebalance_dates(index):
    """Last trading day of each calendar quarter. Disclosure only."""
    idx = pd.DatetimeIndex(index)
    if len(idx) < 2:
        return []
    lasts = pd.Series(idx, index=idx).groupby([idx.year, idx.quarter]).max()
    return [d for d in sorted(lasts.to_list()) if d != idx[0] and d != idx[-1]]


def year_start_rebalance_dates(index):
    """FIRST trading day of each calendar year. Disclosure only.

    Included because it is the same annual FREQUENCY as the registered schedule and differs
    only in phase -- so it isolates how much of the graded number is the cadence itself
    versus the arbitrary choice of which day within the year to reset on.
    """
    idx = pd.DatetimeIndex(index)
    if len(idx) < 2:
        return []
    firsts = pd.Series(idx, index=idx).groupby(idx.year).min()
    return [d for d in sorted(firsts.to_list()) if d != idx[0] and d != idx[-1]]


def charge_benchmark_drag(bench, ann_pct):
    """The benchmark less a flat holding cost of `ann_pct` PERCENT per year.

    A crude stand-in for what a real vehicle costs: swing_lab.benchmark() charges nothing
    for resetting ~500 weights every close, and no such fund exists. RSP's expense ratio is
    0.20%/yr and it does not even attempt daily point-in-time reconstitution, so the grid
    this is called on brackets that from zero to well above it.

    The first bar is forced back to zero -- it is the starting point, not a return, and
    blend_constant_shares refuses a non-zero one for exactly that reason.
    """
    b = pd.Series(bench).astype(float).copy()
    b = b - (float(ann_pct) / 100.0 / float(TRADING_DAYS))
    b.iloc[0] = 0.0
    return b.rename("%s_drag_%.2fpct" % (getattr(bench, "name", "bench"), float(ann_pct)))


def cost_attribution(cells, bench, rf, rebal_dates, cost_bps=COST_BPS_ROUND_TRIP):
    """What the 10bp actually costs, per cell, MEASURED -- not asserted.

    For each cell: the same blend at cost_bps and at ZERO, the lifetime bill in basis points
    of initial capital, that bill amortised per year, and the Sharpe difference. Then the
    decomposition the registration's write-up gets wrong:

        costless daily mix  -  graded blend  =  (drift + cadence)  +  (cost)

    and cost is the small term. Reporting the split is the fix: 'charged 10bp' is true and
    is not friction, and a reader who treats it as friction is off by orders of magnitude.
    """
    years = len(pd.DatetimeIndex(cells.index)) / float(TRADING_DAYS)
    rows = []
    for name in cells.columns:
        paid = blend_constant_shares(cells[name], bench, cost_bps=cost_bps,
                                     rebal_dates=rebal_dates)
        free = blend_constant_shares(cells[name], bench, cost_bps=0.0,
                                     rebal_dates=rebal_dates)
        s_paid = float(stats_lib.sharpe(paid["returns"], risk_free=rf))
        s_free = float(stats_lib.sharpe(free["returns"], risk_free=rf))
        s_daily = float(stats_lib.sharpe(daily_constant_mix(cells[name], bench),
                                         risk_free=rf))
        total_gap = s_daily - s_paid
        cost_gap = s_free - s_paid
        # The share is a ratio with a SIGNED denominator, so it is only meaningful where the
        # denominator is positive -- i.e. where the costless daily mix actually beats the
        # graded blend. For several cells it does NOT: the cell is bad enough standalone
        # that letting the weights drift toward the benchmark HELPS, and the annual blend
        # comes out ahead of the daily mix. Dividing by that small negative number produces
        # a percentage in the hundreds with a sign nobody can read. None, and a printed
        # "n/a", is the honest answer; the numerator and denominator are both reported raw
        # beside it so the reader can see why.
        share = None
        if total_gap > 1e-9:
            share = float(100.0 * cost_gap / total_gap)
        rows.append({
            "cell": name,
            "total_turnover": float(paid["total_turnover"]),
            "lifetime_cost_bp_of_initial": float(paid["total_cost"] * 1e4),
            "cost_pct_per_year": float(paid["total_cost"] / years * 100.0),
            "sharpe_at_0bp": s_free,
            "sharpe_at_cost": s_paid,
            "sharpe_cost_of_the_fee": cost_gap,
            "sharpe_costless_daily_mix": s_daily,
            "gap_vs_costless_daily_mix": float(total_gap),
            "fee_share_of_that_gap_pct": share,
            "share_is_meaningful": bool(share is not None),
        })
    return {
        "cost_bps_round_trip": float(cost_bps),
        "years": float(years),
        "per_cell": rows,
        "reading": ("The fee is charged on real turnover and is economically null: the "
                    "lifetime bill is single- to low-double-digit basis points of initial "
                    "capital and the Sharpe it costs is in the fourth decimal. Where the "
                    "costless daily mix beats the graded blend, the gap is drift and "
                    "cadence, NOT costs, and fee_share_of_that_gap_pct sizes the fee's "
                    "sliver of it. Where the gap is NEGATIVE -- the annual blend beating "
                    "the daily mix, which happens for cells weak enough standalone that "
                    "drifting toward the benchmark helps -- the share is null, because a "
                    "ratio over a small negative denominator is not a readable number. "
                    "cost_pct_per_year is the unambiguous figure for every cell."),
    }


def cadence_sensitivity(cells, bench, rf, bench_sharpe, cost_bps=COST_BPS_ROUND_TRIP,
                        registered_dates=None):
    """best_blend_sharpe_edge under every plausible rebalance schedule. NOT GRADED.

    Annual-last was pre-registered before anything ran, so it stays the graded cadence and
    this changes no metric. It is reported because the edge is monotone in rebalance
    frequency -- the signature of harvesting a rebalancing premium -- so the graded number is
    a statement about an ANNUAL SCHEDULE at least as much as about any cell.

    Construction, costs and risk-free are held fixed; only the schedule varies.
    """
    idx = cells.index
    if registered_dates is None:
        registered_dates = year_end_rebalance_dates(idx)
    schedules = [
        ("never", []),
        ("annual_last_REGISTERED", list(registered_dates)),
        ("annual_first", year_start_rebalance_dates(idx)),
        ("quarterly", quarter_end_rebalance_dates(idx)),
        ("monthly", month_end_rebalance_dates(idx)),
    ]
    out = []
    for label, dates in schedules:
        edges = {}
        for name in cells.columns:
            res = blend_constant_shares(cells[name], bench, cost_bps=cost_bps,
                                        rebal_dates=dates)
            edges[name] = float(stats_lib.sharpe(res["returns"],
                                                 risk_free=rf)) - bench_sharpe
        best = max(edges, key=edges.get)
        out.append({"cadence": label, "n_rebalances": len(dates),
                    "best_cell": str(best), "best_blend_sharpe_edge": float(edges[best]),
                    "registered": label.endswith("REGISTERED")})
    edges = {}
    for name in cells.columns:
        edges[name] = float(stats_lib.sharpe(daily_constant_mix(cells[name], bench),
                                             risk_free=rf)) - bench_sharpe
    best = max(edges, key=edges.get)
    out.append({"cadence": "daily_costless_UNTRADABLE", "n_rebalances": len(idx) - 1,
                "best_cell": str(best), "best_blend_sharpe_edge": float(edges[best]),
                "registered": False})
    span = max(r["best_blend_sharpe_edge"] for r in out) - \
        min(r["best_blend_sharpe_edge"] for r in out)
    return {
        "graded_cadence": "annual_last_REGISTERED",
        "rows": out,
        "edge_span_across_cadences": float(span),
        "reading": ("Cadence is a free construction parameter. It was pinned in advance so "
                    "this is not a moved goalpost, but the graded edge is a statement about "
                    "an ANNUAL schedule; the span across cadences is edge_span_across_"
                    "cadences."),
    }


def benchmark_drag_sensitivity(cells, bench, rf, rebal_dates,
                               cost_bps=COST_BPS_ROUND_TRIP,
                               grid_pct_per_year=(0.0, 0.10, 0.20, 0.30, 0.50)):
    """best_blend_sharpe_edge when the BENCHMARK is charged a holding cost. NOT GRADED.

    The graded benchmark is costless and daily-rebalanced while the blend pays 10bp and
    holds constant shares; this measures which way that asymmetry pushes and by how much.
    The blend is rebuilt against the dragged benchmark each time -- it is half benchmark, so
    it gives back roughly half of whatever the benchmark gives back, and the edge moves by
    the difference rather than by the full drag.

    A DISCLOSURE ONLY. The registered comparison series is the saved column exactly as it
    stands; nothing here is substituted into a graded metric. This deliberately does NOT
    correct for the benchmark's free daily rebalancing, which is the larger and unmeasurable
    half of the asymmetry -- the slate saved the aggregate series, not the per-name returns
    a buy-and-hold counterfactual would need.
    """
    rows = []
    for drag in grid_pct_per_year:
        b = charge_benchmark_drag(bench, drag)
        bs = float(stats_lib.sharpe(b, risk_free=rf))
        edges = {}
        for name in cells.columns:
            res = blend_constant_shares(cells[name], b, cost_bps=cost_bps,
                                        rebal_dates=rebal_dates)
            edges[name] = float(stats_lib.sharpe(res["returns"], risk_free=rf)) - bs
        best = max(edges, key=edges.get)
        reg = residual_ir(cells[best], b, rf)
        rows.append({
            "bench_drag_pct_per_year": float(drag),
            "benchmark_sharpe": bs,
            "best_cell": str(best),
            "best_blend_sharpe_edge": float(edges[best]),
            "best_ir_t_stat": float(reg["t_stat"]),
            "registered": abs(float(drag)) < 1e-12,
        })
    return {
        "graded_drag_pct_per_year": 0.0,
        "rows": rows,
        "reading": ("The graded benchmark pays nothing to reset ~500 weights every close. "
                    "Charging it a holding cost RAISES the blend's edge, so the reported "
                    "best_blend_sharpe_edge is biased DOWNWARD. This is a limitation of the "
                    "test, not a pass: the registered series is the saved column and a spent "
                    "bar is not re-graded to reach a threshold."),
    }


# --------------------------------------------------------------------------------------
# residual information ratio
# --------------------------------------------------------------------------------------
def residual_ir(cell, bench, risk_free, periods_per_year=TRADING_DAYS):
    """Regress the CELL's excess returns on the BENCHMARK's excess returns.

        r_cell - rf = alpha + beta * (r_bench - rf) + e

    IR = annualised alpha / annualised residual vol; t = IR * sqrt(years).

    That t is the IID approximation -- the conventional one, and the one the registration's
    prior estimate (1.56) was quoted on. It does not price autocorrelation in the residual.
    Residual vol uses ddof=2 (two estimated parameters); at n~3770 the choice moves the
    fourth decimal, but it is stated rather than left to a default.
    """
    y = stats_lib.excess(pd.Series(cell).astype(float), risk_free, periods_per_year)
    x = stats_lib.excess(pd.Series(bench).astype(float), risk_free, periods_per_year)
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    n = len(df)
    if n < 30:
        raise ValueError("need at least 30 aligned observations, got %d" % n)
    xv, yv = df["x"].to_numpy(), df["y"].to_numpy()
    xbar, ybar = xv.mean(), yv.mean()
    var_x = float(((xv - xbar) ** 2).sum())
    if var_x <= 0:
        raise ValueError("benchmark excess series has zero variance")
    beta = float(((xv - xbar) * (yv - ybar)).sum() / var_x)
    alpha = float(ybar - beta * xbar)
    resid = yv - (alpha + beta * xv)
    resid_sd = float(np.std(resid, ddof=2))
    alpha_ann = alpha * periods_per_year
    resid_vol_ann = resid_sd * np.sqrt(periods_per_year)
    years = n / float(periods_per_year)
    ir = alpha_ann / resid_vol_ann if resid_vol_ann > 0 else np.nan
    return {
        "beta": beta,
        "alpha_daily": alpha,
        "alpha_ann": float(alpha_ann),
        "resid_vol_ann": float(resid_vol_ann),
        "ir": float(ir),
        "t_stat": float(ir * np.sqrt(years)),
        "years": float(years),
        "n_obs": int(n),
    }


# --------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------
def build_blends(cells, bench, cost_bps=COST_BPS_ROUND_TRIP, rebal_dates=None):
    """One tradable blend per cell. Returns (blend_returns_df, per_cell_diagnostics)."""
    if rebal_dates is None:
        rebal_dates = year_end_rebalance_dates(cells.index)
    cols, diag = {}, {}
    for name in cells.columns:
        res = blend_constant_shares(cells[name], bench, cost_bps=cost_bps,
                                    rebal_dates=rebal_dates)
        cols[name] = res["returns"]
        diag[name] = {
            "n_rebalances": res["n_rebalances"],
            "total_turnover": res["total_turnover"],
            "total_cost_frac_of_initial": res["total_cost"],
            "max_weight_drift_from_target": res["max_weight_drift"],
        }
    return pd.DataFrame(cols, index=cells.index)[list(cells.columns)], diag


def spa_blend_vs_benchmark(bench, blends, rf, reps=BOOT_REPS, block_size=BLOCK_SIZE,
                           seed=SEED):
    """Hansen SPA with the BENCHMARK as the benchmark series and the BLENDS as candidates.

    ORIENTATION IS THE WHOLE POINT OF THIS WRAPPER. H0 here is "no blend beats the
    benchmark once the width of the search is priced in". Swapping the two arguments asks
    whether the benchmark beats the blends and returns a perfectly well-formed p-value for
    that opposite question, with nothing in the output to say so. Keeping the call in one
    named place means the argument order is pinned by a test
    (test_spa_orientation) instead of by a reader's attention.

    criterion='sharpe' because the hypothesis is written on Sharpe. stats_lib's legacy
    default is 'mean' -- a mean-return test wearing a Sharpe label, and the two can point
    opposite ways.
    """
    return stats_lib.spa_test(bench, blends, reps=reps, block_size=block_size, seed=seed,
                              criterion="sharpe", risk_free=rf)


def per_cell_table(cells, bench, blends, rf, diag):
    """standalone Sharpe, blend Sharpe, blend edge, beta, IR, t -- for all sixteen."""
    bench_sharpe = float(stats_lib.sharpe(bench, risk_free=rf))
    rows = []
    for name in cells.columns:
        reg = residual_ir(cells[name], bench, rf)
        s_alone = float(stats_lib.sharpe(cells[name], risk_free=rf))
        s_blend = float(stats_lib.sharpe(blends[name], risk_free=rf))
        rows.append({
            "cell": name,
            "standalone_sharpe": s_alone,
            "blend_sharpe": s_blend,
            "blend_edge": s_blend - bench_sharpe,
            "beta": reg["beta"],
            "alpha_ann": reg["alpha_ann"],
            "resid_vol_ann": reg["resid_vol_ann"],
            "ir": reg["ir"],
            "t_stat": reg["t_stat"],
            "n_rebalances": diag[name]["n_rebalances"],
            "total_turnover": diag[name]["total_turnover"],
            "max_weight_drift_from_target": diag[name]["max_weight_drift_from_target"],
        })
    return pd.DataFrame(rows).set_index("cell"), bench_sharpe


def format_table(table, bench_sharpe):
    """ASCII only -- this prints to a cp1252 console."""
    L = []
    L.append("%-10s %10s %10s %10s %7s %8s %7s %8s"
             % ("cell", "alone_shp", "blend_shp", "edge", "beta", "alpha%", "IR", "t"))
    L.append("-" * 78)
    for name, r in table.iterrows():
        L.append("%-10s %10.4f %10.4f %+10.4f %7.3f %+8.2f %7.3f %8.2f"
                 % (name, r["standalone_sharpe"], r["blend_sharpe"], r["blend_edge"],
                    r["beta"], r["alpha_ann"] * 100, r["ir"], r["t_stat"]))
    L.append("-" * 78)
    L.append("%-10s %10s %10.4f %+10.4f %7.3f %8s %7s %8s"
             % (BENCH_COL, "", bench_sharpe, 0.0, 1.0, "", "", ""))
    return "\n".join(L)


def disclosure_text(cost_attr, cadence, drag, best_cell):
    """The three disclosures as ASCII markdown. Printed AND written to the table file.

    A disclosure that only lands in a JSON key nobody opens is not a disclosure.
    """
    L = []
    L.append("## Disclosures -- measured, NOT graded\n")

    row = [r for r in cost_attr["per_cell"] if r["cell"] == best_cell][0]
    L.append("### 1. The 10bp is charged, and it is economically null\n")
    L.append("```")
    L.append("%-10s %9s %10s %11s %12s %11s %12s"
             % ("cell", "turnover", "cost_bp", "cost_%/yr", "sharpe_drop", "gap_vs_dly",
                "fee_%_of_gap"))
    L.append("-" * 82)
    for r in cost_attr["per_cell"]:
        share = ("%12.2f" % r["fee_share_of_that_gap_pct"]) if r["share_is_meaningful"] \
            else "%12s" % "n/a"
        L.append("%-10s %9.4f %10.2f %11.4f %12.6f %11.6f %s"
                 % (r["cell"], r["total_turnover"], r["lifetime_cost_bp_of_initial"],
                    r["cost_pct_per_year"], r["sharpe_cost_of_the_fee"],
                    r["gap_vs_costless_daily_mix"], share))
    L.append("```\n")
    L.append("%s pays %.2fbp of initial capital over %.2f years = %.4f%%/yr, worth %.6f "
             "Sharpe.\nThe gap to a costless daily mix is %.6f, of which the fee is %s. "
             "The registration\nattributes that gap to costs; it is drift and cadence.\n"
             % (best_cell, row["lifetime_cost_bp_of_initial"], cost_attr["years"],
                row["cost_pct_per_year"], row["sharpe_cost_of_the_fee"],
                row["gap_vs_costless_daily_mix"],
                ("%.2f%%" % row["fee_share_of_that_gap_pct"])
                if row["share_is_meaningful"] else "not a readable share (see below)"))
    L.append("n/a in the last column means the gap is NEGATIVE -- the annual blend BEAT the "
             "costless\ndaily mix. That happens for cells weak enough standalone that "
             "drifting toward the\nbenchmark helps, and a share over a small negative "
             "denominator is not a readable number.\ncost_%/yr is the unambiguous column: "
             "every cell pays between 0.005 and 0.012 percent a year.\n")

    L.append("### 2. Cadence is a free parameter and it moves the graded number\n")
    L.append("```")
    L.append("%-28s %6s %-10s %10s %6s" % ("cadence", "n", "best", "edge", "vs 0.05"))
    L.append("-" * 66)
    for r in cadence["rows"]:
        L.append("%-28s %6d %-10s %+10.4f %6s"
                 % (r["cadence"] + (" *" if r["registered"] else ""), r["n_rebalances"],
                    r["best_cell"], r["best_blend_sharpe_edge"],
                    "PASS" if r["best_blend_sharpe_edge"] >= 0.05 else "FAIL"))
    L.append("```\n")
    L.append("* = the pre-registered cadence, and the only graded one. Span across "
             "cadences: %.4f Sharpe.\nThe edge is monotone in rebalance frequency, which is "
             "the signature of a rebalancing premium.\nAnnual was pinned before the run, so "
             "this is a limitation, not a moved goalpost.\n"
             % cadence["edge_span_across_cadences"])

    L.append("### 3. The benchmark is costless and daily-rebalanced; the blend is not\n")
    L.append("```")
    L.append("%-16s %12s %-10s %10s %8s %6s"
             % ("bench drag %/yr", "bench_shp", "best", "edge", "IR t", "vs 0.05"))
    L.append("-" * 70)
    for r in drag["rows"]:
        L.append("%-16.2f %12.4f %-10s %+10.4f %8.4f %6s"
                 % (r["bench_drag_pct_per_year"], r["benchmark_sharpe"], r["best_cell"],
                    r["best_blend_sharpe_edge"], r["best_ir_t_stat"],
                    "PASS" if r["best_blend_sharpe_edge"] >= 0.05 else "FAIL"))
    L.append("```\n")
    L.append("0.00 is the graded row. The graded benchmark pays NOTHING to reset ~500 "
             "weights every\nclose, while the blend pays 10bp -- so the reported edge is "
             "biased DOWNWARD. This is a\nLIMITATION OF THE TEST, not a pass: the registered "
             "series is the saved column and a spent\nbar is not re-graded to reach a "
             "threshold. The free-daily-rebalancing half of the\nasymmetry is larger and is "
             "NOT recoverable here -- the slate saved the aggregate series,\nnot the "
             "per-name returns a buy-and-hold counterfactual needs.\n")
    return "\n".join(L)


def run(cost_bps=COST_BPS_ROUND_TRIP, irx_csv=None, reps=BOOT_REPS,
        out_metrics=OUT_METRICS, out_returns=OUT_RETURNS, out_table=OUT_TABLE,
        bench="synthetic"):
    prof = blend_profile(bench)
    bench_col = prof["bench_col"]
    cells, bench_ret = load_slate_returns(path=prof["returns_csv"],
                                          bench_col=bench_col)
    assert_window_pin(cells.index, start=prof["window_start"],
                      end=prof["window_end"], prereg_path=prof["prereg_path"])
    rf = load_cash_rate(cells.index, irx_csv=irx_csv)
    rf_ann_realised = float(rf.mean() * TRADING_DAYS)
    print("cash: realised ^IRX average %.4f%%/yr over %d bars"
          % (rf_ann_realised * 100, len(rf)))

    rebal = year_end_rebalance_dates(cells.index)
    print("rebalances: %d, last trading day of each calendar year (%s .. %s)"
          % (len(rebal), rebal[0].date(), rebal[-1].date()))

    blends, diag = build_blends(cells, bench_ret, cost_bps=cost_bps, rebal_dates=rebal)
    table, bench_sharpe = per_cell_table(cells, bench_ret, blends, rf, diag)

    best = table["blend_sharpe"].idxmax()
    best_row = table.loc[best]
    best_edge = float(best_row["blend_edge"])

    # ---------------- disclosures: measured, reported, NEVER graded ----------------
    print("disclosures: cost attribution, cadence sensitivity, benchmark-drag ...")
    cost_attr = cost_attribution(cells, bench_ret, rf, rebal, cost_bps=cost_bps)
    cadence = cadence_sensitivity(cells, bench_ret, rf, bench_sharpe, cost_bps=cost_bps,
                                  registered_dates=rebal)
    drag = benchmark_drag_sensitivity(cells, bench_ret, rf, rebal, cost_bps=cost_bps)

    # The disclosures reach the graded numbers by an independent path. If either one's
    # registered row ever disagrees with the graded metric, one of the two is wrong and this
    # must fail loudly rather than publish a table that quietly contradicts the headline.
    reg_cad = [r for r in cadence["rows"] if r["registered"]][0]
    if abs(reg_cad["best_blend_sharpe_edge"] - best_edge) > 1e-12:
        raise SystemExit("DISCLOSURE MISMATCH: registered cadence row gives edge %.12f but "
                         "the graded metric is %.12f. The disclosure and the graded path "
                         "have diverged." % (reg_cad["best_blend_sharpe_edge"], best_edge))
    reg_drag = [r for r in drag["rows"] if r["registered"]][0]
    if abs(reg_drag["best_blend_sharpe_edge"] - best_edge) > 1e-12:
        raise SystemExit("DISCLOSURE MISMATCH: zero-drag row gives edge %.12f but the graded "
                         "metric is %.12f." % (reg_drag["best_blend_sharpe_edge"], best_edge))
    if abs(reg_drag["best_ir_t_stat"] - float(best_row["t_stat"])) > 1e-9:
        raise SystemExit("DISCLOSURE MISMATCH: zero-drag row gives t %.9f but the graded "
                         "metric is %.9f." % (reg_drag["best_ir_t_stat"],
                                              float(best_row["t_stat"])))

    print("SPA: benchmark=%s, %d blend candidates, criterion=sharpe, reps=%d ..."
          % (BENCH_COL, blends.shape[1], reps))
    spa = spa_blend_vs_benchmark(bench_ret, blends, rf, reps=reps)
    spa_p = float(spa["consistent"])

    txt = format_table(table, bench_sharpe)
    print("")
    print(txt)

    metrics = {
        "name": NAME,
        # -------- the three registered metrics --------
        "best_blend_sharpe_edge": best_edge,
        "best_ir_t_stat": float(best_row["t_stat"]),
        "spa_p_blend_vs_benchmark": spa_p,
        # -------- what those are made of --------
        "best_blend_name": str(best),
        "best_blend_sharpe": float(best_row["blend_sharpe"]),
        "best_blend_standalone_sharpe": float(best_row["standalone_sharpe"]),
        "best_blend_ir": float(best_row["ir"]),
        "best_blend_beta": float(best_row["beta"]),
        "best_blend_alpha_ann": float(best_row["alpha_ann"]),
        "best_blend_resid_vol_ann": float(best_row["resid_vol_ann"]),
        "benchmark": BENCH_COL,
        "benchmark_sharpe": bench_sharpe,
        # -------- the pinned construction --------
        "window_start": WINDOW_START,
        "window_end": WINDOW_END,
        "n_days": int(len(cells.index)),
        "years": float(len(cells.index) / float(TRADING_DAYS)),
        "n_cells": int(cells.shape[1]),
        "n_trials_registered": 16,
        "target_weight_cell": TARGET,
        "cost_bps_round_trip": float(cost_bps),
        "cost_rule": ("one-way turnover 0.5*sum|new-old| charged at cost_bps/1e4 on the "
                      "rebalance bar -- the same rule bucket_policy_lab.run_policy and "
                      "simple_vs_policy_lab.run_constant_share_mix apply"),
        "construction": ("OUTER 2-ASSET WRAPPER ONLY: CONSTANT SHARES between rebalances -- "
                         "weights DRIFT; back to 50/50 on the last trading day of each "
                         "calendar year, paying 10bp on turnover. The wrapper is NOT a "
                         "costless daily-rebalanced constant mix. The BENCHMARK LEG INSIDE "
                         "IT IS ONE: swing_lab.benchmark takes the cross-sectional mean of "
                         "each day's ~500 point-in-time member returns, which is a daily "
                         "reset to equal weight, and charges nothing. That leg is 100%% of "
                         "the comparison series and 50%% of every blend. See "
                         "disclosures.benchmark_drag."),
        "benchmark_construction": ("COSTLESS, DAILY-REBALANCED equal weight over ~500 "
                                   "point-in-time names. No expense ratio, no commission, "
                                   "no spread; swing_lab.benchmark takes no cost argument. "
                                   "It is NOT TRADABLE and it is NOT buy-and-hold."),
        "comparison_is_asymmetric": ("The blend leg pays 10bp and holds constant shares; "
                                     "the benchmark leg pays nothing and resets daily. The "
                                     "asymmetry runs AGAINST the blend, so "
                                     "best_blend_sharpe_edge is biased DOWNWARD by an "
                                     "unknown amount. disclosures.benchmark_drag bounds the "
                                     "holding-cost half of it; the free-daily-rebalancing "
                                     "half is not recoverable from the saved matrix, which "
                                     "stores only the aggregate series."),
        "n_rebalance_dates": len(rebal),
        "rebalance_dates": [str(d.date()) for d in rebal],
        "max_weight_drift_from_target_any_cell": float(
            table["max_weight_drift_from_target"].max()),
        # -------- the pinned risk-free --------
        "rf_source": ("contemporaneous ^IRX via swing_lib.daily_cash_rate, negatives "
                      "clamped to zero, forward-filled onto the return index"),
        "rf_ann_realised": rf_ann_realised,
        "rf_mode": "cash",
        "ir_definition": ("OLS of cell excess on benchmark excess; IR = annualised alpha "
                          "/ annualised residual vol (ddof=2); t = IR*sqrt(years), the "
                          "IID approximation"),
        # -------- SPA --------
        "spa": {k: v for k, v in spa.items() if k != "pvalues"},
        "spa_pvalues": spa["pvalues"],
        "spa_orientation": ("benchmark_returns=%s, candidate_returns=the 16 blends. H0: no "
                            "blend beats the benchmark once the search is priced in."
                            % BENCH_COL),
        "spa_mc_stderr": float(stats_lib.mc_stderr(spa_p, reps)),
        # -------- DISCLOSURES: measured, reported, NOT graded --------
        "disclosures": {
            "NOT_GRADED": ("Nothing in this block is a registered metric. It is here because "
                           "three true things about the graded number were not being said: "
                           "the benchmark leg is costless and daily-rebalanced, the 10bp is "
                           "economically null, and the rebalance cadence moves the graded "
                           "edge by several times its margin of failure. run() asserts each "
                           "block's registered row reproduces the graded metric exactly."),
            "cost_attribution": cost_attr,
            "cadence": cadence,
            "benchmark_drag": drag,
        },
        # -------- the whole table --------
        "per_cell": json.loads(table.reset_index().to_json(orient="records")),
        "source_matrix": SLATE_RETURNS_CSV,
        "graded_by": "the controller; this lab does not call prereg.grade()",
    }

    out = blends.copy()
    out[BENCH_COL] = bench_ret
    out.index.name = "Date"
    out.to_csv(out_returns, encoding="utf-8")
    with open(out_metrics, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    with open(out_table, "w", encoding="utf-8") as fh:
        fh.write("# %s -- per-cell blend table\n\n" % NAME)
        fh.write("Window %s to %s, %d bars. 50/50 blend with %s, constant shares between\n"
                 % (WINDOW_START, WINDOW_END, len(cells.index), BENCH_COL))
        fh.write("annual rebalances (%d of them), %.1fbp round-trip on turnover.\n"
                 % (len(rebal), cost_bps))
        fh.write("All Sharpes excess of contemporaneous ^IRX (realised %.4f%%/yr).\n\n"
                 % (rf_ann_realised * 100))
        fh.write("```\n%s\n```\n\n" % txt)
        fh.write("best blend by Sharpe: %s (%.4f vs benchmark %.4f, edge %+.4f)\n\n"
                 % (best, float(best_row["blend_sharpe"]), bench_sharpe, best_edge))
        fh.write("IR of %s inside that blend: %.4f, t = %.3f (IID, %.2f years)\n\n"
                 % (best, float(best_row["ir"]), float(best_row["t_stat"]),
                    float(len(cells.index) / float(TRADING_DAYS))))
        fh.write("SPA (benchmark=%s, 16 blend candidates, criterion=sharpe, reps=%d): "
                 "consistent p = %.4f\n\n" % (BENCH_COL, reps, spa_p))
        fh.write(disclosure_text(cost_attr, cadence, drag, best))

    print("")
    print("wrote %s" % out_returns)
    print("wrote %s" % out_metrics)
    print("wrote %s" % out_table)
    print("")
    print("REGISTERED METRICS (this lab does not grade; the controller does)")
    print("  best_blend_sharpe_edge     %+.4f   (%s blend %.4f - benchmark %.4f)"
          % (best_edge, best, float(best_row["blend_sharpe"]), bench_sharpe))
    print("  best_ir_t_stat             %+.4f   (IR %.4f over %.2f years)"
          % (float(best_row["t_stat"]), float(best_row["ir"]),
             float(len(cells.index) / float(TRADING_DAYS))))
    print("  spa_p_blend_vs_benchmark    %.4f   (+/- %.4f MC)"
          % (spa_p, float(stats_lib.mc_stderr(spa_p, reps))))
    print("")
    print(disclosure_text(cost_attr, cadence, drag, str(best)))
    return metrics


def main():
    ap = argparse.ArgumentParser(description=NAME)
    ap.add_argument("--cost-bps", type=float, default=COST_BPS_ROUND_TRIP)
    ap.add_argument("--reps", type=int, default=BOOT_REPS)
    ap.add_argument("--irx-csv", default=None,
                    help="load the ^IRX close from a CSV instead of downloading")
    ap.add_argument("--save-irx", default=None, help="cache the downloaded ^IRX close")
    ap.add_argument("--out-prefix", default=None,
                    help="write artifacts under this prefix instead of the production path")
    a = ap.parse_args()

    # A run at any cost other than the pre-registered base must NOT land on the production
    # filenames. Two committed artifacts that disagree is how a spent bar gets quietly
    # re-graded; swing_lab.py carries the same guard for the same reason.
    if abs(float(a.cost_bps) - COST_BPS_ROUND_TRIP) > 1e-9 and a.out_prefix is None:
        raise SystemExit(
            "refusing to write production artifacts from a %.1fbp run; the pre-registered "
            "base is %.1fbp. Pass --out-prefix for a sensitivity run."
            % (a.cost_bps, COST_BPS_ROUND_TRIP))

    if a.save_irx:
        import yfinance as yf
        end = str((pd.Timestamp(WINDOW_END) + pd.Timedelta(days=1)).date())
        dl = yf.download(IRX_TICKER, start=IRX_DL_START, end=end, auto_adjust=False,
                         progress=False)
        if dl is None or dl.empty:
            raise SystemExit("ABORT: %s download returned nothing." % IRX_TICKER)
        close = dl["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.rename("Close").to_csv(a.save_irx, encoding="utf-8")
        print("%s cached to %s" % (IRX_TICKER, a.save_irx))
        if a.irx_csv is None:
            a.irx_csv = a.save_irx

    kw = {}
    if a.out_prefix:
        kw = dict(out_metrics=a.out_prefix + "_metrics.json",
                  out_returns=a.out_prefix + "_returns.csv",
                  out_table=a.out_prefix + "_table.md")
    run(cost_bps=a.cost_bps, irx_csv=a.irx_csv, reps=a.reps, **kw)


if __name__ == "__main__":
    main()
