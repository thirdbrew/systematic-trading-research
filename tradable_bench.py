#!/usr/bin/env python
"""tradable_bench -- a benchmark leg you could actually have held.

WHY THIS EXISTS
---------------
swing_lab.benchmark() is a COSTLESS, DAILY-REBALANCED point-in-time equal weight.
Its own docstring says the comparison is asymmetric and that the asymmetry runs
against the strategy: the benchmark resets ~500 weights every close for free while
the strategy pays 10bp round-trip. For a "should this run live" decision the
benchmark has to be the thing that would otherwise be HELD, so this module
supplies RSP total return instead.

WHAT IS AND IS NOT CHARGED
--------------------------
auto_adjust=True returns the fund's realised total return, which is already NET of
RSP's 0.20%/yr expense ratio and already includes its own internal rebalancing
costs. Do NOT apply cost_bps to this leg -- that would double-charge it. The
strategy legs keep paying cost_bps in swing_lib exactly as before.

WHAT THIS DOES NOT FIX
----------------------
The CELLS still price through yfinance, which cannot price companies that were
acquired or went bankrupt. universe.assert_coverage measures the hole. RSP books
its delistings, so after this swap the benchmark is survivorship-clean and the
candidate is not -- the bias flips to favour the candidate. That is registered as
a known limitation in reports/prereg/swing_slate_tradable_2027.json and must be
reported with any grade, not quietly carried.

NO NEW DOWNLOAD PATH
--------------------
Reuses swing_lab._download_chunk so retry and column-shape handling stay in one
place, per the rule that a second implementation is how a lab and its rail stop
agreeing.
"""
import pandas as pd

import swing_lab

BENCH_TICKER = "RSP"
BENCH_NAME = "rsp_total_return"
FIRST_BAR = "2003-05-01"      # verified 2026-08-31; RSP has no bar before this


def benchmark_tradable(index, ticker=BENCH_TICKER, name=BENCH_NAME):
    """Daily simple returns of `ticker`, reindexed onto `index`.

    `index` is the trading-day index the slate already built, so the benchmark
    is aligned to exactly the days the cells are scored on. Returns a Series
    named `name`, NOT "equal_weight" -- run_slate resolves the column name from
    the registration so the two benchmarks can never be silently swapped.
    """
    idx = pd.DatetimeIndex(index)
    start = idx.min().strftime("%Y-%m-%d")
    end = (idx.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    if idx.min() < pd.Timestamp(FIRST_BAR):
        raise ValueError(
            "%s has no data before %s; the registered window starts %s. "
            "Fix the window in the registration, never the data."
            % (ticker, FIRST_BAR, idx.min().date()))

    # _download_chunk returns (frame, missing_set) and the frame carries
    # MultiIndex (field, ticker) columns. Unpacked here rather than guessed at.
    frame, missing = swing_lab._download_chunk([ticker], start, end)
    if missing:
        raise RuntimeError("%s failed to download: %s" % (ticker, sorted(missing)))
    if frame is None or ("Close", ticker) not in frame.columns:
        raise RuntimeError(
            "%s download returned no ('Close', %r) column; got %s"
            % (ticker, ticker, list(frame.columns)[:6] if frame is not None else None))

    rets = frame[("Close", ticker)].pct_change()
    out = rets.reindex(idx)

    missing = int(out.isna().sum()) - 1          # the first bar is legitimately NaN
    if missing > 0:
        raise RuntimeError(
            "%s is missing %d trading days inside the registered window. A "
            "benchmark with holes is not a benchmark." % (ticker, missing))

    return out.rename(name)
