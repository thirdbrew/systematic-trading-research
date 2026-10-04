#!/usr/bin/env python
"""Tests for swing_lab.py. Run: python test_swing_lab.py (not pytest).

Offline: no network. Only the pure functions are covered here -- load_panel
downloads and is exercised by the Step 3 smoke test instead.
"""
import sys

import pandas as pd

import swing_lab
import universe

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


def test_benchmark():
    print("\n[1] equal-weight benchmark -- members only")
    idx = pd.date_range("2021-01-04", periods=3, freq="B")
    closes = pd.DataFrame({
        "A": [100.0, 110.0, 110.0],   # +10% on bar 1
        "B": [100.0, 100.0, 100.0],   # flat
        "C": [100.0,  90.0,  90.0],   # -10% on bar 1, NOT a member
    }, index=idx)

    members = dict((d, set(["A", "B"])) for d in idx)
    b = swing_lab.benchmark(closes, members)
    check("averages members only (C's -10% excluded)",
          abs(float(b.iloc[1]) - 0.05) < 1e-12, "got %r" % float(b.iloc[1]))

    members_all = dict((d, set(["A", "B", "C"])) for d in idx)
    b2 = swing_lab.benchmark(closes, members_all)
    check("including the non-member changes the answer (proves the filter binds)",
          abs(float(b2.iloc[1]) - 0.0) < 1e-12, "got %r" % float(b2.iloc[1]))

    check("first bar has no return", abs(float(b.iloc[0])) < 1e-12)
    check("length matches the panel", len(b) == len(idx))


def test_benchmark_is_daily_rebalanced_not_buy_and_hold():
    """The construction must be DAILY-REBALANCED equal weight, and say so.

    This is the test that would have caught the old docstring, which called the
    series "Equal-weight buy-and-hold of the point-in-time index" while the code
    four lines below took a daily cross-sectional mean of returns. Those are
    different portfolios. The panel here is built so they DISAGREE, so the
    assertion cannot be satisfied by both:

        A: 100 -> 200 -> 100   (+100%, then -50%)
        B: 100 -> 100 -> 100   (flat)

    Daily rebalance: mean(+1.00, 0) = +0.50 on bar 1, mean(-0.50, 0) = -0.25 on
    bar 2. Terminal wealth 1.50 * 0.75 = 1.125 -- the classic rebalancing bonus.
    Buy-and-hold: the basket is back where it started, terminal wealth 1.000.
    """
    print("\n[2] benchmark is a DAILY REBALANCE, not buy-and-hold")
    idx = pd.date_range("2021-01-04", periods=3, freq="B")
    closes = pd.DataFrame({
        "A": [100.0, 200.0, 100.0],
        "B": [100.0, 100.0, 100.0],
    }, index=idx)
    members = dict((d, set(["A", "B"])) for d in idx)
    b = swing_lab.benchmark(closes, members)

    check("bar 1 is the daily-rebalanced +0.50",
          abs(float(b.iloc[1]) - 0.50) < 1e-12, "got %r" % float(b.iloc[1]))
    check("bar 2 is the daily-rebalanced -0.25",
          abs(float(b.iloc[2]) + 0.25) < 1e-12, "got %r" % float(b.iloc[2]))

    wealth = float((1.0 + b).prod())
    check("compounds to the 1.125 rebalancing bonus, NOT buy-and-hold's 1.000",
          abs(wealth - 1.125) < 1e-12, "got %r" % wealth)
    check("and is therefore NOT equal to buy-and-hold",
          abs(wealth - 1.0) > 1e-6, "buy-and-hold and daily rebalance agreed; "
          "the panel no longer discriminates and this test proves nothing")

    doc = (swing_lab.benchmark.__doc__ or "")
    check("docstring names the construction 'DAILY-REBALANCED'",
          "DAILY-REBALANCED" in doc, "docstring: %r" % doc[:120])
    check("docstring no longer claims buy-and-hold as the construction",
          "buy-and-hold of the point-in-time" not in doc.lower(),
          "docstring still labels this buy-and-hold")


def test_benchmark_is_costless():
    """No cost term anywhere -- assert it, so a reader is never told otherwise.

    benchmark() takes no cost_bps argument and charges nothing, despite resetting
    ~500 weights every close. A constant-return panel must come back EXACTLY at
    that return with no drag; if a cost were ever added, this pins that it has to
    be a deliberate, visible change rather than a silent one.
    """
    print("\n[3] benchmark charges nothing -- and the docstring admits it")
    idx = pd.date_range("2021-01-04", periods=5, freq="B")
    lvl = [100.0 * (1.01 ** i) for i in range(5)]
    closes = pd.DataFrame({"A": lvl, "B": lvl, "C": lvl}, index=idx)
    members = dict((d, set(["A", "B", "C"])) for d in idx)
    b = swing_lab.benchmark(closes, members)
    drag = [abs(float(v) - 0.01) for v in b.iloc[1:]]
    check("every bar returns exactly +1.00 pct with zero drag", max(drag) < 1e-12,
          "worst deviation %r" % max(drag))

    import inspect
    src = inspect.getsource(swing_lab.benchmark)
    body = src.split('"""')[2] if src.count('"""') >= 2 else src
    check("no cost term in the function body",
          "cost" not in body.lower(), "found a cost term in the body: %r" % body)
    check("signature takes no cost argument",
          "cost" not in str(inspect.signature(swing_lab.benchmark)),
          "signature: %s" % inspect.signature(swing_lab.benchmark))
    doc = (swing_lab.benchmark.__doc__ or "")
    check("docstring warns the series is NOT tradable",
          "not tradable" in doc.lower(), "docstring: %r" % doc[:200])
    check("docstring names it COSTLESS",
          "costless" in doc.lower(), "docstring: %r" % doc[:200])


def test_spy_never_a_member():
    """SPY is a download sentinel, not an index constituent -- lock it down.

    load_panel builds members[d] with universe.pit_filter(row, d) where `row`
    is indexed by every downloaded column, SPY included. This exercises that
    exact call (reads the local PIT csv, no network) across a spread of dates
    so a future universe-data change cannot quietly make the benchmark's own
    sentinel eligible to compete in the equal-weight average.
    """
    print("\n[4] SPY sentinel invariant -- must never enter a members set")
    candidates = pd.Series(1.0, index=["SPY", "AAPL", "MSFT", "XOM"])
    dates = [pd.Timestamp("2015-06-30"), pd.Timestamp("2020-03-16"),
             pd.Timestamp("2026-08-25")]
    for d in dates:
        filtered = universe.pit_filter(candidates, d)
        check("SPY excluded from pit_filter on %s" % d.date(),
              "SPY" not in set(filtered.index), "got %r" % sorted(filtered.index))

    # Belt-and-suspenders: SPY has never been an S&P 500 constituent spell in
    # the PIT file at all, over the entire history it covers.
    wide_union = universe.sp500_union("1990-01-01", "2035-01-01")
    check("SPY absent from the full PIT union",
          "SPY" not in set(wide_union), "got SPY in a union of %d tickers" % len(wide_union))


def main():
    print("swing_lab tests")
    test_benchmark()
    test_benchmark_is_daily_rebalanced_not_buy_and_hold()
    test_benchmark_is_costless()
    test_spy_never_a_member()
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
