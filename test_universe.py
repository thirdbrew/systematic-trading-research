#!/usr/bin/env python
"""Tests for universe.py. Run: python test_universe.py (not pytest).

Exists because fifteen scripts each carried a copy of a Wikipedia scraper that returned
TODAY's S&P 500 and applied it to fifteen years of history. Every momentum and factor
result in this repo was therefore computed inside a universe pre-filtered to survivors --
over the 15y window that hid 317 of 820 names.

The two halves of the fix have to be tested together, because each alone swaps one bias for
another: sp500_union (download everything ever a member) removes survivorship, and
pit_filter (rank only members-on-the-day) stops the union from letting a portfolio hold a
company before it joined. Cases 3 and 4 are those two halves.

Offline: reads only the vendored CSV, never the network.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import universe  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


def main():
    print("universe.py -- point-in-time membership tests")
    print("-" * 62)

    # --- 1. the vendored data is present and sane -------------------------------------
    check("PIT csv is vendored", os.path.exists(universe.PIT_CSV))
    check("provenance file ships beside it",
          os.path.exists(universe.PIT_CSV.replace(".csv", ".SOURCE.txt")))

    # --- 2. membership counts look like an S&P *500* on every probe date --------------
    for probe in ["2011-01-03", "2015-06-30", "2020-03-16", "2024-01-02"]:
        n = len(universe.sp500_asof(probe))
        check(f"~500 members on {probe}", 480 <= n <= 520, f"got {n}")

    # --- 3. the union is strictly bigger than today -- that surplus IS the fix ---------
    u = universe.sp500_union("2011-08-22", "2026-08-18")
    cur = universe.sp500_current()
    check("union over 15y exceeds current membership", len(u) > len(cur),
          f"union={len(u)} current={len(cur)}")
    d = universe.survivorship_delta("2011-08-22", "2026-08-18")
    check("the old scraper dropped a material share of the universe",
          d["dropped_pct"] > 25, f"{d['dropped_pct']:.1f}%")
    check("every current member is inside the union", set(cur) <= set(u))

    # A name that left the index must be in the union but not in today's list. AABA
    # (ex-Yahoo) is exactly the kind of name a survivor-only universe silently deletes.
    hist = universe.sp500_union("2000-01-01", "2026-08-18")
    check("a delisted ex-member survives in the union", "AABA" in hist)
    check("...and is absent from current membership", "AABA" not in cur)

    # --- 4. the ranking gate stops the union causing the opposite bias -----------------
    # ABNB joined the index in 2023; it must not be rankable in 2015.
    s = pd.Series({"AAPL": 0.5, "ABNB": 0.9, "MSFT": 0.3})
    early = universe.pit_filter(s, "2015-06-30")
    check("pit_filter drops a name that had not joined yet", "ABNB" not in early.index,
          list(early.index))
    check("...while keeping the names that had", "AAPL" in early.index)
    late = universe.pit_filter(s, "2026-06-01")
    check("pit_filter keeps it once it has joined", "ABNB" in late.index, list(late.index))
    check("pit_filter preserves values, not just keys",
          float(early["AAPL"]) == 0.5)
    check("pit_filter never invents a name",
          set(universe.pit_filter(s, "2026-06-01").index) <= set(s.index))

    # --- 5. spells with gaps: a name that left and came back ---------------------------
    spells = universe._spells()
    multi = spells["ticker"].value_counts()
    re_entrant = multi[multi > 1].index[0]
    check("re-entering tickers are modelled as separate spells",
          (multi > 1).sum() >= 40, f"{(multi > 1).sum()} tickers")
    rows = spells[spells["ticker"] == re_entrant].sort_values("start_date")
    gap_start = rows.iloc[0]["end_date"]
    if pd.notna(gap_start):
        out = universe.sp500_asof(gap_start)
        check(f"{re_entrant} is absent during its gap", re_entrant not in out)

    # --- 6. yfinance symbol convention -------------------------------------------------
    check("class shares are dashed for yfinance, not dotted",
          "BRK-B" in cur and "BRK.B" not in cur)

    # --- 7. membership_matrix agrees with sp500_asof ------------------------------------
    dates = pd.DatetimeIndex(["2015-06-30", "2020-03-16"])
    m = universe.membership_matrix(dates, ["AAPL", "ABNB", "AABA"])
    check("matrix agrees with asof (AAPL 2015)", bool(m.loc[dates[0], "AAPL"]))
    check("matrix agrees with asof (ABNB 2015)", not bool(m.loc[dates[0], "ABNB"]))

    # --- 8. coverage_report states the residual bias rather than hiding it --------------
    rep = universe.coverage_report(["A", "B", "C"], ["A", "B"], label="t")
    check("coverage_report counts what could not be priced", "1" in rep and "66.7%" in rep,
          rep)
    check("coverage_report names the residual bias out loud",
          "residual survivorship bias" in rep)

    # --- 9. the refusals themselves -----------------------------------------------------
    # ADDED 2026-09-02 from generated mutation testing. Both guards WORK and neither had a
    # test: disabling either one turned nothing red. `assert_coverage` is the guard that
    # refused the 23-year window and produced this project's power-vs-coverage finding --
    # with it off, a 25% universe comes back as the float 0.25 and every downstream
    # computation proceeds on a quarter of the names.
    try:
        universe.assert_coverage({"AAA"}, min_frac=0.7, union={"AAA", "B", "C", "D"})
        check("coverage below the floor is REFUSED", False, "returned instead of raising")
    except RuntimeError as exc:
        check("coverage below the floor is REFUSED", True)
        check("...and the message names the floor and the count",
              "70%" in str(exc) and "1 of 4" in str(exc), str(exc)[:90])

    # and it must still let a good download through, or the guard is only an off switch
    got = universe.assert_coverage({"A", "B", "C"}, min_frac=0.7,
                                   union={"A", "B", "C", "D"})
    check("coverage at or above the floor is allowed through", abs(got - 0.75) < 1e-9,
          f"got {got!r}")

    # assert_download: a REAL Close block that simply lacks the benchmark. The point of
    # constructing it properly is that the earlier "no usable Close block" check must NOT
    # be what fires -- the first attempt at this probe tripped that instead and proved
    # nothing, while looking like it had passed.
    cols = pd.MultiIndex.from_product([["Close"], ["AAA", "BBB"]])
    raw = pd.DataFrame([[1.0, 2.0], [1.1, 2.1]], columns=cols,
                       index=pd.bdate_range("2026-01-01", periods=2))
    try:
        universe.assert_download(raw, required=("SPY",), min_frac=0.0)
        check("a download missing the benchmark is REFUSED", False, "returned instead")
    except RuntimeError as exc:
        check("a download missing the benchmark is REFUSED", True)
        check("...and names the missing ticker", "SPY" in str(exc), str(exc)[:90])

    print("-" * 62)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
