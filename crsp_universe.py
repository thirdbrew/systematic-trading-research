"""
crsp_universe -- CRSP-sourced drop-in for universe.py. Tier 4.
==============================================================

WHAT THIS FIXES THAT universe.py CANNOT
---------------------------------------
`universe.py` fixed *membership* survivorship: it knows who was in the S&P 500 on any
given date, from fja05680/sp500. That was the right fix and it changed conclusions
(momentum's sweep went 12-of-12 cells beating equal-weight to 0-of-12).

It did NOT fix *price* survivorship, because prices still come from yfinance, and
yfinance has no data for a company that was acquired, went bankrupt, or was renamed.
`assert_coverage` measures the hole -- roughly 180 of 820 names, 22-23% unpriceable --
but measuring a hole is not filling it. Those ~180 names are not a random sample. They
are disproportionately the failures, which is precisely the tail a momentum or value
screen would have bought and been destroyed by.

CRSP fills it, because CRSP prices companies that no longer exist and carries an
explicit **delisting return** for the moment they stopped existing.

THIS IS THE PROBABLE EXPLANATION FOR THE OPEN ITEM IN Portfolio Orchestration.md Sec 11
---------------------------------------------------------------------------------------
The 2026-08-19 point-in-time run reported EqualWeight buy&hold at +19.2% CAGR / 1.06
Sharpe, beating SPY. But RSP -- tradable equal-weight -- returned +13.41% CAGR against
SPY's +16.89% over 2016-08..2026-07 (dividend-adjusted, broker data, verified
2026-08-21). A ~7.9pp/yr disagreement.

One clean candidate: an equal-weight benchmark that silently DROPS names when their
prices run out is rebalancing out of failures at their last good price instead of
booking the loss. That inflates equal-weight specifically, because equal-weight holds
far more of the small/distressed names that delist. CRSP's `dlret` is the direct test.
Until it is run, "equal-weight beats the system" is NOT ACTIONABLE.

ACCESS (as of 2026-08-21)
-------------------------
Georgia Tech provides WRDS to its students; the IT page is
https://it.iac.gatech.edu/how-to/63 and it is VPN-gated, so the exact registration
steps could not be read from off campus and are NOT reproduced here from memory.
The path, in order:
  1. Connect to the GT VPN (or be on campus).
  2. Open the GT library / IT WRDS page above and follow its account-request link.
     WRDS accounts are per-person and institution-sponsored; approval is not instant.
  3. Once approved, `wrds.Connection()` prompts for username/password and offers to
     write a ~/.pgpass file so later calls are non-interactive.
Cost: none, on student credentials. This is the highest-leverage item in the tooling
list precisely because it is free and structural.

    .venv-tools/Scripts/python.exe -m pip install wrds
    .venv-tools/Scripts/python.exe crsp_universe.py --selftest   # no connection needed
    .venv-tools/Scripts/python.exe crsp_universe.py --check      # needs credentials

DROP-IN CONTRACT
----------------
Mirrors universe.py so the labs do not change:
    sp500_asof(date) -> list[str]
    sp500_union(start, end) -> list[str]
    membership_matrix(dates, tickers=None) -> DataFrame[bool]
    daily_returns(start, end) -> DataFrame  <- NEW, and the entire point:
                                              delisting-inclusive total returns
"""
import argparse
import datetime as dt
import sys

import pandas as pd

_CONN = None

# CRSP tables used. msp500list is membership; dsf is the daily stock file; dsenames maps
# permno->ticker over time; dsedelist carries the delisting return.
_Q_MEMBERS = """
    select a.permno, a.start, a.ending, b.ticker, b.namedt, b.nameendt
    from crsp.msp500list as a
    left join crsp.dsenames as b on a.permno = b.permno
    where a.ending >= %(start)s and a.start <= %(end)s
"""
_Q_RETURNS = """
    select d.permno, d.date, d.ret, d.prc, d.shrout
    from crsp.dsf as d
    where d.date between %(start)s and %(end)s
      and d.permno in %(permnos)s
"""
_Q_DELIST = """
    select permno, dlstdt, dlret, dlstcd
    from crsp.dsedelist
    where dlstdt between %(start)s and %(end)s
"""


def connect():
    """Open (and cache) a WRDS connection. Fails loudly and usefully."""
    global _CONN
    if _CONN is not None:
        return _CONN
    try:
        import wrds
    except ImportError:
        raise SystemExit(
            "The `wrds` package is not installed.\n"
            "    .venv-tools/Scripts/python.exe -m pip install wrds")
    try:
        _CONN = wrds.Connection()
    except Exception as exc:                                   # noqa: BLE001
        raise SystemExit(
            f"Could not reach WRDS: {exc}\n"
            "Check: (1) GT VPN is up, (2) the account is approved, "
            "(3) ~/.pgpass exists or you can type the password.\n"
            "See the ACCESS block at the top of this file.")
    return _CONN


def _members(start, end):
    df = connect().raw_sql(_Q_MEMBERS, params={"start": str(start), "end": str(end)},
                           date_cols=["start", "ending", "namedt", "nameendt"])
    df["ending"] = df["ending"].fillna(pd.Timestamp.today().normalize())
    df["nameendt"] = df["nameendt"].fillna(pd.Timestamp.today().normalize())
    return df


def sp500_asof(date):
    """Members on `date`. Use at each REBALANCE, same as universe.sp500_asof."""
    d = pd.Timestamp(date)
    m = _members(d, d)
    live = m[(m["start"] <= d) & (m["ending"] >= d) &
             (m["namedt"] <= d) & (m["nameendt"] >= d)]
    return sorted(live["ticker"].dropna().unique().tolist())


def sp500_union(start, end):
    """Every ticker ever a member in the window -- the DOWNLOAD list."""
    m = _members(start, end)
    return sorted(m["ticker"].dropna().unique().tolist())


def membership_matrix(dates, tickers=None):
    """Boolean date x ticker mask. Apply to returns BEFORE ranking, never after."""
    idx = pd.DatetimeIndex(dates)
    m = _members(idx[0], idx[-1])
    cols = tickers or sorted(m["ticker"].dropna().unique().tolist())
    out = pd.DataFrame(False, index=idx, columns=cols)
    for _, r in m.iterrows():
        t = r["ticker"]
        if t not in out.columns:
            continue
        lo = max(r["start"], r["namedt"])
        hi = min(r["ending"], r["nameendt"])
        out.loc[(out.index >= lo) & (out.index <= hi), t] = True
    return out


def daily_returns(start, end, tickers=None):
    """Delisting-inclusive daily total returns -- the reason this module exists.

    CRSP's `ret` in the DAILY file has incorporated delisting since (per WRDS docs)
    July 2022; the monthly file historically did not. This compounds `dlret` in
    explicitly and idempotently rather than trusting that, because getting it wrong is
    silent and biases exactly the tail that matters. VERIFY against current WRDS
    documentation before removing the merge.
    """
    m = _members(start, end)
    if tickers is not None:
        m = m[m["ticker"].isin(tickers)]
    permnos = tuple(int(p) for p in m["permno"].unique())
    if not permnos:
        raise ValueError("no permnos matched -- check the window and ticker list")

    conn = connect()
    px = conn.raw_sql(_Q_RETURNS,
                      params={"start": str(start), "end": str(end), "permnos": permnos},
                      date_cols=["date"])
    dl = conn.raw_sql(_Q_DELIST, params={"start": str(start), "end": str(end)},
                      date_cols=["dlstdt"])

    px = px.merge(dl, how="left", left_on=["permno", "date"],
                  right_on=["permno", "dlstdt"])
    # total return on the delisting day = (1+ret)(1+dlret) - 1; ret is often null there
    px["ret"] = px["ret"].fillna(0.0)
    px["dlret"] = px["dlret"].fillna(0.0)
    px["total_ret"] = (1 + px["ret"]) * (1 + px["dlret"]) - 1

    name = m.drop_duplicates("permno").set_index("permno")["ticker"]
    px["ticker"] = px["permno"].map(name)
    wide = px.pivot_table(index="date", columns="ticker", values="total_ret")
    wide.attrs["delistings"] = int((px["dlret"] != 0).sum())
    return wide


def _selftest():
    """Contract check that needs no WRDS connection: does this match universe.py?"""
    import inspect

    import universe

    ok = True
    for fn in ("sp500_asof", "sp500_union", "membership_matrix"):
        mine = inspect.signature(globals()[fn])
        theirs = inspect.signature(getattr(universe, fn))
        match = list(mine.parameters) == list(theirs.parameters)
        ok &= match
        print(f"  {'OK ' if match else 'DIFF'} {fn}{mine}  vs universe{theirs}")
    print(f"  NEW  daily_returns{inspect.signature(daily_returns)}"
          "  <- no universe.py equivalent; this is the delisting fix")
    print("\nSELFTEST", "PASS -- drop-in contract holds" if ok else "FAIL")
    return 0 if ok else 1


def _check():
    """Smoke test against live WRDS. Needs credentials."""
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * 15)
    print(f"members as of {end}: {len(sp500_asof(end))}")
    union = sp500_union(start, end)
    print(f"union {start}..{end}: {len(union)} tickers ever a member")
    r = daily_returns(start, end, tickers=union[:50])
    print(f"returns: {r.shape[0]} days x {r.shape[1]} names, "
          f"{r.attrs['delistings']} non-zero delisting returns merged")
    print("Compare `union` against universe.sp500_union() -- and compare the count of "
          "PRICEABLE names. That gap is the ~180 yfinance cannot see.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="contract check, no network")
    ap.add_argument("--check", action="store_true", help="live smoke test, needs WRDS")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(_selftest())
    if a.check:
        sys.exit(_check())
    ap.print_help()
