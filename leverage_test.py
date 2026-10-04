"""
Leverage test -- is switching to margin (for leverage) actually worth it?
========================================================================
Takes the 70/30 equity+trend system and applies leverage L, charged realistic
MARGIN INTEREST on the borrowed portion (~6.5%/yr, a typical retail-broker rate). Answers: does
levering the high-Sharpe strategy beat SPY on RAW return, and at what drawdown?

  levered_daily = L * strat_daily - (L-1) * (margin_rate / 252)

Reports CAGR / Sharpe / maxDD per leverage level vs SPY buy & hold, so the
margin decision is made on numbers, not vibes. Net of trading + borrow cost.
"""

import io
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf
import warnings

import universe

warnings.filterwarnings("ignore")
COST = 0.0005
MARGIN_RATE = 0.065
ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]


def sp500():
    # Point-in-time: every name that was EVER an index member over the backtest
    # window. The Wikipedia scraper this replaces returned TODAY's members and
    # applied them to all of history, hiding 317 of 820 names (38.7%) -- a universe
    # pre-filtered to survivors. Pair with universe.pit_filter at the ranking step.
    return universe.sp500_union_lookback(15)


def stat(r, a0):
    d = r.loc[a0:].dropna()
    eq = (1 + d).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(d)) - 1
    sharpe = d.mean() / d.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    return cagr, sharpe, mdd


def main():
    print("Fetching S&P 500 + assets, ~15y ...")
    tickers = sorted(set(sp500()) | set(ASSETS) | {"BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    # Check the download BEFORE anything depends on it: a rate-limited run loses SPY
    # too, and dies at the dropna below with a KeyError that names pandas, not Yahoo.
    universe.assert_download(raw, label="leverage_test.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ASSETS + ["BIL"]]
    rets = cl.pct_change().fillna(0.0)
    rets_raw = cl.pct_change()
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)

    # equity sleeve blend_vm_ew
    momS = {}
    for d in rebal:
        hh = cl[stocks].loc[:d]
        if len(hh) < 257:
            continue
        momS[d] = hh.iloc[-22] / hh.iloc[-253] - 1
    momS = pd.DataFrame(momS).T
    w = pd.DataFrame(np.nan, index=idx, columns=stocks)
    for d in momS.index:
        s = momS.loc[d].dropna()
        # Point-in-time gate: only names in the index on THIS date may be ranked.
        # Without it the PIT union lets a portfolio hold a company before it joined.
        s = universe.pit_filter(s, d)
        if s.empty:
            continue
        row = pd.Series(0.0, index=stocks); row[s.sort_values(ascending=False).head(25).index] = 1 / 25
        w.loc[d] = row
    w = w.ffill().fillna(0.0)
    r_mom = (w.shift(1) * rets[stocks]).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST
    rv = r_mom.rolling(126).std() * np.sqrt(252)
    sc = (0.12 / rv).shift(1).clip(0, 2).fillna(1.0)
    r_vm = sc * r_mom - sc.diff().abs().fillna(0) * COST
    equity = 0.5 * r_vm + 0.5 * ew

    # trend sleeve
    assets = [a for a in ASSETS if a in cl.columns]
    sig = pd.DataFrame({a: (cl[a] > cl[a].rolling(200).mean()).astype(float) for a in assets})
    sigw = sig.div(len(assets))
    cashw = 1 - sigw.sum(axis=1)
    trend = (sigw.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
        - sigw.diff().abs().sum(axis=1).fillna(0) * COST
    combo = 0.7 * equity + 0.3 * trend

    a0 = idx[252]
    print(f"  margin rate assumed {MARGIN_RATE:.1%}/yr\n")
    print("=" * 64)
    print("LEVERAGE on 70/30 system, net of margin interest")
    print("=" * 64)
    c, s, m = stat(rets["SPY"], a0)
    print(f"  {'SPY buy&hold':<20}{c:>8.1%} CAGR  {s:>5.2f} Sharpe  {m:>6.0%} maxDD")
    print("  " + "-" * 60)
    for L in [1.0, 1.25, 1.5, 1.75, 2.0]:
        lr = L * combo - (L - 1) * (MARGIN_RATE / 252)
        c, s, m = stat(lr, a0)
        beat = "beats SPY" if c > stat(rets["SPY"], a0)[0] else ""
        print(f"  {'70/30 x'+str(L):<20}{c:>8.1%} CAGR  {s:>5.2f} Sharpe  {m:>6.0%} maxDD  {beat}")
    print("\n  Higher L: more return but proportionally more drawdown; Sharpe ~flat")
    print("  (margin interest is a constant drag). A margin call can force-sell at the bottom.")


if __name__ == "__main__":
    main()
