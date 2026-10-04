"""
Richer trend sleeve -- more markets, multiple timeframes (roadmap #1)
====================================================================
The winning 70/30 used a basic trend sleeve (5 ETFs, single 200d rule). Real
managed-futures diversifies across MANY markets and MULTIPLE timeframes. This
tests whether a richer sleeve improves the blend's consistency.

Richer sleeve:
  * 11 markets: US/intl/EM equity, short/mid/long/credit/HY bonds, gold,
    commodities, REITs.
  * multi-timeframe trend score per asset = avg of (price>50d, >100d, >200d MA)
    -> continuous 0..1 exposure (smoother than an on/off 200d switch).
  * monthly rebalance, weight each asset = score / N, remainder cash.

Compares 70/30 with the SIMPLE vs RICHER trend sleeve, vs equity-only and
benchmarks, on rolling-3y win-rate (the honest consistency metric).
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
SIMPLE = ["SPY", "TLT", "GLD", "DBC", "IEF"]
RICH = ["SPY", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC", "VNQ"]


def sp500():
    # Point-in-time: every name that was EVER an index member over the backtest
    # window. The Wikipedia scraper this replaces returned TODAY's members and
    # applied them to all of history, hiding 317 of 820 names (38.7%) -- a universe
    # pre-filtered to survivors. Pair with universe.pit_filter at the ranking step.
    return universe.sp500_union_lookback(15)


def roll_sharpe(r, win):
    return r.rolling(win).mean() / r.rolling(win).std() * np.sqrt(252)


def stat(r, a0):
    d = r.loc[a0:].dropna()
    eq = (1 + d).cumprod()
    return eq.iloc[-1] ** (252 / len(d)) - 1, d.mean() / d.std() * np.sqrt(252), (eq / eq.cummax() - 1).min()


def main():
    print("Fetching S&P 500 + multi-asset ETFs, ~15y ...")
    allass = sorted(set(SIMPLE) | set(RICH))
    tickers = sorted(set(sp500()) | set(allass) | {"BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    # Check the download BEFORE anything depends on it: a rate-limited run loses SPY
    # too, and dies at the dropna below with a KeyError that names pandas, not Yahoo.
    universe.assert_download(raw, label="trend_plus_test.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in allass + ["BIL"]]
    rets = cl.pct_change().fillna(0.0)
    rets_raw = cl.pct_change()
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)
    print(f"  {len(stocks)} stocks + {sum(a in cl for a in RICH)} rich assets x {cl.shape[0]} days\n")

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
    equity = 0.5 * (sc * r_mom - sc.diff().abs().fillna(0) * COST) + 0.5 * ew

    def trend_sleeve(universe, multi):
        assets = [a for a in universe if a in cl.columns]
        # score per asset
        if multi:
            score = sum((cl[assets] > cl[assets].rolling(n).mean()).astype(float) for n in (50, 100, 200)) / 3
        else:
            score = (cl[assets] > cl[assets].rolling(200).mean()).astype(float)
        wgt = pd.DataFrame(np.nan, index=idx, columns=assets)
        for d in rebal:
            if d in score.index:
                wgt.loc[d] = (score.loc[d] / len(assets)).values
        wgt = wgt.ffill().fillna(0.0)
        cashw = (1 - wgt.sum(axis=1)).clip(lower=0)
        return (wgt.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
            - wgt.diff().abs().sum(axis=1).fillna(0) * COST

    trend_simple = trend_sleeve(SIMPLE, multi=False)
    trend_rich = trend_sleeve(RICH, multi=True)

    combos = {
        "equity only": equity,
        "70/30 SIMPLE trend": 0.7 * equity + 0.3 * trend_simple,
        "70/30 RICHER trend": 0.7 * equity + 0.3 * trend_rich,
        "60/40 RICHER trend": 0.6 * equity + 0.4 * trend_rich,
        "SPY buy&hold": rets["SPY"],
        "EqualWeight B&H": ew,
    }
    a0, win = idx[252], 756
    ew_rs = roll_sharpe(ew, win)
    rows = []
    for name, r in combos.items():
        c, s, m = stat(r, a0)
        edge = (roll_sharpe(r, win) - ew_rs).dropna().iloc[::21]
        rows.append([name, c, s, m, (edge > 0).mean(), edge.min()])
    df = pd.DataFrame(rows, columns=["strategy", "CAGR", "Sharpe", "maxDD", "roll_win", "roll_worst"])
    d = df.copy()
    d["CAGR"] = d["CAGR"].map("{:+.1%}".format)
    d["Sharpe"] = d["Sharpe"].map("{:.2f}".format)
    d["maxDD"] = d["maxDD"].map("{:.0%}".format)
    d["roll_win"] = d["roll_win"].map("{:.0%}".format)
    d["roll_worst"] = d["roll_worst"].map("{:+.2f}".format)
    pd.set_option("display.width", 120)
    print("=" * 78)
    print("RICHER TREND SLEEVE TEST  (15y; roll_win/worst = 3y windows vs EqualWeight)")
    print("=" * 78)
    print(d.to_string(index=False))
    print("\nImprovement = RICHER beats SIMPLE on roll_win / Sharpe / maxDD.")


if __name__ == "__main__":
    main()
