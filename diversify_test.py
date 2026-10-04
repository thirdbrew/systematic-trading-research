"""
Diversification test -- does adding an uncorrelated sleeve improve things?
=========================================================================
The one real "free lunch" is combining return streams that don't move together.
We take our best equity strategy (blend_vm_ew) and add a managed-futures-style
TREND sleeve across asset classes (stocks/bonds/gold/commodities): hold each
asset only while it's above its 200-day MA, else cash. Trend-following is
historically uncorrelated to equities and provides "crisis alpha".

Test: does blending equity + trend raise the rolling win-rate vs buy & hold
and shrink the worst-case, versus equity alone? Judged on rolling 3y windows,
the honest consistency metric. Net of costs; causal.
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
ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]   # stocks, long+mid bonds, gold, commodities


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
    cagr = (eq.iloc[-1]) ** (252 / len(d)) - 1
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
    universe.assert_download(raw, label="diversify_test.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ASSETS + ["BIL"]]
    rets = cl.pct_change().fillna(0.0)
    rets_raw = cl.pct_change()
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)
    print(f"  {len(stocks)} stocks + {sum(a in cl for a in ASSETS)} assets x {cl.shape[0]} days\n")

    # ---- equity sleeve: blend_vm_ew ----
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
        row = pd.Series(0.0, index=stocks)
        row[s.sort_values(ascending=False).head(25).index] = 1 / 25
        w.loc[d] = row
    w = w.ffill().fillna(0.0)
    r_mom = (w.shift(1) * rets[stocks]).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST
    rv = r_mom.rolling(126).std() * np.sqrt(252)
    scale = (0.12 / rv).shift(1).clip(0, 2).fillna(1.0)
    r_vm = scale * r_mom - scale.diff().abs().fillna(0) * COST
    equity = 0.5 * r_vm + 0.5 * ew

    # ---- trend sleeve: each asset long while > its 200d MA, else cash; equal weight ----
    assets = [a for a in ASSETS if a in cl.columns]
    sig = pd.DataFrame(0.0, index=idx, columns=assets)
    for a in assets:
        sig[a] = (cl[a] > cl[a].rolling(200).mean()).astype(float)
    sigw = sig.div(len(assets))                          # equal weight across assets
    cashw = 1.0 - sigw.sum(axis=1)
    trend = (sigw.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
        - sigw.diff().abs().sum(axis=1).fillna(0) * COST

    combos = {
        "equity only (blend_vm_ew)": equity,
        "trend sleeve only": trend,
        "70% equity / 30% trend": 0.7 * equity + 0.3 * trend,
        "60% equity / 40% trend": 0.6 * equity + 0.4 * trend,
        "50% equity / 50% trend": 0.5 * equity + 0.5 * trend,
        "SPY buy&hold": rets["SPY"],
        "EqualWeight B&H": ew,
    }

    # correlation of the two sleeves (the point of diversifying)
    corr = pd.concat([equity, trend], axis=1).dropna().corr().iloc[0, 1]
    print(f"Correlation between equity sleeve and trend sleeve: {corr:+.2f}  "
          f"(low/negative = good diversifier)\n")

    a0 = idx[252]
    win = 756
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
    print("=" * 80)
    print("DIVERSIFICATION TEST  (15y; roll_win/worst = 3y windows vs EqualWeight)")
    print("=" * 80)
    print(d.to_string(index=False))
    print("\nGoal: a blend with HIGHER Sharpe, shallower maxDD, and better roll_worst")
    print("than equity alone -- that's diversification actually earning its keep.")


if __name__ == "__main__":
    main()
