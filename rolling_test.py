"""
Rolling multi-period robustness -- how OFTEN does the improved method win?
=========================================================================
improve.py showed blend_vm_ew passed a single 2-way split. That's encouraging
but it's only two samples. This slides a window across all 15 years and asks:
in what FRACTION of rolling windows does the strategy beat equal-weight on
Sharpe? A real edge wins a clear majority; a lucky one is a coin flip.

Reports for blend_vm_ew (the improved method) AND plain momentum (baseline),
over rolling 1-year and 3-year windows sampled monthly:
  win%     share of windows with positive Sharpe edge vs equal-weight
  mean/med average and median edge
  p10/worst the bad cases -- how ugly does the worst stretch get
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


def sp500():
    # Point-in-time: every name that was EVER an index member over the backtest
    # window. The Wikipedia scraper this replaces returned TODAY's members and
    # applied them to all of history, hiding 317 of 820 names (38.7%) -- a universe
    # pre-filtered to survivors. Pair with universe.pit_filter at the ranking step.
    return universe.sp500_union_lookback(15)


def roll_sharpe(r, win):
    return r.rolling(win).mean() / r.rolling(win).std() * np.sqrt(252)


def summarize(edge, win, step=21):
    e = edge.dropna().iloc[::step]      # sample monthly to cut overlap
    return dict(n=len(e), winpct=(e > 0).mean(), mean=e.mean(),
                med=e.median(), p10=e.quantile(0.10), worst=e.min(), best=e.max())


def main():
    print("Fetching S&P 500 + downloading ~15y ...")
    tickers = sorted(set(sp500()) | {"SPY", "BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    # Check the download BEFORE anything depends on it: a rate-limited run loses SPY
    # too, and dies at the dropna below with a KeyError that names pandas, not Yahoo.
    universe.assert_download(raw, label="rolling_test.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ("SPY", "BIL")]
    rets_raw = cl.pct_change()
    rets = rets_raw.fillna(0.0)
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    idx = cl.index
    print(f"  {len(stocks)} stocks x {cl.shape[0]} days\n")

    momS = {}
    for d in rebal:
        h = cl[stocks].loc[:d]
        if len(h) < 257:
            continue
        momS[d] = h.iloc[-22] / h.iloc[-253] - 1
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
        row[s.sort_values(ascending=False).head(25).index] = 1.0 / min(25, len(s))
        w.loc[d] = row
    w = w.ffill().fillna(0.0)
    turn = w.diff().abs().sum(axis=1).fillna(0)
    r_mom = (w.shift(1) * rets[stocks]).sum(axis=1) - turn * COST

    ew = rets_raw[stocks].mean(axis=1)
    rv = r_mom.rolling(126).std() * np.sqrt(252)
    scale = (0.12 / rv).shift(1).clip(0, 2).fillna(1.0)
    r_vm = scale * r_mom - scale.diff().abs().fillna(0) * COST
    blend = 0.5 * r_vm + 0.5 * ew

    for win, lbl in [(252, "1-year"), (756, "3-year")]:
        es_blend = roll_sharpe(blend, win) - roll_sharpe(ew, win)
        es_mom = roll_sharpe(r_mom, win) - roll_sharpe(ew, win)
        b, m = summarize(es_blend, win), summarize(es_mom, win)
        print("=" * 72)
        print(f"ROLLING {lbl} WINDOWS  (Sharpe edge vs EqualWeight, {b['n']} samples)")
        print("=" * 72)
        tab = pd.DataFrame([
            dict(method="blend_vm_ew (improved)", **{k: b[k] for k in ["winpct", "mean", "med", "p10", "worst", "best"]}),
            dict(method="momentum (baseline)", **{k: m[k] for k in ["winpct", "mean", "med", "p10", "worst", "best"]}),
        ])
        tab["winpct"] = tab["winpct"].map("{:.0%}".format)
        for c in ["mean", "med", "p10", "worst", "best"]:
            tab[c] = tab[c].map("{:+.2f}".format)
        print(tab.to_string(index=False))
        print()

    print("winpct = share of windows beating equal-weight on Sharpe (want a clear majority).")
    print("p10/worst = the unlucky stretches -- how often/much it lags in bad periods.")


if __name__ == "__main__":
    main()
