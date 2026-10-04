"""
Moving-average confirmation filter -- does it screen out the noise trades?
=========================================================================
Idea (user's): don't "bite" on a momentum name that's really just variance --
require price to be ABOVE its N-day moving average (trend confirmation) before
holding it. Names that fail the filter go to cash, so in choppy/bear markets
the book de-risks instead of chasing noise.

Tested HONESTLY:
  * across multiple MA lengths (50/100/200) -- if only one length helps, it's
    overfitting, not a real filter.
  * judged on the ROLLING multi-period metric (win% & worst-case vs equal-
    weight), not a single flattering backtest.

Compares: momentum (no filter), momentum+MA50/100/200, and blend_vm_ew (the
prior best) for reference. A real improvement raises win% and/or shrinks the
worst-case underperformance, consistently across MA lengths.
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


def main():
    print("Fetching S&P 500 + downloading ~15y ...")
    tickers = sorted(set(sp500()) | {"SPY", "BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    # Check the download BEFORE anything depends on it: a rate-limited run loses SPY
    # too, and dies at the dropna below with a KeyError that names pandas, not Yahoo.
    universe.assert_download(raw, label="ma_filter_test.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ("SPY", "BIL")]
    rets_raw = cl.pct_change()
    rets = rets_raw.fillna(0.0)
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    idx = cl.index
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)
    print(f"  {len(stocks)} stocks x {cl.shape[0]} days\n")

    momS = {}
    for d in rebal:
        h = cl[stocks].loc[:d]
        if len(h) < 257:
            continue
        momS[d] = h.iloc[-22] / h.iloc[-253] - 1
    momS = pd.DataFrame(momS).T

    # precompute per-stock "above N-day MA" booleans (daily)
    above = {N: (cl[stocks] > cl[stocks].rolling(N).mean()) for N in (50, 100, 200)}

    def build(k=25, ma=None):
        w = pd.DataFrame(np.nan, index=idx, columns=stocks)
        for d in momS.index:
            s = momS.loc[d].dropna()
            # Point-in-time gate: only names in the index on THIS date may be ranked.
            # Without it the PIT union lets a portfolio hold a company before it joined.
            s = universe.pit_filter(s, d)
            if s.empty:
                continue
            top = s.sort_values(ascending=False).head(k).index
            row = pd.Series(0.0, index=stocks)
            for t in top:
                if ma is None or bool(above[ma].loc[d, t]):
                    row[t] = 1.0 / k         # survivors get 1/k; failures -> cash
            w.loc[d] = row
        w = w.ffill().fillna(0.0)
        cash = (1.0 - w.sum(axis=1)).clip(lower=0)
        turn = w.diff().abs().sum(axis=1).fillna(0)
        return (w.shift(1) * rets[stocks]).sum(axis=1) + cash.shift(1) * bil - turn * COST

    series = {
        "momentum (no filter)": build(),
        "mom + MA50": build(ma=50),
        "mom + MA100": build(ma=100),
        "mom + MA200": build(ma=200),
    }
    # reference: blend_vm_ew
    r_mom = series["momentum (no filter)"]
    rv = r_mom.rolling(126).std() * np.sqrt(252)
    scale = (0.12 / rv).shift(1).clip(0, 2).fillna(1.0)
    r_vm = scale * r_mom - scale.diff().abs().fillna(0) * COST
    series["blend_vm_ew (ref)"] = 0.5 * r_vm + 0.5 * ew

    win = 756  # 3-year
    a0 = idx[252]
    rows = []
    for name, r in series.items():
        d = r.loc[a0:].dropna()
        eq = (1 + d).cumprod()
        sharpe = d.mean() / d.std() * np.sqrt(252)
        mdd = (eq / eq.cummax() - 1).min()
        edge = (roll_sharpe(r, win) - roll_sharpe(ew, win)).dropna().iloc[::21]
        rows.append(dict(strategy=name, Sharpe=sharpe, maxDD=mdd,
                         roll_win=(edge > 0).mean(), roll_worst=edge.min(),
                         exposure=( (series[name] != 0).mean() if False else np.nan)))
    df = pd.DataFrame(rows)
    ew_sharpe = ew.loc[a0:].mean() / ew.loc[a0:].std() * np.sqrt(252)
    d = df.copy()
    d["Sharpe"] = d["Sharpe"].map("{:.2f}".format)
    d["maxDD"] = d["maxDD"].map("{:.0%}".format)
    d["roll_win"] = d["roll_win"].map("{:.0%}".format)
    d["roll_worst"] = d["roll_worst"].map("{:+.2f}".format)
    pd.set_option("display.width", 120)
    print("=" * 78)
    print(f"MA-FILTER TEST  (15y S&P500; equal-weight Sharpe = {ew_sharpe:.2f})")
    print("  roll_win = % of rolling 3y windows beating EW; roll_worst = ugliest window")
    print("=" * 78)
    print(d[["strategy", "Sharpe", "maxDD", "roll_win", "roll_worst"]].to_string(index=False))
    print("\nReal filter = higher Sharpe, shallower maxDD, better roll_worst -- across")
    print("MA lengths (not just one). If MA50/100/200 all help, the effect is robust.")


if __name__ == "__main__":
    main()
