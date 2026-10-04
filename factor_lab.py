"""
Factor Lab -- Tier 1 & 2 edge tests on a BROAD universe
=======================================================
Re-runs the head-to-head on the full S&P 500 (via --sp500) instead of a
hand-picked winners list, to strip out the selection bias that made
equal-weight-and-hold look unbeatable. Honest caveat: the *current* S&P 500
still has mild survivorship bias (firms that went bust/delisted are gone), but
it removes the egregious "I chose the winners" bias -- it's the practical
retail-grade unbiased-ish test.

Strategies (all long-only, monthly rebalance, causal, net of cost):
  mom_12_1      cross-sectional 12-1 momentum, hold top-K
  low_vol       lowest-volatility names
  multifactor   z(momentum)+z(low-vol), trend-filtered, top-K
  multi_voltgt  multifactor with volatility targeting (~15% vol)
  multi_regime  multifactor, flee to BIL when SPY < 200d MA
  multi_lev1.3  multifactor levered 1.3x (illustrative; needs margin)
Benchmarks: SPY buy&hold, equal-weight buy&hold of the universe.

Handles stocks with partial history: a name without enough lookback at a given
rebalance simply scores NaN and is excluded -- no global row-dropping.
"""

import argparse
import io
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

import universe

warnings.filterwarnings("ignore")

DEFENSIVE = ["BIL", "TLT", "GLD"]
COST = 0.0005
TARGET_VOL = 0.15

FALLBACK = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "JPM", "XOM", "WMT", "DIS"]


def sp500_tickers():
    # Point-in-time union over the backtest window. This function kept its own copy of the
    # Wikipedia scraper under a different name from the other twelve, which is why the
    # 2026-08-19 sweep missed it -- a refactor that matches on a name only fixes the files
    # that agreed on the name.
    return universe.sp500_union_lookback(10)


def metrics(dret):
    dret = dret.dropna()
    if len(dret) < 252:
        return dict(total=np.nan, cagr=np.nan, sharpe=np.nan, maxdd=np.nan)
    eq = (1 + dret).cumprod()
    total = eq.iloc[-1] - 1
    yrs = len(dret) / 252
    cagr = (1 + total) ** (1 / yrs) - 1 if total > -1 else -1
    sharpe = dret.mean() / dret.std() * np.sqrt(252) if dret.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    return dict(total=total, cagr=cagr, sharpe=sharpe, maxdd=dd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sp500", action="store_true")
    p.add_argument("--tickers", nargs="*", default=FALLBACK)
    p.add_argument("--k", type=int, default=20, help="how many names to hold")
    p.add_argument("--period", default="10y")
    args = p.parse_args()

    if args.sp500:
        try:
            stocks0 = sp500_tickers()
            print(f"Fetched {len(stocks0)} S&P 500 tickers.")
        except Exception as e:
            print(f"S&P 500 fetch failed ({str(e)[:120]}); using fallback list.")
            stocks0 = args.tickers
    else:
        stocks0 = args.tickers

    tickers = sorted(set(stocks0) | set(DEFENSIVE) | {"SPY"})
    print(f"Downloading {len(tickers)} tickers, {args.period} (this can take a minute) ...")
    raw = yf.download(tickers, period=args.period, interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    cl = raw["Close"].dropna(axis=1, how="all")
    if "SPY" not in cl:
        print("No SPY data; aborting."); return
    cl = cl.dropna(subset=["SPY"])                      # only require the benchmark
    stocks = [s for s in stocks0 if s in cl.columns]
    rets_raw = cl.pct_change()
    rets = rets_raw.fillna(0.0)
    print(f"  {len(stocks)} stocks usable x {cl.shape[0]} days, holding top {args.k}\n")

    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)

    mom, lowv, trend = {}, {}, {}
    for d in rebal:
        h = cl[stocks].loc[:d]
        if len(h) < 260:
            continue
        mom[d] = h.iloc[-22] / h.iloc[-252] - 1                 # 12-1 momentum (NaN if young)
        lowv[d] = -rets_raw[stocks].loc[:d].iloc[-126:].std()
        trend[d] = h.iloc[-1] > h.iloc[-200:].mean()
    mom, lowv, trend = pd.DataFrame(mom).T, pd.DataFrame(lowv).T, pd.DataFrame(trend).T

    def z(df):
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)

    score = {"mom_12_1": mom, "low_vol": lowv,
             "multifactor": (z(mom) + z(lowv)).where(trend)}

    def weights(sc, k):
        w = pd.DataFrame(np.nan, index=cl.index, columns=stocks)
        for d in sc.index:
            s = sc.loc[d].dropna()
            # Point-in-time gate: only names in the index on THIS date may be ranked.
            # Missing here until 2026-08-19, and the omission was loud -- mom_12_1 printed
            # +38.6% CAGR / Sharpe 1.15 against an EqualWeight 0.89, while robustness.py on
            # the same corrected universe had momentum at 0.75 vs 1.06. The union without
            # this gate lets a portfolio rank companies before they joined the index.
            s = universe.pit_filter(s, d)
            if s.empty:
                continue
            row = pd.Series(0.0, index=stocks)
            row[s.sort_values(ascending=False).head(k).index] = 1.0 / min(k, len(s))
            w.loc[d] = row
        return w.ffill().fillna(0.0)

    def port(w):
        turn = w.diff().abs().sum(axis=1).fillna(0)
        return (w.shift(1) * rets[stocks]).sum(axis=1) - turn * COST

    r_mom = port(weights(score["mom_12_1"], args.k))
    r_low = port(weights(score["low_vol"], args.k))
    r_multi = port(weights(score["multifactor"], args.k))

    rv = r_multi.rolling(20).std() * np.sqrt(252)
    lev = (TARGET_VOL / rv).shift(1).clip(0, 2).fillna(1.0)
    r_voltgt = lev * r_multi

    spy = cl["SPY"]
    on = (spy > spy.rolling(200).mean()).shift(1).fillna(False)
    defret = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=rets.index)
    r_regime = r_multi.where(on, defret)
    r_lev = r_multi * 1.3

    ew = rets_raw[stocks].mean(axis=1)                          # only existing names each day
    out = {
        "SPY buy&hold": metrics(rets["SPY"]),
        "EqualWeight B&H": metrics(ew),
        "mom_12_1": metrics(r_mom),
        "low_vol": metrics(r_low),
        "multifactor": metrics(r_multi),
        "multi_voltgt": metrics(r_voltgt),
        "multi_regime": metrics(r_regime),
        "multi_lev1.3": metrics(r_lev),
    }
    df = pd.DataFrame(out).T.sort_values("sharpe", ascending=False)
    d = df.copy()
    d["total"] = d["total"].map("{:+.0%}".format)
    d["cagr"] = d["cagr"].map("{:+.1%}".format)
    d["sharpe"] = d["sharpe"].map("{:.2f}".format)
    d["maxdd"] = d["maxdd"].map("{:.0%}".format)
    d = d.rename(columns={"total": "total", "cagr": "CAGR", "sharpe": "Sharpe", "maxdd": "maxDD"})
    pd.set_option("display.width", 120)
    print("=" * 72)
    uni = "S&P 500" if args.sp500 else f"{len(stocks)} names"
    print(f"TIER 1 & 2 on {uni}  ({args.period}, net 5bps/txn, sorted by Sharpe)")
    print("=" * 72)
    print(d.to_string())
    spy_s, ew_s = out["SPY buy&hold"]["sharpe"], out["EqualWeight B&H"]["sharpe"]
    print(f"\nFair benchmarks: SPY Sharpe {spy_s:.2f}, EqualWeight Sharpe {ew_s:.2f}.")
    print("A strategy only has a REAL edge if it beats EqualWeight B&H on Sharpe.")


if __name__ == "__main__":
    main()
