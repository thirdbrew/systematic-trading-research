"""
Leverage on the REALISTIC (live-tradable) system  --  due diligence, not a new hunt
====================================================================================
leverage_test.py found 1.25x beats SPY on raw CAGR/Sharpe/maxDD -- but that ran
on the IDEALIZED blend_vm_ew backtest. validate_system.py (see HANDOFF §4.10)
found the live-tradable RSP+MTUM proxy underperforms that idealization by about
0.30 Sharpe / 3% CAGR (concentrated 25-name sleeve + up-to-2x internal vol-target
leverage vs MTUM's diluted ~125-name index + a cash account's [0,1] leverage cap).

This checks whether the leverage conclusion survives on the REAL base, since
levering a smaller edge could easily fail to clear SPY's raw CAGR even though
levering the idealized backtest cleared it easily. This is validation of an
already-conditional roadmap item (§6 #3), not a new improvement search.

Net of costs + 6.5%/yr margin interest; causal. Run:
  python leverage_realistic_test.py
"""

import io
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf
import warnings


warnings.filterwarnings("ignore")
COST = 0.0005
MARGIN_RATE = 0.065
ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]


def stat(r, a0):
    d = r.loc[a0:].dropna()
    eq = (1 + d).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(d)) - 1
    sharpe = d.mean() / d.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    return cagr, sharpe, mdd


def build_trend(cl, rets, bil, idx, assets=ASSETS):
    assets = [a for a in assets if a in cl.columns]
    sig = pd.DataFrame({a: (cl[a] > cl[a].rolling(200).mean()).astype(float) for a in assets})
    sigw = sig.div(len(assets))
    cashw = 1 - sigw.sum(axis=1)
    return (sigw.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
        - sigw.diff().abs().sum(axis=1).fillna(0) * COST


def main():
    # No S&P 500 list here: this test trades RSP/MTUM/SPY/ASSETS/BIL by name and never
    # touches a single-stock column. The sp500() call that used to be in this line
    # downloaded ~800 tickers per run and discarded every one of them.
    print("Fetching assets + RSP/MTUM, ~15y ...")
    tickers = sorted(set(ASSETS) | {"RSP", "MTUM", "BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    rets = cl.pct_change().fillna(0.0)
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)

    # LIVE-TRADABLE equity sleeve: 50% RSP + 50% MTUM, MTUM scaled by vol target,
    # clipped [0,1] -- exactly what a cash account can actually do (no leverage here)
    vtgt, vwin = 0.12, 126
    realized = cl["MTUM"].pct_change().rolling(vwin).std() * np.sqrt(252)
    scale_d = (vtgt / realized).clip(0, 1.0)
    monthly_scale = scale_d.reindex(rebal).shift(1)
    scale = monthly_scale.reindex(idx).ffill().fillna(1.0)
    w_rsp = pd.Series(0.50, index=idx)
    w_mtum = 0.50 * scale
    w_cash = 1.0 - w_rsp - w_mtum
    turn = (w_rsp.diff().abs() + w_mtum.diff().abs()).fillna(0)
    equity_live = (w_rsp.shift(1) * rets["RSP"] + w_mtum.shift(1) * rets["MTUM"]
                  + w_cash.shift(1) * bil) - turn * COST

    trend = build_trend(cl, rets, bil, idx)
    system_live = 0.7 * equity_live + 0.3 * trend

    mtum_start = cl["MTUM"].dropna().index[0]
    a0 = idx[(idx >= mtum_start)][0]

    print(f"  margin rate assumed {MARGIN_RATE:.1%}/yr; window {a0.date()} -> {idx[-1].date()}\n")
    print("=" * 70)
    print("LEVERAGE on the REALISTIC live-tradable system (RSP+MTUM), net of margin")
    print("=" * 70)
    spy_c, spy_s, spy_m = stat(rets["SPY"], a0)
    print(f"  {'SPY buy&hold':<20}{spy_c:>8.1%} CAGR  {spy_s:>5.2f} Sharpe  {spy_m:>6.0%} maxDD")
    print("  " + "-" * 62)
    for L in [1.0, 1.25, 1.5, 1.75, 2.0]:
        lr = L * system_live - (L - 1) * (MARGIN_RATE / 252)
        c, s, m = stat(lr, a0)
        beat = "beats SPY on CAGR" if c > spy_c else "does NOT beat SPY on CAGR"
        print(f"  {'live x'+str(L):<20}{c:>8.1%} CAGR  {s:>5.2f} Sharpe  {m:>6.0%} maxDD  {beat}")
    print("\n  Compare to leverage_test.py's IDEALIZED numbers (same L, same window shape):")
    print("  idealized x1.25 = 15.6% CAGR / 1.17 Sharpe / -28% maxDD (beats SPY)")


if __name__ == "__main__":
    main()
