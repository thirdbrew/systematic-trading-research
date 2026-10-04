"""
Return stacking test -- can we beat SPY RAW by adding the trend sleeve ON TOP
of full equity exposure (financed at BIL+spread) instead of carving 30% out?
==============================================================================
Follows from prior research: trend sleeve adds risk-adjusted value (70/30
passed robustness), but funding it from equity loses ~4.6%/yr raw vs SPY, and
margin leverage failed ONLY at the 6.5% retail rate. Futures/ETF-embedded
leverage finances near T-bills. This tests the stacked construction.

PRE-REGISTERED PASS BAR (set before running):
  raw CAGR > SPY  AND  Sharpe >= SPY  over the full window, net of 5 bps
  turnover costs + financing at BIL+60bps on stacked notional, AND positive
  CAGR edge vs SPY in BOTH out-of-sample halves.
Also report maxDD + calendar-2022 (stocks AND bonds down = stress case).

Run:
  & $env:LOCALAPPDATA\Programs\Python\Python312\python.exe stack_test.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

COST = 0.0005          # 5 bps per unit turnover
SPREAD = 0.006         # financing spread over BIL, annual
ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]


def stat(r):
    d = r.dropna()
    if len(d) < 30:
        return np.nan, np.nan, np.nan
    eq = (1 + d).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(d)) - 1
    sharpe = d.mean() / d.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    return cagr, sharpe, mdd


def main():
    print("Fetching 15y of SPY/TLT/GLD/DBC/IEF/BIL ...")
    raw = yf.download(ASSETS + ["BIL"], period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    cl = raw["Close"].dropna()
    rets = cl.pct_change().fillna(0.0)
    bil = rets["BIL"]
    fin = bil + SPREAD / 252          # daily financing cost of stacked notional

    # trend sleeve: each asset ON above its 200d MA, equal split, causal
    sig = pd.DataFrame({a: (cl[a] > cl[a].rolling(200).mean()).astype(float)
                        for a in ASSETS})
    sigw = sig / len(ASSETS)
    inv = sigw.sum(axis=1)            # invested fraction of sleeve
    turn = sigw.diff().abs().sum(axis=1).fillna(0)
    r_assets = (sigw.shift(1) * rets[ASSETS]).sum(axis=1)
    # stacked (excess-of-financing) and unlevered (cash-backed) sleeve returns
    r_trend_x = r_assets - inv.shift(1) * fin - turn * COST
    r_trend_c = r_assets + (1 - inv.shift(1)) * bil - turn * COST

    spy = rets["SPY"]
    ief_x = rets["IEF"] - fin

    ports = {
        "SPY buy&hold":                spy,
        "classic 70/30 (SPY-eq proxy)": 0.7 * spy + 0.3 * r_trend_c,
        "stack 100/30":                spy + 0.3 * r_trend_x,
        "stack 100/50":                spy + 0.5 * r_trend_x,
        "stack 100/100 (RSST-like)":   spy + 1.0 * r_trend_x,
        "90/60 stocks/bonds (NTSX-like)": 0.9 * spy + 0.6 * ief_x + 0.1 * bil,
        "1.25x SPY (SSO-ish)":         1.25 * spy - 0.25 * fin,
    }

    a0 = cl.index[252]  # MA warmup
    valid = spy.loc[a0:].index
    mid = valid[len(valid) // 2]
    y2022 = slice("2022-01-01", "2022-12-31")

    spy_full = stat(spy.loc[a0:])
    spy_h1 = stat(spy.loc[a0:mid])
    spy_h2 = stat(spy.loc[mid:])

    print(f"\nwindow {a0.date()} -> {valid[-1].date()}   "
          f"(halves split {mid.date()})")
    print(f"financing = BIL + {SPREAD:.1%}/yr on stacked notional, "
          f"{COST*1e4:.0f} bps turnover cost")
    print("=" * 98)
    hdr = (f"{'portfolio':<32}{'CAGR':>8}{'Sharpe':>8}{'maxDD':>8}"
           f"{'edgeH1':>8}{'edgeH2':>8}{'2022':>8}{'PASS':>6}")
    print(hdr)
    print("-" * 98)
    for name, r in ports.items():
        c, s, m = stat(r.loc[a0:])
        c1 = stat(r.loc[a0:mid])[0] - spy_h1[0]
        c2 = stat(r.loc[mid:])[0] - spy_h2[0]
        c22 = (1 + r.loc[y2022]).prod() - 1
        if name == "SPY buy&hold":
            p = "bench"
        else:
            p = ("PASS" if (c > spy_full[0] and s >= spy_full[1]
                            and c1 > 0 and c2 > 0) else ".")
        print(f"{name:<32}{c:>+8.1%}{s:>8.2f}{m:>8.0%}"
              f"{c1:>+8.1%}{c2:>+8.1%}{c22:>+8.1%}{p:>6}")
    print("-" * 98)
    print("PASS bar (pre-registered): CAGR > SPY AND Sharpe >= SPY full window,")
    print("AND positive CAGR edge vs SPY in BOTH halves. 2022 column = stress ref.")


if __name__ == "__main__":
    main()
