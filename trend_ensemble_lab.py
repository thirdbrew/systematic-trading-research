"""
Trend-ensemble lab -- can published signal engineering beat the vol-managed
trend stack (current best method, beat_spy_lab winner)?
===========================================================================
Candidates all have independent published support (no invented signals):
  - TSMOM 12-1 (Moskowitz-Ooi-Pedersen 2012)
  - Multi-lookback ensemble MA200 + 12-1 + 6-1 vote (Hurst-Ooi-Pedersen /
    AQR managed-futures construction)
  - Broader trend basket (adding EFA/EEM/UUP) -- asset-count diversification
    is the most robust result in the trend literature.

PRE-REGISTERED (set before running):
  BASE PASS = CAGR > SPY AND Sharpe >= SPY (full window, net 5bps turnover +
              BIL+60bps financing) AND positive CAGR edge vs SPY BOTH halves.
  IMPROVE2  = BASE PASS and CAGR >= vol-managed MA stack (incumbent best,
              recomputed in-window) and Sharpe >= incumbent best - 0.02.
  4 new variants; ~15 total trials across the whole project -> a lone pass
  without construction logic does not ship.

Implementability caveat (flag, not a bar): the off-the-shelf fund expression
is RSST (fund vol-targets internally). A better DIY sleeve is only actionable via
monthly ETF churn in a taxable account.

Run:
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe trend_ensemble_lab.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

COST = 0.0005
SPREAD = 0.006
A5 = ["SPY", "TLT", "GLD", "DBC", "IEF"]
A8 = A5 + ["EFA", "EEM", "UUP"]
TICKERS = sorted(set(A8) | {"BIL"})


def stat(r):
    d = r.dropna()
    if len(d) < 30:
        return np.nan, np.nan, np.nan
    eq = (1 + d).cumprod()
    return (eq.iloc[-1] ** (252 / len(d)) - 1,
            d.mean() / d.std() * np.sqrt(252),
            (eq / eq.cummax() - 1).min())


def sleeve(sig_daily, rets, fin, assets):
    """Stacked sleeve from daily weight frame in [0,1]. Causal (shift 1)."""
    sigw = sig_daily[assets] / len(assets)
    inv = sigw.sum(axis=1)
    turn = sigw.diff().abs().sum(axis=1).fillna(0)
    r = (sigw.shift(1) * rets[assets]).sum(axis=1)
    return r - inv.shift(1) * fin - turn * COST


def volmanage(slv, cl, rebal):
    """Scale sleeve to 10% vol, 126d, clip [0,2], monthly, causal (as lab)."""
    rv = slv.rolling(126).std() * np.sqrt(252)
    sc = (0.10 / rv).clip(0, 2).reindex(rebal).shift(1)\
        .reindex(cl.index).ffill().fillna(1.0)
    return sc * slv - sc.diff().abs().fillna(0) * COST


def main():
    print("Fetching 15y ...")
    raw = yf.download(TICKERS, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    cl = raw["Close"].dropna()
    rets = cl.pct_change().fillna(0.0)
    bil = rets["BIL"]
    fin = bil + SPREAD / 252
    spy = rets["SPY"]
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    cum = (1 + rets).cumprod()

    def monthly(sig):
        """Sample signal at month-ends, hold within month."""
        return sig.reindex(rebal).reindex(cl.index).ffill()

    ma = pd.DataFrame({a: (cl[a] > cl[a].rolling(200).mean()).astype(float)
                       for a in A8})
    # TSMOM k-1: excess total return t-k*21..t-21 vs BIL, skip last month
    def tsmom(k):
        gross = cum.shift(21) / cum.shift(k * 21)
        rf = (cum["BIL"].shift(21) / cum["BIL"].shift(k * 21))
        return pd.DataFrame({a: (gross[a] > rf).astype(float) for a in A8})

    t12, t6 = tsmom(12), tsmom(6)
    vote = (ma + t12 + t6) / 3.0

    sigs = {
        "MA200 (incumbent signal)": monthly(ma),
        "V1 TSMOM 12-1":            monthly(t12),
        "V2 ensemble vote":         monthly(vote),
    }

    slv = {}
    slv["inc MA200 x5 vm"] = volmanage(sleeve(sigs["MA200 (incumbent signal)"],
                                              rets, fin, A5), cl, rebal)
    slv["V1 TSMOM x5 vm"] = volmanage(sleeve(sigs["V1 TSMOM 12-1"],
                                             rets, fin, A5), cl, rebal)
    slv["V2 vote x5 vm"] = volmanage(sleeve(sigs["V2 ensemble vote"],
                                            rets, fin, A5), cl, rebal)
    slv["V3 vote x8 vm"] = volmanage(sleeve(sigs["V2 ensemble vote"],
                                            rets, fin, A8), cl, rebal)
    slv["V4 vote x8 raw"] = sleeve(sigs["V2 ensemble vote"], rets, fin, A8)

    ports = {"SPY buy&hold (bench)": spy,
             "stack + MA200x5 vm (incumbent best)": spy + slv["inc MA200 x5 vm"]}
    for n in ["V1 TSMOM x5 vm", "V2 vote x5 vm", "V3 vote x8 vm",
              "V4 vote x8 raw"]:
        ports[f"stack + {n}"] = spy + slv[n]

    a0 = cl.index[280]
    valid = spy.loc[a0:].index
    mid = valid[len(valid) // 2]
    spy_f, spy_h1, spy_h2 = (stat(spy.loc[a0:]), stat(spy.loc[a0:mid]),
                             stat(spy.loc[mid:]))
    inc = stat(ports["stack + MA200x5 vm (incumbent best)"].loc[a0:])

    print(f"\nwindow {a0.date()} -> {valid[-1].date()}  (split {mid.date()})  "
          f"fin=BIL+{SPREAD:.1%}, {COST*1e4:.0f}bps costs, monthly signals")
    print("=" * 104)
    print(f"{'portfolio':<38}{'CAGR':>8}{'Sharpe':>8}{'maxDD':>8}"
          f"{'edgeH1':>8}{'edgeH2':>8}{'base':>6}{'IMP2':>6}")
    print("-" * 104)
    for name, r in ports.items():
        c, s, m = stat(r.loc[a0:])
        c1 = stat(r.loc[a0:mid])[0] - spy_h1[0]
        c2 = stat(r.loc[mid:])[0] - spy_h2[0]
        base = (c > spy_f[0] and s >= spy_f[1] and c1 > 0 and c2 > 0)
        imp2 = base and c >= inc[0] and s >= inc[1] - 0.02
        tag = "bench" if "bench" in name else ("PASS" if base else ".")
        print(f"{name:<38}{c:>+8.1%}{s:>8.2f}{m:>8.0%}"
              f"{c1:>+8.1%}{c2:>+8.1%}{tag:>6}"
              f"{'YES' if imp2 and 'incumbent' not in name else '':>6}")
    print("-" * 104)
    print("Sleeve-only (excess of financing):")
    for n, r in slv.items():
        c, s, m = stat(r.loc[a0:])
        print(f"  {n:<26}{c:>+8.1%}{s:>8.2f}{m:>8.0%}")
    print("\nIMP2 bar = beat vol-managed MA stack (current best), CAGR >= and "
          "Sharpe >= -0.02.\n~15 cumulative trials project-wide: demand "
          "construction logic, not a lone pass.")


if __name__ == "__main__":
    main()
