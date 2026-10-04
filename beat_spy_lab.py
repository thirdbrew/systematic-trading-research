"""
Beat-SPY lab -- 11 methods vs SPY and vs the stack 100/100 incumbent
====================================================================
Follows stack_test.py (return stacking passed). Question: can anything do
better, under the SAME pre-registered bar, before we implement tomorrow?

PRE-REGISTERED (set before running):
  BASE PASS  = CAGR > SPY AND Sharpe >= SPY (full window, net 5bps turnover
               + BIL+60bps financing on levered notional) AND positive CAGR
               edge vs SPY in BOTH OOS halves.
  IMPROVE    = BASE PASS and CAGR >= stack100/100 and Sharpe >= stack - 0.02.
  Multiple-testing: 11 trials -> ~1 lucky pass expected; winner also needs
  independent prior support (construction logic already validated).

Run:
  py stack-lab:  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe beat_spy_lab.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

COST = 0.0005
SPREAD = 0.006
TRENDA = ["SPY", "TLT", "GLD", "DBC", "IEF"]
TICKERS = sorted(set(TRENDA) | {"RSP", "QQQ", "EFA", "BIL"})


def stat(r):
    d = r.dropna()
    if len(d) < 30:
        return np.nan, np.nan, np.nan
    eq = (1 + d).cumprod()
    return (eq.iloc[-1] ** (252 / len(d)) - 1,
            d.mean() / d.std() * np.sqrt(252),
            (eq / eq.cummax() - 1).min())


def trend_sleeve(cl, rets, fin, assets):
    """200d-MA trend sleeve, equal split, STACKED (excess of financing). Causal."""
    sig = pd.DataFrame({a: (cl[a] > cl[a].rolling(200).mean()).astype(float)
                        for a in assets})
    sigw = sig / len(assets)
    inv = sigw.sum(axis=1)
    turn = sigw.diff().abs().sum(axis=1).fillna(0)
    r = (sigw.shift(1) * rets[assets]).sum(axis=1)
    return r - inv.shift(1) * fin - turn * COST


def main():
    print("Fetching 15y ...")
    raw = yf.download(TICKERS, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    cl = raw["Close"].dropna()
    rets = cl.pct_change().fillna(0.0)
    bil = rets["BIL"]
    fin = bil + SPREAD / 252
    spy, rsp, qqq, gld, efa, ief = (rets[t] for t in
                                    ["SPY", "RSP", "QQQ", "GLD", "EFA", "IEF"])

    tx5 = trend_sleeve(cl, rets, fin, TRENDA)            # 5-asset stack
    tx4 = trend_sleeve(cl, rets, fin,
                       ["TLT", "GLD", "DBC", "IEF"])     # ex-SPY stack

    # vol-managed trend stack: scale sleeve to 10% vol, clip [0,2], monthly, causal
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    rv = tx5.rolling(126).std() * np.sqrt(252)
    sc = (0.10 / rv).clip(0, 2).reindex(rebal).shift(1)\
        .reindex(cl.index).ffill().fillna(1.0)
    tx5_vm = sc * tx5 - sc.diff().abs().fillna(0) * COST

    # GEM dual momentum: monthly 12-1 mom SPY vs EFA; abs filter vs BIL -> IEF
    mom = {}
    for d in rebal:
        h = cl.loc[:d]
        if len(h) < 257:
            continue
        m = {t: h[t].iloc[-22] / h[t].iloc[-253] - 1 for t in ["SPY", "EFA", "BIL"]}
        win = "SPY" if m["SPY"] >= m["EFA"] else "EFA"
        mom[d] = win if m[win] > m["BIL"] else "IEF"
    pick = pd.Series(mom).reindex(cl.index).ffill()
    gem = pd.Series(0.0, index=cl.index)
    for t in ["SPY", "EFA", "IEF"]:
        gem += (pick.shift(1) == t).astype(float) * rets[t]
    gem -= (pick != pick.shift(1)).astype(float).fillna(0) * 2 * COST

    # timed leverage: lev when SPY > 200d MA (signal shifted)
    above = (cl["SPY"] > cl["SPY"].rolling(200).mean()).astype(float).shift(1)

    def timed(lev_on, lev_off):
        lev = above * lev_on + (1 - above) * lev_off
        r = lev * spy - (lev - 1).clip(lower=0) * fin \
            + (1 - lev).clip(lower=0) * bil
        return r - lev.diff().abs().fillna(0) * COST

    # vol-target levered SPY: 15% target, cap 1.5x, monthly reset, causal
    rv_spy = spy.rolling(126).std() * np.sqrt(252)
    lv = (0.15 / rv_spy).clip(0, 1.5).reindex(rebal).shift(1)\
        .reindex(cl.index).ffill().fillna(1.0)
    voltgt = lv * spy - (lv - 1).clip(lower=0) * fin \
        + (1 - lv).clip(lower=0) * bil - lv.diff().abs().fillna(0) * COST

    ports = {
        "SPY buy&hold (bench)":        spy,
        "stack 100/100 (incumbent)":   spy + tx5,
        "1  RSP base + 100 trend":     rsp + tx5,
        "2  QQQ base + 100 trend":     qqq + tx5,
        "3  vol-managed trend stack":  spy + tx5_vm,
        "4  ex-SPY trend stack":       spy + tx4,
        "5  90/90 gold (GDE-like)":    0.9 * spy + 0.9 * (gld - fin) + 0.1 * bil,
        "6  trend+gold hybrid stack":  spy + 0.5 * tx5 + 0.5 * (gld - fin),
        "7  GEM dual momentum":        gem,
        "8  timed lev 1.5x/1.0x":      timed(1.5, 1.0),
        "9  timed lev 1.5x/cash":      timed(1.5, 0.0),
        "10 vol-target SPY 15% c1.5":  voltgt,
        "11 stack 125/100":            1.25 * spy - 0.25 * fin + tx5,
    }

    a0 = cl.index[257]
    valid = spy.loc[a0:].index
    mid = valid[len(valid) // 2]
    y2022 = slice("2022-01-01", "2022-12-31")
    spy_f, spy_h1, spy_h2 = (stat(spy.loc[a0:]), stat(spy.loc[a0:mid]),
                             stat(spy.loc[mid:]))
    inc = stat((spy + tx5).loc[a0:])

    print(f"\nwindow {a0.date()} -> {valid[-1].date()}  (split {mid.date()})  "
          f"fin=BIL+{SPREAD:.1%}, {COST*1e4:.0f}bps costs")
    print("=" * 102)
    print(f"{'method':<30}{'CAGR':>8}{'Sharpe':>8}{'maxDD':>8}"
          f"{'edgeH1':>8}{'edgeH2':>8}{'2022':>8}{'base':>6}{'IMPR':>6}")
    print("-" * 102)
    for name, r in ports.items():
        c, s, m = stat(r.loc[a0:])
        c1 = stat(r.loc[a0:mid])[0] - spy_h1[0]
        c2 = stat(r.loc[mid:])[0] - spy_h2[0]
        c22 = (1 + r.loc[y2022]).prod() - 1
        base = (c > spy_f[0] and s >= spy_f[1] and c1 > 0 and c2 > 0)
        impr = base and c >= inc[0] and s >= inc[1] - 0.02
        tag = "bench" if "bench" in name else ("PASS" if base else ".")
        print(f"{name:<30}{c:>+8.1%}{s:>8.2f}{m:>8.0%}"
              f"{c1:>+8.1%}{c2:>+8.1%}{c22:>+8.1%}{tag:>6}"
              f"{'YES' if impr and 'incumbent' not in name else '':>6}")
    print("-" * 102)
    print("base = pre-registered beat-SPY bar; IMPR = also beats stack 100/100")
    print("(CAGR >= incumbent AND Sharpe >= incumbent-0.02).")
    print("11 trials -> ~1 lucky pass expected; demand prior logic too.")


if __name__ == "__main__":
    main()
