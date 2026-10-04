"""
Robustness suite -- does the factor edge survive scrutiny, or was it luck?
=========================================================================
Validates the two front-runners from factor_lab on the full S&P 500:
  momentum  : 12-1 momentum, hold top-K, monthly
  voltgt    : multifactor (mom + low-vol, trend-filtered), vol-targeted ~15%

Three tests -- an edge must pass ALL THREE to be trustworthy:
  1) OUT-OF-SAMPLE   split history in two halves; the edge must appear in BOTH.
  2) PARAMETER SWEEP vary lookback & K; if it only works at one setting, it's
                     curve-fit, not real.
  3) COST SENSITIVITY re-charge 5/10/20/40 bps; momentum's turnover may eat it.

The bar in every test is beating EQUAL-WEIGHT buy & hold (the fair benchmark),
not SPY. Causal throughout; ~15y of data so each OOS half has a real sample.
"""

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import warnings

import universe

warnings.filterwarnings("ignore")
COST = 0.0005
TARGET_VOL = 0.15


# The Wikipedia scraper that used to live here returned the index as it stands TODAY and
# applied it to 15 years of history -- so every result below was computed inside a universe
# pre-filtered to survivors. Over this window that hid 317 of 820 names (38.7%). Replaced
# 2026-08-18 by point-in-time membership; see universe.py for the caveat that survives.


def metrics(dret, start=None, end=None):
    d = dret.loc[start:end].dropna()
    if len(d) < 200:
        return dict(cagr=np.nan, sharpe=np.nan, maxdd=np.nan)
    eq = (1 + d).cumprod()
    total = eq.iloc[-1] - 1
    cagr = (1 + total) ** (252 / len(d)) - 1 if total > -1 else -1
    sharpe = d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=cagr, sharpe=sharpe, maxdd=dd)


def zrows(df):
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)


def main():
    print("Fetching S&P 500 + downloading ~15y (be patient) ...")
    win_start = (dt.date.today() - dt.timedelta(days=365 * 15)).isoformat()
    win_end = dt.date.today().isoformat()
    pit_union = universe.sp500_union(win_start, win_end)
    tickers = sorted(set(pit_union) | {"SPY", "BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ("SPY", "BIL")]
    rets_raw = cl.pct_change()
    rets = rets_raw.fillna(0.0)
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    idx = cl.index
    print(f"  {len(stocks)} stocks x {cl.shape[0]} days "
          f"({idx[0].date()} -> {idx[-1].date()})")
    print(universe.coverage_report(pit_union, stocks, label="robustness 15y"))
    memb = universe.membership_matrix(pd.DatetimeIndex(rebal), stocks)
    print()

    # ---- factor builders ----
    def mom_score(far, near=21):
        out = {}
        for d in rebal:
            h = cl[stocks].loc[:d]
            if len(h) < far + 5:
                continue
            out[d] = h.iloc[-near - 1] / h.iloc[-far - 1] - 1
        return pd.DataFrame(out).T

    def vol_score(win=126):
        out = {}
        for d in rebal:
            r = rets_raw[stocks].loc[:d]
            if len(r) < win + 5:
                continue
            out[d] = -r.iloc[-win:].std()
        return pd.DataFrame(out).T

    def trend_flag(ma=200):
        out = {}
        for d in rebal:
            h = cl[stocks].loc[:d]
            if len(h) < ma + 5:
                continue
            out[d] = h.iloc[-1] > h.iloc[-ma:].mean()
        return pd.DataFrame(out).T

    def weights(score, k):
        w = pd.DataFrame(np.nan, index=idx, columns=stocks)
        for d in score.index:
            s = score.loc[d].dropna()
            # Point-in-time gate: rank only names that were index members on THIS date.
            # Without it, a 2011 portfolio could hold a company that did not join until 2019.
            if d in memb.index:
                s = s[memb.loc[d].reindex(s.index).fillna(False).values]
            if s.empty:
                continue
            row = pd.Series(0.0, index=stocks)
            row[s.sort_values(ascending=False).head(k).index] = 1.0 / min(k, len(s))
            w.loc[d] = row
        return w.ffill().fillna(0.0)

    def port(w, cost=COST):
        turn = w.diff().abs().sum(axis=1).fillna(0)
        return (w.shift(1) * rets[stocks]).sum(axis=1) - turn * cost

    def voltgt_ret(base):
        rv = base.rolling(20).std() * np.sqrt(252)
        lev = (TARGET_VOL / rv).shift(1).clip(0, 2).fillna(1.0)
        return lev * base

    ew = rets_raw[stocks].mean(axis=1)

    # precompute default building blocks
    trend = trend_flag(200)
    momS = mom_score(252)
    volS = vol_score(126)
    multi = (zrows(momS) + zrows(volS)).where(trend)
    r_mom = port(weights(momS, 25))
    r_voltgt = voltgt_ret(port(weights(multi, 25)))

    # ===== TEST 1: OUT OF SAMPLE =====
    mid = idx[len(idx) // 2]
    a0, a1 = idx[252], mid          # first half (after warmup)
    b0, b1 = mid, idx[-1]           # second half
    print("=" * 74)
    print(f"TEST 1 -- OUT OF SAMPLE   A:[{a0.date()}..{a1.date()}]  B:[{b0.date()}..{b1.date()}]")
    print("=" * 74)
    rows = []
    for name, r in [("EqualWeight", ew), ("momentum", r_mom), ("voltgt", r_voltgt)]:
        A, B = metrics(r, a0, a1), metrics(r, b0, b1)
        rows.append([name, A["sharpe"], A["maxdd"], B["sharpe"], B["maxdd"]])
    t1 = pd.DataFrame(rows, columns=["strategy", "SharpeA", "maxDD_A", "SharpeB", "maxDD_B"])
    ewA, ewB = t1.loc[0, "SharpeA"], t1.loc[0, "SharpeB"]
    t1["edgeA"] = t1["SharpeA"] - ewA
    t1["edgeB"] = t1["SharpeB"] - ewB
    for c in ["SharpeA", "SharpeB", "edgeA", "edgeB"]:
        t1[c] = t1[c].map("{:+.2f}".format)
    for c in ["maxDD_A", "maxDD_B"]:
        t1[c] = t1[c].map("{:.0%}".format)
    print(t1.to_string(index=False))
    print("edgeA/edgeB = Sharpe minus EqualWeight in that half. Must be >0 in BOTH.\n")

    # ===== TEST 2: PARAMETER SWEEP (momentum) =====
    print("=" * 74)
    print("TEST 2 -- PARAMETER SWEEP (momentum Sharpe, full window; EW Sharpe = "
          f"{metrics(ew, a0)['sharpe']:.2f})")
    print("=" * 74)
    fars = {"6mo": 126, "9mo": 189, "12mo": 252, "18mo": 378}
    ks = [10, 25, 50]
    grid = pd.DataFrame(index=list(fars), columns=[f"K={k}" for k in ks], dtype=float)
    for lbl, far in fars.items():
        sc = mom_score(far)
        for k in ks:
            grid.loc[lbl, f"K={k}"] = metrics(port(weights(sc, k)), a0)["sharpe"]
    print(grid.map(lambda x: f"{x:.2f}").to_string())
    print("Robust = most cells beat EW Sharpe; fragile = only one cell does.\n")

    # ===== TEST 3: COST SENSITIVITY =====
    print("=" * 74)
    print("TEST 3 -- COST SENSITIVITY (Sharpe / CAGR vs cost per transaction)")
    print("=" * 74)
    ewS = metrics(ew, a0)["sharpe"]
    rows = []
    for bps in [5, 10, 20, 40]:
        c = bps / 1e4
        m = metrics(port(weights(momS, 25), c), a0)
        v = metrics(voltgt_ret(port(weights(multi, 25), c)), a0)
        rows.append([f"{bps}bps", m["sharpe"], m["cagr"], v["sharpe"], v["cagr"]])
    t3 = pd.DataFrame(rows, columns=["cost", "mom_Sharpe", "mom_CAGR", "voltgt_Sharpe", "voltgt_CAGR"])
    t3["mom_Sharpe"] = t3["mom_Sharpe"].map("{:.2f}".format)
    t3["voltgt_Sharpe"] = t3["voltgt_Sharpe"].map("{:.2f}".format)
    t3["mom_CAGR"] = t3["mom_CAGR"].map("{:+.1%}".format)
    t3["voltgt_CAGR"] = t3["voltgt_CAGR"].map("{:+.1%}".format)
    print(t3.to_string(index=False))
    print(f"\nEqualWeight benchmark Sharpe = {ewS:.2f}. Edge must hold as cost rises.")


if __name__ == "__main__":
    main()
