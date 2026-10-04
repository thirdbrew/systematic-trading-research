"""
Risk-parity sleeve weighting  --  a genuinely new mechanism, not a new universe
================================================================================
Three principled "add more stuff" improvements have already failed (richer
trend sleeve, uncorrelated sleeves, MA filter) -- strong evidence the SIMPLE
70/30 is the robust core and further universe-hunting is overfitting.

This tests something structurally different: not WHAT to hold, but HOW to
weight what we already hold. The current system uses a FIXED 70/30 dollar
split between the equity sleeve and the trend sleeve. The textbook way to
actually maximize the diversification benefit of two uncorrelated return
streams is INVERSE-VOLATILITY (risk-parity) weighting -- size each sleeve so
it contributes roughly equal risk, not equal dollars. When trend is calm and
equity is choppy, tilt toward trend; when the reverse, tilt back. This is the
same principle multi-strategy/managed-futures overlay funds use; it's not a
new asset, so it doesn't add curve-fitting risk the way another sleeve would.

PRE-REGISTERED pass/fail (set BEFORE looking at results, same bar as every
prior test in this project): the risk-parity weighting only "wins" if it beats
the static 70/30 on BOTH rolling-3y win-rate AND rolling-3y worst-window edge,
net of costs. A win on Sharpe/CAGR alone is not enough -- consistency is the
honest metric this project has used throughout.

Net of costs; causal (all vol estimates and weights are lagged). Run:
  python risk_parity_test.py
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
ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]
WIN = 756          # 3y rolling window
VOL_WIN = 126       # ~6mo trailing vol estimate for risk-parity weights
W_LO, W_HI = 0.45, 0.85   # bounds on equity weight -- stay recognizably "70/30 family"


def sp500():
    # Point-in-time: every name that was EVER an index member over the backtest
    # window. The Wikipedia scraper this replaces returned TODAY's members and
    # applied them to all of history, hiding 317 of 820 names (38.7%) -- a universe
    # pre-filtered to survivors. Pair with universe.pit_filter at the ranking step.
    return universe.sp500_union_lookback(15)


def roll_sharpe(r, win):
    return r.rolling(win).mean() / r.rolling(win).std() * np.sqrt(252)


def stat(r):
    d = r.dropna()
    eq = (1 + d).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(d)) - 1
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
    universe.assert_download(raw, label="risk_parity_test.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ASSETS + ["BIL"]]
    rets = cl.pct_change().fillna(0.0)
    rets_raw = cl.pct_change()
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)
    print(f"  {len(stocks)} stocks + {sum(a in cl for a in ASSETS)} assets x {cl.shape[0]} days\n")

    # ---- equity sleeve: blend_vm_ew (identical to diversify_test.py) ----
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

    # ---- trend sleeve: identical to diversify_test.py ----
    assets = [a for a in ASSETS if a in cl.columns]
    sig = pd.DataFrame(0.0, index=idx, columns=assets)
    for a in assets:
        sig[a] = (cl[a] > cl[a].rolling(200).mean()).astype(float)
    sigw = sig.div(len(assets))
    cashw = 1.0 - sigw.sum(axis=1)
    trend = (sigw.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
        - sigw.diff().abs().sum(axis=1).fillna(0) * COST

    a0 = idx[252]

    # ---- STATIC baseline: fixed 70/30 ----
    static_7030 = 0.7 * equity + 0.3 * trend

    # ---- DYNAMIC: inverse-vol (risk-parity) weighting, recomputed monthly ----
    vol_eq = equity.rolling(VOL_WIN).std() * np.sqrt(252)
    vol_tr = trend.rolling(VOL_WIN).std() * np.sqrt(252)
    raw_w = (1 / vol_eq) / (1 / vol_eq + 1 / vol_tr)
    raw_w = raw_w.clip(W_LO, W_HI)
    # only update the weight at monthly rebal dates (matches the system's cadence,
    # avoids daily-noise trading), then hold it constant between rebalances
    w_eq_monthly = raw_w.reindex(rebal).shift(1)          # causal: decide using data through PRIOR month-end
    w_eq = w_eq_monthly.reindex(idx).ffill().fillna(0.70)  # default to 70% before enough history
    turnover = w_eq.diff().abs().fillna(0)
    dynamic_rp = w_eq.shift(1) * equity + (1 - w_eq.shift(1)) * trend - turnover.shift(1).fillna(0) * COST

    combos = {
        "70/30 STATIC (current)": static_7030,
        "risk-parity DYNAMIC": dynamic_rp,
        "SPY buy&hold": rets["SPY"],
        "EqualWeight B&H": ew,
    }

    ew_rs = roll_sharpe(ew.loc[a0:], WIN)
    rows = []
    for name, r in combos.items():
        d = r.loc[a0:]
        c, s, m = stat(d)
        edge = (roll_sharpe(d, WIN) - ew_rs).dropna().iloc[::21]
        rows.append([name, c, s, m, (edge > 0).mean(), edge.min()])
    df = pd.DataFrame(rows, columns=["strategy", "CAGR", "Sharpe", "maxDD", "roll_win", "roll_worst"])
    d = df.copy()
    d["CAGR"] = d["CAGR"].map("{:+.1%}".format)
    d["Sharpe"] = d["Sharpe"].map("{:.2f}".format)
    d["maxDD"] = d["maxDD"].map("{:.0%}".format)
    d["roll_win"] = d["roll_win"].map("{:.0%}".format)
    d["roll_worst"] = d["roll_worst"].map("{:+.2f}".format)

    print("=" * 80)
    print("RISK-PARITY vs STATIC 70/30  (15y; roll_win/worst = 3y windows vs EqualWeight)")
    print("=" * 80)
    print(d.to_string(index=False))

    w_hist = w_eq.loc[a0:].dropna()
    print(f"\nDynamic equity weight: mean {w_hist.mean():.0%}, "
          f"range [{w_hist.min():.0%}, {w_hist.max():.0%}], "
          f"std {w_hist.std():.0%}  (bounds were [{W_LO:.0%}, {W_HI:.0%}])")

    static_row = df[df.strategy == "70/30 STATIC (current)"].iloc[0]
    dyn_row = df[df.strategy == "risk-parity DYNAMIC"].iloc[0]
    win_better = dyn_row.roll_win > static_row.roll_win
    worst_better = dyn_row.roll_worst > static_row.roll_worst
    print("\n" + "=" * 80)
    print("PRE-REGISTERED VERDICT (must beat static on BOTH roll_win AND roll_worst)")
    print(f"  roll_win:   dynamic {dyn_row.roll_win:.0%} vs static {static_row.roll_win:.0%}  "
          f"-> {'BETTER' if win_better else 'not better'}")
    print(f"  roll_worst: dynamic {dyn_row.roll_worst:+.2f} vs static {static_row.roll_worst:+.2f}  "
          f"-> {'BETTER' if worst_better else 'not better'}")
    if win_better and worst_better:
        print("\n  PASS -- risk-parity weighting earns adoption.")
    else:
        print("\n  FAIL -- per the project's own guardrails, do not adopt on a partial win.")
    print("=" * 80)


if __name__ == "__main__":
    main()
