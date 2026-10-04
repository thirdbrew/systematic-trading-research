"""
Pre-deployment validation of the 70/30 system  --  NOT alpha-hunting
====================================================================
Two checks to run BEFORE paper trading, both anti-overfitting due diligence:

#1 PROXY FIDELITY -- does the thing you'll actually trade match the thing we
   backtested? monthly_signal.py says buy RSP + MTUM, but diversify_test.py's
   Sharpe 1.29 was built from a 25-name vol-managed momentum sleeve + EW of all
   503 stocks. Here we backtest the LIVE-TRADABLE portfolio (RSP + vol-scaled
   MTUM + trend) over the common window and compare it head-to-head with the
   backtested blend_vm_ew system. If they diverge, our trusted metrics describe
   a portfolio you don't actually hold.

#2 SYSTEM ROBUSTNESS -- is 70/30 itself overfit? We stress the integrated
   system's OWN knobs (equity ratio, trend MA, vol target, momentum lookback,
   name count) with a parameter sweep, and run a 2-way out-of-sample split on
   the FINAL system (not just the momentum factor, which robustness.py already
   did). If only the default settings beat equal-weight, it's curve-fit.

Net of costs; causal. Run:
  python validate_system.py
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
WIN = 756  # 3y rolling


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
    if len(d) < 30:
        return np.nan, np.nan, np.nan
    eq = (1 + d).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(d)) - 1
    sharpe = d.mean() / d.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    return cagr, sharpe, mdd


def build_equity(cl, rets, ew, stocks, rebal, idx,
                 look_long=253, look_short=22, K=25, vtgt=0.12, vwin=126):
    """blend_vm_ew: 0.5*(vol-managed K-name 12-1 momentum) + 0.5*(EW S&P). Causal."""
    momS = {}
    for d in rebal:
        hh = cl[stocks].loc[:d]
        if len(hh) < look_long + 4:
            continue
        momS[d] = hh.iloc[-look_short] / hh.iloc[-look_long] - 1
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
        row[s.sort_values(ascending=False).head(K).index] = 1 / K
        w.loc[d] = row
    w = w.ffill().fillna(0.0)
    r_mom = (w.shift(1) * rets[stocks]).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST
    rv = r_mom.rolling(vwin).std() * np.sqrt(252)
    scale = (vtgt / rv).shift(1).clip(0, 2).fillna(1.0)
    r_vm = scale * r_mom - scale.diff().abs().fillna(0) * COST
    return 0.5 * r_vm + 0.5 * ew


def build_trend(cl, rets, bil, idx, ma=200, assets=ASSETS):
    assets = [a for a in assets if a in cl.columns]
    sig = pd.DataFrame(0.0, index=idx, columns=assets)
    for a in assets:
        sig[a] = (cl[a] > cl[a].rolling(ma).mean()).astype(float)
    sigw = sig.div(len(assets))
    cashw = 1.0 - sigw.sum(axis=1)
    return (sigw.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
        - sigw.diff().abs().sum(axis=1).fillna(0) * COST


def build_proxy_equity(cl, rets, bil, rebal, idx, vtgt=0.12, vwin=126):
    """LIVE-TRADABLE equity sleeve exactly as monthly_signal.py: 50% RSP +
    50% MTUM scaled by vol target, remainder cash. Scale set monthly, causal."""
    realized = cl["MTUM"].pct_change().rolling(vwin).std() * np.sqrt(252)
    scale_d = (vtgt / realized).clip(0, 1.0)
    # hold the scale constant within each month (set at prior month-end), shifted
    monthly_scale = scale_d.reindex(rebal).shift(1)
    scale = monthly_scale.reindex(idx).ffill().fillna(1.0)
    w_rsp = pd.Series(0.50, index=idx)
    w_mtum = 0.50 * scale
    w_cash = 1.0 - w_rsp - w_mtum
    turn = (w_rsp.diff().abs() + w_mtum.diff().abs()).fillna(0)
    return (w_rsp.shift(1) * rets["RSP"] + w_mtum.shift(1) * rets["MTUM"]
            + w_cash.shift(1) * bil) - turn * COST


def main():
    print("Fetching S&P 500 + assets + RSP/MTUM, ~15y ...")
    tickers = sorted(set(sp500()) | set(ASSETS) | {"RSP", "MTUM", "BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    extra = ASSETS + ["RSP", "MTUM", "BIL"]
    stocks = [s for s in cl.columns if s not in extra]
    rets = cl.pct_change().fillna(0.0)
    rets_raw = cl.pct_change()
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)
    a0 = idx[252]
    ew_rs = roll_sharpe(ew, WIN)
    print(f"  {len(stocks)} stocks x {cl.shape[0]} days\n")

    def roll(r):
        e = (roll_sharpe(r, WIN) - ew_rs).dropna().iloc[::21]
        return (e > 0).mean(), e.min()

    # ===== default backtested system (the diversify_test version) =====
    equity_bt = build_equity(cl, rets, ew, stocks, rebal, idx)
    trend = build_trend(cl, rets, bil, idx)
    system_bt = 0.7 * equity_bt + 0.3 * trend

    # ===== #1 PROXY FIDELITY =====
    equity_px = build_proxy_equity(cl, rets, bil, rebal, idx)
    system_px = 0.7 * equity_px + 0.3 * trend

    # common window where MTUM/RSP exist
    mtum_start = cl["MTUM"].dropna().index[0]
    cw = idx[(idx >= max(a0, mtum_start))]
    print("=" * 80)
    print("#1  PROXY FIDELITY  -- live RSP+MTUM portfolio vs backtested blend_vm_ew")
    print(f"    common window {cw[0].date()} -> {cw[-1].date()}  (MTUM-limited)")
    print("=" * 80)
    # correlation of the two EQUITY sleeves (the crux)
    eq_pair = pd.concat([equity_bt.loc[cw], equity_px.loc[cw]], axis=1).dropna()
    eq_corr = eq_pair.corr().iloc[0, 1]
    sys_pair = pd.concat([system_bt.loc[cw], system_px.loc[cw]], axis=1).dropna()
    sys_corr = sys_pair.corr().iloc[0, 1]
    rows = []
    for name, r in [("backtested equity (blend_vm_ew)", equity_bt.loc[cw]),
                    ("LIVE equity (RSP+MTUM)", equity_px.loc[cw]),
                    ("backtested SYSTEM 70/30", system_bt.loc[cw]),
                    ("LIVE SYSTEM 70/30 (proxy)", system_px.loc[cw]),
                    ("SPY buy&hold", rets["SPY"].loc[cw]),
                    ("EqualWeight B&H", ew.loc[cw])]:
        c, s, m = stat(r)
        rw, ww = roll(r) if "SYSTEM" in name or "B&H" in name or "equity" in name else (np.nan, np.nan)
        rows.append([name, f"{c:+.1%}", f"{s:.2f}", f"{m:.0%}",
                     f"{rw:.0%}" if rw == rw else "-",
                     f"{ww:+.2f}" if ww == ww else "-"])
    df = pd.DataFrame(rows, columns=["portfolio", "CAGR", "Sharpe", "maxDD", "roll_win", "roll_worst"])
    print(df.to_string(index=False))
    print(f"\n  corr(equity sleeves) = {eq_corr:+.3f}    corr(full systems) = {sys_corr:+.3f}")
    print("  VERDICT: proxy is faithful if corr is high AND Sharpe/maxDD are close.")
    print("  (Note: this window is MTUM-limited & shorter than the 15y headline,")
    print("   so absolute Sharpe will differ from the 1.29 full-window figure.)")

    # ===== #2 SYSTEM ROBUSTNESS =====
    print("\n" + "=" * 80)
    print("#2a  PARAMETER SWEEP on the SYSTEM's own knobs (full 15y; vs EW B&H)")
    print("=" * 80)
    base = dict(look_long=253, look_short=22, K=25, vtgt=0.12, vwin=126)
    variants = [("DEFAULT (70/30, MA200, K25, vtgt12)", base, 0.70, 200)]
    # equity ratio
    for ratio in (0.60, 0.80):
        variants.append((f"equity ratio {int(ratio*100)}/{int((1-ratio)*100)}", base, ratio, 200))
    # trend MA
    for ma in (150, 250):
        variants.append((f"trend MA {ma}", base, 0.70, ma))
    # vol target
    for vt in (0.10, 0.15):
        variants.append((f"vol target {int(vt*100)}%", {**base, "vtgt": vt}, 0.70, 200))
    # name count
    for K in (20, 30, 40):
        variants.append((f"momentum K={K} names", {**base, "K": K}, 0.70, 200))
    # momentum lookback
    for ll in (190, 320):
        variants.append((f"momentum lookback {ll}d", {**base, "look_long": ll}, 0.70, 200))

    c, s, m = stat(ew.loc[a0:])
    ew_rw, ew_ww = roll(ew)
    ew_sharpe = s          # the LIVE benchmark, not a remembered constant -- see below
    print(f"  benchmark EqualWeight B&H:  Sharpe {s:.2f}  maxDD {m:.0%}  roll_win {ew_rw:.0%}\n")
    rows = []
    trend_cache = {200: trend}
    for label, params, ratio, ma in variants:
        eq = build_equity(cl, rets, ew, stocks, rebal, idx, **params)
        if ma not in trend_cache:
            trend_cache[ma] = build_trend(cl, rets, bil, idx, ma=ma)
        sysr = ratio * eq + (1 - ratio) * trend_cache[ma]
        c, s, m = stat(sysr.loc[a0:])
        rw, ww = roll(sysr)
        # Compare against the benchmark computed THIS RUN, printed three lines above.
        # This was hardcoded `s > 1.02` with the comment "1.02 ~ EW full-window Sharpe
        # baseline". That constant was roughly right on the old survivorship-biased
        # universe; on the point-in-time universe EW is 1.07, so the flag marked variants
        # BELOW the benchmark as beating it -- while printing the true benchmark directly
        # above the table. Same failure as the argparse default in race_ledger.py: a
        # remembered constant standing in for a live value, failing in the flattering
        # direction.
        beat = "Y" if s > ew_sharpe else "."
        rows.append([label, f"{c:+.1%}", f"{s:.2f}", f"{m:.0%}", f"{rw:.0%}", f"{ww:+.2f}", beat])
    sweep = pd.DataFrame(rows, columns=["variant", "CAGR", "Sharpe", "maxDD",
                                        "roll_win", "roll_worst", ">EW"])
    print(sweep.to_string(index=False))
    print("\n  ROBUST if Sharpe/roll_win stay strong across ALL rows (not just DEFAULT).")
    print("  If only the default setting beats EW, the system is curve-fit.")

    # ===== #2b OUT-OF-SAMPLE 2-way split of the FINAL system =====
    print("\n" + "=" * 80)
    print("#2b  OUT-OF-SAMPLE split of the FINAL 70/30 system (vs EW each half)")
    print("=" * 80)
    valid = system_bt.loc[a0:].dropna().index
    mid = valid[len(valid) // 2]
    rows = []
    for label, lo, hi in [("1st half", valid[0], mid), ("2nd half", mid, valid[-1])]:
        seg = slice(lo, hi)
        cs, ss, ms = stat(system_bt.loc[seg])
        ce, se, me = stat(ew.loc[seg])
        rows.append([f"{label} ({lo.date()}->{hi.date()})",
                     f"{ss:.2f}", f"{se:.2f}", f"{ss-se:+.2f}",
                     f"{ms:.0%}", f"{me:.0%}"])
    oos = pd.DataFrame(rows, columns=["window", "sys_Sharpe", "EW_Sharpe",
                                      "edge", "sys_maxDD", "EW_maxDD"])
    print(oos.to_string(index=False))
    print("\n  PASS if the system's Sharpe edge over EW is POSITIVE in BOTH halves")
    print("  (momentum-alone FAILED this in robustness.py -- does the full system?).")


if __name__ == "__main__":
    main()
