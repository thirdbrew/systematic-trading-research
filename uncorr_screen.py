"""
Uncorrelated-sleeve screen  --  HANDOFF roadmap #2, done with discipline
========================================================================
Roadmap #2: "more uncorrelated sleeves (only if genuinely low-corr) ...
must be positive-expectancy AND demonstrably low-correlation -- verify the
correlation FIRST."

This is a PRE-REGISTERED screen, not a universe hunt. We reconstruct the exact
70/30 equity+trend system (same as diversify_test.py), then test a small set of
theory-justified candidate sleeves against two gates fixed BEFORE seeing results:

  Gate A (uncorrelated):  |corr to the 70/30 system| <= 0.30
                          (no worse than the current trend sleeve's +0.25)
  Gate B (expectancy):    standalone full-period Sharpe > 0, net of costs

Only candidates passing BOTH graduate to the rolling-3y test: does carving the
30% diversifier bucket into (trend + new sleeve) raise the rolling win-rate AND
improve the worst 3y window vs the current 70/30? If none pass, that's the
answer -- we stop. Honest null results are allowed and expected.

Candidate sleeves (all cash-account tradable, no shorting):
  FX_TREND : managed-futures-style 200d-MA trend on UUP/FXE/FXY (currencies --
             a macro driver NOT already in the trend sleeve).
  VALUE    : IWD long-only (classic value<->momentum diversifier; we hold MTUM).
  ANTIBETA : BTAL, engineered for low/negative equity correlation.

Net of costs; causal (signals shifted). Run:
  python uncorr_screen.py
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
ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]          # existing trend sleeve
FX = ["UUP", "FXE", "FXY"]                            # FX trend candidate
EXTRA = FX + ["IWD", "BTAL"]                          # all candidate-sleeve tickers

CORR_GATE = 0.30                                      # Gate A: |corr to system|
WIN = 756                                             # 3y rolling window (trading days)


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


def trend_sleeve(cl, rets, bil, assets):
    """Managed-futures-style: each asset long while > its 200d MA, else cash (BIL)."""
    assets = [a for a in assets if a in cl.columns]
    sig = pd.DataFrame(0.0, index=cl.index, columns=assets)
    for a in assets:
        sig[a] = (cl[a] > cl[a].rolling(200).mean()).astype(float)
    sigw = sig.div(len(assets))
    cashw = 1.0 - sigw.sum(axis=1)
    return (sigw.shift(1) * rets[assets]).sum(axis=1) + cashw.shift(1) * bil \
        - sigw.diff().abs().sum(axis=1).fillna(0) * COST


def main():
    print("Fetching S&P 500 + assets + candidate sleeves, ~15y ...")
    tickers = sorted(set(sp500()) | set(ASSETS) | set(EXTRA) | {"BIL"})
    raw = yf.download(tickers, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    # Check the download BEFORE anything depends on it: a rate-limited run loses SPY
    # too, and dies at the dropna below with a KeyError that names pandas, not Yahoo.
    universe.assert_download(raw, label="uncorr_screen.py")
    cl = raw["Close"].dropna(axis=1, how="all").dropna(subset=["SPY"])
    stocks = [s for s in cl.columns if s not in ASSETS + EXTRA + ["BIL"]]
    rets = cl.pct_change().fillna(0.0)
    rets_raw = cl.pct_change()
    idx = cl.index
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    bil = rets["BIL"] if "BIL" in rets else pd.Series(0.0, index=idx)
    ew = rets_raw[stocks].mean(axis=1)
    avail = {t: t in cl.columns for t in EXTRA}
    print(f"  {len(stocks)} stocks x {cl.shape[0]} days; "
          f"candidate tickers present: {[t for t in EXTRA if avail[t]]}\n")

    # ---- equity sleeve: blend_vm_ew (exact replica of diversify_test) ----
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

    # ---- existing trend sleeve + the 70/30 system ----
    trend = trend_sleeve(cl, rets, bil, ASSETS)
    system = 0.7 * equity + 0.3 * trend

    # ---- candidate sleeves ----
    candidates = {}
    if all(avail[t] for t in FX):
        candidates["FX_TREND"] = trend_sleeve(cl, rets, bil, FX)
    if avail["IWD"]:
        candidates["VALUE (IWD)"] = rets_raw["IWD"]
    if avail["BTAL"]:
        candidates["ANTIBETA (BTAL)"] = rets_raw["BTAL"]

    # evaluation start: once equity weights have spun up
    a0 = idx[252]

    print("=" * 78)
    print("PRE-REGISTERED GATES")
    print(f"  Gate A  |corr to 70/30 system| <= {CORR_GATE:.2f}   (system trend sleeve is +0.25)")
    print("  Gate B  standalone full-period Sharpe > 0  (net of costs)")
    print("=" * 78)

    # report current trend sleeve as the incumbent reference
    ref_corr = pd.concat([system, trend], axis=1).loc[a0:].dropna().corr().iloc[0, 1]
    _, ref_sh, _ = stat(trend.loc[a0:])
    print(f"\n  reference: existing trend sleeve   corr={ref_corr:+.2f}  Sharpe={ref_sh:.2f}\n")

    rows, passers = [], {}
    for name, r in candidates.items():
        pair = pd.concat([system, r], axis=1).loc[a0:].dropna()
        corr = pair.corr().iloc[0, 1]
        c, sh, m = stat(r.loc[a0:])
        gA = abs(corr) <= CORR_GATE
        gB = sh > 0
        verdict = "PASS" if (gA and gB) else "fail"
        rows.append([name, f"{corr:+.2f}", "Y" if gA else "n",
                     f"{sh:.2f}", "Y" if gB else "n",
                     f"{c:+.1%}", f"{m:.0%}", verdict])
        if gA and gB:
            passers[name] = r
    gate = pd.DataFrame(rows, columns=["candidate", "corr", "A<=.30",
                                       "Sharpe", "B>0", "CAGR", "maxDD", "verdict"])
    print(gate.to_string(index=False))

    if not passers:
        print("\n" + "=" * 78)
        print("RESULT: no candidate cleared BOTH gates. Per the roadmap guardrails,")
        print("we stop here rather than hunt for a universe that passes (overfitting).")
        print("=" * 78)
        return

    # ---- rolling test: split the 30% diversifier bucket trend + new sleeve ----
    ew_rs = roll_sharpe(ew, WIN)

    def roll(r):
        d = r.loc[a0:]
        e = (roll_sharpe(d, WIN) - ew_rs.loc[a0:]).dropna().iloc[::21]
        return (e > 0).mean(), e.min()

    print("\n" + "=" * 78)
    print("ROLLING-3y TEST  (only gate-passers)  -- vs EqualWeight; eval over common window")
    print("=" * 78)
    for name, r in passers.items():
        # restrict to the window where BOTH system and candidate have data
        common = pd.concat([system, r], axis=1).dropna().loc[a0:].index
        sub_sys = system.loc[common]
        sub_can = r.loc[common]
        sub_tr = trend.loc[common]
        base_win, base_worst = roll(sub_sys)
        c0, s0, m0 = stat(sub_sys)
        out = [["70/30 (current)", f"{s0:.2f}", f"{m0:.0%}",
                f"{base_win:.0%}", f"{base_worst:+.2f}"]]
        for split in [(0.20, 0.10), (0.15, 0.15)]:
            tw, nw = split
            blend = 0.7 * equity.loc[common] + tw * sub_tr + nw * sub_can
            bw, bworst = roll(blend)
            c1, s1, m1 = stat(blend)
            out.append([f"70 / {int(tw*100)}tr / {int(nw*100)} {name}",
                        f"{s1:.2f}", f"{m1:.0%}", f"{bw:.0%}", f"{bworst:+.2f}"])
        t = pd.DataFrame(out, columns=["portfolio", "Sharpe", "maxDD", "roll_win", "roll_worst"])
        print(f"\n[{name}]  common window {common[0].date()} -> {common[-1].date()}")
        print(t.to_string(index=False))

    print("\n" + "=" * 78)
    print("Adopt a sleeve ONLY if a blend beats current 70/30 on BOTH roll_win AND")
    print("roll_worst (consistency + downside) -- not just one. Otherwise it's noise.")
    print("=" * 78)


if __name__ == "__main__":
    main()
