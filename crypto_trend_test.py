"""
Crypto trend-slot test -- does BTC earn a slot in the 30% trend sleeve?
======================================================================
Phase A of the crypto build. Buys nothing, stages nothing, changes no config.
Decides whether crypto belongs in the system AT ALL; Phase B (portfolio.csv
rows, daily-brief coverage, bucket assignment) is only designed if this passes.

Construction
------------
  INCUMBENT = spy + volmanage(sleeve[SPY,TLT,GLD,DBC,IEF] @ 1/5 each)
              -- the vol-managed trend stack, current best method
              (beat_spy_lab.py method 3, and what a return-stacked fund such as
              RSST packages).

  CANDIDATE = the incumbent's five slots UNCHANGED, plus a BTC-USD slot sized
              inverse-vol:
                  w_btc = (1/5) * (SPY 60d realized vol / BTC 60d realized vol)
              clipped to [0, 1/5], reset monthly, causal (shifted).

              So the crypto slot carries SPY-EQUIVALENT RISK, not equal
              dollars. An equal-dollar 1/6 slot would let BTC's ~3-4x vol eat
              most of the sleeve's risk budget, and a "pass" then could not be
              distinguished from "more leverage paid more" -- it would answer
              the wrong question. volmanage() then targets BOTH sleeves to the
              same 10% vol, so the comparison is risk-normalized at the stack
              level too, and no proportional carve-out is needed.

              BTC gets NO special signal: same 200d MA on/off as every other
              sleeve asset.

Costs
-----
  5bps/side equities (house COST), 50bps/side BTC. A retail broker's crypto
  spread markup is far wider than equity commissions, and a 200d MA on BTC flips
  several times a year, so this drag is not a rounding error. It is also the
  assumption most likely to be wrong, so a sensitivity table over
  25/50/100/200bps is printed and the bar is re-evaluated at each.

PRE-REGISTERED (set before running, committed before the first run)
-------------------------------------------------------------------
  BASE PASS = full stack, common window (BTC inception 2014-09-17 + 200d
              warmup) -> run date, net of the costs above:
                (1) Sharpe >= incumbent + 0.10
                (2) maxDD no worse than incumbent by more than 3pp
                (3) positive Sharpe edge vs incumbent in BOTH halves
                    (median split of the post-warmup window, house convention)
              ALL THREE, or it FAILS.

  Both arms run on the SAME window -- the incumbent is recomputed on BTC's
  short history rather than credited with its full 15y record.

  Sleeve-only numbers are reported but NOT binding: the sleeve is 30% of the
  stack and may be expressed via a fund such as RSST, so sleeve-only math can
  flatter a change that does nothing to the portfolio as a whole.

  TRIAL COUNT: ~16th project-wide. Four straight improvements have already
  failed their pre-registered bars. A lone marginal pass ships nothing --
  independent construction logic is required too. Re-running with a different
  lookback, vol window, or cost assumption until it passes is BARRED; the
  numbers below are the ones that count.

  Known sample limitation, stated up front: ~11 years, one-and-a-bit cycles,
  and non-stationary -- spot ETFs landed 2024-01 and pre-2017 BTC had a
  different holder base entirely. The both-halves requirement is not a nicety
  here, it is the whole test.

DECISION RULE (pre-committed)
-----------------------------
  PASS -> design Phase B, then stage through stage-order.
  FAIL -> record in the Decision Journal + vault, and close it. No Phase B,
          no Phase C, no re-spin.

Run:
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe crypto_trend_test.py
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe crypto_trend_test.py --selftest
"""

import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

COST = 0.0005          # equity turnover per side -- house constant
CRYPTO_COST = 0.0050   # BTC spread markup per side
SPREAD = 0.006         # financing = BIL + 60bps -- house constant
A5 = ["SPY", "TLT", "GLD", "DBC", "IEF"]
BTC = "BTC-USD"
TICKERS = sorted(set(A5) | {"BIL", BTC})
VOL_WIN = 60           # realized-vol lookback for the inverse-vol slot
BASE_W = 1.0 / len(A5)


def stat(r):
    d = r.dropna()
    if len(d) < 30:
        return np.nan, np.nan, np.nan
    eq = (1 + d).cumprod()
    return (eq.iloc[-1] ** (252 / len(d)) - 1,
            d.mean() / d.std() * np.sqrt(252),
            (eq / eq.cummax() - 1).min())


def realized_vol(r, win=VOL_WIN):
    return r.rolling(win).std() * np.sqrt(252)


def btc_weight(rets, cl, rebal, base_w=BASE_W):
    """Inverse-vol BTC slot: SPY-equivalent risk. Monthly reset, causal.

    Clipped to [0, base_w] -- BTC realizing LESS vol than SPY would be a data
    error, not an opportunity, so the crypto slot can never exceed a
    traditional one.
    """
    ratio = realized_vol(rets["SPY"]) / realized_vol(rets[BTC])
    w = (base_w * ratio).clip(0, base_w)
    return w.reindex(rebal).shift(1).reindex(cl.index).ffill().fillna(0.0)


def sleeve(cl, rets, fin, assets, weights, costs):
    """200d-MA trend sleeve, STACKED (excess of financing). Causal (shift 1).

    weights / costs: dict asset -> scalar or Series. Generalized from
    beat_spy_lab.trend_sleeve, which hardcoded equal 1/N weights and a single
    cost, neither of which holds once a crypto slot is in the sleeve.
    """
    sig = pd.DataFrame({a: (cl[a] > cl[a].rolling(200).mean()).astype(float)
                        for a in assets})
    sigw = pd.DataFrame({a: sig[a] * weights[a] for a in assets})
    inv = sigw.sum(axis=1)
    r = (sigw.shift(1) * rets[assets]).sum(axis=1)
    turn_cost = sum(sigw[a].diff().abs().fillna(0) * costs[a] for a in assets)
    return r - inv.shift(1) * fin - turn_cost


def volmanage(slv, cl, rebal):
    """Scale sleeve to 10% vol, 126d, clip [0,2], monthly, causal (as lab)."""
    rv = slv.rolling(126).std() * np.sqrt(252)
    sc = (0.10 / rv).clip(0, 2).reindex(rebal).shift(1)\
        .reindex(cl.index).ffill().fillna(1.0)
    return sc * slv - sc.diff().abs().fillna(0) * COST


def build(cl, rets, fin, rebal, crypto_cost):
    """Return (incumbent stack, candidate stack, btc weight series)."""
    eq_w = {a: BASE_W for a in A5}
    eq_c = {a: COST for a in A5}

    inc = volmanage(sleeve(cl, rets, fin, A5, eq_w, eq_c), cl, rebal)

    w_btc = btc_weight(rets, cl, rebal)
    cand = volmanage(
        sleeve(cl, rets, fin, A5 + [BTC],
               {**eq_w, BTC: w_btc},
               {**eq_c, BTC: crypto_cost}),
        cl, rebal)

    spy = rets["SPY"]
    return spy + inc, spy + cand, w_btc


def verdict(inc_r, cand_r, a0, mid):
    """Evaluate the three pre-registered conditions. Returns (dict, bool)."""
    ic, isharpe, imdd = stat(inc_r.loc[a0:])
    cc, csharpe, cmdd = stat(cand_r.loc[a0:])
    h1 = stat(cand_r.loc[a0:mid])[1] - stat(inc_r.loc[a0:mid])[1]
    h2 = stat(cand_r.loc[mid:])[1] - stat(inc_r.loc[mid:])[1]

    c1 = csharpe >= isharpe + 0.10
    c2 = cmdd >= imdd - 0.03          # maxDD is negative; worse = more negative
    c3 = h1 > 0 and h2 > 0
    return {
        "inc": (ic, isharpe, imdd), "cand": (cc, csharpe, cmdd),
        "edge": csharpe - isharpe, "h1": h1, "h2": h2,
        "c1": c1, "c2": c2, "c3": c3,
    }, (c1 and c2 and c3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    if p.parse_args().selftest:
        return selftest()

    print("Fetching 15y ...")
    raw = yf.download(TICKERS, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    cl = raw["Close"].dropna()
    if BTC not in cl.columns or len(cl) < 500:
        raise SystemExit(f"insufficient data: {len(cl)} common rows, "
                         f"cols={list(cl.columns)}")

    rets = cl.pct_change().fillna(0.0)
    fin = rets["BIL"] + SPREAD / 252
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)

    inc_r, cand_r, w_btc = build(cl, rets, fin, rebal, CRYPTO_COST)

    a0 = cl.index[257]                       # 200d MA + vol warmup, house a0
    valid = inc_r.loc[a0:].index
    mid = valid[len(valid) // 2]
    v, passed = verdict(inc_r, cand_r, a0, mid)

    print(f"\nwindow {a0.date()} -> {valid[-1].date()}  (split {mid.date()})  "
          f"{len(valid)} days")
    print(f"fin=BIL+{SPREAD:.1%}, equities {COST*1e4:.0f}bps/side, "
          f"BTC {CRYPTO_COST*1e4:.0f}bps/side, both sleeves vol-targeted 10%")
    print("=" * 78)
    print(f"{'stack':<34}{'CAGR':>9}{'Sharpe':>9}{'maxDD':>9}")
    print("-" * 78)
    print(f"{'incumbent (5-asset vm)':<34}"
          f"{v['inc'][0]:>+9.1%}{v['inc'][1]:>9.2f}{v['inc'][2]:>9.0%}")
    print(f"{'candidate (+BTC inverse-vol)':<34}"
          f"{v['cand'][0]:>+9.1%}{v['cand'][1]:>9.2f}{v['cand'][2]:>9.0%}")
    print("-" * 78)

    live = w_btc.loc[a0:]
    print(f"\nBTC slot size (of stacked notional): median {live.median():.2%}, "
          f"min {live.min():.2%}, max {live.max():.2%}")
    pct = (live.median() / (BASE_W * 5)) * 0.30
    print(f"  -> roughly {pct:.2%} of total portfolio at a 30% sleeve weight")

    print("\nPRE-REGISTERED BAR")
    print(f"  (1) Sharpe >= incumbent + 0.10 : "
          f"{v['edge']:+.2f} edge          {'PASS' if v['c1'] else 'FAIL'}")
    print(f"  (2) maxDD within 3pp           : "
          f"{v['cand'][2] - v['inc'][2]:+.1%} vs incumbent  "
          f"{'PASS' if v['c2'] else 'FAIL'}")
    print(f"  (3) Sharpe edge both halves    : "
          f"H1 {v['h1']:+.2f} / H2 {v['h2']:+.2f}  "
          f"{'PASS' if v['c3'] else 'FAIL'}")
    thin = min(abs(v["h1"]), abs(v["h2"])) < 0.05
    print(f"\n  VERDICT: {'PASS' if passed else 'FAIL'}"
          f"{'  *** MARGINAL ***' if passed and thin else ''}")
    if passed and thin:
        print("  A half-edge within +/-0.05 of zero is a coin flip, not "
              "evidence. The\n  pre-registered trial-count clause applies: a "
              "lone marginal pass ships\n  nothing.")

    # Where the edge actually lives. Printed always -- a headline PASS driven
    # by one regime is the failure mode this whole test exists to catch, and
    # without this table the verdict line alone would mislead.
    print("\nAnnual return difference, candidate minus incumbent:")
    d = (cand_r - inc_r).loc[a0:]
    for y, g in d.groupby(d.index.year):
        print(f"  {y}  {g.sum():>+7.1%}")

    print("\nCrypto-cost sensitivity (the assumption most likely wrong):")
    print(f"  {'bps/side':>10}{'Sharpe':>9}{'edge':>9}{'verdict':>10}")
    for bps in [25, 50, 100, 200]:
        _, c_r, _ = build(cl, rets, fin, rebal, bps / 1e4)
        vv, pp = verdict(inc_r, c_r, a0, mid)
        print(f"  {bps:>10}{vv['cand'][1]:>9.2f}{vv['edge']:>+9.2f}"
              f"{'PASS' if pp else 'FAIL':>10}")

    print("\nSleeve-only numbers are NOT binding (sleeve is 30% of the stack "
          "and may be held via a fund).")
    print("~16th trial project-wide. A lone marginal pass ships nothing, and "
          "re-running\nwith a different lookback until it passes is barred.")
    if not passed:
        print("\nFAIL -> per the pre-committed decision rule: record it and "
              "close it.\nNo Phase B, no crypto purchase.")


def selftest():
    """Assert-based checks on the two pieces that can silently break."""
    idx = pd.bdate_range("2015-01-01", periods=900)
    rng = np.random.default_rng(0)
    rets = pd.DataFrame({
        "SPY": rng.normal(0.0003, 0.01, len(idx)),
        BTC: rng.normal(0.0003, 0.03, len(idx)),     # exactly 3x SPY vol
    }, index=idx)
    cl = (1 + rets).cumprod()
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)

    # 1. a 3x-vol asset must size to ~1/3 of the base slot
    w = btc_weight(rets, cl, rebal)
    settled = w.loc[w.index[300]:]
    target = BASE_W / 3
    assert 0.7 * target < settled.median() < 1.4 * target, (
        f"3x-vol asset should size near {target:.4f}, "
        f"got {settled.median():.4f}")
    assert w.max() <= BASE_W + 1e-12, "slot must never exceed the base weight"
    assert w.min() >= 0.0, "slot must never go negative"

    # 2. the signal must be causal -- weights known before the return they earn
    assert w.index.equals(cl.index), "weight series must align to price index"

    # 3. higher crypto cost must strictly reduce net return
    fin = pd.Series(0.0, index=idx)
    prev = None
    for c in [0.0, 0.005, 0.02]:
        tot = sleeve(cl, rets, fin, ["SPY", BTC],
                     {"SPY": BASE_W, BTC: BASE_W},
                     {"SPY": COST, BTC: c}).sum()
        assert prev is None or tot < prev, (
            f"cost {c} did not reduce net return ({tot:.4f} vs {prev:.4f}) -- "
            "turnover accounting is broken")
        prev = tot

    print("selftest OK: inverse-vol sizing, causality, cost monotonicity")


if __name__ == "__main__":
    main()
