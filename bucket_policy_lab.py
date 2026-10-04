#!/usr/bin/env python
"""Bucket policy backtest -- does a five-bucket reference policy, held mechanically with
its own drift rule, beat VTI buy-and-hold on Sharpe while drawing down less?

Requirements live in docs/superpowers/specs/2026-08-27-bucket-policy-backtest-design.md.
The bar lives in reports/prereg/bucket_policy_2026_08.json, committed at c29451c and
FIXED. This module does NOT grade -- it produces the numbers and writes the returns
series; the controller grades against the committed registration.

WHAT IT MEASURES: the policy STRUCTURE -- bucket weights plus the rebalance rule.
Buckets are proxied by broad indices that require no name selection, because running
today's ticker lists back to 2007 is survivorship bias of exactly the kind
reports/survivorship_impact_2026-08-18.md already caught in this repo.

Construction, all of it reused rather than re-derived:
  cash          swing_lib.daily_cash_rate on contemporaneous ^IRX, negatives clamped
                (a flat 3.5% over 19 years invents return that never existed)
  RSST pre-2023 stack_test.py's return stack: SPY + trend sleeve financed at BIL+60bp,
                LESS RSST's 0.99%/yr net expense ratio -- the real fund's returns are net
                of it, so a gross simulation spliced onto them flatters 18 of 19 years
  Sharpe/CI     stats_lib

EXECUTION REALISM. Every decision is read on a close and executed at the NEXT OPEN.
Each bucket's daily return is split into an overnight leg (open_t / close_t-1 - 1) and
an intraday leg (close_t / open_t - 1); the old weights earn the overnight leg, the
rebalance happens at the open, the new weights earn the intraday leg. A backtest that
trades on the signal bar passes eyeball review every time and is wrong every time.
That discipline applies to the TREND SLEEVE too, which is where it was first missed:
the sleeve's overnight leg is earned by sigw.shift(2) and its intraday leg by
sigw.shift(1). stack_test.py's single shift(1) is correct for a close-to-close backtest
and wrong here -- see simulate_rsst.

WHAT THE GRADE DOES NOT SEE. The registered criteria are three numbers and the bar is
fixed. Two things they cannot express are measured and written to
reports/bucket_policy_2026_08_construction.md instead: the correlation gate is blind to
the simulation's level and volatility bias, and the drawdown edge survives deleting the
simulated leg entirely, so it is not coming from the mechanism it is credited to.

Run:
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe bucket_policy_lab.py
Tests (offline, deterministic, plain python -- not pytest):
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe test_bucket_policy_lab.py
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

import stats_lib
import swing_lib

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
PREREG_PATH = os.path.join(REPORTS, "prereg", "bucket_policy_2026_08.json")

# --------------------------------------------------------------------------------------
# the registered specification -- these are the graded numbers, do not tune them
# --------------------------------------------------------------------------------------
WINDOW_START = "2007-06-01"      # pinned by BIL's 2007-05-30 inception
WINDOW_END = "2026-08-26"
DL_START = "2006-01-01"          # warmup only: the 200d MA must be warm AT the window
                                 # start. Pre-window bars feed the MA and nothing else.

RSST_INCEPTION = "2023-09-06"

TARGET_POLICY = {
    "System (70/30)": 0.30,
    "Value basket": 0.30,
    "Long-term core": 0.25,
    "Speculative": 0.0,
    "Cash": 0.15,
}
CASH_BUCKET = "Cash"

DRIFT_RED = 0.10                 # ABSOLUTE 10pp band (policy spec)
IDLE_CASH_FRAC = 0.05            # idle-cash deployment threshold (policy spec)
# A raw float compare fires on an exact 10pp gap, because 0.40 - 0.30 evaluates to
# 0.10000000000000003. The band is meant to be exclusive: 10pp is inside it, anything
# past 10pp is outside. This epsilon is what makes "> 10pp" mean what it says.
_BAND_EPS = 1e-9

# Rebalance modes. WHOLE is the policy's own rule and the only one the base case may use;
# BREACHING is a declared sensitivity from the design doc and is not the policy.
REBALANCE_WHOLE = "whole"
REBALANCE_BREACHING = "breaching"

COST_BPS_ROUND_TRIP = 5.0        # base case; sensitivities at 10 and 20 are REPORTING

SYSTEM_VTI_W, SYSTEM_RSST_W = 0.81, 0.19       # the specified VTI/RSST dollar split
CORE_VIG_W, CORE_BND_W = 0.80, 0.20

VALUE_PROXY = "VTV"
TREND_ASSETS = ["SPY", "TLT", "GLD", "DBC", "IEF"]
TREND_MA = 200
FIN_SPREAD = 0.006               # annual, over BIL, on the stacked notional
SLEEVE_COST = 0.0005             # per unit sleeve turnover, as in stack_test.py
# RSST's NET expense ratio, 0.99%/yr (yfinance Ticker("RSST").get_info()["netExpenseRatio"]
# == 0.99, read 2026-08-27). The REAL fund's returns come from auto_adjust closes and are
# therefore NET of this fee. Without charging it the simulation is a GROSS-of-fee series
# spliced onto a NET-of-fee one -- an unmodelled ~0.99%/yr on 96% of the System bucket's
# history, one-directional, and it can only ever flatter the policy.
RSST_EXPENSE_RATIO = 0.0099

PRICE_TICKERS = sorted(set(
    ["VTI", "VTV", "VIG", "BND", "BIL", "RSST", "RSP", "IWD", "RPV"] + TREND_ASSETS
))

TRADING_DAYS = 252


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def equity_curve(returns, initial=1.0):
    r = pd.Series(returns).fillna(0.0)
    return initial * (1.0 + r).cumprod()


def max_drawdown(returns):
    """Deepest peak-to-trough fall of the compounded curve. NEGATIVE by construction.

    The starting capital is prepended as the first peak, so a fall from day one counts.
    Without it a series that only ever loses money reports a drawdown of zero.
    """
    eq = equity_curve(returns)
    if len(eq) < 1:
        return np.nan
    v = np.concatenate([[1.0], eq.to_numpy(dtype=float)])
    return float((v / np.maximum.accumulate(v) - 1.0).min())


def cagr(returns):
    """Annualised growth, matching stack_test.py's convention (252 bars to a year)."""
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return np.nan
    eq = float((1.0 + r).prod())
    if eq <= 0:
        return np.nan
    return eq ** (TRADING_DAYS / len(r)) - 1.0


def maxdd_edge(vti_maxdd, policy_maxdd):
    """abs(vti) - abs(policy). POSITIVE means the POLICY DREW DOWN LESS.

    This sign is load-bearing. Max drawdowns are negative numbers, so the naive
    vti - policy has the opposite meaning and a sign error here inverts the verdict
    while still reading as a pass. test_bucket_policy_lab pins it with a hand case.
    """
    return abs(float(vti_maxdd)) - abs(float(policy_maxdd))


def series_metrics(returns):
    r = pd.Series(returns).dropna()
    return {
        "sharpe": float(stats_lib.sharpe(r)),
        "cagr": float(cagr(r)),
        "maxdd": float(max_drawdown(r)),
        "n_obs": int(len(r)),
        "vol_ann": float(r.std() * np.sqrt(TRADING_DAYS)),
    }


# --------------------------------------------------------------------------------------
# return decomposition -- the machinery that makes "next open" mean next open
# --------------------------------------------------------------------------------------
def split_returns(open_df, close_df):
    """(overnight, intraday) with (1+on)(1+intra) == close_t / close_t-1.

    Where an open is missing or the identity does not hold (a stale or unadjusted
    open), fall back to putting the whole day in the intraday leg. That degrades the
    execution assumption toward close-to-close for that bar; it never fabricates one.
    """
    prev_close = close_df.shift(1)
    total = close_df / prev_close - 1.0
    on = open_df / prev_close - 1.0
    intra = close_df / open_df - 1.0
    bad = ~np.isfinite(on) | ~np.isfinite(intra)
    bad = bad | (((1.0 + on) * (1.0 + intra) - (1.0 + total)).abs() > 1e-8)
    on = on.where(~bad, 0.0)
    intra = intra.where(~bad, total)
    return on, intra


def cash_leg(irx_close, index):
    """Contemporaneous ^IRX -> a daily cash return, via swing_lib.daily_cash_rate.

    NOT a flat present-day sweep rate such as 3.5%; ^IRX averaged 0.01-0.30%
    across 2011-2016 and assuming 3.5% over 19 years invents return that never
    existed. The defect was caught and fixed once already; this reuses the fix.
    """
    s = pd.Series(irx_close).reindex(index).ffill()
    return s.map(swing_lib.daily_cash_rate).fillna(0.0)


# --------------------------------------------------------------------------------------
# RSST -- simulated pre-inception, the real fund spliced in from 2023-09-06
# --------------------------------------------------------------------------------------
def simulate_rsst(closes, opens, bil_close, expense_ratio=RSST_EXPENSE_RATIO):
    """stack_test.py's 100/100 stack: US equity + managed futures - financing - fee.

    sleeve: each of SPY/TLT/GLD/DBC/IEF on while above its 200d MA, equal split;
    financing BIL + 60bp annual on the stacked notional; 5bp per unit of sleeve
    turnover; RSST's 0.99%/yr net expense ratio. Read stack_test.py before changing
    the construction -- but NOT its timing, see below.

    EXECUTION TIMING -- where this deliberately departs from stack_test.py.
    stack_test.py is a close-to-close backtest: one `shift(1)` is the whole of its
    execution realism. This lab splits every day into an overnight leg and an intraday
    leg precisely so "executes at the next open" can mean what it says, and that makes
    ONE shift wrong here. The signal prints at close_t-1 and fills at open_t, so:

      overnight leg of day t (close_t-1 -> open_t)  is earned by the position put on at
                                                    open_t-1, i.e. sigw.shift(2)
      intraday leg of day t  (open_t -> close_t)    is earned by the position put on at
                                                    open_t,   i.e. sigw.shift(1)

    A single shift(1) on BOTH legs hands the sleeve the close_t-1 -> open_t gap on the
    strength of a signal that printed at close_t-1 -- a same-bar fill, and the one place
    in this lab where the next-open discipline was not honoured. Turnover cost lands on
    the bar the trade actually executes (turn.shift(1)) for the same reason.

    Financing is charged once per day on inv.shift(1), the notional carried from the
    open of day t. On the handful of bars where the sleeve changes size, the overnight
    notional was inv.shift(2); one overnight's financing on a 20% sleeve step is under
    a tenth of a basis point and splitting the daily rate across the two legs would be
    precision this data does not carry.
    """
    cl = closes[TREND_ASSETS]
    op = opens[TREND_ASSETS]
    on, intra = split_returns(op, cl)

    bil_ret = pd.Series(bil_close).pct_change().reindex(cl.index).fillna(0.0)
    fin = bil_ret + FIN_SPREAD / TRADING_DAYS

    # The mask is not cosmetic. `close > rolling(200).mean()` is FALSE while the mean is
    # still NaN, so an unmasked signal reads the warmup as "every sleeve leg is OFF" --
    # a finite, plausible number that is really just missing data, and no downstream
    # finiteness check would ever see it. NaN is the honest value there.
    #
    # The signal is read off auto_adjust=True closes. That is NOT lookahead: the
    # cumulative dividend factor for every date at or before t differs from the factor at
    # t only by dividends paid INSIDE the trailing window, which are known at t, and the
    # common post-t factor cancels because `close > 200d mean` is scale-invariant. Pinned
    # by test [9c], which builds two genuine vintages and gets identical signals.
    ma = cl.rolling(TREND_MA).mean()
    sig = (cl > ma).astype(float).where(ma.notna())
    sigw = sig / float(len(TREND_ASSETS))
    pos_on = sigw.shift(2)                                # held overnight into day t
    pos_intra = sigw.shift(1)                             # held from day t's open
    inv = sigw.sum(axis=1)
    turn = sigw.diff().abs().sum(axis=1).shift(1).fillna(0.0)   # charged where it fills

    sleeve_on = (pos_on * on).sum(axis=1)
    sleeve_intra = ((pos_intra * intra).sum(axis=1) - inv.shift(1) * fin
                    - turn * SLEEVE_COST - float(expense_ratio) / TRADING_DAYS)

    ok = pos_on.notna().all(axis=1) & pos_intra.notna().all(axis=1)
    spy_on, spy_intra = on["SPY"], intra["SPY"]
    rsst_on = (spy_on + sleeve_on).where(ok, np.nan)
    rsst_intra = (spy_intra + sleeve_intra).where(ok, np.nan)
    return rsst_on, rsst_intra


def splice_rsst(sim_on, sim_intra, real_close, real_open, inception=RSST_INCEPTION):
    """Simulated before inception, the real fund from inception onward.

    Returns (on, intra, spliced_from). The very first real bar has no prior close, so
    the simulation carries that one day; the fund's own returns start the day after.
    """
    on = sim_on.copy()
    intra = sim_intra.copy()
    spliced_from = None
    if real_close is not None:
        rc = pd.Series(real_close).dropna()
        if len(rc) > 1:
            r_on, r_intra = split_returns(pd.DataFrame({"R": real_open}),
                                          pd.DataFrame({"R": real_close}))
            r_on, r_intra = r_on["R"], r_intra["R"]
            live = on.index[(on.index >= pd.Timestamp(inception))
                            & np.isfinite(r_on.reindex(on.index))
                            & np.isfinite(r_intra.reindex(on.index))]
            if len(live):
                on.loc[live] = r_on.reindex(live)
                intra.loc[live] = r_intra.reindex(live)
                spliced_from = str(live[0].date())
    return on, intra, spliced_from


def sim_vs_real_diagnostics(sim_on, sim_intra, real_close, spy_close=None):
    """Everything the CORRELATION GATE CANNOT SEE, over the live overlap.

    Pearson correlation is invariant to scale and to location, so a simulation with half
    the volatility and double the return scores 1.00. The registered gate is the gate and
    it is not being changed here -- but a gate that cannot see a level or a risk bias has
    to be reported alongside the biases it is blind to, or the number reads as a clean
    bill of health it never issued.

    Also reports corr(SPY, real). If the whole managed-futures apparatus buys almost no
    correlation over simply holding SPY, then what the pre-2023 System bucket contains is
    levered US equity and not a diversifier -- which is an attribution claim, not a
    performance one, and it is the claim the drawdown criterion rests on.
    """
    out = {}
    if real_close is None:
        return out
    sim = (1.0 + sim_on) * (1.0 + sim_intra) - 1.0
    real = pd.Series(real_close).dropna().pct_change()
    idx = sim.index.intersection(real.index)
    d = pd.DataFrame({"sim": sim.reindex(idx), "real": real.reindex(idx)}).dropna()
    d = d[np.isfinite(d).all(axis=1)]
    if len(d) < 30:
        return out
    yrs = len(d) / float(TRADING_DAYS)
    cum_s = float((1.0 + d["sim"]).prod())
    cum_r = float((1.0 + d["real"]).prod())
    out["overlap_days"] = int(len(d))
    out["sim_cum_return"] = cum_s - 1.0
    out["real_cum_return"] = cum_r - 1.0
    out["sim_cagr"] = cum_s ** (1.0 / yrs) - 1.0
    out["real_cagr"] = cum_r ** (1.0 / yrs) - 1.0
    out["cagr_gap_sim_minus_real"] = out["sim_cagr"] - out["real_cagr"]
    out["sim_vol_ann"] = float(d["sim"].std() * np.sqrt(TRADING_DAYS))
    out["real_vol_ann"] = float(d["real"].std() * np.sqrt(TRADING_DAYS))
    out["vol_ratio_sim_over_real"] = out["sim_vol_ann"] / out["real_vol_ann"]
    out["sim_maxdd"] = float(max_drawdown(d["sim"]))
    out["real_maxdd"] = float(max_drawdown(d["real"]))
    b, a = np.polyfit(d["real"].to_numpy(), d["sim"].to_numpy(), 1)
    out["ols_beta_sim_on_real"] = float(b)
    out["ols_alpha_bp_per_day"] = float(a) * 1e4
    if spy_close is not None:
        spy = pd.Series(spy_close).pct_change().reindex(d.index)
        out["corr_spy_vs_real"] = float(spy.corr(d["real"]))
        out["corr_sim_vs_real"] = float(d["sim"].corr(d["real"]))
        out["corr_bought_by_the_sleeve"] = (out["corr_sim_vs_real"]
                                            - out["corr_spy_vs_real"])
    return out


def rsst_sim_correlation(sim_on, sim_intra, real_close):
    """Criterion 3: daily-return correlation, simulated vs real, over the live days.

    If this is low, 96% of the System bucket's history is fiction and criteria 1 and 2
    are measuring nothing. Reported whether it passes or fails.

    A Pearson correlation is scale- and location-invariant, so it cannot see a level or a
    volatility bias. sim_vs_real_diagnostics reports those; read them with this.
    """
    if real_close is None:
        return np.nan, 0
    sim = (1.0 + sim_on) * (1.0 + sim_intra) - 1.0
    real = pd.Series(real_close).dropna().pct_change()
    idx = sim.index.intersection(real.index)
    both = pd.DataFrame({"sim": sim.reindex(idx), "real": real.reindex(idx)}).dropna()
    both = both[np.isfinite(both).all(axis=1)]
    if len(both) < 30:
        return np.nan, len(both)
    return float(both["sim"].corr(both["real"])), int(len(both))


# --------------------------------------------------------------------------------------
# buckets
# --------------------------------------------------------------------------------------
def build_buckets(closes, opens, irx_close, value_proxy=VALUE_PROXY,
                  system_split=(SYSTEM_VTI_W, SYSTEM_RSST_W), rsst_inception=RSST_INCEPTION):
    """Five buckets as (overnight, intraday) return frames, plus diagnostics.

    System        VTI + RSST return stack at the specified 81/19 dollar split
    Value basket  VTV (index proxy -- NOT the named ticker list, see the docstring)
    Long-term     80% VIG + 20% BND
    Speculative   nothing (0% weight)
    Cash          contemporaneous ^IRX
    """
    on, intra = split_returns(opens, closes)
    sim_on, sim_intra = simulate_rsst(closes, opens, closes["BIL"])
    real_close = closes["RSST"] if "RSST" in closes.columns else None
    real_open = opens["RSST"] if "RSST" in opens.columns else None
    rsst_on, rsst_intra, spliced_from = splice_rsst(sim_on, sim_intra, real_close,
                                                    real_open, rsst_inception)
    w_vti, w_rsst = system_split

    b_on = pd.DataFrame(index=closes.index)
    b_intra = pd.DataFrame(index=closes.index)

    b_on["System (70/30)"] = w_vti * on["VTI"] + w_rsst * rsst_on
    b_intra["System (70/30)"] = w_vti * intra["VTI"] + w_rsst * rsst_intra

    b_on["Value basket"] = on[value_proxy]
    b_intra["Value basket"] = intra[value_proxy]

    b_on["Long-term core"] = CORE_VIG_W * on["VIG"] + CORE_BND_W * on["BND"]
    b_intra["Long-term core"] = CORE_VIG_W * intra["VIG"] + CORE_BND_W * intra["BND"]

    b_on["Speculative"] = 0.0
    b_intra["Speculative"] = 0.0

    b_on[CASH_BUCKET] = 0.0
    b_intra[CASH_BUCKET] = cash_leg(irx_close, closes.index)

    diag = {"rsst_spliced_from": spliced_from, "sim_on": sim_on, "sim_intra": sim_intra}
    return b_on, b_intra, diag


# --------------------------------------------------------------------------------------
# the rebalance rule -- as the policy specifies it, not invented
# --------------------------------------------------------------------------------------
def decide(values, targets=None, drift=DRIFT_RED, idle_frac=IDLE_CASH_FRAC,
           cash_bucket=CASH_BUCKET, mode=REBALANCE_WHOLE):
    """Read a close, return the target weights to execute at the NEXT open, or None.

    Rule 1 -- any bucket more than DRIFT_RED ABSOLUTE off its
    target breaches, and the WHOLE portfolio goes back to target. The policy's own
    wording: "rebalance deliberately toward policy -- once, not reactively."

    Rule 2 -- otherwise, cash more than 5% of total above its
    target deploys toward the LARGEST bucket gap.

    `mode` selects what a Rule 1 breach does, and ONLY the whole-portfolio mode is
    the policy's rule:

      REBALANCE_WHOLE     -- the policy's rule. Every bucket returns to target.
      REBALANCE_BREACHING -- a declared SENSITIVITY, not the policy. Only the
                             breaching bucket returns to target and cash absorbs
                             the difference, so every other bucket keeps its drift.
                             Cash is the funding account here for the same reason
                             the policy's idle-cash rule uses it: it is the only bucket
                             a real trade can settle against without touching a
                             position nobody decided to change.

    Returns (target_weights_or_None, reason).
    """
    targets = TARGET_POLICY if targets is None else targets
    if mode not in (REBALANCE_WHOLE, REBALANCE_BREACHING):
        raise ValueError("unknown rebalance mode %r" % (mode,))
    total = float(sum(values.values()))
    if total <= 0:
        return None, "no capital"

    weights = {b: values.get(b, 0.0) / total for b in targets}
    for b, tgt in targets.items():
        if abs(weights.get(b, 0.0) - tgt) > drift + _BAND_EPS:
            off = (weights.get(b, 0.0) - tgt) * 100.0
            if mode == REBALANCE_WHOLE:
                return dict(targets), "drift breach: %s %.1fpp off" % (b, off)
            # Breaching-only: move just this bucket, cash funds it. If the breaching
            # bucket IS cash, this degenerates to the whole-portfolio move, because
            # cash cannot fund itself -- return the full target rather than a no-op.
            if b == cash_bucket:
                return dict(targets), (
                    "drift breach: %s %.1fpp off (cash breach -> whole)" % (b, off))
            w_cash = weights.get(cash_bucket, 0.0)
            delta = tgt - weights.get(b, 0.0)
            # Buying needs cash to fund it, and this is a CASH account: cash cannot
            # go negative, that would be margin. Clamp the buy to what cash holds.
            # Selling (delta < 0) only credits cash, so it is unconstrained.
            capped = delta > w_cash + _BAND_EPS
            if capped:
                delta = w_cash
            if abs(delta) <= _BAND_EPS:
                return None, "drift breach: %s %.1fpp off but no cash to fund it" % (
                    b, off)
            new = dict(weights)
            new[b] = weights.get(b, 0.0) + delta
            new[cash_bucket] = w_cash - delta
            return new, "drift breach: %s %.1fpp off (breaching-only%s)" % (
                b, off, ", cash-capped" if capped else "")

    cash_tgt = targets.get(cash_bucket, 0.0)
    excess = values.get(cash_bucket, 0.0) - cash_tgt * total
    if excess > idle_frac * total + _BAND_EPS:
        gaps = sorted(
            ((b, targets[b] * total - values.get(b, 0.0)) for b in targets
             if b != cash_bucket and targets[b] * total > values.get(b, 0.0)),
            key=lambda x: -x[1])
        if not gaps:
            return None, "idle cash but no underweight bucket"
        into, gap = gaps[0]
        move = min(excess, gap)
        if move <= 0:
            return None, "idle cash but nothing to deploy"
        new = dict(weights)
        new[cash_bucket] = weights.get(cash_bucket, 0.0) - move / total
        new[into] = weights.get(into, 0.0) + move / total
        return new, "idle cash: deploy %.1f%% into %s" % (move / total * 100.0, into)

    return None, "in band"


def run_policy(b_on, b_intra, targets=None, cost_bps=COST_BPS_ROUND_TRIP, initial=1.0,
               cash_bucket=CASH_BUCKET, mode=REBALANCE_WHOLE):
    """Daily engine. Decision at close t executes at the open of t+1.

    Turnover is one-way: 0.5 * sum|dw|, so selling X of one bucket into another costs
    cost_bps of X. Returns equity, daily returns, the weight history and the log.
    """
    targets = TARGET_POLICY if targets is None else targets
    buckets = list(targets.keys())
    on = b_on[buckets].fillna(0.0)
    intra = b_intra[buckets].fillna(0.0)
    idx = on.index
    cost_rate = float(cost_bps) / 1e4

    values = {b: targets[b] * initial for b in buckets}
    eq = np.empty(len(idx), dtype=float)
    wt = np.empty((len(idx), len(buckets)), dtype=float)
    turn_hist = np.zeros(len(idx), dtype=float)
    eq[0] = float(sum(values.values()))
    wt[0] = [values[b] / eq[0] for b in buckets]

    pending, _reason = decide(values, targets, cash_bucket=cash_bucket, mode=mode)
    log = []
    n_rebal = 0

    on_v, intra_v = on.to_numpy(), intra.to_numpy()
    for i in range(1, len(idx)):
        # 1) overnight, on the OLD weights
        for j, b in enumerate(buckets):
            values[b] *= (1.0 + on_v[i, j])
        # 2) the open -- yesterday's decision executes here, and only here
        if pending is not None:
            total = float(sum(values.values()))
            new = {b: pending.get(b, 0.0) * total for b in buckets}
            traded = 0.5 * sum(abs(new[b] - values[b]) for b in buckets)
            cost = traded * cost_rate
            scale = (total - cost) / total if total > 0 else 1.0
            values = {b: new[b] * scale for b in buckets}
            turn_hist[i] = traded / total if total > 0 else 0.0
            n_rebal += 1
            log.append((str(idx[i].date()), turn_hist[i], cost))
            pending = None
        # 3) intraday, on the NEW weights
        for j, b in enumerate(buckets):
            values[b] *= (1.0 + intra_v[i, j])
        total = float(sum(values.values()))
        eq[i] = total
        wt[i] = [values[b] / total if total > 0 else 0.0 for b in buckets]
        # 4) read the close -> queue for tomorrow's open
        pending, _reason = decide(values, targets, cash_bucket=cash_bucket, mode=mode)

    equity = pd.Series(eq, index=idx, name="equity")
    return {
        "equity": equity,
        "returns": equity.pct_change(),
        "weights": pd.DataFrame(wt, index=idx, columns=buckets),
        "turnover": pd.Series(turn_hist, index=idx),
        "n_rebalances": n_rebal,
        "log": log,
    }


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def load_panel(dl_start=DL_START, window_end=WINDOW_END, tickers=None):
    import yfinance as yf
    tickers = PRICE_TICKERS if tickers is None else tickers
    end = str((pd.Timestamp(window_end) + pd.Timedelta(days=1)).date())
    print("downloading %d instruments %s -> %s ..." % (len(tickers), dl_start, window_end))
    raw = yf.download(tickers, start=dl_start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    if raw is None or raw.empty:
        raise SystemExit("ABORT: price download returned nothing.")
    closes, opens = raw["Close"], raw["Open"]
    irx = yf.download("^IRX", start=dl_start, end=end, auto_adjust=False, progress=False)
    if irx is None or irx.empty:
        raise SystemExit("ABORT: ^IRX download returned nothing. Cash cannot be a "
                         "flat 3.5% -- see the design note.")
    irx_close = irx["Close"]
    if isinstance(irx_close, pd.DataFrame):
        irx_close = irx_close.iloc[:, 0]
    return closes, opens, irx_close


def assert_window(index, start=WINDOW_START, end=WINDOW_END, tol_days=7):
    """The window pin, enforced rather than promised.

    The swing slate's pin fired in its real run. A window that quietly shifts turns a
    fixed bar into a moving one, so this aborts instead of warning.
    """
    if len(index) == 0:
        raise SystemExit("ABORT: empty window.")
    first, last = pd.Timestamp(index[0]), pd.Timestamp(index[-1])
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if not (s <= first <= s + pd.Timedelta(days=tol_days)):
        raise SystemExit(
            "ABORT -- WINDOW MISMATCH: registration pins the start at %s, the realised "
            "first bar is %s. The bar was fixed before the run; the window may not move."
            % (start, first.date()))
    if not (e - pd.Timedelta(days=tol_days) <= last <= e):
        raise SystemExit(
            "ABORT -- WINDOW MISMATCH: registration pins the end at %s, the realised "
            "last bar is %s." % (end, last.date()))
    print("window pin OK: %s -> %s (%d bars, %.1fy)"
          % (first.date(), last.date(), len(index), len(index) / TRADING_DAYS))


def assert_registration_window(path=PREREG_PATH, start=WINDOW_START, end=WINDOW_END):
    """The committed registration must name this window. It is read, never written."""
    if not os.path.exists(path):
        raise SystemExit("ABORT: no committed registration at %s" % path)
    with open(path, "r", encoding="utf-8") as fh:
        reg = json.load(fh)
    blob = json.dumps(reg)
    if start not in blob or end not in blob:
        raise SystemExit(
            "ABORT -- WINDOW MISMATCH: running %s to %s, but the committed registration "
            "names a different window." % (start, end))
    names = [c[0] for c in reg.get("criteria", [])]
    print("registration OK: %s names this window and criteria %s"
          % (os.path.basename(path), ", ".join(names)))
    return reg


# --------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------
def benchmarks(closes, opens, index):
    """VTI is the graded benchmark. SPY, RSP and 60/40 are reported alongside.

    NOT comparable to robustness.py's equal-weight, which uses a STATIC ticker list.
    """
    rets = closes.pct_change().reindex(index)
    out = pd.DataFrame(index=index)
    out["vti"] = rets["VTI"]
    out["spy"] = rets["SPY"]
    out["rsp"] = rets["RSP"]
    out["vti_bnd_6040"] = 0.60 * rets["VTI"] + 0.40 * rets["BND"]
    # The policy's own first bar has no prior close inside the window, so its return is
    # NaN there. Blanking the benchmarks' first bar too keeps every series on exactly
    # the same days -- otherwise VTI's Sharpe is computed over one more observation.
    out.iloc[0] = np.nan
    return out


def excess_of_cash_block(pol, vti, cash):
    """Criterion 1's number under the TEXTBOOK Sharpe, reported beside the graded one.

    stats_lib.sharpe is excess-of-ZERO -- the repo's stated convention, applied here to
    both series identically, and it is what the registered criterion was computed with.
    But the policy carries a 15% T-bill sleeve and the VTI benchmark carries no cash, so
    excess-of-zero credits that sleeve's risk-free return at near-zero volatility. The
    bias runs in the direction of the hypothesis under test, which is exactly the case
    where the other convention has to be on the page too.

    Also returns the constant risk-free rate at which the edge would reach zero.
    """
    i = pol.dropna().index.intersection(vti.dropna().index)
    p, v, c = pol.reindex(i), vti.reindex(i), pd.Series(cash).reindex(i).fillna(0.0)
    out = {
        "policy_sharpe_excess_cash": float(stats_lib.sharpe(p - c)),
        "vti_sharpe_excess_cash": float(stats_lib.sharpe(v - c)),
        "mean_cash_rate_ann": float(c.mean() * TRADING_DAYS),
    }
    out["sharpe_edge_vs_vti_excess_cash"] = (out["policy_sharpe_excess_cash"]
                                             - out["vti_sharpe_excess_cash"])

    def edge_at(rf_ann):
        d = rf_ann / TRADING_DAYS
        return float(stats_lib.sharpe(p - d)) - float(stats_lib.sharpe(v - d))

    lo, hi = 0.0, 0.50
    if edge_at(lo) * edge_at(hi) < 0:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if edge_at(lo) * edge_at(mid) <= 0:
                hi = mid
            else:
                lo = mid
        out["breakeven_rf_ann"] = 0.5 * (lo + hi)
    else:
        out["breakeven_rf_ann"] = None
    return out


def run(cost_bps=COST_BPS_ROUND_TRIP, value_proxy=VALUE_PROXY,
        system_split=(SYSTEM_VTI_W, SYSTEM_RSST_W), write=True, tag=None,
        mode=REBALANCE_WHOLE):
    reg = assert_registration_window()

    closes, opens, irx_close = load_panel()
    b_on, b_intra, diag = build_buckets(closes, opens, irx_close,
                                        value_proxy=value_proxy, system_split=system_split)

    need = ["VTI", "VTV", "VIG", "BND", "BIL", "SPY", "RSP"]
    win = closes.index[(closes.index >= pd.Timestamp(WINDOW_START))
                       & (closes.index <= pd.Timestamp(WINDOW_END))]
    missing = closes.loc[win, need].isna().sum()
    if missing.sum() > 0:
        raise SystemExit("ABORT: gaps inside the window: %s"
                         % missing[missing > 0].to_dict())
    assert_window(win)

    b_on_w, b_intra_w = b_on.loc[win], b_intra.loc[win]
    if not np.isfinite(b_on_w.to_numpy()).all() or not np.isfinite(b_intra_w.to_numpy()).all():
        raise SystemExit("ABORT: non-finite bucket returns inside the window -- the "
                         "200d MA warmup did not cover the window start.")

    real_rsst = closes["RSST"] if "RSST" in closes else None
    corr, n_live = rsst_sim_correlation(diag["sim_on"], diag["sim_intra"], real_rsst)
    sim_diag = sim_vs_real_diagnostics(diag["sim_on"], diag["sim_intra"], real_rsst,
                                       spy_close=closes["SPY"])

    res = run_policy(b_on_w, b_intra_w, cost_bps=cost_bps, mode=mode)
    pol = res["returns"]
    bench = benchmarks(closes, opens, win)

    m_pol = series_metrics(pol)
    m = {k: series_metrics(bench[k]) for k in bench.columns}

    wts = res["weights"]
    row_sums = wts.sum(axis=1)
    if (row_sums - 1.0).abs().max() > 1e-9 or (wts.to_numpy() < -1e-12).any():
        raise SystemExit("ABORT: weights left the simplex (sum!=1 or a negative bucket).")

    metrics = {
        "window_start": str(win[0].date()),
        "window_end": str(win[-1].date()),
        "n_days": int(len(win)),
        "cost_bps_round_trip": float(cost_bps),
        "value_proxy": value_proxy,
        # Recorded so a metrics file is never ambiguous about which rule produced
        # it. Only REBALANCE_WHOLE is the bucket policy; anything else is a
        # sensitivity and must not be read as the policy.
        "rebalance_mode": mode,
        "system_split_vti_rsst": list(system_split),
        "policy_sharpe": m_pol["sharpe"],
        "policy_cagr": m_pol["cagr"],
        "policy_maxdd": m_pol["maxdd"],
        "policy_vol_ann": m_pol["vol_ann"],
        "vti_sharpe": m["vti"]["sharpe"],
        "vti_cagr": m["vti"]["cagr"],
        "vti_maxdd": m["vti"]["maxdd"],
        "sharpe_edge_vs_vti": m_pol["sharpe"] - m["vti"]["sharpe"],
        "maxdd_edge_vs_vti": maxdd_edge(m["vti"]["maxdd"], m_pol["maxdd"]),
        "rsst_sim_corr": corr,
        "rsst_live_days": n_live,
        "rsst_spliced_from": diag["rsst_spliced_from"],
        "n_rebalances": int(res["n_rebalances"]),
        "avg_turnover_per_rebalance": float(
            res["turnover"][res["turnover"] > 0].mean()) if res["n_rebalances"] else 0.0,
        "total_turnover": float(res["turnover"].sum()),
        "rsst_expense_ratio_charged": float(RSST_EXPENSE_RATIO),
        "benchmarks": m,
        "registered_criteria": reg.get("criteria"),
        "graded_by": "grade_bucket_policy.py -> reports/bucket_policy_2026_08_grade.md",
    }

    # --- what the correlation gate cannot see, and what the sleeve actually contributes
    metrics["sim_vs_real_diagnostics"] = sim_diag
    cash = cash_leg(irx_close, win)
    metrics.update(excess_of_cash_block(pol, bench["vti"], cash))

    # Attribution counterfactual: delete the simulated leg outright -- System becomes
    # 100% VTI. If the graded edges barely move, the diversification story is not what
    # is producing them, whatever the stack is doing.
    on_all, intra_all = split_returns(opens, closes)
    cf_on, cf_intra = b_on_w.copy(), b_intra_w.copy()
    cf_on["System (70/30)"] = on_all["VTI"].reindex(win)
    cf_intra["System (70/30)"] = intra_all["VTI"].reindex(win)
    cf = run_policy(cf_on, cf_intra, cost_bps=cost_bps)
    m_cf = series_metrics(cf["returns"])
    metrics["counterfactual_system_all_vti"] = {
        "sharpe_edge_vs_vti": m_cf["sharpe"] - m["vti"]["sharpe"],
        "maxdd_edge_vs_vti": maxdd_edge(m["vti"]["maxdd"], m_cf["maxdd"]),
        "policy_sharpe": m_cf["sharpe"],
        "policy_maxdd": m_cf["maxdd"],
    }
    se = metrics["sharpe_edge_vs_vti"]
    metrics["counterfactual_system_all_vti"]["share_of_sharpe_edge_from_sim_leg"] = (
        (se - metrics["counterfactual_system_all_vti"]["sharpe_edge_vs_vti"]) / se
        if abs(se) > 1e-15 else None)

    ci = stats_lib.sharpe_ci(pol)
    ci_v = stats_lib.sharpe_ci(bench["vti"].dropna())
    metrics["policy_sharpe_ci95"] = [float(ci[1]), float(ci[2])]
    metrics["vti_sharpe_ci95"] = [float(ci_v[1]), float(ci_v[2])]

    out = pd.DataFrame({"policy": pol})
    for c in bench.columns:
        out[c] = bench[c]
    sim_tot = (1.0 + diag["sim_on"]) * (1.0 + diag["sim_intra"]) - 1.0
    out["rsst_sim"] = sim_tot.reindex(win)
    out["rsst_real"] = closes["RSST"].pct_change().reindex(win) if "RSST" in closes else np.nan
    for b in wts.columns:
        out["w_" + b.split(" ")[0].lower()] = wts[b]

    if write:
        base = "bucket_policy_2026_08"
        if tag:
            base += "_sensitivity_" + tag
        rp = os.path.join(REPORTS, base + "_returns.csv")
        mp = os.path.join(REPORTS, base + "_metrics.json")
        out.to_csv(rp, encoding="utf-8", float_format="%.10g")
        with open(mp, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        print("wrote %s" % rp)
        print("wrote %s" % mp)
        if tag is None:
            cp = os.path.join(REPORTS, base + "_construction.md")
            with open(cp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(construction_report(metrics))
            print("wrote %s" % cp)

    return metrics, out, res


def construction_report(metrics):
    """The construction caveats, written down instead of remembered.

    .md and never .txt: .gitignore:8 excludes reports/*.txt and the Mac receives
    reports/ only through git, so a .txt would exist on this PC and nowhere else.
    """
    d = metrics.get("sim_vs_real_diagnostics", {}) or {}
    cf = metrics.get("counterfactual_system_all_vti", {}) or {}
    L = ["# bucket_policy_2026_08 -- construction notes", "",
         "What the graded numbers rest on, measured rather than asserted. The verdict",
         "itself lives in `bucket_policy_2026_08_grade.md`.", "",
         "## 1. The validity gate, and what a correlation cannot see", ""]
    L.append("`rsst_sim_corr` = **%.4f** over %d overlapping live days, against a "
             "committed bar of >= 0.90." % (metrics["rsst_sim_corr"],
                                            metrics["rsst_live_days"]))
    L.append("")
    if d:
        L.append("A Pearson correlation is scale- and location-invariant, so it cannot "
                 "see either of the")
        L.append("biases that are actually present over those days:")
        L.append("")
        L.append("| | simulated | real RSST |")
        L.append("|---|---|---|")
        L.append("| CAGR | %+.2f%% | %+.2f%% |" % (d["sim_cagr"] * 100,
                                                   d["real_cagr"] * 100))
        L.append("| annualised vol | %.2f%% | %.2f%% |" % (d["sim_vol_ann"] * 100,
                                                           d["real_vol_ann"] * 100))
        L.append("| max drawdown | %.2f%% | %.2f%% |" % (d["sim_maxdd"] * 100,
                                                         d["real_maxdd"] * 100))
        L.append("")
        L.append("So the simulation overstates return by **%+.2fpp/yr** and understates "
                 "risk by **%.0f%%**"
                 % (d["cagr_gap_sim_minus_real"] * 100,
                    (1.0 - d["vol_ratio_sim_over_real"]) * 100))
        L.append("(OLS of sim on real: beta %.3f, alpha %+.2fbp/day). Both biases push "
                 "the same way as the"
                 % (d["ols_beta_sim_on_real"], d["ols_alpha_bp_per_day"]))
        L.append("two graded criteria -- more return, shallower drawdown -- and they are "
                 "applied to the 96% of")
        L.append("the System bucket's history where nobody can check.")
        L.append("")
        if "corr_spy_vs_real" in d:
            L.append("## 2. What the managed-futures apparatus is actually buying")
            L.append("")
            L.append("corr(sim, real) = %.4f. corr(**SPY alone**, real) = %.4f. The whole "
                     "trend sleeve -- five"
                     % (d["corr_sim_vs_real"], d["corr_spy_vs_real"]))
            L.append("assets, the 200d rule, the financing, the turnover model -- buys "
                     "%.3f of correlation over"
                     % d["corr_bought_by_the_sleeve"])
            L.append("simply holding SPY.")
            L.append("")
    if cf:
        L.append("Deleting the simulated leg outright (System = 100% VTI) moves the "
                 "graded numbers to")
        L.append("sharpe_edge %+0.4f (from %+0.4f) and maxdd_edge %+0.4f (from %+0.4f)."
                 % (cf["sharpe_edge_vs_vti"], metrics["sharpe_edge_vs_vti"],
                    cf["maxdd_edge_vs_vti"], metrics["maxdd_edge_vs_vti"]))
        if cf.get("share_of_sharpe_edge_from_sim_leg") is not None:
            L.append("So %.0f%% of the reported Sharpe edge comes from the simulated leg, "
                     "and essentially none"
                     % (cf["share_of_sharpe_edge_from_sim_leg"] * 100))
            L.append("of the drawdown edge does. The drawdown edge is coming from the "
                     "30% VTV / 25% VIG-BND /")
            L.append("15% cash weights, not from the stack -- the number is real, the "
                     "stated attribution is not.")
        L.append("")
    L.append("## 3. Sharpe convention")
    L.append("")
    L.append("The graded `sharpe_edge_vs_vti` is **excess-of-zero**, which is "
             "`stats_lib.sharpe` and the")
    L.append("convention every lab in this repo uses, applied identically to both series.")
    L.append("The policy holds a 15% T-bill sleeve and VTI holds no cash, so that "
             "convention credits the")
    L.append("sleeve's risk-free return at near-zero volatility. Excess-of-cash, using "
             "the same ^IRX the")
    L.append("lab uses for its cash bucket (mean %.4f%%/yr over the window):"
             % (metrics.get("mean_cash_rate_ann", 0.0) * 100))
    L.append("")
    L.append("| convention | policy | VTI | edge |")
    L.append("|---|---|---|---|")
    L.append("| excess-of-zero (graded) | %.4f | %.4f | %+0.4f |"
             % (metrics["policy_sharpe"], metrics["vti_sharpe"],
                metrics["sharpe_edge_vs_vti"]))
    L.append("| excess-of-cash | %.4f | %.4f | %+0.4f |"
             % (metrics.get("policy_sharpe_excess_cash", float("nan")),
                metrics.get("vti_sharpe_excess_cash", float("nan")),
                metrics.get("sharpe_edge_vs_vti_excess_cash", float("nan"))))
    L.append("")
    br = metrics.get("breakeven_rf_ann")
    if br is not None:
        L.append("The edge does not change sign: the constant risk-free rate at which it "
                 "reaches zero is")
        L.append("%.4f%%/yr, well above the %.4f%%/yr actually realised."
                 % (br * 100, metrics.get("mean_cash_rate_ann", 0.0) * 100))
        L.append("")
    L.append("## 4. Fees and execution")
    L.append("")
    L.append("The simulated RSST leg is charged **%.2f%%/yr**, RSST's net expense ratio. "
             "The real fund's"
             % (metrics.get("rsst_expense_ratio_charged", 0.0) * 100))
    L.append("returns are net of it by construction (they come from adjusted closes), so "
             "without this the")
    L.append("splice would put a gross-of-fee series in front of a net-of-fee one for 18 "
             "of 19 years.")
    L.append("")
    L.append("The trend sleeve fills at the **next open**: the overnight leg of day t is "
             "earned by the")
    L.append("position put on at open t-1 (`sigw.shift(2)`), the intraday leg by the "
             "position put on at")
    L.append("open t (`sigw.shift(1)`), and sleeve turnover is charged on the bar it "
             "fills. stack_test.py")
    L.append("uses a single shift because it is close-to-close; a single shift here would "
             "hand the sleeve the")
    L.append("close-to-open gap on the strength of a signal that printed at that close.")
    L.append("")
    return "\n".join(L) + "\n"


def _fmt(metrics):
    L = []
    L.append("window       %s -> %s  (%d bars)"
             % (metrics["window_start"], metrics["window_end"], metrics["n_days"]))
    L.append("costs        %.0fbp round trip on turnover; %d rebalances, %.2f total turnover"
             % (metrics["cost_bps_round_trip"], metrics["n_rebalances"],
                metrics["total_turnover"]))
    L.append("")
    L.append("%-22s%9s%9s%9s" % ("series", "Sharpe", "CAGR", "maxDD"))
    L.append("-" * 49)
    L.append("%-22s%9.3f%9.2f%%%8.1f%%" % ("POLICY", metrics["policy_sharpe"],
                                           metrics["policy_cagr"] * 100,
                                           metrics["policy_maxdd"] * 100))
    for k, v in metrics["benchmarks"].items():
        L.append("%-22s%9.3f%9.2f%%%8.1f%%" % (k, v["sharpe"], v["cagr"] * 100,
                                               v["maxdd"] * 100))
    L.append("-" * 49)
    L.append("")
    L.append("GRADED NUMBERS (the controller does the grading, not this script)")
    L.append("  sharpe_edge_vs_vti  %+0.4f   (bar >= 0.0)" % metrics["sharpe_edge_vs_vti"])
    L.append("  maxdd_edge_vs_vti   %+0.4f   (bar >  0.0; positive = policy drew down LESS)"
             % metrics["maxdd_edge_vs_vti"])
    corr = metrics["rsst_sim_corr"]
    L.append("  rsst_sim_corr       %s   (bar >= 0.90; %d overlapping live days)"
             % (("%+0.4f" % corr) if np.isfinite(corr) else "   nan", metrics["rsst_live_days"]))
    L.append("")
    L.append("  policy Sharpe 95%% CI [%.3f, %.3f]   VTI [%.3f, %.3f]"
             % (metrics["policy_sharpe_ci95"][0], metrics["policy_sharpe_ci95"][1],
                metrics["vti_sharpe_ci95"][0], metrics["vti_sharpe_ci95"][1]))

    L.append("")
    L.append("WHAT THE CORRELATION GATE CANNOT SEE (live overlap only)")
    d = metrics.get("sim_vs_real_diagnostics", {}) or {}
    if d:
        L.append("  sim CAGR %+.2f%%  vs real %+.2f%%   gap %+.2fpp/yr"
                 % (d["sim_cagr"] * 100, d["real_cagr"] * 100,
                    d["cagr_gap_sim_minus_real"] * 100))
        L.append("  sim vol  %6.2f%%  vs real %6.2f%%   sim maxDD %.2f%% vs real %.2f%%"
                 % (d["sim_vol_ann"] * 100, d["real_vol_ann"] * 100,
                    d["sim_maxdd"] * 100, d["real_maxdd"] * 100))
        L.append("  OLS sim on real: beta %.3f, alpha %+.2fbp/day"
                 % (d["ols_beta_sim_on_real"], d["ols_alpha_bp_per_day"]))
        if "corr_spy_vs_real" in d:
            L.append("  corr(sim, real) %.4f vs corr(SPY, real) %.4f -- the whole sleeve "
                     "buys %+.3f"
                     % (d["corr_sim_vs_real"], d["corr_spy_vs_real"],
                        d["corr_bought_by_the_sleeve"]))
    cf = metrics.get("counterfactual_system_all_vti", {}) or {}
    if cf:
        L.append("  delete the simulated leg (System = 100%% VTI): sharpe_edge %+0.4f, "
                 "maxdd_edge %+0.4f"
                 % (cf["sharpe_edge_vs_vti"], cf["maxdd_edge_vs_vti"]))
    L.append("")
    L.append("SHARPE CONVENTION")
    L.append("  graded (excess-of-zero, stats_lib)   edge %+0.4f"
             % metrics["sharpe_edge_vs_vti"])
    if "sharpe_edge_vs_vti_excess_cash" in metrics:
        L.append("  excess-of-cash (^IRX, %.4f%%/yr)     edge %+0.4f"
                 % (metrics["mean_cash_rate_ann"] * 100,
                    metrics["sharpe_edge_vs_vti_excess_cash"]))
        if metrics.get("breakeven_rf_ann") is not None:
            L.append("  breakeven risk-free rate for a zero edge: %.4f%%/yr"
                     % (metrics["breakeven_rf_ann"] * 100))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="bucket policy backtest")
    ap.add_argument("--cost-bps", type=float, default=COST_BPS_ROUND_TRIP)
    ap.add_argument("--value-proxy", default=VALUE_PROXY)
    ap.add_argument("--system-split", default="81/19")
    ap.add_argument("--rebalance-mode", default=REBALANCE_WHOLE,
                    choices=[REBALANCE_WHOLE, REBALANCE_BREACHING])
    args = ap.parse_args(argv)

    sp = tuple(float(x) / 100.0 for x in args.system_split.split("/"))
    # The split must be a split. Nothing downstream validates this -- build_buckets
    # just multiplies through -- so "81/50" would silently run a System bucket that
    # is 131% invested.
    if len(sp) != 2 or abs(sum(sp) - 1.0) > 1e-9:
        ap.error("--system-split must be two numbers summing to 100, got %r"
                 % args.system_split)
    # BOTH legs are compared, not just the first. Checking sp[0] alone let
    # "--system-split 81/50" evaluate as the base case, take tag=None, and overwrite
    # the registered, graded artifacts -- the same failure mode commit 858cd85
    # ("stop the sensitivity run from overwriting the registered result") was created
    # to prevent in the swing work. The guard has to cover every knob it gates.
    base = (abs(args.cost_bps - COST_BPS_ROUND_TRIP) < 1e-12
            and args.value_proxy == VALUE_PROXY
            and abs(sp[0] - SYSTEM_VTI_W) < 1e-12
            and abs(sp[1] - (1.0 - SYSTEM_VTI_W)) < 1e-12
            and args.rebalance_mode == REBALANCE_WHOLE)
    tag = None
    if not base:
        tag = "cost%g_%s_%s_%s" % (args.cost_bps, args.value_proxy,
                                  args.system_split.replace("/", "-"),
                                  args.rebalance_mode)
        print("SENSITIVITY RUN -- writing to the _sensitivity_%s names. This is "
              "REPORTING, not the graded base case; it may not be substituted for it."
              % tag)

    print("bucket policy backtest -- five-bucket reference policy vs VTI buy-and-hold")
    print("=" * 74)
    metrics, _out, _res = run(cost_bps=args.cost_bps, value_proxy=args.value_proxy,
                              system_split=sp, tag=tag,
                              mode=args.rebalance_mode)
    print("")
    print(_fmt(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
