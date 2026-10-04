#!/usr/bin/env python
"""Tests for bucket_policy_lab.py. Run: python test_bucket_policy_lab.py (not pytest).

Offline and deterministic: no network, no yfinance, synthetic panels only.

The five load-bearing tests, each of which was watched FAIL against a deliberately
broken copy of the lab before being kept:

  [1] the maxdd sign convention, hand-computed. abs(vti) - abs(policy). Max drawdowns
      are negative, so the naive vti - policy inverts the verdict AND still reads as a
      pass, which is the worst possible failure mode for a graded criterion.
  [2] one-bar execution delay, as a truncation-invariance canary. Replace every bar
      after a cut with noise; a causal engine's equity before the cut cannot move.
      Note what the canary does NOT cover: it catches FUTURE leakage only, because
      day t's return may legitimately depend on day t's close. Same-bar leakage in the
      trend sleeve needs its own hand-computed case, [9b], and a rebalance that mints
      money needs the value-conservation case in [2] -- weights that sum to 1 cannot
      see it, since scaling every bucket keeps them proportional.
  [4] the drift band fires at >10pp and NOT at exactly 10pp. A raw float compare fires
      on the exact boundary because 0.40 - 0.30 == 0.10000000000000003.
  [5] weights sum to 1.0 and no bucket goes negative, over a real engine run.
  [6] the cash rate is contemporaneous, not flat. A flat 3.5% across 19 years invents
      return that never existed.

Added after an adversarial review found the sleeve filling at the signal close:

  [9b2] the sleeve does NOT earn the close-to-open GAP on the signal bar. [9b] could
      not see this: its opens sit on the prior close, so the overnight leg is zero and
      shift(1) and shift(2) score identically. The whole defect lived in that gap.
  [9c] the 200d MA signal is invariant to the price VINTAGE. The review read
      auto_adjust=True as lookahead; it is not, because two vintages differ by one
      common constant on every date at or before the as-of day and the rule is
      scale-invariant. This builds both vintages and pins it, so the reasoning is
      executable rather than argued.
  [9d] the simulated leg is charged RSST's 0.99%/yr net expense ratio -- and the fee
      does not touch the spliced real days, which are already net.
  [9e] the correlation gate scores 1.0000 on a half-volatility, fat-alpha simulation.
      The level/vol/beta/alpha diagnostics are what catch that; the gate cannot.
  [9f] the excess-of-cash Sharpe is a different number from the graded excess-of-zero
      one whenever the policy holds cash and the benchmark does not.
"""
import sys

import numpy as np
import pandas as pd

import bucket_policy_lab as lab
import stats_lib

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


# --------------------------------------------------------------------------------------
# synthetic panels
# --------------------------------------------------------------------------------------
PANEL_TICKERS = sorted(set(["VTI", "VTV", "VIG", "BND", "BIL", "RSST", "RSP"]
                           + lab.TREND_ASSETS))


def _synthetic_panel(n_days=800, seed=7, start="2010-01-04"):
    """OHLC-ish panel: a close series per ticker plus an open that sits between the
    prior close and today's close, so the overnight/intraday split is non-trivial."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n_days)
    closes = pd.DataFrame(index=idx, dtype=float)
    opens = pd.DataFrame(index=idx, dtype=float)
    for k, t in enumerate(PANEL_TICKERS):
        if t == "RSST":
            closes[t] = np.nan          # pre-inception: nothing to splice
            opens[t] = np.nan
            continue
        drift = 0.0002 + 0.00005 * k
        vol = 0.004 + 0.002 * ((k % 4) + 1)
        if t == "BIL":
            drift, vol = 0.00008, 0.00002
        r = rng.normal(drift, vol, n_days)
        c = 100.0 * np.exp(np.cumsum(r))
        closes[t] = c
        gap = rng.normal(0.0, vol * 0.6, n_days)
        o = np.empty(n_days)
        o[0] = c[0] * (1 + gap[0])
        o[1:] = c[:-1] * (1 + gap[1:])
        opens[t] = o
    return closes, opens


def _flat_bucket_frames(n_days=40, start="2015-01-05"):
    """Zero-return bucket frames, ready to have one bar edited."""
    idx = pd.bdate_range(start, periods=n_days)
    cols = list(lab.TARGET_POLICY.keys())
    on = pd.DataFrame(0.0, index=idx, columns=cols)
    intra = pd.DataFrame(0.0, index=idx, columns=cols)
    return on, intra


# --------------------------------------------------------------------------------------
# [1] the sign convention -- hand-computed
# --------------------------------------------------------------------------------------
def test_maxdd_sign():
    print("\n[1] maxdd sign convention (hand-computed)")

    # Policy: -20% then +30%.  equity 1.00 -> 0.80 -> 1.04.  deepest fall = -20%.
    policy = pd.Series([-0.20, 0.30])
    # VTI:    -40% then +70%.  equity 1.00 -> 0.60 -> 1.02.  deepest fall = -40%.
    vti = pd.Series([-0.40, 0.70])

    p_dd, v_dd = lab.max_drawdown(policy), lab.max_drawdown(vti)
    check("policy maxDD is -0.20 by hand", abs(p_dd - (-0.20)) < 1e-12, "got %r" % p_dd)
    check("VTI maxDD is -0.40 by hand", abs(v_dd - (-0.40)) < 1e-12, "got %r" % v_dd)

    edge = lab.maxdd_edge(v_dd, p_dd)
    # abs(-0.40) - abs(-0.20) = +0.20.  The policy fell 20pp less, so the edge is
    # POSITIVE.  This is the whole convention.
    check("edge is +0.20: policy drew down LESS -> POSITIVE",
          abs(edge - 0.20) < 1e-12, "got %r" % edge)
    check("edge is NOT the naive vti - policy (which is -0.20 and reads as a fail)",
          abs(edge - (v_dd - p_dd)) > 0.39, "edge %r, naive %r" % (edge, v_dd - p_dd))

    # And the inverted case, so a sign flip cannot pass both halves.
    deep = pd.Series([-0.50, 1.20])          # equity 1.00 -> 0.50 -> 1.10
    d_dd = lab.max_drawdown(deep)
    check("a DEEPER policy drawdown gives a NEGATIVE edge",
          lab.maxdd_edge(v_dd, d_dd) < 0,
          "got %r" % lab.maxdd_edge(v_dd, d_dd))
    check("equal drawdowns give exactly zero edge (the bar is strict >)",
          abs(lab.maxdd_edge(v_dd, v_dd)) < 1e-15)

    # A series that only ever loses money must not report a drawdown of zero: the
    # starting capital is the first peak.
    only_down = pd.Series([-0.10, -0.10])
    check("a monotonically falling series has maxDD -19%, not 0",
          abs(lab.max_drawdown(only_down) - (0.81 - 1.0)) < 1e-12,
          "got %r" % lab.max_drawdown(only_down))


# --------------------------------------------------------------------------------------
# [2] one-bar execution delay
# --------------------------------------------------------------------------------------
def test_next_open_execution():
    print("\n[2] a decision read on a close executes at the NEXT open")
    on, intra = _flat_bucket_frames(n_days=20)
    idx = on.index
    # Day 5 close: System doubles intraday.  0.60 / 1.30 = 46.2% actual vs a 30%
    # target -> 16.2pp, past the 10pp band.  The rebalance may not happen on day 5.
    intra.iloc[5, list(on.columns).index("System (70/30)")] = 1.0

    res = lab.run_policy(on, intra, cost_bps=0.0)
    dates = [d for d, _t, _c in res["log"]]
    check("exactly one rebalance fires", len(dates) == 1, "got %r" % dates)
    check("it fires on day 6's OPEN, not day 5's close",
          dates and dates[0] == str(idx[6].date()),
          "got %r, day5=%s day6=%s" % (dates, idx[5].date(), idx[6].date()))

    w5 = res["weights"].iloc[5]
    check("day 5 still shows the DRIFTED weights (nothing traded yet)",
          abs(w5["System (70/30)"] - 0.60 / 1.30) < 1e-12,
          "got %r" % w5["System (70/30)"])
    w6 = res["weights"].iloc[6]
    check("day 6 shows the weights back at target",
          abs(w6["System (70/30)"] - 0.30) < 1e-12, "got %r" % w6["System (70/30)"])

    # Value conservation. A rebalance moves money BETWEEN buckets; at zero cost it
    # cannot change the total. The weights-sum-to-1 check cannot see this failure --
    # scaling every bucket by 1.02 keeps the weights proportional and still mints 2%.
    check("a zero-cost rebalance conserves total value EXACTLY",
          abs(float(res["equity"].iloc[6]) - float(res["equity"].iloc[5])) < 1e-12,
          "day5 %r day6 %r" % (float(res["equity"].iloc[5]),
                               float(res["equity"].iloc[6])))
    check("and day 5's equity is the hand value 1.30",
          abs(float(res["equity"].iloc[5]) - 1.30) < 1e-12,
          "got %r" % float(res["equity"].iloc[5]))

    # And the cost lands on the execution bar, not the signal bar.
    res_c = lab.run_policy(on, intra, cost_bps=100.0)
    check("day 5 equity is identical with and without costs (signal bar is untouched)",
          abs(float(res_c["equity"].iloc[5]) - float(res["equity"].iloc[5])) < 1e-12)
    check("day 6 equity is LOWER once costs bite",
          float(res_c["equity"].iloc[6]) < float(res["equity"].iloc[6]) - 1e-6)


def test_truncation_canary():
    print("\n[3] truncation-invariance canary -- future data cannot change past equity")
    closes, opens = _synthetic_panel(n_days=800)
    irx = pd.Series(3.0, index=closes.index)
    cut = 600
    warm = 250                                  # past the 200d MA warmup

    b_on, b_intra, _d = lab.build_buckets(closes, opens, irx)
    full = lab.run_policy(b_on.iloc[warm:], b_intra.iloc[warm:])["equity"]

    rng = np.random.default_rng(99)
    c2, o2 = closes.copy(), opens.copy()
    n = len(closes) - cut
    for t in PANEL_TICKERS:
        if t == "RSST":
            continue
        noise = rng.normal(0, 0.05, n)
        path = 500.0 * np.exp(np.cumsum(noise))
        c2.iloc[cut:, c2.columns.get_loc(t)] = path
        o2.iloc[cut:, o2.columns.get_loc(t)] = path * (1 + rng.normal(0, 0.02, n))
    irx2 = irx.copy()
    irx2.iloc[cut:] = 40.0                      # an absurd cash rate, after the cut

    b2_on, b2_intra, _d2 = lab.build_buckets(c2, o2, irx2)
    trunc = lab.run_policy(b2_on.iloc[warm:], b2_intra.iloc[warm:])["equity"]

    k = cut - warm - 1
    same = np.allclose(full.iloc[:k].to_numpy(), trunc.iloc[:k].to_numpy(),
                       rtol=1e-12, atol=1e-12)
    check("equity before the cut is bit-identical after the future is replaced by noise",
          same,
          "max abs diff %r" % float(np.max(np.abs(full.iloc[:k].to_numpy()
                                                  - trunc.iloc[:k].to_numpy()))))
    check("the garbling actually changed the future (the canary is not vacuous)",
          not np.allclose(full.iloc[k:].to_numpy(), trunc.iloc[k:].to_numpy()))


# --------------------------------------------------------------------------------------
# [4] the drift band
# --------------------------------------------------------------------------------------
def test_drift_band():
    print("\n[4] drift band: fires past 10pp, not AT 10pp")
    # Exactly +10pp on System and exactly -10pp on Cash.  Nothing may fire.
    # 0.40 - 0.30 evaluates to 0.10000000000000003, so a raw > compare fires here.
    at_band = {"System (70/30)": 0.40, "Value basket": 0.30, "Long-term core": 0.25,
               "Speculative": 0.0, "Cash": 0.05}
    check("the float hazard is real (0.40-0.30 > 0.10 in IEEE754)",
          (0.40 - 0.30) > 0.10)
    tgt, why = lab.decide(at_band)
    check("EXACTLY 10pp does NOT breach", tgt is None, "got %r (%s)" % (tgt, why))

    past = {"System (70/30)": 0.4001, "Value basket": 0.30, "Long-term core": 0.25,
            "Speculative": 0.0, "Cash": 0.0499}
    tgt, why = lab.decide(past)
    check("10.01pp DOES breach", tgt is not None, why)
    check("and the breach rebalances the WHOLE portfolio to target",
          tgt == dict(lab.TARGET_POLICY), "got %r" % tgt)

    under = {"System (70/30)": 0.1999, "Value basket": 0.30, "Long-term core": 0.25,
             "Speculative": 0.0, "Cash": 0.2501}
    check("a 10.01pp UNDERweight breaches too (the band is absolute, two-sided)",
          lab.decide(under)[0] is not None)

    just_inside = {"System (70/30)": 0.3999, "Value basket": 0.30,
                   "Long-term core": 0.25, "Speculative": 0.0, "Cash": 0.0501}
    check("9.99pp does not breach", lab.decide(just_inside)[0] is None)

    # scale invariance: the band is on WEIGHTS, not dollars
    big = {k: v * 250000.0 for k, v in at_band.items()}
    check("the band reads weights, so a $250k book at the same weights also holds",
          lab.decide(big)[0] is None)


def test_idle_cash_rule():
    print("\n[5] the idle-cash rule")
    # Cash +7pp over target: inside the drift band, past the 5%-of-total idle rule.
    v = {"System (70/30)": 0.28, "Value basket": 0.28, "Long-term core": 0.22,
         "Speculative": 0.0, "Cash": 0.22}
    tgt, why = lab.decide(v)
    check("7% idle cash triggers a deployment", tgt is not None, why)
    check("it is NOT a whole-portfolio rebalance", tgt != dict(lab.TARGET_POLICY))
    # gaps: System 2pp, Value 2pp, Core 3pp -> largest is Core, and it is filled exactly
    check("it deploys into the LARGEST gap (Long-term core, 3pp)",
          abs(tgt["Long-term core"] - 0.25) < 1e-12, "got %r" % tgt)
    check("cash falls by exactly what was deployed",
          abs(tgt["Cash"] - 0.19) < 1e-12, "got %r" % tgt["Cash"])
    check("the untouched buckets do not move",
          abs(tgt["System (70/30)"] - 0.28) < 1e-12
          and abs(tgt["Value basket"] - 0.28) < 1e-12)
    check("the proposed weights still sum to 1",
          abs(sum(tgt.values()) - 1.0) < 1e-12)

    exact = {"System (70/30)": 0.28, "Value basket": 0.28, "Long-term core": 0.24,
             "Speculative": 0.0, "Cash": 0.20}
    check("EXACTLY 5% excess does not trigger (the rule is strict >)",
          lab.decide(exact)[0] is None, "got %r" % (lab.decide(exact),))


def test_weights_stay_on_the_simplex():
    print("\n[6] weights sum to 1.0 and no bucket goes negative")
    closes, opens = _synthetic_panel(n_days=800, seed=11)
    irx = pd.Series(2.5, index=closes.index)
    b_on, b_intra, _d = lab.build_buckets(closes, opens, irx)
    res = lab.run_policy(b_on.iloc[250:], b_intra.iloc[250:], cost_bps=20.0)
    w = res["weights"]

    check("every row sums to 1.0", float((w.sum(axis=1) - 1.0).abs().max()) < 1e-12,
          "worst %r" % float((w.sum(axis=1) - 1.0).abs().max()))
    check("no bucket is ever negative", float(w.to_numpy().min()) >= -1e-15,
          "min %r" % float(w.to_numpy().min()))
    check("the zero-weight Speculative bucket stays at exactly zero",
          float(w["Speculative"].abs().max()) < 1e-15)
    check("no bucket ever exceeds 1.0", float(w.to_numpy().max()) <= 1.0 + 1e-12)
    check("equity is finite and positive throughout",
          bool(np.isfinite(res["equity"]).all()) and float(res["equity"].min()) > 0)

    # A rebalance to target must land ON target, not near it.
    if res["n_rebalances"]:
        d = res["log"][0][0]
        row = w.loc[pd.Timestamp(d)]
        drifted = max(abs(row[b] - t) for b, t in lab.TARGET_POLICY.items())
        check("after a rebalance bar the book is at policy (drift ~0 that day)",
              drifted < 0.02, "worst drift %.4f on %s" % (drifted, d))


# --------------------------------------------------------------------------------------
# [7] contemporaneous cash
# --------------------------------------------------------------------------------------
def test_cash_is_contemporaneous():
    print("\n[7] the cash rate is contemporaneous ^IRX, not a flat 3.5%")
    idx = pd.bdate_range("2010-01-04", periods=500)
    irx = pd.Series(5.00, index=idx)
    irx.iloc[100:] = 0.05                    # 2007's 5% into the ZIRP years, in miniature

    leg = lab.cash_leg(irx, idx)
    check("first half pays 5.00% annualised",
          abs(float(leg.iloc[0]) - 0.05 / 252.0) < 1e-15, "got %r" % float(leg.iloc[0]))
    check("second half pays 0.05% annualised",
          abs(float(leg.iloc[300]) - 0.0005 / 252.0) < 1e-18,
          "got %r" % float(leg.iloc[300]))
    check("the rate is NOT constant across the window", float(leg.std()) > 0)
    check("the two regimes differ by 100x, exactly as ^IRX did",
          abs(float(leg.iloc[0]) / float(leg.iloc[300]) - 100.0) < 1e-6)

    flat = 0.035 / 252.0
    earned = float((1.0 + leg).prod() - 1.0)
    assumed = (1.0 + flat) ** len(idx) - 1.0
    check("a flat 3.5% would invent return that never existed",
          assumed > earned * 1.5,
          "contemporaneous %.4f%% vs flat-3.5%% %.4f%%" % (earned * 100, assumed * 100))

    # swing_lib's clamp is the reused piece, so pin that it is actually reused.
    neg = pd.Series([-0.05, 0.0, 3.63], index=pd.bdate_range("2020-03-25", periods=3))
    negleg = lab.cash_leg(neg, neg.index)
    check("negative ^IRX prints clamp to zero (no sweep ever paid negative)",
          float(negleg.iloc[0]) == 0.0 and float(negleg.iloc[1]) == 0.0)
    check("3.63 is read as 3.63% annualised, not 363%",
          abs(float(negleg.iloc[2]) - 0.0363 / 252.0) < 1e-15)

    # and it must reach the engine: with flat prices, all growth is the cash sleeve
    on, intra = _flat_bucket_frames(n_days=300, start="2010-01-04")
    intra["Cash"] = lab.cash_leg(irx, on.index).to_numpy()
    res = lab.run_policy(on, intra, cost_bps=0.0)
    r = res["returns"].dropna()
    check("the engine's return varies with the rate, so cash is not hard-coded",
          float(r.iloc[:90].mean()) > float(r.iloc[-40:].mean()) * 10,
          "early %r late %r" % (float(r.iloc[:90].mean()), float(r.iloc[-40:].mean())))


# --------------------------------------------------------------------------------------
# supporting construction tests
# --------------------------------------------------------------------------------------
def test_split_returns_identity():
    print("\n[8] the overnight/intraday split reconstructs the close-to-close return")
    closes, opens = _synthetic_panel(n_days=120, seed=3)
    closes = closes.drop(columns=["RSST"])
    opens = opens.drop(columns=["RSST"])
    on, intra = lab.split_returns(opens, closes)
    total = closes.pct_change()
    recon = (1.0 + on) * (1.0 + intra) - 1.0
    d = (recon - total).abs().iloc[1:]
    check("(1+on)(1+intra) == close/close.shift(1) everywhere",
          float(d.to_numpy().max()) < 1e-12, "worst %r" % float(d.to_numpy().max()))
    check("the split is non-trivial (opens do not sit on the prior close)",
          float(on.iloc[1:].abs().to_numpy().mean()) > 1e-5)

    # a missing open degrades to close-to-close for that bar; it never invents one
    o2 = opens.copy()
    o2.iloc[5, 0] = np.nan
    on2, intra2 = lab.split_returns(o2, closes)
    check("a missing open falls back to the whole day intraday",
          float(on2.iloc[5, 0]) == 0.0
          and abs(float(intra2.iloc[5, 0]) - float(total.iloc[5, 0])) < 1e-12)


def test_rsst_construction():
    print("\n[9] RSST: stack_test.py's construction, and the splice")
    closes, opens = _synthetic_panel(n_days=800, seed=5)
    sim_on, sim_intra = lab.simulate_rsst(closes, opens, closes["BIL"])
    warm = 250
    check("the sleeve is NaN through the 200d MA warmup",
          bool(sim_on.iloc[:lab.TREND_MA - 1].isna().all()))
    check("and finite once warm", bool(np.isfinite(sim_on.iloc[warm:]).all()))

    sim_tot = ((1.0 + sim_on) * (1.0 + sim_intra) - 1.0).iloc[warm:]
    spy = closes["SPY"].pct_change().iloc[warm:]
    check("the stack is equity PLUS a sleeve, so it is more volatile than equity alone",
          float(sim_tot.std()) > float(spy.std()),
          "%r vs %r" % (float(sim_tot.std()), float(spy.std())))
    check("and it moves with equity (it is a stack, not a substitute)",
          float(sim_tot.corr(spy)) > 0.5, "corr %r" % float(sim_tot.corr(spy)))

    # splice: a synthetic 'real' fund over the last 200 bars
    real_c = pd.Series(np.nan, index=closes.index)
    real_o = pd.Series(np.nan, index=closes.index)
    tail = closes.index[-200:]
    real_c.loc[tail] = np.linspace(20.0, 30.0, 200)
    real_o.loc[tail] = np.linspace(20.0, 30.0, 200)
    inc = str(tail[0].date())
    on, intra, frm = lab.splice_rsst(sim_on, sim_intra, real_c, real_o, inception=inc)
    check("the splice starts at the fund's first FULL bar, not its inception bar",
          frm == str(tail[1].date()), "got %r" % frm)
    check("pre-inception days are untouched simulation",
          float((on.loc[:tail[0]].fillna(0) - sim_on.loc[:tail[0]].fillna(0))
                .abs().max()) < 1e-15)
    real_tot = real_c.pct_change()
    got = (1.0 + on.loc[tail[1]:]) * (1.0 + intra.loc[tail[1]:]) - 1.0
    check("post-inception days are the REAL fund's returns",
          float((got - real_tot.loc[tail[1]:]).abs().max()) < 1e-12)

    # the correlation gate reads sim vs real over the overlap, and nothing else
    corr, n = lab.rsst_sim_correlation(sim_on, sim_intra, real_c)
    check("rsst_sim_corr is computed over the overlapping live days only", n == 199,
          "got %r" % n)
    check("and it is a real correlation in [-1, 1]", np.isfinite(corr) and -1 <= corr <= 1,
          "got %r" % corr)
    same, _n2 = lab.rsst_sim_correlation(
        sim_on, sim_intra,
        (1.0 + ((1.0 + sim_on) * (1.0 + sim_intra) - 1.0).fillna(0)).cumprod() * 10.0)
    check("a perfectly tracking fund correlates 1.0 (the gate can pass)",
          abs(same - 1.0) < 1e-9, "got %r" % same)


def test_sleeve_signal_is_not_read_same_bar():
    print("\n[9b] the trend sleeve trades on YESTERDAY's signal, hand-computed")
    # Truncation invariance catches FUTURE leakage. It cannot catch same-bar leakage,
    # because day t's return legitimately depends on day t's close. This does.
    #
    # Every trend asset sits flat at 100 for 300 days, so close > MA is False and the
    # sleeve is entirely OFF. On day k GLD jumps 100 -> 110. The signal only turns on
    # at that close, so a causal sleeve holds NOTHING through the jump and captures
    # none of the +10%. A sleeve reading its own bar captures 1/5 * 10% = +2.00%.
    n, k = 320, 305
    idx = pd.bdate_range("2010-01-04", periods=n)
    closes = pd.DataFrame(100.0, index=idx, columns=PANEL_TICKERS, dtype=float)
    closes["RSST"] = np.nan
    closes.iloc[k:, closes.columns.get_loc("GLD")] = 110.0
    closes.iloc[k + 1:, closes.columns.get_loc("GLD")] = 111.10   # +1% the NEXT day
    opens = closes.shift(1)                      # opens at the prior close: no gap leg
    opens.iloc[0] = closes.iloc[0]

    er = lab.RSST_EXPENSE_RATIO / lab.TRADING_DAYS
    sim_on, sim_intra = lab.simulate_rsst(closes, opens, closes["BIL"])
    tot = (1.0 + sim_on) * (1.0 + sim_intra) - 1.0

    # Nothing is charged on the signal bar at all: the sleeve holds nothing, and the
    # turnover it just decided on has not executed yet. Only the fund's fee accrues.
    expected_k = -er
    check("the sleeve captures NONE of the +10% jump on the signal bar",
          abs(float(tot.iloc[k]) - expected_k) < 1e-12,
          "got %+.6f, a same-bar sleeve would give %+.6f" % (float(tot.iloc[k]), 0.02))
    check("and it is nowhere near the +2.00% a same-bar sleeve would book",
          float(tot.iloc[k]) < 0.001, "got %r" % float(tot.iloc[k]))

    # one bar later the exposure has arrived: 1/5 of GLD's +1%, less financing, less the
    # sleeve's turnover -- which is charged HERE, on the bar the trade actually fills
    fin = lab.FIN_SPREAD / lab.TRADING_DAYS
    expected_k1 = 0.2 * 0.01 - 0.2 * fin - 0.2 * lab.SLEEVE_COST - er
    check("the exposure arrives exactly one bar late (+1% * 1/5, less financing)",
          abs(float(tot.iloc[k + 1]) - expected_k1) < 1e-12,
          "got %r expected %r" % (float(tot.iloc[k + 1]), expected_k1))
    check("before the jump the sleeve is flat and the stack is just equity, less the fee",
          abs(float(tot.iloc[k - 1]) - (-er)) < 1e-15, "got %r" % float(tot.iloc[k - 1]))


def test_sleeve_fills_at_the_next_open_not_the_signal_close():
    print("\n[9b2] the sleeve does NOT earn the close-to-open gap on the signal bar")
    # [9b] cannot catch this defect: its opens sit exactly on the prior close, so the
    # overnight leg is identically zero and both `sigw.shift(1)` and `sigw.shift(2)`
    # score the same. The whole error lives in that gap.
    #
    # GLD is flat at 100 until day k, where its CLOSE prints 110 -- the signal turns on
    # AT that close. Day k+1 then GAPS: it opens at 121 (+10% overnight) and closes
    # right there (0% intraday). A sleeve that fills at the next OPEN holds nothing
    # through that gap and earns none of it. A sleeve carrying sigw.shift(1) into the
    # overnight leg books 1/5 * 10% = +2.00% on a signal that printed at the close
    # before the gap -- a same-bar fill wearing a one-bar delay.
    n, k = 320, 305
    idx = pd.bdate_range("2010-01-04", periods=n)
    closes = pd.DataFrame(100.0, index=idx, columns=PANEL_TICKERS, dtype=float)
    closes["RSST"] = np.nan
    g = closes.columns.get_loc("GLD")
    closes.iloc[k, g] = 110.0
    closes.iloc[k + 1:, g] = 121.0
    opens = closes.shift(1)
    opens.iloc[0] = closes.iloc[0]
    opens.iloc[k + 1, g] = 121.0                 # the whole day is an overnight GAP

    on, intra = lab.split_returns(opens[lab.TREND_ASSETS], closes[lab.TREND_ASSETS])
    check("the test panel really does put the whole move in the overnight leg",
          abs(float(on.iloc[k + 1]["GLD"]) - 0.10) < 1e-12
          and abs(float(intra.iloc[k + 1]["GLD"])) < 1e-15,
          "on %r intra %r" % (float(on.iloc[k + 1]["GLD"]),
                              float(intra.iloc[k + 1]["GLD"])))

    er = lab.RSST_EXPENSE_RATIO / lab.TRADING_DAYS
    fin = lab.FIN_SPREAD / lab.TRADING_DAYS
    sim_on, sim_intra = lab.simulate_rsst(closes, opens, closes["BIL"])
    tot = (1.0 + sim_on) * (1.0 + sim_intra) - 1.0

    same_bar = 0.2 * 0.10                        # what a shift(1) overnight leg books
    expected = -0.2 * fin - 0.2 * lab.SLEEVE_COST - er
    check("the sleeve earns NONE of the close-to-open gap it was not yet holding",
          abs(float(tot.iloc[k + 1]) - expected) < 1e-12,
          "got %+.6f, expected %+.6f, a signal-close fill would book %+.6f"
          % (float(tot.iloc[k + 1]), expected, same_bar))
    check("and it is nowhere near the +2.00% that fill would have booked",
          float(tot.iloc[k + 1]) < 0.001, "got %r" % float(tot.iloc[k + 1]))
    check("the overnight leg itself is exactly the SPY leg, with no sleeve in it",
          abs(float(sim_on.iloc[k + 1])) < 1e-15, "got %r" % float(sim_on.iloc[k + 1]))

    # and the exposure IS there the following day, so the fix is a delay, not a deletion
    closes2 = closes.copy()
    closes2.iloc[k + 2:, g] = 133.1              # +10% on day k+2, intraday
    opens2 = opens.copy()
    opens2.iloc[k + 2, g] = 121.0
    s_on2, s_in2 = lab.simulate_rsst(closes2, opens2, closes2["BIL"])
    tot2 = (1.0 + s_on2) * (1.0 + s_in2) - 1.0
    check("one bar later the sleeve is holding and does earn its 1/5 share",
          abs(float(tot2.iloc[k + 2]) - (0.2 * 0.10 - 0.2 * fin - er)) < 1e-12,
          "got %r" % float(tot2.iloc[k + 2]))


def test_sleeve_signal_is_vintage_invariant():
    print("\n[9c] the 200d MA signal is invariant to the price vintage (no lookahead)")
    # The claim under test: `auto_adjust=True` back-adjusts every close by the dividends
    # paid AFTER it, so a signal read off adjusted closes is reading post-t information.
    #
    # It is not. A vintage taken as of T differs from today's vintage, on every date at
    # or before T, by ONE common constant -- the product of the adjustments for
    # dividends after T -- and `close > 200d mean` is scale-invariant. The dividends
    # INSIDE the trailing window do move the signal relative to an unadjusted price
    # series, but those are known at t. This builds two genuine vintages and checks the
    # sleeve is bit-identical between them.
    n = 700
    idx = pd.bdate_range("2010-01-04", periods=n)
    rng = np.random.default_rng(21)
    raw_c = pd.DataFrame(index=idx, dtype=float)
    raw_o = pd.DataFrame(index=idx, dtype=float)
    for j, t in enumerate(PANEL_TICKERS):
        if t == "RSST":
            raw_c[t] = np.nan
            raw_o[t] = np.nan
            continue
        r = rng.normal(0.0003, 0.009, n)
        c = 100.0 * np.exp(np.cumsum(r))
        raw_c[t] = c
        raw_o[t] = np.concatenate([[c[0]], c[:-1] * (1 + rng.normal(0, 0.003, n - 1))])

    # quarterly dividends, 0.5% of price, on the same ex-dates for every asset
    ex_days = list(range(45, n, 63))

    def vintage(asof_i):
        """Back-adjust using ONLY the dividends with an ex-date at or before asof_i."""
        fc, fo = raw_c.copy(), raw_o.copy()
        factor = pd.Series(1.0, index=idx)
        for e in ex_days:
            if e > asof_i:
                continue
            amt_frac = 0.005
            factor.iloc[:e] *= (1.0 - amt_frac)
        return fc.mul(factor, axis=0), fo.mul(factor, axis=0)

    T = 500
    c_old, o_old = vintage(T)                    # what a trader saw on day T
    c_new, o_new = vintage(n - 1)                # what today's download returns

    ratio = (c_new.iloc[:T + 1] / c_old.iloc[:T + 1]).dropna(axis=1, how="all")
    spread = float((ratio.max() - ratio.min()).abs().max())
    check("the two vintages differ by ONE constant factor on every date up to T",
          spread < 1e-12, "worst spread across dates %r" % spread)

    a_on, a_in = lab.simulate_rsst(c_old, o_old, c_old["BIL"])
    b_on, b_in = lab.simulate_rsst(c_new, o_new, c_new["BIL"])
    d_on = (a_on.iloc[:T + 1] - b_on.iloc[:T + 1]).abs().max()
    d_in = (a_in.iloc[:T + 1] - b_in.iloc[:T + 1]).abs().max()
    check("the simulated RSST leg is identical between the two vintages",
          float(d_on) < 1e-12 and float(d_in) < 1e-12,
          "worst on %r intra %r" % (float(d_on), float(d_in)))

    # the invariance is the POINT, so pin it directly too: an arbitrary rescale of the
    # whole panel cannot move a close-vs-mean comparison
    s1, _ = lab.simulate_rsst(c_new, o_new, c_new["BIL"])
    s2, _ = lab.simulate_rsst(c_new * 3.7, o_new * 3.7, c_new["BIL"] * 3.7)
    check("and a x3.7 rescale of the panel moves nothing either",
          float((s1 - s2).abs().max()) < 1e-12,
          "worst %r" % float((s1 - s2).abs().max()))


def test_expense_ratio_is_charged_on_the_simulation():
    print("\n[9d] the simulated RSST leg is charged its net expense ratio")
    closes, opens = _synthetic_panel(n_days=600, seed=17)
    gross_on, gross_in = lab.simulate_rsst(closes, opens, closes["BIL"], expense_ratio=0.0)
    net_on, net_in = lab.simulate_rsst(closes, opens, closes["BIL"])

    check("the ratio charged is RSST's 0.99%/yr net expense ratio",
          abs(lab.RSST_EXPENSE_RATIO - 0.0099) < 1e-12,
          "got %r" % lab.RSST_EXPENSE_RATIO)
    d = (gross_in - net_in).dropna()
    per_day = lab.RSST_EXPENSE_RATIO / lab.TRADING_DAYS
    check("it is exactly ER/252 per day, every day, on the intraday leg",
          float((d - per_day).abs().max()) < 1e-16,
          "worst %r" % float((d - per_day).abs().max()))
    check("the overnight leg is untouched (the fee is charged once, not twice)",
          float((gross_on - net_on).abs().max()) < 1e-18)
    check("a year of it compounds to -0.985%, the simple 0.99% less its own compounding",
          abs(((1.0 - per_day) ** 252 - 1.0) + 0.0098513) < 1e-6,
          "got %r" % ((1.0 - per_day) ** 252 - 1.0))

    # it must NOT touch the spliced real days: the fund's own returns are already net
    real_c = pd.Series(np.nan, index=closes.index)
    real_o = pd.Series(np.nan, index=closes.index)
    tail = closes.index[-200:]
    real_c.loc[tail] = np.linspace(20.0, 30.0, 200)
    real_o.loc[tail] = np.linspace(20.0, 30.0, 200)
    on, intra, _f = lab.splice_rsst(net_on, net_in, real_c, real_o,
                                    inception=str(tail[0].date()))
    got = (1.0 + on.loc[tail[1]:]) * (1.0 + intra.loc[tail[1]:]) - 1.0
    check("post-splice days carry the fund's own NET returns, with no second fee",
          float((got - real_c.pct_change().loc[tail[1]:]).abs().max()) < 1e-12)

    # and it cannot flatter the gate, because a constant shift leaves Pearson alone
    c_gross, _n = lab.rsst_sim_correlation(gross_on, gross_in, real_c)
    c_net, _n2 = lab.rsst_sim_correlation(net_on, net_in, real_c)
    # Pearson is location-invariant, so the fee cannot buy correlation. It is not
    # EXACTLY zero only because the gate correlates the compounded total return
    # (1+on)(1+intra)-1, where the fee also removes a c*on cross term -- second order,
    # and it lands at 1e-6, not at the 1e-3 that would make this a lever.
    check("the fee does not move rsst_sim_corr (a constant cannot change a correlation)",
          abs(c_gross - c_net) < 1e-5, "gross %r net %r" % (c_gross, c_net))


def test_diagnostics_see_what_correlation_cannot():
    print("\n[9e] the level/vol diagnostics catch what a correlation is blind to")
    # A simulation with HALF the volatility and a fat positive drift correlates 1.0000
    # with the real fund. That is not a bug in the correlation -- it is what Pearson
    # means. It is a bug in reading the correlation as a validity certificate.
    idx = pd.bdate_range("2023-09-06", periods=400)
    rng = np.random.default_rng(5)
    real_r = pd.Series(rng.normal(0.0003, 0.012, len(idx)), index=idx)
    real_close = 20.0 * (1.0 + real_r).cumprod()
    real_close.iloc[0] = 20.0

    sim_tot = 0.5 * real_close.pct_change().fillna(0.0) + 0.0010
    sim_on = pd.Series(0.0, index=idx)
    sim_in = sim_tot

    corr, n = lab.rsst_sim_correlation(sim_on, sim_in, real_close)
    check("the gate scores a PERFECT 1.0000 on a half-vol, fat-alpha simulation",
          abs(corr - 1.0) < 1e-9, "got %r" % corr)

    d = lab.sim_vs_real_diagnostics(sim_on, sim_in, real_close, spy_close=real_close)
    check("the vol ratio catches the halving", abs(d["vol_ratio_sim_over_real"] - 0.5) < 1e-6,
          "got %r" % d["vol_ratio_sim_over_real"])
    check("the OLS beta catches it too", abs(d["ols_beta_sim_on_real"] - 0.5) < 1e-6,
          "got %r" % d["ols_beta_sim_on_real"])
    check("the alpha catches the 10bp/day the correlation could not see",
          abs(d["ols_alpha_bp_per_day"] - 10.0) < 0.2,
          "got %r" % d["ols_alpha_bp_per_day"])
    check("and the CAGR gap is large and positive",
          d["cagr_gap_sim_minus_real"] > 0.10, "got %r" % d["cagr_gap_sim_minus_real"])
    check("the diagnostics report the same overlap the gate used",
          d["overlap_days"] == n, "%r vs %r" % (d["overlap_days"], n))


def test_excess_of_cash_sharpe_block():
    print("\n[9f] the excess-of-cash Sharpe is reported beside the graded one")
    idx = pd.bdate_range("2010-01-04", periods=2520)
    rng = np.random.default_rng(8)
    cash = pd.Series(0.03 / 252.0, index=idx)
    # a cash-heavy series and an all-equity one with the SAME excess-of-zero Sharpe edge
    vti = pd.Series(rng.normal(0.0004, 0.011, len(idx)), index=idx)
    pol = 0.85 * vti + 0.15 * cash

    blk = lab.excess_of_cash_block(pol, vti, cash)
    z_edge = stats_lib.sharpe(pol) - stats_lib.sharpe(vti)
    check("excess-of-cash and excess-of-zero are NOT the same number here",
          abs(blk["sharpe_edge_vs_vti_excess_cash"] - z_edge) > 1e-6,
          "zero %r cash %r" % (z_edge, blk["sharpe_edge_vs_vti_excess_cash"]))
    check("the cash sleeve is what makes the difference: the gap has the sign of the "
          "cash rate",
          (blk["sharpe_edge_vs_vti_excess_cash"] - z_edge) < 0,
          "zero %r cash %r" % (z_edge, blk["sharpe_edge_vs_vti_excess_cash"]))
    check("it reports the realised mean cash rate, not an assumed one",
          abs(blk["mean_cash_rate_ann"] - 0.03) < 1e-9,
          "got %r" % blk["mean_cash_rate_ann"])
    check("a zero cash rate collapses the two conventions onto each other",
          abs(lab.excess_of_cash_block(pol, vti, cash * 0.0)[
              "sharpe_edge_vs_vti_excess_cash"] - z_edge) < 1e-12)


def test_costs_and_turnover():
    print("\n[10] 5bp round-trip on turnover")
    on, intra = _flat_bucket_frames(n_days=20)
    intra.iloc[5, list(on.columns).index("System (70/30)")] = 1.0

    free = lab.run_policy(on, intra, cost_bps=0.0)
    paid = lab.run_policy(on, intra, cost_bps=5.0)
    turn = float(paid["turnover"].iloc[6])
    check("turnover is one-way (0.5 * sum|dw|)", turn > 0, "got %r" % turn)

    lost = 1.0 - float(paid["equity"].iloc[6]) / float(free["equity"].iloc[6])
    check("the drag is turnover * 5bp, to the basis point",
          abs(lost - turn * 5e-4) < 1e-9, "lost %r, expected %r" % (lost, turn * 5e-4))
    check("20bp costs exactly 4x as much as 5bp",
          abs((1.0 - float(lab.run_policy(on, intra, cost_bps=20.0)["equity"].iloc[6])
               / float(free["equity"].iloc[6])) - 4.0 * lost) < 1e-9)
    check("with zero drift there is no turnover and no cost at all",
          lab.run_policy(*_flat_bucket_frames(n_days=20),
                         cost_bps=99.0)["n_rebalances"] == 0)


def test_window_pin():
    print("\n[11] the window pin aborts rather than warning")
    idx = pd.bdate_range(lab.WINDOW_START, lab.WINDOW_END)
    lab.assert_window(idx)                        # must not raise
    check("the real window passes the pin", True)

    for bad, why in [(pd.bdate_range("2009-01-02", lab.WINDOW_END), "late start"),
                     (pd.bdate_range(lab.WINDOW_START, "2020-01-02"), "early end")]:
        raised = False
        try:
            lab.assert_window(bad)
        except SystemExit:
            raised = True
        check("a %s window ABORTS" % why, raised)


def test_metrics_agree_with_hand_arithmetic():
    print("\n[12] Sharpe/CAGR come from the shared library, not a hand-roll")
    import stats_lib
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0004, 0.01, 2520))
    m = lab.series_metrics(r)
    check("sharpe is stats_lib.sharpe", abs(m["sharpe"] - stats_lib.sharpe(r)) < 1e-15)
    check("cagr compounds the actual path",
          abs((1.0 + m["cagr"]) ** (len(r) / 252.0) - float((1.0 + r).prod())) < 1e-6,
          "got %r" % m["cagr"])
    check("a constant 0 return series has zero drawdown",
          lab.max_drawdown(pd.Series([0.0] * 10)) == 0.0)


def test_breaching_only_rebalance_mode():
    print("\n[13] breaching-only rebalance (a declared SENSITIVITY, not the policy)")
    T = lab.TARGET_POLICY
    cash = lab.CASH_BUCKET

    # A 15pp System overweight with every other bucket already at target. Both modes
    # must land on the same place here -- there is nothing else to move. This is the
    # degenerate case, and it is why the discriminating case below is needed.
    v = {"System (70/30)": 45.0, "Value basket": 30.0, "Long-term core": 25.0,
         "Speculative": 0.0, cash: 0.0}
    w_whole, _ = lab.decide(v, mode=lab.REBALANCE_WHOLE)
    w_brch, _ = lab.decide(v, mode=lab.REBALANCE_BREACHING)
    check("breaching: degenerate case matches whole-portfolio",
          all(abs(w_whole[b] - w_brch[b]) < 1e-12 for b in T))

    # The discriminating case: OTHER buckets are off target too. Whole-portfolio
    # resets everything; breaching-only must leave the others drifted. If this test
    # passes under both modes, the mode is not wired up.
    v2 = {"System (70/30)": 45.0, "Value basket": 20.0, "Long-term core": 30.0,
          "Speculative": 0.0, cash: 5.0}
    w_whole2, _ = lab.decide(v2, mode=lab.REBALANCE_WHOLE)
    w_brch2, _ = lab.decide(v2, mode=lab.REBALANCE_BREACHING)
    tot2 = sum(v2.values())
    check("breaching: the BREACHING bucket goes to target",
          abs(w_brch2["System (70/30)"] - T["System (70/30)"]) < 1e-12)
    check("breaching: a NON-breaching bucket keeps its drift",
          abs(w_brch2["Value basket"] - v2["Value basket"] / tot2) < 1e-12,
          "got %r" % w_brch2["Value basket"])
    check("breaching: whole-portfolio mode does NOT keep that drift (modes differ)",
          abs(w_whole2["Value basket"] - w_brch2["Value basket"]) > 1e-9)
    check("breaching: cash funds the whole move",
          abs((w_brch2[cash] - v2[cash] / tot2)
              + (w_brch2["System (70/30)"] - v2["System (70/30)"] / tot2)) < 1e-12)
    check("breaching: weights still sum to 1",
          abs(sum(w_brch2.values()) - 1.0) < 1e-12)

    # Cash cannot go negative -- this is a CASH account, not margin.
    v3 = {"System (70/30)": 5.0, "Value basket": 30.0, "Long-term core": 25.0,
          "Speculative": 0.0, cash: 2.0}
    w3, why3 = lab.decide(v3, mode=lab.REBALANCE_BREACHING)
    check("breaching: an underfunded buy is capped at available cash",
          w3[cash] >= -1e-12 and "cash-capped" in why3, "got %r" % why3)
    check("breaching: capped move still sums to 1",
          abs(sum(w3.values()) - 1.0) < 1e-12)

    check("an unknown rebalance mode raises",
          _raises(lambda: lab.decide(v, mode="sideways"), ValueError))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def main():
    print("bucket_policy_lab tests")
    test_maxdd_sign()
    test_next_open_execution()
    test_truncation_canary()
    test_drift_band()
    test_idle_cash_rule()
    test_weights_stay_on_the_simplex()
    test_cash_is_contemporaneous()
    test_split_returns_identity()
    test_rsst_construction()
    test_sleeve_signal_is_not_read_same_bar()
    test_sleeve_fills_at_the_next_open_not_the_signal_close()
    test_sleeve_signal_is_vintage_invariant()
    test_expense_ratio_is_charged_on_the_simulation()
    test_diagnostics_see_what_correlation_cannot()
    test_excess_of_cash_sharpe_block()
    test_costs_and_turnover()
    test_window_pin()
    test_metrics_agree_with_hand_arithmetic()
    test_breaching_only_rebalance_mode()
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
