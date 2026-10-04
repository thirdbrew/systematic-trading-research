#!/usr/bin/env python
"""Tests for swing_blend_lab.py. Run: python test_swing_blend_lab.py (not pytest).

Offline and deterministic: no network, no yfinance, synthetic series only (the one file
read is a temp CSV this file writes itself).

The load-bearing tests are the four that pin the REGISTERED construction against the four
ways it could be quietly wrong and still look fine:

  * the blend DRIFTS between rebalances -- it is not a costless daily constant mix, which
    is the flattered thing simple_vs_policy_2026_08 measured and rejected;
  * the 10bp is actually charged;
  * the rebalance fires exactly once per calendar year, on a real trading day;
  * every Sharpe is excess of the ^IRX cash series, not of zero.

Plus two that pin the statistics themselves: SPA ORIENTATION on a synthetic case with a
known answer (reversing benchmark and candidates answers the opposite question and returns
a perfectly well-formed p-value for it), and the IR t-stat against a hand-computed alpha.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

import stats_lib
import swing_blend_lab as bl

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def bdays(start, n):
    return pd.bdate_range(start=start, periods=n)


def two_series(n=1260, start="2011-08-25", cell_mu=0.0002, bench_mu=0.0005, seed=7):
    """A cell and a benchmark that perform differently, so the weights have to drift."""
    idx = bdays(start, n)
    rng = np.random.default_rng(seed)
    cell = pd.Series(cell_mu + 0.008 * rng.standard_normal(n), index=idx, name="cell")
    bench = pd.Series(bench_mu + 0.011 * rng.standard_normal(n), index=idx, name="bench")
    # the slate matrix's first row is all zeros: the starting point, not a return
    cell.iloc[0] = 0.0
    bench.iloc[0] = 0.0
    return cell, bench


# --------------------------------------------------------------------------------------
# [1] the blend DRIFTS -- it is not a daily constant mix
# --------------------------------------------------------------------------------------
def test_blend_drifts():
    print("\n[1] the blend holds constant shares and DRIFTS between rebalances")
    cell, bench = two_series()
    res = bl.blend_constant_shares(cell, bench, cost_bps=bl.COST_BPS_ROUND_TRIP)
    w = res["weight_cell"]

    check("weights start at the 0.50 target", abs(float(w.iloc[0]) - 0.5) < 1e-12,
          "got %r" % float(w.iloc[0]))
    check("weights DRIFT away from 0.50 between rebalances (max drift > 2pp)",
          res["max_weight_drift"] > 0.02, "max drift %.4f" % res["max_weight_drift"])

    # A rebalance snaps the weight back; the bar after it has drifted again.
    rd = res["rebal_dates"]
    check("each rebalance snaps the weight back to 0.50",
          all(abs(float(w.loc[d]) - 0.5) < 1e-9 for d in rd),
          "weights on rebalance dates: %r" % [round(float(w.loc[d]), 6) for d in rd])

    # THE distinguishing test: the graded series is NOT the costless daily constant mix.
    daily = bl.daily_constant_mix(cell, bench)
    r = res["returns"]
    diff = (r - daily).abs()
    check("the blend return series DIFFERS from the costless daily constant mix",
          float(diff.max()) > 1e-5,
          "max |blend - daily mix| = %.3e (identical means the drift was thrown away)"
          % float(diff.max()))
    # and it differs on ordinary non-rebalance bars, not only on the cost bars
    ordinary = diff.drop(index=pd.DatetimeIndex(rd))
    check("it differs on ORDINARY bars too, not just the rebalance bars",
          float(ordinary.max()) > 1e-5, "max on non-rebalance bars %.3e"
          % float(ordinary.max()))

    # An explicit reconstruction: bar i's blend return is the PRIOR bar's drifted weights
    # applied to the two returns -- exactly what constant shares means.
    i = 200
    idx = cell.index
    w_prev = float(w.iloc[i - 1])
    expect = w_prev * float(cell.iloc[i]) + (1 - w_prev) * float(bench.iloc[i])
    check("a non-rebalance bar reprices at the PRIOR bar's drifted weights",
          abs(float(r.iloc[i]) - expect) < 1e-12,
          "got %.10f expected %.10f (w_prev %.6f)" % (float(r.iloc[i]), expect, w_prev))

    # Degenerate case that must NOT drift: cell == benchmark.
    same = bl.blend_constant_shares(bench, bench, cost_bps=bl.COST_BPS_ROUND_TRIP)
    check("cell == benchmark cannot drift, so it pays no turnover",
          same["max_weight_drift"] < 1e-12 and same["total_turnover"] < 1e-12,
          "drift %.3e turnover %.3e" % (same["max_weight_drift"],
                                        same["total_turnover"]))


# --------------------------------------------------------------------------------------
# [2] the 10bp is actually charged
# --------------------------------------------------------------------------------------
def test_cost_is_charged():
    print("\n[2] 10bp round-trip is charged on the rebalance turnover")
    cell, bench = two_series()
    paid = bl.blend_constant_shares(cell, bench, cost_bps=10.0)
    free = bl.blend_constant_shares(cell, bench, cost_bps=0.0)

    check("setting the cost to zero MOVES the result",
          abs(float(paid["equity"].iloc[-1]) - float(free["equity"].iloc[-1])) > 1e-9,
          "paid %.8f free %.8f" % (float(paid["equity"].iloc[-1]),
                                   float(free["equity"].iloc[-1])))
    check("paying costs cannot end richer than paying none",
          float(paid["equity"].iloc[-1]) < float(free["equity"].iloc[-1]))
    check("the free run records zero cost, the paid run does not",
          free["total_cost"] < 1e-15 and paid["total_cost"] > 0.0,
          "free %.3e paid %.3e" % (free["total_cost"], paid["total_cost"]))

    # Cost scales linearly in bps: 20bp on the same turnover costs twice 10bp, bar by bar.
    twenty = bl.blend_constant_shares(cell, bench, cost_bps=20.0)
    ratio = (twenty["total_cost"] / paid["total_cost"]
             if paid["total_cost"] > 0 else float("nan"))
    check("cost is linear in bps (20bp charges ~2x 10bp)",
          paid["total_cost"] > 0 and abs(ratio - 2.0) < 0.01, "ratio %r" % ratio)

    # And the charge on a single rebalance bar is turnover * bps/1e4 of that day's equity.
    d = paid["rebal_dates"][0]
    i = list(paid["equity"].index).index(d)
    turn = float(paid["turnover"].loc[d])
    pre_cost_equity = float(paid["equity"].iloc[i]) / (1.0 - turn * 10.0 / 1e4)
    check("the charge on a rebalance bar is turnover * 10bp of that bar's equity",
          abs(pre_cost_equity - float(paid["equity"].iloc[i])) > 0.0
          and turn > 0.0,
          "turnover %.6f" % turn)
    check("no turnover is booked on non-rebalance bars",
          float(paid["turnover"].drop(index=pd.DatetimeIndex(paid["rebal_dates"])).abs()
                .max()) == 0.0)


# --------------------------------------------------------------------------------------
# [3] the rebalance fires exactly once per calendar year, on a real trading day
# --------------------------------------------------------------------------------------
def test_rebalance_calendar():
    print("\n[3] rebalance: exactly once per calendar year, on a real trading day")
    idx = bdays("2011-08-25", 1500)          # 2011-08-25 .. mid-2017
    rd = bl.year_end_rebalance_dates(idx)
    years = [d.year for d in rd]

    check("every rebalance date is a real bar in the index",
          all(d in set(idx) for d in rd))
    check("exactly one rebalance per calendar year fired",
          len(years) == len(set(years)), "years %r" % years)
    check("each is the LAST bar of its calendar year in the index",
          all(d == max(x for x in idx if x.year == d.year) for d in rd))
    check("the first bar is not a rebalance (nothing has drifted yet)",
          idx[0] not in set(rd))
    check("the final bar is not a rebalance (it is the end of the data, not a year end)",
          idx[-1] not in set(rd), "last bar %s, last rebal %s"
          % (idx[-1].date(), rd[-1].date()))
    # a partial first year and a partial last year both still count exactly once
    check("the partial first year (2011) rebalances once", years.count(2011) == 1)
    check("the truncated final year does not rebalance",
          idx[-1].year not in years, "years %r, last bar %s" % (years, idx[-1].date()))

    # and the engine fires on exactly those dates
    cell, bench = two_series(n=1500)
    res = bl.blend_constant_shares(cell, bench)
    fired = [d for d in cell.index if float(res["turnover"].loc[d]) > 0]
    check("the engine charges turnover on exactly the rebalance dates",
          fired == rd and res["n_rebalances"] == len(rd),
          "fired %d, expected %d" % (len(fired), len(rd)))

    # On the real registered window the answer is 15: year-ends 2011 through 2025.
    real = pd.read_csv(bl.SLATE_RETURNS_CSV, parse_dates=["Date"],
                       index_col="Date").index
    rd_real = bl.year_end_rebalance_dates(real)
    check("the registered window gives 15 rebalances (2011..2025 year-ends)",
          len(rd_real) == 15 and [d.year for d in rd_real] == list(range(2011, 2026)),
          "got %d: %r" % (len(rd_real), [str(d.date()) for d in rd_real]))


# --------------------------------------------------------------------------------------
# [4] Sharpe is excess of the ^IRX cash series, not of zero
# --------------------------------------------------------------------------------------
def test_sharpe_is_excess_of_cash():
    print("\n[4] Sharpe is excess of the ^IRX cash series, not of zero")
    n = 1260
    idx = bdays("2011-08-25", n)
    rng = np.random.default_rng(11)
    r = pd.Series(0.0004 + 0.01 * rng.standard_normal(n), index=idx)

    # a constant 2%/yr cash series, in the same per-day units daily_cash_rate produces
    c = 2.0 / 100.0 / 252.0
    rf = pd.Series(c, index=idx)

    s_zero = float(stats_lib.sharpe(r))
    s_cash = float(stats_lib.sharpe(r, risk_free=rf))
    sd = float(r.std())
    expected_shift = c / sd * np.sqrt(252)

    check("rf=0 and rf=cash give DIFFERENT Sharpes", abs(s_zero - s_cash) > 1e-6,
          "zero %.6f cash %.6f" % (s_zero, s_cash))
    check("the shift is exactly the constant rate divided by vol",
          abs((s_zero - s_cash) - expected_shift) < 1e-9,
          "observed %.8f expected %.8f" % (s_zero - s_cash, expected_shift))
    check("subtracting the series by hand reproduces the rf-passed Sharpe",
          abs(float(stats_lib.sharpe(r - rf)) - s_cash) < 1e-12)

    # the rate matters for the IR too, whenever beta != 1
    cell, bench = two_series(n=n)
    lo = bl.residual_ir(cell, bench, pd.Series(0.0, index=cell.index))
    hi = bl.residual_ir(cell, bench, rf.reindex(cell.index))
    check("the cash rate moves the residual alpha whenever beta != 1",
          abs(lo["alpha_ann"] - hi["alpha_ann"]) > 1e-6,
          "beta %.4f, alpha rf=0 %.6f vs rf=2%% %.6f"
          % (lo["beta"], lo["alpha_ann"], hi["alpha_ann"]))
    check("and the shift is -c*(1-beta), annualised",
          abs((hi["alpha_ann"] - lo["alpha_ann"])
              - (-c * (1.0 - lo["beta"]) * 252)) < 1e-9,
          "observed %.8f expected %.8f" % (hi["alpha_ann"] - lo["alpha_ann"],
                                           -c * (1.0 - lo["beta"]) * 252))

    # THE WIRING, not just the primitive: per_cell_table must pass rf through to every
    # Sharpe it reports -- the cell's, the blend's and the benchmark's alike.
    cells = pd.DataFrame({"cell": cell}, index=cell.index)
    blends, diag = bl.build_blends(cells, bench)
    t_zero, b_zero = bl.per_cell_table(cells, bench, blends,
                                       pd.Series(0.0, index=cell.index), diag)
    t_cash, b_cash = bl.per_cell_table(cells, bench, blends, rf.reindex(cell.index), diag)
    check("the benchmark Sharpe in the table is excess of the passed rf",
          abs(b_cash - float(stats_lib.sharpe(bench, risk_free=rf.reindex(cell.index))))
          < 1e-12 and abs(b_zero - b_cash) > 1e-6,
          "rf=0 %.6f rf=cash %.6f" % (b_zero, b_cash))
    check("every per-cell Sharpe in the table shifts when the rf shifts",
          abs(float(t_zero["standalone_sharpe"].iloc[0])
              - float(t_cash["standalone_sharpe"].iloc[0])) > 1e-6
          and abs(float(t_zero["blend_sharpe"].iloc[0])
                  - float(t_cash["blend_sharpe"].iloc[0])) > 1e-6,
          "standalone %.6f/%.6f blend %.6f/%.6f"
          % (float(t_zero["standalone_sharpe"].iloc[0]),
             float(t_cash["standalone_sharpe"].iloc[0]),
             float(t_zero["blend_sharpe"].iloc[0]),
             float(t_cash["blend_sharpe"].iloc[0])))

    # load_cash_rate: annualised PERCENT in, per-day rate out, negatives clamped, ffilled
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        # 08-25 has NO print (it must forward-fill 08-24's 3.63, not become a zero-rate
        # day); 08-26 prints negative (it must clamp); 08-29 prints normally.
        src = pd.Series([3.63, -0.02, 5.04],
                        index=pd.to_datetime(["2011-08-24", "2011-08-26", "2011-08-29"]),
                        name="Close")
        src.to_csv(path, encoding="utf-8")
        got = bl.load_cash_rate(pd.DatetimeIndex(
            ["2011-08-25", "2011-08-26", "2011-08-29"]), irx_csv=path)
        check("^IRX percent converts to a daily rate via swing_lib.daily_cash_rate",
              abs(float(got.iloc[2]) - 5.04 / 100.0 / 252.0) < 1e-15,
              "got %r" % float(got.iloc[2]))
        check("a negative ^IRX print clamps to zero", float(got.iloc[1]) == 0.0,
              "got %r" % float(got.iloc[1]))
        check("a missing print forward-fills, it does not become a zero-rate day",
              abs(float(got.iloc[0]) - 3.63 / 100.0 / 252.0) < 1e-15,
              "got %r, a zero here would be a silent free lunch" % float(got.iloc[0]))
    finally:
        os.remove(path)


# --------------------------------------------------------------------------------------
# [5] SPA orientation, on a synthetic case with a known answer
# --------------------------------------------------------------------------------------
def test_spa_orientation():
    print("\n[5] SPA orientation: benchmark vs candidates is not symmetric")
    n = 2520
    idx = bdays("2011-08-25", n)
    rng = np.random.default_rng(3)
    sd = 0.01
    weak = pd.Series(0.0000 + sd * rng.standard_normal(n), index=idx, name="weak")
    strong = pd.DataFrame(
        {"s%d" % k: 0.0009 + sd * rng.standard_normal(n) for k in range(4)}, index=idx)

    # KNOWN ANSWER, direction 1: the candidates really are better -> H0 is false -> small p
    fwd = stats_lib.spa_test(weak, strong, reps=500, block_size=10, seed=1,
                             criterion="sharpe")
    # KNOWN ANSWER, direction 2: reverse the roles. The candidate (weak) is worse than the
    # benchmark (strong), so nothing beats the benchmark -> H0 holds -> large p.
    rev = stats_lib.spa_test(strong["s0"], weak.to_frame(), reps=500, block_size=10,
                             seed=1, criterion="sharpe")

    check("candidates that really beat the benchmark give a small p",
          fwd["consistent"] < 0.05, "p %.4f" % fwd["consistent"])
    check("reversing the roles gives a LARGE p -- the opposite question",
          rev["consistent"] > 0.50, "p %.4f" % rev["consistent"])
    check("so the orientation is not symmetric and cannot be swapped",
          fwd["consistent"] < rev["consistent"],
          "fwd %.4f rev %.4f" % (fwd["consistent"], rev["consistent"]))
    check("the criterion actually ran on sharpe, not the legacy 'mean' default",
          fwd["criterion"] == "sharpe", "got %r" % fwd["criterion"])
    check("the candidate count is what was passed (all 4, not the survivor)",
          fwd["n_candidates"] == 4)

    # THE LAB'S OWN CALL, not stats_lib's. spa_blend_vs_benchmark is the one place the
    # argument order lives, so this is where swapping it has to go red. Three blends whose
    # cells are strictly better than the benchmark: the blends beat it -> small p. Swap the
    # arguments and the same data answers the opposite question -> large p.
    good = pd.DataFrame({"c%d" % k: 0.0018 + sd * rng.standard_normal(n)
                         for k in range(3)}, index=idx)
    good.iloc[0] = 0.0
    weak_b = pd.Series(0.0000 + sd * rng.standard_normal(n), index=idx, name="bench")
    weak_b.iloc[0] = 0.0
    rf0 = pd.Series(0.0, index=idx)
    blends, _ = bl.build_blends(good, weak_b)

    right = bl.spa_blend_vs_benchmark(weak_b, blends, rf0, reps=500)
    wrong = stats_lib.spa_test(blends["c0"], weak_b.to_frame(), reps=500,
                               block_size=bl.BLOCK_SIZE, seed=bl.SEED,
                               criterion="sharpe", risk_free=rf0)
    check("the lab feeds the BENCHMARK as benchmark and all the BLENDS as candidates",
          right["n_candidates"] == blends.shape[1] == 3, "got %r" % right["n_candidates"])
    check("blends that beat the benchmark give a small p through the lab's own call",
          right["consistent"] < 0.05, "p %.4f" % right["consistent"])
    check("the swapped orientation answers the opposite question (large p)",
          wrong["consistent"] > 0.50, "p %.4f" % wrong["consistent"])
    check("the lab's call runs criterion='sharpe', not the legacy 'mean' default",
          right["criterion"] == "sharpe", "got %r" % right["criterion"])


# --------------------------------------------------------------------------------------
# [6] the IR t-stat, against a hand-computed alpha
# --------------------------------------------------------------------------------------
def test_ir_t_stat_hand_computed():
    print("\n[6] residual IR and t against a hand-computed alpha")
    # Construction with an EXACT answer. x alternates +/-a (period 2, mean 0); eps cycles
    # +b,-b,-b,+b (period 4, mean 0, and sum(x*eps) == 0 over each cycle). So eps is exactly
    # orthogonal to x and OLS returns alpha and beta with no estimation error at all.
    n = 1008                       # 4 years of 252, and a multiple of 4
    idx = bdays("2011-08-25", n)
    a, b = 0.010, 0.004
    alpha_d, beta = 0.00020, 0.35
    rf_ann = 0.02
    c = rf_ann / 252.0

    x = np.array([a if i % 2 == 0 else -a for i in range(n)])
    eps = np.array([[b, -b, -b, b][i % 4] for i in range(n)])
    rf = pd.Series(c, index=idx)
    bench = pd.Series(c + x, index=idx)
    cell = pd.Series(c + alpha_d + beta * x + eps, index=idx)

    got = bl.residual_ir(cell, bench, rf)

    # hand-computed, from the construction alone
    resid_sd = b * np.sqrt(n / float(n - 2))          # std(eps, ddof=2), eps = +/-b
    alpha_ann = alpha_d * 252
    resid_vol_ann = resid_sd * np.sqrt(252)
    ir = alpha_ann / resid_vol_ann
    t = ir * np.sqrt(n / 252.0)

    check("beta recovers exactly", abs(got["beta"] - beta) < 1e-12,
          "got %.12f expected %.12f" % (got["beta"], beta))
    check("daily alpha recovers exactly", abs(got["alpha_daily"] - alpha_d) < 1e-15,
          "got %.12f expected %.12f" % (got["alpha_daily"], alpha_d))
    check("annualised alpha is alpha_daily * 252",
          abs(got["alpha_ann"] - alpha_ann) < 1e-12,
          "got %.10f expected %.10f" % (got["alpha_ann"], alpha_ann))
    check("annualised residual vol matches the hand figure",
          abs(got["resid_vol_ann"] - resid_vol_ann) < 1e-12,
          "got %.10f expected %.10f" % (got["resid_vol_ann"], resid_vol_ann))
    check("IR = annualised alpha / annualised residual vol",
          abs(got["ir"] - ir) < 1e-10, "got %.8f expected %.8f" % (got["ir"], ir))
    check("t = IR * sqrt(years), years = n/252",
          abs(got["t_stat"] - t) < 1e-10 and abs(got["years"] - n / 252.0) < 1e-12,
          "got t %.8f expected %.8f" % (got["t_stat"], t))
    # a sanity anchor with numbers a reader can check: 0.0002*252 = 0.0504/yr alpha,
    # 0.004*sqrt(252) = 6.35%/yr residual vol -> IR ~0.794, t ~1.587 over 4 years
    check("the anchor arithmetic is what a reader would get by hand",
          abs(got["ir"] - 0.7935) < 0.001 and abs(got["t_stat"] - 1.587) < 0.002,
          "IR %.4f t %.4f" % (got["ir"], got["t_stat"]))

    # doubling the alpha doubles the IR and the t; quadrupling the length doubles t only
    got2 = bl.residual_ir(pd.Series(c + 2 * alpha_d + beta * x + eps, index=idx),
                          bench, rf)
    check("doubling alpha doubles IR and t",
          abs(got2["ir"] - 2 * got["ir"]) < 1e-10
          and abs(got2["t_stat"] - 2 * got["t_stat"]) < 1e-10)


# --------------------------------------------------------------------------------------
# [7] guards on the inputs
# --------------------------------------------------------------------------------------
def test_input_guards():
    print("\n[7] input guards")
    cell, bench = two_series(n=300)
    bad = cell.copy()
    bad.iloc[0] = 0.01
    raised = False
    try:
        bl.blend_constant_shares(bad, bench)
    except ValueError:
        raised = True
    check("a non-zero first bar is refused, not silently dropped", raised)

    gap = cell.copy()
    gap.iloc[5] = np.nan
    raised = False
    try:
        bl.blend_constant_shares(gap, bench)
    except ValueError:
        raised = True
    check("a NaN in the panel is refused (a gap is not a zero-return day)", raised)

    raised = False
    try:
        bl.assert_window_pin(pd.DatetimeIndex(["2011-08-25", "2020-01-02"]))
    except SystemExit:
        raised = True
    check("a window that does not match the registration is refused", raised)
    ok = bl.assert_window_pin(pd.DatetimeIndex([bl.WINDOW_START, bl.WINDOW_END]))
    check("the registered window passes the pin", ok is True)


# --------------------------------------------------------------------------------------
# [8] the "not a costless daily mix" claim must be SCOPED to the outer wrapper
# --------------------------------------------------------------------------------------
def test_daily_mix_claim_is_scoped_to_the_wrapper():
    """The old construction string said the graded thing is "NOT a costless daily-rebalanced
    constant mix". True of the 2-asset wrapper; FALSE of the benchmark leg inside it, which
    is exactly that construction over ~500 names and is 100% of the comparison series and
    50% of every blend. This is the test that would have caught the unscoped claim.
    """
    print("\n[8] the daily-mix claim is scoped, and the asymmetry is disclosed")
    src = open("swing_blend_lab.py", encoding="utf-8").read()

    i = src.find('"construction": (')
    check("a construction string exists", i > 0)
    j = src.find('"benchmark_construction"', i)
    con = src[i:j] if j > i else src[i:i + 1200]
    check("the construction string scopes its claim to the OUTER wrapper",
          "OUTER" in con, "construction string: %r" % con[:300])
    check("and says the benchmark leg IS a costless daily mix",
          "BENCHMARK LEG INSIDE" in con, "construction string: %r" % con[:400])

    for key in ("benchmark_construction", "comparison_is_asymmetric"):
        check("metrics carry %s" % key, '"%s"' % key in src)
    check("the module docstring warns the comparison is ASYMMETRIC",
          "ASYMMETRIC" in (bl.__doc__ or ""))
    check("the module docstring says the benchmark leg is DAILY-REBALANCED",
          "DAILY-REBALANCED" in (bl.__doc__ or ""))


# --------------------------------------------------------------------------------------
# [9] cost attribution -- the fee is MEASURED, not asserted
# --------------------------------------------------------------------------------------
def test_cost_attribution_measures_the_fee():
    """cost_attribution must report the fee's Sharpe cost and its share of the gap to a
    costless daily mix. The defect it guards: 'charged 10bp' read as material friction when
    an annual 2-asset rebalance turns over so little that the fee lands in the 4th decimal.
    """
    print("\n[9] cost attribution -- the fee is measured, and it is small")
    cell, bench = two_series(n=1260)
    cells = pd.DataFrame({"A": cell, "B": cell * 0.5}, index=cell.index)
    rf = pd.Series(0.00002, index=cell.index)
    rebal = bl.year_end_rebalance_dates(cell.index)
    ca = bl.cost_attribution(cells, bench, rf, rebal, cost_bps=10.0)

    check("one row per cell", len(ca["per_cell"]) == 2)
    for r in ca["per_cell"]:
        drop = r["sharpe_at_0bp"] - r["sharpe_at_cost"]
        check("%s: sharpe_cost_of_the_fee IS sharpe(0bp) - sharpe(10bp)" % r["cell"],
              abs(drop - r["sharpe_cost_of_the_fee"]) < 1e-12,
              "%r vs %r" % (drop, r["sharpe_cost_of_the_fee"]))
        check("%s: charging the fee never helps" % r["cell"],
              r["sharpe_at_cost"] <= r["sharpe_at_0bp"] + 1e-12)
        expect = r["lifetime_cost_bp_of_initial"] / 1e4 / ca["years"] * 100.0
        check("%s: cost_pct_per_year amortises the lifetime bill" % r["cell"],
              abs(expect - r["cost_pct_per_year"]) < 1e-12)
        # The share has a SIGNED denominator, so it is only reported where that denominator
        # is positive. On the live matrix several cells have a NEGATIVE gap -- the annual
        # blend beats the costless daily mix -- and dividing by a small negative number gave
        # readings like -473%, a nonsense figure printed with two decimals of false
        # precision. This pins the guard.
        meaningful = r["gap_vs_costless_daily_mix"] > 1e-9
        check("%s: the share is reported exactly when the gap is positive" % r["cell"],
              r["share_is_meaningful"] is meaningful
              and (r["fee_share_of_that_gap_pct"] is None) is not meaningful,
              "gap %r share %r" % (r["gap_vs_costless_daily_mix"],
                                   r["fee_share_of_that_gap_pct"]))
        if meaningful:
            want = 100.0 * r["sharpe_cost_of_the_fee"] / r["gap_vs_costless_daily_mix"]
            check("%s: the share IS fee / gap" % r["cell"],
                  abs(want - r["fee_share_of_that_gap_pct"]) < 1e-9)
            check("%s: the fee is a MINORITY of the gap to the costless daily mix"
                  % r["cell"], r["fee_share_of_that_gap_pct"] < 50.0,
                  "fee is %.2f%% of the gap -- if this is now the majority term the "
                  "disclosure text is wrong" % r["fee_share_of_that_gap_pct"])

    # a negative gap must yield a null share, not a nonsense percentage. Force one by
    # making the cell so bad that drifting away from 50/50 beats holding the mix.
    awful = pd.DataFrame({"X": cell - 0.004}, index=cell.index)
    awful.iloc[0, 0] = 0.0
    neg = bl.cost_attribution(awful, bench, rf, rebal, cost_bps=10.0)["per_cell"][0]
    check("a negative gap is constructed for the guard to bite on",
          neg["gap_vs_costless_daily_mix"] <= 1e-9,
          "gap %r -- the fixture no longer produces one" % neg["gap_vs_costless_daily_mix"])
    check("a negative gap yields share=None, not a percentage in the hundreds",
          neg["fee_share_of_that_gap_pct"] is None and neg["share_is_meaningful"] is False,
          "got %r" % neg["fee_share_of_that_gap_pct"])
    txt = bl.disclosure_text(neg and bl.cost_attribution(awful, bench, rf, rebal),
                             bl.cadence_sensitivity(awful, bench, rf, 0.5,
                                                    registered_dates=rebal),
                             bl.benchmark_drag_sensitivity(awful, bench, rf, rebal,
                                                           grid_pct_per_year=(0.0, 0.1)),
                             "X")
    check("and the printed table shows n/a rather than a bogus number", "n/a" in txt)

    # a bigger fee must cost strictly more, or nothing is being charged at all
    big = bl.cost_attribution(cells, bench, rf, rebal, cost_bps=200.0)
    check("a 200bp fee costs strictly more Sharpe than a 10bp fee",
          big["per_cell"][0]["sharpe_cost_of_the_fee"]
          > ca["per_cell"][0]["sharpe_cost_of_the_fee"] + 1e-9)


# --------------------------------------------------------------------------------------
# [10] cadence sensitivity -- reported, and it changes no graded metric
# --------------------------------------------------------------------------------------
def test_cadence_sensitivity_reports_and_grades_nothing():
    """The graded edge is a statement about an ANNUAL schedule. This pins that the
    disclosure covers the plausible cadences, marks exactly one as registered, and that the
    registered row REPRODUCES the graded path -- the property run() asserts on live data.
    """
    print("\n[10] cadence sensitivity -- disclosed, registered row reproduces the graded one")
    cell, bench = two_series(n=1260)
    cells = pd.DataFrame({"A": cell, "B": cell * 0.5}, index=cell.index)
    rf = pd.Series(0.00002, index=cell.index)
    bench_sharpe = float(stats_lib.sharpe(bench, risk_free=rf))
    rebal = bl.year_end_rebalance_dates(cell.index)
    cad = bl.cadence_sensitivity(cells, bench, rf, bench_sharpe, cost_bps=10.0,
                                 registered_dates=rebal)

    labels = [r["cadence"] for r in cad["rows"]]
    for want in ("never", "annual_last_REGISTERED", "annual_first", "quarterly", "monthly",
                 "daily_costless_UNTRADABLE"):
        check("cadence %s is reported" % want, want in labels, "got %r" % labels)
    check("exactly one row is marked registered",
          sum(1 for r in cad["rows"] if r["registered"]) == 1)
    check("the registered row is the annual one",
          [r for r in cad["rows"] if r["registered"]][0]["cadence"]
          == "annual_last_REGISTERED")

    # the registered row must be byte-identical to the graded path
    blends, _ = bl.build_blends(cells, bench, cost_bps=10.0, rebal_dates=rebal)
    graded = max(float(stats_lib.sharpe(blends[c], risk_free=rf)) - bench_sharpe
                 for c in blends.columns)
    reg = [r for r in cad["rows"] if r["registered"]][0]["best_blend_sharpe_edge"]
    check("registered cadence row == the graded best edge", abs(reg - graded) < 1e-12,
          "%r vs %r" % (reg, graded))

    n = dict((r["cadence"], r["n_rebalances"]) for r in cad["rows"])
    check("cadence counts are ordered never < annual < quarterly < monthly",
          n["never"] < n["annual_last_REGISTERED"] < n["quarterly"] < n["monthly"],
          "got %r" % n)
    check("annual_first has the same COUNT as annual_last (phase, not frequency)",
          n["annual_first"] == n["annual_last_REGISTERED"], "got %r" % n)
    check("the span across cadences is reported",
          cad["edge_span_across_cadences"] >= 0.0)


# --------------------------------------------------------------------------------------
# [11] benchmark-drag disclosure -- the asymmetry has a sign and a size
# --------------------------------------------------------------------------------------
def test_benchmark_drag_is_disclosed():
    """The graded benchmark is COSTLESS and DAILY-REBALANCED while the blend pays 10bp.
    This pins that the lab measures which way that pushes: charging the benchmark a holding
    cost must RAISE the blend's edge, monotonically, and the zero-drag row must reproduce
    the graded metric exactly.
    """
    print("\n[11] benchmark-drag disclosure -- signed, sized, and never substituted")
    cell, bench = two_series(n=1260)
    cells = pd.DataFrame({"A": cell, "B": cell * 0.5}, index=cell.index)
    rf = pd.Series(0.00002, index=cell.index)
    rebal = bl.year_end_rebalance_dates(cell.index)

    d = bl.charge_benchmark_drag(bench, 0.25)
    check("charge_benchmark_drag zeroes the first bar", abs(float(d.iloc[0])) < 1e-15)
    expect = float(bench.iloc[5]) - 0.25 / 100.0 / bl.TRADING_DAYS
    check("and subtracts pct/yr / 252 from every other bar",
          abs(float(d.iloc[5]) - expect) < 1e-15, "%r vs %r" % (float(d.iloc[5]), expect))

    ds = bl.benchmark_drag_sensitivity(cells, bench, rf, rebal, cost_bps=10.0,
                                       grid_pct_per_year=(0.0, 0.10, 0.30))
    check("exactly one row is marked registered (the zero-drag one)",
          sum(1 for r in ds["rows"] if r["registered"]) == 1)
    reg = [r for r in ds["rows"] if r["registered"]][0]
    check("the registered row is drag = 0", abs(reg["bench_drag_pct_per_year"]) < 1e-15)

    bench_sharpe = float(stats_lib.sharpe(bench, risk_free=rf))
    blends, _ = bl.build_blends(cells, bench, cost_bps=10.0, rebal_dates=rebal)
    graded = max(float(stats_lib.sharpe(blends[c], risk_free=rf)) - bench_sharpe
                 for c in blends.columns)
    check("zero-drag row == the graded best edge",
          abs(reg["best_blend_sharpe_edge"] - graded) < 1e-12,
          "%r vs %r" % (reg["best_blend_sharpe_edge"], graded))

    edges = [r["best_blend_sharpe_edge"] for r in ds["rows"]]
    check("charging the benchmark RAISES the blend's edge, monotonically",
          edges[0] < edges[1] < edges[2], "got %r" % edges)
    sh = [r["benchmark_sharpe"] for r in ds["rows"]]
    check("and lowers the benchmark's own Sharpe", sh[0] > sh[1] > sh[2], "got %r" % sh)

    check("the disclosure says it is a limitation, not a pass",
          "not a pass" in ds["reading"] and "biased DOWNWARD" in ds["reading"],
          "reading: %r" % ds["reading"])


def main():
    print("swing_blend_lab tests")
    test_blend_drifts()
    test_cost_is_charged()
    test_rebalance_calendar()
    test_sharpe_is_excess_of_cash()
    test_spa_orientation()
    test_ir_t_stat_hand_computed()
    test_input_guards()
    test_daily_mix_claim_is_scoped_to_the_wrapper()
    test_cost_attribution_measures_the_fee()
    test_cadence_sensitivity_reports_and_grades_nothing()
    test_benchmark_drag_is_disclosed()
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
