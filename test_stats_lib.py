#!/usr/bin/env python
"""Tests for stats_lib.py. Run: python test_stats_lib.py (not pytest).

The load-bearing test is case 3. arch's comparison procedures are written on LOSSES
(lower = better) while every series in this repo is a RETURN (higher = better), and
stats_lib flips the sign internally. Get that backwards and every test still runs, still
prints a p-value, and reports the worst strategy as the best. So the suite checks not only
that a real edge is detected but that a deliberately INFERIOR candidate is never called
superior -- an assertion that fails loudly if the sign is ever flipped back.

Case 2 is the one worth reading for its own sake: twenty candidates built from pure noise,
the best of which lands near Sharpe 1.1. That is the number this whole module exists to
put in context.

Offline and seeded: no network, deterministic.
"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import stats_lib as sl  # noqa: E402

FAILURES = []
N = 2520                    # ~10y of business days
IDX = pd.date_range("2016-01-01", periods=N, freq="B")


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


def series(mu, sigma=0.01, seed=0):
    return pd.Series(np.random.RandomState(seed).normal(mu, sigma, N), index=IDX)


def criterion_and_rf_cases():
    """The two silent wrong-question bugs: the loss function, and the missing rf.

    Each of these would have caught a defect that shipped in simple_vs_policy_2026_08:
    a hypothesis written on Sharpe graded by a mean-return test, and a cross-vol Sharpe
    comparison run excess-of-zero.
    """
    print("\n  -- criterion: the loss function IS the hypothesis --")
    rng = np.random.default_rng(11)
    n = 3000
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    # By construction: 'hi_ret' earns more per day but at four times the vol, so it wins on
    # MEAN RETURN and loses badly on SHARPE. Any test that cannot tell these apart is
    # answering the wrong question.
    hi_ret = pd.Series(rng.normal(0.00060, 0.0200, n), index=idx, name="hi_ret")
    hi_shp = pd.Series(rng.normal(0.00045, 0.0040, n), index=idx, name="hi_shp")
    both = pd.concat([hi_ret, hi_shp], axis=1)
    check("the fixture really does invert (higher mean, lower Sharpe)",
          hi_ret.mean() > hi_shp.mean() and sl.sharpe(hi_ret) < sl.sharpe(hi_shp),
          "means %.6f/%.6f sharpes %.3f/%.3f" % (hi_ret.mean(), hi_shp.mean(),
                                                 sl.sharpe(hi_ret), sl.sharpe(hi_shp)))

    # THE IDENTITY. mean(-sharpe_loss)*sqrt(252) must BE the annualised Sharpe.
    losses = sl.sharpe_losses(both)
    worst = max(abs(float((-losses[c]).mean() * np.sqrt(252)) - sl.sharpe(both[c]))
                for c in both.columns)
    check("sharpe_losses reproduce the annualised Sharpe to 1e-12", worst < 1e-12,
          "max diff %.3e" % worst)
    lo_rf = sl.sharpe_losses(both, risk_free=0.02)
    worst_rf = max(abs(float((-lo_rf[c]).mean() * np.sqrt(252))
                       - sl.sharpe(both[c], risk_free=0.02)) for c in both.columns)
    check("...and still do with a risk-free rate applied", worst_rf < 1e-12,
          "max diff %.3e" % worst_rf)

    # THE INVERSION. Same panel, two criteria, opposite winners.
    mcs_mean = sl.model_confidence_set(both, size=0.10, reps=3000, seed=42,
                                       criterion="mean")
    mcs_shp = sl.model_confidence_set(both, size=0.10, reps=3000, seed=42,
                                      criterion="sharpe")
    check("criterion='mean' keeps the higher-MEAN series", "hi_ret" in mcs_mean["included"],
          str(mcs_mean["included"]))
    check("criterion='sharpe' keeps the higher-SHARPE series",
          "hi_shp" in mcs_shp["included"], str(mcs_shp["included"]))
    check("the two criteria reach DIFFERENT sets on the same panel",
          sorted(mcs_mean["included"]) != sorted(mcs_shp["included"]),
          "%s vs %s" % (mcs_mean["included"], mcs_shp["included"]))
    check("the result records which criterion was run",
          mcs_mean["criterion"] == "mean" and mcs_shp["criterion"] == "sharpe")

    noise = pd.DataFrame({"n%d" % i: rng.normal(0.0, 0.004, n) for i in range(3)}, index=idx)
    cands = pd.concat([noise, hi_shp], axis=1)
    p_mean = sl.spa_test(hi_ret, cands, reps=3000, seed=42, criterion="mean")
    p_shp = sl.spa_test(hi_ret, cands, reps=3000, seed=42, criterion="sharpe")
    check("SPA on 'mean' does NOT reject (hi_shp earns less per day): p=%.3f"
          % p_mean["consistent"], p_mean["consistent"] > 0.10)
    check("SPA on 'sharpe' DOES reject (hi_shp is far better risk-adjusted): p=%.4f"
          % p_shp["consistent"], p_shp["consistent"] < 0.05)
    check("SPA records its criterion", p_shp["criterion"] == "sharpe")
    bad = False
    try:
        sl.model_confidence_set(both, criterion="sortino")
    except ValueError:
        bad = True
    check("an unknown criterion raises rather than defaulting", bad)

    print("\n  -- risk-free: excess-of-zero is not a Sharpe --")
    # Two series with EXACTLY the same excess-of-cash Sharpe but very different vol, built
    # by standardising the draw so the sample moments are the targets and sampling noise
    # cannot muddy the point. At rf=0 the low-vol one looks better by a wide margin; that
    # entire gap is rf omission, not skill.
    rf_ann = 0.015
    d = rf_ann / 252.0

    def _exact(sd_target, sharpe_daily, seed):
        z = np.random.default_rng(seed).normal(0.0, 1.0, n)
        z = (z - z.mean()) / z.std(ddof=1)
        return pd.Series(d + sd_target * (z + sharpe_daily), index=idx)

    lowvol = _exact(0.0030, 0.05, 21).rename("lowvol")
    hivol = _exact(0.0250, 0.05, 22).rename("hivol")
    s_lo0, s_hi0 = sl.sharpe(lowvol), sl.sharpe(hivol)
    s_lo, s_hi = sl.sharpe(lowvol, risk_free=rf_ann), sl.sharpe(hivol, risk_free=rf_ann)
    check("the fixture really is Sharpe-identical once cash is removed",
          abs(s_lo - s_hi) < 1e-9, "%.9f vs %.9f" % (s_lo, s_hi))
    check("excess-of-zero inflates BOTH, and the low-vol one far more",
          (s_lo0 - s_lo) > (s_hi0 - s_hi) > 0,
          "lo +%.3f, hi +%.3f" % (s_lo0 - s_lo, s_hi0 - s_hi))
    check("excess-of-zero manufactures a gap that excess-of-cash does not show",
          abs(s_lo0 - s_hi0) > 0.20 and abs(s_lo - s_hi) < 1e-9,
          "rf0 gap %.3f, rf%.1f%% gap %.3e" % (s_lo0 - s_hi0, rf_ann * 100, s_lo - s_hi))
    # closed form: the omitted drag on each series is (rf/252)/sd * sqrt(252) of Sharpe,
    # so the fake gap is exactly rf * (1/sd_lo - 1/sd_hi) / sqrt(252) -- proportional to
    # the vol spread and to nothing else.
    predicted = rf_ann * (1 / 0.0030 - 1 / 0.0250) / np.sqrt(252)
    check("the manufactured gap matches the closed form for the omitted drag",
          abs((s_lo0 - s_hi0) - predicted) < 1e-6,
          "gap %.4f vs predicted %.4f" % (s_lo0 - s_hi0, predicted))
    check("sharpe() still defaults to excess-of-zero (nothing moved under other labs)",
          sl.sharpe(lowvol) == sl.sharpe(lowvol, risk_free=0.0))
    # a realised rf SERIES is accepted, and equals the flat case when the series is flat
    flat_series = pd.Series(d, index=idx)
    check("a per-period rf SERIES gives the same answer as the equivalent scalar",
          abs(sl.sharpe(lowvol, risk_free=flat_series) - s_lo) < 1e-12)
    gapped = flat_series.copy()
    raised = False
    try:
        sl.sharpe(lowvol, risk_free=gapped.iloc[:-5])
    except ValueError:
        raised = True
    check("an rf series that does not cover the window raises", raised)

    print("\n  -- Monte Carlo error on a bootstrap p-value --")
    se1k, se20k = sl.mc_stderr(0.10, 1000), sl.mc_stderr(0.10, 20000)
    check("mc_stderr at reps=1000 near p=0.10 is ~0.0095", abs(se1k - 0.00949) < 5e-4,
          "%.5f" % se1k)
    check("mc_stderr falls as sqrt(reps)", abs(se1k / se20k - np.sqrt(20.0)) < 1e-6)
    check("a 0.115-vs-0.100 gap is under 2 MC sigma at reps=1000",
          abs(0.115 - 0.10) / se1k < 2.0, "%.2f sigma" % (abs(0.115 - 0.10) / se1k))

    print("\n  -- block_bootstrap_stat: a point estimate is not a result --")
    a = pd.Series(rng.normal(0.0006, 0.010, n), index=idx)
    b = pd.Series(rng.normal(0.0002, 0.010, n), index=idx)
    panel = np.column_stack([a.values, b.values])
    res = sl.block_bootstrap_stat(lambda x: float(x[:, 0].mean() - x[:, 1].mean()),
                                  panel, reps=500, block_size=10, seed=42)
    check("point is the statistic on the unresampled data",
          abs(res["point"] - (a.mean() - b.mean())) < 1e-15)
    check("the interval brackets the point", res["lo"] < res["point"] < res["hi"],
          "[%.5f, %.5f] vs %.5f" % (res["lo"], res["hi"], res["point"]))
    check("prob_le_zero is a probability", 0.0 <= res["prob_le_zero"] <= 1.0)
    zero = sl.block_bootstrap_stat(lambda x: float(x[:, 0].mean() - x[:, 0].mean()),
                                   panel, reps=200, block_size=10, seed=42)
    check("a statistic that is identically zero reports P(<=0) == 1",
          zero["prob_le_zero"] == 1.0)


def main():
    print("stats_lib.py -- multiple-testing and confidence tests")
    print("-" * 66)

    # --- 1. Sharpe basics -------------------------------------------------------------
    r = series(0.0004, 0.01, seed=1)
    s = sl.sharpe(r)
    check("annualised Sharpe is in a sane range", 0.2 < s < 1.2, f"got {s:.3f}")
    check("annualised = per-period * sqrt(252)",
          abs(sl.sharpe(r, annualised=False) * np.sqrt(252) - s) < 1e-9)
    check("Sharpe of a constant series is nan", np.isnan(sl.sharpe(pd.Series([0.01] * 50))))

    # --- 2. the point of the module: noise produces impressive-looking winners ---------
    rs = np.random.RandomState(7)
    noise = pd.DataFrame({f"v{i}": rs.normal(0.0003, 0.01, N) for i in range(20)}, index=IDX)
    best = max(sl.sharpe(noise[c]) for c in noise)
    check("best of 20 pure-noise strategies looks good (Sharpe > 0.8)", best > 0.8,
          f"got {best:.2f}")

    bench = pd.Series(rs.normal(0.0003, 0.01, N), index=IDX)
    spa = sl.spa_test(bench, noise, reps=250)
    check("SPA does NOT crown a noise winner", spa["consistent"] > 0.10,
          f"p={spa['consistent']:.3f}")
    check("SPA reports the candidate count it corrected for", spa["n_candidates"] == 20)

    # --- 3. sign convention: the error that would invert every conclusion --------------
    strong = pd.Series(np.random.RandomState(3).normal(0.0016, 0.01, N), index=IDX)
    weak = pd.Series(np.random.RandomState(4).normal(-0.0010, 0.01, N), index=IDX)
    flat = pd.Series(np.random.RandomState(5).normal(0.0002, 0.01, N), index=IDX)

    good = sl.spa_test(flat, pd.DataFrame({"strong": strong}), reps=250)
    check("SPA HAS power: a genuinely superior candidate is detected",
          good["consistent"] < 0.10, f"p={good['consistent']:.3f}")

    bad = sl.spa_test(flat, pd.DataFrame({"weak": weak}), reps=250)
    check("SPA never crowns an INFERIOR candidate (sign check)",
          bad["consistent"] > 0.10, f"p={bad['consistent']:.3f}")

    sup = sl.superior_models(flat, pd.DataFrame({"strong": strong, "weak": weak}), reps=250)
    check("StepM names the superior model", "strong" in str(sup), str(sup))
    check("StepM excludes the inferior one", "weak" not in str(sup), str(sup))

    # --- 4. Model Confidence Set --------------------------------------------------------
    mcs = sl.model_confidence_set(
        pd.DataFrame({"strong": strong, "flat": flat, "weak": weak}), reps=250)
    check("MCS keeps the best model", "strong" in mcs["included"], mcs["included"])
    check("MCS drops a clearly dominated model", "weak" in mcs["excluded"], mcs["excluded"])

    # Two statistically indistinguishable strategies should BOTH survive -- this is the
    # crypto-slot situation: a candidate tied with the incumbent has not earned a switch.
    tie_a = pd.Series(np.random.RandomState(11).normal(0.0006, 0.01, N), index=IDX)
    tie_b = pd.Series(np.random.RandomState(12).normal(0.0006, 0.01, N), index=IDX)
    tied = sl.model_confidence_set(pd.DataFrame({"a": tie_a, "b": tie_b}), reps=250)
    check("MCS keeps BOTH of two tied strategies", len(tied["included"]) == 2,
          tied["included"])

    # --- 5. confidence intervals --------------------------------------------------------
    pt, lo, hi = sl.sharpe_ci(r, reps=300)
    check("CI brackets the point estimate", lo < pt < hi, f"[{lo:.2f},{pt:.2f},{hi:.2f}]")
    check("CI on ~10y of daily data is wide (>0.5 Sharpe)", (hi - lo) > 0.5,
          f"width {hi - lo:.2f}")
    zero = pd.Series(np.random.RandomState(9).normal(0.0, 0.01, N), index=IDX)
    _, zlo, zhi = sl.sharpe_ci(zero, reps=300)
    check("a zero-edge series has a CI containing 0", zlo < 0 < zhi, f"[{zlo:.2f},{zhi:.2f}]")
    check("analytic SE roughly agrees with the bootstrap width",
          abs(sl.sharpe_stderr(r) * 3.92 - (hi - lo)) < 0.6,
          f"analytic {sl.sharpe_stderr(r) * 3.92:.2f} vs boot {hi - lo:.2f}")

    # --- 6. deflating for the size of the search ------------------------------------------
    sh = [sl.sharpe(noise[c]) for c in noise]
    d5 = sl.deflated_sharpe(r, n_trials=5, all_trial_sharpes=sh)
    d500 = sl.deflated_sharpe(r, n_trials=500, all_trial_sharpes=sh)
    check("DSR falls as the trial count rises", d500 < d5, f"{d5:.3f} -> {d500:.3f}")
    check("DSR is a probability", 0.0 <= d500 <= 1.0 and 0.0 <= d5 <= 1.0)
    check("expected max Sharpe rises with trials",
          sl.expected_max_sharpe(100, 0.01) > sl.expected_max_sharpe(5, 0.01))
    check("expected max Sharpe is 0 for a single trial", sl.expected_max_sharpe(1, 0.01) == 0.0)
    try:
        sl.deflated_sharpe(r, n_trials=10)
        check("DSR demands a variance estimate", False)
    except ValueError:
        check("DSR demands a variance estimate", True)

    # ADDED 2026-09-02 from generated mutation testing: two refusals in this module WORK
    # and neither had a test.
    #
    # The zero-variance guard is the one that matters. sharpe_losses divides by the
    # per-column sd; on a constant column that is 0, and with the guard disabled the call
    # returns a Sharpe of about -5.7e15 rather than raising. A number that size is
    # obviously junk to a human reading it alone -- but in a Sharpe table across many
    # candidates it is just the biggest cell, and "biggest cell wins" is exactly how these
    # labs pick a winner.
    try:
        sl.sharpe_losses(pd.DataFrame({"live": [0.01, -0.02, 0.03] * 10,
                                       "flat": [0.0] * 30}))
        check("a zero-variance series is REFUSED", False, "returned a Sharpe for it")
    except ValueError as exc:
        check("a zero-variance series is REFUSED", True)
        check("...and names the offending column", "flat" in str(exc), str(exc)[:90])

    # fewer than two trial Sharpes cannot estimate their variance; disabled, np.var on one
    # element with ddof=1 returns nan and the DSR comes back nan instead of refusing.
    try:
        sl.deflated_sharpe(r, n_trials=4, all_trial_sharpes=[0.5])
        check("DSR refuses a single trial Sharpe", False, "returned instead of raising")
    except ValueError as exc:
        check("DSR refuses a single trial Sharpe", True)
        check("...and says why", ">= 2" in str(exc), str(exc)[:90])

    # --- 7. PSR --------------------------------------------------------------------------
    psr_hi = sl.probabilistic_sharpe(strong, benchmark_sr=0.0)
    psr_lo = sl.probabilistic_sharpe(weak, benchmark_sr=0.0)
    check("PSR is high for a strong series", psr_hi > 0.95, f"{psr_hi:.3f}")
    check("PSR is low for a negative series", psr_lo < 0.05, f"{psr_lo:.3f}")
    check("PSR falls as the benchmark rises",
          sl.probabilistic_sharpe(r, 2.0) < sl.probabilistic_sharpe(r, 0.0))

    # --- 8. minimum backtest length --------------------------------------------------------
    check("MinBTL grows with the trial count",
          sl.min_backtest_length(100) > sl.min_backtest_length(10))
    check("MinBTL shrinks as the target Sharpe rises",
          sl.min_backtest_length(50, 2.0) < sl.min_backtest_length(50, 1.0))
    check("MinBTL at 50 trials / Sharpe 1.0 is several years",
          4 < sl.min_backtest_length(50, 1.0) < 12,
          f"{sl.min_backtest_length(50, 1.0):.1f}y")

    # --- 9. the one-call report ------------------------------------------------------------
    rep = sl.compare(flat, strong, n_trials=16, labels=("incumbent", "candidate"))
    check("compare() returns both intervals", "lo" in rep["incumbent"] and "hi" in rep["candidate"])
    check("compare() reports the edge", abs(rep["edge"] - (rep["candidate"]["sharpe"]
                                                          - rep["incumbent"]["sharpe"])) < 1e-9)
    check("compare() prints ASCII only (the PC console is cp1252)",
          all(ord(c) < 128 for c in rep["report"]))
    tie = sl.compare(tie_a, tie_b, n_trials=16)
    check("compare() flags overlapping intervals as noise", tie["intervals_overlap"])
    check("...and says so in the report", "OVERLAP" in tie["report"])

    # --- 10. criterion, risk-free, MC error, and intervals ---------------------------------
    criterion_and_rf_cases()

    print("-" * 66)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
