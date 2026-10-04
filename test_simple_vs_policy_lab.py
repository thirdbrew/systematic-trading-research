#!/usr/bin/env python
"""Tests for simple_vs_policy_lab.py. Run: python test_simple_vs_policy_lab.py (not pytest).

Offline and deterministic: no network, no yfinance, synthetic bars only.

The load-bearing tests are the three that pin things which fail SILENTLY -- they produce a
perfectly well-formed number that answers the wrong question:

  * test_weights_actually_drift / test_not_the_daily_rebalanced_constant_mix
      the prior battery's 60/40 was 0.60*VTI + 0.40*BND daily at zero cost. That is a
      different, untradable strategy that reads identically in a metrics table.
  * test_spa_orientation_is_not_backwards
      swapping benchmark and candidates asks the opposite question and still returns a p.
  * test_maxdd_comparison_cannot_be_sign_flipped
      drawdowns are negative, so `challenger < policy` is the inverted verdict.
"""
import sys

import numpy as np
import pandas as pd

import simple_vs_policy_lab as lab

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


def _bdays(start, n):
    return pd.bdate_range(start, periods=n)


def _panel(idx, **cols):
    return pd.DataFrame({k: pd.Series(v, index=idx) for k, v in cols.items()}, index=idx)


# --------------------------------------------------------------------------------------
def test_slate_is_the_declared_eight():
    print("\n[1] the slate is exactly the eight declared in the registration")
    names = [n for n, _ in lab.SLATE]
    check("eight and only eight", len(lab.SLATE) == 8, "got %d" % len(lab.SLATE))
    want = ["vti_bnd_100_00", "vti_bnd_80_20", "vti_bnd_70_30", "vti_bnd_60_40",
            "vti_bnd_50_50", "vti_bnd_40_60", "rsp_100", "spy_100"]
    check("names match the registration", names == want, "got %s" % names)
    for n, t in lab.SLATE:
        check("%s weights sum to 1" % n, abs(sum(t.values()) - 1.0) < 1e-12)
    single = [n for n, t in lab.SLATE if len(t) == 1]
    check("100/0, RSP and SPY are the single-asset three",
          sorted(single) == ["rsp_100", "spy_100", "vti_bnd_100_00"], "got %s" % single)


# --------------------------------------------------------------------------------------
def test_rebalance_dates():
    print("\n[2] rebalance dates: last trading day of each calendar year")
    idx = _bdays("2019-06-03", 700)          # runs into 2022
    dates = lab.year_end_rebalance_dates(idx)
    years = sorted({d.year for d in dates})
    check("one date per completed calendar year", len(dates) == len(years),
          "%d dates, %d years" % (len(dates), len(years)))
    for d in dates:
        same_year = idx[idx.year == d.year]
        check("%d picks that year's LAST bar (%s)" % (d.year, d.date()),
              d == same_year[-1], "last is %s" % same_year[-1].date())
    check("the first bar is never a rebalance", idx[0] not in dates)
    check("the FINAL bar is never a rebalance -- the window just ends there, it is not "
          "a year end", idx[-1] not in dates, "got %s" % idx[-1].date())

    # a window that stops mid-year must not manufacture a year-end for the stub year
    stub = _bdays("2020-01-01", 400)          # ends mid-2021
    sd = lab.year_end_rebalance_dates(stub)
    check("stub final year gets no rebalance", [d.year for d in sd] == [2020],
          "got %s" % [str(d.date()) for d in sd])


# --------------------------------------------------------------------------------------
def test_weights_actually_drift():
    print("\n[3] THE POINT: weights DRIFT between rebalances")
    # Just over a calendar year of business days. A rises 0.20%/day, B is flat.
    idx = _bdays("2020-01-01", 300)
    panel = _panel(idx, A=0.002, B=0.0)
    panel.iloc[0] = 0.0
    res = lab.run_constant_share_mix(panel, {"A": 0.6, "B": 0.4}, cost_bps=0.0,
                                     rebal_dates=[])
    w = res["weights"]
    check("starts at target", abs(float(w["A"].iloc[0]) - 0.60) < 1e-12)
    drift = float(w["A"].iloc[-1]) - 0.60
    check("A's weight drifts well above target with no rebalance (%.4f -> %.4f)"
          % (0.60, float(w["A"].iloc[-1])), drift > 0.10, "drift %.4f" % drift)
    check("B's weight falls by the same amount",
          abs((float(w["B"].iloc[-1]) - 0.40) + drift) < 1e-12)
    check("weights still sum to 1 while drifting",
          abs(float(w.sum(axis=1).iloc[-1]) - 1.0) < 1e-12)

    # and the rebalance pulls it back
    rd = lab.year_end_rebalance_dates(idx)
    res2 = lab.run_constant_share_mix(panel, {"A": 0.6, "B": 0.4}, cost_bps=0.0,
                                      rebal_dates=rd)
    w2 = res2["weights"]
    check("the year-end rebalance snaps it back to target",
          abs(float(w2["A"].loc[rd[-1]]) - 0.60) < 1e-12,
          "got %.6f" % float(w2["A"].loc[rd[-1]]))
    prev = idx[list(idx).index(rd[-1]) - 1]
    check("drift on the bar BEFORE the rebalance is untouched (%.4f)"
          % float(w2["A"].loc[prev]),
          abs(float(w2["A"].loc[prev]) - float(w["A"].loc[prev])) < 1e-12)
    check("and it drifts again AFTER the rebalance",
          float(w2["A"].iloc[-1]) > 0.60 + 1e-6, "got %.6f" % float(w2["A"].iloc[-1]))


def test_not_the_daily_rebalanced_constant_mix():
    print("\n[4] THE POINT: this is NOT 0.60*VTI + 0.40*BND (bucket_policy_lab.py:592)")
    idx = _bdays("2020-01-01", 300)
    rng = np.random.default_rng(7)
    panel = _panel(idx,
                   A=rng.normal(0.0006, 0.012, len(idx)),
                   B=rng.normal(0.0002, 0.003, len(idx)))
    panel.iloc[0] = 0.0
    ours = lab.run_constant_share_mix(panel, {"A": 0.6, "B": 0.4}, cost_bps=0.0,
                                      rebal_dates=[])["returns"]
    flattered = 0.60 * panel["A"] + 0.40 * panel["B"]     # the untradable construction

    check("day 1 agrees (nothing has drifted yet)",
          abs(float(ours.iloc[1]) - float(flattered.iloc[1])) < 1e-12)
    gap = (ours - flattered).abs().iloc[2:]
    check("every later day differs -- drift makes them different strategies",
          float(gap.max()) > 1e-6, "max gap %.3e" % float(gap.max()))
    eq_ours = float((1.0 + ours.fillna(0.0)).prod())
    eq_flat = float((1.0 + flattered).prod())
    check("cumulative results differ (%.6f vs %.6f)" % (eq_ours, eq_flat),
          abs(eq_ours - eq_flat) > 1e-4, "gap %.3e" % abs(eq_ours - eq_flat))
    check("Sharpes differ too, so a metrics table cannot be trusted to reveal the swap",
          abs(float(lab.stats_lib.sharpe(ours.dropna()))
              - float(lab.stats_lib.sharpe(flattered.iloc[1:]))) > 1e-6)


# --------------------------------------------------------------------------------------
def test_turnover_cost_is_actually_charged():
    print("\n[5] THE POINT: turnover cost is charged, and setting it to 0 changes the result")
    idx = _bdays("2020-01-01", 300)
    panel = _panel(idx, A=0.002, B=0.0)
    panel.iloc[0] = 0.0
    rd = lab.year_end_rebalance_dates(idx)
    check("there is a rebalance to pay for", len(rd) == 1, "got %s" % rd)

    free = lab.run_constant_share_mix(panel, {"A": 0.6, "B": 0.4}, cost_bps=0.0,
                                      rebal_dates=rd)
    paid = lab.run_constant_share_mix(panel, {"A": 0.6, "B": 0.4},
                                      cost_bps=lab.COST_BPS_ROUND_TRIP, rebal_dates=rd)

    check("zero cost charges nothing", abs(free["total_cost"]) < 1e-15)
    check("5bp charges something", paid["total_cost"] > 0.0,
          "cost %.3e" % paid["total_cost"])
    check("the costed curve ends STRICTLY lower",
          float(paid["equity"].iloc[-1]) < float(free["equity"].iloc[-1]),
          "%.8f vs %.8f" % (float(paid["equity"].iloc[-1]),
                            float(free["equity"].iloc[-1])))
    check("and the Sharpe changes, so the cost reaches the graded metric",
          abs(float(lab.stats_lib.sharpe(paid["returns"].dropna()))
              - float(lab.stats_lib.sharpe(free["returns"].dropna()))) > 0.0)

    # closed form: cost == one-way turnover * 5bp, charged at that day's close
    total_at_rebal = float(free["equity"].loc[rd[0]])
    # the drifted pre-trade weight, from a run that never rebalances at all:
    # one-way turnover = |w_drifted - 0.60|
    drifted = lab.run_constant_share_mix(panel, {"A": 0.6, "B": 0.4}, cost_bps=0.0,
                                         rebal_dates=[])["weights"]["A"].loc[rd[0]]
    expect_turn = abs(float(drifted) - 0.60)
    check("turnover recorded == |drifted weight - target| (%.6f)" % expect_turn,
          abs(float(paid["turnover"].loc[rd[0]]) - expect_turn) < 1e-9,
          "recorded %.9f" % float(paid["turnover"].loc[rd[0]]))
    expect_cost = expect_turn * total_at_rebal * lab.COST_BPS_ROUND_TRIP / 1e4
    check("cost == turnover * equity * 5bp (%.3e)" % expect_cost,
          abs(paid["total_cost"] - expect_cost) < 1e-9,
          "charged %.3e" % paid["total_cost"])
    check("the cost lands INSIDE that day's return",
          float(paid["returns"].loc[rd[0]]) < float(free["returns"].loc[rd[0]]))


def test_single_asset_pays_no_turnover():
    print("\n[6] single-asset sleeves have NO rebalance turnover -- correct, not a bug")
    idx = _bdays("2019-01-01", 800)
    rng = np.random.default_rng(11)
    panel = _panel(idx, VTI=rng.normal(0.0004, 0.011, len(idx)),
                   BND=rng.normal(0.0001, 0.003, len(idx)),
                   RSP=rng.normal(0.0004, 0.012, len(idx)),
                   SPY=rng.normal(0.0004, 0.010, len(idx)))
    panel.iloc[0] = 0.0
    rd = lab.year_end_rebalance_dates(idx)
    out, diag = lab.build_slate(panel, cost_bps=lab.COST_BPS_ROUND_TRIP, rebal_dates=rd)

    for name in ("vti_bnd_100_00", "rsp_100", "spy_100"):
        check("%s: zero turnover" % name, abs(diag[name]["total_turnover"]) < 1e-15,
              "got %.3e" % diag[name]["total_turnover"])
        check("%s: zero cost" % name, abs(diag[name]["total_cost_frac_of_initial"]) < 1e-15)
        check("%s: zero weight drift (one asset cannot drift)" % name,
              abs(diag[name]["max_weight_drift_from_target"]) < 1e-12)
        tgt = dict([t for n, t in lab.SLATE if n == name][0])
        free = lab.build_slate(panel, cost_bps=0.0, rebal_dates=rd,
                               slate=[(name, tgt)])[0]
        check("%s: identical at 0bp and 5bp" % name,
              float((out[name].fillna(0.0) - free[name].fillna(0.0)).abs().max()) < 1e-15)

    for name in ("vti_bnd_80_20", "vti_bnd_60_40", "vti_bnd_40_60"):
        check("%s: two-asset mix DOES pay turnover" % name,
              diag[name]["total_turnover"] > 0.0, "got %.3e" % diag[name]["total_turnover"])
        check("%s: and its weights drift" % name,
              diag[name]["max_weight_drift_from_target"] > 1e-4,
              "drift %.3e" % diag[name]["max_weight_drift_from_target"])
    check("every mix rebalances on the same dates",
          len({diag[n]["n_rebalances"] for n, _ in lab.SLATE}) == 1)


# --------------------------------------------------------------------------------------
def test_max_drawdown_and_metrics():
    print("\n[7] max_drawdown convention (negative; day-one fall counts)")
    r = pd.Series([-0.50, 1.00])
    check("halve then double -> -0.50", abs(lab.max_drawdown(r) + 0.50) < 1e-12,
          "got %.6f" % lab.max_drawdown(r))
    only_down = pd.Series([-0.10, -0.10, -0.10])
    check("a series that only falls does NOT report zero drawdown",
          lab.max_drawdown(only_down) < -0.25, "got %.6f" % lab.max_drawdown(only_down))
    up = pd.Series([0.01, 0.01, 0.01])
    check("a series that only rises reports 0.0", abs(lab.max_drawdown(up)) < 1e-12)


def test_maxdd_comparison_cannot_be_sign_flipped():
    print("\n[8] THE POINT: the drawdown comparison, stated so it cannot be inverted")
    check("shallower challenger (-0.20 vs policy -0.40) -> True",
          lab.beats_on_maxdd(-0.20, -0.40) is True)
    check("deeper challenger (-0.60 vs policy -0.40) -> False",
          lab.beats_on_maxdd(-0.60, -0.40) is False)
    check("a tie is NOT strictly shallower -> False",
          lab.beats_on_maxdd(-0.40, -0.40) is False)
    # the naive `challenger < policy` form would answer the opposite on the first case
    naive = (-0.20) < (-0.40)
    check("the naive challenger<policy form disagrees, which is why abs() is used",
          naive is False and lab.beats_on_maxdd(-0.20, -0.40) is True)
    check("real numbers: 60/40-ish -0.35 beats the policy's -0.4454",
          lab.beats_on_maxdd(-0.3499, -0.44544) is True)


# --------------------------------------------------------------------------------------
def test_spa_orientation_is_not_backwards():
    print("\n[9] THE POINT: SPA orientation -- benchmark FIRST, candidates SECOND")
    rng = np.random.default_rng(3)
    n = 900
    idx = _bdays("2018-01-01", n)
    # A benchmark that is plainly worse than one of the candidates, by construction.
    weak = pd.Series(rng.normal(0.00000, 0.010, n), index=idx, name="weak")
    strong = pd.Series(rng.normal(0.00120, 0.010, n), index=idx)
    noise = pd.DataFrame({"c%d" % i: rng.normal(0.0, 0.010, n) for i in range(3)}, index=idx)
    cands_strong = pd.concat([noise, strong.rename("strong")], axis=1)

    p_right = lab.stats_lib.spa_test(weak, cands_strong, reps=300, block_size=10,
                                     seed=1, criterion=lab.CRITERION)["consistent"]
    # backwards: benchmark = the strong series, candidates include the weak one
    cands_weak = pd.concat([noise, weak.rename("weak")], axis=1)
    p_wrong = lab.stats_lib.spa_test(strong.rename("strong"), cands_weak, reps=300,
                                     block_size=10, seed=1,
                                     criterion=lab.CRITERION)["consistent"]

    check("correct orientation (weak benchmark) rejects: p=%.4f < 0.05" % p_right,
          p_right < 0.05, "p=%.4f" % p_right)
    check("backwards orientation (strong benchmark) does NOT reject: p=%.4f > 0.10"
          % p_wrong, p_wrong > 0.10, "p=%.4f" % p_wrong)
    check("the two orientations answer opposite questions", p_wrong > p_right)

    # and the lab wrapper passes them in that order
    lab_res = lab.spa_simple_vs_policy(weak, cands_strong, reps=300, seed=1)
    check("spa_simple_vs_policy puts the POLICY in the benchmark slot",
          abs(lab_res["consistent"] - p_right) < 1e-12,
          "%.6f vs %.6f" % (lab_res["consistent"], p_right))
    check("...and runs the criterion the lab declares, not stats_lib's legacy default",
          lab_res["criterion"] == lab.CRITERION, lab_res["criterion"])


def test_mcs_excludes_a_dominated_series():
    print("\n[10] the 90% MCS wrapper: a clearly dominated series is excluded")
    check("MCS_SIZE is alpha for a 90% set", abs(lab.MCS_SIZE - 0.10) < 1e-12)
    rng = np.random.default_rng(5)
    n = 900
    idx = _bdays("2018-01-01", n)
    good = pd.DataFrame({"g%d" % i: rng.normal(0.0012, 0.008, n) for i in range(3)},
                        index=idx)
    dud = pd.Series(rng.normal(-0.0015, 0.020, n), index=idx, name="policy")
    excluded, mcs, stab = lab.policy_excluded_from_mcs(dud, good, reps=300)
    check("a dominated 'policy' is excluded", excluded is True,
          "included=%s" % mcs["included"])
    check("it is named in the excluded list", "policy" in mcs["excluded"])
    # the mirror case: a series identical in distribution survives
    twin = pd.Series(rng.normal(0.0012, 0.008, n), index=idx, name="policy")
    excl2, mcs2, _stab2 = lab.policy_excluded_from_mcs(twin, good, reps=300)
    check("a statistically indistinguishable 'policy' SURVIVES", excl2 is False,
          "included=%s" % mcs2["included"])
    check("the MCS records the criterion it was built on", mcs["criterion"] == lab.CRITERION)
    check("and the wrapper returns the seed-stability block", "seed_sweep" in stab)


# --------------------------------------------------------------------------------------
def test_alignment_is_asserted():
    print("\n[11] alignment: same days, same count, or abort")
    idx = _bdays("2020-01-01", 100)
    pol = pd.Series(0.001, index=idx, name="policy")
    panel = pd.DataFrame({"a": 0.001, "b": 0.002}, index=idx)
    check("matched indexes pass", lab.assert_alignment(pol, panel) is True)

    holed = panel.copy()
    holed.iloc[5, 0] = np.nan
    for label, bad in [
        ("one bar short", panel.iloc[:-1]),
        ("shifted by a day", panel.set_axis(idx + pd.Timedelta(days=1))),
        ("a NaN inside the window", holed),
    ]:
        raised = False
        try:
            lab.assert_alignment(pol, bad)
        except SystemExit:
            raised = True
        check("%s aborts" % label, raised)


def test_best_simple_is_the_highest_sharpe():
    print("\n[12] best_simple = highest Sharpe of the eight")
    idx = _bdays("2020-01-01", 300)
    rng = np.random.default_rng(9)
    cols = {}
    for i, (name, _t) in enumerate(lab.SLATE):
        cols[name] = rng.normal(0.0002 * i, 0.010, len(idx))
    panel = pd.DataFrame(cols, index=idx)
    best, sharpes = lab.pick_best_simple(panel)
    check("picks the argmax", best == max(sharpes, key=sharpes.get),
          "picked %s" % best)
    check("scores all eight", len(sharpes) == 8, "got %d" % len(sharpes))
    check("the pick is one of the declared eight", best in [n for n, _ in lab.SLATE])


# --------------------------------------------------------------------------------------
def test_graded_criterion_is_sharpe_not_mean_return():
    print("\n[13] THE POINT: the graded MCS/SPA are on SHARPE, not on mean return")
    check("the lab declares criterion 'sharpe'", lab.CRITERION == "sharpe",
          "got %r" % lab.CRITERION)
    rng = np.random.default_rng(31)
    n = 2500
    idx = _bdays("2012-01-01", n)
    # A 'policy' that out-EARNS every simple mix while being far worse risk-adjusted --
    # the shape of the real panel, where the Sharpe winner is the lowest-CAGR series.
    pol = pd.Series(rng.normal(0.00070, 0.0220, n), index=idx, name="policy")
    cols = {}
    for i, (name, _t) in enumerate(lab.SLATE):
        cols[name] = rng.normal(0.00030 + 0.000002 * i, 0.0035, n)
    panel = pd.DataFrame(cols, index=idx)
    check("the fixture inverts: policy earns most, Sharpes worst",
          pol.mean() > panel.mean().max()
          and lab.stats_lib.sharpe(pol) < panel.apply(lab.stats_lib.sharpe).min(),
          "policy sharpe %.2f vs simple min %.2f"
          % (lab.stats_lib.sharpe(pol), panel.apply(lab.stats_lib.sharpe).min()))

    ex_mean, _m, _s = lab.policy_excluded_from_mcs(pol, panel, reps=800, criterion="mean",
                                                   seed_sweep=(42,))
    ex_shp, _m2, _s2 = lab.policy_excluded_from_mcs(pol, panel, reps=800,
                                                    criterion="sharpe", seed_sweep=(42,))
    check("on MEAN RETURN this policy SURVIVES the MCS", ex_mean is False)
    check("on SHARPE the same policy is EXCLUDED", ex_shp is True)
    check("the criterion therefore reverses the graded binary", ex_mean != ex_shp)

    p_mean = lab.spa_simple_vs_policy(pol, panel, reps=800, criterion="mean")["consistent"]
    p_shp = lab.spa_simple_vs_policy(pol, panel, reps=800, criterion="sharpe")["consistent"]
    check("SPA on mean return does not reject: p=%.3f" % p_mean, p_mean > 0.10)
    check("SPA on Sharpe rejects: p=%.4f" % p_shp, p_shp < 0.05)

    # and the identity guard fires only when the loss really is the Sharpe loss
    full = pd.concat([pol, panel], axis=1)
    check("assert_sharpe_loss_identity passes on a correct panel",
          lab.assert_sharpe_loss_identity(full) < 1e-10)


def test_rf_is_part_of_the_definition_of_sharpe():
    print("\n[14] the risk-free rate: excess-of-zero is not a Sharpe")
    n = 2000
    idx = _bdays("2012-01-01", n)
    rf_ann = 0.02
    d = rf_ann / 252.0

    def _exact(sd, sharpe_daily, seed):
        z = np.random.default_rng(seed).normal(0.0, 1.0, n)
        z = (z - z.mean()) / z.std(ddof=1)
        return d + sd * (z + sharpe_daily)

    # Every simple mix has the SAME excess-of-cash Sharpe; they differ only in vol. So the
    # winner at rf=cash is a coin toss between them, while at rf=0 the LOWEST-vol one wins
    # every time -- which is exactly the artefact that made vti_bnd_40_60 the headline.
    vols = [0.020, 0.017, 0.014, 0.011, 0.009, 0.004, 0.021, 0.019]
    cols = {name: _exact(vols[i], 0.04, 100 + i)
            for i, (name, _t) in enumerate(lab.SLATE)}
    panel = pd.DataFrame(cols, index=idx)
    lowest_vol = lab.SLATE[vols.index(min(vols))][0]

    best0, sh0 = lab.pick_best_simple(panel)
    bestc, shc = lab.pick_best_simple(panel, risk_free=rf_ann)
    check("at rf=0 the LOWEST-VOL mix wins purely on the omitted cash drag",
          best0 == lowest_vol, "picked %s, lowest vol is %s" % (best0, lowest_vol))
    check("at rf=cash the mixes are Sharpe-tied to 1e-9",
          max(shc.values()) - min(shc.values()) < 1e-9,
          "spread %.3e" % (max(shc.values()) - min(shc.values())))
    # the whole rf=0 spread is the closed-form omitted drag, rf*(1/sd_min - 1/sd_max)/sqrt(252)
    predicted = rf_ann * (1 / min(vols) - 1 / max(vols)) / np.sqrt(252)
    spread0 = max(sh0.values()) - min(sh0.values())
    check("so the rf=0 'edge' over the field is manufactured, not measured "
          "(spread %.4f, closed form %.4f)" % (spread0, predicted),
          abs(spread0 - predicted) < 1e-6
          and (max(shc.values()) - min(shc.values())) < 1e-9)
    check("pick_best_simple honours the rf it is handed",
          lab.pick_best_simple(panel, risk_free=0.0)[0] == best0)

    check("the lab grades on realised cash, not zero", lab.RF_MODE == lab.RF_MODE_CASH)
    cash = lab.load_cash_rate(idx, mode=lab.RF_MODE_ZERO)
    check("rf mode 'zero' returns an all-zero per-period series",
          float(cash.abs().max()) == 0.0 and len(cash) == n)
    raised = False
    try:
        lab.load_cash_rate(idx, mode="whatever")
    except ValueError:
        raised = True
    check("an unknown rf mode raises rather than silently defaulting to zero", raised)


def test_bootstrap_size_cannot_decide_the_graded_binary():
    print("\n[15] reps/seed are unregistered, so the run must PRICE the Monte Carlo error")
    check("BOOT_REPS is large enough that MC error is small vs the 0.10 bar",
          lab.stats_lib.mc_stderr(0.10, lab.BOOT_REPS) < 0.10 / 20.0,
          "stderr %.5f at reps=%d" % (lab.stats_lib.mc_stderr(0.10, lab.BOOT_REPS),
                                      lab.BOOT_REPS))
    check("reps=1000 would NOT have been enough (this is the defect being pinned)",
          lab.stats_lib.mc_stderr(0.10, 1000) > 0.10 / 20.0,
          "stderr %.5f" % lab.stats_lib.mc_stderr(0.10, 1000))

    rng = np.random.default_rng(77)
    n = 1200
    idx = _bdays("2016-01-01", n)
    pol = pd.Series(rng.normal(0.0004, 0.010, n), index=idx, name="policy")
    panel = pd.DataFrame({name: rng.normal(0.0004, 0.010, n) for name, _t in lab.SLATE},
                         index=idx)
    _e, _m, st = lab.policy_excluded_from_mcs(pol, panel, reps=400,
                                              seed_sweep=(42, 7, 123, 2026, 31337))
    check("the run reports a p at every seed in the sweep", len(st["seed_sweep"]) == 5)
    check("it reports the MC standard error at the reps actually used",
          abs(st["mc_stderr_at_reps"]
              - lab.stats_lib.mc_stderr(st["policy_p"], 400)) < 1e-12)
    check("it reports the distance to the bar in MC sigmas",
          "distance_to_bar_in_mc_sigmas" in st)
    check("it states whether the binary is unanimous across seeds",
          isinstance(st["binary_unanimous_across_seeds"], bool))
    check("p_min <= graded p <= p_max", st["policy_p_min"] <= st["policy_p"] <= st["policy_p_max"])

    # a synthetic sweep that disagrees must be reported as NOT unanimous
    fake = {"seed_sweep": {1: {"excluded": True}, 2: {"excluded": False}}}
    check("a split sweep is what 'not unanimous' means",
          len({v["excluded"] for v in fake["seed_sweep"].values()}) != 1)


def test_maxdd_criterion_carries_an_interval_and_a_selection_price():
    print("\n[16] the maxdd criterion is a point estimate -- it must not stand alone")
    rng = np.random.default_rng(5150)
    n = 1500
    idx = _bdays("2015-01-01", n)
    pol = pd.Series(rng.normal(0.0004, 0.016, n), index=idx, name="policy")
    panel = pd.DataFrame({name: rng.normal(0.0004, 0.008, n) for name, _t in lab.SLATE},
                         index=idx)
    unc = lab.maxdd_gap_uncertainty(pol, panel, reps=120, block_sizes=(10, 252))
    check("both block lengths are reported, not just the flattering one",
          sorted(unc["by_block_size"].keys(), key=int) == ["10", "252"])
    check("the selection is redone inside every replicate",
          unc["selection_redone_inside_each_replicate"] is True)
    for bsz, r in unc["by_block_size"].items():
        check("block %s carries an interval and a P(gap<=0)" % bsz,
              r["lo"] <= r["hi"] and 0.0 <= r["prob_le_zero"] <= 1.0,
              "[%.4f, %.4f] p=%.3f" % (r["lo"], r["hi"], r["prob_le_zero"]))
    best, _s = lab.pick_best_simple(panel)
    hand = abs(lab.max_drawdown(pol)) - abs(lab.max_drawdown(panel[best]))
    check("the point statistic equals the hand-computed gap for the Sharpe pick",
          abs(unc["point"] - hand) < 1e-12, "%.6f vs %.6f" % (unc["point"], hand))
    # a genuinely deeper-drawing policy must give a positive gap, and the sign must not flip
    check("the gap is positive when the policy draws deeper",
          (hand > 0) == (abs(lab.max_drawdown(pol)) > abs(lab.max_drawdown(panel[best]))))


def test_reported_notes_match_what_the_run_actually_did():
    print("\n[17] the artifact's own explanation must not assert a false fact")
    # The shipped note claimed 'the survivors are the four highest-CAGR series'. On the real
    # panel that was false. This pins the general shape: any claim of the form
    # 'the MCS survivors are the top-k on <metric>' has to be CHECKED against the run.
    # The mechanism the false claim denied: a mean-return MCS eliminates on the DISTRIBUTION
    # of loss differentials, not on the mean ranking, so a series can out-EARN a survivor
    # and still be thrown out. Build exactly that case and assert it.
    n = 1400
    idx = _bdays("2015-01-01", n)
    rng = np.random.default_rng(404)
    base = rng.normal(0.0005, 0.010, n)
    # 'twin_a'/'twin_b' are near-copies of the leader, so their loss differentials against
    # it have tiny variance; 'loner' earns MORE than the twins but moves independently.
    lead = pd.Series(base + 0.00030, index=idx)
    twin_a = pd.Series(base + 0.00002, index=idx)
    twin_b = pd.Series(base + 0.00001, index=idx)
    loner = pd.Series(rng.normal(0.00025, 0.030, n), index=idx)
    df = pd.DataFrame({"lead": lead, "twin_a": twin_a, "twin_b": twin_b, "loner": loner})
    mcs = lab.stats_lib.model_confidence_set(df, size=0.10, reps=4000, seed=42,
                                             criterion="mean")
    means = df.mean()
    excluded_out_earning_a_survivor = [
        e for e in mcs["excluded"]
        if any(means[e] > means[s] for s in mcs["included"])]
    check("a mean-return MCS can EXCLUDE a series that out-earns a survivor "
          "(survivors=%s)" % sorted(mcs["included"]),
          len(excluded_out_earning_a_survivor) > 0,
          "excluded=%s means=%s" % (mcs["excluded"], means.round(6).to_dict()))
    cag = {c: lab.cagr(df[c]) for c in df.columns}
    topk = sorted(cag, key=lambda k: -cag[k])[:len(mcs["included"])]
    check("...so 'the survivors are the top-k by CAGR' is NOT a safe thing to assert",
          sorted(mcs["included"]) != sorted(topk),
          "survivors %s vs top-%d CAGR %s" % (sorted(mcs["included"]), len(topk),
                                              sorted(topk)))

    src = open(lab.__file__, encoding="utf-8").read()
    shipped = "On this window the survivors are the four highest-CAGR series"
    check("the shipped ASSERTION of the false CAGR claim is gone from the lab source",
          shipped not in src, "still present")
    # It may still be QUOTED, but only while being labelled false -- a note that repeats a
    # refuted claim without saying so is the defect, not the quotation.
    quoted = "four highest-CAGR series" in src
    check("if the claim is quoted at all, the source labels it FALSE",
          (not quoted) or ("was FALSE" in src), "quoted without a falsity marker")
    check("the lab records the mean-return basis alongside the graded Sharpe basis",
          "mean_return_basis" in src)
    check("the lab source is ASCII only (the PC console is cp1252)",
          all(ord(ch) < 128 for ch in src),
          next((repr(ch) for ch in src if ord(ch) >= 128), ""))


def main():
    print("simple_vs_policy_lab tests")
    test_slate_is_the_declared_eight()
    test_rebalance_dates()
    test_weights_actually_drift()
    test_not_the_daily_rebalanced_constant_mix()
    test_turnover_cost_is_actually_charged()
    test_single_asset_pays_no_turnover()
    test_max_drawdown_and_metrics()
    test_maxdd_comparison_cannot_be_sign_flipped()
    test_spa_orientation_is_not_backwards()
    test_mcs_excludes_a_dominated_series()
    test_alignment_is_asserted()
    test_best_simple_is_the_highest_sharpe()
    test_graded_criterion_is_sharpe_not_mean_return()
    test_rf_is_part_of_the_definition_of_sharpe()
    test_bootstrap_size_cannot_decide_the_graded_binary()
    test_maxdd_criterion_carries_an_interval_and_a_selection_price()
    test_reported_notes_match_what_the_run_actually_did()
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
