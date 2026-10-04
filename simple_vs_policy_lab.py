#!/usr/bin/env python
"""simple_vs_policy_2026_08 -- is the five-bucket reference policy beaten by a two-fund mix?

Registration: reports/prereg/simple_vs_policy_2026_08.json  (READ ONLY -- committed and
fixed before this file existed). Three registered metrics, nothing else is graded:

    policy_excluded_from_mcs            == 1
    spa_p_simple_vs_policy              <  0.05
    best_simple_also_beats_policy_on_maxdd == 1

This lab does NOT grade. It writes the metrics and the controller grades them.

WHAT IS DIFFERENT FROM THE PRIOR BATTERY, AND IT IS THE WHOLE POINT
-------------------------------------------------------------------
bucket_policy_lab.py:592 built 60/40 as `0.60 * rets["VTI"] + 0.40 * rets["BND"]`. That is a
constant mix rebalanced EVERY DAY at ZERO cost. Nobody can trade it: it silently harvests a
daily rebalancing premium and pays nothing for it, and the swing work already measured that
free-rebalancing edge at +0.056 Sharpe. A 60/40 built that way is flattered.

Every mix here is built the tradable way instead:

  * CONSTANT SHARES between rebalances. Sleeve values compound at each fund's own return
    and the WEIGHTS DRIFT with relative performance -- after a strong equity year a 60/40
    is a 66/34 until somebody trades it back.
  * Rebalance to target on the LAST TRADING DAY OF EACH CALENDAR YEAR, and pay
    5bp on one-way turnover -- byte-for-byte the cost rule run_policy() charges the policy
    (bucket_policy_lab.py:466-486): turnover = 0.5*sum|dw|, cost = turnover * COST_BPS/1e4.

100/0, RSP and SPY are single-asset. Their weights cannot drift and their rebalance turnover
is exactly zero, so they pay nothing. That is correct, not a bug -- test_single_asset_pays_no_turnover
pins it.

THE POLICY SERIES IS READ, NEVER REGENERATED
--------------------------------------------
reports/bucket_policy_2026_08_returns.csv column "policy", exactly as it stands. That
registration is SPENT and its artifacts are graded; re-running bucket_policy_lab.py under a
different question is how a spent bar gets quietly re-graded. Every simple series is aligned
to the policy's own dates and the alignment is asserted, not assumed -- one extra observation
on one side and the Sharpes stop being comparable.

The policy series is also known to be BIASED UPWARD (its own validity gate failed:
rsst_sim_corr 0.8766 vs a 0.90 bar, the simulation overstates return by 5.46pp/yr). So a
simple-mix win here is a fortiori, and a policy win is suspect rather than vindicating.

WHAT THE STATISTICS ARE COMPUTED ON, AND WHY IT HAD TO CHANGE
-------------------------------------------------------------
The registration's hypothesis grades the MCS "on Sharpe". arch's MCS and SPA rank models by
EXPECTED LOSS, so the loss function IS the criterion, and stats_lib used to pass loss =
-return unconditionally -- a MEAN RETURN test wearing a Sharpe label. On this window the two
criteria invert: the highest-Sharpe mix, vti_bnd_40_60 at 0.813, is the LOWEST-CAGR series of
the nine at 6.50%. A mean-return test is structurally unable to see the effect the
registration is about. Both graded statistics now run at criterion="sharpe", through
stats_lib.sharpe_losses, and the mean-return numbers are still reported beside them.

Three things decided a graded binary while appearing nowhere in the registration, and each
is now either fixed or reported:

  * reps. policy_excluded_from_mcs is "MCS p < 0.10" and that p is a Monte Carlo estimate.
    At reps=1000 its standard error near the bar is ~0.010 -- the whole distance between
    0.09 and 0.11. BOOT_REPS is 20000 (~3s here, MC error ~0.002) and the run reports the
    p at five seeds and whether the binary is unanimous.
  * the risk-free rate. Sharpe is defined in excess of cash; stats_lib.sharpe defaults to
    excess of ZERO, and the omitted drag is proportional to VOL, so excess-of-zero flatters
    the low-vol end of a slate spanning 8.2% to 21.0% vol. Every Sharpe here is excess of
    the CONTEMPORANEOUS ^IRX series (swing_lib.daily_cash_rate), the same construction
    bucket_policy_lab used for policy_sharpe_excess_cash and reconciling with it to 4dp.
    A flat-rf grid is reported because the answer moves: both statistical criteria PASS at
    rf=0 and FAIL at realised cash.
  * the maxdd criterion's missing error bar. It stays a POINT comparison, because that is
    what is registered, but it is now reported with a stationary-bootstrap interval in which
    the 8-way Sharpe pick is REDONE INSIDE EVERY REPLICATE, which prices the search.

Run:  python simple_vs_policy_lab.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import stats_lib

TRADING_DAYS = 252

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_RETURNS_CSV = os.path.join(HERE, "reports", "bucket_policy_2026_08_returns.csv")
PREREG_PATH = os.path.join(HERE, "reports", "prereg", "simple_vs_policy_2026_08.json")
OUT_METRICS = os.path.join(HERE, "reports", "simple_vs_policy_2026_08_metrics.json")
OUT_RETURNS = os.path.join(HERE, "reports", "simple_vs_policy_2026_08_returns.csv")

WINDOW_START = "2007-06-01"
WINDOW_END = "2026-08-26"
DL_START = "2007-05-15"          # lead-in so the first in-window bar has a prior close

# The same cost the policy pays. bucket_policy_lab.COST_BPS_ROUND_TRIP == 5.0, charged
# against ONE-WAY turnover (0.5*sum|dw|), so a round trip of X costs X * 5bp.
COST_BPS_ROUND_TRIP = 5.0

# 90% Model Confidence Set -> size = 0.10. The registration says 90%; MCS(size=) is alpha.
MCS_SIZE = 0.10

# BOOTSTRAP SIZE IS NOT A STYLE CHOICE HERE, IT DECIDES A GRADED BINARY.
# policy_excluded_from_mcs is "is the MCS p below 0.10", and that p is a Monte Carlo
# estimate. At reps=1000 its MC standard error near 0.10 is ~0.010, so the gap between a
# p of 0.09 and a p of 0.11 is one sigma of pure simulation noise -- and the mean-return
# MCS on this panel duly returned 0.115 at seed 42 while 7 of 10 other seeds returned
# below 0.10. Neither reps nor seed nor block_size is named anywhere in the registration,
# so at reps=1000 an unregistered free parameter was deciding a registered criterion.
# 20000 costs ~3s on this panel and puts the MC error at ~0.002. SEED_SWEEP re-runs the
# graded MCS at other seeds and the run REPORTS whether the binary is unanimous; a
# non-unanimous binary is not a result, whichever way it lands.
BOOT_REPS = 20000
BLOCK_SIZE = 10
SEED = 42
SEED_SWEEP = (42, 7, 123, 2026, 31337)

# WHAT "BEATS" MEANS. The registration's hypothesis says the MCS is built "on Sharpe".
# arch ranks models by EXPECTED LOSS, so the loss function IS the criterion, and the
# loss stats_lib used to pass unconditionally was -return -- a MEAN RETURN test. On this
# window the two invert: the highest-Sharpe mix (vti_bnd_40_60, 0.813) is the LOWEST-CAGR
# series in the pool (6.50%), so a mean-return test is structurally unable to see the
# effect the registration is about. stats_lib.sharpe_losses divides each series' excess
# return by its own sd, which makes mean(-loss)*sqrt(252) the annualised Sharpe exactly,
# so a mean-loss comparison becomes a Sharpe comparison.
CRITERION = "sharpe"

# THE RISK-FREE RATE IS PART OF THE DEFINITION OF SHARPE AND IT IS NOT ZERO.
# stats_lib.sharpe defaults to excess-of-zero, which is what the rest of this repo does.
# The omitted cash drag is proportional to VOL, so excess-of-zero hands a free advantage to
# the low-vol end of a slate that spans 8.2% vol (40/60) to 21.0% (RSP). Realised cash on
# this window averaged ~1.46%/yr. The rate used here is therefore the CONTEMPORANEOUS ^IRX
# series through swing_lib.daily_cash_rate -- the identical construction bucket_policy_lab
# used for its policy_sharpe_excess_cash, which this lab reproduces to 4dp as a cross-check.
# A realised series, not a flat guess: cash paid 0.01%/yr in 2011 and 5.3%/yr in 2024.
RF_MODE_CASH = "irx"
RF_MODE_ZERO = "zero"
RF_MODE = RF_MODE_CASH
RF_FLAT_GRID = (0.0, 0.01, 0.015, 0.02, 0.025, 0.035)   # reported sensitivity only
IRX_TICKER = "^IRX"

POLICY_NAME = "policy"

# THE SLATE -- exactly the eight declared in the registration. n_trials=8. No additions.
SLATE = [
    ("vti_bnd_100_00", {"VTI": 1.00}),
    ("vti_bnd_80_20", {"VTI": 0.80, "BND": 0.20}),
    ("vti_bnd_70_30", {"VTI": 0.70, "BND": 0.30}),
    ("vti_bnd_60_40", {"VTI": 0.60, "BND": 0.40}),
    ("vti_bnd_50_50", {"VTI": 0.50, "BND": 0.50}),
    ("vti_bnd_40_60", {"VTI": 0.40, "BND": 0.60}),
    ("rsp_100", {"RSP": 1.00}),
    ("spy_100", {"SPY": 1.00}),
]
SLATE_TICKERS = ["VTI", "BND", "RSP", "SPY"]


# --------------------------------------------------------------------------------------
# metrics primitives
# --------------------------------------------------------------------------------------
def equity_curve(returns, initial=1.0):
    r = pd.Series(returns).fillna(0.0)
    return initial * (1.0 + r).cumprod()


def max_drawdown(returns):
    """Deepest peak-to-trough fall of the compounded curve. NEGATIVE by construction.

    Same convention as bucket_policy_lab.max_drawdown -- the starting capital is prepended as
    the first peak, so a fall from day one counts. The policy's own maxdd was computed this
    way, and a comparison across two different drawdown conventions is not a comparison.
    """
    eq = equity_curve(returns)
    if len(eq) < 1:
        return np.nan
    v = np.concatenate([[1.0], eq.to_numpy(dtype=float)])
    return float((v / np.maximum.accumulate(v) - 1.0).min())


def cagr(returns):
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return np.nan
    eq = float((1.0 + r).prod())
    if eq <= 0:
        return np.nan
    return eq ** (TRADING_DAYS / len(r)) - 1.0


def beats_on_maxdd(challenger_maxdd, policy_maxdd):
    """True when the CHALLENGER draws down STRICTLY LESS DEEPLY than the policy.

    Drawdowns are NEGATIVE numbers. Depth is abs(). So "shallower" is

        abs(challenger) < abs(policy)

    and NOT `challenger < policy`, which is the same statement with the verdict inverted --
    a policy at -0.445 and a challenger at -0.350 satisfies the naive form's opposite. The
    sign is load-bearing; test_maxdd_comparison_cannot_be_sign_flipped pins it with hand
    numbers on both sides plus the tie.
    """
    return bool(abs(float(challenger_maxdd)) < abs(float(policy_maxdd)))


def series_metrics(returns, risk_free=0.0):
    """`sharpe` is EXCESS OF risk_free; `sharpe_rf0` is the repo's legacy excess-of-zero.

    Both are carried because they are different numbers and the difference is what the
    rf finding was about: at rf=0 the 40/60 mix beats the policy by +0.169 of Sharpe, at
    realised cash by +0.083. Reporting only one of them hides a halving.
    """
    r = pd.Series(returns).dropna()
    return {
        "sharpe": float(stats_lib.sharpe(r, risk_free=risk_free)),
        "sharpe_rf0": float(stats_lib.sharpe(r)),
        "cagr": float(cagr(r)),
        "maxdd": float(max_drawdown(r)),
        "vol_ann": float(r.std() * np.sqrt(TRADING_DAYS)),
        "n_obs": int(len(r)),
    }


# --------------------------------------------------------------------------------------
# the tradable constant-share mix
# --------------------------------------------------------------------------------------
def year_end_rebalance_dates(index):
    """Last trading day of each calendar year IN the index.

    The first bar is excluded (nothing has drifted yet) and so is the LAST bar of the whole
    series: the window stops mid-2026, so 2026-08-26 is the end of the data, not a year end.
    Treating it as one would charge a rebalance nobody would have made and would do it on the
    final bar, where it can only subtract.
    """
    idx = pd.DatetimeIndex(index)
    if len(idx) < 2:
        return []
    lasts = pd.Series(idx, index=idx).groupby(idx.year).max()
    return [d for d in sorted(lasts.to_list()) if d != idx[0] and d != idx[-1]]


def run_constant_share_mix(returns_df, targets, cost_bps=COST_BPS_ROUND_TRIP,
                           rebal_dates=None, initial=1.0):
    """Hold CONSTANT SHARES between rebalances; let the weights drift; pay for the trade.

    Holding constant shares is exactly "let each sleeve's dollar value compound at that
    fund's own return and touch nothing" -- value_i(t)/value_i(t-1) = 1 + r_i(t) whether you
    track shares or dollars. So the weights drift with relative performance, which is the
    single thing the daily-rebalanced construction in the prior battery threw away.

    On a rebalance date, at that day's close: reset to target and charge one-way turnover
    0.5*sum|new - old| at cost_bps/1e4, the identical rule run_policy() applies to the
    policy. The cost lands inside that day's return, so it shows up in the Sharpe.

    Returns dict(equity, returns, weights, turnover, n_rebalances, total_turnover,
                 total_cost, rebal_dates).
    """
    assets = list(targets.keys())
    w_sum = float(sum(targets.values()))
    if abs(w_sum - 1.0) > 1e-9:
        raise ValueError("targets must sum to 1.0, got %r" % w_sum)

    r = pd.DataFrame(returns_df)[assets].astype(float).fillna(0.0)
    idx = r.index
    if len(idx) == 0:
        raise ValueError("empty return panel")
    if rebal_dates is None:
        rebal_dates = year_end_rebalance_dates(idx)
    rebset = set(pd.DatetimeIndex(rebal_dates))
    cost_rate = float(cost_bps) / 1e4

    values = {a: targets[a] * initial for a in assets}
    eq = np.empty(len(idx), dtype=float)
    wt = np.empty((len(idx), len(assets)), dtype=float)
    turn = np.zeros(len(idx), dtype=float)
    eq[0] = float(sum(values.values()))
    wt[0] = [values[a] / eq[0] for a in assets]

    r_v = r.to_numpy()
    n_rebal = 0
    total_cost = 0.0
    for i in range(1, len(idx)):
        # 1) constant shares: every sleeve just compounds. Nothing is traded.
        for j, a in enumerate(assets):
            values[a] *= (1.0 + r_v[i, j])
        total = float(sum(values.values()))
        # 2) the annual rebalance, at the close of the last trading day of the year
        if idx[i] in rebset and total > 0:
            new = {a: targets[a] * total for a in assets}
            traded = 0.5 * sum(abs(new[a] - values[a]) for a in assets)
            cost = traded * cost_rate
            scale = (total - cost) / total
            values = {a: new[a] * scale for a in assets}
            turn[i] = traded / total
            total = float(sum(values.values()))
            total_cost += cost
            n_rebal += 1
        eq[i] = total
        wt[i] = [values[a] / total if total > 0 else 0.0 for a in assets]

    equity = pd.Series(eq, index=idx, name="equity")
    return {
        "equity": equity,
        # pct_change leaves the first bar NaN, which is what the policy series does too.
        "returns": equity.pct_change(),
        "weights": pd.DataFrame(wt, index=idx, columns=assets),
        "turnover": pd.Series(turn, index=idx),
        "n_rebalances": int(n_rebal),
        "total_turnover": float(turn.sum()),
        "total_cost": float(total_cost),
        "rebal_dates": [pd.Timestamp(d) for d in sorted(rebset)],
    }


def build_slate(returns_df, cost_bps=COST_BPS_ROUND_TRIP, slate=None, rebal_dates=None):
    """Every declared mix, run the tradable way. Returns (returns_df, per_mix_diagnostics)."""
    slate = SLATE if slate is None else slate
    if rebal_dates is None:
        rebal_dates = year_end_rebalance_dates(returns_df.index)
    cols, diag = {}, {}
    for name, targets in slate:
        res = run_constant_share_mix(returns_df, targets, cost_bps=cost_bps,
                                     rebal_dates=rebal_dates)
        cols[name] = res["returns"]
        w = res["weights"]
        first = list(targets.keys())[0]
        diag[name] = {
            "targets": dict(targets),
            "n_assets": len(targets),
            "n_rebalances": res["n_rebalances"],
            "total_turnover": res["total_turnover"],
            "total_cost_frac_of_initial": res["total_cost"],
            "max_weight_drift_from_target": float((w[first] - targets[first]).abs().max()),
        }
    return pd.DataFrame(cols, index=returns_df.index), diag


# --------------------------------------------------------------------------------------
# data + alignment
# --------------------------------------------------------------------------------------
def load_policy_returns(path=POLICY_RETURNS_CSV, column=POLICY_NAME):
    """The SPENT registration's series, read as it stands. Never regenerated."""
    if not os.path.exists(path):
        raise SystemExit("ABORT: policy return series not found at %s" % path)
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    if column not in df.columns:
        raise SystemExit("ABORT: column %r not in %s (have %s)"
                         % (column, path, ", ".join(df.columns)))
    return df[column].astype(float).dropna().rename(POLICY_NAME)


def load_cash_rate(index, mode=RF_MODE, dl_start=DL_START, window_end=WINDOW_END,
                   irx_csv=None):
    """A PER-PERIOD risk-free series on `index`, or a flat zero if mode says so.

    ^IRX is the 13-week T-bill discount rate quoted as an annualised PERCENT.
    swing_lib.daily_cash_rate is the repo's one conversion to a daily rate (and clamps the
    handful of negative prints in 2015 and 2020, because no sweep account ever paid a
    negative rate). Using it here rather than a fresh formula is what makes this lab's
    excess-of-cash Sharpe reconcile with bucket_policy_2026_08's to the fourth decimal.

    Forward-filled onto the return index: ^IRX has occasional missing prints and a gap is
    not a zero-rate day.
    """
    idx = pd.DatetimeIndex(index)
    if mode == RF_MODE_ZERO:
        return pd.Series(0.0, index=idx, name="cash")
    if mode != RF_MODE_CASH:
        raise ValueError("rf mode must be %r or %r, got %r"
                         % (RF_MODE_CASH, RF_MODE_ZERO, mode))
    import swing_lib
    if irx_csv:
        raw = pd.read_csv(irx_csv, parse_dates=[0], index_col=0).iloc[:, 0].astype(float)
    else:
        import yfinance as yf
        end = str((pd.Timestamp(window_end) + pd.Timedelta(days=1)).date())
        print("downloading %s %s -> %s ..." % (IRX_TICKER, dl_start, window_end))
        dl = yf.download(IRX_TICKER, start=dl_start, end=end, auto_adjust=False,
                         progress=False)
        if dl is None or dl.empty:
            raise SystemExit("ABORT: %s download returned nothing. The risk-free rate is "
                             "part of the definition of Sharpe -- it is not defaulted to "
                             "zero behind your back." % IRX_TICKER)
        raw = dl["Close"]
        if isinstance(raw, pd.DataFrame):
            raw = raw.iloc[:, 0]
        raw = raw.astype(float)
    cash = raw.reindex(raw.index.union(idx)).ffill().reindex(idx)
    cash = cash.apply(swing_lib.daily_cash_rate).astype(float)
    if cash.isna().any():
        raise SystemExit("ABORT: %d bars have no cash rate (first %s). Backfilling those "
                         "with zero would flatter every low-vol mix in the slate."
                         % (int(cash.isna().sum()),
                            cash.index[cash.isna()][0].date()))
    return cash.rename("cash")


def load_prices(tickers=None, dl_start=DL_START, window_end=WINDOW_END, prices_csv=None):
    if prices_csv:
        px = pd.read_csv(prices_csv, parse_dates=["Date"], index_col="Date")
        return px[tickers or SLATE_TICKERS].astype(float)
    import yfinance as yf
    tickers = SLATE_TICKERS if tickers is None else tickers
    end = str((pd.Timestamp(window_end) + pd.Timedelta(days=1)).date())
    print("downloading %s %s -> %s ..." % (",".join(tickers), dl_start, window_end))
    raw = yf.download(tickers, start=dl_start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    if raw is None or raw.empty:
        raise SystemExit("ABORT: price download returned nothing.")
    return raw["Close"][tickers].astype(float)


def assert_alignment(policy, panel):
    """Same days, same count, or the Sharpes are not comparable.

    A missing bar on one side does not raise anywhere downstream -- stats_lib intersects
    indexes silently and reports a Sharpe over whatever survived. So the check has to be
    here, and it has to abort.
    """
    p_idx, s_idx = pd.DatetimeIndex(policy.index), pd.DatetimeIndex(panel.index)
    if len(p_idx) != len(s_idx):
        raise SystemExit("ABORT -- ALIGNMENT: policy has %d bars, the slate has %d."
                         % (len(p_idx), len(s_idx)))
    if not p_idx.equals(s_idx):
        diff = p_idx.symmetric_difference(s_idx)
        raise SystemExit("ABORT -- ALIGNMENT: %d dates differ, first %s"
                         % (len(diff), diff[0].date() if len(diff) else "?"))
    bad = [c for c in panel.columns if int(panel[c].notna().sum()) != len(p_idx)]
    if bad:
        raise SystemExit("ABORT -- ALIGNMENT: NaNs inside the aligned window for %s"
                         % ", ".join(bad))
    print("alignment OK: policy and all %d simple mixes on the same %d bars, %s -> %s"
          % (panel.shape[1], len(p_idx), p_idx[0].date(), p_idx[-1].date()))
    return True


def assert_registration(path=PREREG_PATH):
    """The committed registration is the spec. Read, never written."""
    if not os.path.exists(path):
        raise SystemExit("ABORT: no committed registration at %s" % path)
    with open(path, "r", encoding="utf-8") as fh:
        reg = json.load(fh)
    blob = json.dumps(reg)
    for stamp in (WINDOW_START, WINDOW_END):
        if stamp not in blob:
            raise SystemExit("ABORT -- WINDOW MISMATCH: running %s to %s, the committed "
                             "registration names a different window."
                             % (WINDOW_START, WINDOW_END))
    names = [c[0] for c in reg.get("criteria", [])]
    want = ["policy_excluded_from_mcs", "spa_p_simple_vs_policy",
            "best_simple_also_beats_policy_on_maxdd"]
    missing = [w for w in want if w not in names]
    if missing:
        raise SystemExit("ABORT: registration does not name %s" % ", ".join(missing))
    if int(reg.get("n_trials", 0)) != len(SLATE):
        raise SystemExit("ABORT: registration declares n_trials=%r but the slate holds %d."
                         % (reg.get("n_trials"), len(SLATE)))
    print("registration OK: %s, window %s -> %s, n_trials=%d, criteria %s"
          % (os.path.basename(path), WINDOW_START, WINDOW_END, len(SLATE),
             ", ".join(names)))
    return reg


# --------------------------------------------------------------------------------------
# the three registered metrics
# --------------------------------------------------------------------------------------
def assert_sharpe_loss_identity(panel, risk_free=0.0, tol=1e-10):
    """The Sharpe-basis loss must REPRODUCE the Sharpe, or the criterion is still wrong.

    mean(-loss_i) * sqrt(252) has to equal stats_lib.sharpe(series_i, risk_free) exactly.
    If it does not, the MCS/SPA are ranking by something that is merely correlated with
    Sharpe, which is how the mean-return substitution got in unnoticed the first time.
    Checked at run time, on the real panel, not only in the test suite.
    """
    losses = stats_lib.sharpe_losses(panel, risk_free=risk_free)
    worst = 0.0
    for c in panel.columns:
        lhs = float((-losses[c]).mean() * np.sqrt(TRADING_DAYS))
        rhs = float(stats_lib.sharpe(panel[c].dropna(), risk_free=risk_free))
        worst = max(worst, abs(lhs - rhs))
    if worst > tol:
        raise SystemExit("ABORT -- CRITERION: the Sharpe-basis loss does not reproduce the "
                         "Sharpe (max abs diff %.3e > %.0e)." % (worst, tol))
    print("criterion OK: Sharpe-basis loss reproduces every annualised Sharpe to %.1e"
          % max(worst, 1e-18))
    return float(worst)


def policy_excluded_from_mcs(policy, simple_panel, size=MCS_SIZE, reps=BOOT_REPS,
                             block_size=BLOCK_SIZE, seed=SEED, criterion=CRITERION,
                             risk_free=0.0, seed_sweep=SEED_SWEEP):
    """90% MCS over {policy + the 8} ON SHARPE. True when "policy" is NOT a survivor.

    THE CRITERION IS THE LOSS FUNCTION. arch's MCS eliminates by expected loss, so passing
    loss = -return builds the set on MEAN RETURN. The registration says "on Sharpe", and on
    this window the two invert -- the highest-Sharpe mix is the lowest-CAGR series in the
    pool -- so the substitution is sign-reversing, not cosmetic. criterion="sharpe" routes
    through stats_lib.sharpe_losses, which scales each series by its own sd so that a
    mean-loss comparison IS a Sharpe comparison.

    THE BINARY IS A MONTE CARLO ESTIMATE. `excluded` is "p < size", p comes from a block
    bootstrap, and near the bar the answer moves with the seed. So this returns a stability
    block alongside the verdict: the same MCS at every seed in `seed_sweep`, the MC standard
    error, and whether the binary was unanimous. A non-unanimous binary is not a result and
    the run says so out loud instead of quoting whichever seed it happened to hold.

    Returns (excluded, mcs, stability).
    """
    df = pd.concat([policy.rename(POLICY_NAME), simple_panel], axis=1).dropna()
    def _one(sd):
        return stats_lib.model_confidence_set(df, size=size, reps=reps, block_size=block_size,
                                              seed=sd, criterion=criterion,
                                              risk_free=risk_free)
    mcs = _one(seed)
    excluded = POLICY_NAME not in mcs["included"]
    sweep = {}
    for sd in seed_sweep:
        m = mcs if sd == seed else _one(sd)
        sweep[int(sd)] = {"policy_p": float(m["pvalues"][POLICY_NAME]),
                          "excluded": bool(POLICY_NAME not in m["included"]),
                          "included": m["included"]}
    verdicts = {v["excluded"] for v in sweep.values()}
    ps = [v["policy_p"] for v in sweep.values()]
    stability = {
        "graded_seed": int(seed),
        "reps": int(reps),
        "criterion": criterion,
        "policy_p": float(mcs["pvalues"][POLICY_NAME]),
        "mc_stderr_at_reps": float(stats_lib.mc_stderr(mcs["pvalues"][POLICY_NAME], reps)),
        "distance_to_bar_in_mc_sigmas": (
            float(abs(mcs["pvalues"][POLICY_NAME] - size)
                  / stats_lib.mc_stderr(mcs["pvalues"][POLICY_NAME], reps))
            if stats_lib.mc_stderr(mcs["pvalues"][POLICY_NAME], reps) > 0 else float("inf")),
        "seed_sweep": sweep,
        "policy_p_min": float(min(ps)), "policy_p_max": float(max(ps)),
        "binary_unanimous_across_seeds": bool(len(verdicts) == 1),
    }
    return bool(excluded), mcs, stability


def spa_simple_vs_policy(policy, simple_panel, reps=BOOT_REPS, block_size=BLOCK_SIZE,
                         seed=SEED, criterion=CRITERION, risk_free=0.0):
    """Hansen SPA with the POLICY as BENCHMARK and the 8 simple mixes as CANDIDATES.

    H0: no simple mix beats the policy once the search over all eight is priced.
    Small p => at least one simple mix survives the multiple-testing correction.

    Orientation is silent when wrong: swapping benchmark and candidates asks "does the
    policy beat the simple mixes", gets a perfectly well-formed p-value, and answers the
    opposite question. stats_lib.spa_test(benchmark_returns, candidate_returns) -- benchmark
    FIRST. test_spa_orientation_is_not_backwards pins it on a synthetic case where the
    answer is known.

    The CRITERION is the second silent way to answer the wrong question, and it bit this
    lab: at criterion="mean" the test asks about mean return, in which the Sharpe-winning
    bond-heavy mix is the WORST of the nine series, so its 0.17 of Sharpe advantage
    contributes nothing toward rejecting. The registration's dominance clause is about
    Sharpe, so the graded run is criterion="sharpe"; the mean-return p is still computed and
    reported beside it.
    """
    return stats_lib.spa_test(policy, simple_panel, reps=reps, block_size=block_size,
                              seed=seed, criterion=criterion, risk_free=risk_free)


def pick_best_simple(simple_panel, risk_free=0.0):
    """Highest Sharpe of the eight, on the SAME rf basis the criteria use.

    Ties broken by slate order, which is declared. The rf is load-bearing for the IDENTITY
    of the winner, not only for its score: at rf=0 it is vti_bnd_40_60, at a flat 2.5% it is
    vti_bnd_50_50 and at 3.5% it is spy_100. At the realised ^IRX rate (~1.46%/yr) it is
    still vti_bnd_40_60, so on this window the pick survives -- but it survives as a checked
    fact, not as a property of excess-of-zero.
    """
    order = [n for n, _ in SLATE if n in simple_panel.columns]
    sharpes = {c: float(stats_lib.sharpe(simple_panel[c].dropna(), risk_free=risk_free))
               for c in order}
    best = max(order, key=lambda c: sharpes[c])
    return best, sharpes


def maxdd_gap_uncertainty(policy, simple_panel, risk_free=0.0, reps=2000,
                          block_sizes=(10, 252), seed=SEED):
    """A bootstrap interval and a selection price for the maxdd criterion.

    THE REGISTERED CRITERION IS A POINT COMPARISON and stays one -- redefining a graded
    binary after seeing it is the goalpost move pre-registration exists to stop. What was
    missing is that the point comparison stood next to two bootstrapped p-values with no
    interval of its own, which reads as though all three carried uncertainty. Max drawdown
    is the least stable statistic in the block: an order statistic of ONE realised path,
    here driven almost entirely by 2008-09, and mechanically implied by vol.

    The statistic resampled is abs(policy maxdd) - abs(best-simple maxdd), and THE SHARPE
    PICK IS REDONE INSIDE EVERY REPLICATE, so the interval prices the 8-way search that
    chose the challenger -- the "price on the search" the registration's notes make the
    whole rationale of this lab, and the one criterion that was reporting TRUE without it.

    Run at two block lengths on purpose. A drawdown is a PATH statistic: 10-day blocks
    cannot reassemble a 14-month decline, so the short-block distribution is biased toward
    zero and its interval is not to be read as the honest one on its own.
    """
    names = [n for n, _ in SLATE if n in simple_panel.columns]
    df = pd.concat([simple_panel[names], policy.rename(POLICY_NAME)], axis=1).dropna()
    ex = df.apply(lambda c: stats_lib.excess(c, risk_free))
    raw_a, ex_a = df.to_numpy(dtype=float), ex.to_numpy(dtype=float)
    k = len(names)
    joint = np.concatenate([raw_a, ex_a], axis=1)     # resample both halves on the same rows

    def _dd(col):
        v = np.concatenate([[1.0], np.cumprod(1.0 + np.nan_to_num(col))])
        return float((v / np.maximum.accumulate(v) - 1.0).min())

    def _gap(a):
        raw, exx = a[:, :k + 1], a[:, k + 1:]
        sd = exx[:, :k].std(0, ddof=1)
        sh = np.where(sd > 0, exx[:, :k].mean(0) / np.where(sd > 0, sd, 1.0), -np.inf)
        b = int(np.argmax(sh))
        return abs(_dd(raw[:, k])) - abs(_dd(raw[:, b]))

    out = {"statistic": "abs(policy maxdd) - abs(maxdd of the Sharpe-selected simple mix)",
           "selection_redone_inside_each_replicate": True,
           "by_block_size": {}}
    for bsz in block_sizes:
        r = stats_lib.block_bootstrap_stat(_gap, joint, reps=reps, block_size=bsz, seed=seed)
        out["by_block_size"][str(bsz)] = r
        out["point"] = r["point"]
    return out


# --------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------
def run(cost_bps=COST_BPS_ROUND_TRIP, prices_csv=None, reps=BOOT_REPS,
        rf_mode=RF_MODE, irx_csv=None, criterion=CRITERION):
    assert_registration()
    policy = load_policy_returns()
    px = load_prices(prices_csv=prices_csv)
    rets = px.pct_change()

    # Build on the FULL price index so the year-end rebalances of every calendar year land
    # on real trading days, then cut to the policy's exact days.
    in_window = rets.loc[(rets.index >= pd.Timestamp(WINDOW_START))
                         & (rets.index <= pd.Timestamp(WINDOW_END))]
    missing = pd.DatetimeIndex(policy.index).difference(in_window.index)
    if len(missing):
        raise SystemExit("ABORT -- ALIGNMENT: %d policy dates have no price bar, first %s"
                         % (len(missing), missing[0].date()))
    rebal = year_end_rebalance_dates(in_window.index)
    panel_full, diag = build_slate(in_window, cost_bps=cost_bps, rebal_dates=rebal)

    panel = panel_full.reindex(policy.index)
    assert_alignment(policy, panel)

    cash = load_cash_rate(policy.index, mode=rf_mode, irx_csv=irx_csv)
    rf_ann_realised = float(cash.mean() * TRADING_DAYS)
    print("risk-free: mode=%s, realised %.4f%%/yr over the window (min %.3f%%, max %.3f%%)"
          % (rf_mode, rf_ann_realised * 100, cash.min() * TRADING_DAYS * 100,
             cash.max() * TRADING_DAYS * 100))

    full = pd.concat([policy.rename(POLICY_NAME), panel], axis=1).dropna()
    assert_sharpe_loss_identity(full, risk_free=cash)

    m_pol = series_metrics(policy, risk_free=cash)
    m_simple = {c: series_metrics(panel[c], risk_free=cash) for c in panel.columns}

    excluded, mcs, mcs_stability = policy_excluded_from_mcs(
        policy, panel, reps=reps, criterion=criterion, risk_free=cash)
    spa = spa_simple_vs_policy(policy, panel, reps=reps, criterion=criterion,
                               risk_free=cash)
    best, sharpes = pick_best_simple(panel, risk_free=cash)
    dd_win = beats_on_maxdd(m_simple[best]["maxdd"], m_pol["maxdd"])
    dd_unc = maxdd_gap_uncertainty(policy, panel, risk_free=cash, reps=2000)

    # ---- what the SHIPPED construction returned, kept so the change is auditable ----
    mcs_mean = stats_lib.model_confidence_set(full, size=MCS_SIZE, reps=reps,
                                              block_size=BLOCK_SIZE, seed=SEED,
                                              criterion="mean")
    spa_mean = stats_lib.spa_test(policy, panel, reps=reps, block_size=BLOCK_SIZE,
                                  seed=SEED, criterion="mean")
    best_rf0, sharpes_rf0 = pick_best_simple(panel)

    # ---- rf sensitivity: the verdict's dependence on a number the registration omits ----
    rf_grid = []
    for rf in RF_FLAT_GRID:
        b, sh = pick_best_simple(panel, risk_free=rf)
        m = stats_lib.model_confidence_set(full, size=MCS_SIZE, reps=reps,
                                           block_size=BLOCK_SIZE, seed=SEED,
                                           criterion=criterion, risk_free=rf)
        s = stats_lib.spa_test(policy, panel, reps=reps, block_size=BLOCK_SIZE, seed=SEED,
                               criterion=criterion, risk_free=rf)
        pol_s = float(stats_lib.sharpe(policy, risk_free=rf))
        rf_grid.append({
            "rf_ann_flat": float(rf), "best_simple_name": b,
            "best_simple_sharpe": float(sh[b]), "policy_sharpe": pol_s,
            "sharpe_edge": float(sh[b] - pol_s),
            "mcs_policy_p": float(m["pvalues"][POLICY_NAME]),
            "policy_excluded_from_mcs": 0.0 if POLICY_NAME in m["included"] else 1.0,
            "spa_p": float(s["consistent"]),
        })

    metrics = {
        "name": "simple_vs_policy_2026_08",
        "window_start": WINDOW_START,
        "window_end": WINDOW_END,
        "n_days": int(len(policy)),
        "cost_bps_round_trip": float(cost_bps),
        "rebalance_rule": "last trading day of each calendar year, back to target",
        "n_rebalance_dates": len(rebal),
        "rebalance_dates": [str(d.date()) for d in rebal],
        "construction": ("constant shares between rebalances -- weights DRIFT; NOT the "
                         "daily-rebalanced costless 0.60*VTI+0.40*BND of bucket_policy_lab.py:592"),
        "policy_source": "reports/bucket_policy_2026_08_returns.csv column 'policy' (reused, not re-run)",
        "n_trials": len(SLATE),
        "criterion": criterion,
        "rf_mode": rf_mode,
        "rf_source": ("contemporaneous ^IRX via swing_lib.daily_cash_rate -- the same "
                      "construction bucket_policy_lab used for policy_sharpe_excess_cash"
                      if rf_mode == RF_MODE_CASH else "flat zero"),
        "rf_ann_realised": rf_ann_realised,
        # ---- the three registered metrics ----
        "policy_excluded_from_mcs": 1.0 if excluded else 0.0,
        "spa_p_simple_vs_policy": float(spa["consistent"]),
        "best_simple_also_beats_policy_on_maxdd": 1.0 if dd_win else 0.0,
        # ---- what those are made of ----
        "policy_sharpe": m_pol["sharpe"],
        "policy_sharpe_rf0": m_pol["sharpe_rf0"],
        "policy_maxdd": m_pol["maxdd"],
        "policy_cagr": m_pol["cagr"],
        "policy_vol_ann": m_pol["vol_ann"],
        "best_simple_name": best,
        "best_simple_sharpe": m_simple[best]["sharpe"],
        "best_simple_sharpe_rf0": m_simple[best]["sharpe_rf0"],
        "best_simple_maxdd": m_simple[best]["maxdd"],
        "best_simple_name_rf0": best_rf0,
        "best_simple_sharpe_rf0_basis": float(sharpes_rf0[best_rf0]),
        "sharpe_edge_best_minus_policy": float(m_simple[best]["sharpe"] - m_pol["sharpe"]),
        "sharpe_edge_best_minus_policy_rf0": float(sharpes_rf0[best_rf0]
                                                   - m_pol["sharpe_rf0"]),
        "maxdd_comparison": ("abs(best_simple) < abs(policy) -> best_simple is SHALLOWER: "
                             "%.4f vs %.4f" % (abs(m_simple[best]["maxdd"]),
                                               abs(m_pol["maxdd"]))),
        "maxdd_gap_uncertainty": dd_unc,
        "maxdd_criterion_note": (
            "The registered criterion is a POINT comparison of two single-path max "
            "drawdowns and it is graded as one -- redefining it after the fact would be "
            "the goalpost move the registration exists to stop. It was however the only "
            "one of the three metrics reported with no uncertainty and no price on the "
            "8-way search that chose the challenger, standing beside two bootstrapped "
            "p-values as though it carried the same weight. maxdd_gap_uncertainty adds "
            "both: a stationary-bootstrap distribution of abs(policy maxdd) - "
            "abs(challenger maxdd) with the SHARPE PICK REDONE INSIDE EVERY REPLICATE. "
            "Read prob_le_zero as the share of resampled histories in which the "
            "search-selected mix does NOT draw down less than the policy. Two block "
            "lengths are reported because a drawdown is a path statistic and 10-day "
            "blocks cannot reassemble a 14-month 2008-style decline."),
        "mcs_size_alpha": MCS_SIZE,
        "mcs_confidence": 1.0 - MCS_SIZE,
        "mcs_included": mcs["included"],
        "mcs_excluded": mcs["excluded"],
        "mcs_pvalues": mcs["pvalues"],
        "mcs_stability": mcs_stability,
        "mcs_criterion_note": (
            "The MCS and the SPA are now built ON SHARPE, which is what the registration's "
            "hypothesis says, via stats_lib.sharpe_losses: each series' excess return is "
            "divided by its own sd, so mean(-loss)*sqrt(252) IS the annualised Sharpe "
            "(checked on this panel at run time by assert_sharpe_loss_identity). The "
            "previously shipped run passed loss = -return and therefore graded MEAN "
            "RETURN. That was not a near-miss: on this window the highest-Sharpe mix "
            "(vti_bnd_40_60) is the LOWEST-CAGR series of the nine, so a mean-return test "
            "cannot see the effect the registration is about. The mean-return numbers are "
            "kept below under 'mean_return_basis', where mcs_included and cagr_rank are "
            "COMPUTED, not asserted -- compare them rather than trusting any prose. The "
            "artifact's previous claim, 'the survivors are the four highest-CAGR series', "
            "was FALSE of the run that shipped it (reps=1000, seed=42: survivors policy, "
            "rsp_100, spy_100, vti_bnd_100_00; four highest CAGR spy_100, vti_bnd_100_00, "
            "rsp_100, vti_bnd_80_20). vti_bnd_80_20 out-earned the policy on CAGR and was "
            "eliminated anyway, so that MCS was never a return ranking -- MCS eliminates "
            "on the DISTRIBUTION of loss differentials, and a series can out-earn a "
            "survivor and still be thrown out. Its companion claim, that every excluded "
            "series had a higher Sharpe than the policy, WAS true. Separately, that "
            "reps=1000 mean-return run was not converged: at reps=20000 the same "
            "mean-return MCS puts the policy's p at ~0.096 and EXCLUDES it, so the "
            "shipped 'false' was on the wrong side of its own limit."),
        "mean_return_basis": {
            "why": ("what the shipped construction computed: loss = -return, i.e. a test "
                    "of MEAN RETURN, reported so the criterion change is auditable rather "
                    "than silent"),
            "criterion": "mean",
            "mcs_included": mcs_mean["included"],
            "mcs_excluded": mcs_mean["excluded"],
            "mcs_pvalues": mcs_mean["pvalues"],
            "policy_excluded_from_mcs": 0.0 if POLICY_NAME in mcs_mean["included"] else 1.0,
            "spa_p": float(spa_mean["consistent"]),
            "cagr_rank": [c for c, _ in sorted(
                {**{POLICY_NAME: m_pol["cagr"]},
                 **{k: v["cagr"] for k, v in m_simple.items()}}.items(),
                key=lambda kv: -kv[1])],
        },
        "rf_sensitivity": {
            "why": ("the risk-free rate is part of the definition of Sharpe and the "
                    "registration names none. This grid shows what it decides. Both "
                    "statistical criteria PASS at rf=0 and FAIL at every rate at or above "
                    "roughly 1%/yr, and the IDENTITY of the best simple mix changes above "
                    "~2%/yr. The graded row is the realised ^IRX series, not any row here."),
            "graded_rf": "realised ^IRX (%.4f%%/yr average)" % (rf_ann_realised * 100),
            "flat_grid": rf_grid,
        },
        "spa_benchmark": POLICY_NAME,
        "spa_candidates": list(panel.columns),
        "spa_pvalues": spa["pvalues"],
        "spa_verdict": spa["verdict"],
        "spa_n_obs": spa["n_obs"],
        "simple_metrics": m_simple,
        "simple_diagnostics": diag,
        "boot": {"reps": reps, "block_size": BLOCK_SIZE, "seed": SEED,
                 "mc_stderr_on_mcs_policy_p": mcs_stability["mc_stderr_at_reps"],
                 "why_not_1000": ("at reps=1000 the MC standard error on a p near the 0.10 "
                                  "bar is ~0.010, so the graded binary was decided by "
                                  "simulation noise from an unregistered seed")},
        "registered_criteria": [["policy_excluded_from_mcs", "==", 1.0],
                                ["spa_p_simple_vs_policy", "<", 0.05],
                                ["best_simple_also_beats_policy_on_maxdd", "==", 1.0]],
        "graded_by": "the controller -- this lab does NOT call prereg.grade()",
    }
    # Reported, not graded: the prior battery's untradable 60/40, read from the same CSV.
    try:
        flat = pd.read_csv(POLICY_RETURNS_CSV, parse_dates=["Date"],
                           index_col="Date")["vti_bnd_6040"].reindex(policy.index).dropna()
        mf = series_metrics(flat, risk_free=cash)
        metrics["flattered_daily_6040"] = {
            "source": "reports/bucket_policy_2026_08_returns.csv column 'vti_bnd_6040'",
            "construction": "0.60*VTI + 0.40*BND daily, zero cost -- untradable",
            "sharpe": mf["sharpe"], "maxdd": mf["maxdd"], "cagr": mf["cagr"],
            "tradable_sharpe": m_simple["vti_bnd_60_40"]["sharpe"],
            "tradable_maxdd": m_simple["vti_bnd_60_40"]["maxdd"],
            "tradable_cagr": m_simple["vti_bnd_60_40"]["cagr"],
            "sharpe_gap_tradable_minus_flattered":
                m_simple["vti_bnd_60_40"]["sharpe"] - mf["sharpe"],
            "total_cost_bps": diag["vti_bnd_60_40"]["total_cost_frac_of_initial"] * 1e4,
            "note": ("The registration assumed the daily costless build FLATTERED 60/40. On "
                     "2007-06 to 2026-08 it did the opposite: the tradable annual-rebalance "
                     "build scores a HIGHER Sharpe and a SHALLOWER drawdown. Letting the mix "
                     "drift equity-heavy through the bull run outweighed the daily "
                     "rebalancing premium, and 5bp on 19 rebalances is near-zero drag."),
        }
    except Exception as exc:                       # reporting only -- never fails the run
        metrics["flattered_daily_6040"] = {"error": str(exc)}

    out = pd.concat([policy.rename(POLICY_NAME), panel], axis=1)
    out.index.name = "Date"
    return metrics, out


def report(m):
    L = []
    L.append("simple_vs_policy_2026_08 -- eight tradable simple mixes vs the five-bucket policy")
    L.append("window %s -> %s, %d bars, %.1fbp round-trip on annual rebalance turnover"
             % (m["window_start"], m["window_end"], m["n_days"], m["cost_bps_round_trip"]))
    L.append("construction: CONSTANT SHARES between rebalances, %d year-end rebalances"
             % m["n_rebalance_dates"])
    L.append("criterion: MCS and SPA on %s; Sharpe is EXCESS OF %s (%.4f%%/yr realised)"
             % (m["criterion"].upper(), m["rf_source"], m["rf_ann_realised"] * 100))
    L.append("")
    L.append("  %-16s %8s %8s %8s %9s %9s %8s %10s" %
             ("series", "sharpe", "shrp_rf0", "cagr", "maxdd", "vol", "rebals", "turnover"))
    L.append("  %-16s %8.4f %8.4f %7.2f%% %8.2f%% %8.2f%% %8s %10s"
             % ("policy", m["policy_sharpe"], m["policy_sharpe_rf0"], m["policy_cagr"] * 100,
                m["policy_maxdd"] * 100, m["policy_vol_ann"] * 100, "-", "-"))
    for name, _t in SLATE:
        s, d = m["simple_metrics"][name], m["simple_diagnostics"][name]
        L.append("  %-16s %8.4f %8.4f %7.2f%% %8.2f%% %8.2f%% %8d %10.4f"
                 % (name, s["sharpe"], s["sharpe_rf0"], s["cagr"] * 100, s["maxdd"] * 100,
                    s["vol_ann"] * 100, d["n_rebalances"], d["total_turnover"]))
    L.append("")
    L.append("REGISTERED METRICS (this lab does not grade them)")
    L.append("  policy_excluded_from_mcs                %s   (bar == 1; %d%% MCS)"
             % (int(m["policy_excluded_from_mcs"]), int(m["mcs_confidence"] * 100)))
    L.append("      survivors: %s" % ", ".join(m["mcs_included"]))
    L.append("      excluded : %s" % (", ".join(m["mcs_excluded"]) or "(none)"))
    st = m["mcs_stability"]
    L.append("      policy p = %.4f at seed %d, reps %d; MC stderr %.4f (%.1f sigma from "
             "the %.2f bar)" % (st["policy_p"], st["graded_seed"], st["reps"],
                                st["mc_stderr_at_reps"], st["distance_to_bar_in_mc_sigmas"],
                                m["mcs_size_alpha"]))
    L.append("      seed sweep p in [%.4f, %.4f]; binary unanimous across %d seeds: %s"
             % (st["policy_p_min"], st["policy_p_max"], len(st["seed_sweep"]),
                "YES" if st["binary_unanimous_across_seeds"] else "NO -- NOT A RESULT"))
    L.append("  spa_p_simple_vs_policy                  %.4f  (bar < 0.05; benchmark=%s, "
             "%d candidates)" % (m["spa_p_simple_vs_policy"], m["spa_benchmark"],
                                 len(m["spa_candidates"])))
    L.append("      %s" % m["spa_verdict"])
    L.append("  best_simple_also_beats_policy_on_maxdd  %s   (bar == 1)"
             % int(m["best_simple_also_beats_policy_on_maxdd"]))
    L.append("      best simple by Sharpe = %s (%.4f vs policy %.4f, edge %+.4f)"
             % (m["best_simple_name"], m["best_simple_sharpe"], m["policy_sharpe"],
                m["sharpe_edge_best_minus_policy"]))
    L.append("      %s" % m["maxdd_comparison"])
    for bsz, r in sorted(m["maxdd_gap_uncertainty"]["by_block_size"].items(),
                         key=lambda kv: int(kv[0])):
        L.append("      gap %+.4f | block %3s: 95%% [%+.4f, %+.4f], P(gap<=0)=%.3f "
                 "(Sharpe pick redone per replicate)"
                 % (r["point"], bsz, r["lo"], r["hi"], r["prob_le_zero"]))
    L.append("")
    L.append("WHAT THE CRITERION AND THE RISK-FREE RATE DECIDE -- read before quoting any p:")
    mb = m["mean_return_basis"]
    L.append("  same panel on MEAN RETURN (what the previous run graded): "
             "policy_excluded=%d, spa p=%.4f"
             % (int(mb["policy_excluded_from_mcs"]), mb["spa_p"]))
    L.append("  %-9s %-16s %8s %8s %9s %8s" %
             ("rf/yr", "best simple", "edge", "mcs_p", "pol_excl", "spa_p"))
    for g in m["rf_sensitivity"]["flat_grid"]:
        L.append("  %-9s %-16s %+8.4f %8.4f %9d %8.4f"
                 % ("%.2f%%" % (g["rf_ann_flat"] * 100), g["best_simple_name"],
                    g["sharpe_edge"], g["mcs_policy_p"],
                    int(g["policy_excluded_from_mcs"]), g["spa_p"]))
    L.append("  GRADED row is none of these: rf mode %r (%.4f%%/yr realised), criterion %r,"
             % (m["rf_mode"], m["rf_ann_realised"] * 100, m["criterion"]))
    L.append("  giving policy_excluded=%d and spa p=%.4f."
             % (int(m["policy_excluded_from_mcs"]), m["spa_p_simple_vs_policy"]))
    g0 = next((g for g in m["rf_sensitivity"]["flat_grid"] if g["rf_ann_flat"] == 0.0), None)
    if g0 is not None:
        L.append("  at rf=0 the same criterion gives policy_excluded=%d and spa p=%.4f; the "
                 "Sharpe edge" % (int(g0["policy_excluded_from_mcs"]), g0["spa_p"]))
        L.append("  falls from %+.4f at rf=0 to %+.4f at the graded rf. rf=0 is not a "
                 "Sharpe: the" % (g0["sharpe_edge"], m["sharpe_edge_best_minus_policy"]))
        L.append("  omitted cash drag scales with vol, so it hands a free advantage to the")
        L.append("  8%-vol end of a slate that runs out to 21% vol.")
    changed = sorted({g["best_simple_name"] for g in m["rf_sensitivity"]["flat_grid"]})
    if len(changed) > 1:
        L.append("  the IDENTITY of the best simple mix is itself rf-dependent: %s"
                 % ", ".join(changed))
    if "flattered_daily_6040" in m:
        f = m["flattered_daily_6040"]
        L.append("")
        L.append("THE 'FLATTERING' CORRECTION RAN THE OTHER WAY ON THIS WINDOW")
        L.append("  prior battery, daily-rebalanced costless 60/40: sharpe %.4f, maxdd %.2f%%"
                 % (f["sharpe"], f["maxdd"] * 100))
        L.append("  this lab, annual-rebalanced 60/40 at %.0fbp:      sharpe %.4f, maxdd %.2f%%"
                 % (m["cost_bps_round_trip"], f["tradable_sharpe"], f["tradable_maxdd"] * 100))
        L.append("  the tradable build scores HIGHER, not lower. Drifting equity-heavy through")
        L.append("  the bull run beat snapping back daily, and 19 rebalances cost %.1fbp total."
                 % (f["total_cost_bps"]))
    L.append("")
    L.append("CAVEAT the registration fixed in advance: this is CONFIRMATORY on data already")
    L.append("seen -- 60/40 won inside the prior battery. It adds costs and a price on the")
    L.append("search; it cannot add independence. The policy series also carries a known")
    L.append("upward bias (its own validity gate failed), so a simple win understates the")
    L.append("margin and a policy win is not vindication.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-bps", type=float, default=COST_BPS_ROUND_TRIP)
    ap.add_argument("--reps", type=int, default=BOOT_REPS)
    ap.add_argument("--prices-csv", default=None,
                    help="load Close prices from a CSV instead of downloading")
    ap.add_argument("--save-prices", default=None, help="cache the downloaded Close prices")
    ap.add_argument("--irx-csv", default=None,
                    help="load the ^IRX close from a CSV instead of downloading")
    ap.add_argument("--save-irx", default=None, help="cache the downloaded ^IRX close")
    ap.add_argument("--rf-mode", default=RF_MODE, choices=[RF_MODE_CASH, RF_MODE_ZERO],
                    help="risk-free basis for every Sharpe and for the Sharpe-basis "
                         "MCS/SPA. 'zero' is a SENSITIVITY run, not the graded one.")
    ap.add_argument("--criterion", default=CRITERION, choices=list(stats_lib.CRITERIA),
                    help="loss function behind MCS and SPA. 'mean' is a SENSITIVITY run.")
    args = ap.parse_args()

    if args.save_prices:
        px = load_prices(prices_csv=args.prices_csv)
        px.to_csv(args.save_prices, encoding="utf-8")
        print("prices cached to %s" % args.save_prices)
    if args.save_irx:
        import yfinance as yf
        end = str((pd.Timestamp(WINDOW_END) + pd.Timedelta(days=1)).date())
        dl = yf.download(IRX_TICKER, start=DL_START, end=end, auto_adjust=False,
                         progress=False)
        dl["Close"].to_csv(args.save_irx, encoding="utf-8")
        print("^IRX cached to %s" % args.save_irx)

    # EVERY knob that can move a graded metric is in this check, not just cost and reps.
    # rf and criterion each flip two of the three criteria on this window, so a run at a
    # non-default value of either must not be able to land on the registered filename.
    base = (abs(args.cost_bps - COST_BPS_ROUND_TRIP) < 1e-12 and args.reps == BOOT_REPS
            and args.rf_mode == RF_MODE and args.criterion == CRITERION)
    metrics, out = run(cost_bps=args.cost_bps, prices_csv=args.prices_csv, reps=args.reps,
                       rf_mode=args.rf_mode, irx_csv=args.irx_csv,
                       criterion=args.criterion)
    print("")
    print(report(metrics))

    if not base:
        # A sensitivity run must never overwrite the registered artifacts.
        tag = "cost%g_reps%d_rf%s_%s" % (args.cost_bps, args.reps, args.rf_mode,
                                         args.criterion)
        mpath = OUT_METRICS.replace(".json", "_%s.json" % tag)
        rpath = OUT_RETURNS.replace(".csv", "_%s.csv" % tag)
        print("\nSENSITIVITY RUN -- not the registered configuration. Writing %s"
              % os.path.basename(mpath))
    else:
        mpath, rpath = OUT_METRICS, OUT_RETURNS

    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    out.to_csv(rpath, encoding="utf-8")
    print("\nwrote %s" % mpath)
    print("wrote %s" % rpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
