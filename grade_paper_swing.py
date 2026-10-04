#!/usr/bin/env python
"""Grade paper_swing_fidelity_2027r against the bar committed 2026-08-27.

NOT paper_swing_fidelity_2027, which was SUPERSEDED the day it was written --
its bands scored a single 252-day window against 15-year POOLED statistics and
at least 6 of 14 calendar years breach one with CORRECT code. See
reports/prereg/SUPERSEDED_paper_swing_fidelity_2027.md. The superseded JSON
stays byte-identical in git; this grader simply does not target it.

Reads reports/paper_swing_ledger.csv and computes the three registered
quantities over the FIRST 12 MONTHS of forward paper operation:

    vol_ratio_live_to_median_annual  annualised vol / the MEDIAN ANNUAL 10.77%
                                 (NOT the pooled 13.78%: pooled is
                                 variance-weighted and crisis-dominated, and a
                                 grade that reads ONE year must be scored
                                 against what a typical YEAR looks like)
    beta_live_vs_ew              OLS beta of the sleeve on the equal-weight
                                 point-in-time benchmark
    entries_12mo                 entries filled in the window (measured 9.9/yr,
                                 median 10, observed annual range 3 to 14)

It does not recompute the sleeve, re-run the engine, or touch a price. Grading
is a separate act from producing the number, on purpose.

IT REFUSES TO GRADE BEFORE 2027-08-27. The registration says so in its own
notes, and the reason is the most tempting version of goalpost movement there
is: the numbers will be sitting right there, and an early miss read as failure
or an early pass read as success is exactly the move pre-registration exists to
prevent. --diagnostic prints the current values and states in the output that
they are NOT a grade.

IT REFUSES TO GRADE AN INCOMPLETE WINDOW. The registered quantities are defined
"over the first 12 months of forward paper operation" and the bands were sized
for ~252 observations. If the Scheduled Task dies -- the precedent is in
run_paper_swing.cmd:19-20, an 08:00 task refused with 0x800710E0 that "wrote
nothing while the system looked fine" -- the ledger is truncated, and grading it
anyway would breach the entries_12mo floor for a RECORDER OUTAGE, which is
indistinguishable in the output from the sleeve genuinely ceasing to trade. That
is not a grade, it is a missing measurement, and it exits 3 saying so.

IT REFUSES TO GRADE AGAINST AN UNFROZEN BAR, and exits 4 saying so. prereg.grade
raises NotFrozen unless the registration is pushed, because a bar that lives only
on this disk can be amended after the result is known. That refusal is correct
and this file does not override it -- but it arrives as an exception, and a CLI
that answers an ANTICIPATED condition with a traceback teaches its reader that
the tool is broken rather than that the input is. Caught here and reported the
same way the incomplete-window refusal is. Found on 2026-09-01 by running the
suite in a copied directory with no .git, where every registration reads
untracked and this path died mid-run.

WHAT THE BANDS CAN AND CANNOT DETECT -- measured, not assumed. The registered
bands are calibrated on 15-year POOLED statistics but scored on ONE 252-day
window, and the engine's own backtest breaches them at a rate no reader should
have to rediscover. Measured from reports/swing_slate_2026_08_returns.csv
(DC_n100 vs equal_weight, 3,770 bars, 2011-08-25 to 2026-08-24):

    rolling 252d beta       0.148 to 0.886, OUTSIDE [0.10, 0.55] in 29.2% of
                            windows (every breach above 0.55); 4 of the 14 full
                            calendar years breach, and 4 of the 14 independent
                            non-overlapping 252-bar blocks do
    rolling 252d vol ratio  0.537 to 2.202, outside [0.60, 1.60] in 7.0% of
                            windows; p05 0.587, MEDIAN 0.793, p95 1.383

Two consequences the verdict alone does not carry, and which describe_calibration
prints beside every grade. First, a band breach is NOT evidence of a broken
implementation: the byte-identical engine breaches the beta band in almost a
third of its own 252-day windows, and the 252 days ending 2026-08-24 -- the
window immediately before inception -- has a vol ratio of 2.20 and would fail
outright. Second, the registration's stated band-width justification is the
iid-normal standard error and understates this series badly: 1/sqrt(2*251) is
4.46%, while the realised dispersion of the engine's own 252-day vol ratio is
30.0% of its median by standard deviation, or 50.2% by half the p05-p95 range --
6.7x to 11.3x the figure quoted. And the median 252-day ratio is 0.793, not
1.00: the pooled 13.78% is inflated by a handful of crisis windows, so the live
ratio is expected to land near 0.79, only 0.19 above the 0.60 floor rather than
centred in the band.

None of that moves a goalpost. The six registered criteria are scored exactly as
written, by prereg.grade, from the registration file; the calibration block is
CONTEXT printed after the verdict so a FAIL is read as what it is. The bands are
committed and are not editable here -- the correction belongs where it will be
read, next to the number.

Run:  python grade_paper_swing.py               # after the grade date
      python grade_paper_swing.py --diagnostic  # any time, not a grade
"""

import argparse
import datetime as dt
import math
import os
import sys

import pandas as pd

import prereg

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "reports", "paper_swing_ledger.csv")
DRIFT_LOG = os.path.join(HERE, "reports", "paper_swing_drift.csv")
OUT = os.path.join(HERE, "reports", "paper_swing_fidelity_2027r_grade.md")

# The spent slate's saved return matrix -- the SAME artifact the three point
# predictions were measured from. Read only, never regenerated: that
# registration is graded and its outputs are fixed.
SLATE_RETURNS = os.path.join(HERE, "reports", "swing_slate_2026_08_returns.csv")

NAME = "paper_swing_fidelity_2027r"
GRADE_DATE = dt.date(2027, 8, 27)
INCEPTION = dt.date(2026, 8, 25)
WINDOW_MONTHS = 12

# A recorded window this far short of the trading days available in it is not
# "the first 12 months of forward paper operation", it is a partial measurement.
# 0.90 of the business days in the window is ~235 sessions against the ~251 a
# clean year produces, so ordinary holidays and a handful of missed mornings
# pass, and a task that died for a month does not.
MIN_SESSION_FRACTION = 0.90

# Measured from the spent slate's saved matrix over 2011-08-25 to 2026-08-24.
# These are the point predictions the bands are built around; they are NOT
# tunable, and a session that finds itself editing one has already lost the plot.
# MEDIAN ANNUAL figures across the 14 non-overlapping calendar years of the spent
# slate, NOT the 15-year pooled ones. Pooled statistics are variance-weighted, so
# crisis periods dominate them -- pooled vol is 13.78% and pooled beta 0.3238, which
# sits BELOW 12 of the 14 annual betas. A grade that reads ONE year has to be scored
# against what a typical YEAR looks like. Scoring the recalibrated bands against the
# pooled divisor would leave the band right and the divisor wrong, which is a silently
# wrong grade rather than a loud one.
BACKTEST_VOL = 0.1077          # median annual; pooled was 0.1378
BACKTEST_BETA = 0.4368         # median annual; pooled was 0.3238
BACKTEST_ENTRIES_PER_YEAR = 9.9  # measured mean; median 10, annual range 3 to 14

TRADING_DAYS = 252.0


def load_ledger(path=LEDGER):
    if not os.path.exists(path):
        raise SystemExit(
            "no ledger at %s. paper_swing.py has not been run, so there is "
            "nothing to grade." % path)
    d = pd.read_csv(path)
    if not len(d):
        raise SystemExit("ledger %s is empty; nothing to grade." % path)
    d["date"] = pd.to_datetime(d["date"])
    return d.sort_values("date").reset_index(drop=True)


def window_slice(d, inception=INCEPTION, months=WINDOW_MONTHS):
    """The first `months` of forward operation, left-closed and right-open.

    Right-open matters: [inception, inception + 12mo) is 12 months exactly.
    Including the anniversary bar would make it 12 months and a day, and a
    window whose length depends on which end you count is not a window.
    """
    start = pd.Timestamp(inception)
    end = start + pd.DateOffset(months=int(months))
    return d[(d["date"] >= start) & (d["date"] < end)].reset_index(drop=True), start, end


def metrics(win):
    """The three registered quantities. Nothing else -- a fourth number computed
    here would read as a fourth bar."""
    n = len(win)
    if n < 2:
        raise SystemExit(
            "only %d session(s) in the window; volatility and beta need at "
            "least 2 returns." % n)

    ret = win["ret"].astype(float)
    bench = win["bench_ret"].astype(float)

    # Sample standard deviation (ddof=1), annualised by sqrt(252). ddof=1 is
    # the estimator the 13.78% backtest figure was produced with; mixing ddof=0
    # into the numerator of a ratio against it would bias the ratio low by
    # sqrt((n-1)/n) for no reason anyone would later be able to reconstruct.
    vol_live = float(ret.std(ddof=1)) * math.sqrt(TRADING_DAYS)

    # Beta is cov/var, both ddof=1 so the correction cancels exactly.
    var_b = float(bench.var(ddof=1))
    beta = float(ret.cov(bench)) / var_b if var_b > 0 else float("nan")

    entries = int(win["entries_today"].astype(int).sum())

    return {
        "vol_ratio_live_to_median_annual": vol_live / BACKTEST_VOL,
        "beta_live_vs_ew": beta,
        "entries_12mo": float(entries),
    }, {
        "n_sessions": n,
        "vol_live_annualised": vol_live,
        "vol_bench_annualised": float(bench.std(ddof=1)) * math.sqrt(TRADING_DAYS),
        "entries_raw": entries,
        "exits_raw": int(win["exits_today"].astype(int).sum()),
        "equity_first": float(win["equity"].iloc[0]),
        "equity_last": float(win["equity"].iloc[-1]),
    }


def completeness(win, start, end):
    """(n_sessions, expected, fraction) for the graded window.

    `expected` counts business days in [start, end) -- an upper bound, since it
    ignores exchange holidays, which is the right direction for a gate that must
    never fail a complete ledger. No price is touched to compute it: the grader
    does not re-run the engine, and a calendar is not a price.
    """
    expected = int(len(pd.bdate_range(start, end - pd.Timedelta(days=1))))
    n = int(len(win))
    return n, expected, (n / float(expected) if expected else 0.0)


def drift_log_for(ledger_path):
    """The drift log that belongs to `ledger_path` -- its sibling, not the
    production one. paper_swing.update writes it beside whatever ledger it was
    given, so a grade of a copied ledger must read that copy's provenance."""
    return os.path.join(os.path.dirname(os.path.abspath(ledger_path)),
                        os.path.basename(DRIFT_LOG))


SEAM_FIELD = "appended_on_drifted_panel"


def drift_note(win, path=None):
    """How much of the graded window is a splice, read from the drift log.

    paper_swing appends new sessions even when a recorded one has stopped
    reproducing, because refusing would truncate this very window. The cost is
    that `ret` and `bench_ret` inside the window can come from more than one
    engine execution -- so the grade says so, on the artifact, rather than
    leaving it in a scheduled-task log nobody reads.
    """
    path = DRIFT_LOG if path is None else path
    if not os.path.exists(path):
        return ["  ledger provenance: no drift log; every recorded session "
                "reproduced on every run."]
    try:
        d = pd.read_csv(path)
    except Exception as e:                        # a corrupt log is still news
        return ["  ledger provenance: drift log at %s is unreadable (%s)."
                % (path, e)]
    if not len(d):
        return ["  ledger provenance: drift log is empty; no session ever "
                "failed a recompute."]
    d["date"] = pd.to_datetime(d["date"])
    inside = d[d["date"].isin(set(pd.to_datetime(win["date"])))]
    if not len(inside):
        return ["  ledger provenance: %d drift event(s) logged, NONE inside the "
                "graded window." % len(d)]
    # TWO KINDS OF SEAM, AND THEY ARE NOT THE SAME DEFECT. This used to describe
    # every row as "failed to reproduce", which is exactly true of a recompute
    # failure and false of the other kind: 2026-08-31 never failed a recompute,
    # it was APPENDED from a panel whose history this ledger does not contain, so
    # its return is measured against an equity that is not in the equity column.
    # Both are splices and both belong here; describing them identically tells
    # the reader something untrue about half of them.
    seams = inside[inside["field"].astype(str) == SEAM_FIELD]
    fails = inside[inside["field"].astype(str) != SEAM_FIELD]
    out = [
        "  [!] ledger provenance: %d drift event(s) on %d session(s) INSIDE the"
        % (len(inside), inside["date"].nunique()),
        "      graded window, so the returns below are a SPLICE.",
    ]
    if len(fails):
        out += [
            "      %d event(s) on %d session(s) were RECORDED BY ONE ENGINE"
            % (len(fails), fails["date"].nunique()),
            "      EXECUTION AND FAILED TO REPRODUCE under a later one.",
            "      Fields affected: %s"
            % ", ".join(sorted(fails["field"].astype(str).unique())),
        ]
    if len(seams):
        out += [
            "      %d session(s) were APPENDED ON A DRIFTED PANEL: computed from"
            % seams["date"].nunique(),
            "      a history this ledger DOES NOT CONTAIN, so the return on those",
            "      rows is measured against an equity absent from the column above.",
            "      Sessions: %s"
            % ", ".join(sorted(seams["date"].dt.strftime("%Y-%m-%d").unique())),
        ]
    out.append("      Full log: %s" % path)
    return out


def _rolling_reference(path=None, window=252):
    """The engine's OWN realised 252-day distribution, from the spent matrix.

    Returns None when the matrix is absent -- the grade must not depend on an
    optional file. Nothing here is scored; see describe_calibration.
    """
    path = SLATE_RETURNS if path is None else path
    if not os.path.exists(path):
        return None
    try:
        d = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
        r = d["DC_n100"].astype(float)
        b = d["equal_weight"].astype(float)
    except Exception:
        return None
    if len(r) < window + 1:
        return None
    ratio = (r.rolling(window).std(ddof=1) * math.sqrt(TRADING_DAYS)
             / BACKTEST_VOL).dropna()
    beta = (r.rolling(window).cov(b) / b.rolling(window).var(ddof=1)).dropna()
    return {"n": int(len(ratio)),
            "ratio": ratio, "beta": beta,
            "first": r.index[0].date(), "last": r.index[-1].date()}


def _band(name):
    lo = hi = None
    for m, op, t in prereg.load(NAME)["criteria"]:
        if m != name:
            continue
        if op == ">=":
            lo = float(t)
        elif op == "<=":
            hi = float(t)
    return lo, hi


def describe_calibration(res, ref=None):
    """CONTEXT, printed after the verdict and scored by nothing.

    The bands are calibrated on 15-year pooled statistics and scored on one
    252-day window. This block states how often the byte-identical engine
    breaches them on its own backtest, so a FAIL is not read as evidence of a
    broken implementation when it is the most probable outcome of ordinary
    volatility clustering. It changes no criterion and moves no goalpost -- the
    verdict above is prereg.grade's, computed from the committed registration.
    """
    ref = _rolling_reference() if ref is None else ref
    lines = ["", "  CALIBRATION CONTEXT -- NOT A CRITERION, NOTHING HERE IS SCORED."]
    if ref is None:
        lines.append("    The spent slate's return matrix is not present, so the")
        lines.append("    engine's own band-breach rate could not be measured here.")
        lines.append("    See this module's docstring for the figures measured 2026-08-27.")
        return lines
    lines.append("    Reference: the same matrix the point predictions came from,")
    lines.append("    %s to %s, %d rolling %d-day windows."
                 % (ref["first"], ref["last"], ref["n"], 252))
    for metric, series, label in (
            ("vol_ratio_live_to_median_annual", ref["ratio"], "vol ratio"),
            ("beta_live_vs_ew", ref["beta"], "beta")):
        lo, hi = _band(metric)
        s = series
        out = int(((s < lo) | (s > hi)).sum()) if lo is not None and hi is not None else 0
        lines.append("")
        lines.append("    %s   registered band [%.2f, %.2f]" % (label, lo, hi))
        lines.append("      the engine's own windows: min %.3f  p05 %.3f  median %.3f"
                     "  p95 %.3f  max %.3f"
                     % (s.min(), s.quantile(0.05), s.median(), s.quantile(0.95), s.max()))
        lines.append("      OUTSIDE the band in %d of %d windows (%.1f%%) with the"
                     % (out, len(s), 100.0 * out / len(s)))
        lines.append("      implementation the registration was written against.")
        live = res.get(metric)
        if live is not None and live == live:
            pct = 100.0 * float((s <= live).mean())
            lines.append("      the live value %.4f sits at the %.0fth percentile of that"
                         % (live, pct))
            lines.append("      backtest distribution.")
    lines.append("")
    lines.append("    So: a breach is a REASON TO LOOK, not a finding on its own. The")
    lines.append("    registration's own band-width note quotes 1/sqrt(2*251) = 4.46%,")
    lines.append("    the iid-normal volatility SE; the realised dispersion of this")
    lines.append("    series is 6.7x that by standard deviation and 11.3x by half the")
    lines.append("    p05-p95 range, and the median 252-day vol ratio is 0.79, not 1.00.")
    return lines


def describe(res, extra, start, end, today):
    lines = [
        "paper_swing_fidelity_2027r -- forward paper rail, DC_n100",
        "  window:     %s to %s (first %d months, right-open)"
        % (start.date(), end.date(), WINDOW_MONTHS),
        "  sessions:   %d recorded" % extra["n_sessions"],
        "  equity:     $%.2f -> $%.2f" % (extra["equity_first"], extra["equity_last"]),
        "  entries:    %d filled, %d exits" % (extra["entries_raw"], extra["exits_raw"]),
        "",
        "  backtest reference (2011-08-25 to 2026-08-24, the spent slate's matrix):",
        "    annualised vol  %.4f" % BACKTEST_VOL,
        "    beta vs EW PIT  %.4f" % BACKTEST_BETA,
        "    entries         %.1f per year" % BACKTEST_ENTRIES_PER_YEAR,
        "",
        "  live:",
        "    annualised vol  %.4f  (benchmark %.4f)"
        % (extra["vol_live_annualised"], extra["vol_bench_annualised"]),
        "    vol ratio       %.4f" % res["vol_ratio_live_to_median_annual"],
        "    beta vs EW PIT  %.4f" % res["beta_live_vs_ew"],
        "    entries         %d" % int(res["entries_12mo"]),
        "",
        "  read on %s ET" % today.isoformat(),
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="grade the forward paper rail")
    ap.add_argument("--diagnostic", action="store_true",
                    help="print the current values before the grade date; NOT a grade")
    ap.add_argument("--ledger", default=LEDGER)
    ap.add_argument("--today", default=None,
                    help="override today's date (testing only), YYYY-MM-DD")
    ap.add_argument("--out", default=OUT,
                    help="where to write the grade report")
    ap.add_argument("--accept-incomplete", action="store_true",
                    help="grade a short window anyway; the artifact says so")
    a = ap.parse_args(argv)

    today = (dt.date.fromisoformat(a.today) if a.today else dt.date.today())

    # WHAT COUNTS AS A SIMULATION. A date supplied on the command line is one.
    # SO IS A LEDGER SUPPLIED ON THE COMMAND LINE, and leaving that axis
    # unguarded is how the incident below could have recurred with the clock
    # telling the truth: on or after the grade date a single
    # `grade_paper_swing.py --ledger <anything>` used to overwrite the real
    # artifact with a result computed from data that is not the forward record,
    # with no warning and a normal exit code. The ledger is the ONLY input that
    # distinguishes a real grade from a fabricated one, so it is the last one
    # that should have been exempt.
    sim_reasons = []
    if a.today is not None:
        sim_reasons.append("--today was overridden to %s" % today.isoformat())
    if os.path.abspath(a.ledger) != os.path.abspath(LEDGER):
        sim_reasons.append("--ledger points at %s, not the forward record"
                           % os.path.abspath(a.ledger))
    simulated = bool(sim_reasons)

    d = load_ledger(a.ledger)
    win, start, end = window_slice(d)
    res, extra = metrics(win)
    n_sess, expected, frac = completeness(win, start, end)
    body = describe(res, extra, start, end, today)

    if today < GRADE_DATE:
        days = (GRADE_DATE - today).days
        header = [
            "REFUSING TO GRADE. The grade date is %s; today is %s (%d days away)."
            % (GRADE_DATE.isoformat(), today.isoformat(), days),
            "",
            "The registration fixes that date, and an early read is DIAGNOSTIC ONLY.",
            "Calling an early miss a failure, or an early pass a success, is goalpost",
            "movement in its most tempting form, because the numbers are right there.",
        ]
        if not a.diagnostic:
            header.append("")
            header.append("Pass --diagnostic to see the current values anyway.")
            print("\n".join(header))
            return 2
        print("\n".join(header))
        print("")
        print("=" * 74)
        print("DIAGNOSTIC READ -- THIS IS NOT A GRADE AND MUST NOT BE REPORTED AS ONE.")
        print("=" * 74)
        print(body)
        print("")
        print("The registered bands, shown for orientation and NOT scored:")
        for m, op, t in prereg.load(NAME)["criteria"]:
            print("    %-28s %s %-7s   currently %.4f" % (m, op, t, res[m]))
        print("")
        print("  sessions recorded so far: %d of the %d business days in the full"
              % (n_sess, expected))
        print("  window; a partial window is expected before the grade date.")
        print("\n".join(drift_note(win, drift_log_for(a.ledger))))
        print("\n".join(describe_calibration(res)))
        print("")
        print("Still not a grade. The grade date is %s." % GRADE_DATE.isoformat())
        return 0

    # THE WINDOW MUST BE COMPLETE BEFORE IT CAN BE GRADED. A truncated ledger
    # does not produce a wrong answer, it produces a plausible one: entries_12mo
    # breaches its floor because the recorder stopped, and the output looks
    # exactly like the sleeve having stopped trading.
    if frac < MIN_SESSION_FRACTION and not a.accept_incomplete:
        print("INCONCLUSIVE -- NOT GRADED. The ledger is incomplete.")
        print("")
        print("  %d session(s) recorded in %s to %s; %d business days lie in that"
              % (n_sess, start.date(), end.date(), expected))
        print("  window, so %.1f%% of it is on record against a %.0f%% floor."
              % (100.0 * frac, 100.0 * MIN_SESSION_FRACTION))
        print("")
        print("  The registered quantities are defined over the FIRST 12 MONTHS of")
        print("  forward operation and the bands were sized for ~252 observations.")
        print("  Grading this window would breach the entries_12mo floor for a")
        print("  RECORDER OUTAGE and report it as the strategy having stopped")
        print("  trading. Those are different findings and the output cannot tell")
        print("  them apart, so no verdict is issued and no artifact is written.")
        print("")
        print("  Check the Scheduled Task first (run_paper_swing.cmd), then re-run.")
        print("  --accept-incomplete grades anyway and stamps the shortfall on the")
        print("  artifact; it is not a substitute for the missing sessions.")
        return 3

    try:
        graded = prereg.grade(NAME, res)
    except prereg.NotFrozen as exc:
        print("")
        print("  REFUSING TO GRADE: the registered bar is not frozen.")
        print("")
        for line in str(exc).splitlines():
            print("  %s" % line)
        print("")
        print("  No verdict is issued and no artifact is written. A bar that is not")
        print("  on the remote can still be amended after the result is known, and")
        print("  this is the one run where that matters.")
        return 4
    report = graded["report"]
    print(report)
    print("")
    print(body)
    trailer = []
    if frac < MIN_SESSION_FRACTION:
        trailer += [
            "",
            "  [!] INCOMPLETE WINDOW, GRADED ANYWAY ON --accept-incomplete.",
            "      %d session(s) against the %d business days in the window "
            "(%.1f%%, floor %.0f%%)."
            % (n_sess, expected, 100.0 * frac, 100.0 * MIN_SESSION_FRACTION),
            "      entries_12mo in particular is a COUNT over the recorded window,",
            "      so a recorder outage depresses it exactly the way a sleeve that",
            "      stopped trading would. This verdict cannot separate the two.",
        ]
    trailer += [""] + drift_note(win, drift_log_for(a.ledger))
    trailer += describe_calibration(res)
    print("\n".join(trailer))
    body = body + "\n" + "\n".join(trailer)

    # A SIMULATED DATE MUST NEVER PRODUCE THE REAL GRADE ARTIFACT. This is not
    # hypothetical: on 2026-08-27 a run of an earlier grader over the synthetic
    # hand-ledger from test [6] wrote reports/paper_swing_fidelity_2027_grade.md
    # -- "VERDICT: FAIL", 5 sessions, $2020.00 -> $2018.60 -- a full year before
    # the grade date, from fake data. Anyone reading reports/ would have found a
    # committed-looking FAIL for a registration that cannot be graded until
    # 2027-08-27. The refusal above stops the clock case; this stops the
    # override case, which is the one that actually fired.
    if simulated and os.path.abspath(a.out) == os.path.abspath(OUT):
        print("")
        print("NOT WRITING %s" % OUT)
        for r in sim_reasons:
            print("  %s" % r)
        print("  so this grade is SIMULATED, and a simulated grade must not land")
        print("  at the real artifact path. Pass an explicit --out to write it")
        print("  somewhere harmless.")
        return 0 if graded["passed"] else 1

    text = report + "\n\n" + body + "\n"
    _write(a.out, text)
    print("")
    print("wrote %s" % a.out)
    return 0 if graded["passed"] else 1


def _write(path, text):
    """Atomic: temp sibling then os.replace. io.open(path, 'w') truncates before
    it validates its arguments, which is how a 1,531-line file in this repo was
    destroyed on 2026-08-25."""
    import exit_lib
    exit_lib.atomic_write_text(path, text)


if __name__ == "__main__":
    sys.exit(main())
