#!/usr/bin/env python
"""Tests for breaks.py and prereg.py. Run: python test_breaks_prereg.py (not pytest).

breaks.py exists because Failed Improvements 5 says so: "the both-halves requirement is a
crude structural-break test -- the formal version is a Chow test on the coefficient across a
suspected break date." The word doing the work there is SUSPECTED. If the analyst picks the
split after seeing the data, "the edge died in 2021" is unfalsifiable. So case 1 tests that
detection finds a planted break WITHOUT being told where it is, and case 2 that it does not
hallucinate one in a stationary series -- a detector that always finds a break is as useless
as no detector.

prereg.py exists to make the pre-registration rule mechanical. Case 5 is the important one:
grading against a bar that was never written must be impossible, not merely discouraged.

Offline and seeded.
"""
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import breaks as bk       # noqa: E402
import prereg            # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}   {detail}")
        FAILURES.append(name)


def main():
    print("breaks.py / prereg.py tests")
    print("-" * 66)
    rs = np.random.RandomState(11)
    n = 2520
    idx = pd.date_range("2016-01-01", periods=n, freq="B")

    # --- 1. a planted regime change must be FOUND, not supplied ------------------------
    # First half has a real edge (Sharpe ~2.5), second half is pure noise. Detection runs on
    # RAW returns and is told nothing about where to look.
    planted = pd.Series(
        np.r_[rs.normal(0.0016, 0.01, n // 2), rs.normal(0.0000, 0.01, n - n // 2)],
        index=idx)
    found = bk.detect_breaks(planted, min_size=252)
    check("a planted regime change is detected", len(found) >= 1, f"found {len(found)}")

    # Assert on the DISTRIBUTION, not on one draw. Change-point location is high-variance:
    # over 40 seeds this configuration detects 38 times with a median error of 78 business
    # days but a maximum of 520. A single-seed tolerance would either be so tight it fails
    # on an unlucky draw (seed 11 lands 485 days out) or so loose it asserts nothing.
    hits, errs = 0, []
    for k in range(12):
        r2 = np.random.RandomState(1000 + k)
        y = pd.Series(np.r_[r2.normal(0.0016, 0.01, n // 2),
                            r2.normal(0.0000, 0.01, n - n // 2)], index=idx)
        b = bk.detect_breaks(y, min_size=252)
        if b:
            hits += 1
            errs.append(min(abs(y.index.get_loc(d) - n // 2) for d in b))
    check("a large regime change is detected in most runs", hits >= 10, f"{hits}/12")
    check("...and the median date error is under ~9 months",
          errs and np.median(errs) < 200, f"median {np.median(errs) if errs else -1:.0f} bdays")

    # --- 2. and NOT found where there is none -----------------------------------------
    stationary = pd.Series(rs.normal(0.0005, 0.01, n), index=idx)
    sfound = bk.detect_breaks(stationary, min_size=252)
    check("a stationary series yields no breaks", len(sfound) == 0, f"found {len(sfound)}")
    check("a too-short series returns no breaks",
          bk.detect_breaks(pd.Series(rs.normal(0, 1, 50))) == [])

    # --- 2b. the input-choice trap, pinned so it cannot quietly come back --------------
    # Detection was first written against a 252d ROLLING SHARPE. Overlapping windows induce
    # ~252 lags of autocorrelation, so the series wanders smoothly and reads as
    # piecewise-constant even when the underlying is IID: the measured false-positive rate
    # on a stationary series was 1.00, and still 0.72 after a 64x penalty increase. This
    # asserts the pathology is real, so if anyone "improves" detect_breaks by smoothing its
    # input again, the reason not to is right here rather than in a comment.
    sroll = (stationary.rolling(252).mean() / stationary.rolling(252).std()
             * np.sqrt(252)).dropna()
    rolling_fp = bk.detect_breaks(sroll, min_size=120)
    check("smoothed input DOES manufacture false breaks (why raw returns are used)",
          len(rolling_fp) > len(sfound),
          f"rolling found {len(rolling_fp)}, raw found {len(sfound)}")

    # --- 3. Chow test -------------------------------------------------------------------
    t = bk.chow_test(planted, idx[n // 2])
    check("Chow detects the mean shift", t["pvalue"] < 0.05, f"p={t['pvalue']:.4f}")
    t2 = bk.chow_test(stationary, idx[n // 2])
    check("Chow does not fire on a stable series", t2["pvalue"] > 0.05, f"p={t2['pvalue']:.4f}")

    bench = pd.Series(rs.normal(0.0004, 0.009, n), index=idx)
    beta_shift = pd.Series(
        np.r_[(0.2 * bench.values[:n // 2] + rs.normal(0, 0.005, n // 2)),
              (1.5 * bench.values[n // 2:] + rs.normal(0, 0.005, n - n // 2))], index=idx)
    tb = bk.chow_test(beta_shift, idx[n // 2], x=bench)
    check("Chow-on-the-coefficient catches a beta shift", tb["pvalue"] < 0.01,
          f"p={tb['pvalue']:.4g}")
    check("Chow reports both sample sizes", tb["n_before"] > 0 and tb["n_after"] > 0)
    edge = bk.chow_test(planted, idx[3])
    check("Chow refuses a break with too little data on one side",
          not np.isfinite(edge["pvalue"]) or "note" in edge)

    # --- 4. attribution names the regime that carried the result -----------------------
    att = bk.regime_attribution(planted, [idx[n // 2]])
    check("attribution splits into regimes", len(att) == 2, f"{len(att)} rows")
    if len(att) == 2:
        check("the winning regime is identified as carrying the growth",
              att["share_of_growth"].max() > 0.7, att["share_of_growth"].tolist())
        check("regime Sharpes differ materially",
              abs(att["sharpe"].iloc[0] - att["sharpe"].iloc[1]) > 1.0,
              att["sharpe"].tolist())

    rep = bk.stability_report(planted, periods_per_year=252)
    check("stability_report warns when one regime dominates", "[!]" in rep["report"])
    check("stability_report is ASCII (PC console is cp1252)",
          all(ord(c) < 128 for c in rep["report"]))

    # --- 5. prereg: no bar, no verdict ---------------------------------------------------
    tmp = tempfile.mkdtemp()
    real_dir = prereg.PREREG_DIR
    prereg.PREREG_DIR = tmp
    try:
        try:
            prereg.grade("never_written", dict(x=1))
            check("grading without a registration is impossible", False)
        except FileNotFoundError:
            check("grading without a registration is impossible", True)

        prereg.register("demo", hypothesis="candidate beats incumbent",
                        criteria=[("sharpe_edge", ">=", 0.10), ("h2_edge", ">", 0.0)],
                        n_trials=16, notes="test")
        check("registration writes a file", os.path.exists(os.path.join(tmp, "demo.json")))

        try:
            prereg.register("demo", hypothesis="second bite", criteria=[("x", ">", 0)],
                            n_trials=1)
            check("re-registering the same name is refused", False)
        except FileExistsError:
            check("re-registering the same name is refused", True)

        try:
            prereg.register("nobar", hypothesis="h", criteria=[], n_trials=5)
            check("a registration with no criteria is refused", False)
        except ValueError:
            check("a registration with no criteria is refused", True)
        try:
            prereg.register("badop", hypothesis="h", criteria=[("x", "=>", 1)], n_trials=5)
            check("an unknown comparison operator is refused", False)
        except ValueError:
            check("an unknown comparison operator is refused", True)

        # This registration lives in a temp dir outside the repo, so it is unfrozen by
        # construction and grade() refuses it -- which is the behaviour tested first, and
        # the reason every scoring call below has to say unfrozen_ok=True out loud.
        try:
            prereg.grade("demo", dict(sharpe_edge=0.20, h2_edge=0.01))
            check("an unfrozen bar cannot be graded", False)
        except prereg.NotFrozen:
            check("an unfrozen bar cannot be graded", True)

        g = prereg.grade("demo", dict(sharpe_edge=0.20, h2_edge=0.01), unfrozen_ok=True)
        check("all criteria met -> PASS", g["passed"])
        g2 = prereg.grade("demo", dict(sharpe_edge=0.20, h2_edge=-0.01), unfrozen_ok=True)
        check("one criterion missed -> FAIL (no partial credit)", not g2["passed"])
        g3 = prereg.grade("demo", dict(sharpe_edge=0.20), unfrozen_ok=True)
        check("a missing metric is a FAIL, not a skip", not g3["passed"])
        check("...and is named as MISSING", "MISSING" in g3["report"])

        check("an uncommitted bar is flagged as still-editable",
              "NOT committed" in g["report"])
        check("...and the forced report does not read as registered",
              "UNREGISTERED RESULT" in g["report"]
              and "PRE-REGISTERED RESULT" not in g["report"])

        g4 = prereg.grade("demo", dict(sharpe_edge=0.20, h2_edge=0.01), deflated_sharpe=0.42,
                          unfrozen_ok=True)
        check("a pass with a failing DSR is called out", "ships nothing" in g4["report"])
        check("grade output is ASCII", all(ord(c) < 128 for c in g4["report"]))
    finally:
        prereg.PREREG_DIR = real_dir
        shutil.rmtree(tmp, ignore_errors=True)

    print("-" * 66)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
