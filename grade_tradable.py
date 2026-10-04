#!/usr/bin/env python
"""grade_tradable -- the one place swing_slate_tradable_2027 is graded.

WHY A CONTROLLER EXISTS AT ALL
------------------------------
The registration carries four criteria and no single lab produces all four:

    sharpe_edge                 >= 0.10   swing_lab
    deflated_sharpe             >  0.00   swing_lab
    benchmark_excluded_from_mcs == 1      swing_lab
    best_ir_t_stat              >= 2.00   swing_blend_lab

prereg.grade does float(results[metric]) and raises on a missing key, so a
slate-only grade fails loudly rather than quietly grading three of four. This
module collects both labs' metrics and grades ONCE.

THE PANEL IS PINNED INTO THE GRADE
----------------------------------
yfinance serves different values for the same ticker-dates across calls
(measured 2026-08-31: same shape, same 402,904 non-null cells, different sha).
Every number here comes off a frozen panel whose SHA-256 manifest is verified on
read, and the manifest's panel_sha is written into the grade header. A grade
that does not name its panel is not reproducible and does not count.

NOTHING HERE AUTHORISES A TRADE. A pass makes the strategy a candidate for a
forward paper rail. Constitution rule 1 stands: a human places every order.

Run:  python grade_tradable.py            # runs the slate, then grades
      python grade_tradable.py --reuse    # regrades the saved matrix
"""
import argparse
import io
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import pandas as pd

import panel_freeze
import prereg
import swing_blend_lab
import swing_lab

SLATE = "swing_slate_tradable_2027"
# The panel directory is NOT hardcoded to a window length. The registered 23y
# window proved unbuildable from yfinance (coverage 69.2%, below the 70% floor),
# so the window is a decision recorded in the registration, and this reads it.
DEFAULT_PANEL = "reports/frozen_panel_swing_slate_tradable_20y"
RETURNS_CSV = os.path.join(swing_lab.REPORTS, "%s_returns.csv" % SLATE)
GRADE_MD = os.path.join(swing_lab.REPORTS, "%s_grade.md" % SLATE)


def main():
    ap = argparse.ArgumentParser(description=SLATE)
    ap.add_argument("--reuse", action="store_true",
                    help="regrade the saved returns matrix instead of rerunning the slate")
    ap.add_argument("--panel", default=DEFAULT_PANEL,
                    help="frozen panel directory written by build_frozen_panel.py")
    a = ap.parse_args()

    panel_dir = a.panel
    if not os.path.exists(os.path.join(panel_dir, panel_freeze.MANIFEST)):
        raise SystemExit(
            "no frozen panel at %s. Build it first: python build_frozen_panel.py\n"
            "A graded run reads a frozen panel or it grades a number nobody can "
            "reproduce." % panel_dir)
    sha = panel_freeze.panel_sha(panel_dir)
    print("panel_sha: %s" % sha)

    if a.reuse:
        if not os.path.exists(RETURNS_CSV):
            raise SystemExit("--reuse given but %s does not exist" % RETURNS_CSV)
        rets = pd.read_csv(RETURNS_CSV, index_col=0, parse_dates=True)
        print("reusing %s  %s" % (RETURNS_CSV, rets.shape))
    else:
        rets = swing_lab.run_slate(bench="tradable", frozen=panel_dir)

    # ---- metrics, from both labs, graded by neither -------------------------
    slate_m = swing_lab.grade_slate(rets, bench="tradable", emit_only=True)
    best = slate_m.pop("_best_cell")
    bench_sharpe = slate_m.pop("_bench_sharpe")
    battery = slate_m.pop("_battery")

    print("\nrunning the blend lab against the tradable benchmark ...")
    blend_m = swing_blend_lab.run(bench="tradable")

    results = dict(slate_m)
    results["best_ir_t_stat"] = float(blend_m["best_ir_t_stat"])

    reg = prereg.load(SLATE)
    want = {c[0] for c in reg["criteria"]}
    missing = want - set(results)
    if missing:
        raise SystemExit("cannot grade: registration wants %s, not produced" % sorted(missing))
    extra = set(results) - want
    if extra:
        print("note: metrics computed but not graded: %s" % sorted(extra))

    graded = prereg.grade(SLATE, results,
                          deflated_sharpe=float(results["deflated_sharpe"]))
    print(graded["report"])

    header = [
        "%s -- graded result" % SLATE,
        "panel_sha:   %s  (%s)" % (sha, panel_dir),
        "window:      %s to %s (%dy, pinned)" % (reg.get("window_start"),
                                                 reg.get("window_end"),
                                                 reg.get("years")),
        "cost:        %.1f bp round trip" % swing_lab.COST_BPS,
        "n_trials:    %d" % reg.get("n_trials", 16),
        "benchmark:   %s (tradable); the CELLS are not survivorship-clean, so the",
        "             bias runs FOR the candidate -- a FAIL here is strong, a PASS weakened",
        "graded cell: %s (highest net Sharpe, selected after the run)" % best,
        "bench sharpe: %.4f" % bench_sharpe,
        "",
    ]
    body = "\n".join(header) + graded["report"] + "\n\n" + battery + "\n"
    with io.open(GRADE_MD, "w", encoding="utf-8") as fh:
        fh.write(body)
    print("\nwrote %s" % GRADE_MD)
    print("\nA pass does NOT authorise live trading.")


if __name__ == "__main__":
    main()
