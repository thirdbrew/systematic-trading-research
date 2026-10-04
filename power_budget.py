#!/usr/bin/env python
"""How many backtest trials can this much data actually afford?

Trials are a BUDGET. Every extra variant you sweep raises the deflation bar, so
searching harder on a fixed window makes detection HARDER, not easier. This
prints the line below which a search of N trials is blind -- a null there is
uninformative by construction, not by bad luck.

MinBTL ~ 2*ln(N)/SR^2 years (stats_lib.min_backtest_length). Inverted:

    SR_detectable = sqrt(2*ln(N) / years)

MEASURED 2026-08-27, and it is why swing_slate_2026_08's null was weak: 16 trials
on 15.0y gives a floor of 0.61, and the registration itself declared
minBTL(16, 0.6) = 15.4y against 15.0 available.

The practical result is worth stating outright: on a 15-year window, cutting a
search from 16 trials to 4 moves the floor 0.61 -> 0.43, which buys MORE
detection power than adding 11 years of data would.

Run:
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe power_budget.py
"""
import math

import stats_lib

# Windows this repo actually has, plus the one CRSP would unlock.
WINDOWS = [
    ("swing slate", 15.0),
    ("bucket policy", 19.2),
    ("CRSP, back to 1996", 30.0),
]
TRIALS = [1, 2, 4, 8, 16, 32, 64]


def detectable_sharpe(years, n_trials):
    """E[max sample Sharpe] under the null, for a search of `n_trials` in `years`.

    CORRECTED 2026-08-30 after an adversarial audit; see
    reports/programme_power_audit.md. This function used to return
    sqrt(2*ln(N)/years), which is an UPPER BOUND on E[max z], not E[max z]. It
    overstated its own headline by 1.31x at N=16 and 1.20x at N=106 -- on the very
    lab it was written to describe. It now calls stats_lib.expected_max_sharpe,
    the exact figure, which was already in this repo when the bound was written.

    TWO THINGS THIS NUMBER IS NOT, both of which the first version got wrong:

    1. `n_trials` must be the number of INDEPENDENT searches. Nominal cell counts
       are not that. Measured on reports/swing_slate_2026_08_returns.csv, the 16
       declared slate cells have mean pairwise correlation 0.405 and a
       participation ratio of 4.07 -- they are 4 to 6 independent bets, not 16.
       Passing a nominal count inflates the floor. Pass an effective one.

    2. It is E[max SAMPLE Sharpe] under the null, NOT a true-Sharpe detection
       threshold. A strategy whose TRUE Sharpe equals this clears it about half
       the time; ~80% power needs roughly 1.4x this value. It is the bar a winner
       must clear to be interesting, not the level below which a dataset is blind.

    AND IT IS NOT A BUDGET THE BENCHMARK SPENDS. Comparing this floor to a
    benchmark's realised Sharpe ("the floor is 91% of 0.87") is a category error:
    the benchmark's Sharpe does not enter the derivation, and its own 95% CI here
    is [0.35, 1.38], across which that ratio runs 226% to 57%.

    N=1 returns 0.0: no MULTIPLE-TESTING penalty. Ordinary sampling error still
    applies and stats_lib.sharpe_ci is what measures it.
    """
    if n_trials <= 1:
        return 0.0
    # Exact E[max z] under the null, annualised. Per-period Sharpe variance
    # under the null is 1/T with T = years * TRADING_DAYS.
    T = years * 252.0
    return stats_lib.expected_max_sharpe(n_trials, 1.0 / T) * math.sqrt(252.0)


def main():
    print("SMALLEST TRUE SHARPE A SEARCH CAN DETECT")
    print("(below this line the test is blind: a null there means nothing)")
    print("")
    head = "  %-26s" % "window" + "".join("%8s" % ("N=%d" % n) for n in TRIALS)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, yrs in WINDOWS:
        row = "  %-26s" % ("%s (%.1fy)" % (label, yrs))
        row += "".join("%8.2f" % detectable_sharpe(yrs, n) for n in TRIALS)
        print(row)

    print("")
    print("YEARS NEEDED (stats_lib.min_backtest_length), as a cross-check:")
    print("  %-10s%10s%10s" % ("trials", "SR=0.5", "SR=0.6"))
    for n in TRIALS:
        if n <= 1:
            print("  %-10d%10s%10s" % (n, "n/a", "n/a"))
            continue
        print("  %-10d%10.1f%10.1f"
              % (n, stats_lib.min_backtest_length(n, 0.5),
                 stats_lib.min_backtest_length(n, 0.6)))

    print("")
    print("WHAT swing_slate_2026_08 SPENT: 16 trials on 15.0y")
    print("  detectable floor            %.2f Sharpe" % detectable_sharpe(15.0, 16))
    print("  years needed for SR=0.6     %.1f  (had 15.0)"
          % stats_lib.min_backtest_length(16, 0.6))
    print("  -> uninformative below true Sharpe ~0.6, exactly as registered.")
    print("")
    print("TRADE-OFF: 16 -> 4 trials moves the floor %.2f -> %.2f on 15y."
          % (detectable_sharpe(15.0, 16), detectable_sharpe(15.0, 4)))
    print("           Adding 11 years at 16 trials only reaches %.2f."
          % detectable_sharpe(26.0, 16))
    print("           Spending fewer trials beats buying more history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
