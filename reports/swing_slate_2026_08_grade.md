swing_slate_2026_08 -- graded result
window:      2011-08-25 to 2026-08-25 (15y, pinned)
cost:        10.0 bp round trip (the pre-registered base)
n_trials:    16 (4 families x 4 parameter values; every cell counted)
sleeve:      $2000, max 4 concurrent positions
benchmark:   equal-weight POINT-IN-TIME, per swing_lab.benchmark()
             NOT robustness.py's static-list construction; not comparable to it
graded cell: DC_n100 (highest net Sharpe of 16, selected after the run)
PRE-REGISTERED RESULT -- swing_slate_2026_08
  hypothesis: At least one of four long-only swing families (pullback-in-uptrend, positive-shock drift, Donchian breakout, vol-contraction breakout) beats equal-weight point-in-time S&P 500 buy-and-hold on Sharpe, net of 10bp round-trip costs, over the FIXED window 2011-08-25 to 2026-08-25, in a 4-position $2,000 cash-account sleeve with T+1 settlement modeled.
  registered: 2026-08-26T02:05:15+00:00  (git 5965934, tree dirty)

  metric                       bar    observed   verdict
  sharpe_edge               >= 0.1     -0.1380   FAIL
  deflated_sharpe            > 0.0      0.9533   pass
  benchmark_excluded_from_mcs        == 1.0      0.0000   FAIL

  VERDICT: FAIL (1/3 criteria met)
  deflated Sharpe at the declared 16 trials: 0.953  clears 0.95

STANDARD BATTERY

 1) edge and uncertainty
  equal_weight   Sharpe  0.87   95% CI [ 0.35,  1.38]
  DC_n100        Sharpe  0.73   95% CI [ 0.24,  1.15]
  edge -0.14
  [!] the intervals OVERLAP -- this edge is not distinguishable from noise
  deflated Sharpe (N=16 trials): 0.983   PASS
  a search this wide needs ~10.4y of data; you have 15.0y

 2) multiple testing
  SPA consistent p = 0.9180 over 16 declared trials
  no candidate beats the benchmark once the search is priced in

 3) regime stability
  break detection on raw returns (dates found, not chosen):
    none found -- but see the power note: detection is reliable only
    for LARGE shifts. This is not evidence the edge is stable.

--------------------------------------------------------------------------
NOTE ADDED 2026-08-26, AFTER GRADING -- the code changed, the result did not
--------------------------------------------------------------------------
Every number above was produced by swing_lib.py as it stood at 2655ab4, which
sized each entry off CASH rather than sleeve equity. That defect is now fixed.

The registration is SPENT. It was graded once, against the bar committed at
ca12615, and that verdict is final. Re-running the slate on the fixed module
does NOT re-grade it -- it yields different numbers with no bar in front of
them, which is the move pre-registration exists to prevent. A retry is a NEW
registration, written before the run, and should carry a blend/IR criterion:
sharpe_edge is structurally blind to a low-beta diversifier.

Direction of the defect, for anyone tempted: idle cash FLATTERED these cells
by roughly +0.04 Sharpe. Correcting it moves DC_n100 further from the
benchmark, not closer. See HANDOFF.md section 4.14.
