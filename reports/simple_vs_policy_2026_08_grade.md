PRE-REGISTERED RESULT -- simple_vs_policy_2026_08
  hypothesis: A simple two-fund stock/bond mix, rebalanced ANNUALLY and charged the SAME 5bp round-trip cost as the policy, statistically dominates the five-bucket reference policy (bucket_policy_2026_08) over the FIXED window 2007-06-01 to 2026-08-26. Dominance means all three: the policy is EXCLUDED from the 90% Model Confidence Set built over {policy + the 8 declared simple alternatives} on Sharpe; Hansen SPA with the POLICY as benchmark returns p < 0.05, so at least one simple mix beats it once the search over the slate is priced; and the highest-Sharpe simple mix ALSO draws down less than the policy, which is the dimension the policy's own stated case rests on.
  registered: 2026-08-27T15:12:16+00:00  (git ffd1d9b, tree dirty)

  metric                       bar    observed   verdict
  policy_excluded_from_mcs        == 1.0      0.0000   FAIL
  spa_p_simple_vs_policy        < 0.05      0.1840   FAIL
  best_simple_also_beats_policy_on_maxdd        == 1.0      1.0000   pass

  VERDICT: FAIL (1/3 criteria met)

==========================================================================
READ THIS BEFORE QUOTING THE VERDICT
==========================================================================

THE REGISTRATION DID NOT PIN THE RISK-FREE RATE, AND THE VERDICT TURNS ON IT.
That is a defect in the bar I wrote, not in the code that ran.

  basis                          MCS p    crit 1   SPA p    crit 2   verdict
  ---------------------------------------------------------------------------
  rf = 0 (stats_lib default)     0.0566   pass     0.0162   pass     PASS 3/3
  realised ^IRX (1.4579%/yr)     0.4430   FAIL     0.1840   FAIL     FAIL 1/3

GRADED ON THE REALISED ^IRX BASIS, for two reasons stated together so the
choice can be judged:
  1. Excess of the risk-free rate IS the definition of a Sharpe ratio. rf=0
     over a window where cash paid 1.46%/yr systematically flatters the
     low-return, low-vol end of the slate -- which is where the winner sits.
  2. It is the reading that goes AGAINST the claim I had already made
     (that a simple mix beats the policy). Picking the convention
     that vindicates my prior statement, after seeing that it does, is
     exactly the move pre-registration exists to prevent.

Anyone re-reading this may reasonably prefer rf=0 for consistency with
bucket_policy_2026_08, which stats_lib graded excess-of-zero. That is why both
rows are printed rather than one. What NOBODY may do is quote the PASS row
without this block.

==========================================================================
WHAT THE SLATE ACTUALLY SHOWS
==========================================================================

  policy         Sharpe 0.5509   maxDD  -44.54%   CAGR  +9.22%
  vti_bnd_40_60  Sharpe 0.6343   maxDD  -21.49%   (best of the 8, on Sharpe)

  [!] THE BEST SIMPLE MIX IS 40/60, NOT 60/40. The 60/40 that won the earlier
      battery is not the winner once the slate is declared and costed.

  [!] AND THE 'FLATTERING' I PREDICTED RAN THE OTHER WAY. I expected the old
      daily-rebalanced, zero-cost 60/40 to be flattered versus a tradable one.
      Measured: costless-daily Sharpe 0.5827, tradable annual-rebalance 0.5963.
      The TRADABLE version is BETTER by +0.0136. Daily rebalancing hurt this pair
      over this window; my stated reason for re-testing was wrong in direction,
      though re-testing was still right because the slate and the search price
      were what actually mattered.

  [!] THE ONE CRITERION THAT PASSES IS THE WEAKEST-EVIDENCED. The drawdown gap
      is a point comparison with no interval, as registered. Resampled with the
      8-way Sharpe pick redone inside every replicate, the gap goes negative in
      11.2% of histories at block 10 and 20.9% at block 252.
      Not regraded -- the registration states a point comparison and redefining
      it after seeing the result would be the goalpost move.

MCS survivors (90%, Sharpe basis, excess of realised cash): policy, rsp_100, spy_100, vti_bnd_100_00, vti_bnd_40_60, vti_bnd_50_50, vti_bnd_60_40, vti_bnd_70_30, vti_bnd_80_20
  All nine survive. The policy is not distinguishable from any simple mix, and
  no simple mix is distinguishable from the policy. That is the honest reading:
  19 years does not separate these portfolios.

