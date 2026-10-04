PRE-REGISTERED RESULT -- bucket_policy_2026_08
  hypothesis: A five-bucket reference policy, held mechanically with its own +/-10pp bucket drift band and its 5%-of-total idle-cash deployment rule, delivers a Sharpe at least equal to VTI buy-and-hold AND a strictly shallower maximum drawdown, net of 5bp round-trip costs, over the FIXED window 2007-06-01 to 2026-08-26 (pinned by BIL's 2007-05-30 inception, the binding constraint). Buckets are proxied by broad indices that require NO name selection, because this tests the POLICY STRUCTURE and not discretionary stock picking: System 30% = the VTI+RSST return stack at an 81/19 dollar ratio, Value 30% = VTV, Long-term core 25% = 80% VIG + 20% BND, Speculative 0% = nothing, Cash 15% = contemporaneous ^IRX with negatives clamped to zero.
  registered: 2026-08-27T12:30:24+00:00  (git d4f5561, tree dirty)

  metric                       bar    observed   verdict
  sharpe_edge_vs_vti        >= 0.0      0.0368   pass
  maxdd_edge_vs_vti          > 0.0      0.1091   pass
  rsst_sim_corr             >= 0.9      0.8766   FAIL

  VERDICT: FAIL (2/3 criteria met)

==========================================================================
STANDARD BATTERY
==========================================================================

window: 2007-06-01 to 2026-08-26  (4839 return days)
cost:   5.0 bp round trip; 3 rebalances, 0.206 total turnover

1) edge and uncertainty
  policy   Sharpe  0.645   95% CI [ 0.238,  1.036]
  VTI B&H  Sharpe  0.608   95% CI [ 0.208,  0.996]
  edge +0.0368
  [!] the intervals OVERLAP -- this edge is not distinguishable from noise

2) paired difference (block bootstrap, 20d blocks, 2000 reps)
  Sharpe of the DIFFERENCE series: 95% CI [-0.834, -0.005]
  contains zero: no
  [!] READ THE SIGN. This is the information ratio of (policy - VTI), and it
      is NEGATIVE and excludes zero: the policy's mean return reliably LAGS
      VTI. It does not contradict the +0.0368 Sharpe edge -- that edge comes
      from LOWER VOLATILITY, not from higher return. Two different questions;
      this one answers 'does it earn more?' with a no.

3) benchmarks (same window, same cost treatment)
  vti      Sharpe  0.608  CAGR  +10.65%  maxDD  -55.45%
  spy      Sharpe  0.616  CAGR  +10.73%  maxDD  -55.19%
  rsp      Sharpe  0.541  CAGR   +9.58%  maxDD  -59.92%
  vti_bnd_6040 Sharpe  0.703  CAGR   +8.10%  maxDD  -34.99%
  POLICY   Sharpe  0.645  CAGR   +9.22%  maxDD  -44.54%

4) the validity gate
  rsst_sim_corr 0.8766 over 745 overlapping live days (spliced 2023-09-07)
  [!] THE GATE FAILED. RSST has 745 live days against a 19-year
      window, so ~96% of the System bucket is SIMULATED. With the
      simulation not tracking the fund, criteria 1 and 2 are
      measuring a CONSTRUCTION, not the policy. They are reported
      above and they do NOT carry a verdict.

5) what the gate CANNOT see (Pearson is scale- and location-invariant)
  sim CAGR +25.11%  vs real +19.65%   gap +5.46pp/yr
  sim vol   18.89%  vs real  24.04%   sim maxDD -22.89% vs real -30.80%
  OLS sim on real: beta 0.689  alpha +3.90bp/day
  corr(sim, real) 0.8766  vs  corr(SPY ALONE, real) 0.8471
  The entire trend sleeve buys +0.030 of correlation over simply holding SPY.

6) attribution counterfactual -- delete the simulated leg
  System = 100% VTI: sharpe_edge +0.0319 (vs +0.0368), maxdd_edge +0.1064 (vs +0.1091)
  The drawdown edge barely moves, so it is NOT coming from
  managed-futures diversification. It is the bucket weights.

7) Sharpe convention
  graded, excess-of-zero (stats_lib):  edge +0.0368
  excess-of-cash (^IRX, 1.4579%/yr):    edge +0.0163
  the edge reaches zero at a constant rf of 2.6167%/yr

Construction caveats in full: bucket_policy_2026_08_construction.md

