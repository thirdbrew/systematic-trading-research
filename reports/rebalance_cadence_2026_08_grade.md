PRE-REGISTERED RESULT -- rebalance_cadence_2026_08
  hypothesis: Deleting the monthly rebalance costs nothing on the clean-slate 4-line book (VTI 28 / VXUS 30 / RSST 30 / BIL 12). Monthly rebalancing is a legacy of the retired 70/30 sleeve; RSST rebalances its trend book internally, so no sleeve in the clean-slate portfolio has a monthly cadence. Tested with bt over RSSTs full life, net of 5bps turnover cost.
  registered: 2026-08-22T00:21:56+00:00  (git 4012b8d, tree dirty)

  metric                       bar    observed   verdict
  monthly_sharpe_edge_vs_annual        >= 0.1      0.0061   FAIL
  monthly_cagr_edge_vs_annual      >= 0.005      0.0004   FAIL

  VERDICT: FAIL (0/2 criteria met)

==========================================================================
[!] THE WORD "FAIL" HERE MEANS THE HYPOTHESIS WAS CONFIRMED. READ THIS.
==========================================================================

The criteria are oriented OPPOSITE to the hypothesis, so the mechanical verdict
inverts the finding.

  hypothesis  : "deleting the monthly rebalance costs nothing"
  criteria ask: "does MONTHLY BEAT ANNUAL by >= +0.10 Sharpe / +0.5pp CAGR?"

Monthly does not beat annual -- it buys +0.0061 Sharpe for +$287 of fees. So the
criteria FAIL, and because they were written as the thing that would REFUTE the
hypothesis, that failure CONFIRMS it: on this book, deleting the monthly
rebalance costs nothing.

Do not quote "VERDICT: FAIL" as evidence against dropping the monthly cadence.
It is evidence FOR it. This is a defect in how that registration was worded --
criteria should be phrased so that PASS means the hypothesis survived.

[!] AND THE WINDOW IS SHORT. This ran over RSST's full life, roughly three
years. Every Sharpe in the table is noisy at that length, the gaps between
cadences (0.0164 across the whole table) are far smaller than the sampling
error, and SPY buy-and-hold beating all five (1.3483) says more about a
three-year US-equity tape than about cadence. The robust claim is the cheap
one: cadence did not matter here, and the more you trade the more you pay.

==========================================================================
THE FULL CADENCE TABLE
==========================================================================

  cadence                  CAGR   Sharpe    maxDD     fees
  never (buy & hold)     18.87%   1.2208  -18.16%      500
  annual                 18.82%   1.2302  -17.76%      603
  quarterly              18.90%   1.2372  -17.93%      746
  monthly                18.86%   1.2363  -17.98%      890
  band +/-7%             18.87%   1.2208  -18.16%      500
  SPY buy&hold           21.52%   1.3483  -18.76%      500

[!] GRADED 2026-08-27, FIVE DAYS AFTER THE RUN. The bar was committed
    2026-08-22T00:21:56Z and the results CSV was written one minute later,
    so the ordering is correct -- but nothing ever graded it. An ungraded
    run against a committed bar is how a result circulates as a footnote
    instead of a verdict.

[!] 'never (buy & hold)' and 'band +/-7%' are IDENTICAL on every column,
    which means the +/-7% band NEVER TRIGGERED over the window. It is not a
    fifth cadence; it is buy-and-hold wearing a band's name.

READ: quarterly has the highest Sharpe (1.2372) and monthly is second
(1.2363), but the whole spread from buy-and-hold to monthly is 0.0164 of
Sharpe against fees rising from $500 to $890. Monthly buys +0.0061 of Sharpe
over annual for +$287 of fees. The registered bar asked for +0.10 and it got
6% of that.

