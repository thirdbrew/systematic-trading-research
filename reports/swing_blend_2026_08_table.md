# swing_blend_2026_08 -- per-cell blend table

Window 2011-08-25 to 2026-08-24, 3770 bars. 50/50 blend with equal_weight, constant shares between
annual rebalances (15 of them), 10.0bp round-trip on turnover.
All Sharpes excess of contemporaneous ^IRX (realised 1.6059%/yr).

```
cell        alone_shp  blend_shp       edge    beta   alpha%      IR        t
------------------------------------------------------------------------------
PB_k5          0.2717     0.6629    -0.1154   0.333    -1.73  -0.197    -0.76
PB_k10         0.2947     0.6607    -0.1176   0.367    -1.75  -0.189    -0.73
PB_k15         0.2750     0.6439    -0.1344   0.393    -2.26  -0.244    -0.94
PB_k20         0.2978     0.6505    -0.1278   0.415    -2.21  -0.238    -0.92
PD_n10        -0.0472     0.4271    -0.3512   0.588    -8.95  -0.657    -2.54
PD_n20         0.0689     0.4685    -0.3098   0.648    -7.78  -0.596    -2.30
PD_n40         0.2540     0.5600    -0.2183   0.688    -5.04  -0.396    -1.53
PD_n60         0.3536     0.6262    -0.1521   0.634    -2.33  -0.163    -0.63
DC_n20         0.2981     0.6492    -0.1291   0.405    -1.55  -0.134    -0.52
DC_n50         0.4492     0.7272    -0.0511   0.352    +0.96   0.084     0.33
DC_n100        0.6141     0.8226    +0.0443   0.324    +3.98   0.318     1.23
DC_n200        0.4523     0.7369    -0.0413   0.384    +1.68   0.121     0.47
VC_p10         0.2605     0.7173    -0.0610   0.180    -0.27  -0.034    -0.13
VC_p20         0.3247     0.7255    -0.0528   0.210    +0.02   0.002     0.01
VC_p30         0.3041     0.7118    -0.0665   0.210    -0.13  -0.016    -0.06
VC_p40         0.4488     0.7673    -0.0109   0.219    +1.22   0.141     0.55
------------------------------------------------------------------------------
equal_weight                0.7783    +0.0000   1.000                          
```

best blend by Sharpe: DC_n100 (0.8226 vs benchmark 0.7783, edge +0.0443)

IR of DC_n100 inside that blend: 0.3179, t = 1.230 (IID, 14.96 years)

SPA (benchmark=equal_weight, 16 blend candidates, criterion=sharpe, reps=20000): consistent p = 0.9156

## Disclosures -- measured, NOT graded

### 1. The 10bp is charged, and it is economically null

```
cell        turnover    cost_bp   cost_%/yr  sharpe_drop  gap_vs_dly fee_%_of_gap
----------------------------------------------------------------------------------
PB_k5         0.3800       8.32      0.0056     0.000203   -0.001706          n/a
PB_k10        0.3570       8.49      0.0057     0.000185   -0.000245          n/a
PB_k15        0.3508       8.48      0.0057     0.000179   -0.000051          n/a
PB_k20        0.3923       9.55      0.0064     0.000197   -0.002806          n/a
PD_n10        0.5735      11.21      0.0075     0.000246   -0.011356          n/a
PD_n20        0.4911       9.90      0.0066     0.000205    0.000175       116.70
PD_n40        0.4187       9.29      0.0062     0.000172    0.002020         8.52
PD_n60        0.4313       9.77      0.0065     0.000179   -0.000038          n/a
DC_n20        0.4373      10.17      0.0068     0.000215    0.001090        19.70
DC_n50        0.2801       6.98      0.0047     0.000141    0.012504         1.13
DC_n100       0.3663      10.32      0.0069     0.000184    0.013918         1.33
DC_n200       0.5650      17.17      0.0115     0.000270    0.000626        43.09
VC_p10        0.3836       7.92      0.0053     0.000235   -0.001180          n/a
VC_p20        0.3732       7.38      0.0049     0.000220    0.002437         9.05
VC_p30        0.3628       7.43      0.0050     0.000213    0.008200         2.59
VC_p40        0.2989       6.83      0.0046     0.000174    0.007959         2.18
```

DC_n100 pays 10.32bp of initial capital over 14.96 years = 0.0069%/yr, worth 0.000184 Sharpe.
The gap to a costless daily mix is 0.013918, of which the fee is 1.33%. The registration
attributes that gap to costs; it is drift and cadence.

n/a in the last column means the gap is NEGATIVE -- the annual blend BEAT the costless
daily mix. That happens for cells weak enough standalone that drifting toward the
benchmark helps, and a share over a small negative denominator is not a readable number.
cost_%/yr is the unambiguous column: every cell pays between 0.005 and 0.012 percent a year.

### 2. Cadence is a free parameter and it moves the graded number

```
cadence                           n best             edge vs 0.05
------------------------------------------------------------------
never                             0 DC_n100       +0.0367   FAIL
annual_last_REGISTERED *         15 DC_n100       +0.0443   FAIL
annual_first                     15 DC_n100       +0.0436   FAIL
quarterly                        60 DC_n100       +0.0577   PASS
monthly                         180 DC_n100       +0.0567   PASS
daily_costless_UNTRADABLE      3769 DC_n100       +0.0582   PASS
```

* = the pre-registered cadence, and the only graded one. Span across cadences: 0.0215 Sharpe.
The edge is monotone in rebalance frequency, which is the signature of a rebalancing premium.
Annual was pinned before the run, so this is a limitation, not a moved goalpost.

### 3. The benchmark is costless and daily-rebalanced; the blend is not

```
bench drag %/yr     bench_shp best             edge     IR t vs 0.05
----------------------------------------------------------------------
0.00                   0.7783 DC_n100       +0.0443   1.2297   FAIL
0.10                   0.7727 DC_n100       +0.0461   1.2397   FAIL
0.20                   0.7671 DC_n100       +0.0479   1.2497   FAIL
0.30                   0.7614 DC_n100       +0.0497   1.2597   FAIL
0.50                   0.7502 DC_n100       +0.0533   1.2797   PASS
```

0.00 is the graded row. The graded benchmark pays NOTHING to reset ~500 weights every
close, while the blend pays 10bp -- so the reported edge is biased DOWNWARD. This is a
LIMITATION OF THE TEST, not a pass: the registered series is the saved column and a spent
bar is not re-graded to reach a threshold. The free-daily-rebalancing half of the
asymmetry is larger and is NOT recoverable here -- the slate saved the aggregate series,
not the per-name returns a buy-and-hold counterfactual needs.
