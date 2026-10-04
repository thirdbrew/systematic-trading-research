# SUPERSEDED: `paper_swing_fidelity_2027`

**Registered** `28f8bc7`, 2026-08-27. **Superseded** the same day, before any forward
evidence existed, by **`paper_swing_fidelity_2027r`**.

`paper_swing_fidelity_2027.json` is left **byte-identical and committed**. It is not
edited, not deleted, and not re-registered. A registration that can be rewritten is not
a registration, and the point of superseding in the open is that both versions and the
reason are in git.

## Why

The bands were calibrated against **15-year POOLED** statistics and then scored on a
**single 252-day window**. Those are different quantities, and the difference is large.
Measured on the engine's own backtest output — code that is correct by construction —
over 14 non-overlapping calendar years:

| quantity | registered against | median annual | observed annual range | years breaching |
|---|---|---|---|---|
| volatility | pooled **13.78%** | **10.77%** | 7.4% – 17.7% | 1 of 14 |
| beta | pooled **0.3238** | **0.4368** | 0.20 – 0.81 | **5 of 14** |
| entries/yr | 9.6 | 9.9 (median 10) | 3 – 14 | 1 of 14 |

**At least 6 of 14 years fail at least one bound with byte-identical, correct code.**
On overlapping 252-day windows the combined breach rate is **36.3%**.

Two specific errors, both mine:

- **The pooled figure is not where a typical year lands.** Pooled volatility and beta
  are variance-weighted, so crisis periods dominate them — 2020 ran beta 0.20 at 16.4%
  volatility. The pooled beta of 0.3238 sits *below* 12 of the 14 annual betas.
- **The band width was justified with the iid-normal standard error**, 1/sqrt(2·251) =
  4.46%. The empirical spread of the annual volatility ratio is **±50%**, roughly an
  order of magnitude wider. Volatility clusters; the iid assumption does not hold and
  was never checked.

The registration's own stated purpose (`notes`) was that the bands "catch a BROKEN
IMPLEMENTATION or a regime break, not ordinary variation," and that "a rail that fires
on noise gets ignored." As written they fire on noise roughly half the time.

Worst case, concretely: the 252 days ending **2026-08-24** — the window immediately
before the rail's first bar — has a volatility ratio of **2.20** against the registered
[0.60, 1.60]. That window would have FAILED outright on correct code.

## Why superseding here is not moving the goalposts

Moving goalposts means changing the bar **after seeing the outcome**. Neither condition
holds:

1. **Zero forward evidence exists.** The ledger had 2 rows when this was written. No
   statistic in the registration is computable from it.
2. **The miscalibration was measured on PAST data** — the spent slate's saved matrix,
   available before the bar was written. This is a check I should have run and did not.
   It was found by adversarial review of the rail, not by looking at a result I disliked.

## The commitment that keeps this honest

**This is the ONE recalibration.** It is made before evidence accumulates and its reason
is measured and recorded above. Once forward data exists, no further recalibration is
permitted — a second one, with a ledger in hand, would be the goalpost move this note
exists to distinguish itself from.

## What the replacement does differently

- Bands calibrated to the **empirical distribution over 14 independent calendar years**,
  padded 15%, rather than to an iid standard error.
- Volatility scored against the **median annual** volatility (10.77%), not the pooled
  figure, because the grade reads one year.
- Scope stated more narrowly and more honestly: these bands catch **gross breakage** —
  a sleeve that stops trading, one that drifts long-the-index, a sizing or leverage bug.
  They do **not** detect subtle drift, and no band scored on a single year could.
