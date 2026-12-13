# Systematic Trading Research

[![tests](https://github.com/thirdbrew/systematic-trading-research/actions/workflows/tests.yml/badge.svg)](https://github.com/thirdbrew/systematic-trading-research/actions/workflows/tests.yml)

A research codebase for a retail-scale systematic portfolio. 70/30 equity + trend following. A swing trading sleeve. And, the important bit, the statistical machinery that says whether either of those things is worth funding.

**51 modules. 14 test suites. ~24k lines of Python. 8 pre-registered hypotheses. 5 graded.**

**Four out of the five graded so far missed their bars.** The fifth, rebalance cadence, also prints FAIL, but the criteria were written the wrong way round, so this FAIL confirms its hypothesis ([`reports/rebalance_cadence_2026_08_grade.md`](reports/rebalance_cadence_2026_08_grade.md)). All 5 published here in full, with their pre-registrations and their verdicts intact. That's the point of this repository.

> **Research only.** No placing, routing, or previewing orders. No broker credentials. No account identifiers. No personal position data. Not here. Not in its history.

---

## Why this repo exists

Most published backtests are a selection artifact. You try 20 things. One prints a 1.4 Sharpe. You publish that one. The number is real. It's meaningless. Because the search that found it is invisible.

The goal of this project is to make that search visible. And to price it.

1. **Pre-register the hypothesis and pass/fail bar before you run the test.**
2. **Freeze the registration on a remote**. `prereg.py` won't grade a bar that's not
   committed and pushed. Because you can edit the bar if it's still sitting in your working tree after you've seen the result.
3. **Deflate for the number of things you tried.** `n_trials` is recorded in the
   registration and carried into the significance test.
4. **Publish the failures.** Four out of five graded registrations missed their bars. All
   five verdicts are in `reports/*_grade.md`.

The most useful artifact here is not a strategy. It's [`reports/swing_blend_2026_08_grade.md`](reports/swing_blend_2026_08_grade.md). It fails its own bar by 0.0057 Sharpe. And then argues against its author's interest that the criterion it *nearly* passed is the *least* robust of the three. Because two free construction choices move the result by more than the margin each.

---

## 1 · The 70/30 core allocation

[`monthly_signal.py`](monthly_signal.py) is the allocation rule being tested by these studies. It prints target weights. It doesn't place orders.

```
70%  EQUITY sleeve   50% RSP (equal-weight S&P 500)
                     50% MTUM (momentum), scaled down when momentum volatility is high

30%  TREND sleeve    trend-follow SPY / TLT / GLD / DBC / IEF
                     hold each only while it is above its 200-day moving average, else cash
```

Re-run on the first of the month. It prints target weights and dollar amounts. It doesn't place orders.

The supporting studies each ask: is this specific complication worth the trouble?

| Module | Question |
|---|---|
| [`diversify_test.py`](diversify_test.py) | Does the 70/30 split beat buy-and-hold on Sharpe, drawdown and consistency? |
| [`skfolio_cv.py`](skfolio_cv.py) | Does mean-variance optimisation beat fixed weights out-of-sample? |
| [`rebalance_cadence_test.py`](rebalance_cadence_test.py) | Does rebalance frequency matter? (registered → **FAIL**, 0/2) |
| [`risk_parity_test.py`](risk_parity_test.py) | Does risk parity beat the fixed split? |
| [`leverage_test.py`](leverage_test.py) · [`leverage_realistic_test.py`](leverage_realistic_test.py) | Does leverage survive realistic financing costs? |
| [`trend_ensemble_lab.py`](trend_ensemble_lab.py) · [`trend_plus_test.py`](trend_plus_test.py) | Does an ensemble of trend rules beat a single 200-day MA? |
| [`stack_test.py`](stack_test.py) | Return stacking: is the capital-efficiency claim real? |

### The result worth reading

`skfolio_cv.py` cross-validates portfolio optimisers against the fixed 70/30 split. Its first run put **99.8% into a cash proxy with 19.8 reported Sharpe**. All seven folds.

That wasn't a finding. It was a bug in how the problem was posed. Raw-return max-Sharpe always collapses to the lowest-volatility asset. A cash proxy has near-zero volatility with positive drift. It's worth being explicit about *why* it was caught. Cross-validation printed the same degenerate answer seven times. **A single backtest would have printed one seductive Sharpe of 19.8. And nothing to contradict it.**

Corrected. Optimising the three risk assets on returns in excess of cash. All methods land within **0.54pp CAGR and 0.12 Sharpe** of each other out-of-sample. But max-Sharpe requires you believe a VTI weight that swings the full 0→100% between adjacent quarters. Conclusion: the optimisation is buying nothing and costing trust. Better estimator is a flat 30% that never moves. Precisely *because* it doesn't move.

---

## 2 · The swing sleeve

16-cell slate of swing families. Pullback. Breakout. Donchian channel. Volatility compression. Backtested 2011 to 2026. Graded twice.

**Core engine.** [`swing_lib.py`](swing_lib.py) · [`swing_lab.py`](swing_lab.py) ·
[`swing_blend_lab.py`](swing_blend_lab.py) · [`paper_swing.py`](paper_swing.py)

There are three load-bearing modelling decisions in `swing_lib.py`. Each is the kind of thing that fails quietly rather than loudly:

- **T+1 settlement.** This is a cash account. You can't fund a day-*t* buy with proceeds from a day-*t* sale. Modelled with a pending-cash bucket. Not left as a comment.
- **One-bar execution delay.** Signals are computed on close of day *t*. Fill at open of day *t+1*. Entries and exits alike. A backtest that fills on the signal bar looks fine. It's wrong. `test_swing_lib.py` has a truncation-invariance canary that catches it.
- **Slot sizing is a share of equity. Not cash.** `cash / max_positions` looks identical to `equity / max_positions`. It's wrong. It pays 500/375/281/211 into a 4-slot $2,000 sleeve. Strands ~32% in the cash rate forever. Survived undetected through the full 16-cell slate. Because a flat price marks cash and stock to the same number.

**Both gradings failed. The second failure is more interesting.**

`swing_slate_2026_08` graded the cells standalone. **FAIL**. 1/3. This criterion was structurally blind to a low-beta diversifier. A sleeve can lose on its own and still improve a portfolio it's blended into. So `swing_blend_2026_08` re-graded all sixteen cells as 50/50 blends against the benchmark. **FAIL**. 0/3.

The registration for that retry is worth reading in full ([`reports/prereg/swing_blend_2026_08.json`](reports/prereg/swing_blend_2026_08.json)). Because of what it refuses to do:

- It keeps `n_trials = 16`. Not 1. The winning cell was *selected* from sixteen. So deflation still has to price sixteen. It would be a fiction to test it alone and claim one trial.
- It sets the significance bar at the conventional *t* ≥ 2.0. Even though it knows the prior estimate was 1.56. To clear a known 1.56 goalpost-fitting would set it at 1.5, "and it is exactly what a registration exists to prevent."
- It pins the risk-free convention up front. Because the previous registration didn't. And `rf=0` vs realised cash had given *opposite verdicts* on two of three criteria.
- It plainly states this is confirmatory work on data already seen. And "must never be quoted as" out-of-sample evidence.

Detectable floor at N=16 over 15 years is 0.61 Sharpe. Per [`power_budget.py`](power_budget.py). So the null result is **uninformative below true Sharpe ≈ 0.6**. And the write-up says so. Rather than claiming the strategies are dead.

---

## 3 · The analysis layer

This is the bit that generalises beyond trading.

**[`prereg.py`](prereg.py). Pre-registration. With a freeze gate.**
Registers a named hypothesis, its criteria and `n_trials` to a JSON record stamped with the git HEAD. `grade()` raises `NotFrozen` and exits non-zero if the registration isn't committed and pushed. You can't grade against a bar you could still edit.

**[`stats_lib.py`](stats_lib.py). Multiple-testing machinery.**
Hansen's SPA. White's Reality Check. StepM. Model Confidence Set. Bootstrap Sharpe confidence intervals (via `arch`). Written because pre-registration is the retail-scale substitute for a deflated Sharpe. And the two work better together.

**[`power_budget.py`](power_budget.py). What *can* a test detect?**
Computes the minimum true Sharpe a given (N trials, window length) design can resolve. Run before registering. So you never run a test that can't answer its question.

**[`panel_freeze.py`](panel_freeze.py) · [`build_frozen_panel.py`](build_frozen_panel.py): reproducibility.**
Freezes the price panel to a content hash. So a re-run can't silently pick up revised vendor data.

**[`universe.py`](universe.py) · [`crsp_universe.py`](crsp_universe.py): survivorship bias.**
Point-in-time S&P 500 membership from a vendored, offline [dataset](https://github.com/fja05680/sp500) (MIT). So a screen and a backtest can never disagree on what was in the index on a given day. Pulling this at runtime would make every historical result depend on whatever upstream looked like that morning.

**[`robustness.py`](robustness.py) · [`rolling_test.py`](rolling_test.py) · [`breaks.py`](breaks.py)**
Parameter-neighbourhood sweeps. Rolling-window stability. Change-point detection (`ruptures`). Three different ways to ask: is this result a regime artifact?

**[`placer_lib.py`](placer_lib.py). An order rail that can't place an order.**
Design exercise in fail-closed engineering. `submit_order` raises `NotImplementedError` by construction. No API client. No credential path in the module at all. But around that core still implements a kill switch that treats an *unreadable* halt file as engaged. Snapshot staleness limits. Future-clock-skew refusal. Settled-cash model. Won't spend unsettled proceeds. `test_placer_lib.py` asserts no environment lookup in the module: "there is no secret to look up."

---

## Running it

```bash
pip install -r requirements.txt
python monthly_signal.py --budget 10000
```

```bash
python -c "import glob,subprocess,sys; sys.exit(max(subprocess.call([sys.executable,t]) for t in sorted(glob.glob('test_*.py'))))"
```

Tests are plain executable scripts. No need for a test runner. Each prints `PASS`/`FAIL` per assertion. And exits non-zero on failure. Several checks skip on non-Windows hosts or a clean checkout (live-state files are absent by design). And say so explicitly. Rather than passing vacuously.

Requires Python 3.9+. `numpy`. `pandas`. `yfinance`. Plus `arch` (bootstrap tests). `ruptures` (change-point detection). `pyxirr` (money-weighted return).

---

## What is deliberately not here

The private, operational half of this system. Broker synchronisation. Daily brief. Portfolio state. Trade journal. Double-entry ledger. Not published. Those files have account identifiers. Live positions. No research value.

So some modules reference state files (`portfolio.csv`, `config.json`) that a clean checkout won't contain. Research paths don't need them. Where a test exercises one, it constructs a synthetic fixture.

## License

MIT. See [LICENSE](LICENSE). Vendored index-membership data is MIT from [fja05680/sp500](https://github.com/fja05680/sp500).

**This is not investment advice.** Four out of five graded registrations missed their bars. The fifth printed FAIL. Because its criteria were written the wrong way round. Which confirms its hypothesis.
