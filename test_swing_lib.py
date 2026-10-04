#!/usr/bin/env python
"""Tests for swing_lib.py. Run: python test_swing_lib.py (not pytest).

Offline and deterministic: no network, no yfinance, synthetic bars only.

The load-bearing tests are the T+1 settlement case and the truncation-invariance
canary. A swing backtest that fills on the signal bar passes eyeball review every
time and is wrong every time; the canary is what catches it.
"""
import sys

import numpy as np
import pandas as pd

import swing_lib as sl

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


def test_ledger():
    print("\n[1] cash ledger, T+1 settlement")
    d0 = pd.Timestamp("2020-01-02")
    d1 = pd.Timestamp("2020-01-03")

    led = sl.CashLedger(1000.0)
    check("starts settled", led.settled == 1000.0 and led.total == 1000.0)

    led.debit(400.0)
    check("debit reduces settled", abs(led.settled - 600.0) < 1e-9)

    # sale on d0 settles on d1
    led.credit_unsettled(500.0, settles_on=d1)
    check("unsettled is in total, not in settled",
          abs(led.settled - 600.0) < 1e-9 and abs(led.total - 1100.0) < 1e-9)

    # THE case: that cash cannot fund a same-day buy
    raised = False
    try:
        led.debit(700.0)
    except ValueError:
        raised = True
    check("unsettled cash CANNOT fund a same-day buy", raised)

    led.settle(d0)
    check("settling on d0 does not release d1 money", abs(led.settled - 600.0) < 1e-9)

    led.settle(d1)
    check("settling on d1 releases it", abs(led.settled - 1100.0) < 1e-9)
    led.debit(700.0)
    check("and now it spends", abs(led.settled - 400.0) < 1e-9)

    # accrue() on settled + pending; interest lands in settled
    d2 = pd.Timestamp("2020-01-04")
    led2 = sl.CashLedger(600.0)
    led2.credit_unsettled(500.0, settles_on=d2)
    check("accrue: setup has settled=600, pending=500",
          abs(led2.settled - 600.0) < 1e-9 and abs(led2.total - 1100.0) < 1e-9)
    daily_rate = 0.01
    led2.accrue(daily_rate)
    interest_accrued = daily_rate * 1100.0
    check("accrue: interest on total is spendable",
          abs(led2.settled - (600.0 + interest_accrued)) < 1e-9,
          "expected settled=%.2f, got %.2f" % (600.0 + interest_accrued, led2.settled))
    check("accrue: would fail if base were settled alone",
          abs(led2.total - (1100.0 + interest_accrued)) < 1e-9)


def test_costs():
    print("\n[2] cost model")
    # 10bp ROUND TRIP means 5bp per leg
    one_leg = sl.leg_cost(1000.0, 10.0)
    check("one leg of a 10bp round trip is 5bp", abs(one_leg - 0.50) < 1e-12,
          "got %r" % one_leg)
    check("both legs sum to the round trip", abs(2 * one_leg - 1.00) < 1e-12)
    check("cost scales with notional", abs(sl.leg_cost(2000.0, 10.0) - 1.00) < 1e-12)


def test_cash_rate():
    print("\n[3] cash rate from ^IRX")
    # ^IRX is quoted as an annualised PERCENT: 3.63 means 3.63%
    check("3.63 pct -> daily", abs(sl.daily_cash_rate(3.63) - 0.0363 / 252.0) < 1e-15)
    check("zero stays zero", sl.daily_cash_rate(0.0) == 0.0)
    # ^IRX printed negative on a handful of days in 2015 and 2020
    check("negative clamps to zero", sl.daily_cash_rate(-0.105) == 0.0)
    check("nan clamps to zero", sl.daily_cash_rate(float("nan")) == 0.0)


def test_signals():
    print("\n[4] signal primitives")
    idx = pd.date_range("2020-01-01", periods=10, freq="D")

    # prior_high / prior_low EXCLUDE today -- the spec is explicit about this
    s = pd.Series([1., 2., 3., 4., 5., 6., 7., 8., 9., 10.], index=idx)
    ph = sl.prior_high(s, 2)
    check("prior_high excludes today", ph.tolist()[2:5] == [2.0, 3.0, 4.0],
          "got %r" % ph.tolist()[2:5])
    pl = sl.prior_low(s, 2)
    check("prior_low excludes today", pl.tolist()[2:5] == [1.0, 2.0, 3.0])

    # a strictly rising series never breaks out ABOVE its own prior high by
    # equality alone -- the rule is close > prior_high, not >=
    check("rising series does break out", bool((s > ph).iloc[3]))
    flat = pd.Series([5.0] * 10, index=idx)
    check("flat series never breaks out", not bool((flat > sl.prior_high(flat, 2)).iloc[5:].any()))

    # RSI(2): a monotonically rising series has no losses -> RSI 100
    r_up = sl.rsi(s, 2)
    check("RSI is 100 with no down days", abs(float(r_up.iloc[-1]) - 100.0) < 1e-9,
          "got %r" % float(r_up.iloc[-1]))
    r_dn = sl.rsi(s.iloc[::-1].reset_index(drop=True).set_axis(idx), 2)
    check("RSI is 0 with no up days", abs(float(r_dn.iloc[-1]) - 0.0) < 1e-9,
          "got %r" % float(r_dn.iloc[-1]))
    check("RSI is bounded 0..100", bool(((r_up.dropna() >= 0) & (r_up.dropna() <= 100)).all()))
    flat_rsi = sl.rsi(pd.Series([5.0] * 10, index=idx), 2)
    check("RSI is 100 on a fully flat window (0/0, the case the guard exists for)",
          abs(float(flat_rsi.iloc[-1]) - 100.0) < 1e-9,
          "got %r" % float(flat_rsi.iloc[-1]))

    # sma
    check("sma(3) of 1..10", abs(float(sl.sma(s, 3).iloc[-1]) - 9.0) < 1e-9)

    # vol_percentile: a series whose vol collapses at the end ranks low
    rng = np.random.default_rng(0)
    noisy = np.concatenate([rng.normal(0, 0.03, 400), rng.normal(0, 0.001, 60)])
    px = pd.Series(100 * np.exp(np.cumsum(noisy)),
                   index=pd.date_range("2020-01-01", periods=460, freq="B"))
    vp = sl.vol_percentile(px, 20, 252)
    check("vol percentile collapses in the quiet tail", float(vp.iloc[-1]) < 20.0,
          "got %r" % float(vp.iloc[-1]))
    probe = 300
    vp_full = sl.vol_percentile(px, 20, 252)
    vp_trunc = sl.vol_percentile(px.iloc[:probe + 1], 20, 252)
    check("vol_percentile is causal (interior value survives truncation)",
          abs(float(vp_full.iloc[probe]) - float(vp_trunc.iloc[probe])) < 1e-9,
          "full %r vs truncated %r" % (float(vp_full.iloc[probe]), float(vp_trunc.iloc[probe])))

    # shock: needs BOTH the return and the volume condition
    c = pd.Series([100.0] * 60 + [106.0], index=pd.date_range("2020-01-01", periods=61, freq="B"))
    v_hi = pd.Series([1000.0] * 60 + [5000.0], index=c.index)
    v_lo = pd.Series([1000.0] * 60 + [1000.0], index=c.index)
    check("shock fires on gap + volume", bool(sl.shock(c, v_hi, 0.05, 2.0, 50).iloc[-1]))
    check("shock does NOT fire without volume", not bool(sl.shock(c, v_lo, 0.05, 2.0, 50).iloc[-1]))
    c_small = pd.Series([100.0] * 60 + [102.0], index=c.index)
    check("shock does NOT fire on a small gap",
          not bool(sl.shock(c_small, v_hi, 0.05, 2.0, 50).iloc[-1]))


def _synthetic_panel(n_days=700, n_tickers=6, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n_days, freq="B")
    cols = ["T%d" % i for i in range(n_tickers)]
    steps = rng.normal(0.0004, 0.02, size=(n_days, n_tickers))
    closes = pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=cols)
    opens = closes.shift(1).fillna(closes.iloc[0])
    volumes = pd.DataFrame(rng.lognormal(12, 0.4, size=(n_days, n_tickers)),
                           index=idx, columns=cols)

    # PD's entry signal (shock() in swing_lib.py) requires a same-bar >=5%
    # close-to-close return AND volume >= 2x its trailing median. Drawing
    # volume i.i.d. of price -- as above -- makes that joint condition a
    # near-impossibility: 0/4200 ticker-days on the 700-day panel, 1/3600 on
    # the 600-day panel, shared across all four PD_n* cells. Correlate
    # volume with big up-moves so the shock signal fires with real, repeated
    # frequency. This only touches PD: PB, DC, and VC entries read closes
    # only, never volumes, so they are bit-for-bit unaffected by this change.
    # Seeded and deterministic, same as the rest of the panel.
    big_up = closes.pct_change() >= 0.05
    volumes = volumes * (1.0 + 9.0 * big_up.astype(float))

    return opens, closes, volumes


def _corr(a, b):
    """Correlation over every finite (a, b) pair in two aligned frames."""
    x = a.to_numpy(dtype=float).ravel()
    y = b.to_numpy(dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])


def test_families():
    print("\n[5] family construction")
    _, closes, volumes = _synthetic_panel()
    fams = sl.build_families(closes, volumes)

    check("exactly 16 cells", len(fams) == 16, "got %d" % len(fams))
    groups = sorted(set(f.group for f in fams))
    check("four groups", groups == ["DC", "PB", "PD", "VC"], "got %r" % groups)
    for g in ("PB", "PD", "DC", "VC"):
        check("%s has 4 cells" % g, sum(1 for f in fams if f.group == g) == 4)
    check("keys are unique", len(set(f.key for f in fams)) == 16)

    for f in fams:
        check("%s entry is boolean" % f.key, f.entry.dtypes.eq(bool).all())
        check("%s entry matches panel shape" % f.key, f.entry.shape == closes.shape)
        check("%s has an exit rule" % f.key,
              (f.exit_flag is not None) or (f.max_hold is not None))
        check("%s rank has no inf" % f.key, not np.isinf(f.rank.to_numpy(dtype=float)).any())

    # PB must respect its 200d trend filter: no entry while below the 200d SMA
    pb = [f for f in fams if f.key == "PB_k10"][0]
    below = closes < sl.sma(closes, 200)
    check("PB never enters below the 200d SMA",
          not bool((pb.entry & below).to_numpy().any()))

    # PD is a fixed-hold family: no price exit, a time-stop only
    for n in (10, 20, 40, 60):
        pd_cell = [f for f in fams if f.key == "PD_n%d" % n][0]
        check("PD_n%d has no price exit" % n, pd_cell.exit_flag is None)
        check("PD_n%d holds %d bars" % (n, n), pd_cell.max_hold == n)

    # DC has NO time-stop (position trades, not swing)
    for n in (20, 50, 100, 200):
        dc = [f for f in fams if f.key == "DC_n%d" % n][0]
        check("DC_n%d has no time-stop" % n, dc.max_hold is None)

    # Rank direction: higher is better. Verify correlation with underlying quantities.
    pb = [f for f in fams if f.group == "PB"][0]
    c = _corr(pb.rank, sl.rsi(closes, 2))
    check("PB ranks the MOST oversold highest (rank falls as RSI rises)", c < -0.99,
          "corr %r" % c)

    vc = [f for f in fams if f.group == "VC"][0]
    c = _corr(vc.rank, sl.vol_percentile(closes, 20, 252))
    check("VC ranks the TIGHTEST squeeze highest", c < -0.99, "corr %r" % c)

    pd_cell = [f for f in fams if f.group == "PD"][0]
    c = _corr(pd_cell.rank, closes.pct_change())
    check("PD ranks the BIGGEST pop highest", c > 0.99, "corr %r" % c)

    dc = [f for f in fams if f.key == "DC_n20"][0]
    c = _corr(dc.rank, closes / sl.prior_high(closes, 20) - 1.0)
    check("DC ranks the LARGEST breakout margin highest", c > 0.99, "corr %r" % c)


def test_engine():
    print("\n[6] engine")
    opens, closes, volumes = _synthetic_panel()
    irx = pd.Series(3.0, index=closes.index)
    fam = sl.build_families(closes, volumes)[1]   # PB_k10

    eq = sl.run_family(opens, closes, volumes, irx, fam, sleeve=2000.0)
    check("equity is a Series over the panel", isinstance(eq, pd.Series) and len(eq) == len(closes))
    check("equity starts at the sleeve", abs(float(eq.iloc[0]) - 2000.0) < 1.0,
          "got %r" % float(eq.iloc[0]))
    check("equity never goes negative", bool((eq > 0).all()))
    check("equity has no NaN", not bool(eq.isna().any()))

    # cash-only family: no entries at all -> equity must be EXACTLY the
    # compounded cash rate, nothing more, nothing less. Pinned to the closed
    # form rather than a loose band: 700 bars at 3.0% compounds to +8.7%,
    # which is not "small," so any tolerance band either misses real P&L
    # leakage or is wrong about what "small" means. Exact beats loose.
    never = sl.Family("NEVER", "PB",
                      pd.DataFrame(False, index=closes.index, columns=closes.columns),
                      pd.DataFrame(0.0, index=closes.index, columns=closes.columns),
                      None, 5)
    eq_cash = sl.run_family(opens, closes, volumes, irx, never, sleeve=2000.0)
    expected = 2000.0 * (1.0 + 0.03 / 252.0) ** len(closes)
    final = float(eq_cash.iloc[-1])
    check("a no-entry family earns EXACTLY the compounded cash rate and nothing else",
          abs(final - expected) < 0.01,
          "expected %r got %r" % (expected, final))

    # position cap
    _, n_max = sl.run_family(opens, closes, volumes, irx, fam, sleeve=2000.0,
                             return_max_positions=True)
    check("never exceeds 4 concurrent positions", n_max <= 4, "peaked at %d" % n_max)

    # costs must bite: a higher cost assumption cannot produce a better result
    eq_cheap = sl.run_family(opens, closes, volumes, irx, fam, cost_bps=0.0)
    eq_dear = sl.run_family(opens, closes, volumes, irx, fam, cost_bps=50.0)
    check("higher costs never help", float(eq_dear.iloc[-1]) <= float(eq_cheap.iloc[-1]) + 1e-9)

    # stats out-parameter: a family known to trade (PB_k10 on the synthetic
    # panel) must report real activity, and exits can never outrun entries.
    st = {}
    sl.run_family(opens, closes, volumes, irx, fam, sleeve=2000.0, stats=st)
    check("stats: a trading family reports entries > 0", st.get("entries", 0) > 0,
          "got %r" % st)
    check("stats: exits <= entries", st["exits"] <= st["entries"],
          "entries=%r exits=%r" % (st["entries"], st["exits"]))
    check("stats: exposure is a fraction in [0, 1]",
          0.0 <= st["exposure"] <= 1.0, "got %r" % st["exposure"])

    # --- time-stop exactness: bars_held must trip max_hold at exactly max_hold,
    # not one bar early or late. Single ticker, max_positions=1, opens==closes,
    # a hand-verified price path. Entry signal fires once on day 2's close; the
    # position buys at day 3's open (100.0, all $2000 of a 1-slot sleeve, so
    # shares = 20 exactly), is marked through days 3-5 (bars_held 1, 2, 3), and
    # its exit is queued when bars_held reaches max_hold=3 at day 5's close,
    # filling at day 6's open (111.0). Day 7 onward uses a DIFFERENT price
    # (130.0) than day 6, so a one-bar-late exit (bars_held > max_hold instead
    # of >=) lands on a different, non-overlapping equity value -- not a
    # rounding blur. Verified by running the real run_family() before writing
    # this assertion, not by hand arithmetic alone (round 1 of this build
    # shipped a hand-derived tolerance that turned out to be wrong).
    ts_dates = pd.date_range("2022-01-01", periods=10, freq="D")
    ts_opens = pd.DataFrame(100.0, index=ts_dates, columns=["A"])
    ts_closes = pd.DataFrame(100.0, index=ts_dates, columns=["A"])
    ts_volumes = pd.DataFrame(1.0, index=ts_dates, columns=["A"])
    ts_price = {0: 100.0, 1: 100.0, 2: 100.0, 3: 100.0, 4: 105.0, 5: 108.0,
                6: 111.0, 7: 130.0, 8: 130.0, 9: 130.0}
    for i, d in enumerate(ts_dates):
        ts_opens.loc[d, "A"] = ts_price[i]
        ts_closes.loc[d, "A"] = ts_price[i]
    ts_entry = pd.DataFrame(False, index=ts_dates, columns=["A"])
    ts_entry.loc[ts_dates[2], "A"] = True
    ts_rank = pd.DataFrame(1.0, index=ts_dates, columns=["A"])
    ts_fam = sl.Family("TIMESTOP", "PB", ts_entry, ts_rank, None, 3)
    ts_irx = pd.Series(0.0, index=ts_dates)
    ts_stats = {}
    eq_ts = sl.run_family(ts_opens, ts_closes, ts_volumes, ts_irx, ts_fam,
                          sleeve=2000.0, max_positions=1, cost_bps=0.0, stats=ts_stats)
    expected_ts = [2000.0, 2000.0, 2000.0, 2000.0, 2100.0, 2160.0, 2220.0,
                   2220.0, 2220.0, 2220.0]
    got_ts = [float(v) for v in eq_ts.tolist()]
    check("time-stop exits after EXACTLY max_hold bars, not one more or one fewer",
          all(abs(g - e) < 1e-9 for g, e in zip(got_ts, expected_ts)),
          "expected %r got %r" % (expected_ts, got_ts))
    # a counter that cannot distinguish one trade from many is not worth
    # reporting: this fixture has exactly one entry and one exit, no more.
    check("stats: single-hold fixture reports exactly one entry",
          ts_stats.get("entries") == 1, "got %r" % ts_stats)
    check("stats: single-hold fixture reports exactly one exit",
          ts_stats.get("exits") == 1, "got %r" % ts_stats)

    # --- non-finite prices: the mark fallback, the carried-exit path, and the
    # position cap that is only load-bearing because of that path. Three
    # tickers, max_positions=2. A buys first, B second, filling both slots.
    # A's exit is flagged from day 2 onward. On day 3, BOTH A's open and close
    # are NaN: the open makes the queued exit fail to fill (the "cannot fill,
    # carry it" branch puts A back in positions), and the close makes the
    # mark fall back to entry_price. That same day, a third candidate C --
    # queued the day before, when step 7 optimistically assumed A's exit
    # would free a slot -- is up for entry. With A carried back, positions is
    # already at the cap of 2 and C has real settled cash available (checked
    # separately with a standalone reimplementation that strips the step-3
    # guard: peak positions goes from 2 to 3 without it), so the step-3 guard
    # is the ONLY thing stopping a 3rd position here.
    nan_dates = pd.date_range("2023-01-01", periods=7, freq="D")
    nan_cols = ["A", "B", "C"]
    nan_opens = pd.DataFrame(100.0, index=nan_dates, columns=nan_cols)
    nan_closes = pd.DataFrame(100.0, index=nan_dates, columns=nan_cols)
    nan_volumes = pd.DataFrame(1.0, index=nan_dates, columns=nan_cols)
    nan_opens.loc[nan_dates[3], "A"] = float("nan")
    nan_closes.loc[nan_dates[3], "A"] = float("nan")
    nan_entry = pd.DataFrame(False, index=nan_dates, columns=nan_cols)
    nan_entry.loc[nan_dates[0], "A"] = True
    nan_entry.loc[nan_dates[1], "B"] = True
    nan_entry.loc[nan_dates[2], "C"] = True
    nan_rank = pd.DataFrame(1.0, index=nan_dates, columns=nan_cols)
    nan_exit = pd.DataFrame(False, index=nan_dates, columns=nan_cols)
    nan_exit.loc[nan_dates[2]:, "A"] = True
    nan_fam = sl.Family("NANTEST", "PB", nan_entry, nan_rank, nan_exit, None)
    nan_irx = pd.Series(0.0, index=nan_dates)
    eq_nan, n_max_nan = sl.run_family(nan_opens, nan_closes, nan_volumes, nan_irx,
                                      nan_fam, sleeve=2000.0, max_positions=2,
                                      cost_bps=0.0, return_max_positions=True)
    check("equity stays finite through a non-finite open/close day",
          bool(np.isfinite(eq_nan.to_numpy(dtype=float)).all()))
    check("position cap still holds when a carried exit tempts a 3rd entry",
          n_max_nan <= 2, "peaked at %d" % n_max_nan)

    # --- members: the point-in-time survivorship filter. One ticker, one
    # entry signal. Excluding the ticker on the day its signal is read must
    # stop it from ever being held; passing members=None must let it in. Using
    # return_max_positions rather than reading the equity curve makes this an
    # exact, unambiguous 0-vs-1 comparison -- the difference is the proof.
    mem_dates = pd.date_range("2024-01-01", periods=5, freq="D")
    mem_opens = pd.DataFrame(100.0, index=mem_dates, columns=["X"])
    mem_closes = pd.DataFrame(100.0, index=mem_dates, columns=["X"])
    mem_volumes = pd.DataFrame(1.0, index=mem_dates, columns=["X"])
    mem_entry = pd.DataFrame(False, index=mem_dates, columns=["X"])
    mem_entry.loc[mem_dates[0], "X"] = True
    mem_rank = pd.DataFrame(1.0, index=mem_dates, columns=["X"])
    mem_fam = sl.Family("MEMTEST", "PB", mem_entry, mem_rank, None, 3)
    mem_irx = pd.Series(0.0, index=mem_dates)

    _, n_excluded = sl.run_family(mem_opens, mem_closes, mem_volumes, mem_irx,
                                  mem_fam, sleeve=2000.0, cost_bps=0.0,
                                  members={mem_dates[0]: set()},
                                  return_max_positions=True)
    check("members filter excludes a ticker that would otherwise enter",
          n_excluded == 0, "peaked at %d" % n_excluded)

    _, n_included = sl.run_family(mem_opens, mem_closes, mem_volumes, mem_irx,
                                  mem_fam, sleeve=2000.0, cost_bps=0.0,
                                  members=None, return_max_positions=True)
    check("without a members filter, the same ticker IS entered",
          n_included == 1, "peaked at %d" % n_included)


def test_lookahead():
    print("\n[7] lookahead canary -- truncation invariance")
    opens, closes, volumes = _synthetic_panel(n_days=600)
    irx = pd.Series(3.0, index=closes.index)
    cut = 400

    for fam in sl.build_families(closes, volumes):
        full = sl.run_family(opens, closes, volumes, irx, fam)

        # Replace EVERYTHING after the cut with garbage. A causal strategy's
        # equity curve up to the cut cannot notice.
        rng = np.random.default_rng(99)
        c2 = closes.copy()
        o2 = opens.copy()
        v2 = volumes.copy()
        noise = rng.normal(0, 1, size=(len(closes) - cut, closes.shape[1]))
        c2.iloc[cut:] = 500 * np.exp(np.cumsum(noise, axis=0))
        o2.iloc[cut:] = c2.iloc[cut:].to_numpy()
        v2.iloc[cut:] = 1.0

        fam2 = [f for f in sl.build_families(c2, v2) if f.key == fam.key][0]
        trunc = sl.run_family(o2, c2, v2, irx, fam2)

        same = np.allclose(full.iloc[:cut - 1].to_numpy(),
                           trunc.iloc[:cut - 1].to_numpy(), rtol=1e-9, atol=1e-9)
        check("%s is causal (future data cannot change the past)" % fam.key, same)


def test_settlement_blocks_a_real_trade():
    print("\n[8] T+1 actually binds inside the engine")
    # One ticker, one slot: a sell and a buy signal on consecutive bars means
    # the buy CANNOT fill the next morning, because the proceeds are unsettled.
    idx = pd.date_range("2021-01-04", periods=8, freq="B")
    closes = pd.DataFrame({"A": [10.0] * 8, "B": [10.0] * 8}, index=idx)
    opens = closes.copy()
    volumes = pd.DataFrame(1000.0, index=idx, columns=["A", "B"])
    irx = pd.Series(0.0, index=idx)

    entry = pd.DataFrame(False, index=idx, columns=["A", "B"])
    entry.iloc[0, 0] = True      # buy A -> fills bar 1
    entry.iloc[2, 1] = True      # signal B on bar 2 -> tries to fill bar 3
    xflag = pd.DataFrame(False, index=idx, columns=["A", "B"])
    xflag.iloc[2, 0] = True      # sell A on bar 2 -> fills bar 3, settles bar 4

    fam = sl.Family("T1", "PB", entry,
                    pd.DataFrame(1.0, index=idx, columns=["A", "B"]), xflag, None)
    stt = {}
    eq = sl.run_family(opens, closes, volumes, irx, fam, sleeve=1000.0, max_positions=1,
                       stats=stt)
    check("equity survives the blocked entry", bool((eq > 0).all()))

    # This fixture is the one place in the suite where queued and executed
    # actually diverge: A is queued and fills (1 executed entry), B is queued
    # and then starved by T+1 (1 more queued entry that never fills). A naive
    # "count on queue" implementation would report entries == 2 here; a naive
    # implementation that forgets to count the starve would report
    # starved_entries == 0. Both are wrong, and this fixture is what catches
    # either mistake -- unlike the single-hold time-stop fixture, where every
    # queued entry happens to fill and the two counts coincide by construction.
    check("stats: exactly one entry actually filled (A; B was starved, not filled)",
          stt.get("entries") == 1, "got %r" % stt)
    check("stats: exactly one entry was starved by T+1 (B)",
          stt.get("starved_entries") == 1, "got %r" % stt)
    check("stats: exactly one exit executed (A's sale)",
          stt.get("exits") == 1, "got %r" % stt)

    # Closed form. One round trip in A and NOTHING else: the B entry is starved
    # because A's proceeds are still unsettled on the bar B would have filled.
    #   outlay  = shares * px * (1 + c) = the whole sleeve, so settled -> 0
    #   proceeds= shares * px * (1 - c) = sleeve * (1 - c) / (1 + c)
    # with c = cost_bps / 2 / 10000 = 0.0005 at the 10bp default.
    #
    # This is deliberately EXACT rather than a band. The earlier version asserted
    # |eq - 1000| < 1.0, which passed by 0.0004 -- four ten-thousandths of headroom
    # on a test whose whole job is to detect a settlement bypass. Under a bypass B
    # DOES fill, carrying a second cost leg, and equity lands near 998.51: the exact
    # form below rejects that by ~0.49 against a 0.01 tolerance, a ~49x margin.
    c = 10.0 / 2.0 / 10000.0
    expected = 1000.0 * (1.0 - c) / (1.0 + c)
    check("T+1 starved the second entry: exactly one round trip, no second cost leg",
          abs(float(eq.iloc[-1]) - expected) < 0.01,
          "expected %r got %r" % (expected, float(eq.iloc[-1])))


def test_sizing_deploys_the_sleeve():
    print("\n[9] entries size off EQUITY, not cash")
    # Four slots, four simultaneous signals, one all-cash sleeve.
    #
    # Sizing off CASH pays 500 / 375 / 281.25 / 210.9375 -- 68.36% of the
    # sleeve -- and parks the other 31.64% in the cash rate for good. Sizing
    # off EQUITY pays 500 four times and deploys all of it.
    #
    # Equity ALONE cannot tell those apart while the price is flat: cash and
    # stock mark to the same number. So the price steps up AFTER the fill
    # bar. A fully deployed sleeve tracks the step 1:1; an underdeployed one
    # lags by exactly the idle fraction. That step is the whole fixture.
    idx = pd.date_range("2020-01-02", periods=4, freq="B")
    tickers = ["A", "B", "C", "D"]
    px = pd.DataFrame(100.0, index=idx, columns=tickers)
    px.iloc[2:] = 110.0                       # step AFTER the bar-1 fill
    opens = px.copy()
    closes = px.copy()
    volumes = pd.DataFrame(1e6, index=idx, columns=tickers)
    irx = pd.Series(0.0, index=idx)           # no interest: isolate the sizing

    entry = pd.DataFrame(False, index=idx, columns=tickers)
    entry.iloc[0] = True                      # all four signal bar 0 -> fill bar 1
    rank = pd.DataFrame(1.0, index=idx, columns=tickers)
    xflag = pd.DataFrame(False, index=idx, columns=tickers)
    fam = sl.Family("SIZE", "PB", entry, rank, xflag, None)

    stt = {}
    eq = sl.run_family(opens, closes, volumes, irx, fam, sleeve=2000.0,
                       max_positions=4, cost_bps=0.0, stats=stt)
    check("sizing: all four slots fill on the same bar",
          stt.get("entries") == 4, "got %r" % stt)
    check("sizing: none of the four was starved", stt.get("starved_entries") == 0,
          "got %r" % stt)

    # Closed form at zero cost: 2000 / 4 = 500 a slot, 5 shares each at 100.0,
    # 20 shares total and zero cash left. Bar 2 marks at 110.0 -> 20 * 110.
    # Cash-based sizing holds 13.671875 shares plus 632.8125 idle and lands on
    # 2136.72 -- a 63.28 gap against a 0.01 tolerance, ~6,300x the margin.
    check("sizing: the whole sleeve is deployed, so equity tracks the step 1:1",
          abs(float(eq.iloc[2]) - 2200.0) < 0.01,
          "expected 2200.0 got %r (cash-based sizing lands near 2136.72)"
          % float(eq.iloc[2]))


def test_journal_is_read_only():
    print("\n[10] the journal recorder observes and does not participate")
    # paper_swing.py reads engine state through `journal=`. If passing that list
    # could change ANY number the engine produces, the live rail and the graded
    # backtest would be running different code -- the exact divergence the
    # no-second-implementation rule exists to prevent. So: same inputs, once
    # with a journal and once without, must agree to the last bit.
    idx = pd.date_range("2020-01-02", periods=12, freq="B")
    tickers = ["A", "B", "C"]
    rng = np.random.default_rng(7)
    px = pd.DataFrame(100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, (12, 3)), axis=0),
                      index=idx, columns=tickers)
    opens, closes = px.copy(), px * 1.001
    volumes = pd.DataFrame(1e6, index=idx, columns=tickers)
    irx = pd.Series(4.0, index=idx)

    entry = pd.DataFrame(False, index=idx, columns=tickers)
    entry.iloc[1] = True
    entry.iloc[6, 0] = True
    rank = pd.DataFrame(np.arange(36.0).reshape(12, 3), index=idx, columns=tickers)
    xflag = pd.DataFrame(False, index=idx, columns=tickers)
    xflag.iloc[4] = True
    fam = sl.Family("JNL", "DC", entry, rank, xflag, None)

    st_a, st_b = {}, {}
    eq_plain = sl.run_family(opens, closes, volumes, irx, fam, sleeve=2000.0,
                             max_positions=2, cost_bps=10.0, stats=st_a)
    jnl = []
    eq_jnl = sl.run_family(opens, closes, volumes, irx, fam, sleeve=2000.0,
                           max_positions=2, cost_bps=10.0, stats=st_b, journal=jnl)

    check("journal does not move equity by even one bit",
          eq_plain.equals(eq_jnl), "series differ")
    check("journal does not move the stats", st_a == st_b,
          "%r vs %r" % (st_a, st_b))
    check("one journal row per bar", len(jnl) == len(idx),
          "got %d for %d bars" % (len(jnl), len(idx)))
    check("journal equity matches the returned series",
          all(abs(r["equity"] - float(eq_jnl.iloc[i])) < 1e-12
              for i, r in enumerate(jnl)))
    check("journal entry count reconciles with stats",
          sum(r["entries_today"] for r in jnl) == st_b["entries"],
          "%d vs %r" % (sum(r["entries_today"] for r in jnl), st_b.get("entries")))
    check("journal exit count reconciles with stats",
          sum(r["exits_today"] for r in jnl) == st_b["exits"])
    check("held list length always equals n_positions",
          all(len(r["held"]) == r["n_positions"] for r in jnl))


def main():
    print("swing_lib tests")
    test_ledger()
    test_costs()
    test_cash_rate()
    test_signals()
    test_families()
    test_engine()
    test_lookahead()
    test_settlement_blocks_a_real_trade()
    test_sizing_deploys_the_sleeve()
    test_journal_is_read_only()
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
