"""Swing sleeve harness: cash ledger, costs, signals, families, backtest engine.

Registered design: docs/superpowers/specs/2026-08-25-swing-sleeve-design.md

Three things in here are load-bearing and easy to get quietly wrong:

  1. T+1 SETTLEMENT. This is a cash account. Proceeds from a day-t sale cannot
     fund a day-t buy -- doing it is a Good Faith Violation. CashLedger models
     that with a pending bucket rather than leaving it as a comment, which is
     what the earlier daily-strategy work did.

  2. ONE-BAR EXECUTION DELAY. Signals are computed on the CLOSE of day t and
     filled at the OPEN of day t+1, entries and exits alike. A backtest that
     fills on the signal bar looks fine and is wrong. test_swing_lib.py carries
     a truncation-invariance canary that catches it.

  3. SLOT SIZING IS A SHARE OF EQUITY, NOT OF CASH. `equity / max_positions`,
     where equity is cash plus held positions marked at the open being traded.
     `cash / max_positions` looks identical and is wrong: it pays 500/375/281/211
     into a 4-slot $2,000 sleeve and strands ~32% in the cash rate forever. It
     went undetected through a full 16-cell slate because a flat price marks
     cash and stock to the same number -- only a price move after the fill bar
     separates them, which is what the sizing test does.

The results in reports/swing_slate_2026_08_grade.md were produced BEFORE item 3
was fixed. That registration is spent; re-running this module does not re-grade
it. See HANDOFF.md section 4.14.

Console output is ASCII only; every file write passes encoding="utf-8".
"""

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# cash
# --------------------------------------------------------------------------

class CashLedger(object):
    """Cash account with T+1 settlement.

    settled  -- spendable today
    pending  -- {settlement_date: amount}, not spendable until settle() passes it
    """

    def __init__(self, starting_cash):
        self.settled = float(starting_cash)
        self._pending = {}

    def settle(self, date):
        """Release everything due on or before `date`. Call once per bar, first."""
        due = [d for d in self._pending if d <= date]
        for d in due:
            self.settled += self._pending.pop(d)

    def debit(self, amount):
        amount = float(amount)
        if amount > self.settled + 1e-9:
            raise ValueError(
                "insufficient SETTLED cash: need %.2f, have %.2f settled "
                "(%.2f pending)" % (amount, self.settled, self.pending_total)
            )
        self.settled -= amount

    def credit_unsettled(self, amount, settles_on):
        self._pending[settles_on] = self._pending.get(settles_on, 0.0) + float(amount)

    def accrue(self, daily_rate):
        """Interest on the whole cash balance, settled and pending alike."""
        self.settled += self.total * float(daily_rate)

    @property
    def pending_total(self):
        return sum(self._pending.values())

    @property
    def total(self):
        return self.settled + self.pending_total


def leg_cost(notional, bps_round_trip):
    """Cost of ONE leg. bps_round_trip is the round-trip figure, so halve it.

    A commission-free broker charges no commission; this is spread/2 plus slippage.
    """
    return abs(float(notional)) * (float(bps_round_trip) / 2.0) / 10000.0


def daily_cash_rate(irx_close):
    """^IRX is an annualised PERCENT (3.63 == 3.63%). Clamp negatives to zero.

    The series prints slightly negative on a handful of days in 2015 and 2020;
    no sweep account ever paid a negative rate.
    """
    try:
        v = float(irx_close)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(v) or v <= 0.0:
        return 0.0
    return v / 100.0 / 252.0


# --------------------------------------------------------------------------
# signal primitives -- all causal, all safe on a DataFrame of tickers
# --------------------------------------------------------------------------

def sma(close, n):
    return close.rolling(n).mean()


def rsi(close, period=2):
    """Wilder RSI. At period 2 this is the Connors reading the PB family uses.

    Where there are no losses in the window RSI is 100 by definition; the naive
    gain/loss ratio would divide by zero and give NaN, which would silently drop
    the name from every ranking.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.where(avg_loss != 0.0, 100.0).where(avg_gain.notna())


def prior_high(close, n):
    """Max of the PRIOR n closes, TODAY EXCLUDED. The shift is the whole point."""
    return close.shift(1).rolling(n).max()


def prior_low(close, n):
    """Min of the PRIOR n closes, TODAY EXCLUDED."""
    return close.shift(1).rolling(n).min()


def vol_percentile(close, vol_window=20, hist_window=252):
    """Percentile rank (0..100) of current realised vol within its own history."""
    ret = close.pct_change()
    vol = ret.rolling(vol_window).std()
    return vol.rolling(hist_window).rank(pct=True) * 100.0


def shock(close, volume, ret_thresh=0.05, vol_mult=2.0, vol_window=50):
    """Positive information shock proxy: a big close-to-close pop on heavy volume.

    NOT post-earnings-announcement drift. This fires on any large positive shock
    -- guidance, M&A, FDA, upgrades. Free 15y earnings-surprise data does not
    exist for this project, so the family runs on this proxy and every write-up
    must keep calling it a proxy.
    """
    ret = close.pct_change()
    med = volume.rolling(vol_window).median()
    return (ret >= ret_thresh) & (volume >= vol_mult * med)


# --------------------------------------------------------------------------
# families -- 16 cells, one varying parameter each
# --------------------------------------------------------------------------

class Family(object):
    """One pre-registered cell.

    entry      bool DataFrame -- signal computed on the close of day t
    rank       float DataFrame -- higher is better; picks among competing signals
    exit_flag  bool DataFrame or None -- price-based exit, also read on the close
    max_hold   int or None -- time-stop in bars held
    """

    __slots__ = ("key", "group", "entry", "rank", "exit_flag", "max_hold")

    def __init__(self, key, group, entry, rank, exit_flag, max_hold):
        self.key = key
        self.group = group
        self.entry = entry.fillna(False).astype(bool)
        self.rank = rank.astype(float).replace([np.inf, -np.inf], np.nan)
        self.exit_flag = None if exit_flag is None else exit_flag.fillna(False).astype(bool)
        self.max_hold = max_hold

    def __repr__(self):
        return "Family(%s)" % self.key


def build_families(closes, volumes):
    """The registered slate: 4 groups x 4 parameter values = 16 cells.

    n_trials is 16 because every cell here is run. Adding a cell without
    re-registering changes the bar and invalidates the grade.
    """
    fams = []
    trend_ok = closes > sma(closes, 200)
    sma5 = sma(closes, 5)

    # PB -- pullback in an uptrend. Enter oversold above the 200d, exit on the
    # bounce or after 10 bars. Rank most-oversold first.
    r2 = rsi(closes, 2)
    for k in (5, 10, 15, 20):
        fams.append(Family(
            key="PB_k%d" % k, group="PB",
            entry=trend_ok & (r2 < k),
            rank=-r2,
            exit_flag=(closes > sma5),
            max_hold=10,
        ))

    # PD -- positive shock drift (PROXY, not PEAD). Fixed hold, no price exit.
    # Rank the biggest pop first.
    ret1 = closes.pct_change()
    shock_sig = shock(closes, volumes, 0.05, 2.0, 50)
    for n in (10, 20, 40, 60):
        fams.append(Family(
            key="PD_n%d" % n, group="PD",
            entry=shock_sig,
            rank=ret1,
            exit_flag=None,
            max_hold=n,
        ))

    # DC -- Donchian breakout. Exit on the N/2 low, no time-stop.
    # At N=100 and 200 these are position trades, not swing trades: with no
    # time-stop they can hold for a year. They stay because they are the honest
    # rematch of strategy_lab's trend_stop, but if only these clear the bar the
    # finding is about long-horizon trend and must NOT be reported as swing.
    for n in (20, 50, 100, 200):
        hi = prior_high(closes, n)
        fams.append(Family(
            key="DC_n%d" % n, group="DC",
            entry=(closes > hi),
            rank=(closes / hi - 1.0),
            exit_flag=(closes < prior_low(closes, max(2, n // 2))),
            max_hold=None,
        ))

    # VC -- volatility contraction then breakout. Rank the tightest squeeze first.
    vp = vol_percentile(closes, 20, 252)
    hi20 = prior_high(closes, 20)
    for p in (10, 20, 30, 40):
        fams.append(Family(
            key="VC_p%d" % p, group="VC",
            entry=(vp < p) & (closes > hi20),
            rank=-vp,
            exit_flag=(closes < prior_low(closes, 10)),
            max_hold=10,
        ))

    assert len(fams) == 16, "the registered slate is 16 cells, built %d" % len(fams)
    return fams


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------

class _Position(object):
    __slots__ = ("ticker", "shares", "entry_price", "bars_held")

    def __init__(self, ticker, shares, entry_price):
        self.ticker = ticker
        self.shares = shares
        self.entry_price = entry_price
        self.bars_held = 0


def run_family(opens, closes, volumes, irx, family, sleeve=2000.0, max_positions=4,
               cost_bps=10.0, members=None, return_max_positions=False, stats=None,
               journal=None):
    """Run one cell and return its daily total-equity series.

    The bar loop order IS the contract, and every line of it matters:

        1. settle cash due today
        2. execute exits queued yesterday, at TODAY's open
        3. execute entries queued yesterday, at TODAY's open
        4. accrue one day of interest on cash
        5. mark to today's close
        6. read exit rules on today's close  -> queue for tomorrow
        7. read entry signals on today's close -> queue for tomorrow

    Step 2 before step 3 is not a shortcut: exit proceeds credit as UNSETTLED,
    so they still cannot fund a same-bar entry. That is the T+1 constraint doing
    its job rather than being described.

    `members` is an optional {date: set(tickers)} point-in-time membership map.
    When given, only members may be entered on that date.

    `journal` is an optional list. When one is passed, this loop appends one
    read-only dict per bar to it -- date, equity, position count, the tickers
    held at the mark, the fills that happened on that bar, and the orders queued
    for the NEXT open. It exists so paper_swing.py can read the engine's own
    state instead of keeping a second incremental loop of its own; a parallel
    implementation is how a live rail and its backtest quietly stop agreeing,
    and nothing catches that except not building the second copy. Nothing in
    here feeds back into the loop: the recorder only reads locals that step 5
    has already fixed, so a run with a journal and a run without one produce
    byte-identical equity. test_swing_lib.py asserts that equivalence.
    """
    dates = list(closes.index)
    ledger = CashLedger(sleeve)
    positions = {}
    queued_exits = []
    queued_entries = []
    equity = []
    peak_positions = 0
    n_entries = 0
    n_exits = 0
    n_starved = 0        # entries dropped because settled cash was short (T+1 biting)
    bars_in_market = 0

    o_arr, c_arr = opens, closes
    ent, rnk = family.entry, family.rank
    xflag, max_hold = family.exit_flag, family.max_hold

    for i, d in enumerate(dates):
        ledger.settle(d)
        nxt = dates[i + 1] if i + 1 < len(dates) else d

        # Per-bar fill record, for `journal` only. These two lists are appended
        # to inside the existing fill branches and read once at the end of the
        # bar; no branch of this loop ever tests them.
        bar_entered = []
        bar_exited = []

        # 2. exits at today's open
        for tkr in queued_exits:
            pos = positions.pop(tkr, None)
            if pos is None:
                continue
            px = o_arr.at[d, tkr]
            if not np.isfinite(px):
                positions[tkr] = pos          # cannot fill, carry it
                continue
            gross = pos.shares * float(px)
            ledger.credit_unsettled(gross - leg_cost(gross, cost_bps), settles_on=nxt)
            n_exits += 1
            bar_exited.append(tkr)
        queued_exits = []

        # 3. entries at today's open, only with SETTLED cash
        #
        # A slot's target is a share of TOTAL SLEEVE EQUITY -- cash plus the
        # marked value of what is already held -- never a share of cash alone.
        # Sizing off cash compounds down the queue: on an all-cash $2,000
        # sleeve with 4 slots, cash/4 pays 500, 375, 281, 211 and leaves 32%
        # of the sleeve sitting in the money-market rate forever. equity/4
        # pays 500 four times and deploys the sleeve.
        #
        # Held positions are marked at TODAY'S OPEN -- the price this loop
        # transacts at, and the last price known at fill time, so no future
        # bar is consulted. A position whose open is NaN falls back to its
        # entry price, matching step 5's fallback. Computed ONCE per bar,
        # before any fill, so every entry on a bar sizes off the same base.
        held_mark = 0.0
        for h_tkr, h_pos in positions.items():
            h_px = o_arr.at[d, h_tkr]
            held_mark += h_pos.shares * (
                float(h_px) if np.isfinite(h_px) else h_pos.entry_price)
        sleeve_equity = ledger.total + held_mark

        for tkr in queued_entries:
            if len(positions) >= max_positions or tkr in positions:
                continue
            px = o_arr.at[d, tkr]
            if not np.isfinite(px) or px <= 0:
                continue
            target = sleeve_equity / float(max_positions)
            budget = min(target, ledger.settled)
            shares = budget / (float(px) * (1.0 + cost_bps / 2.0 / 10000.0))
            if shares <= 0:
                # px > 0 is already guaranteed above, so budget <= 0 here (and
                # hence shares <= 0) traces to ledger.settled <= 0 -- the same
                # T+1 cash-shortage this loop's other starve branch below
                # catches, just at the boundary where settled cash is at or
                # below zero rather than merely short of the full outlay.
                n_starved += 1
                continue
            gross = shares * float(px)
            outlay = gross + leg_cost(gross, cost_bps)
            if outlay > ledger.settled + 1e-9:
                n_starved += 1
                continue                      # T+1 bit; skip, do not re-queue
            ledger.debit(outlay)
            positions[tkr] = _Position(tkr, shares, float(px))
            n_entries += 1
            bar_entered.append(tkr)
        queued_entries = []

        # 4. interest
        ledger.accrue(daily_cash_rate(irx.get(d, 0.0)))

        # 5. mark
        mark = 0.0
        for tkr, pos in positions.items():
            px = c_arr.at[d, tkr]
            pos.bars_held += 1
            mark += pos.shares * (float(px) if np.isfinite(px) else pos.entry_price)
        equity.append(ledger.total + mark)
        peak_positions = max(peak_positions, len(positions))
        if positions:
            bars_in_market += 1

        # 6. exit rules on today's close, for tomorrow's open
        for tkr, pos in positions.items():
            hit = False
            if max_hold is not None and pos.bars_held >= max_hold:
                hit = True
            elif xflag is not None and bool(xflag.at[d, tkr]):
                hit = True
            if hit:
                queued_exits.append(tkr)

        # 7. entry signals on today's close, for tomorrow's open
        free = max_positions - (len(positions) - len(queued_exits))
        if free > 0:
            row = ent.loc[d]
            cands = row.index[row.to_numpy()]
            cands = [t for t in cands if t not in positions]
            if members is not None:
                allowed = members.get(d)
                if allowed is not None:
                    cands = [t for t in cands if t in allowed]
            if cands:
                scores = rnk.loc[d, cands].dropna()
                if len(scores):
                    # deterministic: score first, ticker name as the tie-break
                    order = sorted(scores.index, key=lambda t: (-float(scores[t]), t))
                    queued_entries = order[:free]

        # 8. record the bar, if anyone asked. Read-only; see the `journal` note
        #    in the docstring. Placed after step 7 so the queued orders it
        #    reports are the ones the NEXT open will actually fill.
        if journal is not None:
            journal.append({
                "date": d,
                "equity": equity[-1],
                "n_positions": len(positions),
                "held": sorted(positions),
                "entries_today": len(bar_entered),
                "exits_today": len(bar_exited),
                "entered": sorted(bar_entered),
                "exited": sorted(bar_exited),
                "queued_entries_next_open": list(queued_entries),
                "queued_exits_next_open": list(queued_exits),
                "cash_settled": ledger.settled,
                "cash_pending": ledger.pending_total,
            })

    if stats is not None:
        stats.update({
            "entries": n_entries,
            "exits": n_exits,
            "starved_entries": n_starved,
            "bars_in_market": bars_in_market,
            "bars_total": len(dates),
            "exposure": (bars_in_market / float(len(dates))) if dates else 0.0,
        })

    eq = pd.Series(equity, index=closes.index, name=family.key)
    if return_max_positions:
        return eq, peak_positions
    return eq
