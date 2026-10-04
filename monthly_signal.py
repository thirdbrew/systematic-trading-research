"""
Monthly signal generator -- full 70/30 system (best researched version)
=======================================================================
Outputs a concrete, tradable monthly allocation for the strategy that beat
buy & hold on Sharpe / drawdown / consistency in diversify_test.py:

    70% EQUITY sleeve  = 50% RSP (equal-weight S&P) + 50% MTUM (momentum),
                         the MTUM half scaled down when momentum vol is high.
    30% TREND sleeve   = trend-follow SPY / TLT / GLD / DBC / IEF: hold each
                         only while it is ABOVE its 200-day MA, else cash.

Prints the consolidated shopping list (weights + dollars for your budget),
which trend assets are currently ON/OFF, and the raw momentum names. Re-run on
the 1st of each month. Places no orders -- you execute.
"""

import argparse
import io
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf
import warnings

import universe

warnings.filterwarnings("ignore")

TREND = ["SPY", "TLT", "GLD", "DBC", "IEF"]


def sp500():
    # Today's members, from the vendored point-in-time file rather than scraped:
    # one offline source shared with the backtests, so a screen and a backtest can
    # never disagree about what the index contains.
    return universe.sp500_current()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=float, default=10000.0)
    p.add_argument("--target_vol", type=float, default=0.12)
    p.add_argument("--equity_w", type=float, default=0.70)
    args = p.parse_args()

    print("Fetching data ...")
    stocks0 = sp500()
    tickers = sorted(set(stocks0) | set(TREND) | {"MTUM", "RSP", "BIL"})
    raw = yf.download(tickers, period="2y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column", threads=True)
    cl = raw["Close"].dropna(axis=1, how="all")
    stocks = [s for s in stocks0 if s in cl.columns]
    today = cl.index[-1].date()

    # momentum names + MTUM-based vol scale (equity sleeve)
    h = cl[stocks]
    mom = (h.iloc[-22] / h.iloc[-253] - 1).dropna().sort_values(ascending=False)
    realized = cl["MTUM"].pct_change().dropna().iloc[-126:].std() * np.sqrt(252)
    scale = float(np.clip(args.target_vol / realized, 0, 1.0))

    eq, tr = args.equity_w, 1 - args.equity_w
    w = {}
    w["RSP"] = eq * 0.50
    w["MTUM"] = eq * 0.50 * scale
    equity_cash = eq * 0.50 * (1 - scale)

    # trend sleeve: each asset ON if above its 200d MA
    trend_assets = [a for a in TREND if a in cl.columns]
    status, on = {}, []
    for a in trend_assets:
        ma200 = cl[a].rolling(200).mean().iloc[-1]
        is_on = bool(cl[a].iloc[-1] > ma200)
        status[a] = is_on
        if is_on:
            on.append(a)
    per = tr / len(trend_assets)
    for a in trend_assets:
        w[a] = per if status[a] else 0.0
    trend_cash = tr * (len(trend_assets) - len(on)) / len(trend_assets)
    cash = equity_cash + trend_cash

    print("\n" + "=" * 60)
    print(f"MONTHLY SIGNAL  --  {today}   (70/30 equity+trend)")
    print("=" * 60)
    print(f"  Momentum vol {realized:.0%} -> MTUM invest scale {scale:.0%}")
    print(f"  Trend assets ON: {', '.join(on) if on else 'none (all in cash)'}\n")

    print(f"  {'HOLDING':<22}{'WEIGHT':>8}{'DOLLARS':>12}")
    order = ["RSP", "MTUM"] + trend_assets
    labels = {"RSP": "RSP  equal-wt S&P", "MTUM": "MTUM momentum",
              "SPY": "SPY  US stocks", "TLT": "TLT  long bonds",
              "GLD": "GLD  gold", "DBC": "DBC  commodities", "IEF": "IEF  mid bonds"}
    for t in order:
        wt = w.get(t, 0.0)
        flag = "" if t not in trend_assets else ("" if status[t] else "  (OFF->cash)")
        print(f"  {labels.get(t, t):<22}{wt:>7.1%}{args.budget*wt:>11.2f}{flag}")
    print(f"  {'CASH / BIL':<22}{cash:>7.1%}{args.budget*cash:>11.2f}")
    print(f"  {'TOTAL':<22}{sum(w.values())+cash:>7.1%}{args.budget:>11.2f}")

    print(f"\n  Top momentum names (MTUM ~ holds these): {', '.join(mom.head(15).index)}")
    print("\n  Rebalance monthly. Analysis only -- you place any trades.")
    print("  Log these in the paper tracker to race vs your own picks vs SPY.")


if __name__ == "__main__":
    main()
