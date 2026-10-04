"""
Strategy Lab -- honest backtesting of short-term trading methods
================================================================
Tests classic active-trading strategies against history to see whether any
beat buy-and-hold -- net of costs, long-only (a cash account can't short).

Now reports RISK/REWARD trade math, because chasing big upside only makes
sense if the asymmetry is real:
  win%          fraction of trades that made money
  payoff        avg winning trade / avg losing trade  (>1 = winners bigger)
  profit_factor gross profit / gross loss             (>1 = profitable system)
  expectancy    average $ outcome per trade, as %     (THE number that matters)

A strategy can win <50% of the time and still print money if payoff is high
enough (cut losers, let winners run). That asymmetric profile is what the
trend-following / trailing-stop methods are built to capture.

Strategies (all long/flat):
  buy_hold, sma_cross, rsi_meanrev, bollinger, momentum, breakout,
  trend_stop  -- breakout entry, % trailing stop exit (let winners run)

Honesty: signals shifted 1 bar (causal); per-transaction cost charged on every
entry/exit; every strategy judged vs buy & hold. Daily/hourly bars can't model
true sub-minute scalping -- this validates swing-to-short-term cadence.
"""

import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

DEFAULT_UNIVERSE = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "AMZN",
                    "TSLA", "AMD", "META", "GOOGL", "JPM", "XOM", "WMT", "DIS"]


# ---------- indicators ----------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _stateful(entry, exit_):
    sig = pd.Series(np.nan, index=entry.index)
    sig[entry] = 1.0
    sig[exit_] = 0.0
    return sig.ffill().fillna(0.0)


# ---------- strategies: return a 0/1 position signal ----------
def s_buy_hold(c):
    return pd.Series(1.0, index=c.index)


def s_sma_cross(c, fast=20, slow=50):
    return (c.rolling(fast).mean() > c.rolling(slow).mean()).astype(float)


def s_rsi_meanrev(c, n=14, lo=30, hi=50):
    r = rsi(c, n)
    return _stateful(r < lo, r > hi)


def s_bollinger(c, n=20, k=2.0):
    mid = c.rolling(n).mean(); sd = c.rolling(n).std()
    return _stateful(c < mid - k * sd, c >= mid)


def s_momentum(c, look=60):
    return (c > c.shift(look)).astype(float)


def s_breakout(c, hi=20, lo=10):
    return _stateful(c >= c.rolling(hi).max().shift(1), c <= c.rolling(lo).min().shift(1))


def s_trend_stop(c, hi=20, trail=0.10):
    """Breakout entry; exit on a % trailing stop. Asymmetric: small losses, big wins."""
    entry = (c >= c.rolling(hi).max().shift(1)).values
    pr = c.values
    pos = np.zeros(len(pr))
    in_pos = False; peak = 0.0
    for i in range(len(pr)):
        if not in_pos:
            if entry[i]:
                in_pos = True; peak = pr[i]; pos[i] = 1.0
        else:
            peak = max(peak, pr[i])
            if pr[i] <= peak * (1 - trail):
                in_pos = False; pos[i] = 0.0
            else:
                pos[i] = 1.0
    return pd.Series(pos, index=c.index)


STRATS = {
    "buy_hold": s_buy_hold, "sma_cross": s_sma_cross, "rsi_meanrev": s_rsi_meanrev,
    "bollinger": s_bollinger, "momentum": s_momentum, "breakout": s_breakout,
    "trend_stop": s_trend_stop,
}


# ---------- backtest one (ticker, strategy) ----------
def run(close, sig, cost, ppy):
    ret = close.pct_change().fillna(0)
    pos = sig.shift(1).fillna(0)
    txn = pos.diff().abs().fillna(pos.abs())
    sret = pos * ret - txn * cost
    eq = (1 + sret).cumprod()
    total = float(eq.iloc[-1] - 1)
    dd = float((eq / eq.cummax() - 1).min())
    sharpe = float(sret.mean() / sret.std() * np.sqrt(ppy)) if sret.std() > 0 else 0.0

    # segment contiguous long stretches into trades (costs included via sret)
    pv, sv = pos.values, sret.values
    trades, i, n = [], 0, len(pv)
    while i < n:
        if pv[i] > 0:
            j, prod = i, 1.0
            while j < n and pv[j] > 0:
                prod *= (1 + sv[j]); j += 1
            trades.append(prod - 1); i = j
        else:
            i += 1
    trades = np.array(trades) if trades else np.array([0.0])
    wins, losses = trades[trades > 0], trades[trades < 0]
    win_rate = len(wins) / len(trades)
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss != 0 else np.nan
    pf = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else np.nan
    return dict(total=total, dd=dd, sharpe=sharpe, n_trades=len(trades),
                win_rate=win_rate, payoff=payoff, profit_factor=pf,
                expectancy=float(trades.mean()))


def main():
    p = argparse.ArgumentParser(description="Honest backtest of short-term strategies")
    p.add_argument("--tickers", nargs="*", default=DEFAULT_UNIVERSE)
    p.add_argument("--period", default="5y")
    p.add_argument("--start", default=None, help="YYYY-MM-DD; overrides --period")
    p.add_argument("--end", default=None)
    p.add_argument("--interval", default="1d", help="1d (swing) or 1h (intraday-ish, max ~2y)")
    p.add_argument("--cost", type=float, default=0.0005, help="per-transaction cost (5bps default)")
    args = p.parse_args()

    ppy = {"1d": 252, "1h": 252 * 7, "1wk": 52}.get(args.interval, 252)
    win = f"{args.start}..{args.end}" if args.start else args.period
    print(f"Downloading {len(args.tickers)} tickers, window={win}, interval={args.interval} ...")
    dl = dict(interval=args.interval, auto_adjust=True, progress=False, group_by="column")
    dl.update(**({"start": args.start, "end": args.end} if args.start else {"period": args.period}))
    raw = yf.download(args.tickers, **dl)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    closes = closes.dropna(axis=1, how="all")
    print(f"  {closes.shape[1]} tickers x {closes.shape[0]} bars, cost={args.cost*1e4:.0f}bps/txn\n")

    per = {name: [] for name in STRATS}
    bh = {}
    for tk in closes.columns:
        c = closes[tk].dropna()
        if len(c) < 120:
            continue
        bh[tk] = run(c, s_buy_hold(c), args.cost, ppy)["total"]
        for name, fn in STRATS.items():
            r = run(c, fn(c), args.cost, ppy); r["ticker"] = tk
            per[name].append(r)

    rows, bh_avg = [], np.mean(list(bh.values()))
    for name in STRATS:
        df = pd.DataFrame(per[name])
        if df.empty:
            continue
        beat = np.mean([df.iloc[i]["total"] > bh[df.iloc[i]["ticker"]] for i in range(len(df))])
        rows.append(dict(
            strategy=name, ret=df["total"].mean(), vs_bh=df["total"].mean() - bh_avg,
            beat=beat, sharpe=df["sharpe"].mean(), dd=df["dd"].mean(),
            winr=df["win_rate"].mean(), payoff=df["payoff"].mean(),
            pf=df["profit_factor"].mean(), exp=df["expectancy"].mean(),
            trades=df["n_trades"].mean()))
    res = pd.DataFrame(rows).sort_values("exp", ascending=False)

    d = res.copy()
    d["ret"] = d["ret"].map("{:+.0%}".format)
    d["vs_bh"] = d["vs_bh"].map("{:+.0%}".format)
    d["beat"] = d["beat"].map("{:.0%}".format)
    d["sharpe"] = d["sharpe"].map("{:.2f}".format)
    d["dd"] = d["dd"].map("{:.0%}".format)
    d["winr"] = d["winr"].map("{:.0%}".format)
    d["payoff"] = d["payoff"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "n/a")
    d["pf"] = d["pf"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "n/a")
    d["exp"] = d["exp"].map("{:+.2%}".format)
    d["trades"] = d["trades"].map("{:.0f}".format)
    d = d.rename(columns={"ret": "return", "vs_bh": "vsB&H", "beat": "%beat", "dd": "maxDD",
                          "winr": "win%", "pf": "profact", "exp": "exp/trade", "trades": "#trades"})
    pd.set_option("display.width", 220)
    print("=" * 104)
    print(f"STRATEGY COMPARISON  (avg across {len(bh)} tickers, long-only, net {args.cost*1e4:.0f}bps/txn, window={win})")
    print("  sorted by expectancy per trade -- the number that decides if a high risk/reward bet pays")
    print("=" * 104)
    print(d.to_string(index=False))
    print(f"\nBuy & hold avg total = {bh_avg:+.0%}.  payoff = avg win / avg loss (>1 = asymmetric upside).")
    print("profact = gross profit/gross loss (>1 profitable).  exp/trade = avg outcome per trade (must be >0).")


if __name__ == "__main__":
    main()
