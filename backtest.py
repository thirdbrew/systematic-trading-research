"""
Pairs-trading backtest
======================
Validates the scanner's signals: does "buy the cheap leg when the pair splits,
sell when it converges" actually make money over history?

Honest design choices (to avoid fooling ourselves):
  * WALK-FORWARD / CAUSAL. At each day t we estimate the hedge ratio (beta)
    and the spread's mean/std using ONLY the trailing `zwin` days. No data from
    the future leaks into a decision. This is the #1 way naive backtests lie.
  * One position at a time per pair (flat -> enter -> exit -> flat).
  * Entry when |z| >= entry; exit when |z| <= exit (converged) OR |z| >= stop
    (blew through our stop -> the gap kept widening, take the loss).
  * Two PnL flavors reported per trade:
       long_only  = return of just the cheap leg we bought
       long_short = cheap-leg return minus rich-leg return (market-neutral spread)

Known limitations (stated, not hidden):
  - No commissions/slippage (commission-free retail brokers are common, but spreads exist).
  - Dividends ignored, so long-only UNDERSTATES income names like TFC (~4% yield).
  - Small sample: a 2y window yields only a handful of trades per pair. Treat
    results as directional evidence, not proof.
"""

import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

DEFAULT_PAIRS = ["TFC/USB", "C/GS", "PNC/USB", "PSX/VLO", "DUK/SO", "HD/LOW"]


def fetch(tickers, period):
    raw = yf.download(tickers, period=period, interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    return closes.dropna(axis=1, how="all")


def backtest_pair(closes, a, b, zwin, entry, exit_, stop):
    if a not in closes or b not in closes:
        return None, None
    df = closes[[a, b]].dropna()
    if len(df) < zwin + 20:
        return None, None
    la, lb = np.log(df[a]), np.log(df[b])
    n = len(df)
    trades, pos = [], None

    for t in range(zwin, n):
        wa, wb = la.iloc[t - zwin:t].values, lb.iloc[t - zwin:t].values
        beta = sm.OLS(wa, sm.add_constant(wb)).fit().params[1]
        sw = wa - beta * wb
        mu, sd = sw.mean(), sw.std(ddof=1)
        if sd == 0 or np.isnan(sd):
            continue
        z = (la.iloc[t] - beta * lb.iloc[t] - mu) / sd
        date, pa, pb = df.index[t], df[a].iloc[t], df[b].iloc[t]

        if pos is None:
            if z <= -entry:        # A cheap -> buy A, (short B)
                pos = dict(d0=date, z0=z, long=a, short=b,
                           lp0=pa, sp0=pb)
            elif z >= entry:       # B cheap -> buy B, (short A)
                pos = dict(d0=date, z0=z, long=b, short=a,
                           lp0=pb, sp0=pa)
        else:
            last_day = (t == n - 1)
            if abs(z) <= exit_ or abs(z) >= stop or last_day:
                lp1 = df[pos["long"]].iloc[t]
                sp1 = df[pos["short"]].iloc[t]
                lo = lp1 / pos["lp0"] - 1.0
                ls = lo - (sp1 / pos["sp0"] - 1.0)
                reason = ("converged" if abs(z) <= exit_
                          else "stop" if abs(z) >= stop else "eod")
                trades.append(dict(
                    entry=pos["d0"].date(), exit=date.date(),
                    days=(date - pos["d0"]).days, bought=pos["long"],
                    z_in=pos["z0"], z_out=z, long_only=lo, long_short=ls,
                    reason=reason))
                pos = None

    tr = pd.DataFrame(trades)
    if tr.empty:
        return tr, dict(pair=f"{a}/{b}", trades=0)

    def stats(col):
        r = tr[col]
        comp = float(np.prod(1 + r) - 1)        # compounded if reinvested serially
        return dict(n=len(r), win=float((r > 0).mean()),
                    avg=float(r.mean()), total=comp,
                    best=float(r.max()), worst=float(r.min()))

    s_lo, s_ls = stats("long_only"), stats("long_short")
    summary = dict(pair=f"{a}/{b}", trades=len(tr),
                   avg_days=float(tr["days"].mean()),
                   win_lo=s_lo["win"], avg_lo=s_lo["avg"], tot_lo=s_lo["total"],
                   worst_lo=s_lo["worst"],
                   win_ls=s_ls["win"], avg_ls=s_ls["avg"], tot_ls=s_ls["total"],
                   worst_ls=s_ls["worst"])
    return tr, summary


def main():
    p = argparse.ArgumentParser(description="Backtest the pairs convergence rule")
    p.add_argument("--pairs", nargs="*", default=DEFAULT_PAIRS, help="A/B pairs")
    p.add_argument("--period", default="2y")
    p.add_argument("--zwin", type=int, default=60)
    p.add_argument("--entry", type=float, default=2.0)
    p.add_argument("--exit", dest="exit_", type=float, default=0.5)
    p.add_argument("--stop", type=float, default=3.5, help="|z| stop-out (gap kept widening)")
    p.add_argument("--budget", type=float, default=1000.0)
    p.add_argument("--verbose", action="store_true", help="print every trade")
    args = p.parse_args()

    pairs = [tuple(x.replace("-", "/").split("/")) for x in args.pairs]
    tickers = sorted({t for pr in pairs for t in pr} | {"SPY"})
    print(f"Downloading {len(tickers)} tickers, period={args.period} ...")
    closes = fetch(tickers, args.period)

    # benchmark: SPY buy & hold over the window
    spy = closes["SPY"].dropna()
    spy_ret = float(spy.iloc[-1] / spy.iloc[0] - 1) if len(spy) else float("nan")

    rows = []
    for a, b in pairs:
        tr, summ = backtest_pair(closes, a, b, args.zwin, args.entry, args.exit_, args.stop)
        if summ is None:
            print(f"  skip {a}/{b}: insufficient data")
            continue
        rows.append(summ)
        if args.verbose and tr is not None and not tr.empty:
            print(f"\n--- {a}/{b} trades ---")
            v = tr.copy()
            for c in ("z_in", "z_out", "long_only", "long_short"):
                v[c] = v[c].map("{:+.3f}".format)
            print(v.to_string(index=False))

    res = pd.DataFrame([r for r in rows if r.get("trades", 0) > 0])
    print("\n" + "=" * 92)
    print(f"BACKTEST SUMMARY  (period={args.period}, entry|z|={args.entry}, "
          f"exit|z|={args.exit_}, stop|z|={args.stop})")
    print(f"Benchmark: SPY buy & hold over window = {spy_ret:+.1%}")
    print("=" * 92)
    if res.empty:
        print("No trades triggered for any pair. Try lower --entry or longer --period.")
        return

    show = res.copy()
    show["avg_days"] = show["avg_days"].map("{:.0f}".format)
    for c in ("win_lo", "win_ls"):
        show[c] = show[c].map("{:.0%}".format)
    for c in ("avg_lo", "tot_lo", "worst_lo", "avg_ls", "tot_ls", "worst_ls"):
        show[c] = show[c].map("{:+.1%}".format)
    show = show.rename(columns={
        "trades": "n", "avg_days": "hold",
        "win_lo": "win%(LO)", "avg_lo": "avg(LO)", "tot_lo": "tot(LO)", "worst_lo": "worst(LO)",
        "win_ls": "win%(LS)", "avg_ls": "avg(LS)", "tot_ls": "tot(LS)", "worst_ls": "worst(LS)",
    })
    pd.set_option("display.width", 200)
    print(show.to_string(index=False))
    print("\nLO = long-only (buy cheap leg).  LS = long/short (market-neutral spread).")
    print(f"tot(...) = compounded return reinvesting ${args.budget:,.0f} through the pair's trades, in sequence.")
    print("Reminder: dividends excluded (helps income legs like TFC); no slippage; small sample.")


if __name__ == "__main__":
    main()
