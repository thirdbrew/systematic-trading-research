"""
Pairs-trading scanner
======================
Finds stock pairs that historically move together (high correlation +
cointegration), then flags the ones whose price relationship has currently
"split" (diverged) far enough that we'd bet on it converging back.

Strategy logic
--------------
1. Pull daily closes for a universe of tickers.
2. Correlation matrix on daily returns:
     - high POSITIVE correlation  -> pairs-trade candidates (move together)
     - high NEGATIVE correlation  -> natural hedges / diversifiers
3. For the highly-correlated pairs, confirm the relationship is real with an
   Engle-Granger COINTEGRATION test. Correlation alone is a trap: two stocks
   can be correlated yet drift apart forever. Cointegration means the SPREAD
   between them is mean-reverting -- i.e. when they split, they tend to meet
   again. That is exactly the setup we want.
4. Build the spread  =  log(A) - beta*log(B)  (beta from an OLS hedge ratio),
   then its z-score. A big |z| means the pair has split unusually wide.
5. Emit signals:
     z > +entry  -> A is RICH vs B  -> long-only: BUY B (the laggard)
                                        long/short: SHORT A + LONG B
     z < -entry  -> A is CHEAP vs B -> long-only: BUY A (the laggard)
                                        long/short: LONG A + SHORT B
     |z| < exit  -> converged: CLOSE / no edge

Nothing here places a trade. It prints a ranked report you act on yourself.
"""

import argparse
import itertools
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from statsmodels.tsa.stattools import coint

warnings.filterwarnings("ignore")

# Market-wide universe of liquid US names, grouped by industry so that
# same-business cousins (the natural pair candidates) sit next to each other.
# Pairs trading works best between companies with the same economic drivers.
DEFAULT_UNIVERSE = [
    # mega-cap tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA",
    # semiconductors
    "AMD", "INTC", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX", "KLAC", "ADI",
    # software
    "CRM", "ORCL", "ADBE", "NOW", "SAP", "INTU", "WDAY", "SNOW",
    # payments / fintech
    "V", "MA", "PYPL", "AXP", "FIS", "GPN",
    # big banks
    "JPM", "BAC", "WFC", "C", "USB", "PNC", "TFC",
    # investment banks / asset mgrs
    "GS", "MS", "SCHW", "BLK", "BX",
    # insurers
    "MET", "PRU", "AIG", "ALL", "TRV", "CB", "PGR",
    # retail
    "WMT", "TGT", "COST", "HD", "LOW", "DG", "DLTR", "TJX", "ROST",
    # restaurants
    "MCD", "YUM", "CMG", "SBUX", "DRI", "QSR",
    # staples / beverages / household
    "KO", "PEP", "MNST", "KDP", "STZ", "MDLZ", "KHC", "GIS", "CL", "PG", "KMB",
    # energy
    "XOM", "CVX", "COP", "EOG", "OXY", "PSX", "VLO", "MPC", "SLB", "HAL",
    # autos
    "F", "GM", "TSLA",
    # airlines
    "DAL", "UAL", "AAL", "LUV",
    # parcel / logistics
    "UPS", "FDX",
    # industrials / machinery
    "CAT", "DE", "HON", "GE", "MMM", "EMR", "ETN", "ITW",
    # aerospace / defense
    "BA", "LMT", "RTX", "NOC", "GD",
    # telecom
    "T", "VZ", "TMUS",
    # media / streaming
    "DIS", "NFLX", "CMCSA", "WBD",
    # REITs
    "PLD", "AMT", "CCI", "EQIX", "SPG", "O", "PSA", "WY",
    # healthcare / pharma
    "JNJ", "PFE", "MRK", "ABBV", "LLY", "BMY", "AMGN", "GILD",
    # health insurers / providers
    "UNH", "ELV", "CI", "CVS", "HUM",
    # medical devices
    "MDT", "ABT", "SYK", "BSX", "ISRG",
    # materials / chem
    "LIN", "APD", "SHW", "FCX", "NEM", "DOW", "NUE",
    # utilities
    "NEE", "DUK", "SO", "D", "AEP", "EXC",
    # homebuilders
    "DHI", "LEN", "PHM", "NVR",
    # index ETFs as benchmarks
    "SPY", "QQQ", "IWM",
]


def fetch_closes(tickers, period, interval="1d"):
    """Download adjusted closes; return a clean wide DataFrame (cols=tickers)."""
    print(f"Downloading {len(tickers)} tickers, period={period} ...")
    raw = yf.download(
        tickers, period=period, interval=interval,
        auto_adjust=True, progress=False, group_by="column",
    )
    # yfinance returns a multiindex when >1 ticker; grab the Close block.
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:  # single ticker edge case
        closes = raw[["Close"]].copy()
        closes.columns = tickers
    closes = closes.dropna(axis=1, how="all")          # drop dead tickers only
    # NOTE: deliberately NOT dropping rows globally -- a single short-history
    # ticker (recent IPO) would otherwise truncate the window for every pair.
    # Each pair is aligned on its own overlap inside analyze().
    dropped = sorted(set(tickers) - set(closes.columns))
    if dropped:
        print(f"  (no data for: {', '.join(dropped)})")
    spans = closes.notna().sum()
    print(f"  got {closes.shape[1]} tickers; history per ticker "
          f"{spans.min()}-{spans.max()} days\n")
    return closes


def hedge_ratio(log_a, log_b):
    """OLS beta of log_a on log_b (with intercept). spread = log_a - beta*log_b."""
    x = sm.add_constant(log_b.values)
    model = sm.OLS(log_a.values, x).fit()
    intercept, beta = model.params[0], model.params[1]
    return beta, intercept


def analyze(closes, pos_thresh, neg_thresh, zwin, min_days=120):
    rets = np.log(closes / closes.shift(1))
    corr = rets.corr()  # pandas computes this pairwise, ignoring NaNs per pair

    pos_rows, neg_rows = [], []
    for a, b in itertools.combinations(closes.columns, 2):
        c = corr.loc[a, b]
        if c <= neg_thresh:
            neg_rows.append({"stock_A": a, "stock_B": b, "correlation": c})
            continue
        if c < pos_thresh:
            continue

        # --- highly correlated: test for a tradable, mean-reverting spread ---
        # Align THIS pair on its own overlapping dates (not the global window).
        pair = closes[[a, b]].dropna()
        if len(pair) < min_days:
            continue
        log_a, log_b = np.log(pair[a]), np.log(pair[b])
        beta, intercept = hedge_ratio(log_a, log_b)
        spread = log_a - beta * log_b
        # rolling z-score = how many std devs the spread is from its recent mean
        mu = spread.rolling(zwin).mean()
        sd = spread.rolling(zwin).std()
        z = (spread - mu) / sd
        z_now = z.iloc[-1]

        try:
            _, coint_p, _ = coint(log_a, log_b)
        except Exception:
            coint_p = np.nan

        # Long-only: we BUY the cheap/laggard leg and wait for convergence.
        # z>0 => A rich, B cheap -> buy B.  z<0 => A cheap -> buy A.
        if pd.isna(z_now):
            buy_sym, buy_px = "", np.nan
        elif z_now >= 0:
            buy_sym, buy_px = b, float(pair[b].iloc[-1])
        else:
            buy_sym, buy_px = a, float(pair[a].iloc[-1])

        pos_rows.append({
            "stock_A": a, "stock_B": b,
            "correlation": c,
            "coint_p": coint_p,            # <0.05 => statistically cointegrated
            "beta": beta,
            "z_now": z_now,                # sign/size of the current "split"
            "buy_leg": buy_sym,            # cheap leg to buy (long-only)
            "buy_price": buy_px,
        })

    pos = pd.DataFrame(pos_rows)
    neg = pd.DataFrame(neg_rows)
    return corr, pos, neg


def label_signal(row, entry, exit_):
    z = row["z_now"]
    a, b = row["stock_A"], row["stock_B"]
    if pd.isna(z):
        return "no data"
    if abs(z) < exit_:
        return "CONVERGED - no edge"
    if z >= entry:   # A rich vs B
        return f"SPLIT: {a} rich / {b} cheap -> BUY {b} (long-only) | SHORT {a}+LONG {b}"
    if z <= -entry:  # A cheap vs B
        return f"SPLIT: {a} cheap / {b} rich -> BUY {a} (long-only) | LONG {a}+SHORT {b}"
    return "watch (diverging, not yet at entry)"


def main():
    p = argparse.ArgumentParser(description="Correlation + cointegration pairs scanner")
    p.add_argument("--tickers", nargs="*", default=DEFAULT_UNIVERSE,
                   help="Universe to scan (default: market-wide liquid names grouped by industry)")
    p.add_argument("--period", default="2y", help="History window, e.g. 1y, 2y, 5y")
    p.add_argument("--pos", type=float, default=0.80, help="High +corr threshold")
    p.add_argument("--neg", type=float, default=-0.30, help="Negative-corr threshold")
    p.add_argument("--zwin", type=int, default=60, help="Z-score rolling window (days)")
    p.add_argument("--entry", type=float, default=2.0, help="|z| to call a 'split' / entry")
    p.add_argument("--exit", dest="exit_", type=float, default=0.5, help="|z| considered converged")
    p.add_argument("--budget", type=float, default=1000.0, help="$ available for the long-only leg")
    p.add_argument("--maxp", type=float, default=0.05, help="cointegration p-value cutoff for 'actionable'")
    args = p.parse_args()

    closes = fetch_closes(args.tickers, args.period)
    if closes.shape[1] < 2:
        print("Need at least 2 tickers with data. Aborting.")
        sys.exit(1)

    corr, pos, neg = analyze(closes, args.pos, args.neg, args.zwin)
    pd.set_option("display.width", 160, "display.max_rows", 200)

    # ---- TOP ACTIONABLE: cointegrated AND currently split, with $ sizing ----
    print("=" * 78)
    print(f"TOP ACTIONABLE SETUPS  (coint p < {args.maxp}, |z| >= {args.entry}, "
          f"budget ${args.budget:,.0f})")
    print("  cointegrated = the spread mean-reverts => a split is likely to converge")
    print("=" * 78)
    if not pos.empty:
        act = pos[(pos["coint_p"] < args.maxp) & (pos["z_now"].abs() >= args.entry)].copy()
        act = act.sort_values("z_now", key=lambda s: s.abs(), ascending=False)
    else:
        act = pd.DataFrame()
    if act.empty:
        print("  none right now -- no cointegrated pair is currently split far enough.")
        print("  (try a wider --period, lower --pos, or lower --entry to widen the net.)\n")
    else:
        for _, r in act.iterrows():
            shares = int(args.budget // r["buy_price"]) if r["buy_price"] > 0 else 0
            cost = shares * r["buy_price"]
            print(f"  {r['stock_A']}/{r['stock_B']}: corr {r['correlation']:.2f}, "
                  f"coint p={r['coint_p']:.3f}, z={r['z_now']:+.2f}")
            print(f"     -> BUY {shares} sh {r['buy_leg']} @ ~${r['buy_price']:.2f} "
                  f"= ${cost:,.0f}  (laggard; exit when z -> 0)\n")

    print("=" * 78)
    print(f"HIGH POSITIVE CORRELATION  (>= {args.pos:+.2f})  -- pairs-trade candidates")
    print("=" * 78)
    if pos.empty:
        print("  none found at this threshold.\n")
    else:
        pos = pos.sort_values("z_now", key=lambda s: s.abs(), ascending=False)
        pos["signal"] = pos.apply(lambda r: label_signal(r, args.entry, args.exit_), axis=1)
        view = pos.copy()
        view["correlation"] = view["correlation"].map("{:.3f}".format)
        view["coint_p"] = view["coint_p"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "n/a")
        view["beta"] = view["beta"].map("{:.2f}".format)
        view["z_now"] = view["z_now"].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "n/a")
        print(view.to_string(index=False))
        print("\n  ** Best setups = coint_p < 0.05 AND |z_now| >= "
              f"{args.entry:.1f} (cointegrated AND currently split).")

    print("\n" + "=" * 78)
    print(f"HIGH NEGATIVE CORRELATION  (<= {args.neg:+.2f})  -- hedges / diversifiers")
    print("=" * 78)
    if neg.empty:
        print("  none found at this threshold.")
    else:
        neg = neg.sort_values("correlation")
        neg["correlation"] = neg["correlation"].map("{:.3f}".format)
        print(neg.to_string(index=False))

    print()


if __name__ == "__main__":
    main()
