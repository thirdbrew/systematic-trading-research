"""
Full S&P 500 quality-value screen -- lead generation, NOT a buy list
======================================================================
Applies the same 5-lens framework (valuation_lib.py) as stock_screen.py, but
across the entire S&P 500 instead of 26 hand-picked names.

TWO HONEST CAVEATS baked into how you should read the output:
  1. SELECTION BIAS toward value traps. Picking the mechanically-cheapest
     passers out of 500 names skews hard toward companies the market has
     marked down for real forward-looking reasons a trailing screen can't see
     (the ADBE lesson, at scale). Every candidate needs the same qualitative
     dig ADBE got before it means anything.
  2. NO PROVEN EDGE. This project's own systematic testing found long-only
     value has no standalone edge (uncorr_screen.py). This is a research
     lead-generator for the small discretionary satellite, full stop.

Design notes (this scans ~500 names, so it's built to survive a long run):
  - Price history for Sharpe/Sortino/Calmar is downloaded ONCE in bulk (one
    yf.download for all tickers) rather than per-name -- saves ~1000 calls.
  - Fundamentals (info/cashflow, then financials/balance_sheet only for names
    that pass the DCF margin-of-safety bar) are fetched per-name with
    try/except so one bad ticker never kills the run.
  - Results are appended to CSV incrementally, so a killed/backgrounded run
    still leaves partial output. Resumable via --start-index.

Run (test slice):  & $py sp500_screen.py --limit 15
Run (full, slow):  & $py sp500_screen.py --out reports/sp500_screen.csv
"""

import argparse
import io
import os
import time
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf
import warnings
from valuation_lib import (dcf_range, dcf_range_auto, roic_check, piotroski_score,
                           leverage_check, RISK_FREE, ERP, TERMINAL_G)

import universe as pit_universe

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def _wiki_symbols(url, col="Symbol"):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    for t in pd.read_html(io.StringIO(html)):
        if col in t.columns:
            return t[col].astype(str).str.replace(".", "-", regex=False).str.strip().tolist()
    return []


def sp500():
    # Today's members, from the vendored point-in-time file rather than scraped: one offline
    # source shared with the backtests, so a screen and a backtest can never disagree about
    # what the index contains. Aliased because this module already has its own `universe()`.
    return pit_universe.sp500_current()


def universe(name):
    """Which names the screen is even allowed to find.

    The S&P 500 was the whole universe, and it shows: the daily watchlist had degenerated to
    the same handful of names run after run. A quality-value screen
    hunting new ideas inside 500 of the most-analysed companies on earth will mostly rediscover
    the same names. Mid-caps are where a small account's edge could plausibly live, and
    widening the universe is the honest lever; loosening the quality gates on THIS universe just
    buys value traps, which this project has already documented twice (ADBE, AOS).

    Runtime scales linearly -- sp1000 is roughly 2.5x the S&P-500 run, so it belongs on a
    slower cadence than the Saturday job until it has proven itself."""
    if name == "sp500":
        return sp500()
    if name == "sp400":
        return _wiki_symbols("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies")
    if name == "sp1000":   # 500 + 400 midcap, deduped, order preserved
        seen, out = set(), []
        for t in sp500() + _wiki_symbols("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"):
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        return out
    raise SystemExit(f"unknown universe {name!r} (sp500 | sp400 | sp1000)")


def risk_metrics_from_panel(close, years):
    """Compute Sharpe/Sortino/Calmar for one ticker's close series over last `years`."""
    s = close.dropna()
    n = int(252 * years)
    s = s.iloc[-n:] if len(s) > n else s
    if len(s) < 50:
        return np.nan, np.nan, np.nan
    r = s.pct_change().dropna()
    if r.std() == 0:
        return np.nan, np.nan, np.nan
    sharpe = r.mean() / r.std() * np.sqrt(252)
    downside = r[r < 0]
    sortino = r.mean() / downside.std() * np.sqrt(252) if len(downside) > 5 and downside.std() > 0 else np.nan
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    return float(sharpe), float(sortino), float(calmar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--universe", default="sp500", choices=["sp500", "sp400", "sp1000"],
                    help="sp500 (default, weekly) | sp400 midcap | sp1000 both (~2.5x runtime)")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "reports", "sp500_screen.csv"))
    ap.add_argument("--sleep", type=float, default=0.3, help="throttle between names (rate-limit safety)")
    args = ap.parse_args()

    tickers = universe(args.universe)
    if args.limit:
        tickers = tickers[args.start_index:args.start_index + args.limit]
    else:
        tickers = tickers[args.start_index:]
    print(f"Universe: {len(tickers)} tickers. Bulk-downloading 3y price history ...")

    panel = yf.download(tickers, period="3y", interval="1d", auto_adjust=True,
                        progress=False, group_by="column", threads=True)
    closes = panel["Close"] if "Close" in panel.columns.get_level_values(0) else panel
    print("Price history in. Screening fundamentals name-by-name "
          "(this is the slow part) ...\n")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cols = ["ticker", "price", "dcf_lo", "dcf_hi", "dcf_base", "verdict",
            "method", "confidence", "candidate_ok", "val_note",
            "roic", "roic_gt_wacc", "piotroski", "piotroski_max", "lev_flag",
            "sharpe1", "sortino1", "calmar1", "sharpe3", "candidate"]
    # fresh file with header
    pd.DataFrame(columns=cols).to_csv(args.out, index=False)

    n_done, n_ok, candidates = 0, 0, []
    n_unvalued, unvalued, blocked = 0, [], []
    for i, tk in enumerate(tickers):
        n_done += 1
        try:
            t = yf.Ticker(tk)
            info = t.info
            price = info.get("currentPrice") or info.get("regularMarketPrice")
            if price is None:
                cser = closes[tk] if tk in getattr(closes, "columns", []) else None
                price = float(cser.dropna().iloc[-1]) if cser is not None and cser.dropna().size else None
            cf = t.cashflow
        except Exception:
            time.sleep(args.sleep)
            continue

        if price is None:
            time.sleep(args.sleep)
            continue

        base, bull, bear, vmeta = dcf_range_auto(cf, None, info, ticker=t)
        if not isinstance(base, dict):
            n_unvalued += 1
            unvalued.append((tk, base if isinstance(base, str) else "no data"))
            time.sleep(args.sleep)
            continue  # negative FCF / no data -- counted, not silently dropped

        vals = sorted(v["per_share"] for v in [base, bull, bear] if isinstance(v, dict))
        lo, hi = vals[0], vals[-1]
        if not vmeta["candidate_ok"]:
            # A row must not assert a verdict its own confidence field disowns. MU printed
            # "Overvalued" against a $4.19 bear floor on an $823 tape -- that ratio measures
            # the MODEL's inapplicability, not the company's price. "Overvalued by 196x" is
            # not a claim any DCF has standing to make.
            verdict = "No verdict -- model not applicable"
        elif price < lo:
            verdict = "UNDERVALUED"
        elif price > hi:
            verdict = "Overvalued"
        else:
            verdict = "Inside range"

        cser = closes[tk] if tk in getattr(closes, "columns", []) else pd.Series(dtype=float)
        s1, so1, c1 = risk_metrics_from_panel(cser, 1)
        s3, _, _ = risk_metrics_from_panel(cser, 3)

        # only pay for ROIC/Piotroski/leverage on names that are actually cheap
        roic = pio = lev = None
        if price < lo:
            roic = roic_check(t, base["discount"])
            pio = piotroski_score(t)
            lev = leverage_check(t)

        roic_val = roic["roic"] if roic else np.nan
        roic_gt = roic["creates_value"] if roic else None
        pio_s = pio[0] if pio else np.nan
        pio_m = pio[1] if pio else np.nan
        lev_flag = bool(lev and lev["flags"])

        gates_ok = bool(
            price < lo and roic_gt and pio and pio[1] >= 6 and pio[0] >= 7 and not lev_flag
        )
        # A cyclical whose cycle position cannot be located is valued and then BARRED from
        # the candidate flag. The dangerous case is a trough-year cyclical whose median-
        # inflated DCF makes it look genuinely cheap: "we cannot tell" must never read as
        # "passed". Blocked names are listed at the end, never silently dropped.
        is_candidate = bool(gates_ok and vmeta["candidate_ok"])
        if gates_ok and not vmeta["candidate_ok"]:
            blocked.append((tk, price, lo, vmeta["reason"]))
        if is_candidate:
            candidates.append((tk, price, lo, roic_val, pio_s, pio_m, s3))

        row = dict(ticker=tk, price=round(price, 2), dcf_lo=round(lo, 2), dcf_hi=round(hi, 2),
                   dcf_base=round(base["per_share"], 2), verdict=verdict,
                   method=vmeta["method"], confidence=vmeta["confidence"],
                   candidate_ok=vmeta["candidate_ok"], val_note=vmeta["reason"],
                   roic=round(roic_val, 4) if roic_val == roic_val else "",
                   roic_gt_wacc=roic_gt if roic_gt is not None else "",
                   piotroski=pio_s if pio_s == pio_s else "", piotroski_max=pio_m if pio_m == pio_m else "",
                   lev_flag=lev_flag, sharpe1=round(s1, 2) if s1 == s1 else "",
                   sortino1=round(so1, 2) if so1 == so1 else "", calmar1=round(c1, 2) if c1 == c1 else "",
                   sharpe3=round(s3, 2) if s3 == s3 else "", candidate=is_candidate)
        pd.DataFrame([row]).to_csv(args.out, mode="a", header=False, index=False)
        n_ok += 1

        if n_done % 25 == 0:
            print(f"  ...{n_done}/{len(tickers)} scanned, {n_ok} valued, {len(candidates)} candidates so far")
        time.sleep(args.sleep)

    print(f"\nDone. {n_ok}/{len(tickers)} names valued. Full results -> {args.out}")
    print("=" * 90)
    print(f"CANDIDATES (cheap < bear-case DCF, ROIC>WACC, Piotroski>=7, no leverage flag): {len(candidates)}")
    print("=" * 90)
    for tk, price, lo, roic, ps, pm, s3 in sorted(candidates, key=lambda x: x[1] / x[2]):
        s3s = f"{s3:.2f}" if s3 == s3 else "n/a"
        rs = f"{roic:.1%}" if roic == roic else "n/a"
        print(f"  {tk:6} ${price:8.2f}  vs bear ${lo:7.2f}  |  ROIC {rs:>6}  |  Piotroski {ps:.0f}/{pm:.0f}  |  3y Sharpe {s3s}")
    if blocked:
        print("\n" + "=" * 90)
        print(f"PASSED EVERY GATE BUT BARRED -- cycle position not locatable ({len(blocked)}):")
        print("=" * 90)
        for tk, price, lo, why in sorted(blocked, key=lambda x: x[0]):
            print(f"  {tk:6} ${price:8.2f}  vs bear ${lo:7.2f}  |  {why}")
        print("  These are NOT rejections. They are names the normalized model cannot place")
        print("  in its cycle -- re-underwrite by hand on mid-cycle earning power, or skip.")
    if unvalued:
        print(f"\n{n_unvalued} name(s) could not be valued at all (no DCF produced): "
              + ", ".join(f"{tk} ({why})" for tk, why in unvalued[:25])
              + (" ..." if len(unvalued) > 25 else ""))

    print("\nEVERY candidate needs the ADBE-style qualitative dig before it means anything --")
    print("mechanical value passers across 500 names skew toward traps. Leads, not picks.")


if __name__ == "__main__":
    main()
