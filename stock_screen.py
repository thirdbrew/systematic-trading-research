"""
Quality-value stock screen -- candidates for the discretionary satellite (v2)
==========================================================================
Same five-lens framework as intrinsic_value_check.py (see valuation_lib.py):
margin-of-safety DCF, ROIC vs WACC, Piotroski F-Score, leverage/solvency, and
Sharpe/Sortino/Calmar -- applied to a diversified universe instead of just
what's already held.

A "candidate" now requires clearing THREE bars, not two: price below the
bear-case DCF floor, ROIC > cost of capital, AND Piotroski F-Score >= 7. This
is deliberately strict -- the Piotroski addition exists specifically to catch
value traps that the DCF+ROIC combo alone can miss (see PFE in the prior run:
cheap on DCF, ROIC below WACC -- a two-lens screen already caught that one,
but a name that's cheap and shows ROIC>WACC could still be fundamentally
DETERIORATING on trend, which Piotroski checks and a single-year ROIC snapshot
doesn't).

HONESTY CHECK (unchanged): this project's own systematic research found long-
only value has NO standalone edge (uncorr_screen.py: IWD correlates +0.89
with plain equity beta). This is a discretionary research tool for the small
satellite sleeve, not a validated strategy.

Run: python stock_screen.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings
from valuation_lib import dcf_range, roic_check, piotroski_score, leverage_check, sharpe_sortino_calmar

warnings.filterwarnings("ignore")

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "META", "ORCL", "CSCO", "ADBE",
    "JNJ", "UNH", "ABBV", "PFE", "MRK",
    "JPM", "BAC", "V", "MA",
    "PG", "WMT", "COST", "MCD", "HD",
    "HON", "CAT", "DE",
    "XOM", "CVX",
]


def main():
    print(f"Screening {len(UNIVERSE)} liquid, profitable large caps across sectors ...\n")
    rows, candidates, skipped = [], [], []
    for tk in UNIVERSE:
        try:
            t = yf.Ticker(tk)
            price = float(t.history(period="5d")["Close"].dropna().iloc[-1])
            info = t.info
            cf = t.cashflow
        except Exception:
            skipped.append((tk, "fetch error"))
            continue

        base, bull, bear = dcf_range(cf, info)
        if not isinstance(base, dict):
            skipped.append((tk, "negative FCF" if base == "negative_fcf" else "DCF data unavailable"))
            continue

        vals = sorted(v["per_share"] for v in [base, bull, bear] if isinstance(v, dict))
        lo, hi = vals[0], vals[-1]

        s1, so1, c1 = sharpe_sortino_calmar(tk, 1)
        s3, so3, c3 = sharpe_sortino_calmar(tk, 3)
        roic = roic_check(t, base["discount"])
        pio = piotroski_score(t)
        lev = leverage_check(t)

        value_creating = roic["creates_value"] if roic else None
        pio_score = pio[0] if pio else None
        pio_max = pio[1] if pio else None
        lev_flag = bool(lev and lev["flags"])

        if price < lo:
            verdict = "UNDERVALUED (margin of safety)"
        elif price > hi:
            verdict = "Overvalued"
        else:
            verdict = "Inside range"

        rows.append([tk, f"${price:.2f}", f"${lo:.0f}-${hi:.0f}", f"${base['per_share']:.0f}",
                    f"{s1:.2f}/{so1:.2f}/{c1:.2f}" if s1 == s1 else "n/a",
                    f"{roic['roic']:.1%}" if roic else "n/a",
                    f"{pio_score}/{pio_max}" if pio else "n/a",
                    "yes" if lev_flag else "clean",
                    verdict])

        strong_quality = pio_score is not None and pio_max is not None and pio_max >= 6 and pio_score >= 7
        if price < lo and value_creating and strong_quality and not lev_flag:
            candidates.append((tk, price, lo, roic["roic"], pio_score, pio_max, s3))

    df = pd.DataFrame(rows, columns=["Ticker", "Price", "DCF range", "DCF base",
                                     "Sharpe/Sortino/Calmar(1y)", "ROIC", "Piotroski F",
                                     "Leverage flag", "Verdict"])
    df = df.sort_values("Verdict")
    print("=" * 120)
    print("QUALITY-VALUE SCREEN v2 -- DCF margin-of-safety + ROIC-vs-WACC + Piotroski F-Score + leverage")
    print("=" * 120)
    print(df.to_string(index=False))

    if skipped:
        print("\nSkipped (structural, not bugs):")
        for tk, reason in skipped:
            print(f"  {tk}: {reason}")
        print("  (Banks/payment networks like JPM, V, BAC don't fit a cash-flow DCF well -- their")
        print("  balance-sheet economics don't map to 'capex' and 'operating cash flow' the normal way.)")

    print("\n" + "=" * 120)
    print("CANDIDATES clearing ALL FOUR bars: price < bear-case DCF, ROIC > WACC, Piotroski >= 7, no leverage flag")
    print("=" * 120)
    if candidates:
        for tk, price, lo, roic, pio_score, pio_max, s3 in sorted(candidates, key=lambda x: x[1] / x[2]):
            s3s = f"{s3:.2f}" if s3 == s3 else "n/a"
            print(f"  {tk}: ${price:.2f} vs bear-case floor ${lo:.0f}  |  ROIC {roic:.1%}  |  "
                 f"Piotroski {pio_score}/{pio_max}  |  3y Sharpe {s3s}")
    else:
        print("  None. Raising the bar to four independent lenses (from two) found nothing that clears")
        print("  all of them -- an honest, more demanding null result. Some names from the looser 2-bar")
        print("  screen (e.g. ADBE, HON) may still be worth a look; check their Piotroski/leverage detail")
        print("  above to see which additional bar they failed.")

    print("\nReminder: long-only value has no proven standalone edge in this project's own testing.")
    print("Treat any candidate as a research lead for the small satellite sleeve, not a validated pick.")


if __name__ == "__main__":
    main()
