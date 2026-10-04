"""
Intrinsic value cross-check for a list of companies -- v3
==========================================================================
Five complementary lenses (see valuation_lib.py for the full rationale on
each): margin-of-safety DCF, ROIC vs WACC, Piotroski F-Score, leverage/
solvency, and Sharpe/Sortino/Calmar. None is a validated trading signal on
its own -- weight a read more when several agree, less when only one does.

Reminder: uncorr_screen.py already found long-only value (IWD) has +0.89
correlation to plain equity beta and no standalone edge in this project's own
testing. "Looks good on this screen" != "will outperform." Discretionary
context for the satellite sleeve, not a new validated strategy.

Run: python intrinsic_value_check.py
"""

import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import warnings
from valuation_lib import (fx_rate, dcf_range_auto, roic_check, piotroski_score,
                           leverage_check, sharpe_sortino_calmar, PRIMARY_LISTING_OVERRIDE)

warnings.filterwarnings("ignore")

# Illustrative default list of large, mature cash-flow businesses. Pass your own
# with --tickers.
TICKERS = ["JNJ", "PG", "MMM", "CAT", "HD"]

# Tickers a cash-flow DCF cannot value, with the reason printed instead of a
# number. Typical cases: pre-profit companies with negative free cash flow (a
# speculative growth bet, not a value case), and closed-end funds or trusts that
# hold private companies (no free cash flow of their own; intrinsic value would be
# the NAV of the holdings, not derivable from public cash-flow statements).
# Shape: NOT_APPLICABLE = {"TICKER": "Pre-profit / negative free cash flow."}
NOT_APPLICABLE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=None,
                    help="override the default ticker list, e.g. --tickers MU INTC")
    tickers = ap.parse_args().tickers or TICKERS

    print("Fetching fundamentals + financials + price history ...\n")
    rows, notes = [], []
    for tk in tickers:
        try:
            price = float(yf.Ticker(tk).history(period="5d")["Close"].dropna().iloc[-1])
        except Exception:
            price = np.nan
        s1, so1, c1 = sharpe_sortino_calmar(tk, 1)
        risk_str = f"{s1:.2f}/{so1:.2f}/{c1:.2f}" if s1 == s1 else "n/a"

        if tk in NOT_APPLICABLE:
            rows.append([tk, f"${price:.2f}", "N/A", "N/A", "N/A", risk_str, "N/A", "N/A"])
            notes.append(f"  {tk}: {NOT_APPLICABLE[tk]}")
            continue

        fund_tk = PRIMARY_LISTING_OVERRIDE.get(tk, tk)
        t = yf.Ticker(tk)
        tf = yf.Ticker(fund_tk) if fund_tk != tk else t
        info = tf.info
        fin_ccy = info.get("financialCurrency") or "USD"
        fx = fx_rate(fin_ccy, "USD")
        cf_usd = tf.cashflow * fx if fx != 1.0 else tf.cashflow
        fin_usd = tf.financials * fx if fx != 1.0 else tf.financials

        base, bull, bear, vmeta = dcf_range_auto(cf_usd, fin_usd, info, ticker=tf)
        src_note = f"  [fundamentals from primary listing {fund_tk}]" if fund_tk != tk else ""

        if base == "negative_fcf":
            rows.append([tk, f"${price:.2f}", "N/A", "N/A", "N/A", risk_str, "N/A", "FCF-negative, no DCF"])
            notes.append(f"  {tk}: most recent fiscal-year FCF is NEGATIVE (real business fact -- "
                         f"heavy capex/expansion -- not missing data). A trailing-FCF DCF can't anchor "
                         f"on it. (REITs like this need FFO/AFFO, not implemented here.)")
            continue
        if base is None:
            rows.append([tk, f"${price:.2f}", "N/A", "N/A", "N/A", risk_str, "N/A", "insufficient data"])
            notes.append(f"  {tk}: DCF inputs unavailable (fx {fin_ccy}->USD: {fx:.3f}).{src_note}")
            continue

        vals = sorted(v["per_share"] for v in [base, bull, bear] if isinstance(v, dict))
        lo, hi = vals[0], vals[-1]
        if not vmeta["candidate_ok"]:
            verdict = "NOT VALUABLE THIS WAY -- cycle position unknown"
        elif price < lo:
            verdict = f"Undervalued (below bear ${lo:.0f})"
        elif price > hi:
            verdict = f"Overvalued (above bull ${hi:.0f})"
        else:
            verdict = "Inside range -- no confident call"

        roic = roic_check(tf, base["discount"], fx)
        pio = piotroski_score(tf)
        lev = leverage_check(tf)

        pio_str = f"{pio[0]}/{pio[1]}" if pio else "n/a"
        roic_str = (f"{roic['roic']:.1%} vs {roic['wacc']:.1%} "
                   f"({'value-creating' if roic['creates_value'] else 'VALUE TRAP RISK'})") if roic else "n/a"
        lev_str = ("; ".join(lev["flags"]) if lev and lev["flags"] else
                  ("clean" if lev else "n/a"))

        rows.append([tk, f"${price:.2f}", f"${lo:.0f}-${hi:.0f}", f"${base['per_share']:.0f}",
                    vmeta["method"], risk_str, pio_str, verdict])
        method_note = ""
        if vmeta["method"] == "normalized":
            method_note = (f" NORMALIZED on a {base['margin']:.1%} through-cycle FCF margin "
                           f"x ${base['revenue_used']/1e9:.1f}B revenue "
                           f"({base['revenue_base']}); confidence {vmeta['confidence']} -- "
                           f"{vmeta['reason']}.")
        notes.append(f"  {tk}: {base['growth']:.1%} growth, {base['discount']:.1%} discount. "
                     f"ROIC {roic_str}. Leverage: {lev_str}.{method_note}{src_note}")

    df = pd.DataFrame(rows, columns=["Ticker", "Price", "DCF range", "DCF base", "Method",
                                     "Sharpe/Sortino/Calmar(1y)", "Piotroski F", "Verdict"])
    print("=" * 115)
    print("INTRINSIC VALUE v3 -- DCF (margin-of-safety) + ROIC-vs-WACC + Piotroski F-Score + leverage + risk")
    print("=" * 115)
    print(df.to_string(index=False))
    print("\nPiotroski F-Score: 9-pt fundamental checklist (profitability/leverage/liquidity/dilution/")
    print("efficiency trend). 7-9 = strong, 3-4 = average, 0-2 = weak. Denominator < 9 = some tests")
    print("skipped for missing data (less confidence), not a penalty.")
    print("\nNotes:")
    for n in notes:
        print(n)
    print("\nWeight a read MORE when multiple lenses agree (e.g. overvalued + near a 52w high +")
    print("already a large weight); weight it LESS when only one lens flags it. None of this is validated the way")
    print("the 70/30 system's backtests are.")


if __name__ == "__main__":
    main()
