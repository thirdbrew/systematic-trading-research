"""
Tax-location lab -- where should the trend sleeve live?
=======================================================
Question from the 2026-07-14 brainstorm: the TSMOM sleeve passed the lab bar
but DIY monthly churn realizes ST gains in taxable. Options: (a) keep RSST
(~1.0% ER, wrapper internalizes turnover), (b) DIY TSMOM sleeve in TAXABLE,
(c) DIY TSMOM sleeve in a ROTH (churn tax-free).

PRE-REGISTERED (set before running):
  DIY-in-taxable ships ONLY if its net-of-tax CAGR edge over the RSST-proxy
  sleeve exceeds +0.5%/yr at a 12% ST rate (an illustrative assumption: a low
  federal bracket; 0/22/32% are reported alongside). Roth verdict = gross TSMOM edge vs the 1.0% ER saving.

Tax model (stated assumptions, conservative where uncertain):
  - Sleeve P&L treated 100% short-term (some holds exceed 1y -> conservative).
  - Annual netting: tax = rate * max(net sleeve gain this year, 0); losses
    carry forward. Tax paid out of the sleeve at each year-end.
  - RSST proxy = same gross TSMOM sleeve minus 1.0%/yr ER, zero distributions
    (optimistic for RSST; makes the DIY case HARDER to pass -> conservative
    direction for the ship decision... no: optimistic RSST raises the bar for
    DIY, which is the conservative direction for CHANGING anything. Good.)
  - Base equity leg (VTI) untouched in all scenarios: buy-hold, deferred.

Run:
  & $env:LOCALAPPDATA\\Programs\\Python\\Python312\\python.exe tax_location_lab.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")
import trend_ensemble_lab as L

ER_RSST = 0.010
RATES = [0.0, 0.12, 0.22, 0.32]


def after_tax(slv, rate):
    """Apply annual ST tax on net positive sleeve P&L, loss carryforward.
    Works on simple-return series; tax debited on the last day of each year."""
    if rate == 0:
        return slv
    out = slv.copy()
    eq = 1.0
    carry = 0.0
    years = slv.groupby(slv.index.year)
    adj = []
    for _, yr in years:
        eq0 = eq
        eq = eq0 * float((1 + yr).prod())
        gain = eq - eq0 + carry          # carry is negative or 0
        tax = rate * max(gain, 0.0)
        carry = min(gain, 0.0)
        r = yr.copy()
        if tax > 0:
            # debit tax from the final day's return
            r.iloc[-1] = (1 + r.iloc[-1]) * (eq - tax) / eq - 1
            eq -= tax
        adj.append(r)
    return pd.concat(adj)


def main():
    print("Fetching 15y ...")
    raw = yf.download(L.TICKERS, period="15y", interval="1d",
                      auto_adjust=True, progress=False, group_by="column")
    cl = raw["Close"].dropna()
    rets = cl.pct_change().fillna(0.0)
    bil = rets["BIL"]
    fin = bil + L.SPREAD / 252
    spy = rets["SPY"]
    rebal = list(cl.groupby(cl.index.to_period("M")).tail(1).index)
    cum = (1 + rets).cumprod()

    def monthly(sig):
        return sig.reindex(rebal).reindex(cl.index).ffill()

    gross12 = cum.shift(21) / cum.shift(12 * 21)
    rf12 = cum["BIL"].shift(21) / cum["BIL"].shift(12 * 21)
    t12 = pd.DataFrame({a: (gross12[a] > rf12).astype(float) for a in L.A5})
    tsm = L.volmanage(L.sleeve(monthly(t12), rets, fin, L.A5), cl, rebal)
    rsst_proxy = tsm - ER_RSST / 252

    a0 = cl.index[340]
    print(f"\nwindow {a0.date()} -> {cl.index[-1].date()}   "
          f"sleeve = TSMOM 12-1 x5 vol-managed (lab winner)")
    print("=" * 78)
    print(f"{'sleeve scenario':<42}{'CAGR':>8}{'Sharpe':>8}"
          f"{'vs RSST':>10}")
    print("-" * 78)
    base = L.stat(rsst_proxy.loc[a0:])
    rows = [("RSST proxy (gross - 1.0% ER, no tax)", rsst_proxy)]
    rows += [(f"DIY taxable @ {r:.0%} ST", after_tax(tsm.loc[a0:], r))
             for r in RATES]
    rows += [("DIY in ROTH (gross, no tax, no ER)", tsm)]
    for name, r in rows:
        c, s, _ = L.stat(r.loc[a0:])
        edge = c - base[0]
        print(f"{name:<42}{c:>+8.2%}{s:>8.2f}{edge:>+10.2%}")
    print("-" * 78)
    c12 = L.stat(after_tax(tsm.loc[a0:], 0.12).loc[a0:])[0] - base[0]
    print(f"PRE-REGISTERED BAR: DIY-taxable @12% must beat RSST proxy by "
          f">+0.50%/yr.\nMeasured edge: {c12:+.2%}/yr -> "
          f"{'SHIP DIY-taxable' if c12 > 0.005 else 'KEEP RSST in taxable'}")
    print("\nStack-dose reference per $10,000 of hypothetical notional (100/x "
          "effective, MA-sleeve stack economics):")
    for dose in [0.3, 0.5, 1.0]:
        p = spy + dose * rsst_proxy
        c, s, m = L.stat(p.loc[a0:])
        print(f"  100/{dose*100:.0f}: CAGR {c:+.1%}  Sharpe {s:.2f}  "
              f"maxDD {m:.0%}  (= ${abs(m)*10000:,.0f} per $10,000)")


if __name__ == "__main__":
    main()
