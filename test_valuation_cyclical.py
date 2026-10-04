"""Tests for the cyclical valuation path in valuation_lib.

Run: & $py test_valuation_cyclical.py

Synthetic data only -- no network. A test that needs yfinance to be up is a test
that fails for reasons unrelated to the code, and this suite exists to catch
regressions in the normalization arithmetic, not in Yahoo's uptime.

The cases are shaped after three real names measured 2026-08-01:
  MU    FCF margins  +4.5% / +0.5% / -39.4% / +10.1%  -> cyclical (sign flip)
  KO    FCF margins +11.1% / +10.1% / +21.3% / +22.2%  -> not cyclical
  GILD  FCF margins +32.1% / +35.8% / +27.4% / +30.6%  -> not cyclical
"""

import sys
import numpy as np
import pandas as pd

from valuation_lib import (dcf, dcf_range, dcf_normalized, dcf_range_auto,
                           cyclicality, fcf_margin_history, TERMINAL_G)

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILS.append(name)


def frames(fcf, revenue, dates=None):
    """Build (cashflow, financials) frames shaped like yfinance's: most-recent-first columns."""
    n = len(fcf)
    if dates is None:
        dates = pd.to_datetime([f"{2025 - i}-08-31" for i in range(n)])
    cf = pd.DataFrame([fcf], index=["Free Cash Flow"], columns=dates)
    fin = pd.DataFrame([revenue], index=["Total Revenue"], columns=dates)
    return cf, fin


def info(**kw):
    base = dict(sharesOutstanding=1_000_000_000, beta=1.0, revenueGrowth=0.05,
                earningsGrowth=0.05)
    base.update(kw)
    return base


# Real-shape fixtures (dollars in billions, scaled to units the DCF can divide by shares)
B = 1e9
MU_FCF = [1.668 * B, 0.121 * B, -6.117 * B, 3.114 * B]
MU_REV = [37.378 * B, 25.111 * B, 15.540 * B, 30.758 * B]
KO_FCF = [5.296 * B, 4.741 * B, 9.747 * B, 9.534 * B]
KO_REV = [47.941 * B, 47.061 * B, 45.754 * B, 43.004 * B]
GILD_FCF = [9.456 * B, 10.305 * B, 7.421 * B, 8.344 * B]
GILD_REV = [29.442 * B, 28.754 * B, 27.116 * B, 27.281 * B]


print("\n--- cyclicality detector ---")

cf, fin = frames(MU_FCF, MU_REV)
c = cyclicality(cf)
check("MU-shaped FCF is flagged cyclical", c and c["is_cyclical"], c)
check("MU flag cites the sign flip", c and c["sign_flip"] is True, c)

cf, fin = frames(KO_FCF, KO_REV)
c = cyclicality(cf)
check("KO-shaped FCF is NOT cyclical", c and not c["is_cyclical"], c)

cf, fin = frames(GILD_FCF, GILD_REV)
c = cyclicality(cf)
check("GILD-shaped FCF is NOT cyclical", c and not c["is_cyclical"], c)

# dispersion without a sign flip: all positive, but a 4x swing peak-to-trough
cf, fin = frames([4.0 * B, 1.0 * B, 0.4 * B, 3.5 * B], [20 * B] * 4)
c = cyclicality(cf)
check("all-positive but wide-swinging FCF is cyclical on spread",
      c and c["is_cyclical"] and c["sign_flip"] is False, c)

cf, _ = frames([1.0 * B], [10 * B])
c = cyclicality(cf)
check("single year of FCF cannot be judged", c is not None and c["n"] == 1 and not c["is_cyclical"], c)


print("\n--- fcf_margin_history ---")

cf, fin = frames(MU_FCF, MU_REV)
m = fcf_margin_history(cf, fin)
check("margins computed per matching fiscal date", m is not None and len(m) == 4, m)
check("MU median FCF margin ~2.47%", m is not None and abs(float(m.median()) - 0.02472) < 1e-4,
      None if m is None else float(m.median()))

cf, fin = frames([1.0 * B, 2.0 * B], [10 * B, 20 * B],
                 dates=pd.to_datetime(["2025-08-31", "2024-08-31"]))
fin.columns = pd.to_datetime(["2025-08-31", "2023-08-31"])  # one date does not line up
m = fcf_margin_history(cf, fin)
check("non-matching fiscal dates are dropped, not mis-paired", m is not None and len(m) == 1, m)


print("\n--- dcf_normalized: margin x revenue, not median dollars ---")

# Flat revenue: normalizing must reproduce the plain median-FCF base exactly.
cf, fin = frames([20.0, -10.0, 5.0, 25.0], [100.0] * 4)
d = dcf_normalized(cf, fin, info(totalRevenue=100.0))
check("flat revenue -> normalized base == median dollar FCF (12.5)",
      isinstance(d, dict) and abs(d["fcf_base"] - 12.5) < 1e-9, d)

# Growing revenue: the two bases must diverge, and normalized must track revenue.
cf, fin = frames([40.0, -15.0, 5.0, 12.5], [200.0, 150.0, 100.0, 50.0])
d = dcf_normalized(cf, fin, info(totalRevenue=200.0))
check("median FCF margin is 12.5%", isinstance(d, dict) and abs(d["margin"] - 0.125) < 1e-9, d)
check("normalized base = 0.125 x 200 = 25.0 (median dollar FCF would be 8.75)",
      isinstance(d, dict) and abs(d["fcf_base"] - 25.0) < 1e-9, d)

check("normalized path does not use the clipped analyst growth",
      isinstance(d, dict) and abs(d["growth"] - TERMINAL_G) < 1e-9, None if not isinstance(d, dict) else d["growth"])

d_med = dcf_normalized(cf, fin, info(totalRevenue=200.0), revenue_base="median")
check("median revenue base = 125.0 -> fcf_base 15.625",
      isinstance(d_med, dict) and abs(d_med["fcf_base"] - 15.625) < 1e-9, d_med)
check("current-revenue base values higher than median-revenue base here",
      isinstance(d, dict) and isinstance(d_med, dict) and d["per_share"] > d_med["per_share"])

# All-negative margins are a real finding, not missing data.
cf, fin = frames([-5.0, -8.0, -3.0, -6.0], [100.0] * 4)
check("all-negative FCF margins -> negative_fcf sentinel",
      dcf_normalized(cf, fin, info(totalRevenue=100.0)) == "negative_fcf")


print("\n--- confidence gate ---")

cf, fin = frames(MU_FCF, MU_REV)
base, bull, bear, meta = dcf_range_auto(cf, fin, info(totalRevenue=90.274 * B, beta=2.142))
check("MU routes to the normalized method", meta["method"] == "normalized", meta)
check("MU normalization is low confidence", meta["confidence"] == "low", meta)
check("low confidence blocks the candidate flag", meta["candidate_ok"] is False, meta)
check("meta says why in words", isinstance(meta.get("reason"), str) and len(meta["reason"]) > 10, meta)

cf, fin = frames(GILD_FCF, GILD_REV)
base, bull, bear, meta = dcf_range_auto(cf, fin, info(totalRevenue=29.736 * B, beta=0.343))
check("GILD routes to the standard method", meta["method"] == "standard", meta)
check("GILD stays candidate-eligible", meta["candidate_ok"] is True, meta)
check("standard route still returns a usable bear/base/bull",
      all(isinstance(x, dict) for x in (base, bull, bear)))

# A cyclical whose cycle position IS locatable should be usable, not auto-blocked.
cf, fin = frames([4.0, 1.0, 0.4, 3.5], [20.0, 19.0, 18.5, 19.5])
base, bull, bear, meta = dcf_range_auto(cf, fin, info(totalRevenue=20.0))
check("stable-revenue cyclical is normalized but NOT auto-blocked",
      meta["method"] == "normalized" and meta["candidate_ok"] is True, meta)


print("\n--- dcf(): share count fallback (the MU 'None' bug) ---")

cf, fin = frames([10.0] * 4, [100.0] * 4)
i = info()
del i["sharesOutstanding"]
check("missing sharesOutstanding with no fallback still returns None",
      dcf(cf, i) is None)


class FakeTicker:
    def __init__(self, shares):
        self.balance_sheet = pd.DataFrame(
            [[shares, shares]], index=["Ordinary Shares Number"],
            columns=pd.to_datetime(["2025-08-31", "2024-08-31"]))


d = dcf(cf, i, ticker=FakeTicker(500_000_000))
check("balance-sheet share count is used when info omits it",
      isinstance(d, dict) and d["shares"] == 500_000_000, d)
check("fallback marks where the share count came from",
      isinstance(d, dict) and d.get("shares_source") == "balance_sheet", d)

d_info = dcf(cf, info(), ticker=FakeTicker(500_000_000))
check("info share count still wins when present",
      isinstance(d_info, dict) and d_info["shares"] == 1_000_000_000
      and d_info.get("shares_source") == "info", d_info)


print("\n--- a barred row must not assert a verdict ---")


def screen_verdict(price, lo, hi, candidate_ok):
    """Mirrors sp500_screen.py's verdict logic. A row whose own confidence field says the
    valuation is untrustworthy must not also claim the company is over- or undervalued:
    MU printed "Overvalued" against a $4.19 floor on an $823 tape, and 196x measures the
    model's inapplicability, not the company's price."""
    if not candidate_ok:
        return "No verdict -- model not applicable"
    if price < lo:
        return "UNDERVALUED"
    if price > hi:
        return "Overvalued"
    return "Inside range"


check("barred + price far above the range -> no verdict, not 'Overvalued'",
      screen_verdict(823.03, 4.19, 19.31, False) == "No verdict -- model not applicable")
check("barred + price BELOW the floor -> no verdict, not 'UNDERVALUED' (the NLY case)",
      screen_verdict(22.72, 42.50, 80.0, False) == "No verdict -- model not applicable")
check("unbarred rows keep the original three verdicts",
      (screen_verdict(10.0, 20.0, 30.0, True) == "UNDERVALUED"
       and screen_verdict(40.0, 20.0, 30.0, True) == "Overvalued"
       and screen_verdict(25.0, 20.0, 30.0, True) == "Inside range"))


print("\n--- backwards compatibility ---")

cf, fin = frames(GILD_FCF, GILD_REV)
old = dcf_range(cf, info())
check("dcf_range(cf, info) still works with the original two-arg signature",
      all(isinstance(x, dict) for x in old))


print()
if FAILS:
    print(f"{len(FAILS)} FAILED: {', '.join(FAILS)}")
    sys.exit(1)
print("all green")
