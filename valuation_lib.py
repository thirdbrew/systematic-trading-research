"""
Shared valuation toolkit -- used by intrinsic_value_check.py and stock_screen.py
====================================================================================
Consolidated here so both scripts stay in sync (a bug fixed in one no longer
risks staying broken in the other -- this module previously existed as two
independent, drifting copies).

Five complementary lenses, each addressing a specific known weakness of the
others -- none is a validated trading signal on its own (see each script's
header for the standing caveat: this project's own systematic testing found
long-only value has no proven standalone edge):

  DCF (margin-of-safety)  -- is it statistically cheap/expensive? Shown as a
    bear/base/bull RANGE; only trust a verdict when price is OUTSIDE the full
    range, not just past the midpoint (Graham's margin of safety).

  ROIC vs WACC            -- is the underlying business a value creator? A
    stock can look cheap on DCF and still be a VALUE TRAP if it earns less
    than its own cost of capital (see PFE in stock_screen.py's first run).

  PIOTROSKI F-SCORE       -- a 9-point fundamental-strength checklist
    (Piotroski 2000), built specifically to separate real value opportunities
    from value traps among statistically cheap stocks -- directly extends the
    ROIC check with a broader, well-established quality signal covering
    profitability trend, leverage trend, liquidity trend, dilution, and
    operating-efficiency trend (not just a single-year snapshot).

  LEVERAGE / SOLVENCY     -- orthogonal risk check: a company can have good
    ROIC and a good Piotroski score and still be financially fragile if it's
    over-levered. Debt/equity + interest coverage catch that.

  SHARPE / SORTINO / CALMAR -- how has the stock's own price actually
    behaved? Sharpe penalizes up- and down-volatility equally (flatters
    volatile names); Sortino only penalizes downside; Calmar (CAGR/maxDD)
    captures tail/drawdown risk the other two miss.

Weight a read MORE when multiple of these agree; weight it LESS when only one
looks good (that's the PFE lesson: cheap DCF + failing ROIC = trap).
"""

import json
import os
import numpy as np
import pandas as pd
import yfinance as yf

RISK_FREE = 0.045
ERP = 0.05
TERMINAL_G = 0.025
STAGE1_YEARS = 5

# Thresholds live in config.json per Constitution rule 8 (single source of truth).
# Defaults here are the fallback when the key is absent, not a second opinion.
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
try:
    with open(_CFG_PATH, encoding="utf-8") as _fh:
        _VCFG = json.load(_fh).get("valuation", {})
except Exception:
    _VCFG = {}

# peak-to-trough FCF swing, as a multiple of the median, above which a name is
# treated as cyclical even with no loss year. Measured 2026-08-01: MU 10.3,
# KO 0.68, GILD 0.32.
FCF_SPREAD_MAX = _VCFG.get("fcf_spread_max", 1.5)
# how far current revenue may sit from median revenue before we admit we cannot
# tell where in the cycle the company is standing.
CYCLE_POSITION_MAX = _VCFG.get("cycle_position_max", 2.0)
MIN_NORMALIZATION_YEARS = _VCFG.get("min_normalization_years", 4)

# ADDYY's OTC-ADR listing reports ~2x the real share count via yfinance (a data
# bug on the secondary listing, not a real ADR ratio) -- use the primary listing.
PRIMARY_LISTING_OVERRIDE = {"ADDYY": "ADS.DE"}

FCF_KEY_CANDIDATES = ["Free Cash Flow"]
OCF_KEY_CANDIDATES = ["Operating Cash Flow", "Total Cash From Operating Activities",
                      "Cash Flow From Continuing Operating Activities"]
CAPEX_KEY_CANDIDATES = ["Capital Expenditure", "Capital Expenditures"]


def fx_rate(from_ccy, to_ccy):
    if from_ccy == to_ccy or not from_ccy or not to_ccy:
        return 1.0
    try:
        px = yf.Ticker(f"{from_ccy}{to_ccy}=X").history(period="5d")["Close"].dropna()
        return float(px.iloc[-1]) if len(px) else 1.0
    except Exception:
        return 1.0


def get_fcf_history(cf):
    key = next((k for k in FCF_KEY_CANDIDATES if k in cf.index), None)
    if key:
        return cf.loc[key].dropna()
    ocf_key = next((k for k in OCF_KEY_CANDIDATES if k in cf.index), None)
    capex_key = next((k for k in CAPEX_KEY_CANDIDATES if k in cf.index), None)
    if ocf_key and capex_key:
        return (cf.loc[ocf_key] + cf.loc[capex_key]).dropna()
    return None


def get_ocf_history(cf):
    key = next((k for k in OCF_KEY_CANDIDATES if k in cf.index), None)
    return cf.loc[key].dropna() if key else None


def sharpe_sortino_calmar(ticker, years):
    try:
        hist = yf.Ticker(ticker).history(period=f"{years}y")["Close"].dropna()
        if len(hist) < 50:
            return np.nan, np.nan, np.nan
        r = hist.pct_change().dropna()
        sharpe = r.mean() / r.std() * np.sqrt(252)
        downside = r[r < 0]
        sortino = r.mean() / downside.std() * np.sqrt(252) if len(downside) > 5 else np.nan
        eqcurve = (1 + r).cumprod()
        cagr = eqcurve.iloc[-1] ** (252 / len(r)) - 1
        mdd = (eqcurve / eqcurve.cummax() - 1).min()
        calmar = cagr / abs(mdd) if mdd < 0 else np.nan
        return float(sharpe), float(sortino), float(calmar)
    except Exception:
        return np.nan, np.nan, np.nan


def get_revenue_history(fin):
    key = next((k for k in ["Total Revenue", "Operating Revenue"] if k in fin.index), None)
    return fin.loc[key].dropna() if key is not None else None


def shares_outstanding(info, ticker=None):
    """(count, source). yfinance's `info` drops sharesOutstanding on some names -- live on
    MU 2026-08-01 -- which used to return None from dcf() and silently delete the name from
    the whole screen. The balance sheet carries the count; use it rather than fail open."""
    shares = info.get("sharesOutstanding")
    if shares:
        return float(shares), "info"
    if ticker is not None:
        try:
            bs = ticker.balance_sheet
            key = next((k for k in ["Ordinary Shares Number", "Share Issued"] if k in bs.index), None)
            if key is not None:
                v = float(bs.loc[key].dropna().iloc[0])
                if v > 0:
                    return v, "balance_sheet"
        except Exception:
            pass
    return None, None


def fcf_margin_history(cf, fin):
    """FCF as a share of revenue, per fiscal year, on dates present in BOTH statements.

    Through-cycle MARGIN is far more stable than through-cycle FCF dollars, which is the
    whole reason a normalized valuation works on a cyclical. Mis-pairing a cash-flow year
    with the wrong revenue year would silently manufacture that stability, so years that
    do not line up are dropped rather than matched positionally."""
    fcf_hist = get_fcf_history(cf)
    rev_hist = get_revenue_history(fin) if fin is not None else None
    if fcf_hist is None or rev_hist is None:
        return None
    common = fcf_hist.index.intersection(rev_hist.index)
    if not len(common):
        return None
    f = fcf_hist.loc[common].astype(float)
    r = rev_hist.loc[common].astype(float)
    m = (f / r.where(r > 0))
    return m.dropna().sort_index(ascending=False)


def cyclicality(cf, spread_threshold=None):
    """Is this business cyclical enough that a trailing-median FCF misdescribes it?

    Deliberately computed from the cash-flow statement ALONE -- the screen already holds it
    for every name, so this costs no extra fetch and can run on the full universe. The
    sector-name exclusion list it backs up cannot do this: a list covers the instances
    someone recalled, and semiconductors were not on a list drawn up with oil in mind."""
    threshold = FCF_SPREAD_MAX if spread_threshold is None else spread_threshold
    fcf_hist = get_fcf_history(cf)
    if fcf_hist is None or not len(fcf_hist):
        return None
    f = fcf_hist.astype(float)
    n = int(len(f))
    sign_flip = bool(f.min() < 0 < f.max())
    med = abs(float(f.median()))
    spread = float(f.max() - f.min()) / med if med > 0 else float("inf")
    is_cyclical = bool(n >= 2 and (sign_flip or spread > threshold))
    if sign_flip:
        reason = f"FCF changes sign across {n} years (loss year present)"
    elif is_cyclical:
        reason = f"peak-to-trough FCF swing is {spread:.1f}x the median (limit {threshold})"
    elif n < 2:
        reason = f"only {n} year of FCF -- not enough to judge"
    else:
        reason = f"FCF swing {spread:.1f}x median, within the {threshold}x limit"
    return dict(is_cyclical=is_cyclical, sign_flip=sign_flip, spread=spread, n=n, reason=reason)


def dcf_normalized(cf, fin, info, growth_adj=0.0, disc_adj=0.0,
                   revenue_base="current", ticker=None):
    """DCF anchored on NORMALIZED EARNING POWER instead of trailing FCF dollars.

    base FCF = median(FCF_t / Revenue_t) x revenue_base

    Two changes from the standard path, both required for a cyclical:
      1. The margin is normalized over the cycle; the revenue base is stated separately, so
         a peak year inflates the base openly rather than through a median nobody reads.
      2. Growth is TERMINAL_G, not the clipped analyst figure. On MU that figure was +345.7%
         damped to 259% and then clipped to the 8% ceiling -- when the clip binds that hard
         the ceiling is the output and the model contributed nothing.

    revenue_base: 'current' (TTM, which is what a peak or a trough actually looks like now),
    'median' (mid-cycle), or 'conservative' (the lower of the two -- always the safe side,
    whichever end of the cycle we are standing at)."""
    margins = fcf_margin_history(cf, fin)
    if margins is None or not len(margins):
        return None
    margin = float(margins.median())
    if margin <= 0:
        return "negative_fcf"

    rev_hist = get_revenue_history(fin).astype(float)
    rev_current = info.get("totalRevenue")
    rev_current = float(rev_current) if rev_current else float(rev_hist.iloc[0])
    rev_median = float(rev_hist.median())
    chosen = {"current": rev_current,
              "median": rev_median,
              "conservative": min(rev_current, rev_median)}.get(revenue_base)
    if chosen is None:
        raise ValueError(f"unknown revenue_base {revenue_base!r}")

    out = dcf(cf, info, disc_adj=disc_adj, ticker=ticker,
              fcf_override=margin * chosen,
              growth_override=max(TERMINAL_G + growth_adj, 0.0))
    if isinstance(out, dict):
        out.update(normalized=True, margin=margin, revenue_base=revenue_base,
                   revenue_used=chosen, revenue_current=rev_current, revenue_median=rev_median,
                   margin_years=int(len(margins)))
    return out


def dcf_range_auto(cf, fin, info, ticker=None):
    """(base, bull, bear, meta) -- routes cyclicals to the normalized method automatically.

    `meta['candidate_ok']` is the load-bearing field. A cyclical whose cycle position cannot
    be located gets valued anyway, and is then BARRED from the candidate flag: the screen's
    dangerous failure is a trough-year cyclical whose median-inflated DCF makes it look
    genuinely cheap, and 'we cannot tell' must not read as 'passed'."""
    cyc = cyclicality(cf)
    if not cyc or not cyc["is_cyclical"]:
        base, bull, bear = dcf_range(cf, info, ticker=ticker)
        return base, bull, bear, dict(
            method="standard", confidence="high", candidate_ok=isinstance(base, dict),
            cyclicality=cyc, reason=(cyc or {}).get("reason", "no FCF history"))

    if fin is None and ticker is not None:
        # Revenue is only needed on this branch, and the branch is rare -- fetching
        # financials for all ~900 names to serve the few would triple the screen's runtime.
        try:
            fin = ticker.financials
        except Exception:
            fin = None

    base = dcf_normalized(cf, fin, info, revenue_base="current", ticker=ticker)
    if not isinstance(base, dict):
        return base, None, None, dict(
            method="normalized", confidence="low", candidate_ok=False, cyclicality=cyc,
            reason="cyclical, and the normalized base could not be computed "
                   f"({base if base else 'revenue or FCF history unavailable'})")
    bull = dcf_normalized(cf, fin, info, growth_adj=0.015, disc_adj=-0.015,
                          revenue_base="current", ticker=ticker)
    bear = dcf_normalized(cf, fin, info, growth_adj=-0.015, disc_adj=0.015,
                          revenue_base="conservative", ticker=ticker)

    margins = fcf_margin_history(cf, fin)
    margin_sign_flip = bool(margins.min() < 0 < margins.max())
    ratio = (max(base["revenue_current"], base["revenue_median"])
             / max(min(base["revenue_current"], base["revenue_median"]), 1e-9))

    if base["margin_years"] < MIN_NORMALIZATION_YEARS:
        confidence, reason = "low", (
            f"only {base['margin_years']} years of FCF margin -- too few to call any of them "
            "mid-cycle")
    elif margin_sign_flip and ratio > CYCLE_POSITION_MAX:
        confidence, reason = "low", (
            f"loss year in the margin history AND revenue is {ratio:.1f}x from its own median "
            f"(limit {CYCLE_POSITION_MAX}x) -- the cycle position cannot be located, so the "
            "normalized value is not trustworthy in either direction")
    elif ratio > CYCLE_POSITION_MAX:
        confidence, reason = "low", (
            f"revenue is {ratio:.1f}x from its own median (limit {CYCLE_POSITION_MAX}x) -- "
            "too far from mid-cycle to normalize against")
    else:
        confidence, reason = "medium", (
            f"cyclical ({cyc['reason']}), but revenue sits {ratio:.2f}x from its median, so "
            "the cycle position is locatable; valued on a "
            f"{base['margin']:.1%} through-cycle FCF margin over {base['margin_years']} years")

    return base, bull, bear, dict(
        method="normalized", confidence=confidence, candidate_ok=(confidence != "low"),
        cyclicality=cyc, reason=reason, margin=base["margin"],
        revenue_current=base["revenue_current"], revenue_median=base["revenue_median"],
        revenue_ratio=ratio)


def dcf(cf, info, growth_adj=0.0, disc_adj=0.0, fcf_override=None,
        growth_override=None, ticker=None):
    """Returns a dict, or the sentinel string 'negative_fcf' (real finding, not
    missing data), or None (data unavailable).

    `fcf_override` / `growth_override` are how dcf_normalized() reuses the discounting
    machinery without duplicating it; every other caller is unaffected."""
    fcf_hist = get_fcf_history(cf)
    if fcf_hist is None or len(fcf_hist) < 2:
        return None
    fcf_series = fcf_hist.astype(float)
    # NORMALIZE the base with the MEDIAN to strip one-off years (legal settlements, capex spikes,
    # working-capital swings). Anchoring a DCF on a single depressed/elevated year is the classic
    # way to get a wildly wrong intrinsic value (e.g. KO's 2024-25 FCF was ~half normal on one-offs).
    if fcf_override is not None:
        fcf_base = float(fcf_override)
    else:
        fcf_base = float(fcf_series.median())
        if fcf_base <= 0:
            recent = float(fcf_series.iloc[0])
            if recent <= 0:
                return "negative_fcf"
            fcf_base = recent
    # GROWTH: a noisy 4-point FCF CAGR can collapse to 0% (or spike) on one bad/good year. Use the
    # MORE CONSERVATIVE of revenue/earnings growth as a stabler FCF-growth proxy, damped 0.75x,
    # floored at terminal growth (a profitable going concern doesn't shrink nominally forever) and
    # capped at 8% for a mature company. Falls back to a modest 3% if analyst growth is unavailable.
    if growth_override is not None:
        growth = float(growth_override)
    else:
        cand = [g for g in (info.get("revenueGrowth"), info.get("earningsGrowth"))
                if isinstance(g, (int, float)) and g == g]
        proxy = min(cand) if cand else 0.03
        growth = max(float(np.clip(0.75 * proxy, TERMINAL_G, 0.08)) + growth_adj, 0.0)
    beta = info.get("beta")
    if not beta or beta != beta:
        beta = 1.0
    discount = max(RISK_FREE + beta * ERP + disc_adj, TERMINAL_G + 0.01)
    shares, shares_source = shares_outstanding(info, ticker)
    if not shares:
        return None
    pv, fcf = 0.0, fcf_base
    for yr in range(1, STAGE1_YEARS + 1):
        fcf *= (1 + growth)
        pv += fcf / (1 + discount) ** yr
    terminal = fcf * (1 + TERMINAL_G) / (discount - TERMINAL_G)
    pv += terminal / (1 + discount) ** STAGE1_YEARS
    return dict(per_share=pv / shares, growth=growth, discount=discount, fcf_base=fcf_base,
                shares=shares, shares_source=shares_source, normalized=False)


def dcf_range(cf, info, ticker=None):
    """Base/bull/bear per-share values, or a sentinel/None propagated from base."""
    base = dcf(cf, info, ticker=ticker)
    if not isinstance(base, dict):
        return base, None, None
    bull = dcf(cf, info, growth_adj=0.03, disc_adj=-0.015, ticker=ticker)
    bear = dcf(cf, info, growth_adj=-0.03, disc_adj=0.015, ticker=ticker)
    return base, bull, bear


def roic_check(t, discount_rate, fx=1.0):
    try:
        fin, bs = t.financials, t.balance_sheet
        ebit = float(fin.loc["EBIT"].iloc[0]) * fx
        tax_rate = min(max(float(fin.loc["Tax Rate For Calcs"].iloc[0]), 0.0), 0.40)
        invested_capital = float(bs.loc["Invested Capital"].iloc[0]) * fx
        if invested_capital <= 0:
            return None
        roic = ebit * (1 - tax_rate) / invested_capital
        if roic != roic:  # NaN -> data unavailable, NOT a value-trap signal
            return None
        return dict(roic=roic, wacc=discount_rate, creates_value=roic > discount_rate)
    except Exception:
        return None


def _safe(series_or_none, i):
    try:
        v = series_or_none.iloc[i]
        return float(v) if v == v else None
    except Exception:
        return None


def _ratio(num_series, den_series, i):
    """Safe num/den at row i: None if either value is missing or denominator is 0."""
    num, den = _safe(num_series, i), _safe(den_series, i)
    if num is None or den is None or den == 0:
        return None
    return num / den


def piotroski_score(t):
    """9-point Piotroski F-Score. Returns (score, max_possible, breakdown dict).
    max_possible < 9 when some inputs are unavailable -- tests are SKIPPED, not
    scored as failures, so a low max_possible means 'less confidence', not
    'weaker company'."""
    try:
        fin, bs, cf = t.financials, t.balance_sheet, t.cashflow
    except Exception:
        return None

    pts, maxpts, detail = 0, 0, {}

    def test(name, cur, prev, better_if_higher=True, cur_only=False):
        nonlocal pts, maxpts
        if cur is None or (not cur_only and prev is None):
            detail[name] = "n/a"
            return
        maxpts += 1
        if cur_only:
            passed = cur > 0
        else:
            passed = (cur > prev) if better_if_higher else (cur < prev)
        pts += int(passed)
        detail[name] = "pass" if passed else "fail"

    net_income = fin.loc["Net Income"] if "Net Income" in fin.index else None
    total_assets = bs.loc["Total Assets"] if "Total Assets" in bs.index else None
    roa0 = _ratio(net_income, total_assets, 0)
    roa1 = _ratio(net_income, total_assets, 1)
    test("ROA positive", roa0, None, cur_only=True)
    test("ROA improving", roa0, roa1)

    ocf = get_ocf_history(cf)
    ocf0 = _safe(ocf, 0) if ocf is not None else None
    test("Operating cash flow positive", ocf0, None, cur_only=True)

    ni0 = _safe(net_income, 0) if net_income is not None else None
    if ocf0 is not None and ni0 is not None:
        maxpts += 1
        passed = ocf0 > ni0
        pts += int(passed)
        detail["Cash flow quality (OCF > net income)"] = "pass" if passed else "fail"
    else:
        detail["Cash flow quality (OCF > net income)"] = "n/a"

    ltd = bs.loc["Long Term Debt"] if "Long Term Debt" in bs.index else None
    test("Leverage decreasing", _ratio(ltd, total_assets, 0), _ratio(ltd, total_assets, 1),
         better_if_higher=False)

    ca = bs.loc["Current Assets"] if "Current Assets" in bs.index else None
    cl = bs.loc["Current Liabilities"] if "Current Liabilities" in bs.index else None
    test("Current ratio improving", _ratio(ca, cl, 0), _ratio(ca, cl, 1))

    shares_key = next((k for k in ["Ordinary Shares Number", "Share Issued"] if k in bs.index), None)
    shares = bs.loc[shares_key] if shares_key else None
    test("No new share dilution", _safe(shares, 0), _safe(shares, 1), better_if_higher=False)

    rev = fin.loc["Total Revenue"] if "Total Revenue" in fin.index else None
    gp = fin.loc["Gross Profit"] if "Gross Profit" in fin.index else None
    test("Gross margin improving", _ratio(gp, rev, 0), _ratio(gp, rev, 1))

    test("Asset turnover improving", _ratio(rev, total_assets, 0), _ratio(rev, total_assets, 1))

    return pts, maxpts, detail


def leverage_check(t):
    try:
        fin, bs = t.financials, t.balance_sheet
        total_debt = float(bs.loc["Total Debt"].iloc[0]) if "Total Debt" in bs.index else None
        equity = float(bs.loc["Stockholders Equity"].iloc[0]) if "Stockholders Equity" in bs.index else None
        ebit = float(fin.loc["EBIT"].iloc[0]) if "EBIT" in fin.index else None
        interest = float(fin.loc["Interest Expense"].iloc[0]) if "Interest Expense" in fin.index else None
        de = total_debt / equity if total_debt is not None and equity else None
        coverage = ebit / abs(interest) if ebit is not None and interest else None
        flags = []
        if de is not None and de > 2.0:
            flags.append(f"D/E {de:.1f} elevated (>2.0)")
        if coverage is not None and coverage < 3.0:
            flags.append(f"interest coverage {coverage:.1f}x thin (<3x)")
        return dict(de=de, coverage=coverage, flags=flags)
    except Exception:
        return None
