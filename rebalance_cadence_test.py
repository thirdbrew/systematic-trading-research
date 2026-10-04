"""
Does the monthly rebalance earn its keep on the clean-slate book?

Pre-registered 2026-08-21 as `rebalance_cadence_2026_08`. The bar is deliberately set
FOR KEEPING MONTHLY -- monthly must beat annual by >= 0.10 Sharpe AND >= 0.5pp CAGR.
Fail either and the monthly job gets deleted and annual+band stands. Burden of proof
is on the incumbent, not on the simplification.

Runs in the tooling venv (bt/ffn pin older pandas than the labs):
    .venv-tools/Scripts/python.exe rebalance_cadence_test.py

Why bt and not another hand-rolled loop: target weights + rebalance rules + turnover
costs is exactly what bt is built for. diversify_test.py, stack_test.py and
risk_parity_test.py each re-implement this by hand.
"""
import warnings

import bt
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

COST = 0.0005  # 5 bps per unit turnover, same as stack_test.py
BAND = 0.07    # +/- 7pp tolerance band, the clean-slate recommendation
WEIGHTS = {"VTI": 0.28, "VXUS": 0.30, "RSST": 0.30, "BIL": 0.12}


class RunOnBandBreach(bt.Algo):
    """Rebalance only when a holding drifts more than `band` from its target.

    This is tolerance-band rebalancing (Masters 2003). bt ships calendar rebalancers
    but not a band one, which is the whole reason this class exists.
    """

    def __init__(self, targets, band):
        super().__init__()
        self.targets = targets
        self.band = band
        self.breaches = 0

    def __call__(self, target):
        if not target.children:          # first bar: establish the position
            self.breaches += 1
            return True
        for tkr, tgt in self.targets.items():
            node = target.children.get(tkr)
            cur = 0.0 if node is None else float(node.weight)
            if abs(cur - tgt) >= self.band:
                self.breaches += 1
                return True
        return False


def strategy(name, when, weights):
    return bt.Strategy(name, [when, bt.algos.SelectAll(),
                              bt.algos.WeighSpecified(**weights),
                              bt.algos.Rebalance()])


def main():
    tickers = list(WEIGHTS) + ["SPY"]
    print(f"Fetching {', '.join(tickers)} ...")
    raw = yf.download(tickers, start="2023-01-01", auto_adjust=True,
                      progress=False, group_by="column")
    px = raw["Close"].dropna()
    print(f"window {px.index[0].date()} -> {px.index[-1].date()}  "
          f"({len(px)} bars, {len(px)/252:.1f}y)  "
          f"-- RSST inception bounds this, not the choice of start date")

    book = px[list(WEIGHTS)]
    band = RunOnBandBreach(WEIGHTS, BAND)

    tests = [
        ("never (buy & hold)", bt.algos.RunOnce()),
        ("annual",             bt.algos.RunYearly()),
        ("quarterly",          bt.algos.RunQuarterly()),
        ("monthly",            bt.algos.RunMonthly()),
        (f"band +/-{BAND:.0%}",  band),
    ]
    comm = lambda q, p: abs(q * p) * COST

    runs = [bt.Backtest(strategy(n, w, WEIGHTS), book, commissions=comm)
            for n, w in tests]
    runs.append(bt.Backtest(strategy("SPY buy&hold", bt.algos.RunOnce(), {"SPY": 1.0}),
                            px[["SPY"]], commissions=comm))
    res = bt.run(*runs)

    st = res.stats
    print()
    print(f"{'cadence':<20}{'CAGR':>9}{'Sharpe':>9}{'maxDD':>9}{'vol':>9}{'turnover':>10}")
    print("-" * 66)
    rows = {}
    for name in st.columns:
        c = float(st.loc["cagr", name])
        s = float(st.loc["daily_sharpe", name])
        m = float(st.loc["max_drawdown", name])
        v = float(st.loc["daily_vol", name])
        # realised cost drag = total commissions paid / starting capital, annualised
        bkt = next(b for b in res.backtests.values() if b.name == name)
        fees = float(bkt.strategy.fees.sum())
        rows[name] = dict(cagr=c, sharpe=s, mdd=m, vol=v, fees=fees)
        print(f"{name:<20}{c:>+9.2%}{s:>9.2f}{m:>9.1%}{v:>9.1%}{fees:>10,.0f}")
    print("-" * 66)
    # NB: bt deep-copies algos into each Backtest, so `band.breaches` on the object
    # constructed above is never incremented. Read the answer off turnover instead:
    # identical fees to buy&hold means the band never fired after the opening trade.
    extra = rows[f"band +/-{BAND:.0%}"]["fees"] - rows["never (buy & hold)"]["fees"]
    print(f"band +/-{BAND:.0%}: ${extra:,.0f} of turnover beyond the opening trade"
          f"  -> fired {'NEVER' if abs(extra) < 1 else 'at least once'} in "
          f"{len(px)/252:.1f}y")

    ann, mon = rows["annual"], rows["monthly"]
    d_sharpe = mon["sharpe"] - ann["sharpe"]
    d_cagr = mon["cagr"] - ann["cagr"]
    print()
    print("PRE-REGISTERED GRADE  (rebalance_cadence_2026_08)")
    print(f"  monthly_sharpe_edge_vs_annual = {d_sharpe:+.4f}   bar >= +0.10   "
          f"{'PASS' if d_sharpe >= 0.10 else 'FAIL'}")
    print(f"  monthly_cagr_edge_vs_annual   = {d_cagr:+.4f}   bar >= +0.005  "
          f"{'PASS' if d_cagr >= 0.005 else 'FAIL'}")
    verdict = "KEEP monthly" if (d_sharpe >= 0.10 and d_cagr >= 0.005) else \
              "DELETE monthly -- annual + band stands"
    print(f"  => {verdict}")

    out = pd.DataFrame(rows).T
    out.to_csv("reports/rebalance_cadence_2026-08.csv")
    print("\nwrote reports/rebalance_cadence_2026-08.csv")
    return {"monthly_sharpe_edge_vs_annual": d_sharpe,
            "monthly_cagr_edge_vs_annual": d_cagr}


if __name__ == "__main__":
    main()
