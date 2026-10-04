"""
QuantStats tearsheet for the clean-slate portfolio vs SPY.

Presentation only. stats_lib.py stays the inference layer -- its bootstrap CIs,
Hansen SPA / StepM / Model Confidence Set and deflated Sharpe are more rigorous than
anything quantstats ships, and quantstats reports no uncertainty at all. Do not let a
pretty tearsheet talk you out of `stats_lib.compare(..., n_trials=N)`.

    .venv-tools/Scripts/python.exe tearsheet.py
"""
import warnings

import pandas as pd
import quantstats as qs
import yfinance as yf

warnings.filterwarnings("ignore")

WEIGHTS = {"VTI": 0.28, "VXUS": 0.30, "RSST": 0.30, "BIL": 0.12}
OUT = "reports/tearsheet_clean_slate.html"


def main():
    px = yf.download(list(WEIGHTS) + ["SPY"], start="2023-01-01", auto_adjust=True,
                     progress=False, group_by="column")["Close"].dropna()
    rets = px.pct_change().dropna()

    # annual rebalance -> approximated as fixed weights on daily returns. Fine here:
    # the bt run showed every cadence lands within 0.08pp CAGR of every other, so the
    # rebalance model is not what this chart is about.
    port = sum(rets[t] * w for t, w in WEIGHTS.items())
    port.name = "clean-slate 28/30/30/12"
    bench = rets["SPY"]

    print(f"window {rets.index[0].date()} -> {rets.index[-1].date()} "
          f"({len(rets)} bars, {len(rets)/252:.1f}y)")
    print(f"{'metric':<22}{'portfolio':>12}{'SPY':>12}")
    print("-" * 46)
    for label, fn in [("CAGR", qs.stats.cagr), ("Sharpe", qs.stats.sharpe),
                      ("Sortino", qs.stats.sortino), ("max drawdown", qs.stats.max_drawdown),
                      ("volatility", qs.stats.volatility), ("Calmar", qs.stats.calmar)]:
        print(f"{label:<22}{fn(port):>12.3f}{fn(bench):>12.3f}")
    print("-" * 46)
    print(f"{'beta vs SPY':<22}{qs.stats.greeks(port, bench)['beta']:>12.3f}")
    print(f"{'corr vs SPY':<22}{port.corr(bench):>12.3f}")

    qs.reports.html(port, benchmark=bench, output=OUT,
                    title="Clean-slate portfolio vs SPY")
    print(f"\nwrote {OUT}")
    print("CAVEAT: 2.9y, one regime (US large-cap dominance). This window cannot "
          "distinguish a good design from a lucky one -- see reports/prereg/.")


if __name__ == "__main__":
    main()
