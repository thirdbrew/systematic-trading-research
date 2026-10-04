"""
Tier 3: cross-validated allocation on the clean-slate universe.

THE QUESTION IS NOT "what weights does the optimiser pick". It is "are the picks
stable enough to act on". Four pre-registered improvements have failed in this project;
every one of them was an optimiser finding a pattern in noise. skfolio's contribution is
that it makes walk-forward cross-validation the default rather than an afterthought --
the same reason sklearn made cross_val_score the default in ML.

Diagnostic of record: the DISPERSION of the optimised RSST weight across folds. If
MeanRisk asks for 5% in one window and 60% in the next, the optimisation is noise and
the construction-logic answer (RSST = 30%, the stack level that passed stack_test.py's
pre-registered bar) is the better estimator -- not because it optimises anything, but
because it does not move.

    .venv-tools/Scripts/python.exe skfolio_cv.py
"""
import warnings

import numpy as np
import pandas as pd
import yfinance as yf
from skfolio import RiskMeasure
from skfolio.model_selection import WalkForward
from skfolio.optimization import EqualWeighted, InverseVolatility, MeanRisk, ObjectiveFunction
from skfolio.preprocessing import prices_to_returns

warnings.filterwarnings("ignore")

ASSETS = ["VTI", "VXUS", "RSST", "BIL"]
CLEAN_SLATE = np.array([0.28, 0.30, 0.30, 0.12])
TRAIN, TEST = 252, 63  # 1y train / 1q test, rolled forward

# The optimiser sees the three RISK assets only, on returns in EXCESS of BIL.
#
# First run of this script fed it all four on raw returns and it put 99.8% in BIL with
# a reported Sharpe of 19.8 in all seven folds. That is not an allocation opinion --
# a cash proxy has near-zero vol and positive drift, so raw-return max-Sharpe always
# degenerates to 100% cash. Identical failure mode to risk_parity_test.py, whose own
# diagnostic reads "pinned at its floor 100% of the time ... this was never really a
# risk-parity test". Cross-validation is what made it obvious: a single backtest would
# have printed one seductive Sharpe instead of the same degenerate answer seven times.
RISK = ["VTI", "VXUS", "RSST"]
CLEAN_SLATE_RISK = np.array([0.28, 0.30, 0.30]) / 0.88  # re-normalised ex-reserve


def ann(r):
    return dict(cagr=(1 + r).prod() ** (252 / len(r)) - 1,
                sharpe=r.mean() / r.std() * np.sqrt(252),
                mdd=((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min())


def main():
    px = yf.download(ASSETS, start="2023-01-01", auto_adjust=True,
                     progress=False, group_by="column")["Close"].dropna()[ASSETS]
    R = prices_to_returns(px)
    X = R[RISK].sub(R["BIL"], axis=0)          # excess over the T-bill leg
    print(f"window {X.index[0].date()} -> {X.index[-1].date()}  "
          f"({len(X)} bars, {len(X)/252:.1f}y)")
    print(f"optimiser universe: {', '.join(RISK)} (excess of BIL); "
          f"the 12% reserve is a liquidity decision, not a free variable")

    cv = WalkForward(train_size=TRAIN, test_size=TEST)
    splits = list(cv.split(X))
    print(f"walk-forward: {TRAIN}d train / {TEST}d test -> {len(splits)} folds\n")

    models = {
        "MeanRisk (max Sharpe)": MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            risk_measure=RiskMeasure.VARIANCE),
        "MeanRisk (min variance)": MeanRisk(
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            risk_measure=RiskMeasure.VARIANCE),
        "InverseVolatility": InverseVolatility(),
        "EqualWeighted": EqualWeighted(),
    }

    # ---- out-of-sample returns, fold by fold, plus the weights each fold asked for
    oos, weights = {}, {}
    for name, model in models.items():
        r, w = [], []
        for tr, te in splits:
            model.fit(X.iloc[tr])
            wt = np.asarray(model.weights_).ravel()
            w.append(wt)
            r.append(X.iloc[te].to_numpy() @ wt)
        oos[name] = pd.Series(np.concatenate(r), index=X.index[np.concatenate([te for _, te in splits])])
        weights[name] = pd.DataFrame(w, columns=RISK)

    te_idx = np.concatenate([te for _, te in splits])
    oos["clean-slate (risk sleeve)"] = pd.Series(
        X.iloc[te_idx].to_numpy() @ CLEAN_SLATE_RISK, index=X.index[te_idx])

    print(f"{'model':<26}{'OOS CAGR':>11}{'OOS Sharpe':>12}{'maxDD':>9}")
    print("-" * 58)
    for name, r in oos.items():
        s = ann(r)
        print(f"{name:<26}{s['cagr']:>+11.2%}{s['sharpe']:>12.2f}{s['mdd']:>9.1%}")
    print("-" * 58)

    # ---- THE DIAGNOSTIC
    print("\nWEIGHT STABILITY ACROSS FOLDS  (this is the point of the exercise)")
    print(f"{'model':<26}{'asset':<7}{'min':>8}{'mean':>8}{'max':>8}{'range':>9}")
    print("-" * 66)
    for name in ["MeanRisk (max Sharpe)", "MeanRisk (min variance)"]:
        w = weights[name]
        for a in RISK:
            lo, mu, hi = w[a].min(), w[a].mean(), w[a].max()
            print(f"{name:<26}{a:<7}{lo:>8.1%}{mu:>8.1%}{hi:>8.1%}{hi-lo:>9.1%}")
        print()

    rsst = weights["MeanRisk (max Sharpe)"]["RSST"]
    print(f"RSST weight asked for by max-Sharpe: {rsst.min():.0%} to {rsst.max():.0%} "
          f"across {len(rsst)} folds (spread {rsst.max()-rsst.min():.0%})")
    print("Construction-logic answer is a flat 30% in every window, by design.")

    pd.concat({k: v for k, v in weights.items()}).to_csv("reports/skfolio_cv_weights_2026-08.csv")
    print("\nwrote reports/skfolio_cv_weights_2026-08.csv")


if __name__ == "__main__":
    main()
