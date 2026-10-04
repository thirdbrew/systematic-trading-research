"""Grade bucket_policy_2026_08 against the bar committed at c29451c.

Reads whatever reports/bucket_policy_2026_08_metrics.json holds and grades it.
Does NOT recompute, re-tune or re-run anything -- grading is a separate act from
producing the number, on purpose.

Writes reports/bucket_policy_2026_08_grade.md. The .md is deliberate: .gitignore:8
excludes reports/*.txt, and the Mac receives reports/ only through git, so a .txt
grade report would exist on this PC and nowhere else.

Run:  python grade_bucket_policy.py
"""
import io
import json
import os

import numpy as np
import pandas as pd

import prereg
import stats_lib as sl

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "reports", "bucket_policy_2026_08_metrics.json")
RETURNS = os.path.join(HERE, "reports", "bucket_policy_2026_08_returns.csv")
OUT = os.path.join(HERE, "reports", "bucket_policy_2026_08_grade.md")
NAME = "bucket_policy_2026_08"


def main():
    with io.open(METRICS, "r", encoding="utf-8") as fh:
        m = json.load(fh)

    # The three registered criteria, and NOTHING else. Reading them out by name
    # rather than passing the whole metrics dict keeps a stray key from silently
    # becoming a fourth bar.
    results = {
        "sharpe_edge_vs_vti": float(m["sharpe_edge_vs_vti"]),
        "maxdd_edge_vs_vti": float(m["maxdd_edge_vs_vti"]),
        "rsst_sim_corr": float(m["rsst_sim_corr"]),
    }

    graded = prereg.grade(NAME, results)
    report = graded["report"]

    lines = [report, "", "=" * 74, "STANDARD BATTERY", "=" * 74, ""]

    rets = pd.read_csv(RETURNS, index_col=0, parse_dates=True)
    pol = rets["policy"].dropna()
    vti = rets["vti"].dropna()
    common = pol.index.intersection(vti.index)
    pol, vti = pol.loc[common], vti.loc[common]

    lines.append("window: %s to %s  (%d return days)"
                 % (m["window_start"], m["window_end"], len(common)))
    lines.append("cost:   %.1f bp round trip; %d rebalances, %.3f total turnover"
                 % (m["cost_bps_round_trip"], m["n_rebalances"], m["total_turnover"]))
    lines.append("")

    # sharpe_ci returns (point, low, high). Unpacking it as a 2-tuple is what kept this
    # script from ever producing its artifact -- and a grade report that does not exist
    # is how a failing gate ends up circulating as a footnote instead of a verdict.
    _p, lo, hi = sl.sharpe_ci(pol.to_numpy())
    _pv, lo_v, hi_v = sl.sharpe_ci(vti.to_numpy())
    lines.append("1) edge and uncertainty")
    lines.append("  policy   Sharpe %6.3f   95%% CI [%6.3f, %6.3f]"
                 % (sl.sharpe(pol.to_numpy()), lo, hi))
    lines.append("  VTI B&H  Sharpe %6.3f   95%% CI [%6.3f, %6.3f]"
                 % (sl.sharpe(vti.to_numpy()), lo_v, hi_v))
    lines.append("  edge %+.4f" % results["sharpe_edge_vs_vti"])
    if lo < hi_v and lo_v < hi:
        lines.append("  [!] the intervals OVERLAP -- this edge is not distinguishable "
                     "from noise")
    lines.append("")

    diff = (pol - vti).to_numpy()
    rng = np.random.default_rng(42)
    boot = []
    n, block = len(diff), 20
    for _ in range(2000):
        idx = rng.integers(0, max(1, n - block), size=int(np.ceil(n / block)))
        s = np.concatenate([diff[i:i + block] for i in idx])[:n]
        boot.append(sl.sharpe(pol.to_numpy()) - sl.sharpe(vti.to_numpy())
                    if s.std() == 0 else s.mean() / s.std() * np.sqrt(252))
    blo, bhi = np.percentile(boot, [2.5, 97.5])
    lines.append("2) paired difference (block bootstrap, 20d blocks, 2000 reps)")
    lines.append("  Sharpe of the DIFFERENCE series: 95%% CI [%+.3f, %+.3f]" % (blo, bhi))
    lines.append("  contains zero: %s" % ("YES" if blo <= 0 <= bhi else "no"))
    # This statistic's sign is OPPOSITE to the headline edge, and it is the one line
    # in the report a reader is most likely to misread as supporting the policy.
    # Say what it means in words, like every other diagnostic here.
    if bhi < 0:
        lines.append("  [!] READ THE SIGN. This is the information ratio of "
                     "(policy - VTI), and it")
        lines.append("      is NEGATIVE and excludes zero: the policy's mean return "
                     "reliably LAGS")
        lines.append("      VTI. It does not contradict the +%.4f Sharpe edge -- that "
                     "edge comes" % results["sharpe_edge_vs_vti"])
        lines.append("      from LOWER VOLATILITY, not from higher return. Two "
                     "different questions;")
        lines.append("      this one answers 'does it earn more?' with a no.")
    lines.append("")

    lines.append("3) benchmarks (same window, same cost treatment)")
    for k, b in m.get("benchmarks", {}).items():
        lines.append("  %-8s Sharpe %6.3f  CAGR %+7.2f%%  maxDD %7.2f%%"
                     % (k, b["sharpe"], b["cagr"] * 100.0, b["maxdd"] * 100.0))
    lines.append("  %-8s Sharpe %6.3f  CAGR %+7.2f%%  maxDD %7.2f%%"
                 % ("POLICY", m["policy_sharpe"], m["policy_cagr"] * 100.0,
                    m["policy_maxdd"] * 100.0))
    lines.append("")

    lines.append("4) the validity gate")
    lines.append("  rsst_sim_corr %.4f over %d overlapping live days (spliced %s)"
                 % (m["rsst_sim_corr"], m["rsst_live_days"], m["rsst_spliced_from"]))
    if results["rsst_sim_corr"] < 0.90:
        lines.append("  [!] THE GATE FAILED. RSST has %d live days against a 19-year"
                     % m["rsst_live_days"])
        lines.append("      window, so ~96% of the System bucket is SIMULATED. With the")
        lines.append("      simulation not tracking the fund, criteria 1 and 2 are")
        lines.append("      measuring a CONSTRUCTION, not the policy. They are reported")
        lines.append("      above and they do NOT carry a verdict.")
    lines.append("")

    d = m.get("sim_vs_real_diagnostics") or {}
    if d:
        lines.append("5) what the gate CANNOT see (Pearson is scale- and "
                     "location-invariant)")
        lines.append("  sim CAGR %+.2f%%  vs real %+.2f%%   gap %+.2fpp/yr"
                     % (d["sim_cagr"] * 100, d["real_cagr"] * 100,
                        d["cagr_gap_sim_minus_real"] * 100))
        lines.append("  sim vol  %6.2f%%  vs real %6.2f%%   sim maxDD %.2f%% "
                     "vs real %.2f%%"
                     % (d["sim_vol_ann"] * 100, d["real_vol_ann"] * 100,
                        d["sim_maxdd"] * 100, d["real_maxdd"] * 100))
        lines.append("  OLS sim on real: beta %.3f  alpha %+.2fbp/day"
                     % (d["ols_beta_sim_on_real"], d["ols_alpha_bp_per_day"]))
        if "corr_spy_vs_real" in d:
            lines.append("  corr(sim, real) %.4f  vs  corr(SPY ALONE, real) %.4f"
                         % (d["corr_sim_vs_real"], d["corr_spy_vs_real"]))
            lines.append("  The entire trend sleeve buys %+.3f of correlation over "
                         "simply holding SPY." % d["corr_bought_by_the_sleeve"])
        lines.append("")
    cf = m.get("counterfactual_system_all_vti") or {}
    if cf:
        lines.append("6) attribution counterfactual -- delete the simulated leg")
        lines.append("  System = 100%% VTI: sharpe_edge %+.4f (vs %+.4f), "
                     "maxdd_edge %+.4f (vs %+.4f)"
                     % (cf["sharpe_edge_vs_vti"], m["sharpe_edge_vs_vti"],
                        cf["maxdd_edge_vs_vti"], m["maxdd_edge_vs_vti"]))
        lines.append("  The drawdown edge barely moves, so it is NOT coming from")
        lines.append("  managed-futures diversification. It is the bucket weights.")
        lines.append("")
    if "sharpe_edge_vs_vti_excess_cash" in m:
        lines.append("7) Sharpe convention")
        lines.append("  graded, excess-of-zero (stats_lib):  edge %+.4f"
                     % m["sharpe_edge_vs_vti"])
        lines.append("  excess-of-cash (^IRX, %.4f%%/yr):    edge %+.4f"
                     % (m.get("mean_cash_rate_ann", 0.0) * 100,
                        m["sharpe_edge_vs_vti_excess_cash"]))
        if m.get("breakeven_rf_ann") is not None:
            lines.append("  the edge reaches zero at a constant rf of %.4f%%/yr"
                         % (m["breakeven_rf_ann"] * 100))
        lines.append("")
    lines.append("Construction caveats in full: bucket_policy_2026_08_construction.md")
    lines.append("")

    text = "\n".join(lines) + "\n"
    tmp = OUT + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, OUT)

    print(text)
    print("wrote %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
