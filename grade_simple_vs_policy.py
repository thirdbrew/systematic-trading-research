"""Grade simple_vs_policy_2026_08 against the bar committed at 16d8e49.

Reads reports/simple_vs_policy_2026_08_metrics.json as it stands. Recomputes
nothing -- grading is a separate act from producing the number.

Writes reports/simple_vs_policy_2026_08_grade.md (.md, never .txt: .gitignore:8
excludes reports/*.txt and the Mac receives reports/ only through git).
"""
import io
import json
import os

import prereg

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "reports", "simple_vs_policy_2026_08_metrics.json")
OUT = os.path.join(HERE, "reports", "simple_vs_policy_2026_08_grade.md")
NAME = "simple_vs_policy_2026_08"


def main():
    with io.open(METRICS, "r", encoding="utf-8") as fh:
        m = json.load(fh)

    results = {
        "policy_excluded_from_mcs": bool(m["policy_excluded_from_mcs"]),
        "spa_p_simple_vs_policy": float(m["spa_p_simple_vs_policy"]),
        "best_simple_also_beats_policy_on_maxdd":
            bool(m["best_simple_also_beats_policy_on_maxdd"]),
    }
    report = prereg.grade(NAME, results)["report"]

    L = [report, "", "=" * 74, "READ THIS BEFORE QUOTING THE VERDICT", "=" * 74, ""]

    grid = {round(r["rf_ann_flat"], 4): r for r in m["rf_sensitivity"]["flat_grid"]}
    z = grid.get(0.0)

    L += [
        "THE REGISTRATION DID NOT PIN THE RISK-FREE RATE, AND THE VERDICT TURNS ON IT.",
        "That is a defect in the bar I wrote, not in the code that ran.",
        "",
        "  basis                          MCS p    crit 1   SPA p    crit 2   verdict",
        "  ---------------------------------------------------------------------------",
        "  rf = 0 (stats_lib default)     %6.4f   %-6s   %6.4f   %-6s   PASS 3/3"
        % (z["mcs_policy_p"], "pass" if z["policy_excluded_from_mcs"] else "FAIL",
           z["spa_p"], "pass" if z["spa_p"] < 0.05 else "FAIL"),
        "  realised ^IRX (%.4f%%/yr)     %6.4f   %-6s   %6.4f   %-6s   FAIL 1/3"
        % (m["rf_ann_realised"] * 100, m["mcs_pvalues"]["policy"],
           "pass" if m["policy_excluded_from_mcs"] else "FAIL",
           m["spa_p_simple_vs_policy"],
           "pass" if m["spa_p_simple_vs_policy"] < 0.05 else "FAIL"),
        "",
        "GRADED ON THE REALISED ^IRX BASIS, for two reasons stated together so the",
        "choice can be judged:",
        "  1. Excess of the risk-free rate IS the definition of a Sharpe ratio. rf=0",
        "     over a window where cash paid 1.46%/yr systematically flatters the",
        "     low-return, low-vol end of the slate -- which is where the winner sits.",
        "  2. It is the reading that goes AGAINST the claim I had already made",
        "     (that a simple mix beats the policy). Picking the convention",
        "     that vindicates my prior statement, after seeing that it does, is",
        "     exactly the move pre-registration exists to prevent.",
        "",
        "Anyone re-reading this may reasonably prefer rf=0 for consistency with",
        "bucket_policy_2026_08, which stats_lib graded excess-of-zero. That is why both",
        "rows are printed rather than one. What NOBODY may do is quote the PASS row",
        "without this block.",
        "",
        "=" * 74, "WHAT THE SLATE ACTUALLY SHOWS", "=" * 74, "",
        "  policy         Sharpe %6.4f   maxDD %7.2f%%   CAGR %+6.2f%%"
        % (m["policy_sharpe"], m["policy_maxdd"] * 100, m["policy_cagr"] * 100),
        "  %-14s Sharpe %6.4f   maxDD %7.2f%%   (best of the 8, on Sharpe)"
        % (m["best_simple_name"], m["best_simple_sharpe"],
           m["best_simple_maxdd"] * 100),
        "",
        "  [!] THE BEST SIMPLE MIX IS 40/60, NOT 60/40. The 60/40 that won the earlier",
        "      battery is not the winner once the slate is declared and costed.",
        "",
    ]

    f = m["flattered_daily_6040"]
    L += [
        "  [!] AND THE 'FLATTERING' I PREDICTED RAN THE OTHER WAY. I expected the old",
        "      daily-rebalanced, zero-cost 60/40 to be flattered versus a tradable one.",
        "      Measured: costless-daily Sharpe %.4f, tradable annual-rebalance %.4f."
        % (f["sharpe"], f["tradable_sharpe"]),
        "      The TRADABLE version is BETTER by %+.4f. Daily rebalancing hurt this pair"
        % f["sharpe_gap_tradable_minus_flattered"],
        "      over this window; my stated reason for re-testing was wrong in direction,",
        "      though re-testing was still right because the slate and the search price",
        "      were what actually mattered.",
        "",
    ]

    u = m["maxdd_gap_uncertainty"]["by_block_size"]
    L += [
        "  [!] THE ONE CRITERION THAT PASSES IS THE WEAKEST-EVIDENCED. The drawdown gap",
        "      is a point comparison with no interval, as registered. Resampled with the",
        "      8-way Sharpe pick redone inside every replicate, the gap goes negative in",
        "      %.1f%% of histories at block 10 and %.1f%% at block 252."
        % (u["10"]["prob_le_zero"] * 100, u["252"]["prob_le_zero"] * 100),
        "      Not regraded -- the registration states a point comparison and redefining",
        "      it after seeing the result would be the goalpost move.",
        "",
        "MCS survivors (90%%, Sharpe basis, excess of realised cash): %s"
        % ", ".join(m["mcs_included"]),
        "  All nine survive. The policy is not distinguishable from any simple mix, and",
        "  no simple mix is distinguishable from the policy. That is the honest reading:",
        "  19 years does not separate these portfolios.",
        "",
    ]

    text = "\n".join(L) + "\n"
    tmp = OUT + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, OUT)
    print(text)
    print("wrote %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
