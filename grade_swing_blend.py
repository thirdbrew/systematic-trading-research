"""Grade swing_blend_2026_08 against the bar committed at 3a591ea.

Reads reports/swing_blend_2026_08_metrics.json as it stands. Recomputes nothing.
Writes reports/swing_blend_2026_08_grade.md (.md, never .txt).
"""
import io
import json
import os

import prereg

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "reports", "swing_blend_2026_08_metrics.json")
TABLE = os.path.join(HERE, "reports", "swing_blend_2026_08_table.md")
OUT = os.path.join(HERE, "reports", "swing_blend_2026_08_grade.md")
NAME = "swing_blend_2026_08"


def main():
    with io.open(METRICS, "r", encoding="utf-8") as fh:
        m = json.load(fh)

    results = {
        "best_blend_sharpe_edge": float(m["best_blend_sharpe_edge"]),
        "best_ir_t_stat": float(m["best_ir_t_stat"]),
        "spa_p_blend_vs_benchmark": float(m["spa_p_blend_vs_benchmark"]),
    }
    report = prereg.grade(NAME, results)["report"]

    L = [report, "", "=" * 74, "WHICH CRITERIA ACTUALLY CARRY THE VERDICT", "=" * 74, "",
         "Not all three fail equally, and saying so is the point.",
         "",
         "  CRITERION 1 IS NOT ROBUST. It missed by 0.0057, and adversarial review",
         "  found two free construction choices that each swing it by more than that:",
         "",
         "  (a) The BENCHMARK IS COSTLESS AND DAILY-REBALANCED. swing_lab.benchmark()",
         "      is a daily cross-sectional mean of ~500 point-in-time member returns",
         "      with no cost term anywhere -- so the blend pays 10bp and the thing it",
         "      is measured against pays nothing. Charging the benchmark a holding",
         "      cost moves the edge 0.0443 -> 0.0461 (0.10%/yr) -> 0.0479 (0.20) ->",
         "      0.0497 (0.30). RSP's expense ratio alone is 0.20%/yr and RSP does not",
         "      even attempt daily PIT reconstitution. At 0.30%/yr criterion 1 ties or",
         "      passes.",
         "",
         "  (b) THE REBALANCE CADENCE DECIDES IT, not the cell. Holding everything",
         "      else fixed: never +0.0367, annual (REGISTERED) +0.0443, quarterly",
         "      +0.0577, monthly +0.0567, costless daily +0.0582. Three of four",
         "      plausible cadences clear the bar. Annual was pre-registered so this is",
         "      NOT a moved goalpost -- but the metric swings 0.021 on a free",
         "      parameter, four times the 0.0057 margin it failed by.",
         "",
         "  CRITERIA 2 AND 3 ARE ROBUST, AND THEY ARE THE VERDICT.",
         "    best_ir_t_stat           %.4f  against 2.0   -- misses by a wide margin"
         % results["best_ir_t_stat"],
         "    spa_p_blend_vs_benchmark %.4f  against 0.05  -- nowhere near"
         % results["spa_p_blend_vs_benchmark"],
         "  A 0.30%/yr benchmark drag moves the IR t-stat by about +0.03. Nothing in",
         "  the cost or cadence discussion rescues either one. The FAIL is real and it",
         "  rests on 2 and 3, not on 1.",
         "",
         "=" * 74, "A CLAIM IN MY OWN REGISTRATION THAT WAS WRONG", "=" * 74, "",
         "The registration said the tradable blend would land below the costless 0.957",
         "BECAUSE it pays 10bp. The prediction was right and the REASON was wrong.",
         "Measured: DC_n100's total lifetime cost is 10.3bp of initial capital over",
         "14.96 years -- 0.0069%/yr, worth 0.000184 of Sharpe. The full 0.0139 gap",
         "between the graded blend and a costless daily mix is the DRIFT/CADENCE",
         "effect; costs are 1.3% of it. Anyone reading 'charged 10bp' as meaningful",
         "friction on this number is off by two orders of magnitude.",
         ""]

    if os.path.exists(TABLE):
        L += ["=" * 74, "ALL SIXTEEN CELLS (no post-hoc pick -- every one was graded)",
              "=" * 74, ""]
        with io.open(TABLE, "r", encoding="utf-8") as fh:
            L.append(fh.read().rstrip())
        L.append("")

    L += ["=" * 74, "WHAT THIS DOES AND DOES NOT SETTLE", "=" * 74, "",
          "Per the registration, a FAIL means the diversification case fails on the",
          "SAME DATA that killed the standalone case, and the swing engine is done on",
          "this dataset until CRSP or forward evidence exists.",
          "",
          "It does NOT settle whether the strategy works. This was confirmatory on data",
          "already searched, and at n_trials=16 on 15.0y the detectable floor is 0.61",
          "Sharpe, so a null below true Sharpe ~0.6 stays uninformative. The registration",
          "said that in advance and it is still true after the result.",
          ""]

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
