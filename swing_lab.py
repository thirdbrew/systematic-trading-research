"""Pre-registered runner for the swing slate.

Registration: reports/prereg/swing_slate_2026_08.json  (Task 7 of the plan)
Design:       docs/superpowers/specs/2026-08-25-swing-sleeve-design.md

DO NOT RUN THE SLATE BEFORE THE REGISTRATION IS COMMITTED. prereg.grade()
refuses an uncommitted registration, and that refusal is the mechanism -- a bar
that can still be edited after the result is in is not a bar.

Console output is ASCII only.
"""

import argparse
import io
import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

import prereg
import stats_lib
import swing_lib as sl
import universe

warnings.filterwarnings("ignore")

REPORTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
SLATE = "swing_slate_2026_08"
SLEEVE = 2000.0
MAX_POSITIONS = 4
COST_BPS = 10.0
N_TRIALS = 16
YEARS = 15
WINDOW_END = "2026-08-25"   # pinned; see load_panel
YEARS_TRADABLE = 23         # 2003-08-25 -> WINDOW_END; RSP's history, not yfinance's

# Two registered questions, two benchmarks. The synthetic profile is the SPENT
# slate and must stay byte-identical in behaviour: it is the default, and every
# existing caller and test reaches it without passing anything. The tradable
# profile grades against a benchmark that could actually have been held, which
# is the only comparison a live-money decision turns on.
PROFILES = {
    "synthetic": {
        "slate": "swing_slate_2026_08",
        "years": YEARS,
        "bench_name": "equal_weight",
        "bench_desc": "equal-weight POINT-IN-TIME, per swing_lab.benchmark()",
        "bench_note": "NOT robustness.py's static-list construction; not comparable to it",
    },
    "tradable": {
        "slate": "swing_slate_tradable_2027",
        "years": YEARS_TRADABLE,
        "bench_name": "rsp_total_return",   # == tradable_bench.BENCH_NAME, asserted at use
        "bench_desc": "RSP total return, per tradable_bench.benchmark_tradable()",
        "bench_note": ("tradable and survivorship-clean; the CELLS are not, so the bias "
                       "runs FOR the candidate here -- report universe.assert_coverage"),
    },
}


def _profile(bench):
    try:
        return PROFILES[bench]
    except KeyError:
        raise ValueError("bench must be one of %s, got %r"
                         % (sorted(PROFILES), bench))


def _fetch(chunk, start, end):
    """One download attempt. Returns (frame_or_None, missing) where `missing`
    is the requested tickers with no usable Close data in the response.

    A failed ticker inside an otherwise-successful multi-ticker call does NOT
    come back as an absent column -- yfinance still allocates it a Close
    column, filled entirely with NaN (verified against live yfinance: a bogus
    symbol mixed into a real request produced `got["Close"]["BOGUS"]` fully
    NaN, not a missing key). Checking column presence alone -- an earlier
    version of this function did exactly that -- would call every such ticker
    "present" and never retry it, which is precisely the partial-failure shape
    the 2026-08-19 incident had: the call succeeded, some columns were dead.
    So the test here is "has at least one non-NaN Close value", matching the
    criterion load_panel already uses downstream (`dropna(axis=1, how="all")`).

    Even a length-1 ticker list still comes back as a MultiIndex under
    group_by="column" (verified against live yfinance), so no special-casing
    is needed for a single missing name on retry.
    """
    got = yf.download(list(chunk), start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    if got is None or got.empty:
        return None, set(chunk)
    close = got["Close"]
    have = set(close.columns[close.notna().any(axis=0)])
    return got, set(chunk) - have


def _download_chunk(chunk, start, end):
    """Download one chunk, retrying only the tickers actually missing.

    The 2026-08-19 incident dropped 352-803 tickers PER RUN while
    the yf.download calls still returned non-empty frames -- partial columns,
    not an empty result. A whole-chunk empty/non-empty retry does not detect
    that: it only fires when the entire chunk comes back empty, so a 20-25%
    per-chunk loss sails through untouched. Retrying just the missing subset
    catches that case too, and is cheaper besides.
    """
    got, missing = _fetch(chunk, start, end)
    if missing:
        if got is not None:
            # got already carries a NaN-stub column (Close, ..., every field)
            # for each ticker in `missing` -- yfinance allocates one for every
            # requested symbol whether or not it resolved. Drop those before
            # merging the retry's real columns in, or the merge leaves two
            # columns under the same (field, ticker) label: one dead, one live.
            keep = [c for c in got.columns if c[1] not in missing]
            got = got[keep]
        retry_got, still_missing = _fetch(sorted(missing), start, end)
        recovered = missing - still_missing
        print("    retry: recovered %d of %d missing, %d still missing"
              % (len(recovered), len(missing), len(still_missing)))
        if retry_got is not None and not retry_got.empty:
            got = retry_got if (got is None or got.empty) else pd.concat([got, retry_got], axis=1)
        missing = still_missing
    return got, missing


def load_panel(years=YEARS, frozen=None):
    """Point-in-time panel plus the contemporaneous cash rate.

    sp500_union downloads every name that was EVER a member over the window --
    that is what removes survivorship bias. pit_filter at the ranking step is
    the other half. Both, or neither.

    `frozen` is a directory written by panel_freeze.freeze(). When given, the
    network half is skipped entirely and the panel is read back with every
    SHA-256 verified. yfinance serves different VALUES for the same ticker-dates
    across calls (measured 2026-08-31: same shape, same 402,904 non-null cells,
    different sha), so a graded run reads a frozen panel or it grades a number
    nobody can reproduce.
    """
    if frozen is not None:
        import panel_freeze
        opens, closes, volumes, irx = panel_freeze.thaw(frozen)
        members = {}
        for d in closes.index:
            row = pd.Series(1.0, index=closes.columns)
            members[d] = set(universe.pit_filter(row, d).index)
        return opens, closes, volumes, irx, members

    # Pinned, not "today". A pre-registered experiment must be reproducible: an
    # unpinned end date silently shifts the window on every rerun, and the result
    # then carries no date range anyone can check it against.
    #
    # sp500_union_lookback computes its own window from date.today() internally,
    # which would pair a differently-dated membership union with THIS pinned
    # price window on any run date other than WINDOW_END -- a name that exited
    # the index between the two windows would silently vanish from the download
    # list, reintroducing survivorship bias for that slice. Call sp500_union
    # with these same pinned dates instead, so both halves of the point-in-time
    # correction are pinned together.
    end = pd.Timestamp(WINDOW_END)
    start = end - pd.DateOffset(years=years)
    tickers = universe.sp500_union(start, end)
    print("universe union: %d tickers over %dy" % (len(tickers), years))
    print("window: %s -> %s (%dy)" % (start.date(), end.date(), years))

    # Chunked, with a missing-subset retry per chunk. assert_coverage below is
    # the backstop; this chunking + retry is what stops it from firing in the
    # first place.
    syms = sorted(tickers) + ["SPY"]
    frames = []
    all_missing = set()
    for i in range(0, len(syms), 100):
        chunk = syms[i:i + 100]
        got, missing = _download_chunk(chunk, start, end)
        if got is not None and not got.empty:
            frames.append(got)
        all_missing |= missing
        print("  chunk %d-%d: %d columns, %d missing"
              % (i, i + len(chunk), 0 if got is None else got.shape[1], len(missing)))
    if all_missing:
        print("  missing after retry, all chunks: %d of %d requested"
              % (len(all_missing), len(syms)))
    raw = pd.concat(frames, axis=1)
    universe.assert_download(raw, required=("SPY",), min_frac=0.70, label="swing panel")

    closes = raw["Close"].dropna(axis=1, how="all")
    opens = raw["Open"].reindex(columns=closes.columns)
    volumes = raw["Volume"].reindex(columns=closes.columns)
    universe.assert_coverage(closes, min_frac=0.70, label="swing panel", union=tickers)

    irx_raw = yf.download("^IRX", start=start, end=end, auto_adjust=False, progress=False)
    irx = irx_raw["Close"].squeeze().reindex(closes.index).ffill().fillna(0.0)
    print("cash rate: ^IRX %d obs, mean %.2f pct" % (len(irx.dropna()), float(irx.mean())))

    members = {}
    for d in closes.index:
        row = pd.Series(1.0, index=closes.columns)
        members[d] = set(universe.pit_filter(row, d).index)

    return opens, closes, volumes, irx, members


def benchmark(closes, members):
    """COSTLESS, DAILY-REBALANCED equal weight over the point-in-time index.

    READ THE FIRST LINE AGAIN -- it used to say "buy-and-hold", and that was
    wrong. Taking the cross-sectional MEAN of that day's member returns is
    arithmetically a reset to equal weights at every close: yesterday's winners
    are sold back down and yesterday's losers topped up, for free, before the
    next bar is averaged. Buy-and-hold does the opposite -- it lets the weights
    drift and never trades. The two are different portfolios and they earn
    different Sharpes. On the 2-asset blends in swing_blend_lab the daily reset
    is worth +0.0215 Sharpe over never rebalancing; across ~500 names with much
    higher idiosyncratic vol the free rebalancing premium is larger and is NOT
    quantified anywhere, because only this aggregate series is saved, never the
    per-name returns needed to rebuild the buy-and-hold counterfactual.

    THIS SERIES IS NOT TRADABLE, and any lab that grades against it owes the
    reader that fact in writing. There is no cost_bps argument here and no cost
    term below: no expense ratio, no rebalancing commission, no spread on ~500
    names every single day. For scale, RSP charges 0.20%/yr and does not even
    attempt daily point-in-time reconstitution. A strategy leg charged 10bp per
    round trip and compared to this is being held to an ASYMMETRIC standard,
    and the asymmetry runs against the strategy. swing_blend_lab.py measures
    the size of that asymmetry and reports it as a disclosure; it does not
    silently correct for it, because the registered comparison series is this
    one and a spent bar does not get re-graded.

    Filters to members[d] on every date, so a name only enters the average on
    days it was actually an index member. This IMPROVES ON robustness.py's
    equal-weight construction (robustness.py:62,125): that one builds `stocks`
    once as a static list and averages it on every date without re-filtering
    by daily membership, so it includes a name's returns from before it joined
    the index and after it left. These are DIFFERENT statistics -- this lab's
    "beat the benchmark" numbers are not directly comparable to robustness.py's.
    Do not invent a third equal-weight construction; the bar for this
    experiment is stated against this one.
    """
    rets = closes.pct_change()
    out = []
    for d in rets.index:
        allowed = [t for t in members.get(d, ()) if t in rets.columns]
        row = rets.loc[d, allowed].dropna() if allowed else pd.Series(dtype=float)
        out.append(float(row.mean()) if len(row) else 0.0)
    return pd.Series(out, index=rets.index, name="equal_weight")


def run_slate(years=None, cost_bps=COST_BPS, out_csv=None, bench="synthetic",
              frozen=None):
    """Run all 16 cells and the benchmark, and write one daily-return matrix.

    All 16 go into ONE matrix because the Model Confidence Set compares them
    jointly. That requirement is why swing_lib exists as a shared module.

    `bench` selects the registered question, not just a column: it carries the
    registration name, the window length and the benchmark construction together,
    so a run can never grade one profile's cells against the other's bar.
    """
    prof = _profile(bench)
    slate, reg_years = prof["slate"], prof["years"]
    bench_name = prof["bench_name"]
    if years is None:
        years = reg_years
    # Refuse to let a non-registered run land on a production filename. The
    # window-pin check below only fires for years == YEARS, so a shakeout
    # call (years=3, say) that forgets out_csv would otherwise sail past it
    # and overwrite reports/swing_slate_2026_08_returns.csv -- the exact file
    # Task 9's grading reads -- with throwaway data, silently. This guard is
    # checked FIRST, before any download work, so a bad call fails fast
    # instead of after a long fetch. act_path below is derived from this same
    # out_csv, so a refusal here also protects the activity CSV.
    if int(years) != int(reg_years) and out_csv is None:
        raise SystemExit(
            "refusing to write production artifacts from a %dy run; the registered "
            "window is %dy. Pass out_csv=... for a shakeout." % (years, reg_years))

    opens, closes, volumes, irx, members = load_panel(years, frozen=frozen)

    # The window pin, enforced rather than promised. The Task 7 review found that
    # prereg.grade() checks only that the registration file is committed -- nothing
    # tied swing_lab.WINDOW_END to the window the bar was registered against, so a
    # later edit to WINDOW_END after an unfavourable result would still grade as
    # "validly committed". This assert is that missing tie. It fires only for the
    # registered run; a short shakeout is exempt by construction.
    if int(years) == int(reg_years):
        reg = prereg.load(slate)
        registered = "%s" % reg.get("hypothesis", "")
        start_str = str((pd.Timestamp(WINDOW_END) - pd.DateOffset(years=years)).date())
        if start_str not in registered or WINDOW_END not in registered:
            raise SystemExit(
                "WINDOW MISMATCH: running %s to %s, but the committed registration "
                "names a different window. The bar was fixed before the run and the "
                "code has drifted from it. Refusing to run."
                % (start_str, WINDOW_END))
        print("window pin OK: %s to %s matches the committed registration"
              % (start_str, WINDOW_END))

    fams = sl.build_families(closes, volumes)

    cols = {}
    activity = {}
    for f in fams:
        st = {}
        eq = sl.run_family(opens, closes, volumes, irx, f, sleeve=SLEEVE,
                           max_positions=MAX_POSITIONS, cost_bps=cost_bps,
                           members=members, stats=st)
        cols[f.key] = eq.pct_change().fillna(0.0)
        activity[f.key] = st
        print("  %-10s final $%8.2f  sharpe %5.2f  trades %4d  starved %3d  exposure %.2f"
              % (f.key, float(eq.iloc[-1]), stats_lib.sharpe(cols[f.key]),
                 st.get("entries", 0), st.get("starved_entries", 0),
                 st.get("exposure", 0.0)))

    if bench == "synthetic":
        cols[bench_name] = benchmark(closes, members)
    else:
        # imported here, not at module scope: tradable_bench imports swing_lab
        # for its download path, and a top-level import is a cycle.
        import tradable_bench
        assert bench_name == tradable_bench.BENCH_NAME, (
            "profile column %r disagrees with tradable_bench.BENCH_NAME %r"
            % (bench_name, tradable_bench.BENCH_NAME))
        cols[bench_name] = tradable_bench.benchmark_tradable(closes.index)
    rets = pd.DataFrame(cols).dropna(how="all")

    path = out_csv or os.path.join(REPORTS, "%s_returns.csv" % slate)
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        rets.to_csv(fh)
    print("wrote %s  (%d rows x %d cols)" % (path, rets.shape[0], rets.shape[1]))

    # Derive the activity path from out_csv when one was given, so an ad hoc
    # or shakeout run (out_csv set) never collides with the production
    # activity file a real (out_csv=None) run writes. A hardcoded activity
    # path here previously let a years=3 shakeout silently overwrite
    # reports/swing_slate_2026_08_activity.csv -- the same file the real
    # registered run produces -- because only the returns path honoured
    # out_csv. Both destinations are printed below so the write target is
    # visible in the run output rather than inferred from the source.
    if out_csv:
        base, ext = os.path.splitext(out_csv)
        if base.endswith("_returns"):
            base = base[:-len("_returns")]
        act_path = base + "_activity" + (ext or ".csv")
    else:
        act_path = os.path.join(REPORTS, "%s_activity.csv" % slate)
    with io.open(act_path, "w", encoding="utf-8", newline="") as fh:
        pd.DataFrame(activity).T.to_csv(fh)
    print("wrote %s" % act_path)
    print("returns -> %s   activity -> %s" % (path, act_path))

    return rets


def grade_slate(rets, bench="synthetic", emit_only=False):
    """Grade the slate against the committed bar. Every criterion must pass.

    `bench` must match the profile the returns matrix was produced under. It is
    checked against the matrix's own columns below rather than trusted, because
    grading one profile's cells against the other's registration is precisely the
    error the window pin exists to prevent, one level up.

    `emit_only=True` computes and returns the metrics WITHOUT calling
    prereg.grade and WITHOUT writing a grade file. Two reasons, both learned the
    hard way. A registration whose criteria span more than one lab cannot be
    graded from here -- prereg.grade does float(results[metric]) and raises on a
    key this function never produces -- so a merging controller collects metrics
    first and grades once. And on 2026-08-31 calling this function purely to
    verify a refactor REWROTE a spent registration's grade file and destroyed a
    hand-written provenance note appended to it. Verification must not write.
    """
    prof = _profile(bench)
    slate, bench_name = prof["slate"], prof["bench_name"]
    if bench_name not in rets.columns:
        raise SystemExit(
            "PROFILE MISMATCH: grading as %r, which expects a %r column, but the "
            "returns matrix carries %s. Refusing to grade."
            % (bench, bench_name, sorted(rets.columns)[:6]))
    bench_ret = rets[bench_name]
    cells = rets.drop(columns=[bench_name])

    sharpes = {c: stats_lib.sharpe(cells[c]) for c in cells.columns}
    best = max(sharpes, key=lambda c: sharpes[c])
    bench_sharpe = stats_lib.sharpe(bench_ret)

    print("\nbenchmark (equal-weight PIT buy-hold) sharpe = %.3f" % bench_sharpe)
    for c in sorted(sharpes, key=lambda k: -sharpes[k]):
        print("  %-10s %6.3f  edge %+6.3f" % (c, sharpes[c], sharpes[c] - bench_sharpe))
    print("best cell: %s" % best)

    # model_confidence_set returns dict(included=[...], excluded=[...], pvalues={...})
    mcs = stats_lib.model_confidence_set(rets, size=0.10)
    survivors = set(mcs["included"])
    print("MCS survivors at 90%%: %s" % sorted(survivors))
    print("MCS excluded:         %s" % sorted(mcs["excluded"]))

    dsr = stats_lib.deflated_sharpe(cells[best], n_trials=N_TRIALS,
                                    all_trial_sharpes=list(sharpes.values()))

    results = {
        "sharpe_edge": sharpes[best] - bench_sharpe,
        "deflated_sharpe": float(dsr),
        "benchmark_excluded_from_mcs": bench_name in mcs["excluded"],
    }
    battery = prereg.standard_battery(bench_ret, cells[best], n_trials=N_TRIALS,
                                      labels=(bench_name, best))
    print("\nstandard battery:")
    print(battery["report"])   # the dict's formatted view; printing the dict
                               # itself dumps numpy reprs and a DataFrame

    if emit_only:
        results["_best_cell"] = best
        results["_bench_sharpe"] = float(bench_sharpe)
        results["_battery"] = battery["report"]
        return results

    graded = prereg.grade(slate, results, deflated_sharpe=float(dsr))
    print(graded["report"])

    # The grade file must carry its own provenance. A result that does not state
    # its window, its cost assumption and its trial count is not checkable later,
    # and this repo's rule is that numbers carry units and dates.
    start_str = str((pd.Timestamp(WINDOW_END) - pd.DateOffset(years=prof["years"])).date())
    header = [
        "%s -- graded result" % slate,
        "window:      %s to %s (%dy, pinned)" % (start_str, WINDOW_END, prof["years"]),
        "cost:        %.1f bp round trip (the pre-registered base)" % COST_BPS,
        "n_trials:    %d (4 families x 4 parameter values; every cell counted)" % N_TRIALS,
        "sleeve:      $%.0f, max %d concurrent positions" % (SLEEVE, MAX_POSITIONS),
        "benchmark:   %s" % prof["bench_desc"],
        "             %s" % prof["bench_note"],
        "graded cell: %s (highest net Sharpe of %d, selected after the run)" % (best, len(sharpes)),
        "",
    ]
    body = "\n".join(header) + graded["report"] + "\n\n" + battery["report"] + "\n"

    # .md, not .txt. .gitignore excludes reports/*.txt as "generated artifacts
    # recreated by the scheduled jobs" -- that rule is aimed at scratch like
    # brief_log.txt and hb_*.txt. A graded pre-registered result is the opposite
    # of scratch: it is the finding, it has history value, and the Mac receives
    # reports/ artifacts ONLY through git. Written as .md it is tracked by the
    # existing rules, alongside reports/survivorship_impact_2026-08-18.md.
    path = os.path.join(REPORTS, "%s_grade.md" % SLATE)
    with io.open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    print("wrote %s" % path)
    return graded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=YEARS)
    ap.add_argument("--cost-bps", type=float, default=COST_BPS)
    ap.add_argument("--out-csv", default=None,
                    help="write the returns matrix here instead of the production path")
    ap.add_argument("--no-grade", action="store_true",
                    help="run the slate without grading (sensitivity only)")
    a = ap.parse_args()

    # A run at any cost other than the pre-registered base must NOT write to the
    # production filenames. The years-guard inside run_slate does not catch this:
    # a sensitivity run uses the registered 15y window, so years == YEARS and that
    # guard stays silent -- and the 5bp matrix would land on top of the 10bp result
    # the grade report describes, leaving two committed artifacts that disagree.
    if abs(float(a.cost_bps) - COST_BPS) > 1e-9 and a.out_csv is None:
        raise SystemExit(
            "refusing to write production artifacts from a %.1fbp run; the "
            "pre-registered base is %.1fbp. Pass --out-csv for a sensitivity run."
            % (a.cost_bps, COST_BPS))

    rets = run_slate(years=a.years, cost_bps=a.cost_bps, out_csv=a.out_csv)
    if not a.no_grade:
        grade_slate(rets)


if __name__ == "__main__":
    main()
