#!/usr/bin/env python
"""Tests for paper_swing.py and grade_paper_swing.py.

Run: python test_paper_swing.py   (not pytest)

Offline and deterministic. No network, no yfinance, no live paths: the panel is
synthetic and every write goes to a temp directory. This rail runs beside the
LIVE BOOK -- config.json, orders_planned.json, portfolio.csv, and above all
paper_trades.csv, which is the owner's hand-kept log with its own schema and its
own reader -- so a test that writes to a real path is a defect, not an
inconvenience. Test [5] instruments every filesystem write and proves it.

Each test here was seen FAILING before it was kept. The mutations used are
named in the comments, so the next session can re-break them cheaply.
"""

import builtins
import contextlib
import datetime as dt
import hashlib
import io
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

import grade_paper_swing as gps
import paper_swing as ps
import prereg

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


# --------------------------------------------------------------------------
# fixture: a synthetic panel that actually trades DC_n100
# --------------------------------------------------------------------------

INC = "2026-08-25"                 # paper_swing.INCEPTION, restated so a change
                                   # to the constant shows up here as a failure
TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make_panel():
    """380 business days ending 2026-09-30: ~353 warmup bars then 27 live ones.

    Deterministic by construction, not by seed -- a drifting exponential with a
    per-ticker sine phase, so Donchian breakouts arrive at staggered times and
    the four slots fill over several bars instead of all at once. CCC is then
    crashed 38% partway through the live window, which drops it through its own
    50-day low and forces the exit branch. Without that crash the fixture never
    exercises an exit at all, and test [1] is what says so out loud.
    """
    idx = pd.bdate_range(end="2026-09-30", periods=380)
    t = np.arange(len(idx), dtype=float)
    cols = {}
    for j, s in enumerate(TICKERS):
        base = 100.0 * (1.0 + 0.10 * j)
        cols[s] = base * np.exp(0.0015 * t
                                + 0.03 * np.sin((t + 7.0 * j) / 40.0 * 2.0 * np.pi))
    closes = pd.DataFrame(cols, index=idx)
    live0 = closes.index.get_loc(closes.index[closes.index >= pd.Timestamp(INC)][0])
    closes.iloc[live0 + 8:, 2] *= 0.62          # CCC breaks down -> exit fires

    return dict(
        opens=closes * 0.998,
        closes=closes,
        volumes=pd.DataFrame(1e6, index=idx, columns=TICKERS),
        irx=pd.Series(4.0, index=idx),
        members={d: set(TICKERS) for d in idx},  # supplied, so pit_filter is not
                                                 # asked about invented tickers
    )


AFTER_ALL = dt.datetime(2026, 10, 1, 9, 0)      # every live bar is settled


def _sha(path):
    with io.open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _tmp_ledger():
    d = tempfile.mkdtemp(prefix="paper_swing_test_")
    return os.path.join(d, "paper_swing_ledger.csv")


# --------------------------------------------------------------------------
# [1] the fixture is not vacuous
# --------------------------------------------------------------------------

def test_fixture_trades():
    print("\n[1] the fixture actually trades (a vacuous panel proves nothing)")
    panel = make_panel()
    rows, tail, jnl = ps.compute(panel, inception=INC, when=AFTER_ALL)

    check("one row per live session", len(rows) == 27, "got %d" % len(rows))
    check("first row is the inception bar", rows[0]["date"] == INC,
          "got %s" % rows[0]["date"])
    ent = sum(int(r["entries_today"]) for r in rows)
    ext = sum(int(r["exits_today"]) for r in rows)
    check("the fixture produces entries", ent >= 3, "got %d" % ent)
    check("the fixture produces at least one exit", ext >= 1, "got %d" % ext)
    check("entries reconcile with the engine's own counter",
          ent == tail["stats"]["entries"],
          "%d vs %r" % (ent, tail["stats"].get("entries")))
    check("the sleeve starts flat at $2,000 on the inception bar",
          rows[0]["n_positions"] == "0" and abs(float(rows[0]["equity"]) - 2000.0) < 1.0,
          "got %r" % rows[0])
    check("position count never exceeds the 4 registered slots",
          max(int(r["n_positions"]) for r in rows) <= 4)
    check("held list length always matches n_positions",
          all(len([x for x in r["held"].split("|") if x]) == int(r["n_positions"])
              for r in rows))


# --------------------------------------------------------------------------
# [2] idempotence
# --------------------------------------------------------------------------

def test_running_twice_adds_one_row():
    print("\n[2] running twice on the same day produces ONE row, not two")
    panel = make_panel()
    path = _tmp_ledger()

    r1 = ps.update(panel, path=path, inception=INC, when=AFTER_ALL)
    check("first run writes the ledger", r1["wrote"] and os.path.exists(path))
    n1 = len(ps.read_ledger(path))
    h1 = _sha(path)

    r2 = ps.update(panel, path=path, inception=INC, when=AFTER_ALL)
    n2 = len(ps.read_ledger(path))
    check("second run appends nothing", r2["added"] == [],
          "added %d" % len(r2["added"]))
    check("second run does not rewrite the file", not r2["wrote"])
    check("row count is unchanged", n1 == n2, "%d -> %d" % (n1, n2))
    check("the file is BYTE-IDENTICAL after the second run", _sha(path) == h1)

    dates = [r["date"] for r in ps.read_ledger(path)]
    check("no duplicate dates", len(dates) == len(set(dates)),
          "%d rows, %d distinct" % (len(dates), len(set(dates))))

    # And a third run later the same calendar day, once the session has settled,
    # must add exactly the one newly-final bar -- not re-add the ones already in.
    panel2 = make_panel()
    path2 = _tmp_ledger()
    midday = dt.datetime(2026, 9, 30, 11, 0)      # 09-30 still open
    after = dt.datetime(2026, 9, 30, 16, 30)      # 09-30 settled
    a = ps.update(panel2, path=path2, inception=INC, when=midday)
    b = ps.update(panel2, path=path2, inception=INC, when=after)
    check("an open session is NOT recorded",
          all(r["date"] != "2026-09-30" for r in a["merged"]))
    check("the same session IS recorded once it settles",
          [r["date"] for r in b["added"]] == ["2026-09-30"],
          "added %r" % [r["date"] for r in b["added"]])
    d2 = [r["date"] for r in ps.read_ledger(path2)]
    check("still no duplicates after the settle run", len(d2) == len(set(d2)))


# --------------------------------------------------------------------------
# [3] backfill
# --------------------------------------------------------------------------

def test_multi_day_gap_backfills():
    print("\n[3] a multi-day gap backfills every missed trading day")
    panel = make_panel()
    path = _tmp_ledger()

    early = dt.datetime(2026, 9, 4, 9, 0)         # bars through 09-03 are settled
    late = dt.datetime(2026, 9, 15, 9, 0)         # bars through 09-14 are settled

    a = ps.update(panel, path=path, inception=INC, when=early)
    got_a = [r["date"] for r in ps.read_ledger(path)]
    check("the early run stops at the last settled bar",
          got_a[-1] == "2026-09-03", "ended %s" % got_a[-1])

    b = ps.update(panel, path=path, inception=INC, when=late)
    got_b = [r["date"] for r in ps.read_ledger(path)]

    # What SHOULD be there: every session in the panel between inception and the
    # last settled bar. Derived from the panel, not hand-listed, so the test
    # cannot drift from the calendar it is checking.
    want = [d.strftime("%Y-%m-%d") for d in panel["closes"].index
            if pd.Timestamp(INC) <= d < pd.Timestamp("2026-09-15")]
    check("every missed session is backfilled, none skipped", got_b == want,
          "missing %r extra %r" % (sorted(set(want) - set(got_b)),
                                   sorted(set(got_b) - set(want))))
    check("the gap was 7 sessions wide", len(b["added"]) == 7,
          "added %d" % len(b["added"]))
    check("backfilled rows are appended in date order",
          got_b == sorted(got_b))
    check("the pre-gap rows are untouched",
          [r["date"] for r in ps.read_ledger(path)][:len(got_a)] == got_a)
    check("no duplicates across the gap", len(got_b) == len(set(got_b)))

    # A backfilled row must carry the SAME numbers a run on that day would have
    # produced. If it did not, "backfill" would only mean "row exists".
    fresh = _tmp_ledger()
    ps.update(make_panel(), path=fresh, inception=INC, when=late)
    check("backfilled values match a run that never missed a day",
          ps.read_ledger(path) == ps.read_ledger(fresh))


# --------------------------------------------------------------------------
# [4] the ledger is never written non-atomically
# --------------------------------------------------------------------------

def test_ledger_write_is_atomic():
    print("\n[4] the ledger is never written non-atomically")
    panel = make_panel()
    path = _tmp_ledger()
    ps.update(panel, path=path, inception=INC, when=AFTER_ALL)
    before = _sha(path)

    # (a) the target itself is never opened for writing -- only a temp sibling
    #     is, and os.replace moves it in. io.open(path, "w") TRUNCATES BEFORE IT
    #     VALIDATES ITS ARGUMENTS; that is how a 1,531-line file in this repo
    #     was destroyed on 2026-08-25.
    opened_w, replaced = [], []
    real_io_open, real_open, real_replace = io.open, builtins.open, os.replace

    def rec_open(file, mode="r", *a, **kw):
        if any(c in str(mode) for c in "wax+"):
            opened_w.append(str(file))
        return real_io_open(file, mode, *a, **kw)

    def rec_replace(src, dst, *a, **kw):
        replaced.append((str(src), str(dst)))
        return real_replace(src, dst, *a, **kw)

    io.open = builtins.open = rec_open
    os.replace = rec_replace
    try:
        panel2 = make_panel()
        panel2["closes"].iloc[-1] += 0.5          # force a change so it rewrites
        ps.write_ledger(ps.read_ledger(path), path)
    finally:
        io.open, builtins.open, os.replace = real_io_open, real_open, real_replace

    check("the ledger path is NEVER opened in a write mode",
          path not in opened_w, "opened %r" % opened_w)
    check("a temp sibling is what gets written",
          any(p != path and os.path.basename(p).endswith(".tmp") for p in opened_w),
          "opened %r" % opened_w)
    check("and os.replace is what touches the ledger",
          any(dst == path for _, dst in replaced), "replaced %r" % replaced)

    # (b) a write that fails must leave the ledger byte-identical and no litter.
    #     A lone surrogate is a str, so it passes atomic_write_text's type check
    #     and fails later, inside the temp file's encoder -- which is the branch
    #     that matters.
    real_render = ps.render_csv
    ps.render_csv = lambda rows: "\ud800"
    raised = False
    try:
        ps.write_ledger([{"date": "x"}], path)
    except Exception:
        raised = True
    finally:
        ps.render_csv = real_render

    check("a failing write raises", raised)
    check("...and the ledger is BYTE-IDENTICAL afterwards", _sha(path) == before,
          "hash changed - the file was truncated")
    # paper_swing_panels.csv is a legitimate sibling artifact (per-run panel
    # provenance, added 2026-09-02), not a leftover temp. It is named here rather
    # than filtered by pattern so a genuinely stray file still fails this.
    siblings = {os.path.basename(path), "paper_swing_panels.csv"}
    leftovers = [f for f in os.listdir(os.path.dirname(path))
                 if f not in siblings]
    check("...and no temp file is left behind", leftovers == [],
          "found %r" % leftovers)


# --------------------------------------------------------------------------
# [5] the rail writes nothing outside reports/paper_swing_*
# --------------------------------------------------------------------------

def _instrument():
    """Record every filesystem write this process makes. Returns (writes, undo).

    Patterned on test_exit_lib's discipline: this rail runs next to the live
    book, so "it does not write paper_trades.csv" has to be PROVEN, not
    asserted in a docstring.
    """
    writes = []
    real = dict(io_open=io.open, bi_open=builtins.open, replace=os.replace,
                rename=os.rename, remove=os.remove, unlink=os.unlink,
                makedirs=os.makedirs, mkdir=os.mkdir)

    def rec_open(file, mode="r", *a, **kw):
        if any(c in str(mode) for c in "wax+"):
            writes.append(("open", str(file)))
        return real["io_open"](file, mode, *a, **kw)

    def wrap1(key, tag):
        def f(p, *a, **kw):
            writes.append((tag, str(p)))
            return real[key](p, *a, **kw)
        return f

    def wrap2(key, tag):
        def f(src, dst, *a, **kw):
            writes.append((tag, str(dst)))
            return real[key](src, dst, *a, **kw)
        return f

    io.open = builtins.open = rec_open
    os.replace = wrap2("replace", "replace")
    os.rename = wrap2("rename", "rename")
    os.remove = wrap1("remove", "remove")
    os.unlink = wrap1("unlink", "unlink")
    os.makedirs = wrap1("makedirs", "makedirs")
    os.mkdir = wrap1("mkdir", "mkdir")

    def undo():
        io.open, builtins.open = real["io_open"], real["bi_open"]
        os.replace, os.rename = real["replace"], real["rename"]
        os.remove, os.unlink = real["remove"], real["unlink"]
        os.makedirs, os.mkdir = real["makedirs"], real["mkdir"]

    return writes, undo


LIVE_STATE = ("config.json", "portfolio.csv", "orders_planned.json",
              "my_holdings.csv", "paper_trades.csv")


def test_writes_nothing_else():
    print("\n[5] the rail writes NOTHING outside reports/paper_swing_*")
    panel = make_panel()
    path = _tmp_ledger()
    tmpdir = os.path.dirname(path)

    writes, undo = _instrument()
    try:
        ps.update(panel, path=path, inception=INC, when=AFTER_ALL)
        ps.update(panel, path=path, inception=INC, when=AFTER_ALL)   # idempotent pass
    finally:
        undo()

    check("the run wrote something (an inert test proves nothing)",
          len(writes) > 0, "no writes recorded at all")

    outside = [w for w in writes
               if os.path.dirname(os.path.abspath(w[1])) != os.path.abspath(tmpdir)]
    check("every write lands in the ledger's own directory", outside == [],
          "escaped: %r" % outside[:5])

    def stem(p):
        b = os.path.basename(p).lstrip(".")
        return b[:-4] if b.endswith(".tmp") else b

    bad_name = [w for w in writes if not stem(w[1]).startswith("paper_swing_")]
    check("every written file is named paper_swing_*", bad_name == [],
          "wrongly named: %r" % bad_name[:5])

    touched = {os.path.basename(w[1]).lstrip(".") for w in writes}
    for live in LIVE_STATE:
        check("never touches %s" % live, not any(live in t for t in touched),
              "touched %r" % sorted(touched))

    # The grader is part of the rail and gets the same treatment.
    grade_out = os.path.join(tmpdir, "paper_swing_fidelity_2027_grade.md")
    writes2, undo2 = _instrument()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            # --accept-incomplete, or the completeness gate short-circuits before
            # the grader writes anything and this test passes vacuously.
            gps.main(["--ledger", path, "--today", "2027-09-01",
                      "--out", grade_out, "--accept-incomplete"])
    finally:
        undo2()
    check("the grader actually wrote its report (an inert probe proves nothing)",
          os.path.exists(grade_out))
    outside2 = [w for w in writes2
                if os.path.dirname(os.path.abspath(w[1])) != os.path.abspath(tmpdir)]
    check("the grader writes nothing outside its own output dir either",
          outside2 == [], "escaped: %r" % outside2[:5])
    bad2 = [w for w in writes2 if not stem(w[1]).startswith("paper_swing_")]
    check("and everything it writes is named paper_swing_*", bad2 == [],
          "wrongly named: %r" % bad2[:5])


# --------------------------------------------------------------------------
# [6] the grader refuses before the grade date
# --------------------------------------------------------------------------

# Hand-chosen returns; the arithmetic is worked out in test [7]. Dates sit
# inside the first-12-months window so the grader's slice keeps all five.
HAND_LEDGER = """\
date,equity,ret,bench_ret,n_positions,entries_today,exits_today,held,entered,exited
2026-08-25,2020.000000,0.0100000000,0.0050000000,1,1,0,AAA,AAA,
2026-08-26,1979.600000,-0.0200000000,-0.0100000000,1,0,0,AAA,,
2026-08-27,2038.988000,0.0300000000,0.0200000000,2,2,0,AAA|BBB,BBB,
2026-08-28,2038.988000,0.0000000000,0.0050000000,2,0,0,AAA|BBB,,
2026-08-31,2018.598120,-0.0100000000,-0.0050000000,1,0,1,AAA,,BBB
"""


def _hand_ledger():
    d = tempfile.mkdtemp(prefix="paper_swing_test_")
    p = os.path.join(d, "paper_swing_ledger.csv")
    with io.open(p, "w", encoding="utf-8", newline="") as fh:
        fh.write(HAND_LEDGER)
    return p


def _run_grader(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = gps.main(args)
    return rc, buf.getvalue()


def test_appended_row_is_marked_when_history_drifted():
    """[1c] a row appended on a drifted panel says so, in the ledger.

    THE DEFECT THIS CLOSES, diagnosed 2026-09-02 from the live ledger. On
    2026-09-01 the rail found the 2026-08-28 row no longer reproduced, kept the
    recorded row and logged the drift -- correct -- and in the SAME pass appended
    2026-08-31 with a `ret` measured against the 08-28 equity it had just refused.
    The result is in the record: 08-31's ret is -0.0358726514, which reconciles
    against the drifted 1999.294400 to 2.86e-11 and against the ledger's own
    1951.914404 not at all. Every other row reconciles to better than 1e-9.

    Drift detection covered the rows that EXISTED. Nothing covered the row being
    ADDED, so the appended row looks ordinary standing alone.

    NOT fixed by refusing to append: update()'s docstring already decided that,
    and decided it the other way, because a rail that stops recording on the
    first retroactive dividend truncates its own 12-month window and breaches the
    entries floor for a data-vendor reason. The record continues. What changes is
    that the row now carries the seam.
    """
    print("\n[1c] an appended row is marked when the overlapping history drifted")
    base = {"bench_ret": "0.0", "n_positions": "4", "entries_today": "0",
            "exits_today": "0", "held": "AAA", "entered": "", "exited": "",
            "coverage": "0.99"}
    existing = [dict(base, date="2026-08-28", equity="1951.914404",
                     ret="-0.0111981719")]
    computed = [dict(base, date="2026-08-28", equity="1999.294400",
                     ret="0.0128036116"),
                dict(base, date="2026-08-31", equity="1927.574409",
                     ret="-0.0358726514")]

    merged, added, drift = ps.merge_rows(existing, computed)
    check("the drift is still logged for the existing row",
          any(d["date"] == "2026-08-28" for d in drift), drift)
    check("the recorded row is still NOT rewritten",
          [r for r in merged if r["date"] == "2026-08-28"][0]["equity"]
          == "1951.914404")
    check("the new row is still appended", [r["date"] for r in added]
          == ["2026-08-31"], added)
    check("...and it is MARKED with the date whose history moved",
          added[0].get("drift_seen") == "2026-08-28",
          "drift_seen=%r" % added[0].get("drift_seen"))
    # ...and the LEDGER BYTES DO NOT MOVE. The first cut of this fix made
    # drift_seen a column, which rewrites every historical row with a trailing
    # comma on the next write -- worse than the seam it documents, on an
    # append-only record backing a 2027 grade. test_paper_swing_proposal [1]
    # caught it. The marker rides the in-memory row and render_csv drops it.
    check("the ledger schema is UNCHANGED",
          ps.render_csv(merged).splitlines()[0]
          == "date,equity,ret,bench_ret,n_positions,entries_today,exits_today,"
             "held,entered,exited,coverage",
          ps.render_csv(merged).splitlines()[0])

    # a clean run must not mark anything, or the marker means nothing
    merged2, added2, drift2 = ps.merge_rows(
        [dict(base, date="2026-08-28", equity="1951.914404", ret="-0.0111981719")],
        [dict(base, date="2026-08-28", equity="1951.914404", ret="-0.0111981719"),
         dict(base, date="2026-08-31", equity="1927.574409", ret="-0.0124698065")])
    check("a clean run appends with an EMPTY marker", drift2 == []
          and added2[0].get("drift_seen") == "", added2[0].get("drift_seen"))


def test_panel_is_frozen_and_stamped():
    """[1d] the run freezes its panel, stamps the SHA on the row, and keeps the last one.

    The 2026-09-01 drift is not diagnosable after the fact: the rail called
    load_panel() fresh, never froze it and never saved it, so the data that
    produced 1999.2944 is gone and the yfinance-irreproducibility explanation
    stays a hypothesis. panel_freeze.py exists for exactly this and the rail did
    not use it.

    Rotation is what makes a drift answerable rather than merely visible: the
    CURRENT panel alone shows what the numbers are now, and the question a drift
    asks is what CHANGED.
    """
    print("\n[1d] the panel is frozen, stamped, and rotated")
    d = tempfile.mkdtemp(prefix="paper_swing_panel_")
    panel = make_panel()

    sha1 = ps.freeze_panel(panel, base_dir=d)
    check("freezing returns a sha", bool(sha1) and len(sha1) == 64, sha1)
    check("the current panel is on disk",
          os.path.exists(os.path.join(d, "frozen_panel_paper_swing_current",
                                      "manifest.json")))
    check("nothing is in `previous` on the first run",
          not os.path.exists(os.path.join(d, "frozen_panel_paper_swing_previous",
                                          "manifest.json")))

    sha2 = ps.freeze_panel(panel, base_dir=d)
    check("the same panel freezes to the same sha", sha2 == sha1,
          "%s vs %s" % (sha1, sha2))
    check("the prior panel is rotated into `previous`",
          os.path.exists(os.path.join(d, "frozen_panel_paper_swing_previous",
                                      "manifest.json")))

    # a CHANGED panel must produce a different sha, or the stamp is decoration
    p2 = make_panel()
    p2["closes"].iloc[-1, 0] *= 1.05
    sha3 = ps.freeze_panel(p2, base_dir=d)
    check("a changed panel freezes to a DIFFERENT sha", sha3 != sha1,
          "%s vs %s" % (sha1, sha3))

    # and the sha is recorded BESIDE the ledger, not inside it
    path = _tmp_ledger()
    res = ps.update(make_panel(), path=path, inception=INC, when=AFTER_ALL,
                    panel_sha=sha1)
    plog = ps.panel_log_for(path)
    check("a panel provenance row is written", os.path.exists(plog), plog)
    body = io.open(plog, encoding="utf-8").read()
    check("...carrying the sha", sha1 in body, body[:120])
    check("...and the sessions it produced", "2026-08-25" in body, body[:200])
    check("the ledger itself gained no column",
          io.open(path, encoding="utf-8").readline().strip()
          == "date,equity,ret,bench_ret,n_positions,entries_today,exits_today,"
             "held,entered,exited,coverage",
          io.open(path, encoding="utf-8").readline())

    # the seam is durable in the drift log, which is what the grader reads
    ex = [dict(r) for r in ps.read_ledger(path)]
    ex[-1]["equity"] = str(float(ex[-1]["equity"]) + 5.0)      # force a drift
    d2 = _tmp_ledger()
    ps.write_ledger(ex, d2)
    res2 = ps.update(make_panel(), path=d2, inception=INC, when=AFTER_ALL)
    check("a forced drift is detected", bool(res2["drift"]), res2["drift"])
    log = ps.read_drift_log(res2["drift_path"]) if res2["drift"] else []
    check("...and nothing was appended on it, so no seam row is invented",
          not [r for r in log if r.get("field") == "appended_on_drifted_panel"]
          or bool(res2["added"]),
          [r for r in log if r.get("field") == "appended_on_drifted_panel"])


def test_drift_note_separates_the_two_seam_kinds():
    """[1e] the grade artifact must not mis-describe an appended-on-drift row.

    drift_note() had no test. Its sentence -- "recorded by one engine execution
    and failed to reproduce under a later one" -- is exactly true of a recompute
    failure and FALSE of the other kind. 2026-08-31 never failed a recompute; it
    was computed on a panel whose history the ledger does not contain, which is a
    different defect with a different remedy. Both are splices and both belong on
    the artifact, but a grade that describes them identically is telling the
    reader something untrue about half of them.
    """
    print("\n[1e] drift_note distinguishes a failed recompute from a spliced append")
    win = pd.DataFrame({"date": ["2026-08-28", "2026-08-31", "2026-09-01"]})
    d = tempfile.mkdtemp(prefix="drift_note_")

    def _log(rows):
        p = os.path.join(d, "%d.csv" % len(os.listdir(d)))
        pd.DataFrame(rows, columns=["detected_utc", "date", "field", "recorded",
                                    "recomputed"]).to_csv(p, index=False)
        return p

    only_fail = _log([["2026-09-01T12:30:17Z", "2026-08-28", "equity",
                       "1951.914404", "1999.294400"]])
    txt = "\n".join(gps.drift_note(win, only_fail))
    check("a failed recompute is described as failing to reproduce",
          "failed to reproduce" in txt.lower(), txt)
    check("...and is not called an append", "appended" not in txt.lower(), txt)

    only_seam = _log([["2026-09-02T00:00:00Z", "2026-08-31",
                       "appended_on_drifted_panel", "", "2026-08-28"]])
    txt = "\n".join(gps.drift_note(win, only_seam))
    check("a spliced append is NOT described as failing to reproduce",
          "failed to reproduce" not in txt.lower(), txt)
    # NOT `"drifted" in txt`: the field name itself contains that word, so that
    # check passed before the fix existed. Match the explanation instead.
    check("...it says the row was computed on a history the ledger lacks",
          "DOES NOT CONTAIN" in txt, txt)
    check("...and names the session", "1 session" in txt, txt)

    both = _log([["2026-09-01T12:30:17Z", "2026-08-28", "equity",
                  "1951.914404", "1999.294400"],
                 ["2026-09-02T00:00:00Z", "2026-08-31",
                  "appended_on_drifted_panel", "", "2026-08-28"]])
    txt = "\n".join(gps.drift_note(win, both))
    check("with both kinds present, both are described",
          "failed to reproduce" in txt.lower() and "DOES NOT CONTAIN" in txt, txt)
    check("...over 2 sessions", "2 session" in txt, txt)

    # a session OUTSIDE the window must not be counted either way
    outside = _log([["2026-09-02T00:00:00Z", "2026-07-01",
                     "appended_on_drifted_panel", "", "2026-06-30"]])
    txt = "\n".join(gps.drift_note(win, outside))
    check("a seam outside the graded window is not counted",
          "NONE inside" in txt, txt)


def test_session_finality_and_panel_guards():
    """[1b] is_session_final's three branches, and compute()'s empty-window refusal.

    ADDED 2026-09-02 from generated mutation testing. is_session_final had NO direct test
    -- only indirect coverage through settlement behaviour, which exercises the past and
    today branches and never the future one. With `if bar > today: return False` disabled,
    a bar dated 2030 reports as SETTLED.

    That is not an abstract off-by-one. This function decides which bars get appended to
    paper_swing_ledger.csv, and that ledger backs a registered bar graded 2027-08-27 whose
    window is already running. A future-dated bar admitted as final writes a row that
    cannot be correct and cannot be withdrawn without breaking the append-only record.
    """
    print("\n[1b] session finality, all three branches, and the empty-window refusal")
    close = dt.datetime(2026, 9, 1, ps.CLOSE_HOUR, ps.CLOSE_MINUTE)

    check("a past bar is final", ps.is_session_final(dt.date(2026, 8, 28), close) is True)
    check("today's bar is final once the session has closed",
          ps.is_session_final(dt.date(2026, 9, 1), close) is True)
    check("today's bar is NOT final before the close",
          ps.is_session_final(dt.date(2026, 9, 1),
                              dt.datetime(2026, 9, 1, 9, 45)) is False)
    check("a FUTURE bar is never final, even late at night",
          ps.is_session_final(dt.date(2030, 1, 1),
                              dt.datetime(2026, 9, 1, 23, 59)) is False)

    # compute() with an inception past every bar in the panel: the panel is fine, the
    # window is empty. Disabled, the SystemExit becomes `IndexError: index 0 is out of
    # bounds`, thrown from inside the slicing rather than named at the boundary.
    raised = None
    try:
        ps.compute(make_panel(), inception="2099-01-01", when=AFTER_ALL)
    except SystemExit as exc:
        raised = ("SystemExit", str(exc))
    except Exception as exc:                      # noqa: BLE001 -- the distinction is the test
        raised = (type(exc).__name__, str(exc))
    check("an empty live window exits cleanly, not on an IndexError",
          raised is not None and raised[0] == "SystemExit", raised)
    check("...and says what was empty and why",
          bool(raised) and "inception" in raised[1], raised)


def test_grader_refuses_an_unfrozen_bar():
    """[6b] an unfrozen registration exits 4, it does not traceback.

    prereg.grade started raising NotFrozen on 2026-09-01. The refusal is correct and
    this test does not argue with it -- what it pins is the PRESENTATION. Found by
    running this suite in a copied directory with no .git, where every registration
    reads untracked: the grader died mid-run on an uncaught exception, which tells a
    reader the tool is broken rather than that the input is. Every other refusal in
    this file prints REFUSING TO GRADE and returns a code; this one now does too.

    The bar is made unfrozen the way test_breaks_prereg does it -- PREREG_DIR pointed
    at a temp copy, which is untracked by construction. Nothing in reports/prereg/ is
    touched.
    """
    print("\n[6b] the grader refuses an unfrozen bar, without a traceback")
    p = _hand_ledger()
    real_dir = prereg.PREREG_DIR
    tmp = tempfile.mkdtemp(prefix="paper_swing_unfrozen_")
    try:
        shutil.copy2(os.path.join(real_dir, gps.NAME + ".json"),
                     os.path.join(tmp, gps.NAME + ".json"))
        prereg.PREREG_DIR = tmp
        check("the bar really is unfrozen in this fixture",
              prereg.freeze_state(gps.NAME)[0] != "pushed",
              prereg.freeze_state(gps.NAME))

        raised, rc, out = None, None, ""
        try:
            # --accept-incomplete on purpose: the hand ledger is 5 sessions and the
            # window refusal (rc 3) fires FIRST, so without this the grade call is
            # never reached and the test passes without testing anything.
            rc, out = _run_grader(["--ledger", p, "--today", "2027-09-01",
                                   "--accept-incomplete"])
        except Exception as exc:                      # noqa: BLE001 -- that is the point
            raised = "%s: %s" % (type(exc).__name__, exc)
        check("it does not escape as an exception", raised is None, raised)
        check("...it exits 4", rc == 4, "rc=%r" % rc)
        check("...and says REFUSING TO GRADE, like every other refusal here",
              "REFUSING TO GRADE" in out, out[:200])
        check("...and prints no verdict", "VERDICT" not in out, out[:300])
    finally:
        prereg.PREREG_DIR = real_dir
        shutil.rmtree(tmp, ignore_errors=True)


def test_grader_refuses_before_the_date():
    print("\n[6] grade_paper_swing REFUSES to grade before the grade date")
    p = _hand_ledger()

    rc, out = _run_grader(["--ledger", p, "--today", "2027-08-26"])
    check("the day BEFORE the grade date is refused", rc == 2, "rc=%r" % rc)
    check("...and it says so", "REFUSING TO GRADE" in out)
    check("...and names the grade date", "2027-08-27" in out, out[:200])
    check("...and does not print a verdict", "VERDICT" not in out, out[:300])

    rc, out = _run_grader(["--ledger", p, "--today", "2026-09-01"])
    check("six months in is refused too", rc == 2, "rc=%r" % rc)

    # --diagnostic prints the numbers but must say plainly they are not a grade.
    rc, out = _run_grader(["--ledger", p, "--today", "2027-02-27", "--diagnostic"])
    check("--diagnostic returns 0", rc == 0, "rc=%r" % rc)
    check("--diagnostic states THIS IS NOT A GRADE",
          "THIS IS NOT A GRADE" in out, out[:300])
    check("--diagnostic still refuses", "REFUSING TO GRADE" in out)
    check("--diagnostic shows the values", "vol ratio" in out)
    check("--diagnostic prints no PASS/FAIL verdict", "VERDICT" not in out,
          out[-400:])

    # ON the grade date it grades for real. --accept-incomplete because the hand
    # ledger is 5 rows; the completeness gate that makes that necessary is
    # test [13].
    d = tempfile.mkdtemp(prefix="paper_swing_test_")
    out_md = os.path.join(d, "paper_swing_fidelity_2027_grade.md")
    rc, out = _run_grader(["--ledger", p, "--today", "2027-08-27",
                           "--out", out_md, "--accept-incomplete"])
    check("ON the grade date it grades", "PRE-REGISTERED RESULT" in out, out[:300])
    check("...and prints a verdict", "VERDICT" in out)
    check("...and returns 0 or 1, not the refusal code 2", rc in (0, 1),
          "rc=%r" % rc)
    check("...and writes the grade report", os.path.exists(out_md))
    check("...and never says NOT A GRADE on a real grade",
          "THIS IS NOT A GRADE" not in out)

    # A SIMULATED DATE MUST NOT WRITE THE REAL ARTIFACT PATH. This regression is
    # the reason the guard exists: a synthetic FAIL verdict for this
    # registration was written to reports/paper_swing_fidelity_2027_grade.md on
    # 2026-08-27, from the hand-ledger above, a year before the grade date.
    #
    # _write is stubbed rather than instrumented, so a BROKEN guard makes this
    # test go red instead of re-creating the production file it is defending.
    calls = []
    real_write = gps._write
    gps._write = lambda path, text: calls.append(path)
    try:
        rc, out = _run_grader(["--ledger", p, "--today", "2027-08-27",
                               "--accept-incomplete"])
    finally:
        gps._write = real_write
    check("a simulated --today does NOT write the real grade path",
          calls == [], "would have written %r" % calls)
    check("...and says why it refused to write", "NOT WRITING" in out, out[-300:])
    check("...but still returns a real grade code, not the refusal code",
          rc in (0, 1), "rc=%r" % rc)

    # With an explicit --out it writes normally, so the guard is narrow.
    calls = []
    gps._write = lambda path, text: calls.append(path)
    try:
        _run_grader(["--ledger", p, "--today", "2027-08-27", "--out", out_md,
                     "--accept-incomplete"])
    finally:
        gps._write = real_write
    check("an explicit --out still writes", calls == [out_md],
          "wrote %r" % calls)


# --------------------------------------------------------------------------
# [7] the registered quantities match hand arithmetic
# --------------------------------------------------------------------------

def test_metrics_match_hand_arithmetic():
    print("\n[7] vol / beta / entries match hand arithmetic")
    p = _hand_ledger()
    d = gps.load_ledger(p)
    win, start, end = gps.window_slice(d)
    res, extra = gps.metrics(win)

    check("the window keeps all five rows", len(win) == 5, "got %d" % len(win))

    # r = [.01, -.02, .03, .00, -.01]   b = [.005, -.01, .02, .005, -.005]
    #
    #   mean r  = 0.05/5 - 0.03/5 = 1/500 = 0.002
    #   mean b  = 0.03/5 - 0.015/5 = 3/1000 = 0.003
    #   var r   = sum (r - mr)^2 / 4  = 37/100000  = 0.00037     (ddof=1)
    #   var b   = sum (b - mb)^2 / 4  = 53/400000  = 0.0001325
    #   cov     = sum (r-mr)(b-mb)/4  = 87/400000  = 0.0002175
    #
    #   vol  = sqrt(0.00037 * 252) = sqrt(0.09324) = 0.3053522556
    #   ratio= 0.3053522556 / 0.1378                = 2.2159089666
    #   beta = (87/400000)/(53/400000) = 87/53      = 1.6415094340
    #
    # ddof=1 in both halves of beta cancels exactly, which is why the fraction
    # comes out as clean integers.
    check("annualised volatility", abs(extra["vol_live_annualised"] - 0.3053522556) < 1e-9,
          "got %.12f" % extra["vol_live_annualised"])
    # 0.3053522556 / 0.1077 -- the MEDIAN ANNUAL divisor, not the pooled 0.1378.
    check("volatility ratio vs the median annual 10.77%",
          abs(res["vol_ratio_live_to_median_annual"] - 2.8352112869) < 1e-9,
          "got %.12f" % res["vol_ratio_live_to_median_annual"])
    check("beta is exactly 87/53",
          abs(res["beta_live_vs_ew"] - 87.0 / 53.0) < 1e-12,
          "got %.12f" % res["beta_live_vs_ew"])
    check("entries are counted, not inferred", res["entries_12mo"] == 3.0,
          "got %r" % res["entries_12mo"])
    check("exits are counted separately", extra["exits_raw"] == 1,
          "got %r" % extra["exits_raw"])
    check("the ratio divides by the registered 13.78 pct, not something else",
          abs(res["vol_ratio_live_to_median_annual"] * gps.BACKTEST_VOL
              - extra["vol_live_annualised"]) < 1e-12)

    # ddof matters: ddof=0 would give sqrt(4/5) x the volatility, a 10.6% error
    # on the ratio. Named here because that is a silent, plausible-looking bug.
    ddof0 = float(win["ret"].astype(float).std(ddof=0)) * (252.0 ** 0.5)
    check("ddof=1 is used, not ddof=0",
          abs(extra["vol_live_annualised"] - ddof0) > 1e-3,
          "the two estimators agree, so the test cannot tell them apart")

    # The window is right-open: a row on the 12-month anniversary is OUT.
    check("window starts at inception", start.date() == gps.INCEPTION)
    check("window is 12 months, right-open",
          end == pd.Timestamp(gps.INCEPTION) + pd.DateOffset(months=12))


# --------------------------------------------------------------------------
# [8] a thin download refuses instead of recording
# --------------------------------------------------------------------------

class _FakeYF(object):
    """Just enough yfinance for load_panel: one ^IRX frame."""

    @staticmethod
    def download(*a, **kw):
        idx = pd.bdate_range(end="2026-09-30", periods=60)
        return pd.DataFrame({"Close": 4.0}, index=idx)


def _fake_chunk_factory(priced):
    """_download_chunk stand-in: `priced` names get real columns, the rest get
    the all-NaN stub yfinance actually returns for a name it could not resolve."""
    def fake(chunk, start, end):
        idx = pd.bdate_range(end="2026-09-30", periods=60)
        data, cols = [], []
        for t in list(chunk):
            for field, base in (("Open", 99.0), ("Close", 100.0), ("Volume", 1e6)):
                data.append(np.full(len(idx), base if t in priced else np.nan))
                cols.append((field, t))
        frame = pd.DataFrame(np.column_stack(data), index=idx,
                             columns=pd.MultiIndex.from_tuples(cols))
        return frame, set()
    return fake


def test_thin_download_refuses():
    print("\n[8] a degraded download REFUSES rather than recording a thin row")
    # This is the guard the 2026-08-27 bootstrap needed: two runs minutes apart
    # priced 81.7% and 95.2% of the same union, and the thin one listed BAC, BK
    # and ARE as unpriceable. universe.py's 0.70 default would have passed it,
    # and the rail never restates, so a degraded row would have been permanent.
    check("the floor is set well above universe.py's 0.70 default",
          ps.PANEL_MIN_COVERAGE >= 0.90, "got %r" % ps.PANEL_MIN_COVERAGE)

    union = ["T%02d" % i for i in range(10)]
    real_union, real_chunk = ps.universe.sp500_union, ps.swing_lab._download_chunk
    ps.universe.sp500_union = lambda *a, **kw: list(union)
    sys.modules["yfinance"] = _FakeYF
    try:
        # 8 of 10 priced = 80%, below the floor.
        ps.swing_lab._download_chunk = _fake_chunk_factory(set(union[:8]) | {"SPY"})
        raised = ""
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ps.load_panel(inception=INC, end="2026-09-30", warmup_years=1)
        except RuntimeError as e:
            raised = str(e)
        check("80% coverage is REFUSED", "coverage" in raised.lower(),
              "raised %r" % raised[:120])
        check("...and the refusal names the floor, not 70%",
              "90%" in raised, "raised %r" % raised[:200])

        # All 10 priced: it proceeds and records what it saw.
        ps.swing_lab._download_chunk = _fake_chunk_factory(set(union) | {"SPY"})
        with contextlib.redirect_stdout(io.StringIO()):
            panel = ps.load_panel(inception=INC, end="2026-09-30", warmup_years=1)
        check("full coverage proceeds", abs(panel["coverage"] - 1.0) < 1e-9,
              "got %r" % panel.get("coverage"))
    finally:
        ps.universe.sp500_union = real_union
        ps.swing_lab._download_chunk = real_chunk
        sys.modules.pop("yfinance", None)

    # And a coverage number reaches the ledger, so a thin day is visible a year
    # later. It is measured PER ROW off that row's own bar, not copied from the
    # whole-run scalar -- test [10] is what pins that down.
    p2 = make_panel()
    p2["coverage"] = 0.9312                       # whole-panel; NOT what lands
    rows, _, _ = ps.compute(p2, inception=INC, when=AFTER_ALL)
    check("coverage is recorded on every row",
          all(r["coverage"] for r in rows),
          "got %r" % rows[0].get("coverage"))
    check("...and it is the row's own bar, not the whole-run scalar",
          all(r["coverage"] == "1.0000" for r in rows),
          "got %r" % sorted({r["coverage"] for r in rows}))

    # A genuinely thin bar reads thin, and only that bar does.
    p3 = make_panel()
    thin = p3["closes"].index[p3["closes"].index >= pd.Timestamp(INC)][3]
    p3["closes"].loc[thin, ["AAA", "BBB", "CCC"]] = np.nan
    rows3, _, _ = ps.compute(p3, inception=INC, when=AFTER_ALL)
    by_date = {r["date"]: r["coverage"] for r in rows3}
    key = thin.strftime("%Y-%m-%d")
    check("a bar missing 3 of 6 names records 0.5000, not 1.0000",
          by_date.get(key) == "0.5000", "got %r" % by_date.get(key))
    check("...and the neighbouring bars are unaffected",
          sorted(set(by_date.values())) == ["0.5000", "1.0000"],
          "got %r" % sorted(set(by_date.values())))


# --------------------------------------------------------------------------
# [9] drift is checked on every field the GRADE reads, not on equity alone
# --------------------------------------------------------------------------

def test_drift_checks_every_graded_field():
    print("\n[9] drift is checked on every graded field, not equity alone")
    # merge_rows used to compare `equity` and nothing else, so two of the three
    # registered quantities were never drift-checked at all: bench_ret is the
    # sole input to beta_live_vs_ew and entries_today is summed into
    # entries_12mo. A membership-file revision or a split on a name the sleeve
    # does not hold moves both while leaving sleeve equity identical.
    base = {"date": "2026-09-01", "equity": "2000.000000", "ret": "0.0010000000",
            "bench_ret": "0.0100000000", "n_positions": "0", "entries_today": "0",
            "exits_today": "0", "held": "", "entered": "", "exited": "",
            "coverage": "0.9560"}

    def drift_for(**changes):
        new = dict(base)
        new.update(changes)
        _, added, drift = ps.merge_rows([dict(base)], [new])
        return added, drift

    added, drift = drift_for()
    check("an identical recompute reports NO drift", drift == [] and added == [],
          "drift %r" % drift)

    # The exact mutation the finding demonstrated: equity untouched, everything
    # the grade reads changed.
    added, drift = drift_for(bench_ret="-0.0500000000", entries_today="4",
                             exits_today="3", n_positions="4", held="XYZ")
    fields = sorted(e["field"] for e in drift)
    check("a benchmark-only revision is DETECTED", "bench_ret" in fields,
          "fields %r" % fields)
    check("an entry-count revision is DETECTED", "entries_today" in fields,
          "fields %r" % fields)
    check("...and so are exits, n_positions and held",
          {"exits_today", "n_positions", "held"} <= set(fields),
          "fields %r" % fields)
    check("nothing is appended for a date already on record", added == [],
          "added %r" % added)

    # Each graded field on its own, so no single one can regress silently.
    for field, value in (("equity", "2100.000000"), ("ret", "0.0090000000"),
                         ("bench_ret", "0.0200000000"), ("entries_today", "2"),
                         ("exits_today", "1"), ("n_positions", "3"),
                         ("held", "AAA"), ("entered", "AAA"), ("exited", "BBB")):
        _, drift = drift_for(**{field: value})
        check("drift on %s alone is caught" % field,
              [e["field"] for e in drift] == [field], "got %r" % drift)

    # coverage is provenance, not a graded quantity, and it moves whenever
    # yfinance retires a delisted ticker. A rail that fires monthly gets ignored.
    _, drift = drift_for(coverage="0.9012")
    check("coverage alone does NOT raise drift (provenance, not a criterion)",
          drift == [], "got %r" % drift)

    # Every field the grader reads must be on the checked list, derived from the
    # grader rather than hand-listed so the two cannot drift apart.
    checked = {f for f, _ in ps.DRIFT_FIELDS}
    for graded in ("ret", "bench_ret", "entries_today"):
        check("the grader's input %s is drift-checked" % graded, graded in checked,
              "DRIFT_FIELDS %r" % sorted(checked))


# --------------------------------------------------------------------------
# [10] coverage is per-row, not the run's whole-panel scalar
# --------------------------------------------------------------------------

def test_coverage_is_per_row():
    print("\n[10] coverage is per-row provenance, not a whole-run stamp")
    # The bug: load_panel's single scalar was stamped on every row a run
    # appended, INCLUDING backfilled historical ones. A catch-up run on 09-15
    # wrote its own download quality onto 09-04, 09-08 and 09-14, while 09-03 --
    # recorded by an earlier run -- kept a different number for the same panel.
    # At the 2027 grade a low value could not be traced to the day it degraded.
    path = _tmp_ledger()

    p1 = make_panel()
    p1["coverage"] = 0.9560
    ps.update(p1, path=path, inception=INC, when=dt.datetime(2026, 9, 4, 9, 0))

    p2 = make_panel()
    p2["coverage"] = 0.9123                       # a thinner catch-up morning
    ps.update(p2, path=path, inception=INC, when=dt.datetime(2026, 9, 15, 9, 0))

    got = {r["date"]: r["coverage"] for r in ps.read_ledger(path)}
    check("the backfilled rows do NOT carry the catch-up run's scalar",
          got["2026-09-04"] != "0.9123" and got["2026-09-14"] != "0.9123",
          "got %r" % {k: got[k] for k in ("2026-09-03", "2026-09-04", "2026-09-14")})
    check("a row recorded before the gap and one backfilled after it agree",
          got["2026-09-03"] == got["2026-09-14"],
          "%r vs %r" % (got["2026-09-03"], got["2026-09-14"]))

    # The property that matters: the ledger is a pure function of the data, so
    # WHEN the rail ran cannot change what a session recorded.
    one_shot = _tmp_ledger()
    p3 = make_panel()
    p3["coverage"] = 0.5000                       # a wildly different scalar
    ps.update(p3, path=one_shot, inception=INC, when=dt.datetime(2026, 9, 15, 9, 0))
    check("a run that never missed a day records the SAME coverage per row",
          {r["date"]: r["coverage"] for r in ps.read_ledger(one_shot)} == got,
          "single-run ledger differs from the backfilled one")
    check("...and the whole-panel scalar does not appear in the ledger at all",
          "0.5000" not in set(got.values()), "got %r" % sorted(set(got.values())))

    # row_coverage is a function of the bar, so it can be checked directly.
    panel = make_panel()
    dates = list(panel["closes"].index[-3:])
    cov = ps.row_coverage(panel["closes"], dates, members=panel["members"])
    check("row_coverage is 1.0 on a complete bar",
          all(abs(cov[d] - 1.0) < 1e-12 for d in dates), "got %r" % cov)


# --------------------------------------------------------------------------
# [11] drift is durable and leaves a non-zero exit code
# --------------------------------------------------------------------------

def test_drift_is_durable_and_loud():
    print("\n[11] drift is recorded to a file and exits non-zero")
    # "REPORTED, loudly, and left alone" was a print, into a Scheduled Task log
    # nobody reads, on a run that returned 0. Twelve months later the graded vol
    # and beta could be a splice of two engine executions with nothing in
    # reports/ saying so.
    path = _tmp_ledger()
    drift_path = os.path.join(os.path.dirname(path), "paper_swing_drift.csv")

    pa = make_panel()
    ps.update(pa, path=path, inception=INC, when=dt.datetime(2026, 9, 22, 9, 0))
    n_a = len(ps.read_ledger(path))
    check("no drift log exists when nothing has drifted",
          not os.path.exists(drift_path))

    # Run B recomputes the same history from a panel missing one ticker -- the
    # 95.2%-vs-95.6% coverage variation documented at paper_swing.py:190-199.
    pb = make_panel()
    for k in ("opens", "closes", "volumes"):
        pb[k] = pb[k].drop(columns=["FFF"])
    pb["members"] = {d: set(TICKERS) - {"FFF"} for d in pb["closes"].index}
    res = ps.update(pb, path=path, inception=INC,
                    when=dt.datetime(2026, 10, 1, 9, 0))

    check("the recompute drifts", len(res["drift"]) > 0)
    check("...and the new sessions are STILL appended (a rail that stops "
          "recording truncates its own window)", res["wrote"] and res["added"])
    check("...and a drift log is written beside the ledger",
          os.path.exists(drift_path))

    log = ps.read_drift_log(drift_path)
    # The log now carries TWO kinds of row: the drift events themselves, and one
    # `appended_on_drifted_panel` seam per session appended on that same panel
    # (added 2026-09-02 -- the 2026-08-31 row went in with no such marker and
    # that is the defect this closes). Both belong; count them both.
    seams = [r for r in log if r.get("field") == "appended_on_drifted_panel"]
    check("every appended session is marked as a seam",
          len(seams) == len(res["added"]),
          "%d seams vs %d appended" % (len(seams), len(res["added"])))
    events = [r for r in log if r.get("field") != "appended_on_drifted_panel"]
    check("the log names the affected sessions", len(events) == len(res["drift"]),
          "%d rows vs %d events" % (len(log), len(res["drift"])))
    check("...with the recorded and recomputed values, not just a count",
          all(r["field"] and r["date"] and r["detected_utc"]
              and r["recorded"] != r["recomputed"] for r in log),
          "got %r" % log[:2])
    check("...and the log is a paper_swing_* file, never the live book",
          os.path.basename(drift_path).startswith("paper_swing_"))

    # Re-observing the same drift is not news; the log must not grow forever.
    ps.update(pb, path=path, inception=INC, when=dt.datetime(2026, 10, 1, 9, 0))
    check("re-running does not duplicate drift rows",
          len(ps.read_drift_log(drift_path)) == len(log),
          "grew to %d" % len(ps.read_drift_log(drift_path)))

    # The seam is visible in the report, and the process exits non-zero.
    text = ps.report(res, dt.datetime(2026, 10, 1, 9, 0))
    check("the report says the ledger is a splice", "SPLICE" in text, text[:400])
    check("...and names the drift log", "paper_swing_drift" in text)
    check("...and it is ASCII only", all(ord(c) < 128 for c in text))
    check("a drifted run exits non-zero", ps.RC_DRIFT != 0)

    # And a clean run leaves the status code alone.
    clean = _tmp_ledger()
    r2 = ps.update(make_panel(), path=clean, inception=INC, when=AFTER_ALL)
    check("a clean run reports no drift", r2["drift"] == [])

    # --dry-run writes nothing at all, drift log included.
    dry = _tmp_ledger()
    dpath = os.path.join(os.path.dirname(dry), "paper_swing_drift.csv")
    ps.update(make_panel(), path=dry, inception=INC, when=AFTER_ALL)
    pb2 = make_panel()
    for k in ("opens", "closes", "volumes"):
        pb2[k] = pb2[k].drop(columns=["FFF"])
    pb2["members"] = {d: set(TICKERS) - {"FFF"} for d in pb2["closes"].index}
    r3 = ps.update(pb2, path=dry, inception=INC, when=AFTER_ALL, dry_run=True)
    check("--dry-run detects drift but writes no log", r3["drift"] and
          not os.path.exists(dpath), "log exists: %r" % os.path.exists(dpath))


# --------------------------------------------------------------------------
# [12] --ledger is guarded on the same axis as --today
# --------------------------------------------------------------------------

class _FakeDate(dt.date):
    """date.today() past the grade date, so the clock is not what is simulated."""

    @classmethod
    def today(cls):
        return dt.date(2027, 9, 1)


class _FakeDT(object):
    date = _FakeDate


def test_ledger_override_is_a_simulation_too():
    print("\n[12] --ledger triggers the anti-simulation guard, like --today")
    # The guard keyed on --today alone. On or after the grade date a single
    # `grade_paper_swing.py --ledger <anything>` overwrote the real artifact
    # with a result computed from data that is not the forward record, with no
    # warning and a normal exit code. The ledger is the ONLY input that
    # distinguishes a real grade from a fabricated one.
    p = _hand_ledger()
    calls = []
    real_write, real_dt = gps._write, gps.dt
    gps._write = lambda path, text: calls.append(path)
    gps.dt = _FakeDT
    try:
        rc, out = _run_grader(["--ledger", p, "--accept-incomplete"])
    finally:
        gps._write, gps.dt = real_write, real_dt

    check("a --ledger override does NOT write the real grade path",
          calls == [], "would have written %r" % calls)
    check("...and says it is refusing", "NOT WRITING" in out, out[-400:])
    check("...and names the ledger as the reason", "--ledger" in out, out[-400:])
    check("...but still returns a real grade code", rc in (0, 1), "rc=%r" % rc)

    # The default ledger path with the real clock is NOT a simulation, so the
    # guard cannot have been widened into "never write anything".
    tmp_out = os.path.join(tempfile.mkdtemp(prefix="paper_swing_test_"),
                           "paper_swing_fidelity_2027_grade.md")
    calls = []
    real_ledger = gps.LEDGER
    gps._write = lambda path, text: calls.append(path)
    gps.dt = _FakeDT
    gps.LEDGER = p                                # pretend p IS the forward record
    try:
        rc, out = _run_grader(["--ledger", p, "--out", tmp_out,
                               "--accept-incomplete"])
    finally:
        gps._write, gps.dt, gps.LEDGER = real_write, real_dt, real_ledger
    check("the real ledger on the real clock still grades and writes",
          calls == [tmp_out], "wrote %r" % calls)


# --------------------------------------------------------------------------
# [13] the grader refuses an INCOMPLETE window
# --------------------------------------------------------------------------

def _synthetic_ledger(n_rows, start="2026-08-25"):
    """n_rows of plausible sessions from `start`, one per business day."""
    idx = pd.bdate_range(start=start, periods=n_rows)
    lines = ["date,equity,ret,bench_ret,n_positions,entries_today,exits_today,"
             "held,entered,exited,coverage"]
    eq = 2000.0
    for i, d in enumerate(idx):
        r = 0.004 if i % 2 else -0.003
        eq *= (1.0 + r)
        ent = 1 if i % 40 == 0 else 0
        lines.append("%s,%.6f,%.10f,%.10f,1,%d,0,AAA,,,1.0000"
                     % (d.strftime("%Y-%m-%d"), eq, r, r * 0.4, ent))
    d = tempfile.mkdtemp(prefix="paper_swing_test_")
    p = os.path.join(d, "paper_swing_ledger.csv")
    with io.open(p, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
    return p


def test_grader_refuses_an_incomplete_window():
    print("\n[13] the grader refuses to grade a TRUNCATED window")
    # The precedent is in the rail's own launcher, run_paper_swing.cmd:19-20:
    # an 08:00 Scheduled Task refused with 0x800710E0 and "wrote nothing while
    # the system looked fine". A ledger truncated that way still produces a
    # verdict, and entries_12mo breaches its floor for a RECORDER OUTAGE that is
    # indistinguishable in the output from the sleeve ceasing to trade.
    short = _synthetic_ledger(40)
    rc, out = _run_grader(["--ledger", short, "--today", "2027-08-27"])
    check("a 40-session window is NOT graded", rc == 3, "rc=%r" % rc)
    check("...and it says INCONCLUSIVE", "INCONCLUSIVE" in out, out[:200])
    check("...and prints no PASS/FAIL verdict", "VERDICT" not in out, out[:400])
    check("...and names the recorder as the thing to check first",
          "Scheduled Task" in out, out[-400:])
    check("...and distinguishes an outage from a sleeve that stopped trading",
          "entries_12mo" in out and "OUTAGE" in out, out[-600:])

    # It must not write an artifact for a window it declined to grade.
    calls = []
    real_write = gps._write
    gps._write = lambda path, text: calls.append(path)
    try:
        out_md = os.path.join(tempfile.mkdtemp(prefix="paper_swing_test_"), "g.md")
        _run_grader(["--ledger", short, "--today", "2027-08-27", "--out", out_md])
    finally:
        gps._write = real_write
    check("...and writes no artifact at all", calls == [], "wrote %r" % calls)

    # A full window grades normally, so the gate is not a blanket refusal.
    full = _synthetic_ledger(250)
    rc, out = _run_grader(["--ledger", full, "--today", "2027-08-27",
                           "--out", os.path.join(
                               tempfile.mkdtemp(prefix="paper_swing_test_"), "g.md")])
    check("a 250-session window IS graded", rc in (0, 1), "rc=%r" % rc)
    check("...and prints a verdict", "VERDICT" in out)
    check("...and does not claim to be inconclusive", "INCONCLUSIVE" not in out)

    # The escape hatch grades but stamps the shortfall on the artifact.
    out_md = os.path.join(tempfile.mkdtemp(prefix="paper_swing_test_"), "g.md")
    rc, out = _run_grader(["--ledger", short, "--today", "2027-08-27",
                           "--out", out_md, "--accept-incomplete"])
    check("--accept-incomplete grades anyway", rc in (0, 1), "rc=%r" % rc)
    check("...and the ARTIFACT records the shortfall, not just the console",
          "INCOMPLETE WINDOW" in io.open(out_md, encoding="utf-8").read())

    # The gate is on the window, not on the clock: before the grade date a short
    # ledger is still a diagnostic, not an error.
    rc, out = _run_grader(["--ledger", short, "--today", "2027-02-27",
                           "--diagnostic"])
    check("a short ledger before the grade date is still diagnostic-only",
          rc == 0 and "THIS IS NOT A GRADE" in out, "rc=%r" % rc)

    # Sanity on the expectation itself: 12 months of business days is ~261.
    d = gps.load_ledger(full)
    win, start, end = gps.window_slice(d)
    n, expected, frac = gps.completeness(win, start, end)
    check("the window's business-day count is in the right neighbourhood",
          255 <= expected <= 265, "expected=%r" % expected)
    check("the floor admits a clean year (~251 sessions of ~261 bdays)",
          (251.0 / expected) >= gps.MIN_SESSION_FRACTION,
          "251/%d = %.3f vs floor %.2f"
          % (expected, 251.0 / expected, gps.MIN_SESSION_FRACTION))


# --------------------------------------------------------------------------
# [14] no fabricated grade artifact sits at the production path
# --------------------------------------------------------------------------

def test_no_premature_grade_artifact():
    print("\n[14] no grade artifact exists at the production path before the date")
    # This one actually happened. On 2026-08-27 a grader run over the synthetic
    # HAND_LEDGER above wrote reports/paper_swing_fidelity_2027_grade.md --
    # "VERDICT: FAIL (3/6)", 5 sessions, $2020.00 -> $2018.60, "read on
    # 2027-02-27" -- a year before the grade date, from fixture data. The file
    # is untracked but NOT gitignored, and the Stop hook runs `git add -A`
    # against this repo, so the next session would have committed a fabricated
    # FAIL for a registration that cannot be graded until 2027-08-27.
    today = dt.date.today()
    exists = os.path.exists(gps.OUT)
    check("the real grade artifact does not exist before the grade date",
          (not exists) or today >= gps.GRADE_DATE,
          "%s exists on %s, %d days early"
          % (gps.OUT, today.isoformat(), (gps.GRADE_DATE - today).days))

    # And if one is ever there, it must not be a fixture read.
    if exists:
        text = io.open(gps.OUT, encoding="utf-8").read()
        check("...and it is not the unit-test hand ledger",
              "2018.60" not in text and "read on 2027-02-27" not in text,
              "the artifact reproduces the HAND_LEDGER fixture")

    # It must also not be gitignored: the REAL 2027 grade has to be committable,
    # so hiding the path is not the fix -- removing the fabricated file is.
    import subprocess
    rc = subprocess.call(["git", "check-ignore", "-q",
                          os.path.relpath(gps.OUT, os.path.dirname(gps.OUT) + "/..")],
                         cwd=os.path.dirname(os.path.abspath(gps.__file__)),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    check("the grade path is NOT gitignored (the real grade must commit)",
          rc != 0, "git check-ignore matched the production grade path")


# --------------------------------------------------------------------------
# [15] the grade carries its own calibration, and scores nothing extra
# --------------------------------------------------------------------------

def test_calibration_context_is_present_and_inert():
    print("\n[15] the grade reports the engine's own band-breach rate")
    # The registered bands are calibrated on 15-year POOLED statistics and
    # scored on ONE 252-day window. Measured from the spent slate's matrix, the
    # byte-identical engine sits outside the beta band in 29.2% of its own
    # 252-day windows and outside the vol band in 7.0%; the 252 days ending
    # 2026-08-24 have a vol ratio of 2.20 and would fail outright. Without that
    # beside the verdict, the most probable cause of a FAIL reads as "the live
    # path does not behave as the backtest predicted" when it does.
    full = _synthetic_ledger(250)
    out_md = os.path.join(tempfile.mkdtemp(prefix="paper_swing_test_"), "g.md")
    rc, out = _run_grader(["--ledger", full, "--today", "2027-08-27",
                           "--out", out_md])

    check("the grade prints calibration context", "CALIBRATION CONTEXT" in out,
          out[-600:])
    check("...labelled as scored by nothing", "NOT A CRITERION" in out)
    check("...and it reaches the ARTIFACT, not just the console",
          "CALIBRATION CONTEXT" in io.open(out_md, encoding="utf-8").read())

    # It must not add a criterion. The verdict line counts the six registered
    # bounds and only those.
    n_crit = len(gps.prereg.load(gps.NAME)["criteria"])
    check("the registration still has exactly six criteria", n_crit == 6,
          "got %d" % n_crit)
    check("the verdict counts the registered criteria and no more",
          ("/%d criteria met" % n_crit) in out, out[:600])

    # The reference distribution is real, and measured off the same matrix the
    # point predictions came from.
    ref = gps._rolling_reference()
    if ref is None:
        check("the slate matrix is available to calibrate against", False,
              "missing %s" % gps.SLATE_RETURNS)
    else:
        lo, hi = gps._band("beta_live_vs_ew")
        breach = float(((ref["beta"] < lo) | (ref["beta"] > hi)).mean())
        # The superseded bands breached 29.2% of windows on CORRECT code, which
        # is why they were replaced. A band that fires on the engine's own output
        # cannot distinguish breakage from ordinary variation, so the calibrated
        # band must be breached RARELY. This assertion is the inverse of the one
        # it replaces, deliberately.
        check("the recalibrated beta band is rarely breached by correct code",
              breach < 0.05, "measured %.3f" % breach)
        lo_v, hi_v = gps._band("vol_ratio_live_to_median_annual")
        breach_v = float(((ref["ratio"] < lo_v) | (ref["ratio"] > hi_v)).mean())
        check("...and so is the vol band",
              breach_v < 0.05, "measured %.3f" % breach_v)
        # Under the pooled divisor the median 252d ratio was 0.79, i.e. a typical
        # year missed its own point prediction by 21% on the low side before a
        # single forward bar existed. Scoring against the MEDIAN ANNUAL vol is what
        # re-centres it, so this now asserts the ratio is centred near 1.
        check("the median 252d vol ratio is now centred near 1.00",
              0.90 < ref["ratio"].median() < 1.10,
              "median %.4f" % ref["ratio"].median())
        check("the band bounds come from the REGISTRATION, not from constants here",
              (lo, hi) == (0.11, 0.90) and (lo_v, hi_v) == (0.55, 1.79),
              "beta %r vol %r" % ((lo, hi), (lo_v, hi_v)))

    check("the calibration block is ASCII only",
          all(ord(c) < 128 for c in "\n".join(gps.describe_calibration(
              {"vol_ratio_live_to_median_annual": 0.8, "beta_live_vs_ew": 0.4}))))

    # A missing matrix must degrade to a note, never to a crash: the grade
    # cannot depend on an optional file.
    real = gps.SLATE_RETURNS
    gps.SLATE_RETURNS = os.path.join(tempfile.mkdtemp(), "absent.csv")
    try:
        lines = gps.describe_calibration({"vol_ratio_live_to_median_annual": 0.8,
                                          "beta_live_vs_ew": 0.4})
    finally:
        gps.SLATE_RETURNS = real
    check("a missing reference matrix degrades to a note, not a crash",
          any("not present" in ln for ln in lines), "got %r" % lines[:4])


def test_bench_ret_tolerance_is_sized_to_the_graded_number():
    print("\n[16] bench_ret tolerance: quiet on jitter, loud on a splice")
    tol = dict((f, t) for f, t in ps.DRIFT_FIELDS)["bench_ret"]

    # The sleeve's OWN path must still reproduce bit for bit. Loosening these
    # would hide exactly what drift detection exists to catch.
    tols = dict((f, t) for f, t in ps.DRIFT_FIELDS)
    check("ret stays exact", tols["ret"] <= 1e-9, "got %r" % tols["ret"])
    check("equity stays tight", tols["equity"] <= 1e-4, "got %r" % tols["equity"])

    # Measured on the real 2026-08-27 run: coverage jitter moved bench_ret by
    # 5.65e-05 on both recorded sessions and exited 3 every time.
    jitter = 5.65e-05
    check("observed coverage jitter does NOT trip drift",
          not ps._field_drifted(0.0021856506, 0.0021856506 + jitter, tol))
    check("10x that jitter still does not trip",
          not ps._field_drifted(0.0021856506, 0.0021856506 + 10 * jitter, tol))

    # A real splice -- a different member set or a changed construction -- moves
    # the benchmark by percent-scale amounts. If this ever stops tripping, the
    # tolerance has been loosened past the point of usefulness.
    check("a 0.5% splice DOES trip drift",
          ps._field_drifted(0.0021856506, 0.0021856506 + 5e-3, tol))
    check("a 1% splice DOES trip drift",
          ps._field_drifted(0.0021856506, 0.0021856506 + 1e-2, tol))

    # The bound that makes the tolerance defensible: even noise at the FULL
    # tolerance must not move the graded beta near its band edge. Margin from the
    # median annual beta 0.4368 to the nearest registered edge (0.11) is 0.3268.
    check("the tolerance is far below anything that moves the graded beta",
          tol < 0.05 * 0.3268, "tol %r vs 5%% of margin %.4f" % (tol, 0.05 * 0.3268))


def main():
    print("paper_swing tests")
    test_fixture_trades()
    test_running_twice_adds_one_row()
    test_multi_day_gap_backfills()
    test_ledger_write_is_atomic()
    test_writes_nothing_else()
    test_appended_row_is_marked_when_history_drifted()
    test_panel_is_frozen_and_stamped()
    test_drift_note_separates_the_two_seam_kinds()
    test_session_finality_and_panel_guards()
    test_grader_refuses_an_unfrozen_bar()
    test_grader_refuses_before_the_date()
    test_metrics_match_hand_arithmetic()
    test_thin_download_refuses()
    test_drift_checks_every_graded_field()
    test_coverage_is_per_row()
    test_drift_is_durable_and_loud()
    test_ledger_override_is_a_simulation_too()
    test_grader_refuses_an_incomplete_window()
    test_no_premature_grade_artifact()
    test_calibration_context_is_present_and_inert()
    test_bench_ret_tolerance_is_sized_to_the_graded_number()
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
