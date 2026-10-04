#!/usr/bin/env python
"""Tests for the PROPOSAL path wired into paper_swing.py (2026-08-31).

Run: python test_paper_swing_proposal.py   (not pytest)

Offline and deterministic. No network, no yfinance, no broker, no credentials.
The panel and the AFTER_ALL clock are IMPORTED from test_paper_swing rather than
re-derived -- a second fixture is a second thing to drift, and the whole point
of these tests is that the ledger did not move.

WHAT IS ACTUALLY BEING DEFENDED HERE. paper_swing writes a registered, append-
only forward record graded on 2027-08-27; the 12-month window is already
running. The proposal path is scaffolding bolted beside it and reads a DIFFERENT
BOOK (the real broker snapshot). The tests below are the boundary between them:

  [1] the ledger is byte-identical across the change, against a hash MEASURED
      on the pre-change code
  [2] a refused proposal leaves the exit code alone -- 0 clean, 3 on drift
  [3] the proposal path writes no live state
  [4] paper_swing.py does not call submit_order (AST, not grep)
  [5] an engaged kill switch suppresses the proposal but NOT the ledger append
  [6] a restricted symbol is denied in the proposal path, both sides
  [7] the settlement gate refuses on every shape that cannot prove settlement
 [7b] LIVE: the real snapshot is self-consistent (coherence only, see its note)
  [8] a sell is refused unless the BROKER confirms the shares
  [9] N individually-fundable buys cannot collectively overdraw
 [10] a failed run replaces its artifact rather than leaving a stale ticket

Each was seen FAILING before it was kept; the mutation used is named in the
comment above each test so the next session can re-break it cheaply.

[3] AND [3b] ARE THE LESSON FROM THIS SUITE'S OWN FIRST PASS. [3]'s live-state
tuple listed paper_swing_ledger.csv and printed "never touches
paper_swing_ledger.csv" -- but that check was purely OBSERVATIONAL, inspecting
the writes of a run never aimed at the ledger, while the structural check
exercised three names out of eight. `--proposal reports/paper_swing_ledger.csv`
atomically replaced the registered 12-month record and exited 0. Mis-scoped
coverage on the file backing a graded record is worse than no coverage, because
it stops the next audit looking. The structural loop is now driven off the same
tuple as the claim.
"""

import ast
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import sys
import tempfile

import paper_swing as ps
import placer_lib as pl
import test_paper_swing as tps

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


SKIPPED = []


def skip(name, why):
    """A live check that had nothing to read. Reported, not failed.

    Only for a precondition outside this repo's control -- a gitignored cache that has
    not been written yet. A live file that IS present and says something wrong is a
    FAIL, never a skip.
    """
    print("  SKIP  %s  (%s)" % (name, why))
    SKIPPED.append(name)


def _tmp():
    return tempfile.mkdtemp(prefix="paper_swing_proposal_")


def _sha(path):
    with io.open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _write(path, text):
    with io.open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


# The ledger the synthetic panel produces, MEASURED on paper_swing.py as it
# stood at 34f9584 -- before the proposal path existed -- by running
# ps.update(make_panel(), when=AFTER_ALL) into a temp file and hashing it.
#
# A hash rather than a diff against `git show HEAD:paper_swing.py`, deliberately:
# the git version of that test goes vacuous the moment this change is committed,
# because HEAD then IS the new code. A constant measured once keeps saying the
# same thing in a year, which is exactly the horizon that matters for a record
# graded in 2027.
PRE_CHANGE_LEDGER_SHA256 = (
    "3e581950c57d6949fff331dd815ff2b5a6fea35c8c40a14a9dc8838a553c6d0b")
PRE_CHANGE_LEDGER_ROWS = 27


def _refusing_paths(d):
    """Proposal input paths pointing at an EMPTY temp dir.

    No snapshot, no provenance, no halt file -- so the snapshot refuses, the
    provenance refuses, and the kill switch is clear (its parent directory
    exists and is readable, which is the condition kill_switch actually tests).
    """
    return {"snapshot": os.path.join(d, "broker_snapshot.json"),
            "kill": os.path.join(d, "placer_HALT"),
            "positions": os.path.join(d, "placer_positions.json")}


def _good_environment(paths):
    """A fresh snapshot WITH settlement recorded, and a provenance file.

    Synthetic, and it has to be: the real reports/broker_snapshot.json carries
    no settlement information at all, which is exactly why the real rail
    refuses. These tests need an environment where the OTHER gates are the only
    thing that can refuse, or they cannot tell a working gate from a generally
    hostile environment.

    THE SNAPSHOT'S `positions` MUST AGREE WITH PROVENANCE. It carried
    positions={} while provenance claimed AAA 3 sh until 2026-08-31, and the
    suite asserted a PROPOSED sell out of that -- baking in the defect that the
    sell gate never read the snapshot. A fixture whose two books disagree is not
    a "good environment"; it is the partial-fill case, and it must refuse. The
    disagreement is now exercised on purpose, in
    test_sell_requires_broker_confirmation, rather than by accident here.
    """
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    _write(paths["snapshot"], json.dumps({
        "as_of": stamp,
        "accounts": {pl.ACCOUNT: {"cash": 5000.0, "settled_cash": 5000.0,
                                  "positions": {"RSTRCT": {"shares": 100},
                                                "AAA": {"shares": 3}}}},
    }, indent=2))
    _write(paths["positions"], json.dumps({
        "as_of": stamp,
        "positions": {"RSTRCT": {"shares": 100, "account": pl.ACCOUNT,
                               "opened": "2026-08-01", "source": "rail"},
                      "AAA": {"shares": 3, "account": pl.ACCOUNT,
                              "opened": "2026-08-01", "source": "rail"}},
    }, indent=2))
    return paths


# --------------------------------------------------------------------------
# [1] THE LEDGER DID NOT MOVE
# --------------------------------------------------------------------------
# Seen failing by adding `rows[0]["equity"] = "1.0"` at the end of ps.compute:
#   FAIL  the ledger is byte-identical to the pre-change code
#         got 6a0d...  want 3e58...
# Seen failing a second, more interesting way by making write_proposal write to
# the ledger path: the second sha in this test then diverges from the first.

def test_ledger_is_byte_identical():
    print("\n[1] the paper ledger is byte-identical across the change")
    panel = tps.make_panel()
    d = _tmp()
    path = os.path.join(d, "paper_swing_ledger.csv")

    res = ps.update(panel, path=path, inception=tps.INC, when=tps.AFTER_ALL)
    sha_before_proposal = _sha(path)
    n_rows = len(res["merged"])

    check("the fixture is not vacuous (it wrote %d rows)" % n_rows,
          n_rows == PRE_CHANGE_LEDGER_ROWS,
          "expected %d rows, got %d" % (PRE_CHANGE_LEDGER_ROWS, n_rows))
    check("the ledger is byte-identical to the pre-change code",
          sha_before_proposal == PRE_CHANGE_LEDGER_SHA256,
          "got %s want %s" % (sha_before_proposal, PRE_CHANGE_LEDGER_SHA256))

    # ... and running the proposal path over the same signal does not touch it.
    doc, text = ps.run_proposal(res["tail"], panel, when=tps.AFTER_ALL,
                                path=os.path.join(d, "placer_proposal.json"),
                                paths=_refusing_paths(d))
    check("the proposal ran at all (an inert probe proves nothing)",
          doc is not None and doc.get("status") is not None,
          "run_proposal returned %r" % (text,))
    check("the ledger is unchanged after the proposal path runs",
          _sha(path) == sha_before_proposal)

    # And a second full update -- ledger then proposal -- is still idempotent.
    ps.update(panel, path=path, inception=tps.INC, when=tps.AFTER_ALL)
    check("still byte-identical after a second update+proposal cycle",
          _sha(path) == PRE_CHANGE_LEDGER_SHA256)


# --------------------------------------------------------------------------
# [2] A REFUSED PROPOSAL DOES NOT MOVE THE EXIT CODE
# --------------------------------------------------------------------------
# Seen failing by returning `4 if doc and doc["status"] == "REFUSED" else ...`
# from main():
#   FAIL  a refused proposal still exits 0   got 4
# and, for the drift half, by returning 0 unconditionally:
#   FAIL  drift still exits 3   got 0

@contextlib.contextmanager
def _no_network(panel, force_queue=None):
    """main() without load_panel or the wall clock.

    `force_queue` injects a queued entry into the TAIL ONLY -- never into the
    rows -- because the synthetic panel's last bar happens to queue nothing, and
    a proposal with nothing to propose reports NO SIGNAL and refuses nothing.
    That would make this test pass vacuously: it is asserting that a REFUSAL
    does not move the exit code. The injection is at exactly the seam the
    proposal path consumes, so the ledger rows are untouched -- test [1]'s hash
    is re-checked here to prove it.
    """
    real_panel, real_now, real_compute = ps.load_panel, ps.now_et, ps.compute
    ps.load_panel = lambda *a, **kw: panel
    ps.now_et = lambda: tps.AFTER_ALL
    if force_queue:
        def compute_with_queue(*a, **kw):
            rows, tail, journal = real_compute(*a, **kw)
            tail = dict(tail)
            tail["queued_entries_next_open"] = list(force_queue)
            return rows, tail, journal
        ps.compute = compute_with_queue
    try:
        yield
    finally:
        ps.load_panel, ps.now_et, ps.compute = real_panel, real_now, real_compute


def _main_capture(argv, panel, force_queue=("AAA",)):
    buf = io.StringIO()
    with _no_network(panel, force_queue=force_queue):
        with contextlib.redirect_stdout(buf):
            rc = ps.main(argv)
    return rc, buf.getvalue()


def test_refusal_does_not_change_the_exit_code():
    print("\n[2] a refused proposal leaves the exit code alone")
    panel = tps.make_panel()
    d = _tmp()
    ledger = os.path.join(d, "paper_swing_ledger.csv")
    prop = os.path.join(d, "placer_proposal.json")

    real_paths = ps.PROPOSAL_PATHS
    ps.PROPOSAL_PATHS = _refusing_paths(d)
    try:
        rc, out = _main_capture(["--ledger", ledger, "--proposal", prop], panel)
        doc = json.loads(io.open(prop, "r", encoding="utf-8").read())

        check("the proposal actually refused (else this test is vacuous)",
              doc["status"] == "REFUSED" and not doc["tickets"],
              "status=%r tickets=%r" % (doc["status"], doc["tickets"]))
        check("a refused proposal still exits 0", rc == 0, "got %r" % rc)
        check("the refusal is visible in the printed block",
              "PLACER PROPOSAL" in out and "REFUSED" in out)
        # THE GATE IS NAMED FOR THE ONE THAT ACTUALLY FIRED. This environment
        # has NO SNAPSHOT FILE, so the honest name is the snapshot gate; the
        # settlement gate sits behind it and is not reached. The suite asserted
        # `settled_cash` here until 2026-08-31 and passed on a staleness/missing
        # refusal wearing a settlement-shaped label -- which is exactly the
        # mis-attribution the live artifact was making. See [8] for the case
        # where the settlement gate is genuinely the one that fires.
        check("the refusal names the gate that actually fired",
              any(r["gate"] in ("snapshot", "check_ticket")
                  for r in doc["refusals"]),
              "refusals=%r" % doc["refusals"])
        check("the doc names the blocking gate as the snapshot",
              doc.get("blocking_gate") == "snapshot",
              "blocking_gate=%r" % doc.get("blocking_gate"))
        check("and does NOT file it under settled_cash_refusal",
              doc.get("settled_cash_refusal") is None,
              "settled_cash_refusal=%r" % doc.get("settled_cash_refusal"))
        check("the paper ledger was still written", os.path.exists(ledger))
        check("and the forced signal did not touch the ledger",
              _sha(ledger) == PRE_CHANGE_LEDGER_SHA256)

        # Now break a recorded row so the recompute drifts, and confirm the
        # drift code still wins -- the proposal has no vote either way.
        rows = io.open(ledger, "r", encoding="utf-8").read().splitlines()
        head, first, rest = rows[0], rows[1].split(","), rows[2:]
        first[1] = "1234.567890"                      # equity, far past 1e-4
        _write(ledger, "\n".join([head, ",".join(first)] + rest) + "\n")

        rc2, out2 = _main_capture(["--ledger", ledger, "--proposal", prop], panel)
        doc2 = json.loads(io.open(prop, "r", encoding="utf-8").read())
        check("the drift fixture is not vacuous", "DRIFT" in out2)
        check("the proposal refused on the drift run too",
              doc2["status"] == "REFUSED")
        check("drift still exits %d" % ps.RC_DRIFT, rc2 == ps.RC_DRIFT,
              "got %r" % rc2)
        check("no third exit code exists", rc2 in (0, ps.RC_DRIFT))
    finally:
        ps.PROPOSAL_PATHS = real_paths


# --------------------------------------------------------------------------
# [3] THE PROPOSAL PATH WRITES NO LIVE STATE
# --------------------------------------------------------------------------
# Seen failing by pointing write_proposal at reports/orders_planned.json:
#   FAIL  every write lands in the proposal's own temp dir  escaped ...
# The instrumentation is test_paper_swing._instrument -- the same recorder that
# proves the ledger path stays inside reports/paper_swing_*.

LIVE_STATE = ("config.json", "portfolio.csv", "orders_planned.json",
              "my_holdings.csv", "paper_trades.csv", "broker_snapshot.json",
              "Decision Journal.md", "paper_swing_ledger.csv")


def test_proposal_writes_no_live_state():
    print("\n[3] the proposal path writes NOTHING but its own artifact")
    panel = tps.make_panel()
    d = _tmp()
    prop = os.path.join(d, "placer_proposal.json")
    res = ps.update(panel, path=os.path.join(d, "paper_swing_ledger.csv"),
                    inception=tps.INC, when=tps.AFTER_ALL)

    writes, undo = tps._instrument()
    try:
        ps.run_proposal(res["tail"], panel, when=tps.AFTER_ALL, path=prop,
                        paths=_refusing_paths(d))
    finally:
        undo()

    check("the proposal path wrote something (an inert probe proves nothing)",
          len(writes) > 0, "no writes recorded")
    outside = [w for w in writes
               if os.path.dirname(os.path.abspath(w[1])) != os.path.abspath(d)]
    check("every write lands in the proposal's own temp dir", outside == [],
          "escaped: %r" % outside[:5])

    def stem(p):
        b = os.path.basename(p).lstrip(".")
        return b[:-4] if b.endswith(".tmp") else b

    bad = [w for w in writes if stem(w[1]) != "placer_proposal.json"]
    check("the only file written is placer_proposal.json", bad == [],
          "also wrote: %r" % bad[:5])
    touched = {stem(w[1]) for w in writes}
    for live in LIVE_STATE:
        check("never touches %s" % live, live not in touched,
              "touched %r" % sorted(touched))

    # THE STRUCTURAL CHECK, AND IT MUST COVER EVERY NAME THE TUPLE ABOVE CLAIMS.
    # The observational loop above only inspects the writes of a run that was
    # never AIMED at those files -- it proves the happy path stays home, not
    # that the guard exists. Until 2026-08-31 this loop exercised three names
    # while LIVE_STATE listed eight, so "never touches paper_swing_ledger.csv"
    # printed PASS with no guard behind it at all: `--proposal
    # reports/paper_swing_ledger.csv` atomically replaced the registered
    # 12-month record with a JSON document and exited 0.
    #
    # Driving the loop off LIVE_STATE itself is the point -- adding a name to
    # the claim now forces a guard to exist for it.
    for name in LIVE_STATE + ("Config.json", "paper_swing_drift.csv",
                              "placer_positions.json", "placer_HALT",
                              # Windows path equivalence: NTFS strips these.
                              "config.json.", "config.json ",
                              "paper_swing_ledger.csv.",
                              # a committed pre-registration is the graded bar
                              os.path.join("prereg", "x.json")):
        target = os.path.join(d, name)
        if os.path.dirname(target) != d:
            os.makedirs(os.path.dirname(target), exist_ok=True)
        try:
            ps.write_proposal({"status": "x"}, target)
            check("write_proposal refuses %s" % name, False, "it wrote it")
        except pl.LivePathRefused:
            check("write_proposal refuses %s" % name, True)

    # NON-VACUITY: it must still write its own artifact, or the guard above is
    # satisfied by a function that refuses everything.
    own = os.path.join(d, "placer_proposal.json")
    ps.write_proposal({"status": "x"}, own)
    check("...and still writes its own artifact", os.path.exists(own))


# --------------------------------------------------------------------------
# [3b] --ledger IS ALSO CALLER-SUPPLIED, AND HAD NO GUARD AT ALL
# --------------------------------------------------------------------------
# No trailing-character trick was needed here: the plain filename worked.
# write_ledger([], "config.json") replaced the single source of truth for
# limits, floors and stops with a CSV header and raised nothing. The commit that
# added a guard to the NEW --proposal argument left the older, equally reachable
# --ledger bare, which made the file read as guarded when half its
# caller-supplied write paths were not.

def test_ledger_path_is_guarded():
    print("\n[3b] --ledger refuses live state and other rails' artifacts")
    d = _tmp()

    for name in ("config.json", "portfolio.csv", "orders_planned.json",
                 "paper_trades.csv", "my_holdings.csv", "broker_snapshot.json",
                 "Decision Journal.md", "Config.json", "config.json.",
                 "config.json ", "placer_positions.json", "placer_HALT",
                 "placer_plan.json", os.path.join("prereg", "x.json")):
        target = os.path.join(d, name)
        if os.path.dirname(target) != d:
            os.makedirs(os.path.dirname(target), exist_ok=True)
        _write(target, "ORIGINAL")
        try:
            ps.write_ledger([], target)
            check("write_ledger refuses %s" % name, False, "it wrote it")
        except ps.ProtectedPathRefused:
            check("write_ledger refuses %s" % name, True)
        check("...and %s is byte-identical" % name,
              io.open(target, encoding="utf-8").read() == "ORIGINAL")

    # The drift log is reached the same way -- update() derives its path from
    # --ledger, and drift_path= is a kwarg.
    try:
        ps.write_drift_log([{"date": "2026-08-28", "field": "equity",
                             "recorded": 1, "recomputed": 2}],
                           path=os.path.join(d, "config.json"))
        check("write_drift_log refuses config.json", False, "it wrote it")
    except ps.ProtectedPathRefused:
        check("write_drift_log refuses config.json", True)

    # NON-VACUITY, and the load-bearing half: the rail's OWN ledger and drift
    # log must still be writable, or this guard is an outage.
    led = os.path.join(d, "paper_swing_ledger.csv")
    ps.write_ledger([], led)
    check("write_ledger still writes paper_swing_ledger.csv",
          os.path.exists(led))
    ps.write_drift_log([{"date": "2026-08-28", "field": "equity",
                         "recorded": 1, "recomputed": 2}],
                       path=os.path.join(d, "paper_swing_drift.csv"))
    check("write_drift_log still writes paper_swing_drift.csv",
          os.path.exists(os.path.join(d, "paper_swing_drift.csv")))


# --------------------------------------------------------------------------
# [4] paper_swing DOES NOT CALL submit_order
# --------------------------------------------------------------------------
# An AST walk, not a grep: the string appears in this file's own comments and in
# paper_swing's docstring, so a grep would either false-positive forever or need
# a fragile filter. The positive control below is what keeps the walk honest --
# seen failing by deleting it, at which point the test passes on an AST walk
# that finds nothing because it is looking at the wrong node type.

def _submit_order_refs(source, filename="<src>"):
    """(calls, attribute_reads) naming submit_order anywhere in `source`."""
    tree = ast.parse(source, filename=filename)
    calls, attrs = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (fn.id if isinstance(fn, ast.Name)
                    else fn.attr if isinstance(fn, ast.Attribute) else None)
            if name == "submit_order":
                calls.append(getattr(node, "lineno", -1))
        elif isinstance(node, ast.Attribute) and node.attr == "submit_order":
            attrs.append(getattr(node, "lineno", -1))
        elif isinstance(node, ast.Name) and node.id == "submit_order":
            attrs.append(getattr(node, "lineno", -1))
    return calls, attrs


def test_paper_swing_never_submits():
    print("\n[4] paper_swing.py does not call placer_lib.submit_order")
    src_path = os.path.abspath(ps.__file__)
    if src_path.endswith(".pyc"):
        src_path = src_path[:-1]
    source = io.open(src_path, "r", encoding="utf-8").read()

    # positive control: the walk detects a call when there is one to detect
    ctrl_calls, ctrl_attrs = _submit_order_refs(
        "import placer_lib\ndef go(t):\n    return placer_lib.submit_order(t)\n")
    check("the AST walk detects a call when one exists (positive control)",
          ctrl_calls and ctrl_attrs, "calls=%r attrs=%r" % (ctrl_calls, ctrl_attrs))

    calls, attrs = _submit_order_refs(source, src_path)
    check("paper_swing.py calls submit_order nowhere", calls == [],
          "called at lines %r" % calls)
    check("paper_swing.py does not even NAME submit_order in code", attrs == [],
          "referenced at lines %r" % attrs)

    # The string does appear -- in prose. That is the point of using an AST.
    check("the fixture is honest: the name IS in the file, as prose",
          "submit_order" in source)

    # And the seam itself still raises.
    raised = False
    try:
        pl.submit_order({"ticker": "AAA"})
    except NotImplementedError:
        raised = True
    check("placer_lib.submit_order still raises NotImplementedError", raised)
    check("placer_lib itself still calls it nowhere",
          pl._calls_submit_order() == [],
          "callers: %r" % (pl._calls_submit_order(),))


# --------------------------------------------------------------------------
# [5] THE KILL SWITCH SUPPRESSES THE PROPOSAL, NOT THE LEDGER
# --------------------------------------------------------------------------
# Seen failing by checking the kill switch in ps.update() instead of in
# build_proposal:
#   FAIL  the ledger still appended while the rail was halted   0 rows
# That mutation is the exact confusion this test exists to prevent: HALT means
# "propose nothing to the real book", never "stop recording the paper track".

def test_kill_switch_suppresses_only_the_proposal():
    print("\n[5] an engaged kill switch stops the proposal, not the ledger")
    panel = tps.make_panel()
    d = _tmp()
    ledger = os.path.join(d, "paper_swing_ledger.csv")
    paths = _refusing_paths(d)
    # A snapshot and a provenance file that WOULD let a proposal through, and a
    # tail that has something to propose. Without both, "no tickets while
    # halted" passes on a run that had nothing to propose in the first place --
    # which is how a halt test ends up asserting nothing at all.
    _good_environment(paths)
    _write(paths["kill"], "halted by test [5]\n")

    res = ps.update(panel, path=ledger, inception=tps.INC, when=tps.AFTER_ALL)
    tail = dict(res["tail"], queued_entries_next_open=[],
                queued_exits_next_open=["AAA"])
    doc, text = ps.run_proposal(tail, panel, when=tps.AFTER_ALL,
                                path=os.path.join(d, "placer_proposal.json"),
                                paths=paths)

    check("the ledger still appended while the rail was halted",
          len(res["added"]) == PRE_CHANGE_LEDGER_ROWS and os.path.exists(ledger),
          "%d rows added" % len(res["added"]))
    check("the ledger content is unchanged by the halt",
          _sha(ledger) == PRE_CHANGE_LEDGER_SHA256)
    check("the proposal reports HALTED", doc["status"] == "HALTED",
          "status=%r" % doc["status"])
    check("the proposal contains no tickets", doc["tickets"] == [],
          "tickets=%r" % doc["tickets"])
    check("the halt is the stated reason",
          any(r["gate"] == "kill_switch" for r in doc["refusals"]))
    check("and it is visible in the printed block", "halted by test [5]" in text)

    # NON-VACUITY, and it is the whole test: remove ONLY the halt file and the
    # identical run proposes. So the halt suppressed a real proposal rather
    # than an empty one.
    os.remove(paths["kill"])
    doc2, _ = ps.run_proposal(tail, panel, when=tps.AFTER_ALL,
                              path=os.path.join(d, "placer_proposal.json"),
                              paths=paths)
    check("removing ONLY the halt file lets the same run propose",
          doc2["status"] == "PROPOSED"
          and [t["ticker"] for t in doc2["tickets"]] == ["AAA"],
          "status=%r refusals=%r" % (doc2["status"], doc2["refusals"]))


# --------------------------------------------------------------------------
# [6] A RESTRICTED SYMBOL IS DENIED IN THE PROPOSAL PATH
# --------------------------------------------------------------------------
# RSTRCT is the placeholder on the restricted list; the list blocks it
# on BOTH sides. paper_swing already denies it at the universe step, so it can
# never reach a signal -- and that is precisely why this test injects it into
# the tail by hand. A control that is only ever exercised by an accident of
# index membership is not a control.
#
# Seen failing by deleting the restricted_blocked branch from the buy loop:
#   FAIL  RSTRCT is refused on the buy side   status=PROPOSED
# The snapshot and provenance here are DELIBERATELY GOOD, so nothing else can
# refuse and take the credit.

def test_restricted_is_denied():
    print("\n[6] a restricted symbol is denied in the proposal path, both sides")
    panel = tps.make_panel()
    d = _tmp()
    paths = _good_environment(_refusing_paths(d))

    tail = {"date": panel["closes"].index[-1],
            "final": True,
            "queued_entries_next_open": ["RSTRCT"],
            "queued_exits_next_open": ["RSTRCT"]}
    doc, text = ps.run_proposal(tail, panel, when=tps.AFTER_ALL,
                                path=os.path.join(d, "placer_proposal.json"),
                                paths=paths)

    denied = [r for r in doc["refusals"] if r["ticker"] == "RSTRCT"]
    check("RSTRCT produced no ticket at all", doc["tickets"] == [],
          "status=%r tickets=%r" % (doc["status"], doc["tickets"]))
    check("both sides refused (two RSTRCT refusals, buy and sell)",
          len(denied) == 2, "refusals=%r" % doc["refusals"])
    # AT THE DENYLIST GATE, not at check_ticket. placer_lib.check_ticket would
    # also catch RSTRCT -- defence in depth is why it is there -- but a rail that
    # only catches it at the last gate has already sized a restricted position
    # against real settled cash and written the number into the artifact. The
    # denial belongs before any arithmetic, which is what this asserts.
    check("both refusals are at the restricted_denylist gate, before any sizing",
          [r["gate"] for r in denied] == ["restricted_denylist"] * 2,
          "gates=%r" % [r["gate"] for r in denied])
    check("the reason names the restricted list",
          all("restricted list" in r["reason"] for r in doc["refusals"]
              if r["ticker"] == "RSTRCT"))
    check("and it is visible in the printed block", "restricted list" in text)

    # NON-VACUITY: the same good snapshot and provenance let a NON-restricted
    # ticker through, so [6] is measuring the denylist rather than a generally
    # refusing environment. AAA is priced in the panel and was opened by the
    # rail's provenance file above.
    tail2 = dict(tail, queued_entries_next_open=[], queued_exits_next_open=["AAA"])
    doc2, _ = ps.run_proposal(tail2, panel, when=tps.AFTER_ALL,
                              path=os.path.join(d, "placer_proposal.json"),
                              paths=paths)
    check("a non-restricted sell the rail opened DOES get proposed",
          doc2["status"] == "PROPOSED"
          and [t["ticker"] for t in doc2["tickets"]] == ["AAA"],
          "status=%r refusals=%r" % (doc2["status"], doc2["refusals"]))
    check("that proposal is still only a proposal",
          all(t["status"] == "proposed" for t in doc2["tickets"]))


# --------------------------------------------------------------------------
# [7] THE SETTLEMENT GATE, ON FIXTURES
# --------------------------------------------------------------------------
# REWRITTEN 2026-09-01, and the reason is worth more than the test. This case
# used to read the real reports/broker_snapshot.json and assert that it COULD
# NOT say which cash was settled -- pinning the ABSENCE of a capability, on a
# gitignored live cache. Its own comment called that gap "PERMANENT until the
# MCP-side writer starts recording unsettled proceeds". On 2026-08-31 the writer
# started doing exactly that, and four checks went red on a working system.
#
# A test aimed at a live cache passes only while that cache holds still. This one
# was green for months because a field was MISSING, and went red the day it
# arrived -- the shape of assertion that cannot tell "the thing I guard broke"
# from "the thing I wanted got built". So the invariant moved here, onto
# fixtures, where it is deterministic and runs on a machine that has never
# touched the broker; [7b] keeps a separate, explicitly-tagged look at the real
# file, and is only allowed to assert coherence.
#
# THIS IS A CASH ACCOUNT. Proceeds settle T+1, and spending them the same day is
# a Good Faith Violation: 90 days restricted. The gate below is the only thing
# between the proposal path and that, so every branch of it gets a fixture.
# Seen failing by making placer_lib.settled_cash `return cash` when neither key
# is present -- the no-key case then returns 5000.0 instead of refusing.

def _snap(as_of="2026-08-31T13:35:00-04:00", **acct):
    return {"as_of": as_of, "accounts": {pl.ACCOUNT: dict(acct)}}


class _Crashed(object):
    """Sentinel: settled_cash raised something that is NOT its refusal type."""

    def __repr__(self):
        return "<crashed>"


CRASHED = _Crashed()


def _settled(snap):
    """(value, message). value is None ONLY for a proper refusal.

    Any other exception comes back as CRASHED rather than propagating. Two reasons,
    both learned on 2026-09-01. A crash must not read as a refusal: `got is None`
    would otherwise be true for both, and the "-> refuses" checks would pass on a
    function that blew up. And a crash must not kill the suite either -- removing the
    accounts-dict guard turns a clean SnapshotUnusable into a TypeError, which took
    the whole run down and printed no FAIL line at all, so the mutation looked
    uncaught when it was merely undiagnosed. Callers catch SnapshotUnusable; they do
    not catch TypeError, so the distinction is real at the call site too.
    """
    try:
        return pl.settled_cash(snap), None
    except pl.SnapshotUnusable as exc:
        return None, str(exc)
    except Exception as exc:                      # noqa: BLE001 -- that is the point
        return CRASHED, "%s: %s" % (type(exc).__name__, exc)


def test_settlement_gate_on_fixtures():
    print("\n[7] the settlement gate, on fixtures")

    # the shape that was live until 2026-08-31: total cash, nothing about
    # settlement. Refusing is the whole point -- "assume it is all settled" is
    # the assumption that trips the violation.
    got, msg = _settled(_snap(cash=5000.0))
    check("no settlement data at all -> refuses", got is None, "returned %r" % (got,))
    check("...and says WHY, in the words that name the risk",
          bool(msg) and "settle" in msg.lower() and "Good Faith" in msg, msg)

    # the shape that is live now: explicit settled_cash, which wins outright.
    got, msg = _settled(_snap(cash=1000.00, settled_cash=1000.00, unsettled_funds=0.0))
    check("explicit settled_cash -> returned", got == 1000.00, "%r %s" % (got, msg))

    got, msg = _settled(_snap(cash=1000.0, settled_cash=400.0, unsettled_funds=600.0))
    check("...and it is the SETTLED number, not the balance", got == 400.0,
          "%r %s" % (got, msg))

    # incoherence fails closed rather than picking the convenient number.
    got, msg = _settled(_snap(cash=100.0, settled_cash=500.0))
    check("settled_cash above cash -> refuses", got is None, "returned %r" % (got,))
    got, msg = _settled(_snap(cash=100.0, settled_cash=-1.0))
    check("negative settled_cash -> refuses", got is None, "returned %r" % (got,))
    got, msg = _settled(_snap(cash=float("nan"), settled_cash=10.0))
    check("NaN cash -> refuses", got is None, "returned %r" % (got,))

    # ADDED 2026-09-01 from generated mutation testing, which found three guards in
    # this function that no test distinguished. All three already WORK -- what was
    # missing was any test that would notice if they stopped.
    #
    # NaN in settled_cash is the one that matters. This module's own docstring
    # (placer_lib.py:162) records why the finite check exists: "a $50,000 buy
    # approved against NaN settled cash", because NaN defeats every comparison it
    # touches and `need > settled + 1e-9` is False when settled is NaN. The checks
    # above covered NaN in `cash` and in `unsettled_funds` -- the ones I thought of.
    # With the guard disabled this call returns nan rather than refusing.
    got, msg = _settled(_snap(cash=100.0, settled_cash=float("nan")))
    check("NaN settled_cash -> refuses (does not return nan)", got is None,
          "returned %r" % (got,))
    got, msg = _settled(_snap(cash=100.0, settled_cash=float("inf")))
    check("infinite settled_cash -> refuses", got is None, "returned %r" % (got,))

    # A snapshot with no accounts at all, and a malformed `unsettled` entry. Both
    # refuse today; with their guards removed both become an uncaught TypeError /
    # AttributeError out of a function whose entire contract is to raise
    # SnapshotUnusable, which the callers catch and the crash is not.
    got, msg = _settled({"as_of": "2026-08-31T13:35:00-04:00"})
    check("a snapshot with no accounts -> refuses, not TypeError", got is None,
          "returned %r" % (got,))
    got, msg = _settled(_snap(cash=100.0, unsettled=["not-a-dict"]))
    check("a non-dict unsettled entry -> refuses, not AttributeError", got is None,
          "returned %r" % (got,))

    # the `unsettled` list shape: proceeds landing after as_of are held back.
    got, msg = _settled(_snap(cash=1000.0, unsettled=[
        {"amount": 300.0, "settles_on": "2026-09-02"}]))
    check("unsettled landing later is withheld", got == 700.0, "%r %s" % (got, msg))
    got, msg = _settled(_snap(cash=1000.0, unsettled=[
        {"amount": 300.0, "settles_on": "2026-08-30"}]))
    check("...and already-landed proceeds are not", got == 1000.0, "%r %s" % (got, msg))
    got, msg = _settled(_snap(cash=1000.0, unsettled=[{"amount": 300.0}]))
    check("an unsettled entry with no settles_on -> refuses", got is None,
          "returned %r" % (got,))

    # THE NAMING MISMATCH, NOW CLOSED (placer_lib, 2026-09-01). The writer emits
    # `unsettled_funds` (a scalar); placer_lib used to look only for `unsettled`
    # (a dated list) and so never read it. Harmless while settled_cash is also
    # written and wins first, and the unread branch REFUSED, which is the safe
    # direction -- but it was the branch that would run if settled_cash were ever
    # dropped, and it would have claimed the snapshot said nothing about
    # settlement while the snapshot was saying it.
    got, msg = _settled(_snap(cash=1000.00, unsettled_funds=0.0))
    check("unsettled_funds alone -> read, not refused", got == 1000.00,
          "%r %s" % (got, msg))
    got, msg = _settled(_snap(cash=1000.0, unsettled_funds=250.0))
    check("...and it is withheld in full", got == 750.0, "%r %s" % (got, msg))

    # undated, so every dollar of it is unavailable today: an unsettled amount
    # with no settle date cannot be shown to have landed.
    got, msg = _settled(_snap(cash=1000.0, unsettled_funds=1000.0))
    check("unsettled_funds equal to cash leaves nothing spendable", got == 0.0,
          "%r %s" % (got, msg))

    got, msg = _settled(_snap(cash=100.0, unsettled_funds=500.0))
    check("unsettled_funds above cash -> refuses", got is None, "returned %r" % (got,))
    got, msg = _settled(_snap(cash=100.0, unsettled_funds=-1.0))
    check("negative unsettled_funds -> refuses", got is None, "returned %r" % (got,))
    got, msg = _settled(_snap(cash=100.0, unsettled_funds=float("nan")))
    check("NaN unsettled_funds -> refuses", got is None, "returned %r" % (got,))

    # both fallback shapes present: one quantity, two statements, so they have to
    # agree. Disagreement is refused rather than reconciled.
    got, msg = _settled(_snap(cash=1000.0, unsettled_funds=300.0, unsettled=[
        {"amount": 300.0, "settles_on": "2026-09-02"}]))
    check("agreeing unsettled_funds and unsettled -> accepted", got == 700.0,
          "%r %s" % (got, msg))
    got, msg = _settled(_snap(cash=1000.0, unsettled_funds=300.0, unsettled=[
        {"amount": 900.0, "settles_on": "2026-09-02"}]))
    check("contradicting unsettled_funds and unsettled -> refuses", got is None,
          "returned %r" % (got,))

    # Agreeing but not IDENTICAL -- two fields each rounded to cents. Inside the
    # half-cent tolerance, so accepted, and the LOWER one is returned: this
    # number only ever permits spending, so it may be understated and never
    # overstated. Added after mutation testing found min()/max() indistinguishable
    # on the fixture above, where both shapes produced exactly 700.00.
    got, msg = _settled(_snap(cash=1000.0, unsettled_funds=300.004, unsettled=[
        {"amount": 300.0, "settles_on": "2026-09-02"}]))
    check("near-agreeing shapes are accepted", got is not None, msg)
    check("...and the LOWER figure is the one returned",
          got is not None and abs(got - 699.996) < 1e-9, "%r" % (got,))

    # settled_cash still wins outright and is NOT cross-checked against them.
    # Changing that is a separate decision from reading a field already written;
    # test_placer_lib [3] pins the same behaviour.
    got, msg = _settled(_snap(cash=1000.0, settled_cash=250.0, unsettled_funds=0.0))
    check("explicit settled_cash still wins outright", got == 250.0,
          "%r %s" % (got, msg))


# --------------------------------------------------------------------------
# [7b] LIVE: the real snapshot, coherence only
# --------------------------------------------------------------------------
# Reads the actual reports/broker_snapshot.json. That file is gitignored and
# rewritten by the sync, so this case may only assert that what it says is
# COHERENT -- never that a particular capability is present or absent, which is
# what made the old [7] rot. Missing file is a SKIP: the cache not existing yet
# is not a defect in this repo. A file that IS there and contradicts itself is a
# FAIL, because that would mean the number the buy path sizes against is wrong.
#
# HOW WEAK THIS IS, MEASURED RATHER THAN GUESSED. When the snapshot reports
# unsettled_funds 0.0, settled == cash, and `cash - 0.0` is what a
# broken `return cash` returns too. Mutation-checked: breaking settled_cash to
# return the raw balance leaves EVERY check below green and is caught only by
# [7]'s fixtures. So this case earns its place by watching the live file for
# self-contradiction, and nothing more -- it is not evidence the gate works, and
# it will only start discriminating on a day with real unsettled proceeds.

def test_live_snapshot_is_coherent():
    print("\n[7b] LIVE -- the real broker snapshot, coherence only")
    if not os.path.exists(pl.SNAPSHOT_PATH):
        skip("the live snapshot is coherent", "no %s yet" % pl.SNAPSHOT_PATH)
        return
    snap = json.loads(io.open(pl.SNAPSHOT_PATH, "r", encoding="utf-8").read())
    acct = (snap.get("accounts") or {}).get(pl.ACCOUNT) or {}
    check("the account is present and carries real cash",
          isinstance(acct.get("cash"), (int, float)) and acct["cash"] > 0,
          "cash=%r" % (acct.get("cash"),))

    got, msg = _settled(snap)
    if got is None:
        # a refusal is a legitimate state for this file, not a failure: it is
        # what every run before 2026-08-31 did. Say which refusal it is.
        check("if it refuses, it refuses for a stated reason",
              "settle" in msg.lower(), msg)
        print("       (live snapshot does not report settlement; gate closed)")
        return

    cash = float(acct["cash"])
    check("settled cash is within [0, cash]", 0.0 <= got <= cash + 1e-9,
          "settled=%r cash=%r" % (got, cash))
    if isinstance(acct.get("unsettled_funds"), (int, float)):
        # the writer's own definition: settled_cash = cash - unsettled_funds.
        expect = cash - float(acct["unsettled_funds"])
        check("settled cash equals cash - unsettled_funds", abs(got - expect) < 1e-9,
              "settled=%r expected=%r" % (got, expect))


# --------------------------------------------------------------------------
# [8] THE SELL PATH FAILS CLOSED ON THE SNAPSHOT
# --------------------------------------------------------------------------
# The CRITICAL: SnapshotUnusable was caught, downgraded to a doc field, and only
# the BUY path consulted it. Reproduced with no broker_snapshot.json at all --
# build_proposal returned status='PROPOSED', tickets=[('AAA','sell',7.0)],
# refusals=[] while doc['snapshot']['usable'] was False. The printed block read
# "snapshot: UNUSABLE" and "settled cash: UNKNOWABLE" immediately above
# "PROPOSED (not placed): SELL 7 sh AAA". Masked in production only because
# reports/placer_positions.json does not exist yet -- and record_open exists to
# create it, while the real snapshot is already stale by its own _timing_note.
# That combination is the expected steady state, not an edge case.

def _sell_env(d, broker_positions, provenance_shares=3):
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    paths = _refusing_paths(d)
    _write(paths["snapshot"], json.dumps({
        "as_of": stamp,
        "accounts": {pl.ACCOUNT: {"cash": 5000.0, "settled_cash": 5000.0,
                                  "positions": broker_positions}}}, indent=2))
    _write(paths["positions"], json.dumps({
        "as_of": stamp,
        "positions": {"AAA": {"shares": provenance_shares,
                              "account": pl.ACCOUNT, "opened": "2026-08-01",
                              "source": "rail"}}}, indent=2))
    return paths


def _sell_doc(paths, panel):
    tail = {"date": panel["closes"].index[-1], "final": True,
            "queued_entries_next_open": [], "queued_exits_next_open": ["AAA"]}
    return ps.build_proposal(tail, panel, when=tps.AFTER_ALL, paths=paths)


def test_sell_requires_broker_confirmation():
    print("\n[8] a sell is refused unless the BROKER confirms the shares")
    panel = tps.make_panel()

    # 1. NO SNAPSHOT AT ALL. This is the reproduction, verbatim.
    d = _tmp()
    paths = _refusing_paths(d)
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    _write(paths["positions"], json.dumps({
        "as_of": stamp,
        "positions": {"AAA": {"shares": 7, "account": pl.ACCOUNT,
                              "opened": "2026-08-01", "source": "rail"}}},
        indent=2))
    doc = _sell_doc(paths, panel)
    check("an unusable snapshot produces NO sell ticket", doc["tickets"] == [],
          "tickets=%r" % doc["tickets"])
    check("...and the run is REFUSED, not PROPOSED", doc["status"] == "REFUSED",
          "status=%r" % doc["status"])
    check("...with a refusal recorded, not an empty list",
          len(doc["refusals"]) > 0)
    check("...naming the snapshot as the gate",
          any(r["gate"] == "snapshot" for r in doc["refusals"]),
          "refusals=%r" % doc["refusals"])
    text = ps.report_proposal(doc, None)
    check("the printed block cannot show UNUSABLE above a PROPOSED sell",
          not ("UNUSABLE" in text and "PROPOSED (not placed)" in text))

    # 2. FRESH, USABLE SNAPSHOT, but the broker says the position is not there.
    #    A manual sale, or a stale provenance row. Nothing ever reconciles them.
    doc = _sell_doc(_sell_env(_tmp(), {}), panel)
    check("a fresh snapshot showing positions={} still refuses the sell",
          doc["tickets"] == [] and doc["status"] == "REFUSED",
          "status=%r tickets=%r" % (doc["status"], doc["tickets"]))
    check("...at the broker_position gate",
          any(r["gate"] == "broker_position" for r in doc["refusals"]),
          "refusals=%r" % doc["refusals"])

    # 3. PARTIAL: the broker holds fewer than provenance claims. Rejected, not
    #    clamped -- the same treatment can_propose_sell gives the same
    #    disagreement on its own side.
    doc = _sell_doc(_sell_env(_tmp(), {"AAA": {"shares": 1}}, 3), panel)
    check("a sell larger than the broker's position is refused, not clamped",
          doc["tickets"] == [], "tickets=%r" % doc["tickets"])

    # 4. NON-VACUITY. With the books agreeing, the sell IS proposed -- so the
    #    three checks above measure the gate and not a hostile fixture.
    doc = _sell_doc(_sell_env(_tmp(), {"AAA": {"shares": 3}}, 3), panel)
    check("a broker-confirmed sell of a rail position IS proposed",
          doc["status"] == "PROPOSED"
          and [t["ticker"] for t in doc["tickets"]] == ["AAA"],
          "status=%r refusals=%r" % (doc["status"], doc["refusals"]))
    check("...and it is still only a proposal",
          all(t["status"] == "proposed" for t in doc["tickets"]))


# --------------------------------------------------------------------------
# [9] ONE RUNNING BALANCE ACROSS THE TICKETS IN A RUN
# --------------------------------------------------------------------------
# Each buy was sized settled/max_positions and then checked INDEPENDENTLY
# against the FULL settled balance. Reproduced: settled=1000, four queued names,
# max_positions=1 -> four tickets of 1000.00 each, 4000.00 of est_notional
# against 1000.00 of settled cash, all four passing check_ticket. At the shipped
# MAX_POSITIONS=4 the total lands at or under settled only because the same
# constant is reused as swing_lib's `free` cap -- and that cap counts the PAPER
# sleeve's positions, which this design explicitly decouples from the real book.
# Prevention by a coincidence of two constants in two decoupled books is not
# prevention.

def test_funding_is_cumulative():
    print("\n[9] N individually-fundable buys cannot collectively overdraw")
    panel = tps.make_panel()
    ticks = list(tps.TICKERS[:4])
    d = _tmp()
    paths = _refusing_paths(d)
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    _write(paths["snapshot"], json.dumps({
        "as_of": stamp,
        "accounts": {pl.ACCOUNT: {"cash": 1000.0, "settled_cash": 1000.0,
                                  "positions": {}}}}, indent=2))
    _write(paths["positions"], json.dumps(
        {"as_of": stamp, "positions": {}}, indent=2))

    tail = {"date": panel["closes"].index[-1], "final": True,
            "queued_entries_next_open": ticks, "queued_exits_next_open": []}
    doc = ps.build_proposal(tail, panel, when=tps.AFTER_ALL, paths=paths,
                            max_positions=1)
    total = sum(t["est_notional"] for t in doc["tickets"])
    check("the fixture is not vacuous: at least one buy was proposed",
          len(doc["tickets"]) >= 1, "tickets=%r" % doc["tickets"])
    check("total proposed notional fits inside settled cash",
          total <= 1000.0 + 1e-9,
          "total=%.2f vs settled 1000.00 over %d tickets"
          % (total, len(doc["tickets"])))
    check("the over-budget names are refused, not silently dropped",
          len(doc["tickets"]) + len([r for r in doc["refusals"]
                                     if r["gate"] in ("sizing",
                                                      "cumulative_funding")])
          >= len(ticks) or len(doc["tickets"]) == len(ticks),
          "tickets=%d refusals=%r" % (len(doc["tickets"]), doc["refusals"]))

    # NON-VACUITY the other way: with enough settled cash, all four go through
    # and the running balance does not refuse a legitimate run.
    _write(paths["snapshot"], json.dumps({
        "as_of": stamp,
        "accounts": {pl.ACCOUNT: {"cash": 500000.0, "settled_cash": 500000.0,
                                  "positions": {}}}}, indent=2))
    doc2 = ps.build_proposal(tail, panel, when=tps.AFTER_ALL, paths=paths,
                             max_positions=4)
    total2 = sum(t["est_notional"] for t in doc2["tickets"])
    check("with ample settled cash every queued name is proposed",
          len(doc2["tickets"]) == len(ticks),
          "tickets=%r refusals=%r"
          % ([t["ticker"] for t in doc2["tickets"]], doc2["refusals"]))
    check("...and the total still fits", total2 <= 500000.0 + 1e-9,
          "total=%.2f" % total2)


# --------------------------------------------------------------------------
# [10] A FAILED RUN MUST NOT LEAVE YESTERDAY'S TICKET STANDING
# --------------------------------------------------------------------------
# run_proposal catches everything by design -- a defect in the scaffolding must
# not stop a session being recorded or change the exit code. But the broad catch
# left the PREVIOUS artifact on disk untouched. Reproduced: run 1 wrote
# status='PROPOSED'; run 2 raised and printed 'PATH FAILED'; the file was
# byte-identical to run 1 and still read status='PROPOSED' with run 1's as_of_et.
# The console is not a substitute -- it goes to an append-only log this repo's
# own history says nobody reads a year later. The JSON is what gets read.

def test_failed_run_does_not_leave_a_stale_proposal():
    print("\n[10] a failed proposal run replaces the artifact, not preserves it")
    panel = tps.make_panel()
    d = _tmp()
    art = os.path.join(d, "placer_proposal.json")
    paths = _sell_env(d, {"AAA": {"shares": 3}}, 3)
    tail = {"date": panel["closes"].index[-1], "final": True,
            "queued_entries_next_open": [], "queued_exits_next_open": ["AAA"]}

    doc1, _ = ps.run_proposal(tail, panel, when=tps.AFTER_ALL, path=art,
                              paths=paths)
    check("run 1 produced a PROPOSED artifact (else this is vacuous)",
          json.loads(io.open(art, encoding="utf-8").read())["status"]
          == "PROPOSED")

    real_build = ps.build_proposal

    def boom(*a, **k):
        raise TypeError("simulated defect in the scaffolding")

    ps.build_proposal = boom
    try:
        doc2, text2 = ps.run_proposal(tail, panel, when=tps.AFTER_ALL,
                                      path=art, paths=paths)
    finally:
        ps.build_proposal = real_build

    after = json.loads(io.open(art, encoding="utf-8").read())
    check("run_proposal still swallows the exception", doc2 is None)
    check("the printed block still says PATH FAILED", "PATH FAILED" in text2)
    check("the ARTIFACT no longer claims PROPOSED",
          after["status"] == "FAILED", "status=%r" % after["status"])
    check("...and carries no tickets", after["tickets"] == [])
    check("...and names the error", "TypeError" in (after.get("error") or ""))

    # A DRY RUN MUST NOT WRITE. The failure marker is a write like any other and
    # --dry-run means write nothing.
    _write(art, json.dumps({"status": "SENTINEL"}))
    ps.build_proposal = boom
    try:
        ps.run_proposal(tail, panel, when=tps.AFTER_ALL, path=art,
                        paths=paths, dry_run=True)
    finally:
        ps.build_proposal = real_build
    check("a dry run writes no failure marker",
          json.loads(io.open(art, encoding="utf-8").read())["status"]
          == "SENTINEL")

    # AND IT CANNOT ITSELF RAISE. It runs inside an except block on the
    # scaffolding path; escaping would reach main() and change the exit code.
    ps.build_proposal = boom
    try:
        doc3, text3 = ps.run_proposal(tail, panel, when=tps.AFTER_ALL,
                                      path=os.path.join(d, "config.json"),
                                      paths=paths)
    finally:
        ps.build_proposal = real_build
    check("a refused artifact path does not escape run_proposal", doc3 is None)
    check("...and the operator is told the old artifact is stale",
          "STALE" in text3, text3.splitlines()[-1])


# --------------------------------------------------------------------------

def main():
    print("test_paper_swing_proposal.py -- the proposal path, gated")
    test_ledger_is_byte_identical()
    test_refusal_does_not_change_the_exit_code()
    test_proposal_writes_no_live_state()
    test_paper_swing_never_submits()
    test_kill_switch_suppresses_only_the_proposal()
    test_ledger_path_is_guarded()
    test_restricted_is_denied()
    test_settlement_gate_on_fixtures()
    test_live_snapshot_is_coherent()
    test_sell_requires_broker_confirmation()
    test_funding_is_cumulative()
    test_failed_run_does_not_leave_a_stale_proposal()
    print("")
    if FAILURES:
        print("FAILED (%d): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    if SKIPPED:
        print("skipped %d live check(s): %s" % (len(SKIPPED), ", ".join(SKIPPED)))
    print("all proposal-path tests pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
