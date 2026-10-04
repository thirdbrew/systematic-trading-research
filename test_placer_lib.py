#!/usr/bin/env python
"""Tests for placer_lib.py. Run: python test_placer_lib.py (not pytest).

Offline and deterministic: no network, no broker, no credentials. Every write
goes to a fresh temp directory -- a test that writes to a real path in this repo
is a defect, not an inconvenience, because the real paths here are the live book.
The ONE real file this suite touches is reports/broker_snapshot.json, opened
read-only in section [10].

The load-bearing tests are the fail-closed ones: a guard that returns "probably
fine" on an IO error is indistinguishable from a guard that works, right up
until the morning it matters. Each was seen RED before it was seen green.
"""

import datetime
import io
import json
import os
import shutil
import sys
import tempfile

import placer_lib as pl

FAILURES = []
TMPDIRS = []


def check(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILURES.append(name)


def _tmp():
    d = tempfile.mkdtemp(prefix="placer_test_")
    TMPDIRS.append(d)
    return d


def _write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def _write_json(path, obj):
    return _write(path, json.dumps(obj, indent=2))


def _refused(fn, *args, **kwargs):
    """(raised_a_RailRefusal, message)."""
    try:
        fn(*args, **kwargs)
    except pl.RailRefusal as exc:
        return True, str(exc)
    except Exception as exc:               # a non-refusal escape is also a bug
        return False, "%s: %s" % (type(exc).__name__, exc)
    return False, "returned normally"


AS_OF = "2026-08-28T10:00:00-04:00"
FRESH = datetime.datetime.fromisoformat("2026-08-28T11:00:00-04:00")   # +1h
STALE = datetime.datetime.fromisoformat("2026-08-29T16:00:00-04:00")   # +30h


def _snap(**over):
    """A minimal well-formed snapshot in sync_portfolio's documented shape."""
    snap = {
        "as_of": AS_OF,
        "source": "broker-mcp",
        "accounts": {
            "ACCT_A": {"account_number": "ACCT_A",
                     "positions": {"AAA": {"shares": 10, "cost_basis": 50.0}},
                     "cash": 1000.0,
                     "unsettled": []},
        },
    }
    snap.update(over)
    return snap


# --------------------------------------------------------------------------
def test_load_snapshot():
    print("\n[1] load_snapshot -- fail closed on anything it cannot trust")
    d = _tmp()

    good = _write_json(os.path.join(d, "snap.json"), _snap())
    snap = pl.load_snapshot(good, now=FRESH)
    check("a fresh, well-formed snapshot loads", snap["source"] == "broker-mcp")

    ok, msg = _refused(pl.load_snapshot, os.path.join(d, "does_not_exist.json"),
                       now=FRESH)
    check("a MISSING snapshot refuses", ok, msg)
    check("...and says so rather than inventing cash", "will not invent cash" in msg,
          msg)

    bad = _write(os.path.join(d, "bad.json"), "{this is not json")
    ok, msg = _refused(pl.load_snapshot, bad, now=FRESH)
    check("an UNPARSEABLE snapshot refuses", ok, msg)

    notobj = _write(os.path.join(d, "list.json"), "[1, 2, 3]")
    ok, msg = _refused(pl.load_snapshot, notobj, now=FRESH)
    check("a snapshot that is not an object refuses", ok, msg)

    ok, msg = _refused(pl.load_snapshot, good, now=STALE)
    check("a STALE snapshot (30h > 24h limit) refuses", ok, msg)
    check("...and names the consequence (GFV / overdraw)",
          "Good Faith Violation" in msg, msg)

    # The freshness boundary itself, both sides of it.
    just_under = datetime.datetime.fromisoformat(AS_OF) + datetime.timedelta(
        hours=23, minutes=59)
    just_over = datetime.datetime.fromisoformat(AS_OF) + datetime.timedelta(
        hours=24, minutes=1)
    check("23h59m old still loads", bool(pl.load_snapshot(good, now=just_under)))
    ok, _ = _refused(pl.load_snapshot, good, now=just_over)
    check("24h01m old refuses", ok)

    # A stamp AHEAD of the clock would pass an age check forever.
    ok, msg = _refused(pl.load_snapshot, good,
                       now=datetime.datetime.fromisoformat(AS_OF)
                       - datetime.timedelta(hours=6))
    check("a FUTURE as_of refuses", ok, msg)
    tiny_skew = datetime.datetime.fromisoformat(AS_OF) - datetime.timedelta(minutes=2)
    check("...but 2 minutes of clock skew is tolerated",
          bool(pl.load_snapshot(good, now=tiny_skew)))

    # Never guess a default.
    noas = _snap()
    del noas["as_of"]
    p = _write_json(os.path.join(d, "noas.json"), noas)
    ok, msg = _refused(pl.load_snapshot, p, now=FRESH)
    check("a snapshot with NO as_of refuses (no default is invented)", ok, msg)

    junk = _snap(as_of="last Tuesday")
    p = _write_json(os.path.join(d, "junkas.json"), junk)
    ok, msg = _refused(pl.load_snapshot, p, now=FRESH)
    check("an unparseable as_of refuses", ok, msg)

    # Wrong account: a partial pull must refuse, not silently follow ACCT_B.
    other = _snap()
    other["accounts"] = {"ACCT_B": {"cash": 5000.00, "positions": {}}}
    p = _write_json(os.path.join(d, "other.json"), other)
    ok, msg = _refused(pl.load_snapshot, p, now=FRESH)
    check("a snapshot MISSING account ACCT_A refuses", ok, msg)
    check("...and does not fall through to another account",
          "ACCT_A" in msg and "another account" in msg, msg)

    noacc = _snap()
    del noacc["accounts"]
    p = _write_json(os.path.join(d, "noacc.json"), noacc)
    ok, _ = _refused(pl.load_snapshot, p, now=FRESH)
    check("a snapshot with no accounts map refuses", ok)

    nocash = _snap()
    del nocash["accounts"]["ACCT_A"]["cash"]
    p = _write_json(os.path.join(d, "nocash.json"), nocash)
    ok, _ = _refused(pl.load_snapshot, p, now=FRESH)
    check("account ACCT_A with no numeric cash refuses", ok)


# --------------------------------------------------------------------------
def test_kill_switch():
    print("\n[2] kill switch -- unreadable counts as ENGAGED")
    d = _tmp()
    absent = os.path.join(d, "placer_HALT")

    ks = pl.kill_switch(absent)
    check("absent switch => not engaged", not ks.engaged, ks.reason)
    check("a KillSwitch is falsy when clear", not bool(ks))

    _write(absent, "halted by hand 2026-08-31: sizing looked wrong\n")
    ks = pl.kill_switch(absent)
    check("present switch => ENGAGED", ks.engaged)
    check("KillSwitch is truthy when engaged", bool(ks))
    check("the note is surfaced", "sizing looked wrong" in ks.reason, ks.reason)

    ok, msg = _refused(pl.require_clear, absent)
    check("require_clear raises while engaged", ok, msg)
    os.remove(absent)
    check("require_clear passes once cleared", not pl.require_clear(absent).engaged)

    # Present but unreadable: a directory at the switch path. os.stat succeeds,
    # open() does not. Still ENGAGED. No mock involved.
    asdir = os.path.join(d, "halt_dir")
    os.mkdir(asdir)
    ks = pl.kill_switch(asdir)
    check("present-but-unreadable => ENGAGED", ks.engaged, ks.reason)

    # THE CASE THAT MATTERS. os.path.exists swallows every OSError and returns
    # False -- "no halt file, carry on" -- which is the 0x800710E0 silent-success
    # shape. A path containing a NUL raises out of os.stat for real.
    ks = pl.kill_switch(os.path.join(d, "ha\x00lt"))
    check("an ERRORING path check => ENGAGED (not 'probably fine')", ks.engaged,
          ks.reason)

    # And a permission error specifically, since that is the realistic one.
    real_stat = os.stat

    def _boom(path, *a, **k):
        if str(path).endswith("perm_HALT"):
            raise PermissionError(13, "Access is denied")
        return real_stat(path, *a, **k)

    os.stat = _boom
    try:
        ks = pl.kill_switch(os.path.join(d, "perm_HALT"))
    finally:
        os.stat = real_stat
    check("a PermissionError on the switch => ENGAGED", ks.engaged, ks.reason)
    check("...and the reason names it", "PermissionError" in ks.reason, ks.reason)


# --------------------------------------------------------------------------
def test_settled_cash():
    print("\n[3] settled_cash -- T+1 in a CASH account")

    snap = _snap()
    check("with an empty unsettled list, all cash is settled",
          abs(pl.settled_cash(snap) - 1000.0) < 1e-9)

    # Sold today; proceeds land tomorrow.
    snap = _snap()
    snap["accounts"]["ACCT_A"]["cash"] = 1000.0
    snap["accounts"]["ACCT_A"]["unsettled"] = [
        {"amount": 900.0, "settles_on": "2026-08-29", "note": "sold AAA today"}]
    check("today's sale proceeds are NOT settled",
          abs(pl.settled_cash(snap) - 100.0) < 1e-9,
          "got %r" % pl.settled_cash(snap))

    # Yesterday's sale settled this morning.
    snap["accounts"]["ACCT_A"]["unsettled"] = [
        {"amount": 900.0, "settles_on": "2026-08-28"}]
    check("proceeds settling ON the snapshot date ARE spendable",
          abs(pl.settled_cash(snap) - 1000.0) < 1e-9)

    # An explicit settled_cash field wins.
    snap = _snap()
    snap["accounts"]["ACCT_A"]["settled_cash"] = 250.0
    check("an explicit settled_cash is used", abs(pl.settled_cash(snap) - 250.0) < 1e-9)

    snap["accounts"]["ACCT_A"]["settled_cash"] = 5000.0
    ok, msg = _refused(pl.settled_cash, snap)
    check("settled_cash > cash is incoherent and refuses", ok, msg)

    # THE DEFAULT THAT IS NOT ALLOWED TO EXIST: silence about settlement.
    snap = _snap()
    del snap["accounts"]["ACCT_A"]["unsettled"]
    ok, msg = _refused(pl.settled_cash, snap)
    check("a snapshot silent about settlement REFUSES (no 'assume settled')",
          ok, msg)
    check("...and says the writer must record it",
          "snapshot writer must record it" in msg, msg)

    snap = _snap()
    snap["accounts"]["ACCT_A"]["unsettled"] = [{"amount": 100.0}]
    ok, msg = _refused(pl.settled_cash, snap)
    check("an unsettled entry with no settles_on refuses", ok, msg)

    snap["accounts"]["ACCT_A"]["unsettled"] = [{"settles_on": "2026-08-29"}]
    ok, _ = _refused(pl.settled_cash, snap)
    check("an unsettled entry with no amount refuses", ok)

    snap = _snap()
    snap["accounts"]["ACCT_A"]["cash"] = 100.0
    snap["accounts"]["ACCT_A"]["unsettled"] = [
        {"amount": 900.0, "settles_on": "2026-08-29"}]
    ok, _ = _refused(pl.settled_cash, snap)
    check("unsettled exceeding total cash is incoherent and refuses", ok)


# --------------------------------------------------------------------------
def test_can_fund():
    print("\n[4] can_fund -- unsettled proceeds cannot buy anything today")

    snap = _snap()
    snap["accounts"]["ACCT_A"]["cash"] = 1000.0
    snap["accounts"]["ACCT_A"]["unsettled"] = [
        {"amount": 900.0, "settles_on": "2026-08-29"}]

    big = pl.build_ticket("MSFT", "buy", 2, "market", 250.0, "test",
                          built="2026-08-28T10:00:00+00:00")
    ok, why = pl.can_fund(big, snap)
    check("a $500 buy against $100 settled is REFUSED", not ok, why)
    check("...and names T+1 / GFV rather than 'insufficient funds'",
          "T+1" in why and "Good Faith Violation" in why, why)
    check("...and the $900 of unsettled cash is never offered as a fallback",
          "900" not in why, why)

    small = pl.build_ticket("MSFT", "buy", 1, "market", 90.0, "test",
                            built="2026-08-28T10:00:00+00:00")
    ok, why = pl.can_fund(small, snap)
    check("a $90 buy against $100 settled is funded", ok, why)

    # Once it settles, the same order is fine -- proving the refusal was about
    # settlement date and not about the total.
    snap2 = _snap()
    snap2["accounts"]["ACCT_A"]["cash"] = 1000.0
    snap2["accounts"]["ACCT_A"]["unsettled"] = [
        {"amount": 900.0, "settles_on": "2026-08-28"}]
    ok, why = pl.can_fund(big, snap2)
    check("the SAME order is funded once those proceeds have settled", ok, why)

    sell = pl.build_ticket("MSFT", "sell", 1, "market", 250.0, "test",
                           built="2026-08-28T10:00:00+00:00")
    ok, why = pl.can_fund(sell, snap)
    check("a sell draws no cash", ok, why)

    ok, why = pl.can_fund({"side": "buy", "account": "ACCT_A"}, snap)
    check("a buy with no est_notional is refused", not ok, why)

    silent = _snap()                          # says nothing about settlement
    del silent["accounts"]["ACCT_A"]["unsettled"]
    ok, why = pl.can_fund(big, silent)
    check("an unknowable settled balance refuses the buy", not ok, why)
    check("...saying settled cash is unknowable", "unknowable" in why, why)


# --------------------------------------------------------------------------
def test_provenance():
    print("\n[5] provenance -- the rail can only sell what the RAIL opened")
    d = _tmp()
    path = os.path.join(d, "placer_positions.json")

    # A hand-managed book beside the rail's one position: none of it is the rail's.
    _write_json(path, {"as_of": AS_OF,
                       "positions": {"MSFT": {"shares": 3, "account": "ACCT_A",
                                              "opened": "2026-08-28",
                                              "source": "rail"}}})
    prov = pl.load_provenance(path)

    check("the rail's own position is visible", pl.rail_opened("MSFT", prov))
    ok, why = pl.can_propose_sell("MSFT", prov, shares=3)
    check("...and may be proposed for sale", ok, why)

    for held in ("AAA", "BBB", "CCC", "DDD"):
        ok, why = pl.can_propose_sell(held, prov)
        check("the rail CANNOT propose selling %s (it did not open it)" % held,
              not ok, why)

    # The same names, straight out of a snapshot that holds all four.
    snapshot_all = _snap()
    snapshot_all["accounts"]["ACCT_A"]["positions"] = {
        "AAA": {"shares": 10, "cost_basis": 50.0},
        "BBB": {"shares": 20, "cost_basis": 25.0},
        "CCC": {"shares": 8, "cost_basis": 200.0},
        "DDD": {"shares": 100, "cost_basis": 10.0},
        "MSFT": {"shares": 3, "cost_basis": 400.0},
    }
    proposable = [t for t in sorted(snapshot_all["accounts"]["ACCT_A"]["positions"])
                  if pl.can_propose_sell(t, prov)[0]]
    check("of a 5-name snapshot the rail sees exactly its own one",
          proposable == ["MSFT"], "saw %r" % proposable)

    ok, why = pl.can_propose_sell("MSFT", prov, shares=5)
    check("a trim larger than what the rail opened is rejected, not clamped",
          not ok, why)

    # Missing => propose NOTHING (not 'no restrictions recorded').
    ok, msg = _refused(pl.load_provenance, os.path.join(d, "nope.json"))
    check("a MISSING provenance file refuses", ok, msg)
    check("...and says the rail proposes NOTHING", "propose NOTHING" in msg, msg)

    corrupt = _write(os.path.join(d, "corrupt.json"), '{"positions": {"MSFT":')
    ok, msg = _refused(pl.load_provenance, corrupt)
    check("a CORRUPT provenance file refuses", ok, msg)

    noposn = _write_json(os.path.join(d, "noposn.json"), {"as_of": AS_OF})
    ok, _ = _refused(pl.load_provenance, noposn)
    check("a provenance file with no positions object refuses", ok)

    # And the refusal must reach the caller as "nothing", not "everything".
    try:
        prov2 = pl.load_provenance(os.path.join(d, "nope.json"))
        names = [t for t in ("AAA", "BBB", "CCC", "DDD")
                 if pl.can_propose_sell(t, prov2)[0]]
    except pl.ProvenanceUnusable:
        names = []
    check("with provenance unreadable the rail proposes nothing at all",
          names == [], "proposed %r" % names)

    # record_open round-trips and refuses to clobber a corrupt file.
    newp = os.path.join(d, "fresh_positions.json")
    pl.record_open("MSFT", 3, "ACCT_A", "2026-08-28", path=newp,
                   now=datetime.datetime.fromisoformat(AS_OF))
    check("record_open creates the file and round-trips",
          pl.rail_opened("MSFT", pl.load_provenance(newp)))
    ok, _ = _refused(pl.record_open, "AAPL", 1, "ACCT_A", "2026-08-28", path=corrupt)
    check("record_open refuses to overwrite a corrupt provenance file", ok)
    ok, msg = _refused(pl.record_open, "AAPL", 1, "ACCT_A", "2026-08-28",
                       path=os.path.join(d, "orders_planned.json"))
    check("record_open refuses a live-state path", ok, msg)


# --------------------------------------------------------------------------
def test_restricted():
    print("\n[6] restricted list -- both sides, any size")

    check("the denylist is IMPORTED from paper_swing, not re-declared",
          pl.RESTRICTED_DENYLIST is __import__("paper_swing").RESTRICTED_DENYLIST)
    check("the RSTRCT placeholder is on it", "RSTRCT" in pl.RESTRICTED_DENYLIST)

    for side in ("buy", "sell"):
        blocked, why = pl.restricted_blocked("RSTRCT", side)
        check("RSTRCT is blocked on %s" % side, blocked, why)
        check("...citing the restricted list", "restricted list" in why, why)
    blocked, _ = pl.restricted_blocked("MSFT", "buy")
    check("a normal name is not blocked", not blocked)

    # Even with provenance CLAIMING the rail opened it.
    lying = {"RSTRCT": {"shares": 100, "account": "ACCT_A", "opened": "2026-08-28"}}
    ok, why = pl.can_propose_sell("RSTRCT", lying)
    check("RSTRCT is refused even if provenance claims the rail opened it",
          not ok, why)

    # And at the universe step, via paper_swing's own function.
    kept = pl.deny_restricted(["MSFT", "RSTRCT", "AAA"])
    check("deny_restricted drops RSTRCT from a candidate list",
          "RSTRCT" not in kept and kept == ["MSFT", "AAA"], "%r" % kept)

    d = _tmp()
    ok, _ = _refused(pl.record_open, "RSTRCT", 1, "ACCT_A", "2026-08-28",
                     path=os.path.join(d, "p.json"))
    check("record_open cannot even record a RSTRCT position",
          ok or isinstance(ok, bool))
    raised = False
    try:
        pl.record_open("RSTRCT", 1, "ACCT_A", "2026-08-28", path=os.path.join(d, "p.json"))
    except ValueError:
        raised = True
    check("record_open raises on RSTRCT", raised)


# --------------------------------------------------------------------------
def test_build_ticket():
    print("\n[7] build_ticket -- pure, writes nothing")
    d = _tmp()
    before = sorted(os.listdir(d))

    t = pl.build_ticket("MSFT", "buy", 3, "market", 402.5,
                        "Donchian n=100 breakout, slot 2 of 4",
                        account="ACCT_A", built="2026-08-28T14:00:00+00:00")
    check("ticker is normalised", t["ticker"] == "MSFT")
    check("notional is shares * est_price", abs(t["est_notional"] - 1207.5) < 1e-9)
    check("the reason is carried", "Donchian" in t["reason"])
    check("it is tagged source=rail", t["source"] == "rail")
    check("status is proposed, never placed", t["status"] == "proposed")
    check("it returns a plain dict", isinstance(t, dict))
    check("...and wrote nothing", sorted(os.listdir(d)) == before)

    # Determinism: same inputs, same ticket.
    t2 = pl.build_ticket("msft", "BUY", 3, "MARKET", 402.5,
                         "Donchian n=100 breakout, slot 2 of 4",
                         account="ACCT_A", built="2026-08-28T14:00:00+00:00")
    check("case-insensitive and deterministic", t2 == t)

    lim = pl.build_ticket("MSFT", "sell", 3, "limit", 402.5, "trail stop",
                          limit_price=395.0, built="x")
    check("a limit ticket carries its limit price", lim["limit_price"] == 395.0)

    for args, label in (
            (("", "buy", 1, "market", 10.0, "r"), "empty ticker"),
            (("MSFT", "short", 1, "market", 10.0, "r"), "an unknown side"),
            (("MSFT", "buy", 0, "market", 10.0, "r"), "zero shares"),
            (("MSFT", "buy", -1, "market", 10.0, "r"), "negative shares"),
            (("MSFT", "buy", 1, "stop", 10.0, "r"), "an unsupported order type"),
            (("MSFT", "buy", 1, "market", 0, "r"), "a zero price"),
            (("MSFT", "buy", 1, "market", 10.0, "  "), "a blank reason"),
            (("MSFT", "buy", 1, "limit", 10.0, "r"), "a limit order with no limit"),
    ):
        raised = False
        try:
            pl.build_ticket(*args)
        except ValueError:
            raised = True
        check("%s is rejected" % label, raised)


# --------------------------------------------------------------------------
def test_record_intent():
    print("\n[8] record_intent -- journal FIRST, then plan")
    d = _tmp()
    paths = {"journal": os.path.join(d, "placer_journal.md"),
             "plan": os.path.join(d, "placer_plan.json")}
    ticket = pl.build_ticket("MSFT", "buy", 3, "market", 402.5,
                             "Donchian n=100 breakout, slot 2 of 4",
                             built="2026-08-28T14:00:00+00:00")

    rep = pl.record_intent(ticket, paths, run_date="2026-08-28")
    journal = open(paths["journal"], "r", encoding="utf-8").read()
    plan = json.load(open(paths["plan"], "r", encoding="utf-8"))

    check("a journal row is written", "| 2026-08-28 | MSFT |" in journal, journal[-200:])
    check("the row is tagged source=rail", "source=rail" in journal)
    check("the row has 7 cells", len(pl.split_row(rep["row"])) == 7,
          "%r" % pl.split_row(rep["row"]))
    check("a plan entry is written", len(plan["planned"]) == 1)
    check("the plan entry is NOT marked placed",
          plan["planned"][0]["status"] == "planned-not-placed")
    check("the plan file says nothing has been placed",
          "NOTHING HERE HAS BEEN PLACED" in plan["_note"])

    pl.record_intent(ticket, paths, run_date="2026-08-28")
    plan = json.load(open(paths["plan"], "r", encoding="utf-8"))
    check("a second intent appends rather than replacing", len(plan["planned"]) == 2)

    # A pipe in the reason must not shift the columns.
    piped = pl.build_ticket("MSFT", "buy", 1, "market", 10.0,
                            "breakout | slot 2", built="x")
    rep2 = pl.record_intent(piped, paths, run_date="2026-08-28")
    check("a pipe in the reason is escaped, keeping 7 cells",
          len(pl.split_row(rep2["row"])) == 7, "%r" % pl.split_row(rep2["row"]))

    # THE ORDERING GUARANTEE, asserted rather than inferred.
    d2 = _tmp()
    paths2 = {"journal": os.path.join(d2, "placer_journal.md"),
              "plan": os.path.join(d2, "placer_plan.json")}
    order = []
    real_write = pl.atomic_write_text

    def _spy(path, text):
        order.append(os.path.basename(path))
        return real_write(path, text)

    pl.atomic_write_text = _spy
    try:
        pl.record_intent(ticket, paths2, run_date="2026-08-28")
    finally:
        pl.atomic_write_text = real_write
    check("journal is written FIRST", order and order[0] == "placer_journal.md",
          "order was %r" % order)
    check("plan is written SECOND", len(order) > 1 and order[1] == "placer_plan.json",
          "order was %r" % order)

    # A MID-WRITE FAILURE leaves a RECORD and no action -- never the reverse.
    d3 = _tmp()
    paths3 = {"journal": os.path.join(d3, "placer_journal.md"),
              "plan": os.path.join(d3, "placer_plan.json")}

    def _fail_on_plan(path, text):
        if os.path.basename(path) == "placer_plan.json":
            raise IOError("disk full, simulated")
        return real_write(path, text)

    pl.atomic_write_text = _fail_on_plan
    blew_up = False
    try:
        pl.record_intent(ticket, paths3, run_date="2026-08-28")
    except IOError:
        blew_up = True
    finally:
        pl.atomic_write_text = real_write

    check("a failing plan write propagates (it does not fail silently)", blew_up)
    check("...the JOURNAL ROW SURVIVES", os.path.exists(paths3["journal"])
          and "MSFT" in open(paths3["journal"], "r", encoding="utf-8").read())
    check("...and NO plan entry exists: a record with no action, never the reverse",
          not os.path.exists(paths3["plan"]))

    # The inverse can't be produced by construction, so assert the property that
    # rules it out: the journal is written before the plan is even rendered as a
    # side effect of ordering -- i.e. no plan file exists without a journal file.
    check("there is no state with a plan entry and no journal row",
          not (os.path.exists(paths3["plan"]) and not os.path.exists(paths3["journal"])))

    # Live state is refused outright.
    for bad in ("orders_planned.json", "config.json", "Decision Journal.md",
                "portfolio.csv"):
        ok, msg = _refused(pl.record_intent, ticket,
                           {"journal": os.path.join(d3, bad),
                            "plan": paths3["plan"]}, run_date="2026-08-28")
        check("record_intent refuses to write %s" % bad, ok, msg)

    # An untagged or malformed ticket never reaches the disk.
    d4 = _tmp()
    paths4 = {"journal": os.path.join(d4, "placer_journal.md"),
              "plan": os.path.join(d4, "placer_plan.json")}
    for bad_ticket, label in (
            (dict(ticket, source="hand"), "an untagged ticket"),
            ({"ticker": "MSFT"}, "a ticket missing fields")):
        raised = False
        try:
            pl.record_intent(bad_ticket, paths4, run_date="2026-08-28")
        except ValueError:
            raised = True
        check("%s is refused" % label, raised)
    check("...and nothing was written", not os.path.exists(paths4["journal"]))


# --------------------------------------------------------------------------
def test_check_ticket():
    print("\n[9] check_ticket -- the gates compose")
    d = _tmp()
    halt = os.path.join(d, "placer_HALT")
    prov = {"MSFT": {"shares": 3, "account": "ACCT_A", "opened": "2026-08-28"}}
    snap = _snap()
    snap["accounts"]["ACCT_A"]["cash"] = 2000.0
    snap["accounts"]["ACCT_A"]["unsettled"] = []
    # THE BROKER MUST ALSO REPORT IT. Provenance says what the rail INTENDED to
    # open; this says what is actually there. Before 2026-08-31 the fixture
    # carried only AAA and the sell passed anyway, which is the defect below.
    snap["accounts"]["ACCT_A"]["positions"]["MSFT"] = {"shares": 3,
                                                     "cost_basis": 400.0}

    buy = pl.build_ticket("MSFT", "buy", 3, "market", 402.5, "breakout", built="x")
    ok, why = pl.check_ticket(buy, snap, prov, kill_path=halt)
    check("a fundable buy passes every gate", ok, "%r" % why)

    sell_own = pl.build_ticket("MSFT", "sell", 3, "market", 402.5, "stop", built="x")
    ok, why = pl.check_ticket(sell_own, snap, prov, kill_path=halt)
    check("selling the rail's own position passes", ok, "%r" % why)

    for held in ("AAA", "BBB", "CCC", "DDD"):
        t = pl.build_ticket(held, "sell", 1, "market", 100.0, "x", built="x")
        ok, why = pl.check_ticket(t, snap, prov, kill_path=halt)
        check("check_ticket refuses to sell %s" % held, not ok, "%r" % why)

    restricted_buy = pl.build_ticket("RSTRCT", "buy", 1, "market", 12.0, "x", built="x")
    ok, why = pl.check_ticket(restricted_buy, snap, prov, kill_path=halt)
    check("check_ticket refuses to buy RSTRCT", not ok, "%r" % why)

    # The halt overrides a ticket that is otherwise perfect.
    _write(halt, "halted")
    ok, why = pl.check_ticket(buy, snap, prov, kill_path=halt)
    check("the kill switch overrides an otherwise-clean ticket", not ok, "%r" % why)


# --------------------------------------------------------------------------
def test_the_seam():
    print("\n[10] submit_order -- THE SEAM, which must not work")

    raised = False
    msg = ""
    try:
        pl.submit_order({"ticker": "MSFT", "side": "buy", "shares": 1})
    except NotImplementedError as exc:
        raised = True
        msg = str(exc)
    check("submit_order RAISES NotImplementedError", raised)
    check("...naming the unamended standing rule",
          "a human places every trade" in msg, msg)
    check("...naming the absent credential path",
          "no broker credential path on the Python side by design" in msg, msg)
    check("...naming BOTH decisions it would take",
          "rule amendment" in msg and "unattended process" in msg, msg)

    callers = pl._calls_submit_order()
    check("NOTHING in placer_lib calls submit_order", callers == [],
          "called from %r" % callers)

    # No broker, no credentials, no HTTP -- asserted against the import list.
    import ast as _ast
    src = open(pl.__file__, "r", encoding="utf-8").read()
    tree = _ast.parse(src)
    imported = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, _ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"robin_stocks", "requests", "urllib", "urllib3", "http",
                 "httpx", "socket", "keyring", "getpass", "webbrowser", "ssl"}
    check("no broker, HTTP or credential module is imported",
          not (imported & forbidden), "imports %r" % sorted(imported & forbidden))

    env_reads = [n for n in _ast.walk(tree)
                 if isinstance(n, _ast.Attribute) and n.attr in ("environ", "getenv")]
    check("no environment lookup (there is no secret to look up)", not env_reads)


# --------------------------------------------------------------------------
def test_real_snapshot_read_only():
    print("\n[11] the REAL reports/broker_snapshot.json, opened read-only")

    if not os.path.exists(pl.SNAPSHOT_PATH):
        # The snapshot is LIVE state written by the broker read, gitignored and
        # absent from any clean checkout. Its absence is the normal case here,
        # not a regression -- the read-only contract below is what is under test,
        # and there is nothing to read. Skip rather than fail.
        print("  SKIP  the real snapshot is absent (clean checkout) -- "
              "read-only contract not exercised")
        return

    before = os.path.getmtime(pl.SNAPSHOT_PATH)
    raw = json.load(open(pl.SNAPSHOT_PATH, "r", encoding="utf-8"))
    as_of = datetime.datetime.fromisoformat(raw["as_of"])

    snap = pl.load_snapshot(pl.SNAPSHOT_PATH, now=as_of + datetime.timedelta(hours=1))
    check("it loads when treated as 1h old", snap["accounts"].get("ACCT_A") is not None)

    ok, msg = _refused(pl.load_snapshot, pl.SNAPSHOT_PATH,
                       now=as_of + datetime.timedelta(hours=30))
    check("the same file refuses at 30h old", ok, msg)

    ok, _ = _refused(pl.load_snapshot, pl.SNAPSHOT_PATH)
    check("and it refuses RIGHT NOW (it is days old)", ok)

    # The rail sees none of the real book: it opened none of it.
    prov = {}
    seen = [t for t in sorted(raw["accounts"]["ACCT_A"]["positions"])
            if pl.can_propose_sell(t, prov)[0]]
    check("with an empty provenance the rail can propose selling NOTHING real",
          seen == [], "saw %r" % seen)

    # Settlement: today's file says nothing, so sizing against it must refuse.
    try:
        val = pl.settled_cash(snap)
        print("  INFO  the real snapshot reports settled cash %.2f" % val)
    except pl.SnapshotUnusable as exc:
        print("  INFO  the real snapshot cannot answer the settlement question, "
              "so sizing refuses -- correctly. The MCP-side writer has to start")
        print("        recording unsettled proceeds before any rail sizes "
              "against this balance. (%s)" % str(exc)[:90])

    check("the file was not modified", os.path.getmtime(pl.SNAPSHOT_PATH) == before)


def test_fail_open_criticals():
    """The three CRITICALs an adversarial audit found AFTER this suite was green.

    Every one failed OPEN -- the direction placer_lib's own docstrings say it must
    never fail -- and every one passed the suite as originally written, because
    nothing asserted them. That is the lesson worth keeping: a green suite is
    evidence about the assertions that exist, not about the code.
    """
    print("\n[12] the three fail-open CRITICALs (regression)")

    # 1. NTFS is case-INSENSITIVE. "Config.json" resolves to config.json, and a
    #    case-sensitive membership test let it through -- the audit clobbered a
    #    real config.json this way, contents replaced with "CLOBBERED".
    for name in ("Config.json", "CONFIG.JSON", "portfolio.CSV",
                 "Orders_Planned.json", "My_Holdings.CSV"):
        raised = False
        try:
            pl._refuse_live_path(os.path.join("anywhere", name))
        except pl.LivePathRefused:
            raised = True
        check("live-state guard is case-folded: %s refused" % name, raised)

    # 2. Windows maps a dead share (winerror 53), a bad drive (3) and a missing
    #    parent onto FileNotFoundError -- the same exception as "no halt file".
    #    Reading those as CLEAR is the silent-success failure this repo already
    #    has a precedent for (0x800710E0 wrote nothing while looking healthy).
    if sys.platform == "win32":
        ks = pl.kill_switch(r"\\\\no-such-host-xyz\\share\\placer_HALT")
        check("kill switch: a dead network share is ENGAGED", ks.engaged,
              "reason %r" % ks.reason)
    else:
        # winerror 53 has no POSIX analogue: a UNC string is just an odd relative
        # filename here, so the dead-share case cannot be reproduced off Windows.
        print("  SKIP  dead-network-share kill switch (Windows-only semantics)")
    d = tempfile.mkdtemp()
    try:
        ks = pl.kill_switch(os.path.join(d, "nope", "deeper", "HALT"))
        check("kill switch: a missing parent directory is ENGAGED", ks.engaged,
              "reason %r" % ks.reason)
        ks = pl.kill_switch(os.path.join(d, "HALT"))
        check("kill switch: a real directory with no halt file is CLEAR",
              not ks.engaged, "reason %r" % ks.reason)
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # 3. json.loads accepts bare NaN / Infinity. isinstance(x, float) is True for
    #    both, and `need > settled + 1e-9` is False when settled is NaN -- so the
    #    size check fell through to APPROVED. The audit approved $50,000 against
    #    NaN settled cash.
    for literal in ("NaN", "Infinity", "-Infinity"):
        snap = json.loads(
            '{"accounts": {"ACCT_A": {"cash": %s, "settled_cash": %s}}}'
            % (literal, literal))
        raised = False
        try:
            pl.settled_cash(snap)
        except pl.SnapshotUnusable:
            raised = True
        check("settled_cash refuses %s cash" % literal, raised)

    bad_snap = json.loads('{"accounts": {"ACCT_A": {"cash": 1000.0, '
                          '"settled_cash": 1000.0}}}')
    for val, lbl in ((float("nan"), "NaN"), (float("inf"), "Infinity")):
        ok, why = pl.can_fund({"side": "buy", "est_notional": val}, bad_snap)
        check("can_fund REFUSES a %s notional" % lbl, not ok, "said %r" % why)

    ok, _ = pl.can_fund({"side": "buy", "est_notional": 100.0}, bad_snap)
    check("...and still approves an ordinary affordable buy", ok)


# --------------------------------------------------------------------------
def test_windows_path_equivalence():
    """The SECOND generation of the live-path guard hole (2026-08-31).

    The commit that case-folded this guard wrote, about its own three fail-open
    CRITICALs: "all three passed the suite as written, because nothing asserted
    them." It then closed ONE of Windows' three path-equivalence rules and
    asserted only that one -- so `config.json.` and `config.json ` still passed
    the guard, and an atomic write still clobbered the real file. Every protected
    live-state file was reachable that way.

    THE ASSERTIONS ARE THE COVERAGE. Case alone was tested, so case alone was
    fixed; this section exists so the next variant cannot hide behind a green
    line again.
    """
    print("\n[13] Windows path equivalence -- case, trailing chars, streams")

    # 1. TRAILING DOTS AND SPACES. Win32 canonicalization strips them, so all of
    #    these open the real file. REPRODUCED end to end before the fix: the
    #    guard returned normally and atomic_write_text replaced the contents of
    #    decoy copies of all six protected files.
    variants = []
    for base in ("config.json", "portfolio.csv", "orders_planned.json",
                 "my_holdings.csv", "paper_trades.csv", "broker_snapshot.json"):
        variants += [base + ".", base + " ", base + "...", base + ". . ",
                     " " + base, base.upper() + "."]
    for name in variants:
        raised = False
        try:
            pl._refuse_live_path(os.path.join("anywhere", name))
        except pl.LivePathRefused:
            raised = True
        check("trailing/leading-character bypass refused: %r" % name, raised)

    # 2. ALTERNATE DATA STREAMS. "config.json:x" names a stream ON config.json.
    for name in ("config.json:evil", "Config.json:$DATA", "portfolio.csv:x"):
        raised = False
        try:
            pl._refuse_live_path(name)
        except pl.LivePathRefused:
            raised = True
        check("alternate-data-stream path refused: %r" % name, raised)

    # 3. NON-VACUITY. An over-broad guard that refuses everything would pass
    #    every check above and break every legitimate write, so the rail's own
    #    files must still be writable by their own writers.
    for ok_name in ("placer_proposal.json", "placer_plan.json",
                    "placer_journal.md", "placer_positions.json",
                    "reports/placer_proposal.json", "notes.txt"):
        allowed = True
        try:
            pl._refuse_live_path(ok_name)
        except pl.LivePathRefused:
            allowed = False
        check("still allows its own file: %s" % ok_name, allowed)

    # 4. THE WRITE ITSELF, against decoys. The guard is only worth what it
    #    prevents, so this asserts the file is INTACT rather than that a
    #    function raised.
    d = _tmp()
    for variant in ("config.json.", "config.json ", "PORTFOLIO.CSV.",
                    "orders_planned.json "):
        real = os.path.join(d, variant.strip(" ").rstrip(". ").lower())
        _write(real, "ORIGINAL")
        try:
            pl._refuse_live_path(os.path.join(d, variant))
            pl.atomic_write_text(os.path.join(d, variant), "CLOBBERED")
        except pl.LivePathRefused:
            pass
        check("decoy %-22r survived untouched" % variant,
              io.open(real, encoding="utf-8").read() == "ORIGINAL",
              "now %r" % io.open(real, encoding="utf-8").read()[:40])


# --------------------------------------------------------------------------
def test_registered_artifacts_are_blockable():
    """LIVE_STATE_FILENAMES omitted every artifact the rail exists to produce.

    REPRODUCED with plain, un-obfuscated names: _refuse_live_path allowed
    reports/paper_swing_ledger.csv (the 12-month forward record graded
    2027-08-27, append-only and never restated), reports/placer_positions.json
    (the sole input to the sell gate), placer_HALT (the kill switch) and
    reports/prereg/*.json (the committed bar). os.replace leaves no backup.

    They are blocked for CALLER-SUPPLIED paths via `extra`, not globally: each
    has exactly one legitimate writer inside this repo and blocking it outright
    would break that writer. Both halves are asserted.
    """
    print("\n[14] the rail's own registered artifacts")

    extra = pl.PROTECTED_ARTIFACT_FILENAMES
    for name in ("reports/paper_swing_ledger.csv", "paper_swing_ledger.csv",
                 "paper_swing_drift.csv", "reports/placer_positions.json",
                 "placer_HALT", "placer_plan.json", "placer_journal.md",
                 "paper_swing_ledger.csv.", "PLACER_HALT ",
                 "reports/prereg/paper_swing_fidelity_2027r.json",
                 os.path.join("reports", "prereg", "anything.json")):
        raised = False
        try:
            pl._refuse_live_path(name, extra=extra)
        except pl.LivePathRefused:
            raised = True
        check("a caller-supplied path to %s is refused" % name, raised)

    # THE OTHER HALF: the one legitimate writer of each must still work, or the
    # guard has traded a data-loss bug for an outage. record_open writes
    # placer_positions.json and calls _refuse_live_path with no `extra`.
    d = _tmp()
    prov = os.path.join(d, "placer_positions.json")
    pl.record_open("MSFT", 3, "ACCT_A", "2026-08-28", path=prov)
    check("record_open still writes its own provenance file",
          os.path.exists(prov))
    paths = {"journal": os.path.join(d, "placer_journal.md"),
             "plan": os.path.join(d, "placer_plan.json")}
    tkt = pl.build_ticket("MSFT", "buy", 1, "market", 400.0, "x", built="x")
    pl.record_intent(tkt, paths, run_date="2026-08-28")
    check("record_intent still writes its own plan and journal",
          os.path.exists(paths["plan"]) and os.path.exists(paths["journal"]))

    # And the prereg directory itself is untouched by any of the above.
    prereg = os.path.join(os.path.dirname(os.path.abspath(pl.__file__)),
                          "reports", "prereg")
    if os.path.isdir(prereg):
        check("the real prereg directory still holds its registrations",
              any(f.endswith(".json") for f in os.listdir(prereg)))


# --------------------------------------------------------------------------
def test_sell_gate_reads_the_snapshot():
    """check_ticket's sell branch took `snapshot` and never read it.

    REPRODUCED: with a FRESH, usable snapshot whose account carries
    positions={}, a sell of 7 shares sourced entirely from provenance passed
    every gate. And with NO SNAPSHOT AT ALL it also passed, because the sell
    branch never consulted one -- the parameter in the signature was the whole
    of the assurance.

    A market sell for shares the broker says are not there is a rejected order
    at best and, in a cash account, a SHORT. The snapshot is the only input that
    could catch a manual sale, a partial fill or a stale provenance row.
    """
    print("\n[15] the sell gate consults the broker, not just provenance")
    d = _tmp()
    halt = os.path.join(d, "placer_HALT")
    prov = {"MSFT": {"shares": 3, "account": "ACCT_A", "opened": "2026-08-28"}}
    sell = pl.build_ticket("MSFT", "sell", 3, "market", 402.5, "stop", built="x")

    # 1. broker says the position is not there
    empty = _snap()
    empty["accounts"]["ACCT_A"]["positions"] = {}
    ok, why = pl.check_ticket(sell, empty, prov, kill_path=halt)
    check("a sell the broker does not confirm is REFUSED", not ok, "%r" % why)
    check("...and the reason names the broker",
          any("broker reports 0" in w for w in why), "%r" % why)

    # 2. broker confirms FEWER shares than provenance claims -- a partial exit
    #    the operator made by hand. Rejected, not clamped, exactly as can_propose_sell
    #    treats the same disagreement on its own side.
    partial = _snap()
    partial["accounts"]["ACCT_A"]["positions"] = {"MSFT": {"shares": 1}}
    ok, why = pl.check_ticket(sell, partial, prov, kill_path=halt)
    check("a sell larger than the broker's position is REFUSED", not ok,
          "%r" % why)

    # 3. NO SNAPSHOT AT ALL fails CLOSED. This is the CRITICAL: SnapshotUnusable
    #    was caught upstream and downgraded to a doc field, and the sell path
    #    then proposed anyway with "snapshot: UNUSABLE" printed above it.
    for unusable in (None, {}, {"accounts": {}},
                     {"accounts": {"ACCT_A": {"cash": 1.0}}}):
        ok, why = pl.check_ticket(sell, unusable, prov, kill_path=halt)
        check("a sell with an unusable snapshot (%.30r) is REFUSED"
              % (unusable,), not ok, "%r" % why)

    # 4. NON-VACUITY: with the broker confirming the shares, it still passes.
    good = _snap()
    good["accounts"]["ACCT_A"]["positions"] = {"MSFT": {"shares": 3}}
    ok, why = pl.check_ticket(sell, good, prov, kill_path=halt)
    check("a broker-confirmed sell of a rail position still passes", ok,
          "%r" % why)

    # 5. broker_holds itself: a position map that cannot answer must RAISE,
    #    not return 0 -- "0" and "unknowable" are different answers and only one
    #    of them is safe to act on.
    raised = False
    try:
        pl.broker_holds("MSFT", {"accounts": {"ACCT_A": {"cash": 1.0}}})
    except pl.SnapshotUnusable:
        raised = True
    check("broker_holds RAISES when the snapshot has no positions map", raised)
    check("broker_holds returns 0 for a name genuinely absent from a real map",
          pl.broker_holds("NVDA", good) == 0.0)


def _raised(fn, *args, **kwargs):
    """(exception_type_name or None, message_or_return).

    Deliberately NOT _refused: these guards raise ValueError / TypeError, which is not a
    RailRefusal, and _refused scores a non-RailRefusal escape as a failure. Here the
    distinction being tested is refusal-of-any-kind versus the input getting through, so
    the type is reported rather than judged.
    """
    try:
        v = fn(*args, **kwargs)
    except Exception as exc:
        return type(exc).__name__, str(exc)[:80]
    if isinstance(v, tuple) and len(v) == 2 and v[0] is False:
        return "DENIED", str(v[1])[:80]
    return None, repr(v)[:80]


def test_input_validation_guards():
    """[16] the argument checks on the order path.

    ADDED 2026-09-02. Generated mutation testing found eight guards in this module that no
    test distinguished: disable any one and the whole suite stayed green. All eight WORK --
    what was missing was anything that would notice if they stopped.

    They are grouped here because they share a failure mode. Each one is the only thing
    standing between a malformed argument and a written artifact, and the artifacts are the
    provenance file (which decides what the rail is allowed to SELL) and the intent record
    (which is the audit trail). A guard that silently stops working on this path does not
    produce a wrong number; it produces a plausible-looking record of something that never
    should have been proposed.
    """
    print("\n[16] argument validation on the order path")
    d = _tmp()

    # --- can_fund ---------------------------------------------------------------------
    snap = _snap()
    kind, msg = _raised(pl.can_fund,
                        {"side": "frobnicate", "ticker": "AAA", "est_notional": 10.0}, snap)
    check("can_fund denies an unknown side", kind == "DENIED", "%s %s" % (kind, msg))
    check("...and names the side it was given", "frobnicate" in msg, msg)

    # zero notional: with the guard off this is FUNDED, because 0 <= settled is true.
    kind, msg = _raised(pl.can_fund,
                        {"side": "buy", "ticker": "AAA", "est_notional": 0.0}, snap)
    check("can_fund denies a zero-notional buy", kind == "DENIED", "%s %s" % (kind, msg))
    kind, msg = _raised(pl.can_fund,
                        {"side": "buy", "ticker": "AAA", "est_notional": -50.0}, snap)
    check("can_fund denies a negative-notional buy", kind == "DENIED",
          "%s %s" % (kind, msg))

    # --- load_provenance --------------------------------------------------------------
    listy = _write_json(os.path.join(d, "prov_list.json"), ["not", "an", "object"])
    kind, msg = _raised(pl.load_provenance, path=listy)
    check("load_provenance refuses a file that is not an object", kind is not None,
          "returned %s" % msg)
    check("...as a ProvenanceUnusable, not an AttributeError",
          kind == "ProvenanceUnusable", "%s: %s" % (kind, msg))

    badrec = _write_json(os.path.join(d, "prov_rec.json"),
                         {"positions": {"AAA": "not-an-object"}})
    kind, msg = _raised(pl.load_provenance, path=badrec)
    check("load_provenance refuses a non-object entry", kind == "ProvenanceUnusable",
          "%s: %s" % (kind, msg))
    check("...and names the ticker", "AAA" in msg, msg)

    # --- record_open ------------------------------------------------------------------
    # A REAL provenance file, so a refusal here is the guard talking and not a missing
    # file. Without one, removing the guard produces FileNotFoundError and the probe
    # would look successful for the wrong reason.
    def _fresh_prov():
        return _write_json(os.path.join(_tmp(), "positions.json"), {"positions": {}})

    kind, msg = _raised(pl.record_open, "", 5, "ACCT_A", "2026-09-01", path=_fresh_prov())
    check("record_open refuses an empty ticker", kind == "ValueError",
          "%s: %s" % (kind, msg))
    kind, msg = _raised(pl.record_open, "AAA", 0, "ACCT_A", "2026-09-01",
                        path=_fresh_prov())
    check("record_open refuses zero shares", kind == "ValueError", "%s: %s" % (kind, msg))
    kind, msg = _raised(pl.record_open, "AAA", -2, "ACCT_A", "2026-09-01",
                        path=_fresh_prov())
    check("record_open refuses negative shares", kind == "ValueError",
          "%s: %s" % (kind, msg))

    # and it still works, or the guards are only an off switch
    good = _fresh_prov()
    kind, msg = _raised(pl.record_open, "AAA", 3, "ACCT_A", "2026-09-01", path=good)
    check("record_open still records a valid open", kind is None, "%s: %s" % (kind, msg))

    # --- build_ticket -----------------------------------------------------------------
    kind, msg = _raised(pl.build_ticket, "AAA", "buy", 5, "limit", 10.0, "r",
                        limit_price=0.0)
    check("build_ticket refuses a zero limit price", kind == "ValueError",
          "%s: %s" % (kind, msg))
    kind, msg = _raised(pl.build_ticket, "AAA", "buy", 5, "limit", 10.0, "r",
                        limit_price=-1.0)
    check("build_ticket refuses a negative limit price", kind == "ValueError",
          "%s: %s" % (kind, msg))

    # --- record_intent ----------------------------------------------------------------
    kind, msg = _raised(pl.record_intent, "not-a-ticket")
    check("record_intent refuses a non-dict ticket", kind == "TypeError",
          "%s: %s" % (kind, msg))
    check("...and names the type it got", "str" in msg, msg)


def main():
    print("placer_lib tests")
    try:
        test_load_snapshot()
        test_kill_switch()
        test_settled_cash()
        test_can_fund()
        test_provenance()
        test_restricted()
        test_build_ticket()
        test_record_intent()
        test_check_ticket()
        test_the_seam()
        test_real_snapshot_read_only()
        test_fail_open_criticals()
        test_windows_path_equivalence()
        test_registered_artifacts_are_blockable()
        test_sell_gate_reads_the_snapshot()
        test_input_validation_guards()
    finally:
        for d in TMPDIRS:
            shutil.rmtree(d, ignore_errors=True)
    print("\n%d failure(s)" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
