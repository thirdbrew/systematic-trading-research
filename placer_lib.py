#!/usr/bin/env python
"""placer_lib -- SCAFFOLDING for an order rail that CANNOT PLACE AN ORDER.

READ THIS BEFORE ADDING ANYTHING TO THIS FILE
---------------------------------------------
The project's standing rule still reads "a human places every trade." That rule
is UNAMENDED. Nothing in this module submits, cancels, routes or previews an order
at a broker, and `submit_order` -- the one function that names that job -- raises
NotImplementedError by construction. See its docstring for the two separate
decisions that would have to be made first.

There is also no way to submit from here even if the rule changed. Per
sync_portfolio.py's design, the broker read happens client-side through a
read-only broker MCP connector, which writes reports/broker_snapshot.json; the Python
side has no API client and no credential path AT ALL:

  broker --(MCP, read-only, client side)--> broker_snapshot.json
                                                       |
                                                 placer_lib (this file)
                                                       |
                              reports/placer_plan.json + reports/placer_journal.md

This module reads THE SNAPSHOT. It never talks to a broker, imports no HTTP
client, reads no environment variable for a secret and touches no keyring.

WHAT IT DOES DO
---------------
It is the set of refusals a placement rail would need before it could ever be
trusted with the last mile, each one written as a function with a test rather
than a sentence in a skill file. Five guards in the swing build could not fire;
prose guards are how that happens.

  load_snapshot     stale / missing / unparseable / wrong-account => REFUSE
  kill_switch       unreadable for any reason => ENGAGED (halt)
  settled_cash      T+1; unsettled proceeds are not spendable
  can_fund          a buy funded by today's sale proceeds => REFUSE
  provenance        the rail may only propose selling what the RAIL opened
  restricted list   both sides, any size (reuses paper_swing)
  build_ticket      a pure function that returns a dict and writes nothing
  record_intent     journal FIRST, then plan -- a record without an action
  submit_order      THE SEAM. Raises. Nothing here calls it.

EVERY REFUSAL IS FAIL-CLOSED AND LOUD. The documented failure mode in this repo
is silent success: an 08:00 scheduled task refused with 0x800710E0, wrote
nothing, and looked healthy from the outside for days. A guard that returns
"probably fine" on an IO error is that same defect wearing a different hat.

WRITES. Only reports/placer_* files, only through exit_lib.atomic_write_text
(temp file + os.replace, encoding="utf-8"). NEVER io.open(path, "w") on a real
file: it TRUNCATES BEFORE VALIDATING ITS ARGUMENTS and emptied a 1,531-line plan
file in this repo on 2026-08-25. `_refuse_live_path` additionally blocks the
live-state filenames outright, normalized for all three Windows path-equivalence
rules (case, trailing dots/spaces, alternate data streams) -- a casefold alone
left two of the three open, and the audit clobbered decoy copies of all six
protected files through the trailing-character one. Callers whose write path
comes from a COMMAND-LINE FLAG pass `extra=PROTECTED_ARTIFACT_FILENAMES` as
well, which additionally blocks the rail's own registered artifacts (the paper
ledger, the provenance file, the plan and journal, the halt file) and anything
under a `prereg/` directory.

Console output is ASCII only (cp1252 console).

Not wired into paper_swing.py. Library plus tests, deliberately.
"""

import ast
import datetime
import json
import math
import os

# The restricted list is IMPORTED, not copied. A second literal copy of it in
# this file is a divergence waiting for a reconstitution to expose it -- the
# same reason paper_swing carries the list at all even when no restricted name
# is in the S&P 500 or the 15-year union today.
from paper_swing import RESTRICTED_DENYLIST, deny_restricted  # noqa: F401  (re-exported)

# atomic_write_text and the journal-row helpers are exit_lib's. Do not reimplement
# the pipe escaping or the row format here: daily_brief.journal_reviews_due parses
# those rows with a naive str.split("|") and drops anything that is not exactly
# 7 cells, so a second escaping implementation fails silently and invisibly.
from exit_lib import atomic_write_text, escape_cell, journal_row, split_row  # noqa: F401
# The write-path guard's NAMES and NORMALIZATION are exit_lib's, for the same
# reason: a second copy of "config.json" or of the trailing-dot rule in this
# file is the divergence that reopens the hole. See exit_lib.path_write_names.
import exit_lib as _exit_lib


HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")

SNAPSHOT_PATH = os.path.join(REPORTS, "broker_snapshot.json")
KILL_SWITCH_PATH = os.path.join(REPORTS, "placer_HALT")
POSITIONS_PATH = os.path.join(REPORTS, "placer_positions.json")
PLAN_PATH = os.path.join(REPORTS, "placer_plan.json")
JOURNAL_PATH = os.path.join(REPORTS, "placer_journal.md")

# The account the rail is scoped to. Hard-coded rather than discovered: a rail
# that quietly follows whatever account appears first in the snapshot would have
# started sizing against a SIBLING account's balance the day a pull reordered
# its keys. Labels are opaque here on purpose -- no real account identifier ever
# enters this repository.
ACCOUNT = "ACCT_A"

# Older than this and the cash figure is not "current" in any sense that can
# size an order. sync_portfolio tolerates 36h because a stale BOOK is still a
# book; sizing is stricter because the number is spent, not just displayed.
MAX_SNAPSHOT_AGE = datetime.timedelta(hours=24)

# A stamp in the future defeats the age check entirely, so it is refused past a
# small clock-skew allowance rather than treated as maximally fresh.
MAX_FUTURE_SKEW = datetime.timedelta(minutes=5)

ORDER_TYPES = ("market", "limit")
SIDES = ("buy", "sell")

# Files this module must never write. The rail is scaffolding; the live book is
# owned by sync_portfolio, the exit gate and the human operator. Lifting this guard is part
# of the same deliberate amendment as implementing submit_order, not a separate
# convenience edit.
#
# IMPORTED, not restated. exit_lib owns atomic_write_text and therefore owns the
# list of things it must not be pointed at.
LIVE_STATE_FILENAMES = _exit_lib.LIVE_STATE_FILENAMES

# Registered / rail-owned artifacts. NOT part of the default block, because the
# one legitimate writer of each is in this repo and has to be able to write it:
# record_open writes placer_positions.json, record_intent writes placer_plan.json
# and placer_journal.md, paper_swing writes the ledger. They are blocked for
# CALLER-SUPPLIED paths -- a --proposal or --ledger flag -- by passing this set
# as `extra`, which is the only way a general write path can reach them.
PROTECTED_ARTIFACT_FILENAMES = _exit_lib.PROTECTED_ARTIFACT_FILENAMES


# --------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------

class RailRefusal(Exception):
    """Base: the rail declines to produce a proposal. Never caught internally."""


class SnapshotUnusable(RailRefusal):
    """The snapshot cannot be trusted to size an order. Sizing against stale or
    guessed cash is how an account overdraws or trips a Good Faith Violation."""


class KillSwitchEngaged(RailRefusal):
    """The halt file is present -- or could not be read, which counts the same."""


class ProvenanceUnusable(RailRefusal):
    """reports/placer_positions.json is missing or corrupt. The rail then
    proposes NOTHING. The opposite default -- treating an unreadable provenance
    file as an empty one, or as permission -- is the difference between a rail
    that goes quiet and a rail that proposes selling a long-held core position."""


class LivePathRefused(RailRefusal):
    """A write was aimed at live state. Refused before the file is opened."""


def _is_finite_number(x):
    """True only for a real, finite number. NOT true for NaN, +/-Infinity or bool.

    isinstance(x, float) is True for float("nan") and float("inf"), and
    json.loads accepts bare NaN / Infinity literals, so a snapshot can carry
    either without any parse error. NaN then defeats every comparison it touches
    -- `need > settled + 1e-9` is False when settled is NaN -- so a size check
    written the obvious way APPROVES instead of refusing. The audit reproduced
    exactly that: a $50,000 buy approved against NaN settled cash.
    """
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _refuse_live_path(path, extra=()):
    """Raise unless `path` is safe to write. Returns `path` when it is.

    Checked on the BASENAME, so it holds for a caller passing an absolute path,
    a relative one, or a path assembled somewhere else entirely.

    THE NORMALIZATION IS exit_lib.path_write_names AND IT IS NOT COSMETIC. This
    runs on Windows, which has THREE separate path-equivalence rules, and this
    guard has now been holed by two of them:

      case      "Config.json" resolves to config.json. A case-SENSITIVE
                membership test let it through and an atomic write clobbered the
                real file -- reproduced by the audit, contents replaced with
                "CLOBBERED". Closed by casefolding.
      trailing  Win32 canonicalization strips trailing dots and spaces, so
                "config.json." and "config.json " ALSO open config.json. The
                casefold-only version let both through, and the audit clobbered
                decoy copies of ALL SIX protected live-state files that way.
                Closed 2026-08-31 by normalizing before the lookup.

    The lesson is the one the fix commit for the first hole wrote about itself
    and then did not apply: a green suite is evidence about the assertions that
    exist. `case` was asserted, `trailing` was not, so `trailing` shipped.

    `extra` blocks ADDITIONAL names for this call only. It exists because the
    rail's own registered artifacts -- the ledger, the provenance file, the
    plan and journal -- each have exactly one legitimate writer inside this
    repo, and blocking them globally would break that writer. A path handed in
    from a command-line flag is never that writer, so those callers pass
    PROTECTED_ARTIFACT_FILENAMES and hand back their own file as the exception.
    """
    reason = _exit_lib.check_write_path(
        path,
        blocked_names=set(LIVE_STATE_FILENAMES) | {str(n) for n in extra},
        blocked_dirs=_exit_lib.PROTECTED_DIRNAMES)
    if reason is not None:
        raise LivePathRefused(
            "placer_lib must not write protected state -- %s The rail writes "
            "only reports/placer_* files." % reason)
    return path


# --------------------------------------------------------------------------
# 1. the snapshot
# --------------------------------------------------------------------------

def _parse_ts(raw):
    """Parse an ISO-8601 stamp into an aware datetime, or raise SnapshotUnusable.

    A NAIVE stamp is read as local time -- that is what sync_portfolio's own
    documented example writes ("2026-07-29T13:40:00") and what the machine that
    wrote it meant. A MISSING stamp is refused: there is no default age that is
    honest, and assuming "now" would make every stale snapshot look fresh.
    """
    if raw is None or not str(raw).strip():
        raise SnapshotUnusable(
            "snapshot has no as_of timestamp -- refusing rather than assuming "
            "one. An assumed timestamp makes a stale snapshot look fresh.")
    try:
        ts = datetime.datetime.fromisoformat(str(raw).strip())
    except (TypeError, ValueError):
        raise SnapshotUnusable("snapshot as_of is not ISO-8601: %r" % (raw,))
    if ts.tzinfo is None:
        ts = ts.astimezone()          # naive == local, per the documented format
    return ts


def snapshot_age(snapshot, now=None):
    """Age of the snapshot as a timedelta. Negative means the stamp is ahead."""
    ts = _parse_ts((snapshot or {}).get("as_of"))
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.astimezone()
    return now - ts


def load_snapshot(path=SNAPSHOT_PATH, now=None, max_age=MAX_SNAPSHOT_AGE,
                  account=ACCOUNT):
    """Read the broker snapshot, or REFUSE. Returns the parsed dict.

    Every one of these refuses, loudly, with no proposal returned:
      - the file is missing or unreadable
      - the JSON does not parse, or is not an object
      - the snapshot has no `accounts` map, or no entry for `account`
      - the account entry carries no `cash` number
      - `as_of` is missing or unparseable  (never guess a default)
      - `as_of` is older than `max_age`    (default 24h)
      - `as_of` is in the future beyond MAX_FUTURE_SKEW

    The last one matters as much as staleness: a clock-skewed or hand-edited
    future stamp would otherwise pass the age check forever.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    except FileNotFoundError:
        raise SnapshotUnusable(
            "no broker snapshot at %s -- the rail cannot size an order without "
            "one and will not invent cash." % path)
    except OSError as exc:
        raise SnapshotUnusable("broker snapshot unreadable (%s): %s" % (exc, path))

    try:
        snap = json.loads(raw)
    except ValueError as exc:
        raise SnapshotUnusable("broker snapshot is not parseable JSON: %s" % exc)
    if not isinstance(snap, dict):
        raise SnapshotUnusable("broker snapshot is not a JSON object")

    accounts = snap.get("accounts")
    if not isinstance(accounts, dict):
        raise SnapshotUnusable("broker snapshot has no `accounts` map")
    acct = accounts.get(account)
    if not isinstance(acct, dict):
        raise SnapshotUnusable(
            "broker snapshot has no account %s -- a partial pull must refuse, "
            "not fall back to another account." % account)
    if not isinstance(acct.get("cash"), (int, float)) or isinstance(acct.get("cash"), bool):
        raise SnapshotUnusable(
            "account %s carries no numeric `cash` -- refusing to size against a "
            "missing balance." % account)

    age = snapshot_age(snap, now=now)
    if age > max_age:
        raise SnapshotUnusable(
            "broker snapshot is stale: %s old (limit %s). Sizing against stale "
            "cash overdraws the account or trips a Good Faith Violation."
            % (_fmt_age(age), _fmt_age(max_age)))
    if age < -MAX_FUTURE_SKEW:
        raise SnapshotUnusable(
            "broker snapshot as_of is %s in the FUTURE -- a stamp ahead of the "
            "clock would pass the staleness check forever." % _fmt_age(-age))
    return snap


def _fmt_age(delta):
    """ASCII-only duration, e.g. '31h12m'."""
    total = int(abs(delta).total_seconds())
    return "%dh%02dm" % (total // 3600, (total % 3600) // 60)


# --------------------------------------------------------------------------
# 2. the kill switch
# --------------------------------------------------------------------------

class KillSwitch(object):
    """Result of a kill-switch check. Truthy when the rail is HALTED."""

    __slots__ = ("engaged", "reason")

    def __init__(self, engaged, reason):
        self.engaged = bool(engaged)
        self.reason = reason

    def __bool__(self):
        return self.engaged

    def __repr__(self):
        return "KillSwitch(engaged=%r, reason=%r)" % (self.engaged, self.reason)


def kill_switch(path=KILL_SWITCH_PATH):
    """Is the rail halted? Presence of `path` HALTS it.

    FAIL CLOSED, AND NOTE WHICH CALL IS USED. os.path.exists SWALLOWS every
    OSError and returns False -- a permission error, a dead network share or a
    filesystem hiccup would report "no halt file, carry on", which is the exact
    silent-success shape that let an 08:00 task refuse with 0x800710E0, write
    nothing, and look healthy. os.stat is used instead: only FileNotFoundError
    (and NotADirectoryError, the same thing one level up) means "not there".
    ANY other exception counts as ENGAGED.

    A halt file that exists but cannot be read is still ENGAGED; its contents
    are a courtesy reason, not the signal.
    """
    # A plain FileNotFoundError means "no halt file", which is CLEAR. But Windows
    # maps a dead network share (winerror 53, ERROR_BAD_NETPATH), a bad drive
    # (winerror 3) and a missing parent directory onto the SAME exception -- so
    # the obvious except-FileNotFoundError read an unreachable path as "carry
    # on". That is the precise failure this function exists to prevent, and the
    # audit reproduced it against \\no-such-host-xyz\share.
    #
    # The distinction is the PARENT: a halt file is absent only if the directory
    # that would contain it is genuinely there and readable. If the parent cannot
    # be confirmed, the switch is ENGAGED.
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError) as exc:
        winerr = getattr(exc, "winerror", None)
        if winerr not in (None, 2):        # 2 == ERROR_FILE_NOT_FOUND
            return KillSwitch(True, "kill switch path UNREACHABLE (winerror %s: "
                                    "%s) -- treated as ENGAGED" % (winerr, exc))
        parent = os.path.dirname(os.path.abspath(str(path))) or "."
        if not os.path.isdir(parent):
            return KillSwitch(True, "kill switch parent %s is not a readable "
                                    "directory -- treated as ENGAGED" % parent)
        return KillSwitch(False, "no kill switch at %s" % path)
    except Exception as exc:               # deliberately broad -- see docstring
        return KillSwitch(True, "kill switch UNREADABLE (%s: %s) -- treated as "
                                "ENGAGED" % (type(exc).__name__, exc))

    try:
        with open(path, "r", encoding="utf-8") as fh:
            note = fh.read().strip()
    except Exception as exc:
        return KillSwitch(True, "kill switch present but unreadable (%s) -- "
                                "ENGAGED" % type(exc).__name__)
    return KillSwitch(True, "kill switch present at %s%s"
                            % (path, (": " + note.splitlines()[0]) if note else ""))


def require_clear(path=KILL_SWITCH_PATH):
    """Raise KillSwitchEngaged unless the rail is clear to run."""
    ks = kill_switch(path)
    if ks.engaged:
        raise KillSwitchEngaged(ks.reason)
    return ks


# --------------------------------------------------------------------------
# 3. settled cash (T+1)
# --------------------------------------------------------------------------

def settled_cash(snapshot, account=ACCOUNT):
    """Cash that may fund a buy TODAY. Raises SnapshotUnusable if unknowable.

    THIS IS A CASH ACCOUNT. Proceeds from a sale settle T+1: they show up in the
    balance immediately and cannot fund a same-day buy. Spending them anyway is
    a Good Faith Violation, which restricts the account for 90 days.

    The snapshot must SAY which cash is settled. Three accepted shapes:

        "settled_cash": 1000.00                       # explicit, wins outright
        "unsettled_funds": 0.0                       # scalar total, undated
        "unsettled": [{"amount": 500.0, "settles_on": "2026-08-27"}]

    An account carrying NONE of them is refused. A default of "assume it is all
    settled" would hide a missing input behind a number that looks
    authoritative, and in a cash account that number funds a Good Faith
    Violation.

    `unsettled_funds` ADDED 2026-09-01, and the gap it closes is worth naming.
    The MCP-side writer began emitting it on 2026-08-31, taken from
    get_accounts -- but this function only ever looked for `unsettled`, a
    different field of a different type, so the writer's number was not read.
    It went unnoticed because the writer also emits `settled_cash`, which wins
    before either is consulted. Nothing was mis-sized: the unread branch
    REFUSES, which is the safe direction. But the shape that would have run had
    `settled_cash` been dropped was the one that says "nothing here tells me
    about settlement", on a file that was in fact saying it.

    `unsettled_funds` carries no settle date, so every dollar of it is treated
    as unavailable today. That is the conservative reading and the only one
    available: an undated pending amount cannot be shown to have landed.

    If `unsettled_funds` and `unsettled` are both present they must AGREE --
    two statements about one quantity that disagree get refused, not
    reconciled. `settled_cash` is deliberately NOT cross-checked against
    either: it wins outright, as documented and as pinned by
    test_placer_lib [3], and changing that is a separate decision from reading
    a field that was already being written.
    """
    accounts = (snapshot or {}).get("accounts")
    if not isinstance(accounts, dict) or not isinstance(accounts.get(account), dict):
        raise SnapshotUnusable("snapshot has no account %s" % account)
    acct = accounts[account]

    cash = acct.get("cash")
    if not _is_finite_number(cash):
        raise SnapshotUnusable(
            "account %s `cash` is not a finite number (%r) -- refusing. NaN and "
            "Infinity parse cleanly from JSON and then defeat every comparison "
            "they touch." % (account, cash))
    cash = float(cash)

    if "settled_cash" in acct:
        s = acct["settled_cash"]
        if not _is_finite_number(s):
            raise SnapshotUnusable(
                "account %s `settled_cash` is not a finite number (%r)"
                % (account, s))
        s = float(s)
        if s < 0.0:
            raise SnapshotUnusable("account %s `settled_cash` is negative" % account)
        if s > cash + 1e-9:
            raise SnapshotUnusable(
                "account %s reports settled_cash %.2f > cash %.2f -- incoherent, "
                "refusing rather than picking one." % (account, s, cash))
        return s

    if "unsettled_funds" not in acct and "unsettled" not in acct:
        raise SnapshotUnusable(
            "account %s says nothing about settlement: no `settled_cash`, no "
            "`unsettled_funds` and no `unsettled`. This is a CASH account and "
            "proceeds settle T+1, so 'assume it is all settled' is exactly the "
            "assumption that trips a Good Faith Violation. The snapshot writer "
            "must record it." % account)

    # Every shape present is computed; they are reconciled at the end.
    claims = []

    if "unsettled_funds" in acct:
        u = acct["unsettled_funds"]
        if not _is_finite_number(u):
            raise SnapshotUnusable(
                "account %s `unsettled_funds` is not a finite number (%r)"
                % (account, u))
        u = float(u)
        if u < 0.0:
            raise SnapshotUnusable(
                "account %s `unsettled_funds` is negative (%.2f)" % (account, u))
        if u > cash + 1e-9:
            raise SnapshotUnusable(
                "account %s: unsettled_funds %.2f exceeds cash %.2f -- incoherent "
                "snapshot" % (account, u, cash))
        claims.append(("unsettled_funds", cash - u))

    if "unsettled" not in acct:
        return claims[0][1]

    pending = acct["unsettled"]
    if not isinstance(pending, list):
        raise SnapshotUnusable("account %s `unsettled` is not a list" % account)

    as_of = _parse_ts(snapshot.get("as_of")).date()
    held = 0.0
    for item in pending:
        if not isinstance(item, dict):
            raise SnapshotUnusable("account %s has a malformed `unsettled` entry"
                                   % account)
        amt = item.get("amount")
        if not isinstance(amt, (int, float)) or isinstance(amt, bool):
            raise SnapshotUnusable(
                "an `unsettled` entry on %s has no numeric `amount`" % account)
        raw_date = item.get("settles_on")
        if raw_date is None or not str(raw_date).strip():
            raise SnapshotUnusable(
                "an `unsettled` entry on %s has no `settles_on` -- refusing "
                "rather than guessing when it lands." % account)
        try:
            lands = datetime.date.fromisoformat(str(raw_date).strip())
        except ValueError:
            raise SnapshotUnusable(
                "an `unsettled` entry on %s has an unparseable `settles_on`: %r"
                % (account, raw_date))
        if lands > as_of:
            held += float(amt)

    out = cash - held
    if out < -1e-9:
        raise SnapshotUnusable(
            "account %s: unsettled %.2f exceeds cash %.2f -- incoherent snapshot"
            % (account, held, cash))
    claims.append(("unsettled", max(0.0, out)))

    # Both shapes present. They describe one quantity, so they must agree; a
    # disagreement gets refused rather than reconciled, on the same principle as
    # settled_cash > cash above -- picking one would be picking the convenient
    # one. The tolerance is half a cent rather than the 1e-9 used elsewhere
    # because these are two INDEPENDENTLY written fields that may each have been
    # rounded to cents, where the other comparisons are against a single number.
    lo = min(v for _, v in claims)
    hi = max(v for _, v in claims)
    if hi - lo > 0.005:
        raise SnapshotUnusable(
            "account %s contradicts itself about settled cash (%s) -- refusing "
            "rather than picking one."
            % (account, ", ".join("%s -> %.2f" % (k, v) for k, v in claims)))
    # The lower of two agreeing numbers, on principle: this figure is only ever
    # used to permit spending, so it can be understated but never overstated.
    return lo


def can_fund(order, snapshot, account=None, buffer=0.0):
    """May this order be funded from SETTLED cash? Returns (ok, reason).

    A sell draws no cash and is funded by definition -- whether the rail is
    ALLOWED to sell it is a provenance question, answered by can_propose_sell.

    A buy must fit inside settled_cash. Unsettled sale proceeds are not offered
    as a fallback anywhere in this function, which is the whole point: the
    tempting version reaches for `cash` when `settled_cash` comes up short.
    """
    order = order or {}
    side = str(order.get("side", "")).strip().lower()
    acct = account or order.get("account") or ACCOUNT

    if side == "sell":
        return True, "sell draws no cash (funding is not the question here)"
    if side != "buy":
        return False, "unknown side %r -- expected one of %s" % (
            order.get("side"), ", ".join(SIDES))

    notional = order.get("est_notional")
    if not _is_finite_number(notional):
        return False, ("order est_notional is not a finite number (%r) -- "
                       "refusing to fund an order of unknown size" % (notional,))
    notional = float(notional)
    if notional <= 0.0:
        return False, "est_notional must be positive, got %r" % (notional,)

    try:
        settled = settled_cash(snapshot, account=acct)
    except SnapshotUnusable as exc:
        return False, "settled cash is unknowable: %s" % exc

    need = notional + float(buffer)
    if need > settled + 1e-9:
        return False, ("needs %.2f of settled cash, account %s has %.2f. "
                       "Unsettled sale proceeds settle T+1 and CANNOT fund a "
                       "same-day buy -- doing it anyway is a Good Faith "
                       "Violation." % (need, acct, settled))
    return True, "%.2f of %.2f settled cash on %s" % (need, settled, acct)


# --------------------------------------------------------------------------
# 4. position provenance
# --------------------------------------------------------------------------

def load_provenance(path=POSITIONS_PATH):
    """What the RAIL opened. Missing or corrupt => ProvenanceUnusable.

    Returns {"TICKER": {...}, ...}.

    THE DEFAULT ON FAILURE IS SILENCE, NOT PERMISSION. A missing file read as
    "the rail opened nothing" would be safe; a missing file read as "no
    restrictions recorded" would let the rail propose selling every hand-managed
    position -- positions it did not open and has no business touching. Both are one
    typo apart, so the failure is raised rather than defaulted, and the caller
    that catches it proposes NOTHING.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    except FileNotFoundError:
        raise ProvenanceUnusable(
            "no provenance file at %s -- with no record of what the rail opened "
            "it may propose NOTHING." % path)
    except OSError as exc:
        raise ProvenanceUnusable("provenance file unreadable (%s): %s" % (exc, path))

    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise ProvenanceUnusable(
            "provenance file is corrupt (%s) -- the rail proposes NOTHING until "
            "it is repaired." % exc)
    if not isinstance(doc, dict):
        raise ProvenanceUnusable("provenance file is not a JSON object")
    positions = doc.get("positions")
    if not isinstance(positions, dict):
        raise ProvenanceUnusable("provenance file has no `positions` object")

    out = {}
    for tick, rec in positions.items():
        if not isinstance(rec, dict):
            raise ProvenanceUnusable("provenance entry for %r is not an object" % tick)
        out[str(tick).strip().upper()] = rec
    return out


def rail_opened(ticker, provenance):
    """True only when the rail's own record says it opened this name."""
    t = (ticker or "").strip().upper()
    rec = (provenance or {}).get(t)
    if not isinstance(rec, dict):
        return False
    try:
        return float(rec.get("shares", 0)) > 0
    except (TypeError, ValueError):
        return False


def can_propose_sell(ticker, provenance, shares=None):
    """May the rail propose selling/trimming this name? Returns (ok, reason).

    Everything the rail did not open is INVISIBLE to it. Positions managed by
    hand belong to the human operator; the rail cannot see them, cannot size
    against them and cannot propose touching them, no matter what a snapshot or
    a signal says.
    """
    t = (ticker or "").strip().upper()
    if not t:
        return False, "no ticker"
    if is_restricted(t):
        return False, restricted_reason(t, "sell")
    if not rail_opened(t, provenance):
        return False, ("%s is not in the rail's provenance file -- the rail did "
                       "not open it, so it is invisible to the rail and must "
                       "never be proposed for sale or trim." % t)
    if shares is not None:
        held = float((provenance or {}).get(t, {}).get("shares", 0))
        if float(shares) > held + 1e-9:
            return False, ("%s: the rail opened %g sh, cannot propose selling "
                           "%g -- rejected, not clamped." % (t, held, float(shares)))
    return True, "%s was opened by the rail on %s" % (
        t, (provenance or {}).get(t, {}).get("opened", "an unrecorded date"))


def record_open(ticker, shares, account, opened, path=POSITIONS_PATH, now=None):
    """Record that the RAIL opened a position. Atomic; writes placer_positions.json.

    This is bookkeeping for the provenance gate, not a fill record and not a
    claim that anything traded -- nothing in this module can trade. It exists so
    a future rail that legitimately opens a position has one place to say so.
    """
    _refuse_live_path(path)
    t = (ticker or "").strip().upper()
    if not t:
        raise ValueError("ticker is required")
    if is_restricted(t):
        raise ValueError(restricted_reason(t, "buy"))
    if float(shares) <= 0:
        raise ValueError("shares must be positive, got %r" % (shares,))

    # A corrupt EXISTING file must not be silently overwritten: that would erase
    # the record of everything the rail opened before it. Only a genuinely
    # absent file starts from empty.
    try:
        os.stat(path)
    except FileNotFoundError:
        existing = {}
    else:
        existing = load_provenance(path)

    existing[t] = {"shares": float(shares), "account": str(account),
                   "opened": str(opened), "source": "rail"}
    stamp = (now or datetime.datetime.now(datetime.timezone.utc)).isoformat()
    doc = {"as_of": stamp,
           "_note": ("What THIS RAIL opened. A position absent from this file is "
                     "invisible to the rail: it may not be sold, trimmed or "
                     "sized against. Corrupt or missing => the rail proposes "
                     "nothing."),
           "positions": existing}
    atomic_write_text(path, json.dumps(doc, indent=2) + "\n")
    return doc


# --------------------------------------------------------------------------
# 5. restricted-list denial
# --------------------------------------------------------------------------

def is_restricted(ticker):
    """True for restricted securities -- configure RESTRICTED_DENYLIST."""
    return (ticker or "").strip().upper() in RESTRICTED_DENYLIST


def restricted_reason(ticker, side):
    return ("%s is on the restricted list -- not "
            "%sable by this rail at any sleeve size, paper or live. A trading "
            "restriction binds buys and sells alike."
            % ((ticker or "").strip().upper(), str(side).strip().lower()))


def restricted_blocked(ticker, side):
    """(blocked, reason) for EITHER side. A restriction that blocks entries but
    not exits is half a control -- both halves live here so the gap cannot
    open."""
    if is_restricted(ticker):
        return True, restricted_reason(ticker, side)
    return False, ""


# --------------------------------------------------------------------------
# 6. the ticket (pure)
# --------------------------------------------------------------------------

def build_ticket(ticker, side, shares, order_type, est_price, reason,
                 account=ACCOUNT, limit_price=None, built=None):
    """Assemble a PROPOSED order. Pure: returns a dict, writes nothing, and
    submits nothing -- there is no submission path in this module.

    `reason` is required and must be non-empty for the same reason exit_lib
    requires sizing_reason: a reason like "took the gain" is ungradeable because
    it has no size rule, no price and no invalidation. A proposal with a blank
    reason reads as a decision when it is a gap.
    """
    t = (ticker or "").strip().upper()
    if not t:
        raise ValueError("ticker is required")

    s = str(side or "").strip().lower()
    if s not in SIDES:
        raise ValueError("side must be one of %s, got %r" % (", ".join(SIDES), side))

    ot = str(order_type or "").strip().lower()
    if ot not in ORDER_TYPES:
        raise ValueError("order_type must be one of %s, got %r"
                         % (", ".join(ORDER_TYPES), order_type))

    try:
        sh = float(shares)
    except (TypeError, ValueError):
        raise ValueError("shares must be numeric, got %r" % (shares,))
    if sh <= 0:
        raise ValueError("shares must be positive, got %r" % (shares,))

    try:
        px = float(est_price)
    except (TypeError, ValueError):
        raise ValueError("est_price must be numeric, got %r" % (est_price,))
    if px <= 0:
        raise ValueError("est_price must be positive, got %r" % (est_price,))

    if not reason or not str(reason).strip():
        raise ValueError("reason is required and must not be empty")

    if ot == "limit":
        if limit_price is None:
            raise ValueError("a limit order needs a limit_price")
        limit_price = float(limit_price)
        if limit_price <= 0:
            raise ValueError("limit_price must be positive, got %r" % (limit_price,))
    elif limit_price is not None:
        raise ValueError("limit_price is meaningless on a market order")

    stamp = built if built is not None else datetime.datetime.now(
        datetime.timezone.utc).isoformat()

    return {
        "ticker": t,
        "side": s,
        "shares": sh,
        "order_type": ot,
        "limit_price": limit_price,
        "est_price": px,
        "est_notional": round(sh * px, 2),
        "reason": str(reason).strip(),
        "account": str(account),
        "source": "rail",
        "status": "proposed",           # never "placed" -- nothing here places
        "built_utc": stamp,
    }


def broker_holds(ticker, snapshot, account=ACCOUNT):
    """Shares the BROKER says the account holds. Raises SnapshotUnusable if the
    snapshot cannot answer.

    A separate question from provenance, and the whole point of asking it:
    placer_positions.json records what the rail INTENDED to open and is written
    by record_open with nothing ever reconciling it against reality. A manual
    sale, a partial fill or a stale row all leave provenance saying 7 shares
    when the broker says 0. Proposing a market sell of shares that are not
    there is a rejected order at best and, in a cash account, a SHORT.
    """
    accounts = (snapshot or {}).get("accounts")
    if not isinstance(accounts, dict) or not isinstance(accounts.get(account), dict):
        raise SnapshotUnusable("snapshot has no account %s" % account)
    positions = accounts[account].get("positions")
    if not isinstance(positions, dict):
        raise SnapshotUnusable(
            "account %s carries no `positions` map, so the broker cannot "
            "confirm what is held -- refusing rather than trusting provenance "
            "alone." % account)
    t = (ticker or "").strip().upper()
    for key, rec in positions.items():
        if str(key).strip().upper() != t:
            continue
        held = rec.get("shares") if isinstance(rec, dict) else rec
        if not _is_finite_number(held):
            raise SnapshotUnusable(
                "account %s position %s has a non-finite `shares` (%r)"
                % (account, t, held))
        return float(held)
    return 0.0


def can_sell_against_broker(ticker, snapshot, shares, account=ACCOUNT):
    """Does the BROKER confirm enough shares to cover this sell? (ok, reason).

    FAIL-CLOSED ON AN UNUSABLE SNAPSHOT. The tempting version treats "the
    snapshot could not be read" as "no objection" and falls through to
    provenance, which is exactly the shape of the fail-open defect this module
    was written to avoid: the SELL path emitted a live ticket with the printed
    block reading "snapshot: UNUSABLE" two lines above it, and zero refusals.
    """
    try:
        held = broker_holds(ticker, snapshot, account=account)
    except SnapshotUnusable as exc:
        return False, ("cannot confirm %s against the broker: %s. A sell is "
                       "not proposed on provenance alone -- provenance records "
                       "what the rail INTENDED, and nothing reconciles it."
                       % ((ticker or "").strip().upper(), exc))
    want = float(shares or 0.0)
    if want > held + 1e-9:
        return False, ("%s: the broker reports %g sh in account %s, cannot "
                       "propose selling %g -- rejected, not clamped. "
                       "Provenance and the broker disagree; the broker wins."
                       % ((ticker or "").strip().upper(), held, account, want))
    return True, "broker confirms %g sh of %s in account %s" % (
        held, (ticker or "").strip().upper(), account)


def check_ticket(ticket, snapshot, provenance, kill_path=KILL_SWITCH_PATH,
                 account=None):
    """Run every gate against a ticket. Returns (ok, [reasons]).

    Order is deliberate: the halt first (it overrides everything), then the
    restricted list (it applies at any size and to both sides), then provenance
    AND the broker for a sell, then funding for a buy.

    THE SELL BRANCH READS `snapshot`. It took the argument and ignored it until
    2026-08-31, which meant a sell passed every gate with no snapshot at all --
    the parameter was there, so the signature said the check existed. Two
    independent questions have to be answered before a sell is proposed:

        provenance   may the rail touch this name?   (it opened it)
        broker       are the shares actually there?  (it still holds them)

    Provenance alone answers the first and silently assumes the second.
    """
    reasons = []
    ks = kill_switch(kill_path)
    if ks.engaged:
        return False, [ks.reason]

    tick = (ticket or {}).get("ticker")
    side = str((ticket or {}).get("side", "")).strip().lower()
    acct = account or (ticket or {}).get("account") or ACCOUNT

    blocked, why = restricted_blocked(tick, side)
    if blocked:
        return False, [why]

    if side == "sell":
        ok, why = can_propose_sell(tick, provenance, shares=ticket.get("shares"))
        if not ok:
            return False, [why]
        reasons.append(why)
        ok, why = can_sell_against_broker(tick, snapshot,
                                          ticket.get("shares"), account=acct)
        if not ok:
            return False, [why]
        reasons.append(why)
    elif side == "buy":
        ok, why = can_fund(ticket, snapshot)
        if not ok:
            return False, [why]
        reasons.append(why)
    else:
        return False, ["unknown side %r" % ((ticket or {}).get("side"),)]

    return True, reasons


# --------------------------------------------------------------------------
# 7. record the intent -- BEFORE anything could act on it
# --------------------------------------------------------------------------

def default_paths():
    """The rail's OWN files. Not the live book, deliberately.

    The live Decision Journal and orders_planned.json are written by the exit
    gate and the stage-order gate, both of which run with a human answering a
    checklist. Pointing this scaffolding at them would put unattended writes into
    the live book before a single one of these guards had been exercised, so the
    rail keeps its own journal and plan until that wiring is a deliberate act.
    """
    return {"journal": JOURNAL_PATH, "plan": PLAN_PATH}


JOURNAL_HEADER = (
    "# Placer rail journal\n\n"
    "Written by placer_lib.record_intent BEFORE any action could occur. Every\n"
    "row is tagged source=rail. This rail cannot submit an order: see\n"
    "placer_lib.submit_order.\n\n"
    "| date | ticker | decision | reasoning | expected | review | grade |\n"
    "|---|---|---|---|---|---|---|\n"
)


def record_intent(ticket, paths=None, run_date=None, expected=None,
                  review_date=None):
    """Write the journal row FIRST, then the plan entry. Returns a report dict.

    THE ORDER IS THE WHOLE POINT, and it is asserted by a test rather than
    inferred from reading this function. journal -> plan, chosen by what is least
    harmful if it lands alone:

        a journal row with no plan entry  = a record of an intention. Harmless.
        a plan entry with no journal row  = an action nobody can explain later,
                                            its reason reconstructed days later
                                            or never.

    So a mid-write failure leaves a RECORD and possibly no action, never an
    action with no record. Both writes go through exit_lib.atomic_write_text, so
    neither file is ever half-written; the ordering covers the cross-file case
    that atomicity cannot.

    PREFLIGHT FIRST: everything is validated and rendered before any file is
    touched, so most failures never reach the disk at all.
    """
    paths = dict(paths or default_paths())
    for key in ("journal", "plan"):
        if key not in paths:
            raise ValueError("paths needs a %r entry" % key)
        _refuse_live_path(paths[key])

    if not isinstance(ticket, dict):
        raise TypeError("record_intent expects a ticket dict, got %s"
                        % type(ticket).__name__)
    for key in ("ticker", "side", "shares", "order_type", "est_notional", "reason"):
        if ticket.get(key) in (None, ""):
            raise ValueError("ticket is missing %r -- build it with build_ticket"
                             % key)
    if ticket.get("source") != "rail":
        raise ValueError('ticket must be tagged source="rail", got %r'
                         % (ticket.get("source"),))

    run_date = str(run_date or datetime.date.today().isoformat())
    if review_date is None:
        review_date = (datetime.date.fromisoformat(run_date)
                       + datetime.timedelta(days=30)).isoformat()
    if expected is None:
        expected = ("Pre-registered: none recorded. This is a rail proposal, "
                    "not a graded thesis.")

    # ---- render everything, write nothing yet -------------------------------
    decision = "%s %g sh %s (qty=%g)" % (ticket["side"].upper(), ticket["shares"],
                                         ticket["ticker"], ticket["shares"])
    reasoning = ("source=rail // %s // %s, est notional %.2f on account %s"
                 % (ticket["reason"], ticket["order_type"],
                    float(ticket["est_notional"]), ticket.get("account")))
    row = journal_row(run_date, ticket["ticker"], decision, reasoning,
                      expected, review_date)

    try:
        with open(paths["journal"], "r", encoding="utf-8") as fh:
            journal = fh.read()
    except FileNotFoundError:
        journal = JOURNAL_HEADER
    new_journal = journal.rstrip("\n") + "\n" + row + "\n"

    try:
        with open(paths["plan"], "r", encoding="utf-8") as fh:
            plan = json.load(fh)
        if not isinstance(plan, dict):
            raise ValueError("placer plan file is not a JSON object")
    except FileNotFoundError:
        plan = {"planned": []}
    entry = dict(ticket)
    entry["staged_date"] = run_date
    entry["journal_row"] = row
    entry["status"] = "planned-not-placed"
    new_plan = dict(plan)
    new_plan["planned"] = list(plan.get("planned", [])) + [entry]
    new_plan["as_of"] = run_date
    new_plan["_note"] = ("Proposals only. NOTHING HERE HAS BEEN PLACED and this "
                         "rail cannot place it: placer_lib.submit_order raises.")

    # ---- write, in the fail-safe order --------------------------------------
    wrote = []
    atomic_write_text(paths["journal"], new_journal)
    wrote.append(paths["journal"])
    atomic_write_text(paths["plan"], json.dumps(new_plan, indent=2) + "\n")
    wrote.append(paths["plan"])
    return {"wrote": wrote, "row": row, "entry": entry}


# --------------------------------------------------------------------------
# 8. THE SEAM
# --------------------------------------------------------------------------

def submit_order(ticket):
    """THE SEAM. This does not work, and that is the feature.

    It raises NotImplementedError unconditionally. Three separate things stand
    between this stub and a working implementation, and none of them is code:

    1. THE STANDING RULE IS UNAMENDED. The project's rule reads "Never execute
       trades, place/cancel orders, or move money -- analyze, stage, and hand
       over; a human places every trade." Implementing this function without
       amending that rule first would break it silently, from inside a library
       whose tests all pass.

    2. THERE IS NO CREDENTIAL PATH ON THE PYTHON SIDE, BY DESIGN. Per
       sync_portfolio.py, the broker read happens client-side through the MCP
       connector, which writes reports/broker_snapshot.json; no script in this
       repo holds a brokerage credential. Making this work does not mean writing
       an HTTP call, it means introducing the first secret into a repo built
       around not having one.

    3. THOSE ARE TWO DECISIONS, NOT ONE. Amending the placement rule (a human
       chooses to let software place orders) is separate from putting a live
       brokerage credential inside an UNATTENDED process -- a scheduled task
       that has already, in this repo, refused with 0x800710E0 while looking
       healthy. Deciding the first does not decide the second.

    Nothing in placer_lib calls this function; a test asserts that by parsing
    this file's AST, so an accidental call cannot slip in later.
    """
    raise NotImplementedError(
        "placer_lib.submit_order is a SEAM, not an implementation. (1) The project "
        "rule still says a human places every trade -- the rule is unamended. "
        "(2) There is no broker credential path on the Python side by design: "
        "the broker read happens client-side via MCP into "
        "reports/broker_snapshot.json. (3) Implementing this needs BOTH a "
        "deliberate rule amendment AND a separate decision about putting "
        "credentials in an unattended process. Ticket was: %r"
        % ((ticket or {}).get("ticker"),))


def _calls_submit_order(source_path=None):
    """Names of functions in THIS file that call submit_order. Should be empty.

    An AST walk rather than a grep: a grep hits the docstrings above and the
    def line, and would either false-positive forever or need a fragile filter.
    """
    path = source_path or os.path.abspath(__file__)
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)

    callers = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            fn = inner.func
            name = (fn.id if isinstance(fn, ast.Name)
                    else fn.attr if isinstance(fn, ast.Attribute) else None)
            if name == "submit_order":
                callers.append(node.name)
    return sorted(set(callers))
