"""Swing rail: the exit-side documentation gate.

Design: docs/superpowers/specs/2026-08-26-swing-rail-design.md

WHY THIS IS A LIBRARY AND NOT A MARKDOWN SKILL. The swing build produced five
guards that could not fire -- an offline gate that blocked `socket` while
yfinance rode curl_cffi into libcurl; a tolerance that arithmetic made
unsatisfiable; a download retry that named its own incident and missed it; the
fix for that retry, also inert; and a break-test aimed at a fixture where the
two states it distinguished coincided. "Check config.catalysts before writing"
in a SKILL.md is that shape exactly. A function with a test is not.

THIS MODULE EDITS THE LIVE BOOK. Every write goes through atomic_write_text.
Never io.open(path, "w") on a real file -- it truncates BEFORE validating its
arguments and emptied a 1,531-line file on 2026-08-25.

Console output is ASCII only.
"""

import datetime
import io
import json
import os
import re


# --------------------------------------------------------------------------
# taxonomy
# --------------------------------------------------------------------------

# Defined here for the FIRST time. Before this, these classes existed only as
# words used inside Decision Journal rows -- written down nowhere in Rules and
# Boundaries or the Constitution.
#
# The last three are behavioural and are NOT disqualifying. The rail records
# them and proceeds: naming one is a pre-registered admission that gets graded
# later, and that is the mechanism. A rail that refused them would get routed
# around, which is the present failure mode.
EXIT_CLASSES = {
    "thesis-break":    "something falsified the reason for owning it",
    "gap-closed":      "valuation gap substantially closed; harvest",
    "rule-exit":       "a written stop, floor or trailing rule fired",
    "rebalance":       "policy-driven, not name-driven",
    "flinch":          "did not want to sit through something",
    "anchoring-price": "acting off a stale price level",
    "anchoring-gain":  "the P&L was the trigger -- disposition effect",
}


def validate_class(name):
    """Raise ValueError unless `name` is one of the defined classes.

    Free text is refused deliberately. A reason like "took the gain" is ungradeable
    because it has no size rule, no price and no invalidation -- it cannot be
    repeated deliberately, which is the operational test of whether something
    is a process at all. Adding a class is an edit to EXIT_CLASSES, made in a
    session with the precedent named, not a runtime decision.
    """
    if name not in EXIT_CLASSES:
        raise ValueError(
            "unknown exit class %r; must be one of: %s"
            % (name, ", ".join(sorted(EXIT_CLASSES)))
        )
    return name


# --------------------------------------------------------------------------
# catalyst conflict -- the only check the machine makes unaided
# --------------------------------------------------------------------------

def catalyst_conflict(ticker, catalysts, run_date):
    """Return the conflicting catalyst entry, or None.

    A conflict is an entry for this ticker whose `date` is non-null AND
    `date >= run_date`.

    THE BOUNDARY IS >= AND NOT >, DELIBERATELY. Selling on the morning of the
    catalyst still pre-empts it -- the event has not resolved. A `>` rule would
    let through the single worst-timed case: the exit placed hours before the
    print the position was bought for.

    A null date is NOT a conflict. A catalyst such as a spin-off with no announced
    date cannot be pre-empted by an exit on any particular day, so an exit ahead
    of it "pre-empts no dated trigger"; flagging it would be a false alarm.

    Dates are ISO yyyy-mm-dd, so string comparison is date comparison.
    """
    t = (ticker or "").strip().upper()
    for entry in catalysts or []:
        if (entry.get("ticker") or "").strip().upper() != t:
            continue
        date = entry.get("date")
        if date and str(date) >= str(run_date):
            return entry
    return None


# --------------------------------------------------------------------------
# holdings
# --------------------------------------------------------------------------

def held_position(ticker, portfolio_path):
    """Return the position dict for `ticker`, or None if it is not held.

    An exit gate for a position that is not owned is a typo, not a decision.
    This refuses BEFORE the catalyst check runs, which is what keeps a cancelled
    staged BUY -- a name that was never held -- from producing a false catalyst
    conflict.

    portfolio.csv carries '#' comment lines and CASH rows. CASH is a balance,
    not a position, and is never returned.
    """
    t = (ticker or "").strip().upper()
    if not t or t == "CASH":
        return None

    with io.open(portfolio_path, "r", encoding="utf-8") as fh:
        lines = [ln for ln in fh.read().splitlines()
                 if ln.strip() and not ln.lstrip().startswith("#")]

    if not lines:
        return None

    header = [c.strip() for c in lines[0].split(",")]
    try:
        i_t = header.index("ticker")
        i_s = header.index("shares")
        i_c = header.index("cost_basis")
        i_a = header.index("account")
    except ValueError:
        return None

    for ln in lines[1:]:
        parts = [c.strip() for c in ln.split(",")]
        if len(parts) <= max(i_t, i_s, i_c, i_a):
            continue
        if parts[i_t].upper() != t:
            continue
        try:
            shares = float(parts[i_s])
            basis = float(parts[i_c])
        except ValueError:
            continue
        return {"ticker": parts[i_t].upper(), "shares": shares,
                "cost_basis": basis, "account": parts[i_a]}
    return None


# --------------------------------------------------------------------------
# floor cleanup
# --------------------------------------------------------------------------

_FLOOR_KEYS = ("value_floors", "spec_trail_stop")


def strip_floors(cfg, ticker):
    """Remove this ticker's live floor and trailing stop. Return (new_cfg, removed).

    Asks nothing -- when a position is exited, a floor on it is by definition
    watching an unheld name. Left in place, a floor is an ADD rule pointed at a
    position that can no longer be added to, and it can sit there for days
    before anyone notices.

    TWO RULES THAT LOOK LIKE DETAILS AND ARE NOT:

    1. `_note` keys SURVIVE. config.json carries _value_floors_note_* entries
       recording WHY each floor existed. The rule is: the derivation note stays
       in config and is NOT discarded. Deleting the reasoning along with the
       number destroys the audit trail.

    2. The floor KEYS are emptied, never deleted. daily_brief.py falls back to
       four stale hardcoded floors when these keys are ABSENT, so removing a key
       resurrects floors on names that are not held. An empty dict is the only
       way to say "none".

    Does not mutate `cfg`.
    """
    t = (ticker or "").strip().upper()
    new = dict(cfg)
    removed = {}
    for key in _FLOOR_KEYS:
        if key not in new:
            continue
        table = dict(new[key] or {})
        hit = None
        for k in list(table):
            if k.strip().upper() == t:
                hit = table.pop(k)
        if hit is not None:
            removed[key] = hit
        new[key] = table          # emptied, never deleted
    return new, removed


# --------------------------------------------------------------------------
# write-path guard
# --------------------------------------------------------------------------
#
# THE NAMES ARE DEFINED HERE, ONCE, and imported by everything that guards a
# write. exit_lib is the module that owns atomic_write_text, so the check on
# its argument belongs beside it -- and a second literal copy of these names in
# placer_lib or paper_swing is a divergence waiting to happen, the same reason
# RESTRICTED_DENYLIST has exactly one definition.
#
# DEFINING is not ENFORCING. exit_lib itself legitimately writes config.json,
# orders_planned.json and the Decision Journal -- that is its job, with a human
# answering a checklist. These sets exist for the callers that must NOT.

# The live book. Written by the exit gate, the stage-order gate and
# sync_portfolio; never by scaffolding.
LIVE_STATE_FILENAMES = frozenset((
    "config.json", "portfolio.csv", "orders_planned.json", "my_holdings.csv",
    "paper_trades.csv", "broker_snapshot.json", "Decision Journal.md",
))

# Registered and rail-owned artifacts. Not "live state" in the sync_portfolio
# sense, but destroying one is unrecoverable in the same way:
#
#   paper_swing_ledger.csv   the 12-month forward record graded 2027-08-27
#                            against a committed bar. Append-only, never
#                            restated; os.replace leaves no backup.
#   paper_swing_drift.csv    the seam log that says WHY the ledger moved.
#   placer_positions.json    the sole input to the sell gate. Losing it does
#                            not fail open (the rail goes quiet) but it erases
#                            the record of everything the rail opened.
#   placer_HALT              the kill switch. Overwriting it with anything
#                            still reads as engaged, but a rail that can
#                            rewrite its own halt file is not a kill switch.
#   placer_plan.json         the rail's own plan and journal, written by
#   placer_journal.md        record_intent in a deliberate order.
#
# Each has exactly ONE legitimate writer. A general, operator-supplied write
# path is never that writer, so callers taking a path from --flags block these
# and pass their own file back in as the exception.
PROTECTED_ARTIFACT_FILENAMES = frozenset((
    "paper_swing_ledger.csv", "paper_swing_drift.csv",
    "placer_positions.json", "placer_plan.json", "placer_journal.md",
    "placer_HALT",
))

# Any file under a directory called `prereg` is a committed pre-registration --
# the bar a forward record is graded against. Overwriting one silently moves
# the goalposts on a running experiment, which is the single thing
# pre-registration exists to prevent. Matched on the DIRECTORY because the
# filenames are per-experiment and unknowable in advance.
PROTECTED_DIRNAMES = frozenset(("prereg",))


def path_write_names(path):
    """Every basename a Win32 filesystem could resolve `path` to, casefolded.

    CASE IS ONLY ONE OF THREE WINDOWS PATH-EQUIVALENCE RULES, and a guard that
    closes one of them is not closed. All three are reproduced, and all three
    let an atomic write land on the real file:

      case        NTFS resolves Config.json / CONFIG.JSON / config.json to the
                  SAME FILE. Closed 2026-08-31 by casefolding.
      trailing    Win32 path canonicalization STRIPS trailing dots and spaces,
                  so "config.json." and "config.json " open config.json. A
                  casefold alone let both through; the audit clobbered decoy
                  copies of all six protected live-state files this way.
      streams     "config.json:evil" names an alternate data stream ON
                  config.json. The write does not replace the contents, but
                  the path is still aimed at the live file.

    So the basename is reduced to a SET of candidates and every one is checked.
    The set is deliberately over-broad -- "C:config.json" (drive-relative)
    yields {"c", "config.json"} and is refused on the second. Over-refusing a
    write path costs an error message; under-refusing costs config.json.

    NOT closed here, and named rather than left implied: 8.3 short names
    (CONFIG~1.JSO) and junction/symlink indirection. Callers that can afford it
    should also compare os.path.realpath against the file they mean to protect;
    the basename check is what holds for a path assembled somewhere else
    entirely, which is the case this guard actually faces.
    """
    raw = str(path).replace("\\", "/").rstrip("/")
    name = os.path.basename(raw)
    out = set()
    for piece in name.split(":"):
        # Win32 trims trailing dots and spaces, and leading spaces, during
        # canonicalization; the on-disk name has none of them.
        piece = piece.strip(" ").rstrip(". ").strip(" ")
        if piece:
            out.add(piece.casefold())
    return out


def path_dir_names(path):
    """Casefolded names of every DIRECTORY component of `path`.

    Used for the prereg rule, where the protected thing is a directory rather
    than a set of known filenames.
    """
    raw = str(path).replace("\\", "/").rstrip("/")
    parts = raw.split("/")[:-1]
    return {p.strip(" ").rstrip(". ").strip(" ").casefold()
            for p in parts if p.strip(" .")}


def check_write_path(path, blocked_names=(), blocked_dirs=PROTECTED_DIRNAMES):
    """Return a REFUSAL REASON for writing `path`, or None if it is safe.

    Returns a string rather than raising so each caller raises its own
    exception type -- placer_lib has RailRefusal subclasses, paper_swing does
    not, and coupling their exception hierarchies together to share one
    normalization routine would be the tail wagging the dog. What must not
    diverge is the NORMALIZATION, and that lives here.
    """
    blocked = {str(n).casefold() for n in blocked_names}
    for cand in path_write_names(path):
        if cand in blocked:
            return ("refusing to write %s: it is a protected file. The name is "
                    "matched case-folded and with Windows trailing dots, "
                    "trailing spaces and alternate data streams normalized "
                    "away, because NTFS resolves all of those to the same "
                    "file." % cand)
    dirs = {str(d).casefold() for d in (blocked_dirs or ())}
    if dirs and (path_dir_names(path) & dirs):
        return ("refusing to write %s: it is inside a protected directory (%s). "
                "A committed pre-registration is the bar a forward record is "
                "graded against; overwriting one moves the goalposts on a "
                "running experiment."
                % (os.path.basename(str(path)), ", ".join(sorted(dirs))))
    return None


# --------------------------------------------------------------------------
# atomic write
# --------------------------------------------------------------------------

def atomic_write_text(path, text):
    """Write `text` to `path` atomically: temp file in the same dir, then replace.

    NEVER io.open(path, "w") on a live file. That call TRUNCATES THE TARGET
    BEFORE IT VALIDATES ITS ARGUMENTS -- on 2026-08-25 a patch script that
    failed on a bad `newline` argument still emptied a 1,531-line plan file.
    The targets here are config.json, orders_planned.json and the Decision
    Journal: the live book.

    The guarantee is carried by the temp-file-then-replace design: the target is
    only ever touched by os.replace, which either succeeds completely or not at
    all. A failed write must leave the original byte-identical. The isinstance
    check is an early and clearer failure for the common mistake, not the
    load-bearing mechanism -- verified by mutation, removing it alone still
    leaves the target intact because failures in TextIOWrapper.write happen
    while writing the temp file, never the target.
    """
    if not isinstance(text, str):
        raise TypeError("atomic_write_text expects str, got %s" % type(text).__name__)

    directory = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(directory, ".%s.tmp" % os.path.basename(path))
    try:
        with io.open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


# --------------------------------------------------------------------------
# journal row
# --------------------------------------------------------------------------

JOURNAL_COLUMNS = ("date", "ticker", "decision", "reasoning", "expected",
                   "review", "grade")


def split_row(row):
    """Split a markdown table row into cells on UNESCAPED pipes only.

    str.split("|") is wrong here and the mistake is easy to make: an escaped
    pipe is still the character '|', so a naive split reports 9 cells for a
    correctly-escaped 7-column row. Anything that parses these rows back --
    duplicate detection, a future scoring pass -- must use this, not str.split.
    """
    cells = re.split(r"(?<!\\)\|", row.strip())
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return [c.strip() for c in cells]


def escape_cell(s):
    """Make `s` safe inside a markdown table cell.

    An unescaped '|' shifts every column after it. The row still RENDERS -- it
    just renders wrong -- so this fails silently and is only visible by reading
    the table. Newlines end the row outright.
    """
    if s is None:
        return ""
    out = str(s).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return out.replace("|", "\\|").strip()


def journal_row(date, ticker, decision, reasoning, expected, review):
    """Build one Decision Journal row. `grade` is left EMPTY on purpose.

    The grade column is filled at the review date, by a human reading the
    outcome. Pre-filling it would be grading a decision by its result, which is
    the thing this journal exists to avoid.
    """
    cells = [escape_cell(date), escape_cell(ticker), escape_cell(decision),
             escape_cell(reasoning), escape_cell(expected), escape_cell(review),
             ""]
    return "| " + " | ".join(cells) + " |"


# --------------------------------------------------------------------------
# duplicate detection
# --------------------------------------------------------------------------

def is_duplicate_row(journal_text, ticker, date, exit_class, qty):
    """True when this EXACT decision is already recorded.

    KEYED ON (ticker, date, exit_class, qty) AND NOT ON ticker+date. A naive
    ticker+date rule would silently swallow a legitimate second trim of the same
    name on the same day -- two real decisions, one of which would vanish from
    the record. Losing a decision is the failure this whole rail exists to stop,
    so the duplicate check must not cause it.

    The qty marker written by write_exit is 'qty=<n>' inside the decision cell,
    which is what this matches on.
    """
    t = (ticker or "").strip().upper()
    for line in (journal_text or "").splitlines():
        if not line.startswith("| "):
            continue
        # split_row rather than str.split("|") -- but note what this does and does not
        # buy here. With the UNBOUNDED cells[2:] window below, a naive split changes
        # nothing: an escaped pipe fragments a cell, and the blob rejoins the pieces,
        # so the marker and class are found either way. Verified 2026-08-26 by probing
        # both splits against a row with an escaped pipe -- identical results.
        #
        # It is kept because it becomes load-bearing the instant the window is
        # narrowed, and because cells[0]/cells[1] are positional. The property that IS
        # guarded by a test is the window itself: see the "qty marker in expected
        # column is found" check, which fails if cells[2:] is narrowed to cells[2:4].
        cells = split_row(line)
        if len(cells) < 4:
            continue
        if cells[0] != str(date):
            continue
        if cells[1].upper() != t:
            continue
        # every cell from the decision onward, so escaping cannot hide the marker
        blob = " ".join(cells[2:])
        if exit_class in blob:
            # anchor the match so qty=4 does not collide with qty=40 or qty=4.5
            pattern = r"qty=" + re.escape(_fmt_qty(qty)) + r"(?![\d.])"
            if re.search(pattern, blob):
                return True
    return False


def _fmt_qty(qty):
    """Format a share count without a trailing .0 on whole numbers."""
    f = float(qty)
    return str(int(f)) if f == int(f) else ("%g" % f)


# --------------------------------------------------------------------------
# the transaction
# --------------------------------------------------------------------------

VAULT_COMMIT_HINT = (
    'git -C "$JOURNAL_REPO" add -A && '
    'git -C "$JOURNAL_REPO" commit -m "trading: exit row for %s" && '
    'git -C "$JOURNAL_REPO" push'
)


def default_review_date(run_date, catalyst=None, days=30):
    """When to grade this exit.

    On a catalyst conflict the review date IS the catalyst's own date, so the
    pre-registered prediction is graded the moment the event resolves -- e.g. a
    review date set to a regulatory decision date exactly, written before the
    outcome so neither approval nor rejection can rationalise it afterwards.

    With no conflict, +30 days.

    Spec: docs/superpowers/specs/2026-08-26-swing-rail-design.md section 7.
    This lived ONLY in that spec until 2026-08-27 -- it reached neither the
    library nor the skill, and an implementer had to invent review dates for two
    dry-runs. It is code rather than prose precisely so that cannot recur.
    """
    if catalyst and catalyst.get("date"):
        return str(catalyst["date"])
    d = datetime.date.fromisoformat(str(run_date))
    return (d + datetime.timedelta(days=days)).isoformat()


def write_exit(paths, ticker, qty, exit_class, sizing_reason, expected,
               review_date, run_date, prediction=None, catalyst=None,
               position_shares=None, account=None):
    """Write the exit across three files in two repos. Returns a report dict.

    CROSS-REPO ATOMICITY IS UNACHIEVABLE -- orders_planned.json and config.json
    live in the trading-state repo, the Decision Journal in a separate notes
    repo. What is
    achievable is failing in the SAFE DIRECTION, and that dictates the order:

        journal -> planned -> config

    chosen by what is least harmful if it lands alone. A journal row with no
    staged order is harmless: it is a record. A staged order with no reason is
    the PRESENT FAILURE MODE. A stripped floor with no record is the drift
    defect inverted.

    PREFLIGHT FIRST. Everything is read, validated and computed before any file
    is touched, so most failures never reach the disk at all.

    This function does NOT commit. The scheduled state auto-commit sweeps
    the trading-state repo -- it was observed firing between two consecutive git status
    calls on 2026-08-26, so racing it is a real hazard, not a hypothetical. The
    vault needs an explicit commit and gets a printed command instead.

    `position_shares`, optional. Spec section 7: "size must not exceed the
    holding -- a trim larger than the position is rejected rather than
    clamped." Callers that know the held size (the gate always looks it up via
    `held_position` before calling this) should pass it. When it is omitted the
    old behaviour holds: a full exit is assumed, exactly as before this
    parameter existed, so nothing already calling this function breaks.

    Given `position_shares`, TWO things follow:
      1. `qty > position_shares` raises ValueError -- the size-vs-holding check
         spec section 7 requires and this library did not have.
      2. Floors are only stripped when this exit empties the position
         (`qty >= position_shares`). A trim on a name still held must
         not strip its floor and must not claim it did -- that is the drift
         defect this whole module exists to fix, inverted onto a name still
         owned. The reasoning records "partial exit; floor/stop left in place"
         instead.

    `account`, optional. Spec section 7 lists it as one of the mirrored
    `orders_planned.json` fields; written into the entry unconditionally so a
    caller that forgets to pass it sees `"account": null` rather than a
    silently missing key.
    """
    validate_class(exit_class)

    # ---- validate caller-supplied fields -------------------------------------
    # A catalyst with no prediction, or an empty sizing reason / expected outcome
    # / review date, writes a journal row that LOOKS complete and says nothing --
    # "Pre-registered expectation: None" reads as a decision when it is a gap.
    if not sizing_reason or not str(sizing_reason).strip():
        raise ValueError("sizing_reason is required and must not be empty")
    if not expected or not str(expected).strip():
        raise ValueError("expected is required and must not be empty")
    if not review_date or not str(review_date).strip():
        raise ValueError("review_date is required and must not be empty")
    if catalyst and not (prediction and str(prediction).strip()):
        raise ValueError(
            "prediction is required and must not be empty when catalyst is given")

    # ---- size vs. holding -----------------------------------------------------
    if position_shares is not None and qty > position_shares:
        raise ValueError(
            "qty %s exceeds the held position (%s sh) -- a trim larger than the "
            "position is rejected, not clamped"
            % (_fmt_qty(qty), _fmt_qty(position_shares)))

    # ---- preflight: read and compute everything, write nothing --------------
    with io.open(paths["journal"], "r", encoding="utf-8") as fh:
        journal = fh.read()
    with io.open(paths["planned"], "r", encoding="utf-8") as fh:
        planned = json.load(fh)
    with io.open(paths["config"], "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    t = (ticker or "").strip().upper()
    qty_s = _fmt_qty(qty)

    if is_duplicate_row(journal, t, run_date, exit_class, qty):
        return {"wrote": [], "skipped": ["duplicate decision already recorded"],
                "removed_floors": {}, "commit_hint": ""}

    decision = "SELL %s sh (qty=%s)" % (qty_s, qty_s)
    reasoning = "%s: %s" % (exit_class, sizing_reason)
    if catalyst:
        # PIPE-FREE SEPARATOR, DELIBERATELY. escape_cell escapes a literal '|' to
        # '\|', but the PRODUCTION consumer -- daily_brief.journal_reviews_due --
        # splits rows with a naive str.split("|") and discards anything that is
        # not exactly 7 cells. An escaped pipe is still the character '|', so a
        # " | " separator here fed that parser an 8- or 9-cell row and the
        # catalyst branch -- the reason this gate exists -- silently never
        # reached grading. " // " contains no pipe, so it cannot fragment the
        # naive split no matter how many segments get appended below.
        reasoning += (" // PRE-EMPTS A DATED CATALYST: %s on %s. Pre-registered "
                      "expectation: %s"
                      % (catalyst.get("event"), catalyst.get("date"), prediction))

    # A full exit (qty >= position_shares, or position_shares unknown -- the
    # pre-existing behaviour) strips the floor. A TRIM does not: a floor left on
    # a still-held name is correct, and a "floor/stop removed" sentence next to
    # it would be false, on a name still owned.
    is_full_exit = position_shares is None or qty >= position_shares
    if is_full_exit:
        new_cfg, removed = strip_floors(cfg, t)
    else:
        new_cfg, removed = cfg, {}

    if removed:
        reasoning += (" // floor/stop removed for an unheld name: %s. NOT a "
                      "re-entry price." % removed)
    elif position_shares is not None and not is_full_exit:
        reasoning += " // partial exit; floor/stop left in place"

    row = journal_row(run_date, t, decision, reasoning, expected, review_date)
    new_journal = journal.rstrip("\n") + "\n" + row + "\n"

    entry = {"ticker": t, "side": "sell", "qty": float(qty), "type": "market",
             "tolerance_pct": 15, "status": "planned", "staged_date": run_date,
             "exit_class": exit_class, "reason": reasoning, "account": account}
    if catalyst:
        entry["catalyst_preempted"] = "%s on %s" % (catalyst.get("event"),
                                                    catalyst.get("date"))
        entry["prediction"] = prediction
    new_planned = dict(planned)
    new_planned["planned"] = list(planned.get("planned", [])) + [entry]
    new_planned["as_of"] = run_date

    # ---- write, in the fail-safe order --------------------------------------
    wrote = []
    atomic_write_text(paths["journal"], new_journal)
    wrote.append(paths["journal"])
    atomic_write_text(paths["planned"], json.dumps(new_planned, indent=2) + "\n")
    wrote.append(paths["planned"])
    # indent=1, matching every OTHER json writer in this repo -- indent=2 here
    # rewrote 160 of config.json's 162 lines for a one-key edit. orders_planned.json
    # above stays at indent=2; it already was.
    atomic_write_text(paths["config"], json.dumps(new_cfg, indent=1) + "\n")
    wrote.append(paths["config"])

    return {"wrote": wrote, "skipped": [], "removed_floors": removed,
            "commit_hint": VAULT_COMMIT_HINT % t}
