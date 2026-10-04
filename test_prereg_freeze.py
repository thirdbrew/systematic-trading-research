#!/usr/bin/env python
"""Tests for the freeze discipline in prereg.py (2026-09-01).

Run: python test_prereg_freeze.py   (not pytest)

Offline and deterministic. No network, no credentials: the "remote" is a bare repo in a
temp directory, so push is a filesystem operation.

NOTHING HERE TOUCHES reports/prereg/. Every test builds its own throwaway git repo, copies
prereg.py into it and imports THAT copy, so prereg's HERE points at the sandbox. This is
deliberate and it is the lesson of the 2026-09-01 grade_slate incident: running a function
to verify it also runs its side effects, and the side effect there deleted a hand-written
provenance note that no rerun could regenerate. A test that exercised the real registration
directory would be the same mistake with a scheduler behind it.

WHAT IS BEING DEFENDED. The module's claim is that a bar cannot be edited after the result
is known. The old check tested "is it committed", which a single `git commit --amend`
defeats without leaving the working tree dirty -- so the check passed on exactly the edit
the module exists to forbid. Test [4] is that hole, and it is the reason for the change.

  [1] an uncommitted registration reads uncommitted, and grade() REFUSES
  [2] committed-but-unpushed reads local, not committed-and-done
  [3] pushed reads pushed, grades normally, and stops warning
  [4] an amend AFTER the push drops the state back to local  <-- the hole
  [5] no upstream reads unknown rather than silently passing
  [6] freeze() actually puts the bytes on the remote
  [7] freeze() commits ONLY the bar, not unrelated staged work
  [8] a failed push raises, and does not report the bar as frozen
  [9] grade()'s existing `committed` key keeps its old meaning
 [10] editing a pushed bar on disk drops it back to uncommitted  <-- the other hole
 [11] the unfrozen_ok escape hatch cannot produce a clean-looking report

Each was seen FAILING before it was kept; the mutation used is named above each test.
[10] exists because mutation testing found it missing: disabling the working-tree check in
freeze_state() broke nothing, since [1] reaches the untracked branch first and no other test
had a TRACKED file with edits. The uncovered path was the dangerous one -- grade() loads the
bar from DISK, so an edited-but-pushed registration would have been scored against the new
criteria and stamped FROZEN.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prereg.py")
FAILURES = []


def _run(*args, cwd=None, check=True):
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        raise RuntimeError(f"{args} -> {r.returncode}: {r.stderr.strip()}")
    return r


def sandbox():
    """A throwaway work repo with a bare origin, and prereg.py imported from inside it."""
    root = tempfile.mkdtemp(prefix="prereg_test_")
    bare = os.path.join(root, "origin.git")
    work = os.path.join(root, "work")
    _run("git", "init", "--bare", "-b", "master", bare)
    _run("git", "init", "-b", "master", work)
    for k, v in (("user.email", "test@example.invalid"), ("user.name", "prereg test"),
                 ("commit.gpgsign", "false")):
        _run("git", "config", k, v, cwd=work)
    shutil.copy2(SRC, os.path.join(work, "prereg.py"))
    _run("git", "add", "prereg.py", cwd=work)
    _run("git", "commit", "-m", "seed", cwd=work)
    _run("git", "remote", "add", "origin", bare, cwd=work)
    _run("git", "push", "-u", "origin", "master", cwd=work)

    spec = importlib.util.spec_from_file_location(
        "prereg_sandbox_" + os.path.basename(root), os.path.join(work, "prereg.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return root, work, bare, mod


def quiet(fn, *a, **kw):
    """Run fn with stdout muted. prereg prints instructions; the tests read return values."""
    out = sys.stdout
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    try:
        return fn(*a, **kw)
    finally:
        sys.stdout.close()
        sys.stdout = out


def register_quietly(mod, name="bar_v1"):
    quiet(mod.register, name, hypothesis="h", criteria=[("edge", ">=", 0.10)], n_trials=4)
    return name


def commit_bar(work, name):
    rel = "reports/prereg/" + name + ".json"
    _run("git", "add", "--", rel, cwd=work)
    _run("git", "commit", "-m", "prereg", "--", rel, cwd=work)
    return rel


def check(label, cond, detail=""):
    if cond:
        print("  ok   " + label)
    else:
        print("  FAIL " + label + " " + str(detail))
        FAILURES.append(label)


def refusal(mod, name, results=None):
    """grade() must raise NotFrozen. Returns the message, or None if it did not raise."""
    try:
        mod.grade(name, results or dict(edge=0.5))
        return None
    except mod.NotFrozen as e:
        return str(e)


# [1] mutation: drop the `if not pushed and not unfrozen_ok: raise` block -> grade()
#     returns a verdict on an editable bar and this test fails.
def test_uncommitted():
    print("[1] uncommitted registration")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        state, _ = mod.freeze_state(name)
        check("state is uncommitted", state == "uncommitted", "got " + state)
        msg = refusal(mod, name)
        check("grade refuses", msg is not None)
        check("refusal names the state", bool(msg) and "uncommitted" in msg, repr(msg))
        check("refusal names the fix", bool(msg) and "prereg.freeze(" in msg, repr(msg))
        g = mod.grade(name, dict(edge=0.5), unfrozen_ok=True)
        check("unfrozen_ok scores anyway", g["passed"] is True)
        check("but reports not frozen", g["frozen"] is False)
        check("and not committed", g["committed"] is False)
        check("report names the fix", "prereg.freeze(" in g["report"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [2] mutation: restore the old check (tracked and not dirty -> committed, done) -> this
#     reads "committed" with no further question and the local/pushed split disappears.
def test_committed_not_pushed():
    print("[2] committed but not pushed")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        commit_bar(work, name)
        state, _ = mod.freeze_state(name)
        check("state is local", state == "local", "got " + state)
        msg = refusal(mod, name)
        check("grade refuses a local bar", msg is not None)
        check("refusal says local", bool(msg) and "is local" in msg, repr(msg))
        g = mod.grade(name, dict(edge=0.5), unfrozen_ok=True)
        check("committed stays True", g["committed"] is True)
        check("pushed is False", g["pushed"] is False)
        check("report says NOT pushed", "NOT pushed" in g["report"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [3] mutation: make _blob_at() return "" for the upstream ref -> a genuinely pushed bar
#     reads local and this test fails.
def test_pushed():
    print("[3] pushed")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        commit_bar(work, name)
        _run("git", "push", cwd=work)
        state, detail = mod.freeze_state(name)
        check("state is pushed", state == "pushed", "got " + state + " " + detail)
        g = mod.grade(name, dict(edge=0.5))
        check("grade does not refuse", g["passed"] is True)
        check("pushed is True", g["pushed"] is True)
        check("frozen is True", g["frozen"] is True)
        check("no freeze warning", "[!]" not in g["report"])
        check("header says PRE-REGISTERED", "PRE-REGISTERED RESULT" in g["report"])
        check("verdict is unqualified", "  VERDICT: PASS" in g["report"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [4] THE HOLE. mutation: revert freeze_state to "tracked and not dirty" -> an amended bar
#     reads committed and this test fails. That is the pre-2026-09-01 behaviour.
def test_amend_after_push_is_caught():
    print("[4] amend after push falls back to local")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        rel = commit_bar(work, name)
        _run("git", "push", cwd=work)
        check("frozen before the amend", mod.freeze_state(name)[0] == "pushed")

        # the goalpost move: lower the bar, amend it into the pushed commit, leave the
        # tree clean. Tracked: yes. Dirty: no. The old check saw nothing wrong.
        p = os.path.join(work, "reports", "prereg", name + ".json")
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        rec["criteria"] = [["edge", ">=", 0.01]]
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        _run("git", "add", "--", rel, cwd=work)
        _run("git", "commit", "--amend", "--no-edit", cwd=work)

        dirty = _run("git", "status", "--porcelain", "--", rel, cwd=work).stdout.strip()
        check("tree is clean, so the old check would pass", dirty == "", repr(dirty))
        state, _ = mod.freeze_state(name)
        check("state falls back to local", state == "local", "got " + state)
        check("grade refuses the amended bar", refusal(mod, name) is not None)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [5] mutation: return "pushed" when the upstream lookup is empty -> a repo with no remote
#     silently reads frozen and this test fails.
def test_no_upstream():
    print("[5] no upstream")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        commit_bar(work, name)
        _run("git", "branch", "--unset-upstream", cwd=work)
        state, _ = mod.freeze_state(name)
        check("state is unknown", state == "unknown", "got " + state)
        check("grade refuses", refusal(mod, name) is not None)
        g = mod.grade(name, dict(edge=0.5), unfrozen_ok=True)
        check("not reported as pushed", g["pushed"] is False)
        check("report says no upstream", "no upstream" in g["report"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [6] mutation: drop the `git push` call from freeze() -> the blob is absent from the bare
#     repo and this test fails. This is the defect the whole change is about.
def test_freeze_pushes():
    print("[6] freeze() puts the bytes on the remote")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        state = quiet(mod.freeze, name)
        check("freeze reports pushed", state == "pushed", "got " + str(state))
        rel = "reports/prereg/" + name + ".json"
        on_remote = _run("git", "ls-tree", "master", "--", rel, cwd=bare).stdout.strip()
        check("blob exists in the bare remote", rel in on_remote, repr(on_remote))
        check("freeze is idempotent", quiet(mod.freeze, name) == "pushed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [7] mutation: use `git add -A` and a pathless `git commit` in freeze() -> the unrelated
#     staged file rides along into the bar's commit and this test fails.
def test_freeze_is_scoped():
    print("[7] freeze() commits only the bar")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        with open(os.path.join(work, "unrelated.txt"), "w", encoding="utf-8") as f:
            f.write("staged work that is not the bar\n")
        _run("git", "add", "unrelated.txt", cwd=work)
        quiet(mod.freeze, name)
        files = _run("git", "show", "--name-only", "--format=", "HEAD",
                     cwd=work).stdout.split()
        check("bar is in the commit", "reports/prereg/" + name + ".json" in files, files)
        check("stray file is NOT", "unrelated.txt" not in files, files)
        staged = _run("git", "diff", "--cached", "--name-only", cwd=work).stdout.split()
        check("stray file is still staged", "unrelated.txt" in staged, staged)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [8] mutation: ignore the push return code in freeze() -> it prints FROZEN over a failed
#     push and this test fails. Silent success on a failed push is the original sin.
def test_failed_push_raises():
    print("[8] a failed push raises")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        _run("git", "remote", "set-url", "origin",
             os.path.join(root, "no-such-remote.git"), cwd=work)
        raised = None
        try:
            quiet(mod.freeze, name)
        except RuntimeError as e:
            raised = str(e)
        check("freeze raised", raised is not None)
        check("message says PUSH FAILED", bool(raised) and "PUSH FAILED" in raised,
              repr(raised))
        check("state is not pushed", mod.freeze_state(name)[0] != "pushed")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [9] mutation: make `committed` mean `pushed` -> callers reading the old key change
#     meaning under them and this test fails.
def test_committed_key_compatible():
    print("[9] the old `committed` key keeps its meaning")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        g = mod.grade(name, dict(edge=0.5), unfrozen_ok=True)
        check("uncommitted -> False", g["committed"] is False)
        commit_bar(work, name)
        g = mod.grade(name, dict(edge=0.5), unfrozen_ok=True)
        check("committed local -> True", g["committed"] is True)
        _run("git", "push", cwd=work)
        check("pushed -> True", mod.grade(name, dict(edge=0.5))["committed"] is True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [10] THE OTHER HOLE. mutation: disable the `git status --porcelain` check in
#      freeze_state() -> the edited bar reads pushed and this test fails. [1] does not
#      cover it: an UNTRACKED file returns at the ls-files branch before the status check
#      is ever reached, so that path had no test until mutation testing said so.
def test_edit_after_push_is_caught():
    print("[10] editing a pushed bar on disk drops it to uncommitted")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        commit_bar(work, name)
        _run("git", "push", cwd=work)
        check("frozen before the edit", mod.freeze_state(name)[0] == "pushed")

        # the goalpost move without any git command at all: just lower the bar in the file.
        # Tracked: yes. In HEAD: yes. Identical to the remote: yes, for the OLD bytes.
        p = os.path.join(work, "reports", "prereg", name + ".json")
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        rec["criteria"] = [["edge", ">=", 0.01]]
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)

        state, _ = mod.freeze_state(name)
        check("state is uncommitted", state == "uncommitted", "got " + state)
        check("grade refuses the edited bar", refusal(mod, name, dict(edge=0.05)) is not None)
        # the sharp end: grade() reads the bar from DISK, so forced through with
        # unfrozen_ok it scores 0.05 against the LOWERED 0.01 bar and calls it a pass.
        # That verdict is only ever safe to see next to the stamp.
        g = mod.grade(name, dict(edge=0.05), unfrozen_ok=True)
        check("not reported as pushed", g["pushed"] is False)
        check("not reported as committed", g["committed"] is False)
        check("scored against the edited bar", g["passed"] is True)
        check("but the report flags it", "NOT committed" in g["report"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [11] mutation: stamp only the [!] warning block and leave the header and verdict lines
#      alone -> a forced report reads "PRE-REGISTERED RESULT ... VERDICT: PASS" at the top
#      and this test fails. The warning sits below the verdict, which is exactly the part
#      that gets copied into a summary.
def test_escape_hatch_cannot_look_clean():
    print("[11] unfrozen_ok cannot produce a clean-looking report")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)
        forced = mod.grade(name, dict(edge=0.5), unfrozen_ok=True)["report"]
        check("header is stamped UNREGISTERED", "UNREGISTERED RESULT" in forced)
        check("header does NOT claim pre-registered",
              "PRE-REGISTERED RESULT" not in forced, forced.splitlines()[0])
        check("verdict line is marked",
              "VERDICT (NOT A REGISTERED RESULT)" in forced,
              [l for l in forced.splitlines() if "VERDICT" in l])
        check("frozen is False", mod.grade(name, dict(edge=0.5),
                                           unfrozen_ok=True)["frozen"] is False)

        # and the frozen report is the clean one, so the two are told apart by the text
        commit_bar(work, name)
        _run("git", "push", cwd=work)
        clean = mod.grade(name, dict(edge=0.5))["report"]
        check("frozen report is not stamped", "UNREGISTERED" not in clean)
        check("frozen report claims pre-registered", "PRE-REGISTERED RESULT" in clean)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [12] mutation: disable freeze()'s post-push re-check -> a push that reports success
#      while landing nothing is believed, and freeze() returns claiming the bar is frozen.
#      Added 2026-09-02: generated mutation testing found this branch had no test, which is
#      pointed, because the branch exists precisely to distrust a success message.
def test_freeze_verifies_the_push_actually_landed():
    print("[12] freeze() does not take git push's word for it")
    root, work, bare, mod = sandbox()
    try:
        name = register_quietly(mod)

        # A push that returns 0 and does nothing. This is the failure the re-check exists
        # for and it cannot be produced with a real remote, so _git_run is stubbed for the
        # push verb only -- every other git call still runs for real, which is what makes
        # the resulting state genuinely "committed but not pushed" rather than a mock.
        real_run = mod._git_run

        class _OK(object):
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(*args, **kw):
            return _OK() if args and args[0] == "push" else real_run(*args, **kw)

        mod._git_run = fake_run
        raised = None
        try:
            quiet(mod.freeze, name)
        except RuntimeError as exc:
            raised = str(exc)
        finally:
            mod._git_run = real_run

        check("freeze refuses to report a bar frozen on an unverified push",
              raised is not None, "returned instead of raising")
        check("...and says the push claimed success", bool(raised)
              and "push reported success" in raised, repr(raised)[:110])
        check("...and the bar really is still not pushed",
              mod.freeze_state(name)[0] != "pushed", mod.freeze_state(name))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# [13] mutation: drop the n_trials floor in register() -> a bar is registered declaring
#      zero trials, and n_trials feeds the deflated Sharpe.
def test_register_refuses_zero_trials():
    print("[13] register() refuses a zero trial count")
    root, work, bare, mod = sandbox()
    try:
        for bad in (0, -3):
            raised = None
            try:
                quiet(mod.register, "t%s" % bad, hypothesis="h",
                      criteria=[("x", ">", 0)], n_trials=bad)
            except ValueError as exc:
                raised = str(exc)
            check("n_trials=%r is refused" % bad, raised is not None,
                  "registered anyway")
        check("...and the message says what to do instead",
              "say 1" in (raised or ""), repr(raised)[:90])
        # and 1 really is allowed, or the guard is just an off switch
        rec = quiet(mod.register, "ok1", hypothesis="h", criteria=[("x", ">", 0)],
                    n_trials=1)
        check("n_trials=1 is allowed through", rec["n_trials"] == 1, rec.get("n_trials"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    for t in (test_uncommitted, test_committed_not_pushed, test_pushed,
              test_amend_after_push_is_caught, test_no_upstream, test_freeze_pushes,
              test_freeze_is_scoped, test_failed_push_raises,
              test_committed_key_compatible, test_edit_after_push_is_caught,
              test_escape_hatch_cannot_look_clean,
              test_freeze_verifies_the_push_actually_landed,
              test_register_refuses_zero_trials):
        t()
    print()
    if FAILURES:
        print(str(len(FAILURES)) + " FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all prereg freeze tests passed")
