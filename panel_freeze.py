#!/usr/bin/env python
"""panel_freeze -- write the price panel to disk once, then grade off the frozen copy.

WHY
---
Measured 2026-08-31: two identical swing_lab.load_panel(3) calls returned the
SAME shape (751 x 544) and the SAME 402,904 non-null cells but DIFFERENT
SHA-256. yfinance serves different VALUES for the same ticker-dates across
calls. The ticker set was stable, the download-missing set was stable, and
swing_lib.run_family is deterministic on a fixed panel (3 reps identical), so
the instability is in the price data and nowhere else.

Across three 3y shakeouts that moved cell Sharpes by up to ~0.7 against a 0.10
criterion bar. A pre-registered grade cannot rest on a panel that does not
reproduce, so a graded run reads a frozen panel or it does not run.

WHAT IS AND IS NOT FROZEN
-------------------------
Frozen: opens, closes, volumes, irx -- everything that crosses the network.
Not frozen: `members`, which swing_lab recomputes from closes.index and
closes.columns through universe.pit_filter. It is a pure function of the frozen
data, so freezing it would store a derivable thing and invite the two copies to
disagree.

THE MANIFEST IS THE POINT
-------------------------
Each file's SHA-256 is recorded at freeze time and verified at thaw time. A
frozen panel that has been edited, truncated or partially rewritten fails loudly
instead of grading quietly. Put the manifest sha in the registration and the
graded number becomes checkable by anyone who still has the directory.
"""
import hashlib
import io
import json
import os

import pandas as pd

REPORTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
FRAMES = ("opens", "closes", "volumes")
MANIFEST = "manifest.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def freeze(opens, closes, volumes, irx, out_dir, years=None, window=None):
    """Write the panel and a SHA manifest. Returns the manifest dict."""
    os.makedirs(out_dir, exist_ok=True)
    for name, frame in zip(FRAMES, (opens, closes, volumes)):
        with io.open(os.path.join(out_dir, name + ".csv"), "w",
                     encoding="utf-8", newline="") as fh:
            frame.to_csv(fh)
    with io.open(os.path.join(out_dir, "irx.csv"), "w",
                 encoding="utf-8", newline="") as fh:
        irx.to_frame("irx").to_csv(fh)

    files = sorted(f for f in os.listdir(out_dir) if f.endswith(".csv"))
    man = {
        "years": years,
        "window": window,
        "shape": list(closes.shape),
        "n_non_null_closes": int(closes.notna().sum().sum()),
        "files": {f: _sha256(os.path.join(out_dir, f)) for f in files},
    }
    man["panel_sha"] = hashlib.sha256(
        json.dumps(man["files"], sort_keys=True).encode("utf-8")).hexdigest()
    with io.open(os.path.join(out_dir, MANIFEST), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(man, indent=2) + "\n")
    return man


def thaw(out_dir):
    """Read a frozen panel, verifying every SHA. Returns (opens, closes, volumes, irx)."""
    mpath = os.path.join(out_dir, MANIFEST)
    if not os.path.exists(mpath):
        raise SystemExit("no manifest at %s; refusing to grade an unverifiable panel"
                         % mpath)
    man = json.load(io.open(mpath, encoding="utf-8"))

    for fname, want in sorted(man["files"].items()):
        got = _sha256(os.path.join(out_dir, fname))
        if got != want:
            raise SystemExit(
                "FROZEN PANEL CORRUPT: %s sha %s, manifest says %s. The panel a "
                "grade rests on has changed since it was frozen. Refusing to run."
                % (fname, got[:16], want[:16]))

    def _read(name):
        return pd.read_csv(os.path.join(out_dir, name + ".csv"),
                           index_col=0, parse_dates=True)

    opens, closes, volumes = (_read(n) for n in FRAMES)
    irx = _read("irx")["irx"]

    if list(closes.shape) != man["shape"]:
        raise SystemExit("frozen closes shape %s != manifest %s"
                         % (list(closes.shape), man["shape"]))
    print("frozen panel OK: %s, panel_sha %s" % (man["shape"], man["panel_sha"][:16]))
    return opens, closes, volumes, irx


def panel_sha(out_dir):
    """The manifest's panel_sha, for pinning into a registration."""
    return json.load(io.open(os.path.join(out_dir, MANIFEST), encoding="utf-8"))["panel_sha"]
