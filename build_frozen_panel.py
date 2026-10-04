#!/usr/bin/env python
"""Build the frozen 23y panel swing_slate_tradable_2027 grades against.

One long download, written once with a SHA-256 manifest. Everything after this
reads the frozen copy, because yfinance serves different values for the same
ticker-dates across calls (measured 2026-08-31) and a pre-registered grade
cannot rest on a panel that does not reproduce.

Run:  python build_frozen_panel.py
"""
import io
import sys
import warnings

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import panel_freeze
import swing_lab

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--years", type=int, default=swing_lab.YEARS_TRADABLE)
_ap.add_argument("--out", default=None)
_a = _ap.parse_args()

YEARS = _a.years
OUT_DIR = _a.out or ("reports/frozen_panel_swing_slate_tradable_%dy" % YEARS)

print("building the frozen panel: %dy ending %s" % (YEARS, swing_lab.WINDOW_END))
opens, closes, volumes, irx, members = swing_lab.load_panel(YEARS)

man = panel_freeze.freeze(
    opens, closes, volumes, irx, OUT_DIR,
    years=YEARS,
    window="%s to %s" % (
        str((__import__("pandas").Timestamp(swing_lab.WINDOW_END)
             - __import__("pandas").DateOffset(years=YEARS)).date()),
        swing_lab.WINDOW_END),
)

print("\nFROZEN")
print("  dir:        %s" % OUT_DIR)
print("  shape:      %s" % man["shape"])
print("  non-null:   %d closes cells" % man["n_non_null_closes"])
print("  panel_sha:  %s" % man["panel_sha"])
print("\nRecord panel_sha beside any grade produced from this panel.")
