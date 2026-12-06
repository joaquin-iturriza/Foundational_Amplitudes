#!/usr/bin/env python
"""scratch_read.transfer: the first D reaching the noise floor is tested on the plotted seeds (min), not the band
widened by the parent-seed factor. Run:  .venv-cpu/bin/python tests/test_kit_scratch_read_reach.py"""
import contextlib, io, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "kit_twoloop"))
import scratch_read as sr  # noqa: E402


def test_widened_band_does_not_count():
    # seeds min 0.12 > floor 0.10, but parent factor 2 widens lo to 0.06 <= floor: must report not reached
    C = {("gghh", "ftTL", 100): {42: 0.12, 43: 0.13, 44: 0.14}, ("gghh", "ftT", 100): {42: 0.2, 43: 0.2, 44: 0.2},
         ("gghh", "ftTL", 200): {42: 0.09, 43: 0.13, 44: 0.14}}
    P = {("gghh", 100): {1: 0.4, 2: 0.4, 3: 0.4}}
    sr.cells, sr.noise_floor = (lambda: (C, P)), (lambda: 0.10)
    sr.os.execv = lambda *a: None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sr.transfer()
    fl = json.loads(next(l for l in buf.getvalue().splitlines() if l.startswith("FLOOR "))[6:])
    assert fl["first_D_reaching"] == {"ftTL": 200}, fl


if __name__ == "__main__":
    test_widened_band_does_not_count(); print("ok")
