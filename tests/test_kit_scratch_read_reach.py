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
    # transfer() calls cells(key), cells("n") and noise_floor(key=...); patched for this test only (a module-wide
    # replacement leaked into tests/test_kit_twoloop_captions.py run after it)
    import tempfile
    saved = sr.cells, sr.noise_floor, sr.os.execv, sr.STEM, sr.PROC, sr.OUT
    sr.STEM = {"gghh": sr.STEM["gghh"]}   # the one target the synthetic cells hold
    sr.PROC = [x for x in sr.PROC if x[0] == "gghh"]
    sr.OUT = tempfile.mkdtemp()   # never the real figure's spec and caption (once overwritten by this test, 2026-12-08)
    sr.cells = lambda key="med_abs_ln", files="*.jsonl": (C, P) if key != "n" else ({k: {s: 20000 for s in v} for k, v in C.items()}, {})
    sr.noise_floor = lambda **kw: 0.10
    sr.os.execv = lambda *a: None
    try:
        _run(C)
    finally:
        sr.cells, sr.noise_floor, sr.os.execv, sr.STEM, sr.PROC, sr.OUT = saved


def _run(C):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sr.transfer()
    fl = json.loads(next(l for l in buf.getvalue().splitlines() if l.startswith("FLOOR "))[6:])
    assert fl["first_D_reaching"] == {"ftTL": 200}, fl


if __name__ == "__main__":
    test_widened_band_does_not_count(); print("ok")
