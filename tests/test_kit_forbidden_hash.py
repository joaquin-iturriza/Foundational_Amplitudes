#!/usr/bin/env python3
"""tools/kit_forbidden.py: a git hash shaped like a decimal (74359e419) passes when its exponent overflows a double;
every other such token, and real exponents, are still refused (fail-closed).
Run: python3 tests/test_kit_forbidden_hash.py"""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import kit_forbidden as kf  # noqa: E402

FN = "analysis/kit_twoloop_data/x.py"


def test_hash_passes():
    assert not kf.unsourced(FN, "drawn at 74359e419 two-loop")   # 10^419: no double, so no value


def test_exponents_still_refused(monkeypatch):
    monkeypatch.setattr(kf, "generic_ok", lambda: set())  # 1e-5 is a reviewed generic tolerance in the real list
    for v in ("2.5e3", "1e-5", "3E+04", "1e12", "1000000e5", "12345e6", "1e308"):
        assert kf.unsourced(FN, "value %s two-loop" % v), v


if __name__ == "__main__":
    test_hash_passes(); print("ok (run the rest with pytest)")
