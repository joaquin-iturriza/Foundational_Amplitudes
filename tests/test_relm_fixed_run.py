"""relm_delta.cell_delta finds a fixed run (hp -1, <cell>_lad), keyed runs__<sweep> by eval_delta.py (the 2026-12-14 miss:
every _lad cell read 'no evaluation')."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "transfer"))
import relm_delta as R  # noqa: E402


def test_fixed_run_key():
    d = np.full(4, 0.01, dtype=np.float32)
    R.DELTA["runs__tp3_x_ee_Za_d8_lad"], R.META["runs__tp3_x_ee_Za_d8_lad"] = d, 1.0e-4
    assert R.cell_delta((1.0e-4, "tp3_x_ee_Za_d8_lad", -1), "c") is d
    assert R.cell_delta((1.0e-4, "tp3_x_ee_Za_d7_lad", -1), "c2") is None and R.SKIPPED[-1] == ("c2", "no evaluation")


if __name__ == "__main__":
    test_fixed_run_key(); print("ok")
