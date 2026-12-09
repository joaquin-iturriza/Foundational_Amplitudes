"""analysis/kit_twoloop/seed_read.py same_rows_d907 (plan kit_twoloop_data step 25): runs drawn by their seed
(experiment._train_rows under data.train_draw=seed) pass; a seed rerun still on the pool's first rows, a draw that does
not nest across D, and a test set that moved are each caught. Synthetic rows, no KIT value."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "kit_twoloop"))
import seed_read as sr  # noqa: E402


def _draw(seed, n, N):   # experiment._train_rows, data.train_draw=seed
    return slice(0, n) if n >= N else np.sort(np.random.default_rng(seed).permutation(N)[:n])


def _run(seed, D, N=500, rows=None, test="t"):
    r = _draw(seed, D, N)
    rows = list(range(N))[r] if isinstance(r, slice) else [int(x) for x in r] if rows is None else rows
    return {"proc": "p", "arm": "ftTLL", "perm": False, "parent": "x", "D": D, "suffix": f"_rerunkbs{seed}",
            "seed": str(seed), "train_draw": "seed", "train_rows": rows, "eval_hash": {"val": "v", "test": test}}


def _cell():
    return [_run(s, D) for s in (42, 43, 44) for D in (100, 300, 500)]


def test_d907_draw_passes():
    assert not any(sr.same_rows_d907(_cell()).values())   # D=500 is the whole pool: seeds share it (D911)


def test_prefix_rerun_caught():
    runs = _cell() + [dict(_run(45, 100), train_rows=list(range(100)), suffix="_rerunkbs45"),
                      dict(_run(46, 100), train_rows=list(range(100)), suffix="_rerunkbs46")]
    assert sr.same_rows_d907(runs)["same_across_seeds"]


def test_not_nested_and_eval_caught():
    runs = _cell()
    runs[0] = dict(runs[0], train_rows=[int(x) for x in _draw(7, 100, 500)])   # seed 42 at D=100 off its draw
    runs[1] = dict(runs[1], eval_hash={"val": "v", "test": "other"})
    bad = sr.same_rows_d907(runs)
    assert bad["not_nested"] and bad["eval_differs"]


if __name__ == "__main__":
    test_d907_draw_passes(); test_prefix_rerun_caught(); test_not_nested_and_eval_caught(); print("ok")
