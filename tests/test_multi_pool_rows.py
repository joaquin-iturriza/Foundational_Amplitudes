"""experiment._multi_pool_rows: a multi-process preds file's pool_row is each event's row in its own pool (the role
concatenates whole pool selections, then shuffles; save_predictions groups the events by process in role order).
    python tests/test_multi_pool_rows.py
"""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import AmplitudeExperiment  # noqa: E402


def test_pool_rows():
    rng = np.random.default_rng(0)
    sizes = {0: 3, 2: 5, 1: 4}                       # pools concatenated in this order (pid 2 before pid 1)
    cat = np.concatenate([np.full(n, p) for p, n in sizes.items()])
    row = np.concatenate([np.arange(n) for n in sizes.values()])   # each concatenated row's place in its pool
    perm = rng.permutation(cat.size)
    ntrain = 7                                       # the test role sits after the train role in the global arrays
    ex = types.SimpleNamespace(_role_perm={"test": perm}, _split_indices={"test": np.arange(ntrain, ntrain + cat.size)},
                               all_process_ids=np.concatenate([np.zeros(ntrain, int), cat[perm]]))
    names, have = ["a", "b", "c"], ["c", "a", "b"]
    got = AmplitudeExperiment._multi_pool_rows(ex, "test", names, have)
    pid = cat[perm]
    want = np.concatenate([row[perm][pid == names.index(n)] for n in have])
    assert np.array_equal(got, want), (got, want)
    assert AmplitudeExperiment._multi_pool_rows(types.SimpleNamespace(_role_perm={}), "test", names, have) is None
    # a pool split in two places of the role is refused
    bad = np.array([0, 1, 0]); ex.all_process_ids = np.concatenate([np.zeros(ntrain, int), bad])
    ex._role_perm = {"test": np.arange(3)}; ex._split_indices = {"test": np.arange(ntrain, ntrain + 3)}
    try:
        AmplitudeExperiment._multi_pool_rows(ex, "test", names, ["a", "b"])
        raise AssertionError("a non-contiguous pool must refuse")
    except AssertionError as e:
        assert "contiguous" in str(e), e


if __name__ == "__main__":
    test_pool_rows()
    print("OK")
