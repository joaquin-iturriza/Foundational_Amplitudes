"""tools/subset_pool.select: the ymin cut keeps only rows at or above it, draws n of them, refuses when fewer pass."""
import os
import sys

import numpy as np
import pytest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")]
import subset_pool as S  # noqa: E402


def test_select(monkeypatch):
    y = np.linspace(0, 0.2, 1000)
    monkeypatch.setattr(S, "smallest_invariant", lambda rows: y)
    rows = np.zeros((1000, 3))
    idx = S.select(rows, "ymin:0.05", 300, 0)
    assert len(idx) == 300 and len(set(idx)) == 300 and np.all(np.diff(idx) > 0) and y[idx].min() >= 0.05
    r = S.select(rows, "random", 300, 0)
    assert len(set(r)) == 300 and (y[r] < 0.05).any()
    with pytest.raises(SystemExit):
        S.select(rows, "ymin:0.19", 300, 0)


def test_cut_sidecars(tmp_path):
    src, out = str(tmp_path / "a.npy"), str(tmp_path / "b.npy")
    np.save(str(tmp_path / "a.alphas.npy"), np.arange(10.0))
    S.cut_sidecars(src, out, np.array([1, 4, 7]), 10)
    assert np.array_equal(np.load(str(tmp_path / "b.alphas.npy")), [1.0, 4.0, 7.0])
    assert not os.path.exists(str(tmp_path / "b.aqcdup.npy"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
