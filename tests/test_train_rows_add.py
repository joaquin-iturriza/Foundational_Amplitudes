"""data.train_rows_add (experiment._train_rows): the sample holds the named pool rows, keeps its size and every other
drawn row but the last-drawn ones; without the key the draw is unchanged; the analysis draws the same rows."""
import json, os, sys, types
import numpy as np
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "ft_edge")]


def _rows(add, N=50000, n=3162, seed=42):
    from experiment import AmplitudeExperiment as E
    cfg = OmegaConf.create({"seed": seed, "data": {"train_draw": "seed", "dataset": ["p"], "train_rows_add": add}})
    return E._train_rows(types.SimpleNamespace(cfg=cfg), N, n)


def test_ignored_nowhere():
    """the key on a run that draws no seeded sample stops it; without the key such a run keeps the pool's first rows"""
    import pytest
    from experiment import AmplitudeExperiment as E
    row = lambda d, seed, add: E._train_rows(types.SimpleNamespace(cfg=OmegaConf.create({"seed": seed, "data": {"train_draw": d, "dataset": ["p"], "train_rows_add": add}})), 100, 10)
    for d, seed in (("prefix", 42), ("seed", None)):
        assert row(d, seed, None) == slice(0, 10)
        with pytest.raises(AssertionError):
            row(d, seed, "rows.json")


def test_rows_added(tmp_path):
    base = _rows(None)
    assert np.array_equal(base, np.sort(np.random.default_rng(42).permutation(50000)[:3162]))
    out = np.setdiff1d(np.arange(50000), base)
    add = [int(base[0]), int(base[5])] + [int(i) for i in out[:23]]
    f = tmp_path / "rows.json"; f.write_text(json.dumps(add))
    r = _rows(str(f))
    assert len(np.unique(r)) == 3162 and np.isin(add, r).all() and (np.diff(r) > 0).all()
    gone = np.setdiff1d(base, r)
    order = np.random.default_rng(42).permutation(50000)[:3162]
    assert len(gone) == 23 and set(gone) == set([x for x in order if x not in add][-23:])
    import s26_edge
    assert np.array_equal(np.sort(s26_edge.filled(42, np.array(add))), r)


def test_rows_are_the_whole_sample(tmp_path):
    """as many named rows as kept: the sample is exactly those rows (loop_transfer_uudd step 44's own-process parent)"""
    add = np.arange(40, 90)
    f = tmp_path / "rows.json"; f.write_text(json.dumps(add.tolist()))
    assert np.array_equal(_rows(str(f), N=100, n=50), add)
