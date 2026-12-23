"""kit41_read values(): dropped seeds in any order, a missing run refused, seed 42 kept for the reproduction ratio."""
import os, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_benchmark"))
import kit41_read as k  # noqa: E402


def coll(arms, missing=()):
    m = [{"lnmed": float(v), "mse": float(v)} for v in (1, 2, 4)]
    F = [{"lnmed": [float(v)] * 2, "mse": [float(v)] * 2} for v in (1, 2, 4)]
    return {"missing": list(missing), "bulk": {a: m for a in arms}, "core": {"arms": {a: m for a in arms}},
            "fams": {"soft_x": {"all": {"x": [1e-7, 1e-6], "arms": {a: F for a in arms}}}}}


def stub(monkeypatch, missing=()):
    new = {k.TTG: coll(("final", "factor_1668", "factor_0353"), missing), k.UUGG: coll(("slim_ft",))}
    monkeypatch.setattr(k, "load", lambda f: new if "kit41" in f else {k.UUGG: coll(("slimR_A",))})


@pytest.mark.parametrize("drop", [["factor_1668:42", "factor_1668:43"], ["factor_1668:43", "factor_1668:42"]])
def test_drops(monkeypatch, drop):
    stub(monkeypatch)
    V, full = k.values("lnmed", drop)
    assert V[k.TTG]["factor_1668"]["bulk"] == [4.0] and np.array_equal(V[k.TTG]["factor_1668"]["soft_x"][1], [[4.0, 4.0]])
    assert V[k.TTG]["final"]["bulk"] == [1.0, 2.0, 4.0] and full[k.TTG]["factor_1668"]["bulk"][0] == 1.0


def test_refuses(monkeypatch):
    stub(monkeypatch, missing=["a run"])
    with pytest.raises(AssertionError):
        k.values("lnmed", [])
    stub(monkeypatch)
    with pytest.raises(AssertionError):
        k.values("lnmed", ["finall:42"])
