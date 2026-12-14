"""tools/audit_pools.gate: a pool passes only with a passing stamp written for its current bytes."""
import json, os, sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tools.audit_pools as ap  # noqa: E402


def test_gate_stamp(tmp_path, monkeypatch):
    pool = str(tmp_path / "p_train_amplitudes.npy")
    np.save(pool, np.ones((10, 11)))
    json.dump({"recipe_id": "r1"}, open(pool + ".recipe.json", "w"))
    np.save(str(tmp_path / "p_train_amplitudes.alphas.npy"), np.full(10, 0.118))
    monkeypatch.setattr(ap, "recipe_pools", lambda spec: [("p", "train", pool, {}, 10)])
    assert ap.gate(["x"]) == [(pool, "never audited")]
    json.dump({"ok": True, "key": ap.stamp_key(pool)}, open(pool + ".audit.json", "w"))
    assert ap.gate(["x"]) == []
    np.save(str(tmp_path / "p_train_amplitudes.alphas.npy"), np.full(9, 0.118))   # a sidecar rewritten
    assert ap.gate(["x"]) == [(pool, "changed since its audit")]
    np.save(str(tmp_path / "p_train_amplitudes.alphas.npy"), np.full(10, 0.118))
    a = np.ones((10, 11)); a[0, -1] = 2.0
    np.save(pool, a)                                                                 # labels rewritten, same size
    assert ap.gate(["x"]) == [(pool, "changed since its audit")]
    json.dump({"ok": True, "key": ap.stamp_key(pool)}, open(pool + ".audit.json", "w"))
    np.save(str(tmp_path / "p_train_amplitudes.alphas.npy"), np.full(10, 0.119))   # same size, other values
    assert ap.gate(["x"]) == [(pool, "changed since its audit")]
    json.dump({"ok": False, "key": ap.stamp_key(pool)}, open(pool + ".audit.json", "w"))
    assert ap.gate(["x"]) == [(pool, "audit failed")]
    # fg_preproc 2026-12-14: CC stamps written before 38bb36aa9 (alpha_s keyed [size, mtime]) read as a rewrite
    k = ap.stamp_key(pool); k["alphas"] = [80, 1]
    json.dump({"ok": True, "key": k}, open(pool + ".audit.json", "w"))
    assert ap.gate(["x"]) == [(pool, "stamp of an older audit format (pool bytes unchanged): re-audit")]


def test_spread():
    assert list(ap._spread(1000, 5)) == [0, 250, 500, 749, 999] and list(ap._spread(3, 10)) == [0, 1, 2]


def test_no_backend_is_built(tmp_path, monkeypatch):
    """a process without a compiled standalone fails 'no backend' and nothing is written under WORK_DIR"""
    import mg5_pipeline_final as mg
    import pytest
    monkeypatch.setattr(mg, "WORK_DIR", str(tmp_path))
    tree = next(p for p, c in mg.PROCESSES.items() if c.get("mg5_generate") and c.get("kind") != "virt")
    nlo = next(p for p, c in mg.PROCESSES.items() if c.get("kind") == "virt")
    monkeypatch.delenv("AUDIT_BUILD_DIR", raising=False)
    ap._tree_backend(tree)          # without a build dir nothing is built
    with pytest.raises(LookupError, match="no backend"):
        ap._built_tree(tree)
    with pytest.raises(LookupError, match="no backend"):
        ap._built_virt(nlo)
    assert os.listdir(tmp_path) == []


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
