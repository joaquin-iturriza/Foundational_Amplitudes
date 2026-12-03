"""sweep_manager._pool_present: a stored pool, a stub beside a memmap cache, or a load-time mixture whose source pools
are built counts as present; a mixture missing its control pool does not (catalog_case, 2026-12-03)."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sweep_manager  # noqa: E402


def _fakes(tmp, monkeypatch):
    built = set()
    dg = types.SimpleNamespace(_is_cached=lambda out, rid: out in built, dest_for_role=lambda r: str(tmp))
    mg = types.SimpleNamespace(
        recipe_id=lambda r: r["id"],
        variable_energy_recipe=lambda *a, **k: {"id": "ctrl", "sampling": {}},
        recipe_output_path=lambda r, d: os.path.join(d, r["id"] + ".npy"),
        default_share_pools=lambda src, role, seed: [("dsh", {"id": "dsh"}, os.path.join(str(tmp), "dsh.npy"))])

    class Swap:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setitem(sys.modules, "mix_compose", types.SimpleNamespace(_Swap=Swap, control_config=lambda n: {}))
    return built, dg, mg


def test_pool_present(tmp_path, monkeypatch):
    built, dg, mg = _fakes(tmp_path, monkeypatch)
    p = {"name": "x", "sqrts": [10, 20]}
    plain = {"id": "plain", "sampling": {}}
    mix = {"id": "mix", "sampling": {"f_default": 0.5, "default_source": "dsh"}}
    out = lambda r: os.path.join(str(tmp_path), r["id"] + ".npy")
    call = lambda r: sweep_manager._pool_present(dg, mg, r, p, 10, "train", 42, out(r))
    assert not call(plain)
    built.add(out(plain)); assert call(plain)
    # a stub beside its recipe sidecar stands for an absent pool
    stub = {"id": "stubbed", "sampling": {}}
    open(out(stub) + ".recipe.json", "w").write("{}")
    import hashlib
    sha = hashlib.sha256(b"{}").hexdigest()
    json.dump({"recipe_sha256": sha, "identity": [], "shape": [1, 1]}, open(out(stub) + ".identity.json", "w"))
    assert call(stub)
    # a mixture: present only once both its control pool and its default source are
    assert not call(mix)
    built.add(os.path.join(str(tmp_path), "ctrl.npy")); assert not call(mix)
    built.add(os.path.join(str(tmp_path), "dsh.npy")); assert call(mix)
