"""tools/subset_pool.select: the ymin cut keeps only rows at or above it, draws n of them, refuses when fewer pass."""
import json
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
    soft = S.select(rows, "ymax:0.05", None, 0)   # the complement, every passing row (--all)
    assert y[soft].max() < 0.05 and len(soft) + len(S.select(rows, "ymin:0.05", None, 0)) == 1000


def test_cut_sidecars(tmp_path):
    src, out = str(tmp_path / "a.npy"), str(tmp_path / "b.npy")
    np.save(str(tmp_path / "a.alphas.npy"), np.arange(10.0))
    S.cut_sidecars(src, out, np.array([1, 4, 7]), 10)
    assert np.array_equal(np.load(str(tmp_path / "b.alphas.npy")), [1.0, 4.0, 7.0])
    assert not os.path.exists(str(tmp_path / "b.aqcdup.npy"))


def test_val_store_tag_path():
    """An entry's val_store_tag names its val pool's file (subset_pool --role val); train keeps store_tag, test neither."""
    import mg5_pipeline_final as mg
    base = {"name": "ee_ddg_nlo", "sqrts": [25, 1000], "n_train": 30000, "n_val": 3000, "n_test": 5000,
            "sampling": {"mode": "mixture", "virt_mixture": True}}
    paths = {}
    for tags in ({}, {"store_tag": "ymin05", "val_store_tag": "ymin05"}):
        mg.register_recipe_processes([{**base, **tags}])
        paths[bool(tags)] = {r: mg.recipe_output_path(mg.variable_energy_recipe("ee_ddg_nlo", 25.0, 1000.0, 10, role=r,
                                                                                  seed=42), "/d") for r in ("train", "val", "test")}
    assert paths[True]["val"].endswith("_ymin05_amplitudes.npy") and paths[True]["train"].endswith("_ymin05_amplitudes.npy")
    assert paths[True]["test"] == paths[False]["test"] and paths[False]["val"] != paths[True]["val"]
    mg.register_recipe_processes([base])   # tags are the entry's own: dropped when absent
    assert "val_store_tag" not in mg.PROCESSES["ee_ddg_nlo"]


def test_select_all(monkeypatch):
    y = np.linspace(0, 0.2, 1000)
    monkeypatch.setattr(S, "smallest_invariant", lambda rows: y)
    assert np.array_equal(S.select(np.zeros((1000, 3)), "ymin:0.05", None, 0), np.flatnonzero(y >= 0.05))


def test_subset_entry_never_generated(tmp_path):
    """An entry declaring `subset` refuses to generate its tagged pool (it would write an uncut pool under the cut's
    name, repo review 2026-12-10) and refuses a stored one that is not a subset_pool cut."""
    import datagen
    import mg5_pipeline_final as mg
    mg.register_recipe_processes([{"name": "ee_ddg_nlo", "sqrts": [25, 1000], "n_train": 30000, "n_val": 3000,
                                   "n_test": 5000, "store_tag": "ymin05", "val_store_tag": "ymin05",
                                   "subset": {"src": "recipes/ltu_mk_L22ddg.yaml", "select": "ymin:0.05", "seed": 0},
                                   "sampling": {"mode": "mixture", "virt_mixture": True}}])
    try:
        for role in ("train", "val"):
            with pytest.raises(RuntimeError, match="subset_pool.py"):
                datagen.ensure_dataset("ee_ddg_nlo", 25.0, 1000.0, 3000, role, 42, str(tmp_path), require_cache=False)
        rec = mg.variable_energy_recipe("ee_ddg_nlo", 25.0, 1000.0, 3000, role="val", seed=42)
        out = mg.recipe_output_path(rec, str(tmp_path))
        np.save(out, np.zeros((3, 3)))
        json.dump({"recipe_id": "x"}, open(out + ".recipe.json", "w"))
        with pytest.raises(AssertionError, match="derived_from"):
            datagen.ensure_dataset("ee_ddg_nlo", 25.0, 1000.0, 3000, "val", 42, str(tmp_path), require_cache=False)
        json.dump({"recipe_id": "stale", "derived_from": {"subset_of": "src.npy"}}, open(out + ".recipe.json", "w"))
        before = open(out, "rb").read()
        with pytest.raises(RuntimeError, match="not the entry's"):
            datagen.ensure_dataset("ee_ddg_nlo", 25.0, 1000.0, 3000, "val", 42, str(tmp_path), require_cache=False)
        assert open(out, "rb").read() == before   # the stored cut is left untouched
    finally:
        mg.register_recipe_processes([{"name": "ee_ddg_nlo", "sqrts": [25, 1000], "n_train": 50000, "n_val": 5000,
                                       "n_test": 5000, "sampling": {"mode": "mixture", "virt_mixture": True}}])


def test_ensure_dataset_never_overwrites_other_size(tmp_path):
    """An existing 5000-row pool and a request for 3255 (Jean Zay, 2026-12-10): refused, the file byte-identical."""
    import datagen
    import mg5_pipeline_final as mg
    mg.register_recipe_processes([{"name": "ee_ddg_nlo", "sqrts": [25, 1000], "n_train": 50000, "n_val": 5000,
                                   "n_test": 5000, "sampling": {"mode": "mixture", "virt_mixture": True}}])
    out = mg.recipe_output_path(mg.variable_energy_recipe("ee_ddg_nlo", 25.0, 1000.0, 5000, role="val", seed=42), str(tmp_path))
    np.save(out, np.zeros((5000, 3)))
    json.dump({"recipe_id": "old", "n_events": 5000}, open(out + ".recipe.json", "w"))
    before = open(out, "rb").read()
    with pytest.raises(RuntimeError, match="n_events=5000, the request is 3255"):
        datagen.ensure_dataset("ee_ddg_nlo", 25.0, 1000.0, 3255, "val", 42, str(tmp_path))
    assert open(out, "rb").read() == before


def test_experiment_spec_keeps_pool_tags():
    """The experiment's recipe specs carry every pool-location key register_recipe_processes reads: dropping
    val_store_tag and subset made FA-jeanzay-27a8a19b read the uncut val pool at the cut's n_val (2026-12-10)."""
    import inspect
    import experiment
    src = inspect.getsource(experiment.AmplitudeExperiment._resolve_recipe_config)
    for key in ("store_tag", "val_store_tag", "subset"):
        assert f'"{key}": ' in src and f'p.get("{key}"' in src, key


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_require_sidecars(tmp_path):
    """A source with per-event alpha_s and no .alphas.npy is refused (step 34 build FA-jeanzay-13ca6604)."""
    src = str(tmp_path / "p.npy")
    np.save(src, np.zeros((3, 2)))
    S.require_sidecars(src, {})                       # no per-event alpha_s: nothing to cut
    with pytest.raises(SystemExit):
        S.require_sidecars(src, {"per_event_alphas": True})
    np.save(src[:-4] + ".alphas.npy", np.zeros(3))
    S.require_sidecars(src, {"per_event_alphas": True})


def test_tree_pool_without_born(tmp_path, monkeypatch):
    """A tree pool (the dc_ MadEvent train_lhe block, extrap_explain stage B) has no .born.npy: the cut is written
    without one, its rows are n_train of the source's, and no Born sidecar is invented."""
    src, out = str(tmp_path / "src.npy"), str(tmp_path / "out.npy")
    data = np.arange(400, dtype=float).reshape(100, 4)
    np.save(src, data)
    json.dump({"recipe_id": "rid", "physics": {"p": 1}, "effective_seed": 7}, open(src + ".recipe.json", "w"))
    paths = {"a.yaml": (src, {"n_events": 100}), "b.yaml": (out, {"n_events": 30, "store_tag": "mimicB"})}
    monkeypatch.setattr(S, "train_path", lambda y, n, r: paths[y])
    monkeypatch.setattr(S.mg, "write_recipe", lambda o, rec: json.dump(rec, open(o + ".recipe.json", "w")))
    monkeypatch.setattr(sys, "argv", ["x", "--src", "a.yaml", "--dst", "b.yaml", "--name", "dc_x", "--select", "random"])
    S.main()
    got = np.load(out)
    assert len(got) == 30 and {tuple(r) for r in got} <= {tuple(r) for r in data}
    assert not os.path.exists(str(tmp_path / "out.born.npy")) and not os.path.exists(str(tmp_path / "out.born.npy.json"))
    assert json.load(open(out + ".recipe.json"))["derived_from"]["source_recipe_id"] == "rid"
