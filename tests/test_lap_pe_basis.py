"""Laplacian-PE basis (extrap_explain step 5): a read takes the basis the network trained with, never this CPU's."""
import os
import sys
import tempfile

import numpy as np
import pytest
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import diagram_encoder_llm4lhc as dge  # noqa: E402

STAR = np.zeros((6, 6), bool)          # 2 -> 2 s-channel: legs 0,1 on vertex 4, legs 2,3 on vertex 5 (degenerate)
for i, j in ((0, 4), (1, 4), (2, 5), (3, 5), (4, 5)):
    STAR[i, j] = STAR[j, i] = True


def setup_function():
    dge.LAP_PE_TABLE.clear()


def test_strict_scope_refuses_a_graph_outside_the_tables():
    with dge.lap_pe_scope(strict=True):
        with pytest.raises(dge.LapPEMissing):
            dge.laplacian_pe(STAR, 8)
    dge.laplacian_pe(STAR, 8)          # outside a scope (off-shellness masks): computed, never refused


def test_table_hit_is_served_and_recorded():
    fake = np.full((6, 8), 0.5, np.float32)
    dge.LAP_PE_TABLE[dge.lap_pe_key(STAR)] = fake
    with dge.lap_pe_scope(strict=True) as served:
        assert np.array_equal(dge.laplacian_pe(STAR, 8), fake)
    assert list(served) == [dge.lap_pe_key(STAR)]


def test_ours_encoder_goes_through_the_same_table():
    from diagram_graphs import _laplacian_pe
    with dge.lap_pe_scope(strict=True):
        with pytest.raises(dge.LapPEMissing):
            _laplacian_pe(STAR.astype(float), 8)
    with dge.lap_pe_scope(strict=False) as served:
        pe = _laplacian_pe(STAR.astype(float), 8)
    assert pe.shape == (6, 8) and list(served) == ["ours8:" + dge.lap_pe_key(STAR)]


def test_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        t = {dge.lap_pe_key(STAR): np.arange(48, dtype=np.float32).reshape(6, 8), "k4:x": np.ones((2, 4), np.float32)}
        dge.save_lap_pe_table(os.path.join(d, "b.npz"), t, {"cpu": "x"})
        back = dge.load_lap_pe_table(os.path.join(d, "b.npz"))
        assert set(back) == set(t) and all(np.array_equal(back[k], t[k]) for k in t)


def _stub(run_dir, train, ft=None, impl="llm4lhc", **model):
    from experiment import AmplitudeExperiment
    s = type("S", (), {})()
    s.cfg = OmegaConf.create({"run_dir": run_dir, "train": train, "fine_tune": {"pretrained_path": ft},
                              "model": {"lap_pe_tables": [], **model}})
    return lambda: AmplitudeExperiment._lap_pe_basis(s, impl)


def test_training_records_its_basis_and_a_read_reuses_it():
    with tempfile.TemporaryDirectory() as d:
        with _stub(d, True)():
            pe = dge.laplacian_pe(STAR, 8)
        assert os.path.exists(os.path.join(d, "lap_pe_basis.npz"))
        dge.LAP_PE_TABLE.clear()
        with _stub(d, False)():        # an eval-only re-read in the run's directory: its own basis, strict
            assert np.array_equal(dge.laplacian_pe(STAR, 8), pe)


def test_read_without_recorded_basis_or_table_is_refused():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(RuntimeError, match="records no Laplacian basis"):
            with _stub(d, False)():
                pass
        with pytest.raises(FileNotFoundError):
            with _stub(d, False, lap_pe_tables=[os.path.join(d, "missing.npz")], lap_pe_legacy_parent=True)():
                pass



def _parent_with_basis(d, pe, table_pe):
    """a parent run dir whose lap_pe_basis.npz served `pe` for STAR, and a table giving `table_pe` for it"""
    key = dge.lap_pe_key(STAR)
    os.makedirs(os.path.join(d, "parent", "models"))
    dge.save_lap_pe_table(os.path.join(d, "parent", "lap_pe_basis.npz"), {key: pe}, {"cpu": "x", "tables": []})
    dge.save_lap_pe_table(os.path.join(d, "table.npz"), {key: table_pe}, {})
    return os.path.join(d, "parent", "models", "model_run0_best.pt"), os.path.join(d, "table.npz")


def test_parent_basis_wins_over_an_agreeing_table():
    with tempfile.TemporaryDirectory() as d:
        pe = np.full((6, 8), 0.25, np.float32)
        ft, tab = _parent_with_basis(d, pe, pe + 1e-7)
        with _stub(os.path.join(d, "run"), False, ft=ft, lap_pe_tables=[tab])():
            assert np.array_equal(dge.laplacian_pe(STAR, 8), pe)


def test_sigma_stage_read_takes_its_root_runs_basis():
    # swaptth 2026-12-02: <run>/sigma_stage/models links to <run>/models and records no basis of its own
    with tempfile.TemporaryDirectory() as d:
        pe = np.full((6, 8), 0.25, np.float32)
        _parent_with_basis(d, pe, pe)
        os.makedirs(os.path.join(d, "parent", "sigma_stage"))
        os.symlink("../models", os.path.join(d, "parent", "sigma_stage", "models"))
        ft = os.path.join(d, "parent", "sigma_stage", "models", "model_run0_best.pt")
        with _stub(os.path.join(d, "run"), False, ft=ft)():
            assert np.array_equal(dge.laplacian_pe(STAR, 8), pe)


def test_table_disagreeing_with_parent_basis_is_refused():
    with tempfile.TemporaryDirectory() as d:
        pe = np.full((6, 8), 0.25, np.float32)
        ft, tab = _parent_with_basis(d, pe, -pe)          # one key, the other sign: another LAPACK kernel's basis
        with pytest.raises(RuntimeError, match="differ from the loaded tables"):
            with _stub(os.path.join(d, "run"), False, ft=ft, lap_pe_tables=[tab])():
                pass


def test_own_basis_with_a_changed_table_is_refused():
    with tempfile.TemporaryDirectory() as d:
        tab = os.path.join(d, "table.npz")
        dge.save_lap_pe_table(tab, {dge.lap_pe_key(STAR): np.ones((6, 8), np.float32)}, {})
        with _stub(d, True, lap_pe_tables=[tab])():
            dge.laplacian_pe(STAR, 8)
        dge.save_lap_pe_table(tab, {dge.lap_pe_key(STAR): np.ones((6, 8), np.float32)}, {"changed": 1})
        dge.LAP_PE_TABLE.clear()
        with pytest.raises(RuntimeError, match="missing or changed"):
            with _stub(d, False, lap_pe_tables=[tab])():
                pass

def test_moved_table_is_found_by_its_content(monkeypatch):
    """a basis recorded with a table at one site's path reads on another site, where the same table lies elsewhere"""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "a")); os.makedirs(os.path.join(d, "b", "lap_pe"))
        tab = os.path.join(d, "a", "table.npz")
        dge.save_lap_pe_table(tab, {dge.lap_pe_key(STAR): np.ones((6, 8), np.float32)}, {})
        with _stub(d, True, lap_pe_tables=[tab])():
            pe = dge.laplacian_pe(STAR, 8)
        moved = os.path.join(d, "b", "lap_pe", "table.npz")
        os.rename(tab, moved)
        for model in ({"lap_pe_tables": [moved]}, {}):     # named in the config, or only in $DATA_DIR/lap_pe
            monkeypatch.setenv("DATA_DIR", os.path.join(d, "b"))
            dge.LAP_PE_TABLE.clear()
            with _stub(d, False, **model)():
                assert np.array_equal(dge.laplacian_pe(STAR, 8), pe)
        dge.save_lap_pe_table(moved, {dge.lap_pe_key(STAR): np.ones((6, 8), np.float32)}, {"changed": 1})
        dge.LAP_PE_TABLE.clear()
        with pytest.raises(RuntimeError, match="missing or changed"):   # moved and changed: still refused
            with _stub(d, False, lap_pe_tables=[moved])():
                pass


def test_ours_parent_without_basis_is_read():
    """an 'ours'-encoder parent trained before the basis files: no table holds ours{k} keys, so it reads with this
    node's PEs (the llm4lhc encoder still refuses, test_read_without_recorded_basis_or_table_is_refused)"""
    from diagram_graphs import _laplacian_pe
    with tempfile.TemporaryDirectory() as d:
        with _stub(d, False, impl="ours")():
            assert _laplacian_pe(STAR.astype(float), 8).shape == (6, 8)
        assert not os.path.exists(os.path.join(d, "lap_pe_basis.npz"))   # a read writes no basis into the run it reads


def test_lloca_wrapper_accepts_every_model_key():
    """instantiate(cfg.model) passes every key of config/model/lloca.yaml to the wrapper (lap_pe_tables broke it)."""
    import inspect
    from omegaconf import OmegaConf
    import wrappers
    keys = set(OmegaConf.load(os.path.join(os.path.dirname(__file__), "..", "config", "model", "lloca.yaml"))) - {"_target_"}
    assert keys - set(inspect.signature(wrappers.AmplitudeLLoCaWrapper.__init__).parameters) == set()

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_rebuild_reads_a_legacy_diagram_run_in_the_v100_table(monkeypatch, tmp_path):
    from tools.rebuild_run import legacy_lap_pe
    monkeypatch.setenv("DATA_DIR", "/d")
    cfg = OmegaConf.create({"data": {}, "model": {"use_diagrams": True}})
    legacy_lap_pe(cfg, str(tmp_path))
    assert cfg.model.lap_pe_tables == ["/d/lap_pe/catalog_v4_v100.npz"] and cfg.model.lap_pe_legacy_parent
    (tmp_path / "lap_pe_basis.npz").touch()       # a run that records its basis is left alone
    cfg = OmegaConf.create({"data": {}, "model": {"use_diagrams": True}})
    legacy_lap_pe(cfg, str(tmp_path))
    assert "lap_pe_tables" not in cfg.model
    cfg = OmegaConf.create({"data": {"use_diagrams": True}, "model": {}})   # the flag lives in model., as experiment reads it
    legacy_lap_pe(cfg, str(tmp_path / "x"))
    assert "lap_pe_tables" not in cfg.model


def test_legacy_read_adds_the_kit_table_when_present(monkeypatch, tmp_path):
    from tools.rebuild_run import legacy_lap_pe
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "d"))
    (tmp_path / "d" / "lap_pe").mkdir(parents=True)
    (tmp_path / "d" / "lap_pe" / "kit_hardps_v100.npz").touch()
    cfg = OmegaConf.create({"data": {}, "model": {"use_diagrams": True}})
    legacy_lap_pe(cfg, str(tmp_path))
    assert [os.path.basename(t) for t in cfg.model.lap_pe_tables] == ["catalog_v4_v100.npz", "kit_hardps_v100.npz"]


def test_legacy_read_adds_every_kit_sidecar_table(monkeypatch, tmp_path):
    # the KIT t t~ one-loop graphs (ee_ttbar_nlo) have their own table beside the u u~ g one (job_lap_pe_kit.sh <proc>)
    from tools.rebuild_run import legacy_lap_pe
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "d"))
    (tmp_path / "d" / "lap_pe").mkdir(parents=True)
    for f in ("kit_hardps_v100.npz", "kit_hardps_ee_ttbar_nlo_v100.npz"):
        (tmp_path / "d" / "lap_pe" / f).touch()
    cfg = OmegaConf.create({"data": {}, "model": {"use_diagrams": True}})
    legacy_lap_pe(cfg, str(tmp_path))
    assert [os.path.basename(t) for t in cfg.model.lap_pe_tables] == [
        "catalog_v4_v100.npz", "kit_hardps_ee_ttbar_nlo_v100.npz", "kit_hardps_v100.npz"]
