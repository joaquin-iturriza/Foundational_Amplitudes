#!/usr/bin/env python
"""data.drop_properties / data.species_onehot (particle_ids.build_property_matrix; plan qn_embedding's ablation):
  (a) the defaults leave the canonical table bit-identical;
  (b) a dropped column (by name or prefix*) is gone and the rest keep their values; an unmatched name is refused;
  (c) species_onehot gives one token per table row plus the mass columns, padding row all-zero, all rows distinct;
  (d) mass_feature_spec points at the mass column in the built matrix, None when it is dropped;
  (e) under dimensionless inputs with the mass column dropped, the wrapper still takes the log10 sqrt(s_hat) column
      off the order features (it never reaches the backbone).
Run: python tests/test_prop_ablation.py
"""
import _tmpdir  # noqa: F401
import os, sys

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import particle_ids as P  # noqa: E402

CANON = dict(spin_onehot=True, color_onehot=True, is_massless=True, standardize=True, generation_onehot=True)


def test_defaults_unchanged():
    a, na = P.build_property_matrix(**CANON)
    b, nb = P.build_property_matrix(**CANON, drop_properties=(), species_onehot=False)
    assert na == nb and np.array_equal(a, b)


def test_drop():
    a, na = P.build_property_matrix(**CANON)
    b, nb = P.build_property_matrix(**CANON, drop_properties=("baryon_number", "spin_is_*"))
    assert "baryon_number" not in nb and not any(n.startswith("spin_is_") for n in nb)
    assert np.array_equal(b, a[:, [na.index(n) for n in nb]])
    try:
        P.build_property_matrix(**CANON, drop_properties=("no_such_column",))
    except AssertionError:
        pass
    else:
        raise AssertionError("an unmatched drop name was accepted")


def test_species_onehot():
    m, n = P.build_property_matrix(**CANON, species_onehot=True)
    assert n[-2:] == ["log10_mass_gev", "is_massless"] and len(n) == P.GLOBAL_N_ENTRIES - 1 + 2
    assert not m[0].any()
    assert len({tuple(r) for r in m[1:]}) == m.shape[0] - 1
    m2, n2 = P.build_property_matrix(**CANON, species_onehot=True, drop_properties=("log10_mass_gev", "is_massless"))
    assert np.array_equal(m2, np.eye(P.GLOBAL_N_ENTRIES, dtype=np.float32)[:, 1:])


def test_species_onehot_with_d630_default():
    """species_onehot with the D630 drop list builds (drop first, then one-hot); the species_mass table is unchanged"""
    m, n = P.build_property_matrix(**CANON, species_onehot=True, drop_properties=tuple(NEW_DEFAULT))
    m0, n0 = P.build_property_matrix(**CANON, species_onehot=True)
    assert n == n0 and np.array_equal(m, m0)


def test_mass_spec():
    for kw in ({}, {"species_onehot": True}, {"drop_properties": ("baryon_number",)}):
        _, n = P.build_property_matrix(**CANON, **kw)
        assert P.mass_feature_spec(**CANON, **kw)["mass_col"] == n.index("log10_mass_gev")
    assert P.mass_feature_spec(**CANON, drop_properties=("log10_mass_gev",))["mass_col"] is None



NEW_DEFAULT = ["baryon_number", "lepton_number", "spin_is_1.5", "spin_is_2", "spin_overflow", "color_overflow"]


def _child(tmp, parent_data, warm=None):
    """a fine-tune of a parent whose config.yaml holds parent_data (the run config: config/amplitudes.yaml's default)"""
    from omegaconf import OmegaConf
    os.makedirs(os.path.join(tmp, "models"), exist_ok=True)
    OmegaConf.save({"data": parent_data}, os.path.join(tmp, "config.yaml"))
    return OmegaConf.create({"data": {"drop_properties": list(NEW_DEFAULT), "species_onehot": False},
                             "fine_tune": {"pretrained_path": os.path.join(tmp, "models", "model_run0_best.pt")},
                             "warm_start_idx": warm})


def test_config_default_is_d630():
    """config/amplitudes.yaml drops B, L and the four all-zero columns; the canonical table loses exactly those"""
    from omegaconf import OmegaConf
    d = OmegaConf.load(os.path.join(ROOT, "config", "amplitudes.yaml")).data
    assert list(d.drop_properties) == NEW_DEFAULT and d.species_onehot is False
    a, na = P.build_property_matrix(**CANON)
    b, nb = P.build_property_matrix(**CANON, drop_properties=tuple(NEW_DEFAULT))
    assert set(na) - set(nb) == set(NEW_DEFAULT) and b.shape[1] == a.shape[1] - 6


def test_old_parent_keeps_its_table(tmp_path):
    """load test (step 4): a fine-tune of a parent built before the default (no drop_properties in its config.yaml)
    builds the parent's full table, so the parent's particle-encoder weight (in-dim = table width) loads; a parent
    with an ablation table (species_onehot, its own drops) passes those on; a resumed fine-tune (warm_start_idx)
    takes it too"""
    from experiment import resolve_property_keys
    kw = lambda c: dict(drop_properties=tuple(c.data.drop_properties), species_onehot=bool(c.data.species_onehot))
    full = P.build_property_matrix(**CANON)[0].shape[1]
    c = _child(str(tmp_path / "old"), {"spin_onehot": True})
    resolve_property_keys(c)
    assert P.build_property_matrix(**CANON, **kw(c))[0].shape[1] == full
    parent = {"drop_properties": ["log10_mass_gev", "is_massless"], "species_onehot": True}
    c = _child(str(tmp_path / "sp"), parent)
    resolve_property_keys(c)
    assert kw(c) == dict(drop_properties=("log10_mass_gev", "is_massless"), species_onehot=True)
    assert (P.build_property_matrix(**CANON, **kw(c))[0].shape[1]
            == P.build_property_matrix(**CANON, drop_properties=("log10_mass_gev", "is_massless"), species_onehot=True)[0].shape[1])
    c = _child(str(tmp_path / "new"), {"drop_properties": NEW_DEFAULT})
    resolve_property_keys(c)
    assert list(c.data.drop_properties) == NEW_DEFAULT
    c = _child(str(tmp_path / "warm"), {}, warm=0)   # a resumed fine-tune also takes its parent's table
    resolve_property_keys(c)
    assert list(c.data.drop_properties) == [] and c.data.species_onehot is False

class StubNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.w = nn.Parameter(torch.randn(d, 1, generator=torch.Generator().manual_seed(1)))

    def forward(self, fourmomenta, particle_type, mean, std, ptr=None, seq_lens=None, pair_ctx=None, **kw):
        assert particle_type.shape[1] == self.d, (particle_type.shape, self.d)
        return torch.tanh(particle_type) @ self.w + 0.0 * fourmomenta[:, :1]


def test_dimless_without_mass_column():
    from wrappers import AmplitudeLLoCaWrapper
    NORD = 2
    mat, _ = P.build_property_matrix(**CANON, species_onehot=True, drop_properties=("log10_mass_gev", "is_massless"))
    w = AmplitudeLLoCaWrapper(StubNet(16 + NORD), token_size=P.GLOBAL_N_ENTRIES, d_particle_hidden=16)
    w.setup_particle_features(use_pids=False, property_matrix=mat)
    raw = np.asarray(P.GLOBAL_PROPERTY_MATRIX)[:, P.PARTICLE_FEATURE_NAMES.index("log10_mass_gev")]
    w.setup_dimless_mass(None, raw, raw >= -4.0, 0.0, 1.0, 0.0)
    torch.manual_seed(0)
    ptr = torch.tensor([0, 3, 7, 10])
    mom, tok = torch.randn(10, 4), torch.randint(1, P.GLOBAL_N_ENTRIES, (10,))
    o = torch.randn(3, NORD + 1)
    o2 = o.clone(); o2[:, -1] += 3.0
    run = lambda orders: w(mom, tok, 0.0, 1.0, ptr, order_labels=orders).reshape(-1)
    assert torch.equal(run(o), run(o2))



def test_legacy_spin_onehot_false_under_d630_default():
    """step 4 gap: a legacy config with spin_onehot=false (or color_onehot=false) under D630's default drop list
    failed the unmatched-name assert on spin_is_1.5 / color_overflow; those names only an option switched off would
    build are skipped, B and L still dropped, and a misspelt name is still refused"""
    for kw in (dict(CANON, spin_onehot=False), dict(CANON, color_onehot=False), {}):
        a, na = P.build_property_matrix(**kw)
        b, nb = P.build_property_matrix(**kw, drop_properties=tuple(NEW_DEFAULT))
        assert nb == [n for n in na if n not in NEW_DEFAULT] and "baryon_number" not in nb and "lepton_number" not in nb
        assert np.array_equal(b, a[:, [na.index(n) for n in nb]])
    try:
        P.build_property_matrix(**dict(CANON, spin_onehot=False), drop_properties=("spin_is_1.6",))
    except AssertionError:
        pass
    else:
        raise AssertionError("a misspelt drop name was accepted")


def test_resumed_run_keeps_its_own_table(tmp_path):
    """step 4 gap: a run resumed (warm_start_idx set) from config/amplitudes.yaml, as run_trial.py composes a DyHPO
    continuation, took D630's default instead of the table its checkpoint was built with. It now reads its run_dir's
    config.yaml (a key it lacks at the pre-default value), in _init_experiment, before this segment's config.yaml
    overwrites it"""
    from omegaconf import OmegaConf
    import experiment as E
    from experiment import resolve_property_keys
    rd = str(tmp_path / "run")
    os.makedirs(rd)
    OmegaConf.save({"data": {"spin_onehot": True}}, os.path.join(rd, "config.yaml"))   # a pre-D630 run
    c = OmegaConf.create({"data": {"drop_properties": list(NEW_DEFAULT), "species_onehot": False}, "run_dir": rd,
                          "fine_tune": {"pretrained_path": None}, "warm_start_idx": 3})
    resolve_property_keys(c, resumed=True)
    assert list(c.data.drop_properties) == [] and c.data.species_onehot is False
    # the hook: AmplitudeExperiment._init_experiment resolves it while warm_start is set, before full_run's save
    exp = E.AmplitudeExperiment.__new__(E.AmplitudeExperiment)
    exp.cfg = OmegaConf.create({"data": {"drop_properties": list(NEW_DEFAULT), "species_onehot": False},
                                "run_dir": rd, "fine_tune": {"pretrained_path": None}, "warm_start_idx": 3})
    orig = E.BaseExperiment._init_experiment
    try:
        E.BaseExperiment._init_experiment = lambda self: (setattr(self, "warm_start", True), "r")[1]
        assert exp._init_experiment() == "r"
    finally:
        E.BaseExperiment._init_experiment = orig
    assert list(exp.cfg.data.drop_properties) == []
    # a new run (warm_start False) keeps the default
    exp.cfg.data.drop_properties = list(NEW_DEFAULT)
    try:
        E.BaseExperiment._init_experiment = lambda self: (setattr(self, "warm_start", False), "r")[1]
        exp._init_experiment()
    finally:
        E.BaseExperiment._init_experiment = orig
    assert list(exp.cfg.data.drop_properties) == NEW_DEFAULT

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            import inspect, pathlib, tempfile
            fn(*([pathlib.Path(tempfile.mkdtemp())] if inspect.signature(fn).parameters else [])); print(f"  {name}: OK")
    print("all passed")
