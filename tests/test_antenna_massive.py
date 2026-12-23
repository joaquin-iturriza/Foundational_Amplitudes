"""data.target_antenna_massive (kit_benchmark step 44): the massive antenna against its limits, the target's round trip,
the refusals, and the key off."""
import os, sys, types
from types import SimpleNamespace
import numpy as np
import pytest
from omegaconf import OmegaConf
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R, os.path.join(R, "tools")]
from experiment import (AmplitudeExperiment as E, check_antenna_massive, iden_log, massive_antenna_log,  # noqa: E402
                        resolve_target_keys)
from kit_ttg import PDGS, SQRTS, bulk, dot, from_top_angle  # noqa: E402

M, S = 172.5, SQRTS ** 2
ON = {"target_physics_factor": True, "target_physics_antenna": True, "target_antenna_massive": True,
      "target_physics_dim_ref": "shat", "target_physics_s0": 1.0, "target_physics_dim_only": True,
      "target_physics_orders": True, "target_physics_iden": True}


def F(ev, pdgs=PDGS):
    return np.exp(massive_antenna_log("x", pdgs, ev))


def soft(x, m=M, n=2000):
    rng = np.random.default_rng(1)
    return from_top_angle(np.full(n, x), rng.uniform(-0.9, 0.9, n), rng.uniform(0, 6.28, n), m, rng)


def test_massless_limit():
    """m -> 0: F_m is the q q~ g antenna [(s - s_qg)^2 + (s - s_q~g)^2]/(s_qg s_q~g), and R's s^2/(s_qg s_q~g) when soft"""
    ev = bulk(4000, 0.05, np.random.default_rng(0))   # s_ig > 0.01 s, so m^2 s/s_ig^2 < 3e-5
    a, b = 2 * dot(ev[:, 2], ev[:, 4]), 2 * dot(ev[:, 3], ev[:, 4])
    assert np.allclose(2 * F(ev), ((S - a) ** 2 + (S - b) ** 2) / (a * b), rtol=2e-4)
    ev = soft(1e-4, m=0.05)
    a, b = 2 * dot(ev[:, 2], ev[:, 4]), 2 * dot(ev[:, 3], ev[:, 4])
    assert np.allclose(F(ev) * a * b / S ** 2, 1, atol=5e-4)


def test_soft_limit():
    """x -> 0: F_m/2 is s times the massive eikonal of the soft gluon off the pair (written with the momenta), error ~ x"""
    for x in (1e-3, 1e-5):
        ev = soft(x)
        t, b, g = ev[:, 2], ev[:, 3], ev[:, 4]
        J = t / dot(t, g)[:, None] - b / dot(b, g)[:, None]   # -J^2 = 2 t.b/(t.g b.g) - m^2/(t.g)^2 - m^2/(b.g)^2
        assert np.allclose(F(ev) / (-S * dot(J, J) / 4), 1, atol=30 * x), x


def test_no_fall_along_the_top():
    """theta = 0: S_m = 0 and F_m/2 is its hard-emission part"""
    rng = np.random.default_rng(2)
    ev = from_top_angle(np.full(500, 0.3), np.full(500, 1 - 1e-12), rng.uniform(0, 6.28, 500), M, rng)
    a, b = 2 * dot(ev[:, 2], ev[:, 4]), 2 * dot(ev[:, 3], ev[:, 4])
    assert np.allclose(F(ev), 0.5 * (a / b + b / a), rtol=1e-6)


def _run(**d):
    f = SimpleNamespace(cfg=OmegaConf.create({"data": dict(ON, **d)}), _slot_pdgs_by_name={"x": PDGS})
    f._orders_of = lambda name: [0, 0, 1, 2]
    f._target_orders_source = lambda: "diagrams"
    f._diagram_born_orders = lambda name: None
    f._iden_log = lambda name: iden_log(PDGS)
    f._antenna_log = types.MethodType(E._antenna_log, f)
    return lambda p: E._physics_logF(f, "x", p, alphas=np.full(len(p), 0.118))


def test_target():
    """in a run's factor only the antenna changes: ln F(on) - ln F(off) = ln[s^2/(s_tg s_t~g)] - ln(F_m/2); the target
    times the inverse factor gives |M|^2 back"""
    ev = bulk(500, M, np.random.default_rng(3))
    a, b = 2 * dot(ev[:, 2], ev[:, 4]), 2 * dot(ev[:, 3], ev[:, 4])
    on, off = _run()(ev), _run(target_antenna_massive=False)(ev)
    assert np.allclose(on - off, np.log(S ** 2 / (a * b)) - np.log(F(ev)), rtol=0, atol=1e-9)
    me2 = np.random.default_rng(4).lognormal(size=500)
    assert np.allclose(np.exp(np.log(me2 * np.exp(on)) - on), me2, rtol=1e-12)


def test_refused():
    ev = bulk(10, M, np.random.default_rng(5))
    for pdgs in ([2, -2, 6, -6, 21], [11, -11, 2, -2, 21], [11, -11, 6, -6, 22], [11, -11, 6, -5, 21]):
        with pytest.raises(AssertionError, match="one heavy pair"):
            F(ev, pdgs)
    cfg = lambda dtype="float64", **d: OmegaConf.create({"data": dict(ON, **d), "training": {"dtype": dtype}})
    check_antenna_massive(cfg())
    with pytest.raises(AssertionError, match="float64"):
        check_antenna_massive(cfg("float32"))
    for bad in ({"target_physics_factor": False}, {"target_physics_antenna": False}, {"target_physics_fg": True},
                {"target_physics_eikonal": True}, {"target_physics_dim_ref": "qperp"}, {"level_file": "x.json"}):
        with pytest.raises(AssertionError):
            check_antenna_massive(cfg(**bad))


def test_keys(tmp_path):
    """off under V/B; a fine-tune takes its parent's value, scoring a saved run (kit_predict through rebuild_run) its own"""
    c = OmegaConf.create({"data": dict(ON, target_over_born=True), "fine_tune": {}, "warm_start_idx": None})
    resolve_target_keys(c)
    assert not c.data.target_antenna_massive
    (tmp_path / "models").mkdir()
    for v in (True, False):
        OmegaConf.save({"data": dict(ON, target_antenna_massive=v)}, tmp_path / "config.yaml")
        c = OmegaConf.create({"data": dict(ON, target_antenna_massive=not v), "warm_start_idx": None,
                              "fine_tune": {"pretrained_path": str(tmp_path / "models" / "best.pt")}})
        resolve_target_keys(c)
        assert c.data.target_antenna_massive is v
