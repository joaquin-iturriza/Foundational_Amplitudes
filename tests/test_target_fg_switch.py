"""data.target_physics_fg (fg_preproc, port of supriodubey/FM_Amp_branch_c 21fba5a0e, extended to catalog_v4): with
the switch on, _physics_logF returns -ln F_g of tools/target_fg.py built on the run's own F_R; a process F_g does not
define (no sidecar) keeps F_R; a sidecar whose legs come in another order than the event slots (catalog_v4's e+ e-)
gives the same F_g as one in slot order; a run off F_R's catalogue settings is refused; the processes that keep F_R are
listed (_fg_fallback, for data_stats.json and the results)."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import target_fg  # noqa: E402

NAME = "dc_ddx_zz"


def _events(n=4, E=500.0, m=91.1876):
    k = np.sqrt(E ** 2 - m ** 2)
    p = np.zeros((n, 4, 4))
    for i in range(n):
        c, s = np.cos(0.3 + i), np.sin(0.3 + i)
        p[i] = [[E, 0, 0, E], [E, 0, 0, -E], [E, k * s, 0, k * c], [E, -k * s, 0, -k * c]]
    return p


def _exp(fg, **data):
    e = target_fg._his_exp(NAME)
    e.cfg.data.target_physics_fg = fg
    for k, v in data.items():
        e.cfg.data[k] = v
    e.cfg.model = {"diagrams_dir": "/nonexistent"}
    return e


def test_no_sidecar_keeps_FR():
    p, a = _events(), np.full(4, 0.118)
    np.testing.assert_allclose(_exp(True)._physics_logF(NAME, p, alphas=a), _exp(False)._physics_logF(NAME, p, alphas=a))


def test_fallback_listed():
    e = _exp(True)
    e.cfg.data.dataset = [NAME]
    assert e._fg_fallback() == {NAME: f"{NAME}: no diagram sidecar"}
    assert _exp(False)._fg_fallback() is None


def test_settings_refused():
    with pytest.raises(AssertionError, match="catalogue settings"):
        _exp(True, target_physics_antenna=False)._physics_logF(NAME, _events(), alphas=np.full(4, 0.118))


def _sidecar(path, order):
    """e+ e- -> mu+ mu- through an s-channel photon and Z, the incoming legs numbered in `order`"""
    num = {-11: order.index(-11) + 1, 11: order.index(11) + 1, -13: 3, 13: 4}
    ext = [{"number": num[q], "pdg": q, "state": "in" if abs(q) == 11 else "out"} for q in (-11, 11, -13, 13)]
    diagrams = []
    for b in (22, 23):
        nodes = [{"kind": "external", "leg_number": num[q]} for q in (-11, 11, -13, 13)] + [{"kind": "vertex"}] * 2
        edges = [{"u": 0, "v": 4, "pdg": -11, "external": True}, {"u": 1, "v": 4, "pdg": 11, "external": True},
                 {"u": 2, "v": 5, "pdg": -13, "external": True}, {"u": 3, "v": 5, "pdg": 13, "external": True},
                 {"u": 4, "v": 5, "pdg": b, "external": False}]
        diagrams.append({"nodes": nodes, "edges": edges})
    json.dump({"n_subprocesses": 1, "subprocesses": [{"external": ext, "diagrams": diagrams}]}, open(path, "w"))


def test_loop_diagrams_left_out(tmp_path):
    """a one-loop sidecar: F_g reads its Born trees only; with loop diagrams alone (loop-induced) F_g is undefined"""
    a = tmp_path / "a.json"
    _sidecar(a, [11, -11])
    d = json.load(open(a))
    loop = json.loads(json.dumps(d["subprocesses"][0]["diagrams"][0]))
    loop["diagram_type"] = "loop"     # a gluon loop on the Z line: a vertex the SM table lacks, and no tree split
    loop["edges"].append({"u": 4, "v": 5, "pdg": 82, "external": False})
    slots = (11, -11, -13, 13)
    tree = target_fg.load_process("t", registry_pdgs=slots, path=str(a))
    d["subprocesses"][0]["diagrams"].append(loop)
    json.dump(d, open(a, "w"))
    both = target_fg.load_process("b", registry_pdgs=slots, path=str(a))
    assert len(both["diagrams"]) == len(tree["diagrams"]) == 2
    d["subprocesses"][0]["diagrams"] = [loop]
    json.dump(d, open(a, "w"))
    with pytest.raises(target_fg.NoFg, match="no tree diagram"):
        target_fg.load_process("l", registry_pdgs=slots, path=str(a))


def test_leg_order(tmp_path):
    p = _events()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _sidecar(a, [11, -11])        # slot order
    _sidecar(b, [-11, 11])        # e+ first, as catalog_v4's sidecars
    slots = (11, -11, -13, 13)
    pa = target_fg.load_process("x", registry_pdgs=slots, path=str(a))
    pb = target_fg.load_process("x", registry_pdgs=slots, path=str(b))
    assert pa["pdgs"] == pb["pdgs"] == list(slots)
    al = np.full(4, 0.118)
    np.testing.assert_allclose(target_fg.log_X(p, al, pa), target_fg.log_X(p, al, pb))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
