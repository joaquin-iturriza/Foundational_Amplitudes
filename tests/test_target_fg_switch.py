"""data.target_physics_fg (fg_preproc, port of supriodubey/FM_Amp_branch_c 21fba5a0e, extended to catalog_v4): with
the switch on, _physics_logF returns -ln F_g of tools/target_fg.py built on the run's own F_R; a process F_g does not
define (no sidecar) keeps F_R; a sidecar whose legs come in another order than the event slots (catalog_v4's e+ e-)
gives the same F_g as one in slot order; a run off F_R's catalogue settings is refused; the processes that keep F_R are
listed (_fg_fallback, for data_stats.json and the results)."""
import json
import math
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


def test_no_sidecar_refused():
    """D919: no process keeps F_R inside an F_g run"""
    p, a = _events(), np.full(4, 0.118)
    with pytest.raises(target_fg.NoFg, match="every process"):
        _exp(True)._physics_logF(NAME, p, alphas=a)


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
    with pytest.raises(target_fg.NoFg, match="no physical one-loop diagram"):      # its only diagram has a ghost line
        target_fg.load_process("l", registry_pdgs=slots, path=str(a))


def _gg_hh(path, goldstone=False, bloop=False):
    """g g -> H H through a quark triangle and an s-channel H (a loop-induced sidecar: loop diagrams only, loop
    lines flagged); goldstone: a second diagram with a Goldstone line; bloop: a second one with a b loop"""
    ext = [{"number": i + 1, "pdg": q, "state": "in" if i < 2 else "out"} for i, q in enumerate((21, 21, 25, 25))]

    def diagram(qk, extra=None):
        nodes = [{"kind": "external", "leg_number": i + 1} for i in range(4)] + [{"kind": "vertex"}] * 4
        edges = [{"u": 0, "v": 4, "pdg": 21, "external": True}, {"u": 1, "v": 5, "pdg": 21, "external": True},
                 {"u": 2, "v": 7, "pdg": 25, "external": True}, {"u": 3, "v": 7, "pdg": 25, "external": True},
                 {"u": 4, "v": 5, "pdg": qk, "external": False, "in_loop": True},
                 {"u": 5, "v": 6, "pdg": qk, "external": False, "in_loop": True},
                 {"u": 6, "v": 4, "pdg": qk, "external": False, "in_loop": True},
                 {"u": 6, "v": 7, "pdg": extra or 25, "external": False, "in_loop": False}]
        return {"nodes": nodes, "edges": edges, "diagram_type": "loop"}
    dg = [diagram(6)] + ([diagram(6, 251)] if goldstone else []) + ([diagram(5)] if bloop else [])
    json.dump({"n_subprocesses": 1, "subprocesses": [{"external": ext, "diagrams": dg}]}, open(path, "w"))


def test_loop_induced(tmp_path):
    """a loop-induced process: one-loop diagrams in unitary gauge (a Goldstone line drops its diagram), all vertices'
    couplings times (16 pi^2)^-2, the propagators of the lines off the loop only; external gluons: R times the mean"""
    a = tmp_path / "gghh.json"
    _gg_hh(a, goldstone=True)
    slots = (21, 21, 25, 25)
    card = target_fg.process_card({"beam_masses": {}})          # catalog_v4: MT = ymt = 172.5
    proc = target_fg.load_process("gghh", registry_pdgs=slots, path=str(a), card=card)
    assert proc["loop_induced"] and proc["has_gluon"] and len(proc["diagrams"]) == 1
    (dg,) = proc["diagrams"]
    assert [ln[0] for ln in dg["lines"]] == [25]                # the s-channel H; the top lines are on the loop
    lc2 = 2 * math.log(172.5 / target_fg.VEV) + 2 * math.log(3 * target_fg.MH ** 2 / target_fg.VEV) \
        - 2 * math.log(16 * math.pi ** 2)
    assert dg["ngs"] == 2 and dg["ndim"] == 1 and abs(dg["lc2"] - lc2) < 1e-12
    p, al = _events(m=125.0), np.full(4, 0.118)
    shat = (2 * 500.0) ** 2
    prop = -np.log(((shat - 125.0 ** 2) ** 2 + (125.0 * target_fg.WIDTH[25]) ** 2) / shat ** 2)    # w = 2
    want = lc2 + 2 * np.log(4 * np.pi * 0.118) - np.log(shat) + prop
    np.testing.assert_allclose(target_fg.log_X(p, al, proc), want, rtol=1e-12)


def test_zero_coupling_drops_diagram(tmp_path):
    """the five-flavour card has no b Yukawa: a b-loop diagram is not in the generated |M|^2; with b Yukawa it counts"""
    a = tmp_path / "gghh_b.json"
    _gg_hh(a, bloop=True)
    slots = (21, 21, 25, 25)
    v4 = target_fg.load_process("v4", registry_pdgs=slots, path=str(a), card=target_fg.process_card({"beam_masses": {}}))
    dan = target_fg.load_process("dan", registry_pdgs=slots, path=str(a), card=target_fg.process_card(None))
    assert len(v4["diagrams"]) == 1 and len(dan["diagrams"]) == 2


def test_process_card():
    """the generator's card: catalog_daniel's constants, catalog_v4's top and massless b, a heavy-quark variant's mass,
    Yukawa and width from its recipe physics"""
    c0 = json.loads(target_fg.process_card(None))
    assert c0["mass"]["6"] == 173.0 and c0["mass"]["5"] == 4.7
    c4 = json.loads(target_fg.process_card({"beam_masses": {}}))
    assert c4["mass"]["6"] == c4["yukawa"]["6"] == 172.5 and c4["mass"]["5"] == c4["yukawa"]["5"] == 0.0
    ch = json.loads(target_fg.process_card({"beam_masses": {}}, {"masses": {6: 300.0}, "widths": {6: 8.729709}}))
    assert ch["mass"]["6"] == ch["yukawa"]["6"] == 300.0 and ch["width"]["6"] == 8.729709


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


def test_features_key_follows_card():
    """the F_g features key moves with a process's card (a heavy-quark variant's mass), not only target_fg.py"""
    import types
    import data_mmap
    spec = {"name": "x", "base": "v4_gg_ttx"}
    e0 = types.SimpleNamespace(_recipe_specs=[spec])
    e1 = types.SimpleNamespace(_recipe_specs=[{**spec, "physics": {"masses": {6: 300.0}, "widths": {6: 8.729709}}}])
    assert data_mmap._fg_key(e0, ["x"]) != data_mmap._fg_key(e1, ["x"])
    assert data_mmap._fg_key(e0, ["x"]) == data_mmap._fg_key(types.SimpleNamespace(_recipe_specs=[dict(spec)]), ["x"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_one_rule(tmp_path):
    """data.target_physics_fg_one_rule on d d~ -> Z Z (t and u channel, no gluon): R's rule without a gluon, so F = U R
    c_d with the quark line left to R (F_g holds its propagator); with an external gluon the flag changes nothing"""
    ed = lambda u, v, q, x: {"u": u, "v": v, "pdg": q, "external": x}
    nd = [{"kind": "external", "leg_number": i} for i in (1, 2, 3, 4)] + [{"kind": "vertex"}] * 2
    dg = lambda a, b: {"nodes": nd, "edges": [ed(0, 4, 1, True), ed(1, 5, -1, True), ed(a, 4, 23, True), ed(b, 5, 23, True),
                                              ed(4, 5, 1, False)]}
    ext = [{"number": 1, "pdg": 1, "state": "in"}, {"number": 2, "pdg": -1, "state": "in"},
           {"number": 3, "pdg": 23, "state": "out"}, {"number": 4, "pdg": 23, "state": "out"}]
    f = tmp_path / "dc_ddx_zz.diagrams.json"
    f.write_text(json.dumps({"n_subprocesses": 1, "subprocesses": [{"external": ext, "diagrams": [dg(2, 3), dg(3, 2)]}]}))
    p, al = _events(), np.full(4, 0.118)

    def F(**kw):
        e = _exp(True, **kw)
        e._slot_pdgs_by_name = {NAME: [1, -1, 23, 23]}
        e._resolve_diagram_path = lambda d, n: str(f)
        return e, -e._physics_logF(NAME, p, alphas=al)
    e, one = F(target_physics_fg_one_rule=True)
    _, fg = F()
    lc2 = 2 * target_fg.vertex_log_c2([1, 1, 23])[0]
    uci = target_fg._units_colour_iden(e, NAME, p, [1, -1, 23, 23], 1, 0)     # R = s / s_(d d~) = 1
    np.testing.assert_allclose(one, uci + lc2, rtol=1e-12)
    assert np.ptp(fg - one) > 0.1
