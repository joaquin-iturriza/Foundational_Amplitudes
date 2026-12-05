"""data.loop_threshold_inputs (plan loop_r, D821/D828): the two-line cuts of a hand-built one-loop graph, their masks
on an event's slots, and the per-event column s_cut - (2 m_t)^2 with its range filter."""
import json

import numpy as np
from omegaconf import OmegaConf

from diagram_graphs import loop_threshold_cuts
from experiment import AmplitudeExperiment
from tools.dump_diagrams import _flag_loop_edges

MT = 172.5


def _graph(nodes, edges):
    g = {"nodes": [{"kind": "external", "leg_number": n, "pdg": p, "state": st} if n else {"kind": "vertex"}
                   for n, p, st in nodes],
         "edges": [{"u": u, "v": v, "pdg": p, "external": ext} for u, v, p, ext in edges],
         "diagram_type": "loop"}
    _flag_loop_edges(g)
    return g


def _bubble():
    """u u~ > d d~ through an s-channel gluon carrying a top bubble: legs 1-4 on nodes 0-3, vertices 4-7."""
    nodes = [(1, 2, "in"), (2, -2, "in"), (3, 1, "out"), (4, -1, "out")] + [(None, None, None)] * 4
    edges = [(0, 4, 2, True), (1, 4, -2, True), (2, 7, 1, True), (3, 7, -1, True),
             (4, 5, 21, False), (5, 6, 6, False), (6, 5, -6, False), (6, 7, 21, False)]
    return _graph(nodes, edges)


def _triangle():
    """u u~ > z g: an s-channel gluon into a top triangle radiating the Z (leg 3) and the gluon (leg 4)."""
    nodes = [(1, 2, "in"), (2, -2, "in"), (3, 23, "out"), (4, 21, "out")] + [(None, None, None)] * 4
    edges = [(0, 4, 2, True), (1, 4, -2, True), (4, 5, 21, False),
             (5, 6, 6, False), (6, 7, 6, False), (7, 5, 6, False), (2, 6, 23, True), (3, 7, 21, True)]
    return _graph(nodes, edges)


def _massless_box():
    nodes = [(1, 2, "in"), (2, -2, "in"), (3, 1, "out"), (4, -1, "out")] + [(None, None, None)] * 4
    edges = [(0, 4, 2, True), (1, 5, -2, True), (2, 6, 1, True), (3, 7, -1, True),
             (4, 5, 21, False), (5, 7, 21, False), (7, 6, 1, False), (6, 4, 2, False)]
    return _graph(nodes, edges)


def _sides(cuts):
    return sorted((min(sorted(L), sorted({1, 2, 3, 4} - L)), p, round(t ** 0.5, 3)) for L, p, t in cuts)


def test_bubble_cut_is_the_s_channel():
    g = _bubble()
    assert [e["in_loop"] for e in g["edges"]] == [False] * 5 + [True, True, False]
    assert _sides(loop_threshold_cuts(g)) == [([1, 2], (6, 6), 2 * MT)]


def test_triangle_cuts_s_mz2_and_the_gluon():
    # three cuts: {1,2}|{3,4} (s), {3}|{1,2,4} (m_Z^2), {4}|{1,2,3} (0); the filter on the pool's range keeps only s
    got = _sides(loop_threshold_cuts(_triangle()))
    assert got == sorted([([1, 2], (6, 6), 2 * MT), ([1, 2, 4], (6, 6), 2 * MT), ([1, 2, 3], (6, 6), 2 * MT)])


def test_massless_loop_has_no_threshold():
    assert loop_threshold_cuts(_massless_box()) == []


def test_mass_override_zeroes_a_massless_b():
    g = _bubble()
    for e in g["edges"][5:7]:
        e["pdg"] = 5 * np.sign(e["pdg"])
    assert len(loop_threshold_cuts(g)) == 1 and loop_threshold_cuts(g, mass_override={5: 0.0}) == []


def _event(rs, n, rng):
    """n massless 2 -> 2 events at sqrt(s) rs (centre-of-mass), slots [u, u~, d, d~]."""
    c = rng.uniform(-1, 1, n)
    sn = np.sqrt(1 - c ** 2)
    e = rs / 2
    p = np.zeros((n, 4, 4))
    p[:, 0] = [e, 0, 0, e]
    p[:, 1] = [e, 0, 0, -e]
    p[:, 2] = np.stack([np.full(n, e), e * sn, 0 * c, e * c], 1)
    p[:, 3] = np.stack([np.full(n, e), -e * sn, 0 * c, -e * c], 1)
    return {"com": p, "rs": np.full(n, rs)}


def test_columns_feed_s_minus_4mt2_and_drop_out_of_range(tmp_path):
    name = "uubar_ddbar_qcdborn_nlo"
    payload = {"subprocesses": [{"external": [{"number": 1, "pdg": 2, "state": "in"}, {"number": 2, "pdg": -2, "state": "in"},
                                              {"number": 3, "pdg": 1, "state": "out"}, {"number": 4, "pdg": -1, "state": "out"}],
                                 "diagrams": [_bubble(), _massless_box()]}]}
    (tmp_path / f"{name}.diagrams.json").write_text(json.dumps(payload))
    exp = AmplitudeExperiment.__new__(AmplitudeExperiment)
    exp.cfg = OmegaConf.create({"model": {"diagrams_dir": str(tmp_path)}, "data": {}})
    exp._loop_thr_pairs = [[6, 6]]
    exp._slot_pdgs_by_name = {name: [2, -2, 1, -1]}
    rng = np.random.default_rng(0)
    phys = lambda rec: rec["com"]
    # sqrt(s) across 2 m_t: the cut is kept and the column is s - 4 m_t^2 (all events one cut)
    store = {("train", name): _event(300.0, 3, rng), ("val", name): _event(400.0, 2, rng)}
    cols = exp._loop_threshold_columns([name], ["train", "val"], store, phys, False)
    assert np.allclose(cols[("train", name)][:, 0], 300.0 ** 2 - (2 * MT) ** 2)
    assert np.allclose(cols[("val", name)][:, 0], 400.0 ** 2 - (2 * MT) ** 2)
    dl = exp._loop_threshold_columns([name], ["train", "val"], store, phys, True)
    assert np.allclose(dl[("val", name)][:, 0], 1 - (2 * MT) ** 2 / 400.0 ** 2)
    # every sqrt(s) above 2 m_t: the threshold lies outside the pool, the column stays 0
    store = {("train", name): _event(500.0, 3, rng), ("val", name): _event(600.0, 2, rng)}
    cols = exp._loop_threshold_columns([name], ["train", "val"], store, phys, False)
    assert not cols[("train", name)].any() and not cols[("val", name)].any()



def test_propagator_leg_sets_skip_loop_lines():
    # only the tree propagators keep a leg set: the two s-channel gluons of the bubble, the one of the triangle; a loop
    # line used to come back with every leg (s = 0, off-shellness -M^2 in offshell_per_event)
    from diagram_graphs import propagator_leg_sets
    for g, n_tree in ((_bubble(), 2), (_triangle(), 1), (_massless_box(), 0)):
        sets = propagator_leg_sets(g)
        assert len(sets) == n_tree and all(min(len(s), 4 - len(s)) == 2 for _, _, s, _ in sets)
        assert all(abs(p) == 21 for *_, p in sets)


def test_old_runs_keep_the_loop_lines():
    # data.diagram_skip_loop_lines false (a run recorded before the key): the bubble's two top lines come back as top
    # "propagators" (their parallel edges are blocked together, so each carries an s-channel leg set)
    import diagram_graphs as dg
    try:
        dg.SKIP_LOOP_LINES = False
        sets = dg.propagator_leg_sets(_bubble())
        assert sorted(abs(p) for *_, p in sets) == [6, 6, 21, 21]
        tri = dg.propagator_leg_sets(_triangle())   # a triangle's top lines: every leg (s = 0)
        assert sum(len(s) == 4 for _, _, s, _ in tri) == 3
    finally:
        dg.SKIP_LOOP_LINES = True


def test_skip_resolution():
    # null: on for a new run; an explicit value wins
    import diagram_graphs as dg
    for val, want in ((None, True), (False, False), (True, True)):
        exp = AmplitudeExperiment.__new__(AmplitudeExperiment)
        exp.cfg = OmegaConf.create({"data": {"diagram_skip_loop_lines": val}, "train": False})
        try:
            exp.init_data()
        except Exception:   # past the flag, init_data fails on the missing rest of the config
            pass
        assert dg.SKIP_LOOP_LINES is want
    dg.SKIP_LOOP_LINES = True
