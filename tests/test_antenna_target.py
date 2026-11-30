"""data.target_physics_antenna (preproc_settle arm A2): experiment._antenna_log against Suprio's text
(backups/suprio_target/joaquin_2026-11-28.txt) on q qbar -> Z + n g, n = 1..4: log(N_c^(L+n_g) R) with
R = s_hat^(n+1) sum_orderings 1/(s_{q g1} ... s_{gn qbar}), and his K = (4 pi a_s)^n (4 pi a_em) 3^(n+1) / (36 n!)
from the parts our target takes it from (orders, iden_log, the N_c power)."""
import itertools, math, os, sys
from types import SimpleNamespace
import numpy as np
from omegaconf import OmegaConf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import AmplitudeExperiment, iden_log

MET = np.array([1.0, -1.0, -1.0, -1.0])


def _momenta(n, rng, N=50):
    """N events of d d~ -> Z + n g, beams along z (not on any shell: R only reads the invariants)."""
    p = rng.normal(size=(N, 3 + n, 4)) * 100.0
    p[:, :, 0] = np.abs(p[:, :, 0]) + np.linalg.norm(p[:, :, 1:], axis=2)
    p[:, 0, 1:3] = p[:, 1, 1:3] = 0.0
    return p


def _direct(p, n):
    s = lambda i, j: 2.0 * abs(MET @ (p[i] * p[j]))
    q = p[0] + p[1]
    sh = MET @ (q * q)
    gl = list(range(3, 3 + n))
    R = sum(1.0 / np.prod([s(a, b) for a, b in zip([0] + list(o), list(o) + [1])])
            for o in itertools.permutations(gl)) * sh ** (n + 1)
    return math.log(3.0 ** (1 + n) * R)


def _direct_line(p, iq, iqb, gl):
    s = lambda i, j: 2.0 * abs(MET @ (p[i] * p[j]))
    q = p[0] + p[1]
    sh = MET @ (q * q)
    R = sum(1.0 / np.prod([s(a, b) for a, b in zip([iq] + list(o), list(o) + [iqb])])
            for o in itertools.permutations(gl)) * sh ** (len(gl) + 1)
    return math.log(3.0 ** (1 + len(gl)) * R)


def test_antenna():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4):
        pdg = [1, -1, 23] + [21] * n
        fake = SimpleNamespace(cfg=OmegaConf.create({"data": {"target_physics_antenna": True}}),
                               _slot_pdgs_by_name={"z": pdg})
        p = _momenta(n, rng)
        got = AmplitudeExperiment._antenna_log(fake, "z", p)
        want = np.array([_direct(e, n) for e in p])
        assert np.allclose(got, want, rtol=1e-12, atol=1e-10), (n, got[:3], want[:3])
        # his K: the N_c power and D_in S_out = 36 n!; our target adds iden_log and subtracts the N_c power
        assert abs(iden_log(pdg) - math.log(36 * math.factorial(n))) < 1e-12
    # crossed: e+e- -> u ubar + n g, the same chain between the outgoing quarks (slots 2, 3)
    for n in (1, 2):
        pdg = [11, -11, 2, -2] + [21] * n
        fake = SimpleNamespace(cfg=OmegaConf.create({"data": {"target_physics_antenna": True}}),
                               _slot_pdgs_by_name={"e": pdg})
        p = _momenta(n + 1, rng)
        got = AmplitudeExperiment._antenna_log(fake, "e", p)
        want = np.array([_direct_line(e, 2, 3, list(range(4, 4 + n))) for e in p])
        assert np.allclose(got, want, rtol=1e-12, atol=1e-10), (n, got[:3], want[:3])
    off = SimpleNamespace(cfg=OmegaConf.create({"data": {}}))
    assert AmplitudeExperiment._antenna_log(off, "z", _momenta(1, rng)) == 0.0


def _fake(pdg):
    return SimpleNamespace(cfg=OmegaConf.create({"data": {"target_physics_antenna": True}}), _slot_pdgs_by_name={"x": pdg})


def _s(p, i, j):
    return 2.0 * abs(MET @ (p[i] * p[j]))


def _sh(p):
    q = p[0] + p[1]
    return MET @ (q * q)


def test_extension():
    """Every other colour structure (step 8): hand-written leading-colour antennae on random momenta."""
    rng = np.random.default_rng(1)
    chain = lambda p, c: 1.0 / np.prod([_s(p, a, b) for a, b in zip(c[:-1], c[1:])])
    # colourless: R = 1, no N_c power
    p = _momenta(1, rng)
    assert np.all(AmplitudeExperiment._antenna_log(_fake([11, -11, 24, -24]), "x", p) == 0.0)
    # one-in-one-out line u g -> u Z (incoming u an antitriplet, outgoing u a triplet), and massive e+e- -> t tbar g
    for pdg, (iq, iqb), gl in (([2, 21, 2, 23], (2, 0), [1]), ([11, -11, 6, -6, 21], (2, 3), [4]),
                               ([11, -11, 6, -6], (2, 3), [])):
        p = _momenta(len(pdg) - 3, rng)
        want = [math.log(3.0 ** (1 + len(gl)) * _sh(e) ** (1 + len(gl)) * chain(e, [iq] + gl + [iqb])) for e in p]
        assert np.allclose(AmplitudeExperiment._antenna_log(_fake(pdg), "x", p), want, rtol=1e-12, atol=1e-10), pdg
    # all-gluon g g -> g g g: 4!/2 = 12 distinct cyclic orderings of the 5 gluons
    p = _momenta(2, rng)
    cyc = {min(o[i:] + o[:i] for o in (c, c[::-1]) for i in range(5)) for c in itertools.permutations(range(5))}
    assert len(cyc) == 12
    want = [math.log(3.0 ** 5 * _sh(e) ** 5 * sum(chain(e, list(c) + [c[0]]) for c in cyc)) for e in p]
    assert np.allclose(AmplitudeExperiment._antenna_log(_fake([21] * 5), "x", p), want, rtol=1e-12, atol=1e-10)
    # two lines u ubar -> d dbar g: triplets (beam ubar 1, outgoing d 2), antitriplets (beam u 0, outgoing dbar 3);
    # both pairings, the gluon on either line
    p = _momenta(2, rng)
    want = []
    for e in p:
        r = 0.0
        for pair in ((0, 3), (3, 0)):
            r += chain(e, [1, 4, pair[0]]) * chain(e, [2, pair[1]]) + chain(e, [1, pair[0]]) * chain(e, [2, 4, pair[1]])
        want.append(math.log(3.0 ** 3 * _sh(e) ** 3 * r))
    assert np.allclose(AmplitudeExperiment._antenna_log(_fake([2, -2, 1, -1, 21]), "x", p), want, rtol=1e-12, atol=1e-10)
    # unbalanced colour is refused
    try:
        AmplitudeExperiment._antenna_log(_fake([11, -11, 2, 2]), "x", _momenta(1, rng))
    except AssertionError:
        return
    raise AssertionError("unbalanced colour was not refused")


def test_physics_logF_is_his_target():
    """_physics_logF with dim_ref=shat, s0=1, dim_only, orders, iden and antenna equals his
    (N-4) ln s_hat - ln K - ln R, K = (4 pi a_s)^n (4 pi a_em) 3^(n+1)/(36 n!), on d d~ -> Z + n g (orders stubbed
    to the process's q = n, e = 1; the name is not a catalog entry, so no sidecar is read)."""
    import types
    rng = np.random.default_rng(2)
    a_s, a_em = 0.13, 1.0 / 132.507
    for n in (1, 2, 3, 4):
        pdg = [1, -1, 23] + [21] * n
        d = {"target_physics_factor": True, "target_physics_dim_ref": "shat", "target_physics_s0": 1.0,
             "target_physics_dim_only": True, "target_physics_orders": True, "target_physics_iden": True,
             "target_physics_antenna": True}
        f = SimpleNamespace(cfg=OmegaConf.create({"data": d}), _slot_pdgs_by_name={"zng_test": pdg})
        f._orders_of = lambda name, n=n: [0, 0, n, 1]
        f._target_orders_source = lambda: "diagrams"
        f._diagram_born_orders = lambda name: None
        f._iden_log = lambda name, pdg=pdg: iden_log(pdg)
        f._antenna_log = types.MethodType(AmplitudeExperiment._antenna_log, f)
        p = _momenta(n, rng)
        got = AmplitudeExperiment._physics_logF(f, "zng_test", p, alphas=np.full(len(p), a_s))
        q = p[:, 0] + p[:, 1]
        ls = np.log(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(axis=1))
        lK = n * math.log(4 * math.pi * a_s) + math.log(4 * math.pi * a_em) + (n + 1) * math.log(3) \
            - math.log(36 * math.factorial(n))
        lR = np.array([_direct(e, n) for e in p]) - (n + 1) * math.log(3)
        want = (len(pdg) - 4) * ls - lK - lR
        assert np.allclose(got, want, rtol=1e-12, atol=1e-9), (n, got[:3], want[:3])


if __name__ == "__main__":
    test_antenna(); test_extension(); test_physics_logF_is_his_target(); print("OK")
