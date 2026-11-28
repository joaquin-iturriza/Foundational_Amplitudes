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
    off = SimpleNamespace(cfg=OmegaConf.create({"data": {}}))
    assert AmplitudeExperiment._antenna_log(off, "z", _momenta(1, rng)) == 0.0


def test_other_structures():
    """Not one quark line: only the N_c power (two quark lines plus a gluon: 3^3; no colour: 1)."""
    rng = np.random.default_rng(1)
    for pdg, want in (([2, -2, 1, -1, 21], 3 * math.log(3.0)), ([11, -11, 22, 22], 0.0)):
        fake = SimpleNamespace(cfg=OmegaConf.create({"data": {"target_physics_antenna": True}}),
                               _slot_pdgs_by_name={"x": pdg})
        got = AmplitudeExperiment._antenna_log(fake, "x", _momenta(len(pdg) - 3, rng))
        assert np.allclose(got, want)


if __name__ == "__main__":
    test_antenna(); test_other_structures(); print("OK")
