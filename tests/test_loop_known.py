"""loop_known.KNOWN, the list of known general one- and two-loop results, against the code: each entry said to be in U gives a
non-zero term on a process that has the behaviour, and every term of U is on the list."""
import numpy as np

import loop_factor as LF
import twoloop_constants as TC
from loop_known import KNOWN
from tests.test_loop_factor import _massless, _pub, _two_to_two

ONE_G = np.array(LF._UUDD)[[0, 2, 1, 3]][:, [0, 2, 1, 3]]     # u d~ -> u d~ + photon through one gluon


def _tt(beta):
    m = 172.5
    E = m / np.sqrt(1 - beta ** 2)
    return np.array([[[E, 0, 0, E], [E, 0, 0, -E], [E, 0.6 * E * beta, 0, 0.8 * E * beta], [E, -0.6 * E * beta, 0, -0.8 * E * beta]]])


def test_every_result_said_to_be_in_is_in_and_every_term_is_listed():
    p5 = _massless(np.random.default_rng(0), 200, 3)
    cc = lambda M: dict(cc=np.broadcast_to(M, (200, 4, 4)), cc_legs=[0, 1, 2, 3])
    line = np.kron(np.eye(2), [[LF.CF, -LF.CF], [-LF.CF, LF.CF]])
    probes = [_pub(p5, [-11, 11, 2, -2, 21]), _pub(p5, [2, -1, 2, -1, 22], **cc(ONE_G)), _pub(p5, [2, -2, 1, -1, 25], **cc(line)),
              _pub(_two_to_two(500.0, np.array([0.9])).reshape(1, 4, 4), [2, -2, 1, -1]), _pub(_tt(0.9), [2, -2, 6, -6]),
              _pub(_two_to_two(5000.0, np.array([0.3]), 80.4, 80.4).reshape(1, 4, 4), [5, -5, 24, -24])]
    held = {k for u in probes for k, v in u.items() if np.abs(v).max() > 1e-6}
    said = {k for loops, _, _, st in KNOWN if loops == 1 and not st.startswith("not in") for k in st.split(", ")}
    assert said == held, (said - held, held - said)
    for loops, what, source, st in KNOWN:
        assert what and source and (not st.startswith("not in") or len(st) > 12)
        if loops == 2 and not st.startswith("not in"):
            assert callable(getattr(TC, st))
    assert {st for n, _, _, st in KNOWN if n == 2 and not st.startswith("not in")} == {k for k in vars(TC) if k.startswith("u2v2_")}
