"""data.target_physics_fg (fg_preproc, port of supriodubey/FM_Amp_branch_c 21fba5a0e): with the switch on,
_physics_logF returns -ln F_g of tools/target_fg.py, and refuses when the module's F_R is not the run's. The module's
log_factors is replaced by a stub (the diagram sidecars are site data), so this checks the dispatch and the guard."""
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


def _exp(fg):
    e = target_fg._his_exp(NAME)
    e.cfg.data.target_physics_fg = fg
    return e


def test_switch(monkeypatch):
    p, a = _events(), np.full(4, 0.118)
    lnFR = -np.asarray(_exp(False)._physics_logF(NAME, p, alphas=a))
    lnFg = lnFR - 1.5 + np.arange(4)
    monkeypatch.setattr(target_fg, "log_factors", lambda n, pp, aa: {"F_R": lnFR, "F_g": lnFg})
    np.testing.assert_allclose(_exp(True)._physics_logF(NAME, p, alphas=a), -lnFg)
    monkeypatch.setattr(target_fg, "log_factors", lambda n, pp, aa: {"F_R": lnFR + 1e-6, "F_g": lnFg})
    with pytest.raises(AssertionError, match="F_R differs"):
        _exp(True)._physics_logF(NAME, p, alphas=a)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
