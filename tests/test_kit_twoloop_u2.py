"""loop_factor.u2_tt (analysis/kit_twoloop/u2.py): the t t~ U2's 1/beta^2 terms are the Coulomb ones (Sommerfeld X^2/48 minus the Coulomb
phase squared), in KIT's alpha_s^2 normalisation; no KIT number is used."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loop_factor import CA, CF, u2_tt  # noqa: E402


def test_coulomb_limit():
    for ini, fd2 in (("qq", (CF - CA / 2) ** 2), ("gg", (2 * CF ** 2 + 5 * (CF - CA / 2) ** 2) / 7)):
        b = np.array([1e-9, 2e-9])
        lead = b ** 2 * u2_tt(b, 0.3, ini) + fd2 / 4 * np.log(2 * b) ** 2   # remove the phase^2 (ln 2beta)^2 tower
        assert np.allclose(lead, fd2 * np.pi ** 2 / 48, rtol=2e-4), (ini, lead)


if __name__ == "__main__":
    test_coulomb_limit()
    print("ok")
