"""data.target_physics_iden: experiment.iden_log against MadGraph's IDEN of known processes (matrix.f's IDEN:
initial spin-colour states times identical-final n!)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import iden_log

CASES = {(11, -11, 2, -2, 21): 4, (2, -2, 21, 21): 72, (21, 21, 21, 21): 512, (2, -2, 1, -1): 36,
         (21, 21, 6, -6, 25): 256, (2, -2, 23, 21, 21, 21): 36 * 6, (11, -11, 22, 22, 22): 4 * 6, (2, 1, 2, 1): 36}


def test_iden():
    for pdg, iden in CASES.items():
        assert abs(iden_log(list(pdg)) - math.log(iden)) < 1e-12, (pdg, math.exp(iden_log(list(pdg))), iden)


if __name__ == "__main__":
    test_iden(); print("OK")
