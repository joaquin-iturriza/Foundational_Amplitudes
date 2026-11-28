"""data.target_physics_iden: experiment.iden_log against MadGraph's IDEN of known processes (matrix.f's IDEN:
initial spin-colour states times identical-final n!)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import iden_log

CASES = {(11, -11, 2, -2, 21): 4, (2, -2, 21, 21): 72, (21, 21, 21, 21): 512, (2, -2, 1, -1): 36,
         (21, 21, 6, -6, 25): 256, (2, -2, 23, 21, 21, 21): 36 * 6, (11, -11, 22, 22, 22): 4 * 6, (2, 1, 2, 1): 36}
# read from MadGraph standalones' matrix.f (DATA IDEN/ n/, ~/mg5amcnlo/PROC_SA_sm_*/SubProcesses, 2026-11-28)
MATRIX_F = {(11, -11, 2, -2, 21, 21): 8, (11, -11, 22, 22): 8, (11, -11, 22, 22, 22): 24, (2, -2, 23, 21): 36,
            (21, 2, 23, 2): 96, (11, -11, 6, -6): 4, (11, -11, 24, -24, 23): 4}
CASES.update(MATRIX_F)


def test_iden():
    for pdg, iden in CASES.items():
        assert abs(iden_log(list(pdg)) - math.log(iden)) < 1e-12, (pdg, math.exp(iden_log(list(pdg))), iden)


if __name__ == "__main__":
    test_iden(); print("OK")
