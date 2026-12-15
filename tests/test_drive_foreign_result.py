"""drive.py result_of: `site logs` globs *<job id>*, so a 4-digit CC id brings older runs' logs whose id contains it;
only the trial's own RESULT_JSON is read (ftedge_s13_spsrch_ee_ttbar_nlo trials 2, 4, 6, 7, 2026-12-15)."""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive

LOG = """==> ./ftedge_s13_spsrch_ee_0007_6256.out <==
RESULT_JSON {"hp_idx": 1099, "t_steps": 8500, "val_loss": 6.49e-10, "run_dir": "/sps/x/runs/ftedge_s13_spsrch_ee_ttbar_nlo/trial_1099"}
==> ./ltumk_shstd_scrvb_uu_0007_65662562.out <==
RESULT_JSON {"hp_idx": 49, "t_steps": 8000, "val_loss": -3.35, "run_dir": "/sps/x/runs/ltumk_shstd_scrvb/trial_0049"}
==> ./ft_edge_traj_66965834.out <==
RESULT_JSON {"hp_idx": 9612, "t_steps": 8500, "failed": true, "error": "run.py exited with code 1"}
"""


def test_reads_only_its_own_result(monkeypatch):
    monkeypatch.setattr(drive, "site", lambda *a, **k: LOG)
    s = types.SimpleNamespace(name="ftedge_s13_spsrch_ee_ttbar_nlo")
    assert drive.Sweep.result_of(s, dict(rid="FA-x-a", hp_idx=1099))["val_loss"] == 6.49e-10
    assert drive.Sweep.result_of(s, dict(rid="FA-x-a", hp_idx=1263)) is None     # no own line: unread, never failed


if __name__ == "__main__":
    import pytest; sys.exit(pytest.main([__file__, "-q"]))
