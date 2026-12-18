"""cc_move_select keeps the runs of open studies (2026-12-04: the CC move took the open ft_edge entry's ftedge_s3_*
trials off CC), and ft_edge's readout.collect keeps a run's earlier read when it is missing now."""
import json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, "sweep"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "ft_edge"))


def test_open_entry_runs_are_held(tmp_path, monkeypatch):
    import cc_move_select, prune, time
    plan = tmp_path / "plan.yaml"
    plan.write_text("entries:\n- {id: ft_edge, status: running, match: 'ftedge_*'}\n- {id: old, status: done, match: 'dsave_*'}\n")
    (tmp_path / "STUDIES.md").write_text("# Studies\n")
    monkeypatch.setenv("CCORCH_HOLDS", json.dumps({"ts": time.time(), "holds": [], "studies_blob": None}))
    holds = prune.open_holds(str(tmp_path / "STUDIES.md"), str(plan))
    assert cc_move_select.held("ftedge_s3_ft_ee_ttbar_nlo_002/trial_1641", holds) == "ft_edge"
    assert cc_move_select.held("dsave_s2_ft_bbx_zz/trial_0001", holds) is None
    assert cc_move_select.held("xftedge_a/trial_1", holds) is None


def test_collect_keeps_earlier_read(tmp_path, monkeypatch):
    import readout
    monkeypatch.setattr(readout, "DATA", str(tmp_path))
    np.savez_compressed(tmp_path / "reread_s3_ccin2p3.npz", _meta=np.array(json.dumps({"a": {"run_dir": "r/a", "missing": None}})),
                        **{"a/test/r": np.ones(3)})
    out = tmp_path / "out.txt"
    out.write_text("FTEDGE " + json.dumps({"a": {"run_dir": "r/a", "missing": "no predictions"}}) + "\n")
    readout.collect("s3", text=str(out))
    z = np.load(tmp_path / "reread_s3_ccin2p3.npz")
    assert list(z["a/test/r"]) == [1, 1, 1]
    assert json.loads(str(z["_meta"]))["a"]["kept_from_earlier_read"] == "no predictions"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
