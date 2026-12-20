"""drive.py parent_ok takes a pretrained_path whose checkpoint is only gzipped, as experiment.py's loader does
(fg_preproc: fgft_danqn_dc sweeps were refused on every site, runs keep model_run0_best.pt.gz)."""
import sys, os, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def _sweep(tmp_path, monkeypatch):
    def fake_site(verb, s, proj, sep, cmd, **k):      # run the check for real, in the "site's" checkout
        return subprocess.run(cmd, shell=True, cwd=tmp_path, capture_output=True, text=True).stdout
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive.Sweep, "PREBUILD", {})
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.spec = "a", "r"
    sw.cfg = {"paths": {"project_dir": "/p"}, "base_config": "cfg",
              "fixed_params": {"fine_tune.pretrained_path": "/p/m/model_run0_best.pt"}}
    return sw


def test_parent_ok_gz(tmp_path, monkeypatch):
    (tmp_path / "cfg").mkdir(); (tmp_path / "m").mkdir()
    sw = _sweep(tmp_path, monkeypatch)
    assert not sw.parent_ok("x")                      # neither file nor .gz
    drive.Sweep.PREBUILD.clear()
    (tmp_path / "m" / "model_run0_best.pt.gz").write_bytes(b"")
    assert sw.parent_ok("x")                          # only the .gz
    drive.Sweep.PREBUILD.clear()
    (tmp_path / "cfg").rmdir()
    assert not sw.parent_ok("x")                      # base_config still needs itself
