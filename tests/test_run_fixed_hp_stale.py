"""run_fixed_hp.set_aside_stale: a run dir without a model is moved aside (FA-jeanzay-520f6398 refused 'already
exists' on the dir its OOM-killed first try left); a dir holding a model is left alone; with a result file named, a dir is moved aside unless the run finished
(FA-jeanzay-d12f6c21 timed out holding a best-so-far model)."""
import os
import sys
import time
_real = time.time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
from run_fixed_hp import set_aside_stale


def _age(d):
    old = time.time() - 3600
    for f in [d, *d.rglob("*")]:
        os.utime(f, (old, old))


def test_recent_dir_not_moved(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "log").write_text("x")
    assert set_aside_stale(str(d)) is None and d.exists()   # a live run's dir: modified just now
    _age(d)
    assert set_aside_stale(str(d)) == f"{d}.failed1"


def test_stale_moved_model_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: _real() + 3600)   # the dirs are older than 15 min
    d = tmp_path / "run"
    (d / "models").mkdir(parents=True)
    (d / "config.yaml").write_text("x")
    assert set_aside_stale(str(d)) == f"{d}.failed1" and not d.exists() and (tmp_path / "run.failed1" / "config.yaml").exists()
    (d / "models").mkdir(parents=True)
    assert set_aside_stale(str(d)) == f"{d}.failed2"          # a second leftover does not overwrite the first
    (d / "models").mkdir(parents=True)
    (d / "models" / "model_run0.pt").write_text("m")
    assert set_aside_stale(str(d)) is None and d.exists()       # a model: left alone
    assert set_aside_stale(str(tmp_path / "none")) is None      # no dir: nothing
    res = tmp_path / "fixed.json"
    assert set_aside_stale(str(d), str(res)) == f"{d}.failed3"   # a model but no result (a TIMEOUT): moved aside
    (d / "models").mkdir(parents=True)
    (d / "models" / "model_run0.pt").write_text("m")
    res.write_text("{}")
    assert set_aside_stale(str(d), str(res)) is None and d.exists()   # finished: left alone


if __name__ == "__main__":
    import pathlib, tempfile
    test_stale_moved_model_kept(pathlib.Path(tempfile.mkdtemp())); print("ok")
