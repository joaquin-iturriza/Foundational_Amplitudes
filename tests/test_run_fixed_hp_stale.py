"""run_fixed_hp.set_aside_stale: a run dir without a model is moved aside (FA-jeanzay-520f6398 refused 'already
exists' on the dir its OOM-killed first try left); a dir holding a model is left alone."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
from run_fixed_hp import set_aside_stale


def test_stale_moved_model_kept(tmp_path):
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


if __name__ == "__main__":
    import pathlib, tempfile
    test_stale_moved_model_kept(pathlib.Path(tempfile.mkdtemp())); print("ok")
