"""drive_mark.batch_cmd writes and confirms each name; marked() reads only printed lines (the echoed command holds
'MARKED' too, which made 471 failed s4bft marks read as written, 2026-12-15)."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sweep"))
import drive_mark  # noqa: E402


def test_batch_writes_and_confirms(tmp_path):
    (tmp_path / "siteconf.py").write_text("SWEEP_DIR = %r\n" % str(tmp_path / "sweeps"))
    cmd = drive_mark.batch_cmd({"s4bft_a", "s4bft_b"}).replace("python", sys.executable, 1)
    out = subprocess.run(cmd, shell=True, cwd=tmp_path, capture_output=True, text=True).stdout
    assert drive_mark.marked(out) == {"s4bft_a", "s4bft_b"}
    assert (tmp_path / "sweeps/s4bft_a/DRIVE_DONE").exists()


def test_echo_and_failure_not_marked():
    out = "  run jeanzay:/w $ %s\nNOT_MARKED s4bft_a [Errno 122] Disk quota exceeded\n" % drive_mark.batch_cmd({"s4bft_a"})
    assert drive_mark.marked(out) == set()


def test_between_waves_not_marked(tmp_path, monkeypatch, capsys):
    """Every issued trial ended but the driver never marked it done (a search between waves): left unmarked."""
    import json
    (tmp_path / "s4bft_w").mkdir()
    (tmp_path / "s4bft_w" / "driver_state.json").write_text(json.dumps({"trials": {"0": {"status": "observed", "site": "jeanzay"}}}))
    monkeypatch.setattr(drive_mark, "ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["drive_mark.py", "--dry-run", "s4bft_w"])
    drive_mark.main()
    assert "not finished" in capsys.readouterr().out
