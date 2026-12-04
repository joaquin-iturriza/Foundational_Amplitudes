"""drive.py holds one lock per sweep dir: a second driver on the same sweep is refused."""
import os, sys, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def test_second_driver_refused(tmp_path):
    first = drive.lock_dir(str(tmp_path), "s")
    with pytest.raises(SystemExit):
        drive.lock_dir(str(tmp_path), "s")
    first.close()
    drive.lock_dir(str(tmp_path), "s").close()   # free again once the first ends
