import hashlib, os, subprocess, sys

import pytest

CC = os.path.join(os.path.dirname(__file__), "..", "analysis", "catalog_case")


def test_pp4_draw_leaves_json_alone():
    j, hf = os.path.join(CC, "data", "dan_on_v4.json"), os.path.join(CC, "data", "dan_on_v4_pp4_hist.json")
    if not os.path.exists(hf):
        pytest.skip("no hist json yet")
    sha = lambda p: hashlib.sha1(open(p, "rb").read()).hexdigest()
    before = sha(j)
    subprocess.run([sys.executable, os.path.join(CC, "dan_on_v4.py"), "--pp4-draw"], check=True)
    assert sha(j) == before
