import subprocess, sys


def test_set_without_family_refused():
    r = subprocess.run([sys.executable, "sweep/gen_transfer_pilot.py", "--set", "a.b=1"], capture_output=True, text=True)
    assert r.returncode != 0 and "--set needs --family" in r.stderr


if __name__ == "__main__":
    test_set_without_family_refused()
