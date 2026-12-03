"""guardrails: tools/detach.py posts kind FAIL with a message starting "FAILED:" when the command's rc != 0
(2026-12-03 E14396: ltu_hz16k_drive exited rc=1 and was posted as DONE, then reported as launched)."""
import _tmpdir  # noqa: F401
import os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def post(args):
    d = tempfile.mkdtemp()
    fake = os.path.join(d, "site")
    open(fake, "w").write('#!/bin/bash\necho "$@" > %s/ev\n' % d)
    os.chmod(fake, 0o755)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "detach.py"), "--entry", "e", "--name", "t"] + args,
                   env=dict(os.environ, DETACH_SITE=fake), check=True, capture_output=True)
    for _ in range(100):
        if os.path.exists(d + "/ev"):
            time.sleep(0.2)
            return open(d + "/ev").read()
        time.sleep(0.1)
    raise AssertionError("no event")


def test_rc1_is_fail():
    ev = post(["--", "bash", "-c", "echo boom; exit 1"])
    assert "--kind FAIL" in ev and "--msg FAILED: t exited rc=1" in ev


def test_rc0_is_done():
    ev = post(["--", "true"])
    assert "--kind DONE" in ev and "FAILED" not in ev


def test_each_max_rc():
    assert "--kind FAIL" in post(["--each", "true", "--each", "exit 2"])
    assert "--kind DONE" in post(["--each", "true", "--each", "true"])
