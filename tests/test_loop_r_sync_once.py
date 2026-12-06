import os, subprocess

D = os.path.join(os.path.dirname(__file__), "..", "analysis", "loop_r", "chunks_check")


def test_sync_once_per_batch(tmp_path):
    bindir = tmp_path / "bin"; bindir.mkdir()
    log = tmp_path / "calls"
    (bindir / "site").write_text('#!/bin/bash\necho "$@" >> %s\n' % log)
    (bindir / "site").chmod(0o755)
    (tmp_path / "c.txt").write_text("x\n")
    env = dict(os.environ, PATH="%s:%s" % (bindir, os.environ["PATH"]), SYNC_LOCK=str(tmp_path / "lock"))
    script = 'source %s/sync_once.sh; sync_once jeanzay ccin2p3; for i in 1 2 3; do site submit jeanzay FA j.sh $EXTRA; done' % D
    subprocess.run(["bash", "-c", script], env=env, check=True)
    calls = log.read_text().splitlines()
    assert calls[:2] == ["sync jeanzay FA", "sync ccin2p3 FA"]
    assert len(calls) == 5 and all(c.endswith("--no-sync") for c in calls[2:])
    log.unlink()   # an EXTRA that already has --no-sync: no sync at all
    subprocess.run(["bash", "-c", "EXTRA='--no-sync --allow-stale'; " + script.replace("jeanzay ccin2p3;", "jeanzay;", 1)], env=env, check=True)
    assert not any(c.startswith("sync") for c in log.read_text().splitlines())
