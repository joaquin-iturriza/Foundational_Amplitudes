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


def test_scripts_find_root_and_reg_helper(tmp_path):
    import glob, sqlite3
    for f in glob.glob(D + "/*.sh") + [os.path.join(D, "..", "..", "kit_benchmark", "fair_nlo_design_draft.sh")]:
        assert "/home/joaquin" not in open(f).read(), f
        subprocess.run(["bash", "-n", f], check=True)
    db = tmp_path / ".local" / "share" / "ccorch"; db.mkdir(parents=True)
    c = sqlite3.connect(str(db / "runs.db"))
    c.execute("create table runs (sched_id, note, state, submitted)")
    c.executemany("insert into runs values (?,?,?,?)", [("1", "n", "FAILED", 3), ("2", "n", "RUNNING", 2)])
    c.commit()
    r = subprocess.run(["bash", "-c", "source %s/runsdb.sh; reg n" % D], env=dict(os.environ, HOME=str(tmp_path)),
                       capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "2"
