"""tools/detach.py ends with a done-file, not a `site event` (design C3, 2026-12-18): rc is recorded as the command's
own (2026-12-03 E14396: ltu_hz16k_drive exited rc=1 and was posted as DONE), --each records the largest rc, a --sweep
dir gets detach.done (which `site wait --sweep` reads) and an older one there is moved aside at the start."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(args, sweep=None):
    d = tempfile.mkdtemp()
    fake = os.path.join(d, "site")
    open(fake, "w").write('#!/bin/bash\necho "$@" > %s/ev\n' % d)      # any `site event` would land here
    os.chmod(fake, 0o755)
    extra = ["--sweep", sweep] if sweep else []
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "detach.py"), "--entry", "e", "--name",
                          "zz_probe_t"] + extra + args, env=dict(os.environ, DETACH_SITE=fake), check=True,
                         capture_output=True, text=True).stdout
    log = out.split()[1]
    for _ in range(100):
        if os.path.exists(log + ".done"):
            break
        time.sleep(0.1)
    done = json.load(open(log + ".done"))
    assert not os.path.exists(d + "/ev"), "detach still posts a site event"
    for f in os.listdir(os.path.dirname(log)):
        if f.startswith(os.path.basename(log)):
            os.unlink(os.path.join(os.path.dirname(log), f))
    return done, log


def test_rc1_recorded():
    done, log = run(["--", "bash", "-c", "echo boom; exit 1"])
    assert done["rc"] == 1 and done["label"] == "zz_probe_t" and done["log"] == log and done["entry"] == "e"


def test_rc0_recorded():
    assert run(["--", "true"])[0]["rc"] == 0


def test_each_max_rc():
    assert run(["--each", "true", "--each", "exit 2"])[0]["rc"] == 2
    assert run(["--each", "true", "--each", "true"])[0]["rc"] == 0


def test_sweep_done_file():
    sw = tempfile.mkdtemp()
    open(os.path.join(sw, "detach.done"), "w").write('{"rc": 0}\n')    # an earlier driver's end
    done, _ = run(["--", "bash", "-c", "sleep 0.3; exit 3"], sweep=sw)
    for _ in range(50):
        if os.path.exists(os.path.join(sw, "detach.done")):
            break
        time.sleep(0.1)
    assert json.load(open(os.path.join(sw, "detach.done")))["rc"] == 3 == done["rc"]
    assert json.load(open(os.path.join(sw, "detach.done.prev")))["rc"] == 0
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_run_done_waiter import load_site
    assert load_site(tempfile.mkdtemp()).sweep_view(sw)["done"]["rc"] == 3     # what `site wait --sweep` reads


def test_old_driver_ending_late_does_not_write_new_ones_done():
    """2026-12-20: old wrapper started, new one took the dir, old ended after: its done-file must not appear."""
    sw = tempfile.mkdtemp()
    args = lambda body: [sys.executable, os.path.join(ROOT, "tools", "detach.py"), "--name", "zz_probe_o", "--sweep", sw,
                         "--", "bash", "-c", body]
    old = subprocess.run(args("sleep 1.5"), capture_output=True, text=True, check=True).stdout.split()[1]
    new = subprocess.run(args("sleep 4"), capture_output=True, text=True, check=True).stdout.split()[1]
    for _ in range(100):
        if os.path.exists(old + ".done"):
            break
        time.sleep(0.1)
    assert os.path.exists(old + ".done")
    assert not os.path.exists(os.path.join(sw, "detach.done")), "old driver's end read as the new one's"
    for _ in range(80):
        if os.path.exists(os.path.join(sw, "detach.done")):
            break
        time.sleep(0.1)
    assert json.load(open(os.path.join(sw, "detach.done")))["log"] == new     # the owner still writes its end


def test_missing_sweep_dir_touches_no_other_dir():
    sw = tempfile.mkdtemp()
    open(os.path.join(sw, "detach.done"), "w").write('{"rc": 0}\n')
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "detach.py"), "--name", "zz_probe_m", "--sweep", sw,
                        "--sweep", sw + "/nope", "--", "true"], capture_output=True, text=True)
    assert r.returncode != 0
    assert os.path.exists(os.path.join(sw, "detach.done")) and not os.path.exists(os.path.join(sw, "detach.owner"))
    assert not os.path.exists(os.path.join(sw, "detach.done.prev"))


def test_absent_owner_still_writes_done_and_detach_log_holds_pid():
    sw = tempfile.mkdtemp()
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "detach.py"), "--name", "zz_probe_a", "--sweep", sw,
                          "--", "bash", "-c", "sleep 1.5"], capture_output=True, text=True, check=True).stdout.split()
    log, pid = out[1], out[3]
    assert open(os.path.join(sw, "detach.log")).read().split() == [log, pid]
    os.unlink(os.path.join(sw, "detach.owner"))
    for _ in range(80):
        if os.path.exists(os.path.join(sw, "detach.done")):
            break
        time.sleep(0.1)
    assert json.load(open(os.path.join(sw, "detach.done")))["log"] == log
