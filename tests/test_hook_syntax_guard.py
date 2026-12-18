"""hook_syntax_guard.py post: a broken hook is put back from its last good copy; a hook deleted on purpose is never
restored (2026-12-03 23:27: relay_check.py, retired by D770, was deleted between the listing and the parse, read as
"did not parse" and restored from .hook_backup)."""
import _tmpdir  # noqa: F401
import importlib.util, os, shutil, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(hooks, mp):
    mp.setenv("HOOK_GUARD_DIR", hooks)
    spec = importlib.util.spec_from_file_location("hsg", os.path.join(ROOT, ".claude", "hooks", "hook_syntax_guard.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_deleted_hook_not_restored_broken_one_is(monkeypatch):
    d = tempfile.mkdtemp()
    hooks = os.path.join(d, ".claude", "hooks")
    os.makedirs(hooks)
    for f in ("relay_check.py", "good.py"):
        open(os.path.join(hooks, f), "w").write("x = 1\n")
    m = load(hooks, monkeypatch)
    m.snap()
    listed = m.scripts()
    os.remove(os.path.join(hooks, "relay_check.py"))          # deleted after the listing, as on 12-03
    m.scripts = lambda: listed
    assert m.post() == 0 and not os.path.exists(os.path.join(hooks, "relay_check.py"))
    open(os.path.join(hooks, "good.py"), "w").write("def (:\n")  # broken by an edit: restored
    assert m.post() == 2 and open(os.path.join(hooks, "good.py")).read() == "x = 1\n"
    shutil.rmtree(d)
