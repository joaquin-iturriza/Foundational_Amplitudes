"""site's code_dirty (~/.local/bin/site): untracked data of another agent does not stop `site sync`; modified tracked
files and untracked code do."""
import importlib.machinery, importlib.util, os, subprocess

def _site():
    ld = importlib.machinery.SourceFileLoader("site_tool", os.path.expanduser("~/.local/bin/site"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", ld)); ld.exec_module(m); return m

def test_code_dirty(tmp_path):
    g = lambda *a: subprocess.run(["git", "-C", str(tmp_path)] + list(a), check=True, capture_output=True)
    g("init", "-q"); (tmp_path / "a.py").write_text("x=1\n"); g("add", "."); g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i")
    s = _site(); d = lambda: s.code_dirty(str(tmp_path), {})
    (tmp_path / "analysis/loop_r/data").mkdir(parents=True); (tmp_path / "analysis/loop_r/data/m.json").write_text("{}")
    (tmp_path / "analysis/loop_r/c.yaml").write_text("a: 1")
    assert d() == ""                                   # untracked data and analysis yaml
    (tmp_path / "new").mkdir(); (tmp_path / "new/t.sh").write_text("x")
    assert "new/t.sh" in d()                           # untracked code in a new dir
    os.remove(tmp_path / "new/t.sh"); assert d() == ""
    (tmp_path / "config.yaml").write_text("a: 1"); assert "config.yaml" in d(); os.remove(tmp_path / "config.yaml")
    (tmp_path / "a.py").write_text("x=2\n"); assert "a.py" in d()   # modified tracked


def test_sync_ships_committed_head_with_dirty_files(tmp_path, monkeypatch, capsys):
    """agent_redesign 2026-12-13 (45 'working copy has uncommitted changes' refusals): a dirty checkout no longer
    refuses `site sync`; it pushes the committed branch and notes what it did not ship."""
    import argparse, pytest
    g = lambda *a: subprocess.run(["git", "-C", str(tmp_path)] + list(a), check=True, capture_output=True)
    g("init", "-q"); (tmp_path / "a.py").write_text("x=1\n"); g("add", "."); g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i")
    (tmp_path / "a.py").write_text("x=2\n")                           # another agent's edit, uncommitted
    s = _site()
    monkeypatch.setattr(s, "project_of", lambda p: {"local": str(tmp_path)})
    monkeypatch.setattr(s, "site_of", lambda x: {"root": "/r", "ssh": "h"})
    pushed = []

    def local(cmd, check=True):
        if "push" in cmd:
            pushed.append(cmd)
            raise SystemExit("stop after the push")                  # the site half is not run here
        return subprocess.run(cmd, capture_output=True, text=True).stdout
    monkeypatch.setattr(s, "local", local)
    with pytest.raises(SystemExit, match="stop after the push"):
        s.cmd_sync(argparse.Namespace(site="x", project="FA", branch="master", allow_dirty=False, check=False, timeout=5))
    assert pushed and "not shipped" in capsys.readouterr().err


def test_ack_handback_owed_figure_is_a_note(monkeypatch, capsys):
    """agent_redesign 2026-12-13: site ack's owed-figure check is a regex over the hand-back's prose: a note now (the
    Stop gate's figures_handed_back keeps owing the figure); the ack goes on to its next check (here --note)."""
    import argparse, sqlite3, pytest
    s = _site()
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE events (id INTEGER, ts TEXT, project TEXT, item TEXT, kind TEXT, msg TEXT)")
    c.execute("INSERT INTO events VALUES (1, '2026-12-13', 'FA', 'x', 'HANDBACK', 'figure analysis/x/f.png')")
    monkeypatch.setattr(s, "ldb", lambda: c)
    monkeypatch.setattr(s, "unsent_figs", lambda proj, msg: ["analysis/x/f.png"])
    with pytest.raises(SystemExit) as x:
        s.cmd_ack(argparse.Namespace(events=["E1"], note=None, no_writeup=None, unsent_ok=None))
    assert "figures not yet sent" not in str(x.value) and "still owed at the Stop" in capsys.readouterr().err
