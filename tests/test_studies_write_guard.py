""".claude/hooks/studies_write_guard.py (design C2): a Write of an existing STUDIES.md is refused (it would wipe other
workers' sections); Edit, MultiEdit, another file, and a STUDIES.md that does not exist yet pass; bad input exits 0.
Run through the dispatcher as settings.json registers it."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")


def rc(payload, raw=None):
    p = subprocess.run([sys.executable, os.path.join(HOOKS, "dispatch.py"), "studies_write_guard.py"],
                       input=raw if raw is not None else json.dumps(payload), capture_output=True, text=True,
                       env=dict(os.environ, DISPATCH_STATE=os.path.join(tempfile.mkdtemp(), "st.json")))
    return p.returncode, p.stderr


def test_write_of_studies_refused():
    code, err = rc({"tool_name": "Write", "tool_input": {"file_path": os.path.join(ROOT, "STUDIES.md"),
                                                         "content": "# Studies\n"}})
    assert code == 2 and "Edit" in err, (code, err)


def test_others_pass():
    d = tempfile.mkdtemp()
    for p in (
            {"tool_name": "Edit", "tool_input": {"file_path": os.path.join(ROOT, "STUDIES.md"), "old_string": "a",
                                                 "new_string": "b"}},
            {"tool_name": "MultiEdit", "tool_input": {"file_path": os.path.join(ROOT, "STUDIES.md"), "edits": []}},
            {"tool_name": "Write", "tool_input": {"file_path": os.path.join(d, "notes.txt"), "content": "x"}},
            {"tool_name": "Write", "tool_input": {"file_path": os.path.join(d, "STUDIES.md"), "content": "new"}}):
        assert rc(p)[0] == 0, p
    assert rc(None, raw="not json")[0] == 0


def test_registered():
    s = json.load(open(os.path.join(ROOT, ".claude", "settings.json")))
    assert any(h["matcher"] == "Write" and any("studies_write_guard.py" in x["command"] for x in h["hooks"])
               for h in s["hooks"]["PreToolUse"])
