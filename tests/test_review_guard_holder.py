"""One reviewer per backlog, resumed reviewers included: replay of 2026-11-24, two claudemd-keepers both ran
`begin` in the same second and the second one's `advance` swept the other's backlog."""
import importlib.util, os, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))


def guard(state):
    spec = importlib.util.spec_from_file_location("review_guard", os.path.join(ROOT, ".claude", "hooks", "review_guard.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.STATE, m.LOG = state, os.path.join(state, "lock_calls.log")
    return m


def call(m, agent, verb):
    return m.bash({"agent_type": "claudemd-keeper", "agent_id": agent,
                   "tool_input": {"command": "bash .claude/hooks/review_backlog.sh %s claudemd-keeper" % verb}})


def test_second_reviewer_refused():
    with tempfile.TemporaryDirectory() as st:
        m = guard(st)
        assert call(m, "a177", "begin") == 0
        open(os.path.join(st, "claudemd-keeper.lock"), "w").close()     # what review_backlog.sh begin writes
        assert call(m, "a313", "begin") == 2                             # the 19:26:20 double begin
        assert call(m, "a313", "advance") == 2                           # the 19:28:37 advance by the other one
        assert call(m, "a177", "advance") == 0                           # the holder releases its own lock
        os.unlink(os.path.join(st, "claudemd-keeper.lock"))              # advance removed it: a new reviewer may begin
        assert call(m, "a313", "begin") == 0
        assert "agent=a313" in open(m.LOG).read()


def test_dead_holder_expires_after_30_min_quiet(monkeypatch):
    """gate inventory 2026-12-13: a dead holder blocked other reviewers for up to 180 min (review_guard.py:87)."""
    with tempfile.TemporaryDirectory() as st, tempfile.TemporaryDirectory() as tr:
        m = guard(st)
        m.TRANSCRIPTS = tr
        assert call(m, "a177", "begin") == 0
        lock = os.path.join(st, "claudemd-keeper.lock")
        open(lock, "w").close()
        t = os.path.join(tr, "proj", "sess", "subagents", "agent-a177.jsonl")
        os.makedirs(os.path.dirname(t)); open(t, "w").close()
        old = __import__("time").time() - 40 * 60
        os.utime(lock, (old, old)); os.utime(t, (old, old))               # 40 min quiet, lock under 180 min
        assert call(m, "a313", "begin") == 0                             # dead holder: the next reviewer goes
        open(os.path.join(st, "claudemd-keeper.holder"), "w").write("a177\n")
        os.utime(t, None)                                                # the holder writes again: alive
        assert call(m, "a313", "begin") == 2
        # a holder that handed back its verdict (a FIX being applied) is quiet by design: the lock holds (repo-reviewer)
        open(t, "w").write('{"message": {"content": [{"type": "tool_use", "id": "t1", "name": "SubagentHandback", '
                           '"input": {"message": "FIX"}}]}}\n')
        os.utime(lock, (old, old)); os.utime(t, (old, old))
        assert call(m, "a313", "begin") == 2


if __name__ == "__main__":
    test_second_reviewer_refused()
    print("ok")
