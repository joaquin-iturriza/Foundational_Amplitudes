"""git_verify_guard's ownership checks (agent_redesign 2026-12-20): a plain commit carrying another study's lines, a
commit as another study, a discard of another study's uncommitted lines, a history rewrite by an agent."""
import importlib.util, json, os, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_commit_own import repo, edit, co  # noqa: E402,F401

spec = importlib.util.spec_from_file_location("gvg", os.path.join(ROOT, ".claude", "hooks", "git_verify_guard.py"))
gvg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gvg)


def why(cmd, r, aid=None, tmp=None):
    inp = {"agent_id": aid, "session_id": "sess", "transcript_path": str(tmp / "proj" / "sess.jsonl")} if aid else {}
    return gvg.ownership(gvg.run_segments(cmd), str(r), inp)


@pytest.fixture
def two(repo, tmp_path, monkeypatch):
    r, g, agent = repo
    monkeypatch.setattr(gvg, "shared_checkout", lambda repo: True)
    a, b = agent("a1", "loop_r: w"), agent("b1", "kit_benchmark: w")
    edit(r, "docs/results.tex", "para 2 line\n", "para 2 LOOP_R\n", "a1", a)
    edit(r, "docs/results.tex", "para 7 line\n", "para 7 KIT\n", "b1", b)
    return r, g, tmp_path


def test_plain_commit_with_foreign_lines_refused(two):
    r, g, tmp = two
    w = why('git commit -m "kit_benchmark: x" -- docs/results.tex', r, "b1", tmp)
    assert w and "loop_r" in w and "tools/commit_own.py kit_benchmark" in w


def test_commit_of_own_only_file_passes(two):
    r, g, tmp = two
    (r / "tools" / "x.py").write_text("x = 1\n")
    assert why('git commit -m "kit_benchmark: x" -- tools/x.py', r, "b1", tmp) is None


def test_commit_as_another_study_refused(two):
    r, g, tmp = two
    assert "only its own study" in why('git commit -m "loop_r: x" -- tools/commit_own.py', r, "b1", tmp)
    assert "only its own study" in why("python3 tools/commit_own.py loop_r -m 'loop_r: x' -- docs/results.tex", r,
                                       "b1", tmp)
    assert why("python3 tools/commit_own.py kit_benchmark -m 'kit_benchmark: x' -- docs/results.tex", r, "b1",
               tmp) is None


def test_discards_refused_branch_checkout_passes(two):
    r, g, tmp = two
    for c in ("git checkout -- docs/results.tex", "git checkout docs/results.tex", "git restore docs/results.tex",
              "git reset --hard", "git stash", "git checkout -- ."):
        assert "would discard" in (why(c, r, "b1", tmp) or ""), c
    g("branch", "side")
    assert why("git checkout side", r, "b1", tmp) is None
    assert why("git restore --staged docs/results.tex", r, "b1", tmp) is None
    assert why("git stash list", r, "b1", tmp) is None


def test_history_by_the_fact_not_the_name(two):
    r, g, tmp = two          # reads and recoveries pass here; a rewrite of trunk is refused by reference-transaction
    for c in ("git symbolic-ref --short HEAD", "git rebase --abort", "git commit-tree HEAD^{tree} -p HEAD -m x",
              "git clean -n", "git clean -fd analysis/foo"):
        assert why(c, r, "b1", tmp) is None, c
    assert "FA_HISTORY_REWRITE" in why("FA_HISTORY_REWRITE=x git reset --hard HEAD~1", r, "b1", tmp)


def test_paths_from_a_subdirectory_and_directories(two):
    r, g, tmp = two
    assert "loop_r" in (why('git commit -a -m "kit_benchmark: x"', r / "docs", "b1", tmp) or "")
    assert "loop_r" in (why('git commit -m "kit_benchmark: x" -- docs/', r, "b1", tmp) or "")
    assert "would discard" in (why("git checkout docs", r, "b1", tmp) or "")
    rc, out = co.commit("kit_benchmark", [], "kit_benchmark: dir", ["docs"], root=str(r))
    assert rc == 0 and "KIT" in g("show", "HEAD:docs/results.tex") and "LOOP_R" not in g("show", "HEAD:docs/results.tex")


def test_history_variable_named_as_data_passes(two):
    r, g, tmp = two          # the 2026-12-20 misfire: a grep for the variable's text was refused
    assert why("grep -n 'FA_HISTORY_REWRITE=<reason>' notes.txt", r, "b1", tmp) is None
    assert "FA_HISTORY_REWRITE" in why("env FA_HISTORY_REWRITE=x git branch -f trunk HEAD~1", r, "b1", tmp)
    assert "FA_HISTORY_REWRITE" in why("export FA_HISTORY_REWRITE=x", r, "b1", tmp)


def test_staged_binary_does_not_turn_the_check_off(two):
    """a staged PNG made the guard's text-mode `git show :path` raise, and the check was skipped"""
    r, g, tmp = two
    g("add", "docs/results.tex")
    (r / "f.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\r")
    g("add", "f.png")
    w = why('git commit -m "kit_benchmark: x"', r, "b1", tmp)
    assert w and "loop_r" in w
