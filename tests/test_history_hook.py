""".githooks/reference-transaction: trunk only moves forward (agent_redesign 2026-12-20, the commit-tree + update-ref
rewrite of three unpushed commits). Each rewrite form is refused; a commit, a fast-forward merge and an unstaging pass."""
import os, subprocess, sys
import pytest

HOOKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".githooks")


@pytest.fixture
def repo(tmp_path):
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    os.symlink(os.path.join(HOOKS, "reference-transaction"), hooks / "reference-transaction")
    r = tmp_path / "r"
    r.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    env.pop("FA_HISTORY_REWRITE", None)

    def g(*a, ok=True, extra=None):
        p = subprocess.run(["git", "-C", str(r)] + list(a), capture_output=True, text=True, env={**env, **(extra or {})})
        assert (p.returncode == 0) == ok, (a, p.stdout, p.stderr)
        return p.stdout.strip()
    g("init", "-q", "-b", "trunk")
    g("config", "core.hooksPath", str(hooks))
    for i in range(3):
        (r / "f").write_text("%d\n" % i)
        g("add", "f")
        g("commit", "-qm", "c%d" % i)
    (r / ".claude" / "hooks").mkdir(parents=True)
    return r, g


def test_rewrites_refused(repo):
    r, g = repo
    head = g("rev-parse", "HEAD")
    g("commit", "--amend", "-qm", "reworded", ok=False)
    g("reset", "--hard", "-q", "HEAD~1", ok=False)
    g("branch", "-f", "side", "HEAD~1")
    g("checkout", "-q", "side")
    g("branch", "-f", "trunk", "HEAD", ok=False)
    g("checkout", "-q", "trunk")
    t = g("commit-tree", "HEAD^{tree}", "-p", "HEAD~2", "-m", "rewritten")
    g("update-ref", "refs/heads/trunk", t, head, ok=False)
    p = subprocess.run([sys.executable, "-c", "import subprocess,sys; sys.exit(subprocess.call(['git','-C',%r,"
                        "'update-ref','refs/heads/trunk',%r]))" % (str(r), t)], capture_output=True)
    assert p.returncode != 0
    assert g("rev-parse", "HEAD") == head
    g("update-ref", "-d", "refs/heads/trunk")                       # a deletion passes (pack-refs reports one)...
    g("update-ref", "refs/heads/trunk", t, ok=False)                # ...but recreating trunk elsewhere is judged
    g("update-ref", "refs/heads/trunk", head)                       # back where it was passes


def test_forward_moves_pass(repo):
    r, g = repo
    g("checkout", "-q", "-b", "w")
    (r / "f").write_text("w\n")
    g("commit", "-qam", "w")
    g("checkout", "-q", "trunk")
    g("merge", "-q", "--ff-only", "w")
    (r / "f").write_text("x\n")
    g("add", "f")
    g("reset", "-q", "--", "f")
    g("commit", "-qam", "plain")
    g("branch", "-f", "w", "HEAD~2")        # other branches are not judged
    g("pack-refs", "--all")                 # packing a loose trunk is reported as its deletion
    g("gc", "-q")


def test_named_rewrite_passes_and_is_logged(repo):
    r, g = repo
    g("reset", "--hard", "-q", "HEAD~1", extra={"FA_HISTORY_REWRITE": "attribution removal"})
    log = (r / ".claude" / "hooks" / "incidents.jsonl").read_text()
    assert "attribution removal" in log
