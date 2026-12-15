"""Part-hold --forbids: site decide stores patterns, the Bash hook refuses commands matching them (main session and
agent alike), site submit matches them against the job script, a release lifts both."""
import importlib.machinery, importlib.util, json, os, subprocess, sys, tempfile
import pytest

SITE = os.path.expanduser("~/.local/bin/site")
HOOK = os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks", "part_hold_guard.py")
FORBIDS = [r"\bfilter-(?:repo|branch)\b[^\n]*(?:kit_|two[-_]?loop|vb_limits|--replace-text|--paths-from-file)",
           r"sha_remap\.py\s+(?=(?:apply\b|db\b[^\n]*--apply))[^\n]*(?:kit_|two[-_]?loop)"]


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setenv("CCORCH_HOME", tempfile.mkdtemp())
    l = importlib.machinery.SourceFileLoader("site_under_test2", SITE)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(l.name, l))
    l.exec_module(m)
    c = m.ldb()
    c.execute("INSERT INTO items (project,id,title,decision,scope,status,created,updated) VALUES "
              "('FA','kit','kit','D1','s','active',0,0)")
    c.commit()
    monkeypatch.setattr(m, "user_said", lambda q, p: ["2026-12-15T00:00"])
    monkeypatch.setattr(m, "project_of", lambda p: ({}, {}))
    return m


def decide(m, kind, covers, forbids=None):
    m.cmd_decide(type("A", (), dict(kind=kind, project="FA", quote="2. not for now", covers=covers, note=None,
                                    supersedes=None, forbids=forbids)))


def refuses(m, cmd, agent=None, cwd=None):
    """run the hook on cmd with the ledger of m (a fake `site` printing m's part-holds)."""
    d = tempfile.mkdtemp()
    fake = os.path.join(d, "site")
    open(os.path.join(d, "out.json"), "w").write(json.dumps(m.part_holds("FA")))
    open(fake, "w").write("#!/bin/sh\ncat %s/out.json\n" % d)
    os.chmod(fake, 0o755)
    inp = {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": cwd or os.getcwd(), "session_id": "s"}
    if agent:
        inp["agent_id"] = agent
    env = dict(os.environ, DISPATCH_SITE=fake, CLAUDE_PROJECT_DIR=os.getcwd(), DISPATCH_PROJECTS=PROJ)
    r = subprocess.run([sys.executable, HOOK], input=json.dumps(inp), capture_output=True, text=True, env=env)
    return r.returncode == 2, r.stderr


PROJ = os.path.join(tempfile.mkdtemp(), "projects.toml")
open(PROJ, "w").write('[projects.FA]\nlocal = "%s"\n' % os.getcwd())

BAD = ["git filter-repo --path backups/kit_x --invert-paths", "git filter-branch --tree-filter 'rm kit_vb_limits.json' HEAD",
       "cd /tmp && git filter-repo --source %s --path kit_x" % os.getcwd(), "git -C %s filter-repo --path kit_x" % os.getcwd(),
       "bash -c 'git filter-repo --replace-text r.txt'", "git filter-repo --path 'kit_vb_limits.json' --invert-paths",
       "python3 tools/sha_remap.py apply backups/kit_twoloop/commit-map f.txt",
       "python3 tools/sha_remap.py db backups/kit_twoloop/commit-map runs.db --apply"]
OK = ["git log --oneline", "git commit -m 'x'", "git push", "git push --force origin trunk", "git push -f", "git push origin +trunk",
      "git commit -m 'git filter-repo kit_x'", "echo 'git filter-repo kit_x'", "git filter-repo --message-callback 'return message'",
      "git log --grep='filter-repo kit_x'", "cat <<EOF > n.txt\ngit filter-repo kit_x\nEOF",
      "python3 tools/sha_remap.py scan commit-map f.txt", "python3 tools/sha_remap.py apply .git/filter-repo/commit-map f.txt"]


@pytest.mark.parametrize("agent", [None, "agent-abc"])
def test_hook_refuses_for_main_and_agent(site, agent):
    decide(site, "hold", "kit:git_history_rewrite", FORBIDS)
    for c in BAD:
        bad, err = refuses(site, c, agent)
        assert bad, c
    assert "D1 holds kit:git_history_rewrite in Joaquin's words '2. not for now': this command does it" in err or "holds" in err


def test_hook_passes_other_git_and_data(site):
    decide(site, "hold", "kit:git_history_rewrite", FORBIDS)
    for c in OK:
        assert not refuses(site, c)[0], c


def test_other_repo_passes(site, tmp_path):
    decide(site, "hold", "kit:git_history_rewrite", FORBIDS)
    assert not refuses(site, "git filter-repo --path kit_x", cwd=str(tmp_path))[0]
    assert not refuses(site, "git -C %s filter-repo --path kit_x" % tmp_path)[0]
    assert refuses(site, "git filter-repo --path kit_x --source %s" % os.getcwd(), cwd=str(tmp_path))[0]


def test_no_patterns_or_unreadable_ledger_refuses_nothing(site):
    decide(site, "hold", "kit:git_history_rewrite")
    assert not refuses(site, "git push -f")[0]
    decide(site, "release", "kit:git_history_rewrite")
    assert site.part_holds("FA") == []


def test_release_lifts_refusal(site):
    decide(site, "hold", "kit:git_history_rewrite", FORBIDS)
    assert refuses(site, "git filter-repo --path kit_x")[0]
    decide(site, "release", "kit:git_history_rewrite")
    assert not refuses(site, "git filter-repo --path kit_x")[0]


def test_submit_check_matches_script_content(site):
    site.cfg_projects = lambda: {"FA": {"ledger": True}}
    decide(site, "hold", "kit:git_history_rewrite", FORBIDS)
    site.part_hold_check("FA", "kit", "sweep", "job.sh", script="python run.py")
    with pytest.raises(SystemExit):
        site.part_hold_check("FA", "kit", "sweep", "job.sh", script="#!/bin/bash\ngit filter-repo --path kit_x\n")
    decide(site, "release", "kit:git_history_rewrite")
    site.part_hold_check("FA", "kit", "sweep", "job.sh", script="git filter-repo --path kit_x")


def test_forbids_needs_part_hold_and_valid_regex(site):
    with pytest.raises(SystemExit):
        decide(site, "hold", "kit", ["x"])
    with pytest.raises(SystemExit):
        decide(site, "hold", "kit:p", ["("])


def test_unreadable_ledger_refuses_nothing():
    inp = {"tool_name": "Bash", "tool_input": {"command": "git filter-repo --path kit_x"}, "cwd": os.getcwd()}
    env = dict(os.environ, DISPATCH_SITE="/nonexistent/site", DISPATCH_PROJECTS=PROJ, CLAUDE_PROJECT_DIR=os.getcwd())
    assert subprocess.run([sys.executable, HOOK], input=json.dumps(inp), text=True, env=env, capture_output=True).returncode == 0
