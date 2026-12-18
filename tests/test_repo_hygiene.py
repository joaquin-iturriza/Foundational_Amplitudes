"""The repository stays at trunk, main and live worktrees (agent_redesign step 20, D334). Each case runs in a temporary
git world (a bare origin and a clone holding copies of the scripts under test); the real repository is not touched.
  remove_worktree.sh   a merged branch is deleted here and on origin; a remote copy with commits trunk lacks is kept;
                       a merged branch with a stale upstream is deleted (git branch -d refused it, 2026-11-04);
                       a detached worktree whose HEAD trunk lacks is refused unless --discard (repo-reviewer, a44a2ca8);
                       a remote copy pushed past a stale tracking ref is kept (the ancestry test read the stale ref)
  auto_push.sh         trunk is pushed; a feature branch is never published
  repo_hygiene.py      an ended agent's merged worktree is folded and removed (--fold-agents), a running one is kept,
                       an ended one with unmerged commits is listed; merged local and remote branches are listed;
                       a clean world exits 0; an agent with no transcript is listed, never folded; a live worker is
                       never folded nor listed (a background launch pending in its transcript, or its id in a
                       not-done section's "in flight"); one named only by a done section is folded; an unreadable
                       STUDIES.md folds nothing (design H12); an open model-trial arm is not listed, a recorded one is;
                       a launch pending over 2 days is listed as agent_waiting_stale, never folded (finding 5)
  model_trial.py       setup makes a detached worktree (no zz_trial_* branch)

    .venv-cpu/bin/python tests/test_repo_hygiene.py
"""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import atexit, json, os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd, cwd, check=True, env=None):
    r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, env=env)
    if check and r.returncode:
        raise AssertionError("%s -> %d\n%s%s" % (cmd, r.returncode, r.stdout, r.stderr))
    return r.stdout + r.stderr


def world():
    t = tempfile.mkdtemp(prefix="repo_hygiene_")
    atexit.register(shutil.rmtree, t, True)
    sh("git init -q --bare -b trunk origin.git", t)
    sh("git clone -q origin.git repo 2>/dev/null; true", t)
    r = os.path.join(t, "repo")
    sh("git checkout -q -b trunk 2>/dev/null || true; git config user.email t@t; git config user.name t", r)
    for f in ("scripts/remove_worktree.sh", "scripts/fold_worktree.sh", "tools/repo_hygiene.py", "tools/outbox.py",
              ".claude/hooks/words_log.py", ".claude/hooks/auto_push.sh"):
        os.makedirs(os.path.dirname(os.path.join(r, f)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, f), os.path.join(r, f))
    open(os.path.join(r, ".gitignore"), "w").write("worktrees/\n.claude/worktrees/\n")
    open(os.path.join(r, "STUDIES.md"), "w").write("# Studies\n")
    sh("git add -A && git commit -qm base && git push -q -u origin trunk", r)
    return t, r


def feature(r, path, br, merge=True, push=False):
    sh("git worktree add -q -b %s %s trunk" % (br, path), r)
    w = os.path.join(r, path)
    open(os.path.join(w, br + ".txt"), "w").write(br)
    sh("git add -A && git commit -qm %s" % br, w)
    if push:
        sh("git push -q -u origin %s" % br, w)
    if merge:
        sh("git merge -q --no-edit %s" % br, r)
    return w


def remote_heads(t):
    return set(l.split("refs/heads/")[1] for l in sh("git ls-remote --heads origin.git", t).split("\n") if l)


def test_remove_worktree_deletes_remote_copy():
    t, r = world()
    feature(r, "worktrees/wt-a", "a", merge=True, push=True)          # merged, remote copy in trunk
    w = feature(r, "worktrees/wt-b", "b", merge=False, push=True)     # remote copy gets a commit trunk lacks
    open(os.path.join(w, "b2.txt"), "w").write("x")
    sh("git add -A && git commit -qm b2 && git push -q", w)
    sh("git reset -q --hard HEAD~1", w)                               # local b back to its first commit
    sh("git merge -q --no-edit b", r)
    out = sh("bash scripts/remove_worktree.sh worktrees/wt-a", r)
    assert "deleted origin/a" in out and "a" not in remote_heads(t), out
    assert sh("git branch --list a", r).strip() == ""
    out = sh("bash scripts/remove_worktree.sh worktrees/wt-b", r)
    assert "origin/b (" in out and "has commits trunk lacks; kept" in out and "b" in remote_heads(t), out
    assert sh("git branch --list b", r).strip() == "", "local merged b deleted although its upstream is ahead"


def test_auto_push_trunk_only():
    t, r = world()
    feature(r, "worktrees/wt-c", "c", merge=False)
    open(os.path.join(r, "t.txt"), "w").write("t")
    sh("git add -A && git commit -qm t", r)
    out = sh("bash .claude/hooks/auto_push.sh", r, env=dict(os.environ, CLAUDE_PROJECT_DIR=r))
    assert "c" not in remote_heads(t), out
    assert sh("git rev-parse trunk", r) == sh("git rev-parse trunk", os.path.join(t, "origin.git")), out


def test_auto_push_ignores_stale_claims_gate():
    """design 2026-12 C10: every committed trunk commit goes out, even when `plan claims --verified` names an older
    commit (the gate went stale on 12-17 and held every push); the git hooks check the claims."""
    t, r = world()
    old = sh("git rev-parse HEAD", r)
    os.makedirs(os.path.join(r, "plan"), exist_ok=True)
    open(os.path.join(r, "plan", "plan.yaml"), "w").write("entries: []\n")
    os.makedirs(os.path.join(r, "tools"), exist_ok=True)
    open(os.path.join(r, "tools", "plan.py"), "w").write("print(%r)\n" % old)
    sh("git add -A && git commit -qm t2", r)
    out = sh("bash .claude/hooks/auto_push.sh", r, env=dict(os.environ, CLAUDE_PROJECT_DIR=r))
    assert sh("git rev-parse trunk", r) == sh("git rev-parse trunk", os.path.join(t, "origin.git")), out


def transcript(tdir, aid, ended, age):
    d = os.path.join(tdir, "sess", "subagents")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "agent-%s.jsonl" % aid)
    msg = {"type": "assistant", "message": {"stop_reason": "end_turn" if ended else "tool_use", "content": []}}
    open(f, "w").write(json.dumps(msg) + "\n")
    os.utime(f, (time.time() - age, time.time() - age))


def test_repo_hygiene_folds_ended_agents_and_lists_the_rest():
    t, r = world()
    tdir = os.path.join(t, "transcripts")
    ended, running, unmerged = "a" + "1" * 16, "a" + "2" * 16, "a" + "3" * 16
    for aid, merge in ((ended, True), (running, True), (unmerged, False)):
        feature(r, ".claude/worktrees/agent-%s" % aid, "worktree-agent-%s" % aid, merge=merge)
    transcript(tdir, ended, True, 3600)
    transcript(tdir, running, True, 60)            # wrote a minute ago: still running
    transcript(tdir, unmerged, True, 3600)
    sh("git branch merged_left trunk && git push -q origin merged_left", r)
    env = dict(os.environ, HYGIENE_TRANSCRIPTS=tdir)
    p = subprocess.run([sys.executable, "tools/repo_hygiene.py", "--fold-agents", "--no-fetch"], cwd=r,
                       capture_output=True, text=True, env=env)
    out = p.stdout + p.stderr
    sh("git fetch -q --prune origin", r)
    assert p.returncode == 1, out
    assert "folded and removed .claude/worktrees/agent-%s" % ended in out, out
    assert not os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + ended)), out
    assert os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + running)), out
    assert "agent_unmerged" in out and unmerged in out, out
    assert "branch_merged    merged_left" in out, out
    p = subprocess.run([sys.executable, "tools/repo_hygiene.py", "--no-fetch"], cwd=r, capture_output=True,
                       text=True, env=env)
    assert "remote_merged    origin/merged_left" in p.stdout, p.stdout
    # clean world: only trunk
    t2, r2 = world()
    p = subprocess.run([sys.executable, "tools/repo_hygiene.py", "--no-fetch"], cwd=r2, capture_output=True,
                       text=True, env=env)
    assert p.returncode == 0 and "repo_hygiene: clean" in p.stdout, p.stdout


def test_model_trial_setup_is_detached():
    src = open(os.path.join(ROOT, "tools", "model_trial.py")).read()
    body = src[src.index("def setup("):src.index("\n\n\n", src.index("def setup("))]
    assert '"--detach"' in body and '"-b"' not in body, body


def test_remove_worktree_refuses_detached_head_not_in_trunk():
    t, r = world()
    sh("git worktree add -q --detach worktrees/zz_d trunk", r)
    w = os.path.join(r, "worktrees/zz_d")
    open(os.path.join(w, "d.txt"), "w").write("d")
    sh("git add -A && git commit -qm d", w)
    sha = sh("git rev-parse HEAD", w).strip()
    p = subprocess.run("bash scripts/remove_worktree.sh worktrees/zz_d", cwd=r, shell=True, capture_output=True,
                       text=True)
    assert p.returncode == 1 and sha in p.stderr and os.path.isdir(w), p.stdout + p.stderr
    out = sh("bash scripts/remove_worktree.sh worktrees/zz_d --discard", r)
    assert "discarding" in out and sha in out and not os.path.isdir(w), out
    sh("git worktree add -q --detach worktrees/zz_e trunk", r)          # detached at a trunk commit: removed
    sh("bash scripts/remove_worktree.sh worktrees/zz_e", r)
    assert not os.path.isdir(os.path.join(r, "worktrees/zz_e"))


def test_remove_worktree_keeps_remote_ahead_of_stale_tracking_ref():
    t, r = world()
    feature(r, "worktrees/wt-s", "s", merge=True, push=True)     # origin/s tracking ref here: in trunk
    sh("git clone -q -b s origin.git other", t)                   # someone else pushes to s; no fetch here
    o = os.path.join(t, "other")
    sh("git config user.email o@o; git config user.name o", o)
    open(os.path.join(o, "s2.txt"), "w").write("s2")
    sh("git add -A && git commit -qm s2 && git push -q origin s", o)
    assert sh("git merge-base --is-ancestor refs/remotes/origin/s trunk && echo stale", r).strip() == "stale"
    # a fetch that cannot update the tracking ref (here a held ref lock; offline or a lock in real use) left it stale
    os.makedirs(os.path.join(r, ".git/refs/remotes/origin"), exist_ok=True)
    open(os.path.join(r, ".git/refs/remotes/origin/s.lock"), "w").close()
    out = sh("bash scripts/remove_worktree.sh worktrees/wt-s", r)
    assert "origin/s (" in out and "kept" in out and "s" in remote_heads(t), out


def hygiene(r, env, *args):
    p = subprocess.run([sys.executable, "tools/repo_hygiene.py", "--no-fetch"] + list(args), cwd=r,
                       capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def waiting_transcript(tdir, aid, notified, launched=None):
    """a worker that launched `site wait` in the background and ended its turn; `notified`: the task-notification came;
    `launched`: the launch record's timestamp (ISO), none by default"""
    d = os.path.join(tdir, "sess", "subagents")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "agent-%s.jsonl" % aid)
    tu = "toolu_w" + aid
    recs = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": tu, "name": "Bash", "input": {
                "command": "site wait FA --item x", "run_in_background": True}}]}, "timestamp": launched},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tu,
                                                      "content": "Command running in background with ID: b%s" % aid[:6]}]}},
            {"type": "assistant", "message": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "waiting"}]}}]
    if notified:
        recs.append({"type": "user", "message": {"content": "<task-notification><tool-use-id>%s</tool-use-id>"
                                                            "<status>completed</status></task-notification>" % tu}})
        recs.append({"type": "assistant", "message": {"stop_reason": "end_turn", "content": []}})
    open(f, "w").write("".join(json.dumps(x) + "\n" for x in recs))
    os.utime(f, (time.time() - 3600, time.time() - 3600))


def test_repo_hygiene_never_folds_unknown_agent_or_live_worker():
    """design H12: a worker waiting on its `site wait` has ended its turn; it is live while its launch is pending or
    a not-done section's "in flight" names it, and an unreadable STUDIES.md folds nothing"""
    t, r = world()
    tdir = os.path.join(t, "transcripts")
    unknown, waiting, flight, woke, done_only = ("a" + c * 16 for c in "45678")
    for aid in (unknown, waiting, flight, woke, done_only):
        feature(r, ".claude/worktrees/agent-%s" % aid, "worktree-agent-%s" % aid, merge=True)
    waiting_transcript(tdir, waiting, notified=False)
    waiting_transcript(tdir, woke, notified=True)          # its wait came back and it ended: folded
    transcript(tdir, flight, True, 3600)
    transcript(tdir, done_only, True, 3600)
    open(os.path.join(r, "STUDIES.md"), "w").write(
        "# Studies\n\n## s1: open\n\n- status: running\n- in flight: worker %s, its site wait on FA-ccin2p3-0000000a\n\n"
        "## s2: closed\n\n- status: done\n- in flight: worker %s\n" % (flight, done_only))
    env = dict(os.environ, HYGIENE_TRANSCRIPTS=tdir)
    bad = dict(env, HYGIENE_STUDIES=os.path.join(t, "no_such_STUDIES.md"))
    rc, out = hygiene(r, bad, "--fold-agents")
    assert rc != 0 and "No such file" in out, out
    for aid in (unknown, waiting, flight, woke, done_only):          # an unreadable source folds nothing
        assert os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + aid)), out
    rc, out = hygiene(r, env, "--fold-agents")
    for aid in (unknown, waiting, flight):
        assert os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + aid)), out
    for aid in (woke, done_only):
        assert not os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + aid)), out
    assert rc == 1 and "agent_unknown" in out and unknown in out, out
    assert waiting not in out, out
    assert flight not in out, out     # named in flight, its wait just ended, not yet resumed: kept silently
    transcript(tdir, flight, True, 3 * 86400)                      # the same, quiet for 3 days: a stale id
    rc, out = hygiene(r, env, "--fold-agents")
    assert os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + flight)), out
    assert "agent_flight_stale" in out and flight in out and "s1's" in out, out


def test_repo_hygiene_in_flight_field_shapes():
    """W2 (design review of item 4): two workers on one study (inline and on an indented line) are both live; a
    section whose status is "Done" holds nothing; a `## ` line inside a section does not cut it from its status;
    an empty field yields nothing and does not absorb the next field"""
    t, r = world()
    tdir = os.path.join(t, "transcripts")
    a1, a2, done_cap, inner = ("a" + c * 16 for c in "cdef")
    for aid in (a1, a2, done_cap, inner):
        feature(r, ".claude/worktrees/agent-%s" % aid, "worktree-agent-%s" % aid, merge=True)
        waiting_transcript(tdir, aid, notified=False)
    open(os.path.join(r, "STUDIES.md"), "w").write(
        "# Studies\n\n## s1: open\n\n- status: running\n- in flight: worker %s, site wait on FA-ccin2p3-0000000a\n"
        "  - worker %s (part b), site wait on FA-ccin2p3-0000000b\n- next steps:\n\n"
        "## s2: closed\n\n- status: Done (2026-12-18)\n- in flight: worker %s\n\n"
        "## s3: open with an inner heading\n\n## notes\n- status: held\n- in flight: worker %s\n\n"
        "## s4: empty\n\n- status: running\n- in flight:\n- next steps:\n  - [1] x %s (ready)\n"
        % (a1, a2, done_cap, inner, "a" + "0" * 16))
    sys.path.insert(0, os.path.join(r, "tools"))
    import importlib
    os.environ["HYGIENE_STUDIES"] = os.path.join(r, "STUDIES.md")
    try:
        import repo_hygiene
        importlib.reload(repo_hygiene)
        got = repo_hygiene.in_flight_ids()
    finally:
        del os.environ["HYGIENE_STUDIES"]
        sys.path.pop(0)
    assert got == {a1: "s1", a2: "s1", inner: "s3"}, got


def test_repo_hygiene_lists_a_stale_waiting_agent():
    """repo-reviewer finding 5 (H review): a worker whose background launch got no notification for over 2 days (its
    session killed, a reboot) is listed as agent_waiting_stale, never folded; one pending for a day stays silent"""
    t, r = world()
    tdir = os.path.join(t, "transcripts")
    stale, fresh = "a" + "9" * 16, "a" + "b" * 16
    for aid in (stale, fresh):
        feature(r, ".claude/worktrees/agent-%s" % aid, "worktree-agent-%s" % aid, merge=True)
    iso = lambda age: time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() - age))
    waiting_transcript(tdir, stale, notified=False, launched=iso(3 * 86400))
    waiting_transcript(tdir, fresh, notified=False, launched=iso(86400))
    rc, out = hygiene(r, dict(os.environ, HYGIENE_TRANSCRIPTS=tdir), "--fold-agents")
    for aid in (stale, fresh):
        assert os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + aid)), out
    assert rc == 1 and "agent_waiting_stale" in out and stale in out and fresh not in out, out
    assert "branch_merged    worktree-agent-%s" % stale not in out, out


def test_repo_hygiene_open_trial_arm_not_listed():
    t, r = world()
    sh("git worktree add -q --detach worktrees/zz_trial_poolrow_sonnet trunk", r)
    rec = os.path.join(t, "model_trial.json")
    with open(rec, "w") as fh:
        fh.write(json.dumps({"runs": []}))
    env = dict(os.environ, HYGIENE_TRIAL_REC=rec)
    rc, out = hygiene(r, env)
    assert rc == 0 and "repo_hygiene: clean" in out, out
    with open(rec, "w") as fh:
        fh.write(json.dumps({"runs": [{"task": "poolrow", "arm": "sonnet"}]}))
    rc, out = hygiene(r, env)
    assert rc == 1 and "trial_done" in out and "zz_trial_poolrow_sonnet --discard" in out, out



def test_repo_hygiene_long_wait_named_in_flight_is_silent():
    """repo-reviewer W2 finding 1: a worker named in flight whose `site wait --sweep` has been pending 3 days (a sweep
    can run for days) is neither folded nor listed"""
    t, r = world()
    tdir = os.path.join(t, "transcripts")
    aid = "a" + "e" * 16
    feature(r, ".claude/worktrees/agent-%s" % aid, "worktree-agent-%s" % aid, merge=True)
    iso = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() - 3 * 86400))
    waiting_transcript(tdir, aid, notified=False, launched=iso)
    open(os.path.join(r, "STUDIES.md"), "w").write("# Studies\n\n## s1: open\n\n- status: running\n- in flight: "
                                                    "worker %s, its site wait --sweep\n" % aid)
    rc, out = hygiene(r, dict(os.environ, HYGIENE_TRANSCRIPTS=tdir), "--fold-agents")
    assert os.path.isdir(os.path.join(r, ".claude/worktrees/agent-" + aid)), out
    assert aid not in out, out


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("ok", k, flush=True)
    print("%d passed" % n)
