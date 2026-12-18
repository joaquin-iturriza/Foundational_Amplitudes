"""Keep the repository at trunk, main and the worktrees of live work (D334, Joaquin 2026-11-09: "make sure things are
set up so this can't happen again"). Run by the supervisor's maintain pass; a non-zero exit there is a MAINTAIN event.

    python3 tools/repo_hygiene.py [--fold-agents] [--no-fetch] [--json]

--fold-agents  every Agent-isolation worktree (.claude/worktrees/agent-<id>) whose agent has ended (its transcript's last
               assistant message ended the turn or called SubagentHandback, and nothing was written for 15 min) and
               whose HEAD is in trunk is folded and removed with scripts/remove_worktree.sh (results folded into the
               trunk, the worktree removed, its branch deleted here and on origin). Never folded: an agent with no
               transcript found (its state is unknown, so it is listed), and a live worker (design H12): one whose own
               transcript has a background Bash launch with no task-notification since (a worker waiting on its
               `site wait` has ended its turn), or whose agent id a not-done STUDIES.md section's "in flight" field
               names. Known case: a worker that ended while waiting on Joaquin (no launch pending, no id in flight)
               is folded after 15 minutes of quiet; its results are folded, and a fresh worker starts from the section.
Not listed: a running agent's worktree, a live worker's, and an open model-trial arm (a detached worktrees/zz_trial_<task>_<arm>
whose run analysis/agent_redesign/model_trial.json has not recorded yet).
The check (always): what live work does not explain, each listed with why:
  worktree_merged     a worktree (not the main checkout) whose HEAD is in trunk and that is not an agent's running one
  agent_unknown       an agent worktree whose agent has no transcript under HYGIENE_TRANSCRIPTS (never folded)
  agent_waiting_stale an ended agent with a background launch pending over 2 days (never folded)
  agent_flight_stale  an ended agent a not-done section's "in flight" names, quiet over 2 days with no launch pending,
                      or with one pending over 2 days: a stale id (never folded)
  agent_unmerged      an ended agent's worktree with commits trunk lacks (folding it would lose them: a person decides)
  trial_done          a model-trial arm whose run is recorded (remove it with scripts/remove_worktree.sh <wt> --discard)
  branch_merged       a local branch other than trunk/main, checked out in no worktree, already in trunk
  branch_orphan       a local branch other than trunk/main, checked out in no worktree, with commits trunk lacks
  remote_merged       a branch on origin other than trunk/main (and the retired ccin2p3, jeanzay) whose tip is in trunk
  remote_unmerged     a branch on origin other than trunk/main with commits trunk lacks
Exit 0 when nothing is listed, 1 otherwise (one summary line last, so the MAINTAIN event names the counts).
"""
import argparse, glob, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEEP = {"trunk", "main"}
KEEP_REMOTE = KEEP | {"ccin2p3", "jeanzay"}   # retired, kept on GitHub (fa-git-and-release)
TRANSCRIPTS = os.path.expanduser(os.environ.get("HYGIENE_TRANSCRIPTS", "~/.claude/projects/-home-joaquin-work-FA"))
QUIET_S = 900
STUDIES = os.environ.get("HYGIENE_STUDIES", os.path.join(ROOT, "STUDIES.md"))
TRIAL_REC = os.environ.get("HYGIENE_TRIAL_REC", os.path.join(ROOT, "analysis", "agent_redesign", "model_trial.json"))
TRIAL_ARMS = ("sonnet", "opuslow", "sonnetlow")     # tools/model_trial.py ARMS


def git(*a, cwd=ROOT, check=False):
    r = subprocess.run(["git", "-C", cwd] + list(a), capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(a), r.stderr.strip()))
    return r.stdout.strip(), r.returncode


def in_trunk(rev, cwd=ROOT):
    return git("merge-base", "--is-ancestor", rev, "trunk", cwd=cwd)[1] == 0


def worktrees():
    out, _ = git("worktree", "list", "--porcelain")
    wts, cur = [], {}
    for line in out.splitlines() + [""]:
        if not line:
            if cur:
                wts.append(cur)
            cur = {}
        elif line.startswith("worktree "):
            cur["path"] = line[9:]
        elif line.startswith("HEAD "):
            cur["head"] = line[5:]
        elif line.startswith("branch "):
            cur["branch"] = line[7:].replace("refs/heads/", "", 1)
    return wts


def agent_state(aid):
    """'running', 'ended' or 'unknown' (no transcript) for an agent id."""
    fs = glob.glob(os.path.join(TRANSCRIPTS, "*", "subagents", "agent-%s.jsonl" % aid))
    if not fs:
        return "unknown"
    f = max(fs, key=os.path.getmtime)
    if time.time() - os.path.getmtime(f) < QUIET_S:
        return "running"
    last = None
    with open(f, errors="replace") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") in ("assistant", "user"):
                last = d
    if not last or last.get("type") != "assistant":
        return "running"          # a tool result or a message waiting for the model: not ended
    m = last.get("message") or {}
    ended = m.get("stop_reason") == "end_turn" or any(
        isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "SubagentHandback"
        for b in m.get("content") or [])
    return "ended" if ended else "running"


def in_flight_ids():
    """{agent id: study} named in the "in flight" field of every STUDIES.md section that is not done; a STUDIES.md that
    cannot be read raises (a waiting worker unseen would be folded)."""
    with open(STUDIES) as fh:
        text = fh.read()
    out = {}
    # the split and the done test of tools/studies_index.py and sweep/prune.py (tests/test_studies_index.py checks all three)
    for sec in (x for x in re.split(r"(?m)^(?=## [A-Za-z0-9_.-]+:)", text) if x.startswith("## ")):
        st = re.search(r"^- status:\s*(.*)$", sec, re.M)
        if st and st.group(1).strip().lower().startswith("done"):
            continue
        study = sec.splitlines()[0][3:].split(":")[0].strip()
        for f in re.finditer(r"(?m)^- in flight:.*(?:\n[ \t]+.*)*", sec):
            for aid in re.findall(r"\b[0-9a-f]{16,17}\b", f.group(0)):
                out[aid] = study
    return out


STALE_LAUNCH_S = 2 * 86400   # a launch pending this long: its notification will not come (session killed, reboot)


def pending_launch(aid):
    """The launch time (epoch) of the agent's oldest background Bash launch with no task-notification since, read from
    its own transcript (a launch without a timestamp: the transcript's last write); None when there is none."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import outbox
    times = []
    for f in glob.glob(os.path.join(TRANSCRIPTS, "*", "subagents", "agent-%s.jsonl" % aid)):
        times += [x["launched_at"] or os.path.getmtime(f) for x in outbox.background_launches(f, "") if not x["ended"]]
    return min(times) if times else None


def quiet_since(aid):
    """the last write (epoch) of the agent's transcript; now when none is found (never stale on a missing file)"""
    return max([os.path.getmtime(f) for f in glob.glob(os.path.join(TRANSCRIPTS, "*", "subagents",
                                                                    "agent-%s.jsonl" % aid))] or [time.time()])


def trial_recorded(name):
    """True when worktrees/zz_trial_<task>_<arm>'s run is in the model-trial record, False while it is open."""
    rest = name[len("zz_trial_"):]
    task, _, arm = rest.rpartition("_")
    if arm not in TRIAL_ARMS:
        return True                  # not an arm name: not a trial this tool knows, so not explained
    try:
        runs = json.load(open(TRIAL_REC)).get("runs") or []
    except (OSError, ValueError):
        runs = []
    return any(r.get("task") == task and r.get("arm") == arm for r in runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-agents", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    found, done = [], []
    if not a.no_fetch:
        git("fetch", "--prune", "--quiet", "origin")
    agent_dir = os.path.join(ROOT, ".claude", "worktrees")
    live_branches = set()
    flight = in_flight_ids()
    for w in worktrees():
        p, br = w["path"], w.get("branch")
        if os.path.realpath(p) == os.path.realpath(ROOT):
            continue
        rel = os.path.relpath(p, ROOT)
        merged = in_trunk(w.get("head") or "HEAD", cwd=p) if os.path.isdir(p) else False
        if os.path.realpath(p).startswith(os.path.realpath(agent_dir) + os.sep):
            aid = os.path.basename(p)[len("agent-"):]
            st = agent_state(aid)
            since = pending_launch(aid) if st == "ended" else None
            if st == "ended" and aid in flight and (time.time() - since > STALE_LAUNCH_S if since is not None
                                                    else time.time() - quiet_since(aid) > STALE_LAUNCH_S):
                # named in flight with nothing pending and quiet over 2 days (or a launch pending that long): a stale
                # id; inside that window it is a worker whose wait just ended, not yet resumed, kept silently
                found.append(("agent_flight_stale", rel, "agent %s ended with %s, but %s's \"in flight\" names it: "
                              "resume it, or clear its id from the field (HEAD %s)" % (
                                  aid, "no background launch pending and quiet over 2 days" if since is None else
                                  "a launch pending since %s (over 2 days)" % time.strftime("%Y-%m-%d %H:%M",
                                                                                          time.localtime(since)),
                                  flight[aid], "in trunk" if merged else "has commits trunk lacks")))
                if br:
                    live_branches.add(br)
                continue
            if aid not in flight and since is not None and time.time() - since > STALE_LAUNCH_S:
                # never folded (its wait may yet be resumed), but listed: a notification this late will not come
                found.append(("agent_waiting_stale", rel, "agent %s ended with a background launch pending since %s "
                              "(over 2 days, no notification): resume or stop it (HEAD %s)" % (
                                  aid, time.strftime("%Y-%m-%d %H:%M", time.localtime(since)),
                                  "in trunk" if merged else "has commits trunk lacks")))
                if br:
                    live_branches.add(br)
                continue
            if (aid in flight and st != "unknown") or since is not None:
                if br:
                    live_branches.add(br)
                continue              # a live worker waiting on its runs: its work explains it
            if st == "unknown":
                found.append(("agent_unknown", rel, "agent %s has no transcript under %s; never folded (HEAD %s)" % (
                    aid, TRANSCRIPTS, "in trunk" if merged else "has commits trunk lacks")))
                if br:
                    live_branches.add(br)
                continue
            if st == "running":
                if br:
                    live_branches.add(br)
                continue
            if not merged:
                found.append(("agent_unmerged", rel, "agent %s %s; branch %s has commits trunk lacks" % (aid, st, br)))
                if br:
                    live_branches.add(br)
                continue
            if a.fold_agents:
                r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "remove_worktree.sh"), rel], cwd=ROOT,
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    done.append("folded and removed %s (agent %s %s, branch %s)" % (rel, aid, st, br))
                    continue
                found.append(("worktree_merged", rel, "agent %s %s; remove_worktree.sh refused: %s" % (
                    aid, st, " ".join((r.stderr or r.stdout).split())[-200:])))
            else:
                found.append(("worktree_merged", rel, "agent %s %s, HEAD in trunk" % (aid, st)))
            if br:
                live_branches.add(br)
            continue
        name = os.path.basename(p)
        if not br and name.startswith("zz_trial_") and os.path.dirname(rel) == "worktrees":
            if trial_recorded(name):
                found.append(("trial_done", rel, "model-trial arm recorded; remove it with scripts/remove_worktree.sh "
                              "%s --discard" % rel))
            continue                  # an open trial arm: detached at its fix's parent, in trunk until the agent commits
        if br:
            live_branches.add(br)
        if merged:
            found.append(("worktree_merged", rel, "%s is in trunk: finished work? remove it with "
                          "scripts/remove_worktree.sh" % ("branch " + br if br else "detached HEAD")))
    out, _ = git("for-each-ref", "--format=%(refname:short)", "refs/heads")
    for br in out.split():
        if br in KEEP or br in live_branches:
            continue
        kind = "branch_merged" if in_trunk(br) else "branch_orphan"
        found.append((kind, br, "local branch in no worktree"))
    out, _ = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin")
    for rb in out.split():
        br = rb.split("/", 1)[1] if "/" in rb else rb
        if br in KEEP_REMOTE or br == "HEAD" or rb == "origin":
            continue
        found.append(("remote_merged" if in_trunk(rb) else "remote_unmerged", rb, "branch on origin"))
    for line in done:
        print("  " + line)
    for kind, what, why in found:
        print("  %-16s %s: %s" % (kind, what, why))
    counts = {}
    for kind, _, _ in found:
        counts[kind] = counts.get(kind, 0) + 1
    if a.json:
        print(json.dumps({"found": [dict(kind=k, what=w, why=y) for k, w, y in found], "done": done}))
    print("repo_hygiene: %s" % (", ".join("%d %s" % (n, k) for k, n in sorted(counts.items())) or "clean") +
          ("; %d agent worktree(s) folded" % len(done) if done else ""))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
