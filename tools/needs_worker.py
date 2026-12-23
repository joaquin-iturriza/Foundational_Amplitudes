"""Which running studies need a worker now (agent_redesign step 51, 2026-12-20).

A study whose status is running (or "waiting on Joaquin"), with no live study-worker, and a next step that is ready,
whose waits no longer hold, or whose wait this cannot read, is listed; so is every open step of such a section that
waits on the main session's own call, and every held or not-started section with the sentence of his taken as its hold.
Printed by the session-start index (tools/studies_index.py) and by `tools/outbox.py take` (which records the keys it
showed); the batch holder (tools/batch_timer.py) runs `--new` every 10 minutes and exits for a key not yet shown, so
the main session wakes for it with or without reports.

    python3 tools/needs_worker.py [STUDIES.md]          the lines
    python3 tools/needs_worker.py --new [STUDIES.md]    exit 3 when a key is not in the told file
    python3 tools/needs_worker.py --told [STUDIES.md]   print the lines and record their keys (take)

Live study-worker (agentType study-worker in its subagent meta, description starting with the study, or named by the
section's `- in flight:`): its transcript was written in the last 15 minutes; or it launched a background command
whose output file a live process holds as stdout (its `site wait`); or its turn waits on a foreground subagent
(Agent call) and its session is alive (that session's batch holder runs, or its main transcript was written in the last 15
minutes). A wait that died with a crashed session, or a worker killed mid-turn in a dead session, is not live.

A key is study|step|hash of the step text (study|runs|hash of the run ids); a told key is dropped only when its step
is gone or its text changed, so a listed step a worker leaves unchanged is not re-told after the worker ends.

NW_RUNS_DB, NW_TRANSCRIPTS, NW_DETACHED, NW_TOLD, NW_PROC, NW_TODAY and NW_SESSION override the sources (tests)."""
import datetime as dt, glob, hashlib, json, os, re, sqlite3, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import outbox, studies_index  # noqa: E402

RUNS_DB = os.environ.get("NW_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
TRANSCRIPTS = os.environ.get("NW_TRANSCRIPTS") or os.path.expanduser("~/.claude/projects/-home-joaquin-work-FA")
DETACHED = os.environ.get("NW_DETACHED") or os.path.expanduser("~/.local/share/ccorch/detached")
TOLD = os.environ.get("NW_TOLD") or os.path.join(ROOT, ".claude", "outbox", "needs_worker.told.json")
PROC = os.environ.get("NW_PROC") or "/proc"
QUIET_S = 900            # tools/repo_hygiene.py QUIET_S: a transcript written this recently is running
ENDED = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "REMOVED", "BOOT_FAIL",
         "PREEMPTED", "DEADLINE", "REVOKED")
SITES = {"ccin2p3": r"ccin2p3|\bCC\b|CC-IN2P3", "jeanzay": r"jeanzay|Jean Zay|\bJZ\b", "lxplus": r"lxplus"}
RUN_ID = re.compile(r"\bFA-(?:ccin2p3|jeanzay|lxplus)-[0-9a-f]{8}\b")
SCHED_ID = re.compile(r"^\d+(\.\d+)?$")
DATE = r"(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2}))?"
WORKER_WORK = re.compile(r"repo-reviewer|design.reviewer|notes-editor|words-check|a fresh (?:owner|worker)", re.I)
HOLD = re.compile(r"^(?:D\d+\b|his hold|a hold|the study's release|the hold)", re.I)   # a wait that opens with one
HOLD_WORDS = re.compile(r"\bhold\b|\bheld\b|for now|leave (?:it|them)|\bpark|not now|\bwait\b|later|pause",
                        re.I)
ORDER = ("hold", "joaquin", "site", "runs", "step", "date", "detach")   # the first one that holds is named


def session():
    return os.environ.get("NW_SESSION") or os.environ.get("CLAUDE_CODE_SESSION_ID") or ""


def today():
    t = os.environ.get("NW_TODAY")
    return dt.datetime.fromisoformat(t) if t else dt.datetime.now()


def h(s):
    return hashlib.sha1(" ".join(s.split()).encode()).hexdigest()[:8]


# ------------------------------------------------------------------ STUDIES.md
sections, status = studies_index.sections, studies_index.status


def steps(sec):
    """[(step id, step text)] of the `- next steps:` field: one per `  - [id]` bullet, its continuation lines joined."""
    m = re.search(r"^- next steps:.*\n((?:[ \t]+.*\n?)*)", sec, re.M)
    out = []
    for l in (m.group(1) if m else "").splitlines():
        b = re.match(r"\s{2,4}- \[(\w+)\]\s*(.*)", l)
        if b:
            out.append([b.group(1), b.group(2)])
        elif out:
            out[-1][1] += " " + l.strip()
    return [tuple(s) for s in out]


def closing(text):
    """the parenthesis that closes the step (before a trailing `told Joaquin <date>: "..."`), when it opens with
    ready / waits on / done; None otherwise. A parenthesis inside the step's text is never its wait."""
    t = re.sub(r"\s*told Joaquin \d{4}-\d{2}-\d{2}.*$", "", text).rstrip(" .;")
    if not t.endswith(")"):
        return None
    depth = 0
    for j in range(len(t) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(t[j], 0)
        if depth == 0:
            inner = t[j + 1:-1]
            return inner if re.match(r"ready|waits on|done", inner) else None
    return None


def is_done(text):
    """the closing parenthesis opens with done, or the text opens with DONE / done <...> / READ <date> (worker notes)."""
    return (closing(text) or "").startswith("done") or bool(re.match(
        r"(?:\([^)]*\)\s*)?(?:done\b|read \d{4}-)", text, re.I))


def step_done(sec, sid):
    """True when the step [sid] is done, None when the section has no such step."""
    for s, t in steps(sec):
        if s == sid:
            return is_done(t)
    return None


def hold_sentence(sec):
    """the first entry of the section's `- his words:` field with a hold word in it (park, not now, leave ...), or None.
    A word match is no judgment that it holds the study: the main session reads each one (design review 2026-12-20)."""
    m = re.search(r"^- his words:.*\n?((?:[ \t]+.*\n?)*)", sec, re.M)
    for e in re.split(r"\n\s*- ", m.group(0)) if m else []:
        if HOLD_WORDS.search(e):
            return " ".join(e.split())[:160]
    return None


# ------------------------------------------------------------------ facts
def _db():
    return sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)


def run_rows(ids):
    """{id: (state, sched_id)}"""
    with _db() as c:
        return {i: (s or "", str(si or "")) for i, s, si in c.execute(
            "SELECT id, state, sched_id FROM runs WHERE id IN (%s)" % ",".join("?" * len(ids)), ids)} if ids else {}


def item_runs_open(item):
    with _db() as c:
        return {i: (s or "", str(si or "")) for i, s, si in c.execute(
            "SELECT id, state, sched_id FROM runs WHERE project='FA' AND item=? AND COALESCE(state,'') NOT IN (%s)"
            % ",".join("?" * len(ENDED)), (item,) + ENDED)}


def bad_sched(rows):
    """the runs whose sched_id is no scheduler id (a line of the submit output): the registry never ends them."""
    return sorted(i for i, (_, si) in rows.items() if not SCHED_ID.match(si.split("_")[0]))


def sites_down():
    with _db() as c:
        return {k.split(":", 1)[1] for k, in c.execute("SELECT key FROM events WHERE kind='ALERT' AND acked IS NULL "
                                                       "AND key LIKE 'site-down:%' AND (project='FA' OR project IS "
                                                       "NULL)")}


def detach_state(label):
    logs = sorted(glob.glob(os.path.join(DETACHED, "*_%s.log" % label)))
    if not logs:
        return None
    return "ended" if os.path.exists(logs[-1] + ".done") else "running"


def open_outputs():
    """the files live processes hold open as stdout (a background launch's tasks/<id>.output)."""
    out = set()
    for fd in glob.glob(os.path.join(PROC, "[0-9]*", "fd", "1")):
        try:
            out.add(os.readlink(fd))
        except OSError:
            pass
    return out


def metas():
    """{agent id: (description, agentType, session, transcript path)} of every subagent, read once."""
    out = {}
    for f in glob.glob(os.path.join(TRANSCRIPTS, "*", "subagents", "agent-*.meta.json")):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        aid = os.path.basename(f)[len("agent-"):-len(".meta.json")]
        out[aid] = (d.get("description") or "", d.get("agentType"), f.split(os.sep)[-3], f[:-len(".meta.json")] +
                    ".jsonl")
    return out


def workers(study, sec, ms):
    """[agent id] of the study's study-workers, newest transcript first."""
    ids = {a for a, (d, t, _, _) in ms.items() if t == "study-worker" and re.split(r"[\s:]", d.strip(), 1)[0] == study}
    ids |= {a for a in studies_index.flight_ids(sec) if ms.get(a, (0, None))[1] == "study-worker"}
    mt = {a: os.path.getmtime(ms[a][3]) if os.path.exists(ms[a][3]) else 0 for a in ids}
    return sorted(ids, key=lambda a: -mt[a])


def last_record(f):
    with open(f, "rb") as fh:
        fh.seek(max(0, os.path.getsize(f) - (4 << 20)))
        tail = fh.read().splitlines()
    for line in reversed(tail):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("type") in ("assistant", "user"):
            return d
    return None


def session_alive(sess):
    if outbox.pid_ok(sess):
        return True
    main = os.path.join(TRANSCRIPTS, sess + ".jsonl")
    return os.path.exists(main) and time.time() - os.path.getmtime(main) < QUIET_S


def agent_live(aid, ms, outputs):
    if aid not in ms or not os.path.exists(ms[aid][3]):
        return False
    f, sess = ms[aid][3], ms[aid][2]
    if time.time() - os.path.getmtime(f) < QUIET_S:
        return True
    mine = [o for o in outputs if "/tasks/" in o]
    if mine:
        data = open(f, "rb").read()
        if any(o.encode() in data for o in mine) and any(
                not x["ended"] and x["output_file"] in outputs for x in outbox.background_launches(f, "")):
            return True
    # quiet over 15 min: a tool result or a message would have had its answer, and no tool but a foreground subagent
    # runs that long (Bash stops at 10 min); so only a turn waiting on a foreground Agent call can still be live
    last = last_record(f)
    waiting_child = last is not None and last.get("type") == "assistant" and any(
        isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Agent"
        for b in ((last.get("message") or {}).get("content") or []))
    return waiting_child and session_alive(sess)


# ------------------------------------------------------------------ waits
def classify(wait, study, sec, text, facts):
    """(kind, holds, why) for one wait text: kind in ready, site, runs, step, date, joaquin, hold, main, detach,
    worker, unreadable; holds True while it still blocks."""
    w = wait.strip()
    if w.startswith("ready"):
        rest = re.match(r"ready (?:once|when|after) (.*)", w)
        if not rest:
            return "ready", False, "ready"
        w = "waits on " + rest.group(1)
    body = re.sub(r"^waits on\s*", "", w)
    m = re.match(r"(?:until\s+)?" + DATE + r"(:?)\s*(.*)", body)
    deadline = None
    if m:
        deadline = dt.datetime.fromisoformat(m.group(1) + ("T" + m.group(2) if m.group(2) else ""))
        explicit = bool(m.group(3)) or body.startswith("until")
        body = m.group(4)
        if explicit and not re.match(r"[^,;]*\b(reachable|login|back|down)\b", body):
            return "date", today() < deadline, "until %s" % deadline.date()
    if body.startswith("the main session"):
        return "main", True, "the main session's call"
    if HOLD.search(body):
        return "hold", True, "a hold of his"
    if re.match(r"(?:his answer|Joaquin)\b", body):
        q = [x for s, x in studies_index.open_questions(text) if s == study]
        return "joaquin", bool(q), ("%d question(s) open" % len(q)) if q else "no question open: his answer may be in"
    reach = re.search(r"reachable|\blogin\b|\bback\b|answers again|\bdown\b|2FA", body)
    if reach:          # the site named last before the reachability word (later text may name other sites)
        named = [(x.start(), site) for site, rx in SITES.items() for x in re.finditer(rx, body[:reach.start()])]
        if named:
            site = max(named)[1]
            return "site", site in facts["down"], "%s %s" % (site, "down" if site in facts["down"] else "has no site-down alert")
    ids = RUN_ID.findall(body)
    if ids or re.match(r"runs\b", body):
        rows = run_rows(ids) if ids else item_runs_open(study)
        missing = [i for i in ids if i not in rows]
        if missing:
            return "unreadable", True, "names runs not in the registry: %s" % " ".join(missing)
        live = {i: r for i, r in rows.items() if r[0] not in ENDED}
        bad = bad_sched(live)
        if bad:
            return "unreadable", True, "runs whose sched_id is no scheduler id never end in the registry: %s" % (
                " ".join(bad))
        return "runs", bool(live), ("%d run(s) not ended" % len(live)) if live else "its runs ended"
    other = re.match(r"([A-Za-z0-9_]+)(?:'s)? step \[?(\w+)\]?", body)
    if other and other.group(1) != "step":
        osec = dict(sections(text)).get(other.group(1))
        if osec is not None:
            d = step_done(osec, other.group(2))
            return "step", bool(d is False), "%s [%s] %s" % (other.group(1), other.group(2),
                                                           {True: "done", None: "gone", False: "open"}[d])
    if body.startswith("[") or re.match(r"steps? \[?\d", body):
        own = re.findall(r"\[(\w+)\]", body) or re.findall(r"\d+", re.match(r"steps? ([\d, and]+)", body).group(1))
        st = {s: step_done(sec, s) for s in own}
        hold = [s for s, d in st.items() if d is False]
        return "step", bool(hold), ("[%s] open" % "] [".join(hold)) if hold else "[%s] done or gone" % "] [".join(own)
    det = re.search(r"\bdetach (\w+)", body)
    if det:
        s = detach_state(det.group(1))
        return ("detach", s == "running", "detach %s %s" % (det.group(1), s)) if s else \
            ("unreadable", True, "no detach log %s" % det.group(1))
    if WORKER_WORK.search(body):
        return "worker", False, "a worker's own step (%s)" % WORKER_WORK.search(body).group(0)
    if deadline:
        return "date", today() < deadline, "until %s" % deadline.date()
    return "unreadable", True, "a wait this cannot read"


def step_state(sid, t, study, sec, text, facts):
    """(state, why): main, holds, actionable or unreadable. A step acts only when none of its waits holds."""
    c = closing(t)
    if c is None:
        return "unreadable", "the step does not close with (ready) / (waits on ...) / (done ...)"
    got = [classify(c, study, sec, text, facts)]
    if any(k == "main" for k, _, _ in got):
        return "main", "the main session's call"
    holding = sorted((g for g in got if g[1] and g[0] != "unreadable"),
                     key=lambda g: ORDER.index(g[0]) if g[0] in ORDER else 99)
    if holding:
        return "holds", holding[0][2]
    unread = [g for g in got if g[0] == "unreadable"]
    if unread:
        return "unreadable", unread[0][2]
    return "actionable", "; ".join(dict.fromkeys(g[2] for g in got))


def needs(text):
    """{"start": [(key, line)], "main": [(key, line)], "held": [(key, line)], "two": [line], "all": {keys of every
    open step}}"""
    facts, outputs, ms, cur = {"down": sites_down()}, open_outputs(), metas(), session()
    res = {"start": [], "main": [], "held": [], "two": [], "all": set()}
    alive = set()
    for study, sec in sections(text):
        st = status(sec).lower()
        if st.startswith("held") or st.startswith("not started"):
            q = hold_sentence(sec)
            k = "%s|held|%s" % (study, h(status(sec) + (q or "")))
            res["all"].add(k)
            res["held"].append((k, "%s: %s; %s" % (study, status(sec)[:100], ('the sentence of his taken as its hold: '
                                                                             '%s' % q) if q else
                                                     "no sentence of his holds it")))
            continue
        if not (st.startswith("running") or st.startswith("waiting on joaquin")):
            continue
        acts, mains = [], []
        for sid, t in steps(sec):
            if is_done(t):
                continue
            k = "%s|%s|%s" % (study, sid, h(t))
            res["all"].add(k)
            state, why = step_state(sid, t, study, sec, text, facts)
            if state == "main":
                mains.append((k, "%s [%s]: %s" % (study, sid, t[:200])))
            elif state == "actionable":
                acts.append((k, "[%s] %s" % (sid, why)))
            elif state == "unreadable":
                acts.append((k, "[%s] its wait cannot be read (%s): rewrite it into a form CLAUDE.md names" % (
                    sid, why)))
        res["main"] += mains
        runs_open = item_runs_open(study)
        if runs_open:
            res["all"].add("%s|runs|%s" % (study, h(" ".join(sorted(runs_open)))))
        ws = workers(study, sec, ms)
        live = []
        for a in ws:
            if agent_live(a, ms, outputs):
                live.append(a)
        if live:
            alive.add(study)
        if len(live) > 1:
            res["two"].append("%s: %d live study-workers: %s" % (study, len(live), "; ".join(
                "%s (%s)" % (a, ms[a][0]) for a in live)))
        if live:
            continue
        mine = [a for a in ws if ms[a][2] == cur]
        how = "resume %s (SendMessage; a fresh worker only past 300k tokens or after it died)" % mine[0] if mine else "start a study-worker"
        if acts:
            res["start"].append(("+".join(k for k, _ in acts), "%s: no live worker; %s; %s" % (
                study, "; ".join(l for _, l in acts), how)))
        elif runs_open:
            res["start"].append(("%s|runs|%s" % (study, h(" ".join(sorted(runs_open)))), "%s: no live worker, %d "
                                 "run(s) not ended wait with nobody; start a study-worker with `site wait --fresh`" % (
                                     study, len(runs_open))))
    res["start"] += uncommitted(alive)
    res["stagedel"] = staged_deletions()
    return res


def uncommitted(alive, age_h=24):
    """[(key, line)]: an owner's uncommitted lines whose file record is older than age_h hours and whose study has no
    live worker (tools/commit_own.py records who wrote each line; a dead worker's lines wait for its study's next)"""
    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import commit_own
        st = commit_own.status(ROOT)
    except Exception:
        return []
    out = []
    for path, cnt, t in st:
        if time.time() - t < age_h * 3600:
            continue
        for owner, n in sorted(cnt.items()):
            if owner in alive or owner == "?":
                continue
            k = "uncommitted|%s|%s|%d" % (owner, path, n)
            out.append((k, "%s: %d uncommitted line(s) in %s, last recorded edit %s, no live worker of it: its next "
                           "worker commits them with tools/commit_own.py" % (owner, n, path,
                                                                            time.strftime("%Y-%m-%d", time.localtime(t)))))
    return out


def staged_deletions():
    """[(key, line)]: files staged as deleted that are in HEAD and on disk (a plain commit would delete them)"""
    try:
        r = subprocess.run(["git", "-C", ROOT, "diff", "--cached", "--name-only", "--diff-filter=D"],
                           capture_output=True, text=True, timeout=30)
    except Exception:
        return []
    return [("stagedel|" + f, "staged deletion of %s, which is in HEAD and on disk: clear it with `git restore --staged "
             "-- %s` (index only) before any plain commit" % (f, f))
            for f in r.stdout.split("\n") if f and os.path.exists(os.path.join(ROOT, f))]


def lines(res):
    out = []
    if res.get("stagedel"):
        out += ["Staged deletions of files that exist on disk (the index is wrong, not the files):"] + \
               ["  " + l for _, l in res["stagedel"]]
    for key, title in (("start", "Running studies with no live worker and work it can do (start or resume one now; "
                                 "for the main session, never sent to Joaquin on its own):"),
                       ("main", "Open steps of running studies that wait on the main session's own call:"),
                       ("held", "Held or not-started sections, each with the sentence of his taken as its hold (read "
                                "it: one that does not hold the study, or none, is asked of him or given his words):")):
        if res[key]:
            out += [title] + ["  " + l for _, l in res[key]]
    if res["two"]:
        out += ["Studies with two or more live study-workers (allowed for independent parts; read their "
                "descriptions):"] + ["  " + l for l in res["two"]]
    return out


def keys(res):
    """the keys of a listing: a start line's key is the '+'-joined keys of its steps, each told on its own."""
    return sorted({k for g in ("start", "main", "held") for key, _ in res[g] for k in key.split("+")})


def told():
    try:
        return set(json.load(open(TOLD)))
    except (OSError, ValueError):
        return set()


def mark_told(res):
    """record the keys shown (take), under the outbox lock; a told key is dropped only when no open step carries it
    any more (gone, done, or its text changed)."""
    os.makedirs(os.path.dirname(TOLD), exist_ok=True)
    with outbox.Lock("needs_worker"):
        keep = (told() & res["all"]) | set(keys(res))
        tmp = TOLD + ".tmp"
        with open(tmp, "w") as f:
            json.dump(sorted(keep), f)
        os.replace(tmp, TOLD)


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    text = open(args[0] if args else os.path.join(ROOT, "STUDIES.md")).read()
    res = needs(text)
    if "--new" in argv:
        fresh = [k for k in keys(res) if k not in told()]
        print("\n".join(fresh))
        return 3 if fresh else 0
    if "--told" in argv:          # take: the keys not shown before in full, the rest as one count
        seen = told()
        new = {g: [(k, l) for k, l in res[g] if not set(k.split("+")) <= seen] for g in ("start", "main", "held")}
        old = sum(len(res[g]) - len(new[g]) for g in new)
        out = lines(dict(res, **new))
        if old:
            out.append("%d line(s) shown at an earlier take and unchanged (all: python3 tools/needs_worker.py)" % old)
        print("\n".join(out) or "No running study needs a worker.")
        mark_told(res)
        return 0
    print("\n".join(lines(res)) or "No running study needs a worker.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
