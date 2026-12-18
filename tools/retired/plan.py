#!/usr/bin/env python3
"""The plan: the only source of truth for open work (setup redesign, D121).

Two files in the MAIN checkout (resolved through git's common dir, so worktrees and step agents share one plan):
  plan/plan.yaml     durable content, in git: id, title, question, status (running | waiting_user | held | done),
                     quotes [{said_at, text, decision}], decisions, next, done_when (a shell check, exit 0 = done),
                     notes_ref (a \\label in docs/results.tex), match (the site item's globs), evidence {runs, commit,
                     paths}, dead_ends [{tried, why, at}], asks [{ask, at, answered_at, decision,
                     withdrawn_at, withdrawn_why}], the open question: ask +
                     waiting_since + searched + blocks (what waits on the answer) + checked_until, on a running entry,
                     or with holds_all (why everything waits) on a waiting_user one, hold_decision (held), writeup
                     (done), designs [{at, question, prior, measure, check, fixed, control, seeds, outcome, passed_at, reviewer,
                     fix_at, fix}]
  plan/.state.json   runtime state, gitignored: per entry the step agents launched [{agent, at, reason}], the design
                     reviewers launched [{agent, at, design_at}] and runs
Both change only under an exclusive lock (plan/plan.yaml.lock), written through a temp file in the same directory.

  plan show [<id>] [--compact] | where   (one entry in full with an id; --help on every subcommand)
  plan add <id> --title --question --next --match GLOBS (--decision D | --ask Q)   (done_when set apart, see check)
  plan item <id> --decision D             create or attach the entry's site work item (same id, its match globs)
  plan check <id> --done-when CMD         the machine check that finishes it; refused if it passes in an empty dir
  plan ref <id> --label L                 notes_ref: an existing \\label in docs/results.tex
  plan answer <id> --kind K --quote Q [--set title|question|next=V]   the user's words: typed after the entry's last
                                          ask or step (after the hold, for a release), then `site decide`, then the
                                          entry; all or nothing
  plan ask <id> --ask "<Scope:|GPU budget:|Permission classifier refusal: what the action does|Your hold:> Q" --searched S [--blocks B --blocks-steps N,N | --holds-all WHY]   an open question on the entry: it stays running
                                          and routed, its step prompt names the question and what waits on it (B);
                                          --holds-all makes the whole entry wait on the user (WHY: why nothing in
                                          it can move without the answer)
  plan withdraw <id> [--at TS] --decision D --why W [--set title|question|next=V]   the open question is settled by a decision
  plan withdraw <id> [--at TS] --dropped W   the user rejected the question itself: closed with no decision, W recorded
                                          already in force (asked although D settles it): recorded in the ask
                                          history with D, why and when, the question cleared, a waiting entry back
                                          to running
  plan design <id> --question Q --prior P --measure M --check C --fixed F --control K --seeds S --outcome O
                                          the design of the next job, before it is submitted: the question it
                                          answers, the prior work found on that question (each with its result
                                          and how this design differs, or "none found" with the search terms),
                                          the measurement that answers it, how it was checked on existing
                                          data that the measurement moves with the tested change, what is held
                                          fixed, the matched control, the seeds, the outcome read as yes and as no;
                                          design_guard.py refuses a submission for an entry without one recorded
                                          in DESIGN_H h and passed by the design reviewer, which the step agent
                                          that recorded it runs itself before submitting
  plan review <id> --agent <subagent id>  the fallback: a design with no verdict REVIEW_FALLBACK_MIN after it was
                                          recorded (its step agent gone) is listed by plan next as a design to
                                          review; the main session launches the design reviewer
                                          (.claude/agents/design-reviewer.md) from that prompt and records it here
  plan design-withdraw <id> --decision D<n> --why W  the user rejected the latest unreviewed design: no review is demanded
  plan design-pass <id> --reviewer NOTE | design-fix <id> --reasons R    the reviewer's verdict on the latest design
                                          (run by the reviewer itself; design_guard.py refuses them from anyone else)
  plan unanswered <id> | step <id> --agent <subagent id> [--next N]
  plan run <id> [RUN...] [--sweep SITE:NAME] [--next N]   a registry run, or a sweep sweep_manager submitted (never in
                                          runs.db); --next: the step it belongs to
  plan set-next <id> "<step>" --feeds "<decision>" --if "<result>: <action>" --if ... [--also "<step>" --feeds ...
                                          --if ... --if ...] [--next N]   the entry's next steps, each with the decision
                                          it settles and what each result leads to (with --next N: replace step N only)
                                          | add-next <id> "<step>" --feeds ... --if ... --if ... | drop-next <id> <N>
  plan sweeps [--fresh]                   every recorded sweep's state on its site, and the unrecorded ones recorded
  plan evidence <id> [--run R] [--commit C] [--path P] | dead-end <id> --tried T --why W (--next "<next attempt>" --feeds .. --if .. --if .. | --asked)
  plan next [--prompts]                   deterministic: what can move now, with each step agent's exact prompt
  plan done <id> --writeup C [--override-runs WHY]
  plan view [--write]
Work is done by step agents: `plan next` lists what can move, each step agent does one step, writes evidence, dead
ends and the next step through this CLI, and exits. A running entry is in flight while a registry job of it is live,
a sweep recorded on it has a job in its site's queue, a unit of its site item's check is active, or a step agent
recorded for it started within STEP_MIN minutes. A sweep no entry records, live or submitted within SWEEP_RECENT_H
hours, is recorded on the one running entry whose match globs name it whenever plan next or the Stop check runs;
one that fits several blocks until recorded by hand. An entry holds one or several independent next steps (numbered,
the numbers stable while others are added or dropped): each is listed, launched and in flight on its own, so a free step
is listed while another step of the entry runs; its runs, sweeps and step agents are the ones recorded with its number
(--next N), and anything recorded without one belongs to the first step. A step is
a real subagent started with that entry's step prompt ("Entry: <id>"), one step per subagent, re-validated against its
transcript on every read (a step written into the state file by hand does not count). A waiting entry moves only
through plan answer or plan unanswered; a running entry with an open question keeps moving on everything the
question does not block (CLAUDE.md 0g: only what needs the answer waits). The plan files change only through this CLI (plan_files_guard.py).
Env for tests: PLAN_FILE, PLAN_STATE, PLAN_RUNS_DB, PLAN_SITE, PLAN_SITE_MODULE, PLAN_TRANSCRIPTS, PLAN_AGENTS,
PLAN_ROOT, PLAN_SWEEP_SITES."""
import argparse, contextlib, datetime as dt, fcntl, fnmatch, glob, importlib.machinery, importlib.util, json, math, os, re
import shlex, shutil, sqlite3, subprocess, sys, tempfile, time

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _test_env():
    """The PLAN_* variables that point the tool at a test world (tests/test_setup_scenarios.py). Honoured only with
    PLAN_TEST=1 and PLAN_ROOT under the temp directory, so a variable left in a shell never redirects the real plan."""
    if os.environ.get("PLAN_TEST") != "1":
        return {}
    tmp = os.path.realpath(tempfile.gettempdir())
    root = os.path.realpath(os.environ.get("PLAN_ROOT") or "/")
    if not root.startswith(tmp + os.sep):
        sys.exit("plan: PLAN_TEST=1 needs PLAN_ROOT under %s" % tmp)
    return {k: v for k, v in os.environ.items() if k.startswith("PLAN_")}


ENV = _test_env()


def main_root():
    """The main checkout: plan files live there whichever worktree runs the command."""
    if ENV.get("PLAN_ROOT"):
        return ENV["PLAN_ROOT"]
    r = subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                       capture_output=True, text=True)
    common = r.stdout.strip()
    return os.path.dirname(common) if r.returncode == 0 and os.path.basename(common) == ".git" else HERE


ROOT = main_root()
PLAN_FILE = ENV.get("PLAN_FILE") or os.path.join(ROOT, "plan", "plan.yaml")
STATE_FILE = ENV.get("PLAN_STATE") or os.path.join(os.path.dirname(PLAN_FILE), ".state.json")
CHECK_CACHE = os.path.join(os.path.dirname(STATE_FILE), ".check_cache.json")
RUNS_DB = ENV.get("PLAN_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
SITE = shlex.split(ENV.get("PLAN_SITE", "site"))
PROJECT = "FA"
STATUSES = ("running", "waiting_user", "held", "done")
SETTABLE = ("title", "question", "next")          # status, done_when and notes_ref have their own commands
KINDS = ("approve", "scope", "prefer", "hold", "release", "forbid")
ASK_MARGIN_MIN = 30          # a question written in the same reply as `plan ask`, or just before it, counts
STEP_MIN = 30                # a step agent started within this many minutes is the entry's work in flight
CHECK_CACHE_MIN = 20         # an item check (sweep units on the sites) is rerun at most this often
# seconds per item check; the Stop hook (plan_check) is registered with 300
CHECK_TIMEOUT = int(ENV.get("PLAN_CHECK_TIMEOUT", 90))
BEGIN, END = "% plan:begin (generated by tools/plan.py view; edit plan/plan.yaml)", "% plan:end"


# ---------------------------------------------------------------- the site tool's own rules, imported, never copied
_SITE = None


def S():
    global _SITE
    if _SITE is None:
        path = ENV.get("PLAN_SITE_MODULE") or shutil.which("site")
        loader = importlib.machinery.SourceFileLoader("site_tool", path)
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", loader))
        loader.exec_module(mod)
        _SITE = mod
    return _SITE


def terminal(state):
    w = (state or "").split()[:1]
    return bool(w) and w[0] in S().TERMINAL


def live(state):
    """A job still going: not terminal, not UNKNOWN (sacct returned nothing), not HELD."""
    w = (state or "").split()[:1]
    return bool(w) and w[0] not in S().TERMINAL and w[0] not in ("UNKNOWN", "HELD")


# ---------------------------------------------------------------- files, under one lock
def now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def parse(s):
    if not s:
        return None
    if isinstance(s, (int, float)):
        return dt.datetime.fromtimestamp(s, dt.timezone.utc)
    t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _read():
    # the C parser: the plan is megabytes, pure-Python yaml took 17-24 s per call (guardrails R1)
    d = (yaml.load(open(PLAN_FILE), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
         if os.path.exists(PLAN_FILE) else None) or {}
    d.setdefault("entries", [])
    _kit_merge(d)
    st = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    ledger_sync(d)
    return d, st


KIT_ID = "kit_twoloop_data"
KIT_FILE = "backups/kit_2026-12-04/plan_kit_twoloop_data.yaml"     # gitignored (/backups/); KIT text never enters plan.yaml
KIT_PUBLIC = ("id", "title", "question", "status", "quotes", "decisions", "match", "owner", "done_when", "notes_ref",
              "blocks", "blocks_steps", "waiting_since", "private")


# KIT two-loop results stay out of git (D808/D809); the first-release benchmark results do not (D889). A finding or
# hand-off naming a two-loop pool (kit_twoloop*, ho_*/ho2_* pools, the vb2 target, V_2) with a number in it is refused
# unless the numbers follow "private:", routed to the gitignored log. kit_twoloop_data's findings and hand-offs never
# reach plan.yaml (not in KIT_PUBLIC; _kit_split), so it passes as is. The 8-digit value list (_kit_guard) stays on
# every write. shortcut: a two-loop number with no pool name beside it is not caught; extend _TWOLOOP if one is written so.
KIT_PRIVATE_LOG = "backups/kit_2026-12-04/plan_private_text.jsonl"      # gitignored (/backups/)
_FLOAT = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?!\.\d)")
_TWOLOOP = re.compile(r"kit_twoloop|\bho2?_\w|\bvb2\b|\bV_?2\b|\u2082")


def kit_public(eid, field, text):
    """The text of a finding or hand-off field to store: the part after "private:" goes to KIT_PRIVATE_LOG and is
    replaced by a pointer; a two-loop text with a number left in the rest is refused (names the field, never the value)."""
    if eid == KIT_ID or not text:
        return text
    pub, sep, priv = text.partition("private:")
    if _TWOLOOP.search(pub) and _FLOAT.search(pub):
        sys.exit("plan: refused: %s's %s names a KIT two-loop pool and holds a number in the text that goes to the "
                 "public plan.yaml (D808/D809). Put the numbers after 'private:' (they go to the gitignored %s), e.g. "
                 "--text \"ho_uu_tt read: fine-tune beats scratch. private: medians ...\"" % (eid, field, KIT_PRIVATE_LOG))
    if not sep:
        return text
    path = os.path.join(os.path.dirname(os.path.dirname(PLAN_FILE)), KIT_PRIVATE_LOG)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"at": now().isoformat(), "entry": eid, "field": field, "text": priv.strip()}) + "\n")
    return pub.rstrip() + " [numbers in %s]" % KIT_PRIVATE_LOG


def _kit_path():
    return os.path.join(os.path.dirname(os.path.dirname(PLAN_FILE)), KIT_FILE)


def _kit_merge(d):
    """Merge kit_twoloop_data's private free-text fields back in for reading."""
    for e in d["entries"]:
        if e.get("id") == KIT_ID and os.path.exists(_kit_path()):
            e.update(yaml.safe_load(open(_kit_path())) or {})


def _kit_split(d):
    """The plan to write: kit_twoloop_data keeps only structural fields plus a pointer; the rest goes to KIT_FILE."""
    out = dict(d, entries=[])
    for e in d["entries"]:
        if e.get("id") == KIT_ID:
            priv = {k: v for k, v in e.items() if k not in KIT_PUBLIC}
            e = {k: v for k, v in e.items() if k in KIT_PUBLIC}
            e["private"] = KIT_FILE
            os.makedirs(os.path.dirname(_kit_path()), exist_ok=True)
            _write_atomic(_kit_path(), yaml.dump(priv, Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper),
                                                 sort_keys=False, allow_unicode=True, width=120))
        out["entries"].append(e)
    return out


def ledger_sync(d):
    """An entry's status follows a hold or release recorded straight in the ledger (`site decide --kind hold|release
    --covers <entries>`): a running or waiting entry whose site item is held becomes held under the hold decision in
    force that covers it; a held entry whose item is active again and whose hold (kind hold, not forbid) is no longer
    in force, with no other hold or forbid in force on it, runs. Applied on every
    read, so plan_check and plan next see it at once; a write persists it. (2026-11-09: D327/D328 held the items and
    left the entries running, so plan_check demanded owners for parked work and the hold was repeated as D331-D333.)"""
    try:
        c = sqlite3.connect(RUNS_DB) if os.path.exists(RUNS_DB) else None
        if c is None:
            return
        items = dict(c.execute("SELECT id, status FROM items WHERE project=?", (PROJECT,)).fetchall())
        holds = c.execute("SELECT id, covers, note FROM decisions WHERE project=? AND kind='hold' AND "
                          "in_force=1 ORDER BY recorded", (PROJECT,)).fetchall()
        kinds = dict(c.execute("SELECT id, kind FROM decisions WHERE project=?", (PROJECT,)).fetchall())
    except sqlite3.Error:
        return
    held_by = {}
    for did, cov, note in holds:
        for x in (cov or "").split(","):
            held_by[x.strip()] = did                       # the latest hold in force covering it
    for e in d["entries"]:
        it, s = items.get(e.get("id")), e.get("status")
        if it == "held" and s in ("running", "waiting_user") and e["id"] in held_by:
            e["status"], e["hold_decision"] = "held", held_by[e["id"]]
        elif it == "active" and s == "held" and e["id"] not in held_by:
            # no hold or forbid in force covers the bare id (a part-hold "<item>:<part>" does not): it runs, also with no
            # hold_decision; every held status is set with its hold_decision by a ledger hold (3858), none by plan alone
            e["status"] = "running"
            e.pop("hold_decision", None)


def _write_atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".plan_tmp_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


@contextlib.contextmanager
def transaction(write=True):
    """The plan under its lock. Nothing is created where no plan exists (the main checkout before the switch-over):
    an untracked plan/ there makes `site sync` refuse every launch (2026-10-25, four pp launches)."""
    if write and re.search(r"/worktrees/zz_[^/]*/", HERE + "/"):
        # a test worktree (zz_*, ~/work/CLAUDE.md) shares the live plan through git's common dir: replays of old step
        # agents in the ponytail test rewrote two live entries' next steps (2026-10-29)
        sys.exit("plan: refused: this is a test worktree (%s); it never writes the live plan" % HERE)
    if not os.path.exists(PLAN_FILE):
        if write:
            sys.exit("plan: no plan at %s (it is created by tools/plan_migrate.py at the switch-over)" % PLAN_FILE)
        yield {"entries": []}, {}
        return
    with open(PLAN_FILE + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        d, st = _read()
        yield d, st
        if write:
            text = ("# The plan: the only source of truth for open work. Edit through tools/plan.py.\n"
                    + yaml.dump(_kit_split(d), Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper),
                                sort_keys=False, allow_unicode=True, width=120))
            _kit_guard(text)
            _write_atomic(PLAN_FILE, text)
            _write_atomic(STATE_FILE, json.dumps(st, indent=1, sort_keys=True))
            commit_plan()


def _kit_guard(text):
    """Refuse a plan write that adds a line holding a confidential KIT value (D808); names the line, never the value."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    import kit_forbidden
    try:
        old = set(open(PLAN_FILE).read().splitlines())
    except OSError:
        old = set()
    rx = kit_forbidden.load()
    hits = ["%d (listed from %s)" % (i, kit_forbidden._has(rx, l)) for i, l in enumerate(text.splitlines(), 1)
            if l not in old and (kit_forbidden._has(rx, l) or kit_forbidden.unsourced("plan/plan.yaml", l))]
    if hits:
        sys.exit("plan: refused: a KIT value (D808) would be written to %s at line(s) %s" % (
            PLAN_FILE, ", ".join(hits[:10])))


def commit_plan():
    """Commit plan/plan.yaml alone, under the lock, after every write that changed it: a tracked file left dirty in
    the main checkout makes `site sync` refuse every launch. Outside a git checkout (a test world) nothing is done."""
    top = os.path.dirname(PLAN_FILE)
    g = lambda *a: subprocess.run(["git", "-C", top] + list(a), capture_output=True, text=True)
    if g("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        return
    rel = os.path.basename(PLAN_FILE)
    tracked = g("ls-files", "--error-unmatch", rel).returncode == 0
    if tracked and g("diff", "--quiet", "HEAD", "--", rel).returncode == 0:
        return
    if not tracked:
        g("add", "--", rel)
    import time
    for wait in (0, 1, 2, 4, 8):                 # an index.lock or a merge in progress clears within seconds
        time.sleep(wait)
        r = g("commit", "-q", "-m", "plan: %s" % " ".join(COMMAND), "--only", "--", rel)
        busy = "index.lock" in r.stderr or "during a merge" in r.stderr or "MERGE_HEAD" in r.stderr
        if r.returncode == 0 or not busy:
            break
    if r.returncode != 0:
        sys.stderr.write("plan: recorded, but committing %s failed (%s); run `python3 tools/plan.py commit` once "
                         "git is free, before any launch\n" % (
            PLAN_FILE, (r.stderr or r.stdout).strip()[-300:]))
        sys.exit(3)


COMMAND = ["?"]


def load():
    with transaction(write=False) as (d, st):
        return d, st


def entry(d, eid):
    for e in d["entries"]:
        if e["id"] == eid:
            return e
    sys.exit("plan: no entry %r" % eid)


# ---------------------------------------------------------------- an entry's independent next steps
def nexts(e):
    """[(number, text)] of the entry's next steps: one string (step 1, as every entry held before), or {number: text}
    when it holds several independent ones. The numbers are stable: a step agent's number stays its own while other
    steps are added or dropped."""
    n = e.get("next")
    if isinstance(n, dict):
        return sorted((int(k), v) for k, v in n.items() if v)
    if isinstance(n, list):
        return [(i + 1, v) for i, v in enumerate(n) if v]
    return [(1, n)] if n else []


def step_keys(e):
    return [k for k, _ in nexts(e)] or [1]


def step_text(e, k):
    return dict(nexts(e)).get(k)


def put_nexts(e, items):
    """Store [(number, text)]: a lone step 1 as a plain string (the one-step form), else {number: text}."""
    items = [(k, t) for k, t in items if t]
    e["next"] = None if not items else items[0][1] if len(items) == 1 and items[0][0] == 1 else dict(items)
    why = {k: v for k, v in why_all(e).items() if k in dict(items)}
    if why:
        e["step_why"] = why
    else:
        e.pop("step_why", None)


# ---------------------------------------------------------------- what a next step feeds, and what each result leads to
# The user (2026-10-29): "each step has a design that seems reasonable, but I don't understand the reasoning for doing
# it, what's the big picture, what you expect will happen from that, what you'd do if you get one result or the other."
# So every step set through set-next / add-next names the decision of the entry's question it settles (--feeds) and at
# least two results with the action each leads to (--if "<result>: <action>"). Steps set before this have none; they
# stay readable and their prompt says to record them first.
FEEDS_MIN = 15                # characters: a decision named, not a token
LEGACY_WHY = "no feeds/branches recorded: record them with plan set-next before working"


def why_all(e):
    return {int(k): v for k, v in (e.get("step_why") or {}).items() if v}


def why_of(e, k):
    """{"feeds": str, "if": [str]} of step k, or None for a step set before feeds and branches were required."""
    return why_all(e).get(k)


def check_why(text, feeds, ifs):
    """The step's why, or exit naming what is missing: the decision it feeds, and two branches each with an action."""
    miss = []
    if len((feeds or "").strip()) < FEEDS_MIN:
        miss.append('--feeds "<the decision of the entry\'s question this step settles>"' + (
            " (%r is too short to name one)" % feeds if feeds else ""))
    bad = [b for b in ifs if not re.fullmatch(r"\s*\S[^:]*:\s*\S.*", b, re.S)]
    if bad:
        miss.append("--if as \"<result>: <what we do then>\", a result and an action after its colon (not: %s)"
                    % "; ".join(repr(b) for b in bad))
    if len(ifs) < 2:
        miss.append('at least two --if "<result A>: <what we do then>" --if "<result B>: <what we do then>" (got %d)'
                    % len(ifs))
    if miss:
        sys.exit("plan: step %r refused, nothing recorded: it needs %s. A step names the decision it serves and what "
                 "each result leads to; after an --also, its own --feeds and --if follow it." % (text, "; ".join(miss)))
    return {"feeds": feeds.strip(), "if": [b.strip() for b in ifs]}


class _Seq(__import__("argparse").Action):
    """--also, --feeds and --if in the order typed: a --feeds or --if belongs to the step before it (TEXT, or the last
    --also)."""
    def __call__(self, parser, ns, values, option_string=None):
        seq = getattr(ns, "seq", None) or []
        seq.append((self.dest, values))
        ns.seq = seq


def steps_with_why(text, seq):
    """[(text, why)] of TEXT and each --also, each checked; every step is checked before anything is written."""
    groups = [[text, None, []]]
    for k, v in seq or []:
        if k == "also":
            groups.append([v, None, []])
        elif k == "feeds":
            if groups[-1][1] is not None:
                sys.exit("plan: step %r has two --feeds; one decision per step" % groups[-1][0])
            groups[-1][1] = v
        else:
            groups[-1][2].append(v)
    return [(t, check_why(t, f, i)) for t, f, i in groups]


def why_lines(e, k, ind="  "):
    w = why_of(e, k)
    if not w:
        return [ind + LEGACY_WHY]
    return [ind + "feeds: " + w["feeds"]] + [ind + "if " + b for b in w["if"]]


def step_of(e, k):
    """The step a run or sweep recorded with number k belongs to: k while the entry holds it, else (recorded without
    a number, or its step dropped) the first step, so no job of the entry goes unwatched."""
    keys = step_keys(e)
    return k if k in keys else keys[0]


def rec_of(e, x):
    """The step a recorded step agent belongs to: its number, or the first step when recorded without one (before
    numbered steps); None when its step was dropped (its agent no longer holds any step of the entry)."""
    k = x.get("next")
    if k is None:
        return step_keys(e)[0]
    return k if k in step_keys(e) else None


def words(s):
    return set(re.findall(r"[a-z0-9]{5,}", (s or "").lower()))


def overlap(ask, text):
    w = words(ask)
    return bool(w) and len(w & words(text)) >= 0.6 * len(w)


def repeat_ask(old, new):
    """New repeats the answered old ask: either one's words 60% inside the other (agent_redesign step 42: a one-way
    rule for asks of unequal length let a re-ask padded with context through, so the both-ways rule stays)."""
    # at least 4 shared words: a short old ask (5 words, 3 of them "pools", "scope", "estimate") is no repeat of a long new one
    return (overlap(old, new) or overlap(new, old)) and len(words(old) & words(new)) >= 4


ASK_STOP = {"the", "and", "for", "that", "this", "with", "from", "are", "was", "has", "have", "not", "but", "you",
            "your", "can", "will", "should", "would", "could", "does", "which", "what", "when", "then", "than", "its",
            "into", "over", "any", "all", "one", "per", "via", "also", "may", "use", "run", "need", "want", "ask"}


def ask_terms(s):
    return {w for w in re.findall(r"[a-z0-9]{3,}", (s or "").lower()) if w not in ASK_STOP}


def ask_parts(ask):
    """The parts of a multi-part question: the texts after its `(1)`, `(2)` ... markers (a lead-in such as "Two calls:"
    is dropped); [] when it holds fewer than two."""
    parts = re.split(r"\(\d+\)", ask or "")[1:]
    if len(parts) < 2:      # lettered parts "(a) ... (b) ...", only when no numbered ones (2026-11-14: kit_benchmark ask)
        parts = re.split(r"\([a-d]\)", ask or "")[1:]
    return [p for p in parts if ask_terms(p)] if len(parts) >= 2 else []


def part_question(p):
    """The sentence of a part that asks (its last one holding a "?"), else the whole part: a long part is asked by its
    question, not by the background before it (2026-11-06: a two-line question put in 20 words was refused)."""
    qs = [x for x in re.split(r"(?<=[.?!;])\s+|\n+", p or "") if "?" in x]
    return qs[-1] if qs else p


def part_asked(p, x):
    a, b = ask_terms(p), ask_terms(x)
    q = ask_terms(part_question(p))
    return (len(a & b) >= 0.5 * len(a)) or (len(q) >= 3 and len(q & b) >= 0.5 * min(len(q), len(b)) and len(q & b) >= 4)


def core_terms(s):
    """Content words of a sentence with its parentheticals and numbers removed (the detail a restatement drops)."""
    s = re.sub(r"\([^()]*\)", " ", s or "")
    s = re.sub(r"[a-z]*\d[\w.]*", " ", s.lower())
    return {w for w in re.findall(r"[a-z]{4,}", s) if w not in ASK_STOP}


def restated(ask, x):
    """True when sentence x restates the question sentence of the ask in fewer (or more) words: parentheticals and
    numbers stripped from both, at least 0.6 of the shorter side's content words are in the longer (2026-11-07: a
    long question with parenthetical detail, asked in plain words, shared under half of its terms)."""
    flat = re.sub(r"\([^()]*\)", " ", ask or "")   # a ";" inside a parenthetical is no sentence end
    qs = [y for y in re.split(r"(?<=[.?!;])\s+|\n+", flat) if "?" in y]
    a, b = core_terms(qs[-1] if qs else flat), core_terms(x)
    if min(len(a), len(b)) < 4:
        return False
    return 5 * len(a & b) >= 3 * min(len(a), len(b))


def ask_questions(ask):
    """The questions of an ask: its numbered parts, else (unnumbered, two or more) each sentence holding a "?"
    (2026-11-06: three unnumbered questions, each asked in some message of the turn, were refused)."""
    parts = ask_parts(ask)
    if parts:
        return parts
    qs = [x for x in re.split(r"(?<=[.?!;])\s+|\n+", ask or "") if "?" in x and ask_terms(x)]
    return qs if len(qs) >= 2 else []


def ask_matches_set(e, texts):
    """True when one message asks the whole question (ask_matches), or the messages together ask every question of a
    multi-question ask, each by some sentence of some message."""
    texts = list(texts)
    if any(ask_matches(e, t) for t in texts):
        return True
    qs = ask_questions(e.get("ask"))
    sents = [x for t in texts for x in re.split(r"(?<=[.?!;])\s+|\n+", t or "")
             if "?" in x or re.search(r"your (call|pick|go|choice|decision)|tell me|let me know|which (one|do)", x.lower())]
    allsents = [x for t in texts for x in re.split(r"(?<=[.?!;])\s+|\n+", t or "")]
    # a numbered part that is no question (no "?", e.g. "(3) the repeat run, after the check.") is asked by any sentence
    # (2026-11-09: three parts quoted word for word, the last without "?", were refused twice)
    return bool(qs) and all(any(part_asked(q, x) for x in (sents if "?" in q else allsents)) for q in qs)


def ask_matches(e, text):
    """True when a message to the user asks the entry's recorded question, in its words or others: it names the entry
    and one of the steps the question holds (`warm_start step 1`), or it shares at least half of the question's
    non-stopword terms (a question sent first and recorded later in other words was demanded again, 2026-11-05)."""
    w = ask_terms(e.get("ask"))
    # the ask quoted whole: its ";" split it into sentences, leaving "Add them?" as the only one asking, which no branch
    # below matches (2026-11-12: three replies, the last one verbatim, refused)
    flat = lambda s: re.sub(r"\s+", " ", re.sub(r"[\"'`*_>\u2018\u2019\u201c\u201d~]", "", s or "")).strip().lower()
    if "?" in (text or "") and flat(e.get("ask")) and flat(e.get("ask")) in flat(text):
        return True
    # the ask quoted whole but typeset differently ("·" for a space, "−" for "-", a lead-in): nearly all its terms in one
    # message that asks (2026-11-24: critical_batch ask relayed twice, 57 of its 60 terms present, refused)
    if "?" in (text or "") and len(w) >= 20 and len(w & ask_terms(text)) >= 0.8 * len(w):
        return True
    eid = (e.get("id") or "").lower()
    keys = blocked_steps(e) or set(step_keys(e))
    # the two looser branches count only a sentence that asks: a "?" or words addressing the user's call
    sents = [x for x in re.split(r"(?<=[.?!;])\s+|\n+", text or "")
             if "?" in x or re.search(r"your (call|pick|go|choice|decision)|tell me|let me know|which (one|do)", x.lower())]
    # a multi-part question is asked when each part is asked by some sentence (2026-11-06: two numbered questions,
    # each sharing under half of the whole question's terms, were refused)
    parts = ask_parts(e.get("ask"))
    allsents = [x for x in re.split(r"(?<=[.?!;])\s+|\n+", text or "")]
    if parts and all(any(part_asked(p, x) for x in (sents if "?" in p else allsents)) for p in parts):
        return True
    # lettered options of one question (no "?" in any part) are alternatives: a message listing most of them asks it
    # (2026-11-17: zng_uq_benchmark (a)/(b)/(c), option (c) reworded, refused 3 messages)
    if parts and not re.search(r"\(\d+\)", e.get("ask") or "") and not any("?" in p for p in parts):
        if 2 * sum(any(part_asked(p, x) for x in allsents) for p in parts) >= len(parts):
            return True
    # a single-question ask is asked by its question sentence too: the background before it (numbers, estimates, a
    # withdrawn question) makes the whole ask long, and a message asking it in its own words shares under half of it
    # (2026-11-06: "Do you want 4 seeds, 2, or none ..." asked as "4 more from-scratch seeds ..., 2, or none ...")
    if not parts and not ask_questions(e.get("ask")) and any(part_asked(e.get("ask"), x) for x in sents):
        return True
    # a short asking sentence ("Do you want it?") carries nothing of the ask: it counts with the two sentences before it
    # when the ask has no question sentence of 4 content words (2026-11-18: zng_uq_benchmark, "a second seed ... is your
    # call. That would cost ~1 GPU-h each. Do you want it?", refused). Stricter than the branches below: >= 5 and 0.3.
    sl = [x for x in re.split(r"(?<=[.?!;])\s+|\n+", text or "") if x.strip()]
    flat_ask = re.sub(r"\([^()]*\)", " ", e.get("ask") or "")
    aq = [y for y in re.split(r"(?<=[.?!;])\s+|\n+", flat_ask) if "?" in y]
    if len(core_terms(aq[-1] if aq else "")) < 4:
        ca = core_terms(e.get("ask"))
        for i, x in enumerate(sl):
            if "?" in x or re.search(r"your (call|pick|go|choice|decision)", x.lower()):
                n = len(ca & core_terms(" ".join(sl[max(0, i - 2):i + 1])))
                if ca and n >= 5 and n >= 0.3 * len(ca):
                    return True
    for sent in re.split(r"(?<=[.?!;])\s+|\n+", text or ""):
        low = sent.lower()
        if "?" not in sent and not re.search(r"your (call|pick|go|choice|decision)|tell me|let me know|which (one|do)", low):
            continue
        if overlap(e.get("ask"), sent):
            return True
        if not parts and not ask_questions(e.get("ask")) and restated(e.get("ask"), sent):
            return True
        if w and len(w & ask_terms(sent)) >= 0.5 * len(w):
            return True
        if eid and (eid in low or eid.replace("_", " ") in low):
            for m in re.finditer(r"(?i)\bsteps?\s+(" + STEP_LIST + r")", sent):
                if {int(x) for x in re.findall(r"\d+", m.group(1))} & set(keys):
                    return True
    return False


# ---------------------------------------------------------------- registry
def db():
    return sqlite3.connect(RUNS_DB) if os.path.exists(RUNS_DB) else None


def acked_runs(ids, e=None):
    """The runs among `ids` that were handled: an acked event of any kind naming the run (its id, or its 8-hex suffix)
    in its message or ack note; a run the registry has as CANCELLED; or a cancel recorded on the entry `e` (a finding
    or dead end naming it). (2026-10-31: five runs cancelled on purpose, recorded as findings and acked in one combined
    event E3164 keyed by no run, were demanded again and again.)"""
    if not ids:
        return set()
    names = lambda r: {r, r.rsplit("-", 1)[-1]}
    out = set()
    c = db()
    if c is not None:
        try:
            rows = c.execute("select key, coalesce(msg, ''), coalesce(ack_note, '') from events where acked is not null").fetchall()
        except sqlite3.Error:      # a registry without the ledger's events table (a test world, a fresh install): none acked
            rows = []
        texts = [(k or "").split(":")[0] + " " + m + " " + n for k, m, n in rows]
        for r in ids:
            if any(any(x in t for x in names(r)) for t in texts):
                out.add(r)
        q = ",".join("?" * len(ids))
        out |= {r for r, in c.execute("select id from runs where state='CANCELLED' and id in (%s)" % q, list(ids))}
    if e:
        rec = [str(x) for x in (e.get("findings") or []) + (e.get("dead_ends") or [])]
        rec = [t for t in rec if "cancel" in t.lower()]
        out |= {r for r in ids if any(any(x in t for x in names(r)) for t in rec)}
    return out


def unsorted_runs(ids):
    """The runs among `ids` the supervisor has not sorted yet (no RUN event), when its run-end sorting is on."""
    try:
        import tomllib
        cfg = tomllib.load(open(os.path.expanduser("~/.config/ccorch/projects.toml"), "rb"))
        on = ((cfg.get("projects") or {}).get(PROJECT) or {}).get("run_ends", {}).get("enabled")
    except Exception:
        on = False
    c = db()
    if not on or c is None or not ids or not c.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():  # no events table: nothing sorts
        return set()
    seen = {(k or "").split(":")[0] for (k,) in c.execute("select key from events where kind='RUN'")}
    return {r for r in ids if r not in seen}


def runs_of(e, st):
    """(id, state, finished) of every run of the entry: its recorded runs, its evidence runs and every run filed under
    item == id, read from the whole registry (no row limit)."""
    c = db()
    if c is None:
        return []
    ids = sorted(set((st.get(e["id"]) or {}).get("runs", []) + ((e.get("evidence") or {}).get("runs") or [])))
    q = "SELECT id, state, finished FROM runs WHERE project=? AND (item=?%s)" % (
        " OR id IN (%s)" % ",".join("?" * len(ids)) if ids else "")
    return c.execute(q, [PROJECT, e["id"]] + ids).fetchall()


def decision(did):
    c = db()
    r = c.execute("SELECT kind, in_force, covers, said_at, quote FROM decisions WHERE id=? AND project=?",
                  (did, PROJECT)).fetchone() if c and did else None
    return {"kind": r[0], "in_force": bool(r[1]), "covers": [x.strip() for x in (r[2] or "").split(",")],
            "said_at": parse(r[3]), "quote": r[4] or ""} if r else None


def item_decision(eid):
    c = db()
    r = c.execute("SELECT decision FROM items WHERE project=? AND id=?", (PROJECT, eid)).fetchone() if c else None
    return (r or [None])[0]


def names_it(dd, did, eid):
    """The decision is about this entry: its covers name it (or a glob does), or it is the entry's site item's."""
    return covers_name(dd, eid) or did == item_decision(eid)


def quote_problem(q, eid):
    """Why a quote on an entry is not the user's recorded words for it (None: it is). Its decision is in the registry
    with that text (`site decide` stored it only after finding it in a message the user typed), is about this entry,
    carries the same said_at, and was said after the question or step it answers. Coverage is read from the covers
    recorded with the quote (a release edits the hold's covers in the registry afterwards)."""
    did = q.get("decision")
    dd = decision(did)
    if not dd:
        return "its decision %s is not in the registry" % did
    a, b = S()._norm(q.get("text") or ""), S()._norm(dd["quote"])
    if not a or not (a in b or b in a):
        return "%s's recorded words are not %r" % (did, (q.get("text") or "")[:60])
    snap = dict(dd, covers=q["covers"]) if q.get("covers") is not None else dd    # covers as recorded: site decide
    if not names_it(snap, did, eid):                                              # edits them on a later hold/release
        return "%s does not cover %s (covers: %s)" % (did, eid, ", ".join(snap["covers"])[:120])
    if dd["said_at"] and parse(q.get("said_at")) and abs((dd["said_at"] - parse(q["said_at"])).total_seconds()) > 1:
        return "the quote is dated %s, %s says %s" % (q["said_at"][:16], did, dd["said_at"].isoformat()[:16])
    if q.get("answers_after") and dd["said_at"] and dd["said_at"] <= parse(q["answers_after"]):
        return "%s was said before what it answers (%s)" % (did, q["answers_after"][:16])
    return None


def approval_problem(e):
    """A running entry needs an approval in force about it (approve, scope or release)."""
    for did in e.get("decisions") or []:
        dd = decision(did)
        if dd and dd["in_force"] and dd["kind"] in ("approve", "scope", "release") and names_it(dd, did, e["id"]):
            return None
    return "no approval in force names it (decisions: %s)" % (", ".join(e.get("decisions") or []) or "none")


def _check_cmd(eid):
    c = db()
    row = c.execute("SELECT check_cmd FROM items WHERE project=? AND id=?", (PROJECT, eid)).fetchone() if c else None
    return (row or [None])[0]


def _run_check(eid, cmd):
    """(active units, note): None when the check could not run (a site unreachable, a timeout), with the reason."""
    try:
        r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True,
                           timeout=max(1, min(CHECK_TIMEOUT, budget())))
        js = [l for l in r.stdout.splitlines() if l.strip().startswith("{")]
        if r.returncode != 0 or not js:
            return None, "exit %d: %s" % (r.returncode, (r.stderr or "no JSON").strip()[-160:])
        return sum(int(u.get("active") or 0) for u in (json.loads(js[-1]).get("units") or {}).values()), None
    except subprocess.TimeoutExpired:
        return None, "no answer in %d s" % CHECK_TIMEOUT
    except (ValueError, AttributeError, TypeError) as ex:
        return None, "bad output (%s)" % ex


def item_checks(eids):
    """{entry: active units of its site item's check} (sweep trials submitted by sweep_manager or a feeder never
    reach runs.db). The checks reach the sites: they run in parallel, each within CHECK_TIMEOUT (below the Stop
    hook's), and the result, a failure included, is cached for CHECK_CACHE_MIN. A check that cannot run gives None:
    the entry counts as in flight and a note says so (an unreachable site never blocks the turn)."""
    try:
        cache = json.load(open(CHECK_CACHE))
    except (OSError, ValueError):
        cache = {}
    out, todo = {}, {}
    for eid in eids:
        cmd = _check_cmd(eid)
        hit = cache.get(eid)
        if not cmd:
            out[eid] = 0
        elif hit and hit.get("cmd") == cmd and (now() - parse(hit["at"])).total_seconds() < 60 * CHECK_CACHE_MIN:
            out[eid] = hit["active"]
            if hit["active"] is None:
                NOTES.append("%s: its item check could not run (%s, since %s); counted as in flight" % (
                    eid, hit.get("note"), hit.get("failing_since", hit["at"])[:16]))
        else:
            todo[eid] = cmd
    if todo:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(len(todo)) as ex:
            res = dict(zip(todo, ex.map(lambda k: _run_check(k, todo[k]), todo)))
        for eid, (active, note) in res.items():
            out[eid] = active
            prev = cache.get(eid) or {}
            cache[eid] = {"cmd": todo[eid], "at": now().isoformat(), "active": active, "note": note}
            if active is None:
                cache[eid]["failing_since"] = prev.get("failing_since") if prev.get("active") is None and \
                    prev.get("failing_since") else now().isoformat()
                NOTES.append("%s: its item check could not run (%s, since %s); counted as in flight" % (
                    eid, note, cache[eid]["failing_since"][:16]))
        if os.path.exists(PLAN_FILE):                 # never create plan/ where no plan exists
            _write_atomic(CHECK_CACHE, json.dumps(cache))
    return out


def item_check_active(eid):
    return item_checks([eid])[eid]


# ---------------------------------------------------------------- sweeps (sweep_manager's jobs never reach runs.db)
SWEEP_RECENT_H = 24      # an unrecorded sweep submitted this recently is recorded even if it has already ended


def note(n):
    if n not in NOTES:
        NOTES.append(n)


def sweep_name(x):
    """A sweep's name from its name or directory (sweep_manager's sweep_name_from_dir); "" for nothing."""
    return os.path.basename(os.path.normpath(x)) if (x or "").strip(" /.") else ""


def sweep_sites():
    """The sites whose sweep_manager registry is read for sweeps no entry records: sites/sites.yaml's SLURM sites
    (sweep_manager submits with sbatch; lxplus's legacy HTCondor DAG path keeps no registry)."""
    if "PLAN_SWEEP_SITES" in ENV:
        return [x for x in ENV["PLAN_SWEEP_SITES"].split(",") if x]
    try:
        y = yaml.safe_load(open(os.path.join(HERE, "sites", "sites.yaml"))) or {}
    except OSError:
        return []
    return sorted(k for k, v in y.items()
                  if isinstance(v, dict) and (v.get("cluster") or {}).get("scheduler") == "slurm")


def sweeps_of(st, eid):
    return list((st.get(eid) or {}).get("sweeps") or [])


def want_of(st, eids):
    """{site: names} of the sweeps recorded on these entries."""
    out = {}
    for eid in eids:
        for x in sweeps_of(st, eid):
            out.setdefault(x["site"], set()).add(x["name"])
    return out


def _read_site_sweeps(site, names):
    """(sweeps, note): `sweep_manager.py state` on the site, read only. `site run` names no work item, so the site's
    sbatch shim refuses anything it might submit."""
    try:
        r = subprocess.run(SITE + ["run", site, PROJECT, "--", "python", "sweep/sweep_manager.py", "state"]
                           + sorted(names), capture_output=True, text=True,
                           timeout=max(1, min(CHECK_TIMEOUT, budget())))
    except subprocess.TimeoutExpired:
        return None, "no answer in %d s" % CHECK_TIMEOUT
    line = [l for l in r.stdout.splitlines() if l.startswith("SWEEP_STATE ")]
    if r.returncode != 0 or not line:
        return None, "exit %d: %s" % (r.returncode, (r.stderr or r.stdout or "no SWEEP_STATE line").strip()[-160:])
    try:
        return dict(json.loads(line[-1][len("SWEEP_STATE "):])["sweeps"]), None
    except (ValueError, KeyError, TypeError) as ex:
        return None, "bad output (%s)" % ex


def site_sweeps(want, all_sites=True, fetch=True, fresh=False):
    """{site: {"sweeps": {name: facts | None (not in the registry)}, "ended": {name: first seen ended}} or None (could
    not be read)} for the sites of `want` ({site: names to report even if ended}), and with all_sites every
    sweep_sites() site. Read in parallel and cached CHECK_CACHE_MIN per site like the item checks, a failure included;
    an unreadable site gets a note and its recorded sweeps count as in flight. The end of a sweep is the first read
    that found none of its jobs in the queue, kept across reads. fetch=False reads the cache only (plan show)."""
    try:
        cache = json.load(open(CHECK_CACHE))
    except (OSError, ValueError):
        cache = {}
    sites = set(want) | (set(sweep_sites()) if all_sites else set())
    out, todo = {}, {}
    for site in sorted(sites):
        names = set(want.get(site) or ())
        hit = cache.get("sweeps:" + site)
        ok = hit and not fresh and names <= set(hit.get("names") or []) and \
            (now() - parse(hit["at"])).total_seconds() < 60 * CHECK_CACHE_MIN
        if ok or (hit and not fetch):
            data = hit.get("data")
            out[site] = {"sweeps": data, "ended": hit.get("ended") or {}} if data is not None else None
            if hit.get("data") is None:
                note("the sweep registry on %s could not be read (%s, since %s): its recorded sweeps count as in flight"
                     % (site, hit.get("note"), (hit.get("failing_since") or hit["at"])[:16]))
        elif fetch:
            todo[site] = names | set((hit or {}).get("names") or [])
        else:
            out[site] = None
    if todo:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(len(todo)) as ex:
            res = dict(zip(todo, ex.map(lambda k: _read_site_sweeps(k, todo[k]), todo)))
        try:
            cache = json.load(open(CHECK_CACHE))          # the item checks may have written it meanwhile
        except (OSError, ValueError):
            cache = {}
        for site, (data, why) in res.items():
            prev = cache.get("sweeps:" + site) or {}
            ended = dict(prev.get("ended") or {})
            rec = {"at": now().isoformat(), "names": sorted(todo[site]), "data": data, "note": why}
            if data is None:
                rec["failing_since"] = prev.get("failing_since") if prev.get("data") is None and \
                    prev.get("failing_since") else now().isoformat()
                note("the sweep registry on %s could not be read (%s, since %s): its recorded sweeps count as in flight"
                     % (site, why, rec["failing_since"][:16]))
            else:
                for name, f in data.items():
                    if f is None or f.get("live"):
                        ended.pop(name, None)
                    else:
                        ended.setdefault(name, now().isoformat())
            rec["ended"] = ended
            cache["sweeps:" + site] = rec
            out[site] = {"sweeps": data, "ended": ended} if data is not None else None
        if os.path.exists(PLAN_FILE):
            _write_atomic(CHECK_CACHE, json.dumps(cache))
    return out


def sweep_label(name, site, f):
    return "%s (%s, %s of %s trials submitted, %s results)" % (
        name, site, f.get("submitted"), "?" if f.get("scripts") is None else f["scripts"],
        "?" if f.get("results") is None else f["results"])


def sweep_status(eid, st, sw, keep=None):
    """(ended [(label, ended at, recorded at)], live [label], unread [label]) of the sweeps recorded on the entry (those
    `keep` takes, when given). One missing from its site's registry is listed as ended (from when it was recorded), so
    a step agent looks at it."""
    ended, lv, unread = [], [], []
    for x in sweeps_of(st, eid):
        if keep and not keep(x):
            continue
        site, name, rec = x["site"], x["name"], parse(x.get("at"))
        data = sw.get(site)
        if data is None:
            unread.append("%s (%s)" % (name, site))
            continue
        f = data["sweeps"].get(name)
        if f is None:
            ended.append(("%s (%s: not in its sweep registry)" % (name, site), rec, rec))
        elif f.get("live"):
            lv.append("%s (%s, %d jobs queued or running)" % (name, site, f["live"]))
        else:
            ended.append((sweep_label(name, site, f), parse(data["ended"].get(name)) or now(), rec))
    return ended, lv, unread


def unrecorded_sweeps(d, st, sw):
    """[(site, name, [entry ids it fits], facts)] of the sweeps on the sites, live or submitted within SWEEP_RECENT_H
    hours, that no entry records. It fits the running entries whose match globs name it, narrowed to the work items
    its submission named (sweep_manager's stamp) when that names some of them."""
    recorded = {(x.get("site"), x.get("name")) for k, v in entries_state(st) for x in v.get("sweeps") or []}
    running = [e for e in d["entries"] if e.get("status") == "running"]
    cut = now().timestamp() - 3600 * SWEEP_RECENT_H
    out = []
    for site in sorted(sw):
        for name, f in sorted(((sw[site] or {}).get("sweeps") or {}).items()):
            if not f or (site, name) in recorded or not (f.get("live") or (f.get("submitted_at") or 0) >= cut):
                continue
            fits = [e["id"] for e in running if any(fnmatch.fnmatchcase(name, g.strip())
                                                    for g in (e.get("match") or "").split(",") if g.strip())]
            stamped = [x for x in f.get("items") or [] if x in {e["id"] for e in running}]
            narrowed = [x for x in fits if x in stamped] or (stamped if len(stamped) == 1 and not fits else [])
            out.append((site, name, narrowed or fits, f))
    return out


def reconcile_sweeps():
    """Every sweep a site runs that no entry records is recorded on the one running entry it fits (plan next and the
    Stop check run this first). Returns the blocking problems: a sweep that fits several entries (record it with plan
    run <entry> --sweep). A live one that fits none is noted."""
    if not os.path.exists(PLAN_FILE):
        return []
    d, st = load()
    running = [e["id"] for e in d["entries"] if e.get("status") == "running"]
    found = unrecorded_sweeps(d, st, site_sweeps(want_of(st, running)))
    probs, todo = [], []
    for site, name, fits, f in found:
        if len(fits) == 1:
            todo.append((fits[0], site, name, f))
        elif fits:
            probs.append("sweep %s on %s runs with no record on the plan and fits %s: record it on its entry with "
                         "`python3 tools/plan.py run <entry> --sweep %s:%s`"
                         % (name, site, ", ".join(fits), site, name))
        elif f.get("live"):
            note("sweep %s on %s has %d jobs in the queue and no running entry's match names it" % (name, site,
                                                                                                    f["live"]))
    if todo:
        with transaction() as (d2, st2):
            for eid, site, name, f in todo:
                lst = st2.setdefault(eid, {}).setdefault("sweeps", [])
                if not any(x.get("site") == site and x.get("name") == name for x in lst):
                    at = parse(f.get("submitted_at")) or now()
                    lst.append({"site": site, "name": name, "at": at.isoformat(), "found": now().isoformat()})
        for eid, site, name, f in todo:
            note("sweep %s on %s ran with no record on the plan: recorded on %s" % (name, site, eid))
    return probs


# ---------------------------------------------------------------- transcripts (the user's typed words, site's rules)
def slug():
    return re.sub(r"[^A-Za-z0-9]", "-", os.path.realpath(ROOT))


def transcript_files(since=None):
    if ENV.get("PLAN_TRANSCRIPTS"):
        files = glob.glob(os.path.join(ENV["PLAN_TRANSCRIPTS"], "*.jsonl"))
    else:
        files = glob.glob(os.path.join(S().TRANSCRIPTS, slug() + "*", "*.jsonl"))   # main sessions, not subagents
    if since:
        files = [f for f in files if os.path.getmtime(f) >= since.timestamp()]
    return [f for f in files if S()._interactive(f)]


def messages(since=None):
    """(time, role, text) of the interactive sessions after `since`: role "user" for the user's typed words (site's
    _typed_texts), "assistant" for the text the user was sent."""
    out = []
    for f in transcript_files(since):
        for line in open(f, errors="replace"):
            try:
                m = json.loads(line)
                ts = parse(m.get("timestamp"))
            except (ValueError, TypeError):
                continue
            if not ts or (since and ts < since):
                continue
            if m.get("type") == "assistant":
                text = " ".join(x.get("text", "") for x in (m.get("message") or {}).get("content") or []
                                if isinstance(x, dict) and x.get("type") == "text")
                if text.strip():
                    out.append((ts, "assistant", text))
            else:
                for t in S()._typed_texts(m):
                    out.append((ts, "user", t))
    return sorted(out, key=lambda x: x[0])


def typed_at(quote, since=None):
    """When the user typed `quote` (site's own search; in tests over the fixture transcripts)."""
    if ENV.get("PLAN_TRANSCRIPTS"):
        q = S()._norm(quote)
        return sorted(ts for ts, role, t in messages(since) if role == "user" and q in S()._norm(t))
    return sorted(parse(x) for x in S().user_said(quote, PROJECT) if x and x != "?")


# ---------------------------------------------------------------- Joaquin's words carried and mapped (guardrails ii)
# A quote the main session relays is checked as typed by him; each of his requests must sit on the plan (an open step,
# done, his question, a reply) before an owner closes or the main session compacts (2026-12-02 13:25: "And there is no
# V/B pretraining then, because it was never asked for?" was lost in a compaction and never started).
QUOTE_RE = re.compile(r'["\u201c]([^"\u201c\u201d\n]{12,}?)["\u201d]|(?<!\w)[\'\u2018]([^\n]{20,}?)[\'\u2019](?!\w)')
TYPED_CACHE = os.path.join(ROOT, ".claude", ".typed_quotes.json")
HEARD_MIN_WORDS = 4          # "ok", "go", "yes do it": no request to map


def said_minute(quote):
    """'YYYY-MM-DDTHH:MM' (UTC) of the first time Joaquin typed `quote`, None when he never did. Answers are cached
    (typed_at costs ~3 s a call; a quote is relayed after he typed it, so a miss stays a miss)."""
    k = re.sub(r"\s+", " ", quote).strip().lower()
    cache = {}
    if not ENV.get("PLAN_TRANSCRIPTS"):
        try:
            cache = json.load(open(TYPED_CACHE))
        except (OSError, ValueError):
            cache = {}
        if k in cache:
            return cache[k]
    ts = typed_at(quote)
    m = ts[0].astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M") if ts else None
    if not ENV.get("PLAN_TRANSCRIPTS"):
        cache[k] = m
        try:
            _write_atomic(TYPED_CACHE, json.dumps(cache))
        except OSError:
            pass
    return m


def quoted(text):
    """The quoted spans of `text`, double or single quotes (an apostrophe inside a word does not end one)."""
    return [(a or b).strip() for a, b in QUOTE_RE.findall(text or "")]


def his_quotes(text):
    """[(quote, minute)] of the double-quoted spans of `text` that Joaquin typed."""
    out, seen = [], set()
    for q in quoted(text):
        if q not in seen:
            seen.add(q)
            m = said_minute(q)
            if m:
                out.append((q, m))
    return out


def _n(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def recorded_words(d):
    """His words already on the plan or the ledger, normalised: entry quotes, intents, brief quotes, decisions."""
    out = []
    for e in d.get("entries") or []:
        for k in ("quotes", "intent", "brief_quotes"):
            out += [_n(x.get("text")) for x in e.get(k) or [] if x.get("text")]
    c = db()
    if c:
        try:
            out += [_n(q) for (q,) in c.execute("SELECT quote FROM decisions WHERE project=?", (PROJECT,)) if q]
        except sqlite3.Error:
            pass
    return [x for x in out if len(x) >= 12]


def unmapped(msgs, d, st):
    """[(minute, text)] of Joaquin's messages `msgs` ([(time, text)]) that sit nowhere on the plan: no `plan heard`
    record for their minute, and none of his words recorded (an entry's quotes or intent, a decision) in them."""
    heard, words, out = st.get("_heard") or {}, recorded_words(d), []
    for ts, t in msgs:
        ts = parse(ts) if isinstance(ts, str) else ts
        if not ts or len(re.findall(r"\w+", t or "")) < HEARD_MIN_WORDS:
            continue
        m = ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M")
        nt = _n(t)
        if m in heard or any(w in nt or nt in w for w in words):
            continue
        if all(x[0] != m for x in out):
            out.append((m, t))
    return out


HEARD_HOW = ("map it: plan heard --said <minute> --entry <id> (--step N | --done <commit> | --ask | --answer "
             "<minute of the reply> | --none \"<why it asks for nothing>\")")


def owner_heard(agent_id):
    """[(time, text)] of the brief and messages the owner `agent_id` received, from its transcript."""
    base = ENV.get("PLAN_AGENTS")
    pat = os.path.join(base, "agent-%s.jsonl" % agent_id) if base else \
        os.path.join(S().TRANSCRIPTS, slug() + "*", "*", "subagents", "agent-%s.jsonl" % agent_id)
    out = []
    for f in glob.glob(pat) if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id or "") else []:
        for line in open(f, errors="replace"):
            if '"type":"user"' not in line.replace(" ", "") or '"tool_use_id"' in line:
                continue
            try:
                m = json.loads(line)
            except ValueError:
                continue
            c = (m.get("message") or {}).get("content")
            t = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
            if t.strip():
                out.append((m.get("timestamp"), t))
                for b in re.findall(r"(/[^\s`'\"]+\.txt)\b", t):     # a brief passed as its rendered file
                    try:
                        out.append((m.get("timestamp"), open(b).read()))
                    except OSError:
                        pass
    return out


def owner_unmapped(e, d, st):
    """His words relayed to the entry's owner (brief quotes, quotes in its brief and messages) not on the plan."""
    o = owner_of(e) or {}
    texts = [x["text"] for x in e.get("brief_quotes") or [] if x.get("at", "") >= (o.get("since") or "")]
    qs = {}
    for _, t in owner_heard(o.get("agent")):
        texts += quoted(t)
    words = recorded_words(d)
    for q in texts:
        nq = _n(q)
        if len(nq) < 20 or any(nq in w or w in nq for w in words) or q in qs:
            continue
        m = said_minute(q)
        if m:
            qs[q] = m
    return unmapped([(parse(m + ":00+00:00"), q) for q, m in qs.items()], d, st)


def cmd_heard(a):
    """Map one message of Joaquin's (by its minute) to where it sits: an open step, done work, an ask, a reply."""
    if not a.said or not all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d", x) for x in a.said):
        sys.exit("plan: --said is the message's minute, YYYY-MM-DDTHH:MM (UTC), once per message")
    kinds = [k for k in ("step", "done", "ask", "answer", "none") if getattr(a, k) not in (None, False)]
    if len(kinds) != 1:
        sys.exit("plan: map it to one of --step N, --done <commit>, --ask, --answer <minute>, --none WHY")
    k = kinds[0]
    with transaction() as (d, st):
        rec = {"how": k, "at": now().isoformat()}
        if k != "none":
            e = entry(d, a.entry or "")
            rec["entry"] = e["id"]
            if k == "step":
                if a.step not in dict(nexts(e)):
                    sys.exit("plan: %s has no open step %s" % (e["id"], a.step))
                rec["step"] = a.step
            elif k == "ask" and not open_question(e):
                sys.exit("plan: %s has no open question (plan ask first)" % e["id"])
            elif k == "done":
                ok = subprocess.run(["git", "-C", ROOT, "cat-file", "-e", a.done + "^{commit}"],
                                    capture_output=True).returncode == 0
                if not ok and e.get("status") != "done":
                    sys.exit("plan: --done names a commit of trunk or a done entry")
                rec["done"] = a.done
            elif k == "answer":
                if not (a.answer or "") >= max(a.said):
                    sys.exit("plan: --answer is the minute of the reply sent after his message")
                rec["answer"] = a.answer
        else:
            if len((a.none or "").strip()) < 8:
                sys.exit("plan: --none says why the message asks for nothing")
            rec["why"] = a.none
        for x in a.said:
            st.setdefault("_heard", {})[x] = rec
    print("plan: Joaquin's message(s) of %s mapped (%s)" % (", ".join(a.said), k))


_AGENTS = {}


def subagent(agent_id):
    """(started, first prompt) of the subagent's transcript, or None when no such subagent exists. The first prompt is
    the user record that starts it (a fork's is the Agent call that spawned it)."""
    if agent_id in _AGENTS:
        return _AGENTS[agent_id]
    base = ENV.get("PLAN_AGENTS")
    pat = os.path.join(base, "agent-%s.jsonl" % agent_id) if base else \
        os.path.join(S().TRANSCRIPTS, slug() + "*", "*", "subagents", "agent-%s.jsonl" % agent_id)
    out = None
    for f in glob.glob(pat) if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id or "") else []:
        started, prompt = None, None
        for line in open(f, errors="replace"):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            started = started or parse(m.get("timestamp"))
            if prompt is None:
                c = (m.get("message") or {}).get("content")
                if m.get("type") == "user":
                    prompt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or []
                                                                   if isinstance(x, dict))
                elif isinstance(c, list):
                    prompt = next((x["input"].get("prompt") for x in c if isinstance(x, dict) and
                                   x.get("type") == "tool_use" and x.get("name") == "Agent"), None)
            if started and prompt is not None:
                break
        if started:
            out = (started, prompt or "")
            break
    _AGENTS[agent_id] = out
    return out


def working_steps(st, eid, t, e=None, key=None):
    """(started, last record) of each recorded step agent of the entry (with `key`, of that step of it) that has not
    handed back and wrote to its transcript within STEP_MIN of t."""
    out = []
    for x in (st.get(eid) or {}).get("steps") or []:
        if key is not None and rec_of(e, x) != key:
            continue
        a = None if step_problem(st, eid, x) else subagent_activity(x.get("agent"))
        # no lower bound: an agent writing while the check runs has records later than t (now() drops the
        # microseconds), and that is the most active agent there is (2026-10-26: an open event of an entry blocked
        # the turn while its step agent was reading those very runs)
        if a and not a[1] and (t - a[0]).total_seconds() / 60 <= STEP_MIN:
            out.append((parse(x.get("at")), a[0]))
    return out


def step_working(st, eid, t):
    """A recorded step agent of the entry has not handed back and wrote to its transcript within STEP_MIN of t: the
    entry's open events are its to ack."""
    return bool(working_steps(st, eid, t))


def run_submitted(ids):
    """{id: submitted (epoch)} of these runs in the registry."""
    c = db()
    if c is None or not ids:
        return {}
    return dict(c.execute("SELECT id, submitted FROM runs WHERE project=? AND id IN (%s)" % ",".join("?" * len(ids)),
                          [PROJECT] + list(ids)).fetchall())


def subagent_activity(agent_id):
    """(last, handed_back): the time of the subagent's last transcript record, and whether its last assistant record
    is a SubagentHandback call (its report is delivered and its run is over); None with no transcript. A step agent
    waiting on a long batch on a site keeps writing, so it is in flight until it hands back or goes quiet."""
    base = ENV.get("PLAN" + "_AGENTS")
    pat = os.path.join(base, "agent-%s.jsonl" % agent_id) if base else \
        os.path.join(S().TRANSCRIPTS, slug() + "*", "*", "subagents", "agent-%s.jsonl" % agent_id)
    for f in glob.glob(pat) if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id or "") else []:
        last, handed = None, False
        for line in open(f, errors="replace"):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if not isinstance(m, dict):
                continue
            last = parse(m.get("timestamp")) or last
            if m.get("type") == "assistant":
                c = (m.get("message") or {}).get("content")
                # over: a SubagentHandback call (Claude Code's required end of a subagent's run), or a last record
                # that is plain text with stop_reason end_turn (an agent run without that requirement)
                handed = (m.get("message") or {}).get("stop_reason") == "end_turn" or (
                    isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "tool_use"
                                                and x.get("name") == "SubagentHandback" for x in c))
        if last:
            return last, handed
    return None


def subagent_started(agent_id):
    r = subagent(agent_id)
    return r[0] if r else None


def names_entry(prompt, eid):
    """The step prompt of this entry is in the subagent's first prompt (plan/step_prompt.txt's "Entry: <id>" line)."""
    return re.search(r"(?m)^\s*Entry: %s(?=\s|\(|$)" % re.escape(eid), prompt or "") is not None


def step_problem(st, eid, s):
    """Why a recorded step is not a real step agent of this entry (None: it is). Run on every read, so a step
    written into the state file by hand does not count."""
    r = subagent(s.get("agent"))
    if r is None:
        return "no subagent %s in this project's transcripts" % s.get("agent")
    if abs((r[0] - parse(s.get("at"))).total_seconds()) > 1:
        return "recorded at %s, but subagent %s started %s" % (s.get("at"), s["agent"], r[0].isoformat())
    # one agent may own several steps of one entry (D186); recorded on two entries it is no step agent of either
    uses = sorted({k for k, v in entries_state(st) for x in v.get("steps") or [] if x.get("agent") == s["agent"]})
    if len(uses) > 1:
        return "subagent %s is recorded as %d steps (%s)" % (s["agent"], len(uses), ", ".join(uses))
    return None


def entries_state(st):
    """The per-entry part of the state file (keys starting with _ are the tool's own: _claims_verified)."""
    return [(k, v or {}) for k, v in st.items() if not k.startswith("_")]


def bad_steps(st):
    return [(eid, s, why) for eid, v in entries_state(st) for s in v.get("steps") or []
            for why in [step_problem(st, eid, s)] if why]


# ---------------------------------------------------------------- what can move now
def last_step(st, eid, e=None, key=None, started=False):
    """The latest recorded step that is a real step agent of the entry (with `key`, of that step of it); with
    `started`, the start of one that has not handed back (the in-flight window and a launch: a handed-back agent's
    last record must not reopen them)."""
    # a step agent's last record counts, not only its start: runs that ended while it was working were its to read
    # (2026-10-29: 83 worker runs read and acked by the step's agent were demanded again because they ended after
    # it started)
    steps = []
    for s in (st.get(eid) or {}).get("steps") or []:
        if step_problem(st, eid, s) or (key is not None and rec_of(e, s) != key):
            continue
        a = subagent_activity(s.get("agent"))
        if started:
            if not (a and a[1]):
                steps.append(parse(s["at"]))
            continue
        steps.append(max(parse(s["at"]), a[0]) if a and a[0] else parse(s["at"]))
    return max(steps) if steps else None


def mark(d, st, eid, e=None, key=None):
    """The entry's (or its step's) last step, or the switch-over (plan.yaml's migrated_at, in git) when it is later."""
    ts = [x for x in (last_step(st, eid, e, key), parse(d.get("migrated_at"))) if x]
    return max(ts) if ts else None


def last_event(e, st):
    """The entry's latest ask or step: a quote for it must be newer."""
    ts = [parse(x.get("at")) for x in e.get("asks") or []] + [last_step(st, e["id"])]
    ts = [t for t in ts if t]
    return max(ts) if ts else None


NOTES = []                    # what the check could not see (an unreachable site): reported, never blocking
DEADLINE = [None]             # monotonic time by which the Stop hook's checks must end (plan_check sets it)


def budget():
    """Seconds left for checks that reach out (item checks, the claims check); large outside the Stop hook."""
    import time
    return 10 ** 6 if DEADLINE[0] is None else max(0.0, DEADLINE[0] - time.monotonic())


def why_moves(e, st, msgs, t, d=None, checks=None, sweeps=None, key=None):
    """(reason, since) when the entry's step `key` (default its first) can move now, else None. `since` is when the
    reason arose. Each next step is in flight on its own: its runs and sweeps (recorded with its number; those recorded
    without one are the first step's), its step agents, and the item check's active units for the steps that hold the
    entry's sweeps (the first step when none does)."""
    key = step_of(e, key)
    s, ls = e.get("status"), mark(d or {}, st, e["id"], e, key)
    if s == "running":
        tags = (st.get(e["id"]) or {}).get("run_steps") or {}
        rows = [r for r in runs_of(e, st) if step_of(e, tags.get(r[0])) == key]
        mine = lambda x: step_of(e, x.get("next")) == key
        ended = [(r, fin) for r, state, fin in rows if terminal(state) and fin and (not ls or fin > ls.timestamp())]
        # a run whose end event was acked with a note naming it was read and handled (by the main session or an
        # agent): demanding a step agent for it again asks for nothing the turn has left to do (2026-10-29)
        handled = acked_runs([r for r, _ in ended], e)
        # with the supervisor sorting run ends (switch-over C), a run with no RUN event yet is still being sorted: it
        # becomes either an ack (clean, planned limit) or an open event (broke), which is the signal; the stop check
        # separately refuses while the supervisor is not running (2026-10-30)
        sorting = unsorted_runs([r for r, _ in ended])
        # ...but a batch whose runs have ALL ended (none live) and been acked is the step's own signal to move: hiding
        # acked ends left a finished probe batch with nobody to read it (2026-10-30, 12 probes idle for hours). A run
        # still being sorted stays hidden either way (repo-reviewer 2026-10-30: the all-ended case let it through,
        # the race 0cd88cf0 removed). In owner mode an acked end is handled: the owner is resumed when nothing of
        # its work is in flight (owner_actions).
        still_live = [r for r, state, fin in rows if not terminal(state)]
        all_acked = ended and not still_live and not sorting and all(r in handled for r, _ in ended)
        if owner_mode() or not all_acked:
            ended = [(r, fin) for r, fin in ended if r not in handled and r not in sorting]
        if sweeps is None:
            sweeps = site_sweeps(want_of(st, [e["id"]]), all_sites=False) if sweeps_of(st, e["id"]) else {}
        sw_end, sw_live, sw_unread = sweep_status(e["id"], st, sweeps, mine)
        # a sweep that ended after the last step, as (label, ended, recorded) in epoch seconds
        sended = [(lab, f.timestamp(), r.timestamp() if r else 0) for lab, f, r in sw_end if not ls or f > ls]
        # a sweep recorded as a dead end on the entry was read and handled; with no end time in its registry it is
        # dated now() and would ask for an agent on every turn (2026-11-02: five cancelled CC sweeps, every Stop)
        dead = " ".join(str(x) for x in (e.get("dead_ends") or []))
        sended = [x for x in sended if x[0].split(" (")[0] not in dead]
        # an ended run a working step agent owns is its to handle: one it submitted (after its step started) or one
        # that ended before its last transcript record; once it hands back, the run is listed again (it ended after
        # the step started, so after `ls`). Hidden only when every ended run is owned: when one is not, the reason
        # lists them all, owned ones included, since the step it starts moves `ls` past every one of them
        work = working_steps(st, e["id"], t, e, key) if ended or sended else []
        if work:
            sub = run_submitted([r for r, _ in ended])
            owned = lambda subm, fin: any(subm >= s0.timestamp() or fin <= last.timestamp() for s0, last in work)
            if all(owned(sub.get(r) or 0, fin) for r, fin in ended) and all(owned(r, f) for _, f, r in sended):
                return None
        if ended or sended:
            why = (["runs ended: " + ", ".join(r for r, _ in ended)] if ended else []) + \
                (["sweep ended: " + ", ".join(lab for lab, _, _ in sended)] if sended else [])
            return "; ".join(why), parse(max([f for _, f in ended] + [f for _, f, _ in sended]))
        if any(live(state) for r, state, fin in rows) or sw_live or sw_unread:
            return None
        holders = {step_of(e, x.get("next")) for x in sweeps_of(st, e["id"])} or {step_keys(e)[0]}
        active = 0 if key not in holders else \
            (checks or {}).get(e["id"], 0) if checks is not None else item_check_active(e["id"])
        if active is None or active > 0:          # None: the check could not run; counted in flight, with a note
            return None
        ls0 = max([x for x in (last_step(st, e["id"], e, key, started=True), parse((d or {}).get("migrated_at"))) if x],
                  default=None)
        if ls0 and 0 <= (t - ls0).total_seconds() / 60 <= STEP_MIN:
            return None
        # a step agent still writing its transcript is in flight; one that handed back is not
        acts = [a for a in (subagent_activity(x.get("agent")) for x in (st.get(e["id"]) or {}).get("steps") or []
                            if not step_problem(st, e["id"], x) and rec_of(e, x) == key) if a]
        if working_steps(st, e["id"], t, e, key):
            return None
        # the reason arose when the last step's window lapsed, its agent handed back or went quiet for the window, or
        # the last run ended, whichever is later
        fins = [parse(fin) for r, state, fin in rows if fin] + [f for _, f, _ in sw_end]
        quiet = [last if handed else last + dt.timedelta(minutes=STEP_MIN) for last, handed in acts]
        marks = [x for x in [ls0 + dt.timedelta(minutes=STEP_MIN) if ls0 else None] + fins + quiet if x]
        return "nothing in flight: " + (step_text(e, key) or "take the next step"), (max(marks) if marks else None)
    if s == "waiting_user":
        return replied(e, msgs)
    return None


def replied(e, msgs):
    """(reason, when) if the user wrote after the entry's open question (and after the last plan unanswered), else
    None. Used where one entry is judged alone (plan show); plan next lists replies by message (reply_lines)."""
    if not open_question(e):
        return None
    since = max([x for x in (parse(e.get("waiting_since")), parse(e.get("checked_until"))) if x]
                or [dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)])
    said = [ts for ts, role, text in msgs if role == "user" and ts > since]
    if said:
        return ("the user wrote at %s after the question %r: plan answer with their words, or plan unanswered "
                "if it does not answer it (never blocks the stop; listed here until one of them)" % (
                    said[-1].isoformat()[:16], e.get("ask"))), said[-1]
    return None


def reply_lines(d, st, msgs):
    """One line per message of his that may answer an open question, never one per question (2026-12-04: his 13:10
    complaint was listed as a reply to 6 open questions). A message mapped to an entry's question (plan heard --ask)
    is listed on that entry until plan answer or plan unanswered; a message still on no record is listed once with
    the questions open before it; a message mapped anywhere else answers none of them."""
    heard, out, loose = st.get("_heard") or {}, [], {}
    asks = [e for e in d["entries"] if e.get("status") == "running" and open_question(e)]
    since = {e["id"]: max([x for x in (parse(e.get("waiting_since")), parse(e.get("checked_until"))) if x]) for e in asks}
    users = [(ts, t) for ts, role, t in msgs if role == "user"]
    free = {m for m, _ in unmapped(users, d, st)}
    for ts, t in users:
        m = ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M")
        before = [e["id"] for e in asks if ts > since[e["id"]]]
        rec = heard.get(m) or {}
        if rec.get("how") == "ask" and rec.get("entry") in before:
            out.append("REPLY %s: his message of %s answers its open question: plan answer %s --quote \"<his words>\", "
                       "or plan unanswered %s" % (rec["entry"], m, rec["entry"], rec["entry"]))
        elif m in free and before and m not in loose:
            loose[m] = before
    if len(loose) > 3:          # one line, not one per message (12-04: 41 unmapped messages since 12-02)
        out.append("REPLY: %d messages of his after open questions sit on no record (%s); map each: plan heard --said "
                   "<minute> --entry <id> --ask if it answers that entry's question, else %s"
                   % (len(loose), ", ".join(loose), HEARD_HOW))
    else:
        out += ["REPLY %s: his message came after the open questions of %s; if it answers one: plan heard --said %s "
                "--entry <id> --ask, else map it elsewhere (%s)" % (m, ", ".join(b), m, HEARD_HOW) for m, b in loose.items()]
    return out


ASKS_FIRST_MIN = 60          # with no scan recorded yet, re-asks are looked for in the last hour


def asks_mark(st):
    """Where the scan for answered questions asked again starts: the end of the previous scan (state _asks_scanned)."""
    return parse(st.get("_asks_scanned")) or now() - dt.timedelta(minutes=ASKS_FIRST_MIN)


def ask_age_h(e):
    """Hours the entry's open question has waited (D534: a hold is shown with its age, never silent)."""
    t = dt.datetime.fromisoformat(e["waiting_since"].replace("Z", "+00:00"))
    return (dt.datetime.now(dt.timezone.utc) - (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc))).total_seconds() / 3600


def open_question(e):
    """The entry's question to the user not yet answered: on a waiting entry (it holds everything) or on a running one
    (it holds only what `blocks` names; the rest of the entry keeps moving)."""
    return bool(e.get("ask") and e.get("waiting_since") and e.get("status") in ("running", "waiting_user"))


def open_asks(entries):
    """(entry, ask row) of every unanswered, unwithdrawn ask of an entry with open_question: the one definition of an open
    question for `plan next`, `plan questions`, one_answer_guard and stop_conditions.decide_closes_ask."""
    return [(e, x) for e in entries if open_question(e) for x in e.get("asks") or []
            if not x.get("answered_at") and not x.get("withdrawn_at")]


STEP_LIST = r"\d+(?:\s*(?:-|–|,|&|,?\s*(?:and|or|to))\s*\d+)*"


def parse_step_numbers(b):
    """The step numbers a free-text `blocks` names: "step 1", "steps 1, 6 and 7", "steps 1-3", "steps 1 to 3",
    "step 2 or 4", "step 4's ...". Only for questions recorded before plan ask took --blocks-steps."""
    nums = set()
    for m in re.finditer(r"(?i)\bsteps?\s+(" + STEP_LIST + r")", b or ""):
        g = m.group(1)
        for lo, hi in re.findall(r"(\d+)\s*(?:-|–|to)\s*(\d+)", g):
            nums |= set(range(int(lo), int(hi) + 1))
        nums |= {int(x) for x in re.findall(r"\d+", g)}
    return nums


def blocked_steps(e):
    """The next steps the entry's open question holds: `blocks_steps` (plan ask --blocks-steps, required since
    2026-10-29 whenever the entry has more than one next step). A question recorded before that has none: then, as a
    fallback, the step numbers its `blocks` text names (parse_step_numbers), else the steps whose text it overlaps. A
    held step waits on the user: plan next and the stop check note it, never demand it (the user, 2026-10-29: "if it's
    not possible to do in any way, then it shouldn't be a hook, or at least not a hook that prevents the end of the
    turn")."""
    if not open_question(e):
        return set()
    keys = set(step_keys(e))
    # per ask: a later ask must not free the steps an earlier open ask holds (2026-12-14)
    recs = [x["blocks_steps"] for x in e.get("asks") or [] if not x.get("answered_at") and "blocks_steps" in x]
    if "blocks_steps" in e or recs:
        return keys & {int(k) for r in recs + [e.get("blocks_steps")] for k in r or []}
    b = e.get("blocks") or ""
    nums = parse_step_numbers(b)
    if nums:
        return keys & nums
    return {k for k in keys if b and overlap(step_text(e, k), b)}


def oldest_open(d, st=None):
    """The earliest time the transcripts are read from: the oldest OPEN question (less the margin) or the end of the
    previous re-ask scan, whichever is earlier."""
    ts = [parse(e.get("waiting_since")) - dt.timedelta(minutes=ASK_MARGIN_MIN) for e in d["entries"]
          if open_question(e)]
    ts.append(asks_mark(st or {}))
    return min(ts)


def next_steps(d, st, t=None, msgs=None):
    """Deterministic: [(entry, reason, launched)], one per step that can move (next_steps_keyed has the step's number)."""
    return [x[:3] for x in next_steps_keyed(d, st, t, msgs)]


def next_steps_keyed(d, st, t=None, msgs=None):
    """Deterministic: [(entry, reason, launched, step number or None)]. Each next step of a running entry is listed on
    its own and is launched when a step agent was recorded for that step after its reason arose; a waiting entry is
    never launched by a step (only plan answer or unanswered clear it)."""
    t = t or now()
    msgs = messages(oldest_open(d, st)) if msgs is None else msgs
    running = [e["id"] for e in d["entries"] if e.get("status") == "running"]
    checks = item_checks(running)
    sweeps = site_sweeps(want_of(st, running), all_sites=False)
    out = []
    for e in d["entries"]:
        # a fallback: the step agent that records a design runs the design reviewer itself; a design left without a
        # verdict REVIEW_FALLBACK_MIN after it was recorded, its step agent gone, goes to the main session
        if e.get("status") == "running" and design_pending(e) and \
                (t - parse(last_design(e)["at"])).total_seconds() / 60 > REVIEW_FALLBACK_MIN and \
                not step_working(st, e["id"], t):
            launched, why = review_launched(st, e, t)
            out.append((e, "design to review: the design recorded %s has no verdict%s; launch the design reviewer" % (
                (last_design(e).get("at") or "")[:16], why), launched, None))
            continue
        held = blocked_steps(e) if e.get("status") == "running" else set()
        for k in step_keys(e) if e.get("status") == "running" else [None]:
            r = why_moves(e, st, msgs, t, d, checks, sweeps, key=k)
            wk = (e.get("step_waits") or {}).get(str(k)) or (e.get("step_waits") or {}).get(k)
            if r and wk is not None and wait_due(wk, t):
                r = ("step %s waited until %s: the date has come" % (k, wait_date(wk).isoformat()[:16]), None)
            elif r and k in (e.get("step_waits") or {}) or r and str(k) in (e.get("step_waits") or {}):
                note("%s step %d waits on %s (plan wait); not listed until plan unwait" % (
                    e["id"], k, (e.get("step_waits") or {}).get(str(k))))
                continue
            if r and k in held:
                note("%s step %d waits on the open question to the user (blocks: %s); not listed until it is answered"
                     % (e["id"], k, e.get("blocks_steps") or e.get("blocks")))
                continue
            if r:
                reason, since = r
                ls = last_step(st, e["id"], e, k, started=True) if k is not None else None
                # a step agent still working on the step is its launch, whenever it started (one started before the
                # reason arose cannot be launched again: the demand would be unsatisfiable)
                launched = e.get("status") == "running" and (
                    (ls is not None and since is not None and ls >= since) or bool(working_steps(st, e["id"], t, e, k)))
                out.append((e, reason, launched, k if len(nexts(e)) > 1 else None))
    return out


PROMPT_TAIL = 8               # dead ends and evidence runs / paths a step prompt carries; plan show <id> has them all


def entry_quotes(e):
    """The user's words on the entry, one per line: its quotes, and the quote of each decision it has none of."""
    qs = [(x.get("text"), x.get("said_at")) for x in e.get("quotes") or []]
    have = {x.get("decision") for x in e.get("quotes") or []}
    for did in e.get("decisions") or []:                # an entry added under a decision has no quote of its own
        dd = decision(did) if did not in have else None
        if dd and dd["quote"]:
            qs.append((dd["quote"], dd["said_at"].isoformat() if dd["said_at"] else ""))
    return "\n".join('  "%s" (%s)' % (t, (w or "")[:16]) for t, w in qs)


def readers_index():
    """analysis/common's index (tools/readers_index.py) for the step prompt; a line saying why when it cannot be read."""
    try:
        sys.path.insert(0, os.path.join(HERE, "tools"))
        import readers_index as ri
        return "\n".join("  " + x for x in ri.index(HERE)) or "  (analysis/common holds no function)"
    except Exception as x:                               # the prompt still goes out; the agent sees what failed
        return "  (python3 tools/readers_index.py failed: %s)" % x


def step_prompt(e, reason, key=None):
    """The step agent's prompt for the entry's step `key` (default its first): {next} is that step, {others} the
    entry's other next steps, which other step agents take in parallel."""
    tpl = open(os.path.join(HERE, "plan", "retired", "step_prompt_legacy.txt")).read()
    key = step_of(e, key)
    others = "\n".join("  %d: %s" % (k, x) for k, x in nexts(e) if k != key) or "  none"
    q = entry_quotes(e)
    # the last PROMPT_TAIL dead ends and evidence items only: an entry's whole history made one prompt 17k characters
    dl = e.get("dead_ends") or []
    de = "\n".join("  %s: %s" % (x["tried"], x["why"]) for x in dl[-PROMPT_TAIL:]) or "  none"
    if len(dl) > PROMPT_TAIL:
        de = "  (%d earlier dead ends not shown: python3 tools/plan.py show %s)\n" % (len(dl) - PROMPT_TAIL, e["id"]) + de
    ev, cut = dict(e.get("evidence") or {}), []
    for k in ("runs", "paths"):
        if len(ev.get(k) or []) > PROMPT_TAIL:
            cut.append("%d earlier %s" % (len(ev[k]) - PROMPT_TAIL, k))
            ev[k] = ev[k][-PROMPT_TAIL:]
    evidence = json.dumps(ev) + ("\n  (%s not shown: python3 tools/plan.py show %s)" % (" and ".join(cut), e["id"])
                                 if cut else "")
    oq = "  none"
    if open_question(e):
        oq = ('  asked %s: "%s"\n  Waits on the answer: %s. Do not do or decide that part; work on the rest of the '
              'entry.' % ((e.get("waiting_since") or "")[:16], e["ask"], e.get("blocks") or
                          "not recorded (only what the question itself decides)"))
    return tpl.format(id=e["id"], title=e.get("title"), question=e.get("question"), reason=reason,
                      next=step_text(e, key), n=key, others=others,
                      feeds=(why_of(e, key) or {}).get("feeds") or LEGACY_WHY,
                      branches="\n".join("  if " + b for b in (why_of(e, key) or {}).get("if") or []) or "  none", done_when=e.get("done_when"),
                      quotes=q or "  none", dead_ends=de,
                      evidence=evidence, open_question=oq,
                      design=design_text(last_design(e)), readers=readers_index())


# ---------------------------------------------------------------- owners and hand-offs (agent redesign D1, D2, D5)
# One agent owns an entry in progress and covers all of it (CLAUDE.md; Joaquin, D186). Owner mode is switched on with
# the hooks of switch-over D (owner_context.py registered in .claude/settings.json), so the plan, its check and the
# hooks change in one sitting; before it, plan next lists step agents as it did.
CONTEXT_CLOSE = 300000        # tokens of an owner's context at which plan next says close (Joaquin, 2026-10-31: 500k for the main session, 300k for the others)
OWNER_STATES = ("working", "stopped", "closed", "closing")
HANDOFF_FIELDS = ("state", "decisions", "ruled_out", "running", "files")
DESCRIBE_FIELDS = ("objective", "mechanism", "expected")


def owner_mode():
    if "PLAN_OWNER_MODE" in ENV:
        return ENV["PLAN_OWNER_MODE"] == "1"
    try:
        return "owner_context.py" in open(os.path.join(ROOT, ".claude", "settings.json")).read()
    except OSError:
        return False


def agent_file(agent_id):
    base = ENV.get("PLAN" + "_AGENTS")
    pat = os.path.join(base, "agent-%s.jsonl" % agent_id) if base else \
        os.path.join(S().TRANSCRIPTS, slug() + "*", "*", "subagents", "agent-%s.jsonl" % agent_id)
    fs = glob.glob(pat) if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id or "") else []
    return fs[0] if fs else None


def agent_context(agent_id, path=None):
    """{tokens, at, compactions}: the context of a subagent at its last model call (input + cache read + cache
    creation tokens of its last usage record) and the times of the compaction boundaries in its transcript; None
    with no transcript. Only subagent transcripts are read: the main session is never an owner."""
    f = path or agent_file(agent_id)
    if not f:
        return None
    tokens, at, comp = None, None, []
    for line in open(f, errors="replace"):
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if not isinstance(m, dict):
            continue
        if m.get("type") == "system" and m.get("subtype") == "compact_boundary":
            comp.append(m.get("timestamp"))
        u = (m.get("message") or {}).get("usage") if m.get("type") == "assistant" else None
        if isinstance(u, dict):
            tokens = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                       "cache_creation_input_tokens"))
            at = m.get("timestamp")
    return {"tokens": tokens, "at": at, "compactions": comp}


def owner_of(e):
    o = e.get("owner") or {}
    return o if o.get("agent") else None


def owner_state(e, t=None):
    """'working' (writing, not handed back), 'stopped' (handed back, or quiet past STEP_MIN), 'closed' (wrote its
    hand-off, or recorded closed), or None (no owner)."""
    o = owner_of(e)
    if not o:
        return None
    if o.get("state") in ("closed", "closing"):   # closing (set when the close is sent) ends at its hand-off (closed)
        return o["state"]
    a = subagent_activity(o["agent"])
    t = t or now()
    # A state recorded at state_at (plan owner --state, or the Stop check's bookkeeping: a SendMessage that resumed the
    # owner, the notification that it stopped) stands until its transcript writes after it; a recorded 'working'
    # lapses after STEP_MIN with nothing written (2026-10-31: `plan owner --state working` was ignored).
    at = parse(o.get("state_at"))
    if o.get("state") in ("working", "stopped") and at and (a is None or a[0] <= at):
        return o["state"] if o["state"] == "stopped" or (t - at).total_seconds() / 60 <= STEP_MIN else "stopped"
    if a is None:
        return "stopped"
    last, handed = a
    if not handed and (t - last).total_seconds() / 60 <= STEP_MIN:
        return "working"
    # 2026-12-15: an owner sent its events (SendMessage, recorded working at state_at) that answered in plain text and
    # idles on its own mechanical-worker is alive until it calls SubagentHandback or its stop notification is recorded
    # (state 'stopped'); 'resume its owner' refused every stop and the waiter returned at once on its events.
    # shortcut: a sent owner that died with no notification stays working for SENT_WORKING_H, then counts stopped
    if o.get("state") == "working" and at and (t - at).total_seconds() / 3600 <= SENT_WORKING_H \
            and not handed_back_after(o["agent"], at):
        return "working"
    return "stopped"


SENT_WORKING_H = 6


def handed_back_after(agent_id, at):
    """Did the subagent call SubagentHandback after `at`? (its run is over; plain end_turn text is not: Claude Code
    delivers only a SubagentHandback, and an agent with live children idles after such text.) No transcript: True."""
    base = ENV.get("PLAN" + "_AGENTS")
    pat = os.path.join(base, "agent-%s.jsonl" % agent_id) if base else \
        os.path.join(S().TRANSCRIPTS, slug() + "*", "*", "subagents", "agent-%s.jsonl" % agent_id)
    fs = glob.glob(pat) if re.fullmatch(r"[A-Za-z0-9_-]+", agent_id or "") else []
    for f in fs:
        for line in open(f, errors="replace"):
            if '"SubagentHandback"' not in line:
                continue
            try:
                m = json.loads(line)
            except ValueError:
                continue
            ts = parse(m.get("timestamp")) if isinstance(m, dict) else None
            c = (m.get("message") or {}).get("content") if isinstance(m, dict) else None
            if ts and ts > at and isinstance(c, list) and any(
                    isinstance(x, dict) and x.get("type") == "tool_use" and x.get("name") == "SubagentHandback" for x in c):
                return True
        return False
    return True


def events_by_item(strict=False):
    """{item: [(event id, time, line)]} of the open events of the project (`site events`). strict (the stop check):
    a failed read raises, so the check fails closed instead of dropping the events (repo-reviewer, 2026-10-30)."""
    try:
        r = subprocess.run(shlex.split(ENV.get("PLAN_EVENTS_CMD", "site events --project " + PROJECT)),
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise OSError("exit %d: %s" % (r.returncode, (r.stderr or r.stdout)[-200:]))
    except (OSError, subprocess.TimeoutExpired) as x:
        if strict:
            raise RuntimeError("site events failed: %s" % x)
        note("site events could not be read (%s): open events are not counted" % x)
        return {}
    out, year = {}, now().year
    for ln in r.stdout.splitlines():
        w = ln.split()
        if len(w) > 5 and re.fullmatch(r"E\d+", w[0]):
            try:
                ts = dt.datetime.strptime("%d-%s %s" % (year, w[1], w[2]), "%Y-%m-%d %H:%M").astimezone(dt.timezone.utc)
            except ValueError:
                ts = None
            out.setdefault(w[5], []).append((w[0], ts, ln.strip()))
    return out


RUN_ID_RE = r"\b(?:FA|amplitude_dsi)-[a-z0-9]+-[0-9a-f]{8}\b"  # an FA entry also waits on its amplitude_dsi runs (cc_disk, 2026-12-01)


def wait_run_ids(text):
    """The registry runs a plan-wait text names: full ids (FA- or amplitude_dsi-<site>-<8 hex>) and bare 8-hex suffixes that match
    exactly one registry run of the project ("FA-ccin2p3-fd7cf028 231e0e90 ..."). 2026-10-31: step 18's wait named
    six probes as one full id and five bare suffixes; only the full id was read, so the supervisor took the wait as
    closed on that one run and acked the other five clean ends with no event for five hours."""
    text = str(text)
    ids = set(re.findall(RUN_ID_RE, text))
    bare = set(re.findall(r"(?<![-0-9a-zA-Z_])([0-9a-f]{8})(?![-0-9a-zA-Z_])", re.sub(RUN_ID_RE, " ", text)))
    if bare and os.path.exists(RUNS_DB):
        try:
            c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True)
            for h in sorted(bare):
                got = [r[0] for r in c.execute("SELECT id FROM runs WHERE project=? AND id LIKE ?",
                                               (PROJECT, "%s-%%-%s" % (PROJECT, h)))]
                if len(got) == 1:
                    ids.add(got[0])
            c.close()
        except sqlite3.Error:
            pass
    return sorted(ids)


def wait_date(text):
    """The date a wait is on, when it names no run: the text starts with the date (`plan wait N --on 2026-11-17`) or
    puts it after "on or after", "until", "not before" or "the date" ("on or after 2026-11-17T09:00"); the step wakes
    nothing until then. None for a wait on runs, with no date, or with a date that only dates something else
    ("asked 2026-10-31", "applied 2026-10-30": two such waits came due as date waits, 2026-11-10, E4458)."""
    if not text or wait_run_ids(text):
        return None
    m = re.search(r"(?:^\s*|\b(?:on or after|until|not before|the date)\s+)(20\d\d-\d\d-\d\d)(?:[T ](\d\d:\d\d))?",
                  str(text), re.I)
    if not m:
        return None
    return dt.datetime.fromisoformat(m.group(1) + "T" + (m.group(2) or "00:00") + ":00+00:00")


def wait_due(text, t=None):
    """A date wait whose date has come: the step is ready again."""
    d = wait_date(text)
    return bool(d) and d <= (t or now())


def waited_runs_ended(text):
    """True when a plan-wait text names registry run ids (wait_run_ids: full ids and resolved bare suffixes) and every
    one has ended (state read from the run registry); a text without run ids, or an id the registry does not know, is
    not ended."""
    ids = wait_run_ids(text)
    if not ids:
        return False
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True)
        q = "SELECT id, state FROM runs WHERE id IN (%s)" % ",".join("?" * len(ids))
        got = dict(c.execute(q, ids).fetchall())
        c.close()
    except sqlite3.Error:
        return False
    return len(got) == len(set(ids)) and all(v in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY",
                                                    "NODE_FAIL") for v in got.values())


WAIT_TOKEN_RE = re.compile(r"%s|\b[DE]\d+\b|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b|\ba[0-9a-f]{16}\b|\bdetach(?:ed)?\s+\w|\bsteps?\s+\d+|\b20\d\d-\d\d-\d\d(?:\b|T\d)"
                           % RUN_ID_RE)


def wait_checkable(text, d=None):
    """A wait names something a tool can read: a run id, a decision or event id, an agent id, a detached job, a step
    of an entry, a plan entry, a date, or an existing path (guardrails E1: "waits for room on lxplus, until 5
    December" and "waiting on Jean Zay" were free text that nothing re-read)."""
    text = str(text or "")
    if WAIT_TOKEN_RE.search(text):
        return True
    ids = {e["id"] for e in (d or {}).get("entries", [])}
    if any(re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(i), text) for i in ids):
        return True
    return any(os.path.exists(os.path.join(ROOT, w)) for w in re.findall(r"[\w.\-]+/[\w.\-/]+", text))


def wait_over(text, e=None, d=None):
    """Why a wait no longer holds, or '': its runs have ended; or, for a wait recorded with its time (from guardrails on),
    every plan entry it names (not its own) is done. A decision recorded after it that covers an entry it names
    (qn_embedding waited on "preproc_settle's adopted target (D624)" for two days after D706 adopted R) is only a note:
    whether the wait was on that decision is the wait's wording, never read (2026-12-04)."""
    if waited_runs_ended(text):
        return "its runs have ended"
    text = str(text or "")
    others = [x for x in (d or {}).get("entries", []) if not e or x["id"] != e["id"]]
    named = [x for x in others if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(x["id"]), text)]
    at = next((t for k, t in (e.get("step_waits_at") or {}).items()
               if str((e.get("step_waits") or {}).get(k)) == text), None) if e else None   # none before guardrails
    if at and named and all(x.get("status") == "done" for x in named):
        return "%s done" % ", ".join(x["id"] for x in named)
    try:
        why = _decided_after(text, named, at)
    except sqlite3.Error:
        why = ""
    # a later decision on an entry the wait mentions is no certain end of the wait: the text may wait on something else
    # about it (preproc_settle step 29 waited on a reviewer for loop_transfer_uudd's fixes; each new decision on
    # loop_transfer_uudd demanded a resume, 2026-12-04 16:42 and 16:55). A note for plan next, never a resume demand.
    if why:
        n = "%s: a wait may be over (%s): %r; plan unwait it if so" % (e["id"] if e else "?", why, text[:120])
        if n not in NOTES:
            NOTES.append(n)
    return ""


def _decided_after(text, named, at):
    c = db() if named else None
    if not c:
        return ""
    if not at:
        return ""                      # a wait recorded before its time was kept: no decision is known to be newer
    since = parse(at)
    try:
        rows = c.execute("SELECT id, covers, said_at FROM decisions WHERE project=? AND in_force=1 ORDER BY said_at DESC",
                         (PROJECT,)).fetchall()
    except sqlite3.Error:
        return ""
    for did, cov, said in rows:
        hit = [x["id"] for x in named if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(x["id"]), cov or "")]
        if said and parse(said) > since and hit:
            return "%s, recorded after it, decides on %s" % (did, ", ".join(hit))
    return ""


def entry_reason(e, st, msgs, t, d, checks, sweeps):
    """(reason, since) of a running entry's next steps that can move (waits and held steps left out), every one of
    them in one reason (2026-11-09: steps 18, 19 and 21 came back one stop refusal at a time). A date wait (wait_date)
    is left out until its date, then listed."""
    held = blocked_steps(e)
    ready, other = [], None
    for k in step_keys(e):
        w = (e.get("step_waits") or {}).get(k) or (e.get("step_waits") or {}).get(str(k))
        over = w and k not in held and wait_over(w, e, d)
        if over:
            return ("step %s waited on %s: %s (plan unwait it once read)" % (k, w[:120], over), None)
        if w and k not in held and wait_due(w, t):
            ready.append((k, ("step %s waited until %s: the date has come (plan unwait it and take it)" % (
                k, wait_date(w).isoformat()[:16]), None)))
            continue
        if k in held or k in (e.get("step_waits") or {}) or str(k) in (e.get("step_waits") or {}):
            continue
        r = why_moves(e, st, msgs, t, d, checks, sweeps, key=k)
        if r and r[0].startswith("nothing in flight") and not nexts(e) and open_question(e):
            continue                       # no step left (dropped) and a question open: nothing to take, the ask waits
        if r and r[0].startswith("nothing in flight"):
            # per step (2026-11-05): a step with no wait and no hold, nothing of its own in flight, is READY whatever
            # else the entry has live; a stopped owner that wrote after the switch-over date does not make it so
            ready.append((k, r))
        elif r and not other:
            other = r
    if ready:
        ks = ", ".join(str(k) for k, _ in ready)
        return ("ready step%s %s of %s ha%s no one working on %s: %s" % (
            "s" if len(ready) > 1 else "", ks, e["id"], "ve" if len(ready) > 1 else "s",
            "them" if len(ready) > 1 else "it", "; ".join(r[0][:160] for _, r in ready)), ready[0][1][1])
    return other


LAUNCH_WAIT_RE = re.compile(r"new owner|next owner", re.I)


def leave_problems(eid, t=None):
    """What an owner leaving its turn has not covered: every next step of the running entry `eid` that is neither in
    flight, nor under `plan wait` (a date wait included), nor held by an open question, in one list. An owner ends its
    turn only when this is empty (2026-11-09: steps 18, 19 and 21 were left 'ready, no one working' though they waited
    on a reviewer and on a date; the main session's stop was refused once per step)."""
    t = t or now()
    d, st = load()
    e = entry(d, eid)
    if e.get("status") != "running":
        return []
    msgs = messages(oldest_open(d, st))
    checks = item_checks([eid])
    sweeps = site_sweeps(want_of(st, [eid]), all_sites=False)
    held = blocked_steps(e)
    out = []
    for k in [k for k, _ in nexts(e)]:   # not step_keys: its [1] for an entry with no next step flagged an empty step
        w = (e.get("step_waits") or {}).get(str(k)) or (e.get("step_waits") or {}).get(k)
        if w and LAUNCH_WAIT_RE.search(str(w)):
            w = None   # 2026-12-07: "the next owner: hand-off ..." left on a live owner's steps 30/31 passed leave-check for a day
        if k in held:
            continue
        if w and not checked_wait(w, t, e, st):
            # 2026-12-13: kit_twoloop_data's "the 825 redo runs (scratchpad redo825_*.out)" and catalog_case's "site pick
            # allots ccin2p3 (...)" passed here; nothing ever ended them
            out.append("step %s: its wait (%s) names nothing whose end wakes you: name its run ids (a CPU job's too: "
                       "site run --job --item registers one), a date YYYY-MM-DD, a working agent id, a live `detach "
                       "<label>` or a recorded sweep" % (k, str(w)[:80]))
            continue
        if w and not waited_runs_ended(w) and not wait_due(w, t):   # an owner leaves on runs, not on wait_over's reading
            continue
        r = why_moves(e, st, msgs, t, d, checks, sweeps, key=k)
        if r and r[0].startswith("nothing in flight"):
            out.append("step %s: %s" % (k, (dict(nexts(e)).get(k) or "")[:90]))
        elif w:
            out.append("step %s: its wait (%s) is over" % (k, str(w)[:60]))
    # guardrails 2026-12-03: E14396 (a detached driver, rc=1) went unread and was reported as launched
    for _, _, ln in events_by_item().get(eid, []):
        if ln.split()[4:5] == ["FAIL"]:
            out.append("%s: an open failure, not acked: %s; read its log, fix it, `site ack` it with what was done"
                       % (ln.split()[0], " ".join(ln.split()[6:])[:120]))
    return out


def dirty_owned(eid):
    """Uncommitted, not gitignored paths (git status --porcelain) the entry owns: analysis/<id>/ and every path in its
    hand-off `files` (a prefix match, so a directory covers what is under it). A dirty shared checkout blocks every
    other entry's `site sync`."""
    h = (entry(load()[0], eid).get("handoff") or {}).get("files") or ""
    own = ["analysis/%s/" % eid] + [x.rstrip("/") for x in re.findall(r"[\w.\-]+(?:/[\w.\-*]+)+/?", str(h))]
    r = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "-uall"], capture_output=True, text=True)
    paths = [l[3:].split(" -> ")[-1].strip('"') for l in r.stdout.splitlines()]
    return [p for p in paths if any(p == o or p.startswith(o.rstrip("/") + "/") for o in own)]


def cmd_leave_check(a):
    bad = leave_problems(a.id)
    dirty = dirty_owned(a.id)
    if dirty:
        sys.exit("plan: %s: uncommitted files of this entry block every other entry's `site sync`:\n  %s"
                 % (a.id, "\n  ".join("%s: commit it by name (git commit -m ... -- %s) or restore it" % (p, p)
                                      for p in dirty)))
    if bad:
        sys.exit("plan: %s: before ending your turn, put each of these in flight, under `plan wait %s <step> --on "
                 "<run ids | a date YYYY-MM-DD | what it waits on>`, or drop it (plan drop-next):\n  %s"
                 % (a.id, a.id, "\n  ".join(bad)))
    print("plan: %s: every next step is in flight, waited on or held" % a.id)


def free_nexts(e):
    """Next steps with no step_waits entry, or whose wait text names the launch of an owner; a step the open question
    holds (blocks_steps) waits on the user and is not one."""
    w = e.get("step_waits") or {}
    held = blocked_steps(e)
    return [(k, v) for k, v in nexts(e) if k not in held and (not (w.get(k) or w.get(str(k)))
            or LAUNCH_WAIT_RE.search(str(w.get(k) or w.get(str(k)))))]


def live_detached(entry, prefix="ack_"):
    """Labels of live detached jobs (tools/detach.py) of `entry` whose label starts with `prefix`: read from /proc,
    the wrapper's argv is `detach <log> <label> <entry> ...`; a pid that is gone is not listed."""
    out = []
    for f in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            a = open(f, "rb").read().decode(errors="replace").split("\0")
        except OSError:
            continue
        if "detach" in a[:4] and a[0] == "bash":
            i = a.index("detach")
            if len(a) > i + 3 and a[i + 3] == entry and a[i + 2].startswith(prefix):
                out.append(a[i + 2])
    return out


def owner_actions(d, st, t=None, msgs=None, events=None):
    """[(entry, action, agent, reason)] per running entry, one action at most: 'resume' (an open event of its work,
    or a reason to move, with its owner stopped), 'launch' (something to do and no live owner: a fresh owner from the
    hand-off), 'close' (the owner's context at CONTEXT_CLOSE or more), or 'review' (a design left without a verdict).
    A working owner has nothing listed (a note). The per-step and per-run listing of step agents is gone."""
    t = t or now()
    msgs = messages(oldest_open(d, st)) if msgs is None else msgs
    running = [e["id"] for e in d["entries"] if e.get("status") == "running"]
    checks = item_checks(running)
    sweeps = site_sweeps(want_of(st, running), all_sites=False)
    events = events_by_item() if events is None else events
    out = []
    for e in d["entries"]:
        if e.get("status") != "running":
            continue
        o, os_ = owner_of(e), owner_state(e, t)
        if design_pending(e) and (t - parse(last_design(e)["at"])).total_seconds() / 60 > REVIEW_FALLBACK_MIN \
                and os_ != "working":
            launched, why = review_launched(st, e, t)
            if not launched:
                out.append((e, "review", None, "the design recorded %s has no verdict%s; launch the design reviewer" % (
                    (last_design(e).get("at") or "")[:16], why)))
                continue
        evs = events.get(e["id"]) or []
        if os_ in ("working", "stopped"):
            c = agent_context(o["agent"]) or {}
            if (c.get("tokens") or 0) >= CONTEXT_CLOSE:
                out.append((e, "close", o["agent"], "its context is %d tokens (close at %d): ask it to write its "
                            "hand-off (plan handoff %s ...) and end" % (c["tokens"], CONTEXT_CLOSE, e["id"])))
                continue
        if os_ == "working":
            note("%s: its owner %s is working%s" % (e["id"], o["agent"], " (open events %s are its to ack)" % ", ".join(
                x[0] for x in evs) if evs else ""))
            continue
        a = subagent_activity(o["agent"]) if os_ == "stopped" else None
        last = a[0] if a else None
        if os_ == "stopped" and evs:
            # 2026-12-09: late events of a quota wave refused every stop while a detached ack_ loop of the entry acked them
            # (an owner resumed or writing within STEP_MIN is already 'working', above)
            if live_detached(e["id"]):
                note("%s: a live detached ack_ job %s acks its open events %s" % (
                    e["id"], ", ".join(live_detached(e["id"])), ", ".join(x[0] for x in evs)))
                continue
        r = entry_reason(e, st, msgs, t, d, checks, sweeps)
        ld = last_design(e)
        if not r and not open_question(e) and not e.get("step_waits") and ld and ld.get("fix_at") and not ld.get("passed_at") and not ld.get("withdrawn_at") and \
                not any(live(x[1]) for x in runs_of(e, st)):
            # 2026-11-29: critical_batch sat 4 h on a FIX verdict, owner stopped, nothing in flight, no RESUME listed
            r = ("latest design has a FIX verdict and no revision in flight", None)
        if os_ == "stopped":
            if not evs and not r and any(LAUNCH_WAIT_RE.search(str(v)) for k, v in (e.get("step_waits") or {}).items()
                                         if int(k) in dict(nexts(e))):
                r = ("next steps wait on 'the next owner' but the owner %s is stopped, not closed" % o["agent"], None)
            if not evs and not r:
                note("%s: its owner %s is stopped while its work is in flight" % (e["id"], o["agent"]))
            if evs:
                out.append((e, "resume", o["agent"], "open events %s: %sSendMessage to %s carrying them" % (
                    ", ".join(x[2] for x in evs[:5]) + (" and %d more" % (len(evs) - 5) if len(evs) > 5 else ""),
                    lab_route(e, evs), o["agent"])))
            elif r and (r[0].startswith("ready step") or not (last and r[1] and r[1] <= last)):
                out.append((e, "resume", o["agent"], r[0]))
            continue
        if os_ == "closed":
            # 2026-12-04: kit_benchmark's owner was marked closed while still writing its hand-off; a fresh owner from
            # the stale hand-off would be a second owner
            a, hw, ca = subagent_activity(o["agent"]), parse((e.get("handoff") or {}).get("written")), parse(o.get("state_at"))
            if a and not a[1] and (t - a[0]).total_seconds() / 60 <= 15 and ca and (not hw or hw < ca):
                note("%s: owner %s is closing: hand-off not yet written" % (e["id"], o["agent"]))
                continue
        if evs or r:
            src = "the hand-off of %s" % (e.get("handoff") or {}).get("written", "")[:16] if e.get("handoff") else \
                "the entry (no hand-off yet)"
            if os_ == "closing":
                src += " plus the closing owner %s's newest finding" % o["agent"]
            out.append((e, "launch", o["agent"] if os_ == "closing" else None, "%s; a fresh owner from %s: plan brief %s, then plan owner %s --agent <id>"
                        % ("open events " + ", ".join(x[0] for x in evs) if evs else r[0], src, e["id"], e["id"])))
        elif free_nexts(e):
            # 2026-11-30: hp_defaults, owner closed with next steps, no launch listed for 7 h (no event, no reason)
            h = (e.get("handoff") or {}).get("written", "")[:16] or "the entry (no hand-off yet)"
            if os_ == "closing":
                h += " plus the closing owner %s's newest finding" % o["agent"]
            out.append((e, "launch", None, "its owner closed and %d next steps wait; a fresh owner from the hand-off "
                        "of %s: plan brief %s, then plan owner %s --agent <id>" % (len(free_nexts(e)), h, e["id"], e["id"])))
    return out


def lab_route(e, evs):
    """D541: a RUN event's log is read first by DeepSeek and checked by a mechanical-worker; the step to launch, or ''
    when no event is a RUN."""
    runs = [(x[0], (re.findall(RUN_ID_RE, x[2]) or ["<run>"])[0]) for x in evs if len(x[2].split()) > 4
            and x[2].split()[4] == "RUN"]
    if not runs:
        return ""
    return ("first a mechanical-worker (plan brief %s --mechanical \"Lab route: %s; check each reading against its "
            "log; hand back the checked readings, do not ack\"), then " % (e["id"], "; ".join(
                "python3 tools/labllm.py triage %s --event %s" % (r, i) for i, r in runs)))


def owner_brief(e, add=None):
    """The owner's brief: plan/step_prompt.txt filled with the entry; the main session's addition goes in the
    narrowing slot, before the rules block, which it never overrides (brief_guard.py)."""
    tpl = open(os.path.join(HERE, "plan", "retired", "step_prompt.txt")).read()
    dl = e.get("dead_ends") or []
    de = "\n".join("  %s: %s" % (x["tried"], x["why"]) for x in dl[-PROMPT_TAIL:]) or "  none"
    if len(dl) > PROMPT_TAIL:
        de = "  (%d earlier dead ends: plan show %s)\n" % (len(dl) - PROMPT_TAIL, e["id"]) + de
    ev = dict(e.get("evidence") or {})
    for k in ("runs", "paths"):
        ev[k] = (ev.get(k) or [])[-PROMPT_TAIL:]
    h = e.get("handoff") or {}
    ho = "\n".join("  %s: %s" % (k, h.get(k)) for k in HANDOFF_FIELDS + ("written",) if h.get(k)) or "  none (first owner)"
    oq = "  none"
    if open_question(e):
        oq = '  asked %s: "%s"; waits on it: %s' % ((e.get("waiting_since") or "")[:16], e["ask"], e.get("blocks") or
                                                     "only what the question decides")
        if e.get("ask_prior"):
            oq += "\n  sent with it (his decisions and earlier results): " + e["ask_prior"]
        oq = ("WAITING ON JOAQUIN, do not do:\n  question: %s\n  blocks: %s\n" % (
            e["ask"], e.get("holds_all") and "the whole entry (%s)" % e["holds_all"] or e.get("blocks") or
            "only what the question decides")) + oq
    setup = setup_text(e) or ("SETUP OF THIS ENTRY: none recorded. Before any other work, write it from the launch "
                              "configs and the code paths they switch on (plan setup %s --line ... --src path:line), "
                              "then have one fresh agent check it (plan setup %s --checked-by <its id>).\n\n"
                              % (e["id"], e["id"]))
    return intent_block(e) + setup + tpl.format(id=e["id"], title=e.get("title"), question=e.get("question"),
                      objective=e.get("objective") or e.get("question"), mechanism=e.get("mechanism") or "not recorded",
                      expected=e.get("expected") or "not recorded",
                      steps="\n".join("  %d: %s" % (k, x) for k, x in nexts(e)) or "  none",
                      done_when=e.get("done_when"), quotes=entry_quotes(e) or "  none", handoff=ho,
                      evidence=json.dumps(ev), dead_ends=de, open_question=oq,
                      findings="\n".join("  %s: %s" % (x.get("at", "")[:16], x.get("text")) for x in
                                         (e.get("findings") or [])[-PROMPT_TAIL:]) or "  none",
                      design=design_text(last_design(e)), readers=readers_index(),
                      narrowing=(add or "").strip() or "none")


def cmd_owner(a):
    """Record the entry's owner (a real subagent), its state, or its context."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        o = owner_of(e)
        if a.agent and (not o or o["agent"] != a.agent):
            if e.get("status") != "running":
                sys.exit("plan: %s is %s; only a running entry gets an owner" % (a.id, e.get("status")))
            r = subagent(a.agent)
            if r is None:
                sys.exit("plan: no subagent %s in this project's transcripts" % a.agent)
            # two owners launched together: one took the other's id from the newest transcript (2026-11-25)
            k = re.search(r"plan\.py owner (\S+) --agent", r[1] or "")
            if k and k.group(1) != a.id:
                sys.exit("plan: subagent %s was launched to own %s, not %s: give this agent's own id (its transcript's "
                         "first prompt names its entry)" % (a.agent, k.group(1), a.id))
            if o and owner_state(e) == "working":
                sys.exit("plan: %s's owner %s is working; one agent per piece of work: resume it (SendMessage), or "
                         "close it with its hand-off first" % (a.id, o["agent"]))
            if o and owner_state(e) != "closed":
                print("plan: note: the previous owner %s left no hand-off; the new one starts from the entry" % o["agent"])
            e["owner"] = {"agent": a.agent, "state": "working", "since": now().isoformat(),
                          "state_at": now().isoformat()}
            print("plan: %s is owned by %s" % (a.id, a.agent))
        elif not o:
            sys.exit("plan: %s has no owner: plan owner %s --agent <id>" % (a.id, a.id))
        o = e["owner"]
        if a.state:
            o["state"], o["state_at"] = a.state, now().isoformat()
        if a.context is not None:
            o["context"], o["context_at"] = a.context, now().isoformat()
        print("plan: %s owner %s, %s%s" % (a.id, o["agent"], o["state"],
                                          ", context %s" % o["context"] if o.get("context") else ""))


# a submission the hand-off says comes next with nothing before it (2026-12-03 23:37: loop_transfer_uudd's owner closed
# with "NEXT: site pick ..., then submit the 30 seed 43/44 reruns", args committed at cafc4202f, nothing sent; Joaquin:
# "What do you mean there are 30 jobs you haven't even sent yet?"). A sentence that conditions it (on PASS, once, after,
# waits, his go, review, design) is no ready submission.
READY_SUBMIT = re.compile(r"\b(?:submit|send|launch|resubmit)\s+[^.;:()]{0,60}?\b(?:runs?|reruns?|jobs?|searches|trials?|"
                          r"smokes?|pretrainings?|evals?|batch(?:es)?)\b", re.I)
READY_COND = re.compile(r"\b(?:on (?:a )?PASS|once|when|after|if|until|unless|waits?|waiting|held|blocked|asked|needs? "
                        r"(?:Joaquin|his)|his go|go from|approval|review|reviewer|design|submitted|sent|launched|"
                        r"running|in flight)\b", re.I)


def ready_unsent(text):
    """The sentences of a hand-off's state that name a submission ready to go now (nothing conditions it)."""
    out = []
    for sen in re.split(r"(?<=\.)\s+(?=[A-Z(])|\bNEXT:\s*|\n+", text or ""):
        m = READY_SUBMIT.search(sen)
        if m and not READY_COND.search(sen[:m.start()]):
            out.append(sen.strip())
    return out


# D778 (b), audit 2026-12-04: a hand-off held conclusions with no evidence and each new owner took them as fact ("catalogue
# held in RAM, 128G" inherited and never read against data.memmap). A claim's evidence: a file:line (an extensionless
# script by its path, ~/.local/bin/site:3355), a `command`, a
# commit hash, a run id, or an explicit "not checked".
EVIDENCE_RE = re.compile(r"(?<![\w:./~-])(?:[\w./~-]+\.\w+|[\w.~-]*/[\w./~-]+):\d+|`[^`]{3,}`|\bFA-[a-z0-9]+-[0-9a-f]{8}\b|"
                         r"(?<![\w-])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}(?![\w-])|@[0-9a-f]{7,40}\b|\bnot checked\b", re.I)


def uncited(text):
    """The claims (sentences, lines) of a hand-off's state that carry no evidence; fragments under three words are
    headings, and a sentence opening with NEXT, Then or After is a plan, not a claim."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if len(p.split()) >= 3 and not EVIDENCE_RE.search(p)
            and not re.match(r"\s*(?:NEXT\b|Next:|Then\b|After\b)", p)]


def cmd_handoff(a):
    """The owner's hand-off: what the next owner needs, written before it closes (near CONTEXT_CLOSE)."""
    if not (a.state or "").strip() or not (a.running or "").strip():
        sys.exit("plan: a hand-off needs --state (where the work stands) and --running (what is in flight, or 'none')")
    ready = ready_unsent(a.state)
    if ready and not (a.unsent or "").strip():
        sys.exit("plan: the hand-off leaves a submission ready and unsent: %s\nSubmit it now and record the runs (plan "
                 "run), then write the hand-off with them under --running; or, when something outside the turn holds "
                 "it, say what with --unsent \"<what holds it>\"" % "; ".join(x[:200] for x in ready))
    bare = uncited(a.state)
    if bare:
        sys.exit("plan: each claim of --state carries its evidence (D778 (b): the next owner takes the hand-off as fact): "
                 "a file:line, a `command` whose output shows it, a commit or a run id, or the words 'not checked'. "
                 "Without one:\n" + "\n".join("  - " + x[:200] for x in bare))
    d0, st0 = load()
    left = owner_unmapped(entry(d0, a.id), d0, st0)
    if left:
        sys.exit("plan: Joaquin's words relayed to this owner sit on no step, answer or ask; " + HEARD_HOW + ":\n" +
                 "\n".join('  %s "%s"' % (m, re.sub(r"\s+", " ", t)[:300]) for m, t in left))
    with transaction() as (d, st):
        e = entry(d, a.id)
        e["handoff"] = {k: kit_public(a.id, k, v) for k, v in (("state", a.state), ("decisions", a.decisions), ("ruled_out", a.ruled_out),
                                          ("running", a.running), ("files", a.files), ("unsent", a.unsent)) if v}
        e["handoff"]["written"] = now().isoformat()
        if owner_of(e):
            e["owner"]["state"] = "closed"
    print("plan: hand-off of %s written; its owner is closed, the next owner starts from it" % a.id)


# a finding that answers a message of Joaquin's: its opening cites him with a date or his quoted words (2026-12-03: why slim is
# slower, a preproc_settle finding at 13:51 UTC; at 22:58 he asked "did you do that? what is the verdict?" and the
# main session, with nothing recording what had gone to him, told him wrongly it had never been sent)
ANSWERS_HIM = re.compile(r"(?<!without )\bJoaquin\b[^.;)]{0,40}?(?:20\d\d-\d\d-\d\d|['\"\u2018\u201c])")
RELAY_FROM = "2026-12-03"      # findings before the check existed are history, never listed


_NUM = re.compile(r"(?<![\w.:-])\d+(?:\.\d+)?(?:e-?\d+)?(?![\w:-])")


def _num_tokens(t):
    """The distinctive numbers of a text (a decimal or 3+ digits), dates and clock times left out."""
    t = re.sub(r"20\d\d-\d\d-\d\d(?:T[\d:]+)?|~?\b\d\d?:\d\d\b", " ", t or "")
    return {x for x in _NUM.findall(t) if "." in x or len(x) >= 3}


def carried_by(f, msgs):
    """The minute of the first message to Joaquin after finding f that may carry it, else None: it shares at least 3 of
    the finding's new numbers (distinctive numbers not already in a message to him before the finding), and half of them
    up to 5 (2026-12-04 replay: preproc_settle 11:44, 16 of 22, sent 11:53; 22:41, 5 of 27, 22:43; loop_transfer_uudd
    10:16, 6 of 51, 12:51). A suggestion only, never a settlement: plan sent --in confirms it (repo-reviewer 2026-12-04:
    a status message restating an earlier result's numbers settled a later finding that repeated them)."""
    at, tk = parse(f.get("at")), _num_tokens(f.get("text"))
    if not at:
        return None
    to_him = [(ts, t) for ts, role, t in msgs if role == "assistant" and t.lstrip().startswith("Joaquin")]
    for ts, t in to_him:
        if ts <= at:
            tk -= _num_tokens(t)
    if len(tk) < 3:
        return None
    for ts, t in to_him:
        if ts > at and len(tk & _num_tokens(t)) >= max(3, min(5, (len(tk) + 1) // 2)):
            return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M")
    return None


def unsent_findings(d):
    """[(entry, finding)] of running entries: findings answering Joaquin neither sent (plan sent --in <the minute of the
    message to him that carried it>) nor deferred with a reason (plan sent --deferred), and figures drawn for a step
    quoting him (see unsent_figures), listed as pseudo-findings {"at", "text", "fig"}."""
    return [(e, f) for e in d["entries"] if e.get("status") in ("running", "waiting")
            for f in e.get("findings") or [] if (f.get("at") or "") >= RELAY_FROM and not f.get("sent")
            and not f.get("deferred") and ANSWERS_HIM.search((f.get("text") or "")[:200])   # its subject, not a passing mention
            ] + unsent_figures(d)


OWED_DATE = re.compile(r"\bJoaquin\b[^.;)]{0,40}?(20\d\d-\d\d-\d\d(?:T\d\d:\d\d)?)")


def owed_requests(d, st, at=None):
    """[(entry, step, his words, request minute, hours, waits on)]: a step of a running entry that answers a request of
    his (mapped to it by plan heard --step, or his words quoted in it) with nothing sent to him on that entry since the
    request: no finding marked sent (plan sent --in) and no figure under a path the step names in .claude/.sent_figs
    at or after its minute (2026-12-15: fg_preproc step 5's fine-tune comparison, asked 2026-12-14T17:34, went silent for
    hours behind ROUTINE hand-backs)."""
    at = at or now()
    heard = st.get("_heard") or {}
    figs = []
    try:
        figs = [l.split() for l in open(os.path.join(ROOT, ".claude", ".sent_figs")) if len(l.split()) > 2]
    except OSError:
        pass
    out = []
    for e in d["entries"]:
        if e.get("status") not in ("running", "waiting"):
            continue
        sent = [f["sent"] for f in e.get("findings") or [] if f.get("sent")]
        for k, text in nexts(e):
            # a figure answers the step only under a path the step names (a ZZZ figure sent 2026-12-14T18:33 on
            # fg_preproc answered another request, not step 5's)
            names = [os.path.join(ROOT, c) for c in re.findall(r"[\w.\-]+(?:/[\w.\-]+)+", text)]
            fig_ts = [float(r[2]) for r in figs if r[2].replace(".", "").isdigit()
                      and any(r[-1] == n or r[-1].startswith(n.rstrip("/") + "/") for n in names)]
            reqs = [(m, None) for m, h in heard.items() if h.get("how") == "step" and h.get("entry") == e["id"]
                    and str(h.get("step")) == str(k)]
            if ANSWERS_HIM.search(text):
                reqs += [(m, q) for q, m in his_quotes(text)] or \
                        [(m if "T" in m else m + "T00:00", None) for m in OWED_DATE.findall(text)[:1]]
            if not reqs:
                continue
            m, q = min(reqs, key=lambda r: r[0])
            t0 = parse(m + ":00+00:00")
            if any(s >= m for s in sent) or any(ts >= t0.timestamp() for ts in fig_ts):
                continue
            waits = (e.get("step_waits") or {}).get(str(k)) or (e.get("step_waits") or {}).get(k) or "nothing recorded"
            out.append((e["id"], k, q or re.sub(r"\s+", " ", text)[:160], m, (at - t0).total_seconds() / 3600, waits))
    return out


def owed_lines(d, st, at=None):
    return ["OWED %s step %s: '%s' (%s), nothing sent for %.0f h, waits on %s" % r for r in owed_requests(d, st, at)]


def _fig_records():
    """The sha1s in the sent record and the deferred record (first column of each)."""
    out = set()
    for n in (".sent_figs", ".skipped_figs"):
        try:
            out |= {l.split()[0] for l in open(os.path.join(ROOT, ".claude", n)) if l.split()}
        except OSError:
            pass
    return out


def unsent_figures(d):
    """[(entry, {"at", "text", "fig"})]: a <base>.png with a <base>.legend.txt (ps.save) newer than the recorded start of a
    step whose text quotes Joaquin, under a folder the entry's evidence or that step's text names, whose sha1 is in neither
    .claude/.sent_figs nor .claude/.skipped_figs (plan sent <entry> --fig <png> --deferred "<why>" writes the latter)."""
    import hashlib
    _, st = load()
    done, out = None, []
    for e in d["entries"]:
        if e.get("status") not in ("running", "waiting"):
            continue
        for k, text in nexts(e):
            at = min([parse(x["at"]) for x in (st.get(e["id"]) or {}).get("steps") or [] if x.get("next") == k and x.get("at")],
                     default=None)
            if not at or at.isoformat() < RELAY_FROM or not ANSWERS_HIM.search(text):
                continue
            cands = list((e.get("evidence") or {}).get("paths") or []) + re.findall(r"[\w.\-]+(?:/[\w.\-]+)+", text)
            dirs = set()
            for c in cands:
                p = os.path.join(ROOT, c)
                if os.path.exists(p):
                    dirs.add(p if os.path.isdir(p) else os.path.dirname(p))
            for dr in sorted(dirs):
                for png in sorted(glob.glob(os.path.join(dr, "**", "*.png"), recursive=True)):
                    if not os.path.exists(png[:-4] + ".legend.txt") or os.path.getmtime(png) <= at.timestamp():
                        continue
                    done = _fig_records() if done is None else done
                    if hashlib.sha1(open(png, "rb").read()).hexdigest() not in done:
                        out.append((e, {"at": dt.datetime.fromtimestamp(os.path.getmtime(png), dt.timezone.utc).isoformat(),
                                        "fig": png, "text": "FIGURE drawn for step %d (quotes Joaquin) never sent or "
                                        "deferred: %s" % (k, png)}))
    return out


def cmd_sent(a):
    """The finding recorded at --at went to Joaquin in the main session's message of --in (its minute, checked to be
    a message to him after the finding), or is deferred with a reason (--deferred): plan next and the Stop gate stop
    listing it."""
    if getattr(a, "fig", None):          # a figure deferred with a reason: the record the send check also reads
        if not a.deferred or len(a.deferred.strip()) < 8:
            sys.exit("plan: --fig is settled by --deferred \"<why it does not go to Joaquin>\" (sending it records it)")
        import hashlib
        from urllib.parse import quote
        fp = os.path.abspath(a.fig)
        with open(os.path.join(ROOT, ".claude", ".skipped_figs"), "a") as f:
            f.write("%s %s %d %s %s\n" % (hashlib.sha1(open(fp, "rb").read()).hexdigest(), os.path.basename(fp),
                                           time.time(), quote(a.deferred), quote(fp)))
        return print("plan: figure %s deferred" % fp)
    if not a.at:
        sys.exit("plan: --at <the finding's time> (or --fig <png> with --deferred)")
    if bool(a.into) == bool(a.deferred):
        sys.exit("plan: give --in <minute of the message to Joaquin that carried it> or --deferred \"<why it does not go "
                 "to him>\"")
    if a.deferred and len(a.deferred.strip()) < 8:
        sys.exit("plan: --deferred says why it does not go to Joaquin")
    with transaction() as (d, st):
        fs = [f for f in entry(d, a.id).get("findings") or [] if (f.get("at") or "").startswith(a.at)]
        if not fs:
            sys.exit("plan: %s has no finding at %s (plan show %s lists them with their minute)" % (a.id, a.at, a.id))
        if a.into:
            ok = [ts for ts, role, t in messages(parse(fs[0]["at"])) if role == "assistant"
                  and ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M") == a.into and t.lstrip().startswith("Joaquin")]
            if not ok:
                sys.exit("plan: no message to Joaquin at %s after the finding of %s (UTC minute, as the transcript has it)"
                         % (a.into, a.at))
        for f in fs:
            if a.into:
                f["sent"] = a.into
            else:
                f["deferred"] = {"why": a.deferred, "at": now().isoformat()}
    print("plan: %d finding(s) of %s marked %s" % (len(fs), a.id, "sent to Joaquin at " + a.into if a.into else "deferred"))


def cmd_finding(a):
    """A finding about the work itself (a compaction inside an owner's turn: the brief or scope was too large)."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        x = {"at": now().isoformat(), "text": kit_public(a.id, "finding", a.text)}
        if any(f.get("text") == x["text"] for f in e.get("findings") or []):
            print("plan: note: already recorded")
            return
        e.setdefault("findings", []).append(x)
    print("plan: finding recorded on %s" % a.id)


def cmd_describe(a):
    """The entry's objective, the mechanism it tests and the expected outcome."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        for k in DESCRIBE_FIELDS:
            if getattr(a, k):
                e[k] = getattr(a, k)
    print("plan: %s described" % a.id)


def intent_block(e):
    """Joaquin's intent and corrections on the entry, in his words, first in every brief (D534): what he wants from it,
    what he corrected, the reference files he gave and the outputs he rejected."""
    xs = e.get("intent") or []
    if not xs:
        return ""
    lines = ["JOAQUIN'S INTENT AND CORRECTIONS ON THIS ENTRY (his words; they bind every step, brief and message below):"]
    for x in xs:
        lines.append('  "%s" (%s)' % (x["text"], (x.get("said_at") or "")[:16]))
        if x.get("ref"):
            lines.append("    reference he gave: %s (open it before drawing or designing; redraw in its layout)" % x["ref"])
        if x.get("rejects"):
            lines.append("    rejected by it, never used or sent again: %s" % x["rejects"])
    return "\n".join(lines) + "\n\n"


def cmd_intent(a):
    """Record Joaquin's words on the entry (a request, a correction, a reference he gave): verified as typed by him,
    rendered first in every brief and hand-off of the entry."""
    said = typed_at(a.quote)
    if not said:
        sys.exit("plan: Joaquin never typed these words (searched his messages); quote him exactly")
    for f in (a.ref, a.rejects):
        if f and not os.path.exists(f):
            sys.exit("plan: no file %s" % f)
    sys.path.insert(0, os.path.join(HERE, ".claude", "hooks"))
    from send_check import repo_rel           # the key send_check compares producers by
    a.rejects = a.rejects and repo_rel(a.rejects)
    a.ref = a.ref and repo_rel(a.ref)
    with transaction() as (d, st):
        e = entry(d, a.id)
        if any(x["text"] == a.quote for x in e.get("intent") or []):
            print("plan: note: already recorded")
            return
        e.setdefault("intent", []).append({k: v for k, v in (
            ("text", a.quote), ("said_at", said[-1].isoformat()), ("ref", a.ref), ("rejects", a.rejects),
            ("at", now().isoformat())) if v})
    print("plan: Joaquin's words recorded on %s; every brief of it now starts with them" % a.id)


# ---------------------------------------------------------------- the entry's setup record (D778 (a))
# Audit 2026-12-04: owners started from conclusions, never from how their runs are set up ("no search uses the sign
# head" while all 150 search configs set training.sign_head; "the checkpoint is wherever sigma collapses" while
# config/default.yaml keeps only the best and final models). Each line of the record cites the file:line it was read
# from; a fresh agent checks it once; every brief renders it first, flagging lines whose cited text has changed.
CITE_RE = re.compile(r"^(?P<path>[^\s:]+):(?P<a>\d+)(?:-(?P<b>\d+))?$")


def cited_text(src):
    """(path, the cited lines stripped) of 'path:line[-line]', or exit naming what is wrong. A repo-relative path is read
    in the checkout running plan.py first (a worktree's own copy), then in the main checkout: a record written from a
    worktree whose cited file differs from trunk's is flagged changed when rendered from trunk."""
    m = CITE_RE.match((src or "").strip())
    if not m:
        sys.exit("plan: a setup line's --src is path:line or path:first-last, not %r" % src)
    p = os.path.expanduser(m.group("path"))
    full = next((x for x in ([p] if os.path.isabs(p) else [os.path.join(HERE, p), os.path.join(ROOT, p)])
                 if os.path.isfile(x)), None)
    if not full:
        sys.exit("plan: no file %s (a path from the repo root, or absolute)" % m.group("path"))
    a, b = int(m.group("a")), int(m.group("b") or m.group("a"))
    lines = open(full, errors="replace").read().splitlines()
    if not 1 <= a <= b <= len(lines):
        sys.exit("plan: %s has %d lines; %s is outside it" % (m.group("path"), len(lines), src))
    return p, " ".join(l.strip() for l in lines[a - 1:b])


def setup_text(e):
    """The setup record as rendered first in every brief; '' when the entry has none."""
    s = e.get("setup") or {}
    if not s.get("lines"):
        return ""
    out = ["SETUP OF THIS ENTRY (how its runs are set up, each line read from the source it cites; start from it, "
           "amend it only from source with plan setup):"]
    for i, x in enumerate(s["lines"], 1):
        flag = []
        try:
            now_ = cited_text(x["src"])[1]
        except SystemExit:
            now_ = None
        if now_ != x.get("cited"):
            flag.append("CITED LINE CHANGED OR GONE since recorded: re-read it and amend this line")
        if x.get("wrong"):
            flag.append("WRONG per the checker: %s" % x["wrong"])
        elif not x.get("checked_at"):
            flag.append("not yet checked by a fresh agent")
        out.append("  %d. %s [%s]%s" % (i, x["text"], x["src"], "".join(" <%s>" % f for f in flag)))
    if s.get("checked_by"):
        out.append("  (checked by %s at %s)" % (s["checked_by"], s["checked_at"][:16]))
    return "\n".join(out) + "\n\n"


def cmd_setup(a):
    """Add, replace or drop lines of the entry's setup record, or record its check by a fresh agent; with no option,
    print it."""
    if len(a.line or []) != len(a.src or []):
        sys.exit("plan: every --line needs its own --src path:line (the source it was read from)")
    news = [(t.strip(), s.strip()) + cited_text(s) for t, s in zip(a.line or [], a.src or [])]
    if a.replace is not None and len(news) != 1:
        sys.exit("plan: --replace N takes exactly one --line/--src")
    if a.wrong and not a.checked_by:
        sys.exit("plan: --wrong is the checker's verdict; give it with --checked-by <agent id>")
    with transaction() as (d, st):
        e = entry(d, a.id)
        s = e.setdefault("setup", {})
        L = s.setdefault("lines", [])
        t = now().isoformat()
        for k in [int(x) for x in a.drop or []] + ([a.replace] if a.replace is not None else []):
            if not 1 <= k <= len(L):
                sys.exit("plan: %s's setup has lines 1..%d, not %d" % (a.id, len(L), k))
        by = (owner_of(e) or {}).get("agent")
        recs = [dict({"text": x, "src": y, "cited": c, "at": t}, **({"by": by} if by else {})) for x, y, _p, c in news]
        if a.replace is not None:
            L[a.replace - 1] = recs[0]
        else:
            L.extend(recs)
        for k in sorted({int(x) for x in a.drop or []}, reverse=True):
            del L[k - 1]
        if a.checked_by:
            o = owner_of(e)
            if (o and o.get("agent") == a.checked_by) or any(x.get("by") == a.checked_by for x in L):
                sys.exit("plan: the check is a fresh agent's, not the owner's or an agent that wrote lines of the record")
            if subagent(a.checked_by) is None:
                sys.exit("plan: no subagent %s in this project's transcripts" % a.checked_by)
            wrong = {}
            for w in a.wrong or []:
                m = re.fullmatch(r"\s*(\d+)\s*:\s*(\S.*)", w, re.S)
                if not m or not 1 <= int(m.group(1)) <= len(L):
                    sys.exit("plan: --wrong is 'N: why' with N a line of the record (1..%d), not %r" % (len(L), w))
                wrong[int(m.group(1))] = m.group(2).strip()
            for i, x in enumerate(L, 1):
                x["checked_at"] = t
                x.pop("wrong", None)
                if i in wrong:
                    x["wrong"] = wrong[i]
            s.update(checked_by=a.checked_by, checked_at=t)
    print(setup_text(e) or "plan: %s has no setup record (plan setup %s --line ... --src path:line)" % (a.id, a.id))


MECH_TEMPLATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plan", "retired", "mechanical_prompt.txt")


def render_parts(parts, after, reads):
    """The main session's addition as separate parts (D771 2026-12-04: independent work is never sequenced): each part
    is handed back as its own report; an order between two parts only as --after i:j with --reads <j's output i reads>."""
    if len(after or []) != len(reads or []):
        sys.exit("plan: every --after i:j needs its own --reads \"<the output of part j that part i reads>\"")
    out = ["Parts (all parts without an order below run in parallel, from the start; hand each back as its own report "
           "the moment it is ready):"]
    out += ["Part %d: %s" % (i, t.strip()) for i, t in enumerate(parts, 1)]
    for x, r in zip(after or [], reads or []):
        m = re.fullmatch(r"(\d+):(\d+)", x.strip())
        if not m or not all(1 <= int(g) <= len(parts) for g in m.groups()) or m.group(1) == m.group(2) or not r.strip():
            sys.exit("plan: --after %r: want i:j of two different parts 1..%d, with a --reads" % (x, len(parts)))
        out.append("Order: part %s waits on part %s; reads: %s" % (m.group(1), m.group(2), r.strip()))
    return "\n".join(out)


def cmd_brief(a):
    d, st = load()
    if getattr(a, "part", None):
        if a.add:
            sys.exit("plan: --add is one part; give every part as --part instead")
        a.add = render_parts(a.part, a.after, a.reads)
    elif a.after or a.reads:
        sys.exit("plan: --after/--reads order --part parts; none given")
    e = entry(d, a.id)
    if getattr(a, "mechanical", None):
        # one mechanical step for a mechanical-worker (D213): the short template, its own rules block (brief_guard)
        print(intent_block(e) + open(MECH_TEMPLATE).read().replace("{id}", e["id"]).replace("{step}", a.mechanical.strip()))
        return
    if e.get("status") != "running":
        sys.exit("plan: %s is %s; only a running entry gets an owner" % (a.id, e.get("status")))
    qs = []
    for q in a.quote or []:
        m = said_minute(q)
        if not m:
            sys.exit("plan: Joaquin never typed %r (searched his messages); quote him exactly" % q[:120])
        qs.append((q, m))
    if qs:
        with transaction() as (d, st):
            e = entry(d, a.id)
            have = {x["text"] for x in e.get("brief_quotes") or []}
            e.setdefault("brief_quotes", []).extend({"text": q, "said_at": m, "at": now().isoformat()}
                                                    for q, m in qs if q not in have)
    print(user_words_block(qs) + owner_brief(e, a.add))


USER_WORDS = "THE USER'S WORDS ON THIS TASK (verbatim, checked against his messages; the brief below serves them, never replaces them):"


def user_words_block(qs):
    """Joaquin's words the main session relays with the brief, first (brief_guard checks they are his)."""
    return (USER_WORDS + "\n" + "\n".join('  "%s" (%s)' % (q, m) for q, m in qs) + "\n\n") if qs else ""


# ---------------------------------------------------------------- site writes
def site_call(*args):
    r = subprocess.run(SITE + list(args), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def item_exists(eid):
    c = db()
    return bool(c and c.execute("SELECT 1 FROM items WHERE project=? AND id=?", (PROJECT, eid)).fetchone())


def ensure_item(e, did):
    """The site work item of the same id with the entry's globs, so `site submit --item <id>` and work_gate pass."""
    if item_exists(e["id"]):
        # a done item (its entry was reopened) is reactivated under the decision; an active one stays as it is
        rc, out, err = site_call("item", "set", PROJECT, e["id"], "--decision", did)
        return True, ""
    rc, out, err = site_call("item", "add", PROJECT, e["id"], "--decision", did, "--title", e.get("title") or e["id"],
                             "--scope", e.get("question") or e["id"], "--match", e.get("match") or e["id"] + "*",
                             "--notes", "docs/results.tex")
    return rc == 0, (err or out).strip()[-300:]


def rollback(did, why):
    """Undo a decision this call just recorded, when the rest of the call failed (all or nothing)."""
    c = sqlite3.connect(RUNS_DB)
    c.execute("UPDATE decisions SET in_force=0, note=? WHERE id=? AND project=?", ("rolled back by plan: " + why, did,
                                                                                  PROJECT))
    c.commit()


def covers_name(dd, eid):
    # the ledger records covers as "<id> (<description>)" or "<id>: <description>": match the leading id token
    ids = [(x.split() or [""])[0].split(":")[0].split("(")[0] for x in dd["covers"]]
    return any(x == eid or (any(ch in x for ch in "*?[") and fnmatch.fnmatch(eid, x)) for x in ids)


def trivial_check(cmd, timeout=120):
    """A check that passes in an empty directory with a bare environment does not look at the work."""
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(cmd, shell=True, cwd=tmp, env={"PATH": "/usr/bin:/bin"}, capture_output=True,
                           timeout=timeout)
    return r.returncode == 0


def labels():
    p = os.path.join(ROOT, "docs", "results.tex")
    return set(re.findall(r"\\label\{([^}]+)\}", open(p).read())) if os.path.exists(p) else set()


# ---------------------------------------------------------------- the numbers on trunk, checked as state
# seconds for verify_claims over the new trunk commits inside the Stop hook (below plan_check's 300)
CLAIMS_TIMEOUT = float(ENV.get("PLAN_CLAIMS_TIMEOUT", 240))
CLAIMS_CACHE = os.path.join(os.path.dirname(STATE_FILE), ".claims_cache.json")   # passed paragraphs, by content


def _set_state(key, value):
    """One key of the state file, under the lock, without rewriting plan.yaml."""
    if not os.path.exists(PLAN_FILE):                 # never create plan/ where no plan exists
        return
    with open(PLAN_FILE + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
        st[key] = value
        _write_atomic(STATE_FILE, json.dumps(st, indent=1, sort_keys=True))


def claims_verified():
    """(last verified commit, trunk's head): read only, nothing run (auto_push.sh pushes trunk up to the first)."""
    g = lambda *a: subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True)
    st = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    return st.get("_claims_verified"), g("rev-parse", "-q", "--verify", "trunk^{commit}").stdout.strip()


def claims_problems(limit=True):
    """verify_claims over every trunk commit since the last verified one (_claims_verified in the state file). This
    is the gate on the numbers in docs/results.tex, whatever way a commit reached trunk (hooks skipped, a merge, a
    rebase); the git hooks and git_verify_guard only catch a problem earlier. On a pass the watermark moves to trunk's
    head. With `limit` (the Stop hook) a check that does not finish in the time left blocks as "claims check
    incomplete", never a silent timeout of the hook; `plan claims` runs it with no limit, and paragraphs that passed
    are kept by content hash, so each run builds on the last."""
    if not os.path.exists(PLAN_FILE):
        return []
    g = lambda *a: subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True)
    head = g("rev-parse", "-q", "--verify", "trunk^{commit}").stdout.strip()
    if not head:
        return []
    last = load()[1].get("_claims_verified")
    if last == head:
        return []
    if not last or g("cat-file", "-e", last + "^{commit}").returncode != 0:
        _set_state("_claims_verified", head)          # first run: nothing before the switch-over is re-litigated
        return []
    base = last if g("merge-base", "--is-ancestor", last, head).returncode == 0 else \
        g("merge-base", last, head).stdout.strip()
    left = min(CLAIMS_TIMEOUT, budget()) if limit else None
    incomplete = ["claims check incomplete: verify_claims over trunk %s..%s did not finish in the %d s left; run "
                  "`python3 tools/plan.py claims` (no time limit; passed paragraphs are kept) to finish it"
                  % (base[:8], head[:8], left or 0)]
    if left is not None and left < 5:
        return incomplete
    import signal
    pr = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "verify_claims.py"), "--root", ROOT, "--rev",
                           "%s..%s" % (base, head), "--cache", CLAIMS_CACHE, "--script-timeout", "0"],
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = pr.communicate(timeout=left)
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL)               # the scripts it runs too, not only verify_claims
        pr.communicate()
        return incomplete
    r = subprocess.CompletedProcess(pr.args, pr.returncode, out, err)
    if r.returncode == 0:
        _set_state("_claims_verified", head)
        return []
    return ["numbers committed to docs/results.tex on trunk since %s fail the claims check (fix them in a new commit):"
            % base[:8]] + ["  " + l for l in r.stdout.splitlines() if l.startswith("CLAIM")]


DONE_RECHECK_H = 24           # a done entry's finishing checks are rerun at most this often


def done_problems(d, st, limit=True, only=None):
    """[(entry, why)]: done entries that no longer pass what plan done checked. Cached for DONE_RECHECK_H hours under
    a key of every field the check reads, so any write to the entry reruns it. A regression is a suggestion (plan next
    lists `plan reopen`), never a standing block. With `limit` (the Stop hook) a check that runs out of time is cached
    for the day like a pass and noted once; `plan recheck` runs it with no limit."""
    try:
        cache = json.load(open(CHECK_CACHE))
    except (OSError, ValueError):
        cache = {}
    out, changed = [], False
    for e in d["entries"]:
        if e.get("status") != "done" or (only and e["id"] != only):
            continue
        import hashlib
        runs = sorted(map(list, runs_of(e, st)))
        key = "done:%s:%s" % (e["id"], hashlib.sha256(json.dumps([e, runs], sort_keys=True, default=str).encode())
                              .hexdigest()[:16])
        hit = cache.get(key)
        if limit and hit and (now() - parse(hit["at"])).total_seconds() < 3600 * DONE_RECHECK_H:
            why = hit["why"]
        else:
            try:
                why = done_refusals(e, st, e.get("writeup") or "?", e.get("runs_override"),
                                    timeout=min(30, budget()) if limit else None, record=e.get("record"))
            except subprocess.TimeoutExpired:
                # cached for the day like a pass, noted once: retrying it at every stop only repeats the note
                cache[key], changed = {"at": now().isoformat(), "why": [], "unfinished": True}, True
                NOTES.append("%s: its daily done check did not finish within the stop's time; `python3 tools/plan.py "
                             "recheck %s` runs it with no limit" % (e["id"], e["id"]))
                continue
            cache[key], changed = {"at": now().isoformat(), "why": why}, True
        if why:
            out.append((e, "; ".join(why)))
    if changed and os.path.exists(PLAN_FILE):
        _write_atomic(CHECK_CACHE, json.dumps(cache))
    return out


# ---------------------------------------------------------------- commands
def cmd_recheck(a):
    """The done entries' finishing checks with no time limit (those the Stop's budget could not finish); the result is
    cached, so the next stops read it."""
    d, st = load()
    bad = done_problems(d, st, limit=False, only=a.id)
    for e, why in bad:
        print("REGRESSED %s: %s; plan reopen %s --why ..., or fix it" % (e["id"], why, e["id"]))
    print("plan: %d done entr%s rechecked, %d regressed" % (
        sum(1 for e in d["entries"] if e.get("status") == "done" and (not a.id or e["id"] == a.id)),
        "y" if a.id else "ies", len(bad)))
    return 1 if bad else 0


def cmd_continuous(a):
    """Mark the entry continuous with the user's words that ask for it (2026-10-29: the old continuous-task guard was
    retired in the setup redesign of 2026-10-25 without its rule moving into the plan, so the preprocessing
    exploration, "Keep iterating", was closed as done). A continuous entry never closes without a decision of the
    user's covering '<entry> closed'."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        e["continuous"] = {"quote": a.quote, "at": now().isoformat()}
    print("plan: %s is continuous (%r)" % (a.id, a.quote))


def cmd_kind(a):
    """setup: the entry is about the setup (its record may be CLAUDE.md or a tool, plan done --record); work: the
    default, written up in docs/results.tex."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        if a.kind == "work":
            e.pop("kind", None)
        else:
            e["kind"] = a.kind
    print("plan: %s is %s" % (a.id, a.kind))


def cmd_reopen(a):
    """A done entry back to running (its write-up kept in its history), e.g. when plan next says it regressed."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        if e.get("status") != "done":
            sys.exit("plan: %s is %s, not done" % (a.id, e.get("status")))
        e.setdefault("history", []).append({"at": now().isoformat(), "was": "done", "writeup": e.pop("writeup", None),
                                            "why": a.why})
        e["status"] = "running"
        did = next((i for i in reversed(e.get("decisions", [])) if (x := decision(i)) and x["in_force"]
                    and x["kind"] in ("approve", "scope", "release") and covers_name(x, a.id)), None)
        if did:
            ensure_item(e, did)
    print("plan: %s reopened" % a.id)


def cmd_commit(a):
    """Commit plan/plan.yaml when a write left it uncommitted (an index.lock or a merge in progress)."""
    with transaction(write=False):
        commit_plan()


def cmd_claims(a):
    """The claims check of trunk since the last verified commit, with no time limit (the Stop hook runs it within its
    budget). --verified prints the last verified commit and runs nothing (auto_push.sh)."""
    if a.verified:
        print(claims_verified()[0] or "")
        return 0
    bad = claims_problems(limit=False)
    for l in bad + ["note: " + n for n in NOTES]:
        print(l)
    return 1 if bad else 0

def cmd_where(a):
    print("plan file %s\nstate     %s\nregistry  %s" % (PLAN_FILE, STATE_FILE, RUNS_DB))


def last_owner_activity(e, st):
    """The latest time the entry carries for owner activity: its hand-off written, a finding, a step (None if none)."""
    ts = [parse((e.get("handoff") or {}).get("written"))] + [parse(x.get("at")) for x in e.get("findings") or []]
    ts.append(last_step(st, e["id"]))
    ts = [t for t in ts if t]
    return max(ts) if ts else None


def recent_ended_sweeps(e, st, sweeps=None, hours=24):
    """["sweep SITE:NAME ended (n of m results); read it and take the next step"] for the entry's recorded sweeps that
    ended within `hours` (first seen ended in the site registry; 2026-11-06: a wait cleared while the owner worked
    left the end of ws_grow_k533_zeroshot_hpo8_rerun reported as 'no step has a job'). Only a sweep that ended after
    the entry's last owner activity (last_owner_activity) is listed: one the owner already read is not repeated
    (2026-11-06, E3887 listed two sweeps read hours before)."""
    if not sweeps_of(st, e["id"]):
        return []
    try:
        sw = site_sweeps(want_of(st, [e["id"]]), all_sites=False) if sweeps is None else sweeps
    except Exception:
        return []
    out = []
    seen = last_owner_activity(e, st)
    for x in sweeps_of(st, e["id"]):
        data = sw.get(x["site"])
        f = ((data or {}).get("sweeps") or {}).get(x["name"])
        if not f or f.get("live"):
            continue
        at = parse(data["ended"].get(x["name"]))
        if at and (now() - at).total_seconds() <= hours * 3600 and not (seen and at <= seen):
            out.append("sweep %s:%s ended (%s of %s results); read it and take the next step" % (
                x["site"], x["name"], "?" if f.get("results") is None else f["results"],
                "?" if f.get("scripts") is None else f["scripts"]))
    return out


def _commit_time(sha):
    try:
        return int(subprocess.run(["git", "show", "-s", "--format=%ct", sha], cwd=ROOT, capture_output=True, text=True).stdout)
    except (ValueError, OSError, TypeError):
        return None


def stale_approval(e, at=None):
    """2026-12-08 (D908/D913/D915 kit_twoloop_data, D914 fg_preproc, approved 16:24-19:20 UTC, nothing submitted by 21:40): text
    of the first in-force approve/scope decision of today naming the entry that is over 60 minutes old with no run submitted
    under the item since and no finding, dead end, hand-back event (HANDBACK of the owner or naming the entry) or evidence commit after it, else None."""
    c, at = db(), at or now()
    if c is None:
        return None
    for did, kind, said, covers, quote in c.execute(
            "SELECT id, kind, said_at, covers, quote FROM decisions WHERE project=? AND in_force=1 AND kind IN "
            "('approve','scope') ORDER BY said_at", (PROJECT,)).fetchall():
        t = parse(said)
        mins = int((at - t).total_seconds() // 60) if t else 0
        if not t or t.date() != at.date() or mins <= 60 or not covers_name({"covers": [x.strip() for x in (covers or "").split(",")]}, e["id"]):
            continue
        o = (e.get("owner") or {}).get("agent") or "-"
        if c.execute("SELECT 1 FROM runs WHERE project=? AND item=? AND submitted>? LIMIT 1", (PROJECT, e["id"], t.timestamp())).fetchone() \
                or c.execute("SELECT 1 FROM events WHERE project=? AND kind='HANDBACK' AND ts>? AND (key LIKE ? OR msg LIKE ?) LIMIT 1",
                             (PROJECT, t.timestamp(), "handback:%s:%%" % o, "%" + e["id"] + "%")).fetchone() \
                or (_commit_time((e.get("evidence") or {}).get("commit")) or 0) > t.timestamp() \
                or any(isinstance(f, dict) and parse(f.get("at")) and parse(f["at"]) > t
                       for f in (e.get("findings") or []) + (e.get("dead_ends") or [])):
            continue
        return '%s (%s) "%s" is %d min old with no run submitted under %s and no finding or hand-back since' % (
            did, kind, re.sub(r"\s+", " ", quote or "")[:120], mins, e["id"])
    return None


FREE_WAIT_H = 6               # a wait nothing checks turns STALLED after this long with nothing of the entry running or working
AGENT_ID_RE = re.compile(r"\ba[0-9a-f]{16}\b")


def agent_working(agent_id, t=None):
    a = subagent_activity(agent_id)
    return bool(a and not a[1] and ((t or now()) - a[0]).total_seconds() / 60 <= STEP_MIN)


def waited_runs_live(text):
    """A wait naming a run that is live in the registry (of any item: runs_of reads only the entry's own)."""
    ids, c = wait_run_ids(text), db()
    if not ids or c is None:
        return False
    return any(live(s_) for s_, in c.execute("SELECT state FROM runs WHERE id IN (%s)" % ",".join("?" * len(ids)), ids))


def _names(w, label):
    return re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(label), str(w))


def checked_wait(w, t=None, e=None, st=None):
    """A wait whose end wakes someone: it names a run id (RUN_DONE), a date (wait_date), an agent that is working now,
    or, with its entry `e`, a live detached job of the entry (`detach <label>`: DONE/FAIL at its end) or a sweep
    recorded on it (`plan run --sweep`: the supervisor's sweep RUN_DONE), or a hold of Joaquin's in force (D<n>, kind
    hold: only his word releases it, and his word reaches the main session)."""
    if wait_run_ids(w) or wait_date(w) or any(agent_working(a, t) for a in set(AGENT_ID_RE.findall(str(w)))):
        return True
    if any((dd or {}).get("kind") == "hold" and dd.get("in_force") for dd in map(decision, re.findall(r"\bD\d+\b", str(w)))):
        return True
    if e is None:
        return False
    if any(_names(w, lab) for lab in live_detached(e["id"], prefix="")):
        return True
    return any(_names(w, x["name"]) for x in sweeps_of(st if st is not None else load()[1], e["id"]))


def unchecked_waits(e, live_steps=None, st=None):
    """[(step, text)] of the entry's step waits on live steps that nothing checks (checked_wait false)."""
    keys = {str(k) for k in step_keys(e)} if live_steps is None else live_steps
    held = {str(k) for k in blocked_steps(e)}     # a step its open question holds waits on the user, not on the text
    return [(k, str(w)) for k, w in sorted((e.get("step_waits") or {}).items(), key=lambda kv: str(kv[0]))
            if w and str(k) in keys and str(k) not in held and not checked_wait(w, e=e, st=st)]


def free_wait_quiet(e, st, o, t=None, hours=FREE_WAIT_H, step=None):
    """True when the wait on `step` was recorded over `hours` ago, or at an unknown time. Per wait (2026-12-13): nothing
    else of the entry resets its clock (kit_twoloop_data step 29's 4-day-old wait was hidden by step 32's wait, an
    owner write and a detach of that afternoon). With no step: the entry's last sign of life (any wait recorded, its
    owner's last transcript write, a run of it submitted or ended)."""
    t = t or now()
    at = e.get("step_waits_at") or {}
    signs = [parse(x) for k, x in at.items() if step is None or str(k) == str(step)]
    a = subagent_activity(o["agent"]) if o and step is None else None
    signs.append(a[0] if a else None)
    c = db() if step is None else None
    if c is not None:
        signs += [parse(x) for x, in c.execute("SELECT max(coalesce(finished, submitted)) FROM runs WHERE project=? AND "
                                               "item=?", (PROJECT, e["id"]))]
    signs = [x for x in signs if x]
    return not signs or (t - max(signs)).total_seconds() > hours * 3600


def entry_status(d, st, events=None):
    """[(entry id, 'MOVING'|'WAITING'|'WAITING ON YOU'|'STALLED', text)] for each running or waiting_user entry, in exactly one
    state, from live sources only: the run registry (job states), the owner's transcript, the entry's open ask and the
    open events. Never from a step's free-text note (a step_waits text is read only for the run ids it names)."""
    events = events_by_item() if events is None else events
    out = []
    for e in d["entries"]:
        if e.get("status") not in ("running", "waiting_user"):
            continue
        eid = e["id"]
        if e.get("status") == "waiting_user" or (open_question(e) and {k for k, _ in nexts(e)} <= blocked_steps(e)):  # step_keys() is [1] with no step
            out.append((eid, "WAITING ON YOU", 'asked: "%s"' % (e.get("ask") or "").strip()))
            continue
        jobs = {}
        for rid, state, _f in runs_of(e, st):
            if live(state):
                key = (state.split()[0], rid.split("-")[1] if rid.count("-") > 1 else "?")
                jobs[key] = jobs.get(key, 0) + 1
        o, os_ = owner_of(e), owner_state(e)
        parts = ["%d %s on %s" % (n, s_, site) for (s_, site), n in sorted(jobs.items())]
        if os_ == "working":
            parts.append("agent %s working" % o["agent"])
            sa = None if jobs else stale_approval(e)
            if sa:
                out.append((eid, "STALLED", "owner %s working but %s" % (o["agent"], sa)))
                continue
        if parts:
            out.append((eid, "MOVING", "; ".join(parts)))
            continue
        evs = events.get(eid) or []
        acking = live_detached(eid) if evs else []     # a live detached ack_ job works the open events (as in owner_actions): not a reason
        why = []
        if evs and not acking:
            why.append("open events %s with no owner working (%s)" % (", ".join(x[0] for x in evs[:5]),
                       "owner %s stopped, not resumed" % o["agent"] if o else "no owner launched"))
        over = [(k, w, wait_over(w, e, d)) for k, w in sorted((e.get("step_waits") or {}).items(), key=lambda kv: str(kv[0]))]
        ended = [(k, w) for k, w, o in over if o == "its runs have ended"]
        if ended:
            ids = sorted({r for _k, w in ended for r in wait_run_ids(w)})
            why.append("steps %s wait on runs that ended (%s)" % (", ".join(str(k) for k, _w in ended), ", ".join(ids)))
        moved = [(k, o) for k, _w, o in over if o and o != "its runs have ended"]
        if moved:
            why.append("; ".join("step %s's wait is over: %s" % (k, o) for k, o in moved))
        ended = ended or moved
        live_steps = {str(k) for k in step_keys(e)}     # a wait left on a dropped step wakes nothing
        due = [str(k) for k, w in sorted((e.get("step_waits") or {}).items(), key=lambda kv: str(kv[0]))
               if w and str(k) in live_steps and wait_due(w)]
        if due:
            why.append("steps %s waited until a date that has come" % ", ".join(due))
        timed = [str(w) for _k, w in sorted((e.get("step_waits") or {}).items(), key=lambda kv: str(kv[0]))
                 if w and (not wait_run_ids(w) or waited_runs_live(w)) and not wait_due(w)]
        # 2026-12-13: kit_twoloop_data waited on "the 825 redo runs of step 32 (scratchpad redo825_*.out)" and catalog_case
        # on "site pick allots ccin2p3 (...)": no run id, no date, no agent, so WAITING forever while nothing ran for days
        free = [(k, w) for k, w in unchecked_waits(e, live_steps, st) if free_wait_quiet(e, st, o, step=k)]
        if free:
            why.append("free-text wait, nothing checks it: " + "; ".join("step %s: %s" % (k, w[:120]) for k, w in free))
            timed = []
        if timed and not evs and not ended and not due:       # a wait that names no run (a day of clean running): not a stall
            out.append((eid, "WAITING", "; ".join(timed)))
            continue
        if not why and not (e.get("step_waits") or {}):
            recent = recent_ended_sweeps(e, st)
            if recent:
                why.append("; ".join(recent))
        if not why and acking:
            out.append((eid, "MOVING", "detached %s acking events %s" % (", ".join(acking), ", ".join(x[0] for x in evs[:5]))))
            continue
        if not why:
            why.append("no step has a job" if not (e.get("step_waits") or {}) else
                       "its waits name no live run, and nothing is working")
        out.append((eid, "STALLED", "%s; owner %s" % ("; ".join(why), "%s %s" % (o["agent"], os_) if o else "none")))
    return out


def cmd_status(a):
    d, st = load()
    rows = entry_status(d, st)
    if a.json:
        print(json.dumps([{"entry": e, "state": s_, "why": t} for e, s_, t in rows]))
        return
    for eid, state, text in rows:
        print("%-28s %-15s %s" % (eid, state, text))


def sweep_summary(site, name):
    """(evaluations, best val_loss) read from the sweep's summary.txt on its site, read only (`site run` names no work
    item); (None, None) when unreadable."""
    try:
        r = subprocess.run(SITE + ["run", site, PROJECT, "--", "head", "-n", "4", "sweeps/%s/summary.txt" % name],
                           capture_output=True, text=True, timeout=max(1, min(CHECK_TIMEOUT, budget())))
    except subprocess.TimeoutExpired:
        return None, None
    ev = re.search(r"Evaluations completed:\s*(\d+)", r.stdout)
    best = re.search(r"Best val_loss:\s*(\S+)", r.stdout)
    return (int(ev.group(1)) if ev else None), (best.group(1) if best else None)


def cmd_sweepends(a):
    """For the supervisor: a JSON list of {entry, owner, owner_state, site, name, label, steps} for every sweep recorded
    on an entry not done that has ended (no job in its site's queue, as `plan next` reads it) and that a step wait
    (`plan wait`) names as `SITE:NAME` or by its name; with --read SITE:NAME, {evaluations, best_val_loss} from its
    summary.txt instead. Read only."""
    if a.read:
        site, _, name = a.read.partition(":")
        ev, best = sweep_summary(site, name)
        print(json.dumps({"site": site, "name": name, "evaluations": ev, "best_val_loss": best}))
        return
    d, st = load()
    rows = []
    for e in d["entries"]:
        if e.get("status") == "done" or not sweeps_of(st, e["id"]):
            continue
        waits = e.get("step_waits") or {}
        sw = site_sweeps(want_of(st, [e["id"]]), all_sites=False)
        ended, _, _ = sweep_status(e["id"], st, sw)
        names = {sweep_label(x["name"], x["site"], (sw.get(x["site"]) or {"sweeps": {}})["sweeps"].get(x["name"]) or {}): x
                 for x in sweeps_of(st, e["id"])}
        # a label is "<name> (<site>, ..." or "<name> (<site>: ...": match the site too, since one name can live on two
        # sites (a search continued elsewhere; 2026-11-21 the ended CC copies closed the live lxplus ones' wait)
        of = lambda lab, x: re.match(r"%s \(%s[,:]" % (re.escape(x["name"]), re.escape(x["site"])), lab)
        done = {(x["site"], x["name"]) for lab, _, _ in ended for x in names.values() if of(lab, x)}
        # a bare name never follows a colon: "cc:a" names the cc copy only (E8778: it matched a removed lxplus copy)
        named = lambda x, w: re.search(r"(?<![\w:-])(%s:)?%s(?![\w-])" % (re.escape(x["site"]), re.escape(x["name"])), str(w))
        # a step is reported once all the recorded sweeps its wait names have ended (the caller merges them into one RUN_DONE)
        ready = {str(k): [x for x in sweeps_of(st, e["id"]) if named(x, w)] for k, w in waits.items()}
        ready = {k: v for k, v in ready.items() if v and all((x["site"], x["name"]) in done for x in v)}
        for lab, _, _ in ended:
            x = next((v for k, v in names.items() if of(lab, v)), None)
            if not x:
                continue
            steps = sorted(k for k, v in ready.items() if x in v)
            o = owner_of(e)
            rows.append({"entry": e["id"], "owner": o and o["agent"], "owner_state": owner_state(e), "site": x["site"],
                         "name": x["name"], "label": lab, "steps": steps,
                         "step_sweeps": {k: [[y["site"], y["name"]] for y in ready[k]] for k in steps}})
    print(json.dumps(rows))


def cmd_owners(a):
    """Per entry not done: its owner, the owner's state and the runs recorded on it (`plan run`), for the supervisor
    (one RUN_DONE event per entry per pass, muted while the owner works) and the waiter (quiet for a working owner)."""
    d, st = load()
    rows = []
    for e in d["entries"]:
        if e.get("status") == "done":
            continue
        o = owner_of(e)
        rows.append({"entry": e["id"], "status": e.get("status"), "owner": o and o["agent"],
                     "owner_state": owner_state(e), "runs": sorted((st.get(e["id"]) or {}).get("runs", [])),
                     "intermediate": sorted((st.get(e["id"]) or {}).get("intermediate", [])),
                     # the steps waiting on runs (plan wait): the supervisor's RUN_DONE waits until all of a step's runs end
                     "waits": [{"step": k, "runs": ids}
                               for k, w in sorted((e.get("step_waits") or {}).items(), key=lambda kv: str(kv[0]))
                               for ids in [wait_run_ids(w)] if ids]})
    print(json.dumps(rows))


def cmd_show(a):
    d, st = load()
    if a.id and not any(e["id"] == a.id for e in d["entries"]):
        sys.exit("plan: no entry %r (plan show lists them)" % a.id)
    for e in d["entries"]:
        s = e.get("status")
        if (a.compact and s == "done") or (a.id and e["id"] != a.id):
            continue
        extra = ""
        if s == "running":
            ls = last_step(st, e["id"])
            lr = [r for r, state, fin in runs_of(e, st) if live(state)]
            extra = ("live runs " + ", ".join(lr)) if lr else ("last step %s" % ls.isoformat()[:16] if ls else "no step")
            if open_question(e):
                extra += "; open question asked %s (%.0f h open): %s (blocks: %s; searched first: %s)" % (
                    e["waiting_since"][:16], ask_age_h(e), e["ask"], e.get("blocks") or "not recorded",
                    e.get("searched") or "not recorded")
            if sweeps_of(st, e["id"]):
                ended, lv, unread = sweep_status(e["id"], st, site_sweeps(want_of(st, [e["id"]]), all_sites=False,
                                                                          fetch=False))
                extra += "; sweeps: " + ", ".join(["live " + x for x in lv] + ["ended " + x[0] for x in ended]
                                                  + [x + " not read yet" for x in unread])
        elif sweeps_of(st, e["id"]):
            extra = "sweeps " + ", ".join("%s (%s)" % (x["name"], x["site"]) for x in sweeps_of(st, e["id"]))
        elif s == "waiting_user":
            extra = "asked %s: %s (searched first: %s; holds all: %s)" % (
                (e.get("waiting_since") or "?")[:16], e.get("ask", ""), e.get("searched") or "not recorded",
                e.get("holds_all") or "not recorded")
        elif s == "held":
            extra = "held by %s" % e.get("hold_decision")
        print("- [%s] %s (%s): %s" % (s, e.get("title"), e["id"], extra))
        if owner_of(e):
            o = e["owner"]
            print("    owner: %s (%s%s)" % (o["agent"], owner_state(e) if s == "running" else o.get("state"),
                                        ", context %s" % o["context"] if o.get("context") else ""))
        for k in (("next",) if a.compact else ("question", "objective", "mechanism", "expected", "next", "done_when",
                                                "notes_ref")):
            if k == "next" and len(nexts(e)) > 1:
                for n, x in nexts(e):
                    print("    next %d: %s" % (n, x))
                    print("\n".join(why_lines(e, n, "      ")))
            elif e.get(k):
                print("    %s: %s" % (k, e[k]))
                if k == "next":
                    print("\n".join(why_lines(e, step_keys(e)[0], "      ")))
        if not a.compact:
            for q in e.get("quotes") or []:
                print("    user %s: \"%s\"" % ((q.get("said_at") or "")[:16], q.get("text")))
            for x in e.get("dead_ends") or []:
                print("    dead end: %s (%s)" % (x["tried"], x["why"]))
            if a.id and e.get("evidence"):
                print("    evidence: " + json.dumps(e["evidence"]))
            if last_design(e):
                print("    design:\n" + design_text(last_design(e), "      "))
            if e.get("handoff"):
                print("    hand-off: " + json.dumps(e["handoff"]))
            for x in e.get("findings") or []:
                print("    finding %s%s: %s" % ((x.get("at") or "")[:16], " (sent to Joaquin %s)" % x["sent"][:16]
                                                if x.get("sent") else "", x.get("text")))


SEARCHED_MIN = 40             # characters: what was looked for before asking, named, not a token


def _searched_ok(searched):
    """A question goes to the user only once what could settle it was looked for: the CLAUDE.md rules (canonical
    setup, HPO rules) and the decisions in force (`site decisions --project FA`), and why none settles it. (The lr
    scalings entry waited three weeks on a question CLAUDE.md's HPO rule 2 and the measured lr surface settled.)"""
    if len((searched or "").strip()) < SEARCHED_MIN:
        sys.exit("plan: --searched must say what was looked for before asking (the CLAUDE.md rules and decisions read, "
                 "and why none settles it), in at least %d characters" % SEARCHED_MIN)


ASK_REASONS = (
    ("scope", re.compile(r"^scope\b[^:]{0,20}:", re.I), None),
    ("gpu", re.compile(r"^gpu budget\b[^:]{0,40}:", re.I), re.compile(r"\d+(\.\d+)?\s*gpu-?h", re.I)),
    ("classifier", re.compile(r"^permission[- ]classifier refus\w*[^:]{0,20}:", re.I),
     re.compile(r":\s*\S+(\s+\S+){3,}")),     # what the refused action does, in plain words
    ("hold", re.compile(r"^(your|a) hold\b[^:]{0,40}:", re.I), None),
)
# deleting our own rebuildable debris is never the user's call (~/work/CLAUDE.md), whatever else the ask says
ASK_OWN_DEBRIS = re.compile(r"\b(delet(?!ed\b)\w*|remov(?!ed\b)\w*)\b[^.?!]{0,60}\b(cach\w*|rebuild\w*|debris|zz_probe\w*|duplicate)\b|"
                            r"\b(cach\w*|rebuild\w*|debris|zz_probe\w*|duplicate)\b[^.?!]{0,60}\b(delet(?!ed\b)\w*|remov(?!ed\b)\w*)\b", re.I)  # both words within one sentence


def ask_reason(ask):
    """The reason an ask is the user's call, named first: 'Scope: ...' (a scope change), 'GPU budget: ...' (above 30 GPU-h on
    any site, Jean Zay included (D769), with no decision covering it; the GPU-h figure named), 'Permission classifier refusal: ...' (saying in plain
    words what the refused action does), 'Your hold: ...' (a hold of his). Returns the reason, or None."""
    t = (ask or "").strip()
    for name, head, need in ASK_REASONS:
        if head.search(t) and (need is None or need.search(t)):
            return name
    return None


def _ask_ok(ask):
    if len(words(ask)) < 3:
        sys.exit("plan: the question needs at least three words of five letters or more, to be found in a message")
    if ASK_OWN_DEBRIS.search(ask or ""):
        sys.exit("plan: not asked: deleting our own cheap-to-rebuild debris (a duplicate cache, zz_probe_*) is done and "
                 "reported, never put to the user (~/work/CLAUDE.md); delete it with site run and report it")
    if re.search(r"<<|EOF|\n|`[^`]{81,}`", ask or ""):
        sys.exit("plan: an ask is read by the user on screen: no raw command (<<, EOF, a newline, a backticked span over "
                 "80 characters); write the refused call in plain words")
    if not ask_reason(ask):
        sys.exit("plan: an ask must state first the one reason it is the user's call, as its opening words: "
                 "'Scope: <the scope change>' | 'GPU budget: <N GPU-h> above 30 (any site, D769) with no decision "
                 "covering it' | 'Permission classifier refusal: <what the refused action does, in plain words>' | 'Your hold: "
                 "<his hold and the items it covers>'. Anything else is made, not asked (CLAUDE.md, Talking to me): "
                 "a repair of approved work, a method, the next attempt, a deletion of our own debris")


DESIGN_FIELDS = ("question", "prior", "measure", "check", "fixed", "control", "seeds", "outcome")
DESIGN_H = 24                 # hours a recorded design covers submissions of its entry (design_guard.py)
CHECK_MIN = 40                # characters: how the measure was seen to move with the change, named, not a token
PRIOR_MIN = 40                # characters: the prior work found, its result and how this design differs
PRIOR_TERMS = 3               # search terms a "none found" names
# a bare "none" is no claim of an empty search: "none of the AdamW seeds reached ..." names prior work
NONE_FOUND = re.compile(r"\bnone found\b|\bnothing found\b|\bno prior( work)?( found)?\b", re.I)


def last_design(e):
    return (e.get("designs") or [None])[-1]


def design_fresh(e, hours=DESIGN_H):
    """The entry's latest design that is not withdrawn, if recorded within `hours` and passed by the design reviewer; else None."""
    x = next((y for y in reversed(e.get("designs") or []) if not y.get("withdrawn_at")), None)
    t = parse(x.get("at")) if x else None
    return x if t and x.get("passed_at") and now() - t <= dt.timedelta(hours=hours) else None


REVIEW_FALLBACK_MIN = 30     # minutes a design may wait for its verdict before plan next lists it for review


def design_pending(e):
    """The latest design has no verdict yet (after REVIEW_FALLBACK_MIN, plan next lists it as a design to review)."""
    x = last_design(e)
    return bool(x) and not x.get("passed_at") and not x.get("fix_at") and not x.get("withdrawn_at")


REVIEW_HEAD = "Design review."


def review_prompt(e):
    x = last_design(e)
    de = "\n".join("  %s: %s" % (y["tried"], y["why"]) for y in e.get("dead_ends") or []) or "  none"
    qs = entry_quotes(e) or "  none"
    return ("%s Review the latest recorded design of one plan entry (your instructions: "
            ".claude/agents/design-reviewer.md).\n\nEntry: %s (%s)\nQuestion of the entry: %s\nThe user's words on "
            "it (the design answers every one that names a comparison):\n%s\nThe design, recorded "
            "%s:\n%s\nEvidence so far: %s\nDead ends so far:\n%s\n\nOn PASS run `python3 tools/plan.py design-pass "
            "%s --reviewer \"<your note>\"`; on FIX run `python3 tools/plan.py design-fix %s --reasons \"<what to "
            "change>\"`. Then report the verdict and its reasons." % (
                REVIEW_HEAD, e["id"], e.get("title"), e.get("question"), qs, (x.get("at") or "")[:16],
                design_text(x), json.dumps(e.get("evidence") or {}), de, e["id"], e["id"]))


def review_launched(st, e, t):
    """(launched, note): a design reviewer recorded after the latest design that is still working (it has not
    handed back and wrote within STEP_MIN), so the entry waits on its verdict."""
    at = parse(last_design(e).get("at"))
    revs = [x for x in (st.get(e["id"]) or {}).get("reviews") or [] if x.get("design_at") == last_design(e).get("at")
            and parse(x.get("at")) >= at]
    for x in revs:
        a = subagent_activity(x.get("agent"))
        if a and not a[1] and 0 <= (t - a[0]).total_seconds() / 60 <= STEP_MIN:
            return True, ""
    return False, (" (the reviewer %s ended without design-pass or design-fix)" % revs[-1]["agent"]) if revs else ""


def design_text(x, indent="  "):
    if not x:
        return indent + "none recorded (a job needs one first: python3 tools/plan.py design, step 2)"
    verdict = ("passed review %s (%s)" % (x["passed_at"][:16], x.get("reviewer")) if x.get("passed_at") else
               "review asked for a fix %s: %s" % (x["fix_at"][:16], x.get("fix")) if x.get("fix_at") else
               "withdrawn %s (%s)" % (x["withdrawn_at"][:16], x.get("withdrawn_decision")) if x.get("withdrawn_at") else
               "not reviewed yet")
    return "\n".join(["%srecorded %s, %s" % (indent, (x.get("at") or "")[:16], verdict)] +
                      ["%s%s: %s" % (indent, k, x.get(k) if x.get(k) is not None else "not recorded")
                       for k in DESIGN_FIELDS + (("sources",) if x.get("sources") else ())])


THRESHOLD = re.compile(r"(?:<=|>=|≤|≥|<|>)\s*\d|\b\d+(?:\.\d+)?\s*[x×](?![a-z\d])|\b\d+(?:\.\d+)?\s*%|"
                       r"\bat (?:most|least) \d|\b\d+\s*/\s*\d+\b")
SOURCE = re.compile(r"\bD\d{2,}\b|\"[^\"]{6,}\"|\u201c[^\u201d]{6,}\u201d|\bspread\b|\bnoise\b|\bseeds?\b|\bsd\b|"
                    r"\bstandard (?:error|deviation)|\bcontrol|\bmeasured\b|\bbudget\b|\bJoaquin\b", re.I)


def _sources_ok(outcome, sources):
    """An outcome's yes/no bar comes from Joaquin's aim or measured noise, never invented (2026-11-24, lab_llm_trial:
    an unsourced 'tokens at most 0.3x Sonnet's' turned a 42% saving at equal quality into a no; Joaquin: "'The
    design required DeepSeek to cost us at most 0.3x Sonnet's tokens, and 0.58x misses that' What?")."""
    if not THRESHOLD.search(outcome):
        return
    items = [x.strip() for x in (sources or "").split(";") if x.strip()]
    if not items:
        sys.exit("plan: --outcome sets a threshold (%s) but --sources is empty: name each threshold and where it comes "
                 "from (Joaquin's words quoted, a decision D<n>, a measured spread or noise with its runs, a cost he "
                 "set); a bar with no source is not a design" % THRESHOLD.search(outcome).group(0))
    bad = [x for x in items if not SOURCE.search(x)]
    if bad:
        sys.exit("plan: these --sources items name no source (Joaquin's words quoted, D<n>, a measured spread or "
                 "noise, a cost he set): %s" % "; ".join(bad))


SECOND_PRETRAIN = re.compile(r"parent[- ]seed|pretrained with seed|seed[- ]4[013-9] parent|_s4[013-9](?![\d.])|second seed of the pretraining"
                             r"|retrained parents", re.I)


def _pretrain_seed_ok(vals, sources):
    """D922: a second pretraining seed was copied from loop_transfer_uudd (D707) into kit_twoloop_data; refuse it
    unless --sources cites a decision of plan/pretrain_seed_decisions.txt."""
    if not any(SECOND_PRETRAIN.search(vals[k]) for k in ("fixed", "seeds", "control", "question", "measure")):
        return
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plan", "pretrain_seed_decisions.txt")
    ok = {l.split()[0] for l in open(f) if l.strip() and not l.startswith("#")}
    if not ok & set(re.findall(r"\bD\d+\b", sources or "")):
        sys.exit("plan: D922: one pretraining per parent; a second pretraining seed needs a decision of Joaquin "
                 "naming it (plan/pretrain_seed_decisions.txt)")


def _prior_ok(prior):
    """A design names the work already done on its question before it proposes more (2026-10-26: a pp-trained arm
    existed, was written up and named by the entry's decisions as the reference, yet a comparison was written without
    it and a rerun proposed; the user: "you completely ignored previous work done ... and you were about to run the
    same thing again, that's completely wasteful and can't happen ever again"). Either each prior result with how
    this design differs, or "none found" with the terms searched (in docs/results.tex, plan show, site decisions)."""
    if NONE_FOUND.search(prior):
        rest = NONE_FOUND.sub(" ", prior)
        terms = [t for t in re.split(r"[\s,;:/()\"']+", rest) if len(t) >= 2 and t.lower() not in (
            "searched", "search", "terms", "term", "for", "in", "the", "and", "of", "on", "with", "docs", "results.tex",
            "plan", "show", "site", "decisions")]
        if len(terms) < PRIOR_TERMS:
            sys.exit("plan: --prior says none found but names no search terms: list what was searched for in "
                     "docs/results.tex, plan show and site decisions (process, arm, data, quantity names), at least "
                     "%d terms" % PRIOR_TERMS)
    elif len(prior) < PRIOR_MIN:
        sys.exit("plan: --prior must name the prior work found on this question (searched in docs/results.tex, plan "
                 "show, site decisions), each with its result and how this design differs, or \"none found\" with the "
                 "search terms; at least %d characters" % PRIOR_MIN)


# ---------------------------------------------------------------- scope carried over (guardrails vii)
# D747 ("Rerun con current config, sear around lr this search found", 2026-12-03) replaced step 18's Z+ng production
# at n = 1..4; its design ran Z+4g only and nothing brought n = 1..3 back until Joaquin asked at 11:58.
RERUN = re.compile(r"\b(?:re-?run|re-?do|again|repeat|replac\w*|instead|redesign\w*)\b", re.I)


def parse_cells(s):
    """'n: 1,2,3,4; network: lloca, slim' -> {'n': {'1','2','3','4'}, 'network': {'lloca','slim'}}."""
    out = {}
    for part in (s or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = {x.strip().lower() for x in re.split(r"[,\s]+", v) if x.strip()}
    return out


def text_cells(t):
    """The multiplicities (axis n) a design's text names: Z+Ng, n = a..b, n = a, b."""
    if not re.search(r"Z\+\d", t):
        return {}       # shortcut: only the Z+ng multiplicity axis is read from text; others need --cells recorded
    ns = set(re.findall(r"Z\+(\d)g", t))
    for a, b in re.findall(r"\bn\s*=\s*(\d)\s*(?:\.\.|-|\u2013|to)\s*(\d)\b", t) + \
            re.findall(r"Z\+(\d)g\s*(?:\.\.|-|\u2013|to)\s*(?:Z\+)?(\d)g", t):
        ns |= {str(i) for i in range(int(a), int(b) + 1)}
    for lst in re.findall(r"\bn\s*=\s*(\d(?:\s*,\s*\d)+)(?![\d.])", t):
        ns |= set(re.findall(r"\d", lst))
    return {"n": ns} if ns else {}


def design_cells(x):
    """The cells a design's own work names (question, measure, fixed, control, seeds; never prior or check, which cite
    other work)."""
    return text_cells(" ".join(str(x.get(k) or "") for k in ("question", "measure", "fixed", "control", "seeds")))


def _names_cell(quote, axis, v):
    pat = r"Z\+%s\s*g|\b%sg\b|\bn\s*=\s*%s\b" % ((re.escape(v),) * 3) if axis == "n" else r"\b%s\b" % re.escape(v)
    return re.search(pat, quote or "", re.I) is not None


def carried_scope(e, vals, cells, dropped_by, before=None):
    """Why the design drops cells of the earlier work it reruns or replaces, '' when it does not. The design reruns
    when a decision its question cites (D<n>) says rerun/redo/replace/instead. The
    earlier work is the passed designs before that decision that share a 'step N' with it (else the latest passed
    one); their cells (recorded --cells, else the multiplicities their text names) must all be in --cells, unless a
    decision in force on the entry, said after them (--dropped-by D<n>), names each dropped cell."""
    text = vals.get("question", "") + " " + vals.get("prior", "")
    # the decision the design carries out sits in its question; its prior only cites other work
    cited = [(x, decision(x)) for x in dict.fromkeys(re.findall(r"\bD\d+\b", vals.get("question", "")))]
    reruns = [dd for _, dd in cited if dd and RERUN.search(dd["quote"] or "")]
    if not reruns:
        return ""
    t0 = min((dd["said_at"] for dd in reruns if dd["said_at"]), default=None)
    designs = [x for x in (e.get("designs") or []) if x.get("passed_at") and x is not before and
               (t0 is None or parse(x["at"]) < t0)]
    steps = set(re.findall(r"\bstep (\d+)", text, re.I))
    earlier = [x for x in designs if steps & set(re.findall(r"\bstep (\d+)", x.get("question", "") + " " +
                                                           x.get("prior", ""), re.I))] or designs[-1:]
    new = parse_cells(cells) if cells else design_cells(vals)
    old = {}
    for x in earlier:
        # with --cells, prose Z+Ng is a cell only when the new design has an n axis (it may just cite the arm)
        for k, v in (parse_cells(x["cells"]) if x.get("cells") else
                     {k: v for k, v in design_cells(x).items() if not cells or k in new}).items():
            old.setdefault(k, set()).update(v)
    if not old:
        return ""
    show = "; ".join("%s: %s" % (k, ", ".join(sorted(v))) for k, v in sorted(old.items()))
    if not cells and all(old[k] <= new.get(k, set()) for k in old):
        return ""
    if cells is None:
        return ("this design reruns or replaces earlier work (%s); list its cells with --cells (the earlier design's: "
                "%s), and drop one only under a decision of Joaquin's that names it (--dropped-by D<n>)" % (
                    ", ".join(x for x, dd in cited if dd in reruns), show))
    dropped = sorted((k, v) for k, vs in old.items() for v in vs if v not in new.get(k, set()))
    if not dropped:
        return ""
    dd = decision(dropped_by) if dropped_by else None
    t_old = max(parse(x["at"]) for x in earlier)
    ok = dd and dd["in_force"] and names_it(dd, dropped_by, e["id"]) and dd["said_at"] and dd["said_at"] > t_old
    left = [(k, v) for k, v in dropped if not (ok and _names_cell(dd["quote"], k, v))]
    if not left:
        return ""
    return ("this design drops cells of the earlier work it reruns (%s) with no decision of Joaquin's naming them: "
            "keep them in --cells (earlier: %s), or ask him (plan ask: 'Scope: drop ...'), or cite the decision "
            "whose words drop them (--dropped-by D<n>)" % (", ".join("%s=%s" % x for x in left), show))


def cmd_design(a):
    """A job answers its question only if its measurement can see the tested change (the sign head search,
    2026-10-26: an objective blind to the sign, a comparison that changed two things at once, untuned arms; the user:
    "it's the second or third time you bring back results that show nothing and the conclusion is that the way you
    are testing was wrong"). So the design is written down before the job, every field of it."""
    vals = {k: (getattr(a, k) or "").strip() for k in DESIGN_FIELDS}
    empty = [k for k, v in vals.items() if not v]
    if empty:
        sys.exit("plan: a design needs every field; empty: %s" % ", ".join("--" + k for k in empty))
    _prior_ok(vals["prior"])
    _sources_ok(vals["outcome"], a.sources)
    _pretrain_seed_ok(vals, a.sources)
    if len(vals["check"]) < CHECK_MIN:
        sys.exit("plan: --check must say how it was verified, on existing data, that the measure moves with the "
                 "tested change (which runs or pools, what moved and by how much), in at least %d characters"
                 % CHECK_MIN)
    with transaction() as (d, st):
        e = entry(d, a.id)
        why = carried_scope(e, vals, a.cells, a.dropped_by)
        if why:
            sys.exit("plan: " + why)
        extra = {k: v for k, v in (("cells", a.cells), ("dropped_by", a.dropped_by)) if v}
        e.setdefault("designs", []).append(dict(at=now().isoformat(), **vals, **({"sources": a.sources.strip()}
                                                                                   if a.sources.strip() else {}),
                                                **extra))
    print("plan: design recorded on %s; now run the design-reviewer subagent on it (Agent tool, subagent_type "
          "design-reviewer); submissions for it pass design_guard for %d h once it passes" % (a.id, DESIGN_H))


def cmd_design_pass(a):
    with transaction() as (d, st):
        x = last_design(entry(d, a.id))
        if not x:
            sys.exit("plan: %s has no design to pass" % a.id)
        if not a.reviewer.strip():
            sys.exit("plan: --reviewer needs the reviewer's note")
        why = carried_scope(entry(d, a.id), x, x.get("cells"), x.get("dropped_by"), before=x)
        if why:
            sys.exit("plan: not passed: " + why)
        x.update(passed_at=now().isoformat(), reviewer=a.reviewer.strip())
        x.pop("fix_at", None), x.pop("fix", None)
    print("plan: the latest design of %s passed review" % a.id)


def cmd_design_fix(a):
    with transaction() as (d, st):
        x = last_design(entry(d, a.id))
        if not x:
            sys.exit("plan: %s has no design to review" % a.id)
        if not a.reasons.strip():
            sys.exit("plan: --reasons needs what to change")
        x.update(fix_at=now().isoformat(), fix=a.reasons.strip())
        x.pop("passed_at", None), x.pop("reviewer", None)
    print("plan: the latest design of %s needs a fix; the next step records a new one" % a.id)


def prompt_file_is(prompt, text):
    """The launch prompt names a file whose content is `text` (a long review prompt passed by path)."""
    for path in re.findall(r"(?<![\w/.~-])((?:~|/)[^\s`'\"<>()\[\],;]+)", prompt or ""):
        try:
            if open(os.path.expanduser(path), errors="replace").read().strip() == text.strip():
                return True
        except OSError:
            continue
    return False


def cmd_design_withdraw(a):
    """The user rejected the entry's latest unreviewed design in conversation: mark it withdrawn, citing the recorded
    decision, so the Stop gate and plan next stop demanding its review."""
    if not a.why.strip():
        sys.exit("plan: --why needs the reason")
    if not decision(a.decision):
        sys.exit("plan: %s is not a recorded decision of the user (site decisions --project %s)" % (a.decision, PROJECT))
    with transaction() as (d, st):
        e = entry(d, a.id)
        x = last_design(e)
        if not design_pending(e):
            sys.exit("plan: %s has no unreviewed design to withdraw" % a.id)
        x.update(withdrawn_at=now().isoformat(), withdrawn_decision=a.decision, withdrawn_why=a.why.strip())
    print("plan: the latest design of %s is withdrawn (%s); a job needs a new design" % (a.id, a.decision))


def cmd_review(a):
    """The design reviewer (a real subagent started from the entry's review prompt) launched on the latest design."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        x = last_design(e)
        if not design_pending(e):
            sys.exit("plan: %s has no design waiting for review" % a.id)
        rec = subagent(a.agent)
        if rec is None:
            sys.exit("plan: no subagent %s in this project's transcripts" % a.agent)
        started, prompt = rec
        if not ((names_entry(prompt, a.id) and REVIEW_HEAD in (prompt or "")) or prompt_file_is(prompt, review_prompt(e))):
            sys.exit("plan: subagent %s was not started with %s's review prompt (plan next --prompts), inline or as "
                     "a file whose content is it" % (a.agent, a.id))
        if started < parse(x["at"]):
            sys.exit("plan: subagent %s started before the design was recorded" % a.agent)
        st.setdefault(a.id, {}).setdefault("reviews", []).append({"agent": a.agent, "at": started.isoformat(),
                                                                 "design_at": x["at"]})
    print("plan: design reviewer on %s recorded (%s)" % (a.id, a.agent))


def cmd_add(a):
    if bool(a.decision) == bool(a.ask):
        sys.exit("plan: an entry starts approved (--decision D<n>, whose covers name it) or as a question (--ask)")
    if a.ask:
        _ask_ok(a.ask)
        _searched_ok(a.searched)
    with transaction() as (d, st):
        if any(e["id"] == a.id for e in d["entries"]):
            sys.exit("plan: entry %s exists" % a.id)
        e = {"id": a.id, "title": a.title, "question": a.question, "status": "running", "quotes": [],
             "decisions": [], "next": a.next, "done_when": None, "notes_ref": None, "match": a.match,
             "evidence": {"runs": [], "commit": None, "paths": []}, "dead_ends": [], "asks": []}
        if a.decision:
            dd = decision(a.decision)
            if not dd or not dd["in_force"] or dd["kind"] not in ("approve", "scope", "release"):
                sys.exit("plan: %s is not an approval in force" % a.decision)
            if not covers_name(dd, a.id):
                sys.exit("plan: %s's covers (%s) do not name %s: record the user's approval for it with plan answer"
                         % (a.decision, ", ".join(dd["covers"])[:200], a.id))
            ok, why = ensure_item(e, a.decision)
            if not ok:
                sys.exit("plan: site item %s not created, entry not added: %s" % (a.id, why))
            e["decisions"].append(a.decision)
            e["quotes"].append({"said_at": dd["said_at"].isoformat() if dd["said_at"] else None, "text": dd["quote"],
                                "decision": a.decision, "covers": dd["covers"]})
        else:
            t = now().isoformat()
            e.update(status="waiting_user", ask=a.ask, waiting_since=t, searched=a.searched)
            e["asks"].append({"ask": a.ask, "at": t, "searched": a.searched})
        d["entries"].append(e)
    print("plan: added %s (%s); set its machine check with plan check" % (a.id, e["status"]))


def cmd_item(a):
    with transaction() as (d, st):
        e = entry(d, a.id)
        if a.match:
            e["match"] = a.match
            # sweeps reconcile_sweeps adopted ("found") under the old match and the new one no longer fits go: a broad
            # match ("*") had adopted every unrecorded sweep of every site, which then blocked plan done
            globs = [g.strip() for g in a.match.split(",") if g.strip()]
            sw = (st.get(a.id) or {}).get("sweeps") or []
            keep = [x for x in sw if "found" not in x or any(fnmatch.fnmatchcase(x["name"], g) for g in globs)]
            if len(keep) < len(sw):
                st[a.id]["sweeps"] = keep
                print("plan: %d adopted sweeps no longer fit %s's match, dropped from it" % (len(sw) - len(keep), a.id))
        dd = decision(a.decision)
        if not dd or not dd["in_force"] or dd["kind"] not in ("approve", "scope", "release") or not covers_name(dd, a.id):
            sys.exit("plan: %s is not an approval in force naming %s" % (a.decision, a.id))
        ok, why = ensure_item(e, a.decision)
        if not ok:
            sys.exit("plan: site item %s not created: %s" % (a.id, why))
        if a.decision not in e.setdefault("decisions", []):
            e["decisions"].append(a.decision)
    print("plan: site item %s attached" % a.id)


def passes_at(cmd, commit):
    """Whether shell check `cmd` passes in a temporary detached worktree at `commit`."""
    tmp = tempfile.mkdtemp(prefix="plan_before_")
    wt = os.path.join(tmp, "wt")
    try:
        subprocess.run(["git", "worktree", "add", "--detach", wt, commit], cwd=ROOT, check=True, capture_output=True)
        return subprocess.run(cmd, shell=True, cwd=wt, capture_output=True, timeout=600).returncode == 0
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", wt], cwd=ROOT, capture_output=True)
        shutil.rmtree(tmp, True)


def cmd_check(a):
    """Set the check that finishes an entry. --replace changes a DONE entry's check (e.g. one too slow for the daily
    recheck): it must pass now, since the entry is done; only a trivially true check is refused."""
    if trivial_check(a.done_when):
        sys.exit("plan: %r passes in an empty directory: it checks nothing about the work" % a.done_when)
    status = entry(load()[0], a.id).get("status")
    if a.stale and (a.replace or status == "done"):
        sys.exit("plan: --stale is for an open entry whose check names the wrong files; a done one takes --replace")
    if a.stale:
        # the old check fails, the new one passes, and the swap is recorded with its reason for the user to see:
        # a check that names the wrong deliverable (a figure split into panels) is fixed, never quietly loosened
        if not a.why:
            sys.exit("plan: --stale needs --why (what in the old check was wrong)")
        old_dw = entry(load()[0], a.id).get("done_when") or ""
        if old_dw and subprocess.run(old_dw, shell=True, cwd=ROOT, capture_output=True, timeout=600).returncode == 0:
            sys.exit("plan: %s's current check passes: it is not stale" % a.id)
        if subprocess.run(a.done_when, shell=True, cwd=ROOT, capture_output=True, timeout=600).returncode != 0:
            sys.exit("plan: the new check fails too: the work is not there yet")
        with transaction() as (d, st):
            e = entry(d, a.id)
            e.setdefault("history", []).append({"at": now().isoformat(), "was_done_when": old_dw,
                                                "stale_because": a.why})
            e["done_when"] = a.done_when
        print("plan: %s's stale check replaced (%s); tell the user, then plan done" % (a.id, a.why))
        return
    if a.replace and status != "done":
        sys.exit("plan: --replace is for a done entry's check; %s is %s (plan check without --replace, or --stale"
                 " for a check naming the wrong files)" % (a.id, status))
    if not a.replace and status == "done":
        sys.exit("plan: %s is done; change its check with --replace" % a.id)
    r = subprocess.run(a.done_when, shell=True, cwd=ROOT, capture_output=True, timeout=600)
    if a.replace and r.returncode != 0:
        sys.exit("plan: %r fails now, and %s is done: reopen it (plan reopen) rather than give it a failing check"
                 % (a.done_when, a.id))
    before = getattr(a, "before", None)
    if not a.replace and r.returncode == 0:
        if not before:
            sys.exit("plan: %r already passes in the checkout: it would finish the entry with nothing done; check "
                     "what this entry still has to produce (work finished earlier: --before COMMIT, a commit where "
                     "the check fails)" % a.done_when)
        if passes_at(a.done_when, before):
            sys.exit("plan: %r also passes at %s: it does not depend on this entry's work" % (a.done_when, before))
    with transaction() as (d, st):
        e = entry(d, a.id)
        if before and not a.replace and r.returncode == 0:
            e["checked_before"] = before
        if a.replace and e.get("done_when"):
            e.setdefault("history", []).append({"at": now().isoformat(), "was_done_when": e["done_when"]})
        e["done_when"] = a.done_when
    print("plan: %s finishes when `%s` passes" % (a.id, a.done_when))


def cmd_ref(a):
    if a.label not in labels():
        sys.exit("plan: no \\label{%s} in docs/results.tex" % a.label)
    with transaction() as (d, st):
        entry(d, a.id)["notes_ref"] = a.label


def cmd_redact(a):
    """Values that must stay out of git (KIT truth, D808) replaced in every string of the plan. The patterns come from a
    gitignored JSON file of [regex, replacement] pairs, so neither the values nor the regexes reach a commit message; the
    replaced originals go to a gitignored file beside it, so nothing is lost."""
    top = os.path.dirname(os.path.dirname(os.path.abspath(PLAN_FILE)))
    for f in (a.patterns, a.patterns + ".originals.json"):
        if subprocess.run(["git", "-C", top, "check-ignore", "-q", os.path.abspath(f)]).returncode != 0 and \
                os.path.isdir(os.path.join(top, ".git")):
            sys.exit("plan: refused: %s is not gitignored (the values would reach git)" % f)
    pats = [(re.compile(r), w) for r, w in json.load(open(a.patterns))]
    hits = []

    def walk(x, path):
        if isinstance(x, dict):
            return {k: walk(v, path + [str(k)]) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, path + [str(i)]) for i, v in enumerate(x)]
        if isinstance(x, str):
            y = x
            for r, w in pats:
                y = r.sub(lambda m: w, y)
            if y != x:
                hits.append({"path": "/".join(path), "old": x, "new": y})
            return y
        return x
    with transaction() as (d, st):
        d["entries"] = walk(d["entries"], ["entries"])
        old = json.load(open(a.patterns + ".originals.json")) if os.path.exists(a.patterns + ".originals.json") else []
        json.dump(old + [{"at": now().isoformat(), "why": a.why, "hits": hits}],
                  open(a.patterns + ".originals.json", "w"), indent=1)
    print("plan: redacted %d strings (originals in %s.originals.json)" % (len(hits), a.patterns))


def cmd_answer(a):
    """The user's words: checked first (typed, and after what they answer), then `site decide`, then the entry. A
    failure after site decide rolls the decision back, so nothing half-applies."""
    sets = dict(s.split("=", 1) for s in a.set or [])
    bad = [k for k in sets if k not in SETTABLE]
    if bad:
        sys.exit("plan: cannot set %s here (settable: %s; status through ask/hold/release/done, done_when through "
                 "plan check, notes_ref through plan ref)" % (", ".join(bad), ", ".join(SETTABLE)))
    with transaction() as (d, st):
        e = entry(d, a.id)
        times = typed_at(a.quote)
        if not times:
            sys.exit("plan: not recorded, the entry is unchanged: these words are not in any message the user typed")
        if open_question(e):
            since, what = parse(e.get("waiting_since")), "the question was asked"
        elif a.kind == "release" and e.get("status") == "held":
            since, what = (decision(e.get("hold_decision")) or {}).get("said_at"), "the hold was said"
        else:
            since, what = last_event(e, st), "the entry's last ask or step"
        after = [t for t in times if not since or t > since]
        if not after:
            sys.exit("plan: not recorded: the user typed these words before %s (%s)" % (
                what, since.isoformat()[:16] if since else "?"))
        made_item = False
        # a no to a question that blocks only some steps drops those steps; the entry keeps running (the user, D401)
        part = blocked_steps(e) if a.kind in ("hold", "forbid") and open_question(e) else set()
        part = part if part < set(step_keys(e)) else set()
        # a no to a question that blocks no step only closes it: nothing was held, so nothing is
        closes_only = a.kind in ("hold", "forbid") and open_question(e) and not part \
            and not blocked_steps(e) and not e.get("holds_all")
        kind = "scope" if part or closes_only else a.kind        # a hold/forbid decision would hold the whole item in the ledger
        if a.kind == "release" and not item_exists(e["id"]):
            sys.exit("plan: %s has no site item to release; attach one first (plan item)" % e["id"])
        if kind in ("hold", "forbid") and not item_exists(e["id"]):
            # an entry paused before it had an item: the item is filed under the entry's own approval or scope in
            # force (site item add takes no hold), then the hold puts it on hold; undone if the hold fails
            under = next((x for x in e.get("decisions") or [] for dx in [decision(x)]
                          if dx and dx["in_force"] and dx["kind"] in ("approve", "scope", "release")), None)
            if not under:
                sys.exit("plan: %s has no site item and no approval or scope in force to file one under (an item "
                         "needs one); record the user's scope for it first" % e["id"])
            ok, why = ensure_item(e, under)
            if not ok:
                sys.exit("plan: site item %s not created (%s); nothing recorded" % (e["id"], why))
            made_item = True
        rc, out, err = site_call("decide", PROJECT, "--kind", kind, "--quote", a.quote, "--covers", e["id"])
        m = re.search(r"\b(D\d+)\b", out)
        if rc != 0 or not m:
            if made_item:
                site_call("item", "done", PROJECT, e["id"])
            sys.exit("plan: not recorded, the entry is unchanged%s (site decide: %s)" % (
                "; the site item made for the hold is closed" if made_item else "", (err or out).strip()[-300:]))
        did = m.group(1)
        dd = decision(did)
        said = (dd or {}).get("said_at")
        if not said or (since and said <= since):
            if made_item:
                site_call("item", "done", PROJECT, e["id"])
            rollback(did, "said_at %s is not after %s" % (said, since))
            sys.exit("plan: site decide dated the words %s, not after %s (%s); %s rolled back, the entry is unchanged"
                     % (said.isoformat()[:16] if said else "?", what, since.isoformat()[:16] if since else "?", did))
        if a.kind == "approve":
            ok, why = ensure_item(e, did)
            if not ok:
                rollback(did, "item not created")
                sys.exit("plan: site item %s not created (%s); %s rolled back, the entry is unchanged" % (
                    e["id"], why, did))
        e.setdefault("quotes", []).append({"said_at": said.isoformat(), "text": a.quote, "decision": did,
                                           "answers_after": since.isoformat() if since else None,
                                           "covers": dd["covers"]})
        e.setdefault("decisions", []).append(did)
        for k, v in sets.items():
            e[k] = v
        if "next" in sets:                        # a new text: its old feeds and branches no longer describe it
            e.pop("step_why", None)
        if part:
            items = dict(nexts(e))
            for k in sorted(part):
                e.setdefault("dead_ends", []).append({"tried": items.pop(k), "why": "step %d dropped by %s: the user "
                                                      "answered no to the question that blocked it" % (k, did),
                                                      "at": now().isoformat()})
                (e.get("step_waits") or {}).pop(str(k), None)
            put_nexts(e, sorted(items.items()))
            if e.get("status") == "waiting_user":
                e["status"] = "running"
        elif closes_only:
            if e.get("status") == "waiting_user":
                e["status"] = "running"
        elif a.kind == "hold":                  # a forbid is a narrow rule, never a hold of the entry
            e["status"], e["hold_decision"] = "held", did
        elif a.kind == "release" and e.get("status") == "held":
            e["status"] = "running"
            e.pop("hold_decision", None)
        elif e.get("status") == "waiting_user":
            e["status"] = "running"
        if e["status"] != "waiting_user":
            # only the current open ask (the entry-level `ask`, the latest) or the one --ask-index names; older
            # unanswered asks stay open (D410 and D412 were stamped on a figure-rule question they did not answer)
            asks = e.get("asks") or []
            if a.ask_index is not None:
                tgt = asks[a.ask_index] if -len(asks) <= a.ask_index < len(asks) else None
                if tgt is None:
                    rollback(did, "no ask %s" % a.ask_index)
                    sys.exit("plan: entry %s has no ask %s (%d asks); %s rolled back" % (e["id"], a.ask_index, len(asks), did))
            else:
                tgt = next((x for x in reversed(asks) if not x.get("answered_at")
                            and (not e.get("ask") or x.get("ask") == e["ask"])), None)
            if tgt is not None:
                tgt.setdefault("answered_at", after[0].isoformat())
                tgt.setdefault("decision", did)
            if a.ask_index is None or (tgt is not None and tgt.get("ask") == e.get("ask")):
                clear_ask(e)
    print("plan: %s recorded as %s; entry %s now %s" % (a.kind, did, e["id"], e["status"]))


def clear_ask(e):
    """Close the entry's current question; the latest ask still unanswered becomes the current one, so answering
    one ask never frees the steps another open ask holds (2026-12-14)."""
    for k in ("ask", "waiting_since", "checked_until", "searched", "ask_prior", "blocks", "blocks_steps", "holds_all"):
        e.pop(k, None)
    rec = next((x for x in reversed(e.get("asks") or []) if not x.get("answered_at")), None)
    if rec and e.get("status") in ("running", "held"):
        e.update(ask=rec["ask"], waiting_since=rec["at"], searched=rec.get("searched"), ask_prior=rec.get("prior"))
        for k in ("blocks", "blocks_steps"):
            if k in rec:
                e[k] = rec[k]


WITHDRAW_WHY_MIN = 20       # characters: how the decision settles the question


def cmd_withdraw(a):
    """The open question was asked although a decision already in force settles it (CLAUDE.md 0i: the rules and site
    decisions are searched before asking). plan answer refuses words typed before the question, so the question is
    withdrawn instead: the decision must be in the registry and in force; the withdrawal (decision, why, when) goes
    in the entry's ask history, the question is cleared and a waiting entry runs again. (v3_prep_explore, 2026-10-26:
    asked what D114/D115 already settle.)"""
    sets = dict(s.split("=", 1) for s in a.set or [])
    bad = [k for k in sets if k not in SETTABLE]
    if bad:
        sys.exit("plan: cannot set %s here (settable: %s)" % (", ".join(bad), ", ".join(SETTABLE)))
    dropped = (getattr(a, "dropped", None) or "").strip()      # --dropped: the user rejected the question itself
    if dropped and a.decision:
        sys.exit("plan: give --decision or --dropped, not both")
    if dropped:
        a.decision, a.why = "dropped", dropped
    else:
        if not re.fullmatch(r"D\d+", a.decision or ""):
            sys.exit("plan: --decision takes a decision id, D<n>")
        if len((a.why or "").strip()) < WITHDRAW_WHY_MIN:
            sys.exit("plan: --why must say how %s settles the question, in at least %d characters" % (
                a.decision, WITHDRAW_WHY_MIN))
        dd = decision(a.decision)
        if not dd:
            sys.exit("plan: not withdrawn: %s is not in the decisions registry (site decisions --project %s)" % (
                a.decision, PROJECT))
        if not dd["in_force"]:
            sys.exit("plan: not withdrawn: %s is no longer in force (site decisions --project %s)" % (a.decision, PROJECT))
    with transaction() as (d, st):
        e = entry(d, a.id)
        asks = e.get("asks") or []
        opens = [x for x in asks if not x.get("answered_at")]
        if getattr(a, "at", None):
            rec = next((x for x in asks if x.get("at") == a.at and not x.get("answered_at")), None)
            if rec is None:
                sys.exit("plan: %s has no open ask at %s" % (a.id, a.at))
        else:
            if len(opens) > 1:
                sys.exit("plan: %s has %d open asks (%s); name one with --at <ask timestamp>" % (
                    a.id, len(opens), ", ".join(x.get("at") or "?" for x in opens)))
            if not open_question(e) and not (e.get("status") == "held" and e.get("ask")):   # a held entry's too
                sys.exit("plan: %s has no open question to withdraw" % a.id)
            rec = next((x for x in reversed(asks) if x.get("ask") == e.get("ask") and not x.get("answered_at")), None)
            if rec is None:
                rec = {"ask": e["ask"], "at": e.get("waiting_since")}
                e.setdefault("asks", []).append(rec)
        if rec["ask"].startswith("Permission classifier refusal:") and not (getattr(a, "next_route", None) or "").strip():
            sys.exit("plan: not withdrawn: a permission-classifier refusal blocks a whole site; give --next-route "
                     "\"<the route tried next and its outcome>\" (CLAUDE.md: replace the refused route with the next at once)")
        t = now().isoformat()
        # answered_at + decision: the re-ask guards (plan ask, the Stop check) treat it as settled from now on
        rec.update(answered_at=t, decision=a.decision, withdrawn_at=t, withdrawn_why=a.why)
        if getattr(a, "next_route", None):
            rec["next_route"] = a.next_route.strip()
        if rec["ask"] != e.get("ask"):            # an older ask: the entry's current question stays
            return print("plan: %s's ask of %s withdrawn, settled by %s" % (a.id, a.at, a.decision))
        if e.get("status") == "waiting_user":
            e["status"] = "running"
        if e.get("status") == "running" and not dropped and a.decision not in e.setdefault("decisions", []):
            e["decisions"].append(a.decision)     # approval_problem reads the entry's decisions
        clear_ask(e)
        for k, v in sets.items():
            e[k] = v
        if "next" in sets:                        # a new text: its old feeds and branches no longer describe it
            e.pop("step_why", None)
    print("plan: %s's question withdrawn, settled by %s (%s); entry now %s" % (a.id, a.decision, a.why,
                                                                               e["status"]))


def cmd_unwithdraw(a):
    """Undo a wrong withdrawal: the ask recorded at --at is open again and is the entry's question."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        rec = next((x for x in e.get("asks") or [] if x.get("at") == a.at and x.get("withdrawn_at")), None)
        if rec is None:
            sys.exit("plan: %s has no withdrawn ask at %s" % (a.id, a.at))
        if open_question(e):
            sys.exit("plan: %s already has an open question" % a.id)
        rec.setdefault("unwithdrawn", []).append({"at": now().isoformat(), "why": a.why, "was": rec["decision"]})
        for k in ("answered_at", "decision", "withdrawn_at", "withdrawn_why"):
            rec.pop(k, None)
        e.update(ask=rec["ask"], waiting_since=rec["at"], searched=rec.get("searched"), ask_prior=rec.get("prior"))
        for k in ("blocks", "blocks_steps"):
            if k in rec:
                e[k] = rec[k]
    print("plan: the ask of %s at %s is open again" % (a.id, a.at))


def part_reask(old, new):
    """The new ask repeats only some parts of an answered multi-part ask (2026-11-24: D536 answered part (1) of a
    two-part ask and the refusal blocked re-asking part (2)). shortcut: which part the answer settled is not recorded,
    so this trusts the asker that the repeated part is the unanswered one; record per-part answers if it is misused."""
    parts = ask_parts(old)
    hit = [p for p in parts if part_asked(p, new)]
    return bool(parts) and 0 < len(hit) < len(parts)


def other_budget(old, new):
    """Two asks whose 'GPU budget: about N GPU-h' figures differ price different designs, not a repeat."""
    f = lambda t: re.findall(r"GPU budget: about (\d+(?:\.\d+)?) GPU-h", t)
    return bool(f(old)) and bool(f(new)) and f(old) != f(new)


def cost_vs_scope(old, new):
    """A 'GPU budget:' ask is a cost question: an answered ask that did not open 'GPU budget:' never answers it."""
    return new.lstrip().startswith("GPU budget:") and not old.lstrip().startswith("GPU budget:")


def other_range(old, new):
    """Two asks naming different 10^x sizes (D_train 10^2..10^3 vs 10^3.5, 10^4) are different scopes, not a repeat."""
    f = lambda t: set(re.findall(r"10\^\d+(?:\.\d+)?", t))
    return bool(f(old)) and bool(f(new)) and f(old) != f(new)


def ask_under_limit_note(ask, eid):
    """A note (never a refusal) when an ask for a go on compute names only GPU-h figures below 100 and D824/D825 is in
    force and covers this entry."""
    if not any((dd := decision(d)) and dd.get("in_force") and names_it(dd, d, eid) for d in ("D824", "D825")):
        return ""
    g = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*GPU-h", ask)]
    if g and max(g) < 100 and re.search(r"GPU-h|go now|submit", ask, re.I):
        return "NOTE: under D824/D825 (<100 GPU-h per task) this work goes without asking; launch it and show what ran"
    return ""


def answered_asks(d):
    # a question withdrawn with --dropped (replaced by a rewritten one) is no answer to act on
    return [(e, x) for e in d["entries"] for x in e.get("asks") or [] if x.get("answered_at") and x.get("decision") != "dropped"]


HOLDS_ALL_MIN = 40           # characters: why nothing in the entry can move without the answer


def ask_settled(ask, eid):
    """Why a question is already settled, or '' (guardrails A1, backups/review_2026-12-03.txt mechanism A): it names a
    setting of config/decided.yaml without naming the decision that set it (Muon as the default asked at 12-01 14:35
    and 19:52 after D685). A GPU go is not judged here: an item's estimate is a total, not what is left of it."""
    sys.path.insert(0, os.path.join(HERE, "tools"))
    try:
        from decided import settled
        rows = settled(ask)
    except Exception:
        rows = []
    if rows:
        return "; ".join("%s is %s (%s): act on it; a question to change it names %s" % (
            r["key"], r.get("value", "never " + str(r.get("not"))), r["decision"], r["decision"]) for r in rows)
    return ""


KIT_ASK = re.compile(r"(?=.*\b(KIT|two-?loop|benchmark)\b)(?=.*\b(may|can|could|allowed|should|whether|do|does|are|is)\b[^.?]*\b(public\w*|cite\w*|confidential\w*)\b)", re.I | re.S)


def ask_kit_public(ask):
    """Why a question on whether KIT two-loop data, numbers, sizes or splits may be public is refused: D901/D903 settle it."""
    ds = [d for d in ("D901", "D903") if (dd := decision(d)) and dd.get("in_force")]
    if ds and not ask.lstrip().startswith("Permission classifier refusal:") and KIT_ASK.search(ask):
        return "%s forbid KIT two-loop numbers in any public file; nothing of them goes public: act on it, never ask" % "/".join(ds)
    return ""


NAMED_CAP = 100.0     # CLAUDE.md GPU budget: work a decision of his names goes ahead while it stays under 100 GPU-h


def price_low(ask):
    """The lowest end of the price an ask quotes: the low end of a range ('93-114 GPU-h', 'from about 93 ... to about
    114') when it gives one, else its largest GPU-h figure (the total); None without a figure."""
    lows = [float(a) for a, _ in re.findall(r"(\d+(?:\.\d+)?)\s*(?:-|\u2013|to)\s*(?:about\s*)?(\d+(?:\.\d+)?)\s*GPU-h", ask)]
    lows += [float(a) for a, _ in re.findall(r"from (?:about )?(\d+(?:\.\d+)?)\b[^.;]{0,80}?\bto (?:about )?"
                                             r"(\d+(?:\.\d+)?)\s*GPU-h", ask)]
    if lows:
        return min(lows)
    tot = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*GPU-h", ask)]
    return max(tot) if tot else None


def budget_go(ask, eid, decisions):
    """D926 (2026-12-09, "don't ask for costs. Do tell me the costs"): a GPU-budget ask is never a question to him. ''
    when the ask is no budget ask; else the cost note `plan ask` prints instead of recording the question. (Before
    D926, guardrails v / D852 settled only asks on work a decision names with a price below NAMED_CAP.)"""
    if not ask.lstrip().startswith("GPU budget:"):
        return ""
    lo = price_low(ask)
    return ("D926: GPU cost is told, not asked: submit it, set the item's estimate (site item set FA %s --est-gpu-hours "
            "<total>) and state the cost%s in the message reporting the submission" % (
                eid, "" if lo is None else " (about %g GPU-h)" % lo))


# D778 (d), audit 2026-12-04: questions went to Joaquin with his decisions read from their covers ("D111 settled this for
# catalog_v3 only", D697, D747 narrowed by the covers) and without the earlier results on them (the n=4 learning-rate
# choice without the 11-18 per-n searches). An ask carries both, each decision in his own words.
EARLIER_RESULT = re.compile(r"results\.tex|\b(?:sec|par|fig|tab):[\w.-]+|\bfinding (?:of )?20\d\d-\d\d-\d\d|"
                            r"\bno earlier result\b", re.I)
NO_DECISION = re.compile(r"\bno decision\b", re.I)


def ask_prior_problem(ask, prior):
    """Why --prior does not carry the decisions and earlier results on the question ('' when it does)."""
    prior = prior or ""
    if not EARLIER_RESULT.search(prior):
        return ("--prior names no earlier result: a docs/results.tex label (sec:/par:/fig:), 'finding YYYY-MM-DD' of a "
                "plan finding, or 'no earlier result' with what was searched")
    named = sorted(set(re.findall(r"\bD\d{1,4}\b", ask + " " + prior)), key=lambda x: int(x[1:]))
    if not named and not NO_DECISION.search(prior):
        return "--prior names no decision of his on it: each as D<n> with his words quoted, or 'no decision' with what was searched"
    quotes = [S()._norm(m.group(1) or m.group(2)) for m in QUOTE_RE.finditer(prior)]
    for did in named:
        dd = decision(did)
        if not dd:
            return "%s is not in the decisions registry (site decisions --project %s)" % (did, PROJECT)
        words = S()._norm(dd["quote"])
        # a decision shorter than QUOTE_RE's 12 characters ("No searches") is quoted whole, in double quotes
        if not any(q and q in words for q in quotes) and '"%s"' % dd["quote"] not in prior:
            return ("%s is named without his words: quote them from the decision (\"%s\"), never read its covers in "
                    "their place" % (did, dd["quote"][:400]))
    return ""


def decisions_in_force():
    c = db()
    rows = c.execute("SELECT id, covers, quote, said_at FROM decisions WHERE project=? AND in_force=1", (PROJECT,)).fetchall() if c else []
    return [(i, {"covers": [x.strip() for x in (cv or "").split(",")], "quote": q or "", "said_at": str(sa or "")}) for i, cv, q, sa in rows]


def content_words(s):
    return {w for w in re.findall(r"[a-z0-9]{4,}", (s or "").lower()) if w not in ASK_STOP}


def quotes_words(ask, quote, n=6):
    a, q = re.findall(r"[a-z0-9']+", (ask or "").lower()), re.findall(r"[a-z0-9']+", (quote or "").lower())
    seq = [" ".join(a[i:i + n]) for i in range(len(a) - n + 1)]
    return any(" ".join(q[i:i + n]) in seq for i in range(len(q) - n + 1))


def ask_decision_notes(ask, eid, prior):
    """(refusal, notes): a decision in force naming the entry in its covers that --prior does not cite; and each
    decision whose quote or covers shares >=2 content words with the ask (D904 on the hp_defaults batch ask, 2026-12-14)."""
    cited = set(re.findall(r"\bD\d{1,4}\b", (ask or "") + " " + (prior or "")))
    miss, scored, aw = [], [], content_words(ask)
    for did, dd in decisions_in_force():
        sc = len(aw & (content_words(dd["quote"]) | content_words(" ".join(dd["covers"]))))
        if sc >= 2:
            scored.append((sc, int(did[1:]), "%s: \"%s\" (covers: %s)" % (did, dd["quote"][:300], ", ".join(dd["covers"])[:120])))
        # refused only when the ask quotes his words (6 words in a row; 4 flagged "I didn't ask you" of another decision) and leaves the decision out: word overlap or a
        # shared date flags unrelated decisions of a long-lived entry (live check of 9 open asks, 2026-12-14)
        if covers_name(dd, eid) and did not in cited and quotes_words(ask, dd["quote"]):
            miss.append(did)
    notes = [t for _, _, t in sorted(scored, key=lambda x: (-x[0], -x[1]))[:5]]    # the five closest, never the whole ledger
    return ("%s names %s in its covers, shares words with the ask and --prior does not cite it: quote it in --prior "
            "(or say why it does not apply)" % (", ".join(miss), eid) if miss else ""), notes


def decisions_on_entry(eid):
    """Note lines: every decision in force whose covers name the entry, with his words (loop_r ask of 2026-12-14 13:14
    offered 'plain V/B' against D860, which kept V/B - U)."""
    rows = ["  %s: \"%s\"" % (i, dd["quote"][:300]) for i, dd in decisions_in_force() if covers_name(dd, eid)]
    return (["decisions in force on %s: check that no option offered reverts one of these" % eid] + rows) if rows else []


def his_words_on(ask, since=None, days=30, msgs=None):
    """His typed messages since `since` (default the last `days` days) sharing >= 3 content words with `ask`
    (2026-12-14: the budget-gate question was put to him again after his 2026-11-25 'Didn't you already say this was
    fixed??'); a NOTE, never a refusal. [(time, first 200 chars)]"""
    qw = ask_terms(ask)
    since = since or now() - dt.timedelta(days=days)
    return [(ts, " ".join(t.split())[:200]) for ts, role, t in (messages(since) if msgs is None else msgs)
            if ts >= since and role == "user" and len(qw & ask_terms(t)) >= 3]


def cmd_ask(a):
    """An open question on the entry. Only what needs the answer waits (CLAUDE.md 0g): the entry stays running, routed
    by plan next, and its step prompt names the question and what it blocks. --holds-all (the whole entry waits)
    must say why nothing else in it can move. (catalog_coverage, 2026-10-26: a question on one process's top width
    froze the entry's independent work for 8 h.)"""
    _ask_ok(a.ask)
    _searched_ok(a.searched)
    hw = his_words_on(a.ask)
    if hw:
        print("NOTE, his recent words on this: read them before asking:\n" + "\n".join(
            "  %s: %s" % (ts.isoformat()[:16], t) for ts, t in hw), file=sys.stderr)
    if ask_under_limit_note(a.ask, a.id):
        print(ask_under_limit_note(a.ask, a.id), file=sys.stderr)
    why = ask_prior_problem(a.ask, a.prior)
    if why:
        sys.exit("plan: not asked: " + why)
    why, notes = ask_decision_notes(a.ask, a.id, a.prior)
    for n in notes:
        print("note, a decision in force on this question: " + n, file=sys.stderr)
    for n in decisions_on_entry(a.id):
        print(n, file=sys.stderr)
    if why:
        sys.exit("plan: not asked: " + why)
    bsteps = None
    if (a.blocks_steps or "").strip().lower() == "none":
        bsteps = []   # explicitly holds no next step (the question blocks only what --blocks names)
    elif a.blocks_steps:
        try:
            bsteps = sorted({int(x) for x in re.split(r"[,\s]+", a.blocks_steps.strip()) if x})
        except ValueError:
            sys.exit("plan: --blocks-steps takes step numbers, e.g. 1,6,7")
    if (a.blocks or "").strip() and a.blocks.strip().lower().rstrip(".") != "nothing" and bsteps == []:
        sys.exit("plan: --blocks %r names work the answer gates, but --blocks-steps none gates no step: pass the step "
                 "numbers the answer gates (--blocks-steps N,N), or --blocks nothing if it blocks nothing" % a.blocks)
    if a.holds_all is not None and (a.blocks or bsteps or bsteps == []):
        sys.exit("plan: --blocks names the part that waits; --holds-all makes everything wait: pass one")
    if a.holds_all is not None and len(a.holds_all.strip()) < HOLDS_ALL_MIN:
        sys.exit("plan: --holds-all must say why nothing else in the entry can move without the answer, in at least "
                 "%d characters (otherwise pass --blocks: only what needs the answer waits)" % HOLDS_ALL_MIN)
    why = ask_settled(a.ask, a.id) or ask_kit_public(a.ask)
    if not why:
        d0, _ = load()
        e0 = entry(d0, a.id)
        why = budget_go(a.ask, a.id, [(x, decision(x)) for x in
                                      (e0.get("decisions") or []) + [item_decision(a.id)] if x])
    if why:
        sys.exit("plan: not asked, already settled: %s" % why)
    with transaction() as (d, st):
        e = entry(d, a.id)
        if e.get("status") not in ("running", "waiting_user", "held"):
            sys.exit("plan: %s is %s" % (a.id, e.get("status")))
        held_entry = e.get("status") == "held"     # a held entry stays held; the question is recorded on it
        if held_entry and a.holds_all is not None:
            sys.exit("plan: %s is held; a question on it names what it blocks (--blocks), not --holds-all" % a.id)
        again = [(o, x) for o, x in answered_asks(d) if o["id"] == a.id and repeat_ask(x["ask"], a.ask)
                 and not part_reask(x["ask"], a.ask) and not other_budget(x["ask"], a.ask) and not cost_vs_scope(x["ask"], a.ask)
                 and not other_range(x["ask"], a.ask)]
        if again:
            o, x = again[0]
            sys.exit("plan: already answered: %r on %s, %s (%s); act on that answer" % (
                x["ask"], o["id"], x["answered_at"][:16], x.get("decision")))
        t = now().isoformat()
        for k in ("checked_until", "blocks", "blocks_steps", "holds_all"):
            e.pop(k, None)
        if a.holds_all is None and bsteps is None and len(step_keys(e)) > 1:
            sys.exit("plan: %s has %d next steps (%s): pass --blocks-steps N,N naming the ones the answer holds, or "
                     "--blocks-steps none if it holds none" % (
                a.id, len(step_keys(e)), ", ".join(str(k) for k in step_keys(e))))
        if a.holds_all is None and bsteps is None:
            bsteps = []   # a lone next step not named: it keeps moving, its prompt names what waits (--blocks)
        if bsteps and set(bsteps) - set(step_keys(e)):
            sys.exit("plan: %s has no next step %s (it has %s)" % (a.id, ", ".join(
                str(k) for k in sorted(set(bsteps) - set(step_keys(e)))), ", ".join(str(k) for k in step_keys(e))))
        e.update(ask=a.ask, waiting_since=t, searched=a.searched, ask_prior=a.prior)
        rec = {"ask": a.ask, "at": t, "searched": a.searched, "prior": a.prior}
        if a.holds_all is not None:
            e.update(status="waiting_user", holds_all=a.holds_all)
            rec["holds_all"] = a.holds_all
        else:
            if not held_entry:
                e["status"] = "running"
            if a.blocks:
                e["blocks"] = rec["blocks"] = a.blocks
            e["blocks_steps"] = rec["blocks_steps"] = bsteps
        e.setdefault("asks", []).append(rec)
    if e["status"] == "waiting_user":
        print("plan: %s waits on the user from %s (everything: %s)" % (a.id, t, a.holds_all))
    else:
        print("plan: %s %s; question open from %s, waiting on it: %s" % (
            a.id, "stays held" if e["status"] == "held" else "keeps running", t, a.blocks or "not recorded"))
        held = blocked_steps(e)
        for k in step_keys(e):
            print("  step %d %s: %s" % (k, "HELD" if k in held else "moves", (step_text(e, k) or "")[:160]))


def clauses(c):
    return [x.strip() for x in re.split(r"[,;]", c or "") if x.strip()]


def unlinked(since=None):
    """[(decision id, said_at, clause)] of every covers clause of an approve or scope decision in force that no entry's
    `links` names (plan link). Clauses split at commas and semicolons."""
    c = db()
    if not c:
        return []
    d, _ = load()
    linked = [(l["decision"], l["clause"]) for e in d["entries"] for l in e.get("links") or []]
    out = []
    for did, said, covers in c.execute("SELECT id, said_at, covers FROM decisions WHERE project=? AND in_force=1 "
                                       "AND kind IN ('approve','scope')", (PROJECT,)).fetchall():
        if since and (parse(said) or parse("1970-01-01")) < parse(since):
            continue
        out += [(did, said, cl) for cl in clauses(covers)
                if not any(i == did and (l in cl or cl in l) for i, l in linked)]
    return sorted(out, key=lambda t: (int(re.sub(r"\D", "", t[0]) or 0), t[2]))


def cmd_link(a):
    if sum(x is not None for x in (a.step, a.done, a.none)) != 1:
        sys.exit("plan: give exactly one of --step, --done, --none")
    dd = decision(a.decision)
    if not dd or not any(a.clause in cl or cl in a.clause for cl in clauses(",".join(dd["covers"]))):
        sys.exit("plan: %s has no covers clause %r" % (a.decision, a.clause))
    with transaction() as (d, st):
        l = {"decision": a.decision, "clause": a.clause}
        l.update({k: v for k, v in (("step", a.step), ("done", a.done), ("none", a.none)) if v is not None})
        entry(d, a.entry).setdefault("links", []).append(l)


def cmd_questions(a):
    """Every open ask (open_asks), the definition of plan next, one_answer_guard and decide_closes_ask."""
    rows = open_asks(load()[0]["entries"])
    if getattr(a, "count", False):
        print(len(rows))
        return
    msgs = messages(min((parse(x["at"]) for _, x in rows), default=None)) if rows else []
    for n, (e, x) in enumerate(rows, 1):
        since = parse(x["at"])
        print("%d. %s (asked %s, blocks %s): %s" % (n, e["id"], x["at"][:16], x.get("blocks") or e.get("blocks") or (
            "steps %s" % x["blocks_steps"] if x.get("blocks_steps") else "not recorded"), x["ask"]))
        for ts, t in his_words_on(x["ask"], since=since, msgs=msgs):
            print("   he may have answered this, %s: %s" % (ts.isoformat()[:16], t))
    if not rows:
        print("no open questions")


def cmd_unlinked(a):
    for did, said, cl in unlinked(a.since):
        print("%s %s: %s" % (did, str(said)[:16], cl))


def cmd_unanswered(a):
    """The user's messages since the question do not answer it (it stays open)."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        if not open_question(e):
            sys.exit("plan: %s has no open question" % a.id)
        e["checked_until"] = now().isoformat()


def cmd_step(a):
    """Record a step agent (a real subagent, its id) of a running entry. Any agent that runs or ran on the step is
    recorded, whatever its start time and prompt: an odd one gets a note, never a refusal (the user, 2026-10-29: "if
    it's not possible to do in any way, then it shouldn't be a hook, or at least not a hook that prevents the end of
    the turn"; a refusal here left the stop check demanding a launch that had already happened)."""
    notes = []
    with transaction() as (d, st):
        e = entry(d, a.id)
        if e.get("status") != "running":
            sys.exit("plan: %s is %s; a waiting entry moves through plan answer or unanswered, not a step" % (
                a.id, e.get("status")))
        rec = subagent(a.agent)
        if rec is None:
            sys.exit("plan: no subagent %s in this project's transcripts" % a.agent)
        started, prompt = rec
        key = a.next
        if key is None:
            if len(nexts(e)) > 1:
                sys.exit("plan: %s has %d next steps (%s); name the one this agent takes with --next N, as plan next "
                         "--prompts listed it" % (a.id, len(nexts(e)), ", ".join(str(k) for k in step_keys(e))))
            key = step_keys(e)[0]
        elif key not in step_keys(e):
            sys.exit("plan: %s has no next step %d (it has %s)" % (a.id, key, ", ".join(str(k) for k in step_keys(e))))
        used = [(k, x) for k, v in entries_state(st) for x in v.get("steps") or [] if x.get("agent") == a.agent]
        # one agent owns a piece of work across its steps (the redesign, D186): recording it on another step of the
        # same entry is allowed; only the exact step already recorded is a no-op
        used = [(k, x) for k, x in used if k != a.id or x.get("next") == key]
        if used:
            print("plan: note: subagent %s is already recorded (%s); nothing to add" % (a.agent, ", ".join(
                "%s step %s" % (k, x.get("next")) for k, x in used)))
            return
        if not names_entry(prompt, a.id) or (prompt or "").startswith(REVIEW_HEAD):
            notes.append("subagent %s was not started with %s's step prompt (no \"Entry: %s\" line)" % (
                a.agent, a.id, a.id))
        m = re.search(r"(?m)^Your step \(number (\d+)", prompt or "")
        if m and int(m.group(1)) != key:
            notes.append("subagent %s was started with the prompt of step %s, recorded on step %d" % (
                a.agent, m.group(1), key))
        r = why_moves(e, st, [], now(), d, key=key)
        since = r[1] if r else None
        if since and started < since:
            notes.append("subagent %s started %s, before the reason arose (%s); it counts while it works" % (
                a.agent, started.isoformat()[:16], since.isoformat()[:16]))
        x = {"agent": a.agent, "at": started.isoformat(), "reason": r[0] if r else "", "next": key}
        if notes:
            x["note"] = "; ".join(notes)
        st.setdefault(a.id, {}).setdefault("steps", []).append(x)
        if owner_mode() and not (owner_of(e) and owner_state(e) == "working"):
            e["owner"] = {"agent": a.agent, "state": "working", "since": now().isoformat()}
            notes.append("recorded as %s's owner (one agent per piece of work)" % a.id)
    for n in notes:
        print("plan: note: " + n)
    print("plan: step %d on %s recorded (%s, started %s)" % (key, a.id, a.agent, started.isoformat()[:16]))


def cmd_run(a):
    """Registry runs, and sweeps (--sweep SITE:NAME, a sweep name or dir): sweep_manager's jobs are not in runs.db, so
    a sweep is in flight while its site's queue holds a job of it. A sweep the site's registry does not know is
    refused; an unreadable site records it, counted in flight until read."""
    if not a.runs and not a.sweep:
        sys.exit("plan: name a run, or a sweep with --sweep SITE:NAME")
    specs = []
    for x in a.sweep or []:
        site, _, name = x.partition(":")
        if not site or not sweep_name(name):
            sys.exit("plan: --sweep takes SITE:NAME (e.g. ccin2p3:muon_test_search_adamw), not %r" % x)
        specs.append((site, sweep_name(name)))
    if specs:
        if os.path.exists(PLAN_FILE):
            entry(load()[0], a.id)                    # before reaching the site
        want = {}
        for site, name in specs:
            want.setdefault(site, set()).add(name)
        sw = site_sweeps(want, all_sites=False, fresh=True)
        missing = ["%s on %s" % (n, site) for site, n in specs if sw.get(site) is not None
                   and sw[site]["sweeps"].get(n) is None]
        if missing:
            sys.exit("plan: not recorded: no sweep %s in the site's sweep_manager registry" % ", ".join(missing))
    with transaction() as (d, st):
        e = entry(d, a.id)
        if a.next is not None and a.next not in step_keys(e):
            sys.exit("plan: %s has no next step %d (it has %s)" % (a.id, a.next, ", ".join(str(k) for k in step_keys(e))))
        rs = st.setdefault(a.id, {}).setdefault("runs", [])
        rs += [r for r in a.runs if r not in rs]
        if a.next is not None:
            st[a.id].setdefault("run_steps", {}).update({r: a.next for r in a.runs})
        if getattr(a, "intermediate", False):
            # a chain's intermediate jobs (dry run, stage 1 before stage 2): their clean ends never wake anyone; the
            # step's `plan wait` names the final job (the supervisor's RUN_DONE, 2026-10-31)
            im = st[a.id].setdefault("intermediate", [])
            im += [r for r in a.runs if r not in im]
        sl = st[a.id].setdefault("sweeps", [])
        for site, name in specs:
            x = next((x for x in sl if x.get("site") == site and x.get("name") == name), None)
            if x is None:
                x = {"site": site, "name": name, "at": now().isoformat()}
                sl.append(x)
            if a.next is not None:
                x["next"] = a.next
    for site, name in specs:
        print("plan: sweep %s (%s) recorded on %s" % (name, site, a.id))
    for n in NOTES:
        print("note: " + n)


def cmd_sweeps(a):
    """Records the sweeps no entry records (as plan next does), then prints every recorded sweep of an open entry with
    its state on its site."""
    probs = reconcile_sweeps()
    d, st = load()
    eids = [e["id"] for e in d["entries"] if e.get("status") != "done"]
    sw = site_sweeps(want_of(st, eids), all_sites=False, fresh=a.fresh)
    for eid in eids:
        ended, lv, unread = sweep_status(eid, st, sw)
        for lab in lv:
            print("%s: live %s" % (eid, lab))
        for lab, f, r in ended:
            print("%s: ended %s, seen ended %s" % (eid, lab, f.isoformat()[:16]))
        for lab in unread:
            print("%s: not read %s" % (eid, lab))
    for l in probs + ["note: " + n for n in NOTES]:
        print(l)
    return 1 if probs else 0


def cmd_evidence(a):
    with transaction() as (d, st):
        ev = entry(d, a.id).setdefault("evidence", {"runs": [], "commit": None, "paths": []})
        ev["runs"] = sorted(set((ev.get("runs") or []) + (a.run or [])))
        ev["paths"] = sorted(set((ev.get("paths") or []) + (a.path or [])) - set(a.drop or []))
        if a.commit:
            ev["commit"] = a.commit


TARGET_JOBS = 4          # a batch of this many jobs or more needs a wall-time target (agent_redesign C4)
TARGET_FRESH_H = 24      # ... recorded within this many hours


def cmd_target(a):
    """A batch's wall-time target: the supervisor predicts the batch's end from its progress and raises an ALERT once
    the prediction passes 2x this (site supervise, run_ends). A batch is a queue (its name) or the entry's item check
    units matching --units."""
    if a.wall <= 0 or a.jobs <= 0:
        sys.exit("plan: --wall and --jobs must be positive")
    with transaction() as (d, st):
        e = entry(d, a.id)
        ts = [t for t in (e.get("targets") or []) if t.get("batch") != a.batch]
        ts.append({"batch": a.batch, "wall_h": float(a.wall), "jobs": int(a.jobs), "units": a.units,
                   "start": (a.start or now().isoformat()), "at": now().isoformat()})
        e["targets"] = ts
    print("plan: target of %s on %s: %g h for %d jobs" % (a.batch, a.id, a.wall, a.jobs))


def targets_of(d):
    return [dict(t, entry=e["id"]) for e in d["entries"] if not terminal(e.get("status"))
            for t in (e.get("targets") or [])]


def cmd_targets(a):
    d, _ = load()
    out = targets_of(d)
    for t in out:
        t["start_ts"] = parse(t["start"]).timestamp()
    if a.json:
        print(json.dumps(out))
    else:
        for t in out:
            print("  %-22s %-24s %6.1f h  %4d jobs  since %s%s" % (t["entry"], t["batch"], t["wall_h"], t["jobs"],
                                                                  t["start"], "  units " + t["units"] if t["units"] else ""))


def cmd_target_check(a):
    """Exit 0 when a batch of --jobs may go for the entry: fewer than TARGET_JOBS jobs, or a target recorded in the
    last TARGET_FRESH_H hours (for the submission guard)."""
    if a.jobs < TARGET_JOBS:
        return 0
    d, _ = load()
    e = entry(d, a.id)
    fresh = [t for t in (e.get("targets") or []) if (now() - parse(t["at"])).total_seconds() < 3600 * TARGET_FRESH_H]
    if fresh:
        print("plan: %s has a wall-time target: %s" % (a.id, ", ".join("%s %g h" % (t["batch"], t["wall_h"])
                                                                         for t in fresh)))
        return 0
    print("plan: refused: a batch of %d jobs of %s needs a wall-time target recorded in the last %d h: "
          "python3 tools/plan.py target %s --batch <name> --wall <hours> --jobs %d" % (
              a.jobs, a.id, TARGET_FRESH_H, a.id, a.jobs))
    return 1


def cmd_collection(a):
    """The entry's collection: the supervisor runs tools/collect_run.py on each of its runs that finishes cleanly and
    whose job matches --job; anything collect_run reports off stays an event."""
    if not a.off and not a.job:
        sys.exit("plan: --job GLOB (or --off)")
    with transaction() as (d, st):
        e = entry(d, a.id)
        if a.off:
            e.pop("collection", None)
        else:
            e["collection"] = {"job": a.job, "args": a.args or "", "at": now().isoformat()}
    print("plan: collection of %s %s" % (a.id, "removed" if a.off else "for %s" % a.job))


def cmd_collections(a):
    d, _ = load()
    out = [dict(e["collection"], entry=e["id"]) for e in d["entries"]
           if e.get("collection") and not terminal(e.get("status"))]
    print(json.dumps(out) if a.json else "\n".join("  %-22s %s %s" % (c["entry"], c["job"], c["args"]) for c in out))


def used_keys(e, st):
    """Every step number the entry holds or its state still names (step agents, runs, sweeps): a new step never
    takes a number an old record points at."""
    v = st.get(e["id"]) or {}
    return set(step_keys(e)) | {x.get("next") for x in (v.get("steps") or []) + (v.get("sweeps") or [])
                                if x.get("next") is not None} | set((v.get("run_steps") or {}).values())


def cmd_set_next(a):
    """Without --next: the entry's next steps become TEXT and every --also (independent steps); a lone TEXT on an entry
    of one step replaces it in place, otherwise they are numbered from 1 when no record names a number, else past every
    number a step agent, run or sweep record names (an old record never lands on a new step). With --next N: step N
    becomes TEXT (a step agent replaces only its own step), the --also ones added beside it."""
    steps = steps_with_why(a.text, getattr(a, "seq", None))
    also = [t for t, _ in steps[1:]]
    with transaction() as (d, st):
        e = entry(d, a.id)
        why = why_all(e)
        if a.next is None and not also and len(nexts(e)) <= 1:
            keys = [step_keys(e)[0]]
        elif a.next is None:
            v = st.get(e["id"]) or {}
            named = v.get("run_steps") or any(x.get("next") is not None
                                              for x in (v.get("steps") or []) + (v.get("sweeps") or []))
            k0 = max(used_keys(e, st)) if named else 0
            keys = list(range(k0 + 1, k0 + 1 + len(steps)))
            why = {}
        else:
            if a.next not in dict(nexts(e)) and not (a.next == 1 and not nexts(e)):
                sys.exit("plan: %s has no next step %d (it has %s)" % (a.id, a.next,
                                                                      ", ".join(str(k) for k, _ in nexts(e)) or "none"))
            k0 = max(used_keys(e, st) | set(dict(nexts(e))))
            keys = [a.next] + [k0 + i for i in range(1, len(steps))]
        items = dict(nexts(e)) if a.next is not None else {}
        for k, (t, w) in zip(keys, steps):
            items[k], why[k] = t, w
        e["step_why"] = why
        for k in keys:
            # a rewritten step keeps its wait when its new text names every run the wait is on (the same work,
            # restated); otherwise the wait is dropped, and said so (a silent drop once lost warm_start's RUN_DONE)
            w = (e.get("step_waits") or {}).get(str(k))
            ids = wait_run_ids(w) if w else []
            if w and ids and all(i in items[k] or i.split("-")[-1] in items[k] for i in ids):
                print("plan: step %s keeps its wait on %s (its new text names them)" % (k, " ".join(ids)))
                continue
            if w:
                print("plan: note: step %s's wait on %r dropped with its old text; re-run plan wait if it still "
                      "waits on them" % (k, w))
            (e.get("step_waits") or {}).pop(str(k), None)
        put_nexts(e, sorted(items.items()))
    print_nexts(a.id)


def feeds_mismatch_note(feeds):
    """NOTE when a D<n> in --feeds has quoted words sharing under half their content words with the feeds text."""
    out = []
    for did in sorted(set(re.findall(r"\bD\d{1,4}\b", feeds or ""))):
        dd = decision(did)
        qw = content_words(dd["quote"]) if dd else set()
        if qw and len(qw & content_words(feeds)) * 2 < len(qw):
            out.append("NOTE, --feeds names %s but shares under half its content words:\n  his words: %s\n  feeds:     %s"
                       % (did, dd["quote"][:400], feeds))
    return "\n".join(out)


def cmd_add_next(a):
    """One more independent next step, numbered past every number the entry used."""
    w = steps_with_why(a.text, getattr(a, "seq", None))[0][1]
    if feeds_mismatch_note(w["feeds"]):
        print(feeds_mismatch_note(w["feeds"]), file=sys.stderr)
    with transaction() as (d, st):
        e = entry(d, a.id)
        items = dict(nexts(e))
        k = max(used_keys(e, st) | set(items) | {0}) + 1
        items[k] = a.text
        e["step_why"] = dict(why_all(e))
        e["step_why"][k] = w
        put_nexts(e, sorted(items.items()))
    print_nexts(a.id)


WAIT_USER_RE = re.compile(r"\bjoaquin\b|\bthe user\b|\b(?:his|the user's) (?:answer|call|go|decision|pick|choice|ok|yes)\b|\buser's\b", re.I)


def cmd_wait(a):
    """Step N waits on something outside the turn (a cluster's state, another step's result): plan next and the stop
    check note it and never demand it, until plan unwait (the user, 2026-10-29: a hook must not loop on what the turn
    cannot do)."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        if a.n not in dict(nexts(e)):
            sys.exit("plan: %s has no next step %d" % (a.id, a.n))
        if re.fullmatch(r"\s*20\d\d-\d\d-\d\d(?:[T ]\d\d:\d\d)?\s*", a.on or ""):
            sys.exit("plan: %s step %d waits on %r, only a date. Name the condition the step waits on (a run id, a free-space "
                     "number to reach, an event); a date alone is a re-check with nothing behind it." % (a.id, a.n, a.on))
        if WAIT_USER_RE.search(a.on or "") and a.n not in blocked_steps(e):
            sys.exit("plan: %s step %d would wait on the user (%r), but no open `plan ask` on %s holds step %d%s. A wait "
                     "naming the user is the question's: send it as `plan ask %s --ask Q --searched S --blocks-steps %d`, "
                     "which the user is shown; a wait the user never saw is lost (catalog_coverage and warm_start, "
                     "2026-11-05: eight waits on Joaquin's answers, none asked, nothing woke the main session for 19 h)"
                     % (a.id, a.n, a.on[:80], a.id, a.n,
                        " (its open question holds steps %s)" % sorted(blocked_steps(e)) if blocked_steps(e) else
                        " (no open question)" if not open_question(e) else "",
                        a.id, a.n))
        if not WAIT_USER_RE.search(a.on or "") and not wait_checkable(a.on, d):   # a user wait is its open ask's
            sys.exit("plan: %s step %d waits on %r, which names nothing a tool can read. Name it: run ids, a decision or "
                     "event id, an agent id, `detach <name>`, a step or entry, a date YYYY-MM-DD, or a path the step "
                     "reads; work that waits on nothing of these is not waiting (do it, or drop it)" % (a.id, a.n, a.on[:80]))
        if a.n not in blocked_steps(e) and not checked_wait(a.on, e=e, st=st):
            # 2026-12-13: a warning here let kit_twoloop_data and catalog_case wait for days on texts nothing ended
            sys.exit("plan: %s step %d waits on %r, whose end wakes no one: it names no run id, no date, no working agent, "
                     "no live `detach <label>` of %s, no sweep recorded on it and no hold of Joaquin's in force. Name the run ids (a CPU job: `site run "
                     "--job --item %s` registers one and prints its id), a date YYYY-MM-DD with the condition, a working "
                     "agent's id, or run the poll under tools/detach.py --entry %s and name its label"
                     % (a.id, a.n, a.on[:80], a.id, a.id, a.id))
        e.setdefault("step_waits", {})[str(a.n)] = a.on
        e.setdefault("step_waits_at", {})[str(a.n)] = now().isoformat()
    print("plan: %s step %d waits on: %s" % (a.id, a.n, a.on))
    ids = wait_run_ids(a.on)
    # what the supervisor will read: its RUN_DONE comes when these runs (per batch) have ended
    print("plan: the supervisor reads %d run(s) in it%s" % (len(ids), (": " + " ".join(ids)) if ids else
          " (no run id: no RUN_DONE will come for this wait)"))


def cmd_unwait(a):
    with transaction() as (d, st):
        e = entry(d, a.id)
        (e.get("step_waits") or {}).pop(str(a.n), None)
        (e.get("step_waits_at") or {}).pop(str(a.n), None)
    print("plan: %s step %d no longer waits" % (a.id, a.n))


def cmd_drop_next(a):
    """Step N is finished and nothing follows it: it leaves the list; the others keep their numbers."""
    with transaction() as (d, st):
        e = entry(d, a.id)
        items = dict(nexts(e))
        if a.n not in items:
            sys.exit("plan: %s has no next step %d (it has %s)" % (a.id, a.n, ", ".join(str(k) for k in items) or "none"))
        del items[a.n]
        (e.get("step_waits") or {}).pop(str(a.n), None)
        put_nexts(e, sorted(items.items()))
    print_nexts(a.id)


def print_nexts(eid):
    e = entry(load()[0], eid)
    for k, x in nexts(e):
        print("plan: %s next %d: %s" % (eid, k, x))
        print("\n".join(why_lines(e, k, "      ")))
    if not nexts(e):
        print("plan: %s has no next step" % eid)


def cmd_dead_end(a):
    """A dead end ends one attempt, never the work asked for: it carries the next attempt or an open ask."""
    if bool(a.next) == bool(a.asked):
        sys.exit("plan: a dead end ends one attempt, never the work asked for (CLAUDE.md): give --next with the next "
                 "attempt, or ask Joaquin (plan ask) and pass --asked")
    if a.next:
        steps_with_why(a.next, getattr(a, "seq", None))     # refuse before anything is written
    with transaction() as (d, st):
        e = entry(d, a.id)
        if a.asked and not any(not x.get("answered_at") for x in e.get("asks") or []):
            sys.exit("plan: --asked needs an open ask on %s (plan ask), none is unanswered" % a.id)
        e.setdefault("dead_ends", []).append({"tried": a.tried, "why": a.why, "at": now().isoformat()})
    if a.next:
        a.text = a.next
        cmd_add_next(a)


def cmd_next(a):
    """What can move now, and the exact prompt of each step agent to launch (exit 1 while anything is unlaunched)."""
    probs = reconcile_sweeps()
    d, st = load()
    unsent = unsent_findings(d)
    # two days before the oldest finding: carried_by reads what he was told before it
    msgs = messages(min([oldest_open(d, st)] + [parse(f["at"]) - dt.timedelta(days=2) for _, f in unsent]))
    for p in probs:
        print("UNRECORDED " + p)
    if owner_mode():
        todo = owner_actions(d, st, msgs=msgs)
        for e, act, agent, why in todo:
            print("%s %s%s: %s" % (act.upper(), e["id"], " " + agent if agent else "", why))
            if a.prompts and act == "launch":
                print(owner_brief(e))
                print("-" * 60)
            elif a.prompts and act == "review":
                print(review_prompt(e))
                print("-" * 60)
    else:
        todo = [(e, why, k) for e, why, launched, k in next_steps_keyed(d, st, msgs=msgs) if not launched]
    for e, why, k in ([] if owner_mode() else todo):
        if k is None:
            print("NEXT %s: %s" % (e["id"], why))
        else:
            print("NEXT %s step %d of %d (plan step %s --agent <id> --next %d): %s" % (
                e["id"], k, len(nexts(e)), e["id"], k, why))
        if a.prompts and e.get("status") == "running":
            print(review_prompt(e) if why.startswith("design to review") else step_prompt(e, why, k))
            print("-" * 60)
    for x in reply_lines(d, st, msgs):           # a reply is listed per message, never a step
        print(x)
    for e in d["entries"]:
        if open_question(e):                     # D534: an unanswered hold is listed on every wake with its age
            print("OPEN %s: %.0f h unanswered, blocks %s: %s%s" % (
                e["id"], ask_age_h(e), e.get("blocks") or ("steps %s" % e["blocks_steps"] if e.get("blocks_steps") else "not recorded"), e["ask"][:160],
                " | sent with it (his decisions and earlier results): " + e["ask_prior"] if e.get("ask_prior") else ""))
    for x in owed_lines(d, st):                  # a request of his with nothing sent back since
        print(x)
    for e, f in unsent:                          # an answer to him that sits only on the plan
        c = carried_by(f, msgs)
        print("UNSENT %s finding %s answers Joaquin: send it to him (rewritten, CLAUDE.md), then plan sent %s --at %s "
              "--in %s, or --deferred \"<why>\": %s"
              % (e["id"], f["at"][:16], e["id"], f["at"][:16],
                 c + " (carried by that message? its new numbers are there: confirm after reading it)" if c
                 else "<minute of that message>", re.sub(r"\s+", " ", f["text"])[:240]))
    for e, why in done_problems(d, st):
        print("SUGGEST %s: marked done, but %s; plan reopen %s --why ..., or fix it (plan evidence --drop ...)" % (
            e["id"], why, e["id"]))
    for n in NOTES:
        print("note: " + n)
    stop_notes = st.get("_stop_notes") or []      # the last stop's notes: the stop check never shows them to the user
    for n in stop_notes:
        if n not in NOTES:
            print("note: " + n)
    if stop_notes:
        _set_state("_stop_notes", [])
    print("plan: %d %s" % (len(todo), "owner action(s)" if owner_mode() else "step(s) to launch"))
    return 1 if todo or probs else 0


def done_refusals(e, st, commit, override_runs=None, timeout=600, record=None):   # timeout None: no limit
    """Why the entry cannot be marked done (empty: it can). Work is written up in docs/results.tex (its notes_ref
    label, a commit adding to it); a setup entry (kind: setup, plan kind) may instead have its record elsewhere, a
    CLAUDE.md rule or a tool, named by `record`, which the write-up commit must change."""
    out = []
    if record and e.get("kind") != "setup":
        out.append("--record is for setup entries only (plan kind %s setup); work is written up in docs/results.tex"
                   % e["id"])
        record = None
    chk = e.get("done_when")
    if not chk:
        out.append("no done_when check (plan check)")
    elif trivial_check(chk, min(timeout or 120, 120)):
        out.append("done_when %r checks nothing about the work" % chk)
    else:
        r = subprocess.run(chk, shell=True, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            out.append("done_when fails (%s): %s" % (chk, (r.stderr or r.stdout).strip()[-200:]))
    ev = e.get("evidence") or {}
    if not (ev.get("paths") or ev.get("runs")):
        out.append("no evidence recorded (plan evidence)")
    miss = [p for p in ev.get("paths") or [] if not os.path.exists(os.path.join(ROOT, p))]
    if miss:
        out.append("evidence paths missing: " + ", ".join(miss))
    if record:
        show = subprocess.run(["git", "-C", ROOT, "show", "--format=%ct", "--name-only", commit, "--", record],
                              capture_output=True, text=True)
        lines = show.stdout.splitlines()
        if not os.path.exists(os.path.join(ROOT, record)):
            out.append("the record %s does not exist" % record)
        if show.returncode != 0 or not any(l.strip() == os.path.normpath(record) for l in lines[1:]):
            out.append("%s does not change the record %s" % (commit, record))
    else:
        ref = e.get("notes_ref")
        if not ref or ref not in labels():
            out.append("notes_ref %r is not a \\label in docs/results.tex (plan ref)" % ref)
        show = subprocess.run(["git", "-C", ROOT, "show", "--format=%ct", "--unified=0", commit, "--",
                               "docs/results.tex"], capture_output=True, text=True)
        lines = show.stdout.splitlines()
        added = "\n".join(l[1:] for l in lines[1:] if l.startswith("+") and not l.startswith("+++"))
        names = [n for n in (ref, e.get("title")) if n]
        if show.returncode != 0 or not added:
            out.append("%s adds nothing to docs/results.tex" % commit)
        elif not any(n.lower() in added.lower() for n in names):
            out.append("%s's addition to docs/results.tex names neither %s" % (commit, " nor ".join(map(repr, names))))
    ls = last_step(st, e["id"])
    if show.returncode == 0 and lines and lines[0].strip().isdigit() and ls and int(lines[0]) < ls.timestamp():
        out.append("%s was committed before the entry's last step (%s)" % (commit, ls.isoformat()[:16]))
    rows = runs_of(e, st)
    unfinished = [r for r, s, fin in rows if live(s)]
    unknown = [r for r, s, fin in rows if not live(s) and not terminal(s)]
    if unfinished:
        out.append("runs still going: " + ", ".join(unfinished))
    if unknown and not override_runs:
        out.append("runs in an unknown or held state: %s (pass --override-runs with the reason)" % ", ".join(unknown))
    return out


CONTINUOUS = re.compile(r"keep (?:iterating|working|going|exploring)|continu\w*|iterat\w*", re.I)


def closure_decided(eid):
    """A decision in force covering '<entry> closed' (site decisions); unreadable counts as not decided."""
    try:
        out = subprocess.run(["site", "decisions", "--project", "FA"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    return re.search(r"covers:[^\n]*\b%s closed\b" % re.escape(eid), out) is not None


def unreviewed_commits(e, writeup):
    """Review before a close (agent redesign B6): the write-up and evidence commits of the entry whose pillar files no
    reviewer has passed (tools/review_state.py)."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import review_state
    except ImportError:
        return []
    out = []
    for c in [writeup, (e.get("evidence") or {}).get("commit")]:
        if not c or subprocess.run(["git", "-C", ROOT, "cat-file", "-e", "%s^{commit}" % c],
                                   capture_output=True).returncode != 0:
            continue
        for name, w in review_state.unreviewed(c, ROOT):
            out.append("commit %s changes %s files no reviewer has passed (watermark %s): run the %s on its "
                       "backlog first" % (c[:10], name, (w or "none")[:10], name))
    return out


def cmd_done(a):
    with transaction() as (d, st):
        e = entry(d, a.id)
        why = done_refusals(e, st, a.writeup, a.override_runs, record=a.record)
        if sweeps_of(st, a.id):
            ended, lv, unread = sweep_status(a.id, st, site_sweeps(want_of(st, [a.id]), all_sites=False, fresh=True))
            if lv:
                why.append("sweeps still going: " + ", ".join(lv))
            if unread and not a.override_runs:
                why.append("sweeps whose site could not be read: %s (pass --override-runs with the reason)"
                           % ", ".join(unread))
        cont = e.get("continuous") or CONTINUOUS.search("%s %s" % (entry_quotes(e), e.get("title") or ""))
        cont = (cont["quote"] if isinstance(cont, dict) else cont.group(0)) if cont else None
        if cont and not closure_decided(a.id):
            # 2026-10-29: a step agent closed the preprocessing exploration, whose mandate was "Keep iterating",
            # because its check (one sub-study's paragraph) passed; work the user asked to continue ends on their word
            why.append("the user's words on it ask for continuous work (%r): it closes only when they say so (a "
                       "decision covering '%s closed'); give it its next step instead" % (cont, a.id))
        why += unreviewed_commits(e, a.writeup)
        if why:
            sys.exit("plan: %s is not done:\n  " % a.id + "\n  ".join(why))
        e["status"], e["writeup"] = "done", a.writeup
        if a.record:
            e["record"] = a.record
        if a.override_runs:
            e["runs_override"] = a.override_runs
    print("plan: %s done (%s)" % (a.id, a.writeup))
    close_item(a.id)


def close_item(eid):
    """The entry's site item ends with it (`site item done`), so `site items` no longer lists done work as active
    (2026-11-09: eight done entries were still active items). A failure is reported, never undoes the done."""
    c = db()
    r = c.execute("SELECT status FROM items WHERE project=? AND id=?", (PROJECT, eid)).fetchone() if c else None
    if not r or r[0] == "done":
        return
    rc, out, err = site_call("item", "done", PROJECT, eid)
    print("plan: site item %s %s" % (eid, "done" if rc == 0 else "NOT closed (%s); run `site item done %s %s`"
                                     % ((err or out).strip()[-200:], PROJECT, eid)))


def render(d):
    tex = lambda s: re.sub(r"([_&%#$])", r"\\\1", str(s or ""))
    out = [BEGIN, "\\begin{itemize}"]
    for e in d["entries"]:
        st = {"running": "running", "waiting_user": "waiting on the user", "held": "held"}.get(e.get("status"))
        if st:
            body = tex(e.get("question")) + (" Next: " + tex("; ".join(x for _, x in nexts(e))) if nexts(e) else "")
            if open_question(e):
                body += " Asked: " + tex(e.get("ask")) + " Searched first: " + tex(e.get("searched") or "not recorded")
                body += (" Waits on it: everything, " + tex(e["holds_all"])) if e.get("holds_all") else \
                    (" Waits on it: " + tex(e["blocks"]) if e.get("blocks") else "")
            out.append("  \\item \\textbf{%s} (%s). %s" % (tex(e.get("title")), st, body))
    return "\n".join(out + ["\\end{itemize}", END])


def cmd_view(a):
    v = render(load()[0])
    if not a.write:
        return print(v)
    p = os.path.join(ROOT, "docs", "results.tex")
    s = open(p).read()
    i, j = s.find(BEGIN), s.find(END)
    if i < 0 or j < 0:
        sys.exit("plan: no plan markers in docs/results.tex")
    _write_atomic(p, s[:i] + v + s[j + len(END):])


def main(argv=None):
    p = argparse.ArgumentParser(prog="plan")
    sub = p.add_subparsers(dest="cmd", required=True)
    A = lambda *n, **k: (n, k)
    WHY_ARGS = (A("--feeds", action=_Seq, help="the decision of the entry's question this step settles (required)"),
                A("--if", dest="if_", action=_Seq, metavar="'RESULT: ACTION'",
                  help="a result and what we do then (at least two, required)"))

    def cmd(name, f, help, *args):
        s = sub.add_parser(name, help=help, description=help)
        for n, k in args:
            s.add_argument(*n, **k)
        s.set_defaults(f=f)
    ID = A("id", help="the plan entry's id")
    cmd("where", cmd_where, "print the paths of the plan file, the state file and the run registry")
    cmd("status", cmd_status, "one line per running or waiting entry: MOVING (live jobs, working agent), WAITING ON YOU "
        "(the open ask) or STALLED (nothing live, no owner working, no ask), from live sources only",
        A("--json", action="store_true", help="a JSON list of {entry, state, why} (the supervisor's pass reads it)"))
    cmd("owners", cmd_owners, "a JSON list of {entry, status, owner, owner_state, runs} for every entry not done "
        "(the supervisor's RUN_DONE events and the waiter read it)")
    cmd("sweepends", cmd_sweepends, "a JSON list of the ended sweeps recorded on entries, with the steps whose wait names "
        "them (the supervisor's sweep RUN_DONE reads it); --read SITE:NAME gives a sweep's evaluations and best result",
        A("--read", help="SITE:NAME: read this sweep's summary.txt (read only)"))
    cmd("show", cmd_show, "print the entries; with an id, that one entry in full (read an entry this way, never by "
        "grepping plan/plan.yaml)",
        A("id", nargs="?", help="one entry, with its whole evidence, dead ends, quotes and design"),
        A("--compact", action="store_true", help="skip done entries and print only each entry's next step"))
    cmd("add", cmd_add, "add a new entry (running with --decision, waiting on the user with --ask)", ID,
        A("--title", required=True, help="a plain name of the work"),
        A("--question", required=True, help="the question the entry answers"),
        A("--next", required=True, help="the next step"),
        A("--match", required=True, help="comma-separated globs of the runs/sweeps its site work item covers"),
        A("--decision", help="the decision (D<n>) of the user's that authorises it"),
        A("--ask", help="the question for the user it waits on, when no decision authorises it yet"),
        A("--searched", help="with --ask: what was read before asking, and why none of it settles the question"))
    cmd("item", cmd_item, "create or attach the entry's site work item (same id, its match globs)", ID,
        A("--decision", required=True, help="the decision (D<n>) that authorises the item"),
        A("--match", help="comma-separated globs; default the entry's match"))
    cmd("check", cmd_check, "set the entry's done_when shell check (refused if it passes in an empty dir)", ID,
        A("--done-when", required=True, help="shell command, exit 0 = the entry is finished"),
        A("--replace", action="store_true", help="change a done entry's check (it must pass now)"),
        A("--stale", action="store_true", help="an open entry's check names the wrong files: the old one must fail, the new one pass (needs --why)"),
        A("--why", help="with --stale: what in the old check was wrong"),
        A("--before", help="an open entry's check already passes: accepted if it fails at this commit (recorded as checked_before)"))
    cmd("recheck", cmd_recheck, "rerun the done entries' done_when checks with no time limit",
        A("id", nargs="?", help="only this entry"))
    cmd("ref", cmd_ref, "set the entry's notes_ref", ID,
        A("--label", required=True, help="an existing \\label in docs/results.tex"))
    cmd("answer", cmd_answer, "record the user's answer: site decide, then the entry, all or nothing", ID,
        A("--quote", required=True, help="the user's exact words"),
        A("--kind", required=True, choices=KINDS, help="the kind of decision the words make"),
        A("--ask-index", type=int, help="answer this older ask of the entry (index in asks) instead of the open one"),
        A("--set", action="append", metavar="FIELD=VALUE", help="title|question|next=VALUE to change with it "
          "(repeatable)"))
    cmd("unwithdraw", cmd_unwithdraw, "reopen an ask withdrawn by mistake", ID,
        A("--at", required=True, help="the ask's timestamp"), A("--why", required=True, help="why"))
    cmd("withdraw", cmd_withdraw, "withdraw the entry's open question: a decision already in force settles it", ID,
        A("--at", help="the timestamp of the open ask to withdraw (required when several are open)"),
        A("--decision", help="the decision (D<n>) in force that settles the question"),
        A("--why", help="how that decision settles the question"),
        A("--dropped", help="instead of --decision: why the user rejected the question itself (closed, no decision)"),
        A("--next-route", help="required for a 'Permission classifier refusal:' ask: the route tried next and its outcome"),
        A("--set", action="append", metavar="FIELD=VALUE", help="title|question|next=VALUE to change with it "
          "(repeatable)"))
    cmd("ask", cmd_ask, "put an open question for the user on the entry", ID,
        A("--ask", required=True, help="the question, as sent to the user"),
        A("--searched", required=True, help="what was read before asking (CLAUDE.md rules, site decisions) and why "
          "none settles it"),
        A("--prior", required=True, help="sent with the question: his decisions on it, each D<n> with his words "
          "quoted from it (never its covers), or 'no decision'; and the earlier results on it (a results.tex label, "
          "'finding YYYY-MM-DD'), or 'no earlier result'"),
        A("--blocks", help="what in the entry waits on the answer; the rest keeps moving"),
        A("--blocks-steps", metavar="N,N", help="the next steps (numbers) the answer holds, or 'none'; required when "
          "the entry has more than one next step"),
        A("--holds-all", metavar="WHY", help="the whole entry waits on the user; say why nothing else can move"))
    cmd("design", cmd_design, "record the design of the entry's next job (needed, and passed by the design reviewer, "
        "before any submission)", ID,
        *[A("--" + k, required=True, help={
            "question": "the question the job answers",
            "prior": "the prior work on the same question, searched in docs/results.tex, plan show <entry> and site "
                     "decisions --project FA (process, arm, data, quantity names): each with its result and how this "
                     "design differs; or \"none found\" plus the search terms",
            "measure": "the measurement that answers it",
            "check": "how existing data showed the measurement moves with the tested change",
            "fixed": "what is held fixed",
            "control": "the matched control",
            "seeds": "the seeds",
            "outcome": "how the outcome reads as yes and as no"}.get(k)) for k in DESIGN_FIELDS],
        A("--cells", help="the design's cells by axis, 'n: 1,2,3,4; network: lloca, slim'; required when it reruns "
          "or replaces earlier work (every earlier cell kept unless --dropped-by)"),
        A("--dropped-by", metavar="D<n>", help="the decision of Joaquin's whose words drop earlier cells"),
        A("--sources", default="", help="required when --outcome sets a threshold (a bar, ratio, band, count): each "
          "threshold and where it comes from, ';'-separated, e.g. '1.38x <- the control's seed spread (run X)'; "
          "a source is Joaquin's words (quoted), a decision (D<n>), a measured spread or noise, or a cost he set"))
    cmd("design-pass", cmd_design_pass, "the design reviewer's PASS on the latest design (the reviewer runs it)", ID,
        A("--reviewer", required=True, help="the reviewer's note"))
    cmd("design-fix", cmd_design_fix, "the design reviewer's FIX on the latest design (the reviewer runs it)", ID,
        A("--reasons", required=True, help="what must change before the job goes"))
    cmd("design-withdraw", cmd_design_withdraw, "the user rejected the latest unreviewed design in conversation: "
        "mark it withdrawn (no review demanded), citing his recorded decision", ID,
        A("--decision", required=True, help="the recorded decision (D<n>) in which the user rejected it"),
        A("--why", required=True, help="why it is withdrawn"))
    cmd("review", cmd_review, "record the design reviewer the main session launched for a design left without a "
        "verdict", ID, A("--agent", required=True, help="the reviewer subagent's id"))
    cmd("link", cmd_link, "link a clause of a decision's covers to plan work on an entry", A("decision", help="D<n>"),
        A("--clause", required=True, help="the covers clause"), A("--entry", required=True, help="the entry id"),
        A("--step", type=int, help="the entry's step that does it"), A("--done", help="the commit that did it"),
        A("--none", help="why no plan work is needed"))
    cmd("questions", cmd_questions, "every OPEN question to the user across entries, numbered, each in full",
        A("--count", action="store_true", help="print only the number of open asks (asks with no answered_at or withdrawn_at)"))
    cmd("unlinked", cmd_unlinked, "covers clauses of approve/scope decisions in force with no plan link",
        A("--since", help="only decisions said on or after this date"))
    cmd("unanswered", cmd_unanswered, "the user's messages since the open question do not answer it (it stays open)",
        ID)
    cmd("step", cmd_step, "record the step agent launched for a running entry", ID,
        A("--agent", required=True, help="the step subagent's id"),
        A("--next", type=int, help="the number of the next step it takes (needed when the entry holds several)"))
    cmd("run", cmd_run, "record jobs of the entry: registry runs or sweeps", ID,
        A("runs", nargs="*", help="registry run ids (site runs)"),
        A("--sweep", action="append", help="SITE:NAME of a sweep submitted through sweep_manager (repeatable)"),
        A("--next", type=int, help="the number of the next step the jobs belong to (default: the first step)"),
        A("--intermediate", action="store_true", help="the runs are a chain's intermediate jobs (their clean ends "
          "raise no RUN_DONE; `plan wait` names the chain's final job)"))
    cmd("sweeps", cmd_sweeps, "every recorded sweep's state on its site; records the unrecorded ones",
        A("--fresh", action="store_true", help="read the sites now, not the cache"))
    cmd("evidence", cmd_evidence, "add evidence to the entry", ID,
        A("--run", action="append", help="a run id (repeatable)"),
        A("--commit", help="the commit that holds the evidence"),
        A("--path", action="append", help="a repo path (repeatable)"),
        A("--drop", action="append", help="a path no longer evidence (pruned, moved)"))
    cmd("target", cmd_target, "record a batch's wall-time target (the supervisor alerts past 2x it)", ID,
        A("--batch", required=True, help="the batch: a queue's name, or a name for the entry's units matching --units"),
        A("--wall", type=float, required=True, help="the hours the batch should take, start to end"),
        A("--jobs", type=int, required=True, help="the jobs (workers) it runs on"),
        A("--units", help="glob of the item check's units that are this batch (default: a queue of that name)"),
        A("--start", help="ISO time the batch started (default now)"))
    cmd("targets", cmd_targets, "the wall-time targets of the open entries",
        A("--json", action="store_true", help="one JSON list (for the supervisor)"))
    cmd("target-check", cmd_target_check, "exit 0 when a batch of --jobs may go (a target recorded, or few jobs)", ID,
        A("--jobs", type=int, required=True, help="the batch's job count"))
    cmd("collection", cmd_collection, "record how the supervisor collects the entry's cleanly finished runs", ID,
        A("--job", help="glob of the job scripts whose runs are collected (e.g. scripts/job_catalog_v3_short.sh)"),
        A("--args", help="extra arguments of tools/collect_run.py (e.g. '--dest ... --axes TR')"),
        A("--off", action="store_true", help="remove it"))
    cmd("collections", cmd_collections, "the recorded collections of the open entries",
        A("--json", action="store_true", help="one JSON list (for the supervisor)"))
    cmd("set-next", cmd_set_next, "set the entry's next steps: independent pieces of work are separate steps (--also), "
        "never chained with 'then'; each step names the decision it feeds and what each result leads to",
        ID, A("text", help="the next step"),
        A("--also", action=_Seq, help="another independent next step, run in parallel (repeatable); its own --feeds "
                                       "and --if follow it"),
        *WHY_ARGS,
        A("--next", type=int, help="replace only next step N (a step agent's own step), keeping the others"))
    cmd("wait", cmd_wait, "step N waits on something outside the turn: noted, never demanded, until unwait", ID,
        A("n", type=int, help="the step"), A("--on", required=True, help="what it waits on: run ids, or any text; a "
          "text with no run id that starts with a date (YYYY-MM-DD[THH:MM], UTC) or has one after 'on or after', "
          "'until', 'not before' or 'the date' is a date wait, quiet until then"))
    cmd("unwait", cmd_unwait, "step N no longer waits", ID, A("n", type=int, help="the step"))
    cmd("leave-check", cmd_leave_check, "an owner's last check before ending its turn: every next step in flight, "
        "waited on or held", ID)
    cmd("add-next", cmd_add_next, "add an independent next step to the entry", ID, A("text", help="the step"),
        *WHY_ARGS)
    cmd("drop-next", cmd_drop_next, "remove next step N (finished, nothing follows it)", ID,
        A("n", type=int, help="the step's number"))
    cmd("owner", cmd_owner, "record the entry's owner (one agent for all its work), its state or its context", ID,
        A("--agent", help="the owner subagent's id (a new owner only when the previous one is not working)"),
        A("--state", choices=OWNER_STATES, help="working | stopped | closed | closing (told to close: its successor launches at once)"),
        A("--context", type=int, help="the owner's context in tokens (tools/agent_context.py)"))
    cmd("handoff", cmd_handoff, "the owner's hand-off before it closes (the next owner starts from it)", ID,
        A("--state", help="where the work stands (required)"), A("--decisions", help="what was decided, and why"),
        A("--ruled-out", help="what was ruled out"), A("--running", help="what is in flight, or 'none' (required)"),
        A("--files", help="the files that matter"),
        A("--unsent", help="what outside the turn holds a submission the state names as next (else it is refused)"))
    cmd("sent", cmd_sent, "mark a finding that answers Joaquin as sent to him, or deferred with a reason (plan next "
        "and the Stop gate list it until then)", ID,
        A("--at", help="the finding's time as plan show prints it, YYYY-MM-DDTHH:MM"),
        A("--fig", help="a figure png listed as UNSENT: deferred with --deferred"),
        A("--in", dest="into", help="the UTC minute of the main session's message to Joaquin that carried it"),
        A("--deferred", help="why it does not go to Joaquin"))
    cmd("heard", cmd_heard, "map a message of Joaquin's to where it sits on the plan (owner close, compaction)",
        A("--said", required=True, action="append", help="the message's minute, YYYY-MM-DDTHH:MM UTC (repeatable: "
          "several messages mapped the same way)"), A("--entry"),
        A("--step", type=int, help="an open step of the entry"), A("--done", help="the commit that did it"),
        A("--ask", action="store_true", help="the entry's open question to him holds it"),
        A("--answer", help="the minute of the reply that answered it"),
        A("--none", metavar="WHY", help="it asks for nothing (why)"))
    cmd("finding", cmd_finding, "a finding about the work itself (a compaction inside an owner's turn)", ID,
        A("--text", required=True, help="the finding"))
    cmd("describe", cmd_describe, "the entry's objective, the mechanism it tests and the expected outcome", ID,
        A("--objective"), A("--mechanism"), A("--expected"))
    cmd("intent", cmd_intent, "record Joaquin's words on the entry (a request, a correction, a reference he gave); "
        "every brief of it starts with them", ID, A("--quote", required=True, help="his exact words"),
        A("--ref", help="a file he gave as the model (a figure, a table)"),
        A("--rejects", help="a script or file his words reject (send_check refuses figures it drew)"))
    cmd("setup", cmd_setup, "the entry's setup record (D778 (a)): how its runs are set up, each line with the "
        "file:line it was read from, checked once by a fresh agent; every brief starts from it", ID,
        A("--line", action="append", help="one fact of the setup (arms, loss and heads, schedule, checkpoint rule, "
          "what is kept, what the test metric reads); repeatable, each with its --src"),
        A("--src", action="append", help="path:line or path:first-last the line was read from (repo-relative or absolute)"),
        A("--replace", type=int, metavar="N", help="replace line N with the one --line/--src given"),
        A("--drop", action="append", metavar="N", help="drop line N (repeatable)"),
        A("--checked-by", help="the fresh agent that checked every line against its source (not the owner)"),
        A("--wrong", action="append", metavar="'N: why'", help="with --checked-by: a line the checker found wrong"))
    cmd("brief", cmd_brief, "the owner's brief of the entry (plan/step_prompt.txt filled)", ID,
        A("--add", help="the main session's narrowing (it never overrides the rules block)"),
        A("--part", action="append", help="instead of --add: one task of the main session's addition (repeatable); "
          "parts run in parallel, each handed back as its own report"),
        A("--after", action="append", metavar="I:J", help="part I waits on part J (needs its --reads)"),
        A("--reads", action="append", help="the output of part J that part I reads (one per --after)"),
        A("--quote", action="append", help="Joaquin's words the narrowing serves, verbatim (repeatable); checked "
          "against his messages and placed first"),
        A("--mechanical", metavar="STEP", help="instead: a mechanical-worker's brief for this one step "
          "(plan/mechanical_prompt.txt, D213)"))
    cmd("dead-end", cmd_dead_end, "record something tried that did not work", ID,
        A("--tried", required=True, help="what was tried"), A("--why", required=True, help="why it failed"),
        A("--next", help="the next attempt, added as a next step (with its --feeds and --if, as add-next)"),
        A("--asked", action="store_true", help="instead of --next: an open plan ask to Joaquin carries the work on"),
        *WHY_ARGS)
    cmd("continuous", cmd_continuous, "mark the entry continuous, with the user's words asking for it", ID,
        A("--quote", required=True, help="the user's words"))
    cmd("next", cmd_next, "what can move now (exit 1 while a listed step is not launched)",
        A("--prompts", action="store_true", help="print each step agent's exact prompt"))
    cmd("done", cmd_done, "close the entry: done_when passes and the write-up is committed", ID,
        A("--writeup", required=True, help="the commit of the write-up"),
        A("--override-runs", metavar="WHY", help="close despite runs in an unknown or unreadable state; say why"),
        A("--record", help="setup entries: the file that is their record (CLAUDE.md, a tool), changed by the write-up"))
    cmd("kind", cmd_kind, "mark the entry setup (its record may be CLAUDE.md or a tool) or work (written up in "
        "docs/results.tex)", ID, A("kind", choices=("setup", "work"), help="setup or work"))
    cmd("view", cmd_view, "render the open entries as the plan block of docs/results.tex",
        A("--write", action="store_true", help="write it into docs/results.tex instead of printing"))
    cmd("claims", cmd_claims, "the claims check of trunk since the last verified commit, no time limit",
        A("--verified", action="store_true", help="print the last verified commit and run nothing"))
    cmd("reopen", cmd_reopen, "a done entry back to running", ID, A("--why", required=True, help="why it reopens"))
    cmd("commit", cmd_commit, "commit plan/plan.yaml when a write left it uncommitted")
    cmd("redact", cmd_redact, "replace values that must stay out of git (D808) in every string of the plan; the "
        "patterns and the originals stay in gitignored files",
        A("--patterns", required=True, help="a gitignored JSON file of [regex, replacement] pairs"),
        A("--why", required=True, help="why these values leave the plan"))
    a = p.parse_args(argv)
    COMMAND[:] = [a.cmd] + ([a.id] if getattr(a, "id", None) else [])
    return a.f(a) or 0


if __name__ == "__main__":
    sys.exit(main())
