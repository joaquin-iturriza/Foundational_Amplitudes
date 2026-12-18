#!/usr/bin/env python3
"""Stop guard (setup redesign, D121): the one check that work is moving. It replaces the idle-work parts of
ledger_guard, plan_guard, continuous_guard and slurm_waiter_guard. The turn cannot end while
  - `plan next` lists a step not launched for a running entry (each of its independent next steps counted on its
    own): a run of it ended, or it has nothing in flight, or
    its latest design has had no verdict for 30 min with its step agent gone (the fallback: the step agent runs
    the design reviewer itself). Never demanded, a note for plan next: a step whose recorded step agent is still
    working (whenever it started), and a step the entry's open question holds (plan ask --blocks-steps, or the step
    numbers its --blocks text names). A refusal is only for what the turn can do (the user, 2026-10-29: "if it's not
    possible to do in any way, then it shouldn't be a hook, or at least not a hook that prevents the end of the
    turn");
  - never blocking: the user wrote after a question an entry waits on. Whether it answers is the main session's call
    through `plan next`, which lists it on every wake until plan answer or plan unanswered: a block put a non-answer on
    the user's screen at every message (the user, 2026-10-26: "Me not answering a question from you it's not you not
    answering a question from me, why would it need to retrigger you");
  - an entry has an open question (waiting, or running with the question blocking part of it) but no message sent to
    the user carries it (from 15 min before the ask on);
  - an entry is held by anything but a hold or forbid in force that names it;
  - a running entry has no approval in force naming it;
  - once, at one stop (checks of history): a step recorded in the state file is not a real step agent of its entry; a
    quote is not the words its decision recorded about that entry (covers as recorded), at that time, after what it
    answers; an answered question was asked again in a message since the previous stop (quoted text left out);
  - never blocking, a note: a done entry no longer passes what plan done checked (plan next suggests plan reopen);
  - numbers committed to docs/results.tex on trunk since the last verified commit fail tools/verify_claims.py (the
    gate on the numbers, a check of state; the git hooks only catch a problem earlier);
  - a site event is open;
  - never blocking, a note (2026-12-04): a table of measured results in a message, a question answered and asked again, a log event acked without an agent;
  - never blocking, a note: every live entry waits on the user (waiting_user with holds_all, or running with an open question whose `blocks`
    names every next step) while no `site supervise` process for FA runs (/proc, as the turn ends): nothing would
    move until the user came back (2026-10-29, 7 hours idle after the supervisor was stopped);
  - a sweep on a site, live or just submitted, that no entry records and that fits several running entries (one that
    fits a single entry is recorded on it here, with a note: plan.reconcile_sweeps).
An item check that cannot reach its site counts as in flight and is reported as a note, never as a block.
It fails closed: an error in the check blocks too. Env for tests: see tools/plan.py, and PLAN_EVENTS_CMD."""
import datetime as dt, json, os, re, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "tools"))


def open_events():
    import plan
    r = subprocess.run(shlex.split(plan.ENV.get("PLAN_EVENTS_CMD", "site events --project FA")),
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError("site events failed: " + (r.stderr or r.stdout)[-300:])
    return [l.strip() for l in r.stdout.splitlines() if re.match(r"\s*E\d+\s", l)]


BUDGET_S = 270            # all checks that reach out end within this; the hook is registered with 300 s
BUDGET_TEST = "PLAN_BUDGET"   # a shorter budget, honoured only under PLAN_TEST=1 (tests)
QUOTED = re.compile(r"\u201c[^\u201d]*\u201d|\"[^\"\n]*\"|`[^`\n]*`|^\s*>.*$", re.M)


def own_questions(text):
    """The sentences a message itself asks: quoted text (a question cited in a status message) is left out."""
    return [q.strip() for q in re.findall(r"[^.!?\n]*[.!?]?", QUOTED.sub(" ", text)) if q.strip().endswith("?")]


def route_events(refuse, routed):
    """(refusals, notes) of the open events no running entry's owner covers (D399 (1)): one handed to an agent this
    turn (`routed`, ids named in a SendMessage or Agent prompt) is a note until that agent acks it; any other names
    who acts: a mechanical-worker for a log-reading event or a hook incident, the owner for READY, else whoever it
    reaches explains and acks."""
    out, notes = [], []
    for ev in refuse:
        w = ev.split() + [""] * 7
        e, kind = w[2], w[6]
        if e in routed:
            notes.append("%s handed to an agent this turn (a note until it acks)" % e)
        elif kind in LOG_KINDS or (kind == "ALERT" and "HOOK INCIDENT" in ev):
            out.append(ev + "  -> launch a mechanical-worker whose brief names %s: it reads the log, fixes or explains, "
                       "and acks" % e)
        elif kind == "READY":
            out.append(ev + "  -> its entry's owner analyses and writes it up (resume or launch the owner, naming %s)" % e)
        else:
            out.append(ev + "  -> explain it and ack it (`site ack %s --note ...`), or hand it to the agent its fix "
                       "needs" % e)
    return out, notes


def supervisor_running():
    """A live `site supervise` process for FA (or for every project): /proc/<pid>/cmdline, argv split on NUL. Tests
    point PLAN_PROC at a fake /proc."""
    import plan, glob
    for f in glob.glob(os.path.join(plan.ENV.get("PLAN_PROC", "/proc"), "[0-9]*", "cmdline")):
        try:
            argv = [x for x in open(f, "rb").read().decode(errors="replace").split("\0") if x]
        except OSError:
            continue
        i = next((i for i, x in enumerate(argv) if os.path.basename(x) == "site"), None)
        if i is None or "supervise" not in argv[i + 1:]:
            continue
        rest = argv[i + 1:]
        proj = next((rest[j + 1] for j, x in enumerate(rest[:-1]) if x == "--project"), None) or \
            next((x.split("=", 1)[1] for x in rest if x.startswith("--project=")), None)
        if proj in (None, plan.PROJECT):
            return True
    return False


def waits_on_user(e):
    """The entry cannot move without the user: waiting_user (holds_all), or running with an open question whose
    `blocks` names every one of its next steps."""
    import plan
    if e.get("status") == "waiting_user":
        return True
    if e.get("status") != "running" or not plan.open_question(e) or not (e.get("blocks") or e.get("blocks_steps")):
        return False
    return set(plan.step_keys(e)) <= plan.blocked_steps(e)


def problems():
    """(blocks, once): blocks stand until fixed through the plan CLI or a commit; `once` are checks of history
    (a quote, a recorded step, an answered question asked again), reported at one stop and then not again."""
    import plan, time
    plan.DEADLINE[0] = time.monotonic() + float(plan.ENV.get(BUDGET_TEST, BUDGET_S))
    unrecorded = plan.reconcile_sweeps()              # first: a sweep it records on an entry counts below
    d, st = plan.load()
    msgs = plan.messages(plan.oldest_open(d, st))     # from the oldest open question, or the previous re-ask scan
    out, once = list(unrecorded), []
    if plan.owner_mode():                             # switch-over D: one owner per entry, no demand per step or run
        out += owner_problems(d, st, msgs)
    # each unlaunched next step counts on its own: an entry with independent next steps lists every free one
    for e, why, launched, k in ([] if plan.owner_mode() else plan.next_steps_keyed(d, st, msgs=msgs)):
        if launched or e.get("status") == "waiting_user":     # the user wrote after a question: plan next only
            continue
        if why.startswith("design to review"):
            out.append("%s: %s (plan next --prompts gives its prompt; subagent_type design-reviewer, then plan review "
                       "%s --agent <subagent id>)" % (e["id"], why, e["id"]))
            continue
        out.append("%s%s: %s%s" % (e["id"], "" if k is None else " step %d" % k, why,
                                   "; launch its step agent (plan next --prompts, then plan step %s --agent <subagent "
                                   "id>%s)" % (e["id"], "" if k is None else " --next %d" % k)
                                   if e.get("status") == "running" else ""))
    sent = [(ts, text) for ts, role, text in msgs if role == "assistant"]
    # no wording check that an open ask was sent (D562: 53 of 78 refusals 11-09..25 were asks already sent in other
    # words); `plan next` lists every open ask with its age on each wake (OPEN lines, step 34)
    for e in d["entries"]:
        if e.get("status") == "running":
            why = plan.approval_problem(e)
            if why:
                out.append("%s runs, but %s" % (e["id"], why))
        for q in e.get("quotes") or []:
            why = plan.quote_problem(q, e["id"])
            if why:
                once.append("%s: a quote on it is not the user's recorded words: %s" % (e["id"], why))
        if e.get("status") == "held":
            dd = plan.decision(e.get("hold_decision"))
            if not dd or not dd["in_force"] or dd["kind"] not in ("hold", "forbid") or not plan.covers_name(dd, e["id"]):
                out.append("%s is held by %s, which is not a hold in force that names it" % (
                    e["id"], e.get("hold_decision")))
    mark = plan.asks_mark(st)                         # only messages since the previous scan
    for e, x in plan.answered_asks(d):
        t1 = max(plan.parse(x["answered_at"]), mark)
        again = [ts for ts, text in sent if ts > t1 and any(plan.overlap(x["ask"], q) for q in own_questions(text))]
        if again:
            plan.NOTES.append("a question answered on %s (%s, %s) was asked again at %s" % (
                x["answered_at"][:16], e["id"], x.get("decision"), again[-1].isoformat()[:16]))
    once += ["a step recorded on %s is not valid (%s); it does not count, record steps only through plan step" % (
        eid, why) for eid, stp, why in plan.bad_steps(st)]
    for e, why in plan.done_problems(d, st):
        plan.NOTES.append("%s is marked done but %s: plan reopen %s --why ..., or fix it (see plan next)" % (
            e["id"], why, e["id"]))
    live = [e for e in d["entries"] if e.get("status") in ("running", "waiting_user")]
    # Everything waits on the user: no turn can move it, and restarting the watch is not the turn's to do (it can go
    # against the user's stop, 2026-10-29). A note for plan next, never a refusal.
    if live and all(waits_on_user(e) for e in live) and not supervisor_running():
        plan.NOTES.append("every live entry waits on the user (%s) and `site supervise` is not running: nothing moves until "
                   "they answer. Start it in the background (`site supervise --project FA`), and take what does not "
                   "need the answer: a question a decision in force settles is withdrawn (plan withdraw), a part that "
                   "can move is a next step of its own (plan add-next)" % ", ".join(e["id"] for e in live))
    out += plan.claims_problems()
    # an event on an entry whose step agent is still working is that agent's to ack: blocking on it only bounces the
    # main session while the agent reads the logs (2026-10-26, eight failed regeneration parts)
    if plan.owner_mode():                             # a running entry's events are its owner's (owner_problems)
        working = {e["id"] for e in d["entries"] if e.get("status") == "running"}
        refuse, wait = split_events(open_events(), working)
        wait = []
    else:
        working = {e["id"] for e in d["entries"] if plan.step_working(st, e["id"], plan.now())}
        refuse, wait = split_events(open_events(), working)
    # routed in this turn or an earlier one still in the transcript's tail: a worker sent to an event of no entry is
    # not booked as an owner, so a later wake must not ask for a second one (repo-reviewer 2026-11-11)
    import stop_conditions as sc_
    more, routed = route_events(refuse, routed_ids(sc_._tail_records(TURN_INP.get("transcript_path") or ""))
                                if TURN_INP else set())
    out += more
    plan.NOTES.extend(wait + routed)
    return out, once, st


TAIL_BYTES = 24 * 2 ** 20     # the main transcript's tail read for this turn's calls (the file passes 400 MB)
NOTIF = re.compile(r"<task-notification>.*?<task-id>(\w+)</task-id>.*?<status>(\w+)</status>", re.S)


def turn_owner_events(path, since):
    """[(time, kind, agent, entry)] from the main transcript's records after `since`: 'resumed' (a SendMessage to an
    agent), 'stopped' (a task-notification saying the agent completed, failed or was killed), 'launched' (an Agent
    launch whose prompt records itself as an entry's owner, `plan.py owner <entry> --agent`). The records a turn
    writes before its Stop hook runs, so the check does the bookkeeping the turn already acted on."""
    try:
        f = open(path, "rb")
    except (OSError, TypeError):
        return []
    with f:
        f.seek(0, 2)
        start = max(0, f.tell() - TAIL_BYTES)
        f.seek(start)
        lines = f.read().decode(errors="replace").splitlines()
        return owner_events_of(lines[1:] if start else lines, since)     # a cut first line only when seeking


def owner_events_of(lines, since):
    """turn_owner_events on transcript lines."""
    import plan
    out, seen, sent, queued = [], set(), {}, {}
    for ln in lines:
        try:
            m = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(m, dict):
            continue
        ts = plan.parse(m.get("timestamp"))
        if not ts or ts <= since:
            continue
        c = (m.get("message") or {}).get("content") if isinstance(m.get("message"), dict) else m.get("content")
        if m.get("type") == "assistant" and isinstance(c, list):
            for x in c:
                if isinstance(x, dict) and x.get("type") == "tool_use" and x.get("name") == "SendMessage":
                    to = (x.get("input") or {}).get("to")
                    if isinstance(to, str) and re.fullmatch(r"a[0-9a-f]{16}", to):
                        out.append((ts, "resumed", to, None))
                        sent[x.get("id")] = (to, ts)
        r = m.get("toolUseResult")
        for x in c if isinstance(c, list) else []:
            if isinstance(x, dict) and x.get("type") == "tool_result" and x.get("tool_use_id") in sent \
                    and "queued for delivery" in json.dumps(x.get("content")):
                queued[sent[x["tool_use_id"]][0]] = sent[x["tool_use_id"]][1]   # an agent ending first is resumed with it
        if isinstance(r, dict) and r.get("agentId") and r.get("status") == "async_launched":
            k = re.search(r"plan\.py owner (\S+) --agent", r.get("prompt") or "")
            if k:
                out.append((ts, "launched", r["agentId"], k.group(1)))
        if m.get("type") == "queue-operation" and m.get("operation") != "enqueue":
            continue                  # a 'remove' (absorbed mid-turn) is written later, after the turn may resume it
        text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict)) \
            if isinstance(c, list) else ""
        for block in re.findall(r"<task-notification>.*?</task-notification>|<task-notification>.*", text or "", re.S):
            for agent, status in NOTIF.findall(block):
                key = re.search(r"<tool-use-id>(\S+?)</tool-use-id>", block)
                key = key.group(1) if key else block[:300]
                if status in ("completed", "failed", "killed", "stopped") and key not in seen:
                    seen.add(key)     # one notification, written at its arrival and again when it wakes the turn
                    out.append((ts, "stopped", agent, None))
    # a stop written after a queued message is interim: the message resumes the agent (its result record may come later)
    out = [o for o in out if not (o[1] == "stopped" and o[2] in queued and o[0] > queued[o[2]])]
    return sorted(out, key=lambda x: x[0])


def bookkeep_owners(path):
    """Record on the plan what this turn already did about owners (2026-10-31, Joaquin's approval of "1 2 and 3"): an
    owner it resumed with SendMessage is working, an owner whose notification says it ended is stopped, an owner it
    launched is recorded (if the entry has no working owner). Returns the notes of what was recorded."""
    import plan
    t = plan.now()
    evs = turn_owner_events(path, t - dt.timedelta(minutes=plan.STEP_MIN))
    if not evs:
        return []
    notes = []
    with plan.transaction() as (d, st):
        for ts, kind, agent, eid in evs:
            for e in d["entries"]:
                o = plan.owner_of(e)
                if kind == "launched":
                    if e["id"] != eid or e.get("status") != "running" or (o and o["agent"] == agent):
                        continue
                    if o and plan.owner_state(e, t) == "working":
                        continue
                    e["owner"] = {"agent": agent, "state": "working", "since": ts.isoformat(),
                                  "state_at": ts.isoformat()}
                    notes.append("%s: owner %s recorded from its launch" % (e["id"], agent))
                    continue
                if not o or o["agent"] != agent or o.get("state") == "closed":
                    continue
                if plan.parse(o.get("state_at")) and plan.parse(o["state_at"]) >= ts:
                    continue
                o["state"] = "working" if kind == "resumed" else "stopped"
                o["state_at"] = ts.isoformat()
                notes.append("%s: owner %s recorded %s (%s at %s)" % (e["id"], agent, o["state"], kind,
                                                                      ts.isoformat()[11:16]))
    return notes


def owner_problems(d, st, msgs):
    """Switch-over D (agent redesign D6): a running entry with something to do and no live or stopped owner is a
    refusal (launch); an open event of an entry whose owner is stopped, neither resumed nor launched this turn, is a
    refusal (resume); a design without a verdict, as before. A working owner, an owner stopped while its jobs run and
    an owner past the context threshold are notes."""
    import plan
    out = []
    for e, act, agent, why in plan.owner_actions(d, st, msgs=msgs, events=plan.events_by_item(strict=True)):
        if act == "close":
            plan.NOTES.append("%s: close its owner %s: %s" % (e["id"], agent, why))
        elif act == "resume":
            out.append("%s: resume its owner %s (SendMessage): %s" % (e["id"], agent, why))
        elif act == "launch":
            o = plan.owner_of(e) or {}
            at = plan.parse(o.get("state_at"))
            # 2026-12-08: closing owners left two entries without a successor for 2 h; plan next lists the launch at once
            if agent and o.get("state") == "closing" and at and (plan.now() - at).total_seconds() < 600:
                plan.NOTES.append("%s: owner %s is closing: launch its successor within 10 min: %s" % (e["id"], agent, why))
                continue
            out.append("%s: no live owner: %s" % (e["id"], why))
        else:
            out.append("%s: %s (plan next --prompts gives its prompt; subagent_type design-reviewer, then plan review "
                       "%s --agent <subagent id>)" % (e["id"], why, e["id"]))
    return out


def split_events(lines, working):
    """(refusals, notes) of the open events (lines of `site events`): an event of an entry whose step agent is
    launched and working is that agent's to ack, a note (waits on the agent); any other open event is the turn's."""
    refuse, wait = [], []
    for ev in lines:
        w = ev.split()
        if len(w) > 5 and w[5] in working:
            wait.append("event %s is the working step agent's of %s to ack (a note, never a refusal)" % (w[0], w[5]))
        else:
            refuse.append("open event: " + ev)
    return refuse, wait


# What refused at this Stop, {condition: core}, printed for the dispatcher (dispatch.py): a loop disables only the
# non-core conditions that refused, as plan_check.py:<condition> in disabled.json. Core conditions can never be disabled:
# the armed waiter and live supervisor (ledger), a running entry without an owner, open events handed to no agent, and
# everything else problems() refuses on (an unlisted refusal is core).
CORE = {"ledger", "plan_state"}
REFUSED = {}


def stop_conditions(inp, refused):
    """(refusals, notes) of the Stop conditions taken over from the standalone hooks (stop_conditions.py); each is
    skipped while its own hook is still registered for Stop (before switch-over B), so nothing is asked twice."""
    import plan
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stop_conditions as sc
    repo = plan.ENV.get("PLAN_ROOT") if plan.ENV.get("PLAN_TEST") == "1" else sc.REPO
    bad, notes = [], []
    hooks = os.path.join(repo, ".claude", "hooks")
    parts = [("figure_pair_guard.sh", "figure_pairs", lambda: sc.figure_pairs(repo)),
             ("context_guard.py", "context", lambda: sc.context(inp, repo)),
             (None, "ledger", lambda: sc.ledger(repo, plan.SITE) if (plan.ENV.get("PLAN_TEST") == "1" or sc.ledger_deferred())
              else ([], [])),                       # LEDGER_MARK: ledger: site guard --stop (supervisor, armed waiter)
             (None, "waiter", lambda: sc.waiter(inp)),
             (None, "incidents", lambda: sc.incidents(hooks))]
    for hook, cond, f in parts:
        if hook and sc.registered_at_stop(hook, repo):
            continue
        if cond not in CORE and sc.disabled("plan_check.py:" + cond, hooks):
            continue
        b, n = f()
        if b:
            REFUSED[cond] = cond in CORE
        bad += b
        notes += n
    # no reply check at Stop (D562 audit: a model's reading of whether the reply answers; 2 of its 3 refusals
    # misfired and it was disabled from 2026-11-09, I-edf7c73a)
    return bad, notes


TABLE_MSG = ("PLAN CHECK: a table of measured results went to Joaquin (Joaquin 2026-11-12: \"I don't want tables I need "
             "plots\"). A result goes as its plot, with a caption saying what it shows and at most one or two numbers in a "
             "sentence; a figure sent beside the table does not make the table pass. Who acts: the entry's owner draws "
             "it with a committed tool (SendMessage it the question); you send the file it returns (SendUserFile). "
             "Rewrite the message without the table.")
_ROW, _SEP = re.compile(r"^\s*\|.*\|\s*$"), re.compile(r"^\s*\|[\s:|-]+\|\s*$")
# a measured quantity opens its cell: a decimal, a power of ten, or a number with a unit or ratio (0.25, 1.5e-3, 3×10⁻⁷,
# 12%, 72 s, 254M, 120×, about 0.8); bare counts ("18", "0 / 34", "20 of 200"), clock times and prose cells that
# mention a number are bookkeeping: the audit and timeline tables of 2026-11-11 (main session 14:43, 15:09, 19:03)
_RESULT = re.compile(r"^(?:about\s+|~\s*|≈\s*|[<>±+\-−]\s*)?(?:\d*\.\d+|\d+(?:\.\d+)?\s*(?:[eE][-+−]?\d+|[×x]\s*10)|"
                     r"\d+(?:[.,]\d+)?\s*(?:%|×|x\b|s\b|min\b|h\b|dex\b|[kMG]\b))")


_IDCOL = re.compile(r"limit|\bids?\b|run\b|path|commit|setting|config", re.I)
_SIZE = re.compile(r"^[\d.,]+\s*[kMGT]i?B\b")   # a file size (11.8 GB) is storage bookkeeping, not a result


def _turn(inp):
    """(the records of this turn, its last assistant text)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stop_conditions as sc
    recs = sc._tail_records(inp.get("transcript_path") or "")
    start = 0
    for i, r in enumerate(recs):
        if sc.turn_of([r])[0]:
            start = i + 1
    turn = recs[start:]
    return turn, sc.turn_of(turn)[1] or inp.get("last_assistant_message") or ""


def _tool_uses(turn, name=None):
    for r in turn:
        c = (r.get("message") or {}).get("content")
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_use" and (name is None or b.get("name") == name):
                yield b


def _has_result_table(text):
    """A markdown table with a body cell opening with a measured quantity (_RESULT)."""
    lines = text.splitlines()
    for i in range(len(lines) - 1):
        if _ROW.match(lines[i]) and _SEP.match(lines[i + 1]):
            heads = [h.strip() for h in lines[i].strip().strip("|").split("|")]
            for l in lines[i + 2:]:
                if not _ROW.match(l):
                    break
                cells = l.strip().strip("|").split("|")
                # a column of limits, ids, paths, commits or settings holds no measurement (time limits, 2 h, run ids)
                if any(_RESULT.match(c.strip()) and not _SIZE.match(c.strip())
                       and not (k < len(heads) and _IDCOL.search(heads[k])) for k, c in enumerate(cells)):
                    return True
    return False


def result_table(inp):
    """[TABLE_MSG] when any text the main session wrote this turn has a markdown table of measured results, whatever
    figure went with it (2026-11-12: tables sent as the body with the figures attached); else []."""
    turn, last = _turn(inp)
    # a refusal for a table already in the turn is cleared by a later message without one: only texts after it count
    cut = max([i + 1 for i, r in enumerate(turn) if "a table of measured results went to Joaquin" in json.dumps(r)
               and "Stop hook feedback" in json.dumps(r)] or [0])
    texts = [b.get("text") or "" for r in turn[cut:] if r.get("type") == "assistant"
             for b in ((r.get("message") or {}).get("content") or []) if isinstance(b, dict) and b.get("type") == "text"]
    return [TABLE_MSG] if any(_has_result_table(t) for t in texts + [last]) else []


LOG_KINDS = ("RUN", "GAP", "OVERRUN")      # events whose fix starts with reading a run's log
_QUOTES = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")   # quoted text is data: a commit message naming `site ack`
_ACK = re.compile(r"\bsite\s+ack\s+((?:E\d+[\s,]*)+)")


def routed_ids(turn):
    """Event ids (E<n>) this turn handed to an agent: named in a SendMessage or in an Agent launch's prompt."""
    out = set()
    for b in _tool_uses(turn):
        if b.get("name") in ("SendMessage", "Agent"):
            out |= set(re.findall(r"\bE\d+\b", json.dumps(b.get("input") or {})))
    return out


def bare_acks(inp, kinds=None):
    """D399 (1): the main session acked, this turn, an event whose fix means reading a log without handing it to an
    agent; the refusal lines. `kinds` {E<n>: kind}, read from site only when the turn acked something."""
    turn, _ = _turn(inp)
    acked = [e for b in _tool_uses(turn, "Bash") for grp in _ACK.findall(_QUOTES.sub("''", (b.get("input") or {}).get("command") or ""))
             for e in re.findall(r"E\d+", grp)]
    if not acked:
        return []
    kinds = event_kinds() if kinds is None else kinds
    routed = routed_ids(turn)
    bare = [e for e in dict.fromkeys(acked) if kinds.get(e) in LOG_KINDS and e not in routed]
    if not bare:
        return []
    return ["%s acked by you, not by the agent that reads the log: an event whose fix means reading a log goes to "
            "its entry's owner (SendMessage naming it; a RUN event first through the lab route `plan next` prints), or to "
            "a mechanical-worker when the entry has no live owner "
            "(Agent, its brief naming it); send each there now to read the log and confirm or redo the ack" %
            ", ".join("%s (%s)" % (e, kinds[e]) for e in bare)]


def event_kinds():
    """{E<n>: kind} of the project's recent events (open or acked), from `site events --all`."""
    import plan
    r = subprocess.run(shlex.split(plan.ENV.get("PLAN_EVENTS_ALL_CMD", "site events --project FA --all --limit 2000")),
                       capture_output=True, text=True, timeout=60)
    out = {}
    for l in r.stdout.splitlines():
        w = l.split()
        if len(w) > 4 and re.fullmatch(r"E\d+", w[0]):
            out[w[0]] = w[4]
    return out


ASK_CMD = re.compile(r"plan\.py\s+(?:ask|answer|withdraw|unanswered)\b")


def recorded_ask_texts(d):
    """Every question text the plan records: each entry's open ask and its asked history."""
    return [str(x) for e in d["entries"] for x in [e.get("ask")] + [a.get("ask") for a in e.get("asks") or []] if x]


def unrecorded_questions(inp, d=None, turn=None):
    """2026-12-04: a question to Joaquin put inside a status list was never recorded, and nothing caught it. A sentence
    of this turn's message to him ending in '?' (quoted text left out: own_questions), with no
    `plan.py ask|answer|withdraw|unanswered` in the turn and no recorded question sharing its words (plan.overlap), is
    listed. A NOTE for plan next, never a refusal: whether a recorded ask is the same question is wording (replay of
    12-03/12-04: 17 such turns, among them asks recorded in other words, "Go?" for a recorded GPU-budget ask)."""
    import plan
    if turn is None:
        turn, last = _turn(inp)
    texts = [b.get("text") or "" for r in turn if r.get("type") == "assistant"
             for b in ((r.get("message") or {}).get("content") or []) if isinstance(b, dict) and b.get("type") == "text"]
    qs = [q for t in texts if t.lstrip().startswith("Joaquin") for q in own_questions(t)]
    if not qs or any(ASK_CMD.search((b.get("input") or {}).get("command") or "") for b in _tool_uses(turn, "Bash")):
        return []
    d = plan.load()[0] if d is None else d
    asks = recorded_ask_texts(d)
    left = [q for q in dict.fromkeys(qs) if not any(plan.overlap(a, q) or plan.overlap(q, a) for a in asks)]
    return ["a question to Joaquin that may have no plan record (record it: python3 tools/plan.py ask <entry> ...): %s"
            % " | ".join(q[:200] for q in left)] if left else []


def _with_notes(res):
    """The refusals of a (refusals, notes) check; its notes go to plan next."""
    import plan
    plan.NOTES.extend(res[1])
    return res[0]


OPENER_STATE = {}
TURN_INP = {}


def report_once(st, once):
    """The `once` messages not reported at an earlier stop; records them and the end of this re-ask scan."""
    import plan
    seen = list(st.get("_reported") or [])
    new = [m for m in once if m not in seen]
    plan._set_state("_reported", (seen + new)[-500:])
    plan._set_state("_asks_scanned", plan.now().isoformat())
    return new


SUBMIT_LINE = re.compile(r"\brun ((?:FA|amplitude_dsi)-[a-z0-9]+-[0-9a-f]{8})  \(")   # site submit / site run --job print it
LIVE_DAYS = 7


def started_runs(inp):
    """Run ids the stopping agent submitted: the `  run <id>  (` line that `site submit` and `site run --job --item`
    print, read from its own transcript (a fact of the submission, never a command's wording)."""
    t = inp.get("agent_transcript_path")
    if not t and inp.get("transcript_path") and inp.get("session_id"):
        t = os.path.join(os.path.dirname(inp["transcript_path"]), inp["session_id"], "subagents",
                         "agent-%s.jsonl" % inp["agent_id"])
    try:
        lines = open(t, errors="replace").readlines() if t else []
    except OSError:
        return set()
    subs, out = set(), set()     # only the output of its own `site submit` / `site run` calls (not a grep of others')
    for line in lines:
        try:
            content = (json.loads(line).get("message") or {}).get("content") or []
        except ValueError:
            continue
        for c in content if isinstance(content, list) else []:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use" and re.search(r"(?:^|[;&|(]\s*|\s)site\s+(?:submit|run)\b",
                                                         str((c.get("input") or {}).get("command") or "")):
                subs.add(c.get("id"))
            elif c.get("type") == "tool_result" and c.get("tool_use_id") in subs:
                out |= set(SUBMIT_LINE.findall(json.dumps(c.get("content"))))
    return out


def closing_with_handoff(plan, e, aid):
    """An owner at the close line (CONTEXT_CLOSE) that wrote its hand-off in the last 2 h ends as asked: the next owner
    continues from the hand-off (2026-12-14: loop_r's owner, 311k, hand-off written, was refused twice for step 10, which
    waited on a question it could not record, and the gate was disabled)."""
    try:
        w = plan.parse((e.get("handoff") or {}).get("written"))
        c = plan.agent_context(aid) or {}
        return bool(w) and (plan.now() - w).total_seconds() < 7200 and (c.get("tokens") or 0) >= plan.CONTEXT_CLOSE
    except Exception:
        return False


def leave_check(inp):
    """SubagentStop (D337): the only check at an agent's stop. An agent that is a running entry's recorded owner ends
    its turn only with every next step of its entry in flight, under `plan wait` (a date wait included) or held by an
    open question, all the uncovered ones named in one refusal (2026-11-09: steps 18, 19 and 21 left uncovered, the
    main session refused once per step). Any other agent is refused only for a run it submitted itself that is live in
    the registry, filed on a running entry whose owner is not working, and named by none of that entry's waits
    (2026-12-13: worker a1c8639c5f719e9eb resubmitted a CPU job and stopped with nothing waiting on it)."""
    aid = inp.get("agent_id")
    if not aid:
        return 0
    try:
        import plan
        d, _st = plan.load()
        bad = []
        mine_runs = None
        for e in d["entries"]:
            if e.get("status") != "running":
                continue
            if (e.get("owner") or {}).get("agent") == aid:
                if closing_with_handoff(plan, e, aid):
                    continue
                left = plan.leave_problems(e["id"])
                if left:
                    bad.append("%s: steps you leave uncovered; put each in flight, under `plan wait %s <step> --on "
                               "<run ids | a date YYYY-MM-DD | what it waits on>`, or drop it (plan drop-next): %s" % (
                                   e["id"], e["id"], "; ".join(left)))
                continue
            if mine_runs is None:
                ids = sorted(started_runs(inp))
                c = plan.db() if ids else None
                mine_runs = {} if c is None else {r: (item, state) for r, item, state, sub in c.execute(
                    "SELECT id, item, state, submitted FROM runs WHERE id IN (%s)" % ",".join("?" * len(ids)), ids)
                    if plan.live(state) and (sub or 0) > time.time() - LIVE_DAYS * 86400}
            mine = sorted(r for r, (item, _s) in mine_runs.items() if item == e["id"])
            if not mine or plan.owner_state(e) == "working":
                continue
            waited = {r for w in (e.get("step_waits") or {}).values() if w for r in plan.wait_run_ids(w)}
            loose = [r for r in mine if r not in waited]
            if loose:
                bad.append("%s: you started %s, live, and no step of %s waits on it: `plan wait %s <step> --on \"%s\"` "
                           "(its end then wakes the owner), or cancel it" % (
                               e["id"], ", ".join(loose), e["id"], e["id"], " ".join(loose)))
    except Exception as ex:
        # fail closed only for an agent that could be an owner (its id in the plan's raw text): a reviewer or worker
        # cannot repair the plan, so it passes (repo-reviewer on 9fa60369)
        try:
            import plan as p_
            path = p_.PLAN_FILE
        except Exception:
            path = os.path.join(HERE, "plan", "plan.yaml")
        try:
            owner = aid in open(path, errors="replace").read()
        except OSError:
            owner = False
        if not owner:
            return 0
        sys.stderr.write("plan leave-check failed (%r); fix it before ending the turn\n" % ex)
        return 2
    if bad:
        sys.stderr.write("PLAN CHECK: the turn cannot end yet.\n" + "\n".join("  " + b for b in bad) + "\n")
        return 2
    return 0


REPEAT = ("REPEATED REFUSAL: if this check is wrong, do not answer it again; send it now to a mechanical-worker to "
          "fix, or disable it with tools/hook_incident.py <hook> --why ...: ")


def mark_repeats(shown, prev):
    """The refusal lines, those also in the previous consecutive refusal of this turn prefixed with REPEAT."""
    return [REPEAT + b if b in prev else b for b in shown]


def unsent_findings(inp):
    """Findings answering Joaquin (plan next's UNSENT lines) neither sent nor deferred with a reason: the turn cannot end
    (step 37 of agent_redesign, 2026-12-04). A message to him in the transcript tail that carries a finding's new
    numbers is named as the likely carrier, never taken as the settlement: plan sent --in confirms it."""
    import plan
    import stop_conditions as sc_f
    d, _ = plan.load()
    us = plan.unsent_findings(d)
    if not us:
        return []
    msgs = []
    for r in sc_f._tail_records(inp.get("transcript_path") or ""):
        m = r.get("message") or {}
        if r.get("type") == "assistant" and r.get("timestamp"):
            t = " ".join(sc_f._texts(m.get("content"))).strip()
            if t:
                msgs.append((plan.parse(r["timestamp"]), "assistant", t))
    def one(e, f):
        c = plan.carried_by(f, msgs)
        return "%s %s%s %s" % (e["id"], f["at"][:16], " (carried by %s? confirm with --in %s)" % (c, c) if c else "",
                               re.sub(r"\s+", " ", f["text"])[:90])
    return ["findings answering Joaquin neither sent nor deferred (%d; plan next lists each as UNSENT): send each to him "
            "(rewritten, CLAUDE.md), then plan sent <entry> --at <its minute> --in <minute of that message>, or "
            "--deferred \"<why it does not go to him>\": %s" % (len(us), "; ".join(one(e, f) for e, f in us))]


def main():
    try:
        try:
            inp = json.loads(sys.stdin.read() or "{}")
        except ValueError:
            inp = {}
        inp = inp if isinstance(inp, dict) else {}
        if inp.get("hook_event_name") == "SubagentStop":
            return leave_check(inp)
        main_session =not (inp.get("agent_id") or inp.get("agent_type"))
        TURN_INP.update(inp if main_session else {})
        booked = bookkeep_owners(inp.get("transcript_path")) if main_session and inp.get("transcript_path") else []
        bad, once, st = problems()
        import plan
        if os.path.exists(plan.PLAN_FILE):
            bad += report_once(st, once)
        plan.NOTES.extend(booked)
        if main_session and plan.owner_mode():   # step mode (no owners) has its own gate: problems()' 'nothing in flight'
            d_, st_ = plan.load()
            for eid, state, text in plan.entry_status(d_, st_, plan.events_by_item(strict=True)):
                if state == "STALLED":
                    bad.append("%s is STALLED (%s): resume its owner (SendMessage) or launch one (plan brief %s, then "
                               "plan owner %s --agent <id>)" % (eid, text, eid, eid))
        OPENER_STATE.update(st.get("_opener") or {})
        if bad:
            REFUSED["plan_state"] = True
        more, notes = stop_conditions(inp, bad)
        bad += more
        if main_session:
            import stop_conditions as sc_f
            hooks = os.path.join(plan.ENV.get("PLAN_ROOT") if plan.ENV.get("PLAN_TEST") == "1" else sc_f.REPO,
                                 ".claude", "hooks")
            for cond, f in (("result_table", result_table), ("bare_acks", bare_acks),
                            ("figures_handed_back", lambda i: _with_notes(sc_f.figures_handed_back(  # a test world has its own spool
                                i, spool=os.path.join(plan.ENV["PLAN_ROOT"], "spool") if plan.ENV.get("PLAN_TEST") == "1"
                                else sc_f.SPOOL))),
                            ("latex_pdfs_sent", lambda i: sc_f.latex_pdfs_sent(i)[0]),
                            ("unsent_findings", unsent_findings),
                            ("post_compact_reads", lambda i: sc_f.post_compact_reads(i)[0]),
                            ("sent_claims", lambda i: sc_f.sent_claims(i)[0]),
                            ("decide_closes_ask", lambda i: sc_f.decide_closes_ask(i)[0]),
                            ("unread_claims", lambda i: sc_f.unread_claims(i)[1])):
                b = [] if sc_f.disabled("plan_check.py:" + cond, hooks) else f(inp)
                if cond in ("result_table", "bare_acks", "unread_claims"):     # a judgment (content, workflow): a note, never a refusal (2026-12-04)
                    plan.NOTES.extend(b)
                    b = []
                if b:
                    REFUSED[cond] = False
                bad += b
            plan.NOTES.extend(unrecorded_questions(inp))      # a note, never a refusal (its docstring)
            if not sc_f.disabled("plan_check.py:routine_owed", hooks):
                try:                                          # a note: a ROUTINE hand-back hiding a request he waits on
                    _d, _s = plan.load()
                    _own = {(e.get("owner") or {}).get("agent"): e["id"] for e in _d["entries"]
                            if isinstance(e.get("owner"), dict)}
                    plan.NOTES.extend(sc_f.routine_owed(inp, plan.owed_requests(_d, _s), _own))
                except Exception:
                    pass
            ul = plan.unlinked("2026-12-07T00:00")            # a note: clauses of new approvals with no plan work
            if ul:
                plan.NOTES.append("decision clauses with no plan link (plan link D<n> --clause ... --entry ... "
                                  "--step|--done|--none): " + "; ".join("%s: %s" % (i, c) for i, _, c in ul))
        plan.NOTES.extend(notes)
        if OPENER_STATE:
            plan._set_state("_opener", dict(OPENER_STATE))
    except Exception as ex:                       # fail closed: a guard that errors is a guard that is off
        sys.stderr.write("plan check failed (%r); fix it before ending the turn\n" % ex)
        return 2
    import plan
    if bad:
        if plan.NOTES:                            # notes go to plan next, never to the user's screen with a block
            plan._set_state("_stop_notes", list(plan.NOTES))
        def short(b):
            m = re.search(r"runs ended: ((?:FA-\S+, )+FA-\S+?);", b)
            if m and m.group(1).count(",") >= 3:
                runs = m.group(1).split(", ")
                b = b.replace(m.group(1), ", ".join(runs[:3]) + ", and %d more" % (len(runs) - 3))
            if b.startswith("CONTEXT GUARD"):
                return b                      # its items are the refusal: cut at 400 they never showed (12-03/12-04)
            return b if len(b) <= 400 else b[:400] + "..."
        ev = [b for b in bad if b.startswith("open event:")]
        shown = [short(b) for b in bad if not b.startswith("open event:")] + ev[:5]
        if len(ev) > 5:
            shown.append("open event: ... and %d more (site events --project FA)" % (len(ev) - 5))
        try:
            st_ = json.load(open(plan.STATE_FILE)) if os.path.exists(plan.STATE_FILE) else {}
            prev = (st_.get("_last_refusal") or {}).get(inp.get("session_id") or "")
            plan._set_state("_last_refusal", {inp.get("session_id") or "": shown})
            shown = mark_repeats(shown, prev or [])
        except Exception:
            pass
        sys.stderr.write("PLAN CHECK: the turn cannot end yet.\n" + "\n".join("  " + b for b in shown) + "\n")
        if REFUSED:                               # for dispatch.py: which conditions refused, which are core
            sys.stderr.write("DISPATCH-CONDITIONS disableable=%s core=%s\n" % (
                ",".join(sorted(c for c, k in REFUSED.items() if not k)), ",".join(sorted(c for c, k in REFUSED.items() if k))))
        return 2
    # Notes never reach the user: a passing check prints nothing (a systemMessage is shown on their screen; the user,
    # 2026-10-25 and 2026-10-26: "Why are you back again with this?"). They are kept for `plan next`, which prints them
    # to the main session once.
    if plan.NOTES:
        plan._set_state("_stop_notes", list(plan.NOTES))
    try:
        plan._set_state("_last_refusal", {})      # a passing stop ends the run of consecutive refusals
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
