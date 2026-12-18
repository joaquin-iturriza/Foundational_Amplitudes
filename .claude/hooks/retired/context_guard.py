#!/usr/bin/env python3
"""Context guard: before the main session's context is compacted, what the compaction would lose is on the plan or
the ledger (Joaquin's approval of "1 2 and 3", 2026-10-31; it replaces the docs/results.tex notes of 2026-10-05).

Over the main session's messages since its last compaction, the turn cannot end, and an automatic compaction is held,
while
  - a question the main session put to the user has no `plan ask` (or `plan answer`, `plan withdraw`) recording it;
  - a decision of the user's (approve, hold, release, forbid, prefer, scope; never a complaint or a correction) has no
    `plan answer` (his answer to a recorded ask) or `site decide` (a decision that answers no open ask) recording it;
  - a commitment in a main-session message ("I'll do X") has no plan step (`plan add-next|set-next|step|wait|add`)
    and was not done later in the window.
A model (reply_check's sonnet call) reads the user's messages, the main session's text and the recording commands,
and lists each omission with a quote; an item stands only when its quote is in the window. Any failure of the model
passes: the check never stalls the compaction or the turn. At Stop (2026-12-04, certain facts only) the model's items
are notes; the refusal is only for a message of Joaquin's no plan record maps (unmapped_lines: no `plan heard` for its
minute, none of his recorded words in it).

  PreCompact    (trigger "auto") a message of his unmapped: refuse (exit 2) with the list, record WANTED, at every
                auto-compaction up to 1.3 x the window (92e96e14c; REFUSED records that one happened); the model's
                items alone, or past the bound, compaction goes through and the still-pending items are written to
                CARRY, which the SessionStart compact branch puts at the top of the new context.
  Stop          a compaction is wanted (WANTED, or the context at notes_at()) and omissions are found: block once per
                state of the transcript (CHECKED holds the size checked), with the list.
  PostToolUse   a compaction is wanted: the instruction and the items the last Stop check found (CHECKED), one
                per line; no model call here (it would stall a tool call up to reply_check's 120 s).
  SessionStart  every source: print the plan (tools/plan.py show --compact); after a compaction also clear the
                markers and say that the summary is not the plan. A subagent's compaction also fires SessionStart,
                with the main session's ids and no agent_id: compacted_agent() tells it apart (the newest
                compact_boundary is in a subagent transcript) and the agent gets AGENT_AFTER only, the main
                session's markers untouched (agent_redesign next 9).

When auto-compaction fires is Claude Code's call (env CLAUDE_CODE_AUTO_COMPACT_WINDOW in settings.json); a hook
cannot start one, only hold it. Held, it is retried on the next auto-compaction check.
"""
import json, os, re, sys

REPO = os.environ.get("CLAUDE_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FLUSHED = os.path.join(REPO, ".claude", ".notes_flushed")
WANTED = os.path.join(REPO, ".claude", ".compact_wanted")

CHECKED = os.path.join(REPO, ".claude", ".compact_checked")
REFUSED = os.path.join(REPO, ".claude", ".compact_refused")   # a PreCompact refusal happened this cycle
LISTED = os.path.join(REPO, ".claude", ".compact_listed")     # the item set PostToolUse last printed in full this turn
CARRY = os.path.join(REPO, ".claude", ".compact_carry")       # omissions still pending when compaction was let through

INSTR = ("CONTEXT GUARD: the context is near compaction. Before it, record on the plan and the ledger what it would "
         "lose: every question you put to Joaquin (`python3 tools/plan.py ask <entry> ...`), every decision of his "
         "(he approves, holds, releases, forbids, prefers or scopes work: `plan answer <entry> --kind K --quote \"<his words>\"` when it answers a recorded ask, "
         "`site decide FA --kind K --quote \"<his words>\"` only for a decision that answers no open ask; a complaint, a correction or a question of his is no decision and is never recorded as "
         "one), every 'I'll do X' you told him that is not done (a plan step: `plan add-next <entry> ...`). You (the "
         "main session) record these yourself; the check lists what it finds missing.")
AFTER = ("CONTEXT GUARD: this context was just compacted. The summary above is a lossy record of the CONVERSATION (what "
         "was in flight), not of the plan: work only from the plan printed below, not from the summary's "
         "pending list. CLAUDE.md holds (Talking to me: start every message with 'Joaquin'; What you may do: never change the scope I asked for). "
         "Re-check the running batches with `site` before acting on any number in the summary.")
AGENT_AFTER = ("CONTEXT GUARD: your context was just compacted. The summary above is a lossy record of the "
               "conversation: re-read your entry (`python3 tools/plan.py show <your entry>`) and the rules block of "
               "your brief before acting, and re-check running jobs with `site` before acting on any number in the "
               "summary. This note is for you only; the main session's bookkeeping is not yours.")


def _boundary_at(path, tail=1 << 18):
    """The timestamp of the last compact_boundary record in the last `tail` bytes of a transcript, '' when none."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - tail))
            lines = f.read().split(b"\n")
    except (OSError, TypeError):
        return ""
    for line in reversed(lines):
        if b'"compact_boundary"' in line:
            try:
                return json.loads(line).get("timestamp") or ""
            except ValueError:
                continue
    return ""


def compacted_agent(inp, now=None, within=120):
    """The id of the subagent whose compaction fired this SessionStart, None when it is the main session's. Claude
    Code gives a subagent's SessionStart:compact the main session's session_id and transcript_path and no agent_id
    (seen 2026-10-31 on agents ae7bc0ff5c64982f0 and acadf5fd3cc8f4bac: the boundary is written ~0.4 s before the
    hook runs). The agent is the one whose transcript, written in the last `within` s, holds a compact_boundary newer
    than the main transcript's last one; a tie or nothing readable is the main session."""
    if inp.get("agent_id"):
        return inp["agent_id"]
    import time
    from datetime import datetime, timezone
    t, sid = inp.get("transcript_path") or "", inp.get("session_id") or ""
    if not t or not sid:
        return None
    sub = os.path.join(os.path.dirname(t), sid, "subagents")
    now = time.time() if now is None else now
    main_b = _boundary_at(t)
    best = (main_b, None)
    try:
        names = os.listdir(sub)
    except OSError:
        return None
    for n in names:
        if not (n.startswith("agent-") and n.endswith(".jsonl")):
            continue
        p = os.path.join(sub, n)
        try:
            if os.path.getmtime(p) < now - within:
                continue
        except OSError:
            continue
        b = _boundary_at(p)
        try:
            age = now - datetime.fromisoformat(b.replace("Z", "+00:00")).timestamp() if b else None
        except ValueError:
            age = None
        if age is not None and -5 <= age <= within and b > best[0]:
            best = (b, n[len("agent-"):-len(".jsonl")])
    return best[1]


def plan_text():
    """The plan itself (tools/plan.py show --compact): the only source of truth, printed so no summary stands
    between the fresh context and it (setup redesign, D121)."""
    import subprocess
    try:
        r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "plan.py"), "show", "--compact"],
                           capture_output=True, text=True, timeout=60)
        return "THE PLAN (plan/plan.yaml; launch a step agent for each entry `plan next` lists, now):\n" + r.stdout + r.stderr
    except Exception as e:                      # noqa: BLE001
        return "THE PLAN could not be printed (%r): run python3 tools/plan.py show now." % e


def notes_at():
    """Context size at which the notes are asked for: 50k below the auto-compaction window (Joaquin, 2026-10-30:
    "Reduce the threshold of compaction to 400k, and the notes updating a bit lower")."""
    return window_tokens() - 50000


def context_tokens(path):
    """The session's current context: the last assistant call's input, cache read and cache write, from the
    transcript's tail. Unreadable: 0."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - (1 << 20)))
            lines = f.read().split(b"\n")
    except (OSError, TypeError):
        return 0
    for line in reversed(lines):
        if b'"usage"' not in line:
            continue
        try:
            u = json.loads(line)["message"]["usage"]
        except (ValueError, KeyError, TypeError):
            continue
        return (u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0))
    return 0


RECORDING = re.compile(r"plan\.py\s+(ask|answer|withdraw|unanswered|add-next|set-next|step|wait|add|describe)\b|"
                       r"\bsite\s+decide\b")


def window(path, lines=None):
    """(user messages, main-session text blocks, recording commands) since the transcript's last compaction, each a
    (time, text) list. The user's messages are reply_check's: typed prompts and mid-turn messages, no wake-ups."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import reply_check as rc
    users, says, recs = [], [], []
    for line in (open(path, errors="replace") if lines is None else lines):
        if '"compact_boundary"' in line:
            users, says, recs = [], [], []
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict) or r.get("isSidechain"):
            continue
        ts, m = r.get("timestamp", ""), r.get("message") or {}
        if r.get("type") == "attachment" or (r.get("type") == "user" and rc.MIDTURN in line):
            users += [(ts, p) for p in rc.midturn(r)]
        elif r.get("type") == "user" and not (r.get("isMeta") or r.get("isCompactSummary")) \
                and r.get("toolUseResult") is None:
            for t in rc.texts(m.get("content")):
                t = t.strip()
                if t and not t.startswith(rc.SKIP) and '"tool_result"' not in line:
                    users.append((ts, t))
        elif r.get("type") == "assistant" and isinstance(m.get("content"), list):
            for x in m["content"]:
                if not isinstance(x, dict):
                    continue
                if x.get("type") == "text" and x.get("text", "").strip():
                    says.append((ts, x["text"].strip()))
                elif x.get("type") == "tool_use" and x.get("name") == "Bash":
                    cmd = (x.get("input") or {}).get("command") or ""
                    if RECORDING.search(cmd):
                        recs.append((ts, cmd[:600]))
                elif x.get("type") == "tool_use" and x.get("name") in ("SendMessage", "Agent"):
                    i = x.get("input") or {}      # work handed to an agent is recorded with its owner
                    recs.append((ts, "%s to %s: %s" % (x["name"], i.get("to") or i.get("description") or "",
                                                       str(i.get("message") or i.get("prompt") or "")[:600])))
    return users, says, recs


def check_prompt(users, says, recs, budget=150000, steps=None):
    """The model's brief: the plan's entries and steps, then the window, oldest first, as one time-ordered log cut
    from the front to `budget` chars."""
    steps = plan_text() if steps is None else steps
    log = sorted([(t, "JOAQUIN", x) for t, x in users] + [(t, "ASSISTANT", x) for t, x in says] +
                 [(t, "RECORDED", x) for t, x in recs])
    body = "\n\n".join("[%s %s]\n%s" % (t[:16], who, x[:4000]) for t, who, x in log)
    body = body[-budget:]
    return f"""You check the bookkeeping of an assistant before its context is compacted (what is not recorded is
lost). The log below is its conversation with the researcher Joaquin since the last compaction, oldest first:
JOAQUIN is his message, ASSISTANT a message the assistant wrote to him, RECORDED a command the assistant ran that
records something (`plan.py ask` records a question put to Joaquin; `plan.py answer` (his answer to a recorded ask) or `site decide` (a decision answering no open ask) records his
answer or decision in his words; `plan.py add-next|set-next|step|wait|add` records a step of work; a SendMessage or
Agent call hands work to an agent that owns it). The plan's entries and their next steps, as they stand now:
<<<
{steps[:20000]}
>>>

Answer ONLY with JSON: {{"questions": [...], "answers": [...], "commitments": [...]}}, each item
{{"quote": "<copied word for word from the log>", "why": "<one short sentence>"}}. List:
- questions: a question the ASSISTANT put to Joaquin that needs his answer (a decision only he can make), that no
  later RECORDED `plan.py ask`/`answer`/`withdraw` records and that he did not answer later in the log in a way
  RECORDED by `plan.py answer` or `site decide`. Rhetorical questions, questions answered in the same message, and
  "should I go on?" courtesy questions do not count.
- answers: a message of JOAQUIN that answers a question or decides how work goes (approves, refuses, scopes,
  prefers, forbids), for which no later RECORDED `plan.py answer` or `site decide` carries his words. Questions of
  his, complaints ("why are you doing it yourself?", "I didn't ask you to ..."), corrections of the assistant and
  remarks that decide nothing do not count, even when they say what should have been done.
- commitments: an ASSISTANT sentence to Joaquin promising work not done in the same message ("I'll run X", "next I
  will ...", "X comes next"), that no later ASSISTANT message reports done and no RECORDED plan step covers.
  Work that finished later in the log does not count.
Quote exactly (the quote is searched for in the log). When nothing is missing, answer with three empty lists.

<<<
{body}
>>>
"""


def items_of(v, users, says):
    """[(kind, quote, why)] of the model's answer whose quote is in the window (questions and commitments in the
    assistant's text, answers in the user's): a quote the window does not hold is dropped."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import reply_check as rc
    pool = {"questions": rc.norm("\n".join(x for _, x in says)), "commitments": rc.norm("\n".join(x for _, x in says)),
            "answers": rc.norm("\n".join(x for _, x in users))}
    out = []
    for kind in ("questions", "answers", "commitments"):
        for it in (v.get(kind) or []) if isinstance(v, dict) else []:
            q = str((it or {}).get("quote", "")).strip() if isinstance(it, dict) else ""
            if len(q) >= 8 and rc.norm(q) in pool[kind]:
                out.append((kind, q, str(it.get("why", "")).strip()))
    return out


def pending(path, ask=None, steps=None):
    """The omissions of the window as refusal lines; [] when none, or when the check cannot run (it never stalls)."""
    try:
        users, says, recs = window(path)
        if not users and not says:
            return []
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import reply_check as rc
        v = (ask or rc.ask_model)(check_prompt(users, says, recs, steps=steps))
        if v is None:
            return []
        how = {"questions": "a question to Joaquin with no `plan ask`", "answers": "a decision of Joaquin's "
               "(approve, hold, release, forbid, prefer, scope; never a complaint) with no `site decide`", "commitments": "a commitment with no plan step"}
        return ["%s: \"%s\" (%s)" % (how[k], q[:300], w) for k, q, w in items_of(v, users, says)]
    except Exception:                   # noqa: BLE001
        return []


def unmapped_lines(path, lines=None):
    """Joaquin's messages since the last compaction that sit on no plan step, answer or ask (plan.unmapped), as
    refusal lines with the message whole: mechanical, no model (2026-12-02 13:25, "And there is no V/B pretraining
    then, because it was never asked for?", was a question of his to the model check, dropped, and never started)."""
    try:
        users, _, _ = window(path, lines)
        if not users:
            return []
        sys.path.insert(0, os.path.join(REPO, "tools"))
        import plan
        d, st = plan.load()
        return ["a message of Joaquin's on no plan step, answer or ask (%s): %s \"%s\"" % (plan.HEARD_HOW, m, t[:1500])
                for m, t in plan.unmapped(users, d, st)]
    except (Exception, SystemExit):     # noqa: BLE001
        return []


def stop_items(inp, ask=None, repo=REPO, steps=None, notes=None):
    """Stop: the refusal lines, once per state of the transcript (its size), while a compaction is wanted. At most
    one refusal per wanted period (until the markers are cleared at compaction); later omissions go to `notes` only
    (2026-11-19: the model's reworded quotes made the same omission look new on every Stop)."""
    path = inp.get("transcript_path")
    if inp.get("agent_id") or not path or not os.path.exists(path):
        return []
    wanted, checked = (os.path.join(repo, ".claude", x) for x in (".compact_wanted", ".compact_checked"))
    if not os.path.exists(wanted) and context_tokens(path) < notes_at():
        return []
    open(wanted, "w").close()
    size = os.path.getsize(path)
    try:
        last = json.load(open(checked))
    except (OSError, ValueError):
        last = {}
    if last.get("size") == size:
        return []                       # this state was checked: never block twice on it
    got = pending(path, ask, steps)     # the model's reading of the window: a guess, a note, never a refusal
    um = unmapped_lines(path)           # his messages with no plan record: a fact, each blocks until mapped
    refused = list(last.get("refused") or [])
    new = [x for x in um if x not in (last.get("um") or [])]
    json.dump({"size": size, "items": got + um, "um": um, "refused": refused + ["refused"] * bool(new)}, open(checked, "w"))
    if notes is not None and got:
        notes.append("context guard (a model's reading, not a refusal): " + "; ".join(got))
    if notes is not None and um and not new:
        notes.append("context guard: refused already, still unmapped: " + "; ".join(um))
    return [INSTR + "\n" + "\n".join("  - " + g for g in um)] if new else []


def window_tokens():
    try:
        return int(os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW") or 400000)
    except ValueError:
        return 400000


def checked_dict():
    try:
        return json.load(open(CHECKED))
    except (OSError, ValueError):
        return {}


def checked_items():
    """The omissions the last Stop check found (stop_items writes them to CHECKED)."""
    try:
        return json.load(open(CHECKED)).get("items") or []
    except (OSError, ValueError):
        return []


def live_items(path):
    """The cached model items plus the unmapped messages read now: a `plan heard` takes effect at once, not at the next
    Stop (2026-12-03: 11:10-11:17 stayed listed after they were mapped)."""
    return [x for x in checked_items() if not x.startswith("a message of Joaquin's on no plan step")] + \
        unmapped_lines(path)


def post_text(got, listed=None):
    """PostToolUse text: the full instruction and list the first time in a turn and whenever the set changes (the
    Stop check clears LISTED), else one line (2026-12-03: 12-15 KB after every call filled the context)."""
    import time
    listed = LISTED if listed is None else listed
    try:
        last = json.load(open(listed))
    except (OSError, ValueError):
        last = {}
    if last.get("items") == got:
        return "CONTEXT GUARD: %d items pending; listed at %s" % (len(got), last.get("at", ""))
    try:
        json.dump({"items": got, "at": time.strftime("%H:%M:%S")}, open(listed, "w"))
    except OSError:
        pass
    return INSTR + ("\nPending now:\n" + "\n".join("  - " + g for g in got) if got else "")


def _clear(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def main():
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    ev = inp.get("hook_event_name", "")
    if ev == "PreCompact":
        if inp.get("trigger") != "auto" or inp.get("agent_id"):
            return 0
        open(WANTED, "w").close()
        um = unmapped_lines(inp.get("transcript_path"))
        got = pending(inp.get("transcript_path")) + um
        if not got:
            return 0
        try:                                  # PostToolUse only reads this list (no model call on its hot path)
            json.dump({**checked_dict(), "items": got}, open(CHECKED, "w"))
        except OSError:
            pass
        # the 1.3x bound: a stuck refusal can never let the context pass ~650k at a 500k window
        # an unmapped message of his (a fact) holds every auto-compaction up to the bound; the model's items (a reading,
        # 2026-12-04) never hold it: they are carried into the new context
        if not um or context_tokens(inp.get("transcript_path")) > 1.3 * window_tokens():
            open(CARRY, "w").write("\n".join("  - " + g for g in got) + "\n")   # let it through; nothing is lost
            return 0
        open(REFUSED, "w").close()
        sys.stderr.write(INSTR + "\n" + "\n".join("  - " + g for g in got) + "\n")
        return 2
    if ev == "SessionStart":
        if inp.get("source") == "compact" and compacted_agent(inp):
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": AGENT_AFTER}}))
            return 0
        ctx = plan_text()                     # every source (startup, resume, clear, compact) starts from the plan
        if inp.get("source") in ("startup", "clear"):
            for p in (REFUSED, CARRY):        # a new session's first auto compaction gets its one refusal
                _clear(p)
        if inp.get("source") == "compact":
            carried = ""
            try:
                carried = open(CARRY).read()
            except OSError:
                pass
            for p in (FLUSHED, WANTED, CHECKED, REFUSED, CARRY):
                _clear(p)
            ctx = AFTER + "\n\n" + ctx
            if carried:
                ctx = ("CONTEXT GUARD: omissions still unrecorded when the compaction went through (record them: "
                       "`plan ask`, `site decide`, `plan add-next`):\n" + carried + "\n" + ctx)
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": ctx}}))
        return 0
    if ev == "Stop":
        if inp.get("stop_hook_active"):
            return 0
        _clear(LISTED)                    # the next turn's first tool call lists in full again
        got = stop_items(inp)
        if got:
            print(json.dumps({"decision": "block", "reason": got[0]}))
    elif ev == "PostToolUse" and not inp.get("agent_id"):
        if os.path.exists(WANTED) or context_tokens(inp.get("transcript_path")) >= notes_at():
            open(WANTED, "w").close()
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext":
                              post_text(live_items(inp.get("transcript_path")))}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
