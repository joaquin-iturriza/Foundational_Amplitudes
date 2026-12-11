#!/usr/bin/env python3
"""PreToolUse(Agent), main session only (agent redesign D4). A brief to an agent starts from plan/step_prompt.txt
(`plan brief <entry>`); the main session's addition may narrow the task, never override its capacity and scope rules
(CLAUDE.md). An Agent launch is refused (exit 2, the offending lines) when
  - its prompt lacks the template's rules block (between "=== RULES" and "=== END RULES ===") verbatim, the entry id
    filled in.
No wording check of the added text for cuts (D562 audit: its 4 refusals 2026-11-03..22 were all misfires; the design
reviewer's scope check and submit_guard's PASS requirement hold a cut before any job).
Subagents' launches are checked too (an owner is never split into more agents for its entry; repo-reviewer
2026-10-30). Exempt: the reviewers with their own definitions (design-reviewer, repo-reviewer, notes-editor, claudemd-keeper), read-only search and planning agents
(Explore, Plan) and the harness's helpers (claude-code-guide, statusline-setup), and a resumed agent (SendMessage is
another tool). A launch whose `model` differs from its subagent_type definition's `model:` (.claude/agents/<type>.md,
then ~/.claude/agents/) is refused for every type, the exempt ones included: the definition is the decided model (three
owners went out on sonnet on 2026-10-30 against definitions saying opus; nobody decided it). No `model` given passes.
Also exempt: a cold read, a prompt starting with the line `COLD READ:` that names no `site submit|run|copy|sync`,
`git commit|push` or other writing command.
The main session's own words to an agent (a brief's narrowing and quote block, the brief file it names, or a
SendMessage to an agent; guardrails 2026-12-03) are refused when
  - a brief names a deliverable for Joaquin (his name and a figure, plot, numbers, table...) without his words in
    quotes that he typed (`plan brief --quote`);
  - a figure is named as the model layout ("layout of X") that his quoted words and his references (plan intent
    --ref) never name;
  - his deliverable is put behind other work ("the submission can finish first", "first, submit ...").
SendMessage is checked only once registered on PreToolUse SendMessage (settings.json, Joaquin's).
Python on purpose: a crash exits 1, which blocks nothing."""
import json, os, re, sys

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATE = os.path.join(ROOT, "plan", "step_prompt.txt")
EXEMPT = {"design-reviewer", "repo-reviewer", "notes-editor", "claudemd-keeper", "Explore", "Plan",
          "claude-code-guide", "statusline-setup"}
BEGIN, END = "=== RULES", "=== END RULES ==="
# a mechanical-worker (D213) may instead carry the short block of plan/mechanical_prompt.txt (`plan brief <entry>
# --mechanical "<step>"`)
MECH_TYPE, MECH_TEMPLATE = "mechanical-worker", os.path.join(ROOT, "plan", "mechanical_prompt.txt")
MBEGIN, MEND = "=== MECHANICAL RULES", "=== END MECHANICAL RULES ==="


def block():
    t = open(TEMPLATE).read()
    i, j = t.find(BEGIN), t.find(END)
    return t[i:j + len(END)] if i >= 0 and j > i else None


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def block_re(b):
    """The block as a regex over whitespace-normalised text, {id} filled with an entry id."""
    return re.compile(re.escape(norm(b)).replace(re.escape("{id}"), r"[A-Za-z0-9_-]+"))



def definition_model(agent_type):
    """The `model:` of an agent type's definition frontmatter (project first, then user level); None without one."""
    if not agent_type or not re.fullmatch(r"[A-Za-z0-9_.-]+", agent_type):
        return None
    for d in (os.path.join(ROOT, ".claude", "agents"), os.path.expanduser("~/.claude/agents")):
        try:
            text = open(os.path.join(d, agent_type + ".md")).read()
        except OSError:
            continue
        m = re.match(r"---\n(.*?)\n---", text, re.S)
        mm = re.search(r"^model:\s*(\S+)\s*$", m.group(1), re.M) if m else None
        return mm.group(1) if mm else None
    return None


def model_mismatch(ti):
    want, given = definition_model(ti.get("subagent_type")), ti.get("model")
    if "TRIAL=model" in (ti.get("description") or ""):
        return None        # the matched model trial (agent_redesign step 4, D203; exemption D205): only the model check
    if want and given and given != want:
        return ("brief_guard: model %r differs from the %s definition's model %r (.claude/agents/%s.md). Leave `model` "
                "out (the definition's model is used) or pass %r; another model is Joaquin's call.\n"
                % (given, ti.get("subagent_type"), want, ti.get("subagent_type"), want))
    return None


COLD = "COLD READ:"
# a cold read (weekly-deck skill, Delivering): a fresh agent given page images only, listing unclear labels; it does
# no entry work, so it carries no rules block, but it may only read: a prompt naming a state-changing command is refused
COLD_WRITES = r"\bsite\s+(?:submit|run|copy|sync|decide|ack)\b|\bgit\s+(?:commit|push|add|checkout|merge)\b|\bplan(?:\.py)?\s+run\b|\bsed\s+-i\b"


def cold_read(prompt):
    """True for a prompt starting with the marker line `COLD READ:` that names no submit, commit or edit command."""
    return prompt.lstrip().startswith(COLD) and not re.search(COLD_WRITES, prompt)


def mech_check(prompt):
    """A mechanical-worker brief: the mechanical rules block verbatim ({id} filled)."""
    try:
        t = open(MECH_TEMPLATE).read()
    except OSError:          # no template, no short block to accept: the owner block is then required
        sys.stderr.write("brief_guard: plan/mechanical_prompt.txt is missing; a mechanical-worker brief needs the "
                         "owner rules block (`plan brief <entry>`).\n")
        return 2
    i, j = t.find(MBEGIN), t.find(MEND)
    mb = t[i:j + len(MEND)]
    m = block_re(mb).search(norm(prompt))
    if not m:
        sys.stderr.write("brief_guard: a mechanical-worker brief carries the mechanical rules block of "
                         "plan/mechanical_prompt.txt (or an owner's full rules block). Build it with `python3 "
                         "tools/plan.py brief <entry> --mechanical \"<the step>\"` and pass its output whole.\n")
        return 2
    return 0


# ---------------------------------------------------------------- his words carried, his deliverable first (guardrails)
# 2026-12-03 11:21: Joaquin asked for "the mse, median delta and our measure's plots"; the main session's message to the
# owner added "Draw one figure in the layout of zng4_arch_oldbests.png", a figure he never asked for (sent twice), and
# let "wave 2's submission finish first" ahead of his read of 6 numbers already on disk.
NARROW_BEGIN = "The main session's narrowing of this task"
NARROW_END = "Whatever the narrowing says"
FOR_HIM = re.compile(r"\b(?:Joaquin|for him|to him|he asked|he wants|he will|his collaborators)\b", re.I)
DELIVER = re.compile(r"\b(?:figures?|plots?|numbers|tables?|slides|deck|histograms?|captions?)\b", re.I)
MODEL_FIG = re.compile(r"\b(?:layout|style) of (?:the )?(?:figure )?[`'\"]?([A-Za-z0-9][\w.-]*[_.][\w.-]*)", re.I)
WORK = r"(?:submi\w*|wave|sweep|launch\w*|resubmi\w*|rerun|investigat\w*|speed|profil\w*|fix\w*|driver?)"
# only an order that puts unrelated work first: "once the rerun is done, redraw it from its predictions" is a figure
# reading that work's output, which may wait on it (CLAUDE.md: nothing waits on work whose output it does not read)
AFTER = [re.compile(p, re.I) for p in (
    WORK + r"[^.;\n]{0,30}\b(?:can|may|should|will|to) (?:finish|go|come|land|be done) first\b",
    r"\bfirst[,:]? (?:submit|send wave|launch|resubmit|investigate|finish the)\b")]


def plan_mod():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plan
    return plan


def task_text(ti, prompt):
    """The main session's own words to the agent: a brief's narrowing and quote block, or a SendMessage's text."""
    if "message" in ti:
        return ti.get("message") or ""
    for f in re.findall(r"(/[^\s`'\"]+\.txt)\b", prompt):     # a brief passed as its rendered file
        try:
            t = open(f).read()
        except OSError:
            continue
        if NARROW_BEGIN in t:
            prompt = t + "\n" + prompt
            break
    i, j = prompt.find(NARROW_BEGIN), prompt.find(NARROW_END)
    narrowing = prompt[i:j] if i >= 0 and j > i else ""
    plan = plan_mod()
    k = prompt.find(plan.USER_WORDS)
    head = prompt[k:prompt.find("\n\n", k)] if k >= 0 else ""
    return head + "\n" + narrowing


def intent_refs():
    """Stems of the reference files Joaquin gave (plan intent --ref) on any entry."""
    try:
        d, _ = plan_mod().load()
    except (Exception, SystemExit):              # noqa: BLE001
        return set()
    return {os.path.splitext(os.path.basename(x["ref"]))[0] for e in d.get("entries") or []
            for x in e.get("intent") or [] if x.get("ref")}


def words_check(text, brief=False):
    """Refusal lines for the main session's words to an agent: (i) a deliverable for Joaquin without his words, or a
    model figure his words and references never name; (iii) his deliverable put behind other work."""
    if not (FOR_HIM.search(text) and DELIVER.search(text)):
        return []
    out = []
    figs = MODEL_FIG.findall(plan_mod().QUOTE_RE.sub(" ", text))     # a name inside a quote is cited, not asked for
    quotes = plan_mod().his_quotes(text) if brief or figs else []    # ~3 s a quote not yet seen: only when needed
    if brief and not quotes:
        out.append("a deliverable for Joaquin without his words: quote the message that asks for it, verbatim (`plan "
                   "brief <entry> --quote \"<his words>\" --add ...`, or in double quotes in the message); a quote he "
                   "never typed does not count")
    said = " ".join(q for q, _ in quotes).lower()
    refs = None
    for name in figs:
        stem = os.path.splitext(name)[0].rstrip(".")
        if stem.lower() in said:
            continue
        refs = intent_refs() if refs is None else refs
        if stem not in refs:
            out.append("%r as the model figure: Joaquin's quoted words do not name it and he gave it as no reference "
                       "(plan intent --ref); draw what his words ask for" % name)
    for p in AFTER:
        m = p.search(text)
        if m:
            out.append("his deliverable is put behind other work (%r): what he waits on goes first, as its own hand-back "
                       "the moment it is ready; it never waits on work whose output it does not read" % m.group(0))
            break
    return out


# 2026-12-04: two briefs put independent work in sequence ("First: lr searches ... Second: profile read"; "Hand back the
# list ... before the V/B figures"); Joaquin: "There is no reason why those things couldn't be done in parallel". Only the
# main session's addition and messages are read (his quotes and the Order: lines of `plan brief --part/--after/--reads`
# are cut out), never the rendered template.
# "first" before "beside"/"next to"/"left|right panel"/"panel" within a few words is figure layout, not task order.
SEQ = re.compile(r"\b(?:first|second|third)\s*[,:](?!\s*(?:\w+\W+){0,4}?(?:beside|next to|left|right|panel)\b)|\b(?:then|before|after|afterwards)\b|\bonce\b[^.\n]{0,60}\b(?:done|finished|ready|lands?)\b", re.I)
ORDER_LINE = re.compile(r"^Order: part \d+ waits on part \d+; reads: \S.*$", re.M)


def seq_check(text):
    """Refusal lines when the main session's text sequences tasks without the --after/--reads form."""
    t = ORDER_LINE.sub(" ", plan_mod().QUOTE_RE.sub(" ", text))
    m = SEQ.search(t)
    if not m:
        return []
    return ["tasks put in sequence (%r): independent work goes out in parallel, each as its own `plan brief --part \"<task>\"` "
            "handed back the moment it is ready; an order only as `--after i:j --reads \"<the output of part j that part i "
            "reads>\"` (in a message: a line `Order: part i waits on part j; reads: <output>`)" % t[max(0, m.start() - 25):m.end() + 25].strip()]


TALK = re.compile(r"\b(?:talks?|decks?|slides?|presentations?)\b", re.I)


def talk_check(text):
    """Note (2026-12-11): a talk brief sent to the weekly-deck style, never to his real talks; he rejected the deck."""
    if TALK.search(text) and "previous_presentations" not in text:
        return ["a talk brief names his own talks in /home/joaquin/previous_presentations/ as the model"]
    return []


def note(bad):
    """Judgments about wording reach the main session as context, never as a refusal (CLAUDE.md, 2026-12-04)."""
    if bad:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext":
                          "brief_guard notes (not refusals):\n  " + "\n  ".join(bad)}}))
    return 0


def big_owner(to, limit=None):
    """A resumed plan owner whose recorded context (plan show) is at or above `limit` closes after one call (2026-12-07)."""
    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import plan
        limit = limit or plan.CONTEXT_CLOSE
        for e in plan.load()[0]["entries"]:
            o = plan.owner_of(e)
            if o and o["agent"] == to and o.get("state") != "closed" and (o.get("context") or 0) >= limit:
                return ["owner %s is at %dk context: new work goes to a fresh owner (plan brief %s), resume only to "
                        "close it with a hand-off" % (to, o["context"] // 1000, e["id"])]
    except Exception:
        pass                                   # a note only: a plan that does not load blocks nothing
    return []


def main():
    try:
        inp = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    if not isinstance(inp, dict) or inp.get("tool_name") not in (None, "Agent", "SendMessage"):
        return 0
    ti = inp.get("tool_input") or {}
    if inp.get("tool_name") == "SendMessage":
        # the main session's messages to its agents (an agent's own messages go up, not out to work)
        if inp.get("agent_id") or ti.get("to") == "main":
            return 0
        return note(words_check(ti.get("message") or "") + talk_check(ti.get("message") or "") + seq_check(ti.get("message") or "") + big_owner(ti.get("to")))
    bad_model = model_mismatch(ti)
    if bad_model:
        sys.stderr.write(bad_model)
        return 2
    if ti.get("subagent_type") in EXEMPT:
        return 0
    prompt, b = ti.get("prompt") or "", block()
    if b is None:
        return 0
    if cold_read(prompt):
        return 0
    if ti.get("subagent_type") == MECH_TYPE and not block_re(b).search(norm(prompt)):
        return mech_check(prompt)
    if block_re(b).search(norm(prompt)) and not inp.get("agent_id"):
        tt = task_text(ti, prompt)
        note(words_check(tt, brief=True) + seq_check(tt) + talk_check(tt))     # wording is a note, never a refusal (2026-12-04)
    if not block_re(b).search(norm(prompt)):
        sys.stderr.write("brief_guard: this brief lacks the rules block of plan/step_prompt.txt (CLAUDE.md: a brief to "
                         "an agent starts from it). Build it with `python3 tools/plan.py brief <entry> --add "
                         "\"<narrowing>\"` and pass its output whole as the prompt. A read-only review or lookup that "
                         "writes nothing starts its prompt with the line COLD READ: instead.\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
