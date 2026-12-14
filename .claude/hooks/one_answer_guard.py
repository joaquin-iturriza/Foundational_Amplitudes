#!/usr/bin/env python3
"""PreToolUse (Bash), main session only (no agent_id): one route for Joaquin's answers.
  - a bare `site decide FA` whose --covers names an entry with an open ask (tools/plan.py's own `asks`: no answered_at,
    no withdrawn_at) is refused: `plan answer` writes the ledger and closes the ask (plan.py's own call to site decide
    is a subprocess, no Bash tool call, so it never reaches this guard);
  - a command whose code opens plan/plan.yaml itself (an interpreter's program or heredoc body, or cat/grep/sed/... of
    the file) is refused: the plan is read through tools/plan.py.
An unreadable plan means no refusal of the first kind."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmdparse  # noqa: E402

PLANFILE = re.compile(r"plan\.yaml")
OPENS = re.compile(r"\b(?:open|read_text|safe_load|load|read_bytes)\b|\byaml\b")
INTERP = re.compile(r"^(?:python[0-9.]*|perl|ruby|node)$")
READERS = {"cat", "head", "tail", "less", "more", "grep", "egrep", "fgrep", "rg", "sed", "awk", "wc", "jq", "yq", "nl", "bat"}
READ_MSG = ("read the plan through tools/plan.py (show <id>, questions, next), never by parsing plan/plan.yaml "
            "(CLAUDE.md, working-on-the-plan)")


def covers_of(words):
    out = []
    for i, w in enumerate(words):
        if w == "--covers" and i + 1 < len(words):
            out.append(words[i + 1])
        elif w.startswith("--covers="):
            out.append(w[9:])
    return set(re.split(r"[\s,;]+", " ".join(out))) - {""}


def open_asks(covers):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
    try:
        import plan
        d = plan.load()[0]
    except BaseException:
        return None
    for e in d["entries"]:
        if e["id"] in covers:
            for x in e.get("asks") or []:
                if not x.get("answered_at") and not x.get("withdrawn_at"):
                    return e["id"], x
    return None


def refusal(cmd):
    cmds = cmdparse.commands(cmd) or []
    for ws in cmds:
        if ws[:3] == ["site", "decide", "FA"]:
            hit = open_asks(covers_of(ws))
            if hit:
                eid, x = hit
                return ("%s has the open ask of %s: '%s'. Record his answer with `python3 tools/plan.py answer %s "
                        "--kind K --quote \"<his words>\"`, which writes the ledger and closes the ask; if his words "
                        "answer something else, close or re-ask the open one first"
                        % (eid, x.get("at"), re.sub(r"\s+", " ", str(x.get("ask") or ""))[:120], eid))
        p = cmdparse.prog(ws)
        if p in READERS and any(PLANFILE.search(w) for w in ws[1:]):
            return READ_MSG
    code, bodies = cmdparse.heredocs(cmd)
    progs = []
    for seg in cmdparse.segments(cmdparse.code_text(cmd)) or []:
        if INTERP.match(cmdparse.prog(cmdparse.words(seg)) or ""):
            progs += cmdparse.inline_programs(seg)
    progs += [b for line, b in bodies if re.search(r"\b(?:python[0-9.]*|perl|ruby|node)\b", line)]
    if any(PLANFILE.search(b) and OPENS.search(b) for b in progs):
        return READ_MSG
    return None


def main():
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    if inp.get("tool_name") != "Bash" or inp.get("agent_id") or inp.get("agent_type"):
        return 0
    why = refusal((inp.get("tool_input") or {}).get("command") or "")
    if why:
        sys.stderr.write("one answer guard: refused. %s\n" % why)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
