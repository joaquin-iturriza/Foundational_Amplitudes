#!/usr/bin/env python3
"""Stop hook (main session only): the turn's last message to Joaquin must not say a thing is "not checked" when a lookup
can settle it (CLAUDE.md, FA: 'A "not checked" that a lookup can settle never reaches me'; 2026-12-02: "I haven't yet
confirmed from the run's own config ..." about processes a one-line grep settled). Refused unless the same message
carries the marker "(no lookup settles this: <why>)". Subagents are not covered. Fails open on unreadable input.
Also (guardrails vi, 2026-12-03): a sentence of the turn's messages to Joaquin claiming run or job state (submitted,
being sent, in the queue, running, done, exists...) about runs, jobs, trials, a batch or a sweep is refused unless the
turn ran a live read (`site runs|poll|logs|status|items`, the item's watchdog check) that names the runs or batch it
names (any live read when it names none)."""
import json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PHRASE = re.compile(r"not checked|haven'?t (yet )?(checked|confirmed|verified)|not yet (checked|confirmed|verified)"
                    r"|not verified|haven\u2019t (yet )?(checked|confirmed|verified)", re.I)
MARKER = re.compile(r"\(no lookup settles this:[^)]+\)", re.I)
MSG = ("notchecked_check: your message says something is not checked/confirmed ('%s'). Read it now (site run / site "
       "logs / the file) and answer, or mark why no lookup settles it with \"(no lookup settles this: <why>)\".")


# ---------------------------------------------------------------- state claims are read first (guardrails vi)
# 2026-12-03 11:58 UTC: "The six runs for n = 1, 2, 3 ... are being set up and submitted now" with no read of the
# registry in the turn and nothing submitted; 11:34: "The 10 remaining Z+4g runs: being sent; done tonight".
CLAIM = re.compile(r"\b(?:submitted|being (?:sent|submitted|set up)|going out|in the queue|queued|(?:is|are|still) "
                   r"running|running (?:now|on)|are done|is done|have finished|has finished|are finished|exists?|"
                   r"done tonight|have ended|has ended|launch(?:ed|ing)|started|driving|running)\b", re.I)
# a promise conditioned on the state ("the run ids when it's submitted") claims nothing yet
COND = re.compile(r"\b(?:when|once|the moment|as soon as|after|until|if|whether)\b[^,;:]*$", re.I)
CONTEXT = re.compile(r"\b(?:runs?|jobs?|trials?|batch(?:es)?|sweeps?|searches|drivers?|waves?|queue|FA-[\w-]+)\b", re.I)
LIVE = re.compile(r"\bsite\s+(?:runs|poll|logs|status|items)\b|watchdog\.py[^\n]*--units|\bsite\s+run\b[^\n]*"
                  r"(?:squeue|condor_q|--units)")
IDENT = re.compile(r"\b[A-Za-z]+-[a-z0-9]+-[0-9a-f]{8}\b|\b(?=[a-f0-9]*[a-f])[0-9a-f]{8}\b")
CLAIM_MSG = ("notchecked_check: your message states run or job state (%r) and this turn read no live state naming "
             "it: run `site runs` / `site poll` / `site logs` (or the item's check) on those runs or that batch, "
             "then say what it shows.")


# an instruction to an agent ("the owner now lists ... and moves them ...") is future work, not run state
ASKED = re.compile(r"\b(?:owner|agents?|worker|reviewer)\b[^.]*\b(?:lists?|moves?|will|is asked to|are asked to|"
                   r"now (?:reads|checks|fixes|writes))\b", re.I)


def _text(c):
    return c if isinstance(c, str) else " ".join(x.get("text", "") or json.dumps(x.get("content", "")) if isinstance(
        x, dict) else str(x) for x in c or [])


def turn(records):
    """(texts to Joaquin, live-read text) of the main session's last turn: from the last user record that is not a
    tool result or Stop-hook feedback."""
    start = 0
    for i, r in enumerate(records):
        if r.get("type") == "user" and not r.get("isSidechain"):
            c = (r.get("message") or {}).get("content")
            if isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in c):
                continue
            if _text(c).lstrip().startswith("Stop hook feedback"):
                continue
            start = i
    texts, reads, live_ids = [], [], set()
    for r in records[start:]:
        c = (r.get("message") or {}).get("content")
        if r.get("type") == "assistant" and isinstance(c, list):
            for x in c:
                if not isinstance(x, dict):
                    continue
                if x.get("type") == "text" and x.get("text", "").lstrip().startswith("Joaquin"):
                    texts.append(x["text"])
                elif x.get("type") == "tool_use" and LIVE.search(json.dumps(x.get("input") or {})):
                    live_ids.add(x.get("id"))
                    reads.append(json.dumps(x.get("input")))
        elif r.get("type") == "user" and isinstance(c, list):
            for x in c:
                if isinstance(x, dict) and x.get("type") == "tool_result" and x.get("tool_use_id") in live_ids:
                    reads.append(_text(x.get("content")))
    return texts, "\n".join(reads)


def unread_claims(records):
    """Sentences of the turn's messages claiming run or job state that no live read of the turn backs: with no read
    at all, or naming runs or a batch no read names."""
    texts, reads = turn(records)
    out = []
    for t in texts:
        t = re.sub(r"\"[^\"]*\"|“[^”]*”", "", t)       # his words quoted are not our claims
        for sen in re.split(r"(?<=[.!?:])\s+|\n+", t):
            m = CLAIM.search(sen)
            if not (m and CONTEXT.search(sen)) or COND.search(sen[:m.start()]):
                continue
            ids = {x for x in IDENT.findall(sen) if not re.fullmatch(r"[0-9]+", x)}
            if not ids and ASKED.search(sen) and not re.search(r"\b(?:launched|submitted|started)\b", sen, re.I):
                continue
            if not reads or (ids and not any(x in reads for x in ids)):
                out.append(sen.strip()[:200])
    return out


# 2026-12-03 15:50: "the 16k searches are launched" while E14396 (DONE, "ltu_hz16k_drive exited rc=1") sat open.
def _claims(texts):
    for t in texts:
        t = re.sub(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d", "", t)
        for sen in re.split(r"(?<=[.!?:])\s+|\n+", t):
            m = CLAIM.search(sen)
            if m and CONTEXT.search(sen) and not COND.search(sen[:m.start()]) and not (
                    ASKED.search(sen) and not IDENT.search(sen) and not re.search(r"\b(?:launched|submitted|started)\b", sen, re.I)):
                yield sen


def _tokens(*words):
    """Distinctive lowercase tokens of an item id or run label: split on non-alphanumerics and letter/digit edges."""
    return {t for w in words for t in re.findall(r"[a-z]+|\d+[a-z]*", w.lower()) if len(t) >= 3} - {"drive", "run", "log"}


def open_failures(records, events_fn):
    """Open failure events (kind FAIL or RUN, or a message with a nonzero rc=) that the turn's messages to Joaquin
    do not name and whose item or run label the claim sentence names: [refusal text]. events_fn() reads the events
    only once a claim is found."""
    texts, _ = turn(records)
    claims = list(_claims(texts))
    if not claims:
        return []
    said, words = "\n".join(texts), set(re.findall(r"[a-z]+|\d+[a-z]*", " ".join(claims).lower()))
    out = []
    for ln in events_fn().splitlines():
        w = ln.split()
        if len(w) < 6 or not re.fullmatch(r"E\d+", w[0]) or w[0] in said:
            continue
        msg = " ".join(w[6:])
        # E14976: a failure the message states by its rc value ("failed with rc=2") is said, though not by event id
        if any(r in said for r in set(re.findall(r"\brc=[1-9]\d*", msg))):
            continue
        if (w[4] in ("FAIL", "RUN") or any(int(x) for x in re.findall(r"\brc=(\d+)", msg))) \
                and _tokens(w[5], w[6] if len(w) > 6 else "") & words:
            out.append("%s says %s: an open failure contradicts a launch/running claim; read it and say it"
                       % (w[0], msg[:200]))
    return out


def main():
    try:
        inp = json.load(sys.stdin)
        if inp.get("agent_id") or inp.get("agent_type"):
            return 0
        last = inp.get("last_assistant_message") or ""
        if not last:    # the transcript's final assistant text block only
            import stop_conditions as sc
            for r in reversed(sc._tail_records(inp.get("transcript_path") or "")):
                bl = [b.get("text", "") for b in ((r.get("message") or {}).get("content") or [])
                      if r.get("type") == "assistant" and isinstance(b, dict) and b.get("type") == "text"]
                if bl:
                    last = bl[-1]
                    break
    except Exception:
        return 0
    try:
        import stop_conditions as sc
        bad = unread_claims(sc._tail_records(inp.get("transcript_path") or ""))
    except Exception:       # noqa: BLE001
        bad = []
    if not bad:
        try:
            fails = open_failures(sc._tail_records(inp.get("transcript_path") or ""), lambda: subprocess.run(
                ["site", "events", "--project", "FA"], capture_output=True, text=True, timeout=60).stdout)
        except Exception:       # noqa: BLE001
            fails = []
        if fails:
            print("notchecked_check: " + fails[0], file=sys.stderr)
            return 2
    if bad:
        print(CLAIM_MSG % bad[0], file=sys.stderr)
        return 2
    last = re.sub(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d", lambda q: q.group(0) if MARKER.search(q.group(0)) else "", last)
    m = PHRASE.search(last)
    if m and not MARKER.search(last):
        print(MSG % m.group(0), file=sys.stderr)
        return 2
    return relay(inp)


def relay(inp):
    """relay_check.py, run from this registered entry: what the message states rests on a primary read."""
    try:
        if "notchecked_check.py:relay" in json.load(open(os.path.join(os.path.dirname(__file__), "disabled.json"))):
            return 0
    except (OSError, ValueError):
        pass
    import relay_check
    why = relay_check.check(inp)
    if why:
        print(why + "\nDISPATCH-CONDITIONS disableable=relay core=", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
