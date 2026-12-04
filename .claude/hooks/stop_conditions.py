#!/usr/bin/env python3
"""The Stop conditions plan_check.py takes over (agent redesign, step B1), each returning (refusals, notes):
a refusal is what the turn can clear (save the pdf, flush the notes, answer the question, start the supervisor or the
waiter); a note waits on the outside (an agent, a job, a cluster, Joaquin) and never blocks.

  figure_pairs     figure_pair_guard.sh ported: a .png or .pdf changed since the last passing check without its
                   counterpart (same pruned trees, same marker .claude/.figpair_last, same ignore list)
  context          context_guard.py's Stop branch: a compaction is wanted and the window's questions,
                   answers or commitments are not recorded on the plan or the ledger
  ledger           `site guard --stop`: for a plan_check project, the supervisor and the armed waiter (its open events
                   are plan_check's own); ~/.claude/hooks/ledger_guard.sh stop defers to this (LEDGER_MARK)
  opener           (not registered, 2026-10-31: the opener is Joaquin's drift signal; forcing it hides the drift)
  incidents        a hook disabled by the dispatcher (.claude/hooks/disabled.json): a note
  own_words        D778 (c): the main session's message to Joaquin adds no technical words of its own (own_words)
While a standalone hook is still registered for Stop in the project's settings (before switch-over B), plan_check
skips its condition here, so nothing is asked twice: registered_at_stop()."""
import hashlib, json, os, re, subprocess, sys

HOOKS = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(HOOKS))
LEDGER_MARK = "ledger: site guard --stop"        # ledger_guard.sh stop exits 0 for a project whose plan_check has it
OPENER = "Joaquin"
PRUNE = {"runs", "sweeps", "data", "conda", ".venv", ".git", "worktrees", "compare_models", "IntrinsicDimDeep",
         "scratchpad"}


def registered_at_stop(name, repo=REPO):
    """the standalone hook `name` is still registered for Stop in the project's settings."""
    try:
        s = json.load(open(os.path.join(repo, ".claude", "settings.json")))
    except (OSError, ValueError):
        return False
    return any(re.search(r"(?:^|[/\s\"])%s(?:\"|\s|$)" % re.escape(name), h.get("command", ""))
               for g in (s.get("hooks") or {}).get("Stop") or [] for h in g.get("hooks") or [])


# ------------------------------------------------------------------ figure pairs
def _pruned(dirpath, d, top):
    rel = os.path.relpath(os.path.join(dirpath, d), top)
    return (d in PRUNE or d.startswith(".venv-") or d.startswith("wt-")) and (
        rel.count(os.sep) == 0 or d in ("scratchpad", "IntrinsicDimDeep"))


def figure_pairs(repo=REPO):
    marker = os.path.join(repo, ".claude", ".figpair_last")
    ignore = os.path.join(repo, ".claude", "figure_pair_ignore.txt")
    if not os.path.isdir(os.path.dirname(marker)):      # no .claude here (a test world with no plan): nothing to do
        return [], []
    if not os.path.exists(marker):                      # first run: a baseline, nothing flagged retroactively
        open(marker, "w").close()
        return [], []
    t0 = os.path.getmtime(marker)
    ign = set()
    if os.path.exists(ignore):
        ign = {l.strip() for l in open(ignore) if l.strip()}
    missing = set()
    for dirpath, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if not _pruned(dirpath, d, repo)]
        for f in files:
            if not f.endswith((".png", ".pdf")):
                continue
            p = os.path.join(dirpath, f)
            try:
                if os.path.getmtime(p) <= t0:
                    continue
            except OSError:
                continue
            rel = os.path.relpath(p, repo)
            if rel in ign or f in ign or "run_plots" in rel.split(os.sep):   # fetched run outputs, copies not our figures
                continue
            parts = rel.split(os.sep)
            if parts[0] == "backups":                       # received documents, not figures
                continue
            if parts[0] == "talks" and ("figs" in parts or f.startswith("main.")):   # a deck's inputs and its own pdf/renders
                continue
            stem = rel[:-4]
            for ext in (".png", ".pdf"):
                if not os.path.exists(os.path.join(repo, stem + ext)):
                    missing.add(stem + ext)
    if missing:                                         # the marker stays: the same window is re-checked after the fix
        return ["a figure changed this turn lacks its other format (every figure is saved as both .png and .pdf): "
                + ", ".join(sorted(missing)) + "; generate it, or list a real exception in "
                ".claude/figure_pair_ignore.txt"], []
    open(marker, "w").close()
    return [], []


# ------------------------------------------------------------------ context
def context(inp, repo=REPO, ask=None, steps=None):
    if inp.get("stop_hook_active"):
        return [], []
    sys.path.insert(0, HOOKS)
    import context_guard
    notes = []
    return context_guard.stop_items(inp, ask, repo, steps, notes), notes


# ------------------------------------------------------------------ ledger
def ledger_deferred(path=os.path.expanduser("~/.claude/hooks/ledger_guard.sh")):
    """~/.claude/hooks/ledger_guard.sh stop defers to this project's plan_check (it greps for LEDGER_MARK): only then
    does plan_check ask `site guard --stop` itself, so the two never ask twice."""
    try:
        return "LEDGER_MARK" in open(path).read()
    except OSError:
        return False


def ledger(repo=REPO, site=None):
    site = site or ["site"]
    site = [site] if isinstance(site, str) else list(site)
    try:
        r = subprocess.run(site + ["guard", "--stop", "--project-dir", repo], capture_output=True, text=True,
                           timeout=60)
    except Exception as e:
        return ["the site ledger guard could not run (%r); fix it before ending the turn" % (e,)], []
    if r.returncode == 0:
        return [], []
    if r.returncode != 2:
        return ["site ledger guard failed (exit %d): %s" % (r.returncode, (r.stderr or r.stdout).strip()[-300:])], []
    lines = [l.strip() for l in r.stderr.splitlines() if l.strip() and not l.startswith("site ledger: this turn")]
    return [" ".join(lines)] if lines else ["site ledger guard refused without a reason"], []


# ------------------------------------------------------------------ figures handed back
SPOOL = os.path.expanduser("~/.local/share/ccorch/spool/FA")
_FIG = re.compile(r"[\w./-]*analysis/[\w./-]*figs/[\w.-]+\.png")


def _epoch(ts):
    import datetime
    return datetime.datetime.fromisoformat((ts or "").replace("Z", "+00:00")).timestamp()


def _uncommitted(fig):
    """True when the figure's legend file names a producer not at a committed blob (send_check refuses its send)."""
    sys.path.insert(0, HOOKS)
    try:
        import send_check
        lg = send_check.read_legend(fig)
        return bool(lg) and not send_check.committed(lg[0], lg[1])
    except Exception:
        return False


SENT_STATE = os.path.join(HOOKS, "..", ".sent_figs")


def _sent_same_bytes(f):
    """True when f's current sha1 was recorded by send_check at a SendUserFile of that basename."""
    import hashlib
    try:
        h = hashlib.sha1(open(f, "rb").read()).hexdigest()
        return any(l.split()[:2] == [h, os.path.basename(f)] for l in open(SENT_STATE))
    except OSError:
        return False


def figures_handed_back(inp, records=None, spool=SPOOL, seen=None):
    """a hand-back in the spool newer than Joaquin's last message names a figure (analysis/**/figs/*.png) for him
    and the main session has not SendUserFile'd it (at any time in the session); "ROUTINE:" reports are exempt. Passes when the turn's
    user message lies beyond the tail read."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    since = None
    for r in records:
        if turn_of([r])[0]:
            since = r.get("timestamp")
    try:
        since = _epoch(since)
        names = sorted(os.listdir(spool))
    except (TypeError, ValueError, OSError):
        return [], []
    sent = []                       # (time, basename) of each SendUserFile'd file
    for r in records:
        c = (r.get("message") or {}).get("content")
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_use" and "SendUserFile" in (b.get("name") or ""):
                try:
                    sent += [(_epoch(r.get("timestamp")), os.path.basename(f)) for f in b["input"].get("files") or []]
                except (ValueError, TypeError, AttributeError):
                    pass
    missing = []
    for n in names:
        try:
            t = int(n.split("_")[0])
            text = open(os.path.join(spool, n)).read()
        except (ValueError, OSError):
            continue
        if t <= since:
            continue
        body = re.sub(r"\s*<agent-message[^>]*>.*?follows:\s*", "", text, count=1, flags=re.S).lstrip()
        if body.startswith("ROUTINE:") or "Joaquin" not in body:
            continue
        for f in _FIG.findall(body):
            if _uncommitted(f):
                continue                    # send_check would refuse it anyway: nothing the turn can clear
            try:
                mt = os.path.getmtime(f)    # a send older than the file is of an earlier version
            except OSError:
                continue                    # file not here (a figure the owner will draw): nothing to send yet
            if mt > t:
                continue                    # redrawn after the hand-back: the owner's next hand-back carries it
            if f not in missing and not _sent_same_bytes(f) and not any(b == os.path.basename(f) and st >= mt for st, b in sent):
                missing.append(f)
    if not missing:
        return [], []
    if seen:    # refuse once per figure version: a cold-read agent may still be running, which the turn cannot clear
        try:
            done = set(json.load(open(seen)))
        except (OSError, ValueError, TypeError):
            done = set()
        keys = ["%s@%s" % (f, os.path.getmtime(f)) for f in missing]
        if all(k in done for k in keys):
            return [], ["figures handed back for Joaquin still not sent (refused once already; a cold read may be pending): "
                        + ", ".join(missing)]
        try:
            json.dump(sorted(done | set(keys)), open(seen, "w"))
        except OSError:
            pass
    return ["figures handed back for Joaquin not sent: %s; send them (SendUserFile), or clear one that must not go with: python3 .claude/hooks/stop_conditions.py --skip-figure <path> (no text to the user)"
            % ", ".join(missing)], []


_INC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}")


def latex_pdfs_sent(inp, records=None, repo=REPO):
    """The turn sent (SendUserFile) a text file, or wrote in its message, LaTeX with \\includegraphics{...<name>.pdf}
    (2026-12-03, Joaquin: "you have to send me the pdfs... You have the draft"): every <name>.pdf that exists under
    analysis/ must also have been sent in this turn. {a,b} in a name expands."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    texts, sent = [], set()
    for r in records:
        if turn_of([r])[0]:
            texts, sent = [], set()                    # a new user message opens the turn
        m = r.get("message") or {}
        if r.get("type") != "assistant":
            continue
        texts += _texts(m.get("content"))
        for b in m.get("content") if isinstance(m.get("content"), list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_use" and "SendUserFile" in (b.get("name") or ""):
                for f in (b.get("input") or {}).get("files") or []:
                    sent.add(os.path.basename(f))
                    if f.lower().endswith((".txt", ".tex", ".md")):
                        try:
                            texts.append(open(f).read())
                        except OSError:
                            pass
    names = set()
    for m in _INC.finditer("\n".join(texts)):
        arg = m.group(1).strip()
        g = re.search(r"\{([^{}]*)\}", arg)
        for alt in (g.group(1).split(",") if g else [None]):
            n = os.path.basename(arg[:g.start()] + alt + arg[g.end():] if g else arg)
            if n.lower().endswith((".pdf", ".png")):
                names.add(n[:-4] + ".pdf")
            elif "." not in n:
                names.add(n + ".pdf")
    if not names:
        return [], []
    found = {}
    for d, ds, fs in os.walk(os.path.join(repo, "analysis")):
        ds[:] = [x for x in ds if x not in (".git", "worktrees", "node_modules")]
        for f in fs:
            if f in names:
                found.setdefault(f, os.path.join(d, f))
    missing = sorted(p for n, p in found.items() if n not in sent)
    if not missing:
        return [], []
    return ["LaTeX of this turn includes pdfs that were not sent: %s; send them (SendUserFile) before ending the turn"
            % ", ".join(missing)], []


def skip_figure(path):
    """Record '<sha1> <basename> <time> skip' so figures_handed_back treats these bytes as handled."""
    import hashlib, time
    with open(SENT_STATE, "a") as f:
        f.write("%s %s %d skip\n" % (hashlib.sha1(open(path, "rb").read()).hexdigest(), os.path.basename(path), time.time()))


if __name__ == "__main__" and sys.argv[1:2] == ["--skip-figure"]:
    for _p in sys.argv[2:]:
        skip_figure(_p)


# ------------------------------------------------------------------ opener
SKIP = ("<system-reminder", "[SYSTEM NOTIFICATION", "Stop hook feedback", "<task-notification", "<command-",
        "<local-command", "Caveat:", "[Request interrupted", "Another Claude session sent")


def _texts(content):
    if isinstance(content, str):
        return [content]
    return [c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text"]


def turn_of(records):
    """(id of the user message that opened the turn, the turn's last assistant text) over transcript records."""
    prompt, last = None, None
    for r in records:
        m = r.get("message") or {}
        if r.get("type") == "user" and not r.get("isMeta") and not r.get("isCompactSummary") \
                and r.get("toolUseResult") is None:
            ts = [t.strip() for t in _texts(m.get("content")) if t.strip()]
            if ts and not ts[0].startswith(SKIP) and not any(isinstance(c, dict) and c.get("type") == "tool_result"
                                                             for c in (m.get("content") or []) if not isinstance(m.get("content"), str)):
                prompt, last = r.get("uuid") or hashlib.sha1(ts[0].encode()).hexdigest(), None
        elif r.get("type") == "assistant":
            tx = "".join(_texts(m.get("content"))).strip()
            if tx:
                last = tx
    return prompt, last


def _tail_records(path, nbytes=4 << 20):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            data = f.read().split(b"\n")[1:]
    except OSError:
        return []
    out = []
    for line in data:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def starts_with_opener(text):
    return re.sub(r"^[\W_]+", "", text or "").startswith(OPENER)


def opener(inp, state, records=None):
    """refused once per user message: the turn's last text does not start with the name. `state` is a dict kept by
    the caller (key "opener": the prompts already refused)."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    if records is None:
        records = _tail_records(inp.get("transcript_path") or "")
    prompt, last = turn_of(records)
    last = last or inp.get("last_assistant_message")
    if not last or starts_with_opener(last):
        return [], []
    if not prompt:            # the turn's user message lies beyond the tail read: once per message cannot be kept
        return [], []
    done = state.setdefault("opener", [])
    key = prompt
    if key in done:
        return [], []
    done.append(key)
    del done[:-200]
    return ["the reply does not start with \"%s\" (CLAUDE.md, Talking to me: start every message with 'Joaquin'): start the message with it" % OPENER], []


# ------------------------------------------------------------------ incidents
# ---- D778 (c), audit 2026-12-04: about 17 wrong statements were the main session's own sentences, read from nothing
# that turn, and 6 more were owners' correct reports whose qualifier it lost when rewording them. Its message to Joaquin
# relays owners' sentences verbatim: a word is the main session's own unless it sits in a run of OWN_GRAM words found
# in a hand-back (Agent or SendMessage result, task notification, spool file of the last SPOOL_H hours, a Bash or Read of
# the spool or a subagent transcript), plan show/next/status, the ledger and run-state reads (site decide, items, digest,
# decisions, runs, logs, status, list, events, poll) or Joaquin's messages. Own words may frame (at most OWN_MAX)
# but hold no number or code token (dates, times and decision or event ids aside). Mechanical: no wording is judged.
OWN_GRAM, OWN_MAX, SPOOL_H = 5, 120, 72
_WORD = re.compile(r"\d\d?:\d\d|[A-Za-z0-9](?:[A-Za-z0-9._/+-]*[A-Za-z0-9])?")   # a clock time is one word
_OWN_FREE = re.compile(r"^(?:20\d\d-\d\d-\d\d\S*|\d\d?:\d\d|[de]\d+)$")
_OWN_TECH = re.compile(r"\d|_|\w/[\w.-]+/|\.(?:py|ya?ml|json|sh|tex|png|pdf)$")   # a path, not V/B
_OWN_SRC = re.compile(r"\S*ccorch/spool/FA/\S*")   # the spool source path the relay rule requires; no other path is exempt
# reads the rules oblige the main session to relay: hand-backs, the plan, and the ledger and run state (~/work/CLAUDE.md:
# a hold names its items, start from site digest, run state read in that turn)
_HANDBACK_READ = re.compile(r"ccorch/spool|subagents/agent-|plan\.py\s+(?:show|next|status)|"
                            r"\bsite\s+(?:decide|undecide|decisions|items?|digest|runs|logs|status|list|events|poll)\b")


def _words(text):
    return [w.lower() for w in _WORD.findall(text or "")]


def own_spans(text, sources):
    """[[word, ...]] the maximal runs of `text`'s words not covered by an OWN_GRAM-word run found in `sources`."""
    w = _words(text)
    want = {tuple(w[i:i + OWN_GRAM]) for i in range(len(w) - OWN_GRAM + 1)}
    have = set()
    for src in sources:
        s = _words(src)
        have.update(g for g in (tuple(s[i:i + OWN_GRAM]) for i in range(len(s) - OWN_GRAM + 1)) if g in want)
    cov = [False] * len(w)
    for i in range(len(w) - OWN_GRAM + 1):
        if tuple(w[i:i + OWN_GRAM]) in have:
            cov[i:i + OWN_GRAM] = [True] * OWN_GRAM
    spans, cur = [], []
    for x, c in zip(w, cov):
        if c:
            if cur:
                spans.append(cur)
            cur = []
        else:
            cur.append(x)
    return spans + ([cur] if cur else [])


def relay_sources(records, spool=SPOOL, now=None):
    """Joaquin's messages and the owners' hand-backs of the transcript tail, and spool files of the last SPOOL_H hours."""
    import time
    out, names = [], {}
    for r in records:
        m = r.get("message") or {}
        c = m.get("content")
        if r.get("type") == "assistant":
            for b in c if isinstance(c, list) else []:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    inp = json.dumps(b.get("input") or {})
                    names[b.get("id")] = b.get("name") in ("Agent", "SendMessage", "Task") or (
                        b.get("name") in ("Bash", "Read") and bool(_HANDBACK_READ.search(inp)))
            continue
        if r.get("type") != "user" or r.get("isCompactSummary") or r.get("isMeta"):
            continue                               # a compaction summary is the main session's own words
        if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_result" and names.get(b.get("tool_use_id")):
                    x = b.get("content")
                    out.append(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False))
            continue
        t = "\n".join(_texts(c))
        if not t.lstrip().startswith(SKIP) or t.lstrip().startswith("<task-notification"):
            out.append(t)                          # his message, or an agent's notification with its result
    now = time.time() if now is None else now
    try:
        for n in os.listdir(spool):
            f = os.path.join(spool, n)
            if now - SPOOL_H * 3600 <= os.path.getmtime(f) <= now:
                out.append(open(f, errors="replace").read())
    except OSError:
        pass
    return out


def own_words(inp, records=None, spool=SPOOL, now=None):
    """D778 (c): refusals for the turn's message to Joaquin when its own words (not relayed verbatim from a hand-back
    or his messages) hold a number or code token, or exceed OWN_MAX."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    last = turn_of(records)[1] or inp.get("last_assistant_message") or ""
    if not starts_with_opener(last):
        return [], []
    last = _OWN_SRC.sub(" ", last)
    spans = own_spans(last, relay_sources(records, spool, now))
    spans[0:1] = [spans[0][1:]] if spans and spans[0][:1] == ["joaquin"] else spans[0:1]
    tech = [sp for sp in spans if any(_OWN_TECH.search(x) and not _OWN_FREE.match(x) for x in sp)]
    n = sum(len(sp) for sp in spans)
    if not tech and n <= OWN_MAX:
        return [], []
    show = (tech or sorted(spans, key=len, reverse=True))[:4]
    return ["own words to Joaquin (D778 (c), CLAUDE.md: the main session states nothing technical of its own): %s. "
            "Relay the owner's sentences verbatim, with their sources; a fact no hand-back holds goes back to its owner "
            "(SendMessage), and the message is rewritten without it. Own words: %s" % (
                "%d of them carry a number or code token" % len(tech) if tech else "%d words, above %d" % (n, OWN_MAX),
                " | ".join('"%s"' % " ".join(sp[:25]) for sp in show))], []


def disabled(name, hooks=HOOKS):
    """the hook `name` is listed in disabled.json (an incident turned it off): a check plan_check runs on its behalf is
    off too. An unreadable list counts as nothing disabled (the check runs, as before the list existed)."""
    try:
        return name in (json.load(open(os.path.join(hooks, "disabled.json"))) or {})
    except (OSError, ValueError, TypeError):
        return False


def incidents(hooks=HOOKS):
    try:
        off = json.load(open(os.path.join(hooks, "disabled.json")))
    except (OSError, ValueError):
        return [], []
    if not off:
        return [], []
    return [], ["hooks disabled by an incident, each a mechanical-worker's to fix (python3 tools/hook_incident.py --list; "
                "--resolve once fixed): " +
                "; ".join("%s since %s: %s" % (h, (v.get("time") or "")[:16], (v.get("why") or "")[:160])
                          for h, v in sorted(off.items()))]
