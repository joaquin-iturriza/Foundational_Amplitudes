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


def waiter(inp, pgrep=None, marker=os.path.expanduser("~/.local/share/ccorch/events_waiter.FA.returned"), now=None):
    """(refusals, notes): the main session may not end its turn with no `site events --wait` process alive (2026-12-17:
    15 events sat unrouted ~15 h after a compaction). It returns at once while events are open, so a waiter whose last
    return (the marker's mtime) is under 2 minutes old also passes. Agents are exempt. shortcut: any project's waiter
    counts, the marker is FA's; upgrade if a second project is watched from this session."""
    import time
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    if (pgrep or (lambda: subprocess.run(["pgrep", "-f", "[s]ite events --wait"], capture_output=True).returncode == 0))():
        return [], []
    try:
        if (now or time.time()) - os.path.getmtime(marker) < 120:
            return [], []
    except OSError:
        pass
    return ["no `site events --wait` process is alive: arm 'cd ~/work/FA && site events --wait --project FA' in the background"], []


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
SKIP_STATE = os.path.join(HOOKS, "..", ".skipped_figs")     # '<sha1> <basename> <time> <quoted why> <path>' per deferred figure
# hand-backs from here on are owed until sent or deferred with a reason (the 7-day audit of 2026-12-04 starts here);
# before 2026-12-04 the gate looked only at hand-backs newer than Joaquin's last message, so one word of his dropped them
OWED_FROM = 1795784400       # 2026-11-27T13:00Z
_PNG = re.compile(r"(?<![\w/.~-])((?:~|/)[^\s\"'`()\[\],;:]*\.png)\b")
# working images, never figures for him: scratchpad renders and montages, analysis/**/out/ (repo-reviewer 2026-12-04)
_NOT_OWED = re.compile(r"/scratchpad/|/out/")
REVIEWERS = {"repo-reviewer", "claudemd-keeper", "notes-editor", "design-reviewer", "Explore", "claude-code-guide"}


def _agent_type(agent):
    """The agentType of subagent `agent` (its meta.json in any FA session), '' when not found."""
    import glob
    for m in glob.glob(os.path.expanduser("~/.claude/projects/*-FA/*/subagents/agent-%s.meta.json" % agent)):
        try:
            return json.load(open(m)).get("agentType") or ""
        except (OSError, ValueError):
            pass
    return ""


def _full(p):
    return os.path.realpath(os.path.join(REPO, os.path.expanduser(p)))


def _handled(f, sent, t):
    """The figure a hand-back of time t named went out: its current bytes were sent or deferred with a reason (send_check's
    record, the --skip-figure record); or, redrawn since the hand-back (the version it named is gone), some version of
    it, at the same full path, was sent or deferred after t. `sent`: (time, full path) of the SendUserFile calls in the
    transcript tail. A record from before the path column (2026-12-04) matches by file name."""
    from urllib.parse import unquote
    try:
        h = hashlib.sha1(open(f, "rb").read()).hexdigest()
        mt = os.path.getmtime(f)
    except OSError:
        return True
    f, recs = _full(f), list(sent)
    for state, at in ((SENT_STATE, 6), (SKIP_STATE, 4)):      # the column of the full path in each record
        try:
            lines = open(state).readlines()
        except OSError:
            continue
        for l in lines:
            x = l.split()
            if len(x) < 3:
                continue
            if x[0] == h:
                return True
            try:        # a record from before the path column names the file only: its name is all it can match
                recs.append((float(x[2]), unquote(x[at]) if len(x) > at else "*/" + x[1]))
            except ValueError:
                pass
    return any((p == f or p == "*/" + os.path.basename(f)) and st >= (t - 60 if mt > t else mt) for st, p in recs)


def owed_figures(records=None, spool=SPOOL, since=OWED_FROM, notes=None, caps=None):
    """[(path, hand-back file)] of every .png a non-ROUTINE hand-back for Joaquin names since `since`, existing on
    disk, whose caption its owner checked for him (tools/check_caption.py OK, .captioned_figs: the brief's rule for a
    figure handed back), and whose current bytes were neither sent nor deferred with a reason (python3
    .claude/hooks/stop_conditions.py --skip-figure <path> --why "<reason>"). A path named without that record may be a
    mention (an old figure cited, a file of another name): it goes to `notes`, never owed (2026-12-04)."""
    caps = captioned() if caps is None else caps
    sent = []                       # (time, full path) of each SendUserFile'd file in the transcript tail
    for r in records or []:
        c = (r.get("message") or {}).get("content")
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_use" and "SendUserFile" in (b.get("name") or ""):
                try:
                    sent += [(_epoch(r.get("timestamp")), _full(f)) for f in b["input"].get("files") or []]
                except (ValueError, TypeError, AttributeError):
                    pass
    try:
        names = sorted(os.listdir(spool))
    except OSError:
        return []
    owed = {}
    for n in names:
        try:
            t = int(n.split("_")[0])
        except ValueError:
            continue
        if t < since:
            continue
        try:
            text = open(os.path.join(spool, n), errors="replace").read()
        except OSError:
            continue
        body = re.sub(r"\s*<agent-message[^>]*>.*?follows:\s*", "", text, count=1, flags=re.S).lstrip()
        if body.startswith("ROUTINE:") or "Joaquin" not in body or _agent_type((n.split("_") + [""])[1]) in REVIEWERS:
            continue
        for f in _FIG.findall(body) + [os.path.expanduser(x) for x in _PNG.findall(body)]:
            if f in owed or _NOT_OWED.search(f) or not os.path.isfile(f) or _handled(f, sent, t):
                continue
            if _full(f) in caps:
                owed[f] = n
            elif notes is not None and f not in notes:
                notes.append(f)          # named, never caption-checked for him: maybe a mention, not owed for certain
    return sorted(owed.items(), key=lambda x: x[1])


CAPTIONED = os.path.join(HOOKS, "..", ".captioned_figs")   # '<sha1> <time> <quoted path>' per tools/check_caption.py OK


def captioned():
    """Full paths of every figure whose caption its owner checked for Joaquin (tools/check_caption.py printed OK)."""
    from urllib.parse import unquote
    try:
        return {unquote(l.split()[2]) for l in open(CAPTIONED) if len(l.split()) > 2}
    except OSError:
        return set()


def figures_handed_back(inp, records=None, spool=SPOOL):
    """Every figure a hand-back for Joaquin named since OWED_FROM is sent (SendUserFile) or deferred with a reason;
    refused on every stop until then. "ROUTINE:" reports are exempt."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    named = []
    missing = owed_figures(records, spool, notes=named)
    notes = ["figures a hand-back named, never caption-checked for Joaquin (not owed for certain): " + ", ".join(named)] \
        if named else []
    if not missing:
        return [], notes
    unc = [f for f, _ in missing if _uncommitted(f)]
    return ["figures handed back for Joaquin neither sent nor deferred (%d; all listed by python3 "
            ".claude/hooks/stop_conditions.py --owed): send each (SendUserFile), or defer one with its reason: python3 "
            ".claude/hooks/stop_conditions.py --skip-figure <path> --why \"<reason>\": %s%s"
            % (len(missing), ", ".join(f for f, _ in missing),
               "; producer not committed (its owner commits it before the send): " + ", ".join(unc) if unc else "")], notes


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
    try:                            # these exact bytes sent in an earlier turn (send_check records pdfs since 2026-12-04)
        ever = {l.split()[0] for l in open(SENT_STATE) if l.split()}
    except OSError:
        ever = set()
    sha = lambda p: hashlib.sha1(open(p, "rb").read()).hexdigest()
    missing = sorted(p for n, p in found.items() if n not in sent and sha(p) not in ever)
    if not missing:
        return [], []
    return ["LaTeX of this turn includes pdfs that were not sent: %s; send them (SendUserFile) before ending the turn"
            % ", ".join(missing)], []


def skip_figure(path, why):
    """Record '<sha1> <basename> <time> <quoted why> <path>' in SKIP_STATE: the figure, as it is now, is deferred with a
    reason."""
    import hashlib, time
    from urllib.parse import quote
    with open(SKIP_STATE, "a") as f:
        f.write("%s %s %d %s %s\n" % (hashlib.sha1(open(path, "rb").read()).hexdigest(), os.path.basename(path), time.time(),
                                       quote(why), quote(_full(path))))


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


# D857 (3), 2026-12-06: a claim to Joaquin of which figures he has, checked against the send record
_CLAIM_PNG = re.compile(r"[\w.\-]+\.png\b")
_AGAIN = r"(?!\s+(?:again|this time|now)\b)"              # "not sent again": it was sent before
_CLAIM_NEG = re.compile(r"\b(?:not(?: yet)?(?: been)? sent|never(?: been)? sent|unsent|(?:hasn't|has not|wasn't|was not|isn't|"
                        r"haven't|have not|weren't|were not)(?: yet)?(?: been)? sent)" + _AGAIN + r"\b", re.I)
# only words about what he received: a bare "you have" or "was sent" says nothing of it (repo-reviewer 2026-12-13)
_CLAIM_POS = re.compile(r"\b(?:already sent|sent (?:to you|earlier|yesterday|last night|this morning|today)|already have|"
                        r"you were sent|you received)\b", re.I)


def _sent_ever(name, transcripts, budget=20):
    """True when a SendUserFile call in a main-session transcript sent a file of this name (sends before .sent_figs began,
    2026-11-24 23:29). Every line naming the file is read, not the first (a Read of the figure comes before its send);
    a read that fails or outlasts `budget` seconds is no certain fact: True, no refusal."""
    import shlex
    for t in transcripts:
        cmd = "grep -F -e %s %s | grep -m 1 -F SendUserFile" % (shlex.quote("/" + name + '"'), shlex.quote(t))
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=budget)
        except (OSError, subprocess.TimeoutExpired):
            return True
        if r.stdout.strip():
            return True
    return False


def sent_claims(inp, records=None, state=SENT_STATE, transcripts=None):
    """Refusal (D857 (3)): a line of this turn's text to Joaquin that names a .png and says it was sent / he has it, when
    no file of that name was ever sent (.sent_figs, this turn's SendUserFile calls, the main-session transcripts); or that
    says it was not sent, when the record's latest send of that name holds the bytes on disk now. A line saying both
    ("not resent: you already have it") or neither is no claim."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    texts, now = [], set()
    for r in records:
        if turn_of([r])[0]:
            texts, now = [], set()
        if r.get("type") != "assistant":
            continue
        c = (r.get("message") or {}).get("content")
        texts += [t for t in _texts(c) if starts_with_opener(t)]
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_use" and "SendUserFile" in (b.get("name") or ""):
                now |= {os.path.basename(f) for f in (b.get("input") or {}).get("files") or []}
    claims = []
    for line in re.split(r"[\n;]|(?<=[.!?])\s+", "\n".join(texts)):    # a clause's claim covers its own .png names only
        neg, pos = bool(_CLAIM_NEG.search(line)), bool(_CLAIM_POS.search(line))
        if neg != pos:
            claims += [(n, neg, line.strip()) for n in _CLAIM_PNG.findall(line)]
    if not claims:
        return [], []
    from urllib.parse import unquote
    rec, names, paths = {}, set(), {}                 # name -> (sha1, full path) of its latest send; every name sent
    try:
        for l in open(state):
            x = l.split()
            if len(x) >= 3 and x[1].lower().endswith(".png"):
                names.add(x[1])
                if len(x) < 4 or x[3] != "skip":          # an old 'skip' line: its meaning unread, no certain fact
                    path = unquote(x[6]) if len(x) > 6 else ""
                    paths.setdefault(x[1], set()).add(path)
                    rec[x[1]] = (x[0], path)
    except OSError:
        pass
    if transcripts is None:
        import glob
        transcripts = glob.glob(os.path.expanduser("~/.claude/projects/*-FA/*.jsonl"))
    bad = []
    for n, neg, line in claims:
        if neg and n in rec and rec[n][1] and len(paths[n]) == 1:     # a name sent from two paths: not certain
            try:
                same = hashlib.sha1(open(rec[n][1], "rb").read()).hexdigest() == rec[n][0]
            except OSError:
                same = False
            if same:
                bad.append("%s: the message says it was not sent, but these exact bytes were sent (.sent_figs): %s"
                           % (n, line[:160]))
        elif not neg and n not in names and n not in now and not _sent_ever(n, transcripts):
            bad.append("%s: the message says he has it, but no file of that name was ever sent (.sent_figs, the "
                       "transcripts' SendUserFile calls): %s" % (n, line[:160]))
    return bad, []


def decide_closes_ask(inp, records=None, plan_path=None):
    """Refusal (2026-12-14): this turn ran `site decide FA ... --covers <ids>` naming an entry whose ask, older than the
    decide, is still open (no answered_at, not withdrawn), and no `plan answer|withdraw <entry>` ran in the turn. Plan
    unreadable or covers unparsable: nothing. Shortcut: an entry is named by its id only, as a token of the covers."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    import shlex
    from datetime import datetime
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    calls, results = [], {}
    for r in records:
        if turn_of([r])[0]:
            calls, results = [], {}
        c = (r.get("message") or {}).get("content")
        for b in c if isinstance(c, list) else []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b.get("name") == "Bash":
                calls.append((b.get("id"), (b.get("input") or {}).get("command", ""), r.get("timestamp")))
            elif b.get("type") == "tool_result":
                x = b.get("content")
                results[b.get("tool_use_id")] = x if isinstance(x, str) else " ".join(_texts(x))
    try:
        import yaml
        sys.path.insert(0, os.path.join(REPO, "tools"))
        import plan
        entries = yaml.safe_load(open(plan_path or os.path.join(REPO, "plan", "plan.yaml")))["entries"]
        stamp = lambda t: datetime.fromisoformat(str(t).replace("Z", "+00:00"))
        bad = []
        for cid, cmd, ts in calls:
            try:
                tok = shlex.split(cmd)
            except ValueError:
                continue
            for i, t in enumerate(tok[:-2]):
                if not (t == "site" and tok[i + 1] == "decide" and tok[i + 2] == "FA"):
                    continue
                rest = tok[i + 3:]
                rest = rest[:rest.index("site")] if "site" in rest else rest
                cov = [rest[j + 1] for j, x in enumerate(rest[:-1]) if x == "--covers"] + \
                      [x[9:] for x in rest if x.startswith("--covers=")]
                ids = set(re.findall(r"[\w-]+", " ".join(cov)))
                m = re.search(r"\bD\d+\b", results.get(cid, ""))
                for e, a in plan.open_asks(entries):
                    if e.get("id") in ids:
                        if not ts or stamp(a["at"]) >= stamp(ts):
                            continue
                        if any(re.search(r"\bplan(?:\.py)?\s+(?:answer|withdraw)\s+%s\b" % re.escape(e["id"]), c2)
                               for _, c2, _ in calls):
                            continue
                        d = m.group(0) if m else "D?"
                        bad.append("site decide recorded %s on %s, which still has the open ask of %s: '%s'; close it this "
                                   "turn with `plan answer` or `plan withdraw --decision %s`, or `plan ask` again if his "
                                   "words do not answer it" % (d, e["id"], a["at"], (a.get("ask") or "")[:120], d))
        return bad, []
    except Exception:
        return [], []


POST_COMPACT_READS = (("site digest", r"\bsite\s+digest\b"), ("plan next", r"\bplan(?:\.py)?\s+next\b"),
                      ("site decisions", r"\bsite\s+decisions\b"))


def post_compact_reads(inp, records=None):
    """Refusal (D857, 2026-12-06): a message to Joaquin after the last compaction boundary in the transcript tail, while no
    Bash call since the boundary ran `site digest`, `plan next` and `site decisions`. No boundary in the tail: nothing."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    recs = _tail_records(inp.get("transcript_path") or "") if records is None else records
    cut = max((i for i, r in enumerate(recs) if r.get("subtype") == "compact_boundary"), default=None)
    if cut is None:
        return [], []
    cmds, spoke = [], False
    for r in recs[cut + 1:]:
        if r.get("type") != "assistant":
            continue
        c = (r.get("message") or {}).get("content")
        spoke = spoke or any(starts_with_opener(t) for t in _texts(c))
        cmds += [(b.get("input") or {}).get("command", "") for b in c or []
                 if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash"]
    last = inp.get("last_assistant_message")
    spoke = spoke or starts_with_opener(last)
    miss = [n for n, rx in POST_COMPACT_READS if not any(re.search(rx, c) for c in cmds)]
    if not (spoke and miss):
        return [], []
    return ["the context was compacted and this is the first message to Joaquin without the reads that restore it: run %s "
            "(Bash) this turn, then answer" % ", ".join("`%s`" % n for n in miss)], []


_CLAIM_TOK = re.compile(
    r"FA-[A-Za-z0-9]+-[0-9a-f]{8}\b|\bE\d{4,}\b|(?<![\w.])-?\d+\.\d+(?:\s?(?:×|GPU-h|%))?"
    r"|(?<![\w.])\d+(?:\s?×|\s?x\b|\s?GPU-h\b|%)|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b")


def unread_claims(inp, records=None):
    """Note only (2026-12-14): a number, event id, run id or sha in this turn's text to Joaquin that occurs in no record
    after the turn's opening user message (tool results, hand-backs) and in none of his own messages."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return [], []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    start, texts, his = 0, [], []
    for i, r in enumerate(records):
        m = r.get("message") or {}
        if r.get("type") == "user" and turn_of([r])[0]:
            start, texts = i + 1, []
            his += _texts(m.get("content"))
        elif r.get("type") == "assistant" and i >= start:
            texts += [t for t in _texts(m.get("content")) if starts_with_opener(t)]
    if not texts:
        return [], []
    seen = "\n".join(his) + "\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in records[start:]
                                              if r.get("type") != "assistant")
    notes, done = [], set()
    for line in re.split(r"[\n;]|(?<=[.!?])\s+", "\n".join(texts)):
        for t in _CLAIM_TOK.findall(line):
            core = re.match(r"-?[\w.-]+?(?=\s?(?:×|x|GPU-h|%)$|$)", t.strip()).group(0) if t[0] != "F" else t
            if t in done or core in seen or t in seen:
                continue
            done.add(t)
            notes.append("unread this turn: read its source before sending: %s in '%s'"
                         % (t, line.strip()[:120]))
    return [], notes[:10]


_FROM = re.compile(r'agent-message from="(a[0-9a-f]+)"')


def routine_owed(inp, owed, owners, records=None, hours=6):
    """Note only (2026-12-15, fg_preproc step 5 went silent behind ROUTINE hand-backs): a "ROUTINE:" hand-back this turn
    from the owner of an entry with a request of Joaquin's owed over `hours` h (plan.owed_requests rows `owed`;
    `owners` {agent id: entry}) that this turn's text to him names neither by its id nor by his words: say where that request stands."""
    if inp.get("agent_id") or inp.get("agent_type"):
        return []
    records = _tail_records(inp.get("transcript_path") or "") if records is None else records
    routine, said = set(), []
    for r in records:
        if turn_of([r])[0]:
            routine, said = set(), []
        m = r.get("message") or {}
        if r.get("type") == "user":
            for t in _texts(m.get("content")):
                if "ROUTINE:" in t:
                    routine |= {owners[a] for a in _FROM.findall(t) if a in owners}
        elif r.get("type") == "assistant":
            said += [t for t in _texts(m.get("content")) if starts_with_opener(t)]
    text = "\n".join(said).lower()
    # named by its id or by his words (messages to him carry no internal labels): 4 of the request's longer words
    names = lambda eid, q: eid in text or sum(w in text for w in set(re.findall(r"[a-z_]{5,}", q.lower()))) >= 4
    return ["ROUTINE hand-back from %s, which owes Joaquin step %s, '%s' (%s), nothing sent for %.0f h: your message "
            "to him says where that request stands" % (eid, k, q[:120], at, h)
            for eid, k, q, at, h, _ in owed if eid in routine and h > hours and not names(eid, q)]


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


if __name__ == "__main__" and sys.argv[1:2] == ["--owed"]:
    # the main session's newest transcript by default: without its sends the list is longer than the gate's
    import glob as _g
    _t = sys.argv[2] if sys.argv[2:] else max(_g.glob(os.path.expanduser("~/.claude/projects/*-FA/*.jsonl")) or [""],
                                              key=lambda x: os.path.getmtime(x) if x else 0)
    for _f, _h in owed_figures(_tail_records(_t) if _t else None):
        print("%s  (hand-back %s)" % (_f, _h))

if __name__ == "__main__" and sys.argv[1:2] == ["--skip-figure"]:
    _a = sys.argv[2:]
    if "--why" not in _a or _a.index("--why") + 1 >= len(_a) or len(_a[_a.index("--why") + 1].strip()) < 8:
        sys.exit("--skip-figure <path>... --why \"<why it does not go to Joaquin>\" (a reason is required)")
    _w = _a.index("--why")
    for _p in _a[:_w] + _a[_w + 2:]:
        skip_figure(_p, _a[_w + 1])
