"""The session-start index (design C3, C5, C11): one line per study in STUDIES.md (id, status, its next steps' waits),
the studies with runs not ended in the run registry (runs.db, by item), the agents' reports not yet sent to Joaquin
(.claude/outbox/<session>.jsonl, via `tools/outbox.py unsent --all`), the studies whose hold disagrees between their
section's status and their `site item` (runs.db items, what siteconf.work_gate enforces), and the supervisor's heartbeat. Printed at
session start and after a compaction, so the main session resumes from the files instead of from a summary.
Design H2-H7 add: the open GUARD and MAINTAIN events and the open ALERTs by site (project FA or none); every
disabled.json entry with its why and expiry ("not his words" for a key with no expiry whose words are not in his log);
the supervisor_off file; every `- at once:` line (H4); every open `told Joaquin` line, oldest first (H5); the sections
with no `- folder:` line (H6); the decisions recorded as setting a key that config/decided.yaml does not cite; done sections as one count; active or held site items no section names (H7).

    python3 tools/studies_index.py [STUDIES.md]
    python3 tools/studies_index.py --questions [STUDIES.md]

--questions: every open question of every section's "questions to Joaquin" field, numbered, its text only (a
question's indented sub-bullets, "- why his:" and the like, are its record and are not printed); for the main session when Joaquin asks for the open list.
STUDIES_RUNS_DB, STUDIES_HEARTBEAT, STUDIES_OUTBOX_CMD, STUDIES_DISABLED (colon-separated disabled.json paths) and
STUDIES_SUPERVISOR_OFF override the sources (tests)."""
import datetime as dt, json, os, re, sqlite3, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, ".claude", "hooks"), os.path.join(ROOT, "tools")]
import decided  # noqa: E402
import words_log  # noqa: E402
DISABLED = (os.environ.get("STUDIES_DISABLED") or "%s:%s" % (os.path.join(ROOT, ".claude", "hooks", "disabled.json"),
            os.path.expanduser("~/.claude/hooks/disabled.json"))).split(":")
SUP_OFF = os.environ.get("STUDIES_SUPERVISOR_OFF") or os.path.join(ROOT, ".claude", "supervisor_off")
RUNS_DB = os.environ.get("STUDIES_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
HEARTBEAT = os.environ.get("STUDIES_HEARTBEAT") or os.path.expanduser("~/.local/share/ccorch/supervisor.FA.heartbeat")
OUTBOX_CMD = os.environ.get("STUDIES_OUTBOX_CMD") or "python3 %s unsent --all" % os.path.join(ROOT, "tools", "outbox.py")
STALE_S = 3 * 1200        # three supervisor intervals (design C4)
ENDED = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "REMOVED", "BOOT_FAIL",
         "PREEMPTED", "DEADLINE", "REVOKED")
QFIELD = re.compile(r"^- (?:open )?questions to Joaquin:(.*)$")


def sections(text):
    """[(study id, section text)] in file order; only a `## <id>:` heading starts one (sweep/prune.py's HEADING), so a
    `## ` line inside a section stays in it."""
    return [(s.splitlines()[0][3:].split(":")[0].strip(), s) for s in re.split(r"(?m)^(?=## [A-Za-z0-9_.-]+:)", text)
            if s.startswith("## ")]


def status(sec):
    st = re.search(r"^- status:[ \t]*(.*)$", sec, re.M)
    return st.group(1).strip() if st else "?"


def is_done(sec):
    return status(sec).lower().startswith("done")      # as sweep/prune.py sections_text and tools/repo_hygiene.py


FLIGHT = re.compile(r"(?m)^- in flight:.*(?:\n[ \t]+.*)*")
AGENT_ID = re.compile(r"\b[0-9a-f]{16,17}\b")        # tools/repo_hygiene.py in_flight_ids reads the same


def flight_ids(sec):
    """the agent ids the section's `- in flight:` field names (inline or on its indented lines)"""
    return [a for f in FLIGHT.finditer(sec) for a in AGENT_ID.findall(f.group(0))]


def index(text):
    """one line per study not done, then one count line for the done ones (design H7: the index stays short)."""
    out, done = [], []
    for head, sec in sections(text):
        if is_done(sec):
            done.append(head)
            continue
        nxt = re.search(r"^- next steps:.*\n((?:[ \t]+.*\n?)*)", sec, re.M)   # that field only, not plan history
        waits = re.findall(r"(ready|waits on [^\n;)]*)", nxt.group(0) if nxt else "")
        out.append(f"{head}: {status(sec)}" + (f" | {'; '.join(dict.fromkeys(waits))}" if waits else ""))
    if done:
        out.append("%d done section(s), not listed (read one by its name when the work touches it)" % len(done))
    return out


def no_folder(text):
    """design H6: the sections with no `- folder:` line (a note)."""
    return [h for h, sec in sections(text) if not re.search(r"^- folder: ", sec, re.M)]


def at_once_lines(text):
    """design H4: every `- at once:` line, with its study; one forgotten after its result lets one later report through unbatched."""
    return ["  %s: %s" % (h, m.group(0)[2:]) for h, sec in sections(text)
            for m in re.finditer(r"^- at once: .*$", sec, re.M)]


def told_lines(text):
    """design H5: every open `told Joaquin <date>` line, oldest first."""
    found = []
    for h, sec in sections(text):
        tag = " (section done)" if is_done(sec) else ""     # a line left in a closed section: remove it or reopen
        for l in sec.splitlines():
            m = re.search(r"told Joaquin (\d{4}-\d{2}-\d{2})", l)
            if m:
                found.append((m.group(1), h + tag, " ".join(l.split())))
    return ["  %s: %s" % (h, l[:300]) for _, h, l in sorted(found, key=lambda x: x[0])]


def field_gaps(text):
    """design H11, as notes: a not-done section with no item at all (one whose item is done is a hold_mismatches line,
    not said twice), and one whose item has a --match but whose section has no `- runs:` line."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)
        items = {i: m for i, m in c.execute("SELECT id, COALESCE(match,'') FROM items WHERE project='FA'")}
    except sqlite3.Error as e:
        return ["  the item ledger could not be read: %s" % e], []
    secs = [(h, sec) for h, sec in sections(text) if not is_done(sec)]
    no_item = [h for h, _ in secs if h not in items]
    no_runs = [h for h, sec in secs if items.get(h, "").strip() and not re.search(r"^- runs:", sec, re.M)]
    return no_item, no_runs


def orphan_items(text):
    """design H7: active or held FA site items that no section names, by its id or in a step."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)
        items = c.execute("SELECT id, status FROM items WHERE project='FA' AND status IN ('active', 'held') "
                          "ORDER BY id").fetchall()
    except sqlite3.Error as e:
        return ["  the item ledger could not be read: %s" % e]
    return ["  %s (%s)" % (i, st) for i, st in items if not re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(i), text)]


def events():
    """design H2: the open GUARD and MAINTAIN events one line each, the open ALERTs counted by site with the newest 3
    (queue, launch, mechanical and other site-less alerts under "no site"); project FA, or none (GUARD events)."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)
        rows = c.execute("SELECT id, kind, COALESCE(key,''), COALESCE(msg,'') FROM events WHERE acked IS NULL AND "
                         "kind IN ('GUARD', 'MAINTAIN', 'ALERT') AND (project='FA' OR project IS NULL) ORDER BY id"
                         ).fetchall()
        sites = [s for s, in c.execute("SELECT DISTINCT site FROM runs WHERE project='FA' AND site IS NOT NULL")]
    except sqlite3.Error as e:
        return ["  the run registry's events could not be read: %s" % e]
    out = ["  E%d %s %s: %s" % (i, k, key[:60], " ".join(m.split())[:200]) for i, k, key, m in rows if k != "ALERT"]
    groups = {}
    for i, k, key, m in rows:
        if k == "ALERT":
            # by the key (site-down:<site>, a DISK command, a check's alert text); a message only mentions sites
            site = next((s for s in sites if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(s), key)), None)
            groups.setdefault(site or "no site", []).append((i, key, m))
    for site, al in sorted(groups.items()):
        out.append("  ALERT %s: %d open; newest: %s" % (site, len(al), " | ".join(
            "E%d %s: %s" % (i, key[:40], " ".join(m.split())[:100]) for i, key, m in al[-3:][::-1])))
    return out or ["  none"]


def disabled_entries():
    """design H3: every disabled.json entry, with its why and its expiry; a key with no expiry is his only while its
    words are still found in his log."""
    out = []
    for p in DISABLED:
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        for k, v in sorted(d.items()):
            if v.get("expires"):
                how = "expires %s" % v["expires"]
            elif v.get("words") and words_log.span_in_log(v["words"], v.get("words_key")):
                how = 'his words "%s"' % v["words"][:100]
            else:
                how = "not his words (no expiry and no words of his in the log): resolve it or ask him"
            out.append("  %s (%s): %s; why: %s" % (k, p.replace(os.path.expanduser("~"), "~"), how,
                                                  " ".join(str(v.get("why")).split())[:200]))
    return out or ["  none"]


def supervisor_off_line():
    try:
        rec = json.load(open(SUP_OFF))
    except OSError:
        return None
    except ValueError:
        rec = {}
    w = str(rec.get("words") or "")
    ok = bool(w) and words_log.span_in_log(w, rec.get("key"))
    return "supervisor check OFF %s: \"%s\"" % ("on his words" if ok else "but NOT honoured (not his words in the log)",
                                              w[:160])


def open_questions(text):
    """[(study, question text)]: the bullets under each section's "questions to Joaquin:" field, in file order; a
    bullet's indented sub-bullets ("    - why his: ...", and their continuation lines) are its record, not the question."""
    out = []
    for head, sec in sections(text):
        lines = sec.splitlines()
        for i, l in enumerate(lines):
            m = QFIELD.match(l)
            if not m:
                continue
            inline = m.group(1).strip()
            if inline and inline.lower() not in ("none", "none."):
                out.append((head, inline))
            rec = False
            for l2 in lines[i + 1:]:
                if not l2.startswith("  "):
                    break
                if l2.startswith("  - "):
                    out.append((head, l2[4:].strip()))
                    rec = False
                elif l2.lstrip().startswith("- "):
                    rec = True
                elif out and out[-1][0] == head and not rec:   # a continuation line of the bullet above
                    out[-1] = (head, out[-1][1] + " " + l2.strip())
    return out


def print_questions(text):
    qs = open_questions(text)
    if not qs:
        print("No open questions to Joaquin.")
    for i, (s, q) in enumerate(qs, 1):
        print("%d. (%s) %s" % (i, s, q))


def in_flight(studies):
    """[line] per item with registered runs not ended: count, states, oldest submission."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)
        rows = c.execute("SELECT COALESCE(item,'(no item)'), state, submitted FROM runs WHERE project='FA' AND "
                         "COALESCE(state,'') NOT IN (%s)" % ",".join("?" * len(ENDED)), ENDED).fetchall()
    except sqlite3.Error as e:
        return ["  the run registry could not be read: %s" % e]
    by = {}
    for item, st, sub in rows:
        d = by.setdefault(item, {"n": 0, "st": {}, "old": sub or 0})
        d["n"] += 1
        d["st"][st or "?"] = d["st"].get(st or "?", 0) + 1
        d["old"] = min(d["old"], sub or 0) if sub else d["old"]
    out = []
    for item, d in sorted(by.items()):
        age = (time.time() - d["old"]) / 86400 if d["old"] else None
        note = " (no section)" if item not in studies else "" if flight_ids(studies[item]) else \
            " (its section's in flight names no worker)"
        out.append("  %s%s: %d run(s) not ended (%s), oldest submitted %s" % (
            item, note, d["n"],
            ", ".join("%s %d" % kv for kv in sorted(d["st"].items())), "%.1f days ago" % age if age is not None else "?"))
    return out or ["  none"]


def hold_mismatches(text):
    """[line] per study whose hold disagrees between its section's status and its `site item` (the items table of
    runs.db, which siteconf.work_gate enforces at submission): held in one place and not in the other."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)
        items = dict(c.execute("SELECT id, status FROM items WHERE project='FA'").fetchall())
    except sqlite3.Error as e:
        return ["  the item ledger could not be read: %s" % e]
    out = []
    for study, sec in sections(text):
        st = re.search(r"^- status:[ \t]*(.*)$", sec, re.M)
        st = st.group(1).strip() if st else "?"
        it = items.get(study)
        if it is None:
            continue
        if it == "done":
            if not st.lower().startswith("done"):
                out.append("  %s: STUDIES.md status '%s' but site item 'done' (reopening it needs its own decision in "
                           "force: `site item set FA %s --decision D<n>`, else his call)" % (study, st[:60], study))
            continue
        if st.startswith("held") != (it == "held"):
            out.append("  %s: STUDIES.md status '%s' but site item '%s'; make them agree (`site item`, or the "
                       "section, after his words)" % (study, st[:60], it))
    return out or ["  none"]


def unset_decisions():
    """[line] per decision in force recorded with `site decide --sets <key>` whose number config/decided.yaml does not
    hold: decided, and no run is checked against it (agent_redesign [63]: D946)."""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=30)
        rows = c.execute("SELECT id, note, quote FROM decisions WHERE project='FA' AND in_force=1 AND note LIKE 'sets %' "
                         "AND note NOT LIKE 'sets none%' ORDER BY recorded").fetchall()
        have = {r["decision"] for r in decided.table()} if rows else set()
    except Exception as e:      # noqa: BLE001  a broken table must not cut the index short
        return ["  could not be read: %r" % (e,)]
    return ['  %s %s: "%s"' % (d, n, q[:160]) for d, n, q in rows if d not in have]


def needs_worker_lines():
    """agent_redesign step 51: the running studies that need a worker, the main session's own calls, the holds with no
    words of his (tools/needs_worker.py; the whole listing, the told file is take's)."""
    try:
        import needs_worker
        return needs_worker.lines(needs_worker.needs(open(STUDIES_PATH[0]).read())) or [
            "No running study needs a worker (tools/needs_worker.py)."]
    except Exception as e:      # noqa: BLE001
        return ["tools/needs_worker.py failed: %r: run it by hand" % (e,)]


STUDIES_PATH = [os.path.join(ROOT, "STUDIES.md")]


def heartbeat():
    try:
        age = time.time() - int(open(HEARTBEAT).read().strip())
    except (OSError, ValueError):
        return "supervisor: no heartbeat (%s): not running; start `site supervise --project FA`" % HEARTBEAT
    if age > STALE_S:
        return "supervisor: STALE, last pass %.0f min ago (over 3 intervals): restart `site supervise --project FA`" % (
            age / 60)
    return "supervisor: alive, last pass %.0f min ago" % (age / 60)


def unsent():
    try:
        r = subprocess.run(OUTBOX_CMD, shell=True, capture_output=True, text=True, timeout=60, cwd=ROOT)
    except Exception as e:      # noqa: BLE001
        return ["  the outbox could not be read: %r" % (e,)]
    if r.returncode:
        return ["  the outbox could not be read: %s" % (r.stderr or r.stdout).strip()[-200:]]
    return ["  " + l for l in r.stdout.splitlines() if l.strip()] or ["  none"]


def main(argv):
    qmode = "--questions" in argv
    args = [a for a in argv if a != "--questions"]
    STUDIES_PATH[0] = args[0] if args else STUDIES_PATH[0]
    text = open(STUDIES_PATH[0]).read()
    if qmode:
        print_questions(text)
        return
    lines = index(text)
    assert lines, "no sections found"
    print("STUDIES.md (resume from these sections; read a section whole before acting on it):")
    print("\n".join("  " + l[:300] for l in lines))  # full detail is in the section
    print("\n".join(needs_worker_lines()))
    print("Studies with runs not ended (run registry, by item):")
    print("\n".join(in_flight(dict(sections(text)))))
    print("Holds that disagree between STUDIES.md and the item ledger (siteconf.work_gate submits by the item):")
    print("\n".join(hold_mismatches(text)))
    print("Reports not yet sent to Joaquin (outbox; the first turn sends them with `tools/outbox.py take --all`):")
    print("\n".join(unsent()))
    print(heartbeat())
    off = supervisor_off_line()
    if off:
        print(off)
    print("Raised by the supervisor or the guards, open (fix each by a mechanical-worker, or ack it with what was done):")
    print("\n".join(events()))
    print("Checks switched off (disabled.json; on again with `tools/hook_incident.py --resolve <hook>`):")
    print("\n".join(disabled_entries()))
    for title, lines in (("The next checked report of these studies goes to Joaquin at once (remove the line with the result he asked "
                          "for):", at_once_lines(text)),
                         ("What you told Joaquin you would do, open, oldest first:", told_lines(text)),
                         ("Active or held site items no section names (give each a section or a step):",
                          orphan_items(text)),
                         ("Decided for every run, and no run is checked against it (write its row in config/decided.yaml "
                          "now, with the default in config/):", unset_decisions())):
        if lines:
            print(title)
            print("\n".join(lines))
    gaps = field_gaps(text)
    if gaps[0] and gaps[0][0].startswith("  the item ledger"):
        print(gaps[0][0])
    else:
        for title, ids in (("Sections not done with no site item (add one before its first submission: `site item add "
                            "FA <study> --decision D<n> --match '<globs>'`)", gaps[0]),
                           ("Sections not done whose item has a --match but no `- runs:` line (copy the --match into "
                            "it)", gaps[1])):
            if ids:
                print("%s (%d): %s" % (title, len(ids), ", ".join(ids)))
    nf = no_folder(text)
    if nf:
        print("Sections with no `- folder:` line (%d; set it when you next edit the section): %s" % (
            len(nf), ", ".join(nf)))


if __name__ == "__main__":
    main(sys.argv[1:])
