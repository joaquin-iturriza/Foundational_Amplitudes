"""The session-start index (design C3, C5, C11): one line per study in STUDIES.md (id, status, its next steps' waits),
the studies with runs not ended in the run registry (runs.db, by item), the agents' reports not yet sent to Joaquin
(.claude/outbox/<session>.jsonl, via `tools/outbox.py unsent --all`), the studies whose hold disagrees between their
section's status and their `site item` (runs.db items, what siteconf.work_gate enforces), and the supervisor's heartbeat. Printed at
session start and after a compaction, so the main session resumes from the files instead of from a summary.

    python3 tools/studies_index.py [STUDIES.md]
    python3 tools/studies_index.py --questions [STUDIES.md]

--questions (design C6): every open question of every section's "questions to Joaquin" field, numbered and in full,
then a marker line holding a hash of the open-question set, always the last line. The hash lives here only:
question_hash() / marker() (the turn-end question check reads the marker this command prints).
STUDIES_RUNS_DB, STUDIES_HEARTBEAT and STUDIES_OUTBOX_CMD override the sources (tests)."""
import hashlib, os, re, sqlite3, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DB = os.environ.get("STUDIES_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
HEARTBEAT = os.environ.get("STUDIES_HEARTBEAT") or os.path.expanduser("~/.local/share/ccorch/supervisor.FA.heartbeat")
OUTBOX_CMD = os.environ.get("STUDIES_OUTBOX_CMD") or "python3 %s unsent --all" % os.path.join(ROOT, "tools", "outbox.py")
STALE_S = 3 * 1200        # three supervisor intervals (design C4)
ENDED = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "REMOVED", "BOOT_FAIL",
         "PREEMPTED", "DEADLINE")
QFIELD = re.compile(r"^- (?:open )?questions to Joaquin:(.*)$")


def sections(text):
    """[(study id, section text)] in file order."""
    return [(s.splitlines()[0][3:].split(":")[0].strip(), s) for s in re.split(r"(?m)^(?=## )", text)
            if s.startswith("## ")]


def index(text):
    out = []
    for head, sec in sections(text):
        st = re.search(r"^- status: (.*)$", sec, re.M)
        waits = re.findall(r"(ready|waits on [^\n;)]*)", sec.split("- next", 1)[1] if "- next" in sec else "")
        out.append(f"{head}: {st.group(1) if st else '?'}" + (f" | {'; '.join(dict.fromkeys(waits))}" if waits else ""))
    return out


def open_questions(text):
    """[(study, question text)]: the bullets under each section's "questions to Joaquin:" field, in file order."""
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
            for l2 in lines[i + 1:]:
                if not l2.startswith("  "):
                    break
                if l2.startswith("  - "):
                    out.append((head, l2[4:].strip()))
                elif out and out[-1][0] == head:          # a continuation line of the bullet above
                    out[-1] = (head, out[-1][1] + " " + l2.strip())
    return out


def question_hash(qs):
    """The hash of an open-question set: order-free, whitespace-insensitive, over (study, text)."""
    norm = sorted("%s\0%s" % (s, " ".join(q.split())) for s, q in qs)
    return hashlib.sha1("\n".join(norm).encode()).hexdigest()[:12]


def marker(qs):
    return "[open questions: %d, set %s]" % (len(qs), question_hash(qs))


def print_questions(text):
    qs = open_questions(text)
    if not qs:
        print("No open questions to Joaquin.")
    for i, (s, q) in enumerate(qs, 1):
        print("%d. (%s) %s" % (i, s, q))
    print(marker(qs))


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
        out.append("  %s%s: %d run(s) not ended (%s), oldest submitted %s" % (
            item, "" if item in studies else " (no section)", d["n"],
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
        st = re.search(r"^- status: (.*)$", sec, re.M)
        st = st.group(1).strip() if st else "?"
        it = items.get(study)
        if it is None or it == "done":
            continue
        if st.startswith("held") != (it == "held"):
            out.append("  %s: STUDIES.md status '%s' but site item '%s'; make them agree (`site item`, or the "
                       "section, after his words)" % (study, st[:60], it))
    return out or ["  none"]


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
    text = open(args[0] if args else os.path.join(ROOT, "STUDIES.md")).read()
    if qmode:
        print_questions(text)
        return
    lines = index(text)
    assert lines, "no sections found"
    print("STUDIES.md (resume from these sections; read a section whole before acting on it):")
    print("\n".join("  " + l[:300] for l in lines))  # full detail is in the section
    print("Studies with runs not ended (run registry, by item; start a worker for one with no live worker):")
    print("\n".join(in_flight({s for s, _ in sections(text)})))
    print("Holds that disagree between STUDIES.md and the item ledger (siteconf.work_gate submits by the item):")
    print("\n".join(hold_mismatches(text)))
    print("Reports not yet sent to Joaquin (outbox; the first turn sends them with `tools/outbox.py take --all`):")
    print("\n".join(unsent()))
    print(heartbeat())


if __name__ == "__main__":
    main(sys.argv[1:])
