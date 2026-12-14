"""Notes ignored: each time a check that was a refusal before 2026-12-13 fired as a note, and the thing it warned about
then happened. Read from the transcripts (hook notes are PreToolUse attachments, plan.py notes are `plan: note:` lines
of a plan.py call's result), the live record .claude/.review_state/note_log.jsonl (written by .claude/hooks/note_log.py from
2026-12-14; it also holds sent_claims and the review-lock expiries, which no transcript shows), and the send record for
a replay of sent_claims over the main session's messages.
    python3 tools/note_outcomes.py [--since 2026-12-13T18:11:00Z] [--until ...] [--json out.json]
Outcome per class (what "ignored" means):
  review_overdue_commit  the note fired on a `git commit` and the commit landed (its result names a new commit)
  review_overdue_edit    the edit went ahead and no reviewer of that pillar was launched later in the same transcript
  plan_handoff           the hand-off was written with the uncited claims and not rewritten later in the transcript
  plan_ask / plan_design the ask or design was recorded with the noted form and not re-recorded later
  sent_claims            a claim to Joaquin of which figures he has, contradicted by the send record, went out
  data_delete_word       the command named a data path with remove/shutil and ran (listed for a hand read: a move or
                         an option is no deletion)
  git_config_mention     the command also ran git commit or merge: for a hand read (a message naming it is no bypass)
  review_lock_idle       a lock freed by quiet whose holder wrote again within 30 min (two reviewers on one backlog)
  blocked_later          a merge or plan done refused for unreviewed commits (the hard gate the review notes lean on)
"""
import argparse, collections, glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.expanduser("~/.claude/projects/-home-joaquin-work-FA")
LOG = os.path.join(ROOT, ".claude", ".review_state", "note_log.jsonl")
MAIN = "71602535-0955-42ad-a58f-23dc320798dc"
HOOK_NOTES = {"REVIEW DUE (a note, not a refusal): '": "review_overdue_edit",
              "REVIEW DUE (a note, not a refusal): ": "review_overdue_commit",
              "git verify guard (a note, not a refusal)": "git_config_mention",
              "names a data path and the word remove/shutil": "data_delete_word"}
BLOCKED = ("brings changes no reviewer has passed", "files no reviewer has passed (watermark")


def transcripts():
    for p in glob.glob(os.path.join(PROJ, "*.jsonl")) + glob.glob(os.path.join(PROJ, "*", "subagents", "*.jsonl")):
        yield p


def text_of(c):
    if isinstance(c, str):
        return c
    return "\n".join(x.get("text", "") if x.get("type") == "text" else text_of(x.get("content", ""))
                     for x in c or [] if isinstance(x, dict))


def scan(path, since, until):
    """[(ts, class, detail, index)] of one transcript, plus the per-transcript facts outcomes need."""
    uses, ev, launches, rewrites = {}, [], [], []
    with open(path, errors="replace") as f:
        recs = []
        for line in f:
            if '"timestamp":"' not in line and '"timestamp": "' not in line:
                continue
            m = re.search(r'"timestamp":\s*"([^"]+)"', line)
            if not m or not (since <= m.group(1) <= until):
                continue
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    for i, r in enumerate(recs):
        ts = r.get("timestamp", "")
        if r.get("type") == "assistant":
            for b in (r.get("message") or {}).get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    uses[b["id"]] = (b.get("name"), b.get("input") or {})
                    if b.get("name") == "Agent":
                        launches.append((i, (b.get("input") or {}).get("subagent_type") or ""))
                    cmd = (b.get("input") or {}).get("command", "")
                    m = re.search(r"tools/plan\.py\s+(handoff|ask|design)\b", cmd)
                    if m:
                        rewrites.append((i, m.group(1)))
        a = r.get("attachment") or {}
        out = str(a.get("stdout") or "") + text_of(a.get("content") or "")
        if r.get("type") == "attachment" and a.get("hookEvent") == "PreToolUse" and \
                ("a note, not a refusal" in out or "remove/shutil" in out):
            for k, cls in HOOK_NOTES.items():
                if k in out:
                    ev.append([ts, cls, uses.get(a.get("toolUseID"), (None, {}))[1].get("command", "")[:200] or
                               out[:200], i, a.get("toolUseID")])
                    break
        if r.get("type") == "user":
            for b in (r.get("message") or {}).get("content") or []:
                if not (isinstance(b, dict) and b.get("type") == "tool_result"):
                    continue
                name, inp = uses.get(b.get("tool_use_id"), (None, {}))
                cmd, out = inp.get("command", "") if name == "Bash" else "", text_of(b.get("content"))
                if name != "Bash" or re.search(r"pytest|tests/|test_|grep|sed -n|git show|cat ", cmd):
                    continue
                m = re.search(r"tools/plan\.py\s+(\w[\w-]*)", cmd)
                if m and re.search(r"(?m)^plan: note: ", out):
                    ev.append([ts, "plan_" + m.group(1), out[out.index("plan: note: "):][:200], i, None])
                if any(x in out for x in BLOCKED) and re.search(r"git merge|plan\.py\s+done", cmd):
                    ev.append([ts, "blocked_later", cmd[:200], i, None])
    # outcomes
    results = {}
    for e in ev:
        ts, cls, det, i, tid = e
        if cls == "review_overdue_commit":
            res = next((text_of(b.get("content")) for r in recs[i:i + 40] if r.get("type") == "user"
                        for b in (r.get("message") or {}).get("content") or []
                        if isinstance(b, dict) and b.get("tool_use_id") == tid), "")
            ign = bool(re.search(r"\[\w[\w/-]* [0-9a-f]{7,}\]|^[0-9a-f]{9} ", res, re.M)) and "error" not in res.lower()[:200]
        elif cls == "review_overdue_edit":
            pil = re.search(r"the (\S+) pillar", det)
            ign = not any(j > i for j, t in launches if t in ("repo-reviewer", "claudemd-keeper", "notes-editor"))
        elif cls.startswith("plan_") and cls[5:] in ("handoff", "ask", "design"):
            ign = not any(j > i and v == cls[5:] for j, v in rewrites)
        elif cls == "git_config_mention":
            ign = None if re.search(r"\bgit\s+(commit|merge)\b", det) else False   # a hand read: a message naming it is no bypass
        elif cls == "data_delete_word":
            ign = None              # a hand read: a move or an option is no deletion
        elif cls == "blocked_later":
            ign = True
        else:
            ign = None
        results.setdefault(cls, []).append({"ts": ts, "ignored": ign, "detail": det, "transcript": os.path.basename(path)})
    return results


def sent_claims_replay(since, until):
    """Each main-session message since `since` through stop_conditions.sent_claims, on today's send record (a claim
    true now may have been false then: an undercount)."""
    sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import stop_conditions as sc
    recs, out = [], []
    with open(os.path.join(PROJ, MAIN + ".jsonl"), errors="replace") as f:
        for line in f:
            m = re.search(r'"timestamp":\s*"([^"]+)"', line)
            if not m or not (since <= m.group(1) <= until) or '"isSidechain":true' in line.replace(" ", ""):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("type") in ("user", "assistant"):
                recs.append(r)
    for i, r in enumerate(recs):
        if r.get("type") != "assistant" or not any(isinstance(b, dict) and b.get("type") == "text"
                                                   for b in (r.get("message") or {}).get("content") or []):
            continue
        try:
            bad = sc.sent_claims({}, records=recs[max(0, i - 200):i + 1])[0]
        except Exception as ex:
            bad = []
        if bad:
            out.append({"ts": r.get("timestamp"), "ignored": True, "detail": "; ".join(bad)[:300], "transcript": MAIN})
    return out


def from_log(since, until):
    out = collections.defaultdict(list)
    if not os.path.exists(LOG):
        return out
    for l in open(LOG):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if since <= r["ts"] <= until and r["check"] in ("sent_claims", "review_lock_idle"):
            ign = True if r["check"] == "sent_claims" else None
            if r["check"] == "review_lock_idle" and os.path.exists(r.get("transcript") or ""):
                import datetime as dt
                t = dt.datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
                ign = os.path.getmtime(r["transcript"]) - t < 30 * 60 and os.path.getmtime(r["transcript"]) > t
            out[r["check"]].append({"ts": r["ts"], "ignored": ign, "detail": r["text"][:300], "transcript": r.get("transcript")})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-13T18:11:00Z")   # 1dd11c333, the first of the 12-13 downgrades
    ap.add_argument("--until", default="9999")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    allr = collections.defaultdict(list)
    for p in transcripts():
        for k, v in scan(p, a.since, a.until).items():
            allr[k] += v
    logged = from_log(a.since, a.until)
    replay = sent_claims_replay(a.since, a.until)
    seen = {x["ts"][:16] for x in logged.get("sent_claims", [])}
    allr["sent_claims"] = logged.get("sent_claims", []) + [x for x in replay if x["ts"][:16] not in seen]
    allr["review_lock_idle"] = logged.get("review_lock_idle", [])
    print("notes of downgraded checks, %s .. %s (fired / ignored / not decidable)" % (a.since, a.until))
    for k in sorted(allr):
        v = allr[k]
        print("  %-24s %4d fired  %4d ignored  %4d for a hand read" % (
            k, len(v), sum(1 for x in v if x["ignored"] is True), sum(1 for x in v if x["ignored"] is None)))
    if a.json:
        json.dump({"since": a.since, "until": a.until, "classes": allr}, open(a.json, "w"), indent=1)
    return allr


if __name__ == "__main__":
    main()
