#!/usr/bin/env python3
"""One-time migration (2026-12-17 rebuild): write STUDIES.md, one section per plan entry not done, from plan/plan.yaml.

Each section carries what a fresh agent needs to continue the study: his words, the question, the status, the next
steps with what each waits on, the open questions to Joaquin, the last hand-off and the last passed design. The full
history (every design, finding, dead end) stays in git: `git show 89a51067d:plan/plan.yaml`.
    .venv-cpu/bin/python tools/migrate_studies.py > STUDIES.md

Design H6, H7 (2026-12-18), run once each; the output is pasted into STUDIES.md by Edit (never written to it):
    .venv-cpu/bin/python tools/migrate_studies.py --done      the 26 done entries as sections, each with its folder
                                                              line and its results.tex labels
    .venv-cpu/bin/python tools/migrate_studies.py --earlier   the "earlier" section: one line per FA site item and per
                                                              analysis/ folder that no plan entry or section matches
    .venv-cpu/bin/python tools/migrate_studies.py --folders   the folder line of each existing section
A folder: the analysis/ folder of the same name; else the one the plan entry's notes_ref labels and links cite (the
% src: lines under those labels in docs/results.tex); else the one the section's own text names most; else "none yet".
"""
import collections, json, os, re, sqlite3, sys

sys.path.insert(0, "tools")
import plan  # noqa: E402

HEADER = """# Studies

One section per study. A fresh agent continues a study from its section and its folder (`analysis/<study>/`, or
the paths the section names). Keep each section current: status, runs in flight, next steps (each `ready`,
`waits on <run ids>` or `waits on Joaquin`), questions to Joaquin. Findings go to `docs/results.tex`; a section
only points to them. Full pre-rebuild history: `git show 89a51067d:plan/plan.yaml`.
"""


def one(s, n=None):
    s = " ".join(str(s or "").split())
    return s if n is None or len(s) <= n else s[:n].rstrip() + " ..."


KIT = ("kit_twoloop_data", "two_loop", "kit_benchmark")  # their numbers never go in the repo (D901, D903)
KIT_FILE = "backups/studies_kit.txt"  # gitignored


def section(e, kit_lines, folder=None, labels=None, closed=None):
    """the section's lines; folder, labels and closed (design H6, H7) only for the sections appended after the
    rebuild: closed maps an ask's time to why it is closed (settled or moot), and a done section's plan steps are
    history, so they are not written as next steps."""
    if e["id"] in KIT:
        full = section(dict(e, id="_" + e["id"]), kit_lines, folder, labels, closed)
        kit_lines += ["", "## %s" % e["id"]] + full[2:]
        e = {k: e.get(k) for k in ("id", "title", "status", "quotes", "decisions", "next", "step_waits", "asks")}
        e["notes_ref"] = "hand-off, design and findings with their numbers: %s (gitignored, KIT values)" % KIT_FILE
    out = ["", "## %s: %s" % (e["id"], one(e.get("title"))), ""]
    if folder is not None:
        out.append("- folder: %s" % folder)
    out.append("- status: %s" % e.get("status"))
    if e.get("question"):
        out.append("- question: %s" % one(e["question"]))
    q = e.get("quotes") or []
    if q:
        out.append("- his words:")
        for x in q:
            out.append('  - "%s" (%s%s)' % (one(x.get("text")), str(x.get("said_at", ""))[:16],
                                            ", " + x["decision"] if x.get("decision") else ""))
    if e.get("decisions"):
        out.append("- decisions: %s" % ", ".join(map(str, e["decisions"])))
    nxt, waits = e.get("next") or {}, e.get("step_waits") or {}
    if isinstance(nxt, (str, list)):
        nxt = {str(i + 1): s for i, s in enumerate([nxt] if isinstance(nxt, str) else nxt)}
    if nxt:
        out.append("- next steps:" if e.get("status") != "done" else "- plan's last steps (history, the study is done):")
        for k in sorted(nxt, key=lambda s: int(s) if str(s).isdigit() else 999):
            w = waits.get(k) or waits.get(str(k))
            out.append("  - [%s] %s (%s)" % (k, one(nxt[k]), "waits on " + one(w) if w else "ready"))
    asks = [a for a in (e.get("asks") or []) if not a.get("answered_at")]
    shut = [a for a in asks if closed and str(a.get("at")) in closed]
    asks = [a for a in asks if a not in shut]
    if asks:
        out.append("- open questions to Joaquin:")
        for a in asks:
            out.append("  - (%s) %s" % (str(a.get("at", ""))[:10], one(a.get("ask"))))
    if shut:
        out.append("- questions closed (checked 2026-12-18 against plan/joaquin_log.txt and `site decisions`, design H7):")
        for a in shut:
            out.append("  - (%s) %s; closed: %s" % (str(a.get("at", ""))[:10], one(a.get("ask"), 300),
                                                   closed[str(a.get("at"))]))
    h = e.get("handoff") or {}
    if h.get("state"):
        out.append("- last hand-off (%s): %s" % (str(h.get("written", ""))[:10], one(h["state"])))
        for k in ("running", "files"):
            if h.get(k):
                out.append("  - %s: %s" % (k, one(h[k])))
    d = [x for x in (e.get("designs") or []) if x.get("passed_at")]
    if d:
        out.append("- last passed design (%s): %s" % (str(d[-1]["passed_at"])[:10], one(d[-1].get("question"), 600)))
    f = e.get("findings") or []
    if f:
        out.append("- latest finding (%s): %s" % (str(f[-1].get("at", ""))[:10], one(f[-1].get("text"), 800)))
    if e.get("notes_ref"):
        out.append("- notes: %s" % e["notes_ref"])
    if labels:
        out.append("- results.tex labels: %s" % ", ".join(labels))
    return out


# ------------------------------------------------------------------ design H6, H7
def _labels_by_folder(tex):
    """{label: Counter(folder)}: the analysis/ folders the % src: lines under each label cite."""
    labs = list(re.finditer(r"\\label\{([^}]+)\}", tex))
    out = collections.defaultdict(collections.Counter)
    for i, m in enumerate(labs):
        span = tex[m.end(): labs[i + 1].start() if i + 1 < len(labs) else len(tex)]
        for l in re.findall(r"(?m)^% src:.*$", span):
            for f in re.findall(r"analysis/([\w.-]+)/", l):
                out[m.group(1)][f] += 1
    return out


def folder_for(sid, sec_text, e, folders, lab_f):
    if sid in folders:
        return "analysis/%s/" % sid
    c = collections.Counter()
    for r in re.findall(r"[\w:.-]+", str((e or {}).get("notes_ref") or "")):
        c.update(lab_f.get(r, {}))
    for l in (e or {}).get("links") or []:
        for f in re.findall(r"analysis/([\w.-]+)/?", str(l)):
            c[f] += 5
    c = {k: v for k, v in c.items() if k in folders}
    if c:
        return "analysis/%s/" % max(sorted(c), key=c.get)
    c = collections.Counter(f for f in re.findall(r"analysis/([\w.-]+)/", sec_text or "") if f in folders)
    return "analysis/%s/" % c.most_common(1)[0][0] if c else "none yet"


def labels_for(e, folder, lab_f, n=12):
    """the notes_ref labels, then the labels whose src lines cite the study's own folder (same name only: a shared
    folder would give every study its neighbours' labels)."""
    out = [r for r in re.findall(r"(?:sec|par|fig|tab):[\w.-]+", str(e.get("notes_ref") or ""))]
    if folder == "analysis/%s/" % e["id"]:
        out += sorted(l for l, c in lab_f.items() if e["id"] in c)
    return list(dict.fromkeys(out))[:n]


# Each open ask of a done entry, checked against plan/joaquin_log.txt (from 2026-12-17) and `site decisions --project
# FA` (2026-12-18). Settled or moot: closed, with the reason. Still open: the study reopens (REOPEN).
CLOSED = {
    "2026-11-20T14:07:40+00:00": "settled by D515 (2026-11-20T15:55, \"we just continue but on Z+4g, with the open "
                                 "points\"): the b b~ -> ZZ restart test was not continued; the study went on on Z+4g",
    "2026-11-21T16:56:33+00:00": "settled by D529 (2026-11-23T15:24, \"it's never a question then if you should send a "
                                 "run or not because it changes the configuration\") and moot: the 24-trial searches ran "
                                 "(par:ftm_zng4g) and the study closed on D539's input-settings cause",
    "2026-11-24T21:55:39+00:00": "settled by the rule \"a reviewer's rewording that narrows a claim to its data is "
                                 "applied, then listed\" (CLAUDE.md, What you may do); not yet applied in par:ftm_d539, "
                                 "so the study is running with that step",
    "2026-11-26T08:33:40+00:00": "moot: step 30 superseded step 16's verdict, reading the level gain against the "
                                 "re-measured run-to-run spread (b_c/g 2.09 > R_b 1.40, rerun_spread_c_level.json)",
    "2026-11-25T07:12:27+00:00": "settled by D561 (2026-11-25T11:59, \"not use it where it hurts, and only where it "
                                 "helps\"): step 4 built it (4785e87f8, ba26fb9d1)",
    "2026-11-25T07:43:38+00:00": "settled by D561, as the ask above (the same question asked twice)",
    "2026-12-13T20:51:12+00:00": "moot: it blocked nothing, and a site checkout moves only by `site sync` (CLAUDE.md, "
                                 "Clusters and jobs), never by a hand reset",
    "2026-12-07T15:18:32+00:00": "settled by D887 (2026-12-08, \"redone, use lloca's best lr at the same size\") and "
                                 "D924 (the large-width pretrainings approved)",
}
# done entries that are not done (design H7): an open ask, or work in flight
REOPEN = {
    "finetune_mechanism": ("running (2026-12-18, design H7: one step left; its site item stays done, its decision D510 "
                           "is not in force)",
                           "  - [1] apply the reviewer's rewording of par:ftm_d539's last sentence ('showed at batch "
                           "2048 and in part at batch 128'), through notes-editor, then list it to Joaquin (ready)"),
    "orchestrator_kit": ("running (2026-12-18, design H7: its open question below; site item reopened under D546)",
                         "  - [1] the cluster-side gate test (waits on Joaquin: the question below)"),
    "llm_compare": ("running (2026-12-18, design H7: its open question below, which no decision settles; site item "
                    "reopened under D525)",
                    "  - [1] the off-shellness input's encoding (waits on Joaquin: the question below)"),
    "hp_defaults": ("running (2026-12-18, design H7: its figures are being changed now, uncommitted "
                    "analysis/hp_defaults/figs, and agent_redesign step 38 holds them to be sent)",
                    "  - [2] write the agreed defaults into docs/results.tex (the plan's step 2, below), after the "
                    "figures in flight are sent (waits on agent_redesign step 38)"),
}


def done_sections(entries, folders, lab_f, kit):
    lines = []
    for e in entries:
        if e.get("status") != "done":
            continue
        f = folder_for(e["id"], "", e, folders, lab_f)
        sec = section(e, kit, f, labels_for(e, f, lab_f), CLOSED)
        if e["id"] in REOPEN:
            st, step = REOPEN[e["id"]]
            sec[sec.index("- status: done")] = "- status: " + st
            i = sec.index("- status: " + st) + 1
            sec[i:i] = ["- next steps:", step]
        lines += sec
    return lines


def earlier_section(entries, studies_text, folders, lab_f, db):
    """design H7: every FA site item and analysis/ folder no plan entry or section matches, one line each, with the
    results.tex labels whose src lines cite it."""
    named = {e["id"] for e in entries} | set(re.findall(r"(?m)^## ([\w.-]+)", studies_text))
    used = set(re.findall(r"analysis/([\w.-]+)/", studies_text)) | {e["id"] for e in entries}
    for e in entries:
        used |= set(re.findall(r"analysis/([\w.-]+)/", json.dumps(e.get("links") or [], default=str)))
        for r in re.findall(r"[\w:.-]+", str(e.get("notes_ref") or "")):
            used |= set(lab_f.get(r, {}))
    c = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    items = c.execute("SELECT id, COALESCE(title,''), status, COALESCE(decision,'') FROM items WHERE project='FA' "
                      "ORDER BY id").fetchall()
    cite = lambda name: sorted(l for l, cnt in lab_f.items() if name in cnt)
    out = ["", "## earlier: work recorded only as site items or folders", "",
           "- folder: none (each line names its own)",
           "- status: done",
           "- what: every FA site item and analysis/ folder that no plan entry and no section matches (design H7, "
           "2026-12-18), so every list maps to a section; a line's study reopens as its own section, with his words.",
           "- site items (id: title; status; decision; results.tex labels citing analysis/<id>/):"]
    for i, t, st, d in items:
        if i not in named:
            lab = cite(i)
            out.append("  - %s: %s; %s; %s%s" % (i, one(t, 160), st, d or "no decision",
                                                 "; " + ", ".join(lab[:8]) if lab else ""))
    out.append("- folders (analysis/<name>/; results.tex labels citing it):")
    for f in folders:
        if f not in used and f not in named:
            lab = cite(f)
            out.append("  - analysis/%s/%s" % (f, ": " + ", ".join(lab[:10]) if lab else ": no label cites it"))
    return out


def main_h(mode):
    st, _ = plan.load()
    folders = sorted(d for d in os.listdir("analysis") if os.path.isdir(os.path.join("analysis", d)))
    lab_f = _labels_by_folder(open("docs/results.tex").read())
    text = open("STUDIES.md").read()
    if mode == "--folders":
        E = {e["id"]: e for e in st["entries"]}
        for sid, sec in re.findall(r"(?ms)^## ([\w.-]+):(.*?)(?=^## |\Z)", text):
            print("%s | %s" % (sid, folder_for(sid, sec, E.get(sid), folders, lab_f)))
    elif mode == "--done":
        kit = []
        print("\n".join(done_sections(st["entries"], folders, lab_f, kit)))
        assert not kit, "a done entry is a KIT study: its detail goes to %s by hand" % KIT_FILE
    elif mode == "--earlier":
        print("\n".join(earlier_section(st["entries"], text, folders, lab_f,
                                         os.path.expanduser("~/.local/share/ccorch/runs.db"))))


def main():
    if sys.argv[1:2] and sys.argv[1] in ("--done", "--earlier", "--folders"):
        return main_h(sys.argv[1])
    st, _ = plan.load()
    entries = [e for e in st["entries"] if e.get("status") != "done"]
    order = {"running": 0, "held": 1}
    entries.sort(key=lambda e: (order.get(e.get("status"), 2), e["id"]))
    lines, kit = [HEADER.rstrip()], ["# KIT studies: the detail with numbers (never committed)"]
    for e in entries:
        lines += section(e, kit)
    open(KIT_FILE, "w").write("\n".join(kit) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
