#!/usr/bin/env python3
"""One-time migration (2026-12-17 rebuild): write STUDIES.md, one section per plan entry not done, from plan/plan.yaml.

Each section carries what a fresh agent needs to continue the study: his words, the question, the status, the next
steps with what each waits on, the open questions to Joaquin, the last hand-off and the last passed design. The full
history (every design, finding, dead end) stays in git: `git show 89a51067d:plan/plan.yaml`.
    .venv-cpu/bin/python tools/migrate_studies.py > STUDIES.md
"""
import sys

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


def section(e, kit_lines):
    if e["id"] in KIT:
        full = section(dict(e, id="_" + e["id"]), kit_lines)
        kit_lines += ["", "## %s" % e["id"]] + full[2:]
        e = {k: e.get(k) for k in ("id", "title", "status", "quotes", "decisions", "next", "step_waits", "asks")}
        e["notes_ref"] = "hand-off, design and findings with their numbers: %s (gitignored, KIT values)" % KIT_FILE
    out = ["", "## %s: %s" % (e["id"], one(e.get("title"))), ""]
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
        out.append("- next steps:")
        for k in sorted(nxt, key=lambda s: int(s) if str(s).isdigit() else 999):
            w = waits.get(k) or waits.get(str(k))
            out.append("  - [%s] %s (%s)" % (k, one(nxt[k]), "waits on " + one(w) if w else "ready"))
    asks = [a for a in (e.get("asks") or []) if not a.get("answered_at")]
    if asks:
        out.append("- open questions to Joaquin:")
        for a in asks:
            out.append("  - (%s) %s" % (str(a.get("at", ""))[:10], one(a.get("ask"))))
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
    return out


def main():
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
