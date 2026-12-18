#!/usr/bin/env python3
"""Run send_check's checks on one figure and caption as if sent: tools/check_caption.py <png> "<caption>".
Prints OK, or each refusal; exit 1 on refusal. (Its .claude/.captioned_figs record went with its only reader,
stop_conditions.owed_figures, retired in design C10.)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".claude", "hooks"))
import send_check as sc


def refusals(path, caption):
    path = os.path.abspath(path)
    ti = {"file_path": path, "caption": caption}
    bad = [l for p in sc.sent_files(ti) for l in sc.check(p, sc.glossary())]
    sc.NOTES.clear()
    sc.NOTES.extend(sc.axes_findings(ti, os.getcwd()))       # notes, never refusals (send_check 2026-12-04)
    bad += sc.tf32_findings(ti, os.getcwd())
    bad += sc.legend_findings(ti, os.getcwd())[0]
    bad += sc.objective_findings(ti, os.getcwd(), sc.NOTES)
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('usage: check_caption.py <png> "<caption>"')
    bad = refusals(*sys.argv[1:])
    print("\n".join(bad) if bad else "OK")
    if sc.NOTES:
        print("notes (not refusals):\n" + "\n".join(sc.NOTES))
    sys.exit(1 if bad else 0)
