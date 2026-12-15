"""Write DRIVE_DONE on every site a finished driven search ran on, one `site run` per site: the batch form of
drive.mark_done, for searches whose mark never landed (Jean Zay's full file quota failed 471 s4bft marks that the
driver read as written, 2026-12-15). A search counts as finished when every trial of its driver_state.json is
observed, failed or lost and the driver marked it done (done_marked: Sweep.done, n_trials reached); a write counts only on the site's own
MARKED <name> line. driver_state.json is not touched (a running driver owns it).

    python3 sweep/drive_mark.py [--dry-run] <search name> ...
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sweeps_local")
END = {"observed", "failed", "lost"}


def batch_cmd(names):
    """One site command writing DRIVE_DONE for each name under siteconf.SWEEP_DIR, printing MARKED <name> per write."""
    return ("python -c \"import os, siteconf\nfor n in %r:\n    d = os.path.join(siteconf.SWEEP_DIR, n)\n"
            "    try:\n        os.makedirs(d, exist_ok=True); open(os.path.join(d, 'DRIVE_DONE'), 'w').close(); "
            "print('MARKED', n)\n    except OSError as e:\n        print('NOT_MARKED', n, e)\"" % (sorted(names),))


def marked(out):
    """The names a batch_cmd output confirms, from its printed lines only (never the echoed command)."""
    return {l.split()[1] for l in out.splitlines() if l.startswith("MARKED ") and len(l.split()) == 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    by_site = {}
    for n in a.names:
        st = json.load(open(os.path.join(ROOT, n, "driver_state.json")))
        ts = [t for t in st["trials"].values() if isinstance(t, dict)]
        # the driver's own done_marked says Sweep.done held (n_trials reached); every trial ended is not enough
        # (a search between two waves has all its issued trials ended)
        if not st.get("done_marked") or not ts or any(t.get("status") not in END for t in ts):
            print("%s: not finished, left unmarked" % n)
            continue
        for s in {t["site"] for t in ts}:
            by_site.setdefault(s, set()).add(n)
    for s, names in sorted(by_site.items()):
        if a.dry_run:
            print("%s: would mark %d" % (s, len(names)))
            continue
        got = marked(drive.site("run", s, drive.PROJECT, "--", batch_cmd(names), timeout=300, check=False))
        print("%s: %d of %d marked" % (s, len(got & names), len(names)))
        for n in sorted(names - got):
            print("  not marked on %s: %s" % (s, n))

if __name__ == "__main__":
    main()
