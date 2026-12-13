#!/usr/bin/env python3
"""The finished run directories under runs/ that scripts/job_cc_move.sh may move off a site (Joaquin 2026-12-03, D759:
"Move whatever you need to move from CC to somewhere where the is space, I don't care"): every run dir of the disk
inventory ($SCRATCH/zz_cc_disk/inv_runs.jsonl, scripts/job_disk_inventory.sh) that still exists, whose newest file is
older than --days, that is not a fine-tune parent or protected run (sweep/prune.py parents()), that no open plan
entry's sweep glob matches (sweep/prune.py open_globs(): the 2026-12-04 move took every ftedge_* run of the open ft_edge
entry off CC, and its reads found no predictions), and that no live job of the user names (squeue name, command or work
dir). Prints one path per line, relative to runs/; a summary on stderr.
    python tools/cc_move_select.py --days 7 > list_of_run_dirs.txt
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def protected(rel, parents):
    """rel is a parent, inside one, or holds one"""
    return any(rel == p or rel.startswith(p + "/") or p.startswith(rel + "/") for p in parents)


def held(rel, holds):
    """the open plan entry whose sweep glob matches rel's family (runs/<family>/...), else None"""
    import fnmatch
    return next((i for i, g in holds if fnmatch.fnmatchcase(rel.split("/")[0], g)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--inv", default=os.path.join(os.environ.get("SCRATCH", ""), "zz_cc_disk", "inv_runs.jsonl"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "sweep")); sys.path.insert(0, os.path.join(ROOT, "tools"))
    import prune
    from delete_debris import newest   # a dir changing under the walk reads as written now
    runs = os.path.join(ROOT, "runs")
    parents = set()
    for p in prune.parents():
        p = os.path.normpath(str(p))
        parents.add(os.path.relpath(p, runs) if os.path.isabs(p) else (p[5:] if p.startswith("runs/") else p))
    holds = prune.open_globs()       # an unreadable plan raises: nothing is selected blind
    live = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%j %o %Z"],
                          capture_output=True, text=True, check=True).stdout
    cut, n, kept = time.time() - a.days * 86400, 0, {"parent": 0, "open entry": 0, "live": 0, "recent": 0}
    for line in open(a.inv):
        r = json.loads(line)
        if r.get("root") != "runs" or not r.get("run"):
            continue
        rel = os.path.relpath(r["run"], "runs")
        d = os.path.join(runs, rel)
        if not os.path.isdir(d):
            continue
        if protected(rel, parents):
            kept["parent"] += 1
        elif held(rel, holds):
            kept["open entry"] += 1
        elif rel.split("/")[0] in live or os.path.basename(rel) in live:
            kept["live"] += 1
        elif newest(d) > cut:
            kept["recent"] += 1
        else:
            print(rel); n += 1
    print("SELECT %d run dirs; kept %s" % (n, kept), file=sys.stderr)


if __name__ == "__main__":
    main()
