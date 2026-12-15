#!/usr/bin/env python3
"""Ack open RUN events of one item on one site whose log shows `Errno 122` (disk quota) or no log at all.
Usage: ack_quota_class.py ITEM SITE [--project FA]. Other events are printed, never acked."""
import argparse, re, subprocess

def sh(*cmd, timeout=110):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return r.stdout + r.stderr

def classify(log):
    if "Errno 122" in log: return "its log shows OSError [Errno 122] Disk quota exceeded (no code defect)"
    if "never wrote a log" in log: return "no log at all (the job could not write its output: quota full)"
    return None

def run(item, site, project="FA", sh=sh):
    pat = re.compile(r"^\s*(E\d+)\s.*\bRUN\s+%s\s+(FA-%s-[0-9a-f]+) ended " % (re.escape(item), re.escape(site)))
    n = 0
    for line in sh("site", "events", "--project", project).splitlines():
        m = pat.match(line)
        if not m: continue
        ev, rid = m.groups(); why = classify(sh("site", "logs", rid))
        if why:
            sh("site", "ack", ev, "--note", f"{rid}: {why}; drivers requeue it off {site}"); n += 1
        else: print(ev, rid, "other")
    print(f"acked {n}"); return n

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("item"); a.add_argument("site"); a.add_argument("--project", default="FA")
    a = a.parse_args(); run(a.item, a.site, a.project)
