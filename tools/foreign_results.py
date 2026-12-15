"""Driven-sweep observations that are not the trial's own (step 43 of agent_redesign, 2026-12-15).

`site logs` once globbed *<job id>*, and CC's 3-4 digit ids are substrings of older 8-digit ones, so drive.py could
record another run's RESULT_JSON as a trial's result. For every trial of every sweeps_local/<name>/driver_state.json
that has a result file, this prints the trials whose recorded result fails drive._is_own (another hp_idx, or a run dir
of another sweep), with the value recorded. It reads local files only; the trial's own line is re-read with `site logs`.

    python3 tools/foreign_results.py [--root sweeps_local] [names...]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sweep"))
from drive import _is_own  # noqa: E402


def foreign(sweep_dir):
    """(trial, record) of each trial of one driven sweep whose recorded result is not its own."""
    name = os.path.basename(sweep_dir.rstrip("/"))
    st = json.load(open(os.path.join(sweep_dir, "driver_state.json")))
    out = []
    for t in st.get("trials", {}).values():
        if not isinstance(t, dict) or "hp_idx" not in t:
            continue
        f = os.path.join(sweep_dir, "results", "hp%04d_t%d.json" % (t["hp_idx"], t.get("t_steps", 0)))
        if os.path.exists(f):
            rec = json.load(open(f))
            if not _is_own(rec, t, name):
                out.append((t, rec))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sweeps_local")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    dirs = [os.path.join(a.root, n) for n in a.names] or sorted(
        os.path.dirname(p) for p in glob.glob(os.path.join(a.root, "*", "driver_state.json")))
    n = 0
    for d in dirs:
        for t, rec in foreign(d):
            n += 1
            print("%s trial %s hp%04d %s %s: recorded hp_idx=%s run_dir=%s value=%s" % (
                os.path.basename(d), t.get("idx"), t["hp_idx"], t.get("rid"), t.get("status"), rec.get("hp_idx"),
                rec.get("run_dir"), rec.get("objective_value", rec.get("val_loss"))))
    print("FOREIGN %d trials in %d driven sweeps" % (n, len(dirs)))


if __name__ == "__main__":
    main()
