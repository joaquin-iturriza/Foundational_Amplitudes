#!/usr/bin/env python3
"""A plot.py spec with some arms kept, relabelled, and keys set or dropped, written to a new spec (records inlined).

    python3 tools/spec_override.py <spec.json> <out.spec.json> [--keep a0,a4] [--label a2="LLoCa + Maitre factor"]
        [--set legend_cell=false] [--drop fit_top] [--merge other.spec.json:a6:m6] [--out-base <base for plot.py's out>]

Used to put a sent figure into the draft's layout (one arm set per comparison, legend inside the axes) without
touching its reader; draw the result with tools/plot.py.
"""
import argparse, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--keep", default="")
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--merge", action="append", default=[], help="<spec>:<arm>:<new arm>: an arm of another spec of the same x quantity")
    ap.add_argument("--style", action="append", default=[], help="<arm>=<colour>/<marker>: one arm set drawn alike in every panel")
    ap.add_argument("--out-base")
    a = ap.parse_args()
    s = json.load(open(a.spec))
    recs = s["records"]
    if isinstance(recs, str):   # a path to the records, relative to the repo as plot.py reads it
        recs = json.load(open(recs))
    if a.keep:
        keep = a.keep.split(",")
        missing = [k for k in keep if k not in s["arms"]]
        assert not missing, "no such arm: %s" % missing
        s["arms"] = {k: s["arms"][k] for k in keep}
        recs = [r for r in recs if r.get("arm") in keep]
    for m in a.merge:
        f, arm, new = m.rsplit(":", 2)
        o = json.load(open(f))
        orec = json.load(open(o["records"])) if isinstance(o["records"], str) else o["records"]
        assert o.get("xlabel") == s.get("xlabel") and arm in o["arms"] and new not in s["arms"], m
        s["arms"][new] = o["arms"][arm]
        recs = recs + [dict(r, arm=new) for r in orec if r.get("arm") == arm]
    s["records"] = recs
    for kv in a.label:
        k, v = kv.split("=", 1)
        assert k in s["arms"], "no such arm: %s" % k
        s["arms"][k]["label"] = v
    for kv in a.style:
        k, v = kv.split("=", 1)
        assert k in s["arms"], "no such arm: %s" % k
        s["arms"][k]["color"], s["arms"][k]["marker"] = v.split("/")
    for kv in a.set:
        k, v = kv.split("=", 1)
        s[k] = json.loads(v)
    for k in a.drop:
        s.pop(k, None)
    if a.out_base:
        s["out"] = a.out_base
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(s, open(a.out, "w"))
    print(a.out)


if __name__ == "__main__":
    main()
