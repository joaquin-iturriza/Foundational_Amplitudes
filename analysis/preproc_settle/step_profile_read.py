#!/usr/bin/env python3
"""q qbar -> Z + n g training step time of LLoCa and L-GATr slim (scripts/job_step_profile.sh), read from the job logs
saved in data/step_profile/<run>.log (`site logs <run> -n 100000`), against Suprio's figure, where both networks train
in about the same time (Joaquin 2026-12-03: "What you say is not what suprio sees..."; 2026-12-04: "did you finally
measure what happened with lloca and slim?").

Per variant: the PROFILE summary total ms/step (steps >= 5, dataloading included) and the SETTINGS line (parameters,
optimizer, diagrams, heads). Prints every variant per GPU and slim/LLoCa per setting; writes
data/step_profile_zng_slim_speed2.plot.json for tools/plot.py.
    python analysis/preproc_settle/step_profile_read.py FA-ccin2p3-b5017ee7 FA-jeanzay-e7b8c843
    python tools/plot.py analysis/preproc_settle/data/step_profile_zng_slim_speed2.plot.json"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "step_profile")


def read(run):
    txt = open(os.path.join(D, run + ".log")).read()
    gpu = re.search(r"^(Tesla \S+|NVIDIA \S+)", txt, re.M)
    v = {}
    for name, ms in re.findall(r"^PROFILE (\S+) \|.*?PROFILE summary over \d+ iters:.*?total ([\d.]+)ms/iter", txt, re.M):
        v.setdefault(name, {})["ms"] = float(ms)
    for name, n, opt, diag, heads in re.findall(
            r"^SETTINGS (\S+) \| (\d+) learnable parameters \| dtype \S+ \| optimizer (\S+) \| diagrams (\S+) \| heads (\d+)", txt, re.M):
        v.setdefault(name, {}).update(params=int(n), optimizer=opt, diagrams=diag == "True", heads=int(heads))
    return (gpu.group(1) if gpu else run), v


# the settings compared: (label, LLoCa variant, slim variant)
PAIRS = [("ours", "lloca_z{n}", "slim_z{n}"),
         ("Suprio's sizes + Adam", "lloca_z{n}_h7_adam", "slim_z{n}_w40_adam"),
         ("Suprio's sizes + Adam, LLoCa diagrams", "lloca_z{n}_h7_adam_diag", "slim_z{n}_w40_adam")]
ARMS = {"lloca_z{n}": ("LLoCa, Muon", "blue", "o", False),
        "lloca_z{n}_h7_adam": ("LLoCa, Adam", "blue", "s", True),
        "lloca_z{n}_h7_adam_diag": ("LLoCa, Adam, diagrams", "blue", "D", True),
        "slim_z{n}": ("slim, Muon", "orange", "^", False),
        "slim_z{n}_w40_adam": ("slim, Adam", "orange", "v", True),
        "slim_z{n}_heads4": ("slim, Muon, 4 heads", "orange", "P", False)}


def main(runs):
    out, recs, panels = {}, [], []
    for run in runs:
        gpu, v = read(run)
        out[run] = {"gpu": gpu, "variants": v, "ratios": {}}
        print(f"== {run} ({gpu})")
        for name in sorted(v):
            print(f"  {name:26s} {v[name].get('ms', float('nan')):7.1f} ms/step  {v[name].get('params', 0)/1e6:.2f}M "
                  f"{v[name].get('optimizer')} diagrams={v[name].get('diagrams')} heads={v[name].get('heads')}")
        for n in (1, 4):
            for lab, l, s in PAIRS:
                l, s = l.format(n=n), s.format(n=n)
                r = v[s]["ms"] / v[l]["ms"]
                out[run]["ratios"][f"Z+{n}g: {lab}"] = r
                print(f"  Z+{n}g slim/LLoCa, {lab}: {v[s]['ms']:.1f}/{v[l]['ms']:.1f} = {r:.3f}")
            panels.append({"label": f"$q\\bar q\\to Z+{n}g$, {gpu.split()[1].split('-')[0]}"})
            for key in ARMS:
                name = key.format(n=n)
                if name in v:
                    recs.append({"panel": len(panels) - 1, "arm": key, "x": v[name]["params"] / 1e6, "y": v[name]["ms"]})
    json.dump(out, open(os.path.join(HERE, "data", "step_profile_zng_slim_speed2.json"), "w"), indent=1)
    spec = {"kind": "panels", "out": "analysis/preproc_settle/figs/step_profile_zng_slim_speed2",
            "panels": panels, "panel_loc": "upper right", "legend": "upper left", "room": True,
            "xlabel": r"$N_{\rm params}\ [10^6]$", "ylabel": r"$t_{\rm step}$ [ms]", "yscale": "log",
            "records": recs,
            "arms": {k: {"label": a[0], "color": a[1], "marker": a[2], "open": a[3], "line": "", "key": k.endswith("heads4")} for k, a in ARMS.items()}}
    json.dump(spec, open(os.path.join(HERE, "data", "step_profile_zng_slim_speed2.plot.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
