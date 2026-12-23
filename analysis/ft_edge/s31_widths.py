"""Step 31 part A: rho = sigma_parent / sigma_own for every fine-tune on a site (step31_design.txt).
A run's data_stats.json holds the (mu, sigma) its target is standardized with: a fine-tune under parent_shared or
parent has its parent's, a run from scratch on one recipe its own. sigma_own of a recipe and target is the median
over the from-scratch runs on it.
    python analysis/ft_edge/s31_widths.py collect            (on the site; one json line per run)
    python analysis/ft_edge/s31_widths.py read <lines file>  -> data/s31_widths.json
"""
import collections, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = ("target_over_born", "target_physics_factor", "target_physics_orders")   # what the target is


def collect():
    import yaml
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for f in sorted(glob.glob("runs/**/data_stats.json", recursive=True)):
        rd = os.path.dirname(f)
        try:
            st, c = json.load(open(f)), yaml.load(open(rd + "/config.yaml"), Loader=loader)
        except Exception as e:
            print(json.dumps({"rd": rd, "error": type(e).__name__})); continue
        s, d, ft = np.ravel(st.get("prepd_std", [])), c.get("data") or {}, c.get("fine_tune") or {}
        # one line per run; the values of a per-process standardization are not one width
        print(json.dumps({"rd": rd, "n_std": len(s), "std": float(s[0]) if len(s) == 1 else None,
                          "recipe": os.path.basename(str(d.get("processes_file"))), "D": d.get("train_subsample"),
                          "target": [str(d.get(k)) for k in TARGET], "trafo": str(d.get("amp_trafos")),
                          "stats_from": d.get("target_stats_from"), "switch": ft.get("target_switch"),
                          "parent": ft.get("pretrained_path"), "target_stats": ft.get("target_stats")}))


def read(path):
    rows = [json.loads(x) for x in open(path) if x.startswith("{")]
    # a sigma stage (<run>/sigma_stage) continues its own run: not a fine-tune, and no from-scratch run either
    ok = [r for r in rows if r.get("std") and "sigma_stage" not in r["rd"]
          and "zz_smoke" not in r["rd"] and not r["recipe"].startswith("ho2_")]   # ho2: KIT two-loop values stay out of the repo (D901, D903)
    vb = lambda r: r["switch"] == "vb" or r["target"][0] == "True"
    key = lambda r: (r["recipe"], "V/B" if vb(r) else "R" if r["target"][1] == "True" else "|M|^2")
    own = collections.defaultdict(list)
    for r in ok:
        if not r["parent"] and not r["stats_from"]:
            own[key(r)].append(r["std"])
    out, alone = collections.defaultdict(list), 0
    for r in ok:
        if r["parent"] and r["target_stats"] in ("parent", "parent_shared") and "zz_smoke" not in r["parent"]:
            if key(r) not in own:
                alone += 1; continue
            par = re.sub(r"/models/.*", "", r["parent"]).split("runs/")[-1]
            out[(*key(r), par)].append(r["std"])
    cells = [{"recipe": k[0], "target": k[1], "parent": k[2], "sigma_parent": float(np.median(v)), "n_ft": len(v),
              "sigma_own": float(np.median(own[k[:2]])), "floor": [float(k0 * np.median(v)) for k0 in (1e-5, 2e-5)], "own_spread": max(own[k[:2]]) / min(own[k[:2]]),
              "rho": float(np.median(v) / np.median(own[k[:2]]))} for k, v in out.items()]
    cells.sort(key=lambda c: -c["rho"])
    json.dump({"n_runs": len(rows), "n_unreadable": sum("error" in r for r in rows), "n_ft": sum(c["n_ft"] for c in cells), "n_ft_without_scratch_twin": alone, "cells": cells},
              open(f"{HERE}/data/s31_widths.json", "w"), indent=1)
    for c in cells:
        print(f"{c['rho']:8.2f} {c['sigma_parent']:7.3f} {c['sigma_own']:7.3f} x{c['own_spread']:.2f} n{c['n_ft']:4d} {c['target']:6s} {c['recipe'][:48]:48s} {c['parent'][-60:]}")


if __name__ == "__main__":
    collect() if sys.argv[1] == "collect" else read(sys.argv[2])
