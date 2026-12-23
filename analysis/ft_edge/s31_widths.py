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
WIDE = 1.5   # source: the review of 2026-12-23: the from-scratch runs of one recipe and target differ in width only by their training sample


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
                          "target": {k: str(v) for k, v in d.items() if k.startswith("target_") and k != "target_stats_from" and v not in (None, False, [])},
                          "resumed": (c.get("training") or {}).get("resume_seed_best"),
                          "steps": [(c.get("training") or {}).get(k) for k in ("iterations", "increment_steps")], "trafo": str(d.get("amp_trafos")),
                          "stats_from": d.get("target_stats_from"), "switch": ft.get("target_switch"),
                          "parent": ft.get("pretrained_path"), "target_stats": ft.get("target_stats")}))


def read(path, out_json=f"{HERE}/data/s31_widths.json"):
    rows = [json.loads(x) for x in open(path) if x.startswith("{")]
    # a sigma stage (<run>/sigma_stage) continues its own run: not a fine-tune, and no from-scratch run either
    # nor is a continuation of another run (cont_run.py: training.resume_seed_best, fewer steps than its schedule), whose config names no parent;
    # warm_start_idx does not tell them apart, base_experiment sets it to 0 on every run
    cont = lambda r: bool(r.get("resumed")) or (None not in r.get("steps", [None]) and r["steps"][1] > r["steps"][0])
    ok = [r for r in rows if r.get("std") and "sigma_stage" not in r["rd"] and not cont(r)
          and "zz_" not in r["rd"] and not re.search(r"ftedge_s\d+_cont_", r["rd"]) and not r["recipe"].startswith("ho2_")]   # ho2: KIT two-loop values stay out of the repo (D901, D903)
    vb = lambda r: r["switch"] == "vb" or r["target"].get("target_over_born") == "True"
    kind = lambda r: "V/B" if vb(r) else "R" if r["target"].get("target_physics_factor") == "True" else "|M|^2"
    # over_born_tree_r and over_born_on_r keep tree pools and named processes on R: a one-loop target stays V/B
    # every set flag that changes the target's values for its kind (config/amplitudes.yaml); the propagators' settings only with propagators on
    acts = {"V/B": ("loop_", "times_"), "R": ("physics_", "antenna_", "times_"), "|M|^2": ("times_",)}
    def more(r):
        t = {k[7:]: v for k, v in r["target"].items()}
        pre = acts[kind(r)] + (("propagator",) if t.get("propagators") == "True" and kind(r) != "V/B" else ())
        return "".join(f", {k}={v}" for k, v in sorted(t.items()) if k.startswith(pre) and k != "physics_factor")
    key = lambda r: (r["recipe"], kind(r) + more(r))
    own = collections.defaultdict(list)
    for r in ok:
        if not r["parent"] and not r["stats_from"]:
            own[key(r)].append(r["std"])
    out, alone = collections.defaultdict(list), collections.Counter()
    for r in ok:
        if r["parent"] and r["target_stats"] in ("parent", "parent_shared") and "zz_smoke" not in r["parent"]:
            par = re.sub(r"/models/.*", "", r["parent"]).split("runs/")[-1]
            if key(r) not in own:
                alone[(*key(r), par, round(r["std"], 3))] += 1; continue
            out[(*key(r), par)].append(r["std"])
    cells = [{"recipe": k[0], "target": k[1], "parent": k[2], "sigma_parent": float(np.median(v)), "n_ft": len(v),
              "sigma_own": float(np.median(own[k[:2]])), "floor": [float(k0 * np.median(v)) for k0 in (1e-5, 2e-5)], "own_spread": max(own[k[:2]]) / min(own[k[:2]]),
              "rho": float(np.median(v) / np.median(own[k[:2]]))} for k, v in out.items()]
    cells.sort(key=lambda c: -c["rho"])
    for c in cells:
        assert c["own_spread"] < WIDE, f"{c['recipe']} {c['target']}: from-scratch widths differ by x{c['own_spread']:.2f}, not one target"
    assert cells, "no fine-tune with a from-scratch twin: nothing written"
    # one pair per recipe, target and parent's width: parents whose pooled widths agree to 0.1 count once
    g = {(c["recipe"], c["target"], round(c["sigma_parent"], 1)): c["rho"] for c in cells}
    pairs = {"n": len(g), "above_15": sum(v > 15 for v in g.values()), "6_to_15": sum(6 <= v <= 15 for v in g.values()), "below_6": sum(v < 6 for v in g.values())}
    print(pairs)
    lone = [dict(recipe=k[0], target=k[1], parent=k[2], sigma_parent=k[3], n_ft=n) for k, n in alone.most_common()]
    json.dump({"n_runs": len(rows), "n_unreadable": sum("error" in r for r in rows), "n_ft": sum(c["n_ft"] for c in cells), "n_ft_without_scratch_twin": sum(alone.values()),
               "n_continuations": sum(cont(r) and "sigma_stage" not in r["rd"] for r in rows), "pairs": pairs, "cells": cells, "without_scratch_twin": lone},
              open(out_json, "w"), indent=1)
    for c in cells:
        print(f"{c['rho']:8.2f} {c['sigma_parent']:7.3f} {c['sigma_own']:7.3f} x{c['own_spread']:.2f} n{c['n_ft']:4d} {c['target']:6s} {c['recipe'][:48]:48s} {c['parent'][-60:]}")


def self_test():
    import tempfile
    vb, base = {"target_over_born": "True"}, dict(n_std=1, recipe="p.yaml", D=100, trafo="", stats_from=None, switch=None, parent=None, target_stats="parent", resumed=None, steps=[100, 100])
    rows = [dict(base, rd="runs/a/trial_1", std=0.1, target=vb), dict(base, rd="runs/c/trial_1_r1", std=5.0, target=vb, steps=[10680, 34000]),
            dict(base, rd="runs/f/trial_1", std=5.0, target=vb, parent="/x/runs/par/models/m.pt"), dict(base, rd="runs/f/trial_2", std=5.0, target={}, parent="/x/runs/par/models/m.pt")]
    with tempfile.TemporaryDirectory() as d:
        open(d + "/l", "w").write("\n".join(map(json.dumps, rows)))
        read(d + "/l", d + "/o"); o = json.load(open(d + "/o"))
    assert o["n_ft"] == 1 and abs(o["cells"][0]["rho"] - 50) < 1e-9 and o["n_continuations"] == 1 and o["n_ft_without_scratch_twin"] == 1
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1] == "counts":   # what read wrote, for the notes' claims
        d = json.load(open(f"{HERE}/data/s31_widths.json"))
        print(json.dumps({k: d[k] for k in ("n_ft", "n_ft_without_scratch_twin", "n_continuations", "pairs")} | {"rho_max": d["cells"][0]["rho"]})); sys.exit()
    self_test() if sys.argv[1] == "self-test" else collect() if sys.argv[1] == "collect" else read(sys.argv[2])
