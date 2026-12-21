"""finetune_mechanism step [3], design_2026-12-18.txt v4 (D519 "get to the bottom of what's happening", D746 "fine-tunes
never standardize the target with its own statistics"): the q q~ -> Z+4g fine-tunes rerun with
fine_tune.target_stats=parent_shared, at their own-statistics twins' chosen trials, seeds 42-44:
  1e4/b128: Fg_ps (9-process gluon/Z parent, best checkpoint), Fn_ps (28-process parent without the two settings,
            final), Fn_pre_ps (the same parent's step-56000 snapshot, at Fn's HPs), F_ps (28-process parent with both
            settings); 1e3/b128: Fg_ps, Fn_ps, Fn_pre_ps; 1e4/b2048: F_ps, Fn_ps.
Measure: best val MSE(log|M|^2) = min val mu-MSE x each run's own data_stats.json prepd_std^2 (the parent's pooled
sigma under parent_shared; asserted against the values read on CC 2026-12-21: 2.442 gluon parent, 2.497 both
28-process parents). The own-statistics twins and scratch S come from the committed reads zng4g_ftnoset_b<B>.json and
zng4g_d1e3.json. Ratios: three-seed geometric means with the 2-sigma seed interval (zng4g_d1e3_read.ratio).
Rules (v4): Fg_ps/Fn_pre_ps (1e4: covers 1 -> the Fg gain came from the stage; below 1 -> Fn_pre_ps's own search
first; 1e3: above 1 -> breadth counts at 1e3 whatever the stage, else Fn_pre_ps's own search first); Fg_ps/Fn_ps
(dilution: hi < 1 yes, lo > 1 gluon worse, lo > 0.65 no effect of the needed size); F_ps/Fn_ps (the settings' cost);
X_ps/X (the cost of own statistics); X_ps/S: lo > 1, or X_ps/X lo > 1 -> X_ps's own search under parent_shared
before any "fine-tuning is worse" statement; hi <= 1 -> not worse under parent_shared; else unresolved.

    python3 analysis/finetune_mechanism/zng4g_ps_read.py [--cached]
        -> data/zng4g_ps.json, figs/zng4g_ps.spec.json, figs/zng4g_ps (tools/plot.py)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from analysis.common.readers import site_python  # noqa: E402
from zng4g_readout import CC  # noqa: E402
from zng4g_d1e3_read import REMOTE, ratio  # noqa: E402

SEEDS = (42, 43, 44)
# cell -> arm -> (run-name stem, parent's pooled sigma, own-statistics twin in the committed read or None)
CELLS = {
    "1e4_b128": {"Fg": ("ftmech_zng4g_ftglups_b128", 2.442, "Fg"), "Fn": ("ftmech_zng4g_ftnosetps_b128", 2.497, "Fn"),
                 "Fn_pre": ("ftmech_zng4g_ftnosetpreps_b128", 2.497, None), "F": ("ftmech_zng4g_ftps_b128", 2.497, "F")},
    "1e3_b128": {"Fg": ("ftmech_zng4g_d1e3_ftglups_b128", 2.442, "Fg1k"),
                 "Fn": ("ftmech_zng4g_d1e3_ftnosetps_b128", 2.497, "Fn1k"),
                 "Fn_pre": ("ftmech_zng4g_d1e3_ftnosetpreps_b128", 2.497, None)},
    "1e4_b2048": {"F": ("ftmech_zng4g_ftps_b2048", 2.497, "F"), "Fn": ("ftmech_zng4g_ftnosetps_b2048", 2.497, "Fn")},
}


def own_reads():
    """cell -> {twin name: [best per seed]}, with scratch under 'S'."""
    d = json.load(open(os.path.join(HERE, "data", "zng4g_d1e3.json")))["arms"]
    out = {"1e3_b128": {k: v["best"] for k, v in d.items()}}
    out["1e3_b128"]["S"] = out["1e3_b128"].pop("S1k")
    for b in ("128", "2048"):
        out[f"1e4_b{b}"] = json.load(open(os.path.join(HERE, "data", f"zng4g_ftnoset_b{b}.json")))["best"]
    return out


def read_cell(c, arms, raw, own, res):
    best = {}
    for a, (_, sig, _) in arms.items():
        vals = []
        for s in SEEDS:
            v = raw.get(f"{c}|{a}|{s}", {})
            if not v.get("val_mse_curve") or "std" not in v:
                res["missing"].append(f"{c}|{a}|{s}")
                continue
            assert abs(v["std"] / sig - 1) < 1e-3, (c, a, s, v["std"], sig)   # parent_shared: the parent's sigma
            assert abs(min(v["val_mse_curve"]) / v["val_loss"] - 1) < 1e-6
            cv = np.array(v["val_mse_curve"], float) * v["std"] ** 2
            if np.any(cv > 10 * np.minimum.accumulate(cv)):
                res["blowups"].append(f"{c}|{a}|{s}")
            vals.append(float(cv.min()))
        best[a] = vals
    full = {a: np.array(v) for a, v in best.items() if len(v) == 3}
    S = np.array(own[c]["S"])
    R, rd = {}, {}
    if "Fg" in full and "Fn_pre" in full:
        x = R["Fg_ps/Fn_pre_ps"] = ratio(full["Fg"], full["Fn_pre"])
        if c == "1e4_b128":
            rd["stage"] = ("the Fg gain came from the stage" if x["lo"] <= 1 <= x["hi"] else
                           "below 1: Fn_pre_ps's own search first" if x["hi"] < 1 else "above 1")
        else:
            rd["stage"] = "breadth counts at 1e3 whatever the stage" if x["lo"] > 1 else "Fn_pre_ps's own search first"
    if "Fg" in full and "Fn" in full:
        x = R["Fg_ps/Fn_ps"] = ratio(full["Fg"], full["Fn"])
        rd["dilution"] = ("dilution yes" if x["hi"] < 1 else "gluon worse" if x["lo"] > 1 else
                          "no effect of the needed size" if x["lo"] > 0.65 else "unresolved")
    if "F" in full and "Fn" in full:
        R["F_ps/Fn_ps"] = ratio(full["F"], full["Fn"])
    for a, (_, _, twin) in arms.items():
        if a not in full:
            continue
        if twin:
            R[f"{a}_ps/{a}_own"] = ratio(full[a], np.array(own[c][twin]))
        x = R[f"{a}_ps/S"] = ratio(full[a], S)
        worse_own = bool(twin) and R[f"{a}_ps/{a}_own"]["lo"] > 1
        rd[f"{a}_ps vs S"] = ("own search under parent_shared first" if x["lo"] > 1 or worse_own else
                              "not worse than scratch under parent_shared" if x["hi"] <= 1 else "unresolved")
    return {"best_ps": best, "best_own": own[c], "ratios": R, "reads": rd}


def main():
    cache = os.path.join(HERE, "data", "zng4g_ps_raw.json")
    if "--cached" in sys.argv:
        raw = json.load(open(cache))
    else:
        args = [f"'{c}|{a}|{s}#{CC}/runs/{n}_s{s}#{CC}/sweeps/{n}_s{s}/results/fixed.json'"
                for c, arms in CELLS.items() for a, (n, _, _) in arms.items() for s in SEEDS]
        raw = site_python(REMOTE, args, "ZNG1K")
        json.dump(raw, open(cache, "w"))
    own = own_reads()
    res = {"cells": {}, "missing": [], "blowups": []}
    for c, arms in CELLS.items():
        res["cells"][c] = read_cell(c, arms, raw, own, res)
    json.dump(res, open(os.path.join(HERE, "data", "zng4g_ps.json"), "w"), indent=1)
    print(json.dumps(res))   # one line: verify_claims reads the last {...} line
    plot(res)


ARMS = [  # (key, legend, colour, marker), by start; the own-statistics twin drawn open beside the parent_shared run
    ("S", "from scratch", "blue", "o"),
    ("Fg", "fine-tuned, 9-process parent", "purple", "v"),
    ("Fn", "fine-tuned, 28-process parent\nwithout settings, final", "green", "^"),
    ("Fn_pre", "fine-tuned, 28-process parent\nwithout settings, step 56000", "orange", "<"),
    ("F", "fine-tuned, 28-process parent\nwith settings", "vermillion", "s"),
]
PANELS = [("1e4_b128", r"$D=10^4$, batch 128"), ("1e3_b128", r"$D=10^3$, batch 128"),
          ("1e4_b2048", r"$D=10^4$, batch 2048")]


def plot(res):
    """The spec for tools/plot.py (kind panels): per cell each start's seeds, its own-statistics twin open on the left,
    the parent_shared run filled on the right."""
    arms = {k: {"label": lab, "color": col, "marker": m, "line": ""} for k, lab, col, m in ARMS}
    arms.update({k + "_own": {"label": None, "color": col, "marker": m, "line": "", "open": True}
                 for k, _, col, m in ARMS if k != "S"})
    arms["key_own"] = {"label": "target standardized with the\ntarget process's own statistics", "color": "black", "marker": "o",
                       "line": "", "open": True, "key": True}
    arms["key_ps"] = {"label": "target standardized with\nthe parent's statistics", "color": "black", "marker": "o",
                      "line": "", "key": True}
    recs = []
    for i, (c, _) in enumerate(PANELS):
        cell, x = res["cells"][c], 0
        for k, *_ in ARMS:
            if k != "S" and k not in CELLS[c]:
                continue
            twin = "S" if k == "S" else CELLS[c][k][2]
            if twin:
                recs += [{"panel": i, "arm": k if k == "S" else k + "_own", "x": x - 0.15 + 0.05 * (j - 1), "y": y}
                         for j, y in enumerate(cell["best_own"][twin])]
            recs += [{"panel": i, "arm": k, "x": x + 0.15 + 0.05 * (j - 1), "y": y}
                     for j, y in enumerate(cell["best_ps"].get(k, []))]
            x += 1
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "zng4g_ps"), "records": recs, "arms": arms,
            "panels": [{"label": lab, "xticks": []} for _, lab in PANELS], "ncols": 2, "legend_spare": True,
            "yscale": "log", "ylabel": r"best validation MSE$(\log|\mathcal{M}|^2)$", "xlabel": "start, seeds 42-44"}
    path = os.path.join(HERE, "figs", "zng4g_ps.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)


if __name__ == "__main__":
    main()
