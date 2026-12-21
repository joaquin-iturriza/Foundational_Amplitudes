"""finetune_mechanism step [3], design_2026-12-18.txt v4 (D519 "get to the bottom of what's happening", D746 "fine-tunes
never standardize the target with its own statistics"): the q q~ -> Z+4g fine-tunes rerun with
fine_tune.target_stats=parent_shared, at their own-statistics twins' chosen trials, seeds 42-44 (v5: 42-52 for
1e4/b128's Fg, Fn, Fn_pre, and S_seed, the matched scratch control drawn by seed, paired by seed):
  1e4/b128: Fg_ps (9-process gluon/Z parent, best checkpoint), Fn_ps (28-process parent without the two settings,
            final), Fn_pre_ps (the same parent's step-56000 snapshot, at Fn's HPs), F_ps (28-process parent with both
            settings); 1e3/b128: Fg_ps, Fn_ps, Fn_pre_ps; 1e4/b2048: F_ps, Fn_ps.
Measure: best val MSE(log|M|^2) = min val mu-MSE x each run's own data_stats.json prepd_std^2 (the parent's pooled
sigma under parent_shared; asserted against the values read on CC 2026-12-21: 2.442 gluon parent, 2.497 both
28-process parents). The own-statistics twins and scratch S come from the committed reads zng4g_ftnoset_b<B>.json and
zng4g_d1e3.json. Ratios: paired by seed where both arms drew by seed (v5, deciding), the unpaired geometric-mean
ratio with its 2-sigma interval (zng4g_d1e3_read.ratio) beside.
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
Z4G_STD = 1.11978   # the Z+4g pool's prefix std (zng4g_ftnoset_b128.json), the 5% check of S_seed's own
SEEDS11 = tuple(range(42, 53))   # v5: 1e4/b128's Fg, Fn, Fn_pre and S_seed at 11 seeds (the paired read's sizing)
# cell -> arm -> (run-name stem, expected prepd_std (the parent's pooled sigma under parent_shared; None for scratch,
# whose std is fitted on the rows its seed draws), own-statistics twin in the committed read or None)
CELLS = {
    "1e4_b128": {"Fg": ("ftmech_zng4g_ftglups_b128", 2.442, "Fg"), "Fn": ("ftmech_zng4g_ftnosetps_b128", 2.497, "Fn"),
                 "Fn_pre": ("ftmech_zng4g_ftnosetpreps_b128", 2.497, None), "F": ("ftmech_zng4g_ftps_b128", 2.497, "F"),
                 "S_seed": ("ftmech_zng4g_scrseed_b128", None, None)},
    "1e3_b128": {"Fg": ("ftmech_zng4g_d1e3_ftglups_b128", 2.442, "Fg1k"),
                 "Fn": ("ftmech_zng4g_d1e3_ftnosetps_b128", 2.497, "Fn1k"),
                 "Fn_pre": ("ftmech_zng4g_d1e3_ftnosetpreps_b128", 2.497, None),
                 "S_seed": ("ftmech_zng4g_d1e3_scrseed_b128", None, None)},
    "1e4_b2048": {"F": ("ftmech_zng4g_ftps_b2048", 2.497, "F"), "Fn": ("ftmech_zng4g_ftnosetps_b2048", 2.497, "Fn"),
                  "S_seed": ("ftmech_zng4g_scrseed_b2048", None, None)},
}


def seeds(c, a):
    return SEEDS11 if c == "1e4_b128" and a in ("Fg", "Fn", "Fn_pre", "S_seed") else SEEDS


def own_reads():
    """cell -> {twin name: [best per seed]}, with scratch (prefix draw, before D907) under 'S'."""
    d = json.load(open(os.path.join(HERE, "data", "zng4g_d1e3.json")))["arms"]
    out = {"1e3_b128": {k: v["best"] for k, v in d.items()}}
    out["1e3_b128"]["S"] = out["1e3_b128"].pop("S1k")
    for b in ("128", "2048"):
        out[f"1e4_b{b}"] = json.load(open(os.path.join(HERE, "data", f"zng4g_ftnoset_b{b}.json")))["best"]
    return out


def paired(a, b):
    """Seed s of two arms trains on the same drawn events (data.train_draw=seed): r = exp(mean ln(a_s/b_s)), 2-sigma
    interval from the sd of the per-seed log ratios over sqrt(n) (v5, the deciding read)."""
    common = sorted(set(a) & set(b))
    lr = np.array([np.log(a[s] / b[s]) for s in common])
    se = lr.std(ddof=1) / np.sqrt(len(lr))
    return {"r": float(np.exp(lr.mean())), "lo": float(np.exp(lr.mean() - 2 * se)),
            "hi": float(np.exp(lr.mean() + 2 * se)), "n": len(lr)}


def read_cell(c, arms, raw, own, res):
    best, stds = {}, {}
    for a, (_, sig, _) in arms.items():
        vals = {}
        for s in seeds(c, a):
            v = raw.get(f"{c}|{a}|{s}", {})
            if not v.get("val_mse_curve") or "std" not in v:
                res["missing"].append(f"{c}|{a}|{s}")
                continue
            if sig is None:   # scratch S_seed: its own statistics on its drawn rows (sd of a sample sd ~1/sqrt(2N))
                assert abs(v["std"] / Z4G_STD - 1) < 0.05, (c, a, s, v["std"])
            else:
                assert abs(v["std"] / sig - 1) < 1e-3, (c, a, s, v["std"], sig)
            stds.setdefault(a, {})[s] = v["std"]
            assert abs(min(v["val_mse_curve"]) / v["val_loss"] - 1) < 1e-6
            cv = np.array(v["val_mse_curve"], float) * v["std"] ** 2
            if np.any(cv > 10 * np.minimum.accumulate(cv)):
                res["blowups"].append(f"{c}|{a}|{s}")
            vals[s] = float(cv.min())
        best[a] = vals
    full = {a: v for a, v in best.items() if len(v) == len(seeds(c, a))}   # an arm is read only with every seed
    blown = {a for a in arms if sum(k.startswith(f"{c}|{a}|") for k in res["blowups"]) >= 2}   # v3: not resolved
    arr = {a: np.array(list(v.values())) for a, v in full.items()}
    S = np.array(own[c]["S"])
    R, rd = {}, {}

    def both(name, a, b):   # the paired read decides; the unpaired one beside
        x = R[name] = paired(full[a], full[b])
        x["unpaired"] = ratio(arr[a], arr[b])
        return x
    if "Fg" in full and "Fn_pre" in full:
        x = both("Fg_ps/Fn_pre_ps", "Fg", "Fn_pre")
        if c == "1e4_b128":
            rd["stage"] = ("unresolved at 11 seeds" if x["lo"] <= 0.65 and x["hi"] >= 1 else
                           "the Fg gain came from the stage" if x["lo"] <= 1 <= x["hi"] else
                           "below 1: Fn_pre_ps's own search" if x["hi"] < 1 else "above 1")
        else:
            rd["stage"] = "breadth counts at 1e3 whatever the stage" if x["lo"] > 1 else "Fn_pre_ps's own search first"
    if "Fg" in full and "Fn" in full:
        x = both("Fg_ps/Fn_ps", "Fg", "Fn")
        rd["dilution"] = ("dilution yes" if x["hi"] < 1 else "gluon worse" if x["lo"] > 1 else
                          "no effect of the needed size" if x["lo"] > 0.65 else "unresolved")
    if "F" in full and "Fn" in full:
        both("F_ps/Fn_ps", "F", "Fn")
    if "S_seed" in full:
        R["S_seed/S"] = ratio(arr["S_seed"], S)   # the draw's own effect on scratch (unpaired: S drew by prefix)
    for a, (_, _, twin) in arms.items():
        if a not in full or a == "S_seed":
            continue
        if twin:   # confounded by the draw (twin: prefix), said so (v5)
            R[f"{a}_ps/{a}_own"] = ratio(arr[a], np.array(own[c][twin]))
        R[f"{a}_ps/S"] = ratio(arr[a], S)
        if "S_seed" in full:
            x = both(f"{a}_ps/S_seed", a, "S_seed")
            worse_own = bool(twin) and R[f"{a}_ps/{a}_own"]["lo"] > 1
            rd[f"{a}_ps vs S_seed"] = ("own search under parent_shared first" if x["lo"] > 1 or worse_own else
                                       "not worse than scratch under parent_shared" if x["hi"] <= 1 else "unresolved")
    return {"best_ps": {a: list(v.values()) for a, v in best.items()}, "seeds": {a: list(v) for a, v in best.items()},
            "best_own": own[c], "ratios": R, "std": stds,
            "reads": {k: (v + " (not resolved: an arm has two or more blown-up seeds)"
                          if any(a in blown for a in {"stage": "Fg/Fn_pre", "dilution": "Fg/Fn"}.get(k, k).replace(" vs ", "/").replace("_ps", "").split("/")) else v)
                      for k, v in rd.items()}}


def main():
    cache = os.path.join(HERE, "data", "zng4g_ps_raw.json")
    if "--cached" in sys.argv:
        raw = json.load(open(cache))
    else:
        args = [f"'{c}|{a}|{s}#{CC}/runs/{n}_s{s}#{CC}/sweeps/{n}_s{s}/results/fixed.json'"
                for c, arms in CELLS.items() for a, (n, _, _) in arms.items() for s in seeds(c, a)]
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
    ("S_seed", "from scratch, each seed\nits own training events", "sky", "D"),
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
    arms["S"]["open"] = True   # scratch S: the Z+4g statistics, every seed the same events (prefix)
    arms.update({k + "_own": {"label": None, "color": col, "marker": m, "line": "", "open": True}
                 for k, _, col, m in ARMS if k not in ("S", "S_seed")})
    arms["key_own"] = {"label": "open: target standardized with the\ntarget process's own statistics,\nevery seed the same events", "color": "black", "marker": "o",
                       "line": "", "open": True, "key": True}
    arms["key_ps"] = {"label": "filled: each seed its own events;\nfine-tunes' target standardized\nwith the parent's statistics", "color": "black", "marker": "o",
                      "line": "", "key": True}
    recs = []
    for i, (c, _) in enumerate(PANELS):
        cell, x = res["cells"][c], 0
        for k, *_ in ARMS:
            if k != "S" and k not in CELLS[c]:
                continue
            twin = "S" if k == "S" else CELLS[c][k][2]
            if twin:
                recs += [{"panel": i, "arm": k if k == "S" else k + "_own", "x": x - 0.15 + 0.03 * (j - (len(cell["best_own"][twin]) - 1) / 2), "y": y}
                         for j, y in enumerate(cell["best_own"][twin])]
            recs += [{"panel": i, "arm": k, "x": x + 0.15 + 0.03 * (j - (len(cell["best_ps"].get(k, [])) - 1) / 2), "y": y}
                     for j, y in enumerate(cell["best_ps"].get(k, []))]
            x += 1
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "zng4g_ps"), "records": recs, "arms": arms,
            "panels": [{"label": lab, "xticks": []} for _, lab in PANELS], "ncols": 2, "legend_spare": True,
            "yscale": "log", "ylabel": r"$\mathrm{MSE}_{\rm val,\,best}(\log|\mathcal{M}|^2)$", "xlabel": "start (one marker per seed)"}
    path = os.path.join(HERE, "figs", "zng4g_ps.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)


if __name__ == "__main__":
    main()
