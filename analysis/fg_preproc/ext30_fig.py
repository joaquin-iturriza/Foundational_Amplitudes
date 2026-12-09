"""D919's check of F_g's extension (Joaquin 2026-12-09, "adapt it to everything"): the target level and spread of the
30 processes F_g did not define before (16 loop-induced, 6 Z', 6 two-Higgs-doublet training processes, the 2 held-out
g g -> Z H probes) under F_R and under F_g, beside every other training process (the context a network sees).

    python analysis/fg_preproc/ext30_fig.py     reads data/fg_ext30.json (fg_levels.py ext30) and data/fg_levels.json
                                                (fg_levels.py fetch, the same code), writes two tools/plot.py specs and
                                                draws figs/ext30_level and figs/ext30_spread

Per process: level = the median of T over its events, spread = (q84 - q16)/2, T_R = ln|M|^2 - ln F_R, T_g = ln|M|^2 -
ln F_g (fg_levels.py: the run's own _physics_logF, 5000 events, training pool where it has one). Box = quartiles over
the group's processes, whiskers its smallest and largest value. Prints the per-group medians it draws.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXT, ALL = os.path.join(HERE, "data", "fg_ext30.json"), os.path.join(HERE, "data", "fg_levels.json")
GROUPS = ["loop-induced", "$Z'$", "two Higgs doublets", r"held out, $gg\to ZH$", "every other training process"]


def group(name, sets):
    if "train" not in sets:
        return 3
    return 0 if name.endswith("_loop") else 1 if "_zp_" in name else 2 if "_thdm_" in name else 4


def rows():
    ext = json.load(open(EXT))["processes"]
    allp = json.load(open(ALL))["processes"]
    out = []
    for name, r in {**{k: v for k, v in allp.items() if "train" in v["sets"]}, **ext}.items():
        if "error" in r:
            sys.exit(f"{name}: {r['error']}")
        g = group(name, r["sets"])
        if g == 4 and name in ext:
            continue
        for arm in ("T_R", "T_g"):
            q = r[arm]
            out.append({"name": name, "group": g, "arm": arm, "level": q[2], "spread": (q[3] - q[1]) / 2})
    return out


def main():
    rs = rows()
    ns = [len({r["name"] for r in rs if r["group"] == g}) for g in range(len(GROUPS))]
    for g, lab in enumerate(GROUPS):
        n = ns[g]
        for k in ("level", "spread"):
            m = {a: np.median([r[k] for r in rs if r["group"] == g and r["arm"] == a]) for a in ("T_R", "T_g")}
            print(f"{lab:32s} n={n:4d} {k:6s} median T_R {m['T_R']:7.2f}  T_g {m['T_g']:7.2f}")
    arms = {"T_R": {"label": r"$F_R$", "color": "blue"}, "T_g": {"label": r"$F_g$", "color": "vermillion"}}
    for k, xl in (("level", r"$\mathrm{med}\,T$,  $T=\ln(|\mathcal{M}|^2/F)$"),
                  ("spread", r"$(q_{84}-q_{16})/2$ of $T=\ln(|\mathcal{M}|^2/F)$")):
        spec = {"kind": "box", "out": f"analysis/fg_preproc/figs/ext30_{k}", "arms": arms, "groups": [f"{lab} ({n})" for lab, n in zip(GROUPS, ns)],
                "xlabel": xl,
                "records": [{"arm": r["arm"], "group": r["group"], "y": r[k]} for r in rs]}
        path = os.path.join(HERE, "data", f"ext30_{k}.spec.json")
        json.dump(spec, open(path, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
