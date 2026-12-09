"""The loop-induced training processes of data/fg_ext30.json (fg_levels.py ext30) split by initial state: median over
the processes of med T_R and med T_g, T = ln(|M|^2/F), gluon-initiated against quark- or lepton-initiated, and whether
the process has an external gluon (F_g's eq. 6 branch, R times the mean) or not (eq. 5, the sum).

    python analysis/fg_preproc/ext30_split.py
"""
import json
import os

import numpy as np

P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fg_ext30.json")))["processes"]
loop = {k: v for k, v in P.items() if k.endswith("_loop") and "train" in v["sets"]}
for lab, sel in (("gluon-initiated", lambda k: k.startswith("v4_gg_")),
                 ("quark- or lepton-initiated", lambda k: not k.startswith("v4_gg_"))):
    ks = sorted(k for k in loop if sel(k))
    for k in ks:
        eq = 6 if ("_gg_" in k or k.endswith("g_loop")) else 5     # an external gluon: initial gg or a final gluon
        print(f"  {k:22s} eq.{eq}  med T_R {loop[k]['T_R'][2]:6.2f}  med T_g {loop[k]['T_g'][2]:6.2f}")
    print(f"{lab}: n={len(ks)}  median of med T_R {np.median([loop[k]['T_R'][2] for k in ks]):.2f}"
          f"  median of med T_g {np.median([loop[k]['T_g'][2] for k in ks]):.2f}")
