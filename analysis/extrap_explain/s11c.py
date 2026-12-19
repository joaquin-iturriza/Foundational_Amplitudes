#!/usr/bin/env python3
"""extrap_explain step 11c (step11_copy_design.txt "Step 11c"): the copy test on the kinematic distributions of the
t t~ H + X targets, on their MadEvent test pools.
    python analysis/extrap_explain/s11c.py pools   (site, CPU) each target's MadEvent pool and its shape
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), HERE]

# the 19 t t~ H + X targets (data/s4b_copy_read.json, family tth) -> their MadEvent unweighted test pool
# (recipes/catalog_v4_{pp,ee}_test.yaml; dc_gg_ttxh's own pool is MadEvent)
POOLS = {"dc_gg_ttxh": "dc_gg_ttxh", "v4_ddx_ahttx": "pp13v4_ddx_ahttx", "v4_ddx_ghttx": "pp13v4_ddx_ghttx",
         "v4_ddx_httx": "pp13v4_ddx_httx", "v4_ddx_httxz": "pp13v4_ddx_httxz", "v4_dg_dhttx": "pp13v4_dg_dhttx",
         "v4_epem_ahttx": "ee4_epem_ahttx", "v4_epem_ghttx": "ee4_epem_ghttx", "v4_epem_httx": "ee4_epem_httx",
         "v4_epem_httxz": "ee4_epem_httxz", "v4_gg_ahttx": "pp13_gg_ahttx", "v4_gg_ghttx": "pp13_gg_ghttx",
         "v4_gg_httx": "pp13_gg_httx", "v4_gg_httxz": "pp13_gg_httxz", "v4_udx_httxwp": "pp13v4_udx_httxwp",
         "v4_ug_httxu": "pp13v4_ug_httxu", "v4_uux_ahttx": "pp13v4_uux_ahttx", "v4_uux_ghttx": "pp13v4_uux_ghttx",
         "v4_uux_httxz": "pp13v4_uux_httxz",
         # the H H family's three targets with a t t~ pair (design-reviewer 2026-12-19)
         "v4_gg_hhttx": "pp13_gg_hhttx", "v4_ddx_hhttx": "pp13v4_ddx_hhttx", "v4_epem_hhttx": "ee4_epem_hhttx"}
ARMS6 = ("qn", "no_BL", "no_BL_spin", "pid", "species", "species_mass")
FT_STATES = (("qn", "d10"), ("pid", "d10"), ("qn", "d1000"))   # revision 1: all QN and PDG id, token at D = 10; all QN at 1000
ZS_SAVE, FT_SAVE = "zz_s11c_zs", "zz_s11c_ft"
READ_ARGS = "--split test --eval-subsample 10000"


def new_targets():
    """the targets whose dsigma pool step 2 / step 10 did not read (dc_gg_ttxh's own MadEvent test pool was read)"""
    import storyline4b as S
    return [t for t in POOLS if t not in S.DSIGMA and not t.startswith("dc_")]


def jobs():
    """the GPU reads: per parent (CC) the six zero-shot networks on every new target's dsigma pool; per (site, target)
    the FT_STATES fine-tunes' sigma_stage on it, the first cell of each (site, arm) also on its own test pool (the m
    self-check)"""
    import json, re
    import storyline4b as S
    rec = lambda ts: ",".join(f"recipes/s4b_dsigma/{POOLS[t]}.yaml" for t in ts)
    nt = new_targets()
    out = [{"name": f"zs_{a}", "site": "ccin2p3", "parents": [f"runs/{S.A.RUNS[a]}/sigma_stage"], "recipes": rec(nt),
            "env": {"ZS_ARGS": READ_ARGS, "ZS_SAVE": ZS_SAVE, "ZS_SAVE_PER_PARENT": "1"}} for a in ARMS6]
    cells = json.load(open(os.path.join(HERE, "data", "s4bft_cells.json")))
    seen, ft = set(), {}
    for k, c in sorted(cells.items()):
        m = re.match(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$", k)
        a, t, d = m.group(1), m.group(2), {"2": "d10", "4": "d100", "6": "d1000"}[m.group(3)]
        if t in nt and (a, d) in FT_STATES:
            j = ft.setdefault((c["site"], t), {"name": f"ft_{t}", "site": c["site"], "parents": [], "recipes": rec([t]),
                                               "env": {"ZS_ARGS": READ_ARGS, "ZS_SAVE": FT_SAVE, "ZS_SAVE_PER_PARENT": "1"}})
            j["parents"].append(os.path.join(c["run_dir"], "sigma_stage"))
            own = f"recipes/catalog_v4_datasaving_{t}.yaml"
            if (c["site"], a) not in seen and own not in j["recipes"]:   # a self-check per (site, arm), once a job
                seen.add((c["site"], a))
                j["recipes"] += "," + own
    n = sum(len(j["parents"]) for j in ft.values())
    assert n == len(nt) * len(FT_STATES), f"{n} fine-tune cells, expected {len(nt) * len(FT_STATES)}"
    return out + list(ft.values())


def pools():
    import numpy as np
    from common.readers import find_pool
    for t, n in POOLS.items():
        f = find_pool(n, role="test")
        print("S11C_POOL", t, n, f, f and np.load(f, mmap_mode="r").shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pools", "jobs"])
    {"pools": pools, "jobs": lambda: print(__import__("json").dumps(jobs()))}[ap.parse_args().cmd]()
