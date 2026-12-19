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


def assignments(pdg_h, pdg_p):
    """every row order of the target's events in P's slots: beams by PDG sign (as neighbour_pools.leg_map, order on a
    tie), finals of equal PDG id matched, the others in every permutation (leg_map raises on unequal ids)"""
    import itertools
    import numpy as np
    sb = lambda b: [i for i in (0, 1) if np.sign(b[i]) > 0] + [i for i in (0, 1) if np.sign(b[i]) <= 0]
    beams = [0, 0]
    for i, j in zip(sb(list(pdg_p[:2])), sb(list(pdg_h[:2]))):
        beams[i] = j
    fh, fp = list(range(2, len(pdg_h))), list(pdg_p[2:])
    assert len(fh) == len(fp), "multiplicities differ"
    fixed, free_h = {}, list(fh)
    for k, p in enumerate(fp):
        j = next((j for j in free_h if pdg_h[j] == p), None)
        if j is not None:
            fixed[k] = j
            free_h.remove(j)
    free_p = [k for k in range(len(fp)) if k not in fixed]
    out = []
    for perm in itertools.permutations(free_h):
        f = {**fixed, **dict(zip(free_p, perm))}
        out.append(beams + [f[k] for k in range(len(fp))])
    return out


def hist_log(x, w, e, ok):
    import numpy as np
    h = np.histogram(x, e, weights=w)[0][ok]
    return np.log(h / h.sum())


def c_xfit(x, t_w, q_w, p_w, e, ok, half):
    """cross-fitted c_dsigma: <q_A - t_A, P_B - t_B> / <P_A - t_A, P_B - t_B>, each on the log of the normalised
    histogram over bins ok; t_w the truth's event weights (1: unweighted), q_w and p_w the reweighted ones"""
    import numpy as np
    H = lambda w, s: hist_log(x[s], w[s], e, ok)
    A, B = half, ~half
    dq, dpa, dpb = H(q_w, A) - H(t_w, A), H(p_w, A) - H(t_w, A), H(p_w, B) - H(t_w, B)
    den = float(np.dot(dpa, dpb))
    return float(np.dot(dq, dpb)) / den if den > 0 else float("nan"), den


def boot(x, t_w, q_w, p_w, e, ok, half, n=200, seed=0):
    """event bootstrap of c_xfit (resampling events, halves kept): c's 2.5/50/97.5% and the share of resamples with
    the denominator > 0 (P's direction reproduced across the halves: resolved when >= 0.975)"""
    import numpy as np
    rng = np.random.default_rng(seed)
    cs, pos = [], 0
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        c, den = c_xfit(x[i], t_w[i], q_w[i], p_w[i], e, ok, half[i])
        pos += den > 0
        cs.append(c)
    cs = np.asarray(cs)
    return [float(v) for v in np.nanquantile(cs, [0.025, 0.5, 0.975])] if np.isfinite(cs).any() else None, pos / n


def kish(w):
    import numpy as np
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w * w).sum())


def selftest():
    import numpy as np
    a = assignments([21, 21, 25, 6, -6], [1, 21, 25, 2, -24])
    assert a == [[0, 1, 2, 3, 4], [0, 1, 2, 4, 3]], a   # g g: order kept on the beams; H to H, t, t~ to u, W- both ways
    assert len(assignments([1, -1, 25, 6, -6, 22], [2, -2, 25, 25, 24, -24])) == 6
    rng = np.random.default_rng(1)
    n = 40000
    x = rng.uniform(0, 1, n)
    e = np.linspace(0, 1, 11)
    ok = np.ones(10, bool)
    half = np.arange(n) % 2 == 0
    t_w, p_w = np.ones(n), np.exp(2 * x)
    for c0 in (0.0, 0.5, 1.0):   # q = t + c0 (P - t) in log weight: c recovered
        c, _ = c_xfit(x, t_w, np.exp(c0 * 2 * x), p_w, e, ok, half)
        assert abs(c - c0) < 0.02, (c0, c)
    ci, res = boot(x, t_w, np.exp(x), p_w, e, ok, half, n=50)
    assert res == 1 and abs(ci[1] - 0.5) < 0.03 and ci[0] <= ci[1] <= ci[2], (ci, res)   # binning bends exp-weights slightly
    _, res0 = boot(x, t_w, t_w, np.ones(n), e, ok, half, n=50)   # P = t: never resolved
    assert res0 < 0.975, res0
    assert abs(kish(np.ones(10)) - 10) < 1e-12
    print("s11c selftest ok")


def pools():
    import numpy as np
    from common.readers import find_pool
    for t, n in POOLS.items():
        f = find_pool(n, role="test")
        print("S11C_POOL", t, n, f, f and np.load(f, mmap_mode="r").shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pools", "jobs", "selftest"])
    {"pools": pools, "selftest": selftest, "jobs": lambda: print(__import__("json").dumps(jobs()))}[ap.parse_args().cmd]()
