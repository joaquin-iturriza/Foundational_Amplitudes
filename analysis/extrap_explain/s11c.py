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
# step 13 (design-reviewer FIX 2026-12-21): D = 100 for the two inputs with from-scratch networks, PDG id, token at 1000
FT_REST = (("qn", "d100"), ("pid", "d100"), ("pid", "d1000"))
# step 15 (repo-reviewer FIX 22255d589): the four other pretrainings at every D, so copy_dist has every pretraining
FT_REST4 = tuple((a, d) for a in ("no_BL", "no_BL_spin", "species", "species_mass") for d in ("d10", "d100", "d1000"))
ZS_SAVE, FT_SAVE = "zz_s11c_zs", "zz_s11c_ft"
READ_ARGS = "--split test --eval-subsample 10000"


def new_targets():
    """the targets whose dsigma pool step 2 / step 10 did not read (dc_gg_ttxh's own MadEvent test pool was read)"""
    import storyline4b as S
    return [t for t in POOLS if t not in S.DSIGMA and not t.startswith("dc_")]


def jobs(states=FT_STATES, zs=True, selfcheck=True):
    """the GPU reads: per parent (CC) the six zero-shot networks on every new target's dsigma pool; per (site, target)
    the FT_STATES fine-tunes' sigma_stage on it, the first cell of each (site, arm) also on its own test pool (the m
    self-check)"""
    import json, re
    import storyline4b as S
    rec = lambda ts: ",".join(f"recipes/s4b_dsigma/{POOLS[t]}.yaml" for t in ts)
    nt = new_targets()
    out = [{"name": f"zs_{a}", "site": "ccin2p3", "parents": [f"runs/{S.A.RUNS[a]}/sigma_stage"], "recipes": rec(nt),
            "env": {"ZS_ARGS": READ_ARGS, "ZS_SAVE": ZS_SAVE, "ZS_SAVE_PER_PARENT": "1"}} for a in ARMS6] if zs else []
    cells = json.load(open(os.path.join(HERE, "data", "s4bft_cells.json")))
    seen, ft = set(), {}
    for k, c in sorted(cells.items()):
        m = re.match(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$", k)
        a, t, d = m.group(1), m.group(2), {"2": "d10", "4": "d100", "6": "d1000"}[m.group(3)]
        if t in nt and (a, d) in states:
            j = ft.setdefault((c["site"], t), {"name": f"ft_{t}", "site": c["site"], "parents": [], "recipes": rec([t]),
                                               "env": {"ZS_ARGS": READ_ARGS, "ZS_SAVE": FT_SAVE, "ZS_SAVE_PER_PARENT": "1"}})
            j["parents"].append(os.path.join(c["run_dir"], "sigma_stage"))
            own = f"recipes/catalog_v4_datasaving_{t}.yaml"
            if selfcheck and (c["site"], a) not in seen and own not in j["recipes"]:   # a self-check per (site, arm), once a job
                seen.add((c["site"], a))
                j["recipes"] += "," + own
    n = sum(len(j["parents"]) for j in ft.values())
    assert n == len(nt) * len(states), f"{n} fine-tune cells, expected {len(nt) * len(states)}"
    return out + list(ft.values())


def jobs_on(states, site, ckpt_root):
    """jobs(states) moved to one site: another site's parents read from ckpt_root/<sweep>/<trial>/sigma_stage (their
    site copy, `runs/` kept in ckpt_root so ZS_SAVE_PER_PARENT names the folder as before), one job per target, each
    arm's first cell's own test pool as its self-check"""
    out = {}
    for j in jobs(states, zs=False, selfcheck=True):
        k = out.setdefault(j["name"], dict(j, site=site, parents=[], recipes=j["recipes"].split(",")[0]))
        k["parents"] += [p if j["site"] == site else os.path.join(ckpt_root, p.split("/runs/", 1)[1]) for p in j["parents"]]
        k["recipes"] = ",".join(dict.fromkeys(k["recipes"].split(",") + j["recipes"].split(",")))
    assert all("/runs/" in p for k in out.values() for p in k["parents"]), "a parent outside a runs/ folder"
    return list(out.values())


OWN_SRC = r"""
import glob, json, os, sys
import numpy as np
import siteconf
out = {}
for k in sys.argv[2:]:
    f = glob.glob(os.path.join(siteconf.SCRATCH, sys.argv[1], k, "*.npz"))
    out[k] = {os.path.basename(x)[:-4]: float(np.median(np.abs(np.load(x)["q"] - np.load(x)["t"]))) for x in f}
print("S11C_OWN " + json.dumps(out))
"""


def own_check(states=FT_REST4):
    """(local; a CC CPU job, call again) the self-check of step 15's reads, s4bft_dsigma's rule: every own-test-pool
    read in $SCRATCH/FT_SAVE/<cell>/<t>.npz reproduces the cell's recorded m = med|ln|M|^2_pred - ln|M|^2_true| on its
    own test pool (data/s4bft_m_*.json) within 1e-4; refuses if an arm has none"""
    import json, re
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    ref = {}
    for site in ("ccin2p3", "jeanzay"):
        ref.update(json.load(open(os.path.join(HERE, "data", f"s4bft_m_{site}.json"))))
    D = {"2": "d10", "4": "d100", "6": "d1000"}
    nt = new_targets()
    ks = sorted(k for k in json.load(open(os.path.join(HERE, "data", "s4bft_cells.json")))
                if (m := re.match(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$", k)) and m.group(2) in nt and (m.group(1), D[m.group(3)]) in states)
    got = site_python(OWN_SRC, [FT_SAVE] + ks, "S11C_OWN", job_timeout=1800)
    rows = {k: (got[k][t], ref[k]["m"]) for k in ks for t in got.get(k, {}) if t == re.match(r"s4bft_.+?_((?:v4|dc)_.+)_d\d_t\d+$", k).group(1)}
    bad = {k: v for k, v in rows.items() if abs(v[0] - v[1]) > 1e-4}
    arms = {re.match(r"s4bft_(.+?)_(?:v4|dc)_", k).group(1) for k in rows}
    print(json.dumps({"checked": len(rows), "bad": bad, "arms": sorted(arms)}))
    assert not bad and arms == {a for a, _ in states}, ("own-pool check fails", bad, arms)
    return rows


def _register():
    """the catalogue's recipe variants (the __mt mass variants) into mg.PROCESSES, as generation registers them"""
    import yaml
    import mg5_pipeline_final as mg
    mg.register_recipe_processes(yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_train.yaml")))["processes"])
    return mg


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


NB = 10   # equal-population bins of the truth per observable (each half then holds ~100 events a bin at 2000)
STATES = ["qn_zs", "no_BL_zs", "no_BL_spin_zs", "pid_zs", "species_zs", "species_mass_zs", "qn_d10", "pid_d10", "qn_d1000"]


def _reads(t):
    """(site, CC) {state: npz dict} of target t on its MadEvent pool, all on the same events (sorted by pool_row)"""
    import glob, json, re
    import numpy as np
    import siteconf
    import storyline4b as S
    sc = siteconf.SCRATCH
    g = lambda pat: [x for x in glob.glob(os.path.join(sc, pat), recursive=True) if ".prev_" not in x]
    pool = POOLS[t]
    cells = json.load(open(os.path.join(HERE, "data", "s4bft_cells.json")))
    sweep = {}
    for k in cells:
        m = re.match(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$", k)
        if m and m.group(2) == t:
            sweep[f"{m.group(1)}_{ {'2': 'd10', '4': 'd100', '6': 'd1000'}[m.group(3)] }"] = k
    out = {}
    for st in STATES:
        a, D = st.rsplit("_", 1)
        if t.startswith("dc_"):   # its own test pool is MadEvent: the copy compute's reads
            f = g(f"zz_s4bft_copy/{st}/**/{t}.npz")
        elif D == "zs":
            f = g(f"zz_s4b_dsigma_{S.A.RUNS[a]}/**/{pool}.npz") if t in S.DSIGMA else g(f"zz_s11c_zs/{S.A.RUNS[a]}/{pool}.npz")
        else:
            f = g(f"{S.FT_DSIGMA if t in S.DSIGMA else FT_SAVE}/{sweep[st]}/{pool}.npz")
        if len(f) != 1:
            raise IndexError(f"{t} {st}: {len(f)} reads")
        z = dict(np.load(f[0]))
        # the read records its own site's pool path (Jean Zay's reads copied to CC): the same file in this site's DATA_DIR
        z["pool"] = os.path.join(siteconf.DATA_DIR, os.path.basename(str(z["pool"])))
        assert os.path.exists(z["pool"]), (t, st, "pool missing here", z["pool"])
        o = np.argsort(z["pool_row"])
        out[st] = {k: (v[o] if k in ("t", "q", "pool_row") else v) for k, v in z.items()}
    r0 = out[STATES[0]]
    for st, z in out.items():
        assert str(z["pool"]) == str(r0["pool"]) and np.array_equal(z["pool_row"], r0["pool_row"]), (t, st, "events differ")
    return out


def label(cands):
    """(CC, CPU) per target and candidate P (cands {target: [P]}): P's |M|^2 on the target's MadEvent events mapped by
    dimless_map (every assignment), P at alpha_s(sqrt(s')) by the running rule (H's alpha_s a sensitivity), and per
    energy and observable the histograms, Kish, window share, cross-fitted c_dsigma with its event bootstrap, the
    assignment picked on half A read on half B, and the profile-reproduction check"""
    import numpy as np
    import yaml
    import storyline4b as S
    import mimic_measure as M
    mg = _register()
    from neighbour_pools import label as lab, pool_of
    from dimless_map import dimless_map, rest
    from common.readers import split_pool
    tr = {p["name"]: p for p in yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_train.yaml")))["processes"]}
    ee_proc = yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_ee_processes.yaml")))["processes"]
    mass = lambda mom: np.median(np.sqrt(np.clip(mom[:, 2:, 0] ** 2 - (mom[:, 2:, 1:] ** 2).sum(-1), 0, None)), 0)
    out = {}
    for t, plist in cands.items():
        try:
            rd = _reads(t)
            z0 = rd[STATES[0]]
            mom, pdg, sh = S.read_momenta(z0)
            src = np.load(str(z0["pool"]), mmap_mode="r")
            _, _, amp = split_pool(np.asarray(src[z0["pool_row"]]), mom.shape[1])
            n = mom.shape[1] - 2
            mt = np.where(mass(mom) < 1e-3, 0, mass(mom))
            ft = np.log(amp)   # the truth's |M|^2 (the pool's label); with scale below, w_P = |M_P|^2 s'^(n-2) / (|M_H|^2 s^(n-2))
            # H's alpha_s by its pool's own rule: the .alphas.npy sidecar on the read's rows, else the running rule
            side = str(z0["pool"])[:-len(".npy")] + ".alphas.npy"
            al_h_source = "sidecar" if os.path.exists(side) else "running"
            al_h = (np.asarray(np.load(side, mmap_mode="r")[np.asarray(z0["pool_row"])], float) if al_h_source == "sidecar"
                    else np.asarray(mg.compute_alphas(sh), float))
            # design rev 2 (3): the pool rows, amp and mom line up with what the network read: H's own labeller on its
            # rows (1e-6) where its standalone builds, else ln amp against the read's t (correlation 1 to 1e-6)
            if t in mg.PROCESSES:
                hchk = float(np.max(np.abs(lab(t, mom[:200], al_h[:200]) / amp[:200] - 1)))
                assert hchk < 1e-6, (t, "H's labeller against its pool labels", hchk)
            else:
                hchk = float(1 - np.corrcoef(np.log(amp), np.asarray(z0["t"], float))[0, 1])
                assert hchk < 1e-6, (t, "ln amp against the read's t", hchk)
            fin = pdg[0, 2:]
            obs = {"shat": sh, **S.observables(mom, fin, S.family(t))}
            kx, _ = M.kin(mom)
            obs.update({"sum_m_over_sqrt_s": kx[:, 0], "ln_y_min": kx[:, 1], "ln_t_min": kx[:, 2]})
            ee = POOLS[t].startswith("ee4_")
            rec = {"n_events": int(len(mom)), "pool": str(z0["pool"]), "H_check": hchk, "H_check_kind":
                   "labeller" if t in mg.PROCESSES else "corr(ln amp, t)", "al_h_source": al_h_source, "P": {}}
            for P in plist:
                try:
                    f, mp, pdg_p, amp_p, al_p, _ = pool_of(P, "val")
                    if len(pdg_p) != len(pdg[0]):
                        rec["P"][P] = {"error": "multiplicity differs"}
                        continue
                    cfg = mg.PROCESSES[P]
                    amz = float(cfg.get("alphas_mz", 0.118))
                    shp = np.sqrt(np.clip((mp[:, 0, 0] + mp[:, 1, 0]) ** 2 - ((mp[:, 0, 1:] + mp[:, 1, 1:]) ** 2).sum(1), 0, None))
                    run = np.asarray(mg.compute_alphas(shp[:200], alphas_mz=amz), float)
                    sc_run = float(np.max(np.abs(lab(P, mp[:200], run) / amp_p[:200] - 1)))
                    MP = np.where(mass(mp) < 1e-3, 0, mass(mp))
                    lo, hi = tr[P]["sqrts"][0], tr[P]["sqrts"][-1]
                    asg = assignments(pdg[0], pdg_p)
                    if sc_run > 1e-6:   # design: a labeller failing its check refuses the pair, listed
                        rec["P"][P] = {"error": f"labeller self-check {sc_run:.1e} > 1e-6"}
                        continue
                    # design rev 2 (1): the map onto P's own masses is the identity on P's own events (rest frame) and
                    # the labeller returns P's labels there (Lorentz invariance on rest-frame input)
                    r0 = rest(mp[:200])
                    mi = dimless_map(mp[:200], MP, MP)
                    id_mom = float(np.max(np.abs(mi - r0)) / np.max(r0[:, 0, 0] + r0[:, 1, 0]))
                    id_lab = float(np.max(np.abs(lab(P, mi, run) / amp_p[:200] - 1)))
                    if id_mom > 1e-9 or id_lab > 1e-6:
                        rec["P"][P] = {"error": f"map identity on P's events: momenta {id_mom:.1e}, labels {id_lab:.1e}"}
                        continue
                    M2, M2h, bad = [], [], None
                    for perm in asg:
                        mm = dimless_map(mom[:, perm], mt[[k - 2 for k in perm[2:]]], MP)
                        rs2 = mm[:, 0, 0] + mm[:, 1, 0]
                        # design rev 2 (2): conservation, P's masses and finite positive labels on the mapped events
                        # energy: exact by the bisection; 3-momentum: the map scales every final 3-momentum by one
                        # factor xi, so its imbalance is xi times the input events' own (LHE precision), not more
                        ri = rest(mom[:, perm])
                        rsi = ri[:, 0, 0] + ri[:, 1, 0]
                        e_cons = float(np.max(np.abs(mm[:, 2:, 0].sum(1) - rs2) / rs2))
                        p_in = np.linalg.norm(ri[:, 2:, 1:].sum(1), axis=-1) / rsi
                        j = np.argmax(np.linalg.norm(ri[:, 2:, 1:], axis=-1), 1)
                        ar = np.arange(len(mm))
                        xi = np.linalg.norm(mm[ar, 2 + j, 1:], axis=-1) / rs2 / (np.linalg.norm(ri[ar, 2 + j, 1:], axis=-1) / rsi)
                        p_ex = np.linalg.norm(mm[:, 2:, 1:].sum(1), axis=-1) / rs2 - xi * p_in
                        cons = max(e_cons, float(np.max(p_ex)))
                        # masses on m^2 (a sqrt of E^2 - p^2 loses half the digits on a massless leg)
                        mm2 = mm[:, 2:, 0] ** 2 - (mm[:, 2:, 1:] ** 2).sum(-1)
                        mres = float(np.max(np.abs(mm2 - MP ** 2) / rs2[:, None] ** 2))
                        M2.append(lab(P, mm, np.asarray(mg.compute_alphas(rs2, alphas_mz=amz), float)))
                        M2h.append(lab(P, mm, al_h))   # every assignment: the sensitivity changes alpha_s only
                        if cons > 1e-9 or mres > 1e-9 or not (np.all(np.isfinite(M2[-1])) and np.all(M2[-1] > 0)):
                            bad = f"mapped events: conservation {cons:.1e}, masses {mres:.1e}, labels finite > 0 " \
                                  f"{bool(np.all(np.isfinite(M2[-1])) and np.all(M2[-1] > 0))} (assignment {perm})"
                            break
                    if bad:
                        rec["P"][P] = {"error": bad}
                        continue
                    M2, M2h = np.asarray(M2), np.asarray(M2h)
                    scale = (n - 2) * np.log(rs2 / sh) * 2   # ln (s'/s)^(n-2)
                    wP = np.exp(np.log(M2.mean(0)) + scale - ft)
                    wA = np.exp(np.log(M2) + scale - ft)
                    wH = np.exp(np.log(M2h.mean(0)) + scale - ft)
                    # profile reproduction: f_P(phi x) against P's own val profile along the profile's x (level removed)
                    kP, sP = M.kin(mp)
                    kM, sM = M.kin(dimless_map(mom[:, asg[0]], mt[[k - 2 for k in asg[0][2:]]], MP))
                    fP_val, fP_map = M.dimless(np.log(amp_p), sP, n + 2), M.dimless(np.log(M2[0]), sM, n + 2)
                    prof = []
                    for j in range(3):
                        e = np.quantile(kM[:, j], np.linspace(0, 1, NB + 1))[1:-1]
                        bm, bv = np.searchsorted(e, kM[:, j]), np.searchsorted(e, kP[:, j])
                        ok = (np.bincount(bm, minlength=NB) >= M.NMIN) & (np.bincount(bv, minlength=NB) >= M.NMIN)
                        mu = lambda b, f: np.bincount(b, f, minlength=NB) / np.maximum(np.bincount(b, minlength=NB), 1)
                        d = (mu(bm, fP_map) - mu(bv, fP_val))[ok]
                        hv = np.arange(len(kP)) % 2 == 0
                        dn = (mu(bv[hv], fP_val[hv]) - mu(bv[~hv], fP_val[~hv]))[ok]
                        prof.append({"rms": float(np.std(d)), "rms_halves": float(np.std(dn)), "bins": int(ok.sum())})
                    pr = {"selfcheck_running_alphas": sc_run, "map_identity": [id_mom, id_lab], "n_assign": len(asg), "assign": asg, "masses": MP.tolist(),
                          "window": [lo, hi], "profile_check": prof, "energies": {}}
                    Es = np.unique(np.round(sh)) if ee else [None]
                    if ee:   # no ISR or beamstrahlung in the ee4 pools: sqrt(s_hat) is one of the entry's energies
                        Ee = {float(np.round(x)) for x in ee_proc[POOLS[t]]["lhe"]["energies"]}
                        assert set(Es.tolist()) <= Ee, (t, Es, Ee)
                    for E in Es:
                        sel = np.round(sh) == E if ee else np.ones(len(sh), bool)
                        half = (np.arange(sel.sum()) % 2) == 0
                        rsE = rs2[sel]
                        er = {"n": int(sel.sum()), "outside_window": float(np.mean((rsE < lo) | (rsE > hi))),
                              "kish": kish(wP[sel]), "obs": {}}
                        for x, v in obs.items():
                            v = np.asarray(v)[sel]
                            if np.unique(v).size < NB:   # e.g. sqrt(s_hat) at one e+e- energy
                                continue
                            e = np.quantile(v, np.linspace(0, 1, NB + 1))
                            e[0], e[-1] = -np.inf, np.inf
                            okA = np.histogram(v[half], e)[0] >= M.NMIN
                            okB = np.histogram(v[~half], e)[0] >= M.NMIN
                            ok = okA & okB & (np.histogram(v, e, weights=wP[sel])[0] > 0)
                            one = np.ones(sel.sum())
                            ox = {"bins": int(ok.sum()), "truth": np.histogram(v, e)[0].tolist(),
                                  "P": np.histogram(v, e, weights=wP[sel])[0].tolist(), "c": {}, "c_asgAB": {}, "c_alphasH": {}}
                            dA = lambda w: hist_log(v[half], w[half], e, ok) - hist_log(v[half], one[half], e, ok)
                            dB = lambda w: hist_log(v[~half], w[~half], e, ok) - hist_log(v[~half], one[~half], e, ok)
                            # null: the truth's half B read as the prediction of half A, <t_B - t_A, P_B - t_B> / <P_A - t_A, P_B - t_B>
                            tAB = hist_log(v[~half], one[~half], e, ok) - hist_log(v[half], one[half], e, ok)
                            den0 = float(np.dot(dA(wP[sel]), dB(wP[sel])))
                            ox["null"] = float(np.dot(tAB, dB(wP[sel])) / den0) if den0 > 0 else float("nan")
                            ox["den0"] = den0
                            for st, zq in rd.items():
                                wq = np.exp(np.asarray(zq["q"], float) - np.asarray(zq["t"], float))[sel]
                                c, den = c_xfit(v, one, wq, wP[sel], e, ok, half)
                                ci, res = boot(v, one, wq, wP[sel], e, ok, half)
                                ox["c"][st] = {"c": c, "den": den, "ci": ci, "resolved_share": res}
                                ox.setdefault("pred", {})[st] = np.histogram(v, e, weights=wq)[0].tolist()
                                cA = [np.dot(dA(wq), dA(wa[sel])) / max(np.dot(dA(wa[sel]), dA(wa[sel])), 1e-300) for wa in wA]
                                k = int(np.argmax(cA))
                                ox["c_asgAB"][st] = [k, float(np.dot(dB(wq), dB(wA[k][sel])) / max(np.dot(dB(wA[k][sel]), dB(wA[k][sel])), 1e-300))]
                                ox["c_alphasH"][st] = c_xfit(v, one, wq, wH[sel], e, ok, half)[0]
                                # design 11c: c also on the events whose mapped sqrt(s') is inside P's trained window
                                ins = (rsE >= lo) & (rsE <= hi)
                                ox.setdefault("c_inside", {})[st] = (c_xfit(v[ins], one[ins], wq[ins], wP[sel][ins], e, ok, half[ins])[0]
                                                                     if ins.sum() >= M.NMIN * NB else None)
                            er["obs"][x] = ox
                        pr["energies"][str(E)] = er
                    rec["P"][P] = pr
                except Exception as ex:   # listed by name, never dropped
                    rec["P"][P] = {"error": f"{type(ex).__name__}: {ex}"}
        except Exception as ex:
            rec = {"error": f"{type(ex).__name__}: {ex}"}
        out[t] = rec
    return out


LABEL_SRC = r"""
import json, sys
sys.path.insert(0, "analysis/extrap_explain")
import s11c
c = json.load(open("analysis/extrap_explain/data/s11c_cands.json"))
print("S11C " + json.dumps(s11c.label({t: c[t] for t in sys.argv[1:]})))
"""


def label_fetch():
    """(local; a CC CPU job, call again) s11c.label on data/s11c_cands.json -> data/s11c_label.json"""
    import json
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    c = json.load(open(os.path.join(HERE, "data", "s11c_cands.json")))
    shards = [sorted(c)[k::6] for k in range(6)]   # six CPU jobs, ~40 candidates each
    d, pend = {}, 0
    for sh in shards:
        try:
            # S11C_ATTEMPT: a new job after a fix (site_python reads the last result of an identical command)
            d.update(site_python(LABEL_SRC + f"# attempt {os.environ.get('S11C_ATTEMPT', '1')}\n", sh, "S11C", job_timeout=10 * 3600))
        except SystemExit as e:   # submitted or not ended yet: the call again reads it
            if "runs as a CPU job" not in str(e.code):
                raise
            pend += 1
    if pend:
        print(f"{pend} of {len(shards)} shards not ended; call again")
        return
    json.dump(d, open(os.path.join(HERE, "data", "s11c_label.json"), "w"))
    print({t: v.get("error") or {P: x.get("error", "ok") for P, x in v["P"].items()} for t, v in d.items()})


def v3diff():
    """local: the profile measure with the mass variants among the candidates (data/s4b_copy_*_v3*) against v2: P_true
    and S_true changes per target, and the 11c candidate list per target (S_true and the zero-shot S_pred members of
    the target's multiplicity, P_top: the closest top process of that multiplicity, its rank and D2 gap to P_true
    against the resolution) -> data/s11c_v3diff.json, data/s11c_cands.json"""
    import json
    import numpy as np
    mg = _register()
    D = lambda f: json.load(open(os.path.join(HERE, "data", f)))
    p2, p3 = D("s4b_copy_read.json")["P_true"], D("s4b_copy_read_v3.json")["P_true"]
    r2 = {(r["target"], r["arm"], r["D"]): r for r in D("s4b_copy_sets.json")["rows"] if r["call"] == "main"}
    r3 = {(r["target"], r["arm"], r["D"]): r for r in D("s4b_copy_sets_v3.json")["rows"] if r["call"] == "main"}
    allv = {pr: v for part in D("s4b_copy_v3_all.json").values() for pr, v in part["probes"].items()}
    nf = lambda p: int(mg.PROCESSES[p]["nfinal"])
    # a trained top process: a mass variant with a t t~ pair in the final state (PDG ids 6 and -6)
    top = lambda p: "__mt" in p and {6, -6} <= set(int(x) for x in mg.PROCESSES[p]["pdg_ids"][2:])
    diff, cands = {}, {}
    for t in POOLS:
        St2, St3 = r2[(t, "qn", "zs")]["S_true"], r3[(t, "qn", "zs")]["S_true"]
        v = allv[t]
        tr = np.asarray(v["true"], float)
        order = np.argsort(tr)
        names = [v["kept"][i] for i in order if np.isfinite(tr[i])]
        tops = [n for n in names if top(n) and nf(n) == nf(t)]
        Ptop = tops[0] if tops else None
        diff[t] = {"P_true_v2": p2[f"main/{t}"], "P_true_v3": p3[f"main/{t}"], "S_true_v2": St2, "S_true_v3": St3,
                   "v2_P_true_in_v3_S_true": p2[f"main/{t}"] in St3, "P_top": Ptop,
                   "P_top_rank": names.index(Ptop) + 1 if Ptop else None,
                   "P_top_gap": float(tr[v["kept"].index(Ptop)] - v["D_true_Ptrue"]) if Ptop else None,
                   "resolution": v["resolution"], "P_top_in_S_true": Ptop in St3 if Ptop else False,
                   # a change is a variant entering, or the bin edges moving (compute's equal-population edges are over
                   # all candidate events, so the 109 new pools move every probe's bins) / a tie within the resolution
                   "P_true_v3_variant": "__mt" in p3[f"main/{t}"],
                   # a tie as step8_fetch: the v3 closest and its runner-up within the resolution
                   "v3_tie": v["D_true_2nd"] - v["D_true_Ptrue"] <= v["resolution"],
                   "v2_P_true_gap_v3": float(tr[v["kept"].index(p2[f"main/{t}"])] - v["D_true_Ptrue"])
                   if p2[f"main/{t}"] in v["kept"] else None}
        c = set(St3) | {x for a in ARMS6 for x in r3[(t, a, "zs")]["S_pred"]} | ({Ptop} if Ptop else set())
        if f"{t}__mt50" in mg.PROCESSES:   # its own process at the three trained masses (design: all three drawn)
            c |= {f"{t}__mt{m}" for m in (50, 300, 600)}
        cands[t] = sorted(x for x in c if nf(x) == nf(t))
        diff[t]["n_cands"], diff[t]["dropped_multiplicity"] = len(cands[t]), sorted(x for x in c if nf(x) != nf(t))
    json.dump(diff, open(os.path.join(HERE, "data", "s11c_v3diff.json"), "w"), indent=1)
    json.dump(cands, open(os.path.join(HERE, "data", "s11c_cands.json"), "w"), indent=1)
    n = len(diff)
    print(f"P_true changed {sum(d['P_true_v2'] != d['P_true_v3'] for d in diff.values())}/{n}; v2 P_true still in v3 S_true "
          f"{sum(d['v2_P_true_in_v3_S_true'] for d in diff.values())}/{n}; P_true a top process "
          f"{sum('__mt' in d['P_true_v3'] for d in diff.values())}/{n}; P_top in S_true {sum(d['P_top_in_S_true'] for d in diff.values())}/{n}; "
          f"candidates {sum(len(c) for c in cands.values())}")
    ch = [d for d in diff.values() if d["P_true_v2"] != d["P_true_v3"]]
    nv = [d for d in ch if not d["P_true_v3_variant"]]
    print(f"of the {len(ch)} changes: new P_true a mass variant {len(ch) - len(nv)}; not a variant {len(nv)}, of them a tie "
          f"(v3 closest and runner-up within the resolution) {sum(d['v3_tie'] for d in nv)}")
    return diff


STEP8 = ("interp", "dan_new", "legs", "loop", "hard", "newcomb")


def step8_fetch():
    """(local; a CC CPU job, call again) the step-8 reweighted computes with the mass variants among the candidates,
    $SCRATCH/mimic_measure_rw_<G>_v3.json, in mimic_measure.fetch's form -> data/mimic_measure_rw_<G>_v3.json; then the
    change against the v2 files: P_true, and per arm P_pred and 'P_pred = P_true', per group -> data/s11c_step8_v3diff.json"""
    import json
    import mimic_measure as M
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    src = M.FETCH_SRC.replace('f"mimic_measure{tag}_{g}.json"', 'f"mimic_measure{tag}_{g}_v3.json"')
    assert src != M.FETCH_SRC
    out = {}
    # the as-generated (plain) v3 computes too, for the sets read's two tags (local data/mimic_measure_<G>_v3.json)
    plain = {g: os.path.join(HERE, "data", f"mimic_measure_{g}_v3.json") for g in STEP8}
    if not all(map(os.path.exists, plain.values())):
        for g, d in site_python(src, ["="] + list(STEP8), "MIMIC").items():
            json.dump(d, open(plain[g], "w"))
    loc = {g: os.path.join(HERE, "data", f"mimic_measure_rw_{g}_v3.json") for g in STEP8}
    got = ({g: json.load(open(f)) for g, f in loc.items()} if all(map(os.path.exists, loc.values()))
           else site_python(src, ["=_rw"] + list(STEP8), "MIMIC"))   # fetched once; the local copies after
    for g, d in got.items():
        json.dump(d, open(loc[g], "w"))
        o = json.load(open(os.path.join(HERE, "data", f"mimic_measure_rw_{g}.json")))
        ps = [p for p in d["probes"] if "error" not in d["probes"][p] and "error" not in o["probes"].get(p, {"error": 1})]
        r = {"n": len(ps), "missing_candidate_pools": d.get("missing_candidate_pools"),
             "P_true_changed": sorted(p for p in ps if d["probes"][p]["P_true"] != o["probes"][p]["P_true"]),
             "P_true_top_v3": sorted(p for p in ps if "__mt" in d["probes"][p]["P_true"])}
        # a change not to a variant: the edges moved, or the v3 closest and runner-up within the resolution (a tie)
        r["changed_not_variant"] = sorted(p for p in r["P_true_changed"] if "__mt" not in d["probes"][p]["P_true"])
        r["changed_not_variant_tie"] = sorted(p for p in r["changed_not_variant"]
                                              if d["probes"][p]["D_true_2nd"] - d["probes"][p]["D_true_Ptrue"] <= d["probes"][p]["resolution"])
        for a in d["reads"]:
            same = lambda x: sum(1 for p in ps if a in x["probes"][p] and x["probes"][p][a]["P_pred"] == x["probes"][p]["P_true"])
            r[f"{a}_Ppred_eq_Ptrue"] = [same(o), same(d)]
        out[g] = r
        print(g, r["n"], "P_true changed", len(r["P_true_changed"]), "top", len(r["P_true_top_v3"]),
              {k: v for k, v in r.items() if k.endswith("Ptrue")}, "missing", r["missing_candidate_pools"])
    json.dump(out, open(os.path.join(HERE, "data", "s11c_step8_v3diff.json"), "w"), indent=1)


def step8_counts():
    """the v2 -> v3 change of the step-8 probes' closest trained process, summed over the groups of
    data/s11c_step8_v3diff.json, one JSON line (docs/results.tex claims)"""
    import json
    d = json.load(open(os.path.join(HERE, "data", "s11c_step8_v3diff.json")))
    n = lambda k: sum(len(r[k]) for r in d.values())
    print(json.dumps({"n": sum(r["n"] for r in d.values()), "changed": n("P_true_changed"),
                      "to_variant": n("P_true_changed") - n("changed_not_variant"), "not_variant": n("changed_not_variant"),
                      "not_variant_tie": n("changed_not_variant_tie")}))


KISH_MIN = NB * 10   # mimic_measure.NMIN effective events a bin on average
WIN_MAX = 0.5        # a (target, P, energy) with more of its mapped events outside P's trained sqrt(s) window: apart


def d2_map(prof):
    """D2 between P's |M|^2 mapped onto the target's events and P's own validation profile: the mean over the
    profile's three x of the level-removed variance of the bin difference (the profile measure's D2)"""
    return sum(p["rms"] ** 2 for p in prof) / len(prof)


def gate(o, st, er):
    """why a (target, P, energy, observable) member is not read for state st, None when it is"""
    r = o["c"][st]
    return ("kish" if er["kish"] < KISH_MIN else
            "window" if er["outside_window"] > WIN_MAX else "unresolved" if r["resolved_share"] < 0.975 else
            "den <= 0" if not r["den"] > 0 else None)


def cell_c(ox, st, Ps, er_of):
    """pooled cross-fitted c over candidates Ps on one observable, sum c den / sum den over the members read (gate),
    and the null pooled over the same members the same way (its own den0 = <P_A - t_A, P_B - t_B> on the truth's
    halves); (None, None) when no member is read"""
    import numpy as np
    num = den = nn = nd = 0.0
    for P in Ps:
        o = ox.get(P)
        if o is None or gate(o, st, er_of[P]) is not None:
            continue
        r = o["c"][st]
        num, den = num + r["c"] * r["den"], den + r["den"]
        if np.isfinite(o["null"]) and o.get("den0", 0) > 0:
            nn, nd = nn + o["null"] * o["den0"], nd + o["den0"]
    return (num / den if den > 0 else None), (nn / nd if nd > 0 else None)


def read(path=None):
    """data/s11c_label.json -> data/s11c_read.json: per target, state and role (S_true: pooled over the v3 S_true
    members; P_true; P_top), the median over observables and energies of the cross-fitted c_dsigma, the null's, and the
    family median over targets with a 95% bootstrap over targets; counts of what was read and why not"""
    import json
    import numpy as np
    import storyline4b as S
    lab = json.load(open(path or os.path.join(HERE, "data", "s11c_label.json")))
    vd = json.load(open(os.path.join(HERE, "data", "s11c_v3diff.json")))
    allv = {pr: v for part in json.load(open(os.path.join(HERE, "data", "s4b_copy_v3_all.json"))).values()
            for pr, v in part["probes"].items()}
    r3 = {(r["target"], r["arm"], r["D"]): r for r in json.load(open(os.path.join(HERE, "data", "s4b_copy_sets_v3.json")))["rows"]
          if r["call"] == "main"}
    roles = {t: {"S_true": vd[t]["S_true_v3"], "P_true": [vd[t]["P_true_v3"]], "P_top": [vd[t]["P_top"]] if vd[t]["P_top"] else []}
             for t in lab}
    per, why, gated = {}, {}, {}
    for t, rec in lab.items():
        if "error" in rec:
            why[t] = rec["error"]
            continue
        Pok = {P: x for P, x in rec["P"].items() if "error" not in x}
        for P, x in rec["P"].items():
            if "error" in x:
                why[f"{t}/{P}"] = x["error"]
        energies = sorted({E for x in Pok.values() for E in x["energies"]})
        # design rev 2 (4): D2 of the mapped P against P's own profile, reported beside D2(true, P) of the v3 compute
        # for scale; it mixes the map with the two samplers' populations, so it is no gate
        tv = allv[t]
        per.setdefault(t, {})["d2_map"] = {P: [d2_map(x["profile_check"]), float(tv["true"][tv["kept"].index(P)])
                                               if P in tv["kept"] else None] for P, x in Pok.items()}
        for st in STATES:
            # the state's own arm's zero-shot S_pred (design (i)); P_true, P_top as v3diff
            Sp = r3[(t, st.rsplit("_", 1)[0], "zs")]["S_pred"]
            for role, Ps in {**roles[t], "S_pred": Sp}.items():
                vals, nulls = [], []
                for E in energies:
                    er_of = {P: x["energies"][E] for P, x in Pok.items() if E in x["energies"]}
                    obs = {o for er in er_of.values() for o in er["obs"]}
                    for o in obs:
                        ox = {P: er["obs"][o] for P, er in er_of.items() if o in er["obs"]}
                        for P in Ps:
                            if P in ox:
                                g = gate(ox[P], st, er_of[P]) or "read"
                                gated[g] = gated.get(g, 0) + 1
                        c, nu = cell_c(ox, st, Ps, er_of)
                        if c is not None:
                            vals.append(c)
                        if nu is not None:
                            nulls.append(nu)
                per.setdefault(t, {}).setdefault(st, {})[role] = {
                    "c": float(np.median(vals)) if vals else None, "n_read": len(vals),
                    "null": float(np.median(nulls)) if nulls else None}
    rng = np.random.default_rng(0)
    fam = {}
    for f in ("tth", "multih"):
        ts = [t for t in per if S.family(t) == f]
        for st in STATES:
            for role in ("S_true", "S_pred", "P_true", "P_top"):
                tr_ = [t for t in ts if per[t][st][role]["c"] is not None]
                v = np.array([per[t][st][role]["c"] for t in tr_])
                nu = np.array([per[t][st][role]["null"] for t in ts if per[t][st][role]["null"] is not None])
                if not len(v):
                    continue
                bs = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
                fam[f"{f}/{st}/{role}"] = {"n": int(len(v)), "of": len(ts), "c": float(np.median(v)),
                                           "ci": [float(x) for x in np.quantile(bs, [0.025, 0.975])],
                                           "null": float(np.median(nu)) if len(nu) else None}
                # the profile c_S (step 11b, v3) over the same targets, the same bootstrap, for the figure beside c_dsigma
                cs = np.array([r3[(t, *st.rsplit("_", 1))]["c_S"] for t in tr_ if r3[(t, *st.rsplit("_", 1))]["c_S"] is not None])
                if len(cs):
                    bs = [np.median(rng.choice(cs, len(cs))) for _ in range(2000)]
                    fam[f"{f}/{st}/{role}"]["c_S_same_targets"] = [float(np.median(cs)), *map(float, np.quantile(bs, [0.025, 0.975]))]
                    fam[f"{f}/{st}/{role}"]["n_c_S"] = int(len(cs))
    out = {"per_target": per, "family": fam, "not_read": why, "gated_members": gated,
           "gates": {"kish_min": KISH_MIN, "window_max": WIN_MAX}}
    if path is None:
        json.dump(out, open(os.path.join(HERE, "data", "s11c_read.json"), "w"), indent=1)
    for k, v in fam.items():
        print(f"{k:28} c {v['c']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] ({v['n']}/{v['of']})  null {v['null']}")
    return out


ARMN = {"qn": "all quantum numbers", "no_BL": "without $B$, $L$", "no_BL_spin": "without $B$, $L$, spin",
        "pid": "PDG id, token", "species": "PDG id, linear", "species_mass": "PDG id + mass, linear"}


def draw():
    """figs/s11c_c: per family and network (six pretrainings zero shot; all QN and PDG id, token fine-tuned at D = 10,
    all QN at 1000), the median over targets of c toward the nearly-closest trained set S_true (95% bootstrap over
    targets): on the kinematic distributions (c_dsigma, this step) beside on the |M|^2 profiles (c_S, step 11b, the
    v3 candidates), and the null (the truth's other half read as the prediction)"""
    import json
    import storyline4b as S
    from tools.plot import draw as pdraw
    rd = json.load(open(os.path.join(HERE, "data", "s11c_read.json")))["family"]
    recs = []
    for f in ("tth", "multih"):
        for st in STATES:
            a, D = st.rsplit("_", 1)
            lab = ({"tth": S.FAMILIES["tth"], "multih": r"$HHt\bar t$"}[f]) + ", " + f"{ARMN[a]}, " + ("zero shot" if D == "zs" else f"$D={D[1:]}$")
            r = rd.get(f"{f}/{st}/S_true")
            if r:
                recs.append({"arm": "ds", "row": lab, "label": lab, "x": r["c"], "xerr": [r["c"] - r["ci"][0], r["ci"][1] - r["c"]]})
                if r["null"] is not None:
                    recs.append({"arm": "null", "row": lab, "label": lab, "x": r["null"], "xerr": [0, 0]})
            p = (r or {}).get("c_S_same_targets")   # c_S over the targets c_dsigma is read on
            if p and p[0] is not None:
                recs.append({"arm": "prof", "row": lab, "label": lab, "x": p[0], "xerr": [p[0] - p[1], p[2] - p[0]]})
    base = os.path.join(HERE, "figs", "s11c_c")
    pdraw({"kind": "ranked", "out": base, "order": "given", "legend": "lower right", "records": recs,
           "arms": {"ds": {"label": r"$c_{d\sigma}$ (distributions)", "color": "blue", "marker": "o"},
                    "prof": {"label": r"$c_S$ ($|\mathcal{M}|^2$ profiles)", "color": "orange", "marker": "s", "open": True},
                    "null": {"label": "null", "color": "k", "marker": "x"}},
           "vlines": [0, 1], "rule_before": [len(STATES)], "h_mult": 1.6,
           "xlabel": r"$c=\langle q_A-t_A,\,P_B-t_B\rangle/\langle P_A-t_A,\,P_B-t_B\rangle$ toward $S_{\rm true}$, median over targets"})
    return [os.path.basename(base)]


def ds_targets():
    """per kind (e+e-, quark-initiated, g g t t~ H + X; H H t t~) the target with the largest PDG id, linear zero-shot
    c_dsigma toward S_true (data/s11c_read.json), where the copy, if any, is largest; then per kind the typical one,
    its median target (the lower of the two middle ones for an even count): the first row, then the second"""
    import json
    import storyline4b as S
    per = json.load(open(os.path.join(HERE, "data", "s11c_read.json")))["per_target"]
    kind = lambda t: "hhttx" if S.family(t) == "multih" else "ee" if "_epem_" in t else "gg" if "_gg_" in t else "q"
    c = lambda t: per[t]["species_zs"]["S_true"]["c"]
    ts = {k: sorted((t for t in per if kind(t) == k and c(t) is not None), key=c) for k in ("ee", "q", "gg", "hhttx")}
    return [v[-1] for v in ts.values()] + [v[(len(v) - 1) // 2] for v in ts.values()]
DS_ARMS = {"truth": ("truth", "k", "--"), "P": (r"$P\in S_{\rm true}$", "orange", None),
           "qn_zs": ("all quantum numbers, zero shot", "blue", None),
           "species_zs": ("PDG id, linear, zero shot", "vermillion", None),
           "qn_d1000": ("all quantum numbers, $D=1000$", "green", None)}


def draw_ds():
    """figs/s11c_ds: the kinematic distributions themselves on eight targets (ds_targets: two per kind): per target the (energy, observable, read
    S_true member) where the member's distribution differs most from the truth's, each histogram over the truth's ten
    equal-population bins as (N/N_tot)/(N_t/N_t,tot) against the truth's cumulative fraction F_t: the truth is 1"""
    import json
    import numpy as np
    import storyline4b as S
    from tools.plot import draw as pdraw
    lab = json.load(open(os.path.join(HERE, "data", "s11c_label.json")))
    vd = json.load(open(os.path.join(HERE, "data", "s11c_v3diff.json")))
    sh = lambda h: np.asarray(h, float) / np.sum(h)
    recs, panels = [], []
    for i, t in enumerate(ds_targets()):
        best = None
        for P in vd[t]["S_true_v3"]:
            x = lab[t]["P"].get(P)
            if not x or "error" in x:
                continue
            for E, er in x["energies"].items():
                for o, ox in er["obs"].items():
                    if gate(ox, "species_zs", er) is not None:
                        continue
                    tr = sh(ox["truth"])
                    g = float(np.linalg.norm(np.log(sh(ox["P"]) / tr)))
                    if best is None or g > best[0]:
                        best = (g, P, E, o, ox)
        _, P, E, o, ox = best
        tr = sh(ox["truth"])
        F = list(np.arange(NB + 1) / NB)   # step histogram: the left edges and the last right edge, y repeated there
        for arm in DS_ARMS:
            h = tr if arm == "truth" else ox["P"] if arm == "P" else ox["pred"][arm]
            y = list(sh(h) / tr)
            recs += [{"panel": i, "arm": arm, "x": float(f), "y": float(v)} for f, v in zip(F, y + y[-1:])]
        from mimic_figs import tex
        en = "" if E == "None" else f", $\\sqrt{{s}}={float(E):g}$ GeV"
        nm = {**{k: v.replace(" [GeV]", "") for k, v in S.XLAB.items()}, "shat": r"$\sqrt{\hat s}$",
              "msys": r"$m_{t\bar t}$" if S.family(t) == "tth" else r"$m_{HH}$", "sum_m_over_sqrt_s": r"$\sum m_f/\sqrt{s}$",
              "ln_y_min": r"$\ln y_{\min}$", "ln_t_min": r"$\ln t_{\min}$"}
        cpl = json.load(open(os.path.join(HERE, "data", "s11c_read.json")))["per_target"][t]["species_zs"]["S_true"]["c"]
        panels.append({"label": f"{tex(t)}{en}\n$P$: {tex(P)}\n$c_{{d\\sigma}}={cpl:.2f}$", "xlabel": f"$F_t$ of {nm[o]}"})
    base = os.path.join(HERE, "figs", "s11c_ds")
    pdraw({"kind": "panels", "out": base, "panels": panels, "records": recs, "yscale": "log", "legend_spare": True, "ncols": 4,
           "panel_loc": "upper left",
           "ylabel": r"$(N/N_{\rm tot})/(N_t/N_{t,\rm tot})$", 
           "arms": {k: {"label": v[0], "color": v[1], "step": True, **({"linestyle": v[2], "zorder": 5} if v[2] else {})} for k, v in DS_ARMS.items()}})
    return [os.path.basename(base)]


def claims():
    """the numbers docs/results.tex quotes from data/s11c_read.json, one JSON line: per family/state/role c (median, 95%
    interval), the targets read, the null, c_S on the same targets; the gate counts"""
    import json
    d = json.load(open(os.path.join(HERE, "data", "s11c_read.json")))
    r2 = lambda x: None if x is None else round(x, 2)
    out = {k: {"c": [r2(v["c"]), *map(r2, v["ci"])], "n": v["n"], "of": v["of"], "null": r2(v["null"]),
               "c_S": [r2(x) for x in v["c_S_same_targets"]] if v.get("c_S_same_targets") else None,
               "n_c_S": v.get("n_c_S")} for k, v in d["family"].items()}
    out["gated"] = d["gated_members"]
    out["not_read"] = len(d["not_read"])
    import storyline4b as S
    per = d["per_target"]
    cS = lambda t, st: per[t][st]["S_true"]["c"]
    # the H H t t~ block rests on its few read targets: each target's c_dsigma toward S_true per state
    out["multih_per_target"] = {t: {st: r2(cS(t, st)) for st in STATES} for t in sorted(per)
                                if S.family(t) == "multih" and any(cS(t, st) is not None for st in STATES)}
    # the text's bounds: the largest |family median| of t t~ H + X over a group of states
    groups = {"zs_noBL_spin_token": ["no_BL_zs", "no_BL_spin_zs", "pid_zs"], "d10": [s_ for s_ in STATES if s_.endswith("_d10")],
              "d1000": [s_ for s_ in STATES if s_.endswith("_d1000")]}
    out["tth_max_abs_c"] = {g: r2(max(abs(d["family"][f"tth/{st}/S_true"]["c"]) for st in sts)) for g, sts in groups.items()}
    print(json.dumps(out))


def where():
    import siteconf
    print("S11C_SCRATCH", siteconf.SCRATCH)


def pools():
    import numpy as np
    from common.readers import find_pool
    for t, n in POOLS.items():
        f = find_pool(n, role="test")
        print("S11C_POOL", t, n, f, f and np.load(f, mmap_mode="r").shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pools", "jobs", "jobs_rest", "jobs_rest4", "own_check", "selftest", "label_fetch", "v3diff", "step8_fetch", "step8_counts", "where", "read", "claims", "draw"])
    {"pools": pools, "selftest": selftest, "label_fetch": label_fetch, "v3diff": v3diff, "step8_fetch": step8_fetch, "step8_counts": step8_counts, "where": where, "read": read, "claims": claims, "draw": lambda: print(draw() + draw_ds()), "own_check": own_check, "jobs": lambda: print(__import__("json").dumps(jobs())),
     # step 13 (copy_dist): FT_REST; revision 1 already self-checked every (site, arm) of qn and pid
     "jobs_rest": lambda: print(__import__("json").dumps(jobs(FT_REST, zs=False, selfcheck=False))),
     # step 15: every parent on CC-IN2P3, Jean Zay's from their copy under $SCRATCH (CKPT_ROOT)
     "jobs_rest4": lambda: print(__import__("json").dumps(jobs_on(FT_REST4, "ccin2p3", os.environ["CKPT_ROOT"])))}[ap.parse_args().cmd]()
