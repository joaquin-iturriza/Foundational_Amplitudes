"""llm_compare step 32 (D566, step 30's LEVEL-ONLY next attempt): the log F term of part (c)'s split level from the
process definition alone. Per process of catalog_daniel (1352 training + 139 held out), E_meas[log F] = the expectation
of part (c)'s per-event factor log F (experiment._physics_logF under the arm's own config.yaml) under the cross-section
measure at |M|^2 = 1: pp at 13 TeV, nn23lo1 PDFs, the process's partons and final masses (mg5_pipeline_final.PROCESSES),
the generation cuts of Daniel's run card as MadEvent applies them, no event of any pool read.

Measure: w = f_a(x1, mu) f_b(x2, mu) x Phi_n(s_hat) / (2 s_hat), (x1, x2) drawn as tau = x1 x2 log-uniform in
[tau_min, 1] and y = ln(x1/x2)/2 uniform in [ln(tau)/2, -ln(tau)/2] (weight tau ln(1/tau_min) (-ln tau)), Phi_n the
massive RAMBO weight (mg5_pipeline_final._rambo_massless_batch / _rambo_massive_batch, the mass factor of Kleiss,
Stirling, Ellis 1986), tau_min below v4_sqrts_lo's least sqrt(s_hat) the masses and the pT cuts allow. Cuts (MadEvent's
setcuts.f with recipes/catalog_daniel/src/run_card.dat, maxjetflavor 5, hidden parameters at MadGraph 3.7.0's
defaults): jets (g, d..b) pT > 10, |y| < 5; charged leptons (e, mu, tau) pT > 10, |y| < 5; photons pT > 10, |y| < 5;
neutrinos pT > 10, |y| < 5 (pt_min_pdg / eta_max_pdg); Delta R > 0.4 between jj, ll, aa, aj, jl, al (drbb etc. are 0,
and with maxjetflavor 5 a b is a jet); W, Z, t, H uncut. Scale mu = H_T/2 = sum of the finals' transverse masses / 2,
for the PDFs and alpha_s (the pools' MadEvent scale, dynamical_scale_choice -1, is not reproduced: D2 measures the gap).
PDF: MadGraph's own grid NNPDF23_lo_as_0130_qed_mem0.grid read and interpolated as its NNPDFDriver.f (4-point
polynomial in log x below x = 0.1, in x above, linear in log Q^2). alpha_s: MadGraph's alfas_functions.f (asmz 0.130,
2-loop, b and c thresholds 4.7, 1.42 GeV).

    emeas --shard k/N : E_meas, its seed-to-seed sd and E_meas[q log 4 pi alpha_s] for every N-th process -> JSON line
    merge SHARD.json... : the 1e-6 check of log F on 5 processes' stored logF.npy, m2000 (the step-30 writer's mean log
        F over each pool's first 2000 events of the level file's feat dirs, checked against perevent_level.mmap_pools),
        D1, D2 on the 1352 training processes, the gate -> data/logf_process.json
    read --runs tag=csv ... : pred' = pred + (E_meas - m2000) on each held-out CSV -> data/split/<tag>_p_heldout.json
        and the read's numbers (new-43 median bias^2, median |log ratio|, pooled RMSE)
    resid [--emeas F] : step 33, E -> E_meas + r_hat (the network's training-process gap m2000 - E_meas) -> data/logf_resid.json
    families READ.json : the median |level shift| per new family -> READ_families.json
"""
import argparse, glob, json, os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mg5_pipeline_final as mg  # noqa: E402

S_HAD = 13000.0 ** 2
SEEDS = range(10)
N_ACC = 20000
LEVEL_FILE = os.path.join(ROOT, "analysis", "catalog_daniel", "data", "level_file_B_diag_s30_physsplit.json")
GATE = 0.314     # c_best new-43 median bias^2 (data/step30_level_subsets_plain.json c_best all bias2 0.3145, the design)
D2_MAX = 0.1     # nat, the design: a scale gap above it is corrected before any held-out number is read
GRID = "NNPDF23_lo_as_0130_qed_mem0.grid"
PT_MIN, Y_MAX, DR_MIN = 10.0, 5.0, 0.4
JET = {1, 2, 3, 4, 5, 21}
LEP = {11, 13, 15}
NU = {12, 14, 16}
DR_PAIRS = {("j", "j"), ("l", "l"), ("a", "a"), ("a", "j"), ("j", "l"), ("a", "l")}


def _card_check():
    """the constants above are the values of the run card every dc_ pool was generated with (mg5_pipeline_final.lhe_cards)"""
    rc = mg.lhe_cards(mg.PROCESSES["dc_bb_bb"])[0]
    v = {l.split("=")[1].split("!")[0].strip(): l.split("=")[0].strip() for l in open(rc) if "=" in l and not l.strip().startswith("#")}
    for k in ("ptj", "ptb", "pta", "ptl"):
        assert float(v[k]) == PT_MIN, (k, v[k])
    for k in ("etaj", "etab", "etaa", "etal"):
        assert float(v[k]) == Y_MAX, (k, v[k])
    assert v["pt_min_pdg"].replace(" ", "") == "{12:10.0,14:10.0,16:10.0}" and v["eta_max_pdg"].replace(" ", "") == "{12:5.0,14:5.0,16:5.0}"
    assert int(v["maxjetflavor"]) == 5 and v["pdlabel"] == "nn23lo1" and float(v["ebeam1"]) == float(v["ebeam2"]) == 6500.0
    assert not any(k.startswith(("dr", "mm", "xpt", "ihtm")) for k in v), "the card sets a cut the tool takes at its default"


# ---- PDF: NNPDFDriver.f -------------------------------------------------------------------------------------------
class NNGrid:
    def __init__(self, path):
        tok = open(path).read().split("\n")
        i = next(k for k, l in enumerate(tok) if "NNPDF20intqed" in l or "NNPDF20int" in l)
        self.nfl = 14 if "NNPDF20intqed" in tok[i] else 13
        vals = " ".join(tok[i + 2:]).split()   # after the driver line and its "0, 1" line
        nx = int(vals[0]); self.x = np.array(vals[1:1 + nx], float)
        k = 1 + nx
        nq = int(vals[k]); k += 2    # nq2, then the "1" line NNPDFDriver skips
        self.q2 = np.array(vals[k:k + nq], float); k += nq + 1   # then the "1" line before the member's grid
        g = np.array(vals[k:k + nx * nq * self.nfl], float)
        assert g.size == nx * nq * self.nfl, (g.size, nx, nq)
        self.g = g.reshape(nx, nq, self.nfl)          # x f, flavours -6..6 (+ photon), index pdg + 6
        self.lx, self.lq2 = np.log(self.x), np.log(self.q2)

    def xf(self, pdg, x, Q):
        """x f(x, Q) of parton pdg (21 gluon, 22 photon), vectorised NNevolvePDF"""
        fl = {21: 6, 22: 13}.get(int(pdg), int(pdg) + 6)
        x = np.clip(np.asarray(x, float), self.x[0], self.x[-1])
        Q2 = np.clip(np.asarray(Q, float) ** 2, self.q2[0], self.q2[-1])
        nx, nq = len(self.x), len(self.q2)
        ix = np.searchsorted(self.x, x, side="right")          # 1-based: largest i with xgrid(i) <= x
        iq = np.searchsorted(self.q2, Q2, side="right")
        ix = np.where(ix < 2, 0, np.where(ix > nx - 2, nx - 4, ix - 2))    # 0-based first of the 4 points (IX-1..IX+2)
        iq = np.where(iq < 1, 0, np.where(iq > nq - 1, nq - 2, iq - 1))    # first of the 2 points
        small = x < 0.1
        X1 = np.where(small, np.log(x), x)
        X2 = np.log(Q2)
        xa = np.stack([np.where(small, self.lx[ix + i], self.x[ix + i]) for i in range(4)], 1)
        qa = np.stack([self.lq2[iq + j] for j in range(2)], 1)
        ya = np.stack([np.stack([self.g[ix + i, iq + j, fl] for j in range(2)], 1) for i in range(4)], 1)
        t = (X2 - qa[:, 0]) / (qa[:, 1] - qa[:, 0])
        yq = ya[:, :, 0] * (1 - t)[:, None] + ya[:, :, 1] * t[:, None]       # linear in log Q^2
        out = np.zeros_like(x)
        for i in range(4):                                                   # Lagrange through the 4 x points
            li = np.ones_like(x)
            for m in range(4):
                if m != i:
                    li *= (X1 - xa[:, m]) / (xa[:, i] - xa[:, m])
            out += li * yq[:, i]
        return out


# ---- alpha_s: alfas_functions.f -----------------------------------------------------------------------------------
_B0 = {3: 0.716197243913527, 4: 0.66314559621623, 5: 0.61009394851893}
_C1 = {3: .565884242104515, 4: 0.49019722472304, 5: 0.40134724779695}
ZMASS, BMASS, CMASS = 91.188, 4.7, 1.42


def _newton(t, a_in, nf):
    """NEWTON1 at nloop 2"""
    b0, c1 = _B0[nf], _C1[nf]
    f2 = lambda a: 1.0 / a + c1 * np.log((c1 * a) / (1.0 + c1 * a))
    a = a_in / (1.0 + b0 * a_in * t + c1 * a_in * np.log(1.0 + a_in * b0 * t))
    for _ in range(50):
        f = b0 * t + f2(a_in) - f2(a)
        d = f * a ** 2 * (1.0 + c1 * a)
        a = a - d
        if np.all(np.abs(d / a) < 1e-12):
            break
    return a


def alphas(Q, asmz=0.130):
    Q = np.asarray(Q, float)
    amb = _newton(2 * np.log(BMASS / ZMASS), asmz, 5)
    amc = _newton(2 * np.log(CMASS / BMASS), amb, 4)
    out = _newton(2 * np.log(np.maximum(Q, BMASS) / ZMASS), asmz, 5)
    lo = Q < BMASS
    if lo.any():
        out = np.where(lo, np.where(Q < CMASS, _newton(2 * np.log(Q / CMASS), amc, 3),
                                    _newton(2 * np.log(Q / BMASS), amb, 4)), out)
    return out


# ---- cuts: setcuts.f / cuts.f with Daniel's run card -------------------------------------------------------------
def kind(p):
    p = abs(int(p))
    return "j" if p in JET else "l" if p in LEP else "a" if p == 22 else "n" if p in NU else None


def pass_cuts(P, y_boost, pdg_ids):
    """(n,) events passing the run card's cuts; P (n, N, 4) partonic c.o.m. momenta, y_boost the lab rapidity of that
    frame (pT and rapidity differences are invariant under it)"""
    keep = np.ones(P.shape[0], bool)
    leg = [(i, kind(p)) for i, p in enumerate(pdg_ids) if i >= 2 and kind(p) is not None]
    pt = {i: np.hypot(P[:, i, 1], P[:, i, 2]) for i, _ in leg}
    with np.errstate(divide="ignore", invalid="ignore"):
        rap = {i: 0.5 * np.log((P[:, i, 0] + P[:, i, 3]) / (P[:, i, 0] - P[:, i, 3])) for i, _ in leg}
    phi = {i: np.arctan2(P[:, i, 2], P[:, i, 1]) for i, _ in leg}
    for i, _ in leg:
        keep &= (pt[i] > PT_MIN) & (np.abs(rap[i] + y_boost) < Y_MAX)
    for a in range(len(leg)):
        for b in range(a + 1, len(leg)):
            (i, ki), (j, kj) = leg[a], leg[b]
            if tuple(sorted((ki, kj))) in DR_PAIRS:
                dphi = np.abs(phi[i] - phi[j]); dphi = np.minimum(dphi, 2 * np.pi - dphi)
                keep &= (rap[i] - rap[j]) ** 2 + dphi ** 2 > DR_MIN ** 2
    return keep


def sqrts_lo(pdg_ids, m_finals):
    """a lower bound of sqrt(s_hat): v4_sqrts_lo's (which rounds up to the GeV) minus 1 GeV, at least the masses"""
    lo = mg.v4_sqrts_lo(pdg_ids, m_finals, cuts={"pt_min": PT_MIN, "cut_pdgs": [5, 15]})
    return max(float(np.sum(m_finals)) + 1e-6, lo - 1.0)


def draw(name, rng, nb, tau_min):
    """nb events of the measure: (P (nb, N, 4) c.o.m., x1, x2, y, log w without the PDFs)"""
    pc = mg.PROCESSES[name]
    pdg = [int(p) for p in pc["pdg_ids"]]
    m = np.asarray(pc["m_finals"], float)
    n = len(m)
    L = -np.log(tau_min)
    tau = np.exp(-L * rng.random(nb))
    yr = -0.5 * np.log(tau)
    y = yr * (2 * rng.random(nb) - 1)
    sq = np.sqrt(tau * S_HAD)
    ok = sq > m.sum() * (1 + 1e-9)
    tau, y, yr, sq = tau[ok], y[ok], yr[ok], sq[ok]
    pml = mg._rambo_massless_batch(sq, n, rng)
    if np.all(m == 0):
        pf, lmf = pml, np.zeros(len(sq))
    else:
        pf = mg._rambo_massive_batch(sq, m, pml)
        k = np.sqrt((pf[:, :, 1:] ** 2).sum(-1)); E = pf[:, :, 0]
        xi = k.sum(1) / sq
        # RAMBO's mass factor: xi^(2n-3) prod(|k|/E) sqrt(s) / sum(|k|^2/E)
        lmf = (2 * n - 3) * np.log(xi) + np.log(k / E).sum(1) + np.log(sq) - np.log((k ** 2 / E).sum(1))
    P = np.concatenate([mg._beams(sq, pdg), pf], axis=1)
    # Phi_n ~ s^(n-2) times the mass factor; / (2 s_hat) and the tau Jacobian tau L give s^(n-2) / S up to constants
    lw = (n - 2) * np.log(sq ** 2) + lmf + np.log(2 * yr)
    x1, x2 = np.sqrt(tau) * np.exp(y), np.sqrt(tau) * np.exp(-y)
    return P, x1, x2, y, lw


def emeas_process(exp, grid, name, seeds=SEEDS, n_acc=N_ACC):
    pc = mg.PROCESSES[name]
    pdg = [int(p) for p in pc["pdg_ids"]]
    m = np.asarray(pc["m_finals"], float)
    tau_min = sqrts_lo(pdg, m) ** 2 / S_HAD
    a4 = 1.0 / (4 * np.pi)
    out = {"tau_min": tau_min, "seeds": []}
    q = None
    for s in seeds:
        rng = np.random.default_rng([s, int.from_bytes(name.encode(), "little") % (2 ** 63)])
        num = den = numq = den2 = 0.0
        acc = tried = 0
        while acc < n_acc:
            P, x1, x2, y, lw = draw(name, rng, 20000, tau_min)
            tried += len(lw)
            c = pass_cuts(P, y, pdg)
            P, x1, x2, lw = P[c], x1[c], x2[c], lw[c]
            if not len(lw):
                continue
            if acc + len(lw) > n_acc:
                k = n_acc - acc
                P, x1, x2, lw = P[:k], x1[:k], x2[:k], lw[:k]
            mu = 0.5 * np.sqrt(np.clip(P[:, 2:, 0] ** 2 - P[:, 2:, 3] ** 2, 0, None)).sum(1)     # H_T/2, m_T = sqrt(E^2 - pz^2)
            w = grid.xf(pdg[0], x1, mu) / x1 * grid.xf(pdg[1], x2, mu) / x2 * np.exp(lw - 50.0)
            a_s = alphas(mu)
            lf = exp._physics_logF(name, P, alphas=a_s)
            assert np.isfinite(lf).all() and np.isfinite(w).all() and np.isfinite(a_s).all(), f"{name}: non-finite log F or weight"
            if q is None:   # the alpha_s power of the factor: log F at alpha_s = 1/(4 pi) minus at e/(4 pi)
                q = float(np.mean(exp._physics_logF(name, P[:8], alphas=np.full(min(8, len(P)), a4))
                                  - exp._physics_logF(name, P[:8], alphas=np.full(min(8, len(P)), np.e * a4))))
            num += float((w * lf).sum()); den += float(w.sum()); den2 += float((w ** 2).sum())
            numq += float((w * q * np.log(4 * np.pi * a_s)).sum())
            acc += len(lw)
        out["seeds"].append({"E": num / den, "Eq": numq / den, "ess": den ** 2 / den2, "acc": acc / tried})
    E = np.array([r["E"] for r in out["seeds"]])
    out.update(E=float(E.mean()), sd=float(E.std(ddof=1)) if len(E) > 1 else None,
               Eq=float(np.mean([r["Eq"] for r in out["seeds"]])), q=q)
    return out


def build_exp(run_dir):
    """part (c)'s factor exactly as the arm's run built it: its config.yaml, the recipe swapped for all 1491 processes
    (train + held out) so every name resolves its orders; nothing but init_physics is run"""
    from omegaconf import open_dict
    from rebuild_run import load_cfg
    cfg = load_cfg(run_dir)
    with open_dict(cfg):
        cfg.run_dir = tempfile.mkdtemp(prefix="logf_process_")
        cfg.data.processes_file = os.path.join(ROOT, "recipes", "catalog_daniel_all.yaml")
        cfg.fine_tune.pretrained_path = None
        cfg.warm_start_idx = None
    from experiment import AmplitudeExperiment
    exp = AmplitudeExperiment(cfg)
    exp.warm_start = False
    exp.init_physics()
    return exp


def find_grid():
    """the grid of the site's MadGraph install (mg5_pipeline_final.MG5_BIN's root: the install that generated the pools)"""
    root = os.path.dirname(os.path.dirname(mg.MG5_BIN))
    g = sorted(glob.glob(os.path.join(root, "*", "lib", "Pdfdata", GRID)))
    assert g, f"no {GRID} under {root}"
    return g[0]


# ---- the level file's caches: m2000 and the stored log F ----------------------------------------------------------
def caches():
    lv = json.load(open(LEVEL_FILE))
    av = lv["argv"]
    feats = av[av.index("--feat") + 1: av.index("--tag")]
    dirs = av[av.index("--mmap") + 1:]
    return lv, list(zip(dirs, feats))


def pools():
    """{process: (cache dir, feat dir, seg)}: the train role, else the first role the cache holds (mmap_pools' rule)"""
    out = {}
    for d, f in caches()[1]:
        segs = {}
        for sg in json.load(open(os.path.join(d, "meta.json")))["segs"]:
            if sg["name"] not in segs or sg["role"] == "train":
                segs[sg["name"]] = sg
        for n, sg in segs.items():
            out[n] = (d, os.path.join(d, f), sg)
    return out


def cmd_emeas(a):
    _card_check()
    exp, grid = build_exp(a.run), NNGrid(a.grid or find_grid())
    k, N = map(int, a.shard.split("/"))
    names = sorted(str(n) for n in exp.cfg.data.dataset)[k::N]
    if a.only:
        names = a.only
    res = {}
    for n in names:
        res[n] = emeas_process(exp, grid, n, seeds=range(a.seeds), n_acc=a.n_acc)
        print("EMEAS", n, round(res[n]["E"], 4), res[n]["sd"], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print(json.dumps({"shard": a.shard, "n": len(res), "out": a.out}))


def cmd_merge(a):
    sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_daniel"))
    import perevent_level as pl
    E = {}
    for f in a.shards:
        E.update(json.load(open(f)))
    lv, cd = caches()
    tr = [str(p["name"]) for p in __import__("yaml").safe_load(open(os.path.join(ROOT, "recipes", "catalog_daniel_train.yaml")))["processes"]]
    P = pools()
    exp = build_exp(a.run)
    # m2000 and the pool mean of q log 4 pi alpha_s over the same events
    m2000, mq = {}, {}
    for n, (d, fd, sg) in P.items():
        k = min(2000, sg["n"])
        m2000[n] = float(np.asarray(np.load(os.path.join(fd, "logF.npy"), mmap_mode="r")[sg["ev0"]: sg["ev0"] + k], np.float64).mean())
        if n in E and E[n]["q"]:
            al = np.asarray(np.load(os.path.join(d, "alphas.npy"), mmap_mode="r")[sg["ev0"]: sg["ev0"] + k], np.float64)
            mq[n] = float(E[n]["q"] * np.log(4 * np.pi * al).mean())
        elif n in E:
            mq[n] = 0.0
    # checks: m2000 is the writer's LOGF_MEAN (perevent_level.mmap_pools, same caches and feat dirs), and log F
    # recomputed by _physics_logF from the stored momenta and alpha_s is the stored logF.npy
    rows = pl.mmap_pools([d for d, _ in cd], [f for _, f in cd])
    ho = [str(p["name"]) for p in __import__("yaml").safe_load(open(os.path.join(ROOT, "recipes", "catalog_daniel_heldout.yaml")))["processes"]]
    trr = [n for n in sorted(E) if n in P and P[n][2]["role"] == "train"]
    chk = trr[:: max(1, len(trr) // 5)][:5]
    for n in chk + [n for n in ho if n in P]:
        rows[n](2000)
        assert abs(pl.LOGF_MEAN[n] - m2000[n]) < 1e-9, (n, pl.LOGF_MEAN[n], m2000[n])
    dev = {}
    for n in chk:
        d, fd, sg = P[n]
        k, Np = min(2000, sg["n"]), sg["P"]
        mom = np.asarray(np.load(os.path.join(d, "mom.npy"), mmap_mode="r")[sg["p0"]: sg["p0"] + k * Np]).reshape(k, Np, 4).astype(np.float64)
        al = np.asarray(np.load(os.path.join(d, "alphas.npy"), mmap_mode="r")[sg["ev0"]: sg["ev0"] + k], np.float64)
        st = np.asarray(np.load(os.path.join(fd, "logF.npy"), mmap_mode="r")[sg["ev0"]: sg["ev0"] + k], np.float64)
        dev[n] = float(np.abs(exp._physics_logF(n, mom, alphas=al) - st).max())
    assert max(dev.values()) < 1e-6, f"_physics_logF does not reproduce the stored logF.npy: {dev}"
    trn = [n for n in tr if n in E]
    assert len(trn) == len(tr) == 1352, (len(trn), len(tr))
    D1 = float(np.median([abs(E[n]["E"] - m2000[n]) for n in trn]))
    D2 = float(np.median([abs(E[n]["Eq"] - mq[n]) for n in trn]))
    out = {"source": "analysis/llm_compare/logf_process.py merge", "run": a.run, "logF_check_max_abs": dev,
           "D1_median_abs_E_minus_m2000_train": D1, "D2_median_abs_Eq_minus_pool_train": D2, "n": len(E),
           "processes": {n: dict(E[n], m2000=m2000.get(n), pool_q_log_alphas=mq.get(n),
                                 level=lv["levels"].get(n),
                                 level_p=(lv["levels"][n] - m2000[n] + E[n]["E"]) if n in lv["levels"] and n in m2000 else None)
                         for n in sorted(E)}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "processes"}))


def cmd_read(a):
    import pandas as pd
    import suprio
    L = json.load(open(a.emeas))["processes"]
    sp = suprio.split()
    new = sp["extrap"]
    J = json.load(open(a.emeas))
    D2 = J["D2_median_abs_Eq_minus_pool_train"]
    assert np.isfinite(D2) and D2 <= D2_MAX, f"D2 = {D2} > {D2_MAX}: correct the scale (MadEvent's -1) before any held-out read"
    res = {"D1": J["D1_median_abs_E_minus_m2000_train"], "D2": D2}
    shift = {n: L[n]["E"] - L[n]["m2000"] for n in sp["interp"] + new}
    sd = [L[n]["sd"] for n in new]
    res["new_sd_below_0p03_frac"] = float(np.mean(np.array(sd) < 0.03))
    res["shift"] = shift
    # the gate: the level itself against the scored events' target mean (the first run's CSV; the runs score the same events)
    G = dict(list(pd.read_csv(a.runs[0].split("=", 1)[1], usecols=["process", "true_logm2", "log_factor"]).groupby("process")))
    tm = {n: float((G[n].true_logm2 + G[n].log_factor).mean()) for n in new}
    res["gate_bias2_new_median"] = float(np.median([(L[n]["level_p"] - tm[n]) ** 2 for n in new]))
    res["level_bias2_new_median"] = float(np.median([(L[n]["level"] - tm[n]) ** 2 for n in new]))
    res["new_abs_E_minus_m2000"] = {n: abs(shift[n]) for n in new}
    if res["gate_bias2_new_median"] >= GATE:   # the design: no read
        res["gate"] = "fail"
        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "shift"}))
        return
    res["gate"] = "pass"
    for r in a.runs:
        t, csv = r.split("=", 1)
        G = dict(list(pd.read_csv(csv).groupby("process")))
        procs, se, ne = {}, 0.0, 0
        for n in sp["interp"] + new:
            d = G[n].pred_logm2.to_numpy() + shift[n] - G[n].true_logm2.to_numpy()
            procs[n] = {"mse_logm2": float((d ** 2).mean()), "bias_logm2": float(d.mean()),
                        "median_abs_delta": float(np.median(np.abs(d))), "n": int(len(d))}
            se += float((d ** 2).sum()); ne += len(d)
        tag = t + "_p"
        json.dump({"source": f"analysis/llm_compare/logf_process.py read ({csv}, pred + E_meas - m2000)",
                   "pooled_rmse_logm2": float(np.sqrt(se / ne)), "events": ne, "processes": procs},
                  open(os.path.join(HERE, "data", "split", f"{tag}_heldout.json"), "w"), indent=1)
        res[tag] = {"pooled_rmse_heldout": float(np.sqrt(se / ne)),
                    "bias2_new_median": float(np.median([procs[n]["bias_logm2"] ** 2 for n in new])),
                    **{f"medabs_{s}_median": float(np.median([procs[n]["median_abs_delta"] for n in sp[s]])) for s in sp}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "shift"}))


def cmd_resid(a):
    """step 33 (step 32's gate-fail next attempt): r_p = m2000_p - E_meas_p, the gap between the pool's mean log F and
    the |M|^2 = 1 measure's, fitted on the 1352 training processes by the step-30 writer's network (perevent_level.mlp,
    its process + diagram descriptors, seeds 0-29) and predicted for the held out from their descriptors alone (no
    held-out label read). Writes the merge file's form with E -> E_meas + r_hat (E_meas kept), so `read --emeas` scores
    level'' = level - m2000 + E_meas + r_hat; "resid" holds the training-only check: the content-signature cross-fit's
    median |r - r_hat| against D1 = median |r|."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_daniel"))
    import perevent_level as pl
    J = json.load(open(a.emeas))
    L = J["processes"]
    cd = os.path.join(ROOT, "analysis", "catalog_daniel")
    meta = {"dc_" + p["folder"]: p for p in json.load(open(os.path.join(cd, "classes_default.json")))["processes"]}
    dc = json.load(open(os.path.join(cd, "data", "diagram_couplings.json")))
    rec = lambda f: [str(p["name"]) for p in __import__("yaml").safe_load(open(os.path.join(ROOT, "recipes", f + ".yaml")))["processes"]]
    tr, ho = rec("catalog_daniel_train"), [n for n in rec("catalog_daniel_heldout") if n in L]
    assert len(tr) == 1352 and all(L[n]["m2000"] is not None for n in tr), "every training process needs E_meas and m2000"
    # --kin (step 34, D652): the final state's kinematic descriptors (attempt E's kin map inputs) added to the descriptors
    feat = lambda n: np.concatenate([pl.process_features(meta[n], dc[n]), pl.kin(meta[n]) if a.kin else []])
    Xtr = np.array([feat(n) for n in tr])
    Xho = np.array([feat(n) for n in ho])
    r = np.array([L[n]["m2000"] - L[n]["E"] for n in tr])
    seeds = range(a.seeds)

    def fit(i, Xp):  # the writer's recipe: scaled inputs, standardized target, seeds averaged
        sc, m, sd = StandardScaler().fit(Xtr[i]), r[i].mean(), r[i].std()
        return np.mean([pl.mlp(k).fit(sc.transform(Xtr[i]), (r[i] - m) / sd).predict(sc.transform(Xp)) for k in seeds], 0) * sd + m

    grp = np.array([pl.content_sig(meta[n]["process"]) for n in tr])
    cf = np.zeros(len(tr))
    for i, j in GroupKFold(5).split(Xtr, r, grp):   # whole final-state signatures held out: an extrapolation, as the new
        cf[j] = fit(i, Xtr[j])
    rh = dict(zip(tr + ho, fit(np.arange(len(tr)), np.vstack([Xtr, Xho]))))
    out = dict(J, source="analysis/llm_compare/logf_process.py resid", emeas=a.emeas, processes={})
    for n, v in L.items():
        if n not in rh:
            out["processes"][n] = v; continue
        E = v["E"] + float(rh[n])
        out["processes"][n] = dict(v, E_meas=v["E"], r_hat=float(rh[n]), E=E,
                                   level_p=(v["level"] - v["m2000"] + E) if v["level"] is not None else None)
    out["resid"] = {"seeds": a.seeds, "kin": a.kin, "D1_median_abs_r_train": float(np.median(np.abs(r))),
                    "cf_median_abs_r_minus_rhat_train": float(np.median(np.abs(r - cf))),
                    "cf_r": dict(zip(tr, cf.tolist()))}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out["resid"].items() if k != "cf_r"}))


def cmd_families(a):
    """per new family (classes_default.json test_group): the median |level shift| (E [- m2000]) of a read's new 43"""
    meta = {"dc_" + p["folder"]: p for p in
            json.load(open(os.path.join(ROOT, "analysis", "catalog_daniel", "classes_default.json")))["processes"]}
    s = json.load(open(a.read))["new_abs_E_minus_m2000"]
    assert len(s) == 43, len(s)
    fams = {}
    for n, v in s.items():
        fams.setdefault(meta[n]["test_group"], []).append(v)
    out = {g: {"n": len(v), "median_abs_shift": float(np.median(v))} for g, v in sorted(fams.items())}
    out["all"] = {"n": len(s), "median_abs_shift": float(np.median(list(s.values())))}
    p = a.read.replace(".json", "_families.json")
    json.dump({"source": f"analysis/llm_compare/logf_process.py families {a.read}", "families": out}, open(p, "w"), indent=1)
    for g, v in out.items():
        print(f"{g[:40]:40s} n={v['n']:2d} median |shift| {v['median_abs_shift']:.3f}")
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emeas")
    e.add_argument("--run", required=True, help="the arm's run dir (its config.yaml)")
    e.add_argument("--shard", default="0/1")
    e.add_argument("--grid", default=None)
    e.add_argument("--seeds", type=int, default=len(SEEDS))
    e.add_argument("--n-acc", type=int, default=N_ACC)
    e.add_argument("--only", nargs="*", default=None)
    e.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--run", required=True)
    m.add_argument("--out", default=os.path.join(HERE, "data", "logf_process.json"))
    m.add_argument("shards", nargs="+")
    r = sub.add_parser("read")
    r.add_argument("--emeas", default=os.path.join(HERE, "data", "logf_process.json"))
    r.add_argument("--runs", nargs="+", required=True, help="tag=csv")
    r.add_argument("--out", default=os.path.join(HERE, "data", "step32_read.json"))
    q = sub.add_parser("resid")
    q.add_argument("--emeas", default=os.path.join(HERE, "data", "logf_process.json"))
    q.add_argument("--seeds", type=int, default=30)
    q.add_argument("--kin", action="store_true", help="add perevent_level.kin (the final state's kinematic descriptors)")
    q.add_argument("--out", default=os.path.join(HERE, "data", "logf_resid.json"))
    f = sub.add_parser("families")
    f.add_argument("read", help="a read's JSON (data/step32_read.json)")
    a = ap.parse_args()
    {"emeas": cmd_emeas, "merge": cmd_merge, "read": cmd_read, "resid": cmd_resid, "families": cmd_families}[a.cmd](a)


if __name__ == "__main__":
    main()
