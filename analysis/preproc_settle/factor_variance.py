"""What each physics factor removes from log|M|^2 on catalog_v4 (preproc_settle step 1, D626): per class, over the first
--n events of its validation pool, the spread of log|M|^2 before and after dividing out each factor known from the
process definition and the momenta alone, and over classes the spread of the class means (the level a shared
standardization has to place).

Per-event log factors F (the target is T = ln|M|^2 - ln F; momenta in GeV):
    dim     (4 - N) ln s_hat                         mass dimension (target_physics_dim_ref=shat)
    qperp   -sum_k ln q_k^2                           emission scales (physics_scales.qperp_logs, the adopted target)
    run     q ln(4 pi alpha_s(sqrt s_hat))            the running coupling's per-event part, q the table's alpha_s
                                                      power (mg5_pipeline_final.order_vector; the diagram-sidecar
                                                      correction of mixed entries is not applied: flagged `mixed`)
    asym    ln sum_t D_t                              the asymptotic factor's singular terms at unit coefficients
                                                      (wrappers._asym_terms: CS final-final dipoles, massive eikonal;
                                                      no initial-state coloured leg); events with no term keep F = 0
Per-class constants (move the class mean only):
    coup    q ln(4 pi alpha_s(M_Z)) + e ln(4 pi alpha), alpha = 1/132.507 (the sm card's G_mu value)
    avg     -ln(prod over beams of spin x colour states) - ln(prod over identical finals of n!)   (MadGraph's IDEN:
            the initial average and the identical-particle factor in |M|^2)
Reported per class: std of ln|M|^2 and of each T (within class), and the class mean of each; the summary gives the
median within-class std per N and the std over classes of the class means per N and over all classes.
    python analysis/preproc_settle/factor_variance.py [--n 5000] [--workers 32]   (a CPU job: site run --job on CC)
    python analysis/preproc_settle/factor_variance.py read                        (the committed reads)
Output: $SCRATCH/zz_preproc_settle/factor_variance.json and one FV line per class.
"""
import argparse, functools, json, math, os, sys
from multiprocessing import Pool

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from physics_scales import minkowski_dots, qperp_logs  # noqa: E402
from analysis.common.readers import find_pool  # noqa: E402

pool = functools.partial(find_pool, any_window=True)
SETS = ("train", "H1", "H2", "H2p5", "H3", "H6", "H7c", "H7E")
ALPHA = 1 / 132.507
SPIN = lambda p: 1 if abs(p) == 25 else (3 if abs(p) in (23, 24) else 2)     # beams: fermions, g, gamma: 2 states
COLOUR = lambda p: 8 if p == 21 else (3 if 1 <= abs(p) <= 6 else 1)


def avg_log(pdg):
    from collections import Counter
    beams = sum(math.log(SPIN(p) * COLOUR(p)) for p in pdg[:2])
    iden = sum(math.lgamma(c + 1) for c in Counter(pdg[2:]).values())
    return -beams - iden


def asym_log(P, pdg, cfg, physics):
    import torch
    from particle_ids import GLOBAL_PROPERTY_MATRIX as G, global_encode, species_pdgs
    from wrappers import _asym_terms
    n_ev, N, _ = P.shape
    idx = torch.as_tensor(global_encode(species_pdgs(np.asarray(pdg), physics, cfg)))
    Gt = torch.as_tensor(G)[idx]
    cas, heavy = Gt[:, 7].repeat(n_ev), (Gt[:, 2] >= 0).repeat(n_ev)
    p = torch.as_tensor(P.reshape(-1, 4))
    ptr = torch.arange(0, n_ev * N + 1, N)
    logD, on, _ = _asym_terms(p, ptr, N, cas, heavy, None)
    if not bool(on.any()):
        return None
    lse = torch.logsumexp(torch.where(on, logD, torch.full_like(logD, -torch.inf)), 1)
    return torch.where(on.any(1), lse, torch.zeros_like(lse)).numpy()   # an event with no term keeps F = 0


def one(args):
    setname, p, n = args
    import mg5_pipeline_final as mg
    from mg5_pipeline_final import compute_alphas
    name = p["name"]
    f = pool(name, p.get("sqrts"))
    if f is None:
        return setname, name, "no pool"
    x = np.asarray(np.load(f, mmap_mode="r")[:n], dtype=np.float64)
    N = (x.shape[1] - 1) // 5
    P = x[:, :4 * N].reshape(len(x), N, 4); pdg = [int(v) for v in x[0, 4 * N:5 * N]]; amp = x[:, -1]
    if np.any(amp <= 0) or not np.all(np.isfinite(amp)):
        return setname, name, "signed or non-finite"
    cfg = mg.PROCESSES.get(name) or mg.PROCESSES.get(p.get("base", name))   # a heavy-quark variant: its base
    if cfg is None:
        return setname, name, "no PROCESSES entry"
    o = mg.order_vector(cfg)
    q, e = int(o[2]), int(o[3])
    G = minkowski_dots(P)
    sh = np.abs(G[:, 0, 0] + G[:, 1, 1] + 2 * G[:, 0, 1])
    lm = np.log(amp)
    F = {"dim": (4 - N) * np.log(sh), "qperp": -qperp_logs(P),
         "run": q * (np.log(4 * np.pi * compute_alphas(np.sqrt(sh))) - np.log(4 * np.pi * 0.118))}
    try:
        a = asym_log(P, pdg, cfg, p.get("physics"))
    except Exception as err:   # a species the table lacks: reported, the other factors stand
        a, F["asym_error"] = None, str(err)[:120]
    if a is not None:
        F["asym"] = a
    err = F.pop("asym_error", None)
    c = {"coup": q * math.log(4 * np.pi * 0.118) + e * math.log(4 * np.pi * ALPHA), "avg": avg_log(pdg)}
    T = {"raw": lm, **{k: lm - v for k, v in F.items()},
         "qperp_run": lm - F["qperp"] - F["run"]}
    if "asym" in F:
        T["qperp_run_asym"] = T["qperp_run"] - F["asym"]
    r = {"N": N, "pdg": pdg, "n": len(lm), "q": q, "e": e, "mixed": bool(o[2] + o[3] > N - 2), "const": c,
         "std": {k: float(v.std()) for k, v in T.items()}, "mean": {k: float(v.mean()) for k, v in T.items()},
         "asym_share_on": float(np.mean(F["asym"] != 0)) if "asym" in F else 0.0}
    if err:
        r["asym_error"] = err
    return setname, name, r


def summary(res):
    out = {}
    for s, d in res.items():
        if s == "skipped":
            continue
        byN = {}
        for r in d.values():
            byN.setdefault(r["N"], []).append(r)
        out[s] = {}
        for N, rs in sorted(byN.items()):
            ks = sorted(set.intersection(*[set(r["std"]) for r in rs]))
            ca = np.array([r["const"]["coup"] + r["const"]["avg"] for r in rs])
            cc = np.array([r["const"]["coup"] for r in rs])
            m = lambda k: np.array([r["mean"][k] for r in rs])
            out[s][N] = {"classes": len(rs),
                         "within_median_std": {k: float(np.median([r["std"][k] for r in rs])) for k in ks},
                         "between_std": {k: float(m(k).std()) for k in ks},
                         "between_std_minus_coup": {k: float((m(k) - cc).std()) for k in ks},
                         "between_std_minus_coup_avg": {k: float((m(k) - ca).std()) for k in ks},
                         "mixed": int(sum(r["mixed"] for r in rs)),
                         "with_asym_terms": int(sum("asym" in r["std"] for r in rs))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    jobs = [("train", p, a.n) for p in yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_base_train.yaml")))
            ["processes"] if "_nlo" not in p["name"] and "_loop" not in p["name"]]
    for ax in SETS[1:]:
        for p in yaml.safe_load(open(os.path.join(ROOT, "recipes", f"catalog_v4_heldout_{ax}.yaml")))["processes"]:
            jobs.append((ax, p, a.n))
    res, skipped = {}, []
    with Pool(a.workers) as pl:
        for s, n, r in pl.imap_unordered(one, jobs, chunksize=1):
            if isinstance(r, str):
                skipped.append((s, n, r)); continue
            res.setdefault(s, {})[n] = r
            print("FV", s, n, r["N"], json.dumps({k: round(v, 3) for k, v in r["std"].items()}), flush=True)
    res["skipped"] = skipped
    res["summary"] = summary({k: v for k, v in res.items()})
    od = os.path.join(os.environ.get("SCRATCH", "/tmp"), "zz_preproc_settle"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, "factor_variance.json"), "w"))
    print("SKIPPED", len(skipped), skipped[:20])
    print("SUMMARY " + json.dumps(res["summary"]))


def read():
    """The committed reads (data/factor_variance_summary.json, data/factor_variance_lines.txt.gz, the job's SUMMARY and
    FV lines): per set and N the median within-class std of each target, the std of the class means before and after
    the constants, and the same medians over the classes that have asymptotic-factor terms."""
    import gzip
    d = json.load(open(os.path.join(HERE, "data", "factor_variance_summary.json")))
    rows = [l.split(" ", 4) for l in gzip.open(os.path.join(HERE, "data", "factor_variance_lines.txt.gz"), "rt")]
    ks = ("raw", "dim", "qperp", "qperp_run", "asym", "qperp_run_asym")
    f = lambda x: " ".join(f"{k}={x[k]:.2f}" for k in ks if k in x)
    for s, byN in d.items():
        for N, r in byN.items():
            print(f"{s} N={N} classes={r['classes']} (mixed {r['mixed']}, with asym terms {r['with_asym_terms']})")
            print("  within-class std, median:", f(r["within_median_std"]))
            print("  std of class means:", f(r["between_std"]))
            print("  ... minus couplings:", f(r["between_std_minus_coup"]))
            print("  ... minus couplings and IDEN:", f(r["between_std_minus_coup_avg"]))
            a = [json.loads(x[4]) for x in rows if x[1] == s and x[3] == N and '"asym"' in x[4]]
            if a:
                print(f"  classes with asym terms ({len(a)}), within-class std median:",
                      f({k: float(np.median([v[k] for v in a])) for k in ks}))


if __name__ == "__main__":
    read() if sys.argv[1:] == ["read"] else main()
