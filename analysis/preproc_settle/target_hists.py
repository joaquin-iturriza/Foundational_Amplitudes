"""How each preprocessing of the preproc_settle test changes the target (Joaquin 2026-11-30), in the layout of
fig:emission_target_hists (analysis/transfer/emission_target_hists.py): per test dataset, the distribution of every
target (value minus its median) and its median against two kinematic variables; and per target, true against
predicted distributions of ln|M|^2 and of |M|^2-weighted kinematic variables on the KIT and Z+4g test sets.

Targets, per event (experiment._physics_logF, _antenna_log; wrappers._asym_terms; a per-process constant drops out
of value minus median, so the IDEN constants (A5a) and the coupling constants never show):
    plain      ln|M|^2                                                    A0; the stored target of A3
    emis       ln|M|^2 + sum_k ln q_k^2 - q ln(4 pi alpha_s)              A1; A5a; A4/A6's regular target
    suprio     ln|M|^2 + (N-4) ln s_hat - q ln(4 pi alpha_s) - ln(N_c^(1+n_g) R)   A2 (every process: R = 1 without a coloured particle)
    hybrid     ln|M|^2 + (N-4) ln s_hat - q ln(4 pi alpha_s)              A7's regular target (+ its constant c_p)
    bw         emis + ln(((s_hat - M_Z^2)^2 + M_Z^2 G_Z^2)/M_Z^4)         A5b, on e+e- -> b b~ g only (its s-channel Z)
    dipole     ln|M|^2 - ln sum_t D_t (unit coefficients; events without a term keep ln|M|^2)
                                                                          what A3, A4, A6, A7 fit in the limits
    vob        ln V - ln B (one loop over its Born)                       A5c, A6 on loops
Datasets: KIT e+e- -> u u~ g, u u~ g g and e+e- -> t t~ one-loop (bulk_test), Z+ng n=1..4 (Zenodo test split; the
initial-state dipoles on, model.input_asym_initial as the Z+ng runs), catalog_v4 v4_epem_bbxg and v4_epem_bbxgz
(validation pools). True against predicted: the 1e5 KIT runs of kit_parents_runs_cc.json and the Z+4g fine-tunes
from the n<=3 parents at D_ft 1e4 (zng_ft_benchmark_r3.json), each run's kit_benchmark/predictions.h5.
    python analysis/preproc_settle/target_hists.py collect|collect-tp   # CC CPU jobs (call again to read) -> data/target_hists.npz, _truepred.json
    python analysis/preproc_settle/target_hists.py plot|plot-tp         # -> figs/target_<dataset>, figs/truepred_<dataset>
    (collect and plot take dataset keys to do only those, merged into the existing npz / summary)
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
NPZ = os.path.join(HERE, "data", "target_hists.npz")
NEV = 20000
# dataset: (kind, source, label)
DS = {"ee_uug": ("kit", "kit_ee_uug__me2", r"$e^+e^-\to u\bar ug$"),
      "ee_uugg": ("kit", "kit_ee_uugg__me2", r"$e^+e^-\to u\bar ugg$"),
      "zg": ("kit", "kit_uq_zg__me2", r"$q\bar q\to Zg$"),
      "zgg": ("kit", "kit_uq_zgg__me2", r"$q\bar q\to Zgg$"),
      "zggg": ("kit", "kit_uq_zggg__me2", r"$q\bar q\to Zggg$"),
      "zgggg": ("kit", "kit_uq_zgggg__me2", r"$q\bar q\to Zgggg$"),
      "ee_tt_loop": ("kit", "kit_ee_tt__virt_finite", r"$e^+e^-\to t\bar t$, one loop"),
      "v4_epem_bbxg": ("pool", "v4_epem_bbxg", r"$e^+e^-\to b\bar bg$"),
      "v4_epem_bbxgz": ("pool", "v4_epem_bbxgz", r"$e^+e^-\to b\bar bgZ$"),
      # colourless classes (Joaquin 2026-11-30, "without any coloured leg ... we should check in those cases too"):
      # Suprio's R = 1 there, so his target is the s_hat-units one; no dipole term
      "v4_epem_wpwm": ("pool", "v4_epem_wpwm", r"$e^+e^-\to W^+W^-$"),
      "v4_epem_zz": ("pool", "v4_epem_zz", r"$e^+e^-\to ZZ$"),
      "v4_epem_amupmum": ("pool", "v4_epem_amupmum", r"$e^+e^-\to\mu^+\mu^-\gamma$"),
      "v4_epem_wpwmzz": ("pool", "v4_epem_wpwmzz", r"$e^+e^-\to W^+W^-ZZ$"),
      # one process with a Maitre term per learned_power.classify category (Joaquin 2026-11-30, the merged target:
      # Maitre's model on |M|^2/R); "covered" is KIT's u u~ g above
      "v4_epem_ghttx__mt300": ("pool", "v4_epem_ghttx__mt300", r"$e^+e^-\to t\bar tgH$, $m_t=300$ GeV"),
      "v4_bg_bgg": ("pool", "v4_bg_bgg", r"$bg\to bgg$"),
      "v4_bbx_ccxg": ("pool", "v4_bbx_ccxg", r"$b\bar b\to c\bar cg$"),
      "v4_gg_ggg": ("pool", "v4_gg_ggg", r"$gg\to ggg$")}
TP = {"ee_uug": ("ee_uug_me2", "ee_uug"), "ee_uugg": ("ee_uugg_me2", "ee_uugg"), "zgggg": None}

REMOTE_TGT = r'''
import base64, io, json, os, sys, types
import numpy as np, torch
sys.path.insert(0, os.getcwd())
import mg5_pipeline_final as mg
from mg5_pipeline_final import compute_alphas
from physics_scales import minkowski_dots, qperp_logs
from particle_ids import GLOBAL_PROPERTY_MATRIX as G, global_encode, species_pdgs
from wrappers import _asym_terms
from experiment import AmplitudeExperiment
from omegaconf import OmegaConf
from analysis.common.readers import find_pool
import tools.kit_hardps as kh
NEV = int(sys.argv[1]); spec = json.loads(base64.b64decode(sys.argv[2]))
MZ, GZ = 91.1876, 2.4414
out = {}
for key, (kind, src) in spec.items():
    born = None
    if kind == "kit":
        rows = kh.role_rows(src, "test", NEV)
        stem, target, _ = kh.parse(src)
        meta = kh.metadata(stem)
        nl, q, e, a_s = kh.target_info(meta, target)
        alphas = np.full(len(rows), a_s)
        if nl:
            born = kh.role_rows(src.replace("__" + target, "__born"), "test", NEV)[:, -1]   # a constant factor drops out
        pc = kh.catalog_entry(src); name = src
    else:
        f = find_pool(src, role="val", any_window=True)
        if f is None:
            print("TGTH_MISSING", src); continue
        rows = np.asarray(np.load(f, mmap_mode="r")[:NEV], dtype=np.float64)
        pc = mg.PROCESSES.get(src) or mg.PROCESSES[src.split("__")[0]]; o = mg.order_vector(pc); nl, q = int(o[0]), int(o[2]); name = src
        af = f[:-4] + ".alphas.npy"
        alphas = np.asarray(np.load(af, mmap_mode="r")[:NEV], dtype=np.float64) if os.path.exists(af) else None
        bp = f[:-4] + ".born.npy"   # a one-loop pool's Born sidecar (tools/nlo_virtual_pipeline.born_path)
        if nl and os.path.exists(bp):
            born = np.asarray(np.load(bp, mmap_mode="r")[:NEV], dtype=np.float64)
    N = (rows.shape[1] - 1) // 5
    P = rows[:, :4 * N].reshape(-1, N, 4); pdg = [int(v) for v in rows[0, 4 * N:5 * N]]; amp = rows[:, -1]
    Gm = minkowski_dots(P); sh = np.abs(Gm[:, 0, 0] + Gm[:, 1, 1] + 2 * Gm[:, 0, 1])
    if alphas is None:
        alphas = compute_alphas(np.sqrt(sh))
    iu = np.triu_indices(N, 1)
    y = 2 * np.abs(Gm[:, iu[0], iu[1]]) / sh[:, None]
    ymin = np.where((iu[0] == 0) & (iu[1] == 1), np.inf, y).min(1)
    r = {"lnM2": np.log(np.abs(amp)), "Lq": qperp_logs(P), "lnshat": np.log(sh), "ymin": ymin,
         "lord": q * np.log(4 * np.pi * alphas), "N": np.array(N), "neg": np.array(int((amp <= 0).sum()))}
    if born is not None:
        r["lnB"] = np.log(np.abs(born))
    # the dipole factor at unit coefficients: wrappers._asym_terms as the model calls it
    idx = torch.as_tensor(global_encode(species_pdgs(np.asarray(pdg), None, pc)))
    Gt = torch.as_tensor(G)[idx]
    n_ev = len(amp)
    cas, heavy = Gt[:, 7].repeat(n_ev), (Gt[:, 2] >= 0).repeat(n_ev)
    ptr = torch.arange(0, n_ev * N + 1, N)
    loops = torch.full((n_ev,), float(nl), dtype=torch.float64)
    init = src.startswith("kit_uq_")
    logD, on, _ = _asym_terms(torch.as_tensor(P.reshape(-1, 4)), ptr, N, cas, heavy, loops, None, init)
    lse = torch.logsumexp(torch.where(on, logD, torch.full_like(logD, -torch.inf)), 1)
    r["logD"] = torch.where(on.any(1), lse, torch.zeros_like(lse)).numpy()
    r["on"] = on.any(1).numpy()
    # sum over coloured pairs of ln y_ij and ln^2 y_ij: the one-loop I-operator's log structure (loop_k_check.py)
    col = np.asarray(Gt[:N, 7]) > 0
    cp = np.array([col[i] and col[j] for i, j in zip(*iu)])
    ly = np.log(np.clip(y[:, cp], 1e-300, None)) if cp.any() else np.zeros((n_ev, 1))
    r["L1"], r["L2"] = ly.sum(1), (ly ** 2).sum(1)
    me = types.SimpleNamespace(cfg=OmegaConf.create({"data": {"target_physics_antenna": True}}),
                               _slot_pdgs_by_name={name: pdg})
    r["lant"] = AmplitudeExperiment._antenna_log(me, name, P)   # Suprio's R on every process (R = 1 without colour)
    if src == "v4_epem_bbxg":
        r["lbw"] = np.log(((sh - MZ ** 2) ** 2 + MZ ** 2 * GZ ** 2) / MZ ** 4)
    if src == "kit_ee_tt__virt_finite":
        t, tb = P[:, 2], P[:, 3]
        r["beta"] = np.sqrt(np.clip(1 - 4 * (t[:, 0] ** 2 - (t[:, 1:] ** 2).sum(1)) / sh, 0, None))
        r["cost"] = t[:, 3] / np.linalg.norm(t[:, 1:], axis=1)
    if N >= 5 and src.startswith("kit_ee_uug"):
        r["xsoft"] = 2 * P[:, 4:, 0].min(1) / np.sqrt(sh)
    b = io.BytesIO()
    np.savez_compressed(b, **{k: (np.asarray(v, dtype=np.float32) if np.ndim(v) else v) for k, v in r.items()})
    out[key] = base64.b64encode(b.getvalue()).decode()
print("TGTH " + json.dumps(out))
'''

REMOTE_TP = r'''
import base64, io, json, os, sys
import numpy as np, h5py
sys.path.insert(0, os.getcwd())
spec = json.loads(base64.b64decode(sys.argv[1]))
NB = 60
def dot(a, b): return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
out = {}
for key, (h5, runs) in spec.items():
    with h5py.File(os.path.join(os.environ["DATA_DIR"], h5), "r") as f:
        g = f["bulk_test/bulk"]; p = g["momenta"][:].astype(np.float64); t = np.log(10.0) * g["log10_me2"][:]
    P = p[:, 0] + p[:, 1]; s = dot(P, P)
    fin = p[:, 2:]
    if "uq_" in h5:   # the beams are the quarks: final-final pairs and each final gluon with each beam
        N = p.shape[1]
        ys = [2 * np.abs(dot(p[:, i], p[:, j])) / s for i in range(N) for j in range(i + 1, N) if not (i == 0 and j == 1)]
        V = {"lymin": np.log10(np.min(ys, 0)), "sqrts": np.sqrt(s)}
    else:
        n = fin.shape[1]
        ys = [2 * dot(fin[:, i], fin[:, j]) / s for i in range(n) for j in range(i + 1, n)]
        V = {"lymin": np.log10(np.min(ys, 0)), "xsoft": 2 * fin[:, 2:, 0].min(1) / np.sqrt(s)}
    preds = {}
    for arm, d in runs.items():
        fp = os.path.join(d, "kit_benchmark", "predictions.h5")
        if os.path.exists(fp):
            with h5py.File(fp, "r") as f:
                preds[arm] = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:].astype(np.float64)
            assert len(preds[arm]) == len(t), (d, len(preds[arm]), len(t))
    lo = min([t.min()] + [q.min() for q in preds.values()]); hi = max([t.max()] + [q.max() for q in preds.values()])
    e = np.linspace(lo, hi, NB + 1)
    o = {"n": len(t), "missing": [a for a in runs if a not in preds], "lnM2": {"edges": e.tolist(),
         "truth": np.histogram(t, e)[0].tolist(), **{a: np.histogram(q, e)[0].tolist() for a, q in preds.items()}},
         "lnmed": {a: float(np.median(np.abs(q - t))) for a, q in preds.items()}}
    w = np.exp(t - t.max())   # |M|^2 weights, one common scale for truth and every prediction
    for v, x in V.items():
        ev = np.linspace(x.min(), x.max(), NB + 1)
        o[v] = {"edges": ev.tolist(), "truth": np.histogram(x, ev, weights=w)[0].tolist(),
                **{a: np.histogram(x, ev, weights=np.exp(q - t.max()))[0].tolist() for a, q in preds.items()}}
    out[key] = o
print("TPH " + json.dumps(out))
'''


def tp_spec():
    """{dataset: (h5 under DATA_DIR, {arm: run dir})}: the KIT 1e5 runs and the Z+4g fine-tunes at D_ft 1e4."""
    k = json.load(open(os.path.join(HERE, "data", "kit_parents_runs_cc.json")))
    cc = ""   # run dirs are project-relative; the remote script runs from the project dir
    spec = {}
    for key, (proc, stem) in [(a, b) for a, b in TP.items() if b]:
        spec[key] = ("kit_hardps/hardps_benchmark/data/full/%s.h5" % stem,
                     {a.split()[0]: cc + d[0] for a, d in k[proc].items() if a.endswith(" n100000")})
    z = json.load(open(os.path.join(HERE, "data", "zng_ft_benchmark_r3.json")))["runs"]
    spec["zgggg"] = ("zng_uq/uq_zgggg.h5", {r["arm"].split("_")[1]: r["run"] for k_, r in z.items()
                                           if k_.startswith("pre zngft3_") and "_d10000" in k_})
    return spec


def collect(only=()):
    """only: the datasets to (re)compute, merged into the existing npz (default: all)."""
    from analysis.common.readers import site_python
    s = base64.b64encode(json.dumps({k: (v[0], v[1]) for k, v in DS.items() if not only or k in only}).encode()).decode()
    got = site_python(REMOTE_TGT, [str(NEV), s], "TGTH", timeout=1800)
    have = dict(np.load(NPZ)) if only and os.path.exists(NPZ) else {}
    for k, b in got.items():
        z = np.load(io.BytesIO(base64.b64decode(b)))
        have.update({f"{k}/{x}": z[x] for x in z.files})
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, **have)
    print("->", NPZ)


def collect_tp():
    from analysis.common.readers import site_python
    s = base64.b64encode(json.dumps(tp_spec()).encode()).decode()
    tp = site_python(REMOTE_TP, [s], "TPH", timeout=1800)
    json.dump(tp, open(NPZ[:-4] + "_truepred.json", "w"))
    print("->", NPZ[:-4] + "_truepred.json")


def maitre_spec():
    """{dataset: (KIT/uq dataset name, A3 run dir)}: the trained Maitre model (preproc_settle arm A3, stored target
    plain ln|M|^2, learned per-term coefficients c_t) on each dataset that has one trained on that process alone; the
    same runs the true-against-predicted figures read (KIT 1e5 parents, Z+ng D_ft 1e4 fine-tunes, Z+g its n<=1
    parent, t tbar one loop its D_ft 1e4 fine-tune). The catalog_v4 pools have none (no single-process A3 run)."""
    k = json.load(open(os.path.join(HERE, "data", "kit_parents_runs_cc.json")))
    z = json.load(open(os.path.join(HERE, "data", "zng_ft_benchmark_r3.json")))["runs"]
    t = json.load(open(os.path.join(HERE, "data", "ttloop_runs.json")))["ee_tt_virt_finite"]
    rel = lambda d: d.split("Foundational_Amplitudes/", 1)[-1]   # noqa: E731  project-relative (the job's cwd)
    return {"ee_uug": (DS["ee_uug"][1], k["ee_uug_me2"]["A3 n100000"][0]),
            "ee_uugg": (DS["ee_uugg"][1], k["ee_uugg_me2"]["A3 n100000"][0]),
            "zg": (DS["zg"][1], rel(z["pre zng1_A3_r2|1"]["run"])),
            "zgg": (DS["zgg"][1], rel(z["pre zngft1_A3_d10000_r2|2"]["run"])),
            "zggg": (DS["zggg"][1], rel(z["pre zngft2_A3_d10000_r2|3"]["run"])),
            "zgggg": (DS["zgggg"][1], rel(z["pre zngft3_A3_d10000_r2|4"]["run"])),
            "ee_tt_loop": (DS["ee_tt_loop"][1], t["ft A3 d10000"][0])}


def _learned_lnA(alpha, ptr, n, logD, on, members, sd):
    """(B,) ln sum_t exp(c_t) D_t of wrappers._asym_mu (its own c_t = sd * mean over the term's legs of the bounded
    per-particle readout), in the model's target units (ln|M|^2 minus the run's mean, a constant per process)."""
    import torch
    import wrappers
    B_ = wrappers._ASYM_BOUND
    cnt = ptr[1:] - ptr[:-1]
    ar = torch.arange(n, device=ptr.device)
    valid = (ar[None, :] < cnt[:, None]).to(torch.float64)
    al = (B_ * torch.tanh(alpha.to(torch.float64) / B_))[(ptr[:-1, None] + ar[None, :]).clamp(max=alpha.shape[0] - 1)]
    al = torch.cat([al * valid, torch.zeros_like(al[:, :1])], 1)
    mem = torch.where(members < 0, torch.full_like(members, n), members)
    cbar = al[:, mem].sum(-1) / (members >= 0).sum(-1).to(torch.float64)
    terms = torch.where(on, sd.to(torch.float64) * cbar + logD, torch.full_like(logD, -torch.inf))
    return torch.logsumexp(terms, 1)


def maitre_remote(s):
    """On CC (scripts/job_target_hists_cpu.sh): per dataset of `s` (base64 JSON of maitre_spec()), the A3 model
    rebuilt on the same NEV test events as collect and its ln sum_t exp(c_t) D_t per event, in collect's event order."""
    import torch
    import wrappers
    import tools.kit_hardps as kh
    from tools.rebuild_run import rebuild
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    # CPU: the 16384 eval batch is OOM-killed (E14077). The A3 runs are diagram networks trained before runs recorded
    # their Laplacian basis: read them in the CC V100 table (config/model/lloca.yaml); the rebuilt predictions are checked
    # against the run's own kit_benchmark predictions (pred_check), which a different basis would move
    # both tables of config/model/lloca.yaml: Z+1g, Z+2g, u u~ g and t tbar trained on graphs only the first holds
    os.environ["REBUILD_SET"] = ("evaluation.batchsize=1024,model.lap_pe_legacy_parent=true,model.lap_pe_tables=["
                                 + os.path.expandvars("$PROJECT_DIR/evaluate_daniels_catalog/model/lap_pe.json,"
                                                      "$DATA_DIR/lap_pe/catalog_v4_v100.npz") + "]")
    orig, cap = wrappers._asym_mu, []

    def hook(mu_raw, alpha, ptr, n, logD, on, members, sd, out=None, logF=None):
        assert logF is None, "an emission-target Maitre run: its terms carry F"
        cap.append(_learned_lnA(alpha, ptr, n, logD, on, members, sd).cpu())   # a GPU node runs the model on cuda
        return orig(mu_raw, alpha, ptr, n, logD, on, members, sd, out, logF)
    wrappers._asym_mu = hook
    res = {}
    for key, (src, run) in json.loads(base64.b64decode(s)).items():
        try:
            res[key] = _maitre_one(src, run, cap, kh, rebuild, torch)
            print(key, "done", flush=True)
        except Exception as e:   # one run that cannot be rebuilt leaves the others' reads, and is recorded
            res[key] = {"run": run, "fail": repr(e)[:400]}
            print("MAITRE_FAIL", key, res[key]["fail"], flush=True)
    print("MAITRE " + json.dumps(res))
    if any("fail" in d for d in res.values()):
        sys.exit(1)


def _maitre_one(src, run, cap, kh, rebuild, torch):
    """One A3 run's ln sum_t exp(c_t) D_t on the NEV test events of `src` (maitre_remote)."""
    import shutil, tempfile
    rows = kh.role_rows(src, "test", NEV)
    stem, target, _ = kh.parse(src)
    a_s = kh.target_info(kh.metadata(stem), target)[3]
    tmp = tempfile.mkdtemp(prefix="zz_probe_maitre_", dir=os.environ["SCRATCH"])
    try:
        out = _maitre_read_pool(src, run, cap, rows, a_s, tmp, rebuild, torch)
        return out
    finally:
        shutil.rmtree(tmp, True)


def _maitre_read_pool(src, run, cap, rows, a_s, tmp, rebuild, torch):
    pool = os.path.join(tmp, "pool.npy")
    np.save(pool, rows)
    np.save(pool[:-4] + ".alphas.npy", np.full(len(rows), a_s))
    exp, loader = rebuild(run, "test", pool, len(rows), event_frame=True)
    assert exp.cfg.model.get("input_asym_factor", False), f"{run}: not a Maitre (input_asym_factor) run"
    cap.clear()
    with torch.no_grad():
        pred, truth, _ = exp._collect_predictions(loader)
    lnA = torch.cat(cap).numpy()
    perm = np.asarray(exp._role_perm["test"])[:len(lnA)]
    v = np.full(len(rows), np.nan)
    v[perm] = lnA
    assert np.isfinite(v).all(), f"{run}: an event without a learned factor"
    res = np.full(len(rows), np.nan)
    res[perm] = (np.asarray(pred, np.float64).reshape(-1) - np.asarray(truth, np.float64).reshape(-1))[:len(perm)] \
        * float(exp.prepd_std[0])
    chk = _pred_check(src, run, res)
    print(run, "pred_check", json.dumps(chk), flush=True)
    return {"run": run, "check": chk, "lnA": base64.b64encode(v.astype(np.float32).tobytes()).decode()}


def _pred_check(src, run, res):
    """The rebuilt model's ln(pred/true) per event against the run's own kit_benchmark/predictions.h5 on the same
    first NEV bulk_test events: median and max |difference| (nats), None when the run has no stored predictions."""
    import h5py
    import tools.kit_hardps as kh
    fp = os.path.join(run, "kit_benchmark", "predictions.h5")
    if not os.path.exists(fp):
        return None
    stem, target, _ = kh.parse(src)
    ln = kh.log10_name(stem, target)
    with h5py.File(fp, "r") as f, h5py.File(kh.h5_path(stem), "r") as t:
        stored = np.log(10.0) * (f[f"bulk_test/bulk/{ln}"][:len(res)] - t[f"bulk_test/bulk/{ln}"][:len(res)])
    d = np.abs(res - stored)
    return {"med_abs_diff": float(np.median(d)), "max_abs_diff": float(d.max()),
            "med_abs_res": float(np.median(np.abs(stored)))}


def maitre_read(log):
    """The MAITRE line of the job's log (site logs <run> -n 100000 > file) into the npz as <dataset>/lnA3."""
    line = next(l for l in open(log) if l.startswith("MAITRE "))
    have = dict(np.load(NPZ))
    for k, d in json.loads(line.split(" ", 1)[1]).items():
        have[f"{k}/A3run"] = np.array(d["run"])
        if "fail" in d:
            have[f"{k}/A3fail"] = np.array(d["fail"])
            have.pop(f"{k}/lnA3", None)
        else:
            have[f"{k}/lnA3"] = np.frombuffer(base64.b64decode(d["lnA"]), dtype=np.float32)
            have[f"{k}/A3check"] = np.array(json.dumps(d.get("check")))
            have.pop(f"{k}/A3fail", None)
    np.savez_compressed(NPZ, **have)
    print("->", NPZ, sorted(k for k in have if k.endswith("/lnA3")))


def targets(z, k):
    """{name: per-event target} of dataset k (module docstring)."""
    g = lambda x: z[f"{k}/{x}"].astype(np.float64)   # noqa: E731
    lm, N = g("lnM2"), int(z[f"{k}/N"])
    T = {"plain": lm}
    if f"{k}/lnB" not in z.files:
        T["emis"] = lm + g("Lq") - g("lord")
        if f"{k}/lant" in z.files:
            T["suprio"] = lm + (N - 4) * g("lnshat") - g("lord") - g("lant")
        T["hybrid"] = lm + (N - 4) * g("lnshat") - g("lord")
        if f"{k}/lbw" in z.files:
            T["bw"] = T["emis"] + g("lbw")
    else:
        T["vob"] = lm - g("lnB")
    if f"{k}/lnA3" in z.files:   # the trained Maitre model's remainder, its own learned c_t (maitre_spec)
        T["dipole"] = lm - g("lnA3")
    return T


NAMES = {"plain": "no preprocessing",
         "emis": "eikonal and couplings\nremoved",
         "suprio": "$R$ as in eq. 3",
         "hybrid": "mass dimension removed",
         "bw": "eikonal and $Z$ propagator\nremoved",
         "dipole": "Maitre",
         "vob": "$V/B$"}


LS = {"hybrid": {"linestyle": "--"}}   # dashed: at fixed s_hat (KIT, t tbar) it lies on ln|M|^2


def _band(ax, x, v, nb, **st):
    """Median of v in nb equal-count bins of x (the 16-84% spread is the histogram panel's)."""
    e = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
    k = np.clip(np.digitize(x, e[1:-1]), 0, len(e) - 2)
    c = np.array([np.median(x[k == i]) for i in range(len(e) - 1)])
    m = np.array([np.median(v[k == i]) for i in range(len(e) - 1)])
    ax.plot(c, m, marker="o", **st)
    return m


def _lab(n, split):
    """Legend entry: exactly the names of the versions Joaquin was sent (target_<dataset>_v1: NAMES; he asked for no
    label change, 2026-12-03)."""
    return NAMES[n].replace("\n", " ") if split else NAMES[n]   # the full figure keeps v1's line breaks


def plot(only=(), split=False, row=False):
    """only: the datasets to draw (default: all); the summary keeps the others' entries. split: the three panels as
    standalone figures figs/target_<dataset>_{hist,ymin,shat}, each with its own legend (for the draft)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    if row:   # canvas <= 585pt (the draft's paper_target, centred and included at 0.85, starts 3.5pt from the page edge)
        ps.PLOT_W_IN = 2.1; ps.PLOT_H_IN = ps.PLOT_W_IN / ps.PANEL_ASPECT
    z = np.load(NPZ)
    maitre = set(maitre_spec())
    col = {"plain": ps.C.blue, "emis": ps.C.vermillion, "suprio": ps.C.green, "hybrid": ps.C.orange,
           "bw": ps.C.purple, "dipole": ps.C.sky, "vob": ps.C.yellow}
    sf = os.path.join(HERE, "data", "target_hists_summary.json")
    summ = json.load(open(sf)) if only and os.path.exists(sf) else {}
    for k, (_, _, lab) in DS.items():
        if (only and k not in only) or f"{k}/lnM2" not in z.files:
            continue
        T = targets(z, k)
        if k in maitre and "dipole" not in T:
            print(f"  !! target_{k}: no learned Maitre curve ({str(z[f'{k}/A3fail']) if f'{k}/A3fail' in z.files else 'not read yet: maitre-remote, maitre-read'})")
        v = {n: x - np.median(x) for n, x in T.items()}
        if k == "ee_tt_loop":
            X = [(z[f"{k}/beta"].astype(float), r"$\beta_t$ ($t\bar t$ frame)"),
                 (z[f"{k}/cost"].astype(float), r"$\cos\theta_t$ to the beam")]
        elif k.startswith("ee_uug"):
            X = [(np.log10(z[f"{k}/ymin"].astype(float)), r"$\log_{10}y_{\min}$," "\n" r"$y_{\min}=\min_{i<j}2p_i\cdot p_j/\hat s$"),
                 (z[f"{k}/xsoft"].astype(float), r"softest gluon $x=2E_g/\sqrt{\hat s}$")]
        else:
            X = [(np.log10(z[f"{k}/ymin"].astype(float)), r"$\log_{10}y_{\min}$," "\n" r"$y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$"),
                 (0.5 * z[f"{k}/lnshat"].astype(float), r"$\ln\sqrt{\hat s}$," "\n" r"$\sqrt{\hat s}$ in GeV")]
        if split:   # Joaquin 2026-12-03: the panels as different figures, each one whole (own legend, ps.save)
            figs = ps.panels(3, width="half")
            axs = [a for _, a in figs]
        else:
            fig, axs = ps.figure(3, 1, figsize=(10.5, 3.0)) if row else ps.figure(1, 3)
            axs = np.ravel(axs)
        lo, hi = min(x.min() for x in v.values()), max(x.max() for x in v.values())
        e = np.linspace(lo, hi, 61)
        for n, x in v.items():
            axs[0].stairs(np.histogram(x, e)[0], e, color=col[n], **LS.get(n, {}), **({"label": _lab(n, split)} if split else {}))
        axs[0].set_yscale("log"); axs[0].set_ylabel("events")
        if row:   # headroom: the legend (upper left) clears the histogram peaks
            axs[0].set_ylim(axs[0].get_ylim()[0], 1e8)
        if row:   # an off-axes tick label (e.g. 20) widens the panel's right decoration and the gap after it
            a0, b0 = axs[0].get_xlim(); axs[0].set_xticks([t for t in axs[0].get_xticks() if a0 <= t <= b0]); axs[0].set_xlim(a0, b0)
        axs[0].set_xlabel(r"$T-\mathrm{med}\,T$" if row else r"$T-\mathrm{med}\,T$, $T=\ln(|\mathcal{M}|^2/F)$")   # v1's labels
        for i, (xv, xl) in enumerate(X, 1):
            ms = [_band(axs[i], xv, x, 12, color=col[n], **LS.get(n, {}), **({"label": _lab(n, split)} if split or i == 2 else {}))
                  for n, x in v.items()]
            lo_, hi_ = min(m.min() for m in ms), max(m.max() for m in ms)
            axs[i].set_ylim(lo_ - 0.05 * (hi_ - lo_ + 1e-9), hi_ + (2.6 if i == 2 and not split and not row else 0.05) * (hi_ - lo_ + 1e-9))   # headroom: the legend (two lines per entry) sits clear of the curves
            axs[i].set_xlabel(xl.split("\n")[0].rstrip(",") if split or row else xl); axs[i].set_ylabel(r"$\mathrm{med}_{\rm bin}(T-\mathrm{med}\,T)$")
            axs[i].margins(x=0.06)
            a, b = axs[i].get_xlim()   # ticks off the panel's edges: an edge tick's label would leave the canvas
            axs[i].set_xticks([t for t in axs[i].get_xticks() if a + 0.05 * (b - a) < t < b - 0.05 * (b - a)])
            axs[i].set_xlim(a, b)
        if split:   # the draft text's numbers, from the plotted values
            json.dump({n: {"half_width_16_84": float(np.subtract(*np.quantile(x, [0.84, 0.16])) / 2),
                           "min": float(x.min()), "max": float(x.max()),
                           "bin_median_range": [float(np.ptp([l_.get_ydata() for l_ in a_.get_lines()][j]))
                                                for a_ in axs[1:]],
                           "bin_medians": [[float(y) for y in a_.get_lines()[j].get_ydata()] for a_ in axs[1:]]}
                       for j, (n, x) in enumerate(v.items())},
                      open(os.path.join(HERE, "data", f"target_split_{k}.json"), "w"), indent=1)
            for f_, a_ in figs:
                ps.process_label(a_, lab, loc="upper left")
            ps.legend_strip(axs[0], os.path.join(HERE, "figs", f"target_{k}_legend"), width=2 * figs[0][0].get_figwidth())
            ps.save_panels(figs, os.path.join(HERE, "figs", f"target_{k}"))
            plt.close("all")
            continue   # the summary is the full figure's (written below only without split)
        if row:   # a top tick on the frame edge has its label cut by the canvas: keep ticks off the top 8% of every y range
            for a_ in axs[1:]:
                lo_, hi_ = a_.get_ylim(); a_.set_yticks([t for t in a_.get_yticks() if lo_ <= t <= hi_ - 0.08 * (hi_ - lo_)]); a_.set_ylim(lo_, hi_)
        ps.process_label(axs[1 if row else 0], lab)   # row: the histogram's corner holds the legend
        if row:   # the histogram's empty upper-left area, so no panel's data range changes
            ps.legend(axs[0], "upper left", handles=axs[2].get_lines(), fontsize=6.5)
        else:
            ps.legend(axs[2], "upper right", fontsize=7.5)   # the process label holds panel 0's corner
        ps.save(fig, os.path.join(HERE, "figs", f"target_{k}" + ("_row" if row else "")))   # row: Joaquin's draft format, one canvas, three panels
        plt.close(fig)
        if row:
            continue   # the summary is the plain figure's
        iq = lambda x: float(np.subtract(*np.quantile(x, [0.84, 0.16])) / 2)   # noqa: E731
        summ[k] = {n: {"half_width_16_84": iq(x), "std": float(x.std()),
                       "slope_x1": float(np.polyfit(X[0][0], x, 1)[0])} for n, x in v.items()}
        summ[k]["dipole_share_on"] = float(np.mean(z[f"{k}/on"]))
        summ[k]["n"] = int(len(z[f"{k}/lnM2"]))
        if "dipole" not in v and z[f"{k}/on"].any():   # a process with singular terms but no Maitre curve: say why
            summ[k]["dipole_missing"] = (str(z[f"{k}/A3fail"]) if f"{k}/A3fail" in z.files
                                         else "no trained Maitre model on this process alone")
    if split or row:
        return   # the summary is the full figures'
    json.dump(summ, open(sf, "w"), indent=1)
    print("TARGETS " + json.dumps(summ))


def plot_tp():
    import matplotlib.pyplot as plt
    import plot_style as ps
    tp = json.load(open(NPZ[:-4] + "_truepred.json"))
    arm_name = {"A0": "no preprocessing", "A1": "eikonal and couplings\nremoved", "A2": "$R$ as in eq. 3", "A3": "Maitre",
                "A4": "Maitre and eikonal", "A5a": "eikonal and constants\nremoved",
                "A6": "Maitre, eikonal,\npropagators removed", "L1": "eikonal and couplings\nremoved, Laplace loss", "L3": "Maitre, Laplace loss",
                "A7": "Maitre and mass\ndimension removed"}
    pal = [ps.C.blue, ps.C.vermillion, ps.C.green, ps.C.orange, ps.C.purple, ps.C.sky, ps.C.yellow, "0.45", "0.7", "#000000"]
    for k, o in tp.items():
        allarms = [a for a in arm_name if a in o["lnM2"]]
        sty = {a: {"color": pal[list(arm_name).index(a)], **({"linestyle": "--"} if a in ("L1", "L3") else {})}
               for a in allarms}   # one colour per arm in every figure
        # at most five predictions per figure, so the legend clears the data: the plain and eikonal-factor family, the
        # dipole family (each with the plain target as reference), and the Laplace loss beside its HETEROSC twin
        fam = [("_emission", ["A0", "A1", "A5a", "A2"]), ("_dipole", ["A0", "A3", "A4", "A6", "A7"]), ("_laplace", ["A1", "L1", "A3", "L3"])]
        groups = [(suf, [a for a in g if a in allarms]) for suf, g in fam]
        lost = [a for a in allarms if not any(a in g for _, g in groups)]
        assert not lost, f"plot_tp {k}: arms in truepred.json drawn in no family: {lost}"
        for suf, arms in groups:
            vs = [("lnM2", r"$\ln|\mathcal{M}|^2$"), ("lymin", r"$\log_{10}y_{\min}$, $|\mathcal{M}|^2$-weighted")]
            vs.append(("sqrts", r"$\sqrt{\hat s}$ [GeV], $|\mathcal{M}|^2$-weighted") if "sqrts" in o else
                      ("xsoft", r"softest gluon $x$, $|\mathcal{M}|^2$-weighted"))
            fig, axs = ps.figure(1, 3)
            axs = np.ravel(axs)
            for i, (v, xl) in enumerate(vs):
                d = o[v]
                nt = 1.0 if v == "lnM2" else float(np.sum(d["truth"]))   # weighted: fractions of the true sum
                r = ps.true_pred_hist(axs[i], [{"label": arm_name[a], "edges": d["edges"], "pred": np.asarray(d[a]) / nt,
                                                "truth": np.asarray(d["truth"]) / nt, "style": sty[a]} for a in arms], xlabel=xl)
                axs[i].set_yscale("log")
                if v == "lnM2":   # the legend takes the top half of this panel: the data stay in the lower half
                    mx = max(np.max(d[x]) for x in arms + ["truth"])
                    axs[i].set_ylim(0.5, 0.5 * (mx / 0.5) ** 6.0)
                    axs[i]._ps_equal_limits = True   # keep this range: make_room would regrow it to the floor
                if v != "lnM2":   # true_pred_hist's floor is one event; a weighted bin's share goes far below it
                    pos = [x for a in arms for x in np.asarray(d[a]) / nt if x > 0] + [x / nt for x in d["truth"] if x > 0]
                    axs[i].set_ylim(bottom=0.5 * min(pos))
                axs[i].set_ylabel("events" if v == "lnM2" else r"$\sum_{\rm bin}|\mathcal{M}|^2/\sum|\mathcal{M}|^2_{\rm true}$")
            ps.process_label(axs[0], DS[k][2])
            ps.legend(axs[0], "upper left")
            ps.save(fig, os.path.join(HERE, "figs", f"truepred_{k}{suf}"))
            plt.close(fig)
        print("TRUEPRED %s n=%d missing=%s lnmed %s" % (k, o["n"], o["missing"],
                                                        {a: round(x, 4) for a, x in o["lnmed"].items()}))


MERGE = ("ee_uug", "ee_uugg", "v4_epem_bbxg", "v4_epem_ghttx__mt300", "v4_bg_bgg", "v4_bbx_ccxg", "v4_gg_ggg")


def merge_parts(z, k):
    """Maitre's model on |M|^2/R (Joaquin 2026-11-30, the merged target): with Mt = |M|^2 s_hat^(N-4)/(4 pi alpha_s)^q
    (the units of R as in eq. 3) and D_t the dimensionless dipole factors of wrappers._asym_terms,
        u      = ln(sum_t D_t / R)                       what the coefficients multiply
        frac   = c_p sum_t D_t / Mt                      the share of Mt (and of Mt/R) the dipole terms carry
        merged = ln(Mt/R - c_p sum_t D_t / R)            the remainder left to learn, where positive
    c_p, one constant per process: the least-squares fit of Mt by c_p sum_t D_t over the process's events (Maitre fits
    his coefficients; one constant is that fit with a single coefficient). Events without a dipole term are left out."""
    g = lambda x: z[f"{k}/{x}"].astype(np.float64)   # noqa: E731
    on = z[f"{k}/on"].astype(bool)
    T = targets(z, k)
    hyb, lant, lD = T["hybrid"][on], g("lant")[on], g("logD")[on]
    y = g("ymin")[on]
    # least squares of Mt against c sum_t D_t over the events with a term: Maitre's fit reduced to one coefficient
    # (computed in logs: sum Mt D / sum D^2)
    lc = np.logaddexp.reduce(hyb + lD) - np.logaddexp.reduce(2 * lD)
    frac = np.exp(lc + lD - hyb)
    pos = frac < 1
    merged = np.full(len(frac), np.nan)
    merged[pos] = T["suprio"][on][pos] + np.log1p(-frac[pos])
    return {"u": lD - lant, "frac": frac, "frac1": np.exp(lD - hyb), "merged": merged, "pos": pos, "on": on, "ymin": y,
            "lnshat": g("lnshat")[on], "plain": T["plain"][on], "suprio": T["suprio"][on],
            "dipole": (T["plain"] - g("logD"))[on]}   # unit coefficients, as this figure's fit


def plot_merge(only=()):
    import matplotlib.pyplot as plt
    import plot_style as ps
    z = np.load(NPZ)
    col = {"u": ps.C.purple, "plain": ps.C.blue, "suprio": ps.C.green, "dipole": ps.C.sky, "merged": ps.C.vermillion}
    lab = {"u": r"$\ln(\sum_t D_t/R)$", "plain": "no preprocessing", "suprio": "$R$ as in eq. 3", "dipole": "Maitre",
           "merged": "Maitre on $|\\mathcal{M}|^2/R$,\nremainder"}
    summ = {}
    for k in MERGE:
        if (only and k not in only) or f"{k}/lnM2" not in z.files:
            continue
        m = merge_parts(z, k)
        v = {n: m[n] - np.nanmedian(m[n]) for n in col}
        ly = np.log10(m["ymin"])
        fixed = np.ptp(m["lnshat"]) < 1e-6
        fig, axs = ps.figure(1, 3 if fixed else 4)
        axs = np.ravel(axs)
        lo = min(np.nanmin(x) for x in v.values()); hi = max(np.nanmax(x) for x in v.values())
        e = np.linspace(lo, hi, 61)
        for n, x in v.items():
            axs[0].stairs(np.histogram(x[np.isfinite(x)], e)[0], e, color=col[n], lw=2 if n == "u" else 1.2)
        axs[0].set_yscale("log"); axs[0].set_xlabel(r"$V-\mathrm{med}\,V$"); axs[0].set_ylabel("events")
        X = [(ly, r"$\log_{10}y_{\min}$," "\n" r"$y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$")]
        if not fixed:
            X.append((0.5 * m["lnshat"], r"$\ln\sqrt{\hat s}$," "\n" r"$\sqrt{\hat s}$ in GeV"))
        for i, (xv, xl) in enumerate(X, 1):
            ms = []
            for n, x in v.items():
                f = np.isfinite(x)
                ms.append(_band(axs[i], xv[f], x[f], 12, color=col[n], lw=2 if n == "u" else 1.2,
                                **({"label": lab[n]} if i == 1 else {})))
            lo_, hi_ = min(q.min() for q in ms), max(q.max() for q in ms)
            axs[i].set_ylim(lo_ - 0.05 * (hi_ - lo_ + 1e-9), hi_ + 0.05 * (hi_ - lo_ + 1e-9))
            axs[i].set_xlabel(xl); axs[i].set_ylabel(r"$\mathrm{med}_{\rm bin}(V-\mathrm{med}\,V)$")
        a = axs[-1]
        eq = np.unique(np.quantile(ly, np.linspace(0, 1, 13)))
        b = np.clip(np.digitize(ly, eq[1:-1]), 0, len(eq) - 2)
        c = [np.median(ly[b == j]) for j in range(len(eq) - 1)]
        qq = {}
        for key, lab_, cl, mk in (("frac", "least-squares $c_p$", ps.C.vermillion, "o"),
                                  ("frac1", "unit coefficients", ps.C.blue, "s")):
            qq[key] = np.array([np.quantile(m[key][b == j], [0.16, 0.5, 0.84]) for j in range(len(eq) - 1)])
            for j_ in (0, 2):   # the 16% and 84% quantiles: thin lines (two overlapping bands would hide each other)
                a.plot(c, qq[key][:, j_], color=cl, lw=0.8, ls=":")
            a.plot(c, qq[key][:, 1], color=cl, marker=mk, label=lab_)
        q = qq["frac"]
        a.axhline(1, color=ps.C.grey, ls=":", lw=1)
        lo_, hi_ = min(x[:, 0].min() for x in qq.values()), max(x[:, 2].max() for x in qq.values())
        if hi_ / lo_ > 3:   # a linear axis below a factor 3; plain-number ticks either way
            from matplotlib.ticker import FuncFormatter
            a.set_yscale("log")
            a.yaxis.set_major_formatter(FuncFormatter(
                lambda t, _: ("%g" % t) if 1e-3 <= t <= 1e4 else r"$10^{%d}$" % round(np.log10(t))))
            few = hi_ / lo_ < 100   # under two decades: label the minor ticks too, at 1, 2 and 5
            a.yaxis.set_minor_formatter(FuncFormatter(
                lambda t, _: ("%g" % float("%.1g" % t)) if few and round(t / 10 ** np.floor(np.log10(t)), 6) in (2, 5) else ""))
        a.set_xlabel(X[0][1]); a.set_ylabel(r"$c_p\sum_t D_t/|\mathcal{M}|^2$")
        ps.process_label(axs[0], DS[k][2])
        ps.legend_free(axs[1], fontsize=7); ps.make_room(axs[1])
        ps.legend_free(a, locs=("upper left", "upper right"), fontsize=7); ps.make_room(a)
        ps.save(fig, os.path.join(HERE, "figs", f"merge_{k}"))
        plt.close(fig)
        hw = lambda x: float(np.subtract(*np.nanquantile(x, [0.84, 0.16])) / 2)   # noqa: E731
        mb = [float(np.median(v["u"][b == j])) for j in range(len(eq) - 1)]
        summ[k] = {"n_on": int(m["on"].sum()), "share_on": float(m["on"].mean()),
                   "half_width": {n: hw(x) for n, x in v.items()},
                   "u_median_per_ymin_bin": mb, "ymin_bin_centres": [float(x) for x in c],
                   "u_range_of_bin_medians": float(max(mb) - min(mb)),
                   "frac_median_per_ymin_bin": q[:, 1].tolist(), "share_negative": float(1 - m["pos"].mean())}
    json.dump(summ, open(os.path.join(HERE, "data", "merge_summary.json"), "w"), indent=1)
    print("MERGE " + json.dumps(summ))

if __name__ == "__main__":
    c, only = sys.argv[1], tuple(sys.argv[2:])   # collect|plot [dataset ...]
    if c == "maitre-spec":   # the argument maitre-remote takes
        print(base64.b64encode(json.dumps(maitre_spec()).encode()).decode())
    elif c == "plot-row":
        plot(only, row=True)
    elif c == "plot-split":
        plot(only, split=True)
    elif c in ("maitre-remote", "maitre-read"):
        {"maitre-remote": maitre_remote, "maitre-read": maitre_read}[c](sys.argv[2])
    else:
        {"collect": collect, "collect-tp": collect_tp, "plot": plot, "plot-tp": plot_tp, "plot-merge": plot_merge}[c](*((only,) if only else ()))
