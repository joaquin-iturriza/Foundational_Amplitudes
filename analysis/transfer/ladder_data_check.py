"""The ladder study's one-loop pools e+e- -> d d~ and b b~ (ee_dd_nlo, ee_bb_nlo; plan entry ladder_data_check): why
their |M|^2 differ by one to two orders of magnitude, whether the two pools hold the same phase-space points, and
whether the stored target is what the generator says.

job: a CPU job on CC re-evaluates every event of each pool (train, val, test) with the MadLoop evaluator that
generated it (tools/nlo_virtual_pipeline.py born_of_pool: Born |M0|^2, the finite coefficient c0 = finite/(born
alpha_s/2pi), the mass-scheme shift delta = C_F(3 ln(s/m^2) + 5), the target recomputed from them) and ships the
per-event arrays to $SCRATCH/zz_ldc (it also leaves each pool's Born sidecar <pool>.born.npy(.json) beside it, which
born_of_pool writes when every row reproduces, and builds the two standalones if absent).

plot: (a) events matched across the two pools by their sqrt(s_hat) draw (one RNG stream, seed per role); (b) the
ratio |M|^2_bb / |M|^2_dd per matched event against sqrt(s_hat) and cos(theta*); (c) c0 of each pool and the b's c0
against the massless-limit prediction c0_d + C_F(L^2 + L + 4 + pi^2/6), L = ln(s/m_b^2) (the one-loop quasi-collinear
factor of the massive quark pair, Mitov and Moch hep-ph/0612149), with and without delta; (d) stored against
recomputed.

    site submit ccin2p3 FA scripts/job_ladder_data_check.sh --item ladder_data_check   # CC CPU job: `job` below
    python analysis/transfer/ladder_data_check.py fetch     # login-node reads of $SCRATCH/zz_ldc -> data/ladder_data_check.npz
    python analysis/transfer/ladder_data_check.py plot      # -> figs/ladder_data_check_*
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
NPZ = os.path.join(HERE, "data", "ladder_data_check.npz")
POOLS = {"ee_dd_nlo": "ee_dd", "ee_bb_nlo": "ee_bb"}     # pool name -> tools.nlo_virtual_pipeline.VIRT_PROCESSES key
MB = 4.7
CF = 4.0 / 3.0

OUT = "zz_ldc"          # under $SCRATCH on CC: one compact npz per (pool, role) and summary.json


def one_pool(name, role, outdir):
    """born_of_pool over every row of one pool (its own subprocess: the MadLoop module is a per-process singleton);
    writes <outdir>/<name>_<role>.npz with sqrt(s), cos theta*, pT, Born, c0, delta, stored, relative difference."""
    import subprocess, time
    import datagen
    # the exact file the recipes' runs read (datagen.dest_for_role: frozen val/test, train in the train cache)
    f = os.path.join(datagen.dest_for_role(role), f"{name}_25-1000GeV_{role}_amplitudes.npy")
    if not os.path.exists(f):
        return {"path": f, "error": "missing"}
    raw = os.path.join(outdir, f"raw_{name}_{role}.npz")
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "nlo_virtual_pipeline.py"), POOLS[name],
                        "--born-of", f, "--n", "100000000", "--out", raw], capture_output=True, text=True)
    line = next((l for l in r.stdout.splitlines() if l.startswith("BORN_OF_POOL ")), None)
    if not line:
        return {"path": f, "error": f"rc {r.returncode}: " + (r.stdout + r.stderr)[-1500:]}
    s = dict(json.loads(line.split(" ", 1)[1]), path=f, wall_s=time.time() - t0)
    z, a = np.load(raw), np.load(f)
    sq, cos = kin(a[:, :16])
    pt = np.linalg.norm(a[:, 9:11], axis=1)   # slot 2 (outgoing quark): E px py pz at columns 8-11
    rel = np.abs(z["value"] - z["stored"]) / np.maximum(np.abs(z["stored"]), 1e-300)
    np.savez_compressed(os.path.join(outdir, f"{name}_{role}.npz"), sqrts=sq, cos=cos.astype(np.float32),
                        pt=pt.astype(np.float32), rc_ok=z["rc_ok"], rel=rel.astype(np.float32),
                        **{k: z[k].astype(np.float32) for k in ("born", "c0", "shift", "stored")})
    os.remove(raw)
    return s


def job():
    """On CC (scripts/job_ladder_data_check.sh): build and certify both MadLoop standalones (datagen.ensure_backends,
    in parallel: distinct directories), then re-evaluate the six pools concurrently, started 20 s apart (each start
    rewrites its standalone's param card, restore_stale_card)."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    import datagen
    datagen.ensure_backends(list(POOLS), workers=2)
    outdir = os.path.join(os.environ["SCRATCH"], OUT)
    os.makedirs(outdir, exist_ok=True)
    jobs = [(n, r) for n in POOLS for r in ("train", "val", "test")]
    with ThreadPoolExecutor(len(jobs)) as ex:
        futs = []
        for n, r in jobs:
            futs.append(((n, r), ex.submit(one_pool, n, r, outdir)))
            time.sleep(20)
        res = {f"{n}_{r}": fu.result() for (n, r), fu in futs}
    json.dump(res, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)
    print("LDC_DONE", flush=True)


def fetch():
    """Home: each npz and the summary read from CC's $SCRATCH/zz_ldc by a login-node read (base64), into NPZ."""
    import base64, subprocess
    def read(fn):
        r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", f"base64 -w0 $SCRATCH/{OUT}/{fn}; echo; echo LDC_END"],
                           capture_output=True, text=True, timeout=300)
        lines = r.stdout.splitlines()
        return base64.b64decode(lines[lines.index("LDC_END") - 1])
    summ = json.loads(read("summary.json"))
    have = {"_summary": np.array(json.dumps({os.path.basename(v["path"]): v for v in summ.values()}))}
    for k, v in summ.items():
        print(k, v.get("error") or {x: v[x] for x in ("n_rows", "n_unusable", "max_rel", "n_rel_above_1e-6", "wall_s")})
        if "error" not in v:
            z = np.load(io.BytesIO(read(f"{k}.npz")))
            for x in z.files:
                have[f"{os.path.basename(v['path'])}/{x}"] = z[x]
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, **have)


def kin(mom):
    """sqrt(s_hat) and cos(theta*) of the outgoing quark (row slot 2) to the incoming e- (slot 0) in the pool frame."""
    p = mom.reshape(-1, 4, 4)
    q = p[:, 0] + p[:, 1]
    sq = np.sqrt(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1))
    c = (p[:, 2, 1:] * p[:, 0, 1:]).sum(1) / np.linalg.norm(p[:, 2, 1:], axis=1) / np.linalg.norm(p[:, 0, 1:], axis=1)
    return sq, c


def match(sq_d, sq_b):
    """Rows (i_d, i_b) of events drawn by the same sqrt(s_hat) draw: equal sqrt(s_hat) to 1e-12 relative."""
    order = np.argsort(sq_b)
    j = np.clip(np.searchsorted(sq_b[order], sq_d), 0, len(sq_b) - 1)
    hit = np.abs(sq_b[order][j] - sq_d) <= 1e-12 * sq_d
    return np.nonzero(hit)[0], order[j[hit]]


def mitov_moch(sq, m=MB):
    """The b pair's c0 minus the d pair's in the massless limit, in alpha_s/2pi units: C_F(L^2 + L + 4 + pi^2/6),
    L = ln(s/m^2) at mu^2 = s (the squared one-loop massive/massless factor Z^(m|0) of two legs, finite part)."""
    L = np.log(sq ** 2 / m ** 2)
    return CF * (L ** 2 + L + 4 + np.pi ** 2 / 6)


def pools():
    """{role: {pool name: (momenta (N, 16), stored |M|^2, re-evaluation dict or None)}}: the CC re-evaluation where
    collected, else the test pools saved by ladder_nlo_hists (stored column only)."""
    out = {}
    if os.path.exists(NPZ):
        z = np.load(NPZ)
        for f in json.loads(str(z["_summary"])):
            name, role = f.split("_25-1000GeV_")[0], f.split("_25-1000GeV_")[1].split("_")[0]
            if f"{f}/sqrts" in z:
                rec = {k: z[f"{f}/{k}"] for k in ("born", "c0", "shift", "rel", "rc_ok", "pt")}
                out.setdefault(role, {})[name] = ((z[f"{f}/sqrts"], z[f"{f}/cos"]), z[f"{f}/stored"], rec)
    else:
        z = np.load(os.path.join(HERE, "data", "ladder_nlo_hists.npz"))
        for name in POOLS:
            a = z[f"pool/{name}_25-1000GeV_test_amplitudes.npy"]
            out.setdefault("test", {})[name] = (kin(a[:, :16]), a[:, -1], None)
    return out


def plot():
    import plot_style as ps
    P = pools()
    figs = os.path.join(HERE, "figs")
    c0d = CF * (np.pi ** 2 - 8)
    sq_d, sq_b, rat, cos_m, cos_d, cos_b, n = [], [], [], [], [], [], {}
    for role, pp in P.items():
        (md, ad, _), (mb, ab, _) = pp["ee_dd_nlo"], pp["ee_bb_nlo"]
        (sd, cd), (sb, cb) = md, mb
        i, j = match(sd, sb)
        n[role] = (len(sd), len(sb), len(i))
        sq_d.append(sd[i]); rat.append(ab[j] / ad[i]); cos_m.append(cd[i]); cos_d.append(cd); cos_b.append(cb)
    sq, rat, cm = map(np.concatenate, (sq_d, rat, cos_m))
    cos_d, cos_b = np.concatenate(cos_d), np.concatenate(cos_b)
    fig, axs = ps.figure(2, 2)
    a, b, c = axs[0][0], axs[0][1], axs[1][0]
    g = np.geomspace(25, 1000, 200)
    L = np.log(g ** 2 / MB ** 2)
    a.scatter(sq, rat, s=2, color=ps.C.blue, alpha=0.3, rasterized=True, label="pool events, paired")
    a.plot(g, 1 + (mitov_moch(g) + CF * (3 * L + 5)) / c0d, color=ps.C.vermillion, label=r"$b$ massless limit, with $\delta$")
    a.plot(g, 1 + mitov_moch(g) / c0d, color=ps.C.vermillion, ls="--", label=r"$b$ massless limit, no $\delta$")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"$\sqrt{\hat s}$ [GeV]"); a.set_ylabel(r"$|\mathcal{M}|^2_{b\bar b}/|\mathcal{M}|^2_{d\bar d}$")
    b.scatter(cm, rat, s=2, color=ps.C.blue, alpha=0.3, rasterized=True)
    b.set_yscale("log")
    b.set_xlabel(r"$\cos\theta^*$"); b.set_ylabel(r"$|\mathcal{M}|^2_{b\bar b}/|\mathcal{M}|^2_{d\bar d}$")
    e = np.linspace(-1, 1, 41)
    c.hist(cos_d, e, histtype="step", color=ps.C.blue, label=r"$d\bar d$ pool")
    c.hist(cos_b, e, histtype="step", color=ps.C.vermillion, label=r"$b\bar b$ pool")
    c.set_xlabel(r"$\cos\theta^*$"); c.set_ylabel("events")
    ps.legend_cell(axs[1][1], [a, c])
    tag = "cc" if os.path.exists(NPZ) else "test"
    print(json.dumps({"tag": tag, "n (dd, bb, matched) per role": n}))
    R = {"n_paired": int(sum(v[2] for v in n.values())), "n_dd": int(sum(v[0] for v in n.values())),
         "bb_beyond_09": round(float(np.mean(np.abs(cos_b) > 0.9)), 4), "ratio": {}}
    for lo, hi in [(25, 60), (60, 85), (85, 97), (97, 200), (200, 500), (500, 1000)]:
        m = (sq >= lo) & (sq < hi)
        Lm = np.log(sq[m] ** 2 / MB ** 2)
        pred = 1 + (mitov_moch(sq[m]) + CF * (3 * Lm + 5)) / c0d
        print(f"sqrt(s) {lo}-{hi}: n={m.sum()} median ratio {np.median(rat[m]):.2f}  predicted {np.median(pred):.2f}  "
              f"no-shift {np.median(1 + mitov_moch(sq[m]) / c0d):.2f}")
        R["ratio"][f"{lo}_{hi}"] = {"med": float(np.median(rat[m])), "pred": float(np.median(pred)),
                                    "noshift": float(np.median(1 + mitov_moch(sq[m]) / c0d))}
    print("cos range dd", np.abs(cos_d).max(), "bb", np.abs(cos_b).max(), "bb share |cos|>0.9", np.mean(np.abs(cos_b) > 0.9))
    ps.save(fig, os.path.join(figs, f"ladder_data_check_ratio_{tag}"))
    if tag == "cc":
        plot_c0(P, ps, figs, R)
    print(json.dumps(R))


def plot_c0(P, ps, figs, R):
    """MadLoop's c0 per event (every role) against sqrt(s_hat): the d pool's, the b pool's without and with delta, the
    massless-limit predictions; and the stored target's relative difference from its re-evaluation."""
    cat = lambda name, k: np.concatenate([pp[name][2][k] for pp in P.values()])
    sd = np.concatenate([pp["ee_dd_nlo"][0][0] for pp in P.values()])
    sb = np.concatenate([pp["ee_bb_nlo"][0][0] for pp in P.values()])
    c0d, c0b, dl = cat("ee_dd_nlo", "c0"), cat("ee_bb_nlo", "c0"), cat("ee_bb_nlo", "shift")
    fig, (a, b) = ps.figure(2, 1)
    a.scatter(sd, c0d, s=2, color=ps.C.blue, rasterized=True, label=r"$d\bar d$ pool, $c_0$")
    a.scatter(sb, c0b, s=2, color=ps.C.vermillion, rasterized=True, label=r"$b\bar b$ pool, $c_0$")
    a.scatter(sb, c0b + dl, s=2, color=ps.C.green, rasterized=True, label=r"$b\bar b$ pool, $c_0+\delta$ = stored/Born")
    g = np.geomspace(25, 1000, 200)
    a.plot(g, np.full_like(g, CF * (np.pi ** 2 - 8)), color="k", ls=":", label=r"massless, $C_F(\pi^2-8)$")
    a.plot(g, CF * (np.pi ** 2 - 8) + mitov_moch(g), color="k", ls="--", label=r"$b$ massless limit")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"$\sqrt{\hat s}$ [GeV]"); a.set_ylabel(r"$c_0=V_{\rm fin}/(|\mathcal{M}_0|^2\alpha_s/2\pi)$")
    ps.legend(a, "upper left")
    rel = np.concatenate([cat(n, "rel") for n in POOLS])
    b.hist(np.log10(np.maximum(rel, 1e-17)), 50, histtype="step", color=ps.C.blue)
    b.set_xlabel(r"$\log_{10}|{\rm stored}/{\rm recomputed}-1|$"); b.set_ylabel("events")
    ps.save(fig, os.path.join(figs, "ladder_data_check_c0_cc"))
    for n, s, c in (("dd", sd, c0d), ("bb", sb, c0b)):
        pred = CF * (np.pi ** 2 - 8) + (mitov_moch(s) if n == "bb" else np.zeros_like(s))
        for lo, hi in [(25, 60), (60, 200), (200, 1000)]:
            m = (s >= lo) & (s < hi)
            print(f"{n} c0 {lo}-{hi} GeV: median {np.median(c[m]):.4f}  predicted {np.median(pred[m]):.4f}  "
                  f"median rel. residual {np.median(c[m] / pred[m] - 1):+.4f}")
    bd, bb = cat("ee_dd_nlo", "born"), cat("ee_bb_nlo", "born")
    i, j = match(sd, sb)
    for lo, hi in [(25, 60), (60, 200), (200, 1000)]:
        m = (sd[i] >= lo) & (sd[i] < hi)
        print(f"Born b/d {lo}-{hi} GeV (paired): median {np.median(bb[j][m] / bd[i][m]):.4f}  "
              f"c0_b/c0_d median {np.median(c0b[j][m] / c0d[i][m]):.2f}  delta/c0_d median {np.median(dl[j][m] / c0d[i][m]):.2f}")
    res = c0b - CF * (np.pi ** 2 - 8) - mitov_moch(sb)
    hi = sb >= 500
    R.update(max_rel=float(rel.max()), n_events=int(len(rel)), n_above_1e6=int((rel > 1e-6).sum()),
             c0d_maxdev=float(np.abs(c0d / (CF * (np.pi ** 2 - 8)) - 1).max()), c0d=float(CF * (np.pi ** 2 - 8)),
             c0b_res_hi=float(np.median(res[hi])), cf_zeta2=float(CF * np.pi ** 2 / 6),
             c0b_res_lo=float(np.median(res[sb < 40])),
             delta_share=float(np.median(dl / (c0b + dl))), delta_med=float(np.median(dl)),
             born_ratio_lo=float(np.median((bb[j] / bd[i])[sd[i] < 60])))
    print("max rel stored vs recomputed", float(rel.max()), "n above 1e-6", int((rel > 1e-6).sum()), "of", len(rel))


if __name__ == "__main__":
    {"job": job, "fetch": fetch, "plot": plot}[sys.argv[1]]()
