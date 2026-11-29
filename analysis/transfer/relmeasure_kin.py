"""Kinematics for the transfer study in a relative measure (plan entry transfer_relmeasure, D613/D614): for the twelve
transfer_all probes, scratch against fine-tuned at D_train = 10^2 and 10^4, the test events' true and predicted |M|^2
with their momenta, read from tools/eval_delta.py's preds_test.npz (pool_row into the probe's test pool: the pool whose
|M|^2 at pool_row is the saved truth on every event, as ladder_nlo_hists.py finds it).

    python analysis/transfer/relmeasure_kin.py collect   # site reads (CC as a CPU job: call again to read) -> data/relmeasure_kin.npz
    python analysis/transfer/relmeasure_kin.py plot      # figs/relm_kin_dist_<probe>, figs/relm_kin_reg_<probe>
dist: true against predicted log10|M|^2, and sqrt(s_hat), cos(theta*) weighted by true / predicted |M|^2, with the
pred/true ratio under each (ps.true_pred_hist, as ladder_nlo_hists.py); reg: the median |ln(pred/true)| in ten
equal-count bins of each of the three (per-region error). Four curves per panel: from scratch and fine-tuned at
D_train = 10^2 and 10^4.
"""
import base64, io, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis")); sys.path.insert(0, HERE)
NPZ = os.path.join(HERE, "data", "relmeasure_kin.npz")
KS = (4, 8)

REMOTE = r'''
import base64, glob, io, json, os, sys
import numpy as np
out, pools = {}, {}
for arg in sys.argv[1:]:
    t, probe = arg.split("@")
    # Jean Zay's earlier evaluations carry their precision in the name: the fp32 one (_tf32off) stands for the run
    d = next((os.path.join(os.environ["SCRATCH"], r, t + x) for x in ("", "_tf32off", "_rerun")
              for r in ("zz_delta_relm", "zz_delta", "zz_delta_cpu")
              if os.path.exists(os.path.join(os.environ["SCRATCH"], r, t + x, "preds_test.npz"))), None)
    if d is None:
        continue
    z = np.load(os.path.join(d, "preds_test.npz"))
    tr, pr, row = z["raw_truth"].ravel(), z["raw_pred"].ravel().astype(np.float64), z["pool_row"]
    hit = None
    for f in sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], "**", probe + "_*test*amplitudes.npy"), recursive=True)):
        a = np.load(f, mmap_mode="r")
        if a.shape[0] > row.max() and np.allclose(a[row, -1], tr, rtol=1e-5, atol=0):
            hit = f; break
    if hit and hit not in pools:
        a = np.load(hit)
        pools[hit] = [list(a.shape), base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()]
    b = io.BytesIO(); np.savez_compressed(b, true=tr, pred=pr, row=row)
    out[t] = {"pool": hit, "arrays": base64.b64encode(b.getvalue()).decode()}
print("RELMKIN " + json.dumps({"runs": out, "pools": pools}))
'''


def collect():
    from common.readers import site_python
    import transfer_relmeasure as T
    want = {}
    for (g, p, a, k), _ in T.CELLS.items():
        if g != "transfer" or k not in KS:
            continue
        b = T.best(T.scr_names(p, k) if a == "scratch" else T.ft_names(p, k))
        if b:
            for s in (b[1], b[1] + "_002"):
                want[f"{s}__trial_{b[2]:04d}"] = p
    have, pools, where = {}, {}, {}
    for site in ("ccin2p3", "jeanzay"):
        ask = sorted(set(want) - set(where))
        if not ask:
            break
        got = site_python(REMOTE, [f"{t}@{want[t]}" for t in ask], "RELMKIN", site=site)
        for f, (shape, s) in got["pools"].items():
            pools[os.path.basename(f)] = np.frombuffer(base64.b64decode(s), np.float64).reshape(shape)
        for t, rec in got["runs"].items():
            z = np.load(io.BytesIO(base64.b64decode(rec["arrays"])))
            for k in z.files:
                have[f"{t}/{k}"] = z[k]
            have[f"{t}/pool"] = np.array(os.path.basename(rec["pool"]) if rec["pool"] else "")
            where[t] = site
        print(f"{site}: {len(got['runs'])} of {len(ask)} asked")
    for f, a in pools.items():
        have[f"pool/{f}"] = a
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, **have)


def kin(mom):
    """sqrt(s_hat) = the invariant mass of the two incoming partons (rows 0, 1), and cos(theta*) = the angle of the
    first outgoing particle (row 2) to incoming particle 0 in their centre-of-mass frame (boosted along the summed
    incoming momentum: a hadronic pool's partons are not in it)."""
    P = mom[:, 0] + mom[:, 1]
    sq = np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0))
    b = P[:, 1:] / P[:, :1]

    def boost(p):
        b2 = (b ** 2).sum(1, keepdims=True)
        g = 1 / np.sqrt(1 - b2)
        bp = (b * p[:, 1:]).sum(1, keepdims=True)
        e = g * (p[:, :1] - bp)
        x = p[:, 1:] + ((g - 1) * bp / np.where(b2 > 0, b2, 1) - g * p[:, :1]) * b
        return np.concatenate([e, x], 1)
    a, q = boost(mom[:, 0])[:, 1:], boost(mom[:, 2])[:, 1:]
    return sq, (a * q).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(q, axis=1)


def binned_median(v, x, nb=10):
    """Median of x in nb equal-count bins of v: (bin centres, medians)."""
    e = np.quantile(v, np.linspace(0, 1, nb + 1))
    k = np.clip(np.digitize(v, e[1:-1]), 0, nb - 1)
    return 0.5 * (e[1:] + e[:-1]), np.array([np.median(x[k == i]) for i in range(nb)])


def old_pool(z, t):
    """The pool a run's truth matches when the site's file has changed since its evaluation (ladder_data_check rewrote
    the ee_bb_nlo pools on CC on 2026-11-29): the copy ladder_nlo_hists.py collected before, checked event by event."""
    if t is None:
        return None
    L = np.load(os.path.join(HERE, "data", "ladder_nlo_hists.npz"))
    tr, row = z[f"{t}/true"], z[f"{t}/row"]
    return next((L[f] for f in L.files if f.startswith("pool/") and L[f].shape[0] > row.max()
                 and np.allclose(L[f][row, -1], tr, rtol=1e-5, atol=0)), None)


def plot():
    import matplotlib.pyplot as plt
    import plot_style as ps
    from common.readers import split_pool
    import transfer_relmeasure as T
    z = np.load(NPZ)
    LM = r"$\log_{10}|\mathcal{M}|^2$"
    STY = {("scratch", 4): dict(color=ps.C.blue, linestyle="--"), ("scratch", 8): dict(color=ps.C.blue),
           ("fine-tune", 4): dict(color=ps.C.vermillion, linestyle="--"), ("fine-tune", 8): dict(color=ps.C.vermillion)}
    NAME = {"scratch": "from scratch", "fine-tune": "fine-tuned"}
    for p in T.P12:
        R = {}
        for (g, q, a, k), c in T.CELLS.items():
            if g != "transfer" or q != p or k not in KS or c is None:
                continue
            t = next((f"{s}__trial_{c['hp']:04d}" for s in (c["sweep"], c["sweep"] + "_002")
                      if f"{s}__trial_{c['hp']:04d}/true" in z.files), None)
            pool = z[f"pool/{z[f'{t}/pool']}"] if t and str(z[f"{t}/pool"]) else old_pool(z, t)
            if pool is None:
                print(f"{p} {a} d{k}: no kinematics collected"); continue
            mom = split_pool(pool[z[f"{t}/row"]], (pool.shape[1] - 1) // 5)[0]
            tr, pr = z[f"{t}/true"].astype(np.float64), z[f"{t}/pred"].astype(np.float64)
            sq, c_ = kin(mom)
            R[a, k] = dict(true=tr, pred=pr, sqrts=sq, cos=c_, lm=np.log10(tr), ad=T.abs_ln(pr / tr - 1),
                           pool=str(z[f"{t}/pool"]) if t and str(z[f"{t}/pool"]) else "")
        if not R:
            continue
        keys = [x for x in STY if x in R]
        lab = lambda x: f"{NAME[x[0]]}, $D_{{\\rm train}}=10^{x[1] // 2}$"
        fig, axs = ps.figure(2, 2); axs = axs.ravel()
        r0 = R[keys[0]]
        ql = [np.log10(np.where(R[x]["pred"] > 0, R[x]["pred"], np.nan)) for x in keys]
        el = np.linspace(min([r0["lm"].min()] + [np.nanmin(v) for v in ql]), max([r0["lm"].max()] + [np.nanmax(v) for v in ql]), 41)
        for ax, (v, xl, e) in zip(axs[:3], [("lm", LM, el),
                                            ("sqrts", r"$\sqrt{\hat s}$ [GeV]", np.linspace(r0["sqrts"].min(), r0["sqrts"].max(), 41)),
                                            ("cos", r"$\cos\theta^*$ (first outgoing to first incoming)", np.linspace(-1, 1, 41))]):
            models = []
            for x, lq in zip(keys, ql):
                r = R[x]
                if v == "lm":
                    ht, hq = np.histogram(r["lm"], e)[0], np.histogram(lq[np.isfinite(lq)], e)[0]
                else:
                    ht, hq = np.histogram(r[v], e, weights=r["true"])[0], np.histogram(r[v], e, weights=r["pred"])[0]
                models.append(dict(label=lab(x), edges=e, pred=hq, truth=ht, style=STY[x]))
            ps.true_pred_hist(ax, models, xlabel=xl)
            # ee->WW from 10^2.5 is tested on its steered pool: its events get their own truth line (the ratios are
            # each model's own already)
            other = {R[x]["pool"]: m["truth"] for x, m in zip(keys, models) if R[x]["pool"] != R[keys[0]]["pool"]}
            for tc in other.values():
                ax.stairs(tc, e, color="k", ls=":", label="truth, steered pool", zorder=5)
            if v != "lm":
                ax.set_ylabel(r"$\sum|\mathcal{M}|^2$ per bin")
                pos = np.concatenate([np.r_[m["pred"], m["truth"]] for m in models])
                ax.set_ylim(bottom=0.5 * pos[pos > 0].min())   # |M|^2 sums, not counts: the 0.5-event floor cut them
        ps.process_label(axs[0], T.LAB[p])
        ps.legend_cell(axs[3], axs[0])
        ps.save(fig, os.path.join(T.FIG, f"relm_kin_dist_{p}")); plt.close(fig)
        fig, axs = ps.figure(2, 2); axs = axs.ravel()
        for ax, (v, xl) in zip(axs[:3], [("lm", LM + " (true)"), ("sqrts", r"$\sqrt{\hat s}$ [GeV]"),
                                          ("cos", r"$\cos\theta^*$ (first outgoing to first incoming)")]):
            for x in keys:
                ax.plot(*binned_median(R[x][v], R[x]["ad"]), marker="o", label=lab(x), **STY[x])
            ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel(T.YLAB)
            ax.yaxis.set_minor_formatter(plt.NullFormatter())   # labelled minor ticks crowded the narrow panels
        ps.process_label(axs[0], T.LAB[p])
        ps.legend_cell(axs[3], axs[0])
        ps.save(fig, os.path.join(T.FIG, f"relm_kin_reg_{p}")); plt.close(fig)


if __name__ == "__main__":
    {"collect": collect, "plot": plot}[sys.argv[1]]()
