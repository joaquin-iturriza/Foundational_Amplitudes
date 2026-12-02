"""Pretraining batch and length on the frontier of validation loss against GPU-hours (catalog_case, Joaquin 2026-12-01:
"if we know that say we could do 20 epochs with a higher batchsize in roughly the same amount of time, then of course
that should be done, this kind of pareto frontier has to be taken into account").

Model (an estimate; its assumptions are printed with it):
  L_16384(S)   the loss a catalog_v4 run at batch 16384 reaches at the end of S steps: the best val_loss_no_reg of the
               best trial of each horizon's search (cov_v4_long_hpo8_cc_17056 / _68224), through which
               L = a - b ln S (two points; see plot())
  B_crit(L)    the batch scan's critical batch at its three targets (par:cbs_scan: 2500, 4420, 6690 at -1.66, -2.08,
               -2.30), linear in L, held at 6690 below -2.30 (the scan has no lower target)
  S_B(L)       = S_16384(L) (1 + B_crit/B) / (1 + B_crit/16384)   (S = S_min(1 + B_crit/B), the scan's law)
  GPU-h        = S_B(L) x t(B) / 3600, t(B) the measured V100 seconds per step (STEP_S)
Assumption: L(S) and B_crit are LLoCa's (the catalog_v4 searches above and par:cbs_scan were LLoCa runs), carried to
L-GATr slim under D721; t(B) is slim's. A slim batch scan would remove it.
Usage: python3 analysis/catalog_case/batch_frontier.py collect   (CPU job on CC; run again to read)
       python3 analysis/catalog_case/batch_frontier.py plot
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "frontier_curves.json")
SWEEPS = ["cov_v4_long_hpo8_cc_17056", "cov_v4_long_hpo8_cc_68224", "cbs_b2048", "cbs_b4096", "cbs_b8192",
          "cbs_b16384", "cbs_b32768"]
# V100 s/step of the training step alone on L-GATr slim (D721; no diagram encoder, D709): step 4's catalog_v4 cell on
# config/ defaults, measured by FA-ccin2p3-ca1d6209 (job_step_profile.sh catalog_case_slim_v4 @f53c6f46c, LLOCA_PROFILE_STEP
# total, V100-PCIE: 103.4 / 105.7 / 139.2 / 239.7 / 393.0 ms at 2048..32768), used as read (no slim anchor on another V100)
STEP_S = {B: ms / 1000 for B, ms in {2048: 103.4, 4096: 105.7, 8192: 139.2, 16384: 239.7, 32768: 393.0}.items()}
BCRIT = [(-1.66, 2500.0), (-2.08, 4420.0), (-2.30, 6690.0)]   # par:cbs_scan claims t166/t208/t230.B_crit
N_TRAIN = 109_959_600                                          # catalog_v4 training events (preproc_settle smokes)

REMOTE = r'''
import glob, json, os, sys
out = {}
for s in sys.argv[1:]:
    rs = []
    for f in glob.glob(f"sweeps/{s}/results/*.json"):
        r = json.load(open(f))
        rs.append({k: r.get(k) for k in ("hp_idx", "t_steps", "val_loss", "val_curve", "validate_every")})
    out[s] = rs
print("FRONTIER " + json.dumps(out))
'''


def collect():
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    from analysis.common import site_python
    d = site_python(REMOTE, SWEEPS, "FRONTIER")
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    json.dump(d, open(DATA, "w"))
    print({k: len(v) for k, v in d.items()})


FT_SWEEPS = ["ftedge_s3_ft_bbx_zz", "ftedge_s3_scr_bbx_zz", "ftedge_s3_ft_ee_ttbar_nlo", "ftedge_s3_ft_ee_ttbar_nlo_002",
             "ftedge_s3_scr_ee_ttbar_nlo", "dsave_tmpl2_ft_epem_ttx_d5_t8500", "dsave_tmpl2_scr_epem_ttx_d5_t8500",
             "dsave_tmpl2_ft_epem_ttx_d7_t8500", "dsave_tmpl2_scr_epem_ttx_d7_t8500"]
FT_REMOTE = r'''
import glob, json, sys
out = {}
for s in sys.argv[1:]:
    rs = []
    for f in glob.glob(f"sweeps/{s}/results/*.json"):
        r = json.load(open(f))
        hp = r.get("hp_config") or r.get("config") or {}
        rs.append({"val_loss": r.get("val_loss"), "hp": {k: v for k, v in hp.items() if "batch" in k or "lr" in k},
                   "keys": sorted(r)[:40]})
    out[s] = rs
print("FTBATCH " + json.dumps(out))
'''


def ftbatch():
    """The batch of the best trial of each fine-tune search that searched it (D649), by process, D_train, parent."""
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    from analysis.common import site_python
    d = site_python(FT_REMOTE, FT_SWEEPS, "FTBATCH")
    json.dump(d, open(os.path.join(HERE, "data", "ft_batch.json"), "w"), indent=1)
    for s, rs in d.items():
        ok = sorted((r for r in rs if r["val_loss"] is not None), key=lambda r: r["val_loss"])
        print(s, len(rs), [(round(r["val_loss"], 5), r["hp"]) for r in ok[:3]], (rs[0]["keys"] if rs else ""))


def bcrit(L):
    Ls, Bs = zip(*BCRIT)
    return float(np.interp(-L, [-x for x in Ls], Bs))   # linear in L between targets, held at the ends


def best_end(rs):
    """(horizon steps, best val_loss_no_reg) of a search's best trial"""
    ok = [r for r in rs if r.get("val_curve")]
    r = min(ok, key=lambda r: min(r["val_curve"]))
    return len(r["val_curve"]) * r["validate_every"], min(r["val_curve"]), r


def plot():
    d = json.load(open(DATA))
    # the two horizons' ends (each the best of its own 8-trial search, cosine to its horizon); mid-run points of a
    # cosine run sit far above a run that ends there and are not used; the batch scan's 16384 search is another base
    # (v4_het_control_wsd, WSD) stopped at -2.30, also not used. Two points fix L = a - b ln S only: L_inf of
    # A S^-a + L_inf (CLAUDE.md's form) is not determined by them, so the curves are this two-point law, a labelled
    # diagnostic (no saturation assumed past 68224 steps, optimistic for long runs; a third horizon would fix L_inf). The batch ranking at fixed GPU-h does not depend on this L(S).
    pts = []
    for s in ("cov_v4_long_hpo8_cc_17056", "cov_v4_long_hpo8_cc_68224"):
        S, L, r = best_end(d[s])
        pts.append((S, L)); print(f"{s}: best trial min val_loss_no_reg {L:.4f}, horizon {S} steps")
    S16, L16 = map(np.array, zip(*sorted(pts)))
    b, a = np.polyfit(np.log(S16), L16, 1)
    Lf, p = (lambda s: a + b * np.log(np.asarray(s, float))), (a, b)
    print(f"L_16384(S) = {a:.4f} + {b:.4f} ln S")
    print("ASSUMPTION: L(S) and B_crit are LLoCa's (catalog_v4 searches, par:cbs_scan), carried to L-GATr slim under "
          "D721; t(B) is slim's")
    Sgrid = np.geomspace(4264, 1.5e6, 400)   # 16384-steps grid from the data's first point; curves end at 20 epochs
    res = {}
    for B, t in STEP_S.items():
        L = Lf(Sgrid)
        SB = Sgrid * np.array([(1 + bcrit(l) / B) / (1 + bcrit(l) / 16384) for l in L])
        res[B] = (SB * t / 3600, L, SB * B / N_TRAIN)
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    import plot_style as ps
    fig, ax = ps.figure(1, 1, width="half")
    for B, (h, L, ep) in res.items():
        m = ep <= 20.5
        ax.plot(h[m], L[m], label=f"$B={B}$")
        for e in (5, 10, 20):
            i = np.argmin(abs(ep - e))
            if ep[i] <= 20.5:
                ax.plot(h[i], L[i], "o", ms=3, color=ax.lines[-1].get_color())
    ax.plot([], [], "o", ms=3, color="gray", label="5, 10, 20 epochs")
    ax.set_xscale("log"); ax.set_xlabel(r"$t_{\rm V100}$ [GPU h]")
    ax.set_ylabel(r"$\mathcal{L}_{\rm val}$")
    ps.legend(ax, loc="upper right")
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    ps.save(fig, os.path.join(HERE, "figs", "batch_frontier"))
    summ = {}
    for B, (h, L, ep) in res.items():
        summ[B] = {f"ep{e}": {"gpu_h": float(np.interp(e, ep, h)), "L": float(np.interp(e, ep, L))} for e in (5, 10, 20, 40)}
        for H in (25, 50, 100):
            summ[B][f"L_at_{H}h"] = float(np.interp(H, h, L))
    json.dump({"fit": list(map(float, p)), "points": [list(map(float, x)) for x in pts], "step_s": STEP_S,
               "by_batch": summ}, open(os.path.join(HERE, "data", "batch_frontier.json"), "w"), indent=1)
    for B, s in summ.items():
        print(B, " ".join(f"{k}: {v['gpu_h']:.1f}h L={v['L']:.3f}" for k, v in s.items() if k.startswith("ep")),
              " ".join(f"{k}={v:.3f}" for k, v in s.items() if k.startswith("L_at")))


if __name__ == "__main__":
    {"collect": collect, "plot": plot, "ftbatch": ftbatch}[sys.argv[1]]()
