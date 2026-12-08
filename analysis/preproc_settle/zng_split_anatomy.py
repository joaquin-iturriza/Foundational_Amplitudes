"""preproc_settle (Joaquin 2026-12-08 on the Z+1g slim lr scan: "I'm not really sure what the Z+1g runs are supposed to
show, can't we understand what's going on without running new trainings?"): where and how the Z+1g L-GATr slim search
trials at nearly equal lr part into a ~1e-9 and a ~1e-7 validation mu-MSE, from existing runs only.

    python analysis/preproc_settle/zng_split_anatomy.py steps   # Jean Zay login read: train_steps.npz per 1000 steps
    python analysis/preproc_settle/zng_split_anatomy.py events  # Jean Zay login read: per-event mu, trained sigma
                                                                 # of the final (sigma-stage) models, val and train
    python analysis/preproc_settle/zng_split_anatomy.py fig

steps: per run, per 1000-step block of train_steps.npz (every step's training HETEROSC loss, pre-clip grad norm, lr):
median and max loss, median and max grad norm, lr; plus the validation NLL of each validation from the run log
(site logs, "Val loss: ... | step N") and its val / train mu-MSE curves (data/kit_curves_zng123_search.json).
Writes data/zng_split_anatomy.json."""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "data", "zng_split_anatomy.json")
# (rid, run dir, group) of the in-band V100 pairs: 9.03e-3 high against 9.14e-3 / 9.37e-3 low, 7.25e-3 high against
# 7.42e-3 / 7.43e-3 low (zng_lr_scatter.json)
RUNS = [("FA-jeanzay-600e42c4", "trial_2268", "high"), ("FA-jeanzay-bbff8628", "trial_2403", "low"),
        ("FA-jeanzay-0b4f5e66", "trial_2300", "low"), ("FA-jeanzay-6ffd4f3b", "trial_2256", "high"),
        ("FA-jeanzay-c0deb46a", "trial_2319", "low"), ("FA-jeanzay-358a7f55", "trial_2192", "low")]

SITE_STEPS = r'''
import json, numpy as np, sys
out = {}
for t in sys.argv[1:]:
    z = np.load("runs/zng1_slim_lr_search/%s/train_steps.npz" % t)
    s, g, l, lr = z["step"], z["grad_norm"], z["loss"], z["lr"]
    nb = len(s) // 1000
    blk = lambda a, f: [float(f(a[i * 1000:(i + 1) * 1000])) for i in range(nb)]
    out[t] = {"step": [int(s[(i + 1) * 1000 - 1]) for i in range(nb)], "loss_med": blk(l, np.nanmedian),
              "loss_max": blk(l, np.nanmax), "gn_med": blk(g, np.nanmedian), "gn_max": blk(g, np.nanmax),
              "lr": blk(lr, np.mean), "n_nonfinite": int((~np.isfinite(l)).sum())}
print("STEPS " + json.dumps(out))
'''


def steps():
    from analysis.common.readers import site_python
    d = site_python(SITE_STEPS, [t for _, t, _ in RUNS], "STEPS", site="jeanzay")
    curves = json.load(open(os.path.join(HERE, "data", "kit_curves_zng123_search.json")))["zng1_slim_lr_search"]
    by_dir = {t["run_dir"].rsplit("/", 1)[1]: t for t in curves["trials"]}
    res = {}
    for rid, t, grp in RUNS:
        log = subprocess.run(["site", "logs", rid, "-n", "100000"], capture_output=True, text=True).stdout
        nll = [(int(m.group(2)), float(m.group(1))) for m in re.finditer(r"Val loss: (\S+) \| step (\d+)", log)]
        c = by_dir[t]
        res[rid] = dict(d[t], trial=t, group=grp, lr_peak=c["hp"]["training.lr"], val_loss=c["val_loss"],
                        val_nll=nll, val_mse=c["val"], train_mse=c["train"], curve_steps=c["steps"])
    json.dump(res, open(OUT, "w"))
    for rid, r in res.items():
        print(rid, r["group"], r["lr_peak"], "nonfinite", r["n_nonfinite"], "val_nll last", r["val_nll"][-1])


# events: each run's sigma_stage/preds_<split>.npz (mu frozen at the best checkpoint, sigma after the sigma stage; the
# same per-event values as the CC re-read FA-ccin2p3-8544794c, whose val MSE equals the run's own to 5 digits) matched
# to its pool row (kit_hardps.role_rows). Delta = ln(|M|^2_pred/|M|^2_true); sigma_Delta = sigma (standardized) times
# Delta / (pred - truth), the target's standardization in ln units. y_min = min_{i<j, not the beams} 2|p_i.p_j|/s.
SITE_EVENTS = r'''
import json, sys, numpy as np
sys.path.insert(0, ".")
from tools import kit_hardps as kh
NAME = "kit_uq2_zg__me2"
N = {"val": 100000, "train": 1000000}
ymin, out = {}, {}
for role, n in N.items():
    rows = kh.role_rows(NAME, role, n); P = rows[:, :16].reshape(-1, 4, 4)
    G = P[:, :, None, 0] * P[:, None, :, 0] - (P[:, :, None, 1:] * P[:, None, :, 1:]).sum(-1)
    s = G[:, 0, 0] + G[:, 1, 1] + 2 * G[:, 0, 1]
    iu = np.triu_indices(4, 1); y = 2 * np.abs(G[:, iu[0], iu[1]]) / s[:, None]
    ymin[role] = np.where((iu[0] == 0) & (iu[1] == 1), np.inf, y).min(1)
lyv = np.log10(ymin["val"]); EDGES = np.quantile(lyv, np.linspace(0, 1, 11)); EDGES[-1] += 1e-9
rng = np.random.default_rng(0); SUB = rng.choice(100000, 4000, replace=False)
top = {}
for t in sys.argv[1:]:
    out[t] = {}
    for role in N:
        z = np.load("runs/zng1_slim_lr_search/%s/sigma_stage/preds_%s.npz" % (t, role))
        r = (z["pred"] - z["truth"]).ravel(); sg = z["sigma"].ravel(); row = z["pool_row"]
        d = np.log(z["raw_pred"].ravel() / z["raw_truth"].ravel())
        k = np.abs(r) > 1e-12; scale = d[k] / r[k]
        sc = float(np.median(scale)); sd = sg * sc; ly = np.log10(ymin[role][row])
        d2 = d ** 2; srt = np.sort(d2)[::-1]; cum = np.cumsum(srt) / srt.sum()
        top_share = {f: float(cum[max(int(f * len(d)) - 1, 0)]) for f in (0.001, 0.01, 0.1)}
        rec = {"n": int(len(d)), "mse_std": float(np.mean(r ** 2)), "mse_ln": float(d2.mean()),
               "lnmed": float(np.median(np.abs(d))), "scale": sc, "scale_spread": float(np.ptp(np.quantile(scale, [.01, .99])) / sc),
               "nll": float(np.mean(0.5 * (r / sg) ** 2 + np.log(sg))), "pull2": float(np.mean((r / sg) ** 2)),
               "sigma_med": float(np.median(sd)), "top_share": top_share}
        if role == "val":
            b = np.clip(np.digitize(ly, EDGES) - 1, 0, 9)
            rec["ymin_bins"] = [{"lo": float(EDGES[i]), "hi": float(EDGES[i + 1]), "x": float(np.median(ly[b == i])),
                                 "mse_ln": float(d2[b == i].mean()), "lnmed": float(np.median(np.abs(d[b == i]))),
                                 "sigma_med": float(np.median(sd[b == i])), "share": float(d2[b == i].sum() / d2.sum())}
                                for i in range(10)]
            qe = np.quantile(sd, np.linspace(0, 1, 11)); qe[-1] *= 1 + 1e-9
            c = np.clip(np.digitize(sd, qe) - 1, 0, 9)
            rec["sigma_bins"] = [{"x": float(np.median(sd[c == i])), "mse_ln": float(d2[c == i].mean()),
                                  "share": float(d2[c == i].sum() / d2.sum()), "ly_med": float(np.median(ly[c == i]))}
                                 for i in range(10)]
            o = np.argsort(row); rr = row[o]
            top[t] = set(rr[np.argsort(d2[o])[::-1][:1000]].tolist())
            rec["sub"] = {"ly": ly[o][SUB].tolist(), "absd": np.abs(d[o][SUB]).tolist(), "sigma": sd[o][SUB].tolist()}
            rec["top1000_ly_med"] = float(np.median(ly[np.argsort(d2)[::-1][:1000]]))
            rec["corr_absd_sigma_spearman"] = float(np.corrcoef(np.argsort(np.argsort(np.abs(d))), np.argsort(np.argsort(sd)))[0, 1])
        out[t][role] = rec
ts = sys.argv[1:]
out["top1000_overlap"] = {a + "|" + b: len(top[a] & top[b]) / 1000 for i, a in enumerate(ts) for b in ts[i + 1:]}
out["ymin_edges"] = EDGES.tolist()
print("EVENTS " + json.dumps(out))
'''


def events():
    from analysis.common.readers import site_python
    d = site_python(SITE_EVENTS, [t for _, t, _ in RUNS], "EVENTS", site="jeanzay", job=False)
    path = os.path.join(HERE, "data", "zng_split_events.json")
    d["runs"] = [{"rid": rid, "trial": t, "group": g} for rid, t, g in RUNS]
    json.dump(d, open(path, "w"))
    for rid, t, g in RUNS:
        v, tr = d[t]["val"], d[t]["train"]
        print(rid, t, g, "val mse_ln %.3g lnmed %.3g sigma_med %.3g nll %.3f pull2 %.3g top1%% %.2f | train mse_ln %.3g"
              % (v["mse_ln"], v["lnmed"], v["sigma_med"], v["nll"], v["pull2"], v["top_share"][0.01] if 0.01 in v["top_share"] else v["top_share"]["0.01"], tr["mse_ln"]))


def fig():
    """Three panels on the validation events, one arm per run named by its peak lr (the only setting that differs):
    median |Delta| and <Delta^2> per y_min decile, and <Delta^2> per decile of the trained sigma_Delta against
    <Delta^2> = sigma_Delta^2. The two runs whose search objective ended ~2e-7: warm, filled; the four ~1e-9: cool, open."""
    d = json.load(open(os.path.join(HERE, "data", "zng_split_events.json")))
    sty = {"trial_2268": ("vermillion", "o", False), "trial_2256": ("orange", "s", False),
           "trial_2403": ("blue", "o", True), "trial_2300": ("sky", "s", True),
           "trial_2319": ("green", "^", True), "trial_2192": ("#332288", "D", True)}
    lr = {r["trial"]: r["lr_peak"] for r in json.load(open(OUT)).values()}
    order = sorted(sty, key=lambda t: lr[t])   # by peak lr: the two high runs sit among the low ones
    arms, recs = {}, []
    for t in order:
        m, e = ("%.3e" % lr[t]).split("e")
        c, mk, op = sty[t]
        arms[t] = {"label": r"$\eta_{\rm peak}=%s\times10^{%d}$" % (m, int(e)), "color": c, "marker": mk, "open": op}
        v = d[t]["val"]
        recs += [{"panel": 0, "arm": t, "x": b["x"], "y": b["lnmed"]} for b in v["ymin_bins"]]
        recs += [{"panel": 1, "arm": t, "x": b["x"], "y": b["mse_ln"]} for b in v["ymin_bins"]]
        recs += [{"panel": 2, "arm": t, "x": float(np.log10(b["x"])), "y": b["mse_ln"]} for b in v["sigma_bins"]]
    xs = [r["x"] for r in recs if r["panel"] == 2]
    arms["calib"] = {"label": r"$\langle\Delta^2\rangle=\sigma_\Delta^2$", "color": "grey", "marker": None, "line": "--"}
    recs += [{"panel": 2, "arm": "calib", "x": x, "y": 10 ** (2 * x)} for x in np.linspace(min(xs), max(xs), 20)]
    D = r"\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})"
    lim = lambda i, up=1.0: [min(r["y"] for r in recs if r["panel"] == i) / 1.5,
                             max(r["y"] for r in recs if r["panel"] == i) * 1.5 * up]
    xy = r"$\log_{10}y_{\min}$, $y_{\min}=\min_{i<j}2|p_i\cdot p_j|/\hat s$"
    spec = {"kind": "panels", "out": "analysis/preproc_settle/figs/zng_split_anatomy", "records": recs, "arms": arms,
            "sharey": False, "yscale": "log", "process": None, "legend_panel": 2, "legend": "upper left", "room": True, "legend_pt": "min",
            "ncols": 1,
            "panels": [{"label": r"$q\bar q\to Zg$", "xlabel": xy, "ylabel": r"$\mathrm{med}\,|\Delta|$, $%s$" % D,
                        "ylim": lim(0)},
                       {"label": r"$q\bar q\to Zg$", "xlabel": xy, "ylabel": r"$\langle\Delta^2\rangle$", "ylim": lim(1)},
                       {"label": r"$q\bar q\to Zg$", "xlabel": r"$\log_{10}\sigma_\Delta$",
                        "ylabel": r"$\langle\Delta^2\rangle$", "ylim": lim(2)}]}
    path = os.path.join(HERE, "data", "zng_split_anatomy.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    os.system(f"{sys.executable} {os.path.join(ROOT, 'tools', 'plot.py')} {path}")


if __name__ == "__main__":
    import numpy as np
    {"steps": steps, "events": events, "fig": fig}[sys.argv[1]]()
