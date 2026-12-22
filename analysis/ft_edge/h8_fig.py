"""ft_edge: the H8 figure, the first 92 steps of step 17's six arms on all D = 3162 training events (data/h8_read.json).
    python3 analysis/ft_edge/h8_fig.py      -> data/h8_fig_spec.json, figs/ft_edge_h8.{png,pdf}
Per arm the median over its three seeds, the band (bars in the last panel) the lowest and highest seed. Step 0 is left
out: it is the rebuilt run before the linear probe (the warmup's lr is 0 at step 0, so step 1 is each run's start).
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from h8_summary import ARM  # noqa: E402
from s17_read import ARMS  # noqa: E402

Y = {"nll": r"$L(k)-L(1)$",
     "ln_sigma": r"$\langle\ln\sigma\rangle$",
     "mse_ln": r"$\langle(\ln((V/B)_{\rm pred}/(V/B)_{\rm true}))^2\rangle$",
     "r2_over_s2": r"$\langle r^2/\sigma^2\rangle$"}
GR = r"$|g_\sigma|\,/\,|g_\mu|$ at step $k$"


def main():
    runs = json.load(open(os.path.join(HERE, "data", "h8_read.json")))["runs"]
    by = {}
    for r in runs:
        assert "error" not in r and "ftedge_s17_" in r["run_dir"], r["run_dir"]
        by.setdefault(ARM[r["run_dir"][-2]], []).append(r)
    assert all(len(v) == 3 for v in by.values()) and set(by) == set(ARMS), {a: len(v) for a, v in by.items()}
    arms = {}
    for a, (lab, c, m) in ARMS.items():
        arms[a] = {"label": lab, "color": c, "marker": m, "ms": 2.5}
        arms[a + "_b"] = {"label": None, "color": c, "band": True}
        arms[a + "_g"] = {"label": None, "color": c, "marker": m, "ms": 3, "line": ""}   # three reads: markers alone
    rec = []
    for p, q in enumerate(Y):
        for a in ARMS:
            for k in sorted({s["step"] for s in by[a][0]["steps"]} - {0}):
                at = lambda r, j: next(s for s in r["steps"] if s["step"] == j)[q]
                v = [at(r, k) - (at(r, 1) if q == "nll" else 0.0) for r in by[a]]   # the loss as its change from the start
                rec += [{"panel": p, "arm": a, "x": k, "y": float(np.median(v))},
                        {"panel": p, "arm": a + "_b", "x": k, "lo": min(v), "hi": max(v)}]
    off = {a: 1.06 ** (i - (len(ARMS) - 1) / 2) for i, a in enumerate(ARMS)}   # dodge in k on the log axis
    for a in ARMS:
        for kb in ("1", "5", "10"):
            v = [r["grad"][kb]["all"]["norm_sigma"] / r["grad"][kb]["all"]["norm_mu"] for r in by[a]]
            m = float(np.median(v))
            rec.append({"panel": 4, "arm": a + "_g", "x": int(kb) * off[a], "y": m, "yerr": [m - min(v), max(v) - m]})
    panels = [{"label": "", "ylabel": Y["nll"], "yscale": "symlog", "ylinthresh": 0.1},
              {"label": "", "ylabel": Y["ln_sigma"], "yscale": "linear"},
              {"label": "", "ylabel": Y["mse_ln"], "yscale": "log"},
              {"label": "", "ylabel": Y["r2_over_s2"], "yscale": "log"},
              {"label": "", "ylabel": GR, "yscale": "log", "xticks": [1, 5, 10], "xticklabels": ["1", "5", "10"]}]
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_h8", "arms": arms, "records": rec,
            "sharey": False, "ncols": 5, "legend_spare": True, "spare_h_mult": 0.5, "xscale": "log",
            "xlabel": "training step $k$", "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": panels}
    p = os.path.join(HERE, "data", "h8_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)




def s18():
    """step 18 beside step 17: the mean trained on its squared error (training.heterosc_mu_only, sigma without
    gradient until the sigma stage; dashed) against the Gaussian NLL (solid), steps 1-92 on all training events.
    python3 analysis/ft_edge/h8_fig.py s18   -> data/h8_s18_fig_spec.json, figs/ft_edge_s18_start.{png,pdf}"""
    from h8_summary import ARM18
    runs = json.load(open(os.path.join(HERE, "data", "h8_read.json")))["runs"]
    r18 = json.load(open(os.path.join(HERE, "data", "h8_read_s18.json")))["runs"]
    by = {}
    for r in runs + r18:
        assert "error" not in r, r["run_dir"]
        a = (ARM if "ftedge_s17_" in r["run_dir"] else ARM18)[r["run_dir"][-2]]
        if a in ("LP", "C", "S", "SP", "LPmu", "Cmu", "Smu", "SPmu"):
            by.setdefault(a, []).append(r)
    assert all(len(v) == 3 for v in by.values()) and len(by) == 8, {a: len(v) for a, v in by.items()}
    from s18_read import ARMS as A18   # step 17's arm names, colours and markers; the squared-error arms dashed, open
    # the legend keys colour (the arm, step 17's name) and line (the loss) apart: eight full names do not fit its box
    arms = {f"key_{a}": {"label": ARMS[a][0], "color": ARMS[a][1], "marker": ARMS[a][2], "ms": 2.5, "key": True}
            for a in ("S", "SP", "C", "LP")}
    # the loss keyed by line and marker fill together, as the arms draw it (cold read 2026-12-22: open markers unkeyed)
    arms["key_nll"] = {"label": "Gaussian NLL", "color": "black", "marker": "o", "ms": 2.5, "key": True}
    arms["key_mse"] = {"label": "mean on its squared error", "color": "black", "marker": "o", "ms": 2.5, "line": "--",
                       "open": True, "key": True}
    for k, (lab, c, m, ls) in A18.items():
        arms[k] = {"label": None, "color": c, "marker": m, "ms": 2.5, "line": ls, **({"open": True} if ls == "--" else {})}
        arms[k + "_b"] = {"label": None, "color": c, "band": True}
    Q = {"med_abs_ln": r"$\mathrm{med}_{\rm train}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
         "mse_ln": r"$\langle\ln^2((V/B)_{\rm pred}/(V/B)_{\rm true})\rangle_{\rm train}$",
         "ln_sigma": r"$\langle\ln\sigma\rangle$"}
    gm = lambda v: float(np.exp(np.mean(np.log(v))))   # seed geometric mean, as s18_read's claims; ln sigma: the mean
    rec = []
    for p, q in enumerate(Q):
        for a in A18:
            for k in sorted({s["step"] for s in by[a][0]["steps"]} - {0}):
                v = [next(s for s in r["steps"] if s["step"] == k)[q] for r in by[a]]
                y = float(np.mean(v)) if q == "ln_sigma" else gm(v)
                if q == "ln_sigma":   # faint bars (panel err_light): a band of SP's seeds (0 to -4) hid every line (cold read 2026-12-22)
                    rec.append({"panel": p, "arm": a, "x": k, "y": y, "yerr": [y - min(v), max(v) - y]})
                else:
                    rec += [{"panel": p, "arm": a, "x": k, "y": y}, {"panel": p, "arm": a + "_b", "x": k, "lo": min(v), "hi": max(v)}]
    # panel 1: the fitted-head fine-tunes' k_r threshold (step-1 median x max(s_1, 2.38), s18_read.start; LP's and
    # LPmu's agree to 3 digits), the line the caption's "leaves the band" reads against (cold read 2026-12-22)
    from s18_read import start, by_arm
    thr = start(by_arm())["LPmu"]["threshold"]
    arms["thr"] = {"label": None, "color": A18["LPmu"][1], "marker": "None", "line": ":", "lw": 1}
    rec += [{"panel": 0, "arm": "thr", "x": x, "y": thr} for x in (1, 92)]
    from s18_read import by_arm   # the whole run: validation median at the 24 read checkpoints (data/step18r_traj.json)
    for a, rs in by_arm().items():
        for k in sorted({s["step"] for s in rs[0]["steps"]} - {0}):
            v = [next(s for s in r["steps"] if s["step"] == k)["val"]["med_r"] for r in rs]
            rec += [{"panel": 3, "arm": a, "x": k, "y": gm(v)}, {"panel": 3, "arm": a + "_b", "x": k, "lo": min(v), "hi": max(v)}]
    for a in A18:   # the first update's line: the training MSE along theta_1 + alpha d_1 over its value at theta_1
        for al in (0.5, 1.0, 2.0):
            v = [next(q["mse"] for q in r["update"]["1"]["all"]["line"] if q["alpha"] == al)
                 / next(s["mse"] for s in r["steps"] if s["step"] == 1) for r in by[a]]
            m = gm(v)
            rec.append({"panel": 4, "arm": a + "_l", "x": al, "y": m, "yerr": [m - min(v), max(v) - m]})
        arms[a + "_l"] = dict(arms[a], label=None)
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s18_start", "arms": arms, "records": rec,
            "sharey": False, "ncols": 6, "legend_spare": True, "xscale": "log", "xlabel": "training step $k$",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower right",
            "panels": [{"label": "", "ylabel": Q["med_abs_ln"], "yscale": "log"},
                       {"label": "", "ylabel": Q["mse_ln"], "yscale": "log"},
                       {"label": "", "ylabel": Q["ln_sigma"], "yscale": "linear", "err_light": True},
                       {"label": "", "ylabel": r"$\mathrm{med}_{\rm val}|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$",
                        "yscale": "log", "vlines": [850]},
                       {"label": "", "ylabel": r"$L_{\rm MSE}(\theta_1+\alpha d_1)/L_{\rm MSE}(\theta_1)$", "yscale": "log",
                        "xlabel": r"$\alpha$ in $\theta_1+\alpha d_1$", "xticks": [0.5, 1, 2],
                        "xticklabels": ["0.5", "1", "2"], "yticks": [1, 2, 4]}]}
    p = os.path.join(HERE, "data", "h8_s18_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


GROUPS = (("embedding_frames", "emb."), ("muon", "Muon"), ("adamw", "AdamW"), ("head_mu", r"$\mu$"),
          ("head_sigma", r"$\sigma$"))   # short: the narrow panel ran "AdamW" into the head rows (cold read 2026-12-22)


def grad():
    """The gradient reads of H8 drawn (words-check 2026-12-22, item 9): per step-17 arm, the cosine between the mean
    and sigma terms' full-batch gradients at steps 1, 5, 10; each term's first-order change g . d over the update
    from that step; and the first update's first-order change of the NLL by parameter group (data/h8_read.json).
    Median over the three seeds, bars the lowest and highest seed (h8_summary's statistic).
    python3 analysis/ft_edge/h8_fig.py grad   -> data/h8_grad_fig_spec.json, figs/ft_edge_h8_grad.{png,pdf}"""
    runs = json.load(open(os.path.join(HERE, "data", "h8_read.json")))["runs"]
    by = {}
    for r in runs:
        assert "error" not in r and "ftedge_s17_" in r["run_dir"], r["run_dir"]
        by.setdefault(ARM[r["run_dir"][-2]], []).append(r)
    assert all(len(v) == 3 for v in by.values()) and set(by) == set(ARMS)
    arms = {a: {"label": lab, "color": c, "marker": m, "ms": 3, "line": ""} for a, (lab, c, m) in ARMS.items()}
    off = {a: 1.08 ** (i - (len(ARMS) - 1) / 2) for i, a in enumerate(ARMS)}   # dodge on the log axis
    rec = []

    def pt(p, a, x, v):
        m = float(np.median(v))
        rec.append({"panel": p, "arm": a, "x": x * off[a], "y": m, "yerr": [m - min(v), max(v) - m]})
    for a in ARMS:
        for kb in ("1", "5", "10"):
            pt(0, a, int(kb), [r["grad"][kb]["all"]["cos_mu_sigma"] for r in by[a]])
            pt(1, a, int(kb), [r["update"][kb]["all"]["gmu_dot_d"] for r in by[a]])
            pt(2, a, int(kb), [r["update"][kb]["all"]["gsigma_dot_d"] for r in by[a]])
        for j, (gk, _) in enumerate(GROUPS):   # categories 10x apart, arms 1.25x apart (pt's 1.08 included; cold read: overlapping marks)
            pt(3, a, 10 ** j * off[a] ** (np.log(1.25) / np.log(1.08) - 1), [r["update"]["1"][gk]["gnll_dot_d"] for r in by[a]])
    kt = {"xticks": [1, 5, 10], "xticklabels": ["1", "5", "10"]}
    lt = 1e-5   # symlog's linear range: below the smallest first-order change the text reads (7.2e-5)
    yt = {"yticks": [-1e3, -10.0, -0.1, -1e-3, -1e-5, 0.0, 1e-5, 1e-3, 0.1]}
    # powers of ten written as such (cold read 2026-12-22: "1e-05" read as code)
    pw = lambda t: "$0$" if t == 0 else "$%s10^{%d}$" % ("-" if t < 0 else "", round(np.log10(abs(t))))
    yt["yticklabels"] = [pw(t) for t in yt["yticks"]]
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_h8_grad", "arms": arms, "records": rec,
            "sharey": False, "ncols": 5, "legend_spare": True, "xscale": "log", "xlabel": "training step $k$",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": [{"label": "", "ylabel": r"$\cos(g_\mu, g_\sigma)$ at step $k$", "yscale": "linear", **kt},
                       {"label": "", "ylabel": r"$g_\mu\cdot d_k$", "yscale": "symlog", "ylinthresh": lt, **kt, **yt},
                       {"label": "", "ylabel": r"$g_\sigma\cdot d_k$", "yscale": "symlog", "ylinthresh": lt, **kt, **yt},
                       {"label": "", "ylabel": r"$g_{\rm NLL}\cdot d_1$ in the group", "yscale": "symlog", "ylinthresh": lt, **yt,
                        "xlabel": r"parameter group (head rows $\mu$, $\sigma$)", "xticks": [10 ** j for j in range(len(GROUPS))],
                        "xticklabels": [("\n" if j % 2 else "") + n for j, (_, n) in enumerate(GROUPS)]}]}   # staggered: the narrow panel ran them together
    p = os.path.join(HERE, "data", "h8_grad_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    {"s18": s18, "grad": grad}.get(sys.argv[1] if sys.argv[1:] else "", main)()
