"""ft_edge step 22 Part A, the descriptive reads (A0, A1-A2 of step22_design.txt revisions 3-4; the outcome is the
one-step probe's, not these). Arms as fig. ft_edge_s21_traj (S, SPatS, SP, LP, C; T = 8500 and 34000), seeds as the
geometric mean with the lowest and highest seed as its band (D254).
  outputs  A1-A2 from data/step22_outputs.json (trajectory.py --outputs-only on the kept checkpoints): the mean output's
           spread over the target's, its rms change per step in target units, that change over the residual left at the
           previous checkpoint and its cosine with -residual, the head's mean-row norm, along k/T. SPatS at 8500 kept no
           checkpoints (step 11): absent there. Reads failing the proxy check (|med_r - stored GPU med_r|/stored > 1e-3)
           are drawn and listed apart (proxy_failed): no outcome rests on them.
  blocks   A0 from the trajectory reads at k = T and k/T = 0.221: per block l the val median of a ridge read-out on that
           block's output, its CKA against the parent (fine-tunes) or the run's own step 0 (scratch), its weight distance
           |theta_l(k) - theta_l(0)|/|theta_l(0)|; and the val median along theta(a) = (1 - a) theta_0 + a theta_sel.
  swap     A0: the val median of the first step checkpoint's head on the body at k and of the head at k on that body,
           each over the run's own val median at k, along k/T.
  early_sel  every run whose selected checkpoint scores best_over_final > 1.05 (s21_read.json), stated, no figure.
    python3 analysis/ft_edge/s22_read.py   -> figs/ft_edge_s22_{outputs,blocks,interp,swap}.{png,pdf}, data/s22_read.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s21_read as S  # noqa: E402
from s21_fig import LAB  # noqa: E402

gm = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)
PROXY = 1e-3   # source: step22_design.txt revision 3, the proxy check
HOR = ((8500, lambda a: S.ONE_X[a]), (34000, lambda a: ("21", a)))
BL = [f"b{i}" for i in range(8)]
OUTQ = (("out_std", r"$\sigma(f)/\sigma(\ln V/B)$", "linear", lambda s: s["out_std"] / s["target_std"]),
        ("d_out", r"$\mathrm{rms}\,\Delta f/(k-k')$", "log", lambda s: s.get("d_out_rms_per_step")),
        ("d_over_r", r"$\mathrm{rms}\,\Delta f\,/\,\mathrm{rms}\,r(k')$", "log", lambda s: s.get("d_out_over_r_prev")),
        ("cos", r"$\cos(\Delta f,\,-r(k'))$", "linear", lambda s: s.get("cos_d_out_neg_r_prev")),
        ("mu_row", r"$|w_\mu|$, the head's mean row", "log", lambda s: s["mu_row_norm"]))


def outputs(st, arm):
    """{seed: {step: row}} of the output reads; None when the arm kept no checkpoints at that horizon"""
    d = json.load(open(os.path.join(HERE, "data", "step22_outputs.json")))
    by = {v["run_dir"].split("Foundational_Amplitudes/")[-1]: v for v in d.values()}
    out = {r["seed"]: {s["step"]: s for s in by[r["run_dir"]]["steps"]}
           for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json")))
           if r["arm"] == arm and r["target"] == "ee_ttbar_nlo" and r["run_dir"] in by}
    return out or None


def arms_spec():
    arms = {}
    for a in S.ARMS:
        arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
    return arms


def plot(name, panels, rec, xscale, ncols):
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s22_{name}", "arms": arms_spec(), "records": rec,
            "sharey": False, "ncols": ncols, "legend_spare": True, "spare_h_mult": 0.7, "xscale": xscale,
            "panels": panels, "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", f"s22_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def add(rec, claims, p, a, x, v, key):
    v = [u for u in v if u is not None]
    if not v:
        return
    claims.setdefault(key, {}).setdefault(a, {})[f"{x:.3g}"] = r3(gm(v)) if min(v) > 0 else r3(float(np.mean(v)))
    if min(v) <= 0:   # a cosine below 0: no geometric mean; the seed mean, its band the seed range
        rec += [{"panel": p, "arm": a, "x": x, "y": float(np.mean(v))}, {"panel": p, "arm": a + "b", "x": x, "lo": min(v), "hi": max(v)}]
    else:
        rec += [{"panel": p, "arm": a, "x": x, "y": gm(v)}, {"panel": p, "arm": a + "b", "x": x, "lo": min(v), "hi": max(v)}]


def fig_outputs(out):
    rec, panels, claims, failed = [], [], {}, []
    for row, (T, src) in enumerate(HOR):
        for j, (key, ylab, ysc, f) in enumerate(OUTQ):
            p = row * len(OUTQ) + j
            panels.append({"label": f"$T={T}$", "ylabel": ylab, "yscale": ysc, "xlabel": r"$k/T$, $k$ the step",
                           "vlines": [0.1], **({"hlines": [1]} if key == "out_std" else {}), **({"hlines": [0]} if key == "cos" else {})})
            for a in S.ARMS:
                o = outputs(*src(a))
                if o is None:
                    continue
                ks = sorted(set.intersection(*(set(s) for s in o.values())) - {0})
                for k in ks:
                    if j == 0:
                        failed += [{"arm": a, "T": T, "seed": sd, "step": k, "rel": r3(o[sd][k]["cpu_gpu_rel"])}
                                   for sd in o if (o[sd][k].get("cpu_gpu_rel") or 0) > PROXY]
                    add(rec, claims, p, a, k / T, [f(o[sd][k]) for sd in o], f"{key}|{T}")
    plot("outputs", panels, rec, "log", len(OUTQ))
    out["outputs"], out["proxy_failed"] = claims, failed


def fig_blocks(out):
    rec, panels, claims = [], [], {}
    Q = (("refit", r"$\mathrm{med}_{\rm val}|\ln r|$, ridge on block $\ell$", "log", lambda s, b: s["refit_blocks"][b]),
         ("cka", r"CKA of block $\ell$ against $\theta_0$'s", "linear", lambda s, b: s["cka"][b]),
         ("dist", r"$|\theta_\ell(k)-\theta_\ell(0)|/|\theta_\ell(0)|$", "log", lambda s, b: s["dist_rel"]["block" + b[1:]]))
    rows = [(T, src, kt) for T, src in HOR for kt in (0.221, 1.0)]
    nc = len(Q)
    for row, (T, src, kt) in enumerate(rows):
        for j, (key, ylab, ysc, f) in enumerate(Q):
            p = row * nc + j
            panels.append({"label": f"$T={T}$, $k/T={kt:g}$", "ylabel": ylab, "yscale": ysc,
                           "xlabel": r"$\ell$, the block's depth (0 first)"})
            for a in S.ARMS:
                tr = S.traj(*src(a))
                rows_k = [S.at_kt(s, kt, T)[0] for s in tr.values()]
                if not all("refit_blocks" in s for s in rows_k):   # step 11's reads (SPatS at 8500) predate the block reads
                    continue
                for i, b in enumerate(BL):
                    add(rec, claims, p, a, float(i), [f(s, b) for s in rows_k], f"{key}|{T}|{kt:g}")
    plot("blocks", panels, rec, "linear", nc)
    out["blocks"] = claims


def fig_interp(out):
    rec, panels, claims = [], [], {}
    for row, (T, src) in enumerate(HOR):
        panels.append({"label": f"$T={T}$", "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$ at $\theta(a)$", "yscale": "log",
                       "xlabel": r"$a$, $\theta(a)=(1-a)\theta_0+a\,\theta_{\rm sel}$"})
        for a in S.ARMS:
            st, arm = src(a)
            t = json.load(open(os.path.join(HERE, "data", f"step{st}_traj.json")))
            runs = [r for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json")))
                    if r["arm"] == arm and r["target"] == "ee_ttbar_nlo" and t.get(r["run_dir"], {}).get("interp")]
            for i, pt in enumerate(t[runs[0]["run_dir"]]["interp"]):
                add(rec, claims, row, a, pt["alpha"], [t[r["run_dir"]]["interp"][i]["val_med_r"] for r in runs], f"interp|{T}")
    plot("interp", panels, rec, "linear", 3)   # two panels and the legend box
    out["interp"] = claims


def fig_swap(out):
    rec, panels, claims = [], [], {}
    Q = (("head_k1_body_k", r"$\mathrm{med}|\ln r_{{\rm h}(k_1){\rm b}(k)}|/\mathrm{med}|\ln r(k)|$"),
         ("head_k_body_k1", r"$\mathrm{med}|\ln r_{{\rm h}(k){\rm b}(k_1)}|/\mathrm{med}|\ln r(k)|$"))
    for row, (T, src) in enumerate(HOR):
        for j, (key, ylab) in enumerate(Q):
            p = row * len(Q) + j
            panels.append({"label": f"$T={T}$", "ylabel": ylab, "yscale": "log", "xlabel": r"$k/T$, $k$ the step",
                           "vlines": [0.1], "hlines": [1]})
            for a in S.ARMS:
                tr = S.traj(*src(a))
                ks = sorted(set.intersection(*(set(s) for s in tr.values())))
                for k in ks:
                    v = [s[k]["swap"][key] / s[k]["val"]["med_r"] for s in tr.values() if "swap" in s[k]]
                    if len(v) == len(tr):
                        add(rec, claims, p, a, k / T, v, f"{key}|{T}")
    plot("swap", panels, rec, "log", 2 * len(Q) + 1)   # one row and the legend box (two of two left no spare cell)
    out["swap"] = claims


def main():
    out = {"early_sel": json.load(open(os.path.join(HERE, "data", "s21_read.json")))["early_sel"]}
    fig_outputs(out)
    fig_blocks(out)
    fig_interp(out)
    fig_swap(out)
    json.dump(out, open(os.path.join(HERE, "data", "s22_read.json"), "w"), indent=1)
    print("proxy_failed", out["proxy_failed"])


if __name__ == "__main__":
    main()
