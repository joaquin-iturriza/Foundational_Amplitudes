"""The read of loop_r's matched tests (plan loop_r steps 2 and 3; step 12's threshold contrast on step 2's V/B arm):
per process, arm, D_train = 10^(k/2) and seed, median |ln(|V_pred|/|V_true|)| over the 5000 test events (bulk) and in 12
equal-count bins of each process's region variable, MSE(ln|V|) beside it. V_true is the pool's stored V on the
event's pool row and V_pred the run's raw V/B prediction times the pool's exact Born (analysis/loop_transfer_uudd/
transfer_read.py collect), never eval_delta's raw_truth, which is the sign head's abslog floor on ~1% of the events.

    python analysis/loop_r/matched.py collect --step 2|3   # Jean Zay CPU job (call again to read): data/matched.npz
    python analysis/loop_r/matched.py read --step 2|3      # data/matched_step<N>.json (and step 12's contrast)

Comparison of arm A against arm B in one region (designs of 2026-12-05 04:35 and 01:39): r_D = ln(m_A,D / m_B,D), m =
the 3-seed median; s_D = the larger of the two arms' seed spreads ln(max/min); A better when mean_D r_D < -mean_D s_D,
worse when > +mean_D s_D, else level.
"""
import argparse, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault("LTR_FAM", "ltumk_loopr_")   # transfer_read's npz suffix: data/transfer_read_loopr.npz
sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_transfer_uudd"))
import transfer_read as T  # noqa: E402

KS = (4, 5, 6, 7, 8)
SEEDS = (42, 43, 44)
STEPS = {"2": {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), "arms": ("vb", "vbk"),
               "pairs": (("vbk", "vb"),)},
         "3": {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbk", "vbks"),
               "pairs": (("vbk", "vb"), ("vbks", "vb"), ("vbks", "vbk"))}}
OUT = os.path.join(HERE, "data", "matched_step%s.json")
W, N = (335.0, 355.0), ((295.0, 335.0), (355.0, 395.0))          # step 12: 2 m_t window and its neighbours (GeV)
WC, NC = (585.0, 605.0), ((545.0, 585.0), (605.0, 645.0))        # its control, no internal threshold


def tag(step, arm, proc, k, s):
    return f"runs__lr_m{step}_{arm}_{proc}_d{k}_s{s}"


def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def regions(proc, mom, pdg):
    """{name: per-event variable} of the process's limits (invariants of the stored momenta)."""
    p = mom
    s = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    out = {"sqrt_shat": np.sqrt(s)}
    if proc == "uubar_ddbar_qcdborn_nlo":
        t, u = dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]), dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3])
        out["min_sij_over_s"] = np.minimum(np.abs(t), np.abs(u)) / s
    elif proc == "uubar_ZZ_nlo":
        out["ln_s_over_t"] = np.log(s / np.abs(dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])))
    elif proc == "gg_ttbar_nlo":
        m2 = dot(p[:, 2], p[:, 2])
        out["beta"] = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None))
    elif proc in ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"):
        g = int(np.flatnonzero(np.asarray(pdg) == 21)[0])
        out["x_g"] = 2 * dot(p[:, g], p[:, 0] + p[:, 1]) / s
    return out


def equal_count(x, ad, n=12):
    e = np.quantile(x, np.linspace(0, 1, n + 1))
    i = np.clip(np.digitize(x, e[1:-1]), 0, n - 1)
    return [float(np.median(x[i == b])) for b in range(n)], [float(np.median(ad[i == b])) for b in range(n)]


def window_med(x, ad, w):
    m = np.zeros(len(x), bool)
    for lo, hi in (w if isinstance(w[0], tuple) else (w,)):
        m |= (x >= lo) & (x < hi)
    return float(np.median(ad[m])), int(m.sum())


def collect(step):
    st = STEPS[step]
    args = [f"{tag(step, a, p, k, s)}@{p}" for p in st["procs"] for a in st["arms"] for k in KS for s in SEEDS]
    env = dict(os.environ, LTR_SITE=os.environ.get("LTR_SITE", "jeanzay"))
    subprocess.run([sys.executable, T.__file__, "collect", *args], check=True, env=env)


def compare(cells, a, b, key):
    """The design's pooled-over-D comparison of arm a against arm b on cells[arm][k][key] = {seed: value}."""
    r, sp = [], []
    for k in KS:
        A, B = cells.get(a, {}).get(k, {}).get(key), cells.get(b, {}).get(k, {}).get(key)
        if not A or not B or len(A) < 3 or len(B) < 3:
            continue
        r.append(np.log(np.median(list(A.values())) / np.median(list(B.values()))))
        sp.append(max(np.log(max(v.values()) / min(v.values())) for v in (A, B)))
    if not r:
        return None
    mr, ms = float(np.mean(r)), float(np.mean(sp))
    return {"mean_r": mr, "mean_s": ms, "n_D": len(r),
            "verdict": f"{a} better" if mr < -ms else f"{a} worse" if mr > ms else "level"}


def read(step):
    z = np.load(T.NPZ)
    st = STEPS[step]
    res = {"src": f"analysis/loop_r/matched.py read --step {step}", "procs": {}, "missing": []}
    for proc in st["procs"]:
        cells = {}   # arm -> k -> key -> {seed: value}
        bins = {}
        for a in st["arms"]:
            for k in KS:
                for s in SEEDS:
                    t = tag(step, a, proc, k, s)
                    if f"{t}/vt" not in z.files:
                        res["missing"].append(t)
                        continue
                    assert str(z[f"{t}/raw"]) == "V/B", (t, str(z[f"{t}/raw"]))
                    vt, vp, b = z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"]
                    ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
                    c = cells.setdefault(a, {}).setdefault(k, {})
                    m = T.measures(vt, vp, b)
                    c.setdefault("bulk", {})[s] = m["med_abs_ln"]
                    c.setdefault("mse_ln", {})[s] = m["mse_ln"]
                    reg = regions(proc, z[f"{t}/mom"], z[f"{t}/pdg"])
                    for rn, x in reg.items():
                        xs, meds = equal_count(x, ad)
                        bins.setdefault(rn, xs)
                        for i, v in enumerate(meds):
                            c.setdefault(f"{rn}/{i}", {})[s] = v
                    if step == "2" and proc == "uubar_ddbar_qcdborn_nlo" and a == "vb":   # step 12's contrast
                        # read with and without the events whose truth was the sign head's abslog floor (|V/B| below
                        # the train pool's 1% quantile), which pile up where V/B crosses zero, near 2 m_t
                        fl = np.asarray(z[f"{t}/floored"], bool)
                        for sfx, keep in (("", np.ones(len(ad), bool)), ("_nofloor", ~fl)):
                            x, a_ = reg["sqrt_shat"][keep], ad[keep]
                            (mw, nw), (mn, nn) = window_med(x, a_, W), window_med(x, a_, N)
                            (mwc, _), (mnc, _) = window_med(x, a_, WC), window_med(x, a_, NC)
                            c.setdefault("ln_rho" + sfx, {})[s] = float(np.log(mw / mn))
                            c.setdefault("ln_rho_C" + sfx, {})[s] = float(np.log(mwc / mnc))
                            c.setdefault("n_W_N" + sfx, {})[s] = [nw, nn]
                        x = reg["sqrt_shat"]
                        c.setdefault("n_floored_W_N_C", {})[s] = [int((fl & m).sum()) for m in (
                            (x >= W[0]) & (x < W[1]), ((x >= N[0][0]) & (x < N[0][1])) | ((x >= N[1][0]) & (x < N[1][1])),
                            (x >= WC[0]) & (x < WC[1]))]
                        e = np.arange(245.0, 446.0, 10.0)
                        i = np.digitize(x, e) - 1
                        for j in range(len(e) - 1):
                            c.setdefault(f"shat10/{j}", {})[s] = float(np.median(ad[i == j])) if (i == j).any() else None
        keys = sorted({key for a in cells for k in cells[a] for key in cells[a][k]
                       if not key.startswith(("ln_rho", "n_W_N", "n_floored", "shat10/"))})
        comp = {f"{a}_vs_{b}": {key: compare(cells, a, b, key) for key in keys} for a, b in st["pairs"]}
        out = {"bins_x": bins, "comparison": comp,
               "cells": {a: {str(k): v for k, v in d.items()} for a, d in cells.items()}}
        if step == "2" and proc == "uubar_ddbar_qcdborn_nlo" and "vb" in cells:
            out["step12"] = {"n_floored_W_N_C": {f"d{k}/s{s}": v for k in KS
                                                 for s, v in cells["vb"].get(k, {}).get("n_floored_W_N_C", {}).items()}}
            for sfx in ("", "_nofloor"):
                lr = [v for k in KS for v in cells["vb"].get(k, {}).get("ln_rho" + sfx, {}).values()]
                lc = [v for k in KS for v in cells["vb"].get(k, {}).get("ln_rho_C" + sfx, {}).values()]
                if lr and lc:
                    half = float((np.quantile(lc, 0.84) - np.quantile(lc, 0.16)) / 2)
                    d = float(np.median(lr) - np.median(lc))
                    out["step12"]["all" if not sfx else "floor_left_out"] = {
                        "n_runs": len(lr), "median_ln_rho": float(np.median(lr)), "median_ln_rho_C": float(np.median(lc)),
                        "noise_half_width": half, "raised": d > half}
            # YES (step 5 goes) only when raised with the floored events left out too (design reviewer's FIX, 2026-12-05)
            out["step12"]["verdict"] = ("raised at 2 m_t" if all(out["step12"].get(k, {}).get("raised")
                                                                 for k in ("all", "floor_left_out")) else "not raised")
        res["procs"][proc] = out
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT % step, "w"), indent=1)
    for proc, o in res["procs"].items():
        for pair, d in o["comparison"].items():
            bulk = d.get("bulk")
            print(f"{proc} {pair} bulk: {bulk}")
            worse = [key for key, v in d.items() if v and v["verdict"].endswith("worse")]
            print(f"   regions worse: {worse}")
        if "step12" in o:
            print(f"{proc} step 12: {o['step12']}")
    print(f"missing {len(res['missing'])}: {res['missing'][:6]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("collect", "read"))
    ap.add_argument("--step", choices=STEPS, required=True)
    a = ap.parse_args()
    collect(a.step) if a.what == "collect" else read(a.step)
