"""Which limits of the one-loop e+e- -> t t~ virtual survive in V/B (kit_benchmark, Joaquin 2026-12-04: "Perhaps there
is still some merit to having a particular preprocessing that handles the limits for one loop processes that survive
after V/B, if there are any"). Truth only, the KIT file's own events: every hard_test stratum and bulk_test, V the
finite virtual and B the Born of the same event (the file stores both per event).

    python tools/kit_vb_limits.py collect    # CPU job on CC (the KIT data stays there) -> backups/kit_2026-12-04/kit_vb_limits.json (gitignored)
    python tools/kit_vb_limits.py plot       # tools/plot.py specs -> backups/kit_2026-12-04/vb_limits/vb_{threshold,sudakov}
    python tools/kit_vb_limits.py summary    # the exponents (last line JSON)

Per bin of log10 beta and of sqrt s (5 bins a decade): median and 16/84% quantiles of V/B, V and B and the fraction
of negative values."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# KIT truth is confidential (D787): its quantiles and their plot specs stay in the gitignored backups/ dir, never tracked
OUT = os.path.join(ROOT, "backups/kit_2026-12-04/kit_vb_limits.json")
FIGS = os.path.join(ROOT, "backups/kit_2026-12-04/vb_limits")

SITE = r'''
import json, sys
import numpy as np
from tools import kit_hardps as kh
stem, PD = "ee_tt", 5
def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
V, B, beta, rs, mt = [], [], [], [], []
for split in ("hard_test", "bulk_test"):
    for st in kh.strata(stem, split):
        v = kh.stratum_rows(stem, "virt_finite", split, st); b = kh.stratum_rows(stem, "born", split, st)
        assert v.shape == b.shape and np.array_equal(v[:, :-1], b[:, :-1]), f"{split}/{st}: V and B rows differ"
        p = v[:, :16].reshape(-1, 4, 4); P = p[:, 0] + p[:, 1]; s = dot(P, P)
        V.append(v[:, -1]); B.append(b[:, -1]); rs.append(np.sqrt(s)); mt.append(np.sqrt(np.abs(dot(p[:, 2], p[:, 2]))))
        beta.append(np.sqrt(np.clip(1 - 4 * dot(p[:, 2], p[:, 2]) / s, 1e-30, None)))
V, B, beta, rs, mt = map(np.concatenate, (V, B, beta, rs, mt))
def binned(u):
    lu = np.log10(u); e = np.arange(np.floor(lu.min() * PD) / PD, lu.max() + 1.0 / PD, 1.0 / PD)
    i = np.digitize(lu, e) - 1; r = {"x": [], "n": []}
    for k in range(len(e) - 1):
        m = i == k
        if m.sum() < 20:
            continue
        r["x"].append(float(np.median(u[m]))); r["n"].append(int(m.sum()))
        for name, X in (("vb", V[m] / B[m]), ("v", V[m]), ("b", B[m])):
            for q in (16, 50, 84):
                r.setdefault(f"{name}_q{q}", []).append(float(np.percentile(X, q)))
            r.setdefault(f"{name}_neg", []).append(float(np.mean(X < 0)))
    return r
print("VBLIM " + json.dumps({"n": int(V.size), "m_t": float(np.median(mt)), "beta": binned(beta), "sqrts": binned(rs)}))
'''


def collect():
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    d = site_python(SITE, [], "VBLIM", job=True, timeout=1800)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(d, open(OUT, "w"))
    print(json.dumps(summary(d)))


def summary(d):
    """the exponents: threshold d ln|X|/d ln beta over the bins below the bulk's lowest beta; high energy
    d ln|X|/d ln L with L = ln(s/m_t^2) over sqrt s above the bulk's 1739 GeV (2 for a double log, 1 for a single one), and V/B's
    quadratic c2 L^2 + c1 L + c0 there"""
    b, s, mt = d["beta"], d["sqrts"], d["m_t"]
    out = {}
    # the fit ranges are the hard strata beyond the KIT bulk, flat in sqrt s over 353 to 1739 GeV (sec:kit-mc): beta
    # below the bulk's lowest beta (sqrt s = 353 GeV), sqrt s above its highest
    lo = [i for i, x in enumerate(b["x"]) if x < np.sqrt(1 - 4 * mt ** 2 / 353.0 ** 2)]
    hi = [i for i, x in enumerate(s["x"]) if x > 1739.0]
    L = np.log(np.asarray([s["x"][i] for i in hi]) ** 2 / mt ** 2)
    for k in ("vb", "v", "b"):
        yb = np.abs([b[f"{k}_q50"][i] for i in lo])
        out[f"thr_slope_{k}"] = float(np.polyfit(np.log([b["x"][i] for i in lo]), np.log(yb), 1)[0])
        out[f"he_slope_{k}"] = float(np.polyfit(np.log(L), np.log(np.abs([s[f"{k}_q50"][i] for i in hi])), 1)[0])
    out["he_vb_poly_L"] = [float(c) for c in np.polyfit(L, [s["vb_q50"][i] for i in hi], 2)]
    out["thr_beta_times_vb"] = [[b["x"][i], b["x"][i] * b["vb_q50"][i]] for i in lo]
    out["vb_ends"] = {"lowest_beta": [b["x"][0], b["vb_q50"][0]], "highest_sqrts": [s["x"][-1], s["vb_q50"][-1]],
                      "neg_frac_max": max(max(b["vb_neg"]), max(s["vb_neg"]))}
    return out


def plot():
    """one tools/plot.py metric spec per limit: median |X| for X = V/B, V, B against beta and against sqrt s, the
    16-84% quantiles as error bars"""
    import subprocess
    d = json.load(open(OUT))
    os.makedirs(FIGS, exist_ok=True)
    arms = {"vb": {"label": r"$X=V/B$", "color": "blue", "marker": "o"},
            "v": {"label": r"$X=V$", "color": "vermillion", "marker": "s"},
            "b": {"label": r"$X=B$", "color": "green", "marker": "^"}}
    for key, xlab, sx, name in (("beta", r"$\beta=\sqrt{1-4m_t^2/s}$", 1.0, "vb_threshold"),
                                ("sqrts", r"$\sqrt{s}$ [TeV]", 1e-3, "vb_sudakov")):
        r, recs = d[key], []
        for k in arms:
            for i, x in enumerate(r["x"]):
                q = sorted(abs(r[f"{k}_q{p}"][i]) for p in (16, 50, 84))   # |X| quantiles (X of one sign per bin)
                y = abs(r[f"{k}_q50"][i])
                recs.append({"arm": k, "x": x * sx, "y": y, "yerr": [max(y - q[0], 0.0), max(q[2] - y, 0.0)]})
        spec = {"kind": "metric", "out": os.path.join(FIGS, name), "records": recs, "arms": arms, "xscale": "log",
                "yscale": "log", "xlabel": xlab, "ylabel": r"$\mathrm{med}\,|X|$", "process": r"$e^+e^-\to t\bar t$",
                "process_loc": "lower right", "legend": "upper left", "room": True}
        f = os.path.join(FIGS, name + ".spec.json")
        json.dump(spec, open(f, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), f], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot", "summary"])
    a = ap.parse_args()
    if a.cmd == "summary":
        print(json.dumps(summary(json.load(open(OUT)))))
    else:
        {"collect": collect, "plot": plot}[a.cmd]()
