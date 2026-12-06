"""Why does K track V/B on KIT and not on our pools? (Joaquin 2026-12-06, D854: "Still, there is clearly something lt
working with the K factor, you need to investigate kt and iterate to get something that works")
Truth only, no model. collect: one CC CPU job sends home, per pool, NMAX test rows (momenta, PDG ids, signed V/B = stored
target over its Born sidecar, as experiment.py init_data) and each pool's generation metadata (the sidecar identity and
any pool .json), so every term of U is recomputed here with this checkout's loop_factor.py.
    python analysis/loop_r/kterms.py collect   # CC CPU job (call again to read): data/kterms.json
    python analysis/loop_r/kterms.py read      # term-by-term fits: data/kterms_read.json
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "data", "kterms.json")
# pool name stems on CC's DATA_DIR (test split; KIT's test file holds 200000 rows, the first NMAX are read)
POOLS = ["kit_ee_tt__virt_finite_346-50000GeV_test_n200000_kit", "gg_ttbar_nlo_345-1000GeV_test",
         "uubar_ddbar_qcdborn_nlo_25-1000GeV_test", "uubar_ZZ_nlo_192-1000GeV_test", "uubar_Zg_nlo_96-1000GeV_test",
         "v4_epem_ccxg_nlo_30-6000GeV_test"]
NMAX = 5000
REMOTE = r'''
import glob, json, os, sys
import numpy as np
import siteconf
NMAX = int(sys.argv[1]); out = {}
for stem in sys.argv[2:]:
    hits = sorted(glob.glob(os.path.join(siteconf.DATA_DIR, stem + "*amplitudes.npy")), key=len)
    if not hits:
        out[stem] = {"missing": True}; continue
    f = hits[0]
    a = np.asarray(np.load(f, mmap_mode="r")[:NMAX], np.float64)
    b = np.asarray(np.load(f[:-4] + ".born.npy", mmap_mode="r")[:NMAX], np.float64).reshape(-1)
    n = (a.shape[1] - 1) // 5
    meta = {}
    for m in (f[:-4] + ".born.npy.json", f[:-4] + ".json", f + ".json", f + ".recipe.json", f + ".audit.json",
              f[:-4] + ".cc_born.npy.json"):
        if os.path.exists(m):
            meta[os.path.basename(m)] = json.load(open(m))
    out[stem] = {"file": f, "n": n, "p4": np.round(a[:, :4 * n], 9).tolist(), "pdg": a[0, 4 * n:5 * n].astype(int).tolist(),
                 "v": a[:, -1].tolist(), "born": b.tolist(), "meta": meta}
print("KTERMS " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    res = site_python(REMOTE, [str(NMAX), *POOLS], "KTERMS", site="ccin2p3", job=True, timeout=3000)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"src": "analysis/loop_r/kterms.py collect", "pools": res}, open(OUT, "w"))
    print(f"wrote {OUT}: " + ", ".join(f"{k} {'missing' if v.get('missing') else len(v['v'])}" for k, v in res.items()))


def _terms(r, name):
    """signed V/B and each term of U per event (loop_factor parts; forward on for 2 -> 2 without tops, the soft
    current at x0 = 0.7 on q q~ g Borns), with sqrt(s_hat)"""
    from loop_factor import loop_factor, _dot
    p4 = np.asarray(r["p4"]); pdg = np.tile(r["pdg"], (len(p4), 1))
    parts = {}
    loop_factor(p4, pdg, forward=True, soft_x0=0.7, parts=parts)
    p = p4.reshape(len(p4), -1, 4)
    shat = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    vb = np.asarray(r["v"]) / np.asarray(r["born"])
    return vb, {k: np.broadcast_to(np.asarray(v, float), vb.shape) for k, v in parts.items()}, np.sqrt(shat)


def _fit(y, X):
    """OLS y = c + X a: (c, a, R^2, residual (q84-q16)/2)"""
    A = np.column_stack([np.ones(len(y))] + list(X))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    r2 = 1 - res.var() / y.var()
    return coef, float(r2), float((np.percentile(res, 84) - np.percentile(res, 16)) / 2)


def read():
    d = json.load(open(OUT))["pools"]
    rng = np.random.default_rng(0)
    hw = lambda v: float((np.percentile(v, 84) - np.percentile(v, 16)) / 2)
    out = {}
    for name, r in d.items():
        if r.get("missing"):
            out[name] = {"missing": True}; continue
        vb, parts, rs = _terms(r, name)
        keys = [k for k in ("dl", "fwd", "soft", "coul", "sud") if k in parts and np.std(parts[k]) > 0]
        X = [parts[k] for k in keys]
        U = sum(parts[k] for k in keys) if keys else np.zeros_like(vb)
        coef, r2, rhw = _fit(vb, X)
        boot = np.array([_fit(vb[i], [x[i] for x in X])[0] for i in (rng.integers(0, len(vb), len(vb)) for _ in range(200))])
        rec = {"n": int(len(vb)), "terms": keys, "c": float(coef[0]), "c_err": float(boot[:, 0].std()),
               "a": {k: float(coef[1 + j]) for j, k in enumerate(keys)},
               "a_err": {k: float(boot[:, 1 + j].std()) for j, k in enumerate(keys)}, "r2": r2, "res_hw": rhw,
               "frac_neg": float((vb < 0).mean()), "vb_q": np.percentile(vb, [1, 16, 50, 84, 99]).tolist(),
               "U_q": np.percentile(U, [1, 16, 50, 84, 99]).tolist(),
               "r2_alone": {k: _fit(vb, [parts[k]])[1] for k in keys},
               "r2_without": {k: _fit(vb, [parts[j] for j in keys if j != k])[1] if len(keys) > 1 else 0.0 for k in keys},
               "corr_vb_U": float(np.corrcoef(vb, U)[0, 1]) if np.std(U) > 0 else None,
               "hw": {"vb": hw(vb), "lnabs_vb": hw(np.log(np.abs(vb))),
                      "lnabs_vb_over_K": hw(np.log(np.abs(vb) / np.sqrt(1 + U ** 2))),
                      "vb_minus_U": hw(vb - U), "vb_minus_fit": rhw},
               "meta": r.get("meta", {})}
        out[name] = rec
        print(name, json.dumps({k: rec[k] for k in ("terms", "c", "a", "a_err", "r2", "r2_alone", "frac_neg", "vb_q", "U_q", "hw")}))
    json.dump({"src": "analysis/loop_r/kterms.py read", "pools": out}, open(os.path.join(HERE, "data", "kterms_read.json"), "w"), indent=1)


PNAME = {"kit_ee_tt": r"$e^+e^-\to t\bar t$ (KIT)", "gg_ttbar_nlo": r"$gg\to t\bar t$",
         "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$", "uubar_ZZ_nlo": r"$u\bar u\to ZZ$",
         "uubar_Zg_nlo": r"$u\bar u\to Zg$", "v4_epem_ccxg_nlo": r"$e^+e^-\to c\bar c g$"}


def plot():
    """figs/kterms_vb_U: signed V/B against U (K's own sum of terms) per event, one panel per pool, events as a shaded
    2D histogram under V/B = U and the least-squares line V/B = c + a U"""
    import subprocess
    d = json.load(open(OUT))["pools"]
    arms = {"ev": {"label": "events", "color": "grey", "density": True},
            "one": {"label": r"$V/B=U$", "color": "red", "marker": None, "line": "--", "lw": 1.4},
            "fit": {"label": r"$V/B=c+aU$ fit", "color": "blue", "marker": None, "line": "-", "lw": 1.4}}
    recs, panels = [], []
    for i, (name, r) in enumerate(d.items()):
        vb, parts, _ = _terms(r, name)
        U = sum(parts.values())
        recs += [{"panel": i, "arm": "ev", "x": float(a), "y": float(b)} for a, b in zip(U, vb)]
        g = np.linspace(U.min(), U.max(), 2)
        sl, ic = np.polyfit(U, vb, 1)
        recs += [{"panel": i, "arm": "one", "x": float(t), "y": float(t)} for t in g]
        recs += [{"panel": i, "arm": "fit", "x": float(t), "y": float(sl * t + ic)} for t in g]
        lo, hi = np.percentile(vb, [0.5, 99.5])
        panels.append({"label": PNAME[name.split("_test")[0].rsplit("_", 1)[0] if not name.startswith("kit") else "kit_ee_tt"],
                       "ylabel": r"$V/B$", "xlabel": r"$U$", "ylim": [float(lo - 0.35 * (hi - lo)), float(hi + 0.2 * (hi - lo))]})
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "kterms_vb_U"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 3, "sharey": False, "xlabel": r"$U$", "legend": "lower right", "legend_panel": 0,
            "panel_loc": "upper left"}
    sd = os.path.join(HERE, "data", "curve_specs")
    os.makedirs(sd, exist_ok=True)
    json.dump(spec, open(os.path.join(sd, "kterms_vb_U.json"), "w"))
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), os.path.join(sd, "kterms_vb_U.json")], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "read", "plot"])
    a = ap.parse_args()
    {"collect": collect, "read": read, "plot": plot}[a.what]()
