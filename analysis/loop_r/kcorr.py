"""Does K track V/B per event? (Joaquin 2026-12-05: "But the K tested here is the final version of the K I asked you to
develop overnight? Or only sudakov and coulomb? How could it be that on these pools it does nothing?")
Truth only, no model: per event of the pools a run trained on, ln|V/B| (the stored target over its Born sidecar, as
experiment.py init_data) against ln K (loop_factor.py with the run's own target_loop_factor_* flags, read from its
config.yaml). Runs: step 2's V/(BK) runs at D_train 10^4, seed 42 (Jean Zay), and step 11's KIT e+e- -> t t~ V/(BK)
run (CC). The pools are the ones each run's log names ("[role] <name>: N events ... from <path>", first N rows, at most 200000).
    python analysis/loop_r/kcorr.py collect   # JZ login read + CC CPU job (call again to read): data/kcorr.json
    python analysis/loop_r/kcorr.py read      # corr, slope, spreads, overall and per region: data/kcorr_read.json
    python analysis/loop_r/kcorr.py plot      # figs/kcorr_lnvb_lnk
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "data", "kcorr.json")
RUNS = {"kit_ee_tt": ("ccin2p3", "runs/kit/kit_A_ee_tt_virt_finite_n100000_t1831_final_slim_vbk"),
        **{p: ("jeanzay", f"runs/lr_m2_vbk_{p}_d8_s42") for p in ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo")}}
PNAME = {"kit_ee_tt": r"$e^+e^-\to t\bar t$", "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$",
         "uubar_ZZ_nlo": r"$u\bar u\to ZZ$", "gg_ttbar_nlo": r"$gg\to t\bar t$"}
NMAX = 20000   # events sent home per pool, a random subsample (seed 0) when the run read more
REMOTE = r'''
import glob, json, os, re, sys
import numpy as np
from omegaconf import OmegaConf
from loop_factor import loop_factor
NMAX = int(sys.argv[1])
out = {}
dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
for d in sys.argv[2:]:
    cfg = OmegaConf.load(os.path.join(d, "config.yaml"))
    seen = {}
    for lg in sorted(glob.glob(os.path.join(d, "*.log"))):
        for l in open(lg, errors="ignore"):
            m = re.search(r"\[(train|val|test)\] (\S+): (\d+) events.* from (\S+\.npy)", l)
            if m:
                seen[m.group(4)] = (m.group(1), int(m.group(3)))
    assert seen, f"{d}: no pool lines in its log"
    P, V, roles = [], [], []
    for f, (role, n) in seen.items():
        n = min(n, 200000)   # KIT's 900000-row test split: the first 200000 rows hold the same relation
        a = np.asarray(np.load(f, mmap_mode="r")[:n], np.float64)
        b = np.asarray(np.load(f[:-4] + ".born.npy", mmap_mode="r")[:n], np.float64).reshape(-1)
        assert len(b) == len(a)
        P.append(a); V.append(a[:, -1] / b); roles += [role] * len(a)
    a, vb = np.concatenate(P), np.concatenate(V)
    n = (a.shape[1] - 1) // 5
    p4, pdg = a[:, :4 * n], a[:, 4 * n:5 * n].astype(int)
    K = loop_factor(p4, pdg, soft_x0=cfg.data.get("target_loop_factor_soft_x0", None),
                    forward=bool(cfg.data.get("target_loop_factor_forward", False)))
    Ksw = loop_factor(p4, pdg, soft_x0=cfg.data.get("target_loop_factor_soft_x0", None),
                      forward=bool(cfg.data.get("target_loop_factor_forward", False)), switched=True)
    p = p4.reshape(len(a), n, 4)
    s = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    rec = {"files": {k: list(v) for k, v in seen.items()}, "n_total": int(len(a)), "pdg": pdg[0].tolist(),
           "forward": bool(cfg.data.get("target_loop_factor_forward", False)),
           "soft_x0": cfg.data.get("target_loop_factor_soft_x0", None)}
    idx = np.random.default_rng(0).permutation(len(a))[:NMAX] if len(a) > NMAX else np.arange(len(a))
    rec["vb"], rec["K"], rec["sqrt_shat"] = vb[idx].tolist(), K[idx].tolist(), np.sqrt(s[idx]).tolist()
    rec["K_sw"] = Ksw[idx].tolist()
    rec["role"] = [roles[i] for i in idx]
    if n == 4:
        t = np.abs(dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])); u = np.abs(dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
        rec["L_fwd"] = np.log(s / np.minimum(t, u))[idx].tolist()
    tops = [i for i, q in enumerate(pdg[0]) if abs(q) == 6]
    if len(tops) == 2:
        m2 = dot(p[:, tops[0]], p[:, tops[0]])
        rec["beta"] = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None))[idx].tolist()
    out[d] = rec
print("KCORR " + json.dumps(out))
'''


def _remote():
    """REMOTE with this checkout's loop_factor.py sent along (the site checkout may lag the K being read)"""
    import base64
    src = base64.b64encode(open(os.path.join(ROOT, "loop_factor.py"), "rb").read()).decode()
    return ("import base64, sys, types\nlf = types.ModuleType('loop_factor')\n"
            f"exec(base64.b64decode('{src}').decode(), lf.__dict__)\nsys.modules['loop_factor'] = lf\n" + REMOTE)


def collect():
    from analysis.common.readers import site_python
    res = {}
    for site in ("jeanzay", "ccin2p3"):
        ds = [d for s, d in RUNS.values() if s == site]
        try:   # a CPU job per site: the first call submits both, a later one reads both
            res.update(site_python(_remote(), [str(NMAX), *ds], "KCORR", site=site, job=True, timeout=1800))
        except SystemExit as e:
            print(e)
    if len(res) < len(RUNS):
        sys.exit(75)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"src": "analysis/loop_r/kcorr.py collect", "runs": {k: res[d] for k, (_, d) in RUNS.items()}}, open(OUT, "w"))
    print(f"wrote {OUT}")


def _stats(y, x):
    """corr(x, y), least-squares slope of y on x, sigma and (q84 - q16)/2 of y and of y - x."""
    if len(y) < 20 or np.std(x) == 0:
        return {"n": int(len(y)), "corr": None, "slope": None, "sd_y": float(np.std(y)), "sd_res": float(np.std(y - x))}
    sl, _ = np.polyfit(x, y, 1)
    hw = lambda v: float((np.percentile(v, 84) - np.percentile(v, 16)) / 2)
    return {"n": int(len(y)), "corr": float(np.corrcoef(x, y)[0, 1]), "slope": float(sl),
            "sd_y": float(np.std(y)), "sd_res": float(np.std(y - x)), "hw_y": hw(y), "hw_res": hw(y - x),
            "sd_lnK": float(np.std(x))}


def _arrays(r, key="K"):
    """region variables, y = ln|V/B|, x = ln K (key "K", the step-2 factor, "K_sw", every term switched, D838, or
    "K_mix", the per-term mix)"""
    if key == "K_mix":   # Coulomb and Sudakov unswitched, double log and forward switched (loop_factor switched=("dl", "fwd")):
        # a top-pair pool carries only the Coulomb and Sudakov terms (loop_factor.py: no massless pair logs, no forward
        # term with a top pair) and the other pools only the double-log and forward ones, so the mix is K on the first
        # and K_sw on the second, exactly (tests/test_loop_factor.py test_switched_terms_follow_their_limits)
        key = "K" if "beta" in r else "K_sw"
    vb, K = np.asarray(r["vb"]), np.asarray(r[key])
    ok = vb != 0
    return {k: np.asarray(r[k])[ok] for k in ("sqrt_shat", "L_fwd", "beta") if k in r}, np.log(np.abs(vb[ok])), np.log(K[ok]), float(np.mean(vb < 0))


def read():
    D = json.load(open(OUT))["runs"]
    res = {"src": "analysis/loop_r/kcorr.py read", "what": "y = ln|V/B|, x = ln K per event; slope of y on x (1 if K "
           "carries V/B's variation), sigma and (q84-q16)/2 of y and of y - x, unstandardised; regions: 8 equal-count bins"}
    for k, r in [(k + sfx, r) for k, r in D.items() for key, sfx in (("K", ""), ("K_sw", "_sw"), ("K_mix", "_mix"))
                 if key in r or key == "K_mix" and "K_sw" in r]:
        reg, y, x, neg = _arrays(r, {"_sw": "K_sw", "mix": "K_mix"}.get(k[-3:], "K"))
        o = {"all": _stats(y, x), "frac_negative_vb": neg, "n_total": r["n_total"], "K_q": np.percentile(np.exp(x), [0, 16, 50, 84, 100]).tolist()}
        for v, a in reg.items():
            e = np.unique(np.percentile(a, np.linspace(0, 100, 9)))
            b = np.clip(np.searchsorted(e, a, side="right") - 1, 0, len(e) - 2)
            o[v] = [dict(_stats(y[b == i], x[b == i]), lo=float(e[i]), hi=float(e[i + 1])) for i in range(len(e) - 1)]
        res[k] = o
        a = o["all"]
        print(f"{k}: n {a['n']} corr {a['corr']:.3f} slope {a['slope']:.3f} sd ln|V/B| {a['sd_y']:.3f} -> "
              f"sd(ln|V/B|-lnK) {a['sd_res']:.3f} (hw {a['hw_y']:.3f} -> {a['hw_res']:.3f}), sd lnK {a['sd_lnK']:.3f}, "
              f"K q0/16/50/84/100 {np.round(o['K_q'], 3).tolist()}, V/B<0 {neg:.3f}")
        for v in reg:
            print("   " + v + ": " + "; ".join(f"[{s['lo']:.3g},{s['hi']:.3g}] c {s['corr'] if s['corr'] is None else round(s['corr'], 2)} "
                                            f"sl {s['slope'] if s['slope'] is None else round(s['slope'], 2)} sd {s['sd_y']:.2f}->{s['sd_res']:.2f}" for s in o[v]))
    json.dump(res, open(os.path.join(HERE, "data", "kcorr_read.json"), "w"), indent=0)


def plot():
    _scatter("K", "kcorr_lnvb_lnk", r"$\ln K$")
    if all("K_sw" in r for r in json.load(open(OUT))["runs"].values()):
        # K and K_sw side by side on the same events, two processes a canvas (2x2 at most)
        _scatter(("K", "K_sw"), "kcorr_lnvb_lnksw_tt", None, ORDER[:2], (2, "lower right", 0.5))
        _scatter(("K", "K_sw"), "kcorr_lnvb_lnksw_qq", None, ORDER[2:], (1, "lower right", 0.45))
        _spread()


def _spread():
    """figs/kcorr_spread: per process the spread sigma of ln|T| for T = V/B, V/(BK), V/(BK_sw), V/(BK_mix), the same
    events"""
    D = json.load(open(OUT))["runs"]
    arms = {"vb": {"label": "$V/B$", "color": "blue", "marker": "o", "line": ""},
            "vbk": {"label": "$V/(BK)$", "color": "red", "marker": "s", "line": ""},
            "vbksw": {"label": r"$V/(BK_{\rm sw})$", "color": "green", "marker": "D", "line": ""},
            "vbkmix": {"label": r"$V/(BK_{\rm mix})$", "color": "purple", "marker": "^", "line": ""}}
    recs = []
    for i, k in enumerate(ORDER):
        _, y, x, _ = _arrays(D[k], "K")
        _, _, xs, _ = _arrays(D[k], "K_sw")
        _, _, xm, _ = _arrays(D[k], "K_mix")
        for j, (a, v) in enumerate((("vb", y), ("vbk", y - x), ("vbksw", y - xs), ("vbkmix", y - xm))):
            recs.append({"panel": i, "arm": a, "x": float(j), "y": float(np.std(v))})
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "kcorr_spread_mix"), "records": recs, "arms": arms,
            "panels": [{"label": PNAME[k], "xticks": []} for k in ORDER], "ncols": 4, "yscale": "log",
            "ylabel": r"$\sigma(\ln|T|)$", "xlim": [-0.5, 3.5], "legend": "lower left", "legend_panel": 0, "panel_loc": "upper right"}
    _draw(spec, "kcorr_spread_mix")   # kcorr_spread: the same without the mix arm, as sent (@670e508c0)


def _draw(spec, tag):
    import subprocess
    d = os.path.join(HERE, "data", "curve_specs")
    os.makedirs(d, exist_ok=True)
    json.dump(spec, open(os.path.join(d, tag + ".json"), "w"))
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), os.path.join(d, tag + ".json")], check=True)


ORDER = ["kit_ee_tt", "gg_ttbar_nlo", "uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo"]


def _scatter(key, tag, xlabel, procs=None, legend=(0, "lower right")):
    """ln|V/B| against ln K per event, events as a shaded 2D histogram (the bulk's density reads) under the slope-1
    and least-squares lines. key "K": one panel per process. key ("K", "K_sw"): a row per process of procs, ln K left
    and ln K_sw right on the same events and the same y range (at most two processes: a 2x2 canvas)."""
    D = json.load(open(OUT))["runs"]
    keys = (key,) if isinstance(key, str) else key
    procs = procs or ORDER
    xl = {"K": r"$\ln K$", "K_sw": r"$\ln K_{\rm sw}$"}
    arms = {"ev": {"label": "events", "color": "grey", "density": True},
            "one": {"label": r"$\ln|V/B|=\ln K+c$", "color": "red", "marker": None, "line": "--", "lw": 1.4},
            "fit": {"label": "least-squares line", "color": "blue", "marker": None, "line": "-", "lw": 1.4}}
    recs, panels = [], []
    for p in procs:
        ys = []
        for k in keys:
            i = len(panels)
            _, y, x, _ = _arrays(D[p], k)
            recs += [{"panel": i, "arm": "ev", "x": float(a), "y": float(b)} for a, b in zip(x, y)]
            g = np.linspace(x.min(), x.max(), 2)
            c = float(np.median(y - x))
            recs += [{"panel": i, "arm": "one", "x": float(t), "y": float(t + c)} for t in g]
            if np.std(x) > 0:
                sl, ic = np.polyfit(x, y, 1)
                recs += [{"panel": i, "arm": "fit", "x": float(t), "y": float(sl * t + ic)} for t in g]
            panels.append({"label": PNAME[p], "ylabel": r"$\ln|V/B|$", "xlabel": xl[k] if len(keys) > 1 else xlabel})
            ys += [d["y"] for d in recs if d["panel"] == i and d["arm"] == "ev"]   # the axes on the events; lines clipped
        lo, hi = min(ys), max(ys)
        room = legend[2] if len(legend) > 2 and legend[0] // len(keys) == procs.index(p) else 0.05
        for pn in panels[-len(keys):]:   # a row's panels on one y range: the same events, every line in it
            pn["ylim"] = [lo - room * (hi - lo), hi + 0.15 * (hi - lo)]   # room: below the events for the legend, above for the process label
    if len(keys) > 1:
        arms["one"]["label"] = "slope 1"
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", tag), "records": recs, "arms": arms,
            "panels": panels, "ncols": len(keys) if len(keys) > 1 else 2, "sharey": False, "xlabel": xlabel,
            "legend": legend[1], "legend_panel": legend[0], "panel_loc": "upper left"}
    _draw(spec, tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("collect", "read", "plot"))
    {"collect": collect, "read": read, "plot": plot}[ap.parse_args().what]()
