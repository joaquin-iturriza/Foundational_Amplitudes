"""Why does K track V/B on KIT and not on our pools? (Joaquin 2026-12-06, D854: "Still, there is clearly something lt
working with the K factor, you need to investigate kt and iterate to get something that works")
Truth only, no model. collect: one CC CPU job sends home, per pool, NMAX test rows (momenta, PDG ids, signed V/B = stored
target over its Born sidecar, as experiment.py init_data) and each pool's generation metadata (the sidecar identity and
any pool .json), so every term of U is recomputed here with this checkout's loop_factor.py.
    python analysis/loop_r/kterms.py collect   # CC CPU job (call again to read): data/kterms.json
    python analysis/loop_r/kterms.py read      # term-by-term fits: data/kterms_read.json
    python analysis/loop_r/kterms.py forms     # part B: candidate targets on the truth: data/kterms_forms.json
    python analysis/loop_r/kterms.py convention  # slopes where each term leads: data/kterms_convention.json
    python analysis/loop_r/kterms.py singlelogs  # step 16: V/B - U against V/B - U - U_sl: data/kterms_singlelogs.json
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


# network error in standard units of the training-space target. The proxy's ratio between two forms does not depend on
# eps to within 0.15 in ln (the two values, kterms_forms.json), so eps mainly sets the scale. The proxy
# is checked against every trained V/B against V/(BK) pair we hold (TRAINED below) before it is read
EPS = (0.003, 0.03)
# trained V/(BK) against V/B, r = ln of the 3-seed median med|ln(V_pred/V_true)| ratio, s its larger seed spread:
# KIT kit_ladder_step12.json (S0..S3), ours pairs_step2d.json (D_train 10^4, float64) and matched_step3.json (bulk)
TRAINED = {"kit_ee_tt": (-1.48, 0.29), "gg_ttbar_nlo": (0.42, 0.73), "uubar_ddbar_qcdborn_nlo": (0.03, 0.30),
           "uubar_ZZ_nlo": (0.56, 0.18), "uubar_Zg_nlo": (-0.20, 0.62), "v4_epem_ccxg_nlo": (0.24, 0.50)}


def _space(t):
    """the training-space target as experiment.init_data builds it: log, or signedlog at the 1% |T| quantile for a
    signed target (preprocessing.resolve_amp_trafos), then standardized"""
    from preprocessing import resolve_amp_trafos, preprocess_amplitude, undo_preprocess_amplitude
    tr = resolve_amp_trafos(["log", "standardization"], t.reshape(-1, 1))
    y, m, s = preprocess_amplitude(t.reshape(-1, 1).copy(), trafos=tr)
    return y.ravel(), (lambda z: undo_preprocess_amplitude(z.reshape(-1, 1), m, s, trafos=tr).ravel())


def forms():
    """part B: candidate targets T(V/B, U) on the same truth rows. c, a (and a_k per term) are fitted on a random half
    of each pool's rows (seeded permutation) and every form is read on the other half. Per form: the keep-bar quantity
    of part A rev 1, (q84-q16)/2 of ln|T| (hw_lnabs, with its bootstrap error; KIT 0.301 -> 0.094 for K), sd(ln|T|)
    beside it, and as a side read the proxy med|ln|V_pred/V_true|| when the standardized training-space target carries
    Gaussian noise of eps standard units (the same eps for every form: an assumption), whose V/(BK)-against-V/B verdict
    is compared with every trained pair (proxy_check)"""
    d = json.load(open(OUT))["pools"]
    rng = np.random.default_rng(0)
    hw = lambda v: float((np.percentile(v, 84) - np.percentile(v, 16)) / 2)
    out = {}
    for name, r in d.items():
        if r.get("missing"):
            out[name] = {"missing": True}; continue
        vb, parts, rs = _terms(r, name)
        keys = [k for k in ("dl", "fwd", "soft", "coul", "sud") if k in parts and np.std(parts[k]) > 0]
        assert keys, f"{name}: no term of U varies"
        U = sum(parts[k] for k in keys)
        perm = rng.permutation(len(vb))   # a random half, whatever the pool's row order
        fit, ev = perm[:len(vb) // 2], perm[len(vb) // 2:]
        n2 = len(fit)
        (c, a), _, _ = _fit(vb[fit], [U[fit]])
        ck, _, _ = _fit(vb[fit], [parts[k][fit] for k in keys])
        y, u = vb[ev], U[ev]
        L = c + a * u                                       # the fitted line, signed
        Lk = ck[0] + sum(ck[1 + j] * parts[k][ev] for j, k in enumerate(keys))
        K, KL = np.sqrt(1 + u ** 2), np.sqrt(1 + L ** 2)
        # form: (T, inverse T -> V/B)
        F = {"V/B": (y, lambda t: t),
             "V/(BK)": (y / K, lambda t: t * K),
             "V/B-U": (y - u, lambda t: t + u),
             "V/B-(c+aU)": (y - L, lambda t: t + L),
             "V/B-(c+sum a_k U_k)": (y - Lk, lambda t: t + Lk),
             "V/B/sqrt(1+(c+aU)^2)": (y / KL, lambda t: t * KL),
             "V/B/(c+aU)": (y / L, lambda t: t * L),
             "(V/B-U)/sqrt(1+U^2)": ((y - u) / K, lambda t: t * K + u),
             "(V/B-(c+aU))/sqrt(1+(c+aU)^2)": ((y - L) / KL, lambda t: t * KL + L)}
        rec = {"fit": {"c": float(c), "a": float(a), "c_k": float(ck[0]), "a_k": dict(zip(keys, map(float, ck[1:])))},
               "n_fit": n2, "n_read": int(len(y)), "forms": {}}
        for f, (t, inv) in F.items():
            z, back = _space(t)
            # bootstrap error of the two spreads (200 resamples of the read rows)
            bs = [rng.integers(0, len(t), len(t)) for _ in range(200)]
            sd = lambda v: float(np.std(np.log(np.abs(v))))
            e = {}
            for eps in EPS:
                vp = inv(back(z + eps * rng.standard_normal(len(z))))
                lr = np.abs(np.log(np.abs(vp) / np.abs(y)))
                e[str(eps)] = {"med": float(np.median(lr)), "err": float(np.std([np.median(lr[i]) for i in bs])),
                               "sign_flip": float((np.sign(vp) != np.sign(y)).mean())}
            rec["forms"][f] = {"sd_lnabs": sd(t), "sd_lnabs_err": float(np.std([sd(t[i]) for i in bs])),
                               "hw": hw(t), "hw_lnabs": hw(np.log(np.abs(t))),
                               "hw_lnabs_err": float(np.std([hw(np.log(np.abs(t[i]))) for i in bs])), "frac_neg": float((t < 0).mean()), "proxy": e}
        out[name] = rec
        print(name, json.dumps({f: [round(v["sd_lnabs"], 3)] + [round(v["proxy"][str(e)]["med"], 4) for e in EPS]
                                for f, v in rec["forms"].items()}))
    check = {}
    for name, rec in out.items():
        if rec.get("missing"):
            continue
        key = "kit_ee_tt" if name.startswith("kit") else name.split("_test")[0].rsplit("_", 1)[0]
        rt, st = TRAINED[key]
        px = {e: float(np.log(rec["forms"]["V/(BK)"]["proxy"][str(e)]["med"] / rec["forms"]["V/B"]["proxy"][str(e)]["med"]))
              for e in EPS}
        r = px[EPS[-1]]
        # one verdict rule for both (curves.py:283): better when r < -s, worse when r > s, else level; s the trained spread
        v = lambda x: "better" if x < -st else "worse" if x > st else "level"
        check[key] = {"trained_r": rt, "trained_s": st, "proxy_r": px, "trained": v(rt), "proxy": v(r),
                      "agree": v(rt) == v(r)}
    print("proxy check (V/(BK) against V/B):", json.dumps(check))
    json.dump({"src": "analysis/loop_r/kterms.py forms", "eps": EPS, "proxy_check": check, "pools": out},
              open(os.path.join(HERE, "data", "kterms_forms.json"), "w"), indent=1)


def convention():
    """a != 1: the fitted slope of each term read only where it leads (Coulomb at small beta, Sudakov at large
    s_hat/m^2, the double and forward logs at large L), against the whole-range fit"""
    d = json.load(open(OUT))["pools"]
    out = {}
    for name, r in d.items():
        if r.get("missing"):
            continue
        vb, parts, rs = _terms(r, name)
        keys = [k for k in ("dl", "fwd", "soft", "coul", "sud") if k in parts and np.std(parts[k]) > 0]
        rec = {}
        for k in keys:
            x = parts[k]
            for q in (0.5, 0.8, 0.9):   # rows where |U_k| is in its top (1-q) fraction
                m = np.abs(x) >= np.quantile(np.abs(x), q)
                others = [parts[j][m] for j in keys if j != k]
                coef, r2, _ = _fit(vb[m], [x[m]] + others)
                rec[f"{k}_top{1 - q:.1f}"] = {"a": float(coef[1]), "n": int(m.sum()), "r2": r2,
                                              "range": [float(np.abs(x[m]).min()), float(np.abs(x[m]).max())]}
        out[name] = rec
        print(name, json.dumps({k: round(v["a"], 3) for k, v in rec.items()}))
    json.dump({"src": "analysis/loop_r/kterms.py convention", "pools": out},
              open(os.path.join(HERE, "data", "kterms_convention.json"), "w"), indent=1)


def singlelogs():
    """plan loop_r step 16 (Joaquin 2026-12-07: "Why would U leave the single logs out?"): per pool, U as step 16 trained
    it (double logs, forward, soft current at x0 = 0.7) against U_full = U + U_sl (the I-operator's single logs at
    mu^2 = s_hat, loop_factor single_logs). Reads (q84-q16)/2 of V/B - U and of V/B - U_full (bootstrap errors), and
    the OLS slope b of V/B - U on U_sl (expected 1 if the pools' finite part carries the single logs as the I-operator
    implies) with its bootstrap error"""
    from loop_factor import loop_factor
    d = json.load(open(OUT))["pools"]
    rng = np.random.default_rng(0)
    hw = lambda v: float((np.percentile(v, 84) - np.percentile(v, 16)) / 2)
    out = {}
    for name, r in d.items():
        if r.get("missing") or name.startswith("kit") or name.startswith("gg_"):
            continue   # the four pools of step 16 (massless coloured legs only: U_sl is 0 with a top pair)
        p4 = np.asarray(r["p4"]); pdg = np.tile(r["pdg"], (len(p4), 1))
        parts = {}
        loop_factor(p4, pdg, forward=True, soft_x0=0.7, single_logs=True, parts=parts)
        vb = np.asarray(r["v"]) / np.asarray(r["born"])
        sl = np.broadcast_to(np.asarray(parts.pop("sl", 0.0), float), vb.shape)
        U = sum(np.broadcast_to(np.asarray(v, float), vb.shape) for v in parts.values())
        bs = [rng.integers(0, len(vb), len(vb)) for _ in range(200)]
        y = vb - U
        slope = lambda i: _fit(y[i], [sl[i]])[0][1] if np.std(sl) > 0 else float("nan")
        rec = {"n": int(len(vb)), "terms_U": sorted(parts), "sl_q": np.percentile(sl, [1, 16, 50, 84, 99]).tolist(),
               "hw_vb_minus_U": hw(y), "hw_vb_minus_U_err": float(np.std([hw(y[i]) for i in bs])),
               "hw_vb_minus_Ufull": hw(y - sl), "hw_vb_minus_Ufull_err": float(np.std([hw((y - sl)[i]) for i in bs])),
               "slope_sl": float(slope(slice(None))), "slope_sl_err": float(np.std([slope(i) for i in bs])),
               "corr_resid_sl": float(np.corrcoef(y, sl)[0, 1]) if np.std(sl) > 0 else None}
        out[name] = rec
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "sl_q"}))
    json.dump({"src": "analysis/loop_r/kterms.py singlelogs", "pools": out},
              open(os.path.join(HERE, "data", "kterms_singlelogs.json"), "w"), indent=1)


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
    for i, (name, r) in enumerate((k, v) for k, v in d.items() if not v.get("missing")):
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


# part B figure: the forms in legend order (grouped: plain, K, subtracted, divided, subtracted and divided), house colours
FORM_ARMS = [("V/B", r"$V/B$", "grey", "o", False), ("V/(BK)", r"$V/(BK)$", "black", "s", False),
             ("V/B-U", r"$V/B-U$", "vermillion", "v", False),
             ("V/B-(c+aU)", r"$V/B-(c+aU)$", "orange", "^", False),
             ("V/B-(c+sum a_k U_k)", r"$V/B-(c+\sum_k a_kU_k)$", "orange", "^", True),
             ("V/B/sqrt(1+(c+aU)^2)", r"$V/(B\sqrt{1+(c+aU)^2})$", "blue", "D", False),
             ("V/B/(c+aU)", r"$V/(B(c+aU))$", "sky", "D", False),
             ("(V/B-U)/sqrt(1+U^2)", r"$(V/B-U)/\sqrt{1+U^2}$", "green", "P", False),
             ("(V/B-(c+aU))/sqrt(1+(c+aU)^2)", r"$(V/B-c-aU)/\sqrt{1+(c+aU)^2}$", "purple", "X", False)]


def plot_forms():
    """figs/kterms_forms: per pool, the proxy med|ln|V_pred/V_true|| of each target form (eps = 0.03 standard units of
    noise on its standardized training-space target), the forms side by side, log y shared across pools"""
    import subprocess
    d = json.load(open(os.path.join(HERE, "data", "kterms_forms.json")))
    arms = {f: {"label": lab, "color": col, "marker": mk, "line": "", "open": op, "ms": 7} for f, lab, col, mk, op in FORM_ARMS}
    recs, panels = [], []
    for i, (name, r) in enumerate(d["pools"].items()):
        for j, (f, *_ ) in enumerate(FORM_ARMS):
            e = r["forms"][f]["proxy"]["0.03"]
            recs.append({"panel": i, "arm": f, "x": r["forms"][f]["hw_lnabs"], "y": e["med"], "yerr": e["err"]})
        panels.append({"label": PNAME[name.split("_test")[0].rsplit("_", 1)[0] if not name.startswith("kit") else "kit_ee_tt"],
                       })
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "kterms_forms"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 7, "sharey": True, "yscale": "log", "xscale": "linear",
            "xlabel": r"$(q_{84}-q_{16})/2$ of $\ln|T|$",
            "ylabel": r"$\mathrm{med}\,|\ln(V_{\rm pred}/V_{\rm true})|$", "legend": "upper left", "panel_loc": "upper left"}
    sd = os.path.join(HERE, "data", "curve_specs")
    json.dump(spec, open(os.path.join(sd, "kterms_forms.json"), "w"))
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), os.path.join(sd, "kterms_forms.json")], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "read", "plot", "forms", "convention", "plot_forms", "singlelogs"])
    a = ap.parse_args()
    {"collect": collect, "read": read, "plot": plot, "forms": forms, "convention": convention, "plot_forms": plot_forms, "singlelogs": singlelogs}[a.what]()
