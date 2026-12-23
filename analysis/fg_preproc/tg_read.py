"""fg_preproc: Suprio's F_g target T_g = ln(|M|^2 / F_g) against F_R's T_R = ln(|M|^2 / F_R) on the catalog_daniel pools.

    python analysis/fg_preproc/tg_read.py fetch [--procs a,b,...]   CPU job on CC (call again once it has ended)
    python analysis/fg_preproc/tg_read.py fig                        the T_g / T_R distributions figure
    python analysis/fg_preproc/tg_read.py zzz                        u u~ -> ZZZ in Suprio's table: the claims of docs/results.tex
    python analysis/fg_preproc/tg_read.py selftest

Per process (test pool, every event): ln|M|^2, ln F_R and ln F_g of tools/target_fg.py (Suprio's file, unchanged), and
per event the share of F_g's largest diagram term, w_max = max_d X_d / sum_d X_d, and N_eff = 1 / sum_d (X_d / X)^2
(how many diagrams F_g sums at comparable weight). Written to data/tg_<proc>.json (summary and up to NKEEP events).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")
FIG_PROCS = ["dc_ddx_zzz", "dc_ddx_zz"]

REMOTE = r'''
import json, sys, traceback
import numpy as np
sys.path.insert(0, "tools")
import target_fg as tf
import mg5_pipeline_final as mg
from analysis.common.readers import find_pool, split_pool
from data_mmap import load_alphas

NKEEP = int(sys.argv[2])

def q(x, p):
    return float(np.quantile(x, p))

def one(name):
    pool = find_pool(name, role="test")
    pc = mg.PROCESSES[name]
    n = len(pc["pdg_ids"])
    mom, pid, amp = split_pool(np.load(pool), n)
    a = np.asarray(load_alphas(pool), dtype=np.float64)
    lf = tf.log_factors(name, mom, a)
    proc = tf.load_process(name, registry_pdgs=tuple(int(x) for x in pc["pdg_ids"]))
    tot = mom[:, 0] + mom[:, 1]
    lshat = np.log(tf._mdot(tot, tot))
    lgs2 = np.log(4 * np.pi * a)
    t = np.stack([tf.log_props(mom, d, gluon_branch=proc["has_gluon"]) + d["lc2"] + d["ngs"] * lgs2 - d["ndim"] * lshat
                  for d in proc["diagrams"]])
    w = np.exp(t - t.max(0))
    w /= w.sum(0)
    lm = np.log(amp)
    TR, TG = lm - lf["F_R"], lm - lf["F_g"]
    out = {"n_diag": len(proc["diagrams"]), "has_gluon": proc["has_gluon"], "n": int(len(lm)),
           "pdgs": [int(x) for x in pc["pdg_ids"]], "split": pc.get("split"), "test_group": pc.get("test_group")}
    for k, v in (("T_R", TR), ("T_g", TG), ("lnM2", lm), ("w_max", w.max(0)), ("N_eff", 1 / (w ** 2).sum(0))):
        out[k] = {"med": q(v, .5), "q16": q(v, .16), "q84": q(v, .84), "q02": q(v, .02), "q98": q(v, .98),
                  "std": float(v.std())}
    keep = np.random.default_rng(0).permutation(len(lm))[:NKEEP]
    if NKEEP:
        out["events"] = {"T_R": np.round(TR[keep], 4).tolist(), "T_g": np.round(TG[keep], 4).tolist(),
                         "sqrt_shat": np.round(np.sqrt(np.exp(lshat[keep])), 2).tolist(),
                         "w_max": np.round(w.max(0)[keep], 4).tolist()}
    return out

names = sys.argv[1].split(",")
if names == ["all"]:
    import yaml
    names = [e["name"] for e in yaml.safe_load(open("recipes/catalog_daniel_all.yaml"))["processes"]]
res = {}
for name in names:
    try:
        res[name] = one(name)
    except Exception as e:
        res[name] = {"error": f"{type(e).__name__}: {e}"}
print("FGTG " + json.dumps(res))
'''


def fetch(a):
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    os.makedirs(DATA, exist_ok=True)
    group = a.procs if a.procs in ("all", "vvv") else None
    procs = ",".join(vvv_family()) if a.procs == "vvv" else a.procs
    res = site_python(REMOTE, [procs, str(0 if group else 4000)], "FGTG", job=True, timeout=3600,
                      job_timeout=5400)
    if group:
        json.dump(res, open(os.path.join(DATA, f"tg_{group}.json"), "w"))
        print(len(res), "processes,", sum("error" in v for v in res.values()), "errors")
        return
    for k, v in res.items():
        json.dump(v, open(os.path.join(DATA, f"tg_{k}.json"), "w"))
        print(k, v.get("error") or {x: round(v[x]["q84"] - v[x]["q16"], 3) / 2 for x in ("T_R", "T_g")})


def vvv_family():
    """catalog_daniel's q q~' -> three massive electroweak bosons (W, Z, H; 42 processes: ZZZ, WWW, HHH, ZHH, WHH held out)"""
    import yaml
    sys.path.insert(0, ROOT)
    import mg5_pipeline_final as mg
    names = [e["name"] for e in yaml.safe_load(open(os.path.join(ROOT, "recipes/catalog_daniel_all.yaml")))["processes"]]
    pd = {n: mg.PROCESSES[n]["pdg_ids"] for n in names}
    return [n for n in names if len(pd[n]) == 5 and all(abs(x) <= 6 for x in pd[n][:2])
            and all(abs(x) in (23, 24, 25) for x in pd[n][2:])]


def hist(x, edges):
    c, _ = np.histogram(x, edges)
    return c / (c.sum() * np.diff(edges))


def fig(a):
    """Two panels (one per process): the per-event distributions of T_R and T_g, each centred on its median
    (a constant level does not change what a network must learn per event; the medians are in the caption)."""
    d = {p: json.load(open(os.path.join(DATA, f"tg_{p}.json"))) for p in FIG_PROCS}
    cen = {p: {k: np.array(d[p]["events"][k]) - d[p][k]["med"] for k in ("T_R", "T_g")} for p in FIG_PROCS}
    allv = np.concatenate([v for p in FIG_PROCS for v in cen[p].values()])
    edges = np.linspace(allv.min(), allv.max(), 61)
    recs = []
    for p in FIG_PROCS:
        for k in ("T_R", "T_g"):
            y = hist(cen[p][k], edges)
            recs += [{"panel": FIG_PROCS.index(p), "arm": k, "x": float(e), "y": float(v)}
                     for e, v in zip(edges, list(y) + [y[-1]])]
    lab = {"dc_ddx_zzz": r"$d\bar d\to ZZZ$", "dc_ddx_zz": r"$d\bar d\to ZZ$"}
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "tg_vs_tr_zzz"),
            "records": recs,
            "arms": {"T_R": {"label": r"$T_R$", "color": "C0", "marker": None, "step": True},
                     "T_g": {"label": r"$T_g$", "color": "C1", "marker": None, "step": True}},
            "panels": [{"label": lab[p]} for p in FIG_PROCS],
            "xlabel": r"$T-\mathrm{med}\,T$", "ylabel": r"$\frac{1}{N}\,\frac{dN}{dT}$", "yscale": "log"}
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    sp = os.path.join(HERE, "figs", "tg_vs_tr_zzz.spec.json")
    json.dump(spec, open(sp, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)
    for p in FIG_PROCS:
        print(p, {k: (round(d[p][k]["med"], 3), round((d[p][k]["q84"] - d[p][k]["q16"]) / 2, 3)) for k in ("T_R", "T_g")},
              "w_max med", round(d[p]["w_max"]["med"], 3), "N_eff med", round(d[p]["N_eff"]["med"], 2))


def outside(x, lo, hi):
    """how far x lies outside [lo, hi] (0 inside)"""
    return max(lo - x, x - hi, 0.0)


def fig_family(a):
    """q q~' -> three massive EW bosons: per process the median of T against its half-width (q84 - q16) / 2, one panel
    per factor (F_R, F_g); trained, held out, and held-out ZZZ apart. A held-out median outside the trained medians'
    range is a level the network must extrapolate to."""
    d = json.load(open(os.path.join(DATA, "tg_vvv.json")))
    hw = lambda v, k: (v[k]["q84"] - v[k]["q16"]) / 2
    arm = lambda n, v: "zzz" if n.endswith("_zzz") else ("held" if v["split"] == "heldout" else "train")
    recs = [{"panel": i, "arm": arm(n, v), "x": v[k]["med"], "y": hw(v, k)}
            for i, k in enumerate(("T_R", "T_g")) for n, v in d.items()]
    for k in ("T_R", "T_g"):
        tr = [v[k]["med"] for v in d.values() if v["split"] != "heldout"]
        lo, hi = min(tr), max(tr)
        print(k, "trained medians %.2f to %.2f" % (lo, hi))
        cls = {}
        for n, v in d.items():
            if v["split"] == "heldout":
                cls.setdefault(n.split("_", 2)[2], []).append(outside(v[k]["med"], lo, hi))
        print("   held-out distance outside that range, per final state (max over initial states):",
              {c: round(max(x), 2) for c, x in sorted(cls.items())})
    lab = {"T_R": r"$\mathrm{med}\,T_R$", "T_g": r"$\mathrm{med}\,T_g$"}
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "tg_family_levels"), "records": recs,
            "panels": [{"label": r"$F_R$", "xlabel": lab["T_R"]}, {"label": r"$F_g$", "xlabel": lab["T_g"]}],
            "arms": {"train": {"label": "trained", "color": "C0", "marker": "o", "line": ""},
                     "held": {"label": "held out", "color": "C2", "marker": "s", "line": "", "open": True},
                     "zzz": {"label": r"$q\bar q\to ZZZ$ (held out)", "color": "C1", "marker": "*", "line": "", "ms": 9}},
            "ylabel": r"$(q_{84}(T)-q_{16}(T))/2$", "legend": "upper left"}
    sp = os.path.join(HERE, "figs", "tg_family_levels.spec.json")
    json.dump(spec, open(sp, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)


def species(pdgs):
    """a process's class for neighbours: the counts of gluons, light quarks (b included), tops, charged leptons,
    neutrinos, photons and massive electroweak bosons (W, Z, H) among its final particles"""
    fin = [abs(p) for p in pdgs[2:]]
    cls = ((21,), (1, 2, 3, 4, 5), (6,), (11, 13, 15), (12, 14, 16), (22,), (23, 24, 25))
    return tuple(sum(p in c for p in fin) for c in cls)


def levels(a):
    """every catalog_daniel held-out process: how far its median T lies outside the range of its trained neighbours'
    medians (same species counts), under F_R and under F_g"""
    d = {k: v for k, v in json.load(open(os.path.join(DATA, "tg_all.json"))).items() if "error" not in v}
    by = {}
    for n, v in d.items():
        by.setdefault(species(v["pdgs"]), []).append(n)
    rows = []
    for n, v in d.items():
        if v["split"] != "heldout":
            continue
        nb = [m for m in by[species(v["pdgs"])] if d[m]["split"] != "heldout"]
        if not nb:
            continue
        rows.append((n, len(nb)) + tuple(outside(v[k]["med"], min(d[m][k]["med"] for m in nb),
                                                 max(d[m][k]["med"] for m in nb)) for k in ("T_R", "T_g")))
    r = np.array([x[2:] for x in rows])
    print(len(d), "processes read;", len(rows), "held out with trained neighbours")
    print("outside the neighbours' range: F_R %d, F_g %d; median distance F_R %.2f F_g %.2f; mean F_R %.2f F_g %.2f"
          % ((r[:, 0] > 0).sum(), (r[:, 1] > 0).sum(), np.median(r[:, 0]), np.median(r[:, 1]), r[:, 0].mean(), r[:, 1].mean()))
    print("farther under F_g than F_R:", sum(x[3] > x[2] for x in rows), "nearer:", sum(x[3] < x[2] for x in rows))
    for x in sorted(rows, key=lambda x: x[3] - x[2])[-12:]:
        print("  %-22s neighbours %2d  distance F_R %.2f  F_g %.2f" % x)


def answer_mse(t, c):
    """MSE(ln|M|^2) of a network that answers the constant target c on events of target t"""
    return float(np.mean((np.asarray(t) - c) ** 2))


def zzz(a):
    """why F_g does poorly on u u~ -> ZZZ in Suprio's table (suprio_table.py; trained on Daniel's catalogue): the level med T of
    ZZZ against its trained neighbours' (same species counts) under both factors, the table's misses sqrt(MSE), the MSE
    of answering with the nearest and the farthest neighbour's level, the levels of
    the table's other processes, and the same levels in catalog_v4, which our pair was trained on.
    tg_all.json records no commit; its date is after 9f48a3f1f (tree diagrams only), before the UFO extension; its ZZZ levels, 4.77 and 8.11,
    are those of his PDF (4.77, 8.12). One JSON line for tools/verify_claims.py."""
    from suprio_table import ROWS
    load = lambda f: json.load(open(os.path.join(DATA, f)))
    d = {k: v for k, v in load("tg_all.json").items() if "error" not in v}

    def nbs(n):
        return [m for m in d if species(d[m]["pdgs"]) == species(d[n]["pdgs"]) and d[m]["split"] != "heldout"]
    z = [n for n in d if n.endswith("_zzz")]
    nb = nbs("dc_uux_zzz")
    out = {"n_zzz": len(z), "n_zzz_trained": sum(d[n]["split"] != "heldout" for n in z), "n_neighbours": len(nb)}
    for k in ("T_g", "T_R"):
        v = [d[m][k]["med"] for m in nb]
        zs = [d[n][k]["med"] for n in z]
        out[k] = {"uuzzz": d["dc_uux_zzz"][k]["med"], "zzz_min": min(zs), "zzz_max": max(zs), "nb_min": min(v), "nb_max": max(v),
                  "outside": outside(d["dc_uux_zzz"][k]["med"], min(v), max(v))}
    ev = load("tg_dc_uux_zzz.json")["events"]["T_g"]
    v = [answer_mse(ev, d[m]["T_g"]["med"]) for m in nb]
    out["mse_nearest"], out["mse_farthest"] = min(v), max(v)
    r = ROWS["uux_zzz"]
    out["table"] = {k: {"mse": x, "rms": x ** 0.5} for k, x in zip(("slim_R", "slim_g", "lloca_R", "lloca_g"), r[2:])}
    # the same comparison on every process of the table: does F_g lose where it puts the level further out than F_R?
    rows = {}
    for n, x in ROWS.items():
        m = nbs("dc_" + n)
        o = {k: outside(d["dc_" + n][k]["med"], min(d[i][k]["med"] for i in m), max(d[i][k]["med"] for i in m)) for k in ("T_g", "T_R")}
        rows[n] = {"outside_g": o["T_g"], "outside_R": o["T_R"], "slim_R": x[2], "slim_g": x[3], "lloca_R": x[4], "lloca_g": x[5]}
    out["rows"] = rows
    out["n_rows"] = len(rows)
    for a in ("slim", "lloca"):
        lose = [n for n, x in rows.items() if x[a + "_g"] > x[a + "_R"]]
        out[a] = {"n_lose": len(lose), "lose": lose, "n_lose_further_out": sum(rows[n]["outside_g"] > rows[n]["outside_R"] for n in lose)}
    out["n_lose_both"] = len(set(out["slim"]["lose"]) & set(out["lloca"]["lose"]))
    out["n_further_out"] = sum(x["outside_g"] > x["outside_R"] for x in rows.values())
    L = load("fg_levels.json")["processes"]
    c = species(L["dc_uux_zzz"]["pdgs"])
    tr = {n: v["T_g"][2] for n, v in L.items() if "train" in v["sets"] and "T_g" in v   # tree level, as ZZZ
          and not n.endswith(("_loop", "_nlo")) and species(v["pdgs"]) == c}
    p = {x["name"]: x for x in load("pair_fgpre_v4_summary.json")["rows"] if x["axis"] == "DAN"}["dc_uux_zzz"]
    out["ours"] = {"uuzzz_trained": tr["v4_uux_zzz"], "uuzzz": L["dc_uux_zzz"]["T_g"][2], "nb_min": min(tr.values()),
                   "nb_max": max(tr.values()), "m_g": p["m_g"], "m_R": p["m_R"]}
    print(json.dumps(out))


def selftest():
    assert answer_mse([1.0, 3.0], 0.0) == 5.0
    e = np.linspace(-1, 1, 5)
    h = hist(np.array([-.9, -.1, .1, .9]), e)
    assert np.isclose((h * np.diff(e)).sum(), 1.0)
    fam = vvv_family()
    assert species([1, -1, 23, 23, 23]) == (0, 0, 0, 0, 0, 0, 3) and species([21, 21, 6, -6, 22]) == (0, 0, 2, 0, 0, 1, 0)
    assert outside(1, 2, 3) == 1 and outside(2.5, 2, 3) == 0 and outside(4, 2, 3) == 1
    assert len(fam) == 42 and "dc_ddx_zzz" in fam and "dc_ddx_wpwmz" in fam, len(fam)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "fig", "family", "levels", "zzz", "selftest"])
    ap.add_argument("--procs", default="dc_ddx_zzz,dc_uux_zzz,dc_ddx_zz,dc_ddx_zh,dc_ddx_zzh,dc_ddx_wpwmz")
    a = ap.parse_args()
    {"fetch": fetch, "fig": fig, "family": fig_family, "levels": levels, "zzz": zzz, "selftest": lambda a: selftest()}[a.cmd](a)
