"""finetune_mechanism step [5] (design_2026-12-18.txt step C v2; D539 "But these input settings were decided for a
reason? why are they causing a problem now?"): the pair logarithms (model.input_pair_logs=5) at their adoption setup
(D374, D392: job_kit.sh mode A, catalog trial_1262 base, LLoCa muP, batch 16384, 8000 steps, cosine, e+e- -> u u~ g,
1e5 events). Four arms: off (no input setting) and soft (rescale, input_soft_eps 1e-8) from step A, seeds 42-47; pair
(pair logs only) seeds 42-47 and softpair (rescale + pair logs, the adopted combination) seeds 42-47 (45-47 the
pre-registered extension: at three seeds its collinear branch differed between the 2-sigma and t intervals).

Measures per run, MSE(log10|M|^2) from tools/kit_predict.py's kit_result.json: deepest collinear stratum
(coll_y 1e-7..1e-6), bulk_test, deepest soft stratum (soft_x 1e-7..1e-6); and best validation mu-MSE in log10|M|^2
units (min val_mse_curve x prepd_std^2 / ln(10)^2). Ratios (design: unpaired, mode A fixes the data across seeds):
r = geometric-mean ratio with 2-sigma interval from each arm's own seed log-sd (zng4g_d1e3_read.ratio), and the t
interval (Welch, t at the Welch-Satterthwaite dof) beside. Blow-ups (validation above 10x its best so far) are listed
and read at their best checkpoint.

    python3 analysis/finetune_mechanism/pairlogs_read.py [--cached]
        -> data/pairlogs.json, figs/pairlogs.spec.json, figs/pairlogs (tools/plot.py)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from analysis.common.readers import site_python  # noqa: E402
from zng4g_d1e3_read import ratio  # noqa: E402
from d374rep_read import REMOTE  # noqa: E402

SEEDS = {"off": range(42, 48), "soft": range(42, 48), "pair": range(42, 48), "softpair": range(42, 48)}   # softpair 45-47: the pre-registered extension
RATIOS = (("softpair", "soft"), ("pair", "off"), ("softpair", "off"))
MEASURES = ("coll", "bulk", "soft", "val")
LN10SQ = float(np.log(10) ** 2)
# the single runs of 2026-11-11 the settings were adopted on (kit_fig_A_inputs.json), one seed each
ADOPT = {"off": "kit_A_ee_uug_me2_n100000_t8000", "soft": "kit_A_ee_uug_me2_n100000_t8000_softrescale",
         "pair": "kit_A_ee_uug_me2_n100000_t8000_pairlogs", "softpair": "kit_A_ee_uug_me2_n100000_t8000_softpair"}


def run_dir(a, s):
    return f"runs/kit/kit_A_ee_uug_me2_n100000_t8000_d374rep_{a}_seed{s}"


def deepest(strata, kind):
    sub = {k: v for k, v in strata.items() if f"/{kind}_" in k and v is not None}
    if not sub:
        return None
    return sub[min(sub, key=lambda k: float(k.split(f"/{kind}_")[1].split("_")[0]))]   # lowest lower edge


def welch_t(a, b):
    la, lb = np.log(a), np.log(b)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    h = float(stats.t.ppf(0.975, dof) * np.sqrt(va + vb))
    lr = la.mean() - lb.mean()
    return {"lo": float(np.exp(lr - h)), "hi": float(np.exp(lr + h)), "dof": float(dof)}


def adoption():
    d = json.load(open(os.path.join(ROOT, "analysis", "kit_benchmark", "data", "kit_fig_A_inputs.json")))["runs"]
    out = {}
    for a, k in ADOPT.items():
        st = {n: v["logmse"] for n, v in d[k]["strata"].items()}
        out[a] = {"coll": deepest(st, "coll_y"), "bulk": st["bulk_test/bulk/log10_me2"], "soft": deepest(st, "soft_x")}
    return out


def main():
    cache = os.path.join(HERE, "data", "pairlogs_raw.json")
    if "--cached" in sys.argv:
        raw = json.load(open(cache))
    else:
        args = [f"'uug|{a}|{s}#{run_dir(a, s)}'" for a in SEEDS for s in SEEDS[a]]
        raw = site_python(REMOTE, args, "D374REP")
        json.dump(raw, open(cache, "w"))
    res = {"missing": [], "blowups": [], "blowup_at": {}, "arms": {}, "ratios": {}}
    vals = {}
    for k, v in raw.items():
        _, a, s = k.split("|")
        if not v.get("val_mse_curve") or "std" not in v or not v.get("strata"):
            res["missing"].append(k)
            continue
        c = np.array(v["val_mse_curve"], float) * v["std"] ** 2 / LN10SQ
        if np.any(c > 10 * np.minimum.accumulate(c)):
            res["blowups"].append(k)
            res["blowup_at"][k] = float((np.argmax(c > 10 * np.minimum.accumulate(c)) + 1) / len(c))
        st = v["strata"]
        vals.setdefault(a, {})[int(s)] = {"coll": deepest(st, "coll_y"), "bulk": st["bulk_test/bulk/log10_me2"],
                                          "soft": deepest(st, "soft_x"), "val": float(c.min())}
    for a in SEEDS:
        res["arms"][a] = {m: [vals.get(a, {}).get(s, {}).get(m) for s in SEEDS[a]] for m in MEASURES}
        res["arms"][a]["seeds"] = list(SEEDS[a])
    ad = adoption()
    res["adoption"] = ad
    for x, y in RATIOS:
        for m in MEASURES:
            a, b = res["arms"][x][m], res["arms"][y][m]
            if any(v is None for v in a + b):
                continue
            r = ratio(np.array(a), np.array(b))
            r["t"] = welch_t(np.array(a), np.array(b))
            if m != "val":
                r["one_seed"] = ad[x][m] / ad[y][m]   # the 2026-11-11 one-seed ratio
            res["ratios"][f"{x}/{y}|{m}"] = r
    json.dump(res, open(os.path.join(HERE, "data", "pairlogs.json"), "w"), indent=1)
    for k, r in res["ratios"].items():
        print(f"{k:22s} r {r['r']:.3g} [{r['lo']:.3g},{r['hi']:.3g}] t [{r['t']['lo']:.3g},{r['t']['hi']:.3g}]"
              + (f" one-seed {r['one_seed']:.3g}" if "one_seed" in r else ""))
    print("missing", res["missing"], "blowups", res["blowup_at"])
    plot(res)
    print(json.dumps(res))   # last line: the numbers for % claim: lines (tools/verify_claims.py)


ORDER = ("off", "pair", "soft", "softpair")
NAMES = ["momenta\nas given", "pair\nlogs", "log-\nrescaled", "both\nsettings"]
XPOS = (0, 1, 2.6, 3.8)   # two pairs: without and with the pair logs, on the momenta as given and on the rescaled ones
PANELS = [("coll", "$e^+e^-\\to u\\bar u g$, collinear quark and gluon\n$10^{-7}<s_{qg}/s<10^{-6}$"),
          ("soft", "$e^+e^-\\to u\\bar u g$, soft gluon\n$10^{-7}<2E_g/\\sqrt{s}<10^{-6}$"),
          ("bulk", "$e^+e^-\\to u\\bar u g$, flat phase space\nwith $s_{ij}/s>0.01$"),
          ("val", r"$e^+e^-\to u\bar u g$, best validation")]


def plot(res):   # dup-ok: four arms and their own panels; folding into d374rep_read.plot (shortcut: one panels helper for both readers, when either changes next)
    """Per panel the four input arms, each the geometric mean over its seeds with a bar of one seed s.d. in log
    (D254: means with error bars, never one marker per seed), and the single run of each arm the settings were adopted
    on (2026-11-11) beside, as fig:ftm_d374rep."""
    arms = {"seeds": {"label": "geometric mean over seeds,\nbar: one seed s.d. in log", "color": "black", "marker": "o", "line": ""},
            "adopt": {"label": "the single run of each arm the\nsettings were adopted on (set right)", "color": "grey", "marker": "*",
                      "line": "", "ms": 9}}
    recs = []
    for i, (m, _) in enumerate(PANELS):
        for x, a in zip(XPOS, ORDER):
            ly = np.log(np.array(res["arms"][a][m], float))
            g, sd = float(np.exp(ly.mean())), float(ly.std(ddof=1))
            recs.append({"panel": i, "arm": "seeds", "x": x, "y": g, "yerr": [g - g * np.exp(-sd), g * np.exp(sd) - g]})
            if m != "val":
                recs.append({"panel": i, "arm": "adopt", "x": x + 0.2, "y": res["adoption"][a][m]})
    ticks = {"xticks": list(XPOS), "xticklabels": NAMES}
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "pairlogs"), "records": recs, "arms": arms,
            "panels": [{"label": lab, "ylabel": r"$\mathrm{MSE}(\log_{10}|\mathcal{M}|^2)$", **ticks,
                        **({"ylim": [8e-5, None]} if m == "bulk" else {})} for m, lab in PANELS],   # the both-settings star above the axis
            "ncols": 2, "legend_panel": 0, "legend": "lower left", "sharey": False, "yscale": "log", "xlim": [-0.6, 4.3]}   # the legend where the collinear panel has no data
    path = os.path.join(HERE, "figs", "pairlogs.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)


if __name__ == "__main__":
    main()
