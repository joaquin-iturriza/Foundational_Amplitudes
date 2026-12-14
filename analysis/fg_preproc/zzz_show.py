"""fg_preproc, Joaquin 2026-12-14 on Suprio's d d~ -> ZZZ ("can you actually show me instead of just telling me in
words?"): F_g against F_R on held-out d dbar -> ZZZ (Daniel's held-out set, 13 TeV MadEvent test pool, 2000 events),
from the catalog_v4 pair's zero-shot reads that gave m_g 0.215 against m_R 0.624 (FA-jeanzay-d15f7506 F_g,
FA-jeanzay-a09bc227 F_R; per event in data/per_event.json, per_event.py fetch).

    python analysis/fg_preproc/zzz_show.py      figs/zzz_delta (Delta histograms), figs/zzz_regions (med|Delta| per
                                                sqrt(s_hat) quintile); prints the numbers

Delta = ln(|M|^2_pred/|M|^2_true) per event; regions: the five equal-count quintiles of sqrt(s_hat) of these events.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIGS = os.path.join(HERE, "figs")
ARMS = {"g": {"label": r"target $\ln|\mathcal{M}|^2-\ln F_g$", "color": "C0", "marker": "o"},
        "R": {"label": r"target $\ln|\mathcal{M}|^2-\ln F_R$", "color": "C1", "marker": "s", "open": True}}
NQ = 5
# the seed band: the pooled 90% quantile of |log10(m_a/m_b)| per held-out probe over pairs of catalog_v4 pretraining
# seeds (data/seed_noise.json, seed_noise.py; the pair design's probe threshold)
SEED = json.load(open(os.path.join(HERE, "data", "seed_noise.json")))


def stats(d):
    t = np.asarray(d["lnM2"])
    rs = np.exp(0.5 * np.asarray(d["ln_shat"]))
    cut = np.quantile(rs, np.linspace(0, 1, NQ + 1))
    reg = np.clip(np.searchsorted(cut, rs, side="right") - 1, 0, NQ - 1)
    out = {"cuts_GeV": cut.tolist()}
    for a in ARMS:
        e = np.asarray(d["pred_" + a]) - t
        out[a] = {"m": float(np.median(np.abs(e))), "bias": float(np.median(e)), "n": int(e.size),
                  "regions": [{"x": float(np.median(rs[reg == i])), "m": float(np.median(np.abs(e[reg == i]))),
                               "bias": float(np.median(e[reg == i])), "n": int((reg == i).sum())} for i in range(NQ)]}
    return out


def main():
    d = json.load(open(os.path.join(HERE, "data", "per_event.json")))["probes"]["DAN/dc_ddx_zzz"]
    s = stats(d)
    b = SEED["pooled_abs_q"]["90"]
    s["seed_band_log10"] = b
    print(json.dumps(s))
    E = {a: np.asarray(d["pred_" + a]) - np.asarray(d["lnM2"]) for a in ARMS}
    lo, hi = min(x.min() for x in E.values()), max(x.max() for x in E.values())
    edges = np.linspace(lo, hi, 61)
    spec = {"kind": "delta", "out": os.path.join(FIGS, "zzz_delta"), "arms": ARMS,
            "process": r"$d\bar d\to ZZZ$", "process_loc": "upper right", "legend": "upper left", "ylim": [0.7, 4e3],
            "records": [{"arm": a, "edges": edges.tolist(), "counts": np.histogram(E[a], edges)[0].tolist()} for a in ARMS]}
    arms2 = dict(ARMS, bars={"label": "90% range of a second seed", "color": "grey", "marker": "|", "line": "", "ms": 10,
                             "key": True})
    spec2 = {"kind": "metric", "out": os.path.join(FIGS, "zzz_regions"), "arms": arms2, "legend": "upper left",
             "ncol": 3, "legend_pt": "min", "process": r"$d\bar d\to ZZZ$", "process_loc": "lower right", "xscale": "log", "yscale": "log",
             "xlabel": r"$\sqrt{\hat s}$ [GeV]",
             "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
             "xticks": [300, 400, 600, 1000], "xticklabels": ["300", "400", "600", "1000"],
             "yticks": [0.1, 0.2, 0.3, 0.5, 1.0], "yticklabels": ["0.1", "0.2", "0.3", "0.5", "1"], "ylim": [0.08, 1.5],
             "records": [{"arm": a, "x": r["x"], "y": r["m"], "yerr": [r["m"] * (1 - 10 ** -b), r["m"] * (10 ** b - 1)]}
                         for a in ARMS for r in s[a]["regions"]]}
    for sp in (spec, spec2):
        p = sp["out"] + ".spec.json"
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
