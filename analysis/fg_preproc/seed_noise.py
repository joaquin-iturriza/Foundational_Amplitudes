"""The seed noise of the pair's measure (fg_preproc, design review 2026-12-09): m(p) = med|ln|M|^2_pred - ln|M|^2_true|
per held-out probe p, read on the saved predictions of the catalog_v4 seed runs of one setup
(analysis/catalog_v3/data/short_reads/v4_dimensionless_muon{,_seed2,_seed3,_seed4}/<set>/<probe>.npz, q and t the
predicted and true ln|M|^2). For each seed pair against the first seed: per probe log10(m_a/m_b); the quantiles of its
absolute value over all probes, and per probe set the median of the signed value (the null of a group's median).

    python analysis/fg_preproc/seed_noise.py      prints them and writes data/seed_noise.json
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(os.path.dirname(HERE), "catalog_v3", "data", "short_reads")
RUNS = ["v4_dimensionless_muon", "v4_dimensionless_muon_seed2", "v4_dimensionless_muon_seed3",
        "v4_dimensionless_muon_seed4"]


def med_err(path):
    z = np.load(path)
    return float(np.median(np.abs(z["q"].astype(np.float64) - z["t"].astype(np.float64))))


def main():
    base = {os.path.relpath(f, os.path.join(SR, RUNS[0])): f for f in glob.glob(os.path.join(SR, RUNS[0], "*", "*.npz"))}
    out = {"runs": RUNS, "pairs": {}}
    allabs = []
    for r in RUNS[1:]:
        rows = []
        for rel, f in sorted(base.items()):
            g = os.path.join(SR, r, rel)
            if os.path.exists(g):
                ma, mb = med_err(f), med_err(g)
                if ma > 0 and mb > 0:
                    rows.append((rel.split(os.sep)[0], np.log10(mb / ma)))
        x = np.array([v for _, v in rows])
        sets = sorted({s for s, _ in rows})
        out["pairs"][r] = {"n": len(x), "abs_q": {q: float(np.quantile(np.abs(x), q / 100)) for q in (50, 84, 90, 95)},
                           "set_median": {s: float(np.median([v for t, v in rows if t == s])) for s in sets}}
        allabs.append(np.abs(x))
        print(r, out["pairs"][r]["n"], {k: round(v, 3) for k, v in out["pairs"][r]["abs_q"].items()},
              {k: round(v, 3) for k, v in out["pairs"][r]["set_median"].items()})
    a = np.concatenate(allabs)
    out["pooled_abs_q"] = {q: float(np.quantile(a, q / 100)) for q in (50, 84, 90, 95)}
    sm = [abs(v) for p in out["pairs"].values() for v in p["set_median"].values()]
    out["set_median_abs_max"] = float(max(sm))
    print("pooled |log10 m ratio| quantiles", {k: round(v, 3) for k, v in out["pooled_abs_q"].items()},
          "largest |set median| over pairs and sets", round(out["set_median_abs_max"], 3))
    json.dump(out, open(os.path.join(HERE, "data", "seed_noise.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
