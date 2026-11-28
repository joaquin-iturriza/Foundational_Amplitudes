"""What exists of the catalog comparison (plan catalog_case, D629), in relative measures (D613): per held-out process of
Daniel's split (recipes/catalog_daniel_heldout.yaml, 139 = 96 interpolation + 43 extrapolation), the error of the
network pretrained on Daniel's catalogue against the one pretrained on catalog_v4, zero shot.

Arms (no new run, both read from committed per-event predictions):
  pretrained on Daniel's catalogue: llm_compare part (c)'s best trial (trial_1860, FA-ccin2p3-29ce8950, its emission-scale
    target, 60840 steps), analysis/llm_compare/data/events/c_best_heldout_events.csv (first 1e4 test events per process)
  pretrained on catalog_v4: trial_1262 of cov_v4_long_hpo8_cc_68224 (sigma stage),
    analysis/catalog_daniel/data/v4_trial1262_dan.npz keys __t, __q minus __logF (first 2000 val events per process, no map fitted)
Groups by which pretraining saw the process's relabelling class (analysis/catalog_daniel/data/v4_heldout_overlap.json
for catalog_v4, Daniel's interp/extrap split for his): both, Daniel's only, catalog_v4's only, neither.
Measures per process: median |log(pred/true)| (natural log of |M|^2) and median |Delta|, Delta = pred/true - 1
(asymmetric: a 100x undershoot gives 0.99, a 100x overshoot 99; shown beside, Joaquin 2026-11-28).
Not matched: target, steps, compute, the b mass (massive in Daniel's pools, massless in catalog_v4), events (test 1e4
against val 2000); this is the earlier state, not the test.
Output: figs/existing_cross.{png,pdf}, data/existing_cross.json.
    python3 analysis/catalog_case/existing_cross.py
"""
import csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_v4"))
import plot_style as ps  # noqa: E402
from paper_sec3_figs import scatter_ax  # noqa: E402

DAN = os.path.join(ROOT, "analysis", "catalog_daniel", "data")
GROUPS = ["seen by both", "seen by Daniel's only", "seen by ours only", "seen by neither"]


def main():
    ov = json.load(open(os.path.join(DAN, "v4_heldout_overlap.json")))["processes"]
    dan = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "analysis", "llm_compare", "data", "events",
                                              "c_best_heldout_events.csv"))):
        dan.setdefault(r["process"], []).append((float(r["true_logm2"]), float(r["pred_logm2"])))
    z = np.load(os.path.join(DAN, "v4_trial1262_dan.npz"))
    # __t, __q are the target log(|M|^2 F), F the target's per-event factor (__logF): minus logF gives log|M|^2
    v4 = {n: np.stack([z[n + "__t"] - z[n + "__logF"], z[n + "__q"] - z[n + "__logF"]], 1).astype(float)
          for n in ov if n + "__t" in z}
    assert set(ov) == set(dan) == set(v4), (len(ov), len(dan), len(v4))

    def meas(a):
        d = a[:, 1] - a[:, 0]
        return float(np.median(np.abs(d))), float(np.median(np.abs(np.expm1(d)))), float(np.mean(a[:, 0]))

    def group(n):
        v = ov[n]
        seen_dan, seen_v4 = v["group"] == "interp", bool(v["relabel"] or v["identical"])
        return GROUPS[[(True, True), (True, False), (False, True), (False, False)].index((seen_dan, seen_v4))]

    has_b = lambda n: any(t in ("b", "b~") for t in ov[n]["process"].replace(">", " ").split())
    rec = {n: {"group": group(n), "b": has_b(n), "process": ov[n]["process"],
               "dan": meas(np.array(dan[n])), "v4": meas(v4[n])} for n in sorted(ov)}
    out = {"processes": rec, "summary": {}}
    for g in GROUPS:
        for sub, sel in (("all", lambda n: True), ("no_b", lambda n: not rec[n]["b"]), ("b", lambda n: rec[n]["b"])):
            ns = [n for n in rec if rec[n]["group"] == g and sel(n)]
            if not ns:
                continue
            s = {"n": len(ns)}
            for k, i in (("logratio", 0), ("delta", 1)):
                a, b = np.array([rec[n]["dan"][i] for n in ns]), np.array([rec[n]["v4"][i] for n in ns])
                s[k] = {"median_dan": float(np.median(a)), "median_v4": float(np.median(b)),
                        "v4_below_dan": int((b < a).sum())}
            out["summary"][f"{g}|{sub}"] = s
            print(f"{g:24s} {sub:5s} n={len(ns):3d}  median|log ratio| Daniel's {s['logratio']['median_dan']:.3g} "
                  f"ours {s['logratio']['median_v4']:.3g} (ours lower on {s['logratio']['v4_below_dan']}); "
                  f"median|Delta| {s['delta']['median_dan']:.3g} / {s['delta']['median_v4']:.3g}")
    # same pools, same convention: the mean true log|M|^2 of the two event sets agree per process
    off = np.array([rec[n]["dan"][2] - rec[n]["v4"][2] for n in rec])
    print(f"mean true log|M|^2, Daniel's read minus ours: median {np.median(off):+.3f}, max |.| {np.abs(off).max():.3f}")
    out["true_mean_offset_max"] = float(np.abs(off).max())
    fig, axs = ps.figure(ncols=2)
    for ax, i, lab, name in ((axs[0], 0, r"median $|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$", "logratio"),
                             (axs[1], 1, r"median $|\Delta|$", "delta")):
        groups = [(g, np.array([rec[n]["dan"][i] for n in rec if rec[n]["group"] == g]),
                   np.array([rec[n]["v4"][i] for n in rec if rec[n]["group"] == g])) for g in GROUPS]
        scatter_ax(ax, groups, "pretrained on Daniel's catalogue", "pretrained on our catalogue", name,
                   legend="upper left" if i == 0 else None)
        ax.set_xlabel("Daniel's, " + lab)
        ax.set_ylabel("ours, " + lab)
    json.dump(out, open(os.path.join(HERE, "data", "existing_cross.json"), "w"), indent=1)
    ps.save(fig, os.path.join(HERE, "figs", "existing_cross"))


if __name__ == "__main__":
    main()
