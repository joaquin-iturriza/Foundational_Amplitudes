#!/usr/bin/env python3
"""Interpolation against extrapolation, pIDs against quantum numbers, on each catalogue (catalog_case step 11; Joaquin
2026-12-05: "It would be nice to have a comparison for interpolation and the possible interpolations with pids and QN";
design passed 2026-12-05, `python3 tools/plan.py show catalog_case`).

Input: step 6's zero-shot reads of the four cells (catalog_v4 | Daniel's b-free catalogue) x (quantum numbers | pIDs),
seeds 42-44, each a tools/zero_shot_parent.py --save-dir folder of <probe>.npz (t, q: log|M|^2 truth and prediction).
Per probe m = median |q - t| = median |log(|M|^2_pred/|M|^2_true)|.
Groups, fixed by rule (design): interpolation = Daniel's relabels without b (analysis/catalog_daniel/heldout_twins.json,
his 96 'interpolation' processes, D488); Daniel's new processes without b; our axes by what they extrapolate: more legs
(H2, H2p5), one loop (H5, HD5), hard regions (H7E, H7c), new combinations of seen particles (H1). Probe sets and
the b-free cut from data/embed_reach.json (embed_reach.py @0cc76d77a). D834 (Joaquin 2026-12-05: "I meant
interpolations and extrapolations that both can read"): a group holds only probes of class 'both' (every external id in
the training, so pIDs and quantum numbers can read it); a probe 'seen' by a cell's training is listed apart, except in
the hard regions, which extrapolate in phase space (seen processes are what they test).
Per arm and group: median over probes of the 3-seed mean of log10 m (figure, with the probe-bootstrap 95% interval).
Per catalogue and group: D = median over probes of (log10 m_pID - log10 m_QN), its paired bootstrap 95% over probes
(10000 resamples) and the seed spread of D (std over the three seed-matched D); verdict 'differ' when the interval
excludes 0 and |D| exceeds the seed spread, 'same' when it contains 0, else 'not resolved at 3 seeds'.
The b processes of Daniel's held-out split are out (D646, D834).

    python analysis/catalog_case/interp_read.py --reads v4_qn:42=DIR --reads v4_qn:43=DIR ... (12 folders)
    python analysis/catalog_case/interp_read.py --selftest
Output: data/interp_read.json (on a site $SCRATCH/interp_read.json: the tracked file is written only locally), figs/interp_box.{png,pdf} (per group, the distribution of the per-probe m of each arm), figs/interp_scatter_<catalogue>.{png,pdf} (per probe, m with PDG ids against m with quantum numbers; D846 forbids the pooled-Delta figures here);
--redraw draws the figures from data/interp_read.json; a site run writes only the json (bring it home, then --redraw).
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

CELLS = ["v4_qn", "v4_pid", "dan_qn", "dan_pid"]            # one arm order in every figure
SEEDS = [42, 43, 44]
TRAIN = {"v4": "ours", "dan": "Daniel's"}                  # embed_reach.json's training keys
ARMS = {"v4_qn": {"label": "our catalogue, quantum numbers", "color": "blue", "marker": "o"},
        "v4_pid": {"label": "our catalogue, PDG ids", "color": "orange", "marker": "s", "open": True, "line": "--"},
        "dan_qn": {"label": "Daniel's catalogue, quantum numbers", "color": "vermillion", "marker": "o"},
        "dan_pid": {"label": "Daniel's catalogue, PDG ids", "color": "green", "marker": "s", "open": True,
                        "line": "--"}}   # each arm its own palette colour; PDG ids also dashed and open
# (key, panel label, probe sets); the first is the interpolation, the rest extrapolations
GROUPS = [("interp", "Daniel's relabels", None), ("dan_new", "Daniel's new processes", None),
          ("legs", "more legs", ["H2", "H2p5"]), ("loop", "one loop", ["H5", "HD5"]),
          ("hard", "hard regions", ["H7E", "H7c"]), ("newcomb", "new combinations", ["H1"])]
DAN_SET = "Daniel's held-out"
FLOORS = ("DT", "DTD")
# each type against the floor read in its own sampling: Daniel's split (relabels, his new processes) against DTD
FLOOR_OF = {"interp": "DTD", "dan_new": "DTD"}   # every other group: DT
NBOOT = 10000


def group_probes(reach, twins):
    """{training: {group: [probes]}, training+'_seen': [probes]} from embed_reach (b-free sets) and the relabel list."""
    out = {}
    for c, key in TRAIN.items():
        sets = reach[key]["sets"]
        g = {}
        for k, _, axes in GROUPS:
            if axes is None:
                pool = sets[DAN_SET]
                keep = (lambda n: n in twins) if k == "interp" else (lambda n: n not in twins)
                names = {n: v for n, v in pool.items() if keep(n)}
            else:
                names = {n: v for a in axes for n, v in sets[a].items()}
            # D834: only probes both embeddings read; a seen process is apart only where the group extrapolates in
            # process: the hard regions extrapolate in phase space, so a trained process is what they test
            keep = ("both", "seen") if k == "hard" else ("both",)
            g[k] = sorted(n for n, v in names.items() if v in keep)
            g[k + "_seen"] = sorted(n for n, v in names.items() if v == "seen" and v not in keep)
        out[c] = g
    # each probe's class per training (our axes and Daniel's held-out), for the catalogue comparison
    out["cls"] = {c: {n: v for st in reach[key]["sets"].values() for n, v in st.items()} for c, key in TRAIN.items()}
    # the convention floor (design 2026-12-11): probes both trainings hold, read in our pool conventions: DANID
    # (catalog_v4 entries identical to a process of Daniel's split) and the probes of our axes both trainings saw
    import yaml
    danid = [e["name"] for e in yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_dan_identical.yaml"))["processes"]]
    axes = [a for _, _, ax in GROUPS for a in (ax or [])]
    # seen by both trainings, never by Daniel's alone (that would pull the floor toward his model)
    out["floor"] = sorted(set(danid) | {n for a in axes for n, v in reach[TRAIN["dan"]]["sets"][a].items()
                                         if v == "seen" and reach[TRAIN["v4"]]["sets"][a].get(n) == "seen"})
    # step 4's floors (design 2026-12-11 13:39): the 125 processes both trainings trained, on our catalog-mixture
    # pools (DT, the sampling of our axes) and on Daniel's 13 TeV pools (DTD, the sampling of his held-out split)
    for f in FLOORS:
        out[f] = [e["name"] for e in yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_{f}.yaml"))["processes"]]
    return out


def read_dir(d):
    """{probe: (t, q)} of one zero_shot_parent.py --save-dir folder."""
    r = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True)):   # job_catalog_v3_short.sh: <dir>/<axis>/<probe>.npz
        if ".prev_" in f:   # an earlier job's reads, moved aside by the job
            continue
        with np.load(f) as z:
            r[os.path.basename(f)[:-4]] = (z["t"].astype(float), z["q"].astype(float))
    return r


def boot_median(x, rng, n=NBOOT):
    i = rng.integers(0, len(x), (n, len(x)))
    return np.percentile(np.median(x[i], axis=1), [2.5, 97.5])


def analyse(reads, groups, rng, spreads=None):
    """reads {cell: {seed: {probe: (t, q)}}} -> (result dict with per-probe m, group-median records)."""
    spreads = spreads or json.load(open(f"{HERE}/data/dan_on_v4_seed_spread.json"))
    m = {c: {s: {p: float(np.median(np.abs(q - t))) for p, (t, q) in r.items()} for s, r in reads[c].items()}
         for c in reads}
    res, recs = {"groups": {}, "per_probe": {}}, []
    for gi, (k, lab, _) in enumerate(GROUPS):
        res["groups"][k] = {"label": lab}
        for c in [c for c in CELLS if reads.get(c)]:   # a cell not read yet is left out (Daniel's follow)
            SEEDS = sorted(reads[c])
            probes = [p for p in groups[c.split("_")[0]][k] if all(p in m[c][s] for s in SEEDS)]
            missing = [p for p in groups[c.split("_")[0]][k] if p not in probes]
            lm = np.array([np.mean([np.log10(m[c][s][p]) for s in SEEDS]) for p in probes])
            res["per_probe"].setdefault(k, {})[c] = {p: float(10 ** v) for p, v in zip(probes, lm)}
            if not len(lm):
                res["groups"][k][c] = {"n": 0, "missing": missing}
                continue
            lo, hi = boot_median(lm, rng)
            med = float(np.median(lm))
            res["groups"][k][c] = {"n": len(lm), "missing": missing, "median_m": 10 ** med,
                                   "ci95": [10 ** lo, 10 ** hi]}
            recs.append({"panel": gi, "arm": c, "x": CELLS.index(c), "y": 10 ** med,
                         "yerr": [10 ** med - 10 ** lo, 10 ** hi - 10 ** med]})
        for cat in TRAIN:
            qn, pid = cat + "_qn", cat + "_pid"
            SEEDS = sorted(set(reads.get(qn, {})) & set(reads.get(pid, {})))   # seed-matched replicas
            pr = [p for p in groups[cat][k] if all(p in m[a][s] for a in (qn, pid) for s in SEEDS)]
            if not pr or not SEEDS:
                res["groups"][k][cat + "_D"] = {"n": 0}
                continue
            per = np.array([np.mean([np.log10(m[pid][s][p]) - np.log10(m[qn][s][p]) for s in SEEDS]) for p in pr])
            D = float(np.median(per))
            lo, hi = boot_median(per, rng)
            Ds = [float(np.median([np.log10(m[pid][s][p]) - np.log10(m[qn][s][p]) for p in pr])) for s in SEEDS]
            spread = float(np.std(Ds, ddof=1)) if len(Ds) > 1 else None   # one seed: no spread yet
            if spread is None:   # one pretraining per cell (D922): the interval widened by the measured seed spread
                w = band(k, spreads)
                v = "differ" if (lo - w > 0 or hi + w < 0) else "level"
            else:
                w = None
                v = ("same" if lo <= 0 <= hi else "differ" if abs(D) > spread else f"not resolved at {len(Ds)} seeds")
            res["groups"][k][cat + "_D"] = {"n": len(pr), "D": D, "ci95": [float(lo), float(hi)],
                                           "D_per_seed": Ds, "seed_spread": spread, "band": w, "verdict": v}
        # step 8's rule (feeds D629): Daniel's catalogue against ours at each embedding, on the probes both
        # trainings' groups hold; C = median over probes of log10(m_Daniel / m_ours), > 0 where ours is better
        for emb in ("qn", "pid"):
            a, b = "v4_" + emb, "dan_" + emb
            S = sorted(set(reads.get(a, {})) & set(reads.get(b, {})))
            if not S:
                res["groups"][k]["cat_" + emb] = {"n": 0}
                continue
            cls = groups["cls"]
            # a probe counts only where it is the same class for both trainings (the hard regions keep seen probes:
            # a probe only ours saw would test process coverage there, not phase space); the rest reported apart
            pr = [p for p in groups["v4"][k] if p in groups["dan"][k] and all(p in m[c][s] for c in (a, b) for s in S)]
            same = [p for p in pr if cls["v4"].get(p) == cls["dan"].get(p)]
            apart = [p for p in pr if p not in same]
            res["groups"][k]["cat_" + emb] = cat_stat(same, m, a, b, S, rng, band(k, spreads))
            res["groups"][k]["cat_" + emb + "_apart"] = cat_stat(apart, m, a, b, S, rng, band(k, spreads))
    for f in FLOORS:   # the floors' per-probe m (for their catalogue scatter)
        for c in [c for c in CELLS if reads.get(c)]:
            S = sorted(reads[c])
            res["per_probe"].setdefault(f, {})[c] = {p: float(10 ** np.mean([np.log10(m[c][s][p]) for s in S]))
                                                    for p in groups.get(f, []) if all(p in m[c][s] for s in S)}
    for emb in ("qn", "pid"):   # the convention floors: C where both trainings hold the process
        a, b = "v4_" + emb, "dan_" + emb
        S = sorted(set(reads.get(a, {})) & set(reads.get(b, {})))
        F = {}
        for f, key in (("floor", "floor"),) + tuple((f, "floor_" + f) for f in FLOORS):   # the 18-probe floor beside
            fl = [p for p in groups.get(f, []) if S and all(p in m[c][s] for c in (a, b) for s in S)]
            F[f] = cat_stat(fl, m, a, b, S, rng, float(spreads["bar"]))
            res.setdefault(key, {})[emb] = F[f]
        for k, _, _ in GROUPS:   # step 8's rule: a type counts only beyond its floor, widened intervals apart
            g = res["groups"][k].get("cat_" + emb, {})
            for f, sfx in ((FLOOR_OF.get(k, "DT"), ""), ("floor", "_old")):
                if g.get("n") and F[f].get("n"):
                    g["floor" + sfx] = f
                    g["beyond_floor" + sfx] = bool(g["ci95"][0] - g["band"] > F[f]["ci95"][1] + F[f]["band"])
                    g["C_minus_floor" + sfx] = g["C"] - F[f]["C"]
    return res, recs


def cat_stat(pr, m, a, b, S, rng, w):
    """C = median over probes of log10(m_Daniel / m_ours) (> 0: ours better), its probe-bootstrap 95% interval,
    the verdict on the interval widened by w on each side."""
    if not pr:
        return {"n": 0}
    per = np.array([np.mean([np.log10(m[b][s][p]) - np.log10(m[a][s][p]) for s in S]) for p in pr])
    lo, hi = boot_median(per, rng)
    return {"n": len(pr), "probes": list(pr), "C": float(np.median(per)), "ci95": [float(lo), float(hi)], "band": w,
            "verdict": "ours better" if lo - w > 0 else "ours worse" if hi + w < 0 else "level"}


def band(k, spreads):
    """The seed spread of a group (design 2026-12-09): the largest of its axes' measured spreads of the catalog_v4
    seed pair (data/dan_on_v4_seed_spread.json), the bar where no axis of the group has one."""
    ax = [a for g, _, axes in GROUPS if g == k for a in (axes or [])]
    v = [spreads["v4"]["axes"][a]["spread"] for a in ax if a in spreads["v4"]["axes"]]
    return float(max(v)) if v else float(spreads["bar"])


YL = r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"


# what each group's processes are, the figures' names (Joaquin 2026-12-07: "please write proper names"), from their
# definitions: heldout_twins.json (make_heldout_twins.py), H1 / H2 / H2p5 / H5 (select_catalog_v4.py 'why' texts),
# H7E (sqrt(s_hat) 6-20 TeV, gen_catalog_v4.py) and H7c (pT >= 30 GeV, make_catalog_v3_recipes.py); "\n" breaks a
# scatter panel's label (the box figure's tick labels are one line)
NAMES = {"interp": "relabels",
         "dan_new": "new processes",
         "legs": r"$2\to4$, $2\to5$",
         "loop": "one loop",
         "hard": r"$\sqrt{\hat s}\in[6,20]$ TeV," + "\n" + r"$p_T\geq30$ GeV",
         "newcomb": "new combinations"}


def draw(per_probe, figs, groups=None):
    """Joaquin 2026-12-07 ("please make reasonable plots"): figs/interp_box, per probe group the distribution over
    probes of each arm's m as horizontal box plots, the interpolation on top, the extrapolations below it best to worst
    by the quantum-number arm's median;
    figs/interp_scatter_<catalogue>, one panel per group in the same order, one point per probe, m with PDG ids
    against m with quantum numbers, y = x drawn, one x = y range for every panel."""
    from tools.plot import draw as pdraw
    cells = [c for c in CELLS if any(c in v for v in per_probe.values())]
    one = len({c.split("_")[0] for c in cells}) == 1   # one catalogue read: arms named by the embedding alone
    arms = {c: dict(ARMS[c], label=ARMS[c]["label"].split(", ")[1] if one else ARMS[c]["label"]) for c in cells}
    ref = cells[0]
    # the interpolation (Daniel's relabels) on top, then the extrapolations best to worst by the first arm's median
    order = ["interp"] * bool(per_probe.get("interp", {}).get(ref)) + sorted((k for k, _, _ in GROUPS[1:] if per_probe.get(k, {}).get(ref)),
                                key=lambda k: np.median(list(per_probe[k][ref].values())))
    lab = NAMES
    # every arm on the probes all arms read (2026-12-11: each arm's own set drew 22 one-loop probes against 6)
    common = {k: [p for p in per_probe[k][ref] if all(p in per_probe[k].get(c, {}) for c in cells)] for k in order}
    recs = [{"arm": c, "group": g, "y": per_probe[k][c][p]} for g, k in enumerate(order) for c in cells
            for p in common[k]]
    for k in order:   # the caption's numbers: probes, each arm's median over probes, probes where PDG ids do worse
        pp = per_probe[k]
        both = [p for p in pp[ref] if all(p in pp[c] for c in cells)]
        print(f"{k:8s} n={len(both):3d} " + " ".join(f"{c} med={np.median([pp[c][p] for p in both]):.3g}"
              for c in cells) + "".join(f" {cat}: pid>qn {sum(pp[cat + '_pid'][p] > pp[cat + '_qn'][p] for p in both)}"
              for cat in TRAIN if cat + "_pid" in pp and cat + "_qn" in pp))
    pdraw({"kind": "box", "out": f"{figs}/interp_box", "records": recs, "arms": arms, "groups": [lab[k] for k in order],
           "xscale": "log", "xlabel": YL, "legend": "upper right", "row_in": 0.7, "legend_pt": "min"})
    QX, QY = YL[:-1] + r"_{\rm QN}$", YL[:-1] + r"_{\rm PDG}$"
    for cat in TRAIN:
        qn, pid = cat + "_qn", cat + "_pid"
        ks = [k for k in order if pid in per_probe[k]]
        r = [{"panel": i, "x": per_probe[k][qn][p], "y": per_probe[k][pid][p]} for i, k in enumerate(ks)
             for p in per_probe[k][qn] if p in per_probe[k][pid]]
        if not r:
            continue
        pdraw({"kind": "diag", "out": f"{figs}/interp_scatter_{cat}", "records": r, "arms": {},
               "panels": [{"label": lab[k]} for k in ks], "point": {"label": "one process", "color": "blue", "ms": 3, "alpha": 0.6},
               "diag_label": "$y=x$", "xscale": "log", "yscale": "log", "xlabel": QX, "ylabel": QY,
               "legend": "lower right"})
    for emb, name in (("qn", "QN"), ("pid", "PDG")):   # step 8: Daniel's catalogue against ours, probes both groups hold
        a, b = "v4_" + emb, "dan_" + emb
        ks = [k for k in order if a in per_probe[k] and b in per_probe[k]]
        # only the probes the comparison counts (same class for both trainings: the hard regions' 16 of 60)
        cnt = {k: set(per_probe[k][a]) if groups is None else set(groups.get(k, {}).get("cat_" + emb, {}).get("probes", []))
               for k in ks}
        ks = [k for k in ks if cnt[k]]   # a group the comparison counts no probe of gets no panel
        r = [{"panel": i, "x": per_probe[k][a][p], "y": per_probe[k][b][p]} for i, k in enumerate(ks)
             for p in per_probe[k][a] if p in per_probe[k][b] and p in cnt[k]]
        if not r:
            continue
        pdraw({"kind": "diag", "out": f"{figs}/catalog_scatter_{emb}", "records": r, "arms": {},
               "panels": [{"label": lab[k]} for k in ks], "point": {"label": "one process", "color": "blue", "ms": 3, "alpha": 0.6},
               "diag_label": "$y=x$", "xscale": "log", "yscale": "log",
               "xlabel": YL[:-1] + r"_{\rm ours}$", "ylabel": YL[:-1] + r"_{\rm Daniel}$", "legend": "lower right"})
    # step 4: the floors' processes (trained by both), Daniel's catalogue against ours, one panel per embedding and pools
    ks = [(f, e) for f in FLOORS for e in ("qn", "pid") if per_probe.get(f, {}).get("v4_" + e) and per_probe[f].get("dan_" + e)]
    r = [{"panel": i, "x": per_probe[f]["v4_" + e][p], "y": per_probe[f]["dan_" + e][p]} for i, (f, e) in enumerate(ks)
         for p in per_probe[f]["v4_" + e] if p in per_probe[f]["dan_" + e]]
    if r:
        pl = {"DT": "our pools", "DTD": "Daniel's pools", "qn": "quantum numbers", "pid": "PDG ids"}
        pdraw({"kind": "diag", "out": f"{figs}/floor_scatter", "records": r, "arms": {},
               # top row (our pools): every point above y = x, so the labels go to the empty side of the diagonal
               "panels": [{"label": f"{pl[f]},\n{pl[e]}", "loc": ("upper right" if i == 0 else "lower right") if f == "DT" else "upper left"}
                          for i, (f, e) in enumerate(ks)],   # panel 0's lower right holds the legend
               "point": {"label": "one process", "color": "blue", "ms": 3, "alpha": 0.6},
               "diag_label": "$y=x$", "xscale": "log", "yscale": "log",
               "xlabel": YL + ", our catalogue", "ylabel": "Daniel's catalogue,\n" + YL, "legend": "lower right"})


def selftest():
    """Synthetic reads: pIDs 2x worse than quantum numbers on the interpolation, equal elsewhere."""
    rng = np.random.default_rng(0)
    groups = {c: {k: [f"{k}_{i}" for i in range(20)] for k, _, _ in GROUPS} for c in TRAIN}
    groups["cls"] = {c: {f"{k}_{i}": "both" for k, _, _ in GROUPS for i in range(20)} for c in TRAIN}
    groups["cls"]["dan"].update({f"hard_{i}": "seen" for i in range(5)})   # 5 hard probes only Daniel's training saw
    groups["floor"] = [f"newcomb_{i}" for i in range(5)]
    groups["DT"], groups["DTD"] = [f"legs_{i}" for i in range(20)], [f"dan_new_{i}" for i in range(20)]
    reads = {}
    for c in CELLS:
        reads[c] = {}
        for s in SEEDS:
            r = {}
            for k, _, _ in GROUPS:
                for i in range(20):
                    t = rng.normal(0, 1, 500)
                    sc = 0.1 * (1 + i / 20) * (2.0 if (k == "interp" and c.endswith("pid")) else 1.0)
                    r[f"{k}_{i}"] = (t, t + rng.normal(0, sc * (1 + 0.02 * (s - 43)), 500))
            reads[c][s] = r
    res, recs = analyse(reads, groups, rng)
    g = res["groups"]
    for cat in TRAIN:
        assert g["interp"][cat + "_D"]["verdict"] == "differ", g["interp"][cat + "_D"]
        assert abs(g["interp"][cat + "_D"]["D"] - np.log10(2)) < 0.05
        assert g["legs"][cat + "_D"]["verdict"] in ("same", "not resolved at 3 seeds"), g["legs"][cat + "_D"]
    assert len(recs) == len(GROUPS) * len(CELLS)
    one = {c: {42: reads[c][42]} for c in CELLS}   # one pretraining per cell (D922): verdicts on the widened interval
    g = analyse(one, groups, rng)[0]["groups"]
    for cat in TRAIN:
        assert g["interp"][cat + "_D"]["verdict"] == "differ", g["interp"][cat + "_D"]
        assert g["legs"][cat + "_D"]["verdict"] == "level", g["legs"][cat + "_D"]
    assert all(g[k]["cat_" + e]["verdict"] == "level" for k, _, _ in GROUPS for e in ("qn", "pid") if k != "interp")
    assert all("beyond_floor" in g[k]["cat_qn"] for k, _, _ in GROUPS), "floor rule missing"
    assert not any(g[k]["cat_qn"]["beyond_floor"] for k, _, _ in GROUPS)   # no effect: nothing beyond the floor
    assert all(g[k]["cat_qn"]["floor"] == ("DTD" if k in ("interp", "dan_new") else "DT") for k, _, _ in GROUPS)
    assert all("beyond_floor_old" in g[k]["cat_qn"] for k, _, _ in GROUPS), "old floor not beside"
    assert g["hard"]["cat_qn"]["n"] == 15 and g["hard"]["cat_qn_apart"]["n"] == 5, g["hard"]["cat_qn"]["n"]
    # the convention floor holds only probes both trainings saw (review 2026-12-11: Daniel's-only probes leaked in)
    real = group_probes(json.load(open(f"{HERE}/data/embed_reach.json")),
                        json.load(open(f"{ROOT}/analysis/catalog_daniel/heldout_twins.json")))
    assert all(real["cls"][c].get(p, "seen") == "seen" for c in TRAIN for p in real["floor"]), real["floor"]
    assert len(real["DT"]) == len(real["DTD"]) == 125 and all(p.startswith("v4_") for p in real["DT"]) \
        and all(p.startswith("dc_") for p in real["DTD"]), (len(real["DT"]), len(real["DTD"]))
    print("selftest ok")


def out_json():
    """data/interp_read.json is tracked: a site writes its copy to $SCRATCH, so the site checkout stays clean and
    `site sync` keeps working; the copy is brought home and committed from the local checkout."""
    import siteconf
    return f"{HERE}/data/interp_read.json" if siteconf.SITE == "local" else os.path.join(siteconf.SCRATCH, "interp_read.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", action="append", default=[], metavar="CELL:SEED=DIR")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--redraw", action="store_true", help="draw from data/interp_read.json (its records and per-probe m)")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.redraw:
        res = json.load(open(out_json()))
        return draw(res["per_probe"], f"{HERE}/figs", res["groups"])
    reads = {c: {} for c in CELLS}
    for kv in a.reads:
        cs, d = kv.split("=", 1)
        c, s = cs.split(":")
        reads[c][int(s)] = read_dir(d)
    gone = [f"{c}:{s}" for c in CELLS for s in SEEDS if s not in reads[c]]
    if gone:   # D834's first read: catalog_v4 at seed 42 alone; the rest follows as its runs finish
        print("PARTIAL read, not yet read: " + " ".join(gone))
    reach = json.load(open(f"{HERE}/data/embed_reach.json"))
    twins = json.load(open(f"{ROOT}/analysis/catalog_daniel/heldout_twins.json"))
    groups = group_probes(reach, twins)
    res, recs = analyse(reads, groups, np.random.default_rng(42))
    res["floor_probes"] = {f: groups[f] for f in ("floor",) + FLOORS}
    res["seen_apart"] = {c: {k: groups[c][k + "_seen"] for k, _, _ in GROUPS} for c in TRAIN}
    res["reads"] = a.reads
    res["records"] = recs   # what the group figures plot (per_probe: the probe figures), for --redraw at home
    json.dump(res, open(out_json(), "w"), indent=1)
    import siteconf
    if siteconf.SITE == "local":   # a site draws nothing: the figures' layout files are tracked; --redraw at home
        draw(res["per_probe"], f"{HERE}/figs", res["groups"])
    for k, lab, _ in GROUPS:
        for cat in TRAIN:
            r = res["groups"][k][cat + "_D"]
            if r.get("n"):
                print(f"{lab:24s} {cat:4s} n={r['n']:3d} D={r['D']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]"
                      f" seed spread {r['seed_spread']} band {r.get('band')}: {r['verdict']}")
        for e in ("qn", "pid"):
            r = res["groups"][k].get("cat_" + e, {})
            if r.get("n"):
                print(f"{lab:24s} Daniel/ours {e:3s} n={r['n']:3d} C={r['C']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]"
                      f" band {r['band']:.3f}: {r['verdict']}; against {r.get('floor')}: C-C0 {r.get('C_minus_floor', float('nan')):+.3f},"
                      f" beyond: {r.get('beyond_floor')}; 18-probe floor: C-C0 {r.get('C_minus_floor_old', float('nan')):+.3f},"
                      f" beyond: {r.get('beyond_floor_old')}")
            r = res["groups"][k].get("cat_" + e + "_apart", {})
            if r.get("n"):
                print(f"{lab:24s}   apart (class differs) {e:3s} n={r['n']:3d} C={r['C']:+.3f}")
    for key in ("floor",) + tuple("floor_" + f for f in FLOORS):
        for e, r in res.get(key, {}).items():
            if r.get("n"):
                print(f"{key:9s} {e:3s} n={r['n']:3d} C={r['C']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
