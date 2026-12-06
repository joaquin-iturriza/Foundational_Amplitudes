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
Output: data/interp_read.json (on a site $SCRATCH/interp_read.json: the tracked file is written only locally), figs/interp_groups_{daniel,ours}.{png,pdf}, figs/interp_probes_<group>_<catalogue>.{png,pdf} (per probe, each arm's m; D846 forbids the pooled-Delta figures here);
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


def analyse(reads, groups, rng):
    """reads {cell: {seed: {probe: (t, q)}}} -> (result dict with per-probe m, group-median records)."""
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
            v = ("same" if lo <= 0 <= hi else "interval excludes 0; seed spread not yet measured" if spread is None
                 else "differ" if abs(D) > spread else f"not resolved at {len(Ds)} seeds")
            res["groups"][k][cat + "_D"] = {"n": len(pr), "D": D, "ci95": [float(lo), float(hi)],
                                           "D_per_seed": Ds, "seed_spread": spread, "verdict": v}
    return res, recs


YL = r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"


def draw(recs, per_probe, figs):
    """Canvases of at most 1x2 / 2x2 (Joaquin's figure rules), legend inside the first panel: Daniel's split (his
    relabels = interpolation, his new processes) in one 1x2, our four extrapolation axes in one 2x2, one y range."""
    from tools.plot import draw as pdraw
    ys = [r["y"] - r["yerr"][0] for r in recs] + [r["y"] + r["yerr"][1] for r in recs]
    ylim = [min(ys) / 3, max(ys) * 3] if ys else None   # shared by both canvases, just past the data: legend room above, label below
    for name, keys in (("daniel", ["interp", "dan_new"]), ("ours", ["legs", "loop", "hard", "newcomb"])):
        idx = [i for i, (k, _, _) in enumerate(GROUPS) if k in keys]
        r = [dict(d, panel=idx.index(d["panel"])) for d in recs if d["panel"] in idx]
        pdraw({"kind": "panels", "out": f"{figs}/interp_groups_{name}", "records": r, "arms": ARMS, "ylabel": YL,
               "yscale": "log", "ylim": ylim, "ncols": 2, "panel_loc": "lower right",
               "panels": [{"label": GROUPS[i][1], "xticks": []} for i in idx], "xlim": [-0.6, len(CELLS) - 0.4]})
    # D846 forbids the pooled-Delta figures for this comparison; per probe instead (main session 2026-12-06): x orders
    # the probes best to worst by the quantum-number arm's m, y carries both arms' m of that probe on one log axis
    for k, lab, _ in GROUPS:
        for cat in TRAIN:
            qn, pid = cat + "_qn", cat + "_pid"
            pp = per_probe.get(k, {})
            if qn not in pp:
                continue
            r = [{"arm": c, "x": pp[qn][p], "y": pp[c][p]} for c in (qn, pid) if c in pp for p in pp[c] if p in pp[qn]]
            arms = {c: dict(ARMS[c], label=ARMS[c]["label"].split(", ")[1]) for c in (qn, pid)}
            arms[qn].update(line="-")
            arms[pid].update(line="")
            lo, hi = min(d["x"] for d in r), max(d["x"] for d in r)
            xt = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if lo <= v <= hi]   # labelled 1-2-5 ticks: a log
            # axis under two decades otherwise labels its minor ticks, which collide
            pdraw({"kind": "metric", "out": f"{figs}/interp_probes_{k}_{cat}", "records": r, "arms": arms,
                   "xscale": "log", "yscale": "log", "ylabel": YL, "room": True, "xticks": xt,
                   "xticklabels": [f"{v:g}" for v in xt],
                   "xlabel": YL[:-1] + r"_{\rm QN}$"})


def selftest():
    """Synthetic reads: pIDs 2x worse than quantum numbers on the interpolation, equal elsewhere."""
    rng = np.random.default_rng(0)
    groups = {c: {k: [f"{k}_{i}" for i in range(20)] for k, _, _ in GROUPS} for c in TRAIN}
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
        return draw(res["records"], res["per_probe"], f"{HERE}/figs")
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
    res["seen_apart"] = {c: {k: groups[c][k + "_seen"] for k, _, _ in GROUPS} for c in TRAIN}
    res["reads"] = a.reads
    res["records"] = recs   # what the group figures plot (per_probe: the probe figures), for --redraw at home
    json.dump(res, open(out_json(), "w"), indent=1)
    import siteconf
    if siteconf.SITE == "local":   # a site draws nothing: the figures' layout files are tracked; --redraw at home
        draw(recs, res["per_probe"], f"{HERE}/figs")
    for k, lab, _ in GROUPS:
        for cat in TRAIN:
            r = res["groups"][k][cat + "_D"]
            if r.get("n"):
                print(f"{lab:24s} {cat:4s} n={r['n']:3d} D={r['D']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]"
                      f" seed spread {r['seed_spread']}: {r['verdict']}")


if __name__ == "__main__":
    main()
