#!/usr/bin/env python3
"""Why catalog_v4 pretrainings read some of Daniel's 13 TeV pools of processes both catalogues trained at m ~ 1
(catalog_case step 4, 2026-12-14): per probe of the DTD and DT reads, the per-event Delta = q - t
(log|M|^2 pred - true) split into its level med(Delta) and its shape med|Delta - med(Delta)|; a level that carries m
points at a normalisation (couplings, coupling orders, alpha_s), a shape at kinematics (cuts, phase space). Beside it
the pool's per-event alpha_s sidecar (median, spread) for the DTD pool and its catalog_v4 twin.

    python analysis/catalog_case/dtd_bias.py --reads v4_qn=DIR --reads dan_qn=DIR   (a CPU job on the site)
Output: $SCRATCH/dtd_bias.json (bring home to data/dtd_bias.json)."""
import argparse, glob, json, os, sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def alphas(name):
    import siteconf
    f = sorted(glob.glob(os.path.join(siteconf.DATA_DIR, f"{name}_*_test_*alphas.npy")))
    if not f:
        return None
    a = np.load(f[0])
    return {"median": float(np.median(a)), "q05": float(np.quantile(a, 0.05)), "q95": float(np.quantile(a, 0.95))}


def split(d):
    return {"m": float(np.median(np.abs(d))), "level": float(np.median(d)), "shape": float(np.median(np.abs(d - np.median(d))))}


def draw(path):
    """figs/dtd_level_shape: per process, the shape med|Delta - med(Delta)| against the level |med(Delta)|, one panel per
    pretraining, one colour per pool set (Daniel's 13 TeV pools, our catalog_v4 pools of the same processes)."""
    from tools.plot import draw as pdraw
    d = json.load(open(path))
    X = r"$|\mathrm{med}\,\Delta|$, $\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$"
    r = [{"panel": i, "arm": "dc" if n.startswith("dc_") else "v4", "x": max(abs(v[c]["level"]), 1e-4), "y": v[c]["shape"]}
         for i, c in enumerate(("v4_qn", "dan_qn")) for n, v in d.items() if c in v]   # |level| floored at 1e-4 for the log axis
    pdraw({"kind": "diag", "out": f"{HERE}/figs/dtd_level_shape", "records": r, "diag_label": "$y=x$",
           "arms": {"dc": {"label": "Daniel's pools", "color": "vermillion", "marker": "o"},
                    "v4": {"label": "our pools", "color": "blue", "marker": "s", "open": True}},
           # the panel names the training catalogue (as interp_read.py names it; check_caption refuses catalog_v4 on a figure); labels lower right and legend upper left: the upper-left label collided
           # with the low-level points and opened the shared range to 1e-14 (cold read 2026-12-14: empty decades)
           "panels": [{"label": "trained on our catalogue", "loc": "lower right"},
                      {"label": "trained on Daniel's catalogue", "loc": "lower right"}], "xscale": "log", "yscale": "log",
           "xlabel": X, "ylabel": r"$\mathrm{med}\,|\Delta-\mathrm{med}\,\Delta|$", "legend": "upper left"})
    cap = caption(d)
    open(f"{HERE}/figs/dtd_level_shape.caption.txt", "w").write(cap + "\n")
    print(cap)


def caption(d):
    """dtd_level_shape's caption, every number read off the plotted per-process level and shape (repo review
    2026-12-14: no hand-written counts, no unsourced cut). Per panel and pool set: the median and the 90% quantile of
    level and shape over the processes, and how many sit right of y = x (level above shape)."""
    def stats(c, dc):
        v = [x[c] for n, x in d.items() if c in x and n.startswith("dc_") == dc]
        L, S = np.abs([e["level"] for e in v]), np.array([e["shape"] for e in v])
        return (f"level median {np.median(L):.3g} (90% quantile {np.quantile(L, 0.9):.3g}), shape median "
                f"{np.median(S):.3g} (90% quantile {np.quantile(S, 0.9):.3g}), {int((L > S).sum())} of {len(v)} right of y = x")
    fl = {(c, dc): sum(1 for n, x in d.items() if c in x and n.startswith("dc_") == dc and abs(x[c]["level"]) < 1e-4)
          for c in ("v4_qn", "dan_qn") for dc in (True, False)}
    n = sum(1 for k in d if k.startswith("dc_"))
    return ("Shape of the error med|Delta - med Delta| against its level |med Delta|, with Delta = "
            "ln(|M|^2_pred/|M|^2_true) per test event (1e4 test events per pool, zero shot), one panel per pretraining: "
            "left the L-GATr slim model trained on our catalogue (catalog v4), right the same model trained on Daniel's "
            "catalogue (quantum-number embedding, seed 42, one pretraining each). Each point is one process: the "
            f"{n} tree processes both catalogues trained (b-free, identical PDG content in and out). \"Daniel's pools\": "
            "that process's test pool from Daniel's catalogue (13 TeV, MadGraph default sampling and run card); \"our "
            "pools\": the same process's test pool from our catalogue (catalog mixture sampling). y=x: the dashed line "
            "where level and shape are equal; a point right of it is dominated by a per-process offset, above it by a "
            "kinematic shape error. The legend sits in the left panel and serves both panels; the left panel's y axis "
            "runs above its data to hold it, so the two panels share the x range but not the y range. |med Delta| below "
            f"1e-4 is drawn at 1e-4 (left: {fl['v4_qn', True]} of Daniel's pools, {fl['v4_qn', False]} of ours; right: "
            f"{fl['dan_qn', True]} of Daniel's pools, {fl['dan_qn', False]} of ours). Left, Daniel's pools: "
            f"{stats('v4_qn', True)}; our pools: {stats('v4_qn', False)}. Right, Daniel's pools: {stats('dan_qn', True)}; "
            f"our pools: {stats('dan_qn', False)}.")


DR_EDGES = [0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 20.0]   # min Delta R bins; 0.4 is catalog_v4's cut (V4_CUTS)


def min_dr(P, m_finals, pdg, cuts):
    """per event the least Delta R over the pairs of finals catalog_v4's Delta R cut applies to (fiducial_pass_mask's
    slot rule: massless visible finals and cut_pdgs); inf with fewer than two such finals"""
    import itertools
    ex = {abs(int(q)) for q in cuts.get("cut_pdgs") or ()}
    sl = [2 + i for i, m in enumerate(m_finals) if abs(int(pdg[2 + i])) not in (12, 14, 16) and (m == 0.0 or abs(int(pdg[2 + i])) in ex)]
    out = np.full(len(P), np.inf)
    pt = lambda v: np.hypot(v[:, 1], v[:, 2])
    eta = lambda v: np.arcsinh(v[:, 3] / np.clip(pt(v), 1e-9, None))
    phi = lambda v: np.arctan2(v[:, 2], v[:, 1])
    for i, j in itertools.combinations(sl, 2):
        dp = np.abs(phi(P[:, i]) - phi(P[:, j])); dp = np.minimum(dp, 2 * np.pi - dp)
        out = np.minimum(out, np.hypot(eta(P[:, i]) - eta(P[:, j]), dp))
    return out


N_LABEL = 2000   # rows per pool rescored by the twin's standalone (pp_physics_check.py's eval read 200)


def born(name):
    """the (QCD, QED) orders of a process's Born diagrams from its sidecar (mg5_pipeline_final.sidecar_born_orders),
    the set the order features and the off-shellness masks are built from; None without a sidecar"""
    import mg5_pipeline_final as mg
    f = os.path.join(ROOT, "data", "diagrams", f"{name}.diagrams.json")
    return [list(x) for x in mg.sidecar_born_orders(f)] if os.path.exists(f) else None


def relabel(mg, n, twin, P, pdg, pool, rows):
    """Daniel's rows rescored by the catalog_v4 twin's standalone at each row's own alpha_s (pp_physics_check.py's
    eval route): r = ln(|M|^2_v4 / label) per row; the twin's legs matched to Daniel's by PDG id (in and out apart)"""
    cfg = mg.PROCESSES[twin]
    sa = f"{mg.WORK_DIR}/{mg.standalone_name(twin)}_standalone"
    _, _, drv, _ = mg.detect_compiled_backend(sa)
    if drv is None:
        return {"error": "no compiled standalone " + sa}
    tp, used, order = [int(x) for x in cfg["pdg_ids"]], set(), []
    for i, q in enumerate(tp):   # Daniel's slot for each twin slot: same PDG, same side
        j = next(j for j in range(len(pdg)) if j not in used and int(pdg[j]) == q and (j < 2) == (i < 2))
        used.add(j); order.append(j)
    al_f = pool[:-4] + ".alphas.npy"
    al = np.asarray(np.load(al_f, mmap_mode="r")[rows], np.float64)
    lab = np.abs(np.asarray(np.load(pool, mmap_mode="r")[rows][:, -1], np.float64))
    perm = mg.row_to_slot_perm(cfg["pdg_ids"], cfg["mg5_generate"])
    with mg.CppDriverPipe(drv, sa) as pipe:
        amp = np.asarray(pipe.compute([(m, None) for m in P[:, order]], perm=perm, alphas=al), np.float64)
    ok = np.isfinite(amp) & (amp > 0)
    r = np.where(ok, np.log(np.where(ok, amp, 1.0) / lab), np.nan)
    rr = r[ok]
    return {"n": int(len(r)), "n_ok": int(ok.sum()), "_r": r,
            **({"med": float(np.median(rr)), "med_abs": float(np.median(np.abs(rr))), "q90_abs": float(np.quantile(np.abs(rr), 0.9))} if ok.any() else {})}


def physics(pool):
    """the pool sidecar's physics block (tools/pool_physics.py: order_vector, order_clause), {} without one"""
    f = pool + ".recipe.json"
    return json.load(open(f)).get("physics", {}) if os.path.exists(f) else {}


def cause(reads, out_name="dtd_cause.json", label=True):
    """catalog_case step 4 (design 2026-12-14): per DTD process (Daniel's 13 TeV test pool), the order stamp of that
    pool against its catalog_v4 twin's (EW maximum of the order vector: MadGraph's minimal QED order admits fewer
    electroweak powers than QED<=b when they differ) and, per event, whether it lies inside catalog_v4's acceptance
    (fiducial_pass_mask with V4_CUTS hadronic, and sqrt(s_hat) inside the twin's window) and its min Delta R; each
    read's level, shape and m on all, in-acceptance and out-of-acceptance events, and m per min Delta R bin. The twin's
    own read (DT axis) gives m on our pools."""
    import mg5_pipeline_final as mg
    from analysis.common.readers import find_pool, split_pool
    dt = yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_DT.yaml"))["processes"]
    dtd = yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_DTD.yaml"))["processes"]
    assert len(dt) == len(dtd) == 125
    cuts = mg.V4_CUTS["hadronic"]
    out = {}
    for e, tw in zip(dtd, dt):   # same processes, same order (dt_floor_recipe.py)
        n = e["name"]
        rec = {"twin": tw["name"]}
        z = {c: np.load(os.path.join(d, "DTD", n + ".npz")) for c, d in reads.items()
             if os.path.exists(os.path.join(d, "DTD", n + ".npz"))}
        if len(z) < len(reads):
            out[n] = dict(rec, missing=sorted(set(reads) - set(z)))
            continue
        c0 = next(iter(z))
        pool, prow = str(z[c0]["pool"]), z[c0]["pool_row"]
        for c in z:
            assert str(z[c]["pool"]) == pool and np.array_equal(z[c]["pool_row"], prow), f"{n}: {c} scored other rows"
        src = np.load(pool, mmap_mode="r")
        rows = np.asarray(src[np.sort(prow)])[np.argsort(np.argsort(prow))]
        npart = (rows.shape[1] - 1) // 5
        mom, pdg, amp = split_pool(rows, npart)
        for c in z:   # the npz's truth is these rows' |M|^2 (catcase_dist's check)
            lf = z[c]["logF"].astype(float) if "logF" in z[c].files and len(z[c]["logF"]) else 0.0
            r = np.corrcoef(np.argsort(np.argsort(z[c]["t"] - lf)), np.argsort(np.argsort(np.log(np.abs(amp)))))[0, 1]
            assert r > 0.99, f"{n}: {c}'s events are not the pool rows (rank corr {r:.3f})"
        m2 = mom[0, 2:, 0] ** 2 - (mom[0, 2:, 1:] ** 2).sum(-1)
        mf = np.where(m2 < 0.25, 0.0, np.sqrt(np.clip(m2, 0, None)))   # under 0.5 GeV: massless (b-free set; tau is cut_pdgs)
        Pin = mom[:, 0] + mom[:, 1]
        shat = np.sqrt(np.maximum(Pin[:, 0] ** 2 - (Pin[:, 1:] ** 2).sum(1), 0))
        acc = mg.fiducial_pass_mask(mom, mf, pdg[0], cuts) & (shat >= tw["sqrts"][0]) & (shat <= tw["sqrts"][1])
        dr = min_dr(mom, mf, pdg[0], cuts)
        tpool = find_pool(tw["name"], role="test")
        rec.update(pdg=pdg[0].tolist(), n=len(acc), f_in=float(acc.mean()), f_dr=float((dr <= cuts["dr_min"]).mean()),
                   f_shat=float(((shat < tw["sqrts"][0]) | (shat > tw["sqrts"][1])).mean()),
                   ov_dc=physics(pool).get("order_vector"), clause_dc=physics(pool).get("order_clause"),
                   ov_v4=physics(tpool).get("order_vector") if tpool else None,
                   clause_v4=physics(tpool).get("order_clause") if tpool else None)
        rec["mismatch"] = (None if rec["ov_dc"] is None or rec["ov_v4"] is None
                           else int(rec["ov_dc"][3]) < int(rec["ov_v4"][3]))
        try:
            rec["label"] = {} if not label else relabel(mg, n, tw["name"], mom[:N_LABEL], pdg[0], pool, prow[:N_LABEL])
        except Exception as ex:   # recorded, never dropped (pp_physics_check.py's rule)
            rec["label"] = {"error": repr(ex)[:300]}
        rec["born_dc"], rec["born_v4"] = born(n), born(tw["name"])
        if rec["born_dc"] is not None and rec["born_v4"] is not None:   # the diagrams the inputs are built from decide
            rec["mismatch_ov"], rec["mismatch"] = rec["mismatch"], rec["born_dc"] != rec["born_v4"]
        bins = np.digitize(np.where(np.isfinite(dr), dr, DR_EDGES[-1] - 1e-9), DR_EDGES[1:-1])
        for c in z:
            dl = z[c]["q"].astype(float) - z[c]["t"].astype(float)
            lr = rec["label"].pop("_r", None) if c == c0 else lr
            rec[c] = {"all": split(dl),
                      # Delta against the label change: a model that had learned catalog_v4's |M|^2 exactly scores
                      # Delta = r on these rows; m of Delta - r is what remains once the labels are put on its function
                      "minus_label": split((dl[:len(lr)] - lr)[np.isfinite(lr)]) if lr is not None and np.isfinite(lr).any() else None, "in": split(dl[acc]) if acc.any() else None,
                      "out": split(dl[~acc]) if (~acc).any() else None,
                      "dr_bins": [{"n": int((bins == k).sum()), "m": float(np.median(np.abs(dl[bins == k])))
                                   if (bins == k).any() else None} for k in range(len(DR_EDGES) - 1)]}
            f = os.path.join(reads[c], "DT", tw["name"] + ".npz")   # the twin on our pools
            if os.path.exists(f):
                with np.load(f) as w:
                    rec[c]["twin"] = split(w["q"].astype(float) - w["t"].astype(float))
        out[n] = rec
    import siteconf
    dst = os.path.join(siteconf.SCRATCH, out_name)
    json.dump({"dr_edges": DR_EDGES, "processes": out}, open(dst, "w"), indent=1)
    miss = sum("missing" in v for v in out.values())
    print("wrote", dst, "processes", len(out), "missing", miss,
          "mismatch", sum(v.get("mismatch") is True for v in out.values()),
          "matched", sum(v.get("mismatch") is False for v in out.values()),
          "no stamp", sum(v.get("mismatch") is None and "missing" not in v for v in out.values()))


def draw_cause(path):
    """figs/dtd_cause_dr: m = med|Delta| per min Delta R bin, the median over the processes of each order-stamp group
    (bars: their quartiles; a bin is kept for a process with at least 20 events, for a group with at least 3
    processes), one panel per pretraining. Prints the step's numbers (r_in, r_all per group with
    process-bootstrap 95% intervals)."""
    from tools.plot import draw as pdraw
    D = json.load(open(path))
    E, P = D["dr_edges"], {k: v for k, v in D["processes"].items() if "missing" not in v and v.get("mismatch") is not None}
    xc = [np.sqrt(max(a, 0.05) * b) for a, b in zip(E[:-1], E[1:])]   # log centre; the first bin's lower edge 0 taken as 0.05
    recs, facts = [], {}
    for i, c in enumerate(("v4_qn", "dan_qn")):
        for g, mm in (("differ", True), ("agree", False)):
            G = [v for v in P.values() if v["mismatch"] is mm]
            for k, x in enumerate(xc):
                y = [v[c]["dr_bins"][k]["m"] for v in G if v[c]["dr_bins"][k]["m"] is not None and v[c]["dr_bins"][k]["n"] >= 20]
                if len(y) >= 3:
                    q = np.quantile(y, [0.25, 0.5, 0.75])
                    recs.append({"panel": i, "arm": g, "x": float(x), "y": float(q[1]), "yerr": [float(q[1] - q[0]), float(q[2] - q[1])]})
            facts[f"{c}.{g}.label_med_abs_median"] = (float(np.median([v["label"]["med_abs"] for v in G if "med_abs" in v.get("label", {})]))
                                                    if any("med_abs" in v.get("label", {}) for v in G) else None)
            facts[f"{c}.{g}.f_dr_below_median"] = float(np.median([v["f_dr"] for v in G])) if G else None
            for w in ("in", "all", "minus_label"):
                r = np.array([np.log10(v[c][w]["m"] / v[c]["twin"]["m"]) for v in G if v[c].get(w) and v[c].get("twin")])
                rng = np.random.default_rng(0)
                b = np.median(rng.choice(r, (2000, len(r))), axis=1) if len(r) else np.array([np.nan])
                facts[f"{c}.{g}.r_{w}"] = [float(np.median(r)) if len(r) else None, *map(float, np.quantile(b, [0.025, 0.975])), len(r)]
            tw = path.replace(".json", "_twindiag.json")   # the re-read with the twins' diagrams (step 4 a2), when brought home
            if os.path.exists(tw):
                T = json.load(open(tw))["processes"]
                r = np.array([np.log10(T[k][c]["all"]["m"] / v[c]["twin"]["m"]) for k, v in P.items()
                              if v["mismatch"] is mm and v[c].get("twin") and c in T.get(k, {})])
                b = np.median(np.random.default_rng(0).choice(r, (2000, len(r))), axis=1)
                facts[f"{c}.{g}.r_twindiag"] = [float(np.median(r)), *map(float, np.quantile(b, [0.025, 0.975])), len(r)]
            facts[f"{c}.{g}.f_in_median"] = float(np.median([v["f_in"] for v in G])) if G else None
            facts[f"{c}.{g}.n"] = len(G)
    for k, v in facts.items():
        print(k, v)
    json.dump(facts, open(f"{HERE}/data/dtd_cause_facts.json", "w"), indent=1)
    pdraw({"kind": "panels", "out": f"{HERE}/figs/dtd_cause_dr", "records": recs,
           "arms": {"differ": {"label": "coupling orders differ", "color": "vermillion", "marker": "o"},
                    "agree": {"label": "coupling orders agree", "color": "blue", "marker": "s", "open": True, "line": "--"}},
           # no vline at catalog_v4's Delta R 0.4: no pool holds an event below it (f_dr 0, dtd_cause.json)
           "panels": [{"label": "trained on our catalogue", "xticks": [0.5, 1, 2, 4, 8], "xticklabels": ["0.5", "1", "2", "4", "8"]},
                      {"label": "trained on Daniel's catalogue", "xticks": [0.5, 1, 2, 4, 8], "xticklabels": ["0.5", "1", "2", "4", "8"]}],
           "legend": "lower left", "panel_loc": "upper right", "room": True, "xscale": "log", "yscale": "log", "xlabel": r"$\min\,\Delta R$",
           "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"})


def draw_twindiag(path):
    """figs/dtd_twindiag: per process, m on Daniel's pools as read (x) against m re-read with the catalog_v4 twin's
    diagrams (y), one panel per pretraining, one colour per coupling-order group; writes its caption from the data."""
    from tools.plot import draw as pdraw
    A = json.load(open(path))["processes"]
    T = json.load(open(path.replace(".json", "_twindiag.json")))["processes"]
    recs, st = [], {}
    for i, c in enumerate(("v4_qn", "dan_qn")):
        for k, v in A.items():
            if v.get("mismatch") is None or c not in T.get(k, {}):
                continue
            g = "differ" if v["mismatch"] else "agree"
            x, y = v[c]["all"]["m"], T[k][c]["all"]["m"]
            recs.append({"panel": i, "arm": g, "x": x, "y": y})
            st.setdefault((c, g), []).append((x, y))
    out = f"{HERE}/figs/dtd_twindiag"
    pdraw({"kind": "diag", "out": out, "records": recs, "diag_label": "$y=x$",
           "arms": {"differ": {"label": "coupling orders differ", "color": "vermillion", "marker": "o"},
                    "agree": {"label": "coupling orders agree", "color": "blue", "marker": "s", "open": True}},
           "panels": [{"label": "trained on our catalogue", "loc": "lower right"},
                      {"label": "trained on Daniel's catalogue", "loc": "lower right"}], "xscale": "log", "yscale": "log",
           "xlabel": r"$m=\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$, Daniel's diagrams",
           "ylabel": r"$m$, our catalogue's diagrams", "legend": "upper left"})
    med = lambda c, g, j: float(np.median([p[j] for p in st[(c, g)]]))
    n = {g: len(st[("v4_qn", g)]) for g in ("differ", "agree")}
    cap = ("Per-process error m = med|ln(|M|^2_pred/|M|^2_true)| on Daniel's 13 TeV test pools (1e4 test events each, "
           f"zero shot) of the {n['differ'] + n['agree']} tree processes both catalogues trained (b-free): x as read, the model's order "
           "features, off-shellness masks and target coupling monomial built from the diagrams of Daniel's process (MadGraph's "
           "minimal QED order; x axis \"Daniel's diagrams\"); y the same events re-read with those inputs built from our "
           "catalogue's (catalog v4, QED<=b) diagrams of the same process (y axis \"our catalogue's diagrams\"), pools and labels unchanged. Each point is one process. Left: the L-GATr slim model trained on our "
           "catalogue; right: the same model trained on Daniel's catalogue (quantum-number embedding, seed 42, one pretraining "
           f"each). \"coupling orders differ\": the {n['differ']} processes whose two diagram sets give different sets of Born "
           f"coupling orders (QCD, QED); \"coupling orders agree\": the other {n['agree']}. y=x: the dashed line where the re-read "
           "changes nothing. The legend sits in the left panel and serves both panels. Medians over processes, x then y: left, "
           f"orders differ {med('v4_qn', 'differ', 0):.3g} then {med('v4_qn', 'differ', 1):.3g}, agree {med('v4_qn', 'agree', 0):.3g} "
           f"then {med('v4_qn', 'agree', 1):.3g}; right, orders differ {med('dan_qn', 'differ', 0):.3g} then "
           f"{med('dan_qn', 'differ', 1):.3g}, agree {med('dan_qn', 'agree', 0):.3g} then {med('dan_qn', 'agree', 1):.3g}.")
    open(out + ".caption.txt", "w").write(cap + "\n")
    print(cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", action="append", default=[], metavar="CELL=DIR")
    ap.add_argument("--draw", help="data/dtd_bias.json: draw figs/dtd_level_shape")
    ap.add_argument("--cause", action="store_true", help="step 4: orders against cuts, $SCRATCH/dtd_cause.json")
    ap.add_argument("--out", default="dtd_cause.json", help="--cause: the output's name under $SCRATCH (a variant read)")
    ap.add_argument("--no-relabel", action="store_true", help="--cause: skip the standalone rescore (a re-read of the same rows)")
    a = ap.parse_args()
    if a.cause and a.draw:
        draw_twindiag(a.draw) if os.path.exists(a.draw.replace(".json", "_twindiag.json")) else None
        return draw_cause(a.draw)
    if a.cause:
        return cause(dict(kv.split("=", 1) for kv in a.reads), a.out, not a.no_relabel)
    if a.draw:
        return draw(a.draw)
    dt = [e["name"] for e in yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_DT.yaml"))["processes"]]
    dtd = [e["name"] for e in yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_DTD.yaml"))["processes"]]
    assert len(dt) == len(dtd) == 125
    out = {}
    for kv in a.reads:
        c, d = kv.split("=", 1)
        for ax, names in (("DTD", dtd), ("DT", dt)):
            for n in names:
                f = os.path.join(d, ax, n + ".npz")
                if os.path.exists(f):
                    with np.load(f) as z:
                        out.setdefault(n, {})[c] = split(z["q"].astype(float) - z["t"].astype(float))
    for n, twin in zip(dtd, dt):   # the two recipes list the same processes in the same order (dt_floor_recipe.py)
        out.setdefault(n, {})["alphas"] = alphas(n)
        out.setdefault(twin, {})["alphas"] = alphas(twin)
        out[n]["twin"] = twin
    import siteconf
    dst = os.path.join(siteconf.SCRATCH, "dtd_bias.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
