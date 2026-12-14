"""Plan ft_edge step 2, the readout (design passed @430d2a404): the five arms at D_train = 3162, three seeds each.

Arms (submit_step2.py): S from scratch at its search best; F fine-tuned at its search best; NatS the fine-tune path from
a fresh muP init at S's HPs; FatS the fine-tune path from the parent's weights at S's HPs; SatF scratch at F's HPs.
  arms     per arm, test median |ln(pred/true)| at the best checkpoint (readout.load('s2'), the sigma stage's
           preds_test.npz), all events and step 1's four regions, MSE(ln) beside it; the geometric 3-seed mean, the
           seed spread max/min; each design pair A/B against s = the larger of the two arms' spreads
  edge     G = S / F (3-seed geometric means) against readout.band(3162)
  blown    every run that did not end: where it blew up (its log's 'Training diverged ... at step N'), listed apart
  traj     per run along the 24 checkpoints (data/step2_traj.json, readout.py traj): val median |ln|, train, refit head,
           CKA, distance from the start and update size per group, optimizer norms, lr; k_x = the first checkpoint
           where an arm's val median |ln| is above S's 3-seed maximum and stays above for the next two (design)
    python3 analysis/ft_edge/step2_read.py [--figs]   -> data/step2_read.json, figs/ft_edge_s2_*
"""
import json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import readout as R  # noqa: E402

ARMS = ("S", "F", "NatS", "FatS", "SatF")
# the design's control field: each pair isolates one change (A against B)
PAIRS = (("NatS", "S", "the fine-tune path"), ("FatS", "NatS", "the parent's weights"),
         ("F", "FatS", "the fine-tune's HPs given the parent"), ("SatF", "S", "the fine-tune's HPs given scratch's init"),
         ("F", "SatF", "the init and path at F's HPs"), ("FatS", "S", "path and weights together at S's HPs"))
import cells  # noqa: E402
SET = "s6" if R.STEP == "6" else "s2"   # FTEDGE_STEP=6: step 6's read (same design rules, its own files)
RUNS = cells.latest(f"step{R.STEP}_runs.json", dedup=SET == "s6")
g = lambda x: float(np.exp(np.mean(np.log(x))))
sp = lambda x: float(max(x) / min(x)) if len(x) > 1 else 1.0


def blowups():
    """{rid: step} of every step-2 run whose log says it diverged (base_experiment's divergence abort)"""
    out = {}
    for r in RUNS:
        if not r.get("rid"):
            continue
        st = subprocess.run(["site", "runs", "--id", r["rid"]], capture_output=True, text=True).stdout
        if "FAILED" not in st:
            continue
        log = subprocess.run(["site", "logs", r["rid"], "-n", "100000"], capture_output=True, text=True).stdout
        m = re.search(r"Training diverged: .* at step (\d+)", log)
        out[r["rid"]] = int(m.group(1)) if m else None
    return out


def arms(target):
    meta, runs = R.load(SET)
    cells = {t: R.regions(v["lnt"], v["r"], v.get("ymin")) for t, v in runs.items() if f"|{target}|" in t}
    by = {}
    for t, v in cells.items():
        by.setdefault(t.split("|")[3].split("_t")[0], []).append((t, v))
    out = {"per_run": {t: {k: x["med_r"] for k, x in v.items()} | {"mse": v["all"]["mse"]} for t, v in cells.items()},
           "missing": {t: m["missing"] for t, m in meta.items() if m["missing"] and f"|{target}|" in t}, "arm": {}}
    regs = ("all",) + tuple(R.REG)
    for a, rows in by.items():
        out["arm"][a] = {reg: {"gmean": g([v[reg]["med_r"] for _, v in rows if reg in v]),
                               "spread": sp([v[reg]["med_r"] for _, v in rows if reg in v])} for reg in regs}
        out["arm"][a]["mse_gmean"] = g([v["all"]["mse"] for _, v in rows])
        out["arm"][a]["n_seeds"] = len(rows)
    out["pairs"] = {}
    for A, B, what in PAIRS:
        if A in out["arm"] and B in out["arm"]:
            row = {"what": what}
            for reg in regs:
                q = out["arm"][A][reg]["gmean"] / out["arm"][B][reg]["gmean"]
                s = max(out["arm"][A][reg]["spread"], out["arm"][B][reg]["spread"])
                row[reg] = {"ratio": q, "s": s, "class": "A worse" if q > s else "A better" if q < 1 / s else "within"}
            row["mse_ratio"] = out["arm"][A]["mse_gmean"] / out["arm"][B]["mse_gmean"]
            out["pairs"][f"{A}/{B}"] = row
    if "F" in out["arm"] and "S" in out["arm"]:
        G = out["arm"]["S"]["all"]["gmean"] / out["arm"]["F"]["all"]["gmean"]
        out["edge"] = {"G": G, "band": R.band(3162), "class": R.cls(G, R.band(3162))}
    return out


def traj(target):
    """per arm: {step: [val med_r per seed]} and the k_x of each arm against S (the design's rule)"""
    T = json.load(open(R.TRAJ))
    by = {}
    for r in RUNS:
        tr = T.get(r["run_dir"]) if r.get("rid") and r["target"] == target else None
        if not tr or "missing" in tr:
            continue
        by.setdefault(r["arm"], []).append((r, tr))
    curves = {a: [{s["step"]: s for s in tr["steps"] if "val" in s} for _, tr in v] for a, v in by.items()}
    steps = sorted({k for a in curves.values() for c in a for k in c if isinstance(k, int)})
    smax = {k: max(c[k]["val"]["med_r"] for c in curves.get("S", []) if k in c) for k in steps
            if any(k in c for c in curves.get("S", []))}
    out = {"steps": steps, "k_x": {}}
    for a, cs in curves.items():
        if a == "S":
            continue
        med = {k: float(np.median([c[k]["val"]["med_r"] for c in cs if k in c])) for k in steps if any(k in c for c in cs)}
        above = [k for k in steps if k in med and k in smax and med[k] > smax[k]]
        ks = [k for i, k in enumerate(steps) if all(x in above for x in steps[i:i + 3])]
        out["k_x"][a] = ks[0] if ks else None
        out.setdefault("last_read", {})[a] = max(med)    # a blown-up arm's curve ends here
    # every arm at fixed steps, no checkpoint selection: the first step (the start's error) and the last (the final
    # weights), val median |ln| per seed, its geometric mean and max/min (an arm whose runs all reached the step)
    for a, cs in curves.items():
        for lab, k in (("first", min(steps)), ("final", max(steps))):
            x = [c[k]["val"]["med_r"] for c in cs if k in c]
            if len(x) == len(cs):
                out.setdefault(lab, {})[a] = {"step": k, "per_seed": x, "gmean": g(x), "spread": sp(x)}
    return out, curves


NAME = {"FatS": ("fine-tuned at scratch's settings", "green", "D"), "S": ("from scratch", "blue", "s"),
        "NatS": ("fresh init, fine-tune path", "purple", "v"), "SatF": ("from scratch at fine-tuned settings", "sky", "^"),
        "F": ("fine-tuned", "vermillion", "o"), "Fown": ("fine-tuned, the search's own run", "vermillion", "x"),
        "Sown": ("from scratch, the search's own run", "blue", "+")}
PANELS = (("all", "all test events"), ("top10_M2", None), ("singular10_ymin", None), ("bottom50_M2", None))


def fig_arms(target, ps, res):
    """test median |ln| per run, one marker per seed, per arm (ordered by 3-seed geometric mean), four event sets"""
    a = res[target]["arms"]
    order = sorted(a["arm"], key=lambda k: a["arm"][k]["all"]["gmean"])
    # each search's own best run (seed 42), the cell step 1 read: b b~ -> Z Z the stage-2 searches (trial_1678,
    # trial_1937), t t~ one loop their re-runs on the corrected pools (trial_1877, trial_1923)
    ro = json.load(open(os.path.join(HERE, "data", "readout.json")))
    stage = ({"F": ro["dsave"]["cells"]["dsave|bbx_zz|3162.28|ft|s42"], "S": ro["dsave"]["cells"]["dsave|bbx_zz|3162.28|scr|s42"]}
             if target == "bbx_zz" else
             {"F": ro["s2r"]["cells"]["s2r|ee_ttbar_nlo|3162|ft|s42"], "S": ro["s2r"]["cells"]["s2r|ee_ttbar_nlo|3162|scr|s42"]})
    # the 2x2, and each row as its own 1x2 figure for slides (the 2x2 is unreadable there), its legend in its first panel
    for name, regs in ((f"ft_edge_{SET}_arms_{target}_row1", PANELS[:2]), (f"ft_edge_{SET}_arms_{target}_row2", PANELS[2:]),
                       (f"ft_edge_{SET}_arms_{target}", PANELS)):
        fig, axs = ps.figure(2, len(regs) // 2)
        fig_arms_panels(fig, np.atleast_2d(axs), regs, order, a, stage, ps, target, name)


def fig_arms_panels(fig, axs, regs, order, a, stage, ps, target, name):
    for ax, (reg, _) in zip(axs.flat, regs):
        for i, arm in enumerate(order):
            lab, col, mk = NAME[arm]
            y = [v[reg] for t, v in a["per_run"].items() if t.split("|")[3].split("_t")[0] == arm and reg in v]
            ax.plot([i] * len(y), y, ls="none", marker=mk, color=getattr(ps.C, col), label=lab)
            if arm in stage:
                lab, col, mk = NAME[arm + "own"]
                # beside its arm's seeds, not on them (b b~ -> Z Z's scratch run sits among its reruns)
                ax.plot([i + 0.3], [stage[arm][reg]["med_r"]], ls="none", marker=mk, color=getattr(ps.C, col), label=lab)
        ax.set_yscale("log"); ax.set_xticks([]); ax.set_xlim(-0.5, len(order) - 0.2)
        ax.set_xlabel({"all": "all test events", "top10_M2": r"10% largest $|\mathcal{M}|^2$",
                       "singular10_ymin": r"10% smallest $\min_{ij}|s_{ij}|/\hat s$",
                       "bottom50_M2": r"50% smallest $|\mathcal{M}|^2$"}[reg])
        ax.set_ylabel(R.YR)
        ps.process_label(ax, R.TARGETS[target], loc="upper left")   # arms ordered best first: the upper left is empty
    # a panel too short to grow room for six entries (the rows; the 2x2 since five fine-tuned blow-ups left the lower
    # right corner on the data): the corner covering fewest points
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend_free(axs[0][0], fontsize=ps.LEGEND_MIN_PT)
    for ax in list(axs.flat)[1:]:
        ps.make_room(ax, max_iter=40, max_growth=2.5)   # the process label clear of the data; display only
    ps.save(fig, os.path.join(HERE, "figs", name))


TPAN = (("val", lambda s: s["val"]["med_r"], R.YR),
        ("refit", lambda s: s["refit_val"]["med_r"], r"refit head: median $|\ln|$"),
        ("cka", lambda s: float(np.mean([s["cka"][f"b{i}"] for i in range(4)])), "CKA to parent, blocks 1-4"),
        ("dist", lambda s: float(np.sqrt(sum(x ** 2 for x in s["dist_rel"].values() if x))),
         r"$\|\theta_k-\theta_0\|/\|\theta_0\|$"))


def fig_traj(target, ps):
    """per run along training: validation median |ln|, the refit head's, CKA of blocks 0-3 against the parent (scratch
    arms: against their own step 0), the weights' relative distance from the start; one line per seed, step >= 1"""
    T = json.load(open(R.TRAJ))
    fig, axs = ps.figure(2, 2)
    for ax, (key, f, yl) in zip(axs.flat, TPAN):
        for arm in ("FatS", "S", "NatS", "SatF", "F"):
            lab, col, mk = NAME[arm]
            first = True
            for r in RUNS:
                tr = T.get(r["run_dir"]) if r.get("rid") and r["target"] == target and r["arm"] == arm else None
                if not tr or "missing" in tr:
                    continue
                st = [x for x in tr["steps"] if "val" in x and x["step"] >= 1]
                ax.plot([x["step"] for x in st], [f(x) for x in st], color=getattr(ps.C, col), marker=mk,
                        label=lab if first else None)
                first = False
        ax.set_xscale("log"); ax.set_yscale("log" if key != "cka" else "linear")
        ax.set_xlabel("training step"); ax.set_ylabel(yl)
        ps.process_label(ax, R.TARGETS[target], loc="lower left" if key in ("val", "refit") else "upper right")
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend_free(axs[1][0], fontsize=ps.LEGEND_MIN_PT)   # five entries: the corner covering fewest points
    ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_{SET}_traj_{target}"))


if __name__ == "__main__":
    if "--figs-only" in sys.argv:
        import plot_style as ps
        res = json.load(open(os.path.join(HERE, "data", f"step{R.STEP}_read.json")))
        for tg in res:
            if tg != "blown" and res[tg]["arms"]["arm"]:
                fig_arms(tg, ps, res)
                fig_traj(tg, ps)
        sys.exit()
    res = {"blown": blowups()}
    for tg in sorted({r["target"] for r in RUNS}):
        res[tg] = {"arms": arms(tg)}
        if os.path.exists(R.TRAJ):
            res[tg]["traj"], _ = traj(tg)
    json.dump(res, open(os.path.join(HERE, "data", f"step{R.STEP}_read.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])
    if "--figs" in sys.argv:
        import plot_style as ps
        for tg in res:
            if tg != "blown" and res[tg]["arms"]["arm"]:
                fig_arms(tg, ps, res)
