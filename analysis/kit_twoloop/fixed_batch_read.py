"""The fixed-batch and checkpoint-selection reruns of plan kit_twoloop_data step 29 (design passed 2026-12-09T01:13;
D904 'run with a fixed batch size, and the lr found', D906 'all of them', D913 'training on nll but saving checkpoint
on mse'): per searched cell, its kept trial rerun at seeds 42-44 as it ran (K), at the second-smallest offered batch
(F) and, two-loop only, with the checkpoint picked on the mu MSE (M).

    python3 analysis/kit_twoloop/fixed_batch_read.py curves     # Jean Zay CPU job: validation curves of the one-loop higher cells
    python3 analysis/kit_twoloop/fixed_batch_read.py curvefig   # those curves, one figure per process, under OUT/fixed_batch
    python3 analysis/kit_twoloop/fixed_batch_read.py [two_loop|one_loop|transfer_b2|step34|u2_b2]   # verdicts and seed bars to stdout, figures under OUT/fixed_batch

Inputs: two-loop, the SCRREAD lines of every run in OUT/fixed_batch.jsonl (scratch_read.py collect on Jean Zay, read
by scratch_read.batch_cells, seed-43-parent runs dropped, D922); one-loop, transfer_read.py batchcollect's
data/transfer_read_batch.json. Per cell and arm: the 3-seed median and [min, max] of the test median |ln(pred/true)|
(MSE of ln beside). Outcome (design): SAME when the arm's and K's [min, max] overlap, else LOWER (better) or HIGHER
(worse); under no effect two 3-seed ranges miss each other with probability 2*3!3!/6! = 1/10, so 1/20 of cells read
HIGHER by chance. Per study (read apart): F adopted when its HIGHER count is at most the 95% quantile of
Bin(cells, 1/20); M adopted when LOWER minus HIGHER exceeds that same quantile. Two-loop values are KIT's (D808/D809):
stdout and the gitignored OUT only.
"""
import glob, json, os, sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scratch_read as s   # noqa: E402

ROOT = s.ROOT
FIG = os.path.join(s.OUT, "fixed_batch")
LOOP1 = os.path.join(ROOT, "analysis", "loop_transfer_uudd", "data", "transfer_read_batch.json")
YLAB1 = {"med_abs_ln": r"$\mathrm{med}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$", "mse_ln": r"$\mathrm{MSE}(\ln|V|)$"}
P_CHANCE = 2 * 6 * 6 / 720 / 2   # one side of 2*3!3!/6!


def q95(n, p=P_CHANCE):
    """The smallest k with P(Bin(n, p) <= k) >= 19/20."""
    c = 0
    for k in range(n + 1):
        c += comb(n, k) * p ** k * (1 - p) ** (n - k)
        if c >= 19 / 20:
            return k
    return n


def verdict(a, k):
    """SAME, LOWER or HIGHER of arm seeds a against K seeds k (lists), by their [min, max] ranges."""
    if max(a) < min(k):
        return "LOWER"
    if min(a) > max(k):
        return "HIGHER"
    return "SAME"


TWO_FILES = ("fixed_batch*.jsonl", "u2/srch/bulk.jsonl")   # step 29's collect, step 34's (fixed_batch_10), the D920 arm K


def two_loop(key):
    B = s.batch_cells(key, TWO_FILES)
    return {arm: {c[1:]: v for c, v in B.items() if c[0] == arm} for arm in ("K", "F", "M")}


def one_loop(key):
    out = {"K": {}, "F": {}}
    for r in json.load(open(LOOP1)):
        if not r["p43"] and r["arm"] in out:   # D922: no seed-43-parent runs
            out[r["arm"]].setdefault(r["sweep"], {})[r["seed"]] = r[key]
    return out


def compare(C, arm):
    """Per cell holding both arms at three seeds: (cell, K seeds, arm seeds, verdict); cells short of seeds apart."""
    rows, short = [], []
    for c in sorted(set(C[arm]) & set(C["K"]), key=str):
        a, k = C[arm][c], C["K"][c]
        if len(a) < 3 or len(k) < 3:
            short.append((c, sorted(k), sorted(a)))
            continue
        rows.append((c, list(k.values()), list(a.values()), verdict(list(a.values()), list(k.values()))))
    return rows, short


def summary(rows, arm):
    n = len(rows)
    cnt = {v: sum(r[3] == v for r in rows) for v in ("LOWER", "SAME", "HIGHER")}
    q = q95(n)
    adopt = cnt["HIGHER"] <= q if arm == "F" else cnt["LOWER"] - cnt["HIGHER"] > q
    ratio = [np.median(r[2]) / np.median(r[1]) for r in rows]
    return {"cells": n, **cnt, "q95": q, "adopt": bool(adopt), "ratio_median": float(np.median(ratio)),
            "ratio_q10_q90": [float(np.quantile(ratio, 1 / 10)), float(np.quantile(ratio, 9 / 10))]}


WHO = {"F": "$B_2$", "M": r"checkpoint by min MSE($\mu$)"}   # the changed arm, as the legend names it
AXIS = {"F": (r"batch $B^*$", r"batch $B_2$ (second smallest)"),
        "M": ("checkpoint on NLL", r"checkpoint on MSE($\mu$)")}   # (x: the kept trial as run, y: the changed arm)


def style(arm):
    w, sep = (WHO[arm] + " ", ",\n") if arm == "F" else ("", ", ")   # M: the y axis names the arm, one-line entries
    return {"HIGHER": {"label": f"{w}worse{sep}beyond seed range", "color": "red", "marker": "^", "zorder": 4},
            "LOWER": {"label": f"{w}better{sep}beyond seed range", "color": "green", "marker": "v", "zorder": 4},
            "SAME": {"label": "within seed range", "color": "grey", "marker": "o", "zorder": 2}}   # counted cells stay above the grey ones


def figure(study, key, arm, rows):
    """One y = x panel: the changed arm's 3-seed median (bars [min, max]) against K's, one point per cell."""
    recs = []
    for c, k, a, v in rows:
        mk, ma = float(np.median(k)), float(np.median(a))
        recs.append({"panel": 0, "arm": v, "x": mk, "y": ma, "xerr": [mk - min(k), max(k) - mk],
                     "yerr": [ma - min(a), max(a) - ma]})
    lab = s.YLAB[key] if study == "two_loop" else YLAB1[key]
    spec = {"kind": "diag", "out": os.path.join(FIG, f"{study}_{arm}_{key}"), "records": recs,
            "panels": [{"label": None}], "arms": style(arm), "diag_label": None,
            "legend": "upper left",
            "legend_pt": "min", "xscale": "log", "yscale": "log",
            "xlabel": lab + "\n" + AXIS[arm][0], "ylabel": AXIS[arm][1] + "\n" + lab}
    os.makedirs(FIG, exist_ok=True)
    if study == "two_loop":   # one-loop captions carry their study list, written with the read (one_loop_F_*.caption.txt)
        s.write_caption(spec["out"], caption2(key, arm, rows))
    path = spec["out"] + ".spec.json"
    json.dump(spec, open(path, "w"), indent=0)
    import subprocess
    sys.stdout.flush()   # our lines out before plot.py writes to the same stdout
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)
    return spec["out"] + ".png"


ARM2 = {"scr": "from scratch", "scrU2": "from scratch on V2/B - U2 (U2 added back for scoring)",
        "ftT": "fine-tuned from the tree parent", "ftTL": "fine-tuned from the tree + 1-loop parent",
        "ftTLL": "fine-tuned from the tree + 1- + 2-loop parent",
        "ftTb": "fine-tuned from the tree parent, its batch searched over the two smallest offered",
        "ftTU2srch": "fine-tuned from the tree parent on V2/B - U2, batch searched with the learning rate",
        "ftTLLU2srch": "fine-tuned from the tree + 1- + 2-loop parent on V2/B - U2, batch searched with the learning rate"}
PLAIN2 = {"uugg": "e+e- -> u u~ g g (leading colour)", "ggtt": "g g -> t t~", "qqtt": "q q~ -> t t~", "gghh": "g g -> H H"}


def caption2(key, arm, rows):
    """The caption of a two-loop y = x figure, its counts read off the plotted rows."""
    n = {v: sum(r[3] == v for r in rows) for v in ("HIGHER", "LOWER", "SAME")}
    meas = ("the median of |ln(|M|^2_pred/|M|^2_true)|" if key == "med_abs_ln" else "MSE(ln|M|^2)")
    procs = "; ".join(f"{PLAIN2[p]}: " + ", ".join(f"{ARM2[a]} at D_train = " + "/".join(str(D) for D in sorted(
        {c[2] for c, *_ in rows if c[0] == p and c[1] == a})) for a in ARM2 if any(c[0] == p and c[1] == a for c, *_ in rows))
        for p in PLAIN2 if any(c[0] == p for c, *_ in rows))
    if arm == "F":
        what = ("at the second-smallest offered batch B2 (y axis) against the same at the batch B* the search picked "
                "(x axis), one point per two-loop searched cell whose B* differs from B2; learning rate, steps and every "
                "other setting equal")
        leg = ("\"B2 worse, beyond seed range\" = all three B2 seeds above all three B* seeds; \"B2 better, beyond "
               "seed range\" = all three below")
    else:
        what = ("with the checkpoint picked on the validation MSE of mu, the network's predicted mean (y axis), against "
                "the same run's setup with the checkpoint picked on the validation NLL, the default (x axis), one point "
                "per two-loop searched cell; both train on the NLL and fit sigma after the kept checkpoint; batch, "
                "learning rate, steps and every other setting equal")
        leg = ("\"worse, beyond seed range\" = all three seeds with the checkpoint by min MSE(mu) above all three "
               "with the checkpoint by min NLL; \"better, beyond seed range\" = all three below")
    return (f"{meas[0].upper() + meas[1:]} on KIT's bulk test events {what} ({len(rows)} cells: {procs}). "
            "Each point is the median over seeds 42, 43, 44 (each seed its own training draw; at a target's largest "
            "D_train the training set is the whole pool for every seed); bars span the smallest to the largest seed on "
            f"each axis. The dashed line is y = x. Legend: {leg}; \"within seed range\" = the two 3-seed ranges "
            f"overlap. Counts: worse {n['HIGHER']}, better {n['LOWER']}, within {n['SAME']}; under no effect a cell "
            f"reads worse (or better) by chance 1 time in 20, so {q95(len(rows))} of {len(rows)} at the 95% level. "
            "Tree parent: pretrained on 22 tree-level datasets; tree + 1-loop parent: "
            "those and 7 one-loop datasets; tree + 1- + 2-loop parent: those and the other three KIT two-loop sets.")


def hh_ylim(recs):
    """y range of the g g -> H H panel (index 3): the data's span, twice its top for the legend (upper right)."""
    r3 = [r for r in recs if r["panel"] == 3]
    return [min(r["y"] - r["yerr"][0] for r in r3) * 9 / 10, 2 * max(r["y"] + r["yerr"][1] for r in r3)]


def seedbars(key):
    """D908's seed bars redrawn on K (every seed its own training draw, D907; at a grid's largest D_train the pool is the
    training set, D911): per target, each arm's 3-seed median against D_train, bars [min, max], the earlier runs (the
    first D_train rows for every seed, scratch_read.cells) as open markers at the same points. One panel per target."""
    K = two_loop(key)["K"]
    old = s.cells(key)[0]
    procs = [p for p, _ in s.PROC]
    recs, facts = [], []
    for (proc, arm, D), v in sorted(K.items()):
        if arm not in s.ARMS or arm in s.HIDDEN:
            continue
        for tag, src in (("K", v), ("old", old.get((proc, arm, D)))):
            if not src or len(src) < 3:
                continue
            y = np.array(list(src.values()))
            m = float(np.median(y))
            recs.append({"panel": procs.index(proc), "arm": f"{tag}_{arm}", "x": D, "y": m,
                         "yerr": [m - float(y.min()), float(y.max()) - m]})
        facts.append({"proc": proc, "arm": arm, "D": D, "K": sorted(v.values()),
                      "old": sorted(old.get((proc, arm, D), {}).values()),
                      "K_span": max(v.values()) / min(v.values()),
                      "old_span": (lambda o: max(o) / min(o) if len(o) == 3 else None)(list(old.get((proc, arm, D), {}).values()))})
    arms = {}
    for a, st in s.ARMS.items():
        if a not in s.HIDDEN:
            arms[f"K_{a}"] = dict(st)
            arms[f"old_{a}"] = dict(st, label=None, open=True, line=":")
    arms["newkey"] = {"label": "filled, solid: per-seed training draw", "color": "black", "marker": "o", "line": "-",
                      "key": True}
    arms["oldkey"] = {"label": "open, dotted: shared training draw", "color": "black",
                      "marker": "o", "open": True, "line": ":", "key": True}
    spec = {"kind": "panels", "room": True, "out": os.path.join(FIG, f"seedbars_{key}"), "records": recs,
            "xscale": "log", "yscale": "log", "xlabel": r"$D_{\rm train}$", "arms": arms, "ncols": 2, "sharey": False,
            "panels": [{"label": lab, "ylabel": s.YLAB[key],
                        **({"ylim": hh_ylim(recs)} if key == "med_abs_ln" and lab == s.PROC[3][1] else {})}   # g g -> H H: the legend's room above its points
                       for _, lab in s.PROC],
            "legend_panel": 3 if key == "med_abs_ln" else 0, "legend_pt": "min",   # the panel whose upper right is free of points (no empty decade grown for it)
            "legend": "upper right", "panel_loc": "lower left", **({} if key == "med_abs_ln" else {"legend_spare": True})}   # mse: no panel has a free corner, the legend gets a box
    os.makedirs(FIG, exist_ok=True)
    meas = "Median of |ln(|M|^2_pred/|M|^2_true)|" if key == "med_abs_ln" else "MSE(ln|M|^2)"
    s.write_caption(spec["out"], (
        f"{meas} on KIT's bulk test events against the training-set size D_train, one panel per two-loop target "
        "(e+e- -> u u~ g g at leading colour, g g -> t t~, q q~ -> t t~, g g -> H H). \"filled, solid: per-seed "
        "training draw\" = each cell's searched kept trial rerun at seeds 42, 43, 44, each seed drawing its own D_train training events "
        "from the pool (at a target's largest D_train the pool is the training set, the same for every seed); "
        "\"open, dotted: shared training draw\" = the earlier runs of the same trials, where every seed trained on "
        "the same first D_train events. Marker = median of the three seeds, bar = "
        "smallest to largest seed. Colours, the three arms: \"from scratch\" = trained on the target's two-loop events only; "
        "\"fine-tuned, tree parent\" = fine-tuned from a model pretrained on 22 tree-level datasets; \"fine-tuned, "
        "tree + 1- + 2-loop parent\" = fine-tuned from a model pretrained on those, 7 one-loop datasets and the other "
        "three KIT two-loop sets. Each run is scored at its best checkpoint by val_loss_no_reg after the sigma fit."))
    path = spec["out"] + ".spec.json"
    json.dump(spec, open(path, "w"), indent=0)
    import subprocess
    sys.stdout.flush()   # our lines out before plot.py writes to the same stdout
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)
    for f in facts:
        print("SEEDBAR " + json.dumps({"key": key, **f}))
    top = {p: max(f["D"] for f in facts if f["proc"] == p) for p in {f["proc"] for f in facts}}
    for where, sel in (("largest D_train", lambda f: f["D"] == top[f["proc"]]), ("below", lambda f: f["D"] < top[f["proc"]])):
        g = [f for f in facts if sel(f) and f["old_span"]]   # D911: at the largest D_train every seed has the one training set
        print("SEEDSPAN " + json.dumps({"key": key, "where": where, "cells": len(g),
                                        "K_span_median": float(np.median([f["K_span"] for f in g])),
                                        "old_span_median": float(np.median([f["old_span"] for f in g])),
                                        "K_wider": sum(f["K_span"] > f["old_span"] for f in g)}))
    return spec["out"] + ".png"


def at_b2(C, proc, arm, D):
    """{seed: value} of a cell at the fixed batch B2 (D904): its arm F where the search kept another batch, else K."""
    return C["F"].get((proc, arm, D)) or C["K"].get((proc, arm, D)) or {}


def records():
    """{run dir: its read line} over TWO_FILES, a line with per-event truth (U2READ) preferred."""
    R = {}
    for f in sorted(sum((glob.glob(os.path.join(s.OUT, p)) for p in TWO_FILES), [])):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            if "truth_z" in d or d["dir"] not in R:
                R[d["dir"]] = d
    return R


def d920(key="med_abs_ln"):
    """Step 34 read (1): the D920 searched fine-tunes on V2/B - U2 (g g -> t t~) against scratch on it, both at the
    batch each search kept (K, the earlier read) and both at B2: paired x = ln(arm / scratch) per (D, seed), verdict
    (u2_read) over seeds 42-44 and over 43-44. Each pair is checked to score the same events and truth; a run read
    without per-event truth (scratch's F at D 2000) is checked through its K at that seed, which scored the same bulk."""
    import u2_read as u2
    C, R = two_loop("dir"), records()
    pick = {"K": lambda p, a, D: C["K"].get((p, a, D), {}), "B2": lambda p, a, D: at_b2(C, p, a, D)}
    out = {}
    for tag, get in pick.items():
        for arm in ("ftTU2srch", "ftTLLU2srch"):
            xs = []
            for D in sorted({c[2] for c in C["K"] if c[:2] == ("ggtt", arm)}):
                a, c = get("ggtt", arm, D), get("ggtt", "scrU2", D)
                for seed in sorted(set(a) & set(c)):
                    ra, rc = R[a[seed]], R[c[seed]]
                    ref = rc if "truth_z" in rc else R[C["K"][("ggtt", "scrU2", D)][seed]]
                    assert ra["n"] == rc["n"] == ref["n"], (arm, D, seed)
                    u2.truth_match(ra, ref, f"{arm} D={D} seed={seed}")
                    xs.append((D, seed, float(np.log(ra[key] / rc[key]))))
            m, se, v = u2.verdict([x for *_, x in xs])
            mb, seb, vb = u2.verdict([x for _, sd, x in xs if sd != 42])
            out[tag, arm] = {"batch": tag, "key": key, "n_pairs": len(xs), "mean_x": m, "se": se, "verdict": v,
                             "seeds4344": {"n_pairs": sum(sd != 42 for _, sd, _ in xs), "mean_x": mb, "se": seb,
                                           "verdict": vb}, "x": xs}
            print("D920" + tag + " " + json.dumps({"arm": arm, **out[tag, arm]}))
    return out


def fttb(key="med_abs_ln"):
    """Step 34 read (2): u u~ g g, the tree parent's small-batch re-search (ftTb) against the old tree search (ftT)
    and scratch, arm K (each search's kept batch) and at B2. Verdict at D 10000 only (design): YES when ftTb's 3-seed
    range lies below ftT's and overlaps or lies below scratch's, PARTIAL when below ftT's but above scratch's, NO
    otherwise; D 3162 numbers only."""
    C = two_loop(key)
    out = {}
    for D in (3162, 10000):
        K = {a: sorted(C["K"].get(("uugg", a, D), {}).values()) for a in ("ftTb", "ftT", "scr")}
        B2 = {a: sorted(at_b2(C, "uugg", a, D).values()) for a in ("ftTb", "ftT", "scr")}
        assert all(len(v) == 3 for G in (K, B2) for v in G.values()), (D, K, B2)   # the 3-seed range rule needs 3 seeds
        row = {"D": D, "key": key, "K": K, "B2": B2}
        if D == 10000:   # design: ftTb K and F; reported at each search's batch (K) and at B2 (D904)
            for name, G in (("verdict", K), ("verdict_B2", B2)):
                t, o, sc = G["ftTb"], G["ftT"], G["scr"]
                below = max(t) < min(o)
                row[name] = "YES" if below and min(t) <= max(sc) else "PARTIAL" if below else "NO"
        out[D] = row
        print("FTTB " + json.dumps(row))
    return out


STEP34 = {"scrU2": {"label": "from scratch", "color": "grey", "marker": "o", "key": True},
          "ftTU2srch": {"label": "fine-tuned, tree parent", "color": "blue", "marker": "s", "key": True},
          "ftTLLU2srch": {"label": "fine-tuned, tree + 1- + 2-loop parent", "color": "green", "marker": "^", "key": True},
          "scr": {"label": None, "color": "grey", "marker": "o"},
          "ftT": {"label": None, "color": "blue", "marker": "s"},
          "ftTb": {"label": r"fine-tuned, tree parent, batch $\leq B_2$", "color": "vermillion", "marker": "D", "key": True}}


STEP34_PANELS = {"ggtt": ((r"$gg\to t\bar t$, trained on $V_2/B-U_2$", ("scrU2", "ftTU2srch", "ftTLLU2srch"))),
                 "uugg": (dict(s.PROC)["uugg"], ("scr", "ftT", "ftTb"))}


def step34fig(proc, key="med_abs_ln"):
    """Step 34's figure of one process (one result each: D920 on g g -> t t~, ftTb on u u~ g g): each arm's 3-seed
    median against D_train (bars [min, max]) at the batch B* its search kept (filled, solid) and at B2 (open, dotted)."""
    C = two_loop(key)
    label, arms_here = STEP34_PANELS[proc]
    recs = []
    for arm in arms_here:
        for D in sorted({c[2] for c in C["K"] if c[:2] == (proc, arm)}):
            own = (proc, arm, D) in C["F"]   # no F: the search kept B2 itself, B* = B2
            for tag, v in (("K", C["K"].get((proc, arm, D), {})), ("B2", at_b2(C, proc, arm, D))):
                assert sorted(v) == [42, 43, 44], (proc, arm, D, tag, sorted(v))   # a short cell is never dropped silently
                y = np.array(list(v.values()))
                m = float(np.median(y))
                recs.append({"panel": 0, "arm": f"{tag}_{arm}", "x": D * 1.08 if tag == "B2" and own else D / 1.08, "y": m,   # dodge (reviewed factor): B* and B2 apart, one point where equal
                             "yerr": [m - float(y.min()), float(y.max()) - m]})
    arms = {}
    for a in arms_here:
        st = dict(STEP34[a], label=STEP34[a]["label"] or STEP34[{"scr": "scrU2", "ftT": "ftTU2srch"}[a]]["label"])
        arms[f"K_{a}"] = st
        arms[f"B2_{a}"] = dict(st, label=None, open=True, line=":")
    arms["kkey"] = {"label": r"filled, solid: batch $B^*$", "color": "black", "marker": "o", "line": "-", "key": True}
    arms["bkey"] = {"label": r"open, dotted: batch $B_2$", "color": "black", "marker": "o", "open": True, "line": ":", "key": True}
    base = os.path.join(FIG, f"step34_{proc}_{key}")
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": arms, "ncols": 2, "sharey": False, "legend_pt": "min",
            "panels": [{"label": label, "ylabel": s.YLAB[key]}], "legend_spare": True, "panel_loc": "lower left"}
    os.makedirs(FIG, exist_ok=True)
    meas = "Median of |ln(|M|^2_pred/|M|^2_true)|" if key == "med_abs_ln" else "MSE(ln|M|^2)"
    Ds = ", ".join(map(str, sorted({D for (p, a, D) in C["K"] if p == proc and a in arms_here})))
    batch = ("Batch B* = the batch of the best of the arm's 8 trials, where learning rate and batch were chosen "
             "together; batch B_2 = the second-smallest batch offered to those trials, trained at the learning rate "
             "found with B*. Where B* = B_2 (" + (", ".join(f"{arms['K_' + a]['label']} at D_train = {D}" for (p, a, D) in
             sorted(C["K"]) if p == proc and a in arms_here and (p, a, D) not in C["F"]).replace("$", "").replace(chr(92) + "leq ", "<= ")
             or "none") + ") the open point sits under the filled one and the dotted line runs through it.")
    if proc == "ggtt":
        what = ("g g -> t t~, every arm trained on V_2/B - U_2 and scored with U_2 added back to its prediction, "
                f"at D_train = {Ds}. \"from scratch\" = trained on the target's two-loop events only; \"fine-tuned, "
                "tree parent\" = fine-tuned from a model pretrained on 22 tree-level datasets; \"fine-tuned, tree + "
                "1- + 2-loop parent\" = from a model pretrained on those, 7 one-loop datasets and the other three KIT "
                "two-loop sets, the target's own set held out.")
    else:
        what = ("e+e- -> u u~ g g at leading colour, every arm trained on V_2/B, at D_train = " + Ds + ". \"from "
                "scratch\" = trained on the target's two-loop events only; \"fine-tuned, tree parent\" = fine-tuned "
                "from a model pretrained on 22 tree-level datasets, its batch chosen among all offered; \"fine-tuned, "
                "tree parent, batch <= B_2\" = the same fine-tune with its 8 trials offered only the two smallest "
                "batches.")
    S = {x["sweep"]: x for x in json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    srch = lambda a, D: S[f"ho2_{a}_{proc}_n{D}"]   # these arms have no _perm search; a missing one raises
    bt = "; ".join(f"{arms['K_' + a]['label']}: " + ", ".join(f"{D}: {srch(a, D)['best_batch']} ({srch(a, D)['choices'][1]})"
                   for D in sorted({c[2] for c in C["K"] if c[:2] == (proc, a)})) for a in arms_here).replace("$", "").replace(chr(92) + "leq ", "<= ")
    defs = (f" Batch B* (B_2) per arm and D_train: {bt}."
            " B is the Born |M|^2, V_2 the two-loop finite remainder KIT (the providers of the two-loop data) quote, "
            "V_2/B their ratio" + (", U_2 the closed-form two-loop threshold logarithms of the t t~ remainder" if proc == "ggtt" else "")
            + "; bulk test events "
            "= KIT's held-out test events away from the phase-space edges; the sigma fit = a last stage fitting only the "
            "per-event uncertainty head, which leaves the prediction unchanged.")
    s._draw(spec, base, (
        f"{meas} on KIT's two-loop bulk test events against the number of two-loop training events D_train, " + what
        + " " + batch + " Marker = median over seeds 42, 43, 44 (each its own training draw), bar = smallest to "
        "largest seed; the B* and B_2 points of one D_train are drawn slightly left and right of it; each run scored at its lowest-val_loss_no_reg checkpoint after the sigma fit." + defs))
    return base + ".png"


TRANSFER_ARMS = dict({a: st for a, st in s.ARMS.items() if a not in s.HIDDEN},
                     ftTb={"label": STEP34["ftTb"]["label"], "color": "vermillion", "marker": "D"})


def transfer_b2(key="med_abs_ln"):
    """Plan step 36 (D904): the two-loop transfer figure (scratch_read.transfer) with every run at the fixed batch B2:
    per target and arm, its 3-seed median against D_train, bar [min, max] over seeds 42-44, every search included (the
    u u~ g g tree-parent search over the two smallest batches as its own arm); g g -> H H with its MC noise floor.
    Prints each cell (stdout only: KIT values)."""
    C = two_loop(key)
    fl = s.noise_floor(key=key)
    recs, cellsD = [], {}
    for i, (proc, _) in enumerate(s.PROC):
        for arm in TRANSFER_ARMS:
            for D in sorted({c[2] for c in C["K"] if c[:2] == (proc, arm)}):
                v = at_b2(C, proc, arm, D)
                assert sorted(v) == [42, 43, 44], (proc, arm, D, sorted(v))
                y = np.array(list(v.values()))
                m = float(np.median(y))
                cellsD[proc, arm, D] = v
                print("B2CELL " + json.dumps({"process": proc, "arm": arm, "D": D, "values": v}))
                recs.append({"panel": i, "arm": arm, "x": D, "y": m, "yerr": [m - float(y.min()), float(y.max()) - m]})
    recs += [{"panel": 3, "arm": "floor", "x": D, "y": fl} for D in sorted({D for (p, _, D) in cellsD if p == "gghh"})]
    med = key == "med_abs_ln"
    arms = {a: dict(st, key=True) for a, st in TRANSFER_ARMS.items()}
    arms["floor"] = {"label": "MC error of the true values" if med else s.FLOOR_LABEL, "color": "grey", "marker": "",
                     "line": ":", "key": True}
    base = os.path.join(FIG, f"transfer_B2_{key}")
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "arms": arms, "ncols": 2, "sharey": False, "legend_panel": 2,
            "legend": "upper right", "panel_loc": "lower left",
            "panels": [{"label": lab, "ylabel": s.YLAB[key]} for _, lab in s.PROC]}
    steps, trials = s.steps_by_D(cellsD)
    st = "; ".join(f"{D}: {'/'.join(map(str, v))}" for D, v in steps.items())
    tg = "; ".join(f"{s.PLAIN[p]} at D_train = {', '.join(map(str, sorted({D for (q, a, D) in cellsD if q == p and a != 'ftTb'})))}"
                   for p, _ in s.PROC)
    tb = ", ".join(map(str, sorted(D for (q, a, D) in cellsD if a == "ftTb")))
    q = "Median of |ln(|M|^2_pred/|M|^2_true)|" if med else "MSE(ln|M|^2) = mean_i ln^2(|M|^2_pred,i/|M|^2_true,i)"
    fln = ("med_i|ln|1+epsilon_i z_i||" if med else "E_i[ln^2|1+epsilon_i z_i|]")
    os.makedirs(FIG, exist_ok=True)
    s._draw(spec, base, (
        f"{q} on KIT's bulk test events against D_train, the number of two-loop training events, for the four KIT "
        f"two-loop targets: {tg}. |M|^2 is the trained two-loop target V, KIT's ratio times its Born. Every run is "
        f"trained at batch B_2, the second-smallest batch its own {trials}-trial search (one per arm, target and D_train, "
        "learning rate and batch chosen together) offered, at the learning rate of that search's best trial. Each point is the median over seeds 42, 43, 44 (each its own draw of training "
        "events), its bar the smallest to the largest seed; each arm's points joined by a line; each panel has its own "
        f"y range. Training steps per D_train ({st}), so compute differs between D_train values. {s.legend_text()} "
        f"\"{STEP34['ftTb']['label'].replace('$', '').replace(chr(92) + 'leq ', '<= ')}\" (e+e- -> u u~ g g, D_train = "
        f"{tb}) = the tree-parent fine-tune searched again with its trials offered only the two smallest batches, trained "
        "at B_2 at the learning rate of that search's best trial, so at B_2 it differs from the tree-parent arm in its "
        "learning rate only. "
        f"Dotted line \"{arms['floor']['label']}\" (g g -> H H): {fln}, epsilon_i the relative MC error KIT quotes for "
        "test point i and z_i a standard normal draw, the error a perfect model would show against KIT's noisy values. "
        "Each run scored at its lowest-val_loss_no_reg checkpoint after the sigma fit (a last stage fitting only the "
        "per-event uncertainty head, which leaves the prediction unchanged); bulk test events = KIT's held-out test "
        "events away from the phase-space edges (for e+e- -> u u~ g g a fixed subset of them, the same for every "
        "arm). KIT = the providers of the two-loop data."))
    return base + ".png"


U2B2_FULL = os.path.join(s.OUT, "u2", "b2_full.jsonl")   # SCRREAD lines of the u u~ g g scratch B2 runs on the whole bulk_test


def u2_b2(procs, key="med_abs_ln"):
    """The V_2/B - U_2 against V_2/B figure (u2_read.compare, plan steps 12/13) with both arms at the fixed batch B2
    (D904, D906 'all of them'): per target, each arm's 3-seed median against D_train, bar [min, max] over seeds 42-44;
    the paired verdict on x = ln(scrU2 / scr) per (D, seed) as u2_read.verdict. Prints U2B2 lines (stdout: KIT values)."""
    import u2_read as u
    C, Cd, R = two_loop(key), two_loop("dir"), records()
    # u u~ g g's scratch B2 reads scored the capped eval subset, scrU2's the whole bulk_test: its scratch arm here is
    # read again on the whole bulk_test (eval_delta --whole-test, FA-jeanzay-2e99e4f1), kept out of TWO_FILES so the
    # other figures keep their one event set
    full = {}
    for ln in open(U2B2_FULL):
        d = json.loads(ln.split(" ", 1)[1])
        full[d["dir"]] = d
    for D in {c[2] for c in C["K"] if c[:2] == ("uugg", "scr")}:
        dirs = at_b2(Cd, "uugg", "scr", D)
        assert all(d in full for d in dirs.values()), ("uugg scr B2 run without a whole-test read", D)
        R.update({d: full[d] for d in dirs.values()})
        at_b2(C, "uugg", "scr", D).update({sd: full[d][key] for sd, d in dirs.items()})
    recs, cellsD = [], {}
    for i, proc in enumerate(procs):
        xs = []
        for D in sorted({c[2] for c in C["K"] if c[:2] == (proc, "scrU2")}):
            v = {a: at_b2(C, proc, a, D) for a in ("scr", "scrU2")}
            for a, w in v.items():
                assert sorted(w) == [42, 43, 44], (proc, a, D, sorted(w))
                y = np.array(list(w.values()))
                m, sd = float(np.mean(y)), float(np.std(y, ddof=1))   # his D254 (error bars, not per-seed markers) and 2026-12-21 "instead of a result with an error bar?"
                cellsD[proc, a, D] = w
                recs.append({"panel": i, "arm": a, "x": D, "y": m, "yerr": [sd, sd]})
            for sd in (42, 43, 44):   # both runs of a pair scored as many test rows, against the exact truth;
                ra, rc = (R[at_b2(Cd, proc, a, D)[sd]] for a in ("scrU2", "scr"))   # rows and truth event by event
                assert ra["n"] == rc["n"] and ra["truth_kind"] == rc["truth_kind"] == "exact", (proc, D, sd)
                if "rows_sha" in ra and "rows_sha" in rc:                            # where both reads carry them
                    assert ra["rows_sha"] == rc["rows_sha"], (proc, D, sd)
                if "truth_z" in ra and "truth_z" in rc:
                    u.truth_match(ra, rc, f"{proc} D={D} seed={sd}")
                xs.append(float(np.log(v["scrU2"][sd] / v["scr"][sd])))
        m, se, vd = u.verdict(xs)
        print("U2B2 " + json.dumps({"process": proc, "key": key, "n_pairs": len(xs), "mean_x": m, "se": se, "verdict": vd}))
    steps, trials = s.steps_by_D(cellsD)
    st = "; ".join(f"{D}: {'/'.join(map(str, v))}" for D, v in steps.items())
    S = {x["sweep"]: x for x in json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    srch = lambda p, a, D: (S.get(f"ho2_{a}_{p}_n{D}_perm") if p in s.PERM else None) or S[f"ho2_{a}_{p}_n{D}"]   # as scratch_read: PERM targets count only their _perm search
    nb = lambda p, D: "/".join(str(srch(p, a, D)["choices"][1]) for a in ("scr", "scrU2"))
    bt = "; ".join(f"{u.PLAIN[p]}: " + ", ".join(f"{D}: {nb(p, D)}" for D in sorted({D for (q, _, D) in cellsD if q == p}))
                   for p in procs)
    per = "; ".join(f"{u.PLAIN[p]}: D_train {', '.join(map(str, sorted({D for (q, a, D) in cellsD if q == p})))}"
                    for p in procs)
    U2 = {"tt": "U_2 = the closed-form two-loop threshold logarithms of the t t~ finite remainder",
          "uugg": "U_2 = H_1^2/2 (H_1 the one-loop hard function) plus the leading-colour (LC) soft and collinear "
                  "two-loop logarithms; for u u~ g g V_2/B is KIT's two-loop hard function H_2"}
    u2 = "; ".join(U2[k] for k in dict.fromkeys("uugg" if p == "uugg" else "tt" for p in procs))
    base = os.path.join(FIG, f"u2_B2_{key}_D_{'_'.join(procs)}")
    spec = {"kind": "panels", "room": True, "out": base, "records": recs, "xscale": "log", "yscale": "log",
            "xlabel": r"$D_{\rm train}$", "sharey": False, "ncols": min(2, len(procs)), "legend_panel": 0,
            "legend": "upper right", "panel_loc": "lower left", "arms": u.ARMS,
            "panels": [{"label": dict(s.PROC)[p], "ylabel": s.YLAB[key]} for p in procs]}
    os.makedirs(FIG, exist_ok=True)
    s._draw(spec, base, (
        f"{u.MEAS[key]} on KIT's two-loop bulk test events against D_train, the number of two-loop training events "
        f"({per}){', one panel per process' if len(procs) > 1 else ''}. |M|^2 is KIT's two-loop target V_2, the "
        "two-loop finite remainder, which KIT quote as the ratio V_2/B to the Born |M|^2 B. Both arms are trained from "
        "scratch and scored on V_2/B, the V_2/B - U_2 arm with U_2 added back to its prediction. Every run is trained "
        f"at a batch size N_2 set by one fixed rule: for each process, arm and D_train one {trials}-trial search chose "
        "learning rate and batch size together, and N_2 is the second-smallest batch size that search offered; the run "
        "at N_2 uses the learning rate of that search's best trial, whatever batch size that trial had. N_2 differs "
        f"between D_train values; per D_train (V_2/B arm / V_2/B - U_2 arm): {bt}. Each point is the mean over seeds 42, 43, 44 (each its own "
        "draw of training events), its bar their standard deviation; the two runs of each seed scored the same "
        "number of test events against KIT's exact values; each arm's points joined by a line; a "
        "point hidden under the other arm's marker lies within one marker of it"
        + ("; each panel has its own y range. " if len(procs) > 1 else ". ") +
        f"Training steps per D_train ({st}), the same in both arms, so training compute (steps times N_2) differs "
        "between D_train values and is the same in both arms at each. Each run scored "
        "at its lowest-val_loss_no_reg checkpoint after the sigma fit (a last stage fitting only the per-event "
        "uncertainty head, which leaves the prediction unchanged); bulk test events = KIT's held-out test events "
        "away from the phase-space edges, all of them in both arms. Legend: \"trained on V_2/B\" = from scratch on the two-loop target over the "
        f"Born; \"trained on V_2/B-U_2\" = from scratch on it minus U_2; {u2}. KIT = the providers of the two-loop data."))
    return base + ".png"


U2B2_HARD = os.path.join(s.OUT, "u2", "b2_hard.jsonl")   # HARDREAD lines of the scr/scrU2 B2 runs (eval_delta --kit-hard)
U2B2_PEREV = os.path.join(s.OUT, "u2", "perevent_b2.npz")
B2_RUNS = ("each run trained at batch N_2, the second-smallest batch size its own 8-trial search offered, at the "
           "learning rate of that search's best trial (the same N_2 in both arms at each D_train)")


def u2_b2_runs(procs, largest=False):
    """{(process, arm, D, seed): run tag} of the scr and scrU2 B2 runs (at_b2), at every D_train or the largest."""
    Cd = two_loop("dir")
    out = {}
    for p in procs:
        Ds = sorted({c[2] for c in Cd["K"] if c[:2] == (p, "scrU2")})
        for D in Ds[-1:] if largest else Ds:
            for a in ("scr", "scrU2"):
                for sd, d in at_b2(Cd, p, a, D).items():
                    out[p, a, D, sd] = d
    return out


def u2_b2_hard(procs):
    """u2_read.hard on the B2 runs: per hard_test stratum, scrU2 against scr (paired, event-checked), figure at the
    largest D_train, both arms at B2 (D904, D906)."""
    import u2_read as u
    lines = {}
    # g g -> t t~'s scrU2 B2 cells at D 100/316/1000 are step 34's arm K runs (the search kept B2), read on hard_test
    # by step 33 (u2/srch/hard.jsonl) and gone from Jean Zay since; every other run from this step's reads
    for f in (os.path.join(s.OUT, "u2", "srch", "hard.jsonl"), U2B2_HARD):
        for ln in open(f):
            d = json.loads(ln.split(" ", 1)[1])
            lines[d["dir"]] = d
    runs = u2_b2_runs(procs)
    assert all(t in lines for t in runs.values()), sorted(t for t in runs.values() if t not in lines)[:3]
    R = {k: lines[t] for k, t in runs.items()}
    os.makedirs(FIG, exist_ok=True)
    S = {x["sweep"]: x for x in json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    Dl = {p: max(k[2] for k in runs if k[0] == p) for p in procs}
    nb = {p: {a: (S.get(f"ho2_{a}_{p}_n{Dl[p]}_perm") if p in s.PERM else None) or S[f"ho2_{a}_{p}_n{Dl[p]}"]
              for a in ("scr", "scrU2")} for p in procs}
    for p in procs:
        assert nb[p]["scr"]["choices"][1] == nb[p]["scrU2"]["choices"][1], p
    txt = ("each run trained at one batch size N_2 = "
           + "; ".join(f"{u.PLAIN[p]} {nb[p]['scr']['choices'][1]}" for p in procs)
           + " at this D_train (D_train = the number of two-loop training events), the second-smallest batch size "
           "offered by its own 8-trial search (one search per arm and D_train, learning rate and batch size chosen "
           "together), the same N_2 in both arms, at the learning rate of that search's best trial whatever batch size "
           "that trial had; hard_test = KIT's test events near the phase-space edges, binned in the singular variable "
           "and never used in training; a marker hidden under the other arm's lies within one marker of it")
    u.hard(list(procs), R=R, base=os.path.join(FIG, f"u2_B2_hard_{'_'.join(procs)}"), runs="(" + txt + ")")
    return os.path.join(FIG, f"u2_B2_hard_{'_'.join(procs)}.png")


def u2_b2_zz(d):
    """Run d's $SCRATCH eval dir: u u~ g g's scratch B2 runs re-read on the whole bulk_test (FA-jeanzay-2e99e4f1)."""
    return "zz_delta_full_b2" if "_uugg_" in d and "_scrU2_" not in d else "zz_delta"


def u2_b2_deltakin(procs, fetch=False):
    """Delta histograms and true-against-predicted distributions at the largest D_train, scr against scrU2 at B2;
    fetch: read the per-event predictions on Jean Zay first (a CPU job: call again to read)."""
    import u2_read as u
    runs = u2_b2_runs(procs, largest=True)
    L, Dmax = {}, {}
    for (p, a, D, sd), t in runs.items():
        L.setdefault((p, a), {})[sd] = t
        Dmax[p] = D
    if fetch:
        return s.perevent(L, U2B2_PEREV, zz=u2_b2_zz)
    stem = dict(s.STEM)
    try:
        for p in procs:
            s.STEM = {p: stem[p]}
            s.deltakin(L, Dmax, U2B2_PEREV, u.ARMS, prefix="fixed_batch/u2_B2_", legend=u.legend([p]),
                       change="Both arms at the fixed batch: " + B2_RUNS + ".")
    finally:
        s.STEM = stem


CURVES = os.path.join(ROOT, "analysis", "loop_transfer_uudd", "data", "fixed_batch_curves.json")   # one-loop: ours
CURVE_READ = r'''
import glob, json, re, sys
out = {}
for pat in sys.argv[1:]:
    for d in sorted(glob.glob(pat)):
        steps, vals = [], []
        try:
            for ln in open(d + "/out_0.log", errors="replace"):   # the main run's validations; the sigma stage restarts at 0
                g = re.search(r"Val loss: (\S+) \| step (\d+)", ln)
                if g:
                    if steps and int(g[2]) <= steps[-1]:
                        break
                    steps.append(int(g[2])); vals.append(float(g[1]))
        except OSError:
            continue
        out[d.split("/")[1] + "__" + d.split("/")[2]] = [steps[1:], vals[1:]]   # step 0 left out, as seed_read
print("CURVEREAD " + json.dumps(out))
'''


def collect_curves(cells):
    """The validation curves (out_0.log 'Val loss' lines, the main stage) of every K and F run of the one-loop cells
    named, read on Jean Zay as a CPU job -> CURVES"""
    from analysis.common.readers import site_python
    pats = [f"runs/{c}/trial_*_rerun[kf]bs4[234]*" for c in cells]
    got = site_python(CURVE_READ, pats, "CURVEREAD", site="jeanzay", timeout=10 * 60, job=True, job_timeout=30 * 60)
    # merge: runs archived to STORE since an earlier collect are no longer on disk, their curves stay (E29537)
    old = json.load(open(CURVES)) if os.path.exists(CURVES) else {}
    json.dump({**old, **got}, open(CURVES, "w"))
    print(f"collect_curves: {len(got)} runs read, {len(set(old) - set(got))} kept from before -> {CURVES}")


PROC1 = {"v4_epem_ccxg_nlo": r"$e^+e^-\to c\bar c g$", "uubar_Zg_nlo": r"$u\bar u\to Zg$", "gg_ttbar_nlo": r"$gg\to t\bar t$",
         "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$", "uubar_ddbarg_qcdborn_nlo": r"$u\bar u\to d\bar d g$",
         "uubar_ZZ_nlo": r"$u\bar u\to ZZ$"}
PLAIN1 = {"v4_epem_ccxg_nlo": "e+e- -> c c~ g", "uubar_Zg_nlo": "u u~ -> Z g", "gg_ttbar_nlo": "g g -> t t~",
          "uubar_ddbar_qcdborn_nlo": "u u~ -> d d~", "uubar_ddbarg_qcdborn_nlo": "u u~ -> d d~ g", "uubar_ZZ_nlo": "u u~ -> Z Z"}
PARENT1 = {"T": "tree-level", "TL": "tree + one-loop", "L": "one-loop"}


TARGET1 = (("vbsu", "$V/B-U$"), ("vbksoft", r"$V/(BK_{\rm soft})$"), ("vbkl", "$V/(BK_L)$"), ("vbk", "$V/(BK)$"),
           ("vb", "$V/B$"))   # the loop_r labels (analysis/loop_r/matched.py ARM), longest tag first
TARGET1_PLAIN = {"$V/B-U$": "V/B - U", r"$V/(BK_{\rm soft})$": "V/(B K_soft)", "$V/(BK_L)$": "V/(B K_L)",
                 "$V/(BK)$": "V/(B K)", "$V/B$": "V/B", "$V$": "V"}
NLL1 = r"$\langle (y-\mu)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}+\mathrm{BCE}_{\rm sign}$"
MSE1 = r"$\langle (y-\mu)^2\rangle_{\rm val}+\mathrm{BCE}_{\rm sign}$"   # heterosc_mu_only: trains mu on the MSE (experiment.py _per_event_loss)


def arm_parts(sweep, probe):
    """(who, target, extras, loss) of a one-loop cell, read off its name <family>_<arm>_<probe>_d<k> and its sweep
    config: from scratch or fine-tuned from which pretraining; the target (V, V/B, V/(BK)...); what else sets it apart
    (standardization of the study, the Maitre target, diagram propagator masks, 16000 steps, the MSE loss); its loss."""
    import re, yaml
    fam, tok = sweep[:sweep.index("_" + probe)].rsplit("_", 1)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "sweep", f"sweep_config_{sweep}.yaml")))
    fx = {k: str(v).strip("'").lower() for k, v in (cfg.get("fixed_params") or {}).items()}
    a = re.match(r"(scr|ft(TL|T|L))", tok)
    who = "scratch" if a[1] == "scr" else {"T": "fine-tuned, tree", "TL": "fine-tuned, tree+1L", "L": "fine-tuned, 1L"}[a[2]]
    if a[1] != "scr" and "Lddg" in tok:
        who += r"+$e^+e^-\to d\bar dg$"   # parent ltu_pre_vb_L22ddg: recipes/ltu_mk_L22ddg.yaml, the 1L pools plus e+e- -> d d~ g
    word = fam.split("_", 1)[1] if "_" in fam else ""   # ltumk_<study> or lr_kfac[_<variant>]
    target = next((lab for tg, lab in TARGET1 if tg in tok or tg == word), "$V$")
    if fam.startswith("lr_kfac") and fx.get("data.target_loop_factor") == "true":
        target = "$V/(BK_L)$" if fx.get("data.target_loop_line") == "true" else r"$V/(BK_{\rm soft})$"
    ex = []
    ex += {"ltumk_slim": ["per-process std."], "ltumk_maitre": ["Maitre target"]}.get(fam, [])
    ex += ["prop. masks"] if "propsrch" in tok else []
    ex += ["16k steps"] if "16k" in tok else []
    mse = fx.get("training.heterosc_mu_only") == "true"
    ex += [r"MSE($\mu$) loss"] if mse else []
    return who, target, ex, MSE1 if mse else NLL1


def arm_plain(parts):
    who, target, ex, _ = parts
    return ", ".join([who.replace(r"$e^+e^-\to d\bar dg$", "e+e- -> d d~ g"), "target " + TARGET1_PLAIN[target]]
                     + [e.replace(r"MSE($\mu$)", "MSE(mu)").replace("prop.", "propagator").replace("16k", "16000") for e in ex])


def upto_min_ylim(runs, x0=200):
    """A curve panel's y range: every curve from step x0 up to its minimum (seed_read._ylim upto_min, which fails
    when a minimum sits before x0: such a curve gives its minimum alone), room above; a later blow-up runs off the top."""
    lo, hi = np.inf, -np.inf
    for r in runs:
        x, y = np.asarray(r["val_steps"]), np.asarray(r["val_curve"])
        k = int(np.argmin(y))
        m = (x >= x0) & (x <= x[k])
        lo, hi = min(lo, y[k]), max(hi, y[m].max() if m.any() else y[k])
    pad = (hi - lo) / 12   # plot margin (layout)
    return [lo - pad, hi + 3 * pad]


CAPPED = {"ltumk_shstd_ftTL_gg_ttbar_nlo_d5", "ltumk_shstd_scrvbsu_gg_ttbar_nlo_d5",
          "ltumk_shstd_ftLvbpropsrch_uubar_ddbarg_qcdborn_nlo_d5", "ltumk_shstd_ftTLvb_uubar_ZZ_nlo_d4"}   # cells whose spikes stretch the range


def min_ylim(runs):
    """y range from the two arms' lowest minima (runs: 3 K then 3 F): d = the gap between them (at least 1/20 of the
    higher one's size), from the lower minimum - d to the higher minimum + 3 d. shortcut: 3 x the higher minimum read as
    3 gaps above it, because these losses are negative."""
    m = sorted(min(min(r["val_curve"]) for r in rs) for rs in (runs[:3], runs[3:]))
    d = max(m[1] - m[0], abs(m[1]) / 20)
    return [m[0] - d, m[1] + 3 * d]


def legend_spot(recs, panels):
    """(panel, corner) for the legend: the corner box (45% of the x range, 40% of the y range; lower left holds the
    panel label) holding the fewest plotted points, over every panel."""
    best = None
    for i, pan in enumerate(panels):
        pts = [(r["x"], r["y"]) for r in recs if r["panel"] == i]
        x0, x1 = min(x for x, _ in pts), max(x for x, _ in pts)
        y0, y1 = pan["ylim"]
        for loc, fx, fy in (("upper right", 1, 1), ("upper left", 0, 1), ("lower right", 1, 0)):
            n = sum((((x - x0) / (x1 - x0) > 11 / 20) if fx else ((x - x0) / (x1 - x0) < 9 / 20)) and
                    (((y - y0) / (y1 - y0) > 3 / 5) if fy else ((y - y0) / (y1 - y0) < 2 / 5)) for x, y in pts)
            if best is None or n / len(pts) < best[0]:
                best = (n / len(pts), i, loc)
    return best[1], best[2]


def label_defs(parts):
    """The panel-label words of these cells only (cold read 2026-12-15: the caption defined arms no panel drew)."""
    who = {p[0] for p in parts}
    tg = "".join(p[1] for p in parts)
    ex = {e for p in parts for e in p[2]}
    tr = [t for k, t in (("scratch", "scratch = trained from random initialisation"),
                         ("fine-tuned, tree", "fine-tuned, tree = fine-tuned from the tree-level pretraining"),
                         ("fine-tuned, tree+1L", "fine-tuned, tree+1L = from the tree + one-loop pretraining"),
                         ("fine-tuned, 1L", "fine-tuned, 1L = from the one-loop pretraining")) if any(w.split("+$")[0] == k for w in who)]
    if any("e^+e^-" in w for w in who):
        tr.append("+e+e- -> d d~ g = that pretraining plus the one-loop e+e- -> d d~ g pool (recipes/ltu_mk_L22ddg.yaml)")
    t = ["V the one-loop virtual"] + (["B the Born"] if "B" in tg else []) + (["U the universal part of V/B"] if "U" in tg else [])
    t += (["K a loop factor divided out of V/B, from the universal double logs U_dl"] if "K" in tg else [])
    t += (["K_soft = K plus the switched soft-current term (its switch point data.target_loop_factor_soft_x0)"] if "soft" in tg else [])
    t += (["K_L = K_soft plus the forward term and the fitted loop line"] if "K_L" in tg else [])
    e = [d for k, d in (("per-process std.", "per-process std. = standardization per process instead of pooled"),
                        ("Maitre target", "Maitre target = the target divided by the dipole-antenna physics factor of Maitre's method (data.target_physics_antenna)"),
                        ("prop. masks", "prop. masks = diagram propagator masks"), ("16k steps", "16k steps = 16000 training steps"),
                        (r"MSE($\mu$) loss", "MSE(mu) loss = mu trained on the MSE")) if k in ex]
    return ("training (" + "; ".join(tr) + "), target (" + "; ".join(t) + "), D_train" +
            (", and what else sets the cell apart (" + "; ".join(e) + ")" if e else "") + ".")


def curve_figs():
    """curvefig: the validation curves of the one-loop cells where B2 reads HIGHER (worse beyond the seed range), each
    cell a panel with its K (searched batch) and F (B2) runs at seeds 42-44, each run's minimum marked; one figure per
    process (the passed step-23 design: 'worse, listed with its validation curves')."""
    sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_transfer_uudd"))
    import seed_read as sr   # noqa: E402 (this directory)
    from transfer_read import probe_of
    cur = json.load(open(CURVES))
    srch = {x["sweep"]: x for x in json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
    rows, _ = compare(one_loop("med_abs_ln"), "F")
    tmed = {c: (float(np.median(k)), float(np.median(a))) for c, k, a, _ in rows}   # the selecting test medians, K and B2
    cells = [c for c, _, _, v in rows if v == "HIGHER"]
    by = {}
    for c in cells:
        by.setdefault(probe_of(c), []).append(c)
    stats = []
    for p, cs in by.items():
        P = {c: arm_parts(c, p) for c in cs}
        cs.sort(key=lambda c: (arm_plain(P[c]), srch[c]["D_train"], c))
        recs, panels, lines, up, down, capped = [], [], [], [], [], []
        for i, c in enumerate(cs, 1):
            runs = []
            Bs, B2 = srch[c]["best_batch"], srch[c]["choices"][1]
            for arm, tag in (("K", "kb"), ("F", "fb")):
                for sd in (42, 43, 44):
                    k = next((k for k in cur if k.startswith(c + "__") and k.endswith(f"_rerun{tag}s{sd}")), None)
                    if k is None:
                        raise SystemExit(f"curvefig: no curve of {c} arm {arm} seed {sd} in {CURVES}: run `curves` first")
                    x, y = cur[k]
                    runs.append({"val_steps": x, "val_curve": y})
                    recs += [{"panel": i - 1, "arm": f"{arm}{sd}", "x": a, "y": b} for a, b in zip(x, y)]
                    j = int(np.argmin(y))
                    recs.append({"panel": i - 1, "arm": f"m{arm}", "x": x[j], "y": y[j]})
                    stats.append({"cell": c, "arm": arm, "seed": sd, "best_frac": x[j] / x[-1], "rise": y[-1] - y[j],
                                  "nll": P[c][3] == NLL1, "B2_over_Bstar": B2 / Bs})
            (up if B2 > Bs else down).append(i)
            yl = min_ylim(runs) if c in CAPPED else upto_min_ylim(runs)
            if c in CAPPED:
                capped.append(i)
            hi_win = {}
            for arm, rs in (("K", runs[:3]), ("F", runs[3:])):   # no point is clipped: each one above the range is a triangle on the top edge
                for r in rs:
                    assert min(r["val_curve"]) >= yl[0]
                    for a, b in zip(r["val_steps"], r["val_curve"]):
                        if b > yl[1]:
                            top = hi_win.setdefault((arm, a // 500), (b, a))   # one marker per 500 steps per batch: the window's highest point
                            hi_win[(arm, a // 500)] = max(top, (b, a))
                recs += [{"panel": i - 1, "arm": f"up{arm}", "x": a, "y": yl[1] - (yl[1] - yl[0]) / 50}
                         for (g, _), (b, a) in hi_win.items() if g == arm]
            D = srch[c]["D_train"]
            who, target, ex, ylab = P[c]
            brk = "\n" if "\\to d\\bar dg$" in who else " "   # a long label ran into the frame: the target on its own line
            panels.append({"label": f"({i}) {who},{brk}{target}\n$D_{{\\rm train}}={D:.0f}$" + ("\n" + ", ".join(ex) if ex else "")
                           + f"\ntest med $B^*$: {tmed[c][0]:.2g}\ntest med $B_2$: {tmed[c][1]:.2g}",
                           "ylim": yl, "ylabel": ylab})
            lines.append(f"({i}) {arm_plain(P[c])}, D_train = {D:.0f}, B* = {Bs}, B2 = {B2} [{c}]")
        arms = {}
        for arm, col, lab in (("K", "blue", "batch $B^*$"), ("F", "vermillion", r"batch $B_2$")):
            for sd in (42, 43, 44):
                arms[f"{arm}{sd}"] = {"label": lab if sd == 42 else None, "color": col, "marker": None, "line": "-"}
            arms[f"m{arm}"] = {"label": None, "color": col, "marker": "v", "line": "", "zorder": 5}   # the minima above the curves
        for arm, col in (("K", "blue"), ("F", "vermillion")):
            arms[f"up{arm}"] = {"label": None, "color": col, "marker": "^", "line": "", "zorder": 5}
        arms["key_up"] = {"label": "beyond range", "color": "black", "marker": "^", "line": "", "key": True, "zorder": 5}
        arms["key_min"] = {"label": r"$\min L_{\rm val}$", "color": "black", "marker": "v", "line": "", "key": True, "zorder": 5}
        base = os.path.join(FIG, f"one_loop_F_curves_{p}")
        rel = (f"B2 is larger than B* in panels {', '.join(map(str, up))}" if up else "") + \
              ("; " if up and down else "") + (f"B2 is smaller than B* in panels {', '.join(map(str, down))}" if down else "")
        mse = [str(i) for i, c in enumerate(cs, 1) if P[c][3] == MSE1]
        cap = (f"Validation loss against training step for {PLAIN1[p]} at one loop, one panel per searched cell where "
               "training at the second-smallest offered batch B2 ends worse than at the batch B* the search picked, "
               "beyond the three seeds' range in the median of |ln(|V_pred|/|V_true|)| on the test events. Legend: "
               "\"batch B*\" (blue) = the search's kept trial rerun at B*, seeds 42, 43, 44; \"batch B2\" (vermillion) = "
               "the same trial and learning rate at B2, same seeds and steps; \"min L_val\" (down-pointing triangle) = each run's lowest "
               "validation loss L_val (val_loss_no_reg, the y axis), the checkpoint that is scored; in the panels both triangles take their batch's colour, the legend draws them in black. B2 = choices[1] of each cell's own search, so its value differs between cells (given per panel below). " + rel + ". Each seed draws its own D_train "
               "training events. y axis: <(y-mu)^2/2sigma^2 + ln sigma>_val + BCE_sign (the NLL the runs train on)"
               + (f", except panel{'s' if len(mse) > 1 else ''} {', '.join(mse)}, trained on the MSE of mu: "
                  "<(y-mu)^2>_val + BCE_sign" if mse else "")
               + "; y is the standardized target, mu and sigma the network's predicted mean and width, BCE_sign the "
               "sign classifier's cross-entropy. Each panel's y range covers every curve from step 200 up to "
               "its minimum (min L_val), with room above, and extends below the curves to make room for the panel's label; every validation point above the top of the range (a spike, or a "
               "rise after the minimum) is drawn as an up-pointing triangle on the top edge at its step, in its batch's colour (legend: "
               "\"beyond range\"), at most one per 500 steps per batch (the window's highest point). Each panel's last two lines "
               "give the two batches' test median of |ln(|V_pred|/|V_true|)|, the median over the three seeds of each "
               "run's best checkpoint, which is what selected the panel (B2 higher than B* beyond the seeds' range): "
               "two lines \"test med B*: x\" and \"test med B2: y\". "
               "Panel labels: " + label_defs([P[c] for c in cs]) + " "
               "Panels: " + "; ".join(lines) + "."
               + (f" Panel{'s' if len(capped) > 1 else ''} {', '.join(map(str, capped))} {'have their' if len(capped) > 1 else 'has its'} y range set from the "
                  "lowest minima of the two batches (lower minus d, to higher plus 3 d, d = the gap between them, at "
                  "least a twentieth of the higher), because spikes stretch the range otherwise (the points above it are the triangles)." if capped else ""))
        spare = len(panels) % 2 == 1   # an odd count leaves a free cell for the legend; else it goes inside a panel
        lp, loc = (0, "upper right") if spare else legend_spot(recs, panels)
        spec = {"kind": "panels", "out": base, "records": recs, "arms": arms, "panels": panels, "ncols": 2,
                "sharey": False, "legend_spare": spare, "xlabel": "training step", "ylabel": NLL1, "yscale": "linear",
                "legend": loc, "panel_loc": "lower left", "legend_panel": lp,
                **({} if spare else {"fixed_y": True, "legend_pt": "min"})}   # in a panel: its y range kept (growing it squashed the curves), the legend at its minimum size (two columns ran into a spike)
        os.makedirs(FIG, exist_ok=True)
        s._draw(spec, base, cap)
        print("FIG", base + ".png")
    for arm in ("K", "F"):
        for side, sel in (("all", lambda r: True), ("B2>B*", lambda r: r["B2_over_Bstar"] > 1), ("B2<B*", lambda r: r["B2_over_Bstar"] < 1)):
            g = [r for r in stats if r["arm"] == arm and sel(r)]
            f = np.array([r["best_frac"] for r in g])
            rr = np.array([r["rise"] for r in g if r["nll"]])   # last minus lowest validation NLL, nats (NLL runs only)
            print("BESTFRAC " + json.dumps({"arm": arm, "cells": side, "runs": len(f), "median": float(np.median(f)),
                                            "share_last_tenth": float(np.mean(f > 0.9)), "share_first_half": float(np.mean(f < 0.5)),
                                            "nll_runs": len(rr),
                                            "rise_median": float(np.median(rr))}))


def main():
    if sys.argv[1:2] == ["curves"]:   # the one-loop cells F reads higher in
        rows, _ = compare(one_loop("med_abs_ln"), "F")
        return collect_curves(sorted(c for c, _, _, v in rows if v == "HIGHER"))
    if sys.argv[1:2] == ["curvefig"]:
        return curve_figs()
    want = sys.argv[1:] or ["two_loop", "one_loop"]   # one study alone: its collect ended first
    for study, load, arms in (("two_loop", two_loop, ("F", "M")), ("one_loop", one_loop, ("F",))):
        if study not in want:
            continue
        for key in ("med_abs_ln", "mse_ln"):
            C = load(key)
            for arm in arms:
                rows, short = compare(C, arm)
                print("SUMMARY " + json.dumps({"study": study, "key": key, "arm": arm, **summary(rows, arm),
                                               "short_cells": [str(x[0]) for x in short]}))
                if key == "med_abs_ln":
                    for c, k, a, v in rows:
                        if v != "SAME":
                            print("CELL " + json.dumps({"study": study, "arm": arm, "cell": str(c), "verdict": v,
                                                        "K": sorted(k), arm: sorted(a)}))
                print("FIG", figure(study, key, arm, rows))
    for key in ("med_abs_ln", "mse_ln") if "two_loop" in want else ():
        print("FIG", seedbars(key))
    if "transfer_b2" in want:   # plan step 36: the transfer figure at the fixed batch (D904)
        for key in ("med_abs_ln", "mse_ln"):
            print("FIG", transfer_b2(key))
    if "u2_b2" in want:   # the V_2/B - U_2 comparison at the fixed batch (D904, D906), its two B* figures' panels
        for key in ("med_abs_ln", "mse_ln"):
            for procs in (("ggtt", "qqtt"), ("uugg",)):
                print("FIG", u2_b2(procs, key))
    if "u2_b2_hard" in want:   # the hard_test strata of the U_2 comparison at B2
        print("FIG", u2_b2_hard(("ggtt", "qqtt"))), print("FIG", u2_b2_hard(("uugg",)))
    if "u2_b2_fetch" in want:   # per-event reads of the largest-D_train B2 runs, from Jean Zay
        u2_b2_deltakin(("ggtt", "qqtt", "uugg"), fetch=True)
    if "u2_b2_deltakin" in want:
        u2_b2_deltakin(("ggtt", "qqtt", "uugg"))
    if "step34" in want:   # the ten searches of plan step 34: D920 and ftTb at the fixed batch
        for key in ("med_abs_ln", "mse_ln"):
            d920(key), fttb(key)
            for proc in STEP34_PANELS:
                print("FIG", step34fig(proc, key))


if __name__ == "__main__":
    main()
