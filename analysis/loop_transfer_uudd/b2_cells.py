"""Plan loop_transfer_uudd step [36] (D904 "Maybe we run with a fixed batch size, and the lr found, and we settle it like
that, to be consistent"; D906 "all of them"), part A: this study's searched results at the fixed batch B2 (choices[1],
the second-smallest batch the search offered) against the batch B* the search kept, both sides the search's best trial
rerun at seeds 42-44 (kit_twoloop_data step 29: arms K and F, data/transfer_read_batch.json), compared by
analysis/kit_twoloop/fixed_batch_read.py's rule (3-seed [min, max] ranges disjoint: worse or better).

Counted: the searches this study's figures draw (DRAWN): the transfer figure's six arms on its three targets (shared
standardization, D746; the 16000-step search at D_train 10^3.5 and 10^4), the Maitre-target arms, and the one-loop
u u~ -> d d~ g searches. Apart: the first run (per-process standardization, superseded by D746; its fine-tunes were
not rerun) and the searches no figure draws (the 8000-step d7/d8 searches the 16000-step ones replaced). The arms that
ran at another search's lr and batch without a search of their own are not here (part B).

    .venv-cpu/bin/python analysis/loop_transfer_uudd/b2_cells.py   # SUMMARY / CELL / BATCH lines; figs_b2/*
"""
import json, os, re, subprocess, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "analysis", "kit_twoloop"))
import fixed_batch_read as f   # noqa: E402 (one-loop values only)

FIG = os.path.join(HERE, "figs_b2")
BC = {x["sweep"]: x for x in json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")))["searches"]}
YL = f.YLAB1
DLAB = r"training events $D_{\rm train}$"
PLAB = {"uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$", "uubar_ZZ_nlo": r"$u\bar u\to ZZ$",
        "gg_ttbar_nlo": r"$gg\to t\bar t$", "uubar_ddbarg_qcdborn_nlo": r"$u\bar u\to d\bar dg$"}
# figure -> (family prefix, targets, {arm: (label, colour, marker)}); labels name what differs between the arms
FIGS = {
    "transfer": ("ltumk_shstd_", ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), {
        "scr": ("scratch, $V$", "blue", "o"), "scrvb": (r"scratch, $V/B$", "orange", "s"),
        "ftT": ("tree pretrained, $V$", "green", "^"), "ftTL": ("tree + one-loop pretrained, $V$", "vermillion", "D"),
        "ftTvb": ("tree pretrained, $V/B$", "sky", "v"), "ftTLvb": ("tree + one-loop pretrained, $V/B$", "purple", "P")}),
    "maitre": ("ltumk_maitre_", ("uubar_ddbar_qcdborn_nlo", "gg_ttbar_nlo"), {
        "scr": ("scratch", "blue", "o"), "ftT": ("tree pretrained", "green", "^"),
        "ftTL": ("tree + one-loop pretrained", "vermillion", "D")}),
    "uuddg_loss": ("ltumk_shstd_", ("uubar_ddbarg_qcdborn_nlo",), {
        "scrvbsrch": (r"scratch, NLL$(\mu,\sigma)$", "blue", "o"),
        "ftLvbsrch": (r"pretrained, NLL$(\mu,\sigma)$", "vermillion", "D"),
        "scrvbmsesrch": (r"scratch, $\mu$ on MSE", "sky", "s"),
        "ftLvbmsesrch": (r"pretrained, $\mu$ on MSE", "orange", "^"),
        "ftLddgvbmsesrch": (r"pretrained $+\,e^+e^-\to d\bar dg$," "\n" r"$\mu$ on MSE", "purple", "P")}),
    "uuddg_parent": ("ltumk_shstd_", ("uubar_ddbarg_qcdborn_nlo",), {
        "scrvbpropsrch": (r"scratch, NLL$(\mu,\sigma)$, propagator input", "blue", "o"),
        "ftLvbpropsrch": (r"pretrained, NLL$(\mu,\sigma)$, propagator input", "vermillion", "D")}),
}
DX = {n: 10 ** (0.05 * (np.arange(n) - (n - 1) / 2)) for n in range(1, 7)}   # cold reads 2, 4, 6: 0.05 dex between arms (6 arms +-0.125, 2 arms +-0.025; the D_train step is 0.5)


def drawn():
    """{search: (figure, target, arm, k)}: per (figure, target, arm, k) the 16000-step search where one exists, else the 8000-step one."""
    out = {}
    for fig, (fam, procs, arms) in FIGS.items():
        for p in procs:
            for a in arms:
                for k in range(4, 9):
                    s16, s8 = f"{fam}{a}16k_{p}_d{k}", f"{fam}{a}_{p}_d{k}"
                    assert not (fam == "ltumk_shstd_" and k >= 7 and s8 in BC and s16 not in BC), s16   # no silent 8000-step fallback
                    s = s16 if s16 in BC else s8
                    if s in BC:
                        out[s] = (fig, p, a, k)
    return out


def apart(s):
    if s.startswith("ltumk_slim_"):
        return "first_run"
    if re.search(r"_scrvb(k|kl|sl|su|thr)_", s):
        return None   # loop_r's targets: its own read (loop_r step [20])
    return "not_drawn"


def spec_out(spec, name):
    os.makedirs(FIG, exist_ok=True)
    spec["out"] = os.path.join(FIG, name)
    json.dump(spec, open(spec["out"] + ".spec.json", "w"), indent=0)
    sys.stdout.flush()
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), spec["out"] + ".spec.json"], check=True)
    print("FIG", spec["out"] + ".png")


def main():
    D = drawn()
    shorts = {c["sweep"] for c in json.load(open(os.path.join(HERE, "data", "short_rerun_cells.json")))}
    for key in ("med_abs_ln", "mse_ln"):
        C = f.one_loop(key)
        rows, short = f.compare({a: {c: v for c, v in d.items() if c.startswith("ltumk_")} for a, d in C.items()}, "F")
        sets = defaultdict(list)
        for r in rows:
            g = "drawn" if r[0] in D else apart(r[0])
            if g:
                sets[g].append(r)
        for g, rr in sets.items():
            byfig = defaultdict(lambda: defaultdict(int))
            for c, _, _, v in rr:
                byfig[D[c][0] if c in D else g][v] += 1
            byd = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))   # repo-reviewer FIX: per-D_train counts printed
            for c, _, _, v in rr:
                kk = f"d{D[c][3]}" if c in D else re.search(r"_d(\d)$", c).group(0)[1:]
                byd["all"][kk][v] += 1
                byd[D[c][0] if c in D else g][kk][v] += 1
            print("SUMMARY " + json.dumps({"key": key, "set": g, **f.summary(rr, "F"), "by_figure": byfig, "by_d": byd}))
        print("SHORT " + json.dumps({"key": key, "cells": [x[0] for x in short if x[0] in D]}))
        # repo-reviewer FIX: cells the standing figures draw from D774's short reruns; here both panels use the searched trial at full steps
        print("D774_SHORT " + json.dumps({"key": key, "drawn": sorted(shorts & set(D)),
                                          "counted": sorted(shorts & {r[0] for r in sets["drawn"]})}))
        kept = sorted(s for s in D if BC[s]["best_batch"] == BC[s]["choices"][1])
        print("KEPT_B2 " + json.dumps({"key": key, "n": len(kept), "cells": kept}))
        recs = []
        for c, k, a, v in sets["drawn"]:
            if key == "med_abs_ln":
                print("CELL " + json.dumps({"cell": c, "verdict": v, "Bstar": BC[c]["best_batch"],
                                            "B2": BC[c]["choices"][1], "K": sorted(k), "F": sorted(a)}))
            mk, ma = float(np.median(k)), float(np.median(a))
            recs.append({"panel": 0, "arm": v, "x": mk, "y": ma, "xerr": [mk - min(k), max(k) - mk],
                         "yerr": [ma - min(a), max(a) - ma]})
        spec_out({"kind": "diag", "records": recs, "panels": [{"label": None}], "arms": f.style("F"),
                  "diag_label": None, "legend": "upper left", "legend_pt": "min", "xscale": "log", "yscale": "log",
                  "xlabel": YL[key] + r", batch $B^*$", "ylabel": YL[key] + r", batch $B_2$"}, f"b2_cells_{key}")
        # per figure and target: B* (K, every search) left, B2 right (F; K where the search kept B2)
        by = defaultdict(list)
        for s, (fig, p, a, k) in D.items():
            by[fig, p].append((a, k, s))
        for (fig, p), cells in sorted(by.items()):
            arms = FIGS[fig][2]
            order = [a for a in arms if any(x[0] == a for x in cells)]
            recs = []
            for a, k, s in cells:
                for i, side in enumerate(("K", "F")):
                    v = C[side].get(s) or (C["K"].get(s) if side == "F" and BC[s]["best_batch"] == BC[s]["choices"][1] else None)
                    assert v and len(v) == 3, (s, side)   # a short cell is never dropped silently
                    y = list(v.values())
                    m = float(np.median(y))
                    # cold read 5: the panels kind takes no arm dx, so the dodge is in x itself, the same for every marker of a cell
                    recs.append({"panel": i, "arm": a, "x": 10 ** (k / 2) * float(DX[len(order)][order.index(a)]), "y": m,
                                 "yerr": [m - min(y), max(y) - m]})
            if not recs:
                continue
            # cold read 1: the cells where B2 reads beyond the seed range, ringed on the B2 panel
            V = {r[0]: r[3] for r in rows}
            for a, k, s in cells:   # cold read 2: the cells with no comparison (search kept B2) and the D774 cells, marked
                xx = 10 ** (k / 2) * float(DX[len(order)][order.index(a)])
                if BC[s]["best_batch"] == BC[s]["choices"][1]:   # cold read 7: the cross in its arm's colour
                    y = list(C["K"][s].values())
                    recs.append({"panel": 1, "arm": a + "@kept", "x": xx, "y": float(np.median(y))})
                if s in shorts:
                    y = list(C["K"][s].values())
                    recs.append({"panel": 0, "arm": "short", "x": xx, "y": float(np.median(y))})
            for a, k, s in cells:   # cold read 4: each arm at B* again in the B2 panel, faint dashed, the change read in one panel
                y = list(C["K"][s].values())
                recs.append({"panel": 1, "arm": a + "@Bstar", "x": 10 ** (k / 2) * float(DX[len(order)][order.index(a)]),
                             "y": float(np.median(y))})
            for a, k, s in cells:
                if V.get(s, "SAME") != "SAME":
                    y = list(C["F"][s].values())
                    recs.append({"panel": 1, "arm": V[s], "x": 10 ** (k / 2) * float(DX[len(order)][order.index(a)]),
                                 "y": float(np.median(y))})
            lo = min(r["y"] - r.get("yerr", [0, 0])[0] for r in recs) / 1.5
            hi = max(r["y"] + r.get("yerr", [0, 0])[1] for r in recs) * 1.5
            dec = [10.0 ** e for e in range(int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi))) + 1)]
            pan = {"yticks": dec} if len(dec) >= 2 else {}
            nm = {"med_abs_ln": "med", "mse_ln": "mse"}[key]
            spec_out({"kind": "panels", "records": recs, "xlabel": DLAB, "ylabel": YL[key], "xscale": "log",
                      "yscale": "log", "ylim": [lo, hi], "fixed_y": True, "ncols": 3, "legend_spare": True,
                      "legend": "upper right", "xlim": [10 ** 1.75, 10 ** 4.3],   # cold read 4: no ring cut at 10^4
                      "arms": {a: {"label": arms[a][0], "color": arms[a][1], "marker": arms[a][2],
                                   } for i, a in enumerate(order)} | {
                          a + "@Bstar": {"label": None, "color": arms[a][1], "marker": None, "line": "--", "lw": 0.8,
                                         "alpha": 0.45, "zorder": 1}
                          for i, a in enumerate(order)} | {
                          "Bstar_key": {"label": "each arm at $B^*$ (dashed)", "color": "grey", "marker": None,
                                        "line": "--", "lw": 0.8, "key": True}} | {
                          a + "@kept": {"label": None, "color": arms[a][1], "marker": "x", "line": "", "ms": 9, "zorder": 5}
                          for a in order} | {
                          "kept": {"label": "$B^*=B_2$: same three runs", "color": "grey",
                                   "marker": "x", "line": "", "ms": 7, "key": True}
                          for _ in [0] if any(r["arm"].endswith("@kept") for r in recs)} | {
                          v: {"label": lab, "color": col, "marker": mk, "open": True, "line": "", "ms": ms, "key": True,
                              **({"zorder": 5} if v == "short" else {"zorder": 4})}
                          for v, lab, col, mk, ms in (("HIGHER", "$B_2$ worse, beyond seed range", "red", "o", 8),
                                                      ("LOWER", "$B_2$ better, beyond seed range", "black", "o", 8),
                                                      ("short", "shown before from a shortened rerun", "grey", "s", 6))
                          if any(r["arm"] == v for r in recs)},
                      "panels": [{"label": f"{PLAB[p]}, batch $B^*$", **pan}, {"label": f"{PLAB[p]}, batch $B_2$", **pan}]},
                     f"b2_{fig}_{p}_{nm}")
            if key == "med_abs_ln":
                print("BATCH " + json.dumps({"fig": f"b2_{fig}_{p}", "cells": {
                    f"{a} d{k}": [BC[s]["best_batch"], BC[s]["choices"][1], BC[s]["t_steps"]] for a, k, s in sorted(cells)}}))


if __name__ == "__main__":
    main()
