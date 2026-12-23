"""ft_edge step 27's figures (step27_design.txt, "Figures"), from s27_read.py's loaders and data/s27_read.json.
  traj, lastblock   E, and the last block's linear fit, along k/T from the end of the warmup; columns: every weight's lr changed from step 3540; the output
          layer's row for the mean slowed from step 0
  start   the same two over the first 3540 steps, the slowed row alone: where the fitted start is lost
  ratios  q of the pairs a, b, c at both reads, the step exchanged from 3540 beside from 23320 (step 24)
  groups  the distance from the start per block and head at k = T, traj's columns
  final, final_mse   every run of the step beside its unchanged runs: test at the lowest-loss checkpoint, validation at the last step
  response   after the data (no pair's step is matched): the change of the output per optimizer step over that step's lr, the lr changed at 3540 and at 23320
  weights    along the training: the distance of the output layer and of the blocks from the start, and the last block's CKA with it
  swap       the fine-tune, unchanged and with the slowed row: its error with the output layer and the blocks of step 4 and of step k exchanged, beside its own
    python3 analysis/ft_edge/s27_fig.py [--claims]   data/s27_fig.json, figs/ft_edge_s27_{traj,lastblock,start,ratios,groups,final,final_mse,response,weights,swap}.{png,pdf}
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s24_read as A24  # noqa: E402
import s27_read as R  # noqa: E402
from s24_read import DATA, LAB, NAME, SEEDS, T, bars, gm  # noqa: E402

K0 = 3540
A = ("S_up3540", "S_down3540", "SPatS_down3540", "LP_down3540")
B = ("SPatS_head0", "LP_head0")
M40 = ("SPatS_down3540_m40", "S_down3540_m40")   # the one correction of pair b, lr / 40.3; drawn in response and traj
PANEL = ("all lr changed at $k=3540$", "output row's from $k=0$")
ROW, BOTH = "output row's lr $/37.5$", "every lr smaller (left),\noutput row's (right)"
own = lambda a: a.split("_")[0]
QUANT = ((r"$\mathrm{med}_{\rm val}|\ln r|$", lambda x: x["val"]["med_r"]), (r"$\mathrm{med}_{\rm val}|\ln r|$, fit on block 7", R.last))


def style(a):
    """the colour and marker name the network, the line what is changed: one legend entry each (legend())"""
    if a in NAME:
        return {"label": NAME[a], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3.5, "line": "-"}
    return {"label": None, "color": LAB[own(a)][1], "marker": LAB[own(a)][2], "ms": 3.5, "line": ":" if a == "S_up3540" else "-." if a in M40 else "--", "open": True}


def legend(cols, down="smaller lr"):
    """the arms drawn, then the two line styles; the factors stand in the caption"""
    out = {a: style(a) for a in (*A24.CTL, *A, *B, *M40) if any(a in d for d in cols)}
    k = {"color": "grey", "marker": None, "key": True}
    out["down"] = {**k, "label": down, "line": "--"}
    out.update({"m40": {**k, "label": "every lr $/40.3$ (left)", "line": "-."}} if M40[0] in out else {})
    return {**out, "up": {**k, "label": "every lr larger", "line": ":"}} if "S_up3540" in out else out


def curves(tr, un):
    """{column: {arm: {seed: {k: row}}}}: column 0 at seeds 42-44, the unchanged runs unbroken up to 23320 and resumed after it; column 1 unbroken"""
    c0 = {a: {s: {**{k: x for k, x in un[a][s].items() if k <= 23320}, **{k: x for k, x in tr[a][s].items() if k > 23320}} for s in SEEDS} for a in A24.CTL}
    c0.update({a: tr[a] for a in A if set(tr.get(a, {})) >= set(SEEDS)})
    return c0, {a: un[a] for a in (*A24.CTL, *B) if len(un.get(a, {})) > 1}


def points(d, panel, f, keep):
    out = []
    for a, v in d.items():
        for k in sorted(set.intersection(*(set(x) for x in v.values()))):
            if keep(k) and k - 1 not in v[min(v)]:   # the pairs' second steps lie on the first
                y = [f(x[k]) for x in v.values()]
                if np.isfinite(y).all():
                    out.append({"panel": panel, "arm": a, "x": k / T, "y": gm(y), "yerr": bars(y)})
    return out


def plot(name, spec):
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s27_{name}", "sharey": False, "legend_spare": True, "ncols": 2,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left", **spec}
    p = os.path.join(DATA, f"s27_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(A24.ROOT, "tools", "plot.py"), p], check=True)


def same_y(rec, P, groups):
    for g in groups:
        v = [z for r in rec if r["panel"] in g for z in (r["y"] - r["yerr"][0], r["y"] + r["yerr"][1])]
        for i in g:
            P[i]["ylim"] = [min(v) / 1.6, max(v) * 2.5]


def fig_traj(cols, m40):
    for name, (y, f) in zip(("traj", "lastblock"), QUANT):
        cols = ({**cols[0], **m40}, cols[1])
        rec = [p for i, d in enumerate(cols) for p in points(d, i, f, lambda k: k >= K0)]
        P = [{"label": l, "loc": "upper right", "ylabel": y, "yscale": "log", "xlabel": "$k/T$"} for l in PANEL]
        same_y(rec, P, ((0, 1),))
        plot(name, {"arms": legend(cols, BOTH), "records": rec, "xscale": "linear", "ncols": 3, "panels": P})


def fig_start(d):
    rec = [p for i, (_, f) in enumerate(QUANT) for p in points(d, i, f, lambda k: 0 < k <= K0)]
    plot("start", {"arms": legend([d], ROW), "records": rec, "xscale": "log", "ncols": 3,
                   "panels": [{"label": "", "ylabel": y, "yscale": "log", "xlabel": "$k/T$"} for y, _ in QUANT]})


def fig_ratios(new, old):
    lab = {"a": ("scratch, parent's over\nscratch, own, lr $\\times7.65$", "blue", "o"), "b": ("scratch, parent's, lr $/7.65$\nover scratch, own", "green", "D"),
           "c": ("fine-tuned, lr $/4.55$\nover scratch, own", "sky", "v")}
    arms = {p: {"label": l, "color": c, "marker": m, "ms": 5, "line": ""} for p, (l, c, m) in lab.items()}
    arms["q0"] = {"label": "unchanged runs", "color": "grey", "marker": "_", "ms": 14, "line": ""}
    rec = []
    for i, rd in enumerate(("mid", "end")):
        for x, p in enumerate(lab):
            for dx, P in ((0, old), (4, new)):
                r = P[p][rd]
                if "q" in r:
                    rec += [{"panel": i, "arm": p, "x": x + dx, "y": r["q"], "yerr": [r["q"] - r["q"] / r["b"], r["q"] * r["b"] - r["q"]]},
                            {"panel": i, "arm": "q0", "x": x + dx, "y": r["q0"]}]
    hi = max(r["y"] + r.get("yerr", [0, 0])[1] for r in rec)
    plot("ratios", {"arms": arms, "records": rec, "xscale": "linear", "ncols": 3,
                    "panels": [{"label": l, "ylabel": r"$E_{\rm parent's}/E_{\rm own}$", "yscale": "log", "xlabel": "step $k$ at which the lr changes", "xticks": [1, 5],
                                "xticklabels": ["23320", "3540"], "hlines": [1], "ylim": [0.5, 2.5 * hi]} for l in ("during the decay", "last step")]})


def fig_groups(cols):
    g = ["embedding_frames", *(f"block{i}" for i in range(8)), "head"]
    rec, P = [], []
    for i, d in enumerate(cols):
        P.append({"label": PANEL[i], "ylabel": r"$\Delta_g(T,0)$", "yscale": "log", "xlabel": "$g$: embedding (e), block, head (h)",
                  "xticks": list(range(len(g))), "xticklabels": ["e", *map(str, range(8)), "h"]})
        for a, v in d.items():
            for x, n in enumerate(g):
                y = [q[T]["dist_rel"][n] for q in v.values()]
                rec.append({"panel": i, "arm": a, "x": x, "y": gm(y), "yerr": bars(y)})
    same_y(rec, P, ((0, 1),))
    plot("groups", {"arms": legend(cols, BOTH), "records": rec, "xscale": "linear", "ncols": 3, "panels": P})


FINAL = [(r"from scratch, target's own $\mu$, $\sigma$", [("S", "unchanged"), ("S_up3540", "every lr $\\times7.65$ from step 3540"), ("S_down3540", "every lr $/7.65$ from step 3540")]),
         (r"from scratch, parent's $\mu$, $\sigma$", [("SPatS", "unchanged"), ("SPatS_head0", "output row's lr $/37.5$ from step 0"), ("SPatS_down3540", "every lr $/7.65$ from step 3540")]),
         (r"fine-tuned, parent's $\mu$, $\sigma$, fitted head", [("LP", "unchanged"), ("LP_head0", "output row's lr $/37.5$ from step 0"), ("LP_down3540", "every lr $/4.55$ from step 3540")])]


def fig_final(tr, un):
    """all unchanged runs unbroken, seeds 42-47"""
    import readout as RO
    import s22b_fig as F
    test, d = {}, {}
    for st in ("s21", "s27"):
        for t, x in RO.load(st)[1].items():
            test[t.split("|")[-2].rsplit("_t", 1)[0], int(t.rsplit("|s", 1)[1])] = RO.measures(x["r"].astype(float))
    for a in (a for _, rows in FINAL for a, _ in rows):
        v = un[a] if a in un else tr[a]
        d[a] = {"val": [x[T]["val"]["med_r"] for x in v.values()], "val_mse": [x[T]["val"]["mse"] for x in v.values()],
                "test": [test[a, s]["med_r"] for s in v], "test_mse": [test[a, s]["mse"] for s in v]}
        assert len(d[a]["val"]) == (3 if a in A else 6), a
    F.draw(d, ("test", "val"), "final", r"med $|\ln[(V/B)_{\rm pred}/(V/B)_{\rm true}]|$", [1e-6, 2e-3], FINAL, "s27", 2.4)
    F.draw(d, ("test_mse", "val_mse"), "final_mse", r"MSE$(\ln V/B)$", [1e-11, 1e-3], FINAL, "s27", 2.4)


def fig_response(tr, probe, un):
    """the output's change per step over the lr of that step, in units of the peak lr: flat if a step at one lr moves the output as much at every k"""
    late = ("S_up", "SPatS_down", "LP_down")
    d = R.per_lr(tr, probe, un, late, each=True)
    rec, out = [], {}
    for i, arms in enumerate(((*A24.CTL, *A, *M40), (*A24.CTL, *late))):
        for a in arms:
            for k, v in d.get(a, {}).items():
                if i == 0 or k > 23320 or a in A24.CTL:
                    rec.append({"panel": i, "arm": a.replace("3540", ""), "x": k / T, "y": gm(v), "yerr": bars(v)})
    for a in (*A, *late):   # the same change as a ratio to the unchanged run's, the lr's own change not divided out
        out[a] = {str(k): R.r3(gm([x * R.LR(tr, un, a, s, q) / (y * R.LR(tr, un, own(a), s, q)) for x, y, s in zip(v, d[own(a)][k], SEEDS)]))
                  for k, v in d[a].items() for q in [k if k in R.PROBE else k - 1]}
    arms = {a.replace("3540", ""): style(a) for a in (*A24.CTL, *A, *M40)}
    key = {"color": "grey", "marker": None, "key": True}
    P = [{"label": l, "loc": "upper right", "ylabel": r"RMS$(\Delta f)\,\eta_{\max}/\eta(k)$", "yscale": "log", "xlabel": "$k/T$", "xlim": [0.1, 1.02], "vlines": [23320 / T]}
         for l in ("every lr changed at $k=3540$", "every lr changed at $k=23320$")]
    same_y(rec, P, ((0, 1),))
    plot("response", {"arms": {**arms, "down": {**key, "label": "every lr smaller", "line": "--"}, "m40": {**key, "label": "every lr $/40.3$ (left)", "line": "-."}, "up": {**key, "label": "every lr larger", "line": ":"}},
                      "records": rec, "xscale": "linear", "ncols": 3, "panels": P})
    return out


def fig_weights(cols):
    """along the training, for the runs changed and unchanged: the distance from the start of the output layer and of the eight blocks, and the last block's CKA with the start"""
    Q = ((r"$\Delta_{\rm head}(k,0)$", lambda x: x["dist_rel"]["head"], "log"), (r"$\Delta_{\rm blocks}(k,0)$", lambda x: gm([x["dist_rel"][f"block{b}"] for b in range(8)]), "log"),
         (r"$\mathrm{CKA}_{\rm last\ block}(k,0)$", lambda x: x["cka"]["b7"], "linear"))
    rec, P, out = [], [], {}
    for r, (y, f, sc) in enumerate(Q):
        for c, d in zip(("all_lr", "row"), cols):
            for a, v in d.items():
                out.setdefault(c, {}).setdefault(a, {})[("head", "blocks", "cka7")[r]] = {str(k): R.r3(gm([f(x[k]) for x in v.values()])) for k in (K0, 23320, T)}
                if r == 1 and c == "row" and a in B:
                    out.setdefault("blocks_over_unchanged", {})[a] = {str(k): dict(zip(("ratio", "band"), map(R.r3, R.paired([f(x[k]) for x in v.values()], [f(x[k]) for x in d[own(a)].values()])))) for k in (K0, T)}
        for i, d in enumerate(cols):
            rec += points(d, 2 * r + i, f, lambda k: 4 < k <= 23320 or k == T)   # after 23320 the last step alone: the bars there lie on each other
            P.append({"label": PANEL[i] if r == 0 else "", "loc": "lower right", "ylabel": y, "yscale": sc, "xlabel": "$k/T$"})
    same_y(rec, P, ((0, 1), (2, 3)))
    for i in (4, 5):
        P[i]["ylim"] = [0, 1.05]
    plot("weights", {"arms": legend(cols, BOTH), "records": rec, "xscale": "log", "ncols": 2, "panels": P, "process_loc": "upper left"})
    return out


def fig_swap(d):
    """the fine-tune's own error, that of its output layer at step k on the blocks of step 4, and that of the layer of step 4 on its blocks at step k; unchanged and with the slowed row"""
    Q = {"own": ("fine-tuned", "sky", "v", lambda x: x["val"]["med_r"]), "body": ("its blocks at step $k$,\noutput layer of step 4", "vermillion", "^", lambda x: x["swap"]["head_k1_body_k"]),
         "head": ("its output layer at step $k$,\nblocks of step 4", "purple", "o", lambda x: x["swap"]["head_k_body_k1"])}
    rec, out = [], {}
    for i, a in enumerate(("LP", "LP_head0")):
        for q, (*_, f) in Q.items():
            pts = [{**r, "arm": q} for r in points({a: d[a]}, i, lambda x: f(x) if "swap" in x else np.nan, lambda k: k > 0)]
            rec += pts
            out.setdefault(a, {})[q] = {f"{r['x'] * T:.0f}": R.r3(r["y"]) for r in pts}
        assert set(out[a]["own"]) == set(out[a]["head"]) == set(out[a]["body"])
        out[a]["head_over_own"] = {k: R.r3(out[a]["head"][k] / v) for k, v in out[a]["own"].items()}
        out[a]["body_over_own"] = {k: R.r3(out[a]["body"][k] / v) for k, v in out[a]["own"].items()}
    P = [{"label": l, "loc": "upper left", "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$", "yscale": "log", "xlabel": "$k/T$", "vlines": [0.1]} for l in ("unchanged", ROW)]
    same_y(rec, P, ((0, 1),))
    plot("swap", {"arms": {q: {"label": l, "color": c, "marker": m, "ms": 3.5, "line": "-"} for q, (l, c, m, _) in Q.items()}, "records": rec, "xscale": "log", "ncols": 3, "panels": P, "process_loc": "lower right"})
    return out


def main():
    tr, probe, un = R.load()
    tr = A24.ended(tr)[0]
    un = {a: {s: x for s, x in v.items() if np.isfinite(x.get(T, {}).get("val", {}).get("med_r") or np.nan)} for a, v in un.items()}
    q = lambda f, x, y: dict(zip(("ratio", "band"), map(R.r3, R.paired([f(un[x][s][T]) for s in R.SIX], [f(un[y][s][T]) for s in R.SIX]))))
    out = {"response": fig_response(tr, probe, un),   # after the data, no label: the last block and the head's distance with the slowed row, at k = T
           "head0": {a: {"last_block": q(R.last, a, own(a)), "dist_head": q(lambda x: x["dist_rel"]["head"], a, own(a))} for a in B}}
    cols = curves(tr, un)
    out["swap"], out["weights"] = fig_swap(cols[1]), fig_weights(cols)
    json.dump(out, open(os.path.join(DATA, "s27_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:
        return print(json.dumps(out))
    fig_final(tr, un)
    fig_traj(cols, {a: tr[a] for a in M40}), fig_start(cols[1]), fig_groups(cols)
    fig_ratios(json.load(open(os.path.join(DATA, "s27_read.json")))["A"]["pairs"], json.load(open(os.path.join(DATA, "s24_read.json")))["pairs"])


if __name__ == "__main__":
    main()
