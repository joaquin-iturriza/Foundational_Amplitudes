"""fg_preproc, sec:fg-pair: two of Joaquin's questions answered from the catalog_v4 F_g / F_R pair's zero-shot reads.

Q1 (2026-12-14, "It's not clear to me why F_R's guess would be close but break on F_g"): the level of T = ln(|M|^2/F)
of a held-out probe, guessed by a linear fit of the trained processes' median T on particle content (fails.py
content_fit), is close for T_R and far for T_g. Each probe's miss med T - T_hat is split as the miss of T_R plus the
misses of the coupling part ln F_P - ln F_g and of the propagator part ln F_R - ln F_P (each fitted the same way,
data/fg_factors.json), and refitted with content x [external gluon] terms (F_g changes form when a gluon is external:
its antenna then takes the lines between quark lines, so a species' effect on ln F_g depends on the gluon).

Q2 (2026-12-08, the supervisor: "now we are basically training only on the interference terms"): per event
T_g = ln(C/I) + (T_g - ln(C/I)), C and I the coherent and incoherent sums over diagrams (interference.py fetch --read:
MadGraph on every row of the read's own pools, data/interf_read_<p>.json), matched by pool row to the zero-shot
predictions (per_event.py, data/per_event.json); Delta = ln(|M|^2_pred/|M|^2_true).

    python analysis/fg_preproc/pair_why.py level      figs/fgpair_level_size, figs/fgpair_level_why; prints numbers
    python analysis/fg_preproc/pair_why.py rest       what the account leaves: the worst three refitted, the loop probes; prints
    python analysis/fg_preproc/pair_why.py interf     figs/fgpair_interf_bins, figs/fgpair_interf_error; prints numbers
    python analysis/fg_preproc/pair_why.py claims     the numbers of docs/results.tex, one JSON line
    python analysis/fg_preproc/pair_why.py selftest
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
sys.path.insert(0, HERE)
import fails as F  # noqa: E402

DRAW = True
DELTA = r"\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})"


def draw(spec):
    if not DRAW:
        return
    p = spec["out"] + ".spec.json"
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), p], check=True)


def ridge(X, y):
    return np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)   # fails.content_fit's ridge


def feat_glu(pdgs):
    """content_features and the same multiplied by [an external gluon]: species effects allowed to differ with gluons"""
    f = F.content_features(pdgs)
    return np.concatenate([f, float(21 in pdgs) * f])


def level_data():
    pair, S, L = F.load()
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    rows = {x["name"]: x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]}
    grp = {n: F.group(x, L[n]["pdgs"]) for n, x in rows.items()}
    tr = [n for n, v in L.items() if "T_g" in v and "train" in v["sets"] and not n.endswith("_loop")]   # content_fit's set
    Y = {"T_R": lambda n: L[n]["T_R"][2], "T_g": lambda n: L[n]["T_g"][2],
         "coup": lambda n: -Fa[n]["coup"][2], "prop": lambda n: -Fa[n]["prop"][2],
         # the propagator part ln F_R - ln F_P split: ln F_R's antenna R where F_P lacks it (no external gluon), and
         # -ln X_P, F_g's propagator sum with unit couplings (fails.py factors' "ant" = -[n_g=0] ln R, "xp" = ln X_P)
         "ant": lambda n: -Fa[n]["ant"][2], "xp": lambda n: -Fa[n]["xp"][2]}
    out = {}
    for fk, feat in (("add", F.content_features), ("glu", feat_glu)):
        X = np.array([feat(L[n]["pdgs"]) for n in tr])
        for k, f in Y.items():
            y = np.array([f(n) for n in tr])
            w = ridge(X, y)
            r = y - X @ w
            g = np.array([21 in L[n]["pdgs"] for n in tr])
            out[(fk, k, "rms")] = {"all": float(np.sqrt(np.mean(r ** 2))), "glu": float(np.sqrt(np.mean(r[g] ** 2))),
                                   "nog": float(np.sqrt(np.mean(r[~g] ** 2))), "n": len(tr), "n_glu": int(g.sum())}
            for n in rows:
                if n in Fa or k in ("T_R", "T_g"):
                    out[(fk, k, n)] = float(f(n) - feat(L[n]["pdgs"]) @ w)
    if (("add", "T_g", "rms")) in out:   # fails.content_fit is the additive fit: the same misses
        w, _, _ = F.content_fit(L, "T_g")
        n0 = F.NAMED[0]
        assert abs(out[("add", "T_g", n0)] - (L[n0]["T_g"][2] - F.content_features(L[n0]["pdgs"]) @ w)) < 1e-9
    off = {n: F.read(pair, rows[n]) for n in rows}
    return rows, grp, out, off


LGROUPS = {0: "held out, no external gluon", 1: "held out, external gluons", 2: "held out, no trained neighbour"}


def gluon_added(rows, L):
    """{held-out process with exactly one external gluon, final, and no trained neighbour: the trained tree process that
    is the same without the gluon}; F_g holds the propagator factors in the second and not in the first. With another
    gluon external, removing one does not change F_g's form: left out."""
    key = lambda q: (tuple(q[:2]), tuple(sorted(q[2:])))
    tr = {}
    for n, v in L.items():
        if "T_g" in v and "train" in v["sets"] and not n.endswith(("_loop", "_nlo")) and "__" not in n:   # __: a variant
            tr.setdefault(key(v["pdgs"]), []).append(n)
    out = {}
    for n, x in rows.items():
        q = L[n]["pdgs"]
        if F.group(x, q) == 2 and q.count(21) == 1 and 21 in q[2:]:
            m = tr.get(key([p for p in q if p != 21]))
            assert m is None or len(m) == 1, (n, m)   # a second model with the same particles would be another process
            if m:
                out[n] = m[0]
    return out


def med_err(v, proc=None, seed=0, n_boot=4000):
    """median and its [below, above] error: the 16-84% range of the medians of bootstrap resamples of the processes; two
    values have no such range, theirs is the two values. proc: the process of each value, when one is read more than
    once (at two energy windows or cuts, or in two sets): its values are drawn together"""
    v = np.asarray(v, float)
    m = float(np.median(v))
    if len(v) < 3:
        return m, [m - float(v.min()), float(v.max()) - m]
    proc = list(range(len(v))) if proc is None else list(proc)
    assert len(proc) == len(v)
    of = {}
    for x, p in zip(v, proc):
        of.setdefault(p, []).append(x)
    of = list(of.values())
    b = [np.median(np.concatenate([of[j] for j in d]))
         for d in np.random.default_rng(seed).integers(0, len(of), (n_boot, len(of)))]
    lo, hi = np.quantile(b, [0.16, 0.84])
    return m, [max(m - float(lo), 0.0), max(float(hi) - m, 0.0)]


def four_groups(grp, gl):
    """[(label with the count, processes)] of the held-out tree processes, the rows of both level figures"""
    out = []
    for g, nb, lab in ((False, True, "no gluon, trained final state"), (True, True, "gluon, trained final state"),
                       (True, False, "gluon, new final state"), (False, False, "no gluon, new final state")):   # the 2 processes last
        ns = [n for n, k in grp.items() if k in LGROUPS and gl[n] == g and (k != 2) == nb]
        out.append((f"{lab} ({len(ns)})", ns))
    return out


def level_size(rows, grp, off, L, gl):
    """figs/fgpair_level_size, for Joaquin 2026-12-23 ("It's not clear at all what's going on here", on the scatter it
    replaces). Left: the median over held-out processes of |med Delta| in four groups, F_R run beside F_g run. Right:
    how far med T moves when a gluon is added to a trained process (gluon_added), true and as the network has it."""
    recs, ticks = [], []
    for i, (lab, ns) in enumerate(four_groups(grp, gl)):
        ticks.append(lab)
        for a, dy in (("R", -0.13), ("g", 0.13)):
            m, e = med_err([abs(off[n][a]["bias"]) for n in ns], [F.process(L[n]["pdgs"]) for n in ns])
            recs.append({"panel": 0, "arm": a, "x": m, "y": i + dy, "xerr": e, "yerr": 0})
    pairs = gluon_added(rows, L)
    assert pairs["v4_uux_ghzzz"] == "v4_uux_hzzz"
    pair, S, _ = F.load()
    base = {x["name"]: F.read(pair, x) for x in S["rows"] if x["axis"] == "val" and x["name"] in pairs.values()}
    d = {"jump": "gluon_added", "n": len(pairs)}
    for i, a in enumerate("Rg"):
        true = {n: L[n][f"T_{a}"][2] - L[m][f"T_{a}"][2] for n, m in pairs.items()}
        net = {n: true[n] + off[n][a]["bias"] - base[m][a]["bias"] for n, m in pairs.items()}   # its own level on both
        for k, v, dx in (("true", true, -0.1), ("net", net, 0.1)):
            m, e = med_err(list(v.values()))
            recs.append({"panel": 1, "arm": f"{k}_{a}", "x": i + dx, "y": m, "yerr": e})
            d[f"{k}_{a}"] = round(m, 2)
        d[f"n_low_{a}"] = sum(net[n] < true[n] for n in pairs)
        print(json.dumps({"jumps": a, **{n: [round(true[n], 2), round(net[n], 2)] for n in pairs}}))
        rest = [n for n in rows if grp[n] == 2 and gl[n] and n not in pairs]
        d[f"pairs_med_abs_{a}"] = round(float(np.median([abs(off[n][a]["bias"]) for n in pairs])), 2)
        d[f"others_med_abs_{a}"] = round(float(np.median([abs(off[n][a]["bias"]) for n in rest])), 2)
        d["n_others"] = len(rest)
    print(json.dumps(d))
    col = {"R": "vermillion", "g": "blue"}   # as fails.py's figures
    draw({"kind": "panels", "out": os.path.join(FIGS, "fgpair_level_size"), "records": recs, "sharey": False, "legend_each": True,
          "arms": {**{a: {"label": f"network trained with $F_{a}$", "color": col[a], "marker": m, "line": ""} for a, m in (("R", "s"), ("g", "o"))},
                   **{f"{k}_{a}": {"label": f"$F_{a}$: {lab}", "color": col[a], "marker": m, "line": "", "open": k == "net"}
                      for a, m in (("R", "s"), ("g", "o")) for k, lab in (("true", "true change"), ("net", "network's answer"))}},
          "panels": [{"label": "", "ylabel": "", "ylim": [3.5, -1.7], "yticks": [0, 1, 2, 3], "yticklabels": ticks,
                      "xlabel": r"$\mathrm{med}_\mathrm{processes}\,|\,\mathrm{med}_\mathrm{events}\ln(|\mathcal{M}|^2_\mathrm{pred}/|\mathcal{M}|^2_\mathrm{true})|$"},
                     {"label": "", "ylabel": "$L_\\mathrm{with\\,gluon}-L_\\mathrm{without}$,\n$L=\\mathrm{med}_\\mathrm{events}\\ln(|\\mathcal{M}|^2/F)$", "xlabel": "$F$",
                      "xticks": [0, 1], "xticklabels": ["$F_R$", "$F_g$"]}],
          "fixed_y": True, "legend": "upper left"})


def level_why(grp, M, L, gl, pairs):
    """figs/fgpair_level_why, two steps of the account as medians with error bars (in place of the scatters
    fgpair_level_gluon and fgpair_level_parts; fgpair_level_fitnet's slopes are printed by level()). Left: the median
    |miss| of the linear fit of med T on particle counts, one set of coefficients for all processes or one with and one
    without an external gluon. Right: the level change of level_size's right panel split into the parts of
    T_g = T_R + [n_g=0] ln R - ln X_P + ln(F_P/F_g), over the same processes."""
    recs, ticks = [], []
    col = {"T_R": ("vermillion", "s"), "T_g": ("blue", "o")}
    dy = {("T_R", "add"): -0.27, ("T_R", "glu"): -0.09, ("T_g", "add"): 0.09, ("T_g", "glu"): 0.27}
    for i, (lab, ns) in enumerate(four_groups(grp, gl)):
        ticks.append(lab)
        d = {"fitmiss": lab.split(" (")[0].replace(", ", "_").replace(" ", "_"), "n": len(ns)}
        for (k, fk), y in dy.items():
            m, e = med_err([abs(M[(fk, k, n)]) for n in ns], [F.process(L[n]["pdgs"]) for n in ns])
            recs.append({"panel": 0, "arm": f"{k}_{fk}", "x": m, "y": i + y, "xerr": e, "yerr": 0})
            d[f"{k}_{fk}"] = round(m, 2)
        print(json.dumps(d))
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    part = {"T_R": lambda n: L[n]["T_R"][2], "ant": lambda n: -Fa[n]["ant"][2], "xp": lambda n: -Fa[n]["xp"][2],
            "coup": lambda n: -Fa[n]["coup"][2], "T_g": lambda n: L[n]["T_g"][2]}
    ch = {k: np.array([f(n) - f(m) for n, m in pairs.items()]) for k, f in part.items()}
    # the parts are medians over events, so their sum is T_g's change only up to the medians not adding
    gap = np.abs(ch["T_R"] + ch["ant"] + ch["xp"] + ch["coup"] - ch["T_g"])
    d = {"changeparts": "gluon_added", "n": len(pairs), "max_gap": round(float(gap.max()), 2)}
    names = {"T_R": "$\\ln(|\\mathcal{M}|^2/F_R)$", "xp": "$+$ propagators", "ant": "$+$ colour antenna",
             "coup": "$+$ couplings", "T_g": "$=\\ln(|\\mathcal{M}|^2/F_g)$"}
    for i, k in enumerate(names):
        m, e = med_err(ch[k])
        recs.append({"panel": 1, "arm": {"T_R": "T_R_add", "T_g": "T_g_add"}.get(k, "part"), "x": m, "y": i, "xerr": e, "yerr": 0})
        d[k] = round(m, 2)
        d[f"n_pos_{k}"] = int((ch[k] > 0).sum())
    print(json.dumps(d))
    draw({"kind": "panels", "out": os.path.join(FIGS, "fgpair_level_why"), "records": recs, "sharey": False,
          "arms": {**{f"{k}_{fk}": {"label": f"$F_{k[-1]}$, {lab}", "color": col[k][0], "marker": col[k][1], "line": "", "open": fk == "glu"}
                      for k, fk in dy for lab in [{"add": "one fit", "glu": "separate fit with gluons"}[fk]]},
                   "part": {"label": None, "color": "black", "marker": "D", "line": ""}},
          "panels": [{"label": "", "ylabel": "", "ylim": [3.5, -3.7], "yticks": [0, 1, 2, 3], "yticklabels": ticks,
                      "xlabel": r"$\mathrm{med}_\mathrm{processes}\,|\hat L-L|$, $L=\mathrm{med}_\mathrm{events}\ln(|\mathcal{M}|^2/F)$"},
                     {"label": "", "ylabel": "", "ylim": [4.5, -0.5], "yticks": [0, 1, 2, 3, 4], "yticklabels": list(names.values()),
                      "xlabel": r"$L_\mathrm{with\,gluon}-L_\mathrm{without}$", "vlines": [0]}],
          "fixed_y": True, "legend": "upper left"})


def level():
    from scipy.stats import spearmanr
    rows, grp, M, off = level_data()
    for fk in ("add", "glu"):
        for k in ("T_R", "T_g", "coup", "prop", "ant", "xp"):
            r = M[(fk, k, "rms")]
            print(json.dumps({"fit": fk, "y": k, "rms": round(r["all"], 2), "rms_glu": round(r["glu"], 2),
                              "rms_nog": round(r["nog"], 2), "n": r["n"], "n_glu": r["n_glu"]}))
    for gi, lab in LGROUPS.items():
        ns = [n for n, g in grp.items() if g == gi]
        d = {"group": gi, "n": len(ns)}
        for fk in ("add", "glu"):
            for k in ("T_R", "T_g"):
                d[f"{fk}_{k}_med_abs"] = round(float(np.median([abs(M[(fk, k, n)]) for n in ns])), 2)
            o = [off[n]["g"]["bias"] for n in ns]
            d[f"{fk}_rho_offg"] = round(float(spearmanr(o, [M[(fk, "T_g", n)] for n in ns]).statistic), 2)
        # the F_g network's level against the count fit's guess T_hat - med T: its slope
        d["add_slope_offg"] = round(float(np.polyfit([-M[("add", "T_g", n)] for n in ns],
                                                     [off[n]["g"]["bias"] for n in ns], 1)[0]), 2)
        d["add_slope_offR"] = round(float(np.polyfit([-M[("add", "T_R", n)] for n in ns],
                                                     [off[n]["R"]["bias"] for n in ns], 1)[0]), 2)
        d["add_rho_offR"] = round(float(spearmanr([-M[("add", "T_R", n)] for n in ns],
                                                  [off[n]["R"]["bias"] for n in ns]).statistic), 2)
        print(json.dumps(d))
    for n in F.NAMED[:3]:
        print(json.dumps({"probe": n, **{f"{fk}_{k}": round(M[(fk, k, n)], 2) for fk in ("add", "glu")
                                          for k in ("T_R", "T_g", "coup", "prop", "ant", "xp")},
                          "low_g": round(-off[n]["g"]["bias"], 2)}))
    L = F.load()[2]
    gl = {n: 21 in L[n]["pdgs"] for n in grp}
    tree = [n for n, g in grp.items() if g in LGROUPS]
    for g in (False, True):   # the network's level miss per arm: median over probes of |med Delta|
        for nb in (True, False):
            ns = [n for n in tree if gl[n] == g and (grp[n] != 2) == nb]
            print(json.dumps({"net": ("glu" if g else "nog") + ("" if nb else "_none"), "n": len(ns),
                              **{f"{a}_med_abs_bias": round(float(np.median([abs(off[n][a]["bias"]) for n in ns])), 3)
                                 for a in "gR"},
                              **{f"n_low_{a}": sum(off[n][a]["bias"] < 0 for n in ns) for a in "gR"},
                              # the signed error largest in size and its process: what the medians do not show
                              **{f"worst_{a}": round(max((off[n][a]["bias"] for n in ns), key=abs), 2) for a in "gR"},
                              **{f"worst_name_{a}": max(ns, key=lambda n: abs(off[n][a]["bias"])) for a in "gR"},
                              "n_g_worse": sum(abs(off[n]["g"]["bias"]) > abs(off[n]["R"]["bias"]) for n in ns)}))
    level_size(rows, grp, off, L, gl)
    level_why(grp, M, L, gl, gluon_added(rows, L))
    for k in ("T_R", "T_g"):   # how far each gluon case moves between the two fits: the split fit also refits the no-gluon terms
        for g in (False, True):
            a = np.array([-M[("add", k, n)] for n in tree if gl[n] == g])
            b = np.array([-M[("glu", k, n)] for n in tree if gl[n] == g])
            print(json.dumps({"move": f"{k}_{'glu' if g else 'nog'}", "n": len(a),
                              "rms_shift": round(float(np.sqrt(np.mean((b - a) ** 2))), 2),
                              "med_abs_add": round(float(np.median(np.abs(a))), 2),
                              "med_abs_glu": round(float(np.median(np.abs(b))), 2)}))
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    for g in (False, True):   # the parts' own size on the fit's trained processes, by gluon case
        tr = [n for n, v in L.items() if "T_g" in v and "train" in v["sets"] and not n.endswith("_loop")
              and (21 in v["pdgs"]) == g]
        print(json.dumps({"partsize": "glu" if g else "nog", "n": len(tr),
                          **{k: round(float(np.median([-Fa[n][k][2] for n in tr])), 2) for k in ("ant", "xp")}}))
    for gi in (1, 2):   # how much of T_g's miss each part carries: median |miss| and the least-squares slope on T_g's
        ns = [n for n, g in grp.items() if g == gi and ("add", "ant", n) in M]
        x = np.array([M[("add", "T_g", n)] for n in ns])
        print(json.dumps({"parts_group": gi, "n": len(ns), **{
            f"{k}_slope": round(float(np.polyfit(x, [M[("add", k, n)] for n in ns], 1)[0]), 2) for k in ("T_R", "ant", "xp", "coup", "prop")}}))


def rest():
    """[3i], what the account leaves. (a) The three worst 2->5 probes refitted with terms the split fit lacks: ln of
    the diagram count (data/fg_diagrams.json; with an external gluon F_g averages over diagrams, without it sums) and
    the squared multiplicity, each alone and times [external gluon]. (b) g g -> Z H and the one-loop probes: their
    med T against the trained loop-induced and one-loop processes' (fg_levels.json), beside the networks' levels."""
    pair, S, L = F.load()
    D = json.load(open(os.path.join(DATA, "fg_diagrams.json")))["processes"]
    tr = [n for n, v in L.items() if "T_g" in v and "train" in v["sets"] and not n.endswith("_loop")]
    lnN = lambda n: math.log(D[n]["n_diag"])
    extra = {"lnN": lambda p, n: [lnN(n), float(21 in p) * lnN(n)],
             "mult2": lambda p, n: [len(p) ** 2, float(21 in p) * len(p) ** 2]}
    for xk, fx in extra.items():
        feat = lambda n: np.concatenate([feat_glu(L[n]["pdgs"]), fx(L[n]["pdgs"], n)])
        X = np.array([feat(n) for n in tr])
        d = {"rest": "fit_" + xk}
        for k in ("T_R", "T_g"):
            w = ridge(X, np.array([L[n][k][2] for n in tr]))
            for n in F.NAMED[:3]:
                d[f"{n}_{k}"] = round(float(L[n][k][2] - feat(n) @ w), 2)
        print(json.dumps(d))
    rows = {x["name"]: x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]}
    # g g -> Z H at 13 TeV: fg_levels predates 6a06a45d1 (its pool's order features), so its levels are the run's own
    # targets after the fix, the median of loopflag.json's t (as pair_read.refixed takes its read)
    lf = json.load(open(os.path.join(DATA, "loopflag.json")))["reads"]
    L = {**L, "hd_gg_zh_loop": {**L["hd_gg_zh_loop"], **{k: [None, None, float(np.median(lf[f"{a}/asis"]["hd_gg_zh_loop"]["t"]))]
                                                          for k, a in (("T_g", "g"), ("T_R", "R"))}}}
    for gi, suf, lab in ((4, "_loop", "loop"), (3, "_nlo", "nlo")):
        ns = [n for n, x in rows.items() if F.group(x, L[n]["pdgs"]) == gi]
        trn = [n for n, v in L.items() if "train" in v["sets"] and n.endswith(suf) and "T_g" in v]
        off = {n: F.read(pair, rows[n]) for n in ns}
        d = {"rest": lab, "n": len(ns), "n_train": len(trn)}
        for k in ("T_g", "T_R"):
            t = [L[n][k][2] for n in trn]
            d[f"train_{k}_q16"], d[f"train_{k}_q84"] = (round(float(np.quantile(t, q)), 2) for q in (0.16, 0.84))
            d[f"{k}_in_range"] = sum(min(t) <= L[n][k][2] <= max(t) for n in ns)
        for a in "gR":
            d[f"{a}_med_abs_bias"] = round(float(np.median([abs(off[n][a]["bias"]) for n in ns])), 2)
        d["n_g_worse"] = sum(abs(off[n]["g"]["bias"]) > abs(off[n]["R"]["bias"]) for n in ns)
        if gi == 4:   # g g -> Z H beside the trained g g -> two colourless bosons through a loop
            gg = [n for n in trn if L[n]["pdgs"][:2] == [21, 21] and len(L[n]["pdgs"]) == 4 and 21 not in L[n]["pdgs"][2:]]
            d["gg2_T_g_min"], d["gg2_T_g_max"] = (round(min(L[n]["T_g"][2] for n in gg), 2),
                                                  round(max(L[n]["T_g"][2] for n in gg), 2))
            d["gg2_n"] = len(gg)
            for n in ns:
                d[f"{n}_T_g"], d[f"{n}_low_g"] = round(L[n]["T_g"][2], 2), round(-off[n]["g"]["bias"], 2)
        print(json.dumps(d))


# ---------------------------------------------------------------- Q2: the interference term
IPROCS = [("v4_uux_wpwm", r"$u\bar u\to W^+W^-$"), ("dc_dux_wpwmwm", r"$d\bar u\to W^+W^-W^-$"),
          ("v4_ddx_aahz", r"$d\bar d\to\gamma\gamma HZ$"), ("dc_udx_wpwpwm", r"$u\bar d\to W^+W^+W^-$"),
          ("v4_ddx_wpwmzz", r"$d\bar d\to W^+W^-ZZ$"), ("dc_uux_zzz", r"$u\bar u\to ZZZ$"),
          ("dc_ddx_zzz", r"$d\bar d\to ZZZ$"), ("dc_ccx_zzz", r"$c\bar c\to ZZZ$"), ("dc_ssx_zzz", r"$s\bar s\to ZZZ$"),
          ("dc_ccx_zhh", r"$c\bar c\to ZHH$"), ("dc_ssx_wpemvex", r"$s\bar s\to W^+e^-\bar\nu_e$")]


def single_flow():
    """[(axis, probe)] of every held-out design-set probe of groups 0-2 with quark or antiquark beams and only
    colourless finals (no quark, top or gluon): one colour flow, so C / I is free of colour factors"""
    _, S, L = F.load()
    col = lambda q: 1 <= abs(q) <= 6 or q == 21
    out = []
    for x in S["rows"]:
        if x["lr"] is None or x["axis"] not in S["design_sets"]:
            continue
        pd = L[x["name"]]["pdgs"]
        if F.group(x, pd) in (0, 1, 2) and all(1 <= abs(q) <= 5 for q in pd[:2]) and not any(col(q) for q in pd[2:]):
            out.append((x["axis"], x["name"]))
    return out


def interf_data():
    pe = json.load(open(os.path.join(DATA, "per_event.json")))["probes"]
    _, S, _ = F.load()
    lr = {x["name"]: x for x in S["rows"] if x["axis"] != "val"}
    out, labels = {}, dict(IPROCS)
    NG = json.load(open(os.path.join(DATA, "interf_ngraphs.json")))   # interference.py ngraphs
    for _, p in single_flow():
        lab = labels.get(p, p)
        f = os.path.join(DATA, f"interf_read_{p}.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        (k,) = [k for k in pe if k.split("/")[1] == p]
        e = pe[k]
        rows = np.array(e["rows"])
        a = {x: np.asarray(d[x], float)[rows] for x in ("lnM2", "lnANS", "lnC", "lnI", "lnFg", "lnFR", "sqrt_shat")}
        lm = np.asarray(e["lnM2"])
        assert np.abs(a["lnM2"] - lm).max() < 2e-3, (p, float(np.abs(a["lnM2"] - lm).max()))   # same events, row by row
        tg = lm - a["lnFg"]
        out[p] = {"label": lab, "Tg": tg, "TR": lm - a["lnFR"], "CI": a["lnC"] - a["lnI"], "rest": tg - (a["lnC"] - a["lnI"]),
                  "dg": np.asarray(e["pred_g"]) - lm, "dR": np.asarray(e["pred_R"]) - lm, "shat": a["sqrt_shat"],
                  "ans_check": float(np.abs(a["lnANS"] - a["lnM2"]).max()), "n_diag": d["n_diag"],
                  "ngraphs": NG[p]["ngraphs"], "gauge": NG[p]["gauge"],
                  "m_g": lr[p]["m_g"], "m_R": lr[p]["m_R"], "lr": lr[p]["lr"]}
        for a in "gR":   # MSE(ln|M|^2) of each run on the same events, beside the median
            out[p]["mse_" + a] = float(np.mean(out[p]["d" + a] ** 2))
    return out


# pair_read's probe threshold PROBE_TH: |log10(m_g/m_R)| beyond the pooled 90% seed-pair quantile
LOSE = json.load(open(os.path.join(DATA, "seed_noise.json")))["pooled_abs_q"]["90"]


sig = lambda v: float((np.quantile(v, .84) - np.quantile(v, .16)) / 2)


def rounded(x):
    """an interf() row as printed: errors to 3 decimals, the field check to 4, the rest to 2; the statistics and figures
    use the unrounded row (u dbar -> W+ W+ W-, spread 2.004, was binned at 2.0)"""
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return {k: rounded(v) if isinstance(v, list) else v if not isinstance(v, float) else
            round(v, 3 if k in ("lr", "m_g", "m_R", "mse_g", "mse_R") else 4 if k == "ans_check" else 2) for k, v in x.items()}


def quintile(v):
    """each event's quintile (0 to 4) of v, here sqrt(s_hat), among these events"""
    q = np.quantile(v, [0, .2, .4, .6, .8, 1])
    return np.clip(np.searchsorted(q, v, side="right") - 1, 0, 4)


def interf():
    from scipy.stats import spearmanr
    D = interf_data()
    order = sorted(D, key=lambda p: -D[p]["lr"])   # F_g's worst first
    per = []
    for p in order:
        d = D[p]
        has = sig(d["CI"]) >= 0.005   # one diagram, or diagrams that never interfere (H tau tau): C = I on every event
        x = {"proc": p, "n": len(d["Tg"]), "n_diag": d["n_diag"], "ngraphs": d["ngraphs"], "ans_check": d["ans_check"],
             "lr": d["lr"], "m_g": d["m_g"], "m_R": d["m_R"],
             "mse_g": d["mse_g"], "mse_R": d["mse_R"],
             "sd_Tg": sig(d["Tg"]), "sd_CI": sig(d["CI"]), "sd_rest": sig(d["rest"]),
             "sd_TR": sig(d["TR"]), "med_CI": float(np.median(d["CI"])),
             "corr_CI_rest": float(np.corrcoef(d["CI"], d["rest"])[0, 1]) if has else None}
        ad = np.abs(d["dg"] - np.median(d["dg"]))
        ci = np.abs(d["CI"] - np.median(d["CI"]))
        x["rho_absdg_absCI"] = float(spearmanr(ad, ci).statistic) if has else None
        x["rho_absdR_absCI"] = float(spearmanr(np.abs(d["dR"] - np.median(d["dR"])), ci).statistic) \
            if has else None
        b = quintile(d["shat"])
        x["region"] = [{"sd_CI": sig(d["CI"][b == i]), "m_g": float(np.median(np.abs(d["dg"][b == i]))),
                        "m_R": float(np.median(np.abs(d["dR"][b == i]))),
                        "mse_g": float(np.mean(d["dg"][b == i] ** 2)),
                        "mse_R": float(np.mean(d["dR"][b == i] ** 2))} for i in range(5)]
        x["rho_region_sdCI_lr"] = float(spearmanr([r["sd_CI"] for r in x["region"]],
                                                        [np.log10(r["m_g"] / r["m_R"]) for r in x["region"]]).statistic) \
            if has else None
        per.append(x)
        print(json.dumps(rounded(x)))
    wi = [x for x in per if x["corr_CI_rest"] is not None]   # the probes with interference
    lrs, sci = [x["lr"] for x in per], [x["sd_CI"] for x in per]
    lmse = [np.log10(x["mse_g"] / x["mse_R"]) for x in per]
    lose = [x for x in per if x["lr"] > LOSE]
    # one point per process: a decorated probe (__E20, __c30) is its base at another energy window or cut; keep the
    # undecorated probe, else the first decorated one by name
    und = list({x["proc"].split("__")[0]: x for x in sorted(per, key=lambda x: x["proc"], reverse=True)}.values())
    print(json.dumps({"procs": len(per), "rho_lr_sdCI": round(float(spearmanr(lrs, sci).statistic), 2),
                      "procs_distinct": len(und),
                      "rho_lr_sdCI_distinct": round(float(spearmanr([x["lr"] for x in und], [x["sd_CI"] for x in und]).statistic), 2),
                      "rho_lmse_sdCI_distinct": round(float(spearmanr([np.log10(x["mse_g"] / x["mse_R"]) for x in und],
                                                                         [x["sd_CI"] for x in und]).statistic), 2),
                      "rho_lmse_sdCI": round(float(spearmanr(lmse, sci).statistic), 2),
                      "rho_lr_sdCI_wi": round(float(spearmanr([x["lr"] for x in wi], [x["sd_CI"] for x in wi]).statistic), 2),
                      "n_sdCI_gt_sdTg": sum(x["sd_CI"] > x["sd_Tg"] for x in per),
                      "n_with_interference": len(wi),
                      **{f"med_ratio_{k}": round(float(np.median([x["m_g"] / x["m_R"] for x in per if f(x["sd_CI"])])), 2)
                         for k, f in (("lt1", lambda v: v < 1), ("gt2", lambda v: v > 2))},
                      **{f"n_{k}": sum(f(x["sd_CI"]) for x in per) for k, f in (("lt1", lambda v: v < 1), ("gt2", lambda v: v > 2))},
                      "n_anticorr_05": sum(x["corr_CI_rest"] < -0.5 for x in wi),
                      "n_sdCI_gt_sdTg_wi": sum(x["sd_CI"] > x["sd_Tg"] for x in wi), "n_lose": len(lose), "lose": [x["proc"] for x in lose],
                      "n_win": sum(x["lr"] < -LOSE for x in per),
                      "n_mse_lose": sum(x["mse_g"] > x["mse_R"] for x in per),
                      **{f"{k}_{f.__name__}": round(f(x[k] for x in wi), 2) for k in ("corr_CI_rest", "rho_absdg_absCI", "rho_absdR_absCI")
                         for f in (min, max)},
                      "sd_ratio_CI_Tg_min": round(min(x["sd_CI"] / x["sd_Tg"] for x in wi), 1),
                      "sd_ratio_CI_Tg_max": round(max(x["sd_CI"] / x["sd_Tg"] for x in wi), 1),
                      "sd_CI_med": round(float(np.median([x["sd_CI"] for x in wi])), 2),
                      "sd_CI_rank_lose": sorted(sci, reverse=True).index(max(x["sd_CI"] for x in lose)) + 1 if lose else None,
                      "n_sdCI_gt_lose_min": sum(x["sd_CI"] > min(y["sd_CI"] for y in lose) and x["lr"] <= LOSE for x in per),
                      "ans_check_max": round(max(x["ans_check"] for x in per), 4),
                      "n_ngraphs_eq_ndiag": sum(x["ngraphs"] == x["n_diag"] for x in per),
                      "ngraphs_ne_ndiag": [[x["proc"], x["ngraphs"], x["n_diag"]] for x in per if x["ngraphs"] != x["n_diag"]],
                      "gauges": sorted({D[p]["gauge"] for p in D}, key=str)}))
    # figure B1, medians with error bars over the probes in four ranges of the spread of ln(C/I) (in place of one marker
    # per probe): the spread of T_g beside that of ln(C/I), each run's med|Delta| and MSE, and the runs' error ratio
    s0 = lambda x: x["sd_CI"]
    bins = [("none", [x for x in per if x["corr_CI_rest"] is None]), ("below 1", [x for x in wi if s0(x) < 1]),
            ("1 to 2", [x for x in wi if 1 <= s0(x) <= 2]), ("above 2", [x for x in wi if s0(x) > 2])]
    assert sum(len(b) for _, b in bins) == len(per)
    recs, ib = [], {"interf_bins": [len(b) for _, b in bins]}
    for i, (_, b) in enumerate(bins):
        for panel, arm, dx, f in ((0, "CI", -0.08, s0), (0, "Tg", 0.08, lambda x: x["sd_Tg"]),
                                  (1, "R", -0.08, lambda x: x["m_R"]), (1, "g", 0.08, lambda x: x["m_g"]),
                                  (2, "ratio", 0, lambda x: x["m_g"] / x["m_R"]),
                                  (3, "R", -0.08, lambda x: x["mse_R"]), (3, "g", 0.08, lambda x: x["mse_g"])):
            m, e = med_err([f(x) for x in b], [x["proc"].split("__")[0] for x in b])
            recs.append({"panel": panel, "arm": arm, "x": i + dx, "y": m, "yerr": e})
            ib.setdefault(f"p{panel}_{arm}", []).append(round(m, 3))
    print(json.dumps(ib))
    tick = {"xticks": [0, 1, 2, 3], "xticklabels": [k for k, _ in bins], "label": ""}
    draw({"kind": "panels", "out": os.path.join(FIGS, "fgpair_interf_bins"), "records": recs, "ncols": 2, "sharey": False,
          "legend": "upper left", "legend_each": True, "xlim": [-1, 3.5],
          "xlabel": "$(q_{84}-q_{16})/2$ of $\\ln(C/I)$,\n$C=|\\Sigma_d A_d|^2$, $I=\\Sigma_d|A_d|^2$",
          "panels": [{**tick, "ylabel": "$(q_{84}-q_{16})/2$ of each quantity"},
                     {**tick, "ylabel": r"$\mathrm{med}\,|\Delta|$", "yscale": "log"},
                     {**tick, "ylabel": r"$\mathrm{med}\,|\Delta_{F_g}|\,/\,\mathrm{med}\,|\Delta_{F_R}|$", "yscale": "log", "hlines": [1], "yticks": [0.1, 0.2, 0.5, 1]},
                     {**tick, "ylabel": r"MSE$(\ln|\mathcal{M}|^2)$", "yscale": "log"}],
          "arms": {"CI": {"label": r"interference $\ln(C/I)$", "color": "black", "marker": "D", "line": ""},
                   "Tg": {"label": r"target $\ln(|\mathcal{M}|^2/F_g)$", "color": "C0", "marker": "o", "line": "", "open": True},
                   "R": {"label": "network trained with $F_R$", "color": "C1", "marker": "s", "line": ""},
                   "g": {"label": "network trained with $F_g$", "color": "C0", "marker": "o", "line": ""},
                   "ratio": {"label": "$F_g$ over $F_R$; dotted: equal errors", "color": "black", "marker": "o", "line": ""}}})
    # figure B2: per sqrt(s_hat) quintile, med|Delta| of each run against the spread of
    # ln(C/I) there, with error bars over the events; the three probes where the F_g target loses, then d d~ -> ZZZ for contrast
    show = [x["proc"] for x in lose] + ["dc_ddx_zzz"]
    recs, arms = [], {}
    for a, c, lab in (("g", "C0", r"network trained on $\ln(|\mathcal{M}|^2/F_g)$"), ("R", "C1", r"network trained on $\ln(|\mathcal{M}|^2/F_R)$")):
        arms[a] = {"label": lab, "color": c, "marker": "o" if a == "g" else "s", "line": "-" if a == "g" else "--"}
    for i, p in enumerate(show):
        x = next(r for r in per if r["proc"] == p)
        print(json.dumps({"interf_order": p, "quintiles_by_spread": [int(k) + 1 for k in np.argsort([r["sd_CI"] for r in x["region"]])]}))
        b = quintile(D[p]["shat"])
        for a in "gR":
            for k, r in enumerate(x["region"]):
                # its error bar: the 16-84% range of the median over resampled events of the quintile
                e = med_err(np.abs(D[p][f"d{a}"][b == k]), n_boot=1000)[1] if DRAW else None
                recs.append({"panel": i, "arm": a, "x": r["sd_CI"], "y": r["m_" + a], "yerr": e})
    draw({"kind": "panels", "out": os.path.join(FIGS, "fgpair_interf_error"), "records": recs, "ncols": 2,
          "sharey": False, "arms": arms, "legend": "lower right", "legend_panel": 3, "panel_loc": "upper left",
          "panels": [{"label": D[p]["label"] + ("" if p == "dc_ddx_zzz" else r", $F_g$ worse")} for p in show],
          "xlabel": r"$(q_{84}-q_{16})/2$ of $\ln(|\Sigma_d A_d|^2/\Sigma_d|A_d|^2)$ in the quintile",
          "ylabel": r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_\mathrm{pred}/|\mathcal{M}|^2_\mathrm{true})|$", "yscale": "log"})
    return per


def claims():
    global DRAW
    DRAW = False
    out = {}
    for name, fn in (("level", level), ("rest", rest), ("interf", interf)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        for line in buf.getvalue().splitlines():
            d = json.loads(line)
            if "jump" in d:
                out["jump"] = d
            elif "jumps" in d:
                out.setdefault("jumps", {})[d["jumps"]] = d
            elif "fitmiss" in d:
                out.setdefault("fitmiss", {})[d["fitmiss"]] = d
            elif "changeparts" in d:
                out["changeparts"] = d
            elif "net" in d:
                out.setdefault("net", {})[d["net"]] = d
            elif "partsize" in d:
                out.setdefault("partsize", {})[d["partsize"]] = d
            elif "move" in d:
                out.setdefault("move", {})[d["move"]] = d
            elif "rest" in d:
                out.setdefault("rest", {})[d["rest"]] = d
            elif "fit" in d:
                out.setdefault("rms", {})[f"{d['fit']}_{d['y']}"] = d
            elif "group" in d:
                out.setdefault("lgroup", {})[str(d["group"])] = d
            elif "probe" in d:
                out.setdefault("probe", {})[d["probe"]] = d
            elif "parts_group" in d:
                out.setdefault("parts", {})[str(d["parts_group"])] = d
            elif "interf_order" in d:
                out.setdefault("interf_order", {})[d["interf_order"]] = d
            elif "interf_bins" in d:
                out["interf_bins"] = d
            elif "proc" in d:
                out.setdefault("proc", {})[d["proc"]] = d
            else:
                out["interf"] = d
    print(json.dumps(out))


def selftest():
    f = feat_glu([2, -2, 23, 21])
    assert len(f) == 2 * len(F.content_features([2, -2, 23, 21])) and f[len(f) // 2:].sum() == F.content_features([2, -2, 23, 21]).sum()
    assert feat_glu([2, -2, 23])[len(f) // 2:].sum() == 0
    X = np.c_[np.arange(10.0), np.ones(10)]
    assert np.allclose(ridge(X, 2 * X[:, 0] + 1), [2, 1], atol=0.05)
    assert abs(sig(np.random.default_rng(0).normal(0, 2, 200000)) - 2) < 0.03
    assert med_err([1.0, 3.0]) == (2.0, [1.0, 1.0])
    v = np.arange(20.0)
    assert med_err(v) == med_err(v, range(20)) and med_err(np.repeat(v, 2), [i // 2 for i in range(40)]) == med_err(v)
    assert rounded({"sd_CI": 2.0037, "m_g": 0.12345, "region": [{"sd_CI": 1.005001}], "c": None})["sd_CI"] == 2.0
    gg = lambda q, s: {"pdgs": q, "sets": s, "T_g": 0}   # gluon_added: one final gluon and a trained partner only
    L = {"a": gg([2, -2, 23, 23], ["train"]), "a_loop": gg([2, -2, 23], ["train"]), "a__v": gg([2, -2, 23, 23], ["train"]),
         "h1": gg([2, -2, 23, 21, 23], []), "h2": gg([2, -2, 23, 21, 21, 23], []), "h3": gg([2, 21, 2, 21, 23], []),
         "h4": gg([2, -2, 23, 21], []), "h5": gg([1, -1, 23, 21, 23], []), "h6": gg([2, -2, 21, 23, 23], [])}
    rows = {n: {"name": n, "axis": "zs", "group": "held_in" if n == "h6" else "held_none"} for n in L if n[0] == "h"}
    assert gluon_added(rows, L) == {"h1": "a"}   # two gluons, a gluon beam, a loop or no partner, a trained final state: out
    m, e = med_err(np.random.default_rng(1).normal(0, 1, 2000))
    assert abs(m) < 0.1 and all(0.015 < v < 0.05 for v in e)   # 1.253 / sqrt(2000) = 0.028
    print("selftest ok")


if __name__ == "__main__":
    {"level": level, "rest": rest, "interf": interf, "claims": claims, "selftest": selftest}[sys.argv[1]]()
