"""sec:kit-final's per-bin figures at the seed medians (kit_benchmark step 34d).

    python3 analysis/kit_benchmark/seed_figs.py

Each figure keeps the axes of its one-seed version's reviewed spec and takes new records and the arm styles of STYLE: per bin the
median over an arm's seeds, its error bar from the lowest to the highest seed. Arms with one run (V/B; the bulk-only
continuations, kept at seed 42 by the design) keep their one point per bin. The t t~ factor network with hard points is
the median of seeds 43 and 44; its seed 42, which blew up (step 34a), is an arm of its own. Specs and figures under
figs/rerun_final/seeds/."""
import json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seed_bars import D, RF, ROOT, TT, UUG, UUGG, load  # noqa: E402

F = "analysis/kit_benchmark/figs/rerun_final/"
S34, Z = RF + "kit_zoom_seeds34.json", "kit_zoom.json"
VAR = {"coll_y": "y", "soft_x": "x", "coll_qg_y": "yqg", "coll_gg_y": "ygg", "threshold_beta": "beta", "sudakov_sqrts": "sqrts"}
A = {"a0": [(S34, "slimR_A")], "a2": [(S34, "factor_A")], "a6": [(Z, "MLP log")]}
B = {"a0": [(S34, "slimR_B")], "a2": [(S34, "factor_B")], "a4": [(Z, "MLP log")]}
LA = {"a0": [(S34, "VBU_A")], "a2": [(S34, "factor_A")], "a3": [(Z, "MLP thr")]}
# a source is (collection, its arm key[, its runs by position: all three when absent])
LB = {"a0": [(S34, "VBU_B")], "a4": [(S34, "factor_B", (1, 2))], "a6": [(Z, "MLP thr")], "a7": [(S34, "factor_B", (0,))]}
ADDED = {"a7"}   # arms the one-seed figure does not have
FT = {"a0": [(RF + "kit_zoom_final_ft_qqg.json", "ft_heldout_final"), (S34, "slim_ft")], "a2": [(S34, "slimR_A")]}
FTT = {"a0": [(S34, "VBU_ft")], "a4": [(S34, "VBU_A")]}
FIGS = [("all/finalA_all", UUG, "coll_y", A), ("all/finalA_all", UUG, "soft_x", A), ("all/finalA_all", UUGG, "coll_qg_y", A),
        ("all/finalA_all", UUGG, "soft_x", A), ("all/finalA_all", UUGG, "coll_gg_y", A),
        ("protB/finalB", UUG, "soft_x", B), ("protB/finalB", UUGG, "coll_qg_y", B), ("protB/finalB", UUGG, "soft_x", B),
        ("protB/finalB", UUG, "coll_y", B), ("protB/finalB", UUGG, "coll_gg_y", B),
        ("tt_loopr/finaltt_loopr", TT, "threshold_beta", LA), ("tt_loopr/finaltt_loopr", TT, "sudakov_sqrts", LA),
        ("tt_loopr_B/finaltt_looprB", TT, "threshold_beta", LB), ("tt_loopr_B/finaltt_looprB", TT, "sudakov_sqrts", LB),
        ("ft_qqg/finalft_qqg", UUG, "coll_y", FT), ("ft_qqg/finalft_qqg", UUG, "soft_x", FT),
        ("ft_tt_vbsu/finalft_tt_vbsu", TT, "threshold_beta", FTT), ("ft_tt_vbsu/finalft_tt_vbsu", TT, "sudakov_sqrts", FTT)]


# one colour and marker per network in every figure; the training is the line: solid and filled +hard, dashed and open
# bulk only (cold read 2026-12-23: colours followed neither the network nor the training)
FINAL, VBU, VB = {"color": "vermillion", "marker": "s"}, {"color": "vermillion", "marker": "P"}, {"color": "blue", "marker": "o"}
FACTOR, MLP = {"color": "orange", "marker": "D"}, {"color": "grey", "marker": "v"}
BULK = {"line": "--", "open": True}
KEYS = {"k_hard": {"label": "+hard", "color": "black", "marker": None, "key": True},
        "k_bulk": {"label": "bulk only", "color": "black", "marker": None, "line": "--", "key": True}}


def key(label, st):
    return {**st, "label": label, "line": "", "key": True}


FACTOR_L, MLP_L = "LLoCa + Maitre factor", "MLP, log invariants"
MLP_TT = r"MLP, $+\log(s-4m_t^2)$"   # the t t~ MLP also takes the distance to threshold (tools/kit_mlp_ladder.py)
STYLE = {"finalA_all": {"a0": {**FINAL, "label": "slim $R$"}, "a2": {**FACTOR, "label": FACTOR_L}, "a6": {**MLP, "label": MLP_L}},
         "finaltt_loopr": {"a0": {**VBU, "label": "slim $V/B-U$"}, "a1": {**VB, "label": "slim $V/B$"},
                           "a2": {**FACTOR, "label": FACTOR_L}, "a3": {**MLP, "label": MLP_TT}},
         "finalB": {"k0": key("slim $R$", FINAL), "k1": key(FACTOR_L, FACTOR), "k2": key(MLP_L, {**MLP, "open": True}), **KEYS,
                    "a0": FINAL, "a1": {**FINAL, **BULK}, "a2": FACTOR, "a3": {**FACTOR, **BULK}, "a4": {**MLP, **BULK}},
         "finaltt_looprB": {"k0": key("slim $V/B-U$", VBU), "k1": key("slim $V/B$", VB), "k2": key(FACTOR_L, FACTOR),
                            "k3": key(MLP_TT, {**MLP, "open": True}), "a7": {"color": "orange", "marker": "X", "line": ":", "label": "+hard, blown-up seed"}, **KEYS, "a0": VBU, "a1": {**VBU, **BULK}, "a2": VB, "a3": {**VB, **BULK},
                            "a4": FACTOR, "a5": {**FACTOR, **BULK}, "a6": {**MLP, **BULK}},
         "finalft_qqg": {"a0": {"color": "green", "marker": "^", "label": "slim $R$, fine-tuned"}, "a2": {**FINAL, "label": "slim $R$, from scratch"}},
         "finalft_tt_vbsu": {"a0": {"color": "green", "marker": "^", "label": "slim $V/B-U$, fine-tuned"},
                             "a4": {**VBU, "label": "slim $V/B-U$, from scratch"}}}


def points(arm, src, p, fam, key="lnmed"):
    """the records of one arm: its family's strata, then the bulk bins of the same variable; key "mse": <ln ratio^2>"""
    u = np.log(10) ** 2 if key == "mse" else 1.0   # kit_zoom keeps the MSE of log10
    out = []
    for block in ("fams", "bulk"):
        xs, ys = [], []
        for f, k, *which in src:
            C = load(f)[p]
            b = C["fams"][fam]["all"] if block == "fams" else C["bulk_bins"][VAR[fam]]
            xs.append(np.asarray(b["x"], float)); rs = b["arms"][k]
            ys += [np.asarray(r[key], float) * u for r in ([rs[i] for i in which[0]] if which else rs)]
        assert all(np.allclose(x, xs[0], rtol=1e-3) for x in xs), (p, fam, src)
        v = np.array(ys, float); m = np.median(v, axis=0)
        assert len(v) == (len(src[0][2]) if len(src[0]) > 2 else 3), (p, fam, src, len(v))
        sx = 1e-3 if fam == "sudakov_sqrts" else 1.0
        out += [{"arm": arm, "x": float(x * sx), "y": float(c), "yerr": [float(c - l), float(h - c)]}
                for x, c, l, h in zip(xs[0], m, v.min(0), v.max(0))]
    return out


def mse_figs():
    """<ln ratio^2> per bin, on the axes, runs and arms of the median figure: the u u~ g g limits with hard points (step 37) and the
    one-loop t t~ fine-tune (step 45)"""
    src = {**B, "a1": [(RF + "kit_zoom_final_B.json", "B_bulk", (0,))], "a3": [(RF + "kit_zoom_maitre_B.json", "B_bulk", (0,))]}
    for stem, p, fam, arms in [("finalB", UUGG, f, src) for f in ("coll_qg_y", "coll_gg_y", "soft_x")] + \
            [("finalft_tt_vbsu", TT, f, FTT) for f in ("threshold_beta", "sudakov_sqrts")]:
        spec = json.load(open(os.path.join(ROOT, f"{F}seeds/{stem}_{p}_{fam}.spec.json")))
        for a, s in arms.items():   # the same runs as the median figure
            y = lambda q: sorted((d["x"], d["y"]) for d in q)
            assert np.allclose(y(d for d in spec["records"] if d["arm"] == a), y(points(a, s, p, fam)), rtol=1e-6), (fam, a)
        assert set(arms) == {a for a, v in spec["arms"].items() if not v.get("key")}, fam
        spec["records"] = [d for a, s in arms.items() for d in points(a, s, p, fam, "mse")]
        q = r"|V|" if p == TT else r"|\mathcal{M}|^2"
        spec.update(ylabel=rf"$\langle\log^2({q}_{{\rm pred}}/{q}_{{\rm true}})\rangle$", out=f"{F}seeds/{stem}_mse_{p}_{fam}")
        spec.pop("ylim", None)
        json.dump(spec, open(os.path.join(ROOT, spec["out"] + ".spec.json"), "w"), indent=1)
        subprocess.run([sys.executable, "tools/plot.py", spec["out"] + ".spec.json"], cwd=ROOT, check=True)


def main():
    os.makedirs(os.path.join(ROOT, F, "seeds"), exist_ok=True)
    for stem, p, fam, arms in FIGS:
        spec = json.load(open(os.path.join(ROOT, f"{F}{stem}_{p}_{fam}.spec.json")))
        assert set(arms) - ADDED <= set(spec["arms"]), (stem, set(spec["arms"]))
        old = {a: sorted(d["x"] for d in spec["records"] if d["arm"] == a) for a in set(arms) - ADDED}
        new = {a: points(a, s, p, fam) for a, s in arms.items()}
        for a in old:   # the same bins as the one-seed figure
            assert np.allclose(old[a], sorted(d["x"] for d in new[a]), rtol=1e-3), (stem, a)
        spec["records"] = [d for d in spec["records"] if d["arm"] not in arms] + [d for v in new.values() for d in v]
        if (stem, p, fam) in (("protB/finalB", UUGG, "soft_x"), ("protB/finalB", UUG, "coll_y"), ("protB/finalB", UUGG, "coll_gg_y")):   # new to the notes: the layout of its reviewed neighbour
            for k in ("legend", "legend_cell", "h_mult", "legend_pt", "fit_top", "fit_pad", "room", "ylim"):
                spec.pop(k, None)
            spec.update(legend="upper left", h_mult=1.5, legend_pt="min", fit_top=True, fit_pad=0.06)
        st = STYLE[os.path.basename(stem)]
        assert {d["arm"] for d in spec["records"]} == {a for a, v in st.items() if not v.get("key")}, stem   # no arm lost
        spec["arms"] = st
        spec["out"] = f"{F}seeds/{os.path.basename(stem)}_{p}_{fam}"
        json.dump(spec, open(os.path.join(ROOT, spec["out"] + ".spec.json"), "w"), indent=1)
        subprocess.run([sys.executable, "tools/plot.py", spec["out"] + ".spec.json"], cwd=ROOT, check=True)
    mse_figs()


if __name__ == "__main__":
    main()
