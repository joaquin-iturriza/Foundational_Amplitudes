"""sec:kit-final's per-bin figures at the seed medians (kit_benchmark step 34d).

    python3 analysis/kit_benchmark/seed_figs.py

Each figure keeps the reviewed spec of its one-seed version (labels, colours, axes) and takes new records: per bin the
median over an arm's seeds, its error bar from the lowest to the highest seed. Arms with one run (V/B; the bulk-only
continuations, kept at seed 42 by the design) keep their one point per bin. Specs and figures under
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
LB = {"a0": [(S34, "VBU_B")], "a4": [(S34, "factor_B")], "a6": [(Z, "MLP thr")]}
FT = {"a0": [(RF + "kit_zoom_final_ft_qqg.json", "ft_heldout_final"), (S34, "slim_ft")], "a2": [(S34, "slimR_A")]}
FTT = {"a0": [(S34, "VBU_ft")], "a4": [(S34, "VBU_A")]}
FIGS = [("all/finalA_all", UUG, "coll_y", A), ("all/finalA_all", UUG, "soft_x", A), ("all/finalA_all", UUGG, "coll_qg_y", A),
        ("all/finalA_all", UUGG, "soft_x", A), ("all/finalA_all", UUGG, "coll_gg_y", A),
        ("protB/finalB", UUG, "soft_x", B), ("protB/finalB", UUGG, "coll_qg_y", B), ("protB/finalB", UUGG, "soft_x", B),
        ("tt_loopr/finaltt_loopr", TT, "threshold_beta", LA), ("tt_loopr/finaltt_loopr", TT, "sudakov_sqrts", LA),
        ("tt_loopr_B/finaltt_looprB", TT, "threshold_beta", LB), ("tt_loopr_B/finaltt_looprB", TT, "sudakov_sqrts", LB),
        ("ft_qqg/finalft_qqg", UUG, "coll_y", FT), ("ft_qqg/finalft_qqg", UUG, "soft_x", FT),
        ("ft_tt_vbsu/finalft_tt_vbsu", TT, "threshold_beta", FTT), ("ft_tt_vbsu/finalft_tt_vbsu", TT, "sudakov_sqrts", FTT)]


def points(arm, src, p, fam):
    """the records of one arm: its family's strata, then the bulk bins of the same variable"""
    out = []
    for block in ("fams", "bulk"):
        xs, ys = [], []
        for f, k in src:
            C = load(f)[p]
            b = C["fams"][fam]["all"] if block == "fams" else C["bulk_bins"][VAR[fam]]
            xs.append(np.asarray(b["x"], float)); ys += [r["lnmed"] for r in b["arms"][k]]
        assert all(np.allclose(x, xs[0], rtol=1e-3) for x in xs), (p, fam, src)
        v = np.array(ys, float); m = np.median(v, axis=0)
        assert len(v) == 3, (p, fam, src, len(v))
        sx = 1e-3 if fam == "sudakov_sqrts" else 1.0
        out += [{"arm": arm, "x": float(x * sx), "y": float(c), "yerr": [float(c - l), float(h - c)]}
                for x, c, l, h in zip(xs[0], m, v.min(0), v.max(0))]
    return out


def main():
    os.makedirs(os.path.join(ROOT, F, "seeds"), exist_ok=True)
    for stem, p, fam, arms in FIGS:
        spec = json.load(open(os.path.join(ROOT, f"{F}{stem}_{p}_{fam}.spec.json")))
        assert set(arms) <= set(spec["arms"]), (stem, set(spec["arms"]))
        old = {a: sorted(d["x"] for d in spec["records"] if d["arm"] == a) for a in arms}
        new = {a: points(a, s, p, fam) for a, s in arms.items()}
        for a in arms:   # the same bins as the one-seed figure
            assert np.allclose(old[a], sorted(d["x"] for d in new[a]), rtol=1e-3), (stem, a)
        spec["records"] = [d for d in spec["records"] if d["arm"] not in arms] + [d for v in new.values() for d in v]
        if (stem, p, fam) == ("protB/finalB", UUGG, "soft_x"):   # new to the notes: the layout of its reviewed neighbour
            for k in ("legend", "legend_cell", "h_mult", "legend_pt", "fit_top", "fit_pad", "room", "ylim"):
                spec.pop(k, None)
            spec.update(legend="upper left", h_mult=1.5, legend_pt="min", fit_top=True, fit_pad=0.06)
        spec["out"] = f"{F}seeds/{os.path.basename(stem)}_{p}_{fam}"
        json.dump(spec, open(os.path.join(ROOT, spec["out"] + ".spec.json"), "w"), indent=1)
        subprocess.run([sys.executable, "tools/plot.py", spec["out"] + ".spec.json"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
