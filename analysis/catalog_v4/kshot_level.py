"""What a few labelled events fix on catalog_v4, and where its zero-shot error sits (v3_prep_explore, CPU, no new run).
The catalog_v4 pretraining default, the emission-scale target with dimensionless inputs and Muon at the search's best,
seeds 42 and 43 (scripts/job_catalog_v3_short.sh: v4_dimensionless_muon, v4_dimensionless_muon_seed2; 4264 steps),
read zero-shot at each run's best checkpoint on 2000 validation events per held-out pool (tools/zero_shot_parent.py;
predictions copied home into analysis/catalog_v3/data/short_reads/<run>/<axis>/<probe>.npz), on every catalog_v4
held-out axis (recipes/catalog_v4_heldout_<axis>.yaml). Per probe, from its truth t and prediction q (log|M|^2 up to
the target factor, which cancels in d = q - t; a sign-changing one-loop pool on log max(|M|^2, floor), the sign head's
magnitude, as analysis/catalog_v3/short_reads.py):
  zero     mean d^2, the zero-shot MSE
  level    (mean d)^2, the part one number per process removes; floor = var d, what any such number reaches
  off<K>   K events drawn at random, their mean error subtracted, the MSE on the other events (200 draws, mean)
  shr<K>   that offset pulled toward the other probes' offsets on the same axis (leave-one-probe-out, by precision,
           analysis/catalog_daniel/kshot_context_cmp.shrunk); shr0 is the axis' mean offset alone
The same procedure as Daniel's catalog (analysis/catalog_daniel/kshot_level.py) and as catalog_v3's offsets
(analysis/catalog_v3/kshot_context.py). Per run and axis: medians over probes, the level share (median over probes
of level / zero), the axis' mean offset and its spread over probes, and every expected probe without a read listed.
Also the loop-induced pools' offsets (names ending in _loop), against log((16 pi^2)^2) = 10.1, the factor a squared
one-loop amplitude carries and no tree does (par. What a few labelled events fix, on Daniel's catalog).
    python3 analysis/catalog_v4/kshot_level.py   -> data/kshot_level.json, figs/kshot_level.{png,pdf}
    python3 analysis/catalog_v4/kshot_level.py --paper   -> figs/paper_kshot_level (the draft's Sec. 5, from the JSON)
    python3 analysis/catalog_v4/kshot_level.py --paper-med [--replot]   -> figs/paper_kshot_level_med, data/kshot_curves_med.json:
        the same figure in the median of |ln(pred/true)| = |d| (D714): per probe med |d - offset| over its other events
        (mean over the draws), median over the axis' probes; floor min_c med |d - c|
The last line printed is the JSON of the numbers docs/results.tex quotes.
"""
import glob, json, os, sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_daniel"))
import pool_physics  # noqa: E402
from kshot_context_cmp import shrunk  # noqa: E402

SR = os.path.join(ROOT, "analysis", "catalog_v3", "data", "short_reads")
RUNS = ("v4_dimensionless_muon", "v4_dimensionless_muon_seed2")
AXES = ("H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c")
KS = (1, 4, 16)
NDRAW = 200
LOOP_FACTOR = float(np.log((16 * np.pi ** 2) ** 2))


def load(run, axis):
    exp = [e["name"] for e in yaml.safe_load(open(os.path.join(ROOT, "recipes", f"catalog_v4_heldout_{axis}.yaml")))["processes"]]
    d, phys = {}, {"unchecked": 0, "allowed": 0}
    for n in exp:
        f = os.path.join(SR, run, axis, n + ".npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        st, _ = pool_physics.require_npz(z, f)
        if st in phys:
            phys[st] += 1
        if "q" not in z.files or len(z["q"]) != len(z["t"]) or not len(z["t"]):
            continue
        d[n] = z["q"].astype(float) - z["t"].astype(float)
    return exp, d, phys


def per_probe(d, rng):
    offs = {p: float(v.mean()) for p, v in d.items()}
    out = {}
    for p, v in d.items():
        oth = np.array([x for q, x in offs.items() if q != p])
        r = {"zero": float(np.mean(v ** 2)), "level": offs[p] ** 2, "floor": float(v.var()), "offset": offs[p],
             "shr0": shrunk(v, oth, np.array([], dtype=int))}
        for K in KS:
            picks = [rng.choice(len(v), K, replace=False) for _ in range(NDRAW)]
            r[f"off{K}"] = float(np.mean([np.mean((np.delete(v, pk) - v[pk].mean()) ** 2) for pk in picks]))
            r[f"shr{K}"] = float(np.mean([shrunk(v, oth, pk) for pk in picks]))
        out[p] = r
    return out


def summary(rows):
    keys = ("zero", "level", "floor", "shr0") + tuple(f"{m}{K}" for m in ("off", "shr") for K in KS)
    s = {k: float(np.median([r[k] for r in rows.values()])) for k in keys}
    s["level_share"] = float(np.median([r["level"] / r["zero"] for r in rows.values()]))
    o = np.array([r["offset"] for r in rows.values()])
    s.update({"offset_mean": float(o.mean()), "offset_sd": float(o.std()), "n": len(rows),
              "shr16_below_off16": float(np.mean([r["shr16"] < r["off16"] for r in rows.values()]))})
    return s


def main():
    rng = np.random.default_rng(0)
    res, flat = {}, {}
    for run in RUNS:
        for ax in AXES:
            exp, d, phys = load(run, ax)
            rows = per_probe(d, rng)
            s = summary(rows) if rows else {"n": 0}
            s.update({"n_expected": len(exp), "missing": sorted(set(exp) - set(rows)), "physics": phys,
                      "loop_induced": {p: round(r["offset"], 3) for p, r in rows.items() if p.endswith("_loop") or "_loop_" in p}})
            res.setdefault(run, {})[ax] = {**s, "probes": rows}
            print(f"{run:30s} {ax:5s} {s['n']:3d}/{len(exp):3d} zero {s.get('zero', 0):.3g} level {s.get('level', 0):.3g} "
                  f"share {s.get('level_share', 0):.2f} floor {s.get('floor', 0):.3g} | off1 {s.get('off1', 0):.3g} "
                  f"off16 {s.get('off16', 0):.3g} shr0 {s.get('shr0', 0):.3g} shr1 {s.get('shr1', 0):.3g} "
                  f"shr16 {s.get('shr16', 0):.3g} | mean offset {s.get('offset_mean', 0):+.2f} sd {s.get('offset_sd', 0):.2f}"
                  + (f" | missing {len(s['missing'])}" if s["missing"] else "") + (f" | loop-induced {s['loop_induced']}" if s["loop_induced"] else ""))
            for k in ("n", "zero", "level", "level_share", "floor", "off1", "off16", "shr0", "shr1", "shr16",
                      "offset_mean", "offset_sd"):
                if k in s:
                    flat[f"{run}.{ax}.{k}"] = round(s[k], 3) if k != "n" else s[k]
            for p, o in s["loop_induced"].items():
                flat[f"{run}.{ax}.loop_offset.{p}"] = o
    flat["loop_factor"] = round(LOOP_FACTOR, 2)
    json.dump({"summary": {r: {a: {k: v for k, v in res[r][a].items() if k != "probes"} for a in AXES} for r in RUNS},
               "probes": {r: {a: res[r][a]["probes"] for a in AXES} for r in RUNS}},
              open(os.path.join(HERE, "data", "kshot_level.json"), "w"), indent=1)
    plot(res)
    print(json.dumps(flat))


def plot(res):
    import plot_style as ps
    fig, ax = ps.figure()
    x = np.arange(len(AXES))
    for run, mk, off in zip(RUNS, ("o", "s"), (-0.12, 0.12)):
        s = [res[run][a] for a in AXES]
        lab = run.endswith("seed2")
        ax.scatter(x + off, [r["zero"] for r in s], marker=mk, color=ps.C.blue, label=None if lab else "zero-shot")
        ax.scatter(x + off, [r["shr1"] for r in s], marker=mk, color=ps.C.green, label=None if lab else "shrunk offset, $K=1$")
        ax.scatter(x + off, [r["off16"] for r in s], marker=mk, color=ps.C.vermillion, label=None if lab else "offset, $K=16$")
        ax.scatter(x + off, [r["floor"] for r in s], marker=mk, facecolors="none", edgecolors=ps.C.grey,
                   label=None if lab else "floor")
    names = {"H1": "new comb.", "H2": r"$2\to4$", "H2p5": r"$2\to5$", "H3": "top", "H5": "one loop",
             "H6": r"$\alpha_s{=}0.13$", "H7E": "6-20 TeV", "H7c": r"$p_T{\geq}30$"}
    ax.set_xticks(x); ax.set_xticklabels([names[a] for a in AXES], rotation=35, ha="right")
    ax.set_yscale("log"); ax.set_ylabel(r"median MSE$(\log|\mathcal{M}|^2)$")
    ps.legend(ax, "upper left")
    ps.make_room(ax)
    ps.save(fig, os.path.join(HERE, "figs", "kshot_level"))


KCURVE = (0, 1, 2, 4, 8, 16, 32, 64)


def med_floor(v):
    """min over offsets c of med |v - c|: c at the midpoint of the shortest window of h sorted points, h = n//2 and
    n//2 + 1 (numpy's median of an even count averages those two order statistics; the lower of the two candidate sets
    is kept, exact for odd n)"""
    s = np.sort(v)
    c = np.concatenate([(s[h - 1:] + s[:len(s) - h + 1]) / 2 for h in (len(s) // 2, len(s) // 2 + 1)])
    return float(min(np.median(np.abs(v[None, :] - cc[:, None]), axis=1).min() for cc in np.array_split(c, 8)))


def curves(med=False):
    """The 2026-10-27 talk's form (talks/progress_oct2026b, slide 'A few events of the process remove the level',
    from analysis/catalog_daniel/kshot_level.py) on catalog_v4: per held-out axis, the median over its probes of the
    MSE after one offset per process fitted on K events (K = 0 the zero-shot read), and the median floor var d."""
    rng = np.random.default_rng(0)
    out = {}
    for run in RUNS:
        for ax in AXES:
            _, d, _ = load(run, ax)
            rows = {K: [] for K in KCURVE}
            err = (lambda x: np.median(np.abs(x))) if med else (lambda x: np.mean(x ** 2))
            for v in d.values():
                rows[0].append(float(err(v)))
                for K in KCURVE[1:]:
                    m = []
                    for _ in range(NDRAW):
                        i = rng.permutation(len(v))
                        m.append(err(v[i[K:]] - v[i[:K]].mean()))
                    rows[K].append(float(np.mean(m)))
            out.setdefault(run, {})[ax] = {"n": len(d), "offset": [float(np.median(rows[K])) for K in KCURVE],
                                           "floor": float(np.median([med_floor(v) if med else v.var() for v in d.values()]))}
            r = out[run][ax]
            print(f"{run:30s} {ax:5s} n {r['n']:3d} floor {r['floor']:.3g} | "
                  + " ".join(f"K{K}:{x:.3g}" for K, x in zip(KCURVE, r["offset"])))
    json.dump({"K": KCURVE, "runs": out}, open(os.path.join(HERE, "data", "kshot_curves_med.json" if med else "kshot_curves.json"), "w"), indent=1)
    return out


NAMES = {"H1": "new combinations", "H2": r"$2\to4$ families", "H2p5": r"$2\to5$", "H3": "physical top",
         "H5": "one loop", "H6": r"$\alpha_s(M_Z)=0.13$", "H7E": r"$6$ to $20$ TeV", "H7c": r"$p_T>30$ GeV"}


def paper(med=False):
    """The paper draft's version (Sec. 5, D591): the talk's figure redrawn on catalog_v4's pretraining default (first
    seed; the second printed), the eight axes in two panels of four, ordered by the zero-shot error, each panel with its
    own legend; dashed: each axis' floor. med: in the median of |ln(pred/true)| (D714), y ticks from the data."""
    import plot_style as ps
    J = os.path.join(HERE, "data", "kshot_curves_med.json")
    # --replot: the committed med curves, not recomputed (~10 min)
    R = (json.load(open(J))["runs"] if med and "--replot" in sys.argv else curves(med))[RUNS[0]]
    # med: the MSE figure's panels, order and colours (from its JSON), so the two versions read side by side
    O = json.load(open(os.path.join(HERE, "data", "kshot_curves.json")))["runs"][RUNS[0]] if med else R
    order = sorted(AXES, key=lambda a: -O[a]["offset"][0])
    # each axis keeps the MSE figure's colour, so the two versions read side by side
    col = dict(zip(order, (ps.C.blue, ps.C.vermillion, ps.C.green, ps.C.purple) * 2))
    if med:   # the split and the order ranked by this figure's own zero-shot median (cold read 2026-12-14)
        order = sorted(AXES, key=lambda a: -R[a]["offset"][0])
    x = np.array(KCURVE) + 1
    fig, axs = ps.figure(ncols=2)
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    for ax, axes, yt in zip(axs, (order[:4], order[4:]), ((0.4, 0.6, 1.0), (0.03, 0.1, 0.3))):
        for i, a in enumerate(axes):
            c = col[a]
            ax.plot(x, R[a]["offset"], "-o", color=c, label=NAMES[a])
            # med: dashes offset per axis, so equal floors (physical top and 2->5, 0.43) interleave, neither hidden
            ax.axhline(R[a]["floor"], color=c, ls=(2.5 * i, (5, 5)) if med else "--")
        if med:   # the floor swatch in the floors' own colours (cold read 2026-12-14: a grey swatch for coloured lines)
            fl = tuple(Line2D([], [], color=col[a], ls="--") for a in axes)
            ax.plot([], [])   # keeps the colour cycle untouched
            ax._ps_floor_handle = fl
        else:
            ax.plot([], [], "--", color=ps.C.grey, label="floor: best offset per process")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(x, [str(k) if k in (0, 1, 4, 16, 64) else "" for k in KCURVE])
        ax.set_xticks([], minor=True)
        if med:   # dashed floors do not autoscale: the axis reaches the lowest one
            ax.set_ylim(min(0.95 * min(R[a]["floor"] for a in axes), ax.get_ylim()[0]), ax.get_ylim()[1])
        if not med:
            ax.set_yticks(yt, [f"{v:g}" for v in yt]); ax.set_yticks([], minor=True)   # plain numbers, not 6x10^-1
        ax.set_xlabel(r"$K$" if med else r"$K$, events of the process")   # med: the axis its symbol, defined in the caption
        ax.set_ylabel(r"$\mathrm{med}_{\rm proc}\,\mathrm{med}\,|\log r-\langle\log r\rangle_K|$" if med   # r = |M|^2_pred/|M|^2_true, in the caption
                      else r"median MSE$(\log|\mathcal{M}|^2)$")
    ps.layout(fig); ps.apply_headroom(fig)
    for ax in axs:
        if med:
            h, l = ax.get_legend_handles_labels()
            ps.legend_free(ax, handles=h + [ax._ps_floor_handle], labels=l + [r"$\min_c\,\mathrm{med}\,|\log r-c|$"],
                           handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, fontsize=ps.LEGEND_MIN_PT,
                           labelspacing=0.5)   # the subscript c of min_c clear of the next line (D941 cold read)
            ps.make_room(ax)   # the frame final before its ticks (save's make_room then has nothing to do)
            # plain-number ticks d x 10^k inside the frame, from the one just under the lowest data point (no tick in the legend's band)
            # (cold read 2026-12-14: 0.4, 0.5, 0.7 called even in log; no tick near 0.06); past five, only d = 1, 2, 3, 5
            lo, hi = ax.get_ylim()
            c = [d * 10.0 ** k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                 for d in range(1, 10) if lo <= d * 10.0 ** k <= hi]
            dmin = min(min(R[a]["floor"] for a in axes), min(min(R[a]["offset"]) for a in axes))
            b = max([v for v in c if v <= dmin * 1.0001] or c[:1])   # the tick at the bottom of the data, not of the frame
            yt = c if len(c) <= 5 else sorted({b} | {v for v in c if v > b and round(v / 10 ** np.floor(np.log10(v))) in (1, 2, 3, 5)})
            ax.set_yticks(yt, [f"{v:.2g}" for v in yt]); ax.set_yticks([], minor=True)
        else:
            ps.legend_free(ax, fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(HERE, "figs", "paper_kshot_level_med" if med else "paper_kshot_level"))


if __name__ == "__main__":
    paper(med=True) if "--paper-med" in sys.argv else (paper() if "--paper" in sys.argv else main())
