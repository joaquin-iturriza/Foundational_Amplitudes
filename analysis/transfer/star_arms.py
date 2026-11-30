"""Transfer study, the star arms: rung 1 plus one structure each (recipes/transfer_star_<arm>.yaml), fine-tuned with
the grid's protocol on the arm's own probe and on ee -> dd~ (tp3_s<arm>fte). Panels (a)-(f): each arm on its own probe,
against scratch and against rung 1 (the arm without its structure). Panel (g): ee -> dd~, rung 1's own probe, from
every arm, to show what adding a structure costs where rung 1 already does well. Same cells and values as rung_grid.py.
The study's six arms as finally designed (the first resonance and Sudakov arms tested neither structure and were
replaced by the W-pole and electroweak-Sudakov arms, docs/results.tex; they are not drawn). The W-pole and EW-Sudakov
arms run two chosen points per cell (sweep/pick_points.py), and on their own probes rung 1 is read on the same two
points only (r1_chosen.json; the design approved 2026-10-04: arm and rung 1 at the same points), not on its search.
Panel (g), ee -> dd~ from every arm, draws rung 1's full search as its one step-1 curve.
    python analysis/transfer/star_arms.py      -> figs/star_arms (the six arms, 3x2), figs/star_arms2 (ee -> dd~ from every arm, one panel)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import ROOT, S, SUFFIX, YLAB, best, scratch, value, _mse  # noqa: E402
from rung_grid import LAB, curve  # noqa: E402
sys.path.insert(0, ROOT)
import plot_style as ps  # noqa: E402

R1_CHOSEN = json.load(open(os.path.join(ROOT, "analysis", "transfer", "r1_chosen.json")))
CHOSEN_ONLY = {"wpole", "sudakovew"}      # the arms run at two chosen points only


def r1(p, k, arm):
    """Rung 1 on an arm's probe: on the arm's own trial set (the two chosen points) where the arm ran only those."""
    n = f"tp3_r1fte_{p}_d{k}"
    if arm not in CHOSEN_ONLY:
        return best(n)[0]
    tr = [t for t in S.get(n, []) + S.get(n + "_002", [])
          if t.get("val_loss") and t.get("prepd_std") and t["hp"] in R1_CHOSEN.get(n, [])]
    return value(n, min(tr, key=_mse)) if tr else None

# arm -> (its probe, what it adds to rung 1); docs/results.tex sec:ladder-open, the star arms item
ARMS = {"soft": ("ee_ddbarg", "soft/collinear emission"), "isr": ("uubar_Zg", "initial-state collinear"),
        "deadcone": ("ee_ttbarg", "dead cone (massive collinear)"), "threshold": ("ee_ttbar_nlo_thr", r"$t\bar t$ threshold"),
        "wpole": ("udbar_enu", r"$W$ pole"), "sudakovew": ("ee_dd_ew_nlo", "EW Sudakov logarithms")}
# calm colours (Joaquin 2026-11-17: the six arm colours were too distinct, jarring): six shades of one warm scale, clear
# of step 1's blue and scratch's black; each arm also has its own marker and a dashed line
import matplotlib as _mpl  # noqa: E402
ARM_C = dict(zip(ARMS, [_mpl.colormaps["YlOrBr"](v) for v in (0.95, 0.85, 0.75, 0.62, 0.5, 0.38)]))
ARM_M = dict(zip(ARMS, ("s", "^", "v", "D", "P", "X")))

# One file per figure, legends inside (Joaquin 2026-11-17); 'ladder step 1', not rung 1.
FIGDIR = os.path.join(ROOT, "analysis", "transfer", "figs")


def axes_style(ax):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YLAB)


def own_probe(ax, arm):
    p, what = ARMS[arm]
    ax.plot(*curve(lambda k: scratch(p, k, steered=False)[0]), "o-", color="k", label="from scratch")
    ax.plot(*curve(lambda k: r1(p, k, arm)), "o-", color=ps.C.blue, label="ladder step 1")
    ax.plot(*curve(lambda k: best(f"tp3_s{arm}fte_{p}_d{k}")[0]), ARM_M[arm] + "--", color=ARM_C[arm], label=f"step 1 + {what}")
    ps.process_label(ax, LAB[p])
    axes_style(ax)
    ps.legend(ax, "lower left", fontsize=ps.LEGEND_MIN_PT)


# Joaquin 2026-11-17: no legend outside the panels. Seven panels do not fit one figure (3 across runs past the printable
# width, 4 rows past the page height): the six arms on their own probes in a 3x2 (star_arms), ee -> dd~ from every arm
# as one full-width panel with its legend inside (star_arms2)
fig, axs = ps.figure(ncols=2, nrows=3)
for ax, arm in zip(axs.flat, ARMS):
    own_probe(ax, arm)
ps.save(fig, os.path.join(FIGDIR, "star_arms" + SUFFIX))

fig, ax = ps.figure()
p = "ee_ddbar"
ax.plot(*curve(lambda k: scratch(p, k, steered=False)[0]), "o-", color="k", label="from scratch")
# one step-1 curve, unnamed points (Joaquin 2026-11-17: 'I don't really think we need to specify that at all'): step 1's
# own search, the reference of the four searched arms (repo-reviewer 2026-11-17: the two-point curve can only sit higher
# than it, overstating those arms' gain); the W-pole and Sudakov arms ran two points, a question put to Joaquin
ax.plot(*curve(lambda k: best(f"tp3_r1fte_{p}_d{k}")[0]), "o-", color=ps.C.blue, label="ladder step 1")
for arm, (_, what) in ARMS.items():
    ax.plot(*curve(lambda k: best(f"tp3_s{arm}fte_{p}_d{k}")[0]), ARM_M[arm] + "--", color=ARM_C[arm],
            label=f"step 1 + {what}")
ps.process_label(ax, LAB[p])
axes_style(ax)
# the curves fall from upper left to lower right: the 8 entries split between the two free corners, as the scatters'
# (Joaquin 2026-11-17: one 8-entry legend stretched the y range and squashed the curves)
ps.layout(fig)
hs, ls = ax.get_legend_handles_labels()
order = sorted(range(len(ls)), key=lambda i: len(ls[i]))   # the short names fit the lower left, under the curves
hs, ls = [hs[i] for i in order], [ls[i] for i in order]
kw = dict(fontsize=ps.LEGEND_MIN_PT, handlelength=1.5, handletextpad=0.4, labelspacing=0.2, borderpad=0.2,
          borderaxespad=0.2)
legs = [ps.legend(ax, "lower left", handles=hs[:4], labels=ls[:4], **kw)]
ax.add_artist(legs[0])
fig.canvas.draw()   # the upper-right entries sit under the process label, which holds that corner
y_lab = ax.transAxes.inverted().transform(ax._ps_label.get_window_extent(fig.canvas.get_renderer()))[0, 1]
legs.append(ps.legend(ax, "upper right", handles=hs[4:], labels=ls[4:], bbox_to_anchor=(1, y_lab - 0.01), **kw))
# open the y range only as far as each legend needs, the lower one downwards, the upper one upwards (make_room sees
# one legend only, so it is told to leave these limits alone)
lo, hi = ax.get_ylim()
lo0, hi0, f = lo, hi, (hi / lo) ** 0.03
# opening one end squeezes the data toward the other legend, so both are cleared in turn until neither covers a point
while (ps.covered(ax, legs[0]) and lo > lo0 / 1e4) or (ps.covered(ax, legs[1]) and hi < hi0 * 1e4):
    if ps.covered(ax, legs[0]) and lo > lo0 / 1e4:
        lo /= f; ax.set_ylim(lo, hi)
    if ps.covered(ax, legs[1]) and hi < hi0 * 1e4:
        hi *= f; ax.set_ylim(lo, hi)
ax._ps_equal_limits = True
print(f"star_arms2: y {lo:.2g} to {hi:.2g} (data range {lo0:.2g} to {hi0:.2g}), points covered",
      [ps.covered(ax, g) for g in legs])
ps.save(fig, os.path.join(FIGDIR, "star_arms2" + SUFFIX))
