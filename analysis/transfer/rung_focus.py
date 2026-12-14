"""Transfer study, the fine-tune grid read per probe against the structure it needs: for each probe, from scratch,
the first ladder rung that adds the structure the probe carries, and the rung just below it (the same pretraining
without that structure; ee_uu alone, rung 0, below rung 1), with every other pretraining's fine-tunes in grey. The pairing is
the ladder's design (recipes/transfer_ladder_r*.yaml headers): s-channel r1, EW t-channel r2 (the W exchange in
ee -> nu_e nu_e), external photons r3, QCD exchange r4, masses r5, the first external W and gluon r6 (ud -> Wg; uu -> gg
and uu -> Zg cross it), 2->3 r7, 2->4 r8, one loop r9. Same cells and values as rung_grid.py: the 8k grid while
cells.USE_32K is off (now), the 32k cells at D = 10^3.5, 10^4 once it is on (cells.final; a cell still at 8k drawn open). The best pretraining overall is
ranked on the 8k grid, where every pretraining has every cell at the same compute.
  <base>_ee, <base>_qcd (one file each, six panels)
    python analysis/transfer/rung_focus.py      -> figs/rung_focus
    python analysis/transfer/rung_focus.py --paper   -> figs/rung_focus_paper: the paper's version (the user's call,
        2026-10-09): scratch, the rung below, the first rung with the structure, the best rung overall, the synthetic
        pretraining (tp3_synfte) and the finale (tp3_finfte); no grey curves
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import ROOT, USE_32K, best, scratch  # noqa: E402
from rung_grid import FOCUS, LAB, P, S, RUNG_ADDS, draw_final, fam, grid  # noqa: E402
sys.path.insert(0, ROOT)
import plot_style as ps  # noqa: E402

GREY = dict(color="0.6", alpha=0.35)
PAPER = "--paper" in sys.argv
BASE = ("rung_focus_paper" if PAPER else "rung_focus") + __import__("cells").SUFFIX
TIE = 1.2      # a lead under this factor is a tie: below what one seed's 5-trial search resolves (provisional)


def overall(p, fams):
    """The pretraining that does best over the D cells: the mean over cells of log10(scratch / fine-tune), equal
    weight per cell (each half-decade of D counts the same), on every cell scratch has. Only grids with a value in
    each of those cells are ranked; the others are returned as unranked (named on the panel), so a grid still
    filling in is never silently left out. Returns (leaders within TIE of the best, best first; unranked)."""
    K = [k for k in range(2, 9) if scratch(p, k, steered=False)[0]]
    full = [f for f in fams if all(best(f"{f}_{p}_d{k}")[0] for k in K)]
    score = {f: np.mean([np.log10(scratch(p, k, steered=False)[0] / best(f"{f}_{p}_d{k}")[0]) for k in K])
             for f in full}
    unranked = [f for f in fams if f not in full]
    if not score:
        return [], unranked
    top = max(score.values())
    return sorted((f for f in score if top - score[f] < np.log10(TIE)), key=lambda f: -score[f]), unranked


def draw_arm(ax, f, p, *a, **kw):
    """The finale and the synthetic pretraining as draw_final draws a rung, except that their 8k cells are read the way
    finale_synth.py reads them (a 5-trial search, or the cell's fixed run at the reference point, <cell>_lad)."""
    from cells import LONG_K, LONG_K_PROBE, best_chosen
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        from finale_synth import cell
    pts = []
    for k in range(2, 9):
        v32 = best_chosen(f"{f}32k_{p}_d{k}") if USE_32K and k in LONG_K_PROBE.get(p, LONG_K) else None
        long_k = USE_32K and k in LONG_K_PROBE.get(p, LONG_K)
        v = v32 if v32 is not None else cell(f, p, k)
        if v is not None:
            pts.append((10 ** (k / 2), v, v32 is not None or not long_k))
    if not pts:
        return None
    ax.plot([x[0] for x in pts], [x[1] for x in pts], *a, **kw)
    op = [x for x in pts if not x[2]]
    if op:
        ax.plot([x[0] for x in op], [x[1] for x in op], a[0][0] if a else "o", color=kw.get("color"), mfc="white",
                zorder=5)
    return op


def short(f):
    return {"tp3_uu64fte": "r0"}.get(f, "r" + f[len("tp3_r"):-len("fte")])


def series():
    """Every pretraining's fine-tune family: ee->uu (rung 0) and rungs 1-9."""
    return [f for f in (fam(r) for r in range(0, 10)) if any(n.startswith(f + "_") for n in S)]


ADDS = {1: r"$s$-channel $\gamma/Z$", 2: r"EW $t$-channel", 3: "photons", 4: "QCD, colour", 5: "masses",
        6: r"$W$+jet", 7: r"$2\to3$", 8: r"$2\to4$", 9: "one loop"}    # RUNG_ADDS in a legend's few words


def upto(r):
    """A ladder pretraining in plain words: the steps are cumulative, step 0 is ee->uu alone."""
    return r"$e^+e^-\to u\bar u$ only" if r == 0 else ("ladder step 1" if r == 1 else f"ladder steps 1-{r}")


# One file for the twelve probes (Joaquin 2026-11-17: Figs. 16-17 and 18-19 'combined into a big 3x4 grid'): the curves
# every panel has (scratch, the other steps, open points) in one strip on top, each panel's own steps in its own legend
# in its free corner (rung_grid.grid). The green curve has the largest mean over D of log10(scratch/fine-tune)
# (overall()'s first), i.e. the lowest mean log error (scratch is common to every arm); labelled in words "lowest mean
# error" (send_check: no "gain" in words); no tie claim rests on TIE.
OWN = {}


def panel(ax, p):
    hi, lo = fam(FOCUS[p]), fam(FOCUS[p] - 1)
    lead, _ = overall(p, [f for f in series() if f.endswith("fte")])
    first, opened = True, []
    for f in ([] if PAPER else series()):
        if f in (hi, lo) or (lead and f == lead[0]):
            continue
        op = draw_final(ax, f, p, "o-", label="other ladder steps" if first else None, **GREY)
        if op is not None:
            first, opened = False, opened + op
    opened += draw_final(ax, "scr", p, "o-", color="k", label="from scratch") or []
    own = [upto(FOCUS[p] - 1), upto(FOCUS[p]) + ": adds " + ADDS[FOCUS[p]]]
    opened += draw_final(ax, lo, p, "o-", color=ps.C.blue, label=own[0]) or []
    opened += draw_final(ax, hi, p, "o-", color=ps.C.vermillion, label=own[1]) or []
    if lead and lead[0] not in (hi, lo):
        print(f"rung_focus: {p}: lowest mean error drawn: {lead[0]}")
        k = 0 if lead[0] == "tp3_uu64fte" else int(short(lead[0])[1:])
        own.append("lowest mean error: " + upto(k).removeprefix("ladder "))
        opened += draw_final(ax, lead[0], p, "o-", color=ps.C.green, label=own[-1]) or []
    if PAPER:
        draw_arm(ax, "tp3_synfte", p, "s--", color=ps.C.purple, label="synthetic amplitudes", zorder=4)   # above the finale's diamonds
        draw_arm(ax, "tp3_finfte", p, "D-", color=ps.C.orange, label="ladder steps 1-9 + every star arm")
    if opened:
        ax.plot([], [], "o", color="k", mfc="white", label="stopped at 8k of 32k steps")
    OWN[p] = own
    # the figure's reading, from its own plotted points: the step adding the structure over the step below, over scratch
    ys = {ln.get_label(): dict(zip(ln.get_xdata(), ln.get_ydata())) for ln in ax.get_lines()}
    hi_y = ys.get(own[1], {})
    for ref in (own[0], "from scratch"):
        xs = sorted(set(hi_y) & set(ys.get(ref, {})))
        if xs:
            r = np.exp(np.mean([np.log(hi_y[x] / ys[ref][x]) for x in xs]))
            print(f"rung_focus: {p}: '{own[1]}' over '{ref}': geometric mean ratio {r:.2f} over {len(xs)} D")


grid(os.path.join(ROOT, "analysis", "transfer", "figs", BASE), P, panel, lambda p: OWN[p])
