"""Transfer study, the finale (rung 9 + every star arm's processes, tp3_finfte) and the synthetic-amplitude pretraining
(tp3_synfte) against the ladder, on the 8k grid. Per probe, the mean over its D cells of the gain over scratch,
log10(L_scratch / L_fine-tune) (gain_heatmap's measure), over the cells finished by every family compared: a search
with its 5 trials in, or the cell's fixed run at the reference point (<cell>_lad: rung 9's best, or the star arm's on
its own probe; the user's call, 2026-10-07). Left: the twelve ladder probes, rung 0 (ee->uu), rung 9, synthetic,
finale. Right: the six star-arm probes, the arm itself and the finale.
    python analysis/transfer/finale_synth.py     -> figs/finale_synth; per-probe numbers and cell counts on stdout
"""
import io, contextlib, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import ROOT, S, scratch, value, _mse  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    from rung_grid import LAB, P  # noqa: E402
sys.path.insert(0, ROOT)
import plot_style as ps  # noqa: E402

ARMP = {"ee_ddbarg": ("tp3_ssoftfte", "soft"), "ee_ttbarg": ("tp3_sdeadconefte", "dead cone"),
        "ee_ttbar_nlo_thr": ("tp3_sthresholdfte", "threshold"), "ee_dd_nlo_hi": ("tp3_ssudakovfte", "Sudakov"),
        "udbar_enu": ("tp3_swpolefte", "W pole"), "ee_dd_ew_nlo": ("tp3_ssudakovewfte", "Sudakov EW")}
ARMLAB = {"ee_ddbarg": r"$e^+e^-\to d\bar dg$", "ee_ttbarg": r"$e^+e^-\to t\bar tg$",
          "ee_ttbar_nlo_thr": r"$e^+e^-\to t\bar t$ (1-loop, threshold)", "ee_dd_nlo_hi": r"$e^+e^-\to d\bar d$ (1-loop, hi)",
          "udbar_enu": r"$u\bar d\to e^+\nu_e$", "ee_dd_ew_nlo": r"$e^+e^-\to d\bar d$ (EW 1-loop)"}


def cell(fam, p, k):
    """Loss of a finished cell (MSE of log|M|^2 at the best checkpoint), else None: the best of a search with >= 5
    results, or the cell's fixed run at the reference point."""
    lad = [t for t in S.get(f"{fam}_{p}_d{k}_lad", []) if t.get("val_loss") is not None and t.get("prepd_std")]
    if lad:
        return value(f"{fam}_{p}_d{k}_lad", lad[0])
    tr = [t for t in S.get(f"{fam}_{p}_d{k}", []) + S.get(f"{fam}_{p}_d{k}_002", [])
          if t.get("val_loss") is not None and t.get("prepd_std") and t.get("hp", 0) >= 0]
    # the two redesigned arms (W pole, Sudakov EW) ran two chosen points per cell, not a 5-trial search (results.tex)
    need = 2 if fam in ("tp3_swpolefte", "tp3_ssudakovewfte") else 5
    if len(tr) < need:
        return None
    # a search that ran twice (a sweep resubmitted on another site by the rebalancer) holds up to 13 trials: only
    # the first `need` evaluated count, so every family's cell is the best of the same number of trials
    tr = sorted(tr, key=lambda t: (t.get("order") if t.get("order") is not None else 99, t["hp"]))[:need]
    b = min(tr, key=_mse)
    return value(f"{fam}_{p}_d{k}", b)


def gains(p, fams):
    ks = [k for k in range(2, 9) if scratch(p, k, steered=False)[0] and all(cell(f, p, k) for f in fams)]
    return {f: (np.mean([np.log10(scratch(p, k, steered=False)[0] / cell(f, p, k)) for k in ks]) if ks else np.nan)
            for f in fams}, ks


base = os.path.join(ROOT, "analysis", "transfer", "figs", "finale_synth")


def pairs(fam, ref, probes):
    """Per cell finished by both and by scratch: (gain of ref, gain of fam), gain = log10(L_scratch / L)."""
    out = []
    for p in probes:
        r = ref(p) if callable(ref) else ref
        for k in range(2, 9):
            sc, a, b = scratch(p, k, steered=False)[0], cell(r, p, k), cell(fam, p, k)
            if sc and a and b:
                out.append((p, k, np.log10(sc / a), np.log10(sc / b)))
    return out


figs = ps.panels(2)
for (fig, ax), (fam, lab, col) in zip(figs, [("tp3_finfte", "finale", ps.C.vermillion),
                                              ("tp3_synfte", "synthetic", ps.C.green)]):
    lad = pairs(fam, "tp3_r9fte", P)
    ax.scatter([x[2] for x in lad], [x[3] for x in lad], color=col, label="vs rung 9")
    d = np.array([x[3] - x[2] for x in lad])
    print(f"{lab} vs rung 9: {len(lad)} cells over {len({x[0] for x in lad})} probes; "
          f"log10(L_r9 / L_{lab}) median {np.median(d):+.2f}, IQR [{np.percentile(d, 25):+.2f}, {np.percentile(d, 75):+.2f}], "
          f"{lab} better in {np.mean(d > 0):.0%}")
    per = []
    for p in P:
        dd = [x[3] - x[2] for x in lad if x[0] == p]
        if dd:
            per.append(np.median(dd))
            print(f"    {p:12s} {len(dd)} cells, median {np.median(dd):+.2f}")
    # the cells of a probe are not independent: the test is over probes, the per-cell one descriptive
    print(f"  over probes: median {np.median(per):+.2f}, {lab} better on {sum(v > 0 for v in per)} of {len(per)}, "
          f"Wilcoxon p={wilcoxon(per).pvalue:.2g}; over cells Wilcoxon p={wilcoxon(d).pvalue:.2g}; "
          f"above scratch in {sum(x[3] > 0 for x in lad)} of {len(lad)} cells")
    if fam == "tp3_finfte":
        arm = pairs(fam, lambda p: ARMP[p][0], list(ARMP))
        ax.scatter([x[2] for x in arm], [x[3] for x in arm], color=ps.C.orange, marker="D",
                   label="vs its star arm")
        if arm:
            d = np.array([x[3] - x[2] for x in arm])
            per = [np.median([x[3] - x[2] for x in arm if x[0] == p]) for p in sorted({x[0] for x in arm})]
            print(f"finale vs the star arm on its probe: {len(arm)} cells over {len(per)} probes; "
                  f"median {np.median(d):+.2f}, finale better in {np.mean(d > 0):.0%}, cells p={wilcoxon(d).pvalue:.2g}; "
                  f"over probes median {np.median(per):+.2f}, better on {sum(v > 0 for v in per)}, p={wilcoxon(per).pvalue:.2g}")
    lim = [-1.0, 2.5]
    ax.plot(lim, lim, color="0.5", ls="--", label="equal")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"$\log_{10}(L_\mathrm{scratch}/L_\mathrm{reference})$")
    ax.set_ylabel(rf"$\log_{{10}}(L_\mathrm{{scratch}}/L_\mathrm{{{lab}}})$")
    ps.legend(ax, "upper left")
ps.save_panels(figs, base)
