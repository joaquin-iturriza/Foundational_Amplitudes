#!/usr/bin/env python
"""Generated mixture-fraction sweep for the ee->uu Z resonance.

f = fraction of training events drawn flat-log|M|^2, the rest uniform-sqrt(s).
  Left  : the three metrics vs f -> the interior optimum.
  Right : per-sqrt(s)-bin MSE coloured by f -> the bulk<->pole trade-off.

Reads the CORRECTED re-eval (eeuu_reson_clean_summary.json). D714: `--fetch-med` reads the same re-eval's per-event
predictions (eeuu_reson_clean_<tag>.npz, on Jean Zay) into eeuu_reson_clean_med.json, the median
|log(|M|^2_pred/|M|^2_true)| per sqrt(s) bin and over all events; `--med` draws the figure in it (_med). What the metrics mean, and why
log-flat rather than the plain event mean, belongs in the results.tex caption, not on the axes.
CPU only; emits .png and .pdf.
"""
import json
import os
import sys

import numpy as np
import matplotlib
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so siteconf imports from anywhere
import siteconf

matplotlib.use("Agg")

REPO = siteconf.PROJECT_DIR
sys.path.insert(0, REPO)
import plot_style as ps  # noqa: E402

AN = os.path.dirname(os.path.abspath(__file__))
TAG2F = {"raw": 0.0, "mix025": 0.25, "mix050": 0.5, "mix075": 0.75, "genflat": 1.0}
XTICKS = [91, 150, 300, 600, 1000]


MED_JSON = os.path.join(AN, "eeuu_reson_clean_med.json")
# the bins of eval_eeuu_resonance.SBINS, statistic per bin the median |pred - true| of ln|M|^2
REMOTE = r'''
import json
import numpy as np
SBINS = [(91, 93), (93, 95), (95, 100), (100, 110), (110, 150), (150, 300), (300, 600), (600, 1000)]
out = []
for t in ("raw", "mix025", "mix050", "mix075", "genflat"):
    d = np.load(f"analysis/divergences/eeuu_reson_clean_{t}.npz")
    a, s = np.abs(d["pred_logamp"] - d["true_logamp"]), d["sqrt_s"]
    b = [[lo, hi, int(((s >= lo) & (s < hi)).sum()), float(np.median(a[(s >= lo) & (s < hi)]))] for lo, hi in SBINS]
    out.append(dict(tag=t, overall=float(np.median(a)), logflat=float(np.mean([x[3] for x in b])), binmse=b,
                    mse=float(np.mean(a ** 2))))
print("GENMIX " + json.dumps(out))
'''


def main():
    if "--fetch-med" in sys.argv:
        from analysis.common import site_python
        json.dump(site_python(REMOTE, [], "GENMIX", site="jeanzay", timeout=600), open(MED_JSON, "w"), indent=1)
        return print(f"wrote {MED_JSON}")
    med = "--med" in sys.argv
    # with --med the "binmse" and averages hold medians of |log ratio| (eeuu_reson_clean_med.json)
    summ = json.load(open(MED_JSON if med else os.path.join(AN, "eeuu_reson_clean_summary.json")))
    YL = (r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$" if med
          else r"MSE$(\log|\mathcal{M}|^2)$")
    by = {d["tag"]: d for d in summ if d["tag"] in TAG2F}
    tags = sorted(by, key=lambda t: TAG2F[t])
    f = np.array([TAG2F[t] for t in tags])

    logflat = np.array([by[t]["logflat"] for t in tags])
    overall = np.array([by[t]["overall"] for t in tags])
    reson = np.array([np.nanmean(np.array(by[t]["binmse"], float)[
        np.array(by[t]["binmse"], float)[:, 0] < 100][:, 3]) for t in tags])

    # Joaquin 2026-11-17: the reader meets the sqrt(s) bins first (left), the fraction is a named colour bar, and the
    # f axis says it is a sampling technique (flat in log|M|^2 against flat phase space)
    fig, (axL, axR) = ps.figure(ncols=2)
    FLAB = r"fraction sampled flat in $\log|\mathcal{M}|^2$"   # one short name on bar and axis (Joaquin 2026-11-17)
    if med:   # the axis as its formula (send_check): training events sampled flat in log|M|^2 over all training events
        FLAB = r"$f=N_{\rm train}^{{\rm flat}\,\log|\mathcal{M}|^2}/N_{\rm train}$"
    cmap, norm = matplotlib.colormaps[ps.CMAP], matplotlib.colors.Normalize(0, 1)
    for t in tags:
        b = np.array(by[t]["binmse"], float)
        ctr = np.sqrt(b[:, 0] * b[:, 1])
        axL.plot(ctr, b[:, 3], "o-", color=cmap(norm(TAG2F[t])))
    axL.set_xscale("log"); axL.set_yscale("log")
    axL.set_xticks(XTICKS); axL.set_xticklabels([str(t) for t in XTICKS]); axL.minorticks_off()
    axL.set_xlabel(r"$\sqrt{\hat s}$ [GeV]" if med else r"$\sqrt{\hat s}$ of the test events [GeV]")   # med: the axis its formula (cold read 2026-12-14)
    axL.set_ylabel(YL)
    ps.process_label(axL, r"$e^+e^-\to u\bar u$")
    ps.colorbar(axL, matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), FLAB)

    # med: the y axis is the median itself; the legend says over what it is taken (cold read 2026-12-14: a
    # <.>_bins axis did not fit the pooled line), short so make_room grows the axis only for the legend
    LB = ((r"mean of the $\sqrt{\hat s}$-bin medians", r"mean of the bin medians, $\sqrt{\hat s}<100$ GeV",
           "median of all test events") if med else
          (r"mean over $\sqrt{\hat s}$ bins," + "\nequal weight per bin", r"mean over bins with $\sqrt{\hat s}<100$ GeV",
           "mean over all test events"))
    axR.plot(f, logflat, "o-", color=ps.C.blue, label=LB[0])
    axR.plot(f, reson, "s-", color=ps.C.vermillion, label=LB[1])
    axR.plot(f, overall, "^--", color=ps.C.grey, label=LB[2])
    axR.set_yscale("log")
    axR.set_xlabel(FLAB)
    axR.set_ylabel(YL)
    ps.legend(axR, "upper left")

    ps.save(fig, os.path.join(AN, "eeuu_genmix_fraction_sweep" + ("_med" if med else "")))
    print(f"{'f':>5} {'logflat':>12} {'resonance':>12} {'overall':>12}")
    for i, t in enumerate(tags):
        print(f"{f[i]:5.2f} {logflat[i]:12.4e} {reson[i]:12.4e} {overall[i]:12.4e}")


if __name__ == "__main__":
    main()
