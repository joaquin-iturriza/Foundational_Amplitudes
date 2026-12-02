"""Step 20: R against R K on e+e- -> t tbar at one loop, K = Maitre's learned loop terms (Coulomb sum_t exp(c_t)/beta,
Sudakov exp(c_t) L^2, coefficients per leg read out by the network, wrappers._asym_terms). On this process R as in eq. 3
is a constant (2 -> 2, no gluon), so R K is the target of the 'Maitre' arm (A3, launch.py) and its runs are the R K
runs. Per singular stratum of tools/kit_zoom.py (data/ttloop_zoom.json): median |ln(|M|^2_pred/|M|^2_true)| per bin,
against beta (threshold) and sqrt(s) (Sudakov), fine-tuned and from scratch, one figure per D_train.
    python analysis/preproc_settle/loop_rk_fig.py     -> figs/loop_rk_d1000, figs/loop_rk_d10000
    python analysis/preproc_settle/loop_rk_fig.py read  -> the numbers of the write-up, one JSON line (read.json's bulk
        core and curve flags, the strata's deepest bins)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import plot_style as ps  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

Z = json.load(open(os.path.join(HERE, "data", "ttloop_zoom.json")))["ee_tt_virt_finite"]["fams"]
ARM = {"A2": ("$R$", ps.C.green), "A3": ("$R\\,K$", ps.C.sky)}   # compare_fig.STY colours
MODE = {"ft": ("fine-tuned", "-", "o"), "scr": ("from scratch", "--", "s")}
X = {"threshold_beta": r"$\beta=\sqrt{1-4m_t^2/s}$", "sudakov_sqrts": r"$\sqrt{s}$ [GeV]"}


def main():
    for d in (1000, 10000):
        fig, axs = ps.figure(2, 1)
        for ax, fam in zip(axs, ("threshold_beta", "sudakov_sqrts")):
            z = Z[fam]["all"]
            for m, (mn, ls, mk) in MODE.items():
                for a, (an, c) in ARM.items():
                    ax.plot(z["x"], z["arms"][f"{m} {a} d{d}"][0]["lnmed"], ls, color=c, marker=mk, ms=3,
                            label=f"{an}, {mn}")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())   # minor labels on a short log range run into each other
            ax.set_xlabel(X[fam])
            ax.set_ylabel(r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
            ps.process_label(ax, r"$e^+e^-\to t\bar t$", loc="upper right" if fam == "threshold_beta" else "lower right")
        ps.legend(axs[0], loc="lower left")
        ps.save(fig, os.path.join(HERE, "figs", f"loop_rk_d{d}"))


def read():
    rd = json.load(open(os.path.join(HERE, "data", "read.json")))["reads"]
    out = {}
    for r in rd:
        if r["read"].startswith("t tbar"):
            c = ("ft" if "fine-tuned" in r["axis"] else "scr") + r["read"].split()[-1]
            out[c] = {"R": float("%.3g" % r["arms"]["A2"][0]), "RK": float("%.3g" % r["arms"]["A3"][0]),
                      "R_ok": r["arms"]["A2"][1], "RK_ok": r["arms"]["A3"][1],
                      "ratio": round(r["arms"]["A2"][0] / r["arms"]["A3"][0], 2)}
            for fam, i, key in (("threshold_beta", 0, "thr"), ("sudakov_sqrts", -1, "sudtop"), ("sudakov_sqrts", 0, "sudlow")):
                a = Z[fam]["all"]["arms"]
                m = ("ft" if c.startswith("ft") else "scr") + " %s d" + c.lstrip("ftscr")
                R, K = a[m % "A2"][0]["lnmed"][i], a[m % "A3"][0]["lnmed"][i]
                out[c].update({key + "_R": round(R, 3 if R > 0.01 else 4), key + "_RK": round(K, 3 if K > 0.01 else 4),
                               key + "_ratio": round(R / K, 1)})
    print(json.dumps(out))


if __name__ == "__main__":
    read() if sys.argv[1:] == ["read"] else main()
