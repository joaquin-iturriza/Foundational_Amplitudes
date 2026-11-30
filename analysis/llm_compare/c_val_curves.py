"""Part (c) of llm_compare: validation NLL (val_loss_no_reg) of the main stage against training step, the control
(trial_1262's HPs) beside all 8 search trials, from their logs' 'Val loss (combined)' lines (data/c_val_trial_*.txt,
saved from runs/llmcmp_c_qperp/trial_<hp>/out_0.log); the sigma stage (after 'sigma_stage' in the log) is left out.
Prints each run's best value, where it sits, its largest value and the steps above 0.
--runs FILE=TAG ... --out NAME: other runs (data/<FILE>.txt, the same log lines), each drawn with the name, colour and
marker of arm TAG in heldout_per_process.ARMS (one arm set across a comparison's figures), e.g. step 30's arms."""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import plot_style as ps  # noqa: E402

EVERY = 3042
RUNS = (("9000", "control, lr 3.65e-3"), ("1860", "lr 1.60e-3"), ("1736", "lr 2.57e-3"), ("0563", "lr 1.56e-3"),
        ("0756", "lr 2.02e-3"), ("0308", "lr 2.07e-3"), ("0902", "lr 7.01e-3"), ("1333", "lr 6.02e-3"),
        ("0353", "lr 8.56e-3"))   # control, then the 8 trials best first
VAL = re.compile(r"val_loss_no_reg: ([-0-9.e+]+)")


def main_stage(path):
    out = []
    for line in open(path):
        if "sigma_stage" in line:
            break
        m = VAL.search(line)
        if m:
            out.append(float(m.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None, help="FILE=TAG: data/FILE.txt; default the part (c) search")
    ap.add_argument("--out", default="c_val_curves")
    a = ap.parse_args()
    cols = (ps.C.vermillion, ps.C.blue, ps.C.green, ps.C.orange, ps.C.purple, ps.C.sky, ps.C.grey, ps.C.yellow, "k")
    runs = [(f"c_val_trial_{hp}", lab, c, "o") for (hp, lab), c in zip(RUNS, cols)]
    if a.runs:
        from heldout_per_process import ARMS
        runs = [(f, *ARMS[t]) for f, t in (r.split("=", 1) for r in a.runs)]
    curves = {hp: main_stage(os.path.join(HERE, "data", f"{hp}.txt")) for hp, *_ in runs}
    full = max(max(v) for v in curves.values()) > -1.5   # the full-range panel only when a point leaves the zoom
    ps.use()
    fig, axs = ps.figure(ncols=1, nrows=2 if full else 1)
    ax, az = (axs[0], axs[1]) if full else (None, axs)   # full range (blow-ups) and a linear zoom on the trained range
    stats = {}
    for hp, lab, c, mk in runs:
        v = curves[hp]
        x = [EVERY * (i + 1) for i in range(len(v))]
        if full:
            ax.plot(x, v, mk + "-", color=c, ms=3)
        az.plot(x, v, mk + "-", color=c, ms=3, label=lab)
        i = min(range(len(v)), key=v.__getitem__)
        stats[hp] = {"best": v[i], "best_step": x[i], "max": max(v), "n_val": len(v), "last": v[-1],
                     "steps_above_0": [x[j] for j in range(len(v)) if v[j] > 0]}
    if full:
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xlabel("training step")
        ax.set_ylabel("validation loss (Gaussian NLL)")
    az.set_ylim(-6.2, -1.5)       # points above -1.5 (the blow-ups) are on the full-range panel
    az.set_xlabel("training step")
    az.set_ylabel("validation loss (Gaussian NLL)")
    ps.legend(az, "lower left")   # inside, in a corner (Joaquin 2026-11-30)
    ps.save(fig, os.path.join(HERE, "figs", a.out))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
