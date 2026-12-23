"""ft_edge step 24, read 8 (step24_design.txt): how much float32 rounding moves the output of the final weights. The weights at
k = T of a continuation are read on the validation events with the model in float32, as they trained, and in float64; in units
of the target: Q the median over events of sigma |z32 - z64|, Q_repeat that of two float32 reads (kernel summation order, frame
noise), beside the medians of |ln r| of both reads.
    on CC (GPU, job_rounding.sh):  python analysis/ft_edge/rounding_read.py <continuation run dir>     one ROUNDING line
"""
import json, os, shutil, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
T = 34000


def summary(z32, y32, z64, y64, std, z32b):
    assert np.abs(y32 - y64).max() < 1e-5, "the two reads are not on the same events in the same order"
    d, e32, e64 = np.abs(z32 - z64) * std, np.abs(z32 - y32) * std, np.abs(z64 - y64) * std
    return {"n": len(d), "std": std, "Q": float(np.median(d)), "Q_repeat": float(np.median(np.abs(z32 - z32b)) * std), "d_rms": float(np.sqrt((d ** 2).mean())), "d_max": float(d.max()),
            "med_r32": float(np.median(e32)), "med_r64": float(np.median(e64)), "Q_over_med_r32": float(np.median(d) / np.median(e32)),
            "dy_med": float(np.median(np.abs(y32 - y64)) * std)}   # the target's own float32 rounding, part of e32


def main(rd):
    import trajectory as TR
    src, z = os.path.join(rd, "read"), {}
    for dt in ("float32", "float64"):
        work = os.path.join("runs", f"zz_rounding_{os.path.basename(os.path.dirname(rd))}_{os.path.basename(rd)}_{dt}")
        shutil.rmtree(work, ignore_errors=True)   # this read's own scratch, left by a killed attempt
        exp, _, _ = TR.build(src, work, dtype=dt)
        assert next(exp.model.parameters()).dtype == getattr(__import__("torch"), dt), dt
        exp.model.load_state_dict(TR.load(os.path.join(src, "models", f"model_run1_step{T}.pt.gz"))["model"])
        exp.model.eval()
        z[dt] = [np.asarray(a, dtype=float).ravel() for a in TR.forward(exp, exp.val_loader, TR.N_VAL, False)[:2]]
        if dt == "float32":
            again = np.asarray(TR.forward(exp, exp.val_loader, TR.N_VAL, False)[0], dtype=float).ravel()
        std = float(np.asarray(exp.prepd_std[0]).ravel()[0])
        shutil.rmtree(work, ignore_errors=True)
    print("ROUNDING " + json.dumps({"run_dir": rd, **summary(*z["float32"], *z["float64"], std, again)}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        y = np.linspace(-1, 1, 101); s = summary(y + 3e-6, y, y + 1e-6, y, 2.0, y + 3e-6)
        assert abs(s["Q"] - 4e-6) < 1e-12 and abs(s["Q_over_med_r32"] - 2 / 3) < 1e-6 and s["dy_med"] == 0 and s["Q_repeat"] == 0
    else:
        main(sys.argv[1])
