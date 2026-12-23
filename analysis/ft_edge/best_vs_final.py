"""ft_edge: the val_loss_no_reg-selected checkpoint against the final weights, per run, on the validation median.

Reads data/step<S>_traj.json (readout.py traj): the best checkpoint's val median |r| is the straight line's alpha = 1
point (trajectory.py interp), the final weights' is the last step checkpoint. A ratio above 1: the selected checkpoint
is worse on the median than the final weights.
    python3 analysis/ft_edge/best_vs_final.py 11 13r 14r   -> data/best_vs_final.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(step, d=None):
    """d: trajectories by run dir, where they are not in the step's own file"""
    d = json.load(open(os.path.join(HERE, "data", f"step{step}_traj.json"))) if d is None else d
    out = []
    for k, r in d.items():
        if not r.get("steps"):   # a run whose trajectory read failed: listed apart, no ratio
            out.append({"run": k, "sigma": r.get("prepd_std"), "last_step": None, "final_val_med": None,
                        "best_val_med": None, "best_over_final": None})
            continue
        b = [x["val_med_r"] for x in r.get("interp") or [] if abs(x["alpha"] - 1) < 1e-9]
        last = r["steps"][-1]
        out.append({"run": k, "sigma": r["prepd_std"], "last_step": last["step"], "final_val_med": last["val"]["med_r"],
                    "best_val_med": b[0] if b else None,
                    "best_over_final": b[0] / last["val"]["med_r"] if b else None})
    return out


if __name__ == "__main__":
    res = {s: rows(s) for s in sys.argv[1:] if os.path.exists(os.path.join(HERE, "data", f"step{s}_traj.json"))}
    json.dump(res, open(os.path.join(HERE, "data", "best_vs_final.json"), "w"), indent=1)
    for s, rs in res.items():
        for r in rs:
            if r["last_step"] is None:
                print(s, r["run"].split("runs/")[-1], "no trajectory")
                continue
            print(s, r["run"].split("runs/")[-1], "sigma %.3g" % r["sigma"], "last %d" % r["last_step"],
                  "final %.3g" % r["final_val_med"], "best %s" % ("%.3g" % r["best_val_med"] if r["best_val_med"] else "-"),
                  "best/final %s" % ("%.2f" % r["best_over_final"] if r["best_over_final"] else "-"))
