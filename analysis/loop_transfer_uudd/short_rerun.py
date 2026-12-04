"""D774 (Joaquin 2026-12-04: "for the runs that trained poorly you take wherever they had the min loss + 5% and that's
the new number of steps, run at whatever the lr law tells you to put the lr"): the cells whose validation ends above its
minimum beyond its own noise (train_curves.py's not-well-trained check), each rerun from its selected trial's config at
N = ceil(1.05 x the median over its flagged seeds of the step of their minimum validation loss) (not rerun: a cell
whose N reaches its own steps, and the 8000-step stand-ins at D_train 10^3.5, 10^4, which their 16000-step searches replace), lr from sweep/lr_law.py at N, D_train and the
trial's batch (scratch: n_processes 1; fine-tune: the law's effective lr over the cell's fine_tune.lr_scale), seeds
42, 43, 44, no search.

    python analysis/loop_transfer_uudd/short_rerun.py      # prints the cells, writes data/short_rerun_args.txt
"""
import json
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sweep"))
from train_curves import cells, CELLS   # noqa: E402
from transfer_read import best   # noqa: E402
import lr_law   # noqa: E402

SEEDS = (42, 43, 44)


def flagged(x):
    """train_curves.draw_cells' check: the curve ends above its minimum by more than its median validation step."""
    x = x[np.isfinite(x)]
    return len(x) > 2 and x[-1] - x.min() > float(np.median(np.abs(np.diff(x))))


def main():
    have = json.load(open(CELLS))
    rows, out, skipped = [], [], []
    for key, cell in sorted(cells().items()):
        fam, p = key.split("/")
        for k, c in sorted(cell.items()):
            curves = {sd: have[f] for sd, f in c["runs"].items() if f in have}
            if 42 not in curves or not any(flagged(np.asarray(r["val_curve"], float)) for r in curves.values()):
                continue
            # N from the poorly trained runs themselves: the median over the flagged seeds of the step of their
            # minimum validation loss, + 5% (D774); never at or above the cell's own steps (that is no shortening)
            mins = []
            for sd, rr in curves.items():
                v = np.asarray(rr["val_curve"], float)
                if flagged(v):
                    st = rr.get("val_steps") or [int(rr["validate_every"]) * (i + 1) for i in range(len(v))]
                    mins.append(st[int(np.nanargmin(v))])
            n = math.ceil(1.05 * float(np.median(mins)))
            s = c["sweep"]
            if k >= 7 and c["steps"] == 8000:
                skipped.append(f"{s}: 8000-step stand-in at D_train 10^{k / 2:g}, replaced by its 16000-step search (D760)")
                continue
            if n >= c["steps"]:
                skipped.append(f"{s}: N {n} >= its {c['steps']} steps (flagged seeds' minima {mins}): no shortening")
                continue
            cfg = yaml.safe_load(open(os.path.join(ROOT, "sweep", f"sweep_config_{s}.yaml")))
            fx = cfg["fixed_params"]
            trial = best(s)[0]
            hp = json.load(open(os.path.join(ROOT, "sweeps_local", s, "driver_state.json")))["trials"]
            hp = next(t["hp"] for t in hp.values() if int(t["hp_idx"]) == int(trial.split("_")[1]))   # trial_N[_r1]
            b = int(hp.get("training.batchsize", fx.get("training.batchsize", 16384)))
            d = int(fx["data.train_subsample"])
            ft = "fine_tune.pretrained_path" in fx
            if ft:
                lr = lr_law.lr_centre("fine-tune", n, d, "MuonAdamW", b) / float(fx.get("fine_tune.lr_scale", 1.0))
            else:
                lr = lr_law.lr_centre("scratch", n, d, "MuonAdamW", b, n_processes=1)
            flg = [sd for sd, rr in curves.items() if flagged(np.asarray(rr["val_curve"], float))]
            rows.append((s, trial, c["steps"], int(np.median(mins)), n, b, float(hp["training.lr"]), lr, flg))
            for sd in SEEDS:
                out.append(f"runs/{s}/{trial} - short_s{sd} seed={sd} training.iterations={n} "
                           f"training.increment_steps={n} training.lr={lr:.4g}")
    for row in rows:
        print("{} {} steps {} min at {} -> N {} batch {} lr {:.3g} -> {:.3g} flagged seeds {}".format(*row))
    print("not rerun:\n  " + "\n  ".join(skipped))
    print(f"{len(rows)} cells, {len(out)} runs, {sum(r[4] for r in rows) * len(SEEDS)} steps")
    with open(os.path.join(HERE, "data", "short_rerun_args.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    json.dump([dict(zip(("sweep", "trial", "steps", "min_step", "n", "batch", "lr_search", "lr_law", "flagged"), r))
               for r in rows], open(os.path.join(HERE, "data", "short_rerun_cells.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
