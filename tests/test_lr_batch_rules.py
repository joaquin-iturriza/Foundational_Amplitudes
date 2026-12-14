"""lr_batch.rules() never fits B_eff and D_train together when they are tied (hp_defaults, 2026-12-14: the fine-tune
Muon WSD rule took t, t2, D and B on 25 searches where B_eff = D_train / 2 for all but one, and returned lr 33 at
3000 steps)."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "hp_defaults"))
import lr_batch as LB


def test_tied_batch_and_data_not_fitted_together():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(25):
        D = float(10 ** rng.uniform(2, 5)); t = float(10 ** rng.uniform(3.25, 3.95))
        rows.append({"setting": "fine-tune", "setup_label": "Muon, WSD, het. loss", "batchsize": LB.PROTOCOL_B,
                     "t_steps": t, "D_per_proc": D, "D_total": D if i else 1e6,   # one search at the protocol batch
                     "eff": float(10 ** (-2.2 + 0.1 * np.log10(D) + (0 if i else 0.8) + rng.normal(0, 0.15)))})
    (f,) = LB.rules(rows)
    assert not {"B", "D"} <= set(f["terms"]), f["terms"]
    assert all(1e-4 < v < 1e-1 for v in f["lr_at"].values()), f["lr_at"]


if __name__ == "__main__":
    test_tied_batch_and_data_not_fitted_together()
    print("ok")
