"""Which phase space a two-loop D_train cell trains on (plan kit_twoloop_data): per grid-ordered file
(tools/kit_hardps.GRID_ORDERED) and D_train, the sqrt(s) of every training row as the runs before ef7d72cf7 read them
(bulk_train's first D rows, file order) and as they read them now (the first D of a fixed permutation), beside every
bulk_test point. Reads the files locally; outputs only under backups/ (gitignored, D808/D809).

    DATA_DIR=backups/kit_2026-12-04 python3 analysis/kit_twoloop/order_read.py
"""
import json, os, sys

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import kit_hardps as kh  # noqa: E402

OUT = os.path.join(ROOT, "backups", "kit_2026-12-04", "order_read")
FILES = [("ho_gg_tt", r"$gg\to t\bar t$", [100, 316, 1000, 2000]),
         ("ho_uu_tt", r"$q\bar q\to t\bar t$", [100, 316, 1000, 2000]),
         ("ho_gg_hh", r"$gg\to HH$", [100, 316, 1000, 3162, 5000])]


def sqrts(p):
    return p[:, 0, 0] + p[:, 1, 0]   # the beams' energies in the centre-of-mass frame


def main():
    recs = []
    for i, (stem, _, Ds) in enumerate(FILES):
        with h5py.File(kh.h5_path(stem), "r") as f:
            tr = sqrts(f["bulk_train/bulk/momenta"][:])
            te = sqrts(f["bulk_test/bulk/momenta"][:])
        perm = kh.bulk_order(stem, tr.size)
        for D in Ds:
            recs += [{"panel": i, "arm": "file", "x": D / 1.12, "y": float(v)} for v in tr[:D]]
            recs += [{"panel": i, "arm": "perm", "x": float(D), "y": float(v)} for v in tr[perm[:D]]]
            recs += [{"panel": i, "arm": "test", "x": D * 1.12, "y": float(v)} for v in te]
    spec = {"kind": "panels", "out": os.path.join(OUT, "train_rows_sqrts"), "records": recs, "xscale": "log",
            "yscale": "log", "xlabel": r"$D_{\rm train}$", "ylabel": r"$\sqrt{\hat s}$ [GeV]",
            "panels": [{"label": lab} for _, lab, _ in FILES], "legend_panel": 0, "legend": "upper left",
            "panel_loc": "lower right",
            "arms": {"file": {"label": "train, file order", "color": "vermillion", "marker": "_", "line": ""},
                     "perm": {"label": "train, permuted", "color": "blue", "marker": "_", "line": ""},
                     "test": {"label": "test", "color": "grey", "marker": "_", "line": ""}}}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "train_rows_sqrts.spec.json")
    json.dump(spec, open(path, "w"))
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "tools", "plot.py"), path])


if __name__ == "__main__":
    main()
