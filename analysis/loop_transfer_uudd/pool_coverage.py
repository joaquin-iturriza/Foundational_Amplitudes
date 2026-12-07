"""Soft and collinear coverage of the one-loop u u~ -> d d~ g pool (plan loop_transfer_uudd step 29, Kraemer (5)).

Per event, in the partonic frame the pool is stored in (beams along z, rows [u, u~, d, d~, g]):
  y_min   min over final pairs of s_ij / s_hat                       (final-final collinear / soft)
  y_ig    min over the two beams a of 2 p_a.p_g / s_hat              (initial-state collinear gluon)
  x_g     E_g / sqrt(s_hat)                                          (soft gluon)
  dR_g    min Delta R(g, d or d~)                                    (final-state collinear gluon)
and how close each sits to what the generation cuts allow per event (mg5_pipeline_final.FIDUCIAL_CUTS: pT > 10 GeV,
|cos theta| < 0.9, Delta R > 0.4, pair mass > 10 GeV): the pair-mass floor gives y_ij >= 100/s_hat, the pT floor
E_g >= pT_g >= 10 GeV, the Delta R floor 0.4.

    python analysis/loop_transfer_uudd/pool_coverage.py [--out analysis/loop_transfer_uudd/data/pool_coverage.json]
Runs where the pools are (CC; a CPU job: site run --job).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import datagen  # noqa: E402
from mg5_pipeline_final import FIDUCIAL_CUTS  # noqa: E402

NAME, WIN, NP = "uubar_ddbarg_qcdborn_nlo", "25-1000", 5
QS = [0.001, 0.01, 0.1, 0.5, 0.9]


def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def eta_phi(p):
    pt = np.hypot(p[..., 1], p[..., 2])
    return np.arcsinh(p[..., 3] / pt), np.arctan2(p[..., 2], p[..., 1]), pt


def measures(rows):
    P = np.asarray(rows)[:, :4 * NP].reshape(-1, NP, 4)
    s = dot(P[:, 0] + P[:, 1], P[:, 0] + P[:, 1])
    fin = [2, 3, 4]
    y = np.stack([2 * dot(P[:, i], P[:, j]) / s for i, j in ((2, 3), (2, 4), (3, 4))], 1)   # massless finals
    y_ig = np.minimum(2 * dot(P[:, 0], P[:, 4]), 2 * dot(P[:, 1], P[:, 4])) / s
    eg, pg, ptg = eta_phi(P[:, 4])
    dR = []
    for q in (2, 3):
        e, p, _ = eta_phi(P[:, q])
        dphi = np.angle(np.exp(1j * (pg - p)))
        dR.append(np.hypot(eg - e, dphi))
    assert np.allclose(P[:, 0, 1:3], 0, atol=1e-6 * np.sqrt(s)[:, None]), "beams not along z"
    return {"s_hat": s, "y_min": y.min(1), "y_ig": y_ig, "x_g": P[:, 4, 0] / np.sqrt(s), "pT_g": ptg,
            "dR_g": np.minimum(*dR), "y_floor": FIDUCIAL_CUTS["m_min"] ** 2 / s,
            "x_floor": FIDUCIAL_CUTS["pt_min"] / np.sqrt(s)}


def summary(m):
    out = {"n": int(len(m["s_hat"]))}
    for k in ("y_min", "y_ig", "x_g", "dR_g", "pT_g"):
        out[k] = {f"q{q:g}": float(np.quantile(m[k], q)) for q in QS} | {"min": float(m[k].min())}
    # how close to the per-event cut edge: the measure over its floor
    out["y_min_over_floor"] = {f"q{q:g}": float(np.quantile(m["y_min"] / m["y_floor"], q)) for q in QS}
    out["x_g_over_floor"] = {f"q{q:g}": float(np.quantile(m["x_g"] / m["x_floor"], q)) for q in QS}
    out["share_within_2x_of_edge"] = {
        "pair_mass_lt_20GeV": float(np.mean(m["y_min"] < 4 * m["y_floor"])),
        "pT_g_lt_20GeV": float(np.mean(m["pT_g"] < 2 * FIDUCIAL_CUTS["pt_min"])),
        "dR_g_lt_0.8": float(np.mean(m["dR_g"] < 2 * FIDUCIAL_CUTS["dr_min"])),
    }
    out["log10_y_min_hist"] = np.histogram(np.log10(m["y_min"]), bins=np.arange(-6, 0.01, 0.25))[0].tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/loop_transfer_uudd/data/pool_coverage.json")
    ap.add_argument("--spec", default=None,
                    help="the pool's recipe yaml (its sampling names the file: recipes/ltu_uuddg_pools.yaml for the "
                         "_smix pool); absent, the flat pool")
    ap.add_argument("--name", default=NAME, help="the pool's process (rows [beam, beam, q, q~, g], as the target's: "
                    "ee_ddg_nlo for step 40's parent pool)")
    a = ap.parse_args()
    res = {"src": "analysis/loop_transfer_uudd/pool_coverage.py", "cuts": FIDUCIAL_CUTS,
           "log10_y_bins": np.arange(-6, 0.01, 0.25).tolist()}
    for role in ("train", "val", "test"):
        # the exact file the generator writes (a glob matched the flat and the _smix pool alike)
        f = datagen.pool_path(a.name, *WIN.split("-"), role, spec=a.spec)
        if not os.path.exists(f):
            print(f"POOL_COVERAGE {role} MISSING {f}"); continue
        res[role] = summary(measures(np.load(f, mmap_mode="r"))) | {"file": os.path.basename(f)}
        print("POOL_COVERAGE", role, json.dumps(res[role]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
