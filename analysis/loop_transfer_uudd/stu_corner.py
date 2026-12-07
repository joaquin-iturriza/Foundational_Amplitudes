"""Corner plot of the one-loop pools in s, t, u with V/B and V/B - U (plan loop_transfer_uudd step 32; Joaquin
2026-12-07 17:22, D876: "Can you do a corner plot of the distributions of 2 to 2 1 loop data in terms of s t and u after
doing V/B (and maybe V/B-U) to see if there is anything to transfer?").

Pools: the parent ltu_pre_vb_L22's five one-loop 2->2 pools (recipes/ltu_mk_L22.yaml) and the u u~ -> d d~ g target
(recipes/transfer_probe_uubar_ddbarg_qcdborn_nlo.yaml), their test role (5000 events each), the exact files
datagen.pool_path names. Per event, rows in pool order (beams first): s_hat = (p1+p2)^2, t = (p1-p3)^2, u = (p1-p4)^2
(p3, p4 the first two final legs: d d~ in the target), V/B from the pool's Born sidecar, U = loop_factor's U with the
flags of the V/B - U runs (forward true, soft_x0 0.7; the target's colour correlations from its .cc_born.npy sidecar).

    python analysis/loop_transfer_uudd/stu_corner.py read    # on CC, as a CPU job: site run --job ccin2p3 FA -- ...
    python analysis/loop_transfer_uudd/stu_corner.py plot    # locally, from data/stu_corner.npz
"""
import base64
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
NPZ = os.path.join(HERE, "data", "stu_corner.npz")
PARENT_SPEC, TARGET_SPEC = "recipes/ltu_mk_L22.yaml", "recipes/transfer_probe_uubar_ddbarg_qcdborn_nlo.yaml"
LAB = {"ee_uu_nlo": r"$e^+e^-\to u\bar u$", "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$",
       "uubar_ZZ_nlo": r"$u\bar u\to ZZ$", "uubar_ttbar_qcdborn_nlo": r"$u\bar u\to t\bar t$",
       "gg_ttbar_nlo": r"$gg\to t\bar t$", "uubar_ddbarg_qcdborn_nlo": r"$u\bar u\to d\bar d g$"}


def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def read():
    import yaml
    import datagen
    from loop_factor import loop_factor
    out, info = {}, {}
    for spec in (PARENT_SPEC, TARGET_SPEC):
        for pr in yaml.safe_load(open(os.path.join(ROOT, spec)))["processes"]:
            name = pr["name"]
            f = datagen.pool_path(name, *pr["sqrts"], "test", spec=os.path.join(ROOT, spec))
            assert os.path.exists(f), f"no test pool {f}"
            a = np.load(f, mmap_mode="r")
            n = (a.shape[1] - 1) // 5
            p = np.asarray(a[:, :4 * n], np.float64).reshape(len(a), n, 4)
            pdg = np.asarray(a[:, 4 * n:5 * n])
            V = np.asarray(a[:, -1], np.float64)
            bp = f[:-4] + ".born.npy"
            assert os.path.exists(bp), f"no Born sidecar {bp}"
            B = np.load(bp).astype(np.float64)
            assert len(B) == len(V), f"{bp}: {len(B)} rows, pool {len(V)}"
            s = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
            t = dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])
            u = dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3])
            cp = f[:-4] + ".cc_born.npy"
            cc, legs = (None, None)
            if os.path.exists(cp):
                cc, legs = np.load(cp), json.load(open(cp + ".json"))["legs"]
            parts = {}
            try:
                loop_factor(p.reshape(len(p), -1), pdg, soft_x0=0.7, forward=True, cc=cc, cc_legs=legs, parts=parts)
                U = sum(np.broadcast_to(np.asarray(v, np.float64), V.shape) for v in parts.values()) if parts \
                    else np.zeros_like(V)
                uerr = None
            except (ValueError, AssertionError) as e:   # no closed form and no sidecar: U unknown, not zero
                U, uerr = np.full_like(V, np.nan), str(e)
            out[name] = np.stack([s, t / s, u / s, V / B, U], 1).astype(np.float32)
            info[name] = {"file": os.path.basename(f), "n": int(len(V)), "cc_sidecar": cc is not None,
                          "U_terms": sorted(parts), "U_error": uerr, "pdg": [int(x) for x in pdg[0]]}
    buf = io.BytesIO()
    np.savez_compressed(buf, info=json.dumps(info), **out)
    print("STUCORNER_INFO", json.dumps(info))
    print("STUCORNER", base64.b64encode(buf.getvalue()).decode())


if __name__ == "__main__":
    {"read": read}[sys.argv[1]]()
