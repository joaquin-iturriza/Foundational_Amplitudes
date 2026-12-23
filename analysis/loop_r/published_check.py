"""loop_r step 30: U of forward='published' (loop_factor) against the one-loop truth, every one-loop process.

    python3 analysis/loop_r/published_check.py placed   # 2 -> 2: the placed forward points of data/forward_synth_all.json
    python analysis/loop_r/published_check.py pools recipes/catalog_v4_loops.yaml [--rows N]   # every pool's own events,
                                                     # test role (else val), a CC CPU job; prints one JSON line per pool
    python3 analysis/loop_r/published_check.py read     # the verdicts of both (data/published_{placed,pools}.json)
    python3 analysis/loop_r/published_check.py plot     # figs/published_left

U: 'run' = every V/B - U run so far (forward=True, soft_x0 0.7), 'amp' = forward='amplitude', 'pub' = 'published';
'pub-<part>' leaves one of its parts out. Placed: a, b = the L^2, L coefficients of V/B - U over the last two decades and
their errors (forward_synth.settle), std = the spread of V/B - U over all points. Pools: IQR and std of V/B - U, the
2-sigma bootstrap error of each ratio to 'amp', and, per limit variable (the smallest |s_ij|/s of a pair, |t_side|/s)
the medians of V/B - U in octaves of it."""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
from loop_factor import _dot, loop_factor  # noqa: E402

DATA = os.path.join(HERE, "data")
US = {"run": True, "amp": "amplitude", "pub": "published"}
NEW = ("coll", "vp", "sud1")


def us(p, pdg, cc, legs):
    out = {}
    for tag, fw in US.items():
        parts = {}
        loop_factor(p, pdg, soft_x0=0.7, forward=fw, cc=cc, cc_legs=legs, parts=parts)
        bc = {k: np.broadcast_to(np.asarray(v, float), (len(p),)) for k, v in parts.items()}
        out[tag] = sum(bc.values()) if bc else np.zeros(len(p))
    for k in NEW:
        if k in bc and np.any(bc[k]):
            out["pub-" + k] = out["pub"] - bc[k]
    return out


def placed():
    from analysis.loop_r import forward_synth as FS
    out = {}
    for key, e in sorted(json.load(open(FS.OUT_ALL)).items()):
        if "error" in e or "skip" in e:
            continue
        name, side = key.split(":")
        r0 = e["1000"]
        out[key] = {"pdg": e["pdg"], "masses": e["masses"],
                    "cls": FS.side_class(name, e["pdg"], side, cc=r0.get("cc"), legs=r0.get("cc_legs"))}
        for rs in [k for k in e if k.isdigit()]:
            r = e[rs]
            V = FS.V_MASSIVE if int(rs) == int(FS.SQRTS[-1]) and max(e["masses"]) > 0 else FS.V
            p, v = FS.events(float(rs), side, *e["masses"], V)
            assert np.allclose(v, r["v"])
            U = us(p.reshape(len(p), -1), np.broadcast_to(np.asarray(e["pdg"]), (len(p), 4)),
                   np.asarray(r["cc"]) if "cc" in r else None, r.get("cc_legs"))
            c0 = np.asarray(r["c0"], float)
            o = out[key][rs] = {}
            for t, u in U.items():
                dec = FS.coeffs(v, c0 - u, full=True)
                o[t] = {"std": float(np.std(c0 - u))}
                if len(dec) >= 2:
                    o[t].update(a=FS.settle(dec, 0), b=FS.settle(dec, 1))
    json.dump(out, open(os.path.join(DATA, "published_placed.json"), "w"))
    return out


def sample(recipe, rows):
    """each one-loop pool's first rows (momenta, V/B, colour correlations) as one line of base64 npz, for local reads"""
    import base64
    import io
    import yaml
    from analysis.loop_r.cat_loop_ready import pools_of
    from experiment import AmplitudeExperiment as E
    procs = yaml.safe_load(open(recipe))["processes"]
    names = list(procs) if isinstance(procs, dict) else [q["name"] for q in procs]
    for n in [n for n in names if re.search(r"_nlo", n)] + ["uubar_ddbarg_qcdborn_nlo"]:
        try:
            f = sorted(pools_of(n), key=lambda q: ["_test" in q, "_val" in q].index(True) if "_test" in q or "_val" in q else 2)
            x = np.load(f[0], mmap_mode="r")
            m = min(rows, len(x))
            P = (x.shape[1] - 1) // 5
            legs, cc = E._cc_born_of_pool(f[0], m)
            d = {"p": np.asarray(x[:m, :4 * P], float), "pdg": np.asarray(x[0, 4 * P:-1]).astype(int),
                 "vb": np.asarray(x[:m, -1], float) / E._born_of_pool(f[0], m)[:m, 0]}
            if cc is not None:
                d.update(cc=np.asarray(cc), legs=np.asarray(legs))
            b = io.BytesIO()
            np.savez_compressed(b, **d)
            print(f"PUBSAMPLE {n} " + base64.b64encode(b.getvalue()).decode(), flush=True)
        except Exception as ex:   # one pool that cannot be read is listed, the others go on
            print(f"PUBSAMPLE_ERR {n} {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    print("PUBSAMPLE_DONE")


def pools(recipe, rows):
    import yaml
    from analysis.loop_r.cat_loop_ready import iqr, pools_of
    from experiment import AmplitudeExperiment as E
    procs = yaml.safe_load(open(recipe))["processes"]
    names = list(procs) if isinstance(procs, dict) else [q["name"] for q in procs]
    for n in [n for n in names if re.search(r"_nlo", n)] + ["uubar_ddbarg_qcdborn_nlo"]:
        f = sorted(pools_of(n), key=lambda q: ["_test" in q, "_val" in q].index(True) if "_test" in q or "_val" in q else 2)
        rec = {"name": n}
        try:
            if not f:
                raise FileNotFoundError("no pool")
            x = np.load(f[0], mmap_mode="r")
            m = min(rows, len(x))
            P = (x.shape[1] - 1) // 5
            legs, cc = E._cc_born_of_pool(f[0], m)
            pdg = np.asarray(x[:m, 4 * P:-1]).astype(int)
            p = np.asarray(x[:m, :4 * P], float)
            vb = np.asarray(x[:m, -1], float) / E._born_of_pool(f[0], m)[:m, 0]
            U = us(p, pdg, cc, legs)
            q = p.reshape(m, P, 4)
            s = _dot(q[:, 0] + q[:, 1], q[:, 0] + q[:, 1])
            y = np.min([np.abs(2 * _dot(q[:, i], q[:, j])) / s for i in range(P) for j in range(max(i + 1, 2), P)], 0)
            octv = np.floor(np.log2(np.clip(y, 1e-12, 1))).astype(int)
            rng = np.random.default_rng(0)
            idx = [rng.integers(0, m, m) for _ in range(100)]
            rec.update(pool=os.path.basename(f[0]), pdg=[int(k) for k in pdg[0]], n=m, vb_iqr=iqr(vb))
            for t, u in U.items():
                r = vb - u
                rec[t] = {"iqr": iqr(r), "std": float(r.std()), "changed": float(np.abs(u - U["amp"]).max()),
                          "med": {str(o): [float(np.median(r[octv == o])), int((octv == o).sum())]
                                  for o in np.unique(octv) if (octv == o).sum() > 50}}
                if t != "amp":
                    d = [[iqr(r[i]) / max(iqr((vb - U["amp"])[i]), 1e-300), r[i].std() / max((vb - U["amp"])[i].std(), 1e-300)]
                         for i in idx]
                    rec[t]["ratio_err2"] = (2 * np.std(d, 0)).tolist()
        except Exception as ex:   # one pool that cannot be read is listed, the others go on
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
        print("PUBCHECK " + json.dumps(rec), flush=True)
    print("PUBCHECK_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("recipe", nargs="?")
    ap.add_argument("--rows", type=int, default=50000)
    a = ap.parse_args()
    if a.cmd in ("pools", "sample"):
        globals()[a.cmd](a.recipe, a.rows)
    else:
        globals()[a.cmd]()
