"""loop_r step 30: U of forward='published' (loop_factor) against the one-loop truth, every one-loop process.

    python3 analysis/loop_r/published_check.py placed   # 2 -> 2: the placed forward points of data/forward_synth_all.json
    python3 analysis/loop_r/published_check.py save [--rows N]   # every one-loop pool's own events -> given/step30_events/, a CC CPU job
    python3 analysis/loop_r/published_check.py pools    # local, from those files -> data/published_pools.json
    python3 analysis/loop_r/published_check.py read     # k per limit, widths against the older U

U: 'run' = every V/B - U run so far (forward=True, soft_x0 0.7), 'amp' = forward='amplitude', 'pub' = 'published';
'pub-<part>' leaves one of its parts out. Placed: a, b = the L^2, L coefficients of V/B - U over the last two decades and
their errors (forward_synth.settle), std = the spread of V/B - U over all points. Pools: see pools() and slopes()."""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import loop_factor as LF  # noqa: E402
from loop_factor import _dot, loop_factor  # noqa: E402

DATA = os.path.join(HERE, "data")
US = {"run": True, "amp": "amplitude", "pub": "published"}
NEW = ("coll", "soft", "softq", "gap", "ff", "vp", "sud1", "yuk")
EVENTS = os.path.join(HERE, "given", "step30_events")      # gitignored


def us(p, pdg, cc, legs, mb=0.0):
    out = {}
    for tag, fw in US.items():
        parts = {}
        try:
            loop_factor(p, pdg, soft_x0=0.7, forward=fw, cc=cc, cc_legs=legs, parts=parts, mb=mb if tag == "pub" else 0.0)
        except (AssertionError, ValueError):
            if tag == "pub":
                raise
            continue             # an older U that refuses the process
        bc = {k: np.broadcast_to(np.asarray(v, float), (len(p),)) for k, v in parts.items()}
        out[tag] = sum(bc.values()) if bc else np.zeros(len(p))
    for k in NEW:
        if k in bc and np.any(bc[k]):
            out["pub-" + k] = out["pub"] - bc[k]
    return out, bc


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
            U, _ = us(p.reshape(len(p), -1), np.broadcast_to(np.asarray(e["pdg"]), (len(p), 4)),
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
    for n in [n for n in names if re.search(r"_nlo", n)] + HAND:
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


# loop_transfer_uudd's seven (recipes/ltu_mk_L22ddg.yaml and its target) and the hand-made processes with a top
HAND = ["ee_uu_nlo", "uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "uubar_ttbar_qcdborn_nlo", "gg_ttbar_nlo", "ee_ddg_nlo", "uubar_ddbarg_qcdborn_nlo",
        "udbar_tbbar_nlo", "ee_ttbarg_nlo", "ee_ttbar_nlo", "uubar_ttbarg_nlo", "udbar_tbbarg_nlo"]
SKIP = 1500      # the rows the draft was read on (`sample`); the rerun reads the others


def limit_class(pdg, name, i, j):
    """the class of a term of loop_factor.limit_terms: what splits into what, or what is soft"""
    t = lambda k: LF._massless_type(pdg[k]) or "a"
    if name == "gap":
        return "one gap" if len(i) < 3 else "two gaps"
    if name == "softq":
        return "soft q of q q~ g"
    if name == "soft":
        return f"soft g off {sum(LF._massless_type(x) is not None for x in pdg) - 1} coloured"
    a, b = t(i), t(j)
    return ("in" if i < 2 else "out") + " " + ("g*" if a == b == "q" else "q" if "q" in (a, b) else "g") + f" -> {a} {b}"


def slopes(p, pdg, s, col, M, vb, parts):
    """rule R2 (design_step30.txt): k and its bootstrap error of each limit's own term in V/B - (U without the limit terms), on
    the events nearest to that limit, its variable below 0.4 of its fade-out scale and its share above 0.8"""
    T = [t for t in LF.limit_terms(p, pdg, s, col, M) if t[0] != "ff"]
    if not T:
        return []
    base = vb - sum(v for k, v in parts.items() if k not in ("soft", "coll", "gap", "softq"))
    v = np.stack([t[3] / t[4] for t in T])
    near, out = v.argmin(0), []
    for a, t in enumerate(T):
        m = (near == a) & (v[a] < 0.4) & (1 / sum((v[a] / w) ** 2 for w in v) > 0.8)
        if m.sum() < 25 or np.ptp(t[5][m]) < 0.5:
            continue
        x, y, r = t[5][m], base[m], np.random.default_rng(0)
        f = lambda i: float(np.polyfit(x[i], y[i], 1)[0])
        out.append([limit_class(pdg, *t[:3]), str(t[1:3]), int(m.sum()), f(slice(None)),
                    float(np.std([f(r.integers(0, len(x), len(x))) for _ in range(100)])), float(np.std(y)), float(np.std(y - x))])
    return out


def registry():
    """every one-loop entry of the generator but the superseded v3_ ones, in the catalogue or made by hand"""
    import mg5_pipeline_final as mg
    return [n for n, c in mg.PROCESSES.items() if c.get("virt_base") and not n.startswith("v3_")]


def save(rows):
    """each one-loop pool's rows after the first SKIP (at most `rows`; test role, else val, else train) -> EVENTS/<name>.npz: momenta, V/B, colour
    correlations, b mass. Every later read (pools, slopes, figures, a changed U) is made from these files, never from another job. One PUBSAVE line a
    pool, errors included"""
    from analysis.loop_r.cat_loop_ready import pools_of
    from experiment import AmplitudeExperiment as E
    from tools.pool_physics import b_mass_of_pool
    os.makedirs(EVENTS, exist_ok=True)
    for n in registry():
        f = sorted(pools_of(n), key=lambda q: ["_test" in q, "_val" in q].index(True) if "_test" in q or "_val" in q else 2)
        if not f:
            print("PUBSAVE " + json.dumps({"name": n, "none": "no pool here"}), flush=True)
            continue
        try:
            x = np.load(f[0], mmap_mode="r")
            m0 = SKIP if len(x) > 4 * SKIP else 0
            m, P = min(m0 + rows, len(x)), (x.shape[1] - 1) // 5
            legs, cc = E._cc_born_of_pool(f[0], m)
            pdg = np.unique(np.asarray(x[m0:m, 4 * P:-1]).astype(int), axis=0)
            assert len(pdg) == 1, f"{len(pdg)} orders of particles in one pool"
            mb = b_mass_of_pool(f[0])
            d = dict(p=np.asarray(x[m0:m, :4 * P], float), pdg=pdg[0], vb=np.asarray(x[m0:m, -1], float) / E._born_of_pool(f[0], m)[m0:m, 0],
                     mb=np.nan if mb is None else mb)
            if cc is not None:
                d.update(cc=np.asarray(cc)[m0:], legs=np.asarray(legs))
            np.savez_compressed(os.path.join(EVENTS, n + ".npz"), **d)
            rec = {"name": n, "pool": os.path.basename(f[0]), "first": m0, "n": m - m0, "mb": mb}
        except Exception as ex:   # one pool that cannot be read is listed, the others go on
            rec = {"name": n, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
        print("PUBSAVE " + json.dumps(rec), flush=True)
    print("PUBSAVE_DONE")


def pools(rows=None):
    """from the files of save(), local: per pool, on up to `rows` events after the first SKIP: interquartile range and 5-95 % width of V/B and of V/B - U ('run', 'amp',
    'pub', and 'pub' without each of its parts), their medians in bins of sqrt(s_hat) and of the nearest limit's variable, and slopes()"""
    from analysis.loop_r.cat_loop_ready import iqr
    width = lambda v: [iqr(v), float(np.ptp(np.percentile(v, [5, 95])))]
    recs = []
    for f in sorted(os.listdir(EVENTS)):
        n = f[:-4]
        rec = {"name": n}
        try:
            d = np.load(os.path.join(EVENTS, f))
            p, vb, mb = d["p"], d["vb"], float(d["mb"])
            P, cc, legs = p.shape[1] // 4, d["cc"] if "cc" in d else None, [int(k) for k in d["legs"]] if "legs" in d else None
            pdg = np.tile(d["pdg"], (len(p), 1))
            if np.isnan(mb):       # the pool does not say: refused where U depends on it
                a, b = (us(p[:200], pdg[:200], None if cc is None else cc[:200], legs, m)[0]["pub"] for m in (0.0, 4.7))
                assert np.abs(a - b).max() < 1e-9, "U depends on the b's mass and the pool does not state it"
                mb = 0.0
            q = p.reshape(len(p), P, 4)
            s = _dot(q[:, 0] + q[:, 1], q[:, 0] + q[:, 1])
            U, parts = us(p, pdg, cc, legs, mb)
            rec.update(pdg=[int(k) for k in pdg[0]], n=len(p), mb=mb, vb=width(vb),
                       changed=float(np.abs(U["pub"] - U["run"]).max()) if "run" in U else None)
            eb = np.quantile(s, [0, 0.25, 0.5, 0.75, 1])
            if P == 4:        # the forward side's |s_X|/s_hat
                y = np.minimum(*LF._tu(q)) / s
            else:
                y = np.min([np.abs(2 * _dot(q[:, i], q[:, j])) / s for i in range(P) for j in range(max(i + 1, 2), P)], 0)
            yb = [0, 1e-3, 1e-2, 0.03, 0.1, 0.2, 0.35, 1]
            for t, u in U.items():
                r = vb - u
                rec[t] = {"w": width(r), "bins": [[float(np.sqrt(eb[a + 1])), yb[b + 1], int(k.sum()), float(np.median(r[k]))]
                                                  for a in range(4) for b in range(7)
                                                  for k in [(s >= eb[a]) & (s <= eb[a + 1]) & (y >= yb[b]) & (y < yb[b + 1])] if k.sum() > 50]}
            if "soft" in parts or "coll" in parts or "gap" in parts:
                pd = np.where(np.abs(pdg[0]) == 6, np.sign(pdg[0]) * LF.HEAVY, pdg[0])
                col, M = LF.cc_matrix(pd, cc, legs) if cc is not None else LF._heavy_matrix(pd, q) if LF.HEAVY in np.abs(pd) else LF.colour_matrix(pd)
                M = np.broadcast_to(M, (len(p),) + np.shape(M)[-2:])
                rec["slopes"] = slopes(q, pd, s, col, M, vb, parts)
        except Exception as ex:   # one pool that cannot be read is listed, the others go on
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
        recs.append(rec)
    json.dump(recs, open(os.path.join(DATA, "published_pools.json"), "w"))
    print(len(recs), "pools,", [(r["name"], r["error"]) for r in recs if "error" in r])


def read():
    """k per class of limit (named where |k - 1| > 0.5 beyond 2 sigma, either way), and the two widths of V/B - U over the older U's, every pool with either wider named"""
    R = [r for r in json.load(open(os.path.join(DATA, "published_pools.json"))) if "error" not in r]
    C = {}
    for r in R:
        for k in r.get("slopes", []):
            C.setdefault(k[0], []).append((r["name"], *k[1:]))
    for c, v in sorted(C.items()):
        k, w = np.array([x[3] for x in v]), np.array([1 / (x[4] ** 2 + 0.05 ** 2) for x in v])
        print(f"{c:22s} {len(v):3d} limits  k mean {(k * w).sum() / w.sum():.2f} median {np.median(k):.2f}  spread after/before "
              f"{np.exp(np.mean(np.log([x[6] / x[5] for x in v]))):.2f}  off: {[(x[0], round(x[3], 2), round(x[4], 2), x[2]) for x in v if abs(x[3] - 1) - 2 * x[4] > 0.5]}")
    for L in (4, 5):
        q = [(r["name"], *(r["pub"]["w"][i] / max(r["run"]["w"][i], 1e-12) for i in (0, 1))) for r in R
             if len(r["pdg"]) == L and "run" in r and r["changed"] > 1e-9 and r["run"]["w"][0] > 1e-9]
        print(f"2 -> {L - 2}: {len(q)} pools changed; median ratio of the interquartile range {np.median([x[1] for x in q]):.2f}, "
              f"of the 5-95 % width {np.median([x[2] for x in q]):.2f}; wider in either: "
              f"{[(a, round(b, 2), round(c, 2)) for a, b, c in sorted(q, key=lambda x: -x[1]) if max(b, c) > 1.02]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("recipe", nargs="?")
    ap.add_argument("--rows", type=int, default=20000)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.recipe, a.rows)
    elif a.cmd == "save":
        save(a.rows)
    else:
        globals()[a.cmd]()
