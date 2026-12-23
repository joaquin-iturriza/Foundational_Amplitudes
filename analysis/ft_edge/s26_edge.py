"""ft_edge step 26 A, the reads made before any run (step26_design.txt): are the large single-event errors of
one-loop e+e- -> t t~ events outside the convex hull of the seed's own 3162 training events in (sqrt(s), cos theta_t)?
With a polynomial fitted to the same events (no network) beside the networks' outputs at k = T (laststep.py's). No GPU.
    on CC:   python3 analysis/ft_edge/s26_edge.py dump      prints one base64 line (the pool's sqrt(s), cos, ln(V/B))
    locally: site run ccin2p3 FA --item ft_edge -- '...dump' | python3 analysis/ft_edge/s26_edge.py save  -> data/s26_pool.npz
             site run ... -- 'python3 analysis/ft_edge/laststep.py dump <KS>' | python3 analysis/ft_edge/s26_edge.py save-steps -> data/s26_steps.npz (step 21's outputs on the val events along the kept steps)
             python3 analysis/ft_edge/s26_edge.py           -> data/s26_edge_prior.json, data/s26_hull_rows.json (pool rows)
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ, STEPS, TAG = os.path.join(HERE, "data", "s26_pool.npz"), os.path.join(HERE, "data", "s26_steps.npz"), "S26POOL "
N_POOL, D, DEG, MT = 50000, 3162, 12, 173.0
BMIN, BMAX = (np.sqrt(1 - (2 * MT / v) ** 2) for v in (361.0, 1001.0))   # the pool's sqrt(s) range, 362 to 1000 GeV, with room


def pool_file():
    """the training pool's own file (CC): sqrt(s), cos theta_t, ln(V/B) and the top's velocity, in pool-row order"""
    p = os.path.join(os.environ.get("AMP_CACHE", "/sps/lpnhe/jiturrizaramirez01/tmp/amp_data_cache"), "ee_ttbar_nlo_362-1000GeV_train_amplitudes")
    a, b = np.load(p + ".npy"), np.load(p + ".born.npy")
    assert (a[0, 16:20] == [11, -11, 6, -6]).all() and len(a) == N_POOL
    k = np.linalg.norm(a[:, 9:12], axis=1)
    return {"q": np.sqrt((a[:, 0] + a[:, 4]) ** 2 - (a[:, 3] + a[:, 7]) ** 2), "c": a[:, 11] / k, "l": np.log(np.abs(a[:, -1]) / np.abs(b)), "beta": k / a[:, 8]}


def dump():
    f = io.BytesIO()
    np.savez_compressed(f, **pool_file())
    print(TAG + base64.b64encode(f.getvalue()).decode())


KS = (4, 12, 40, 120, 368, 1144, 3540, 7528, 15996, 23320, 34000)


def save(name=NPZ):
    line = next(x for x in sys.stdin if x.startswith((TAG, "LASTSTEP ")))
    open(name, "wb").write(base64.b64decode(line.split(" ", 1)[1]))


def draw(seed):
    """the seed's training rows, in the order drawn (experiment._train_rows sorts them)"""
    return np.random.default_rng(seed).permutation(N_POOL)[:D]


def plane(q, c):
    return np.c_[(np.asarray(q) - 362) / 638, c]


def outside(rows, pool, q, c):
    """which events (q, c) lie outside the hull of the pool rows `rows`"""
    from scipy.spatial import Delaunay
    return Delaunay(plane(pool["q"][rows], pool["c"][rows])).find_simplex(plane(q, c)) < 0


def poly(rows, pool, q, c):
    from numpy.polynomial import chebyshev as C
    x = lambda s: 2 * (np.sqrt(1 - (2 * MT / s) ** 2) - BMIN) / (BMAX - BMIN) - 1
    F = lambda s, u: (C.chebvander(x(s), DEG)[:, :, None] * C.chebvander(u, DEG)[:, None, :]).reshape(len(s), -1)
    return F(q, c) @ np.linalg.lstsq(F(pool["q"][rows], pool["c"][rows]), pool["l"][rows], rcond=None)[0]


def filled(seed, add):
    """the draw with the rows `add` in it, each in place of the last-drawn event that is not one of them
    (experiment._train_rows under data.train_rows_add)"""
    p = draw(seed)
    new = np.setdiff1d(add, p)
    out = np.where(~np.isin(p, add))[0][-len(new):] if len(new) else []
    return np.concatenate([np.delete(p, out), new])


def sets(seed, pool, hull, q, c):
    """the design's sets over events (q, c), masks: O split in O_ang and O_end, mid (inside the unchanged hull), in99 the same at the angular end"""
    o0 = outside(draw(seed), pool, q, c)
    o, e = o0 & ~outside(filled(seed, hull), pool, q, c), np.abs(c) > 0.99
    return {"O_ang": o & e, "O_end": o & ~e, "mid": ~o0 & (np.abs(c) < 0.5), "in99": ~o0 & e}


def main():
    from scipy.spatial import ConvexHull
    import laststep
    pool = {k: v.astype(float) for k, v in np.load(NPZ).items()}
    hull = np.sort(ConvexHull(plane(pool["q"], pool["c"])).vertices)
    json.dump([int(i) for i in hull], open(os.path.join(HERE, "data", "s26_hull_rows.json"), "w"))
    ev, (q, c, l, _), _ = laststep.events()
    m2, edge, mid = lambda r: float(np.mean(r ** 2)), np.abs(c) > 0.99, np.abs(c) < 0.5
    out = {"n_hull": len(hull), "val_outside_pool_hull": int(outside(np.arange(N_POOL), pool, q, c).sum()), "seeds": {}}
    lr = {}
    for s in range(42, 48):
        o, d = outside(draw(s), pool, q, c), out["seeds"].setdefault(s, {})
        r0, r1 = poly(draw(s), pool, q, c) - l, poly(filled(s, hull), pool, q, c) - l
        d.update(n_out=int(o.sum()), max_abs_cos=float(np.abs(pool["c"][draw(s)]).max()), swapped=int(len(np.setdiff1d(hull, draw(s)))),
                 poly={"m2": m2(r0), "m2_filled": m2(r1), "med": float(np.median(np.abs(r0))), "max": float(np.abs(r0).max()),
                       "edge_over_all": float(np.median(np.abs(r0[edge])) / np.median(np.abs(r0))), "worst5": [int(i) for i in np.argsort(-np.abs(r0))[:5]]})
        for a in ("S", "SPatS", "LP"):
            if s - 42 < len(ev[a]):
                r = ev[a][s - 42]
                d[a] = {"share_out": float((r[o] ** 2).sum() / (r ** 2).sum()), "rise_inside": float(np.median(np.abs(r[edge & ~o])) / np.median(np.abs(r[mid]))),
                        "worst5": [int(i) for i in np.argsort(-np.abs(r))[:5]]}
                lr.setdefault(a, []).append((m2(r[~o]), m2(r[o]), m2(r)))
    for j, n in enumerate(("inside", "outside", "all")):
        x, y = (np.log([t[j] for t in lr[a][:3]]) for a in ("LP", "SPatS"))   # seeds 42-44 in both
        out["LP_over_SPatS_m2_" + n] = [float(np.exp(x.mean() - y.mean())), float(np.exp(2 * np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 3)))]
    z, along = np.load(STEPS), {}
    for r in json.load(open(os.path.join(HERE, "data", "step21_runs.json"))):
        if r["seed"] < 45 and r["arm"] in ("S", "SPatS", "LP", "C"):
            v, m = np.abs(z[r["run_dir"].split("/")[-1] + "/r"].astype(float)), sets(r["seed"], pool, hull, q, c)
            along.setdefault(r["arm"], []).append({n: np.log(v[:, w] + 1e-12).mean(1) for n, w in m.items()})
    out["along"] = {"steps": KS, **{a: {n: [float("%.3g" % x) for x in np.exp(np.mean([d[n] for d in v], 0))] for n in v[0]} for a, v in along.items()}}
    json.dump(out, open(os.path.join(HERE, "data", "s26_edge_prior.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    {"dump": dump, "save": save, "save-steps": lambda: save(STEPS)}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
