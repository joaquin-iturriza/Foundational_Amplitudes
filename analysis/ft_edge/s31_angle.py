"""ft_edge step 31, part D: the parent's own ln r against cos(theta_t) on the test events of tree-level e+e- -> t t~ (step31_design.txt), with one-loop V/B's
fine-tunes (step 26's pool read, data/s26_pool.npz) beside.
    python3 analysis/ft_edge/s31_angle.py dump          on CC, after the read job: one base64 line (sqrt(s), cos, ln r)
    ... | python3 analysis/ft_edge/s31_angle.py save    -> data/s31_angle.npz
    python3 analysis/ft_edge/s31_angle.py               -> data/s31_angle.json, the label printed
    python3 analysis/ft_edge/s31_angle.py self-test
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
NPZ, TAG = os.path.join(DATA, "s31_angle.npz"), "S31ANGLE "
END, NMIN, NBOOT, QS = 0.98, 30, 1000, (362.0, 1000.0)   # source: the design, part D


def kinematics(a):
    """sqrt(s) and cos of the angle between leg 0 (the e- of e- e+ -> t t~) and leg 2 (the top) in the centre of mass, from invariants"""
    p = a[:, :16].astype(float).reshape(len(a), 4, 4)
    dot = lambda x, y: x[:, 0] * y[:, 0] - (x[:, 1:] * y[:, 1:]).sum(1)
    s = 2 * dot(p[:, 0], p[:, 1])
    return np.sqrt(s), (1 - 4 * dot(p[:, 0], p[:, 2]) / s) / np.sqrt(1 - 4 * dot(p[:, 2], p[:, 2]) / s)


def dump(path=None):
    z = np.load(path or os.path.join(os.environ["SCRATCH"], "ftedge_s31_angle", "v4_epem_ttx.npz"))
    assert str(z["split"]) == "test" and len(z["q"]) == len(z["t"]) == len(z["pool_row"]) == 10000, "not the 10^4 test events with their pool rows"
    a = np.load(str(z["pool"]))[z["pool_row"]]
    assert (a[:, 16:20] == [11, -11, 6, -6]).all()
    # the rows are the scored events: ln|M|^2 is the pool's last column's
    d = np.log(np.abs(a[:, -1].astype(float))) - z["t"]
    assert np.ptp(d) < 1e-2, f"the pool rows are not the scored events (ln|M|^2 off by {np.ptp(d):.2g})"
    q, c = kinematics(a)
    f = io.BytesIO()
    np.savez_compressed(f, q=q, c=c, lnr=z["q"].astype(float) - z["t"])
    print(TAG + base64.b64encode(f.getvalue()).decode())


def ends(c, r, seed=0):
    """R = gm |ln r| at cos < -END over cos > END, its 95% bootstrap interval, each end over |cos| < 0.5"""
    l, (b, f, m) = np.log(np.abs(r) + 1e-12), (c < -END, c > END, np.abs(c) < 0.5)
    out = {"n_back": int(b.sum()), "n_fwd": int(f.sum()), "n_mid": int(m.sum())}
    if not (b.any() and f.any() and m.any()):
        return out
    out.update(R=float(np.exp(l[b].mean() - l[f].mean())), back_over_mid=float(np.exp(l[b].mean() - l[m].mean())), fwd_over_mid=float(np.exp(l[f].mean() - l[m].mean())))
    g, x = np.random.default_rng(seed), []
    for _ in range(NBOOT):
        i = g.integers(len(c), size=len(c))
        if b[i].any() and f[i].any():
            x.append(l[i][b[i]].mean() - l[i][f[i]].mean())
    out["R95"] = [float(v) for v in np.exp(np.quantile(x, (0.025, 0.975)))]
    return out


def label(e):
    if min(e["n_back"], e["n_fwd"]) < NMIN:
        return "no label: fewer than 30 events at an end"
    lo, hi = e["R95"]
    return ("the parent is worse at the same end as the fine-tune: consistent with an inherited end" if lo > 1 else
            "the parent is worse at the other end" if hi < 1 else "no asymmetry of the parent resolved")


def finetunes(arm="LP"):
    """the same on one-loop V/B's fine-tunes (LP; SPatS: from scratch at the parent's standardization; 34000 steps), per seed on the pool events outside its draw"""
    import s26_edge as E, s26_read as R
    c, out = np.load(E.NPZ)["c"].astype(float), {}
    for (a, s), rd in R.runs().items():
        f = os.path.join(R.OUT, R.name(rd) + "_pool.npz")
        if a == arm and os.path.exists(f):
            z = np.load(f); new = np.ones(E.N_POOL, bool); new[E.draw(s)] = False
            out[s] = ends(c[new], z["lnr"][list(z["steps"]).index(R.T)].astype(float)[new])
    return out


def along():
    """R at each stored pool read (steps 4, 3540, 23320, 34000), one-loop t t~ at 34000 steps: geometric mean over seeds, band exp(2 se), range; read after the data, no label.
    Step 4 stands for the start: the output layer fitted on the run's own events, moved by four steps of the warmup"""
    import s26_edge as E, s26_read as R
    c, by = np.load(E.NPZ)["c"].astype(float), {}
    for (a, s), rd in R.runs().items():
        f = os.path.join(R.OUT, R.name(rd) + "_pool.npz")
        if a in ("LP", "SPatS") and os.path.exists(f):
            z = np.load(f); new = np.ones(E.N_POOL, bool); new[E.draw(s)] = False
            for k, r in zip(z["steps"], z["lnr"]):
                l = np.log(np.abs(r.astype(float)[new]) + 1e-12); x = c[new]
                by.setdefault(a, {}).setdefault(int(k), []).append(l[x < -END].mean() - l[x > END].mean())
    return {a: {k: {"R": float(np.exp(np.mean(v))), "b": float(np.exp(2 * np.std(v, ddof=1) / len(v) ** .5)), "lo": float(np.exp(min(v))), "hi": float(np.exp(max(v))), "n": len(v)} for k, v in d.items()} for a, d in by.items()}


def main():
    z = np.load(NPZ); w = (z["q"] > QS[0]) & (z["q"] < QS[1])
    out = {"target_range": ends(z["c"][w], z["lnr"][w]), "full_range": ends(z["c"], z["lnr"]), "finetunes": finetunes(), "scratch": finetunes("SPatS"), "along": along()}
    out["label"] = label(out["target_range"])
    json.dump(out, open(os.path.join(DATA, "s31_angle.json"), "w"), indent=1)
    print(json.dumps(out))


def self_test():
    g = np.random.default_rng(1)
    c = np.r_[np.full(200, -.995), np.full(200, .995), g.uniform(-.4, .4, 600)]; r = np.exp(g.normal(size=1000)) * 1e-3
    assert "no asymmetry" in label(ends(c, r)) and "same end" in label(ends(c, np.where(c < -END, 5 * r, r))) and "other end" in label(ends(c, np.where(c > END, 5 * r, r)))
    assert "no label" in label(ends(c[190:], r[190:]))
    E, k, x, m = 250., np.sqrt(250**2 - 173**2), .3, 173.; s = np.sqrt(1 - x * x)
    q, y = kinematics(np.array([[E, 0, 0, E, E, 0, 0, -E, E, k * s, 0, k * x, E, -k * s, 0, -k * x]]))
    assert abs(q[0] - 500) < 1e-6 and abs(y[0] - x) < 1e-9
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["save"]:
        b = base64.b64decode(next(x for x in sys.stdin if x.startswith(TAG)).split(" ", 1)[1])
        open(NPZ, "wb").write(b)
    else:
        {"dump": dump, "self-test": self_test}.get((sys.argv[1:] or [""])[0], main)()
