"""kit_benchmark step 44, before submission (kit44_design.txt): what the massive antenna F_m/2 (experiment.massive_antenna_log) leaves
the network to learn in e+e- -> t t~ g, against R's massless one, without training.

  top        fall of ln F from 1 - cos theta_tg = 0.08 to the deepest bin, x in [0.25, 0.35]: F_m at m_t, F_m's m = 0 form on the
             same events, R's s^2/(s_tg s_t~g): the mass terms, not the hard-emission terms, take the fall out
  soft, threshold   range over the bins (highest less lowest) of ln|M|^2 - ln F, medians per bin, F = R's and F_m/2
  many       the form for any number of gluons and lines: R's sum over chains, each chain times C_k for every gluon k beside a
             massive end, a and b its neighbours in the chain, Q^2 = (p_a + p_k + p_b)^2:
               C_k = [Q^2 (s_ab - m_a^2 s_kb/s_ak - m_b^2 s_ak/s_kb) + (s_ak^2 + s_kb^2)/2] / Q^4
             "one": it is F_m/2 for one pair and one gluon (largest relative difference); a chain with no massive end keeps R's value.
             "two": on t t~ g g it is positive, its lowest value over R's chain sum. Nothing trains on it.

    python3 analysis/kit_benchmark/kit44_check.py   # JSON last line"""
import itertools, json, os, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, os.path.join(H, "..", ".."), os.path.join(H, "..", "..", "tools")]
from experiment import massive_antenna_log  # noqa: E402
from kit_ttg import M_TOP, PDGS, SQRTS, bulk, dot, from_pair_frame, from_top_angle  # noqa: E402
from seed_bars import load  # noqa: E402

M, S, N = M_TOP, SQRTS ** 2, 20000


def logs(ev):
    a, b = 2 * dot(ev[:, 2], ev[:, 4]), 2 * dot(ev[:, 3], ev[:, 4])
    return {"R": np.log(S ** 2 / (a * b)), "F_m": massive_antenna_log("fa_ee_ttg", PDGS, ev),
            "F_m0": np.log(((S - a) ** 2 + (S - b) ** 2) / (2 * a * b))}


def many(ev, i, j, gl):
    """the chains of one line i, j with the gluons gl, over R's s^(n+1)/(s_i1 ... s_nj): (with C_k, without)"""
    p2 = lambda k: dot(ev[:, k], ev[:, k]) * (k in (2, 3))
    s = lambda a, b: 2 * dot(ev[:, a], ev[:, b])
    out = np.zeros((2, len(ev)))
    for o in itertools.permutations(gl):
        c = (i,) + o + (j,)
        r = S ** (len(gl) + 1) / np.prod([s(a, b) for a, b in zip(c[:-1], c[1:])], axis=0)
        out[1] += r
        for a, k, b in zip(c[:-2], c[1:-1], c[2:]):
            if a in (2, 3) or b in (2, 3):
                Q2 = p2(a) + p2(b) + s(a, k) + s(k, b) + s(a, b)
                r = r * (Q2 * (s(a, b) - p2(a) * s(k, b) / s(a, k) - p2(b) * s(a, k) / s(k, b)) + (s(a, k) ** 2 + s(k, b) ** 2) / 2) / Q2 ** 2
        out[0] += r
    return out


def ttgg(n, rng):
    """t t~ g g at sqrt s: random directions and sizes with zero sum, scaled to the energy (not flat phase space: only signs and
    lower bounds are read)"""
    d = rng.normal(size=(n, 4, 3)) * rng.lognormal(0, 1.5, (n, 4, 1))
    d -= d.mean(1, keepdims=True)
    d /= np.linalg.norm(d, axis=2).max(1)[:, None, None]
    m2 = np.array([M, M, 0, 0]) ** 2
    E = lambda k: np.sqrt(m2 + (k[:, None, None] * d ** 2 * k[:, None, None]).sum(2))
    lo, hi = np.zeros(n), np.full(n, SQRTS)
    for _ in range(100):
        k = (lo + hi) / 2
        up = E(k).sum(1) > SQRTS
        lo, hi = np.where(up, lo, k), np.where(up, k, hi)
    fin = np.concatenate([E(lo)[..., None], lo[:, None, None] * d], 2)
    beams = np.broadcast_to([[SQRTS / 2, 0, 0, -SQRTS / 2], [SQRTS / 2, 0, 0, SQRTS / 2]], (n, 2, 4))
    return np.concatenate([beams, fin], 1)


def main():
    rng, out = np.random.default_rng(0), {}
    med = lambda ev: {k: float(np.median(v)) for k, v in logs(ev).items()}
    def top(c):
        return med(from_top_angle(rng.uniform(0.25, 0.35, N), np.full(N, 1 - c), rng.uniform(0, 2 * np.pi, N), M, rng))
    z = load("rerun_final/kit_zoom_kit41.json")["fa_ee_ttg_me2"]["fams"]
    x = z["coll_tg"]["band"]["x"]
    hi, lo = top(x[int(np.argmin(np.abs(np.array(x) - 0.08)))]), top(x[0])
    out["top_fall"] = {k: hi[k] - lo[k] for k in hi}
    for f in ("soft_x", "threshold_beta"):
        q = []
        for u in z[f]["all"]["x"]:
            xg = np.full(N, u if f == "soft_x" else 1 - 4 * M * M / (1 - u ** 2) / S)
            q.append(med(from_pair_frame(xg, rng.uniform(-1, 1, N), rng.uniform(0, 2 * np.pi, N), M, rng)))
        T = np.log(10) * np.array(z[f]["all"]["truth"])
        out[f + "_range"] = {k: float(np.ptp(T - [r[k] for r in q])) for k in ("R", "F_m")}
    ev = bulk(N, M, rng)
    out["many_one"] = float(np.abs(many(ev, 2, 3, (4,))[0] / np.exp(massive_antenna_log("fa_ee_ttg", PDGS, ev)) - 1).max())
    ev = ttgg(N, rng)
    assert np.allclose(ev[:, 2:].sum(1), [SQRTS, 0, 0, 0], atol=1e-6)
    a, b = many(ev, 2, 3, (4, 5))
    assert (a > 0).all()
    out["many_two_min"] = float((a / b).min())
    assert out["many_one"] < 1e-9
    print(json.dumps(out))


if __name__ == "__main__":
    main()
