"""kit_benchmark step 41: what the target factor knows of the t t~ g dead cone. On quasi-collinear points as tools/kit_ttg.py draws them
(gluon at angle theta to the top, x in [0.25, 0.35]), medians per 1 - cos theta of: s_tg/s, the share of events inside the training cut
(both s_ig/s > 0.01), the massless antenna s_tt~/(s_tg s_t~g) the target R divides by, and the massive eikonal of the gluon off the
tops, which vanishes towards theta = 0. Both are given over their value at 1 - cos theta = 0.1 (their fall towards the top's direction).

    python3 analysis/kit_benchmark/deadcone41.py"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from kit_ttg import M_TOP, SQRTS, YCUT, dot, from_top_angle  # noqa: E402

M, N = M_TOP, 20000


def main():
    rng, out = np.random.default_rng(0), {}
    for c in (1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):   # x in the band; over the scored [0.2, 0.4] 0.78 pass the cut (kit41_figs.py along)
        ev = from_top_angle(rng.uniform(0.25, 0.35, N), np.full(N, 1 - c), rng.uniform(0, 2 * np.pi, N), M, rng)
        t, tb, g = ev[:, 2], ev[:, 3], ev[:, 4]
        assert np.allclose(dot(t, t) / M ** 2, 1, atol=1e-6) and np.abs(dot(g, g)).max() < 1e-2
        a, b, ab = 2 * dot(t, g), 2 * dot(tb, g), 2 * dot(t, tb)
        eik = ab / (a * b) - M ** 2 / a ** 2 - M ** 2 / b ** 2   # E^2-free form of the massive eikonal, over 2
        out[f"{c:g}"] = {"s_tg/s": float(np.median(a) / SQRTS ** 2), "in_cut": float(np.mean((a > YCUT * SQRTS ** 2) & (b > YCUT * SQRTS ** 2))),
                         "antenna": float(np.median(ab / (a * b))), "eikonal": float(np.median(eik))}
    r = out["0.1"]
    for c, v in out.items():
        v["antenna_rel"], v["eikonal_rel"] = v["antenna"] / r["antenna"], v["eikonal"] / r["eikonal"]
        print(c, {k: float(f"{x:.3g}") for k, x in v.items()})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
