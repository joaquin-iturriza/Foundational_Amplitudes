"""loop_transfer_uudd step 2: V/B of the pure-QCD-born one-loop pools (MK's QCD-only update, 2026-12-01) against the
pools of the same process they sit beside. Reported only, deciding nothing: the born or the cuts differ by design.

Per comparison, on the train pools and their MadLoop Born sidecars (.born.npy, row-aligned), both pools restricted to
the common sqrt(s) window (and, for g g -> t t~, to |cos theta| < 0.9 and pT > 10 GeV of the top in the partonic frame,
which kit's catalog_v4 pool and our catalog_v3-cut pool both pass); the window is cut in quartiles of the new pool's
sqrt(s); per quartile: rows, median V/B, the share of V < 0, for each pool. V/B is the coupling-stripped c0 of
V = (alpha_s/2pi) B c the pools store.

    python3 analysis/loop_transfer_uudd/vb_qcdborn.py [--cached]
        -> analysis/loop_transfer_uudd/data/vb_qcdborn.json; the last line printed is that JSON.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from analysis.common.readers import site_python  # noqa: E402

CACHE = os.path.join(HERE, "data", "vb_qcdborn.json")

# (label, new pool files, reference pool files, sqrt(s) window, top cuts)
PAIRS = [
    ("u u~ -> d d~: pure-QCD born vs mixed born", ["uubar_ddbar_qcdborn_nlo_25-1000GeV"], ["uubar_ddbar_nlo_25-1000GeV"],
     (25.0, 1000.0), False),
    ("u u~ -> t t~: pure-QCD born vs mixed born", ["uubar_ttbar_qcdborn_nlo_345-1000GeV"],
     ["uubar_ttbar_nlo_362-1000GeV"], (362.0, 1000.0), False),
    ("g g -> t t~: ours vs kit v4_gg_ttx_nlo", ["gg_ttbar_nlo_345-1000GeV"],
     ["v4_gg_ttx_nlo__thr_345-431GeV", "v4_gg_ttx_nlo__hi_431-50000GeV"], (345.0, 1000.0), True),
]

REMOTE = r'''
import json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import datagen
pairs = json.loads(PAIRS_JSON)
D = datagen.train_cache_dir()
def load(names, win, cut):
    a = np.concatenate([np.load(os.path.join(D, n + "_train_amplitudes.npy")) for n in names])
    b = np.concatenate([np.load(os.path.join(D, n + "_train_amplitudes.born.npy")) for n in names])
    assert a.shape[1] == 21 and len(a) == len(b)          # 2 -> 2: 16 momenta, 4 ids, V
    p = a[:, :16].reshape(-1, 4, 4)
    assert np.abs((p[:, 0, 1:] + p[:, 1, 1:])).max() < 1e-6 * p[:, 0, 0].max()   # partonic frame
    q = p[:, 0] + p[:, 1]; sq = np.sqrt(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1))
    k = (sq >= win[0]) & (sq <= win[1])
    if cut:
        p3, z = p[:, 2, 1:], p[:, 0, 1:] / np.linalg.norm(p[:, 0, 1:], axis=1)[:, None]
        cos = (p3 * z).sum(1) / np.linalg.norm(p3, axis=1)
        pt = np.linalg.norm(p3 - (p3 * z).sum(1)[:, None] * z, axis=1)
        k &= (np.abs(cos) < 0.9) & (pt > 10)
    return sq[k], a[k, -1] / b[k], a[k, -1]
out = []
for label, new, ref, win, cut in pairs:
    s_n, r_n, v_n = load(new, win, cut); s_r, r_r, v_r = load(ref, win, cut)
    e = np.quantile(s_n, [0, .25, .5, .75, 1]); e[0], e[-1] = win
    rows = []
    for j in range(4):
        kn = (s_n >= e[j]) & (s_n <= e[j + 1]); kr = (s_r >= e[j]) & (s_r <= e[j + 1])
        rows.append({"lo": float(e[j]), "hi": float(e[j + 1]),
                     "new": {"n": int(kn.sum()), "median_VB": float(np.median(r_n[kn])), "frac_V_neg": float((v_n[kn] < 0).mean())},
                     "ref": {"n": int(kr.sum()), "median_VB": float(np.median(r_r[kr])), "frac_V_neg": float((v_r[kr] < 0).mean())}})
    out.append({"label": label, "new": new, "ref": ref, "window": win, "top_cuts": cut, "quartiles": rows})
print("VB_QCDBORN " + json.dumps(out))
'''


def main():  # dup-ok: the shared site_python cache-or-run boilerplate; the analysis (quartile V/B of paired pools) differs
    if "--cached" in sys.argv and os.path.exists(CACHE):
        st = json.load(open(CACHE))
    else:
        st = site_python("PAIRS_JSON = %r\n" % json.dumps(PAIRS) + REMOTE, [], "VB_QCDBORN", site="ccin2p3")
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(st, open(CACHE, "w"), indent=1)
    for c in st:
        print(c["label"])
        for q in c["quartiles"]:
            print("  sqrt(s) %7.1f-%7.1f  new n %6d median V/B %8.4g V<0 %.3f | ref n %6d median V/B %8.4g V<0 %.3f" % (
                q["lo"], q["hi"], q["new"]["n"], q["new"]["median_VB"], q["new"]["frac_V_neg"],
                q["ref"]["n"], q["ref"]["median_VB"], q["ref"]["frac_V_neg"]))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
