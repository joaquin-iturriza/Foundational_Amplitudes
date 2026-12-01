"""loop_transfer_uudd, MK's 'settle first' finite-part check near threshold (story line 2026-12-01): for g g -> t t~ at one
loop, V/B -> (alpha_s/2pi) c pi^2/beta with c = 11/42 (the Coulomb term: C_F on the colour singlet, C_F - C_A/2 on the
octet, Born singlet:octet = 2:5 at threshold). The pools store c0 with V = (alpha_s/2pi) B c0 (tools/nlo_conventions.py),
so beta * c0 -> (11/42) pi^2 = 2.585 as beta -> 0.

Read on CC (CPU job through site_python) from every role of our gg_ttbar_nlo pool (uniform sqrt(s), 345-1000 GeV) and
kit_benchmark's v4_gg_ttx_nlo threshold pool (log-beta sampling, 345-431 GeV), each with its MadLoop Born sidecar:
per log-beta bin the rows and the median of beta * V/B; and a least-squares fit V/B = A/beta + B0 + B1 ln(beta) over
beta < BETA_FIT, whose A is compared with 11/42 pi^2.

    python3 analysis/loop_transfer_uudd/vb_threshold.py [--cached]
        -> analysis/loop_transfer_uudd/data/vb_threshold.json; the last line printed is that JSON.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from analysis.common.readers import site_python  # noqa: E402

CACHE = os.path.join(HERE, "data", "vb_threshold.json")
POOLS = {"ours gg_ttbar_nlo": "gg_ttbar_nlo_345-1000GeV", "kit v4_gg_ttx_nlo": "v4_gg_ttx_nlo__thr_345-431GeV"}
BETA_FIT = 0.2
PRED = 11 / 42 * 3.141592653589793 ** 2

REMOTE = r'''
import json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import datagen
out = {}
for label, name in POOLS.items():
    a, b = [], []
    for role in ("train", "val", "test"):
        d = datagen.train_cache_dir() if role == "train" else datagen.frozen_dir()
        f = os.path.join(d, "%s_%s_amplitudes.npy" % (name, role))
        a.append(np.load(f)); b.append(np.load(f[:-4] + ".born.npy"))
    a, b = np.concatenate(a), np.concatenate(b)
    p = a[:, :16].reshape(-1, 4, 4); q = p[:, 0] + p[:, 1]
    s = q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)
    m2 = p[:, 2, 0] ** 2 - (p[:, 2, 1:] ** 2).sum(1)                  # the top's mass^2 from its momentum
    beta = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None)); r = a[:, -1] / b
    edges = np.geomspace(1e-5, 1, 11); k = np.digitize(beta, edges) - 1
    bins = [{"lo": float(edges[j]), "hi": float(edges[j + 1]), "n": int((k == j).sum()),
             "median_beta_VB": float(np.median((beta * r)[k == j])) if (k == j).any() else None} for j in range(10)]
    f = beta < BETA_FIT
    X = np.stack([1 / beta[f], np.ones(f.sum()), np.log(beta[f])], 1)
    coef = np.linalg.lstsq(X, r[f], rcond=None)[0]
    out[label] = {"pool": name, "n": int(len(a)), "beta_min": float(beta.min()), "mt": float(np.sqrt(np.median(m2))),
                  "bins": bins, "fit_n": int(f.sum()), "fit_A": float(coef[0]), "fit_B0": float(coef[1]),
                  "fit_B1": float(coef[2])}
print("VB_THRESHOLD " + json.dumps(out))
'''


def main():  # dup-ok: the shared site_python cache-or-run boilerplate; the analysis (threshold limit) differs
    if "--cached" in sys.argv and os.path.exists(CACHE):
        st = json.load(open(CACHE))
    else:
        head = "POOLS = %r\nBETA_FIT = %r\n" % (POOLS, BETA_FIT)
        st = site_python(head + REMOTE, [], "VB_THRESHOLD", site="ccin2p3")
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(st, open(CACHE, "w"), indent=1)
    print("prediction beta * V/B -> (11/42) pi^2 = %.4f" % PRED)
    for label, v in st.items():
        print("%s (%s, %d rows, beta_min %.2g, m_t %.2f): fit over beta < %.2g (%d rows) A = %.4f (A / prediction %.4f),"
              " B0 %.4g, B1 %.4g" % (label, v["pool"], v["n"], v["beta_min"], v["mt"], BETA_FIT, v["fit_n"], v["fit_A"],
                                     v["fit_A"] / PRED, v["fit_B0"], v["fit_B1"]))
        for b in v["bins"]:
            if b["n"]:
                print("   beta %.2g-%.2g  n %6d  median beta*V/B %.4f" % (b["lo"], b["hi"], b["n"], b["median_beta_VB"]))
    print(json.dumps(st))


if __name__ == "__main__":
    main()
