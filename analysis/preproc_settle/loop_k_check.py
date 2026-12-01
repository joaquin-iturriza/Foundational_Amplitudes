"""Can R be extended for one-loop targets by the known one-loop structure? (Joaquin 2026-12-01: "the reason why R
doesn't do the best in one loop and maitre + other things wins is because maitre was actually doing something for the
loop divergences while R doesn't maybe we can think about how to adapt this"), from existing pools only (CPU).

A one-loop target V on R: ln(V/R) = ln(B/R) + ln(V/B). The tree network (pretrained on B/R) predicts the first term;
what a tree -> loop fine-tune must learn is ln(V/B). The extension divides V by R K, K the one-loop structure of V/B:
    K = c0 + c1 sum_ij ln y_ij + c2 sum_ij ln^2 y_ij  (coloured pairs, y_ij = 2|p_i.p_j|/s_hat: the I-operator's logs)
        + Coulomb c3/beta and Sudakov c4 L + c5 L^2, L = ln(s/m_t^2), on e+e- -> t t~ (Maitre's loop terms)
so that ln(V/(R K)) = ln(B/R) + ln(V/(B K)). Per one-loop class, the half-width (q84 - q16)/2 of
    ln(V/B)        what V/R leaves to learn beyond the tree target
    ln(V/(B K))    the same with K fitted per class by least squares on V/B (an upper bound on what K's form can do:
                   the I-operator fixes c1, c2 from colour factors, not from a fit)
and the widths of the targets themselves, ln(V/R), ln(V/(R K)), and ln(V/(B R)) (R stacked on V/B, C).
    python analysis/preproc_settle/loop_k_check.py collect   # CC CPU job (call again to read) -> data/loop_k.npz
    python analysis/preproc_settle/loop_k_check.py read      # -> data/loop_k_check.json
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from analysis.preproc_settle.target_hists import REMOTE_TGT  # noqa: E402

NPZ = os.path.join(HERE, "data", "loop_k.npz")
# the 28 one-loop classes of the catalogue loop axis (data/score_ft_h5_a2.json) less the loop-induced gg -> Z H (no Born)
CLASSES = ["v4_bb_bb_nlo", "v4_bbx_avevex_nlo", "v4_bbx_ccxh_nlo", "v4_bbx_gg_nlo", "v4_bbx_hz_nlo", "v4_bbx_zz_nlo",
           "v4_bg_ab_nlo", "v4_bg_bgg_nlo", "v4_db_bdz_nlo", "v4_dd_add_nlo", "v4_ddx_aaa_nlo", "v4_ddx_ag_nlo",
           "v4_ddx_bbxz_qcdborn_nlo", "v4_ddx_epvewm_nlo", "v4_dg_dgz_nlo", "v4_dg_uwm_nlo", "v4_epem_bbx_nlo",
           "v4_epem_ccxg_nlo", "v4_epem_ddxz_nlo", "v4_gg_bbxg_nlo", "v4_uc_cuz_nlo", "v4_ucx_cxhu_nlo",
           "v4_udx_agwp_nlo", "v4_udx_ccxwp_nlo", "v4_uux_ccxz_qcdborn_nlo", "v4_uux_epemz_nlo", "v4_uux_wpwm_nlo"]


def hw(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)


def collect():
    from analysis.common.readers import site_python
    s = base64.b64encode(json.dumps({k: ("pool", k) for k in CLASSES}).encode()).decode()
    got = site_python(REMOTE_TGT, ["20000", s], "TGTH", timeout=1800)
    have = {}
    for k, b in got.items():
        z = np.load(io.BytesIO(base64.b64decode(b)))
        have.update({f"{k}/{x}": z[x] for x in z.files})
    np.savez_compressed(NPZ, **have)
    print("->", NPZ)


def one(lm, lnB, lnR, X):
    """Widths for one class: X the K features (columns), fitted on V/B."""
    r = np.exp(lm - lnB)
    c, *_ = np.linalg.lstsq(X, r, rcond=None)
    K = X @ c
    ok = K > 0
    out = {"n": int(len(lm)), "K_le_0": int((~ok).sum()), "coef": [float(v) for v in c],
           "V/B": hw(lm - lnB), "V/(BK)": hw((lm - lnB - np.log(np.abs(K)))[ok]),
           "V/R": hw(lm - lnR), "V/(RK)": hw((lm - lnR - np.log(np.abs(K)))[ok]), "V/(BR)": hw(lm - lnB - lnR)}
    return out


def read():
    res = {}
    z = np.load(os.path.join(HERE, "data", "target_hists.npz"))
    g = lambda x: z["ee_tt_loop/" + x].astype(np.float64)   # noqa: E731
    beta, lm, lnB = g("beta"), g("lnM2"), g("lnB")
    L = np.log(4 / (1 - beta ** 2))   # ln(s/m_t^2)
    # R on a 2 -> 2 with no gluon: (N-4) ln s_hat = 0, no antenna, the coupling term a constant: ln R = const
    res["ee_tt_loop"] = one(lm, lnB, np.zeros_like(lm), np.stack([np.ones_like(L), 1 / beta, L, L ** 2], 1))
    if os.path.exists(NPZ):
        z = np.load(NPZ)
        for k in CLASSES:
            if f"{k}/lnB" not in z.files:
                res[k] = "no Born sidecar"; continue
            g = lambda x: z[f"{k}/{x}"].astype(np.float64)   # noqa: E731
            N = int(z[f"{k}/N"])
            lnR = -(N - 4) * g("lnshat") + g("lord") + g("lant")   # target_hists.targets: suprio = ln|M|^2 - ln R
            X = np.stack([np.ones(len(g("lnM2"))), g("L1"), g("L2")], 1)
            res[k] = one(g("lnM2"), g("lnB"), lnR, X)
            res[k]["neg"] = int(z[f"{k}/neg"])
    ok = [v for v in res.values() if isinstance(v, dict)]
    res["_median"] = {m: float(np.median([v[m] for v in ok])) for m in ("V/B", "V/(BK)", "V/R", "V/(RK)", "V/(BR)")}
    json.dump(res, open(os.path.join(HERE, "data", "loop_k_check.json"), "w"), indent=1)
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) else {m: (round(x, 3) if isinstance(x, float) else x)
                                                     for m, x in v.items() if m != "coef"})


if __name__ == "__main__":
    {"collect": collect, "read": read}[sys.argv[1]]()
