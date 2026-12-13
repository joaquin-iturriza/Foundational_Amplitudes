#!/usr/bin/env python3
"""Delta histograms and true-against-predicted distributions of the four large-width catalogue cells, per
extrapolation type (catalog_case steps 8/11, design 2026-12-11; D613).

Per type, the probe whose C = log10(m_Daniel/m_ours) at quantum numbers is the type's median over the probes the
comparison counts (interp_read.json groups.<type>.cat_qn.probes), and on it, for the four arms:
  the histogram of Delta = ln(|M|^2_pred/|M|^2_true) per event (tools/plot.py kind delta; one probe, never pooled: D846);
  true against predicted distributions of log10|M|^2 and of sqrt(s_hat) weighted by |M|^2 (kind truepred).
Events: the read folder's <probe>.npz (t, q) and the scored events' rows of the pool it names (pool, pool_row; the
first rows of the probe's test pool where the npz has none); |M|^2_pred = |M|^2_true exp(q - t) (q - t is the log ratio whatever t's offset);
the rows are refused unless t - logF (= ln|M|^2, zero_shot_parent.py) and the pool's ln|M|^2 rank-correlate above 0.99.

    python analysis/catalog_case/catcase_dist.py --json interp_read.json --reads v4_qn=DIR ... (on CC; writes
        $SCRATCH/catcase_dist.json)
    python analysis/catalog_case/catcase_dist.py --draw catcase_dist.json   (at home: figs/catcase_{delta,lm2,shat}_<type>)
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from interp_read import ARMS, CELLS, GROUPS, NAMES  # noqa: E402

DL = r"$\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$"


def median_probe(res, k):
    c = res["groups"][k].get("cat_qn", {})
    if not c.get("n"):
        return None
    pp = res["per_probe"][k]
    C = {p: np.log10(pp["dan_qn"][p] / pp["v4_qn"][p]) for p in c["probes"]}
    med = np.median(list(C.values()))
    return min(C, key=lambda p: abs(C[p] - med))


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def collect(res, reads):
    out = {}
    for k, _, _ in GROUPS:
        p = median_probe(res, k)
        if p is not None:
            out[k] = probe_hists(p, reads, CELLS)
    return out


def probe_hists(p, reads, cells):
    """One probe's histograms for the arms `cells` (reads: {arm: read folder}): Delta per event, true against
    predicted log10|M|^2 and sqrt(s_hat) weighted by |M|^2 (also analysis/qn_embedding/ablation_read.py)."""
    from analysis.common.readers import find_pool, split_pool
    import glob
    ev, lF = {}, {}
    for c in cells:
        f = glob.glob(os.path.join(reads[c], "**", p + ".npz"), recursive=True)
        f = [x for x in f if ".prev_" not in x]
        with np.load(f[0]) as z:
            ev[c] = (z["t"].astype(float), z["q"].astype(float))
            lF[c] = z["logF"].astype(float) if "logF" in z.files and len(z["logF"]) else 0.0   # t - logF = ln|M|^2
            pc = str(z["pool"]) if "pool" in z.files else ""
            rc = z["pool_row"] if "pool_row" in z.files else np.zeros(0, np.int64)
            if c == cells[0]:
                pool, prow = pc, rc
            else:   # every arm scored the same events of the same pool (review 2026-12-11)
                assert pc == pool and np.array_equal(rc, prow), f"{p}: {c} scored other rows than {cells[0]}"
    n = len(ev[cells[0]][0])
    # the scored events' own pool rows (zero_shot_parent.py pool, pool_row); else the first rows of the test pool
    src = np.load(pool if pool else find_pool(p, role="test"), mmap_mode="r")
    rows = np.asarray(src[np.sort(prow)])[np.argsort(np.argsort(prow))] if len(prow) == n else np.asarray(src[:n])
    npart = (rows.shape[1] - 1) // 5
    mom, pdg, amp = split_pool(rows, npart)
    amp = np.abs(amp)   # a signed one-loop pool (HD5): the scorer reads its magnitude
    for c in cells:   # and each arm's truth is that pool's |M|^2 on those rows
        r = rank_corr(ev[c][0] - lF[c], np.log(amp))
        assert r > 0.99, f"{p}: {c}'s npz events do not match the pool rows (rank corr {r:.3f})"
    P = mom[:, 0] + mom[:, 1]
    # sqrt(s_hat) takes particles 0 and 1 as the incoming pair: checked per pool, both along the beam (pT ~ 0)
    # and balancing the rest (p0 + p1 = sum of the others)
    E = np.abs(P[:, 0]).max()
    pt_in = float(np.abs(mom[:, :2, 1:3]).max() / E)
    bal = float(np.abs(P - mom[:, 2:].sum(1)).max() / E)
    assert pt_in < 1e-6 and bal < 1e-4, f"{p}: particles 0, 1 are not the incoming pair (pT/E {pt_in:.2g}, imbalance {bal:.2g})"
    shat = np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0))
    dall = np.concatenate([ev[c][1] - ev[c][0] for c in cells])
    e_d = np.linspace(dall.min(), dall.max(), 61)   # every event of every arm on the axis, none clipped
    lm = np.log10(amp)
    lall = np.concatenate([lm] + [np.log10(amp * np.exp(ev[c][1] - ev[c][0])) for c in cells])   # as binned below
    e_l = np.linspace(lall.min(), lall.max(), 41)   # truth and every arm's prediction on the axis, none dropped
    e_s = np.linspace(shat.min(), shat.max(), 41)
    rec = {"probe": p, "pdg": pdg[0].tolist(), "n": n, "incoming_check": {"pT_over_E": pt_in, "imbalance_over_E": bal}, "delta": [], "lm2": [], "shat": []}
    for c in cells:
        t, q = ev[c]
        d = q - t
        rec["delta"].append({"arm": c, "edges": e_d.tolist(),
                             "counts": np.histogram(d, e_d)[0].tolist()})
        pred = amp * np.exp(d)
        rec["lm2"].append({"arm": c, "edges": e_l.tolist(), "truth": np.histogram(lm, e_l)[0].tolist(),
                           "pred": np.histogram(np.log10(pred), e_l)[0].tolist()})
        assert sum(rec["lm2"][-1]["pred"]) == sum(rec["lm2"][-1]["truth"]) == len(lm), f"{p} {c}: events off the log10|M|^2 axis"
        rec["shat"].append({"arm": c, "edges": e_s.tolist(), "truth": np.histogram(shat, e_s, weights=amp)[0].tolist(),
                            "pred": np.histogram(shat, e_s, weights=pred)[0].tolist()})
    return rec


TEX = {1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e^-", 13: r"\mu^-", 15: r"\tau^-", 12: r"\nu_e",
       14: r"\nu_\mu", 16: r"\nu_\tau", 21: "g", 22: r"\gamma", 23: "Z", 24: "W^+", 25: "H"}


def tex(pdg):
    """The process as LaTeX from its PDG ids, the first two incoming (checked in collect)."""
    def one(i):
        a = TEX[abs(i)]
        if i > 0 or abs(i) in (21, 22, 23, 25):
            return a
        if abs(i) <= 6 or abs(i) in (12, 14, 16):
            return r"\bar " + a if len(a) == 1 else r"\bar{" + a + "}"
        return a.replace("-", "+") if "-" in a else a.replace("+", "-")
    p = [one(int(i)) for i in pdg]
    return "$" + " ".join(p[:2]) + r"\to " + " ".join(p[2:]) + "$"


def draw(d):
    from tools.plot import draw as pdraw
    for k, r in d.items():
        name = NAMES[k].replace("\n", " ")
        base = f"{HERE}/figs/catcase_%s_{k}"
        pdraw({"kind": "delta", "out": base % "delta", "records": r["delta"], "arms": {c: ARMS[c] for c in CELLS},
               "process": tex(r["pdg"]), "legend": "upper left"})
        pdraw({"kind": "truepred", "out": base % "lm2", "records": r["lm2"], "arms": {c: ARMS[c] for c in CELLS},
               "xlabel": r"$\log_{10}|\mathcal{M}|^2$", "process": tex(r["pdg"])})
        pdraw({"kind": "truepred", "out": base % "shat", "records": r["shat"], "arms": {c: ARMS[c] for c in CELLS},
               "xlabel": r"$\sqrt{\hat s}$ [GeV]", "ylabel": r"$\sum|\mathcal{M}|^2$ per bin",
               "ratio_label": "pred / true", "process": tex(r["pdg"])})
        print(k, name, r["probe"], r["n"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--reads", action="append", default=[], metavar="CELL=DIR")
    ap.add_argument("--draw")
    a = ap.parse_args()
    if a.draw:
        return draw(json.load(open(a.draw)))
    import siteconf
    reads = dict(kv.split("=", 1) for kv in a.reads)
    out = collect(json.load(open(a.json)), reads)
    dst = os.path.join(siteconf.SCRATCH, "catcase_dist.json")
    json.dump(out, open(dst, "w"))
    print("wrote", dst)


if __name__ == "__main__":
    main()
