#!/usr/bin/env python3
"""extrap_explain step 10 (c) (design 2026-12-18, design-reviewer FIX applied; STUDIES.md extrap_explain step [10]): do
the fine-tuned kinematic distributions recover what the zero-shot ones miss, on the 5 drawn targets?

Input: data/s4bft_dsigma_<site>.json, storyline4b.py ft_dsigma_remote's reads of the 120 drawn cells' final models on
each target's dsigma events (MadEvent unweighted test events: step 2's pools), on step 2's 40-bin edges; step 2's
zero-shot histograms (data/storyline4b.json). Checks, all refusing: no cell carries an error; every truth histogram and
event count equals step 2's; the own-pool read reproduces the cell's m (data/s4bft_m_*.json) within 1e-4; the control
(step 2's all-QN parent read again by this path) matches step 2 per event.
Measure, per (target, observable[, collider energy]) and arm and D: after step 2's pair merge, the per-bin N_pred/N_true,
the median per third of the bins (storyline4b.ratio_summary's split), its 68% interval from a parametric resampling of
each bin (the truth fixed, N_pred/N_true normal with its event-resample error from the summed squared weights), the
ratio of totals. A zero-shot third
off by more than 2x is called recovered at D when the fine-tune's 68% interval lies inside 1/1.44 to 1.44.

    python analysis/extrap_explain/s4bft_dsigma.py          # -> data/s4bft_dsigma.json, figs/s4bft_ds_*
    python analysis/extrap_explain/s4bft_dsigma.py selftest
"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import storyline4b as S  # noqa: E402

A = S.A
DATA = os.path.join(HERE, "data")
DS = (10, 100, 1000)
K2D = {"2": 10, "4": 100, "6": 1000}
NAME = re.compile(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$")
BAND, OFF = 1.44, 2.0   # par:uuddg-split's single-cell seed band (results.tex l.11810); the design's zero-shot offset
NRES = 2000


def load():
    cells = {k: v for k, v in json.load(open(S.FT_CELLS)).items() if NAME.match(k).group(2) in S.DRAWN}
    r, m = {}, {}
    for site in ("ccin2p3", "jeanzay"):
        r.update(json.load(open(os.path.join(DATA, f"s4bft_dsigma_{site}.json"))))
        m.update(json.load(open(os.path.join(DATA, f"s4bft_m_{site}.json"))))
    ctl = r.pop("control")
    assert all(v.get("ok") and max(map(abs, v["offset_range"])) <= 1e-3 for v in ctl.values()), f"control against step 2: {ctl}"
    miss = sorted(set(cells) - set(r))
    err = {k: r[k]["error"] for k in cells if k in r and "error" in r[k]}
    assert not miss and not err, f"missing {miss}; refused {err}"
    for k in cells:
        assert abs(r[k]["m_own"] - m[k]["m"]) < 1e-4, (k, r[k]["m_own"], m[k]["m"])
        for h in r[k]["hists"]:
            assert "error" not in h and h["same_n_as_step2"], (k, h.get("sqrts"), h.get("error"))
            assert all(h[x]["same_truth_as_step2"] for x in h if isinstance(h[x], dict)), (k, h.get("sqrts"))
    return r, ctl


def key(t, sq):
    return t + (f"_{sq:.0f}GeV" if sq is not None else "")


def tables(r, o):
    """{dist key: {obs: {arm_state: record}}}: arm_state '<arm>_zs' (step 2) or '<arm>_d<D>' (incl. scr_qn, scr_pid)"""
    out = {}
    for rec in o["hists"]:
        if rec["probe"] not in S.DRAWN:
            continue
        g = out.setdefault(key(rec["probe"], rec.get("sqrts")), {"probe": rec["probe"], "family": rec["family"],
                                                                 "sqrts": rec.get("sqrts"), "obs": {}})
        for x in S.dists(rec):
            for d in rec[x]:
                g["obs"].setdefault(x, {})[d["arm"] + "_zs"] = d
    for k, v in r.items():
        arm, t, dk = NAME.match(k).groups()
        for h in v["hists"]:
            g = out[key(t, h["sqrts"])]
            g.setdefault("share_above_window", h.get("share_above_window"))
            for x in g["obs"]:
                e = g["obs"][x][next(iter(g["obs"][x]))]["edges"]
                g["obs"][x][f"{arm}_d{K2D[dk]}"] = {"edges": e, **{q: h[x][q] for q in ("pred", "pred_w2", "truth")}}
    return out


def merged(recs):
    """step 2's pair merge on every state at once (shared truth): the same bins as step 2's figure"""
    ks = list(recs)
    return dict(zip(ks, S.merged([dict(recs[k], arm=k) for k in ks])))


def thirds(d, rng):
    """median per third of N_pred/N_true over the bins with true events, and a 68% interval: per bin r = N_pred/N_true
    is the mean of w = |M|^2_pred/|M|^2_true over the bin's N_true events (the truth fixed), resampled as
    N(r, sqrt((sum w^2/N_true - r^2)/N_true)) (the delta method of an event resample); no interval without sum w^2
    (step 2's zero-shot reads kept none)"""
    p, t = np.asarray(d["pred"], float), np.asarray(d["truth"], float)
    ok = t > 0
    p, t = p[ok], t[ok]
    n = len(t)
    sl = (slice(0, n // 3), slice(n // 3, 2 * n // 3), slice(2 * n // 3, None))
    q = p / t
    ci = None
    if "pred_w2" in d:
        se = np.sqrt(np.maximum(np.asarray(d["pred_w2"], float)[ok] / t - q ** 2, 0) / t)
        # log-normal (a ratio stays positive: the normal gave negative draws where se > r, cold read 2026-12-18)
        Q = q * np.exp(rng.normal(0, se / np.maximum(q, 1e-300), (NRES, n)))
        med = [float(np.median(q[s])) for s in sl]
        # widened to hold the drawn median: a resampled median can sit to one side of it where a third's bins are
        # few and far apart (cold read: 0.844 against [0.845, 0.865]); wider only makes 'recovered' stricter
        ci = [[min(float(lo), m), max(float(hi), m)] for (lo, hi), m in
              zip((np.percentile(np.median(Q[:, s], axis=1), [16, 84]) for s in sl), med)]
    else:
        med = [float(np.median(q[s])) for s in sl]
    return {"median": med, "ci68": ci, "total": float(p.sum() / t.sum())}


def analyse(tab, rng=None):
    rng = rng or np.random.default_rng(42)
    res = {}
    for dk, g in tab.items():
        for x, recs in g["obs"].items():
            mr = merged(recs)
            th = {a: thirds(d, rng) for a, d in mr.items()}
            calls = {}
            for arm in S.ARMS6:
                z = th.get(arm + "_zs")
                if not z:
                    continue
                for j in range(3):
                    zm = z["median"][j]
                    if zm <= 0 or max(zm, 1 / zm) > OFF:   # a zero-shot offset above 2x (an empty-pred third counts)
                        calls[f"{arm}/third{j}"] = {
                            "zero_shot": z["median"][j],
                            **{str(D): ("recovered" if 1 / BAND <= th[f"{arm}_d{D}"]["ci68"][j][0]
                                        and th[f"{arm}_d{D}"]["ci68"][j][1] <= BAND else "not recovered") for D in DS}}
            res[f"{x}_{dk}"] = {"probe": g["probe"], "sqrts": g["sqrts"], "obs": x, "n_bins": len(next(iter(mr.values()))["truth"]),
                                "share_above_window": g.get("share_above_window"), "thirds": th, "offsets": calls}
    return res


def arm_sets():
    """(styles per pretraining, styles per state, the figure sets of at most three arms), shared by step 10 (c)'s
    distributions and step 11's figures"""
    st6 = {a: dict(A.ARMS[a]) for a in S.ARMS6}
    st6["no_BL"]["line"] = "--"; st6["species_mass"]["color"] = "grey"   # as storyline4b's and s4bft_read's figures (cold read 2026-12-19)
    # the state by line style, the pretraining by its colour in every figure (cold read 2026-12-18: blue meant D = 100
    # here and all quantum numbers at D = 10)
    seq = {"zs": {"label": "zero shot", "line": ":"}, "d100": {"label": "fine-tuned, $D=100$", "line": "--"},
           "d1000": {"label": "fine-tuned, $D=1000$", "line": "-"}}
    # at most three arms per figure (Joaquin 2026-12-14: "the plots are unreadable"; storyline4b.ARM_SPLIT's rule):
    # the zero shot against D = 100, 1000 of all quantum numbers; at D = 10 the three key fine-tunes; at D = 10 the
    # all-quantum-number fine-tune against both from-scratch arms
    sets = {"qn": {f"qn_{k}": {**v, "color": st6["qn"]["color"]} for k, v in seq.items()},
            "d10": {"qn_d10": {**st6["qn"], "label": "all quantum numbers"},   # fine-tuned; the legend title gives D = 10
                    "no_BL_spin_d10": {**st6["no_BL_spin"], "label": "without $B$, $L$, spin"},
                    "pid_d10": {**st6["pid"], "label": "PDG id, token"}},
            "scr": {"qn_d10": {**st6["qn"], "label": "fine-tuned, all quantum numbers"},
                    "scr_qn_d10": {"label": "from scratch, quantum numbers", "color": "grey", "line": "--"},
                    "scr_pid_d10": {"label": "from scratch, PDG id", "color": "vermillion", "line": ":"}}}   # not two greys (cold read)
    assert all(len(v) <= 3 for v in sets.values())
    return st6, seq, sets


def draw(tab):
    from tools.plot import draw as pdraw
    figs = os.path.join(HERE, "figs")
    st6, seq, sets = arm_sets()
    tp = {"kind": "truepred", "ylabel": S.NEV, "ratio_label": r"$N_{\rm pred}/N_{\rm true}$", "log_ratio": True, "pow_ticks": True,
          "fit_top": True, "fit_pad": 0.03, "legend": "upper right", "legend_locs": ["upper right", "upper left", "lower left", "lower right"],
          "ratio_h": 0.5, "h_mult": 1.6}   # step 2's box
    from catcase_dist import tex
    o = json.load(open(os.path.join(DATA, "storyline4b.json")))
    pdg = {r["probe"]: r["pdg"] for r in o["hists"]}
    out = []
    for dk, g in tab.items():
        fin = sorted(pdg[g["probe"]][2:], key=lambda i: abs(i) == 25)
        proc = tex(pdg[g["probe"]][:2] + fin)   # the collider energy goes in the caption (figure-style rule, as step 2)
        for x, recs in g["obs"].items():
            mr = merged(recs)
            xl = {"shat": r"$\sqrt{\hat s}$ [GeV]", "msys": r"$m_{t\bar t}$ [GeV]" if g["family"] == "tth" else r"$m_{HH}$ [GeV]"}.get(x) or S.XLAB[x]
            for tag, arms in sets.items():
                rk = [dict(mr[a], arm=a) for a in arms]
                base = f"{figs}/s4bft_ds_{x}_{dk}_{tag}"
                pdraw({**tp, "arms": arms, **S.ratio_axis(rk), **({"xscale": "log"} if x in S.LOGX else {}),
                       "out": base, "records": rk, "xlabel": xl,
                       "legend_title": proc + ("" if tag == "qn" else r", $D=10$")})
                out.append(os.path.basename(base))
    # the threshold example (notes l.64): g g against d dbar -> t tbar H, per key arm, zero shot and D = 1000 (two
    # states per process: the three-arm rule counted per process)
    lab = {"v4_gg_httx": r"$gg$", "v4_ddx_httx": r"$d\bar d$"}
    for x in ("shat", "pt_h"):
        for a in S.KEY_ARMS:
            arms, recs = {}, []
            for s in ("zs", "d1000"):   # the legend grouped by state (cold read 2026-12-18)
                for p, lw in zip(S.NAMED, (2.4, 0.9)):
                    k = f"{a}_{s}_{p}"
                    arms[k] = {**seq[s], "color": st6[a]["color"], "lw": lw, "label": f"{seq[s]['label']}, {lab[p]}",
                               "truth_label": f"truth, {lab[p]}"}
                    recs.append(dict(S.shape_density(merged(tab[p]["obs"][x])[f"{a}_{s}"]), arm=k))
            base = f"{figs}/s4bft_ds_overlay_tth_{x}_{a}"
            pdraw({**tp, "arms": arms, "ylabel": S.DENS_LABEL, **S.ratio_axis(recs), "xscale": "log",
                   "out": base, "records": recs, "xlabel": r"$\sqrt{\hat s}$ [GeV]" if x == "shat" else S.XLAB[x]})
            out.append(os.path.basename(base))
    return out


def selftest():
    rng = np.random.default_rng(0)
    d = {"edges": list(range(11)), "truth": [100] * 10, "pred": [100] * 3 + [300] * 3 + [100] * 4, "pred_w2": [100] * 3 + [900] * 3 + [100] * 4}
    t = thirds(d, rng)   # every w equal within a bin: no event noise
    assert t["median"] == [1.0, 3.0, 1.0] and all(abs(a - b) < 1e-9 for c, m in zip(t["ci68"], t["median"]) for a, b in [(c[0], m), (c[1], m)]), t
    assert abs(t["total"] - 1.6) < 1e-12
    t = thirds(dict(d, pred_w2=[400] * 3 + [900] * 3 + [100] * 4), rng)   # third 0: mean w^2 = 4, var(w) = 3, se 0.17 per bin
    assert t["ci68"][0][0] < 1 < t["ci68"][0][1] and t["ci68"][0][1] - t["ci68"][0][0] > 0.05, t
    assert thirds({k: v for k, v in d.items() if k != "pred_w2"}, rng)["ci68"] is None
    t = thirds({"truth": [2] * 6, "pred": [0.02, 0.5, 0.01, 3, 0.1, 0.2], "pred_w2": [0.5, 4, 0.2, 30, 1, 1]}, rng)   # se > r
    assert all(lo > 0 and lo <= m <= hi for (lo, hi), m in zip(t["ci68"], t["median"])), t
    print("selftest ok")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    r, ctl = load()
    tab = tables(r, json.load(open(os.path.join(DATA, "storyline4b.json"))))
    res = analyse(tab)
    json.dump({"control": ctl, "dists": res}, open(os.path.join(DATA, "s4bft_dsigma.json"), "w"), indent=1)
    for k, v in res.items():
        if v["offsets"]:
            print(k, v["share_above_window"], {c: x for c, x in v["offsets"].items()})
    print(len(draw(tab)), "figures")


if __name__ == "__main__":
    main()
