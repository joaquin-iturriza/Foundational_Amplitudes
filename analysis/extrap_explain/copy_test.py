"""extrap_explain step 1, the local read of scripts/job_extrap_copy.sh (its COLLECT json and arrays, brought home by
`fetch`): the copy test and the kinematic distributions.
    python analysis/extrap_explain/copy_test.py fetch <run id>   -> data/copy_collect.json, data/copy_reads.npz
    python analysis/extrap_explain/copy_test.py                  -> data/copy_test.json, figs/copy_*.png|pdf
Per arm and pair (H held out, N its neighbour, both on H's events; all in log|M|^2, the target factor logF removed):
shape errors var(q_H - t_H) and var(q_H - t_N@H), C = their ratio with its 2000-event bootstrap 95% interval, the same
with the level kept (MSE); the relabel variance var(q_H - q_N@H) beside var(t_H - t_N@H); per bin of
sqrt(s_hat) - sum of final masses and of cos theta of the top (W) in the partonic frame: the events reweighted by
pred/true (and by N's truth over H's), normalised, true against predicted; per bin median |log(pred/true)| and
median |pred/true - 1|.
"""
import base64, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
from neighbour_pools import PAIRS  # noqa: E402
from copy_collect import ARMS  # noqa: E402

# each arm by what differs between them (run configs read 2026-12-02): Daniel's catalogue, recipes/catalog_daniel_train.yaml
# (u u~ -> t t~ X trained, g g -> t t~ X held out), use_diagrams on/off; the no-top arm's recipe holds no top process;
# catalog_v4: trial 1262 has quantum-number inputs at 68224 steps, the pid/qn pair 4264 steps, use_PIDs the one change
ARM_NAMES = {"DlessIn": "network, with diagrams", "DlessInNoDiag": "network, without diagrams",
             "DlessInOrd": "network, with diagrams, order target", "DlessInOrd_notop": "network, no top process trained",
             "DlessIn_swaptth": r"network, with diagrams, $gg\to t\bar tH$ trained",
             "v4_trial1262": "network, quantum numbers, 68224 steps", "v4_pid": "network, particle IDs, 4264 steps",
             "v4_qn": "network, quantum numbers, 4264 steps"}
# pair labels, one line: the held-out process, then the trained neighbour's initial state
PAIR_LABEL = {"dc_uux_ttxh_at_dc_gg_ttxh": r"$gg\to t\bar tH$ ($u\bar u$ trained)",
              "dc_uux_ttxz_at_dc_gg_ttxz": r"$gg\to t\bar tZ$ ($u\bar u$ trained)",
              "dc_uux_ttxa_at_dc_gg_ttxa": r"$gg\to t\bar t\gamma$ ($u\bar u$ trained)",
              "dc_uux_gttx_at_dc_gg_gttx": r"$gg\to t\bar tg$ ($u\bar u$ trained)",
              "dc_gg_ttxh_at_dc_uux_ttxh": r"$u\bar u\to t\bar tH$ ($gg$ trained)",
              "v4_ddx_wpwm_at_v4_uux_wpwm": r"$u\bar u\to W^+W^-$ ($d\bar d$ trained)",
              "v4_epem_wpwm_at_v4_uux_wpwm": r"$u\bar u\to W^+W^-$ ($e^+e^-$ trained)"}
TEX = {"dc_gg_ttxh": r"$gg\to t\bar tH$", "dc_gg_ttxz": r"$gg\to t\bar tZ$", "dc_gg_ttxa": r"$gg\to t\bar t\gamma$",
       "dc_gg_gttx": r"$gg\to t\bar tg$", "v4_gg_httx": r"$gg\to t\bar tH$ (v4)", "v4_uux_wpwm": r"$u\bar u\to W^+W^-$",
       "dc_uux_ttxh": r"$u\bar u\to t\bar tH$", "dc_uux_ttxz": r"$u\bar u\to t\bar tZ$", "dc_uux_ttxa": r"$u\bar u\to t\bar t\gamma$",
       "dc_uux_gttx": r"$u\bar u\to t\bar tg$", "v4_ddx_wpwm": r"$d\bar d\to W^+W^-$", "v4_epem_wpwm": r"$e^+e^-\to W^+W^-$"}


def fetch(run, marker="COLLECT ", stem="copy"):
    out = subprocess.run(["site", "logs", run, "-n", "1000000"], capture_output=True, text=True).stdout.splitlines()
    j = next(l for l in out if l.startswith(marker))
    b = out[out.index("__B64__") + 1]
    os.makedirs(DATA, exist_ok=True)
    open(os.path.join(DATA, f"{stem}_collect.json"), "w").write(j.split(" ", 1)[1])
    open(os.path.join(DATA, f"{stem}_reads.npz"), "wb").write(base64.b64decode(b))
    print("fetched", run)


def kin(m, pdg):
    """sqrt(s_hat) - sum of final masses, and cos theta of the first final top (else W+, else the first final) against
    beam 1, in the partonic frame."""
    m = m.astype(np.float64)
    P = m[:, 0] + m[:, 1]
    mass = lambda p: np.sqrt(np.clip(p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1), 0, None))
    shat = mass(P)
    thr = mass(m[:, 2:]).sum(1)
    k = next((i for i in range(2, len(pdg)) if pdg[i] == 6), None) or next(
        (i for i in range(2, len(pdg)) if pdg[i] == 24), 2)
    b = P[:, 1:] / P[:, :1]                                  # boost to the partonic frame
    def boost(p):
        b2 = (b ** 2).sum(1); g = 1 / np.sqrt(1 - b2); bp = (b * p[:, 1:]).sum(1)
        e = g * (p[:, 0] - bp)
        v = p[:, 1:] + ((g - 1) * bp / np.where(b2 > 0, b2, 1) - g * p[:, 0])[:, None] * b
        return np.concatenate([e[:, None], v], 1)
    pt, pb = boost(m[:, k]), boost(m[:, 0])
    cos = (pt[:, 1:] * pb[:, 1:]).sum(1) / (np.linalg.norm(pt[:, 1:], axis=1) * np.linalg.norm(pb[:, 1:], axis=1))
    return shat - thr, cos


def boot_ratio(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); i = rng.integers(0, len(a), (n, len(a)))
    r = a[i].var(1) / b[i].var(1)
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def boot_med_ratio(a, b, n=2000, seed=0):
    """event bootstrap 95% interval of median|a - median a| / median|b - median b| (the median shape ratio)"""
    rng = np.random.default_rng(seed); i = rng.integers(0, len(a), (n, len(a)))
    m = lambda x: np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1)
    r = m(a[i]) / m(b[i])
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def boot_med_lo(d, n=2000, seed=0):
    """event bootstrap 2.5% bound of median|d - median d| (the median-measure separability)"""
    rng = np.random.default_rng(seed); x = d[rng.integers(0, len(d), (n, len(d)))]
    return float(np.quantile(np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1), .025))


def boot_var_lo(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.quantile(d[rng.integers(0, len(d), (n, len(d)))].var(1), .025))


# a conditioning (the one change between the two arms) changes the behaviour on a pair when the two arms' verdicts are
# YES and NO, or their C intervals do not overlap; otherwise level at one seed
CONTRASTS = [("DlessIn", "DlessInNoDiag"), ("v4_pid", "v4_qn"), ("DlessInOrd", "DlessInOrd_notop")]


def contrasts(res):
    out = {}
    for a, b in CONTRASTS:
        for k in sorted({k.split("|", 1)[1] for k in res["pairs"]}):
            ra, rb = res["pairs"].get(f"{a}|{k}"), res["pairs"].get(f"{b}|{k}")
            if ra and rb:
                apart = ra["C_95"][0] > rb["C_95"][1] or rb["C_95"][0] > ra["C_95"][1]
                out[f"{a} vs {b}|{k}"] = "changes" if {ra["verdict"], rb["verdict"]} == {"YES", "NO"} or apart else "level"
    return out


def main():
    js = json.load(open(os.path.join(DATA, "copy_collect.json")))
    z = np.load(os.path.join(DATA, "copy_reads.npz"))
    g = lambda arm, kind, p, k: z[f"{arm}|{kind}|{p}|{k}"] if f"{arm}|{kind}|{p}|{k}" in z.files else None
    res = {"repro": {a: js[a]["repro"] for a in ARM_NAMES if a in js}, "cka": {a: js[a]["cka"] for a in ARM_NAMES if a in js},
           "pairs": {}}
    for h, n in PAIRS:
        for arm in ARM_NAMES:
            qH, tH, fH = g(arm, "own", h, "q"), g(arm, "own", h, "t"), g(arm, "own", h, "logF")
            qN, tN, fN = g(arm, f"at_{h}", n, "q"), g(arm, f"at_{h}", n, "t"), g(arm, f"at_{h}", n, "logF")
            if qH is None or qN is None or not qH.size:
                continue
            rH, rN = g(arm, "own", h, "pool_row"), g(arm, f"at_{h}", n, "pool_row")
            _, i, j = np.intersect1d(rH, rN, return_indices=True)
            fH = fH[i] if fH.size else 0.0; fN = fN[j] if fN.size else 0.0
            q, t, qn, tn = qH[i] - fH, tH[i] - fH, qN[j] - fN, tN[j] - fN      # log|M|^2
            own = g(arm, "own", n, "q"), g(arm, "own", n, "t"), g(arm, "own", n, "logF")
            r = {"n": int(len(i)), "shape_own": float(np.var(q - t)), "shape_nb": float(np.var(q - tn)),
                 "mse_own": float(np.mean((q - t) ** 2)), "mse_nb": float(np.mean((q - tn) ** 2)),
                 "C": float(np.var(q - t) / np.var(q - tn)), "C_95": boot_ratio(q - t, q - tn),
                 "relabel_net": float(np.var(q - qn)), "relabel_true": float(np.var(t - tn)),
                 "var_t": float(np.var(t)), "var_tn": float(np.var(tn)),
                 "N_own_shape": float(np.var(own[0] - own[1])) if own[0] is not None and own[0].size else None,
                 # the copy slope: (q - t_H) regressed on (t_N@H - t_H); 1 a pure copy of N's shape, 0 none
                 "slope": float(np.polyfit(tn - t, q - t, 1)[0]),
                  # separable when the two truths' shape difference (its bootstrap 2.5% bound) exceeds the network's
                 # in-distribution shape error on the trained neighbour's own pool (no use of the held-out prediction)
                 "relabel_true_lo": boot_var_lo(t - tn),
                 # shape in the median: |log(pred/true)| with its median level removed, against each truth
                 "med_shape_own": float(np.median(np.abs((q - t) - np.median(q - t)))),
                 "med_shape_nb": float(np.median(np.abs((q - tn) - np.median(q - tn)))),
                 "med_N_own": (float(np.median(np.abs((own[0] - own[1]) - np.median(own[0] - own[1]))))
                               if own[0] is not None and own[0].size else None),
                 "med_abs_log": float(np.median(np.abs(q - t))), "med_abs_delta": float(np.median(np.abs(np.exp(q - t) - 1)))}
            r["separable"] = r["N_own_shape"] is not None and r["relabel_true_lo"] > r["N_own_shape"]
            r["verdict"] = ("not separable" if not r["separable"] else "YES" if r["C_95"][0] > 1
                            else "NO" if r["C_95"][1] < 1 else "partial")
            # the same verdict in CLAUDE.md's measure: C_med = median shape error vs own truth / vs the neighbour's
            r["C_med"] = r["med_shape_own"] / r["med_shape_nb"]; r["C_med_95"] = boot_med_ratio(q - t, q - tn)
            # gated in its own measure: the two truths' median shape difference above the network's on N's own pool
            r["relabel_true_med_lo"] = boot_med_lo(t - tn)
            r["separable_med"] = r["med_N_own"] is not None and r["relabel_true_med_lo"] > r["med_N_own"]
            r["verdict_med"] = ("not separable" if not r["separable_med"] else "YES" if r["C_med_95"][0] > 1
                                else "NO" if r["C_med_95"][1] < 1 else "partial")
            res["pairs"][f"{arm}|{n}_at_{h}"] = r
    res["contrasts"] = contrasts(res)
    # each held-out process's nearest training processes at the last layer (centred cosine of process-mean tokens)
    res["nearest"] = {a: {k.split("|", 1)[1]: v[-1] for k, v in js[a]["nearest"].items()
                          if k.startswith("own|") and k.split("|", 1)[1] in {h for h, _ in ARMS[a][1]}} for a in ARM_NAMES if a in js}
    json.dump(res, open(os.path.join(DATA, "copy_test.json"), "w"), indent=1)
    figures(res, g)
    print(json.dumps(res))   # bare last line: tools/verify_claims.py reads it


COL = {"DlessIn": "C0", "DlessInNoDiag": "C1", "DlessInOrd": "C2", "DlessInOrd_notop": "C3", "DlessIn_swaptth": "C0", "v4_trial1262": "C4", "v4_pid": "C5", "v4_qn": "C7"}   # set to ps.C.yellow below (C0..C6 are taken; black is the truth)
# the swapped network is the with-diagrams network on another training set: its colour, a square marker
MK = {"DlessIn_swaptth": "s"}


def figures(res, g):
    import matplotlib
    import matplotlib.pyplot as plt
    sys.path.insert(0, ROOT)
    import plot_style as ps
    ps.use()
    # 1: shape error against the held-out process's own truth and against its neighbour's, one row per pair (pairs on
    # the y axis so their labels stay horizontal), Daniel's split and our catalog in two panels (different models)
    COL["v4_qn"] = ps.C.yellow
    gc = "0.5"
    # the median figure (CLAUDE.md's measure) and the design's variances, each with the network's error on the trained
    # neighbour's own events as the reference marker
    for base, (ko, kn, kN), xlab in (
            ("copy_shape_errors", ("med_shape_own", "med_shape_nb", "med_N_own"),
             r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})-\mathrm{med}|$"),
            ("copy_shape_variance", ("shape_own", "shape_nb", "N_own_shape"),
             r"$\mathrm{var}(\log|\mathcal{M}|^2_{\rm pred}-\log|\mathcal{M}|^2_{\rm true})$")):
        fig, axs = ps.figure(1, 2)   # stacked: the one-line pair labels need the full width
        for ax, arms in zip(axs, ([a for a in ARM_NAMES if not a.startswith("v4_")], [a for a in ARM_NAMES if a.startswith("v4_")])):
            keys = [k for k in (f"{n}_at_{h}" for h, n in PAIRS) if any(f"{a}|{k}" in res["pairs"] for a in arms)]
            w = 0.8 / len(arms); vals = []; done = set()
            for ia, a in enumerate(arms):
                for ik, k in enumerate(keys):
                    r = res["pairs"].get(f"{a}|{k}")
                    if r is None:
                        continue
                    y = ik + (ia - (len(arms) - 1) / 2) * w
                    mk = MK.get(a, "o")   # labelled at its first row: an arm may hold only a later pair
                    ax.plot([r[ko]], [y], mk, color=COL[a], label=None if a in done else ARM_NAMES[a]); done.add(a)
                    ax.plot([r[kn]], [y], mk, mfc="none", color=COL[a])
                    vals += [r[ko], r[kn]]
                    if r[kN] is not None:
                        ax.plot([r[kN]], [y], "|", ms=9, mew=1.5, color=COL[a]); vals.append(r[kN])
            ax.plot([], [], "o", color=gc, label="true = held-out process")
            ax.plot([], [], "o", mfc="none", color=gc, label="true = trained process, held-out events")
            ax.plot([], [], "|", ms=9, mew=1.5, color=gc, label="trained process on its own events")
            ax.set_xscale("log"); ax.set_yticks(range(len(keys))); ax.set_yticklabels([PAIR_LABEL[k] for k in keys])
            ax.invert_yaxis()
            ax.set_xlabel(xlab)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())   # decade labels only: no collisions
            vals = [v for v in vals if v > 0]
            lo, hi = int(np.floor(np.log10(min(vals)))), int(np.ceil(np.log10(max(vals))))   # every point inside
            ax.set_xticks([10.0 ** e for e in range(lo, hi + 1)])
            ax.set_xticklabels([rf"$10^{{{e}}}$" for e in range(lo, hi + 1)])
            ax.set_xlim(10.0 ** lo, 10.0 ** hi)
            ax.set_ylim(len(keys) + 2.6, -0.9)   # the first row's bars clear of the top edge   # room under the pairs for the legend inside the axes
            ps.legend(ax, "lower right", ncol=2)
        ps.save(fig, os.path.join(FIGS, base))
    # 2: per pair, the events reweighted by pred/true and by neighbour/own truth, in the two variables
    for h, n in PAIRS:
        arms = [a for a in ARM_NAMES if f"{a}|{n}_at_{h}" in res["pairs"]]
        if not arms:
            continue
        m = g(arms[0], "own", h, "mom"); pdg = None
        import mg5_pipeline_final as mg
        pdg = mg.PROCESSES[h]["pdg_ids"]
        x1, x2 = kin(m, pdg)
        fig, axs = ps.figure(2, 2)
        # the neighbour is in every arm's training but the no-top arm's
        nlab = f"{TEX[n]} truth, trained" + ("\n(not by the no-top network)" if "DlessInOrd_notop" in arms else "")
        for col, (x, e, lab) in enumerate(((x1, np.geomspace(max(x1.min(), 1e-1), x1.max() * 1.0001, 25),
                                            r"$\sqrt{\hat s}-\sum m_f$ [GeV]"),
                                           (x2, np.linspace(-1, 1, 21), r"$\cos\theta_{t}$" if 6 in pdg else r"$\cos\theta_{W^+}$"))):
            tc = np.histogram(x, e)[0].astype(float)
            models, errs = [], []
            for a in arms:
                q, t, f = g(a, "own", h, "q"), g(a, "own", h, "t"), g(a, "own", h, "logF")
                d = (q - t)                                   # logF cancels
                wgt = np.exp(d); wgt *= len(wgt) / wgt.sum()  # shape: normalised to the events' count
                models.append({"label": ARM_NAMES[a], "edges": e, "pred": np.histogram(x, e, weights=wgt)[0],
                               "truth": tc, "style": {"color": COL[a]}})
                idx = np.digitize(x, e) - 1
                errs.append((a, [np.median(np.abs(d[idx == b])) if np.any(idx == b) else np.nan for b in range(len(e) - 1)]))
            tN, tH = g(arms[0], f"at_{h}", n, "t"), g(arms[0], "own", h, "t")
            fN, fH = g(arms[0], f"at_{h}", n, "logF"), g(arms[0], "own", h, "logF")
            dn = (tN - (fN if fN.size else 0)) - (tH - (fH if fH.size else 0))
            wn = np.exp(dn - dn.max()); wn *= len(wn) / wn.sum()
            ax = axs[0, col]
            rr = ps.true_pred_hist(ax, models, xlabel=lab)
            lo_r, hi_r = rr.get_ylim()
            if hi_r - lo_r > 3:   # a wide ratio range: its 0 and 1 labels crowd, so 1 and the top only
                rr.set_yticks([1, int(np.floor(hi_r))])
            for st in ax.patches:   # the helper's "truth": name the process, and that the networks never trained on it
                if st.get_label() == "truth":
                    st.set_label(f"{TEX[h]} truth, not trained")
            # the neighbour's truth on H's events: a second truth, not a prediction, so drawn whole above and kept out
            # of the pred/true panel (its empty bins have no ratio on any axis)
            ax.stairs(np.histogram(x, e, weights=wn)[0], e, color="0.6", ls="--", label=nlab)
            if col == 0:
                ax.set_xscale("log"); rr.set_xscale("log")
            ax.set_ylabel(r"$N_{\rm bin}\langle|\mathcal{M}|^2/|\mathcal{M}|^2_{\rm true}\rangle_{\rm bin}$")
            ps.process_label(ax, TEX.get(h, h))
            ax2 = axs[1, col]
            c = 0.5 * (e[1:] + e[:-1])
            for a, v in errs:
                ax2.plot(c, v, "o-", color=COL[a], ms=3, label=ARM_NAMES[a])
            if col == 0:   # one legend, in the bottom panel (room above its curves); the top panels share its colours
                ax2.plot([], [], color="k", label=f"{TEX[h]} truth, not trained")
                ax2.plot([], [], color="0.6", ls="--", label=nlab)
                ps.legend(ax2, "upper right", ncol=1)
            ax2.set_yscale("log"); ax2.set_xlabel(lab)
            ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            lo_y, hi_y = ax2.get_ylim()
            tick = lambda mm: [c * 10.0 ** k for k in range(-4, 4) for c in mm if lo_y <= c * 10.0 ** k <= hi_y]
            if len(tick((1,))) < 2:   # fewer than two decade labels: the sparsest 1-3 / 1-2-5 set with two, else plain
                tk = next((t for t in map(tick, ((1, 3), (1, 2, 5), (1, 2, 3, 5))) if len(t) >= 2), None)
                if tk:
                    ax2.set_yticks(tk, [f"{v:g}" for v in tk])
                else:
                    ax2.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
                    ax2.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
                ax2.set_ylim(lo_y, hi_y)
            if col == 0:
                ax2.set_xscale("log")
            ax2.set_ylabel(r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ps.save(fig, os.path.join(FIGS, f"copy_kin_{n}_at_{h}"))   # one file per pair: H has two neighbours


CONTROL_SRC = """
import json, sys
from analysis.common.readers import run_metrics, best_checkpoint
out = {}
for a in sys.argv[1:]:
    i, v, per = best_checkpoint(run_metrics(f"runs/catalog_norm_short/{a}"))
    out[a] = {"best_index": i, "val_loss_no_reg": v, "per_process": per}
print("CONTROL " + json.dumps(out))
"""


def control(arms=("DlessIn", "DlessIn_swaptth")):
    """the design's control: each network's best combined val_loss_no_reg (its run's last per_process_metrics.json, the
    sigma stage's), and the median per-process val_loss_no_reg over the processes both trained on (the combined one
    averages over different sets: the swap moves t t~ H processes in and out) -> data/copy_control.json
    (`copy_test.py control fetch`; `copy_test.py control` prints the saved read)"""
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    r = site_python(CONTROL_SRC, list(arms), "CONTROL")
    common = sorted(set.intersection(*(set(r[a]["per_process"]) for a in arms)))
    summ = {a: {"best_index": r[a]["best_index"], "val_loss_no_reg": r[a]["val_loss_no_reg"],
                "n_processes": len(r[a]["per_process"]),
                "median_common": float(np.median([r[a]["per_process"][p] for p in common]))} for a in arms}
    summ["n_common"] = len(common)
    json.dump(summ, open(os.path.join(DATA, "copy_control.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "control":   # `control fetch` reads the runs on CC; `control` the saved read
        control() if sys.argv[2:] == ["fetch"] else print(json.dumps(json.load(open(os.path.join(DATA, "copy_control.json")))))
    else:
        fetch(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "fetch" else main()
