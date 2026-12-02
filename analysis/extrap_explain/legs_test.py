"""extrap_explain step 3, extra legs: the local read of scripts/job_extrap_copy.sh's legs stages (collect_legs).
    python analysis/extrap_explain/legs_test.py fetch <collect run id>   -> data/legs_collect.json, data/legs_reads.npz
    python analysis/extrap_explain/legs_test.py                          -> data/legs_test.json (last line: the JSON), figs/legs_*
(a) Daniel's 40 2->4 probes, per arm, in the arm's target space (log|M|^2 + logF): the prediction q against the probe's
own truth t (e_own = q - t) and against its 2->3 parent's target at the Catani-Seymour-mapped event, read from the
parent's pool replaced row for row by the mapped events (neighbour_pools.py build_legs): e_par = q - t_P@map (exact),
e_net = q - q_P@map (the network's own parent there). C_med = median|e_own - med| / median|e_par - med| with its event
bootstrap 95% interval is the verdict; C_med_net, the variance index C and the copy slope b beside it. Separable in
the median when the 2.5% bootstrap bound of median|(t - t_P@map) - med| exceeds the arm's median|(q_P - t_P) - med|
on the parent's own pool (the variance verdict gated the same way in variance); refused or incomplete probes are
listed apart. (b) every read's parent rank at each layer (centred cosine of process-mean tokens), per set and family.
"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from copy_collect import legs_v4_probes  # noqa: E402
from copy_test import DATA, FIGS, ARM_NAMES, COL, boot_ratio, boot_med_ratio, boot_med_lo, boot_var_lo, fetch  # noqa: E402

FACT = os.path.join(ROOT, "analysis", "catalog_daniel", "data", "factorised_2to4")
DC = ["DlessIn", "DlessInNoDiag", "DlessInOrd", "DlessInOrd_notop"]
V4 = ["v4_trial1262", "v4_pid", "v4_qn"]
def _vng(b):   # the design's "Z/W + n g": one W or Z (|pdg| b) and only gluons besides it (repo-reviewer: no quarks)
    return lambda f: sum(abs(q) == b for q in f) == 1 and f.count(21) == len(f) - 1


# the design's families, by the finals' PDG ids (mg5_pipeline_final.PROCESSES)
FAMILY = {"HH": lambda f: f.count(25) >= 2, "ttH": lambda f: 6 in f and -6 in f and 25 in f,
          "Z+ng": _vng(23), "W+ng": _vng(24)}   # keys without spaces: % claim keys in results.tex


def _v4_set(s):
    import yaml
    return {e["name"] for e in yaml.safe_load(open(os.path.join(ROOT, "recipes", f"catalog_v4_heldout_{s}.yaml")))["processes"]}


V4_SET = {s: _v4_set(s) for s in ("H2", "H2p5")}
SET_NAMES = {"H2": "one leg more", "H2p5": r"$2\to5$", "+g": "+ gluon", "+a": "+ photon"}   # plain legend words for the held-out sets
NAMES = dict(ARM_NAMES, v4_trial1262="quantum numbers, 16x longer,\nbest of 8 tuned runs")   # trial 1262 = the quantum-number-input recipe at 68224 steps (16x the pair's 4264), best of its 8-trial HP search


def verdict(sep, lo, hi):
    return "not separable" if not sep else "YES" if lo > 1 else "NO" if hi < 1 else "partial"


def probe_read(g, arm, p, par):
    """the copy-for-legs numbers of one probe under one arm, None when a read is missing. All in the arm's target space
    (log|M|^2 + logF, F of each process at its own events): a network that copies its parent outputs the parent's target
    at the mapped event, so e_par = q_probe - t_parent@mapped (exact parent), e_net = q_probe - q_parent@mapped (the
    network's own parent there); e_own = q - t (logF cancels)."""
    q, t, rows = g(arm, p, "q"), g(arm, p, "t"), g(arm, p, "pool_row")
    qa, ta, fa, ra = (g(arm, f"at_{p}", par, k) for k in ("q", "t", "logF", "pool_row"))
    qp, tp = g(arm, par, "q"), g(arm, par, "t")
    if q is None or qa is None or qp is None or not q.size:
        return None
    _, i, j = np.intersect1d(rows, ra, return_indices=True)        # mapped pool row i is the probe's row i
    q, t, qa, ta = q[i], t[i], qa[j], ta[j]
    r = {"n": int(len(i))}
    zf = os.path.join(FACT, p + ".npz")               # the stored exact parent: the labeller's check, rows < 2000
    if os.path.exists(zf):
        t3 = np.load(zf)["t3"]; m = rows[i] < len(t3)
        r["max_dlog_t3_vs_stored"] = float(np.max(np.abs((ta - (fa[j] if fa.size else 0))[m] - np.log(t3[rows[i][m]]))))
    eo, ep, en = q - t, q - ta, q - qa
    md = lambda e: float(np.median(np.abs(e - np.median(e))))
    r.update({"C_med": md(eo) / md(ep), "C_med_95": boot_med_ratio(eo, ep), "C": float(np.var(eo) / np.var(ep)),
              "C_95": boot_ratio(eo, ep), "C_med_net": md(eo) / md(en), "C_med_net_95": boot_med_ratio(eo, en),
              "slope": float(np.polyfit(ta - t, eo, 1)[0]), "med_shape_own": md(eo), "med_shape_par": md(ep),
              "med_shape_net": md(en), "par_own_med": md(qp - tp), "par_own_var": float(np.var(qp - tp)),
              "split_med_lo": boot_med_lo(t - ta), "split_var_lo": boot_var_lo(t - ta)})
    r["verdict_med"] = verdict(r["split_med_lo"] > r["par_own_med"], *r["C_med_95"])
    r["verdict"] = verdict(r["split_var_lo"] > r["par_own_var"], *r["C_95"])
    r["verdict_med_net"] = verdict(r["split_med_lo"] > r["par_own_med"], *r["C_med_net_95"])
    return r


def ranks(near, par):
    """the parent's rank per layer, None when the parent is no training process"""
    return [l["rank_of_N"].get(par) for l in near] if par else None


def main():
    js = json.load(open(os.path.join(DATA, "legs_collect.json")))
    z = np.load(os.path.join(DATA, "legs_reads.npz"))
    g = lambda *k: z["|".join(k)] if "|".join(k) in z.files else None   # (arm, p, k) or (arm, at_<probe>, parent, k)
    res = {"probes": {}, "summary": {}, "nearest": {}}
    pool_refused = {r["probe"]: r["refused"] for r in js.get("pools", []) if "refused" in r}
    for arm in DC + V4:
        a = js.get(arm, {}); par = a.get("parent", {}); near = a.get("nearest", {})
        # step 5: catalog_v4's H2 / H2p5 probes with a trained parent, read per event (legs_own)
        v4e = {p: x for p, _, x in legs_v4_probes() if f"{arm}|{p}|q" in z.files} if arm in V4 else {}
        probes = sorted(p for p in par if p.startswith("d4")) + sorted(v4e)
        for p in probes:
            # a probe refused in legs_pools, or with a read missing, is listed apart, never dropped
            r = ({"refused": pool_refused[p]} if p in pool_refused else probe_read(g, arm, p, par[p])
                 or {"refused": "a read is missing (probe, its parent, or the parent at the mapped events)"})
            if r is not None:
                r["rank_last"] = (ranks(near.get(p, []), par[p]) or [None])[-1] if p in near else None
                res["probes"][f"{arm}|{p}"] = r
        sets = {"+g": [p for p in probes if p.endswith("_g")], "+a": [p for p in probes if p.endswith("_a")]} if arm in DC else {}
        if arm in V4:
            for s in ("H2", "H2p5", "H3"):
                import yaml
                names = {e["name"] for e in yaml.safe_load(open(os.path.join(ROOT, "recipes", f"catalog_v4_heldout_{s}.yaml")))["processes"]}
                sets[s] = sorted(names & set(near))
            import mg5_pipeline_final as mg
            for k, x in (("g", 21), ("a", 22), ("Z", 23), ("H", 25)):   # step 5's copy sets
                for s in ("H2", "H2p5"):
                    sets[f"{s}+{k}"] = [p for p in sets[s] + sorted(set(v4e) - set(sets[s])) if v4e.get(p) == x
                                         and p in V4_SET.get(s, ())]
            held = set().union(*(set(sets[s]) for s in ("H2", "H2p5", "H3")))
            for fam, has in FAMILY.items():
                # held-out processes only: step 5 adds per-event reads of training parents to `near`
                sets[fam] = sorted(p for p in near if p in held and has([int(q) for q in mg.PROCESSES[p]["pdg_ids"][2:]]))
        for s, ps in sets.items():
            rk = [ranks(near[p], par.get(p)) for p in ps if p in near]
            rk = [x for x in rk if x and x[-1] is not None]
            vs = [res["probes"][f"{arm}|{p}"] for p in ps if f"{arm}|{p}" in res["probes"]]
            vs = [v for v in vs if "refused" not in v]
            if "+" in s and s[:1] == "H":
                res.setdefault("sets", {})[s] = sorted(set(res.get("sets", {}).get(s, [])) | set(ps))
            res["summary"][f"{arm}|{s}"] = {
                "n": len(ps), "n_parent_trained": len(rk),
                "share_parent_first": float(np.mean([x[-1] == 1 for x in rk])) if rk else None,
                "median_rank_per_layer": [float(np.median([x[l] for x in rk])) for l in range(len(rk[0]))] if rk else None,
                "median_C_med": float(np.median([v["C_med"] for v in vs])) if vs else None,
                **{f"median_{k}": float(np.median([v[k] for v in vs])) if vs else None
                   for k in ("slope", "med_shape_own", "med_shape_par", "split_med_lo", "par_own_med")},
                "counts_med": {k: sum(v["verdict_med"] == k for v in vs) for k in ("YES", "partial", "NO", "not separable")},
                "counts_var": {k: sum(v["verdict"] == k for v in vs) for k in ("YES", "partial", "NO", "not separable")},
                "counts_med_net": {k: sum(v["verdict_med_net"] == k for v in vs) for k in ("YES", "partial", "NO", "not separable")},
                "refused": [p for p in ps if "refused" in res["probes"].get(f"{arm}|{p}", {})]}
            if arm in V4 and s == "ttH":
                res["nearest"][arm] = {p: near[p][-1]["top5"][0] for p in ps}
    json.dump(res, open(os.path.join(DATA, "legs_test.json"), "w"), indent=1)
    figures(res)
    print(json.dumps(res))   # bare last line: tools/verify_claims.py reads it


def figures(res):
    import matplotlib
    import matplotlib.pyplot as plt  # noqa: F401
    import plot_style as ps
    ps.use()
    COL["v4_qn"] = ps.C.yellow; gc = "0.5"
    def shape_panel(ax, arms, keys, ylabel):
        """per probe, the median shape error against its own truth (filled) and the mapped parent's target (open)"""
        keys = sorted(keys, key=lambda p: np.mean([res["probes"][f"{a}|{p}"]["med_shape_own"] for a in arms
                                                   if f"{a}|{p}" in res["probes"] and "refused" not in res["probes"][f"{a}|{p}"]] or [np.inf]))
        w = 0.8 / len(arms); vals = []
        for ia, a in enumerate(arms):
            for ik, p in enumerate(keys):
                r = res["probes"].get(f"{a}|{p}")
                if not r or "refused" in r:
                    continue
                y = len(keys) - 1 - ik + (ia - (len(arms) - 1) / 2) * w   # not inverted: make_room mis-grows an inverted axis
                # filled points light and under, rings opaque and on top: the rings stay readable where they overlap
                ax.plot([r["med_shape_own"]], [y], "o", ms=3, color=COL[a], alpha=0.4, mew=0, zorder=2)
                ax.plot([r["med_shape_par"]], [y], "o", ms=4, mfc="none", mew=0.9, color=COL[a], zorder=3)
                vals += [r["med_shape_own"], r["med_shape_par"]]
        for a in arms:                                   # the network colours, at full strength in the legend
            ax.plot([], [], "o", ms=3, color=COL[a], label=NAMES[a])
        ax.plot([], [], "o", color=gc, alpha=0.4, mew=0, label="error vs true process")
        ax.plot([], [], "o", ms=4, mfc="none", mew=0.9, color=gc, label="error vs process without\nthe extra particle")
        # the processes ordered by their error, rank 1 (smallest) at the top
        ax.set_xscale("log"); ax.set_yticks([len(keys) - 1, 0], ["1", str(len(keys))]); ax.set_ylabel(r"$\mathrm{rank}(\epsilon_p)$")
        ps.process_label(ax, ylabel)
        ax.set_xlabel(r"$\epsilon_p=\mathrm{med}\,|\Delta-\mathrm{med}\,\Delta|$" "\n" r"$\Delta=\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")   # two lines: one line overflows the canvas under matplotlib 3.10
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(-max(8, len(keys) // 3), len(keys) + max(2, len(keys) // 8))      # clear of the frame above; room under the probes for the legend inside the axes
        ps.legend(ax, "lower right", ncol=2)
        return vals

    def same_x(axs, vals):
        """one x range for every panel of a figure, whole decades around all points"""
        if vals:
            lo, hi = int(np.floor(np.log10(min(vals)))), int(np.ceil(np.log10(max(vals))))
            for ax in axs:
                ax.set_xlim(10.0 ** lo, 10.0 ** hi)
    # 1: Daniel's probes (+g, +a), the four Daniel arms
    fig, axs = ps.figure(2, 1)
    vals = []
    for ax, tag in zip(axs, ("_g", "_a")):
        vals += shape_panel(ax, DC, sorted({k.split("|")[1] for k in res["probes"] if k.endswith(tag) and k.split("|")[0] in DC}),
                    "one gluon more" if tag == "_g" else "one photon more")
    same_x(axs, vals)
    ps.save(fig, os.path.join(FIGS, "legs_shape_errors"))
    # 1b (step 5): catalog_v4's probes with a trained parent, one leg more (grouped by the added particle) and 2->5
    v4p = {s: [p for k in ("g", "a", "Z", "H") for p in res.get("sets", {}).get(f"{s}+{k}", [])] for s in ("H2", "H2p5")}
    if any(v4p.values()):
        fig, axs = ps.figure(2, 1)
        vals = []
        for ax, s in zip(axs, ("H2", "H2p5")):
            vals += shape_panel(ax, V4, v4p[s], SET_NAMES[s])
        same_x(axs, vals)
        ps.save(fig, os.path.join(FIGS, "legs_v4_shape_errors"))
    # 2: the parent's median rank among the training processes against layer, per arm and set
    fig, axs = ps.figure(2, 1)
    for ax, arms, sets in ((axs[0], DC, ("+g", "+a")), (axs[1], V4, ("H2", "H2p5"))):
        for a in arms:
            for s, ls in zip(sets, ("-", "--")):
                m = res["summary"].get(f"{a}|{s}", {}).get("median_rank_per_layer")
                if m:
                    ax.plot(range(len(m)), m, ls, marker="o", ms=3, color=COL[a], label=NAMES[a] if s == sets[0] else None)
        for s, ls in zip(sets, ("-", "--")):   # the set by line style, the network by colour: one entry each keeps the legend in its box
            ax.plot([], [], ls, color="0.5", label=SET_NAMES.get(s, s))
        ax.set_yscale("log"); ax.set_xlabel(r"layer $\ell$"); ax.set_ylabel(r"$\mathrm{med}\,\mathrm{rank}_\ell(p_{-1})$")
        ax.set_ylim(0.7, 3e6)   # room above the curves for the legend inside the axes
        ps.legend(ax, "upper left", ncol=1)
    ps.save(fig, os.path.join(FIGS, "legs_parent_rank"))


if __name__ == "__main__":
    fetch(sys.argv[2], "LEGS ", "legs") if len(sys.argv) > 2 and sys.argv[1] == "fetch" else main()
