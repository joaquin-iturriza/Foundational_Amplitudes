#!/usr/bin/env python3
"""zng_uq_benchmark: our runs and the lloca-experiments-uq networks on the same 1e6 test events per multiplicity.

    python analysis/zng_uq/benchmark.py collect [--theirs <study dir>] [--out analysis/zng_uq/data/benchmark.json]  (CC)
    python analysis/zng_uq/benchmark.py uq2collect --out <json>   (each site with preproc_zngarch runs; step 18)
    python analysis/zng_uq/benchmark.py plot [--data analysis/zng_uq/data/benchmark.json]                         (local)

collect (on the site with the data): per multiplicity n = 1..4,
  ours   runs/kit/kit_<A|A_ft>_uq_z<g..>_me2_n500000_t12500*/kit_benchmark/{predictions.h5, sigma_ln.npy} (kit_predict),
         truth from $DATA_DIR/zng_uq/uq_<proc>.h5 bulk_test (their test events, in their order)
  theirs <study>/z<n>g/<net>/preds_test_0.npz (their experiment_uq.py: log_truth, log_mu, log_sigma2_tot, index);
         their test indices must equal our split_idx/test, event by event, else the run is refused.
Every metric is their experiments/uq/metrics.py definition, in ln|M|^2: Delta = expm1(mu - truth), pull =
(truth - mu) / sigma. Written per arm: median, q90, q99 |Delta|, pull mean and std, coverage of +-1 sigma, and the
|Delta| and pull histograms on fixed bins (the figure's data).
"""
import argparse
import glob
import sys
import json
import os, re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROCS = {1: "zg", 2: "zgg", 3: "zggg", 4: "zgggg"}
NETS = {"slim": "LGATr-slim", "lloca": "LLoCa-Transformer", "transformer": "Transformer", "mlp": "MLP"}
OURS = {"A": "from scratch", "A_ft": "fine-tuned"}
SP = ", Suprio's protocol"
# (mode, run-dir suffix, label, val every n steps): the 12,500-step runs at kit_hpo_uug_T hp1677, then B2 (D484): the
# same network under Suprio's protocol (Adam 1e-3, batch 1024, RLROP, early stopping, <= 2e5 steps, validation every 1000)
ARMS = [(m, "t12500", lab, None) for m, lab in OURS.items()] + \
       [(m, "t200000_suprio_protocol", lab + SP, 1000) for m, lab in OURS.items()]
# B1 (D484): our protocol at HPs searched per multiplicity (sweep/sweep_config_tp_zng_hpo_<p>.yaml, DyHPO, 8 trials):
# scratch = at n=1 the lowest-val passing trial (tools/kit_curves.py sweep's choice, trial_1612); at n=2..4 no trial
# passes the curve test (0/8 each, b1_search.json), so each search's lowest-val trial, flagged in every figure, scored
# on the test events by job_kit.sh KIT_SCORE_DIR; fine-tuned from 1262 at the passing trial's HPs (n=1 only)
SH = ", searched HPs"
ARMS += [("A_ft", "t12500_b1_hp1612", OURS["A_ft"] + SH, None)]
B1_SCR = {1: "runs/tp_zng_hpo_zg/trial_1612", 2: "runs/tp_zng_hpo_zgg/trial_0353", 3: "runs/tp_zng_hpo_zggg/trial_0494",
          4: "runs/tp_zng_hpo_zgggg/trial_0238"}
ZS = "pretraining only, zero-shot"
# D498 protocol test (step 16), from scratch: (a) B1's HPs at batch 1024 for 2e5 steps, (b) B2's Adam/plateau at batch
# 16384 for 12,500 steps; lxplus run dirs carry a "_lxplus" suffix, hence the glob; read by ptcollect on each site
PT = [("A", "t200000_protocol_test_ours_bs1024*", "ours at batch 1024", None),
      ("A", "t12500_protocol_test_adam_plateau_bs16384*", "Adam plateau at batch 16384", None)]
DBINS = np.logspace(-8, 1, 91)          # |Delta| bins
PBINS = np.linspace(-6, 6, 121)         # pull bins


def metrics(truth, mu, sigma):
    """Their point_metrics and gaussian_metrics (experiments/uq/metrics.py), the numbers this study reads."""
    ad = np.abs(np.expm1(mu - truth))
    # median |ln(|M|^2_pred/|M|^2_true)| (D636), the headline measure of preproc_settle, beside median |Delta|
    out = {"n": int(len(truth)), "median_abs_delta": float(np.median(ad)), "median_abs_ln": float(np.median(np.abs(mu - truth))),
           "q90_abs_delta": float(np.quantile(ad, 0.9)), "q99_abs_delta": float(np.quantile(ad, 0.99)),
           "mse_log": float(np.mean((mu - truth) ** 2)),
           "hist_abs_delta": np.histogram(np.clip(ad, DBINS[0], DBINS[-1]), DBINS)[0].tolist()}
    if sigma is not None:
        pull = (truth - mu) / sigma
        out.update({"pull_mean": float(np.mean(pull)), "pull_std": float(np.std(pull)),
                    "cov_0.68": float(np.mean(np.abs(pull) <= 0.994457883)),
                    "sigma_median": float(np.median(sigma)),
                    "hist_pull": np.histogram(np.clip(pull, PBINS[0], PBINS[-1]), PBINS)[0].tolist()})
    return out


def collect(theirs, out):
    import h5py
    data = {"bins_abs_delta": DBINS.tolist(), "bins_pull": PBINS.tolist(), "runs": {}}
    root = os.path.join(os.environ.get("PROJECT_DIR", "."), "runs", "kit")
    for n, p in PROCS.items():
        with h5py.File(os.path.join(os.environ["DATA_DIR"], "zng_uq", f"uq_{p}.h5"), "r") as f:
            truth = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
            test_idx = f["split_idx/test"][:]
            # the UQ repo standardises log|M|^2 with the training events' mean/std (README_uq; first 5e5 = our n_train)
            std_train = float(np.std(np.log(10.0) * f["bulk_train/bulk/log10_me2"][:500000]))
        b1 = [(os.path.join(os.environ.get("PROJECT_DIR", "."), B1_SCR[n]), OURS["A"] + SH)]
        # preproc_settle's Z+ng runs (fine-tunes, from-scratch controls, n<=1 parents), labelled "pre <tag>"; a run
        # superseded by its _r2 rerun is skipped
        pre = sorted(glob.glob(os.path.join(root, f"kit_A*_uq_{p}_me2_n*_t*_pre_*_seed*")))
        rn = lambda d: int((re.search(r"_r(\d+)_seed", d) or [0, 1])[1])   # noqa: E731  (no suffix = run 1)
        last = {}
        for d in pre:   # a run superseded by a later _rN rerun is skipped
            b = re.sub(r"_r\d+_seed", "_seed", d)
            last[b] = max(last.get(b, d), d, key=rn)
        pre = [(d, "pre " + os.path.basename(d).split("_pre_", 1)[1].rsplit("_seed", 1)[0]) for d in pre
               if last[re.sub(r"_r\d+_seed", "_seed", d)] == d]
        for d, label in [(d, label) for mode, suffix, label, _ in ARMS
                         for d in sorted(glob.glob(os.path.join(root, f"kit_{mode}_uq_{p}_me2_n500000_{suffix}")))] + b1 + pre:
                if "smoke" in d:
                    continue
                kb = os.path.join(d, "kit_benchmark")
                if not os.path.exists(os.path.join(kb, "predictions.h5")):
                    continue
                with h5py.File(os.path.join(kb, "predictions.h5"), "r") as f:
                    mu = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
                sg = os.path.join(kb, "sigma_ln.npy")
                sigma = np.load(sg)[-len(mu):] if os.path.exists(sg) else None    # bulk_test is the last block
                assert f"{label}|{n}" not in data["runs"], f"{d}: a second run of {label}, n={n}; name the one to read"
                data["runs"][f"{label}|{n}"] = dict(metrics(truth, mu, sigma), run=d, arm=label, n_gluons=n,
                                                       std_train_ln=std_train)
                data["runs"][f"{label}|{n}"]["mse_std"] = data["runs"][f"{label}|{n}"]["mse_log"] / std_train ** 2
        # the catalog_v4 pretraining zero-shot (scripts/job_zng_zeroshot.sh, tools/zero_shot_parent.py): t, q, s in the
        # scored target's ln units (a target factor divides both, so q - t is the ln residual of |M|^2)
        # and preproc_settle's Z+ng parents n<=k (scripts/job_zng_zeroshot.sh, out zng_joint_<parent>): each n of the
        # parent's recipe and n = k+1 zero-shot, at the parent's pooled statistics, labelled "joint <parent>"
        zfs = [(os.path.join(root, "zng_zeroshot_1262_n1000000", "preds", f"kit_uq_{p}__me2.npz"), ZS)] + [
            (f, "joint " + f.split(os.sep)[-3][len("zng_joint_"):])
            for f in sorted(glob.glob(os.path.join(root, "zng_joint_*", "preds", f"kit_uq_{p}__me2.npz")))
            if "smoke" not in f]   # a scorer smoke reads 1e5 events, not the 1e6 test split
        for zf, arm in zfs:
            if not os.path.exists(zf):
                continue
            z = np.load(zf)
            assert len(z["t"]) == len(truth), f"zero-shot {p}: {len(z['t'])} events, not the {len(truth)} test events"
            assert len(z["q"]), f"{zf}: no prediction (a per-process parent has no statistics for a new process)"
            data["runs"][f"{arm}|{n}"] = dict(metrics(z["t"].astype(np.float64), z["q"].astype(np.float64),
                                                      z["s"].astype(np.float64) if len(z["s"]) else None),
                                              run=zf, arm=arm, n_gluons=n, std_train_ln=std_train)
            data["runs"][f"{arm}|{n}"]["mse_std"] = data["runs"][f"{arm}|{n}"]["mse_log"] / std_train ** 2
            if arm != ZS:
                # beside the raw read at the pooled statistics: the read after the best affine map of q onto t fitted on
                # these test events (level and scale placed by the truth; the shape alone, fig:zero_shot_jcaus right)
                t64, q64 = z["t"].astype(np.float64), z["q"].astype(np.float64)
                ab = np.polyfit(q64, t64, 1)
                data["runs"][f"{arm} affine-mapped|{n}"] = dict(metrics(t64, np.polyval(ab, q64), None), run=zf,
                                                                 arm=arm + " affine-mapped", n_gluons=n, affine_ab=ab.tolist())
        for net, label in NETS.items():
            f = os.path.join(theirs, f"z{n}g", net, "preds_test_0.npz") if theirs else ""
            if not os.path.exists(f):
                continue
            z = np.load(f)
            assert np.array_equal(z["index"], test_idx), f"{f}: their test events are not ours"
            assert np.allclose(z["log_truth"], truth, rtol=0, atol=1e-9), f"{f}: their truth differs from ours"
            data["runs"][f"{label}|{n}"] = dict(metrics(z["log_truth"], z["log_mu"], np.sqrt(z["log_sigma2_tot"])),
                                                run=f, arm=label, n_gluons=n)
    json.dump(data, open(out, "w"), indent=1)
    for k, v in data["runs"].items():
        print(k, {a: v[a] for a in ("median_abs_delta", "pull_std") if a in v})


def uq2collect(out):
    """preproc_settle step 18 (D672 b): LLoCa against L-GATr slim on Suprio's split (tools/zng_uq.py --split uq2: 1e6
    train, 5e5 test, uq2_<proc>.h5), per n and loss, on the site the runs are on (one --out per site). The 7 runs per
    model are runs/kit/kit_A_uq2_<proc>_me2_n1000000_t200000_preproc_zngarch_<m>_n<n>_<het|mse>; the n=4
    heteroscedastic cell is the best trial of the model's Z+4g search, scored in its trial dir (zngarch_launch.py
    KIT_SCORE_DIR runs/preproc_zngarch_<m>_z4g/trial_<i>; only that trial has a kit_benchmark)."""
    import h5py
    data = {"bins_abs_delta": DBINS.tolist(), "bins_pull": PBINS.tolist(), "runs": {}}
    root = os.environ.get("PROJECT_DIR", ".")
    for n, p in PROCS.items():
        with h5py.File(os.path.join(os.environ["DATA_DIR"], "zng_uq", f"uq2_{p}.h5"), "r") as f:
            truth = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
            std_train = float(np.std(np.log(10.0) * f["bulk_train/bulk/log10_me2"][:1000000]))   # first 1e6 = train
        for m in ("lloca", "slim"):
            for loss in ("het", "mse"):
                ds = sorted(glob.glob(os.path.join(root, "runs", "kit",
                                                   f"kit_A_uq2_{p}_me2_n1000000_t200000_preproc_zngarch_{m}_n{n}_{loss}*")))
                if n == 4 and loss == "het":
                    ds = [d for d in sorted(glob.glob(os.path.join(root, "runs", f"preproc_zngarch_{m}_z4g", "trial_*")))
                          if os.path.exists(os.path.join(d, "kit_benchmark", "predictions.h5"))]
                ds = [d for d in ds if os.path.exists(os.path.join(d, "kit_benchmark", "predictions.h5"))]
                if not ds:
                    continue
                assert len(ds) == 1, f"{m} n={n} {loss}: {len(ds)} scored runs {ds}; name the one to read"
                kb = os.path.join(ds[0], "kit_benchmark")
                with h5py.File(os.path.join(kb, "predictions.h5"), "r") as f:
                    mu = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
                assert len(mu) == len(truth), f"{ds[0]}: {len(mu)} predictions, not the {len(truth)} test events"
                sg = os.path.join(kb, "sigma_ln.npy")
                sigma = np.load(sg)[-len(mu):] if loss == "het" and os.path.exists(sg) else None   # bulk_test is the last block
                k = f"{m} {loss}|{n}"
                data["runs"][k] = dict(metrics(truth, mu, sigma), run=ds[0], arm=f"{m} {loss}", n_gluons=n,
                                       std_train_ln=std_train)
                data["runs"][k]["mse_std"] = data["runs"][k]["mse_log"] / std_train ** 2
    json.dump(data, open(out, "w"), indent=1)
    for k, v in data["runs"].items():
        print(k, {a: v[a] for a in ("median_abs_ln", "median_abs_delta", "pull_std") if a in v})


PROC_LAB = {1: r"$q\bar q\to Zg$", 2: r"$q\bar q\to Zgg$", 3: r"$q\bar q\to Zggg$", 4: r"$q\bar q\to Zgggg$"}


def plot(path, curves=None):
    """(a) median |Delta| against n; (b) |Delta| on Z+4g; (c) pulls per n against N(0,1); (d) val/train mu-MSE curves per n (curve test)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import plot_style as ps
    ps.use()
    d = json.load(open(path))
    col = {"from scratch": ps.C.blue, "fine-tuned": ps.C.vermillion, ZS: "k"}
    col.update({a + SP: col[a] for a in OURS.values()})
    col.update({a + SH: col[a] for a in OURS.values()})
    ls = lambda a: "--" if a.endswith(SP) else (":" if a.endswith(SH) else "-")
    # legend labels: ", Suprio" = trained under Suprio's protocol
    # B1 scratch at n where no trial of the search passes the curve test (b1_search.json chosen None: n = 2, 3, 4): the
    # search's lowest-validation trial, flagged (passed design 2026-11-17: "none passes -> report our setup's floor,
    # flagged"); drawn as open markers in (a) and named in every legend
    b1 = json.load(open(os.path.join(HERE, "data", "b1_search.json")))
    fails = sorted(n for n, p in PROCS.items() if b1[f"tp_zng_hpo_{p}"]["chosen"] is None)
    flag = ",\nfails curve test, $n=" + ",".join(map(str, fails)) + "$" if fails else ""
    lab = lambda a: {ZS: "zero-shot", NETS["lloca"]: "Suprio's network", OURS["A"] + SH: "scratch, searched" + flag}.get(
        a, a.replace("from scratch", "scratch").replace(SP, ", Suprio").replace(SH, ", searched"))
    col.update({NETS["lloca"]: ps.C.green})
    arms = [a for a in [x[2] for x in ARMS] + [OURS["A"] + SH, ZS] + list(NETS.values()) if any(v["arm"] == a for v in d["runs"].values())]
    figs = os.path.join(HERE, "figs")
    os.makedirs(figs, exist_ok=True)
    ours = lambda a, key: sorted((v["n_gluons"], v[key]) for v in d["runs"].values() if v["arm"] == a)
    # (a)
    fig, (axl, cell) = ps.figure(2)
    for a in arms:
        pts = ours(a, "median_abs_delta")
        axl.plot(*zip(*pts), "o", linestyle=ls(a), color=col[a], label=lab(a))
        if a == OURS["A"] + SH:   # the flagged points (no trial passes the curve test) open
            q = [v for v in pts if v[0] in fails]
            if q:
                axl.plot(*zip(*q), "o", linestyle="none", color=col[a], markerfacecolor="white")
    axl.set_ylabel(r"median $|\Delta|$, $\Delta=|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2-1$")
    axl.set_yscale("log"); axl.set_xlabel("number of gluons $n$"); axl.set_xticks([1, 2, 3, 4])
    # the legend in a cell of its own: eight entries in the panel covered the zero-shot curve
    ps.legend_cell(cell, axl)
    ps.save(fig, os.path.join(figs, "zng_median_delta"))
    # (b)
    fig, (ax, cell) = ps.figure(2)
    for a in [a for a in arms if f"{a}|4" in d["runs"]]:
        h = np.asarray(d["runs"][f"{a}|4"]["hist_abs_delta"], float)
        ax.stairs(h / h.sum(), d["bins_abs_delta"], color=col[a], linestyle=ls(a), label=lab(a))
    ax.set_xscale("log"); ax.set_xlabel(r"$|\Delta|$, $\Delta=|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2-1$")
    # the legend in a cell of its own: in the panel it covered Suprio's peak
    ax.set_ylabel("fraction of test events"); ps.legend_cell(cell, ax); ps.process_label(ax, PROC_LAB[4])
    ps.save(fig, os.path.join(figs, "zng_delta_z4g"))
    # (c)
    b = np.asarray(d["bins_pull"]); x = np.linspace(b[0], b[-1], 481)
    fig, axs = ps.figure(2, 3)
    for n, ax in zip((1, 2, 3, 4), axs.flat):
        for a in [a for a in arms if f"{a}|{n}" in d["runs"]]:
            h = np.asarray(d["runs"][f"{a}|{n}"]["hist_pull"], float)
            ax.stairs(h / h.sum(), b, color=col[a], linestyle=ls(a), label=lab(a))
        ax.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi) * (b[1] - b[0]), "k:", label=r"$\mathcal{N}(0,1)$")
        ax.set_xlabel(r"pull $(\ln|\mathcal{M}|^2-\mu)/\sigma$"); ax.set_ylabel("fraction of test events")
        ps.process_label(ax, PROC_LAB[n])
    # the legend in the two spare cells of a 2x3 (in the n=1 panel it covered the data), split across them
    h, l = axs[0][0].get_legend_handles_labels()
    k = (len(l) + 1) // 2
    for cell, sl in ((axs[2][0], slice(0, k)), (axs[2][1], slice(k, None))):
        cell.set_axis_off(); cell.legend(h[sl], l[sl], loc="center", frameon=False)
    ps.save(fig, os.path.join(figs, "zng_pulls"))
    # (d)
    if curves:
        c = json.load(open(curves))
        for suffix, name in (("t12500", "zng_curves"), ("t200000_suprio_protocol", "zng_curves_suprio")):
            fig, axs = ps.figure(2, 2)
            for n, ax in zip((1, 2, 3, 4), axs.flat):
                for m, _, a, every in [x for x in ARMS if x[1] == suffix]:
                    r = c.get(f"kit_{m}_uq_{PROCS[n]}_me2_n500000_{suffix}")
                    if not r:
                        continue
                    # the 12,500-step runs: evaluations evenly over 12,500 steps; B2: one every `every` steps
                    st = np.arange(1, len(r["val"]) + 1) * (every or 12500 / len(r["val"]))
                    a0 = lab(a)
                    ax.plot(st, r["val"], color=col[a], label=a0 + ", validation")
                    ax.plot(st, [np.nan if x is None else x for x in r["train"]], color=col[a], linestyle=":",
                            label=a0 + ", training")
                ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(r"MSE$(\mu)$")
                ps.process_label(ax, PROC_LAB[n])
            ps.legend(axs[0][0], "lower left")
            ps.save(fig, os.path.join(figs, name))


PARENT = "runs/catalog_v4_long/best_cov_v4_long_hpo8_cc_68224_trial_1262/sigma_stage"
PARENT_SITE = r'''
import json, sys
import numpy as np
z = np.load(sys.argv[1] + "/preds_val.npz")
names = list(z["names"]); out = {}
for p in ("v4_bbx_gz", "v4_bbx_ggz", "v4_bbx_gggz"):
    m = z["process_id"] == names.index(p)
    r = np.log(z["raw_pred"][m, 0]) - np.log(z["raw_truth"][m, 0])
    out[p] = {"n": int(m.sum()), "median_abs_delta": float(np.median(np.abs(np.expm1(r)))),
              "median_abs_ln": float(np.median(np.abs(r))), "mse_ln": float(np.mean(r ** 2))}
print("PARENTBBX " + json.dumps(out))
'''


def parent(out):
    """1262's own level on its b b~ -> Z+1..3g training processes (massless b: the same tree |M|^2 as d d~ -> Z+ng):
    median |Delta| and MSE of ln|M|^2 on its validation events (sigma_stage/preds_val.npz, mu frozen = the best)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from analysis.common.readers import site_python
    d = site_python(PARENT_SITE, [PARENT], "PARENTBBX")
    json.dump(d, open(out, "w"), indent=1)
    print(json.dumps(d))


def summary(path, curves):
    """The numbers docs/results.tex quotes, one JSON line (verify_claims): per arm (scr, ft, zs) and n the median |Delta|,
    MSE of standardised ln|M|^2, pull std, 68% coverage; per trained run the curve test."""
    d = json.load(open(path))
    short = {"from scratch": "scr", "fine-tuned": "ft", ZS: "zs", "from scratch" + SP: "scr_sp", "fine-tuned" + SP: "ft_sp",
             OURS["A"] + SH: "scr_sh", OURS["A_ft"] + SH: "ft_sh", NETS["lloca"]: "suprio",
             PT[0][2]: "pt_a", PT[1][2]: "pt_b"}
    out = {}
    pts = [os.path.join(HERE, "data", f"protocol_test_delta_{s}.json") for s in ("lxplus", "cc")]
    # Suprio's network has no mse_std (collect computes it only for our runs): None there
    for v in list(d["runs"].values()) + [v for f in pts if os.path.exists(f) for v in json.load(open(f))["runs"].values()]:
        if v["arm"] in short:
            o = out.setdefault(short[v["arm"]], {}).setdefault(str(v["n_gluons"]), {})
            o.update(median=v["median_abs_delta"], mse_std=v.get("mse_std"), mse_ln=v["mse_log"],
                     pull_std=v.get("pull_std"), cov68=v.get("cov_0.68"), sigma_median=v.get("sigma_median"))
    if curves and os.path.exists(curves):
        c = json.load(open(curves))
        for m, sfx, a in (("A", "t12500", "scr"), ("A_ft", "t12500", "ft"), ("A", "t200000_suprio_protocol", "scr_sp"),
                          ("A_ft", "t200000_suprio_protocol", "ft_sp")):
            for n, p in PROCS.items():
                r = c.get(f"kit_{m}_uq_{p}_me2_n500000_{sfx}")
                if r:
                    out[a][str(n)].update(separation=r["separation"], well=r["well"], best_step=r["best_step"])
        out["n_well"] = sum(r["well"] for k, r in c.items() if k.endswith("t12500"))
        out["n_well_sp"] = sum(r["well"] for k, r in c.items() if k.endswith("suprio_protocol"))
    # test median |Delta| ratios the text quotes: protocol-test arms over their controls, B2 over Suprio's network
    for n in map(str, PROCS):
        out.setdefault("ratio", {})[n] = {k: out[a][n]["median"] / out[b][n]["median"] for k, a, b in
                                          (("a_b1", "pt_a", "scr_sh"), ("b_b2", "pt_b", "scr_sp"), ("b2_suprio", "scr_sp", "suprio"))
                                          if a in out and b in out}
    b1 = json.load(open(os.path.join(HERE, "data", "b1_search.json")))
    out["b1_pass"] = {str(n): sum(bool(t.get("well")) for t in b1[f"tp_zng_hpo_{p}"]["trials"]) for n, p in PROCS.items()}
    print(json.dumps(out))


STDREAD = r"""
import json, sys
print("ZNGSTD " + json.dumps({d: json.load(open(d + "/data_stats.json"))["prepd_std"][0] for d in sys.argv[1:]}))
"""


def stds(out):
    """The target's standardisation std of B1's best trials and the B2 scratch runs per n (data_stats.json prepd_std, read
    on CC), asserted equal per n -> analysis/zng_uq/data/zng_std.json {n: std}: standardised MSE x std^2 = MSE(ln|M|^2)"""
    from analysis.common.readers import site_python
    b2 = {n: f"runs/kit/kit_A_uq_{p}_me2_n500000_t200000_suprio_protocol" for n, p in PROCS.items()}
    r = site_python(STDREAD, list(B1_SCR.values()) + list(b2.values()), "ZNGSTD")
    for n in PROCS:
        assert abs(r[B1_SCR[n]] / r[b2[n]] - 1) < 1e-12, (n, r[B1_SCR[n]], r[b2[n]])
    json.dump({str(n): r[B1_SCR[n]] for n in PROCS}, open(out, "w"), indent=1)
    print(open(out).read())


def b1b2(curves, search):
    """zng_b1_vs_b2 (2x2, one panel per n): validation and training MSE(ln|M|^2) of the mean against training events
    seen (step x batch) for B1's best trial (our protocol at searched HPs: MuonAdamW, WSD, batch 16384, 12,500 steps,
    validation every 250 steps) and B2 (our network under Suprio's protocol: Adam 1e-3, batch 1024, plateau decay,
    early stopping, validation every 1000 steps), both from scratch on the same 5e5 training events per n; the
    training curve is the mean's MSE on 2000 fixed training events (evaluation.train_subsample)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import plot_style as ps
    ps.use()
    c, b = json.load(open(curves)), json.load(open(search))
    STD = {int(k): v for k, v in json.load(open(os.path.join(HERE, "data", "zng_std.json"))).items()}
    fig, axs = ps.figure(ncols=2, nrows=2)
    res = {}
    for n, ax in zip(PROCS, axs.flat):
        p = PROCS[n]
        t1 = next(t for t in b[f"tp_zng_hpo_{p}"]["trials"] if t["file"].startswith(B1_SCR[n].rsplit("trial_", 1)[1].join(["hp", "_"])))
        t2 = c[f"kit_A_uq_{p}_me2_n500000_t200000_suprio_protocol"]
        rows = []
        for t, every, col, lab in ((t1, 12500 / len(t1["val"]), ps.C.blue, "our protocol, searched HPs"),
                                   (t2, 1000, ps.C.vermillion, "Suprio's protocol")):
            bs = t["hp"]["training.batchsize"]   # each run's own (16384 fixed in the B1 searches, 1024 in B2)
            x = (np.arange(len(t["val"])) + 1) * every * bs
            v, tr = np.array(t["val"]) * STD[n] ** 2, np.array(t["train"]) * STD[n] ** 2
            ax.plot(x, v, color=col, label=lab + ", validation")
            ax.plot(x, tr, color=col, linestyle="--", label=lab + ", training")
            i = int(np.argmin(v))
            rows.append((lab, x[i], v[i], v[-1], tr[-1], x[-1], v[-1] / tr[-1], v[i] / tr[i]))
        # D498 protocol test (zng_uq_benchmark step 16): (a) B1's HPs at batch 1024 for 2e5 steps, (b) B2's Adam/plateau at
        # batch 16384, validation every 62 steps; curves from tools/kit_curves.py runs (protocol_test_{lxplus,cc}.json)
        pt = {}
        for f in ("protocol_test_lxplus.json", "protocol_test_cc.json"):
            pt.update(json.load(open(os.path.join(HERE, "data", f))))
        for tag, T, col, lab, ctl in (("t200000_protocol_test_ours_bs1024", 200000, ps.C.sky, "ours at batch 1024", 0),
                                      ("t12500_protocol_test_adam_plateau_bs16384", None, ps.C.orange, "Adam plateau at batch 16384", 1)):
            t = next(r for k, r in pt.items() if k.startswith(f"kit_A_uq_{p}_me2_n500000_{tag}"))
            every = T / len(t["val"]) if T else 62
            x = (np.arange(len(t["val"])) + 1) * every * t["hp"]["training.batchsize"]
            v = np.array(t["val"]) * STD[n] ** 2
            tr = np.array([np.nan if y is None else y for y in t["train"]], float) * STD[n] ** 2
            ax.plot(x, v, color=col, label=lab + ", validation")
            ax.plot(x, tr, color=col, linestyle="--", label=lab + ", training")
            R, Rc = v[-1] / tr[-1], rows[ctl][6]
            res.setdefault(str(n), {})["ab"[ctl]] = {"val_ratio": float(v.min() / rows[ctl][2]), "R": float(R), "R_control": float(Rc)}
            print(f"n={n} {lab:28s} best val {v.min():.3g} (control {rows[ctl][2]:.3g}, ratio {v.min() / rows[ctl][2]:.3g}); "
                  f"end R val/train {R:.3g} (control {Rc:.3g}); {len(v)} validations to {x[-1]:.3g} events")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("training events seen"); ax.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$")
        ps.process_label(ax, rf"$q\bar q\to Z+{n}g$")
        for r in rows:
            print(f"n={n} {r[0]:28s} best val {r[2]:.3g} at {r[1]:.3g} events; end val {r[3]:.3g} train {r[4]:.3g} at {r[5]:.3g}; "
                  f"val/train end {r[6]:.3g}, at best {r[7]:.3g}")
        print(f"n={n} best val B1/B2 {rows[0][2] / rows[1][2]:.3g}")
        # before and after the WSD cooldown (its last 1/8 of the steps): B1 at 7/8 of its run, B2 at the same events seen
        b1s, b2s = t1["hp"]["training.batchsize"], t2["hp"]["training.batchsize"]
        k1 = int(round(len(t1["val"]) * 7 / 8)) - 1; e1 = (k1 + 1) * 12500 / len(t1["val"]) * b1s
        k2 = min(int(round(e1 / b2s / 1000)) - 1, len(t2["val"]) - 1)
        e0 = 12500 / len(t1["val"]) * b1s; k0 = int(round(e0 / b2s / 1000)) - 1
        print(f"n={n} B1 at {e1:.3g} events (7/8): val {t1['val'][k1] * STD[n] ** 2:.3g} train {t1['train'][k1] * STD[n] ** 2:.3g}; "
              f"B2 at {(k2 + 1) * 1000 * b2s:.3g}: val {t2['val'][k2] * STD[n] ** 2:.3g} train {t2['train'][k2] * STD[n] ** 2:.3g}; "
              f"first B1 validation ({e0:.3g} events) val {t1['val'][0] * STD[n] ** 2:.3g}, B2 at {(k0 + 1) * 1000 * b2s:.3g} val {t2['val'][k0] * STD[n] ** 2:.3g}")
    ps.legend(axs[0][0], "lower left", fontsize=5)
    ps.save(fig, os.path.join(HERE, "figs", "zng_b1_vs_b2"))
    print(json.dumps(res))


PT_SITE = r"""
import glob, json, os, sys
import h5py
import numpy as np
sys.path.insert(0, "analysis/zng_uq")
from benchmark import metrics   # the site's copy: metrics() as in this file
out = {}
for a in sys.argv[1:]:
    label, n, p, pat = a.split("|")
    label += "|" + n
    with h5py.File(os.path.join(os.environ["DATA_DIR"], "zng_uq", f"uq_{p}.h5"), "r") as f:
        truth = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
        std_train = float(np.std(np.log(10.0) * f["bulk_train/bulk/log10_me2"][:500000]))   # as in collect
    for d in sorted(glob.glob(pat)):
        kb = d + "/kit_benchmark"
        if not os.path.exists(kb + "/predictions.h5"):
            continue
        with h5py.File(kb + "/predictions.h5", "r") as f:
            mu = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
        sigma = np.load(kb + "/sigma_ln.npy")[-len(mu):]    # bulk_test is the last block
        assert label not in out, f"{d}: a second run of {label}"
        out[label] = dict(metrics(truth, mu, sigma), run=os.path.abspath(d), std_train_ln=std_train)
        out[label]["mse_std"] = out[label]["mse_log"] / std_train ** 2
print("ZNGPT " + json.dumps(out))
"""


def ptcollect(site, out):
    """The D498 protocol-test runs scored on the test events of one site (read-only, site_python): the same metrics as
    collect, keyed "<arm>|<n>" -> protocol_test_delta_<site>.json (lxplus: 7 runs, CC: arm (a) at n=4)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from analysis.common.readers import site_python
    args = [f"'{lab}|{n}|{p}|runs/kit/kit_{m}_uq_{p}_me2_n500000_{sfx}'" for m, sfx, lab, _ in PT for n, p in PROCS.items()]
    r = site_python(PT_SITE, args, "ZNGPT", site=site)
    for k, v in r.items():
        v.update(arm=k.split("|")[0], n_gluons=int(k.split("|")[1]))
    json.dump({"runs": r}, open(out, "w"), indent=1)
    print({k: (round(v["median_abs_delta"], 7), round(v["pull_std"], 3)) for k, v in r.items()})


STEPS_SITE = r"""
import json, os, sys
import numpy as np
import yaml
out = {}
for d in sys.argv[1:]:
    if not os.path.exists(d + "/config.yaml"):
        continue
    c = yaml.safe_load(open(d + "/config.yaml")); t = c["training"]
    cfg = {k: t.get(k) for k in ("optimizer", "lr", "batchsize", "iterations", "scheduler", "cosanneal_warmup_frac",
                                 "wsd_cooldown_frac", "cosanneal_eta_min", "validate_every_n_steps", "clip_grad_norm",
                                 "es_patience", "reduceplateau_factor", "reduceplateau_patience", "ema_decay",
                                 "muon_weight_decay", "regularization_lambda", "track_train_eval")}
    cfg.update(ema=c.get("ema"), train_eval_events=c.get("evaluation", {}).get("train_subsample"))
    r = json.load(open(d + "/result.json")) if os.path.exists(d + "/result.json") else {}
    z = np.load(d + "/train_steps.npz")
    # validate_frac > 0 overrides validate_every_n_steps at run time (base_experiment: frac x iterations)
    ve = max(1, int(t["validate_frac"] * t["iterations"])) if t.get("validate_frac") else int(t["validate_every_n_steps"])
    cfg["validate_every"] = ve
    st = z["step"]; g = z["grad_norm"]; lr = z["lr"]; ls = z["loss"]
    k = (st // ve).astype(int)                      # validation interval of each step
    rows = []
    for i in np.unique(k):
        m = k == i; gi = g[m]; fin = np.isfinite(gi)
        rows.append([int(st[m][-1]) + 1, float(lr[m][-1]), float(np.median(gi[fin])) if fin.any() else None,
                     float(np.max(gi[fin])) if fin.any() else None, int((~fin).sum()),
                     float(np.median(ls[m][np.isfinite(ls[m])])) if np.isfinite(ls[m]).any() else None])
    out[d] = {"cfg": cfg, "val_mse": r.get("val_mse_curve"), "train_mse": r.get("train_eval_mse_curve"),
              "val_nll": r.get("val_curve"), "best_step": r.get("best_step"), "val_steps": r.get("val_steps"), "n_steps": int(len(st)),
              "traintime_hours": r.get("traintime_hours"),
              "first_step": int(st[0]), "intervals": rows,
              "cols": ["end_step", "lr_end", "grad_norm_median", "grad_norm_max", "n_nonfinite", "train_nll_median"]}
print("ZNGSTEPS " + json.dumps(out))
"""
# the 16 runs of zng_b1_vs_b2: B1, B2 (CC), protocol-test arm (a) (lxplus n=1..3, CC n=4) and (b) (lxplus)
STEP_RUNS = {"ccin2p3": list(B1_SCR.values()) + [f"runs/kit/kit_A_uq_{p}_me2_n500000_t200000_suprio_protocol" for p in PROCS.values()]
             + ["runs/kit/kit_A_uq_zgggg_me2_n500000_t200000_protocol_test_ours_bs1024"],
             "lxplus": [f"runs/kit/kit_A_uq_{p}_me2_n500000_t200000_protocol_test_ours_bs1024_lxplus" for p in ("zg", "zgg", "zggg")]
             + [f"runs/kit/kit_A_uq_{p}_me2_n500000_t12500_protocol_test_adam_plateau_bs16384_lxplus" for p in PROCS.values()]}


def stepread(out):
    """Per run of zng_b1_vs_b2: its config (optimizer, schedule, EMA, train-eval events) and its train_steps.npz reduced
    per validation interval (lr at its end, median and max pre-clip grad norm, non-finite steps, median per-batch
    training NLL on live weights), with result.json's val and train-eval mu-MSE curves -> protocol_steps.json"""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from analysis.common.readers import site_python
    d = {}
    for site, runs in STEP_RUNS.items():
        for k, v in site_python(STEPS_SITE, runs, "ZNGSTEPS", site=site).items():
            d[k] = dict(v, site=site)
    assert len(d) == 16, sorted(d)
    json.dump(d, open(out, "w"))
    for k, v in d.items():
        print(k, v["cfg"]["optimizer"], v["cfg"]["scheduler"], v["n_steps"], "ema", v["cfg"]["ema"])


def protocol_figs(steps):
    """The schedule and stability of the four arms of zng_b1_vs_b2, one panel per n, from protocol_steps.json (stepread):
    zng_protocol_lr (learning rate over its own peak against training events seen, per validation interval),
    zng_protocol_gradnorm (largest pre-clip gradient norm per validation interval), and zng_wsd_cooldown (validation
    and training MSE(log|M|^2) of the two WSD arms against step / total steps). Prints the read as one JSON line."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import plot_style as ps
    ps.use()
    d = json.load(open(steps))
    b1 = json.load(open(os.path.join(HERE, "data", "b1_search.json")))
    STD = {int(k): v for k, v in json.load(open(os.path.join(HERE, "data", "zng_std.json"))).items()}
    ARM = [("tp_zng_hpo_", "our protocol, searched HPs", ps.C.blue),
           ("suprio_protocol", "Suprio's protocol", ps.C.vermillion),
           ("ours_bs1024", "ours at batch 1024", ps.C.sky),
           ("adam_plateau", "Adam plateau at batch 16384", ps.C.orange)]

    def run(n, tag):
        p = PROCS[n]
        k = next(k for k in d if tag in k and (f"hpo_{p}/" in k or f"_uq_{p}_" in k))
        v = d[k]
        if tag == "tp_zng_hpo_":    # sweep trials keep their curves in the sweep's results (b1_search.json)
            t = next(t for t in b1[f"tp_zng_hpo_{p}"]["trials"] if t["run_dir"].endswith(k))
            v = dict(v, val_mse=t["val"], train_mse=t["train"])
        I = np.array([[np.nan if x is None else x for x in r] for r in v["intervals"]], float)
        va = np.array(v["val_mse"], float) * STD[n] ** 2
        tr = np.array([np.nan if x is None else x for x in v["train_mse"]], float) * STD[n] ** 2
        return v["cfg"], I, va, tr

    out = {}
    figs = {name: ps.figure(ncols=2, nrows=2) for name in ("zng_protocol_lr", "zng_protocol_gradnorm", "zng_wsd_cooldown")}
    for i, n in enumerate(PROCS):
        for tag, lab, col in ARM:
            c, I, va, tr = run(n, tag)
            ev = I[:, 0] * c["batchsize"]
            ve = c["validate_every"]
            # dashed for the batch-1024 arm: its schedule in events coincides with the searched-HP run's (same warmup
            # fraction, same steps x batch) and would hide it
            figs["zng_protocol_lr"][1].flat[i].plot(ev, I[:, 1] / np.nanmax(I[:, 1]), color=col, label=lab,
                                                    linestyle="--" if tag == "ours_bs1024" else "-")
            figs["zng_protocol_gradnorm"][1].flat[i].plot(ev, I[:, 3], color=col, label=lab)
            o = out.setdefault(str(n), {}).setdefault(tag, {})
            gm = I[:, 3]
            o.update(first_val_step=ve, first_val_events=ve * c["batchsize"], first_val=float(va[0]), first_train=float(tr[0]),
                     first_lr_over_peak=float(I[0, 1] / np.nanmax(I[:, 1])), warmup_steps=int((c["cosanneal_warmup_frac"] or 0) * c["iterations"]) if c["scheduler"] == "WSD" else 0,
                     grad_norm_median=float(np.nanmedian(I[:, 2])), grad_norm_max=float(np.nanmax(gm)),
                     n_spike_intervals=int(np.sum(gm > 100 * np.nanmedian(I[:, 2]))), n_intervals=int(len(gm)),
                     end_val=float(va[-1]), end_train=float(tr[-1]), min_val=float(np.nanmin(va)))
            if tag == "adam_plateau":   # the Adam arm at the update count of Suprio's first validation (1000 steps)
                j = int(np.argmin(np.abs((np.arange(len(va)) + 1) * ve - 1000)))
                o.update(val_at_1000_steps=float(va[j]), step_near_1000=int((j + 1) * ve))
            if c["scheduler"] == "WSD":
                T = c["iterations"]; f = (np.arange(len(va)) + 1) * ve / T; cool = c["wsd_cooldown_frac"]
                ax = figs["zng_wsd_cooldown"][1].flat[i]
                ax.plot(f, va, color=col, label=lab + ", validation")
                ax.plot(f, tr, color=col, linestyle="--", label=lab + ", training")
                k0 = int(np.searchsorted(f, 1 - c["wsd_cooldown_frac"], side="right")) - 1   # last validation before it
                k8 = int(round(len(va) / 8)) - 1
                o.update(cooldown_frac=c["wsd_cooldown_frac"], cooldown_steps=int(round(c["wsd_cooldown_frac"] * T)),
                         val_eighth=float(va[k8]), val_cool_start=float(va[k0]), train_cool_start=float(tr[k0]),
                         min_val_stable=float(np.nanmin(va[:k0 + 1])),
                         cool_val_drop=float(va[k0] / va[-1]), cool_train_drop=float(tr[k0] / tr[-1]),
                         stable_val_drop=float(va[k8] / va[k0]), R_cool_start=float(va[k0] / tr[k0]), R_end=float(va[-1] / tr[-1]),
                         epochs=float(T * c["batchsize"] / 500000), cool_epochs=float(c["wsd_cooldown_frac"] * T * c["batchsize"] / 500000))
        for name, (fig, axs) in figs.items():
            ax = axs.flat[i]
            ps.process_label(ax, rf"$q\bar q\to Z+{n}g$")
            if name == "zng_wsd_cooldown":
                ax.axvline(1 - cool, color="0.5", linestyle=":", label="start of the cooldown")
                ax.set_xlabel("step / total steps"); ax.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$"); ax.set_yscale("log")
            else:
                ax.set_xscale("log"); ax.set_xlabel("training events seen")
                ax.set_yscale("log")
                ax.set_ylabel("learning rate / its peak" if name == "zng_protocol_lr" else "largest pre-clip gradient norm")
    for name, (fig, axs) in figs.items():
        ps.legend(axs[0][0], "lower left")
        ps.save(fig, os.path.join(HERE, "figs", name))
    print(json.dumps(out))


def ptdelta(data, pts):
    """zng_protocol_test_delta: test median |Delta| against n for the D498 protocol test's two arms beside their controls
    B1 (scratch, searched HPs) and B2 (scratch, Suprio's protocol) and Suprio's network (benchmark.json); the arms' numbers
    from `ptcollect --site lxplus|ccin2p3` (protocol_test_delta_{lxplus,cc}.json)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import plot_style as ps
    ps.use()
    runs = {k: v for k, v in json.load(open(data))["runs"].items()
            if v["arm"] in (OURS["A"] + SH, OURS["A"] + SP, NETS["lloca"])}
    for f in pts:
        for k, v in json.load(open(f))["runs"].items():
            if v["arm"] in [x[2] for x in PT]:
                assert k not in runs, f"{k} in two files"
                runs[k] = v
    arms = [(OURS["A"] + SH, "ours, searched HPs", ps.C.blue, "-"),
            (OURS["A"] + SP, "ours, Suprio's protocol", ps.C.vermillion, "--"),
            ("ours at batch 1024", "searched HPs, batch 1024", ps.C.sky, "-"),
            ("Adam plateau at batch 16384", "Adam plateau, batch 16384", ps.C.orange, "--"),
            (NETS["lloca"], "Suprio's network", ps.C.green, ":")]
    fig, (ax, cell) = ps.figure(2)
    out = {}
    for a, lab, c, ls in arms:
        pts_ = sorted((v["n_gluons"], v["median_abs_delta"]) for v in runs.values() if v["arm"] == a)
        assert [n for n, _ in pts_] == [1, 2, 3, 4], (a, pts_)
        ax.plot(*zip(*pts_), "o", linestyle=ls, color=c, label=lab)
        out[a] = {n: m for n, m in pts_}
        print(f"{lab:36s} " + "  ".join(f"n={n} {m:.3g}" for n, m in pts_))
    for n in PROCS:
        print(f"n={n} (a)/B1 {out['ours at batch 1024'][n] / out[OURS['A'] + SH][n]:.3g}  "
              f"(b)/B2 {out['Adam plateau at batch 16384'][n] / out[OURS['A'] + SP][n]:.3g}  "
              f"B2/Suprio {out[OURS['A'] + SP][n] / out[NETS['lloca']][n]:.3g}")
    ax.set_ylabel(r"median $|\Delta|$, $\Delta=|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2-1$")
    ax.set_yscale("log"); ax.set_xlabel("number of gluons $n$"); ax.set_xticks([1, 2, 3, 4])
    ps.legend_cell(cell, ax)
    ps.save(fig, os.path.join(HERE, "figs", "zng_protocol_test_delta"))


def selection(steps, out):
    """Which validation curve picked each protocol run's checkpoint (best_step against the step of the lowest val NLL
    and of the lowest val mu-MSE, validation k at step (k+1) x validate_every) and what it cost on val
    MSE(log|M|^2): the MSE at the chosen checkpoint over the lowest MSE of the run -> selection.json; figure
    zng_selection: B2's validation MSE against step per n, its chosen and its lowest-MSE checkpoints marked."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import plot_style as ps
    ps.use()
    d = json.load(open(steps))
    STD = {int(k): v for k, v in json.load(open(os.path.join(HERE, "data", "zng_std.json"))).items()}
    res = {}
    fig, axs = ps.figure(ncols=2, nrows=2)
    for k, v in d.items():
        if not v["val_mse"]:
            continue    # sweep trials (B1): heterosc_select mu_mse in sweep/sweep_config_tp_zng_hpo_<p>.yaml
        n = next(n for n, p in PROCS.items() if f"_uq_{p}_" in k)
        vm, vn = np.array(v["val_mse"], float) * STD[n] ** 2, np.array(v["val_nll"], float)
        st = np.array(v.get("val_steps") or (np.arange(len(vm)) + 1) * v["cfg"]["validate_every"])
        i = int(np.where(st == v["best_step"])[0][0])
        im, inl = int(np.nanargmin(vm)), int(np.nanargmin(vn))
        res[k] = dict(n=n, best_step=v["best_step"], step_min_nll=int(st[inl]), step_min_mse=int(st[im]),
                      selected_by="nll" if i == inl else "mu_mse" if i == im else "neither",
                      mse_chosen=float(vm[i]), mse_min=float(vm[im]), chosen_over_min=float(vm[i] / vm[im]))
        if "suprio_protocol" in k:
            ax = axs.flat[n - 1]
            ax.plot(st, vm, color=ps.C.vermillion, label="validation")
            ax.plot(st[i], vm[i], "o", color=ps.C.blue, label="chosen checkpoint")
            ax.plot(st[im], vm[im], "s", color=ps.C.green, label="lowest MSE")
            ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$")
            ps.process_label(ax, rf"$q\bar q\to Z+{n}g$")
    ps.legend(axs[0][0], "lower left")
    ps.save(fig, os.path.join(HERE, "figs", "zng_selection"))
    json.dump(res, open(out, "w"), indent=1)
    for k, r in res.items():
        print(k.split("/")[-1], r["selected_by"], f"{r['chosen_over_min']:.2f}")


# D507 (zng_uq_benchmark step 18): the 2x2 {MuonAdamW+WSD, Adam+plateau} x {batch 2048, 128} at 1e4 training events of
# Z+4g, each an 8-trial DyHPO search; no trial passes the curve test (d507_search.json, tools/kit_curves.py sweep), so
# each search's lowest-val trial (flagged) is the cell's choice, scored on the 1e6 test events (job_kit.sh
# KIT_SCORE_DIR); D509: seeds 43 and 44 of each choice (sweep/run_fixed_hp.py via job_seed_batch.sh, runs/<name>)
D507 = {"muon_b2048": ("Muon, batch 2048", "trial_1333", 2048, "blue", "-"),
        "muon_b128": ("Muon, batch 128", "trial_0950", 128, "blue", "--"),
        "adam_b2048": ("Adam, batch 2048", "trial_1152", 2048, "vermillion", "-"),
        "adam_b128": ("Adam, batch 128", "trial_0833", 128, "vermillion", "--")}
D507_SITE = r"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, "analysis/zng_uq")
from benchmark import metrics
import h5py
with h5py.File(os.path.join(os.environ["DATA_DIR"], "zng_uq", "uq_zgggg.h5"), "r") as f:
    truth = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
out = {}
for a in sys.argv[1:]:
    c, s, d, res = a.split("|")
    label = c + "|" + s
    r = {"run": d, "std": json.load(open(d + "/data_stats.json"))["prepd_std"][0] if os.path.exists(d + "/data_stats.json") else None}
    if res and os.path.exists(res):
        j = json.load(open(res)); r.update(val_mse=j.get("val_mse_curve"), train_mse=j.get("train_eval_mse_curve"),
                                           best_step=j.get("best_step"), validate_every=j.get("validate_every"))
    kb = d + "/kit_benchmark"
    if os.path.exists(kb + "/predictions.h5"):
        with h5py.File(kb + "/predictions.h5", "r") as f:
            mu = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:]
        r["test"] = metrics(truth, mu, np.load(kb + "/sigma_ln.npy")[-len(mu):])
    out[label] = r
print("ZNGD507 " + json.dumps(out))
"""


# D514 (step 3, the extended searches): a cell whose choice changed -> (trial, seed-run tag); its seed-42 trial ran on
# lxplus (its curves come from the search read), its seeds 43, 44 on CC as runs/<sweep>_<tag>_s<seed>
D514 = {"muon_b128": ("trial_0078", "hp0078")}
# the site each chosen trial ran on: a trial name can exist on both (the D514 lxplus copies re-ran CC's start-up points)
CHOSEN_SITE = {"adam_b128": "lxplus"}
D514_SITE = {"muon_b128": "lxplus"}


# where d507collect reads a chosen trial's scored copy, when not where it ran: trial_0833 was copied to CC and scored
# there (FA-ccin2p3-7390e5a4)
SCORED_SITE = {"adam_b128": "ccin2p3"}
D514_SCORED = {"muon_b128": "ccin2p3"}   # trial_0078 copied lxplus -> CC and scored there (FA-ccin2p3-5431deeb, E8442)


def chosen_site(c, v2):
    """The site the cell's chosen seed-42 trial ran on."""
    return (D514_SITE.get(c) if v2 and c in D514 else None) or CHOSEN_SITE.get(c, "ccin2p3")


def cells(v2):
    """{cell: (label, chosen trial, batch, colour, linestyle, seed-run tag)}: D507's choices, or with v2 D514's."""
    return {c: (lab, (D514[c][0] if v2 and c in D514 else tr), bs, col, ls, (D514[c][1] if v2 and c in D514 else "best"))
            for c, (lab, tr, bs, col, ls) in D507.items()}


def d507collect(out, v2=False):
    """Per D507 cell: its chosen trial (seed 42) and its seeds 43, 44 on CC: target std (data_stats prepd_std),
    val and train mu-MSE curves (standardised), and for the scored trials the test metrics -> d507.json (v2: the
    D514 choices -> d507_v2.json)"""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from analysis.common.readers import site_python
    args = {}                         # site -> its arguments: each chosen seed-42 trial is read where it ran
    for c, (_, tr, _, _, _, tag) in cells(v2).items():
        sw = f"tp_zng_d1e4_{c}_zgggg"
        site = (D514_SCORED if v2 and c in D514 else SCORED_SITE).get(c)
        args.setdefault(site or chosen_site(c, v2), []).append(f"'{c}|42|runs/{sw}/{tr}|'")
        for s in (43, 44):        # the seed runs ran on CC
            args.setdefault("ccin2p3", []).append(f"'{c}|{s}|runs/{sw}_{tag}_s{s}|sweeps/{sw}_{tag}_s{s}/results/fixed.json'")
    r = {}
    for site, a in args.items():
        r.update(site_python(D507_SITE, a, "ZNGD507", site=site))
    json.dump(r, open(out, "w"), indent=1)
    print({k: (v.get("std"), v.get("test", {}).get("median_abs_delta")) for k, v in r.items()})


def d507fig(data, search, v2=False):
    """zng_d507: (a) validation MSE(ln|M|^2) of the mean against training events seen for each D507 cell's chosen trial
    (1e4 training events of Z+4g), beside B1 and B2 at 5e5 (n=4); (b) each cell's best validation MSE(ln|M|^2), seeds 42,
    43, 44; (c) each cell's test median |Delta| (seed 42) beside B1 and B2 at 5e5."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    import plot_style as ps
    ps.use()
    d, sr = json.load(open(data)), json.load(open(search))
    D = cells(v2)
    site = {c: chosen_site(c, v2) for c in D}
    if v2:   # a chosen trial without its test score would drop out of (c) and of ratios_test unseen
        miss = [c for c in D if not (d[f"{c}|42"].get("test") or {}).get("median_abs_delta")]
        assert not miss, f"d507fig --v2: chosen trials not test-scored yet: {miss} (job_kit.sh KIT_SCORE_DIR)"
    stds = {v["std"] for v in d.values() if v.get("std")}
    assert len(stds) == 1, f"one target std expected for one dataset, got {stds}"
    STD4 = json.load(open(os.path.join(HERE, "data", "zng_std.json")))["4"]
    bench = json.load(open(os.path.join(HERE, "data", "benchmark.json")))["runs"]
    b1 = next(t for t in json.load(open(os.path.join(HERE, "data", "b1_search.json")))["tp_zng_hpo_zgggg"]["trials"]
              if t["file"].startswith(B1_SCR[4].rsplit("trial_", 1)[1].join(["hp", "_"])))
    b2 = json.load(open(os.path.join(HERE, "data", "zng_curves.json")))["kit_A_uq_zgggg_me2_n500000_t200000_suprio_protocol"]
    ref = {"B1": (r"our protocol, $D_{\rm train}=5\cdot10^5$", ps.C.grey, "-", b1, 12500 / len(b1["val"]), b1["hp"]["training.batchsize"],
                  bench["from scratch, searched HPs|4"]["median_abs_delta"]),
           "B2": (r"Suprio's protocol, $D_{\rm train}=5\cdot10^5$", ps.C.grey, ":", b2, 1000, b2["hp"]["training.batchsize"],
                  bench["from scratch, Suprio's protocol|4"]["median_abs_delta"])}
    fig, axs = ps.figure(ncols=2, nrows=2)
    ax, axv, axt, cell = axs[0][0], axs[0][1], axs[1][0], axs[1][1]
    res = {}
    for k, (lab, col, ls, t, every, bs, _) in ref.items():
        x = (np.arange(len(t["val"])) + 1) * every * bs
        v = np.array(t["val"]) * STD4 ** 2
        ax.plot(x, v, color=col, linestyle=ls, label=lab)
        res[k] = {"best_val": float(v.min())}
    for c, (lab, tr, bs, col, ls, _) in D.items():
        col = getattr(ps.C, col)
        s42 = dict(d[f"{c}|42"])
        s42["std"] = s42.get("std") or next(iter(stds))     # the one std of this dataset (asserted above)
        t = next(t for t in sr[f"tp_zng_d1e4_{c}_zgggg"]["trials"]
                 if t["run_dir"].endswith("/" + tr) and t.get("site", site[c]) == site[c])
        every = t["best_step"] / (int(np.argmin(t["val"])) + 1)    # validation cadence from the best step's index
        x = np.array(t.get("steps") or (np.arange(len(t["val"])) + 1) * every) * bs   # steps: val_steps when kept
        ax.plot(x, np.array(t["val"]) * s42["std"] ** 2, color=col, linestyle=ls, label=lab)
        res[c] = {"seeds": {}, "std": s42["std"]}
        res[c]["seeds"]["42"] = float(min(t["val"]) * s42["std"] ** 2)
        for s in ("43", "44"):
            r = d.get(f"{c}|{s}") or {}
            if r.get("val_mse"):
                res[c]["seeds"][s] = float(min(r["val_mse"]) * r["std"] ** 2)
        res[c]["test_median_abs_delta"] = s42.get("test", {}).get("median_abs_delta")
    # (b), (c): x = batch size, colour = optimiser (as in (a)); seed 42 the searched trial, seeds 43, 44 its D509 repeats
    for c, (lab, _, bs, col, _, _) in D.items():
        col = getattr(ps.C, col)
        sv = res[c]["seeds"]
        bs = bs * (0.93 if c.startswith("muon") else 1.07)   # Muon a little left, Adam right: the two never overlap
        axv.plot([bs], [sv["42"]], "o", color=col)
        others = [sv[s] for s in ("43", "44") if s in sv]
        if others:
            axv.plot([bs] * len(others), others, "x", color=col)
        if res[c]["test_median_abs_delta"] is not None:
            axt.plot([bs], [res[c]["test_median_abs_delta"]], "o", color=col)
    xr = [90, 2900]                         # the reference levels drawn across both batch sizes (and in the y range)
    for k, (lab, col, ls, _, _, _, med) in ref.items():
        axv.plot(xr, [res[k]["best_val"]] * 2, color=col, linestyle=ls)
        axt.plot(xr, [med] * 2, color=col, linestyle=ls)
        res[k]["test_median_abs_delta"] = med
    axv.plot([], [], "o", color=ps.C.grey, label="searched trial, seed 42")
    axv.plot([], [], "x", color=ps.C.grey, label="seeds 43, 44")
    for a in (axv, axt):
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(*xr)
        a.set_xticks([128, 2048]); a.set_xticklabels(["128", "2048"]); a.minorticks_off()
        a.set_xlabel("batch size")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training events seen"); ax.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$")
    axv.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$")
    axt.set_ylabel(r"test median $|\Delta|$")
    ps.process_label(ax, r"$q\bar q\to Z+4g$")
    ps.legend_cell(cell, [ax, axv], fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(HERE, "figs", "zng_d507_v2" if v2 else "zng_d507"))
    b = {c: res[c]["seeds"]["42"] for c in D507}
    res["ratios"] = {"G": b["muon_b2048"] / b["adam_b128"], "batch_muon": b["muon_b2048"] / b["muon_b128"],
                     "batch_adam": b["adam_b2048"] / b["adam_b128"], "opt_b2048": b["muon_b2048"] / b["adam_b2048"],
                     "opt_b128": b["muon_b128"] / b["adam_b128"]}
    # D509 seed spread: each ratio over the three-seed means, and its range over every seed pairing (min, max)
    sd = {c: list(res[c]["seeds"].values()) for c in D507}
    pairs = {"G": ("muon_b2048", "adam_b128"), "batch_muon": ("muon_b2048", "muon_b128"), "batch_adam": ("adam_b2048", "adam_b128"),
             "opt_b2048": ("muon_b2048", "adam_b2048"), "opt_b128": ("muon_b128", "adam_b128")}
    res["ratios_seeds"] = {k: {"mean": float(np.mean(sd[a]) / np.mean(sd[b])), "min": min(sd[a]) / max(sd[b]),
                               "max": max(sd[a]) / min(sd[b])} for k, (a, b) in pairs.items()}
    res["seed_spread"] = {c: max(v) / min(v) for c, v in sd.items()}
    t = {c: res[c]["test_median_abs_delta"] for c in D507}
    if all(v is not None for v in t.values()):
        res["ratios_test"] = {"G": t["muon_b2048"] / t["adam_b128"], "batch_muon": t["muon_b2048"] / t["muon_b128"],
                              "batch_adam": t["adam_b2048"] / t["adam_b128"], "opt_b2048": t["muon_b2048"] / t["adam_b2048"],
                              "opt_b128": t["muon_b128"] / t["adam_b128"]}
    json.dump(res, open(os.path.join(HERE, "data", "d507_read_v2.json" if v2 else "d507_read.json"), "w"), indent=1)
    print(json.dumps(res))   # one line: verify_claims reads the last {...} line


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot", "summary", "parent", "b1b2", "stds", "ptdelta", "ptcollect", "stepread", "protocol_figs", "selection", "d507collect", "d507fig", "uq2collect"])
    ap.add_argument("--site", default="ccin2p3")
    ap.add_argument("--theirs", default=os.path.join(os.environ.get("WORK", ""), "ext", "uq_runs", "runs", "prod_het"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "benchmark.json"))
    ap.add_argument("--data", default=os.path.join(HERE, "data", "benchmark.json"))
    ap.add_argument("--curves", default=os.path.join(HERE, "data", "zng_curves.json"))
    ap.add_argument("--v2", action="store_true", help="d507collect/d507fig: the D514 extended searches' choices")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.theirs, a.out)
    elif a.cmd == "uq2collect":
        uq2collect(a.out)
    elif a.cmd == "parent":
        parent(os.path.join(HERE, "data", "parent_bbx.json"))
    elif a.cmd == "stds":
        sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
        stds(os.path.join(HERE, "data", "zng_std.json"))
    elif a.cmd == "b1b2":
        b1b2(a.curves, os.path.join(HERE, "data", "b1_search.json"))
    elif a.cmd == "protocol_figs":
        protocol_figs(os.path.join(HERE, "data", "protocol_steps.json"))
    elif a.cmd == "selection":
        selection(os.path.join(HERE, "data", "protocol_steps.json"), os.path.join(HERE, "data", "selection.json"))
    elif a.cmd == "d507collect":
        d507collect(os.path.join(HERE, "data", "d507_v2.json" if a.v2 else "d507.json"), a.v2)
    elif a.cmd == "d507fig":
        v = "_v2" if a.v2 else ""
        d507fig(os.path.join(HERE, "data", f"d507{v}.json"), os.path.join(HERE, "data", f"d507_search{v}.json"), a.v2)
    elif a.cmd == "stepread":
        stepread(os.path.join(HERE, "data", "protocol_steps.json"))
    elif a.cmd == "ptcollect":
        ptcollect(a.site, os.path.join(HERE, "data", f"protocol_test_delta_{'cc' if a.site == 'ccin2p3' else a.site}.json"))
    elif a.cmd == "ptdelta":
        ptdelta(a.data, [os.path.join(HERE, "data", f"protocol_test_delta_{s}.json") for s in ("lxplus", "cc")])
    elif a.cmd == "plot":
        plot(a.data, a.curves)
    else:
        summary(a.data, a.curves)


if __name__ == "__main__":
    main()
