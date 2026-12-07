#!/usr/bin/env python3
"""Preliminary collaborator figures for q qbar -> Z + n g (Joaquin 2026-12-04: "Can you send me the plots for the lr
optimization, training curves and a preliminary version of the final figure for z+ng?"): MSE, median |Delta| and
median |ln(|M|^2_pred/|M|^2_true)| against n = 1..4, each network's point the run with the lowest validation mu-MSE so
far at that n, among the finished trials of its lr-only search (D771 at n = 1..3, D747 at n = 4) and, at n = 1..3, its
D749 one-run config. Scored on the 5e5 uq2 test events from the run's sigma_stage/preds_test.npz, with the measures and
the site read of zng_collab_metrics.py.

    python analysis/preproc_settle/zng_collab_prelim.py collect   # CC: a CPU job, call again; Jean Zay: login read
    python analysis/preproc_settle/zng_collab_prelim.py plot      # -> data/zng_collab_{mse,delta,lnratio}_prelim.plot.json
    for m in mse delta lnratio; do python tools/plot.py analysis/preproc_settle/data/zng_collab_${m}_prelim.plot.json; done"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import zng_collab_metrics as zm   # noqa: E402

OUT = os.path.join(HERE, "data", "zng_collab_metrics_prelim.json")
D749 = json.load(open(os.path.join(HERE, "data", "kit_curves_zng_collab.json")))
RUNS = json.load(open(zm.RUNS))


def search(n, net):
    return f"zng{n}_{net}_lr_search" if n < 4 else f"zng4_{net}_lr_defaults"


def run_dir(t, s):
    """The trial's run dir: runs/<search>/trial_<hp>, or the _r<k> name run_trial.py took when that one existed (its
    log line "this attempt runs in <dir>"; a Jean Zay trial is not always a requeue)."""
    import re
    import subprocess
    base = f"runs/{s}/trial_{t['hp_idx']:04d}"
    r = subprocess.run(["site", "logs", t["rid"], "-n", "100000"], capture_output=True, text=True)
    log = r.stdout
    if r.returncode != 0 or "[run_trial]" not in log:   # unread log: the base dir would be a guess, so read again later
        print(f"{t['rid']}: log not read (rc {r.returncode}); call again")
        sys.exit(75)
    m = re.search(r"final model \(after the sigma fit\) in \S*?(%s(?:_r\d+)?)/models" % re.escape(base), log) or \
        re.search(r"this attempt runs in \S*?(%s_r\d+)" % re.escape(base), log)
    return m.group(1) if m else base


def choose():
    """{(net, n): dict(site, run, source, lr, val_loss, rid, done)}: the lowest validation mu-MSE so far."""
    out = {}
    for net in ("lloca", "slim"):
        for n in (1, 2, 3, 4):
            s = search(n, net)
            st = json.load(open(os.path.join(ROOT, "sweeps_local", s, "driver_state.json")))["trials"].values()
            obs = [t for t in st if t["status"] == "observed" and t.get("val_loss") is not None]
            t = min(obs, key=lambda t: t["val_loss"])
            c = dict(site=t["site"], run=run_dir(t, s), source=f"search, {len(obs)}/{len(st)} trials",
                     lr=t["hp"]["training.lr"], val_loss=t["val_loss"], rid=t["rid"])
            r = RUNS.get(f"{net}|{n}")
            rows = D749.get(f"zng{n}_{net}_lr_fixed", {}).get("trials", [])
            if n < 4 and r and rows and rows[0]["val_loss"] is not None and rows[0]["val_loss"] < c["val_loss"]:
                c = dict(site=r["site"], run=r.get("preds", r["run"]), source="D749 single run", lr=r["lr"],
                         val_loss=rows[0]["val_loss"], rid=r["rid"])
            out[(net, n)] = c
    return out


def collect():
    from analysis.common.readers import site_python
    ch = choose()
    by_site = {}
    for (net, n), c in ch.items():
        by_site.setdefault(c["site"], set()).update({c["run"], "zng_uq/uq2_%s.h5" % zm.PROC[n]})
    got = {}
    for site, args in by_site.items():
        try:
            for k, v in site_python(zm.SITE, sorted(args), "ZNGCOLLAB", site=site).items():
                got[(site, k)] = v
        except SystemExit as e:
            print(f"{site}: not read ({str(e)[-200:]}); call again")
            sys.exit(75)
    res = {"lloca": {}, "slim": {}}
    for (net, n), c in ch.items():
        if (c["site"], c["run"]) not in got:
            print(f"{net} n={n}: {c['run']} has no preds_test.npz on {c['site']} (not read)")
            continue
        v, std = got[(c["site"], c["run"])], got[(c["site"], "zng_uq/uq2_%s.h5" % zm.PROC[n])]["std_train_ln"]
        res[net][str(n)] = dict(v, mse_std=v["mse_log"] / std ** 2, std_train_ln=std, label=c["run"], current=True, **c)
    json.dump(res, open(OUT, "w"), indent=1)
    for net in res:
        for n, v in sorted(res[net].items()):
            print(f"{zm.NAME[net]:12s} n={n} MSE_std {v['mse_std']:.3g}  med|Delta| {v['median_abs_delta']:.3g}  "
                  f"med|ln ratio| {v['median_abs_ln']:.3g}  ({v['source']}, lr {v['lr']:.3g}, val {v['val_loss']:.3g}, {v['rid']})")


def plot():
    res = json.load(open(OUT))
    for tag, (key, ylab) in zm.MEAS.items():
        recs, arms = [], {}
        for net, col, mk in (("lloca", "vermillion", "o"), ("slim", "blue", "s")):
            arms[net] = {"label": zm.NAME[net] + ", current", "color": col, "marker": mk, "lw": 1}
            recs += [{"arm": net, "x": int(n), "y": v[key]} for n, v in res[net].items()]
        vals = [r["y"] for r in recs]
        spec = {"kind": "metric", "out": f"analysis/preproc_settle/figs/zng_collab_{tag}_prelim", "arms": arms,
                "records": recs, "xlabel": r"number of gluons $n$", "ylabel": ylab, "yscale": "log", "xticks": [1, 2, 3, 4],
                "ylim": [min(vals) / 3, max(vals) * 30], "legend": "upper left", "process": r"$q\bar q\to Z+ng$",
                "process_loc": "lower right"}
        p = os.path.join(HERE, "data", f"zng_collab_{tag}_prelim.plot.json")
        json.dump(spec, open(p, "w"), indent=1)
        print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    {"collect": collect, "plot": plot}[sys.argv[1]]()
