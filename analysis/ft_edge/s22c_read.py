"""ft_edge step 22 Part C read (step22_design.txt revisions 3-5): S, SPatS (seeds 42-47), LP, C (42-44) at T = 34000,
each step-21 run's trajectory up to k = 23320 (data/step21_traj.json) joined to its continuation's from 23320 on
(checkpoints every 1068 steps and the pairs (k, k+1) at 24388, 28660, 33000; the latest attempt per arm and seed,
data/step22c_runs.json). SP has no continuation: not in this read.
  ratio   per k: X/S of the seed geometric means of the val median, X in SPatS, LP, C, and LP/SPatS; band exp(2 se),
          se^2 = var(ln X)/n_X + var(ln S)/n_S (ddof 1; step 22's measured band, no floor).
  anneal  d = ln ratio(34000) - ln ratio(23320) (k/T 0.686 to 1), se from the paired per-seed changes
          (var(ln x34 - ln x23)/n_X + the same for S): "opens in the anneal" d > 2 se, "closes in the anneal" d < -2 se,
          else "set before the anneal" (the design's outcome; the third case is named, not an outcome of its).
  pairs   the step after each pair's k (24389, 28661, 33001) is drawn as open markers apart from the lines (a one-step
          interval on a 1068-step line misreads the update size); the reads keep them.
  k_stop  the first checkpoint k < T with k/T >= 0.1 (after the warmup) from which no later k' has
          ln ratio(k') - ln ratio(k) < -2 se(k, k') (paired per-seed changes): where the ratio stops shrinking. The
          operational form of revision 3's "the k/T at which SPatS/S, LP/S stop shrinking", written before the data.
  join    the continuation's own read at 23320 against the original's (the same checkpoint) and the continuation's
          34000 against the original run's 34000, per run (descriptive).
  traj    the trajectory quantities of fig. ft_edge_s21_traj (val median, val/train, val/refit, block and head distance,
          update size per step, Muon's momentum) along k/T on the joined grid, seed geometric mean, band the lowest and
          highest seed (D254).
--test: test medians at theta_sel from the reread (readout.py collect s22c) and data/step22c_result_jsons.txt; k_sel's
val/train and val/refit need a --best-only read on CC (not in this file yet).
    python3 analysis/ft_edge/s22c_read.py [--fetch] [--test] [--claims]   -> data/step22c_traj.json (fetch), data/s22c_read.json,
                                                        figs/ft_edge_s22c_{ratio,traj}.{png,pdf}
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s22b_traj_fig import LAB  # noqa: E402   one name per network in every step-22 figure
from s21_traj_fig import OUT, WTS, series  # noqa: E402
from s22_probe_read import latest_conts  # noqa: E402

T, K0, KW = 34000, 23320, 0.1   # source: the design (T, the continuation's start), cosanneal_warmup_frac 0.1
ARMS = ("S", "SPatS", "LP", "C")
PAIR1 = (24389, 28661, 33001)   # the step after each pair's k (revision 4): drawn as their own open markers, off the lines
RATIOS = (("SPatS", "S"), ("LP", "S"), ("LP", "SPatS"), ("C", "S"))
SHORT = {"S": "scratch, own $\\mu$, $\\sigma$", "SPatS": "scratch, parent's $\\mu$, $\\sigma$",
         "LP": "fine-tuned, fitted head", "C": "fine-tuned, its head"}
gm = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)
TRJ = os.path.join(HERE, "data", "step22c_traj.json")


def fetch():
    conts = sorted({r["run_dir"] for r in latest_conts().values()})
    cmd = "; ".join(f"echo; echo \"FTC {d}\"; python3 -c \"import json;print(json.dumps({{'traj':json.load(open('{d}/trajectory.json')),"
                    f"'result':json.load(open('{d}/result.json'))}}))\"" for d in conts)
    r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", cmd], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    out = {}
    for blk in r.stdout.split("\nFTC ")[1:]:
        name, body = blk.split("\n", 1)
        out[name.strip()] = json.loads(body.strip().splitlines()[0])
    assert len(out) == len(conts), (len(out), len(conts))
    json.dump(out, open(TRJ, "w"))
    print(f"{len(out)} continuations fetched")


def joined():
    """{arm: {seed: {k: row}}}: the original's steps <= 23320, the continuation's after; and the join rows"""
    orig = json.load(open(os.path.join(HERE, "data", "step21_traj.json")))
    cont = json.load(open(TRJ))
    tr, join = {a: {} for a in ARMS}, []
    for (a, s), r in sorted(latest_conts().items()):
        o = {x["step"]: x for x in orig[r["orig"]]["steps"]}
        c = {x["step"]: x for x in cont[r["run_dir"]]["traj"]["steps"]}
        tr[a][s] = {**{k: v for k, v in o.items() if k <= K0}, **{k: v for k, v in c.items() if k > K0}}
        join.append({"arm": a, "seed": s, "run_dir": r["run_dir"],
                     "rel_23320": r3(c[K0]["val"]["med_r"] / o[K0]["val"]["med_r"] - 1),
                     "cont_over_orig_34000": r3(c[T]["val"]["med_r"] / o[T]["val"]["med_r"]) if T in o else None,
                     "cont_best_step_abs": K0 + int(cont[r["run_dir"]]["result"]["best_step"])})
    return tr, join


def ln_at(tr, a, k):
    return np.log([tr[a][s][k]["val"]["med_r"] for s in sorted(tr[a])])


def ratio(tr, x, s, k):
    lx, ls = ln_at(tr, x, k), ln_at(tr, s, k)
    se = np.sqrt(lx.var(ddof=1) / len(lx) + ls.var(ddof=1) / len(ls))
    return float(np.exp(lx.mean() - ls.mean())), float(np.exp(2 * se))


def change(tr, x, s, k1, k2):
    """ln ratio(k2) - ln ratio(k1) and its se from the paired per-seed changes"""
    dx, ds = ln_at(tr, x, k2) - ln_at(tr, x, k1), ln_at(tr, s, k2) - ln_at(tr, s, k1)
    return float(dx.mean() - ds.mean()), float(np.sqrt(dx.var(ddof=1) / len(dx) + ds.var(ddof=1) / len(ds)))


def anneal_label(d, se):
    return "opens in the anneal" if d > 2 * se else "closes in the anneal" if d < -2 * se else "set before the anneal"


def k_stop(tr, x, s, ks):
    for i, k in enumerate(ks[:-1]):   # at k = T no later k' exists: no stop there (None: still shrinking at T)
        if k / T >= KW and all(change(tr, x, s, k, k2)[0] >= -2 * change(tr, x, s, k, k2)[1] for k2 in ks[i + 1:]):
            return k
    return None


def common(tr):
    return sorted(set.intersection(*(set(v) for a in ARMS for v in tr[a].values())) - {0})


def draw(name, recs, arms, panels, ncols, spare=0.7):
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s22c_{name}", "arms": arms, "records": recs,
            "sharey": False, "ncols": ncols, "legend_spare": True, "spare_h_mult": spare, "xscale": "linear", "panels": panels,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", f"s22c_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def test_sel(tr):
    """test median at theta_sel per continuation (data/reread_s22c_ccin2p3.npz, the continuation's models/<best> after its
    sigma stage, D276). theta_sel is the continuation's selection (seeded with the step-23320 validation,
    resume_seed_best) unless the original's lowest val mu-MSE (val_mse_curve, the heterosc_select=mu_mse selection) at
    k <= 23320 lies below the continuation's best: then it is the original's, not read here, and the read refuses
    (revision 5(d) keeps every run; a dropped seed would shrink n silently). Per arm the seed gmean with min-max, X/S
    with band exp(2 se) (revision 8's per-k val band carried to the test read by this reader, not by the design)."""
    import re as _re
    sys.path.insert(0, HERE)
    import readout
    meta, runs = readout.load("s22c")
    raw = open(os.path.join(HERE, "data", "step22c_result_jsons.txt")).read()
    res = {m.group(1): json.loads(m.group(2)) for m in _re.finditer(r"FILE (\S+)\n(\{.*?\})\n", raw)}
    orig_pre = {}
    for f, d in res.items():
        m = _re.search(r"hp(\d+)_t34000", f)
        if m:
            orig_pre[int(m.group(1))] = min(v for k, v in zip(d["val_steps"], d["val_mse_curve"]) if k <= K0)
    tag = {m["run_dir"]: t for t, m in meta.items()}
    per, src = {a: {} for a in ARMS}, []
    for (a, sd), r in sorted(latest_conts().items()):
        cbest = res[r["run_dir"] + "/result.json"]["val_loss"]
        opre = orig_pre[int(_re.search(r"trial_(\d+)", r["orig"]).group(1))]
        src.append({"arm": a, "seed": sd, "cont_best_val": r3(cbest), "orig_best_val_to_23320": r3(opre),
                    "theta_sel": "continuation" if cbest <= opre else "original (not read)"})
        t = tag.get(r["run_dir"])
        assert cbest <= opre, f"{a} seed {sd}: theta_sel is the original's (val {opre} < {cbest}); its test median is not read"
        assert t in runs, f"{a} seed {sd}: {r['run_dir']} not in the s22c reread"
        per[a][sd] = readout.measures(runs[t]["r"])["med_r"]
    arms = {a: {"gm": r3(gm(list(v.values()))), "min_max": [r3(min(v.values())), r3(max(v.values()))], "n": len(v)}
            for a, v in per.items() if v}
    pairs = {}
    for x, s_ in RATIOS:
        lx, ls = np.log(list(per[x].values())), np.log(list(per[s_].values()))
        if len(lx) > 1 and len(ls) > 1:
            q = float(np.exp(lx.mean() - ls.mean()))
            b = float(np.exp(2 * np.sqrt(lx.var(ddof=1) / len(lx) + ls.var(ddof=1) / len(ls))))
            pairs[f"{x}/{s_}"] = {"ratio": r3(q), "band": r3(b), "beyond": bool(q > b or q < 1 / b)}
    return {"theta_sel": src, "arms": arms, "pairs": pairs}


def main():
    if "--fetch" in sys.argv:
        fetch()
    tr, join = joined()
    ks = common(tr)
    kd = [k for k in ks if k / T >= KW and k not in PAIR1]   # drawn: after the warmup, where the question is (the early run: fig. ft_edge_s21_traj)
    out = {"T": T, "k0": K0, "n_seeds": {a: len(tr[a]) for a in ARMS}, "join": join, "ratios": {}}
    for x, s in RATIOS:
        rows = {str(k): dict(zip(("ratio", "band"), map(r3, ratio(tr, x, s, k)))) for k in ks}
        d, se = change(tr, x, s, K0, T)
        ksp = k_stop(tr, x, s, ks)
        out["ratios"][f"{x}/{s}"] = {"per_k": rows, "anneal": {"d_ln": r3(d), "se": r3(se), "label": anneal_label(d, se)},
                                     "k_stop": ksp if ksp else "still shrinking at T", "k_stop_over_T": r3(ksp / T) if ksp else None}
    if "--test" in sys.argv:   # after `readout.py collect s22c`
        out["test_sel"] = test_sel(tr)
    json.dump(out, open(os.path.join(HERE, "data", "s22c_read.json"), "w"), indent=1)
    # ratio figure: the arms' val medians (absolute, log) and the ratios with their 2-se bands
    arms, rec = {}, []
    for a in ARMS:
        arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
        for k in kd:
            v = [tr[a][s][k]["val"]["med_r"] for s in tr[a]]
            rec += [{"panel": 0, "arm": a, "x": k / T, "y": gm(v)}, {"panel": 0, "arm": a + "b", "x": k / T, "lo": min(v), "hi": max(v)}]
        arms[a + "p"] = {"label": None, "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "", "open": True}
        rec += [{"panel": 0, "arm": a + "p", "x": k / T, "y": gm([tr[a][s][k]["val"]["med_r"] for s in tr[a]])} for k in PAIR1]
    for x, s in RATIOS:
        n = f"{x}/{s}"
        # over the first arm: the arm's own colour and marker, already in the legend; over SPatS: dashed, its own entry
        arms[n] = {"label": f"{SHORT[x]}, over\n{SHORT[s]}" if s == "SPatS" else None, "color": LAB[x][1], "marker": LAB[x][2], "ms": 2.5,
                   "line": "--" if s == "SPatS" else "-", "open": s == "SPatS"}
        arms[n + "b"] = {"label": None, "color": LAB[x][1], "band": True}
        for k in kd:
            r, b = ratio(tr, x, s, k)
            rec += [{"panel": 1, "arm": n, "x": k / T, "y": r}, {"panel": 1, "arm": n + "b", "x": k / T, "lo": r / b, "hi": r * b}]
        arms[n + "p"] = {"label": None, "color": LAB[x][1], "marker": LAB[x][2], "ms": 3, "line": "", "open": True}
        rec += [{"panel": 1, "arm": n + "p", "x": k / T, "y": ratio(tr, x, s, k)[0]} for k in PAIR1]
    xl, TL = r"$k/T$, $k$ the step", "$T=34000$"
    draw("ratio", rec, arms, [{"label": TL, "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$", "yscale": "log", "xlabel": xl, "vlines": [K0 / T]},
                              {"label": TL, "ylabel": r"ratio of $\mathrm{med}_{\rm val}|\ln r|$", "yscale": "log", "xlabel": xl,
                               "vlines": [K0 / T], "hlines": [1]}], 3, 1.2)
    # trajectory figure, fig. ft_edge_s21_traj's quantities on the joined grid
    arms, rec = {}, []
    qty = OUT + WTS
    for a in ARMS:
        arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
        sub = {s: {k: v for k, v in tr[a][s].items() if (k in ks or k == 0) and k not in PAIR1} for s in tr[a]}
        arms[a + "p"] = {"label": None, "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "", "open": True}
        keep = lambda xx: xx >= KW
        for p, (key, ylab, f) in enumerate(qty):
            for xx, v in series(sub, f, T).items():
                if not keep(xx):
                    continue
                if key != "val_train" and min(v) <= 0:
                    continue
                rec += [{"panel": p, "arm": a, "x": xx, "y": gm(v)}, {"panel": p, "arm": a + "b", "x": xx, "lo": min(v), "hi": max(v)}]
            for k1 in PAIR1:   # the pair's own one-step value (STEP over one step), off the 1068-step line
                v = [f(tr[a][s][k1], k1, k1 - 1) for s in tr[a]]
                if key == "val_train" or min(v) > 0:
                    rec.append({"panel": p, "arm": a + "p", "x": k1 / T, "y": gm(v)})
    draw("traj", rec, arms, [{"label": TL, "ylabel": ylab, "yscale": "linear" if key == "val_train" else "log", "xlabel": xl,
                              "vlines": [K0 / T], **({"hlines": [1]} if key in ("val_train", "gap") else {})}
                             for key, ylab, f in qty], 4)
    print(json.dumps({n: {k: v for k, v in r.items() if k != "per_k"} for n, r in out["ratios"].items()}))
    print(json.dumps(join))
    if "--claims" in sys.argv:   # the last {...} line, read by tools/verify_claims.py
        after = {n: [v["ratio"] for k, v in r["per_k"].items() if KW <= int(k) / T < 1] for n, r in out["ratios"].items()}
        print(json.dumps({**out, "range_after_warmup": {n: {"min": min(v), "max": max(v)} for n, v in after.items()}}))


if __name__ == "__main__":
    main()
