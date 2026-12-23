"""ft_edge step 23's outcome (step23_design.txt, "Reads", "Outcomes", "The read over all settings"), written before the reruns ended.
H (the search's lowest val_loss_no_reg) and M (its lowest val median), both from scratch at the parent's standardization, seeds 43-48; LPh, the
fitted-head fine-tune at H's batch and lr, 43-45; SP at 42-47; beside S, SPatS (42-47) and LP (42-44). Two reads per run: the test median |ln r|
at the lowest-val-loss checkpoint, and the val median at k = T (trajectory.json). MSE(ln) on both beside them, no label.
    python3 analysis/ft_edge/s23_read.py --fetch      data/step23_traj.json from CC
    python3 analysis/ft_edge/s23_read.py [--claims]   data/s23_read.json (needs `readout.py collect s23`)
    python3 analysis/ft_edge/s23_read.py --self-test
"""
import itertools, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as RO  # noqa: E402
from s22b_read import add, band, gm, r3, seeds as seeds22  # noqa: E402

DATA = os.path.join(HERE, "data")
CUT = 3.57 ** 0.5             # source: the design's rule 0
LR_TREND = (1.1e-3, 1.82e-2)  # source: the design's read over all settings
NAME = {"SPh": "H", "SPm": "M", "LPh": "LPh", "SP": "SP"}
WANT = {"H": range(43, 49), "M": range(43, 49), "LPh": range(43, 46), "SP": range(42, 48)}


def rows23():
    return [r for f in ("step23_runs.json", "step23b_runs.json") for r in json.load(open(os.path.join(DATA, f))) if r.get("rid")]


def fetch():
    ds = [r["run_dir"] for r in rows23()]
    cmd = "; ".join(f"echo; echo 'FT {d}'; cat {d}/trajectory.json" for d in ds)
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", cmd], capture_output=True, text=True, timeout=300)
    out = {}
    for blk in p.stdout.split("\nFT ")[1:]:
        d, body = blk.split("\n", 1)
        if body.strip().startswith("{"):
            out[d.strip()] = json.loads(body.strip())
    json.dump(out, open(os.path.join(DATA, "step23_traj.json"), "w"))
    print(len(out), "of", len(ds), "trajectories; missing:", sorted(set(ds) - set(out)))
    # the step of the lowest validation loss, from each run's result JSON
    q = {f"{NAME[r['arm']]}.s{r['seed']}": f"sweeps/{r['sweep']}/results/hp{r['idx']}_t{r['t_steps']}_*.json" for r in rows23()}
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--allow-stale", "--", "; ".join(
        f"echo; echo SEL {k} $(cat {g} | grep -o '\"best_step\": *[0-9]*' | grep -o '[0-9]*$')" for k, g in q.items())], capture_output=True, text=True, timeout=300)
    sel = {x.split()[1]: int(x.split()[2]) for x in p.stdout.splitlines() if x.startswith("SEL ") and len(x.split()) == 3}
    assert set(sel) == set(q), sorted(set(q) - set(sel))
    json.dump(sel, open(os.path.join(DATA, "s23_selected.json"), "w"), indent=0)


def seeds():
    """s22b_read's per-seed reads, SP extended to 42-47, and step 23's arms; a run that is missing or blew up stops the read"""
    out = seeds22()
    traj = json.load(open(os.path.join(DATA, "step23_traj.json")))
    meta, runs = RO.load("s23")
    got = {"SP": [42, 43, 44]}
    for r in sorted(rows23(), key=lambda r: (r["arm"], r["seed"])):
        a = NAME[r["arm"]]
        t, = [t for t, m in meta.items() if m["run_dir"] == r["run_dir"]]
        assert not meta[t].get("missing"), (a, r["seed"], meta[t])
        v = out.setdefault(a, {"test": [], "val": [], "val_mse": [], "test_mse": []})
        x, w = RO.measures(runs[t]["r"].astype(float)), dict(v, seed=[])
        v["test"].append(x["med_r"]), v["test_mse"].append(x["mse"])
        add(w, traj[r["run_dir"]], r["seed"])
        got.setdefault(a, []).append(r["seed"])
    for a, w in WANT.items():
        assert got.get(a) == list(w) and all(np.isfinite(out[a][m]).all() and len(out[a][m]) == len(w) for m in out[a]), (a, got.get(a), out.get(a))
    return out


def label(xsp, bsp, xs, bs):
    """the design's rules 0-4, in its order"""
    if bsp >= CUT or bs >= CUT:
        return "unresolved"
    return "closes" if xs <= bs else "reduces" if xsp < 1 / bsp else "worse" if xsp > bsp else "no better"


def trend(rows):
    """Spearman(lr, val median) and its one-sided exact permutation p"""
    rank = lambda v: np.argsort(np.argsort(v))
    x, y = rank([r["lr"] for r in rows]), rank([r["val_med"] for r in rows])
    rho = lambda b: float(np.corrcoef(x, b)[0, 1])
    r0 = rho(y)
    p = float(np.mean([rho(np.array(q)) >= r0 - 1e-12 for q in itertools.permutations(y)])) if len(rows) <= 8 else None
    return {"rho": r3(r0), "p": p and r3(p), "n": len(rows)}


def settings():
    """seed 42, the selected checkpoint: every 34000-step setting from scratch at the parent's standardization"""
    out = [{"src": "second search", "lr": r["hp"]["training.lr"], "batch": r["hp"]["training.batchsize"], "val_med": r["val_med"]}
           for r in json.load(open(os.path.join(DATA, "s23_gate.json")))["rows"]]
    b = json.load(open(os.path.join(DATA, "s22b_search.json")))
    out += [{"src": "first search", "lr": r["hp"]["training.lr"], "batch": r["hp"]["training.batchsize"], "val_med": r["val_med"], "val_mse": r["val_mse"]} for r in b["rows"]]
    out += [{"src": a, "lr": lr, "batch": n, "val_med": b["known_s42"][a]["val_med"], "val_mse": b["known_s42"][a]["val_mse"]}
            for a, lr, n in (("SP", 2.83e-3, 290), ("SPatS", 1.83e-3, 385), ("SPc", 1.11e-3, 290))]
    val = RO.load("s23srch", "val")[1]
    for r, g in zip(out, json.load(open(os.path.join(DATA, "s23_gate.json")))["rows"]):   # the new trials' squared error, the same read
        r["val_mse"] = RO.measures(next(x["r"] for k, x in val.items() if f"_t{g['trial']}|" in k).astype(float))["mse"]
    return out


def main():
    d = seeds()
    q = lambda x, s: {m: {"ratio": r3(gm(d[x][m]) / gm(d[s][m])), "band": r3(band(d[x][m], d[s][m]))} for m in ("test", "val", "test_mse", "val_mse")}
    pairs = [(x, s) for x in ("H", "M") for s in ("S", "SP", "SPatS")] + [("SP", "S"), ("LPh", "H"), ("LPh", "S"), ("LPh", "LP"), ("LP", "SPatS"), ("LP", "S")]
    after = [("SPatS", "S"), ("SPc", "S"), ("SP*", "S"), ("SP*", "SP"), ("SP*", "SPatS"), ("LP*", "SP*"), ("LP*", "LP")]   # step 22's pairs, not in step 23's design: no label
    out = {"n_seeds": {a: len(v["test"]) for a, v in d.items()}, "gm": {a: {m: r3(gm(v[m])) for m in ("test", "val", "test_mse", "val_mse")} for a, v in d.items()},
           "ratios": {f"{x}/{s}": q(x, s) for x, s in pairs + after}, "labels": {},
           "after_the_data_no_label": ["ratios." + "/".join(p) for p in after] + ["selected_early", "horizon6"]}
    for x in ("H", "M"):
        for m in ("test", "val"):
            rb = [f(d[x][m], d[s][m]) for s in ("SP", "S") for f in (lambda u, v: gm(u) / gm(v), band)]   # unrounded
            out["labels"].setdefault(x, {})[m] = label(*rb)
        v = out["labels"][x]
        v["followed"] = v["test"] if v["test"] != "unresolved" else v["val"]
    f = [out["labels"][x]["followed"] for x in ("H", "M")]
    good = [x for x, l in zip(("H", "M"), f) if l in ("closes", "reduces")]
    out["outcome"] = (f"hyperparameters were part of the cost ({', '.join(good)})" if good else "unresolved" if "unresolved" in f else "no better setting found")
    s = settings()
    lo, hi = LR_TREND
    out["trend"] = {"new": trend([r for r in s if r["src"] == "second search" and lo <= r["lr"] <= hi]), "all": {**trend(s), "note": "partly seen before the rule"}}
    out["trend"]["supports"] = out["trend"]["new"]["rho"] > 0 and out["trend"]["new"]["p"] < 0.05
    out["settings"] = s
    # descriptive, after the data: the runs of step 23 whose lowest validation loss is not at the last step
    sel = json.load(open(os.path.join(DATA, "s23_selected.json")))
    out["selected_early"] = {k: {"step": v, "test_med": r3(d[a]["test"][i]), "val_med_last": r3(d[a]["val"][i])} for k, v in sel.items() if v != 34000
                             for a, i in [(k.split(".")[0], list(WANT[k.split(".")[0]]).index(int(k.split("s")[-1])))]}
    # the design's U: the lowest val_loss_no_reg over both searches' seed-42 trials
    u = min(((n, r) for n, f in (("first search", "s22b_search.json"), ("second search", "s23_gate.json")) for r in json.load(open(os.path.join(DATA, f)))["rows"]), key=lambda q: q[1]["loss"])
    out["U"] = {"search": u[0], **{k: u[1][k] for k in ("trial", "hp", "loss")}}
    out["horizon6"] = horizon6(d)
    json.dump(out, open(os.path.join(DATA, "s23_read.json"), "w"), indent=1)
    print(json.dumps(out, indent=None if "--claims" in sys.argv else 1))


def horizon6(d):
    """after the data: s21_read's q2 = (SP/S at 34000 steps) / (SP/S at 8500) and s21_traj_fig's per region, with SP's 34000-step runs on six seeds"""
    import s21_read as H
    t6 = json.load(open(os.path.join(DATA, "step23_traj.json")))
    f34 = {"S": list(H.traj("21", "S").values()), "SP": list(H.traj("21", "SP").values()) + [
        {s["step"]: s for s in t6[r["run_dir"]]["steps"]} for r in rows23() if r["arm"] == "SP"]}
    f8 = {a: list(H.traj(*H.ONE_X[a]).values()) for a in f34}
    x = {"test": [d["SP"]["test"], d["S"]["test"]] + [list(H.per_run(*H.ONE_X[a], "all").values()) for a in ("SP", "S")]}
    regs = ("top10_M2", "bottom50_M2", "singular10_ymin", "rest")
    for k, get in [("val", lambda v: v["med_r"])] + [(g, lambda v, g=g: v["regions"][g]) for g in regs]:
        x[k] = [[get(s[max(s)]["val"]) for s in f[a]] for f in (f34, f8) for a in ("SP", "S")]
    assert all([len(v) for v in y] == [6, 6, 3, 3] for y in x.values()) and np.allclose(sorted(x["val"][0]), sorted(d["SP"]["val"]))
    return {k: {"ratio_34k": r3(gm(a) / gm(b)), "ratio_8.5k": r3(gm(c) / gm(e)), "q2": r3(gm(a) / gm(b) / (gm(c) / gm(e))),
                "band": r3(float(np.exp(2 * sum(np.var(np.log(v), ddof=1) / len(v) for v in (a, b, c, e)) ** 0.5)))} for k, (a, b, c, e) in x.items()}


def self_test():
    assert label(1, 1.9, 1, 1.2) == "unresolved" and label(.3, 1.4, 1.3, 1.4) == "closes" and label(.6, 1.4, 2, 1.4) == "reduces"
    assert label(1.5, 1.4, 5, 1.4) == "worse" and label(1.2, 1.4, 4, 1.4) == "no better"
    t = trend([{"lr": i, "val_med": i} for i in range(5)])
    assert t["rho"] == 1 and abs(t["p"] - 1 / 120) < 1e-4
    print("ok")


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else fetch() if "--fetch" in sys.argv else main()
