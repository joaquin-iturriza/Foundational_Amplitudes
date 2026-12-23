"""ft_edge step 31, parts B and C read by step31_design.txt's rules (written before any of their runs).
Collect the test predictions first (`cells.py`, then `readout.py collect s31`). Not compared for LP and LPs: step 0 and the output layer's distance
from it, since trajectory.py's rebuild fits that layer on the 3162 events where the run fitted it on 2000.
    python3 analysis/ft_edge/s31_read.py fetch       the runs' trajectory.json from CC -> data/step31_traj.json
    python3 analysis/ft_edge/s31_read.py             -> data/s31_read.json, the labels printed
    python3 analysis/ft_edge/s31_read.py self-test
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s24_read import ratio  # noqa: E402  (ratio of geometric means, band exp(2 se))

DATA = os.path.join(HERE, "data")
RUNS, TRAJ = os.path.join(DATA, "step31_runs.json"), os.path.join(DATA, "step31_traj.json")
SIZED, K = 2.4, (1e-5, 2e-5)      # source: the design: sqrt(5.89); k, final error over the width
S_PAR, S_WIDE = 5.474, 21.36      # source: the parent's data_stats.json; 37.5 x the own spread on one-loop b b~ -> Z Z
C_H1 = (8.38 / 1.78, 8.38 * 1.78)  # source: the design, t t~ one loop at rho 37.5 and scratch's settings (step 11)
C1_H1 = (1.1, 7.8)                # source: the design, t t~'s costs at rho 6.1 and 15 with their bands
EXTRA = (47, 48, 49, 50)          # source: the design, w's second read
OLD = {"S": ("step17", "S"), "SP": ("step11", "SP"), "LP": ("step17", "LP")}   # D_train = 3162, seeds 42-44


BLOCKS = [f"block{j}" for j in range(8)]
UPD = lambda s: float(np.median([s["step_rel"][g] for g in BLOCKS]))   # ||theta_k - theta_k'|| / ||theta_k'||, k' the read before, median over the blocks
CKA = lambda s: float(np.mean(list(s["cka"].values())))   # mean over the blocks; to the parent for a fine-tune, to the own random start from scratch


def label(q, b, up="costs", down="helps"):
    if q > b:
        return up
    if q < 1 / b:
        return down
    return "no cost as large as 2.4x" if q * b < SIZED else "not resolved"


def meets(q, b, lo, hi):
    return "not contradicted" if q / b <= hi and q * b >= lo else "contradicted"


def closer(H):
    """the design's rule: g when it contradicts only one form, else the form fewer of the c's contradict"""
    bad = lambda n, h: H[n][h][2] == "contradicted"
    if "g" in H and bad("g", "H1") != bad("g", "H2"):
        return "H2" if bad("g", "H1") else "H1"
    n1, n2 = (sum(bad(n, h) for n in H if n != "g") for h in ("H1", "H2"))
    h = "H1" if n1 < n2 else "H2" if n2 < n1 else None
    return "not told apart" if h is None else h + " (by the count" + (", but contradicted by g)" if "g" in H and bad("g", h) else ")")


def load():
    """{part_arm: {seed: trajectory steps}}, the last step with the run's sigma and its test median at the lowest-val-loss checkpoint; the latest run
    of an arm and seed; and the submitted runs without a trajectory"""
    import readout as RO
    out, none, test = {}, [], {}
    for st in ("s11", "s17r", "s31"):
        meta, x = RO.load(st)
        test.update({meta[k]["run_dir"]: float(np.median(np.abs(v["r"].astype(float)))) for k, v in x.items()})

    def add(arm, r, rec):
        last = rec["steps"][-1]
        last.update(sigma=rec["prepd_std"], test_med=test.get(r["run_dir"]))
        out.setdefault(arm, {})[r["seed"]] = rec["steps"]
    if os.path.exists(TRAJ):
        t = json.load(open(TRAJ))
        for r in json.load(open(RUNS)):
            if t.get(r["run_dir"], {}).get("steps"):
                add(r["arm"], r, t[r["run_dir"]])
            else:
                none.append(f"{r['arm']} {r['seed']} {r['run_dir']}")
    for a, (f, arm) in OLD.items():
        n = "step17r" if f == "step17" else f
        t = json.load(open(f"{DATA}/{n}_traj.json"))
        for r in json.load(open(f"{DATA}/{n}_runs.json")):
            if r["arm"] == arm and r["target"] == "ee_ttbar_nlo" and t.get(r["run_dir"], {}).get("steps"):
                add(f"{a} d3p5", r, t[r["run_dir"]])
    return out, none


def E(tr, a, get=lambda x: x["val"]["med_r"], T=8500):
    """per seed at the last step; a run that did not reach it, or blew up, is listed, not read"""
    v = [get(st[-1]) for s, st in sorted(tr.get(a, {}).items()) if st[-1]["step"] == T and "val" in st[-1]]
    v = [x for x in v if x is not None]
    return np.array(v) if len(v) >= 3 else None


def pairs(tr, tag, extra=()):
    out = {}
    for name, x, y, *words in (("c", "SP", "S"), ("w", "LP", "S", "above", "below"), ("h", "LP", "SP", "above", "below"), *extra):
        get = {"val_med": lambda s: s["val"]["med_r"], "test_med": lambda s: s.get("test_med"), "val_mse": lambda s: s["val"]["mse"],
               **{r: (lambda s, r=r: s["val"]["regions"][r]) for r in ("top10_M2", "bottom50_M2", "singular10_ymin", "rest")}}
        rec = {}
        for m, g in get.items():
            a, b = E(tr, x + tag, g), E(tr, y + tag, g)
            if a is not None and b is not None:
                q, bd = ratio(a, b)
                rec[m] = {"q": q, "b": bd, "label": label(q, bd, *words)}
        out[name] = rec
    return out


def read(tr):
    gm = lambda v: float(np.exp(np.log(v).mean()))
    out = {"not_read": [f"{a} {s} at step {st[-1]['step']}" + ("" if "val" in st[-1] else ", no finite read") for a, d in tr.items() for s, st in d.items()
                        if st[-1]["step"] != 8500 or "val" not in st[-1]],
           "E": {a: {"gmean": gm(v), "lo": float(v.min()), "hi": float(v.max()), "n": len(v), "over_sigma": gm(E(tr, a, lambda x: x["val"]["med_r"] / x["sigma"]))}
                 for a in tr if (v := E(tr, a)) is not None}}
    H = out["hypotheses"] = {}
    h2 = lambda w, arm: [max(1.0, k * w / out["E"][arm]["gmean"]) for k in K]

    def test(name, x, r1, r2):
        H[name] = {"H1": [*r1, meets(x["q"], x["b"], *r1)], "H2": [*r2, meets(x["q"], x["b"], *r2)]}
    if "S" in out["E"]:
        B = out["B"] = pairs(tr, "", (("c2", "SPw", "S"), ("r", "LPs", "LP", "above", "below")))
        for n, w, r1 in (("c", S_PAR, C1_H1), ("c2", S_WIDE, C_H1)):
            if B[n]:
                test("c1" if n == "c" else n, B[n]["val_med"], r1, h2(w, "S"))
    C = out["C"] = {d: pairs(tr, " " + d) for d in ("d3", "d3p5", "d4") if f"S {d}" in out["E"]}
    for d in ("d3", "d4"):          # d3p5 is the size both forms were made on: no test
        if C.get(d, {}).get("c"):
            test(f"c {d}", C[d]["c"]["val_med"], C_H1, h2(S_PAR, f"S {d}"))
    if "c d3" in H and "c d4" in H:
        a, b = C["d4"]["c"]["val_med"], C["d3"]["c"]["val_med"]
        g = {"q": a["q"] / b["q"], "b": float(np.exp(np.hypot(np.log(a["b"]), np.log(b["b"]))))}
        g["label"] = ("the cost grows with the data at fixed width" if g["q"] > g["b"] else "it shrinks" if g["q"] < 1 / g["b"] else "not resolved")
        test("g", g, (1, 1), sorted(y / x for x, y in zip(h2(S_PAR, "S d3"), h2(S_PAR, "S d4"))))
        out["g"] = g
    out["closer"] = closer(H) if H else None
    return out


def along(tr):
    """ratios along the kept reads, of the val median, of a new linear fit on the last block of every block's distance from its start and of the blocks' change since the read before (descriptive, written after the labels)"""
    out = {}
    for tag in ("", " d3", " d4"):
        n = [st["step"] for st in tr["LP" + tag][43]]
        for m, f in (("val_med", lambda s: s["val"]["med_r"]), ("last_block", lambda s: s["refit_blocks"]["b7"]), ("update", UPD),
                     *((g, lambda s, g=g: s["dist_rel"][g]) for g in ("embedding_frames", *(f"block{j}" for j in range(8))))):
            for x, y in (("LP", "SP"), ("LP", "S"), ("SP", "S")):
                for i, k in enumerate(n):
                    if k < 2 and m not in ("val_med", "last_block"):
                        continue   # every distance is 0 at the start and after the first step
                    q, b = ratio(*(np.array([f(st[i]) for st in tr[a + tag].values()]) for a in (x, y)))
                    out.setdefault(tag.strip() or "zz", {}).setdefault(m, {}).setdefault(f"{x}/{y}", {})[k] = {"q": q, "b": b}
    return out


def similarity(tr):
    """per arm the mean over seeds of CKA at each read, with the lowest and highest seed (descriptive, written after the labels)"""
    out = {}
    for tag in ("", " d3", " d4"):
        for a in ("S", "SP", "LP"):
            for i, s0 in enumerate(tr[a + tag][43]):
                v = [CKA(st[i]) for st in tr[a + tag].values()]
                out.setdefault(tag.strip() or "zz", {}).setdefault(a, {})[s0["step"]] = {"mean": float(np.mean(v)), "lo": min(v), "hi": max(v)}
    return out


def fetch(runs=RUNS, traj=TRAJ):
    ds = [r["run_dir"] for r in json.load(open(runs)) if r["rid"]]
    out = json.load(open(traj)) if os.path.exists(traj) else {}
    ds_new = [d for d in ds if d not in out]
    for i in range(0, len(ds_new), 5):   # five a call: one call with twenty came back cut
        p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--",
                            "; ".join(f"echo; echo 'FT {d}'; cat {d}/trajectory.json" for d in ds_new[i:i + 5])], capture_output=True, text=True, timeout=300)
        for blk in p.stdout.split("\nFT ")[1:]:
            d, body = blk.split("\n", 1)
            if body.strip().startswith("{"):
                try:
                    out[d.strip()] = json.loads(body.strip())
                except json.JSONDecodeError as e:
                    print("cut:", d.strip(), e, repr(body[-120:]))
    json.dump(out, open(traj, "w"))
    print(len(out), "read; missing:", [d for d in ds if d not in out])


def main():
    tr, none = load()
    four = {a: {s: st for s, st in d.items() if s not in EXTRA} for a, d in tr.items()}
    out = {**read(four), "no_trajectory": none, "along": along(four), "cka": similarity(four),
           "late_fall": {a.replace(" ", "_"): float(np.exp(np.mean([np.log(st[-2]["val"]["med_r"] / st[-1]["val"]["med_r"]) for st in four[a].values()])))   # step 5830 over 8500
                         for a in ("S", "SP", "LP", "S d3", "SP d3", "LP d3", "S d4", "SP d4", "LP d4")}}
    if any(s in EXTRA for d in tr.values() for s in d):   # w's second read (the design: c1 costs, w not resolved); every other ratio is the first read's
        r = read(tr)
        out["second_read_with_seeds_47_50"] = {"w": r["B"]["w"], "E": {a: r["E"][a] for a in ("S", "LP")}}
    json.dump(out, open(os.path.join(DATA, "s31_read.json"), "w"), indent=1)
    print(json.dumps(out))


def self_test():
    assert [label(*x) for x in ((3, 2), (.4, 2), (1.1, 2), (2.2, 2.3))] == ["costs", "helps", "no cost as large as 2.4x", "not resolved"]
    assert meets(1.0, 1.5, 4, 8) == "contradicted" and meets(3.0, 1.5, 4, 8) == "not contradicted"
    st = lambda e, sigma=1.0: [{"step": 8500, "sigma": sigma, "val": {"med_r": e, "mse": e, "regions": dict.fromkeys(("top10_M2", "bottom50_M2", "singular10_ymin", "rest"), e)}}]
    # H2's world: an error of its own, or the floor 1.5e-5 x the width where that is larger
    j, tr = (1.0, 1.1, 0.95, 1.02), {}
    for a, own, w in (("S", 5e-5, .57), ("SP", 5e-5, S_PAR), ("SPw", 5e-5, S_WIDE), ("S d3", 4e-5, .15), ("SP d3", 4e-5, S_PAR), ("S d4", 5e-6, .15), ("SP d4", 5e-6, S_PAR)):
        tr[a] = {43 + i: st(x * max(own, 1.5e-5 * w)) for i, x in enumerate(j)}
    tr["SP"][99] = [{"step": 8500, "nonfinite": True}]   # a run that blew up is listed, not read
    r = read(tr)
    assert r["not_read"] == ["SP 99 at step 8500, no finite read"] and r["E"]["SP"]["n"] == 4 and "test_med" not in r["B"]["c"]
    assert r["hypotheses"]["c2"]["H2"][2] == "not contradicted" and r["g"]["label"].startswith("the cost grows")
    assert r["hypotheses"]["g"]["H1"][2] == "contradicted" and r["hypotheses"]["g"]["H2"][2] == "not contradicted" and r["closer"] == "H2"
    c, n = [1, 1, "contradicted"], [1, 1, "not contradicted"]
    assert closer({"g": {"H1": n, "H2": n}, "c1": {"H1": n, "H2": c}}) == "H1 (by the count)" and closer({"g": {"H1": c, "H2": c}}) == "not told apart"
    assert r["B"]["c2"]["val_med"]["label"] == "costs" and r["B"]["w"] == {}
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    elif sys.argv[1:] == ["self-test"]:
        self_test()
    else:
        main()
