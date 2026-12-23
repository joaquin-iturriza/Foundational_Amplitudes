"""ft_edge step 31, parts B and C read by step31_design.txt's rules (written before any of their runs).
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
C2_TT = (8.38, 1.78)              # source: the design, t t~ one loop at rho 37.5 and scratch's settings (step 11)
C1_H1 = (1.5, 5.4)                # source: the design, t t~'s costs at rho 6.1 and 15
OLD = {"S": ("step17", "S"), "SP": ("step11", "SP"), "LP": ("step17", "LP")}   # D_train = 3162, seeds 42-44


def label(q, b, up="costs", down="helps"):
    if q > b:
        return up
    if q < 1 / b:
        return down
    return "no cost as large as 2.4x" if q * b < SIZED else "not resolved"


def meets(q, b, lo, hi):
    return "not contradicted" if q / b <= hi and q * b >= lo else "contradicted"


def load():
    """{part_arm: {seed: trajectory steps}}; the latest run of an arm and seed"""
    out = {}
    if os.path.exists(TRAJ):
        t = json.load(open(TRAJ))
        for r in json.load(open(RUNS)):
            if r["run_dir"] in t:
                out.setdefault(r["arm"], {})[r["seed"]] = t[r["run_dir"]]["steps"]
    for a, (f, arm) in OLD.items():
        n = "step17r" if f == "step17" else f
        t = json.load(open(f"{DATA}/{n}_traj.json"))
        for r in json.load(open(f"{DATA}/{n}_runs.json")):
            if r["arm"] == arm and r["target"] == "ee_ttbar_nlo" and t.get(r["run_dir"], {}).get("steps"):
                out.setdefault(f"{a} d3p5", {})[r["seed"]] = t[r["run_dir"]]["steps"]
    return out


def E(tr, a, get=lambda x: x["val"]["med_r"], T=8500):
    """per seed at the last step; a run that did not reach it is listed, not read"""
    v = {s: get(st[-1]) for s, st in sorted(tr.get(a, {}).items()) if st[-1]["step"] == T}
    return np.array(list(v.values())) if len(v) >= 3 else None


def pairs(tr, tag, extra=()):
    out = {}
    for name, x, y, *words in (("c", "SP", "S"), ("w", "LP", "S", "above", "below"), ("h", "LP", "SP", "above", "below"), *extra):
        get = {"val_med": lambda s: s["val"]["med_r"], "val_mse": lambda s: s["val"]["mse"],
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
    out = {"not_at_8500": [f"{a} {s} stops at {st[-1]['step']}" for a, d in tr.items() for s, st in d.items() if st[-1]["step"] != 8500],
           "E": {a: {"gmean": gm(v), "lo": float(v.min()), "hi": float(v.max()), "n": len(v)} for a in tr if (v := E(tr, a)) is not None}}
    if "S" in out["E"]:
        B = pairs(tr, "", (("c2", "SPw", "S"), ("r", "LPs", "LP", "above", "below")))
        es, H = out["E"]["S"]["gmean"], {}
        for n, w, h1 in (("c", S_PAR, C1_H1), ("c2", S_WIDE, (C2_TT[0] / C2_TT[1], C2_TT[0] * C2_TT[1]))):
            if B[n]:
                q, b, h2 = B[n]["val_med"]["q"], B[n]["val_med"]["b"], [max(1.0, k * w / es) for k in K]
                H[n] = {"H1": [*h1, meets(q, b, *h1)], "H2": [*h2, meets(q, b, *h2)]}
        out["B"], out["hypotheses"] = B, H
    C = {d: pairs(tr, " " + d) for d in ("d3", "d3p5", "d4") if f"S {d}" in out["E"]}
    for d, p in C.items():
        if p["c"]:
            es, x = out["E"][f"S {d}"]["gmean"], p["c"]["val_med"]
            h2 = [max(1.0, k * S_PAR / es) for k in K]
            p["H2"] = [*h2, meets(x["q"], x["b"], *h2)]
    if C.get("d3", {}).get("c") and C.get("d4", {}).get("c"):
        a, b = C["d4"]["c"]["val_med"], C["d3"]["c"]["val_med"]
        g, bg = a["q"] / b["q"], float(np.exp(np.hypot(np.log(a["b"]), np.log(b["b"]))))
        out["g"] = {"q": g, "b": bg, "label": "the cost grows with the data at fixed width" if g > bg else
                    "it shrinks" if g < 1 / bg else "not resolved"}
    out["C"] = C
    return out


def fetch():
    ds = [r["run_dir"] for r in json.load(open(RUNS)) if r["rid"]]
    out = json.load(open(TRAJ)) if os.path.exists(TRAJ) else {}
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--",
                        "; ".join(f"echo; echo 'FT {d}'; cat {d}/trajectory.json" for d in ds if d not in out)],
                       capture_output=True, text=True, timeout=300)
    for blk in p.stdout.split("\nFT ")[1:]:
        d, body = blk.split("\n", 1)
        if body.strip().startswith("{"):
            out[d.strip()] = json.loads(body.strip())
    json.dump(out, open(TRAJ, "w"))
    print(len(out), "read; missing:", [d for d in ds if d not in out])


def self_test():
    assert [label(*x) for x in ((3, 2), (.4, 2), (1.1, 2), (2.2, 2.3))] == ["costs", "helps", "no cost as large as 2.4x", "not resolved"]
    assert meets(1.0, 1.5, 4, 8) == "contradicted" and meets(3.0, 1.5, 4, 8) == "not contradicted"
    st = lambda e: [{"step": 8500, "val": {"med_r": e, "mse": e, "regions": dict.fromkeys(("top10_M2", "bottom50_M2", "singular10_ymin", "rest"), e)}}]
    # H2's world: an error of its own, or the floor 1.5e-5 x the width where that is larger
    j, tr = (1.0, 1.1, 0.95, 1.02), {}
    for a, own, w in (("S", 5e-5, .57), ("SP", 5e-5, S_PAR), ("SPw", 5e-5, S_WIDE), ("S d3", 4e-5, .15), ("SP d3", 4e-5, S_PAR), ("S d4", 5e-6, .15), ("SP d4", 5e-6, S_PAR)):
        tr[a] = {43 + i: st(x * max(own, 1.5e-5 * w)) for i, x in enumerate(j)}
    r = read(tr)
    assert r["hypotheses"]["c2"]["H2"][2] == "not contradicted" and r["g"]["label"].startswith("the cost grows")
    assert r["B"]["c2"]["val_med"]["label"] == "costs" and r["B"]["w"] == {}
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    elif sys.argv[1:] == ["self-test"]:
        self_test()
    else:
        out = read(load())
        json.dump(out, open(os.path.join(DATA, "s31_read.json"), "w"), indent=1)
        print(json.dumps(out, indent=1))
