"""ft_edge step 24 (step24_design.txt): the step's size exchanged between the standardizations from step 23320; reads, labels and figures
by the design's rule, written before the runs ended. E(k): val median |ln r|; E_mid: its geometric mean over the six steps of the three pairs; D: rms
change of the output over a pair's single step, in units of the target (trajectory.py --outputs-only, job_check.sh with CHECK_MODES=outs).
    python3 analysis/ft_edge/s24_read.py --fetch             data/step24_reads.json from CC
    python3 analysis/ft_edge/s24_read.py [--claims]          data/s24_read.json, figs/ft_edge_s24_{traj,step,ratios,groups}
    python3 analysis/ft_edge/s24_read.py --controls          the controls alone: figs/ft_edge_s24_controls (E against D before any run)
    python3 analysis/ft_edge/s24_read.py --self-test
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s22b_traj_fig import LAB  # noqa: E402
from s22_probe_read import latest_conts  # noqa: E402

T, SEEDS, PAIRS = 34000, (42, 43, 44), (24388, 28660, 33000)
MID = [k + i for k in PAIRS for i in (0, 1)]
DATA = os.path.join(HERE, "data")
CTL = ("S", "SPatS", "LP")
# pair: (X at the parent's standardization, Y at the target's own, the control pair whose ratio is q0, the step must match)
Q = {"a": ("SPatS", "S_up", "SPatS", True), "b": ("SPatS_down", "S", "SPatS", True), "c": ("LP_down", "S", "LP", True),
     "d": ("SPatS_head", "S", "SPatS", False), "e": ("LP_head", "S", "LP", False), "f": ("SPatS", "S_head", "SPatS", False)}
MID_ONLY = ("c", "e")   # q0 2.24 at the end: the band alone moves s by more than its limit
NAME = {"S": "scratch, own $\\mu$, $\\sigma$", "SPatS": "scratch, parent's $\\mu$, $\\sigma$", "LP": "fine-tuned, fitted head"}
CHANGE = {"S_up": "lr $\\times7.65$", "SPatS_down": "lr $/7.65$", "LP_down": "lr $/4.55$", "S_head": "head's lr $\\times37.5$",
          "SPatS_head": "head's lr $/37.5$", "LP_head": "head's lr $/37.5$", "S_f64": "double precision", "SPatS_f64": "double precision", "LP_f64": "double precision"}
COLS = (("S_up", "SPatS_down", "LP_down"), ("S_head", "SPatS_head", "LP_head"), ("S_f64", "SPatS_f64", "LP_f64"))
gm = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)
base = lambda a: a.split("_")[0]


def runs24():
    """{(arm, seed): the last submitted run}"""
    return {(r["arm"], r["seed"]): r for r in json.load(open(os.path.join(DATA, "step24_runs.json"))) if r.get("rid")}


def fetch():
    """each run's trajectory.json, best_step and outputs-only read; a run without a trajectory is listed, never dropped"""
    R = runs24()
    cmd = "; ".join(f"echo; echo 'FT TRJ {r['run_dir']}'; cat {r['run_dir']}/trajectory.json; echo; echo 'FT OUT {r['run_dir']}'; "
                    f"cat runs/ftedge_s24_check/{r['run_dir'].split('/')[1]}_{r['run_dir'].split('/')[2]}_outs.json" for r in R.values())
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--", cmd], capture_output=True, text=True, timeout=300)
    out = {}
    for blk in p.stdout.split("\nFT ")[1:]:
        head, body = blk.split("\n", 1)
        kind, rd = head.split()
        if body.strip().startswith("{"):
            out.setdefault(rd, {})[kind] = json.loads(body.strip())
    json.dump(out, open(os.path.join(DATA, "step24_reads.json"), "w"))
    for (a, s), r in R.items():
        if len(out.get(r["run_dir"], {})) < 2:
            print("MISSING", a, s, r["run_dir"], list(out.get(r["run_dir"], {})))


def rows(steps, outs):
    """{k: row} with the change of the output over the step before k (D) from the outputs-only read"""
    d = {x["step"]: x.get("d_out_rms") for x in outs["steps"]} if outs else {}
    return {x["step"]: dict(x, D=d.get(x["step"])) for x in steps}


def load(new=True):
    """{arm: {seed: {k: row}}}: the controls and, with new, step 24's"""
    c, t = (json.load(open(os.path.join(DATA, f"step22c_{n}.json"))) for n in ("check", "traj"))
    out = {}
    for (a, s), r in latest_conts().items():
        if a in CTL and s in SEEDS:
            out.setdefault(a, {})[s] = rows(t[r["run_dir"]]["traj"]["steps"], c["outputs"][r["run_dir"]])
    if new:
        d = json.load(open(os.path.join(DATA, "step24_reads.json")))
        for (a, s), r in runs24().items():
            x = d.get(r["run_dir"], {})
            if "TRJ" in x and any(q["step"] == T for q in x["TRJ"]["steps"]):
                out.setdefault(a, {})[s] = rows(x["TRJ"]["steps"], x.get("OUT"))
    return out


def E(tr, a, read):
    """per seed, in SEEDS' order"""
    ks = MID if read == "mid" else [T]
    return np.array([gm([tr[a][s][k]["val"]["med_r"] for k in ks]) for s in SEEDS])


def D(tr, a, pairs=PAIRS):
    return gm([tr[a][s][k + 1]["D"] for s in SEEDS for k in pairs])


def ratio(x, y):
    """ratio of geometric means and its band exp(2 se)"""
    lx, ly = np.log(x), np.log(y)
    return float(np.exp(lx.mean() - ly.mean())), float(np.exp(2 * np.sqrt(lx.var(ddof=1) / len(lx) + ly.var(ddof=1) / len(ly))))


def label(q, b, q0):
    """the design's rule 2-5 on the share s, and whether the band moves s past the label's limits"""
    f = lambda s: "overshoots" if s < -0.25 else "closed" if s <= 0.25 else "open" if s >= 0.75 else "part"
    s, ds = np.log(q) / np.log(q0), np.log(b) / np.log(q0)
    return {"s": r3(s), "label": f(s), "resolved": f(s - ds) == f(s + ds) == f(s)}


def read(tr):
    out = {"pairs": {}, "edge": {}, "f64": {}, "missing": sorted(a for c in COLS for a in c if set(tr.get(a, {})) != set(SEEDS))}
    full = lambda *a: all(set(tr.get(x, {})) == set(SEEDS) for x in a)
    for rd in ("mid", "end"):
        for p, (x, y, z, match) in Q.items():
            if not full(x, y):
                out["pairs"].setdefault(p, {})[rd] = {"label": "no label: fewer than 3 seeds"}
                continue
            q, b = ratio(E(tr, x, rd), E(tr, y, rd))
            q0 = ratio(E(tr, z, rd), E(tr, "S", rd))[0]
            r = {"q": r3(q), "b": r3(b), "q0": r3(q0), "D_ratio": r3(D(tr, x) / D(tr, y)), "D_ratio_33000": r3(D(tr, x, (33000,)) / D(tr, y, (33000,)))}
            r["q_over_D_ratio"] = r3(q / r["D_ratio"])
            bad = [k for k in (("D_ratio",) if rd == "mid" else ("D_ratio", "D_ratio_33000")) if not 1 / 1.5 <= r[k] <= 1.5]
            if match and bad:
                r["label"] = "step not matched"
            elif rd == "end" and p in MID_ONLY:
                r["label"] = None
            else:
                r.update(label(q, b, q0))
            out["pairs"].setdefault(p, {})[rd] = r
        if full("LP_down", "SPatS_down"):
            h, b = ratio(E(tr, "LP_down", rd), E(tr, "SPatS_down", rd))
            h0, b0 = ratio(E(tr, "LP", rd), E(tr, "SPatS", rd))
            out["edge"][rd] = {"h": r3(h), "b": r3(b), "control": r3(h0), "control_b": r3(b0),
                               "label": "survives" if h < 1 / b else "reversed" if h > b else "no lead resolved"}
    for a in ("SPatS", "LP", "S"):
        if full(a + "_f64"):
            l = np.log(E(tr, a + "_f64", "end") / E(tr, a, "end"))   # paired by seed
            g, b = float(np.exp(l.mean())), float(np.exp(2 * l.std(ddof=1) / np.sqrt(len(l))))
            out["f64"][a] = {"g": r3(g), "b": r3(b), "label": "rounding costs" if g < 1 / b else "no cost resolved"}
    out["E"] = {a: {rd: r3(gm(E(tr, a, rd))) for rd in ("mid", "end")} for a in tr if full(a)}
    out["D"] = {a: {str(k): r3(D(tr, a, (k,))) for k in PAIRS} for a in tr if full(a)}
    return out


def plot(name, spec):
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s24_{name}", "sharey": False, "legend_spare": True,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left", **spec}
    p = os.path.join(DATA, f"s24_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def arm(a, line):
    lab = NAME[base(a)] + (",\n" + CHANGE[a] if a in CHANGE else "")
    return {"label": lab, "color": LAB[base(a)][1], "marker": LAB[base(a)][2], "ms": 3.5, "line": line, **({"open": True} if a in CHANGE else {})}


def fig_step(tr, name):
    """E against D at the three pairs, before and after the step: one curve if the step sets the error"""
    arms, rec = {}, []
    for a in [x for x in (*CTL, *COLS[0], *COLS[1]) if set(tr.get(x, {})) == set(SEEDS)]:
        arms[a] = arm(a, "")
        for i in (0, 1):
            for k in PAIRS:
                v = [tr[a][s][k + i]["val"]["med_r"] for s in SEEDS]
                rec.append({"panel": i, "arm": a, "x": D(tr, a, (k,)), "y": gm(v), "yerr": [gm(v) - min(v), max(v) - gm(v)]})
    lab = (r"$\mathrm{med}_{\rm val}|\ln r|$ before the step", r"$\mathrm{med}_{\rm val}|\ln r|$ after the step")
    plot(name, {"arms": arms, "records": rec, "ncols": 3, "xscale": "log",
                "panels": [{"label": "", "ylabel": y, "yscale": "log", "xlabel": r"$\mathrm{rms}\,\Delta f$ of one step"} for y in lab]})


def main():
    if "--fetch" in sys.argv:
        return fetch()
    if "--controls" in sys.argv:
        tr = load(new=False)
        print(json.dumps({"D_ratio": {a: [r3(D(tr, a, (k,)) / D(tr, "S", (k,))) for k in PAIRS] for a in CTL},
                          "D_ratio_gm": {a: r3(D(tr, a) / D(tr, "S")) for a in CTL},
                          "E_ratio": {a: {rd: [r3(z) for z in ratio(E(tr, a, rd), E(tr, "S", rd))] for rd in ("mid", "end")} for a in CTL},
                          "E_ratio_per_step": {a: {str(k): r3(gm([tr[a][s][k]["val"]["med_r"] / tr["S"][s][k]["val"]["med_r"] for s in SEEDS])) for k in MID} for a in CTL},
                          "over_error": {a: [r3(gm([tr[a][s][k + 1]["D"] / np.sqrt(tr[a][s][k]["val"]["mse"]) for s in SEEDS])) for k in PAIRS] for a in CTL}}))
        return fig_step(tr, "controls")
    tr = load()
    out = read(tr)
    json.dump(out, open(os.path.join(DATA, "s24_read.json"), "w"), indent=1)
    fig_step(tr, "step")
    print(json.dumps(out))


def self_test():
    """synthetic runs in which E = D exactly: every matched pair closes; and ones in which E ignores the step: they stay open"""
    rng = np.random.default_rng(0)
    d0 = {"S": 1., "SPatS": 7.65, "LP": 4.55, "S_up": 7.65, "SPatS_down": 1., "LP_down": 1., "S_head": 7.65, "SPatS_head": 1., "LP_head": 1.}

    def world(err):
        tr = {}
        for a, d in d0.items():
            for s in SEEDS:
                e = err(a, d) * np.exp(0.02 * rng.normal())
                tr.setdefault(a, {})[s] = {k: {"val": {"med_r": e}, "D": d} for k in (*MID, T)}
        return read(tr)
    st = world(lambda a, d: d)
    assert all(st["pairs"][p]["mid"]["label"] == "closed" and st["pairs"][p]["mid"]["resolved"] for p in Q), st
    assert st["pairs"]["c"]["end"]["label"] is None and st["edge"]["mid"]["label"] != "survives" or abs(np.log(st["edge"]["mid"]["h"])) < 0.05
    no = world(lambda a, d: d0[base(a)])
    assert all(no["pairs"][p][r]["label"] == "open" for p in "abdf" for r in ("mid", "end")), no
    assert no["edge"]["mid"]["label"] == "survives" and st["missing"] == ["LP_f64", "SPatS_f64", "S_f64"]
    d0["S_up"] = 3.
    assert world(lambda a, d: d)["pairs"]["a"]["mid"]["label"] == "step not matched"
    assert label(0.5, 1.05, 10)["label"] == "overshoots" and not label(1.7, 1.3, 10)["resolved"]
    print("ok")


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else main()
