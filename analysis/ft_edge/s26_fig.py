"""ft_edge step 26's figures (step26_design.txt, "Figures"), from s26_read.py's reads; written before the full pool, start and momentum reads.
  angle     |ln r| at k = T over the pool events in neither the seed's draw nor the 25 added, one panel per network and sign of cos theta_t, trained on the seed's own
            draw and on the draw with the 25 events that span the pool's range (binned geometric means). Against 1 - |cos| on a log axis, not cos as the design has it:
            the 25 events and the errors sit within 0.01 of the ends
  sets      g = the geometric mean of |ln r| on the design's sets O_ang, O_end and mid along k/T, every network trained on its own draw
  start     B: t_k, the mean over the blocks of CKA with the parent, fine-tune and scratch at each setting, with d(k), the share of the start the weight decay leaves
  momentum  C: |buf|, s and R over the 100 optimizer steps, from 23320 and 34000 as scheduled and from 23320 with the weights held still
Every figure asserts the design's seeds per network, less the runs in s26_read.LOST.
    python3 analysis/ft_edge/s26_fig.py [angle|sets|start|momentum]...   -> figs/ft_edge_s26_<name>.{png,pdf}, data/s26_<name>_spec.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s26_edge as E  # noqa: E402
import s26_read as R  # noqa: E402
from s22b_traj_fig import add  # noqa: E402

PARENT = r"parent's $\mu$, $\sigma$"
LAB = {"S": (r"scratch, target's own $\mu$, $\sigma$", "blue", "o"), "SPatS": ("scratch, " + PARENT, "green", "D"), "LP": ("fine-tuned, fitted head", "sky", "v"),
       "C": ("fine-tuned, its head", "#4d4d4d", "P")}
MIX = {"SPatS": ("scratch, the seed's own events", "green", "D"), "SPatS_fill": ("scratch, 25 events replaced", "orange", "^"), "LP": ("fine-tuned, the seed's own events", "sky", "v"), "LP_fill": ("fine-tuned, 25 events replaced", "vermillion", "s")}
BINS = np.r_[0, np.geomspace(1e-4, 1, 13)]   # source: display only, no number is read from it


SIX, FEW = range(42, 48), range(42, 45)   # source: the design; the fine-tune beside its filled runs is read on their seeds
WANT = {"angle": {"SPatS": SIX, "SPatS_fill": SIX, "LP": FEW, "LP_fill": FEW}, "sets": {"S": SIX, "SPatS": SIX, "LP": SIX, "C": FEW},
        "start": {"LP": FEW, "SPatS": SIX, "LPs": FEW, "SPs": SIX}, "momentum": {a: FEW for a in ("S", "SPatS", "LP", "SPs", "LPs")}}


def seeds(fig, a):
    return [s for s in WANT[fig][a] if (a, s) not in R.LOST]


def arms(lab):
    return {k: v for a, (l, c, m) in lab.items() for k, v in ((a, {"label": l, "color": c, "marker": m, "ms": 3.5, "line": "-"}), (a + "b", {"label": None, "color": c, "band": True}))}


def plot(name, **spec):
    p = os.path.join(R.DATA, f"s26_{name}_spec.json")
    json.dump({"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s26_{name}", "sharey": False, "legend_spare": True, "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left", **spec}, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def angle():
    c = np.load(E.NPZ)["c"].astype(float)
    hull = np.array(json.load(open(os.path.join(R.DATA, "s26_hull_rows.json"))))
    y = 1 - np.abs(c); rec, val = [], {}
    for a, s in [(a, s) for a in MIX for s in seeds("angle", a)]:
        rd = R.runs()[a, s]
        z = np.load(os.path.join(R.OUT, R.name(rd) + "_pool.npz")); r = np.abs(z["lnr"][list(z["steps"]).index(R.T)].astype(float)) + 1e-12
        new = np.ones(E.N_POOL, bool); new[E.draw(s)] = new[hull] = False
        for p, side in enumerate((c < 0, c > 0), 2 * a.startswith("LP")):
            for i, (lo, hi) in enumerate(zip(BINS, BINS[1:])):
                m = new & side & (y >= lo) & (y < hi)
                if m.sum() >= 3:   # an emptier bin is one event's error
                    val.setdefault((p, a, i), []).append((float(np.exp(np.log(y[m]).mean())), float(np.exp(np.log(r[m]).mean()))))
    for (p, a, i), v in val.items():
        add(rec, p, a, R.gm([x for x, _ in v]), [q for _, q in v])
    plot("angle", arms=arms(MIX), records=rec, ncols=3, xscale="log", panels=[{"label": l, "ylabel": r"$|\ln r|$, geometric mean", "yscale": "log", "loc": "lower left", "xlabel": r"$1-|\cos\theta_t|$"} for n in ("scratch", "fine-tuned") for l in (n + r", $\cos\theta_t<0$", n + r", $\cos\theta_t>0$")])


def sets():
    v, _ = R.pool_values(); rec = []
    q = (("O_ang", r"outside, $|\cos\theta_t|>0.99$"), ("O_end", r"outside, ends of $\sqrt{s}$"), ("mid", r"inside, $|\cos\theta_t|<0.5$"))
    for p, (m, _) in enumerate(q):
        for a in LAB:
            assert set(seeds("sets", a)) <= set(v[a]), (a, sorted(v[a]))
            for k in sorted({k for d in v[a].values() for k in d if k}):
                add(rec, p, a, k / R.T, [d[k][m] for d in v[a].values() if k in d])
    plot("sets", arms=arms(LAB), records=rec, ncols=4, xscale="log", panels=[{"label": "", "ylabel": "$g$, " + l, "yscale": "log", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for _, l in q])


def start():
    b = R.part_b(); rec = []
    lab = {"ft": ("fine-tuned, fitted head", "sky", "v"), "sc": ("from scratch, " + PARENT, "green", "D")}
    for p, pair in enumerate((("LP", "SPatS"), ("LPs", "SPs"))):
        for z, a in zip(("ft", "sc"), pair):
            for k, x in sorted(b["t"][a].items()):
                if k:   # the arithmetic mean over seeds, the quantity the rule tests
                    assert sorted(x) == seeds("start", a) or k != R.K_B, (a, k, sorted(x))
                    q = list(x.values())
                    rec += [{"panel": p, "arm": z, "x": k / R.T, "y": float(np.mean(q))}, {"panel": p, "arm": z + "b", "x": k / R.T, "lo": min(q), "hi": max(q)}]
        for k, x in sorted(b["d"][pair[0]].items()):
            if k:
                rec.append({"panel": p, "arm": "d", "x": k / R.T, "y": float(np.mean(list(x.values())))})
    plot("start", arms={**arms(lab), "d": {"label": "share of the start left by the weight decay", "color": "grey", "line": "--", "marker": ""}}, records=rec, ncols=3, xscale="log", panels=[
        {"label": l, "ylabel": "CKA with the parent, mean over blocks", "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1]} for l in (r"batch 385, lr $1.8\times10^{-3}$", r"batch 710, lr $2.9\times10^{-2}$")])


def momentum():
    c = {(23320, "schedule"): ("from $k/T=0.686$, as scheduled", "blue", "o"), (R.T, "schedule"): ("from the last step, as scheduled", "vermillion", "s"), (23320, "still"): ("from $k/T=0.686$, weights held still", "orange", "^")}
    nets = {"LP": LAB["LP"][0], "SPatS": LAB["SPatS"][0], "S": LAB["S"][0], "LPs": LAB["LP"][0] + ", batch 710", "SPs": LAB["SPatS"][0] + ", batch 710"}
    rec, y = [], ("$|m|$, Muon's momentum", "$s$, clipped gradient on Muon's matrices", "$R$")
    for j, a in enumerate(nets):
        got = {}
        for s in seeds("momentum", a):
            q = json.load(open(os.path.join(R.OUT, R.name(R.runs()[a, s]) + "_momentum.json")))
            for r in q["reads"]:
                if not r.get("missing"):
                    b, g = np.array(r["buffer"]), np.array(r["grad_muon"])
                    assert len(b) == len(g) + 1   # buffer[n]: after n steps; grad_muon[n]: of step n + 1
                    rms = np.sqrt(np.convolve(g ** 2, np.ones(20) / 20, "valid"))   # s over the buffer's memory, 1 / (1 - 0.95) = 20 steps; the label's R uses the last 60
                    for i, (x, v) in enumerate(((range(len(b)), b), (range(1, len(b)), g), (range(20, len(b)), b[20:] * (1 - q["momentum"] ** 2) ** 0.5 / rms))):
                        got.setdefault((i, f"{r['step']}{r['mode']}"), []).append(dict(zip(x, v)))
        for (i, c_), v in got.items():
            assert len(v) == len(seeds("momentum", a)), (a, c_, len(v))
            for n in range(0, 101, 10):   # every tenth step, display only
                if n in v[0]:
                    add(rec, 5 * i + j, c_, n, [x[n] for x in v])
    plot("momentum", arms=arms({f"{k}{m}": l for (k, m), l in c.items()}), records=rec, ncols=5, panels=[
        {"label": l if not i else "", "ylabel": q if l == nets["LP"] else "", "yscale": "log", "xlabel": "$n$, steps after the checkpoint" if i == 2 else ""} for i, q in enumerate(y) for l in nets.values()])


if __name__ == "__main__":
    for n in sys.argv[1:] or ("angle", "sets", "start", "momentum"):
        globals()[n]()
