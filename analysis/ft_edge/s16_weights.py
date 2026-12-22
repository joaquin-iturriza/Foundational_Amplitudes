"""ft_edge step [9] (f), what the weights do along the run (D631 "what the weights do across the training"): per parameter
group, the relative distance from the start ||theta_k,g - theta_0,g|| / ||theta_0,g|| and the update size since the
previous checkpoint ||theta_k,g - theta_k',g|| / ||theta_k',g|| (trajectory.py dist_rel, step_rel), and the norm of the
optimizer's momentum buffer, for the from-scratch networks (own and parent's standardization), the fine-tune rerun and
three of its changed versions; each the geometric mean over seeds with the lowest-highest seed as a band (D254), from
data/step16r_traj.json.
    python3 analysis/ft_edge/s16_weights.py [17r] [--claims]   -> figs/ft_edge_s1{6,7}_weights.png/.pdf, data/s1{6,7}_weights_spec.json
17r: the same for step 17's runs (data/step17r_traj.json, s17_read's arms and colours).
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s16_read as S  # noqa: E402   arms in step 16's names and colours

ARMS = ("S", "SP", "C", "LP", "SR", "FZ")
if sys.argv[1:2] == ["17r"]:
    import s17_read as S  # noqa: E402,F811
    ARMS = tuple(S.ARMS)
TAG = "s17" if sys.argv[1:2] == ["17r"] else "s16"
GROUPS = (("embedding_frames", "input embedding"), ("block0", "block 0"), ("block4", "block 4"), ("block7", "block 7"),
          ("head", "head"))


def main():
    by = S.runs_by_arm()
    arms = {}
    for a in ARMS:
        lab, c, _ = S.ARMS[a]
        arms[a] = {"label": lab, "color": c, "marker": None}
        arms[a + "_b"] = {"label": None, "color": c, "band": True}
    rec = []

    def add(p, a, k, v):
        v = [x for x in v if x is not None and x > 0]   # a frozen or zero-norm group, or step 0: no value
        if v:
            g = float(np.exp(np.mean(np.log(v))))
            rec.extend([{"panel": p, "arm": a, "x": k, "y": g}, {"panel": p, "arm": a + "_b", "x": k, "lo": min(v), "hi": max(v)}])

    for a in ARMS:
        runs = [x for _, x in by[a] if x.get("steps")]
        steps = sorted({s["step"] for x in runs for s in x["steps"] if s["step"] > 1})
        for k in steps:
            st = [s for x in runs for s in x["steps"] if s["step"] == k]
            for i, (gk, _) in enumerate(GROUPS):
                add(i, a, k, [s["dist_rel"].get(gk) for s in st])
                add(6 + i, a, k, [s["step_rel"].get(gk) for s in st])
            add(5, a, k, [s.get("optimizer_norm", {}).get("momentum_buffer") for s in st])
    D = r"$\|\theta_{k,g}-\theta_{0,g}\|/\|\theta_{0,g}\|$"
    U = r"$\|\theta_{k,g}-\theta_{k',g}\|/\|\theta_{k',g}\|$"
    panels = ([{"label": lab, "ylabel": D, "yscale": "log", "vlines": [850] + ([92] if TAG == "s17" else [])} for _, lab in GROUPS]
              + [{"label": "all groups", "ylabel": r"$\|m_k\|$", "yscale": "log", "vlines": [850] + ([92] if TAG == "s17" else [])}]
              + [{"label": lab, "ylabel": U, "yscale": "log", "vlines": [850] + ([92] if TAG == "s17" else [])} for _, lab in GROUPS])
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_{TAG}_weights", "arms": arms, "records": rec,
            "sharey": False, "ncols": 6, "legend_spare": True, "xscale": "log", "xlabel": "training step $k$",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower right", "panel_loc": "upper left",
            "panels": panels}
    if "--claims" in sys.argv:   # dist.<arm>.<group>.<k>: the plotted geometric means at the read steps
        out = {}
        for r in rec:
            if r["arm"] in ARMS and r["panel"] < 5 and r["x"] in (92, 885, 1882, 8500):
                out.setdefault(r["arm"], {}).setdefault(GROUPS[r["panel"]][0], {})[str(r["x"])] = float("%.3g" % r["y"])
        print(json.dumps({"dist": out}))
        return
    p = os.path.join(HERE, "data", f"{TAG}_weights_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
