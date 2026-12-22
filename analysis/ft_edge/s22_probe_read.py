"""ft_edge step 22 Part A's outcome (step22_design.txt revision 4, the one-step probe): from runs/ftedge_s22_probe/ (job_probe.sh;
fetched to data/step22_probe.json), per arm X in SPatS, SP, LP, C and per read k (34000: 5164, 7528, 15996, 23320;
8500: 1291, 1882, 3999, 5830),
  rho1 = gm_seeds df_rms_per_step(X) / gm_seeds df_rms_per_step(S)   (the rms change of the val mean output per optimizer
         step in target units, net over the n = 10 probe steps over n), b its band: exp(2 sqrt(se2(ln X) + se2(ln S))),
         the two standard errors of ln rho1 from the per-seed values (revision 4: measured, no borrowed floor);
  outcome (fixed in revision 4, checked in this order): A-i rho1 >= R/b at all 4 reads; A-ii rho1 <= b at all 4;
         A-iii otherwise, f = ln rho1 / ln R per read; R = 5.474/0.1459 = 37.5.
A read with skipped > 0 (probe steps that took no update) is flagged and its run left out of that read, stated.
    python3 analysis/ft_edge/s22_probe_read.py [--fetch]   -> data/s22_probe_read.json, figs/ft_edge_s22_probe.{png,pdf}
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
R = 5.474 / 0.1459   # source: step22_design.txt revision 3 (the parent's standardization over the target's own spread)
READS = {34000: (5164, 7528, 15996, 23320), 8500: (1291, 1882, 3999, 5830)}   # source: revision 4
SRC = {34000: "21", 8500: "17r"}
ARMS = ("SPatS", "SP", "LP", "C")
gm = lambda v: float(np.exp(np.mean(np.log(v))))
se2 = lambda v: float(np.var(np.log(v), ddof=1)) / len(v)
r3 = lambda x: float("%.3g" % x)


def outcome(rho, b):
    """revision 4's label from rho1 and its band b at the 4 reads"""
    if all(r >= R / bb for r, bb in zip(rho, b)):
        return "A-i"
    if all(r <= bb for r, bb in zip(rho, b)):
        return "A-ii"
    return "A-iii"


def fetch():
    r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", "cd runs/ftedge_s22_probe && for f in *.json; do echo; echo \"FTPROBE $f\"; cat $f; done"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    d = {}
    for b in r.stdout.split("\nFTPROBE ")[1:]:
        n, body = b.split("\n", 1)
        d[n] = json.loads(body.strip())
    json.dump(d, open(os.path.join(HERE, "data", "step22_probe.json"), "w"), indent=1)
    print(f"{len(d)} probe reads")


def per_seed(d, st, arm):
    """{seed: {step: row}} from the probe jsons, by step<st>_runs.json"""
    by = {v["run_dir"].split("Foundational_Amplitudes/")[-1]: v for v in d.values()}
    return {r["seed"]: {x["step"]: x for x in by[r["run_dir"]]["reads"] if not x.get("missing")}
            for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json")))
            if r["arm"] == arm and r["target"] == "ee_ttbar_nlo" and r["run_dir"] in by}


def main():
    if "--fetch" in sys.argv:
        fetch()
    d = json.load(open(os.path.join(HERE, "data", "step22_probe.json")))
    from s21_fig import LAB
    out, rec, flagged = {"R": r3(R)}, [], []
    arms = {}
    for row, (T, ks) in enumerate(READS.items()):
        S = per_seed(d, SRC[T], "S")
        for a in ARMS:
            if a == "SPatS" and T == 8500:
                continue   # step 11's SPatS at 8500 kept no checkpoints
            X = per_seed(d, SRC[T], a)
            rho, b, f = [], [], []
            for k in ks:
                xs, ss = ([v[k]["df_rms_per_step"] for sd, v in grp.items() if k in v and not v[k]["skipped"]] for grp in (X, S))
                flagged += [{"arm": n, "T": T, "seed": sd, "step": k, "skipped": v[k]["skipped"]}
                            for n, grp in ((a, X), ("S", S)) for sd, v in grp.items() if k in v and v[k]["skipped"]]
                rr, bb = gm(xs) / gm(ss), float(np.exp(2 * np.sqrt(se2(xs) + se2(ss))))
                rho.append(rr); b.append(bb); f.append(np.log(rr) / np.log(R))
                rec += [{"panel": row, "arm": a, "x": k / T, "y": rr}, {"panel": row, "arm": a + "b", "x": k / T, "lo": rr / bb, "hi": rr * bb}]
            out[f"{a}|{T}"] = {"rho1": [r3(x) for x in rho], "band": [r3(x) for x in b], "f": [r3(x) for x in f],
                               "outcome": outcome(rho, b)}
            arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "-"}
            arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
    out["flagged_skipped"] = flagged
    json.dump(out, open(os.path.join(HERE, "data", "s22_probe_read.json"), "w"), indent=1)
    ylab = r"$\rho_1=\mathrm{rms}\,\Delta f_X/\mathrm{rms}\,\Delta f_S$ per step"
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s22_probe", "arms": arms, "records": rec,
            "sharey": True, "ncols": 3, "legend_spare": True, "xscale": "log", "yscale": "log",
            "panels": [{"label": f"$T={T}$", "ylabel": ylab, "xlabel": r"$k/T$, $k$ the probe's starting step",
                        "hlines": [1, R]} for T in READS],
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", "s22_probe_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    print(json.dumps({k: v for k, v in out.items() if "|" in k}, indent=0))


if __name__ == "__main__":
    main()
