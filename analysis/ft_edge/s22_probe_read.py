"""ft_edge step 22 Part A's outcome (step22_design.txt revisions 4 and 6, the one-step probe): from runs/ftedge_s22_probe/
(job_probe.sh; fetched to data/step22_probe.json), per arm X in SPatS, SP, LP, C and per read k (34000: 5164, 7528,
15996, 23320; 8500: 1291, 1882, 3999, 5830),
  rho1 = gm_seeds df_rms_per_step(X) / gm_seeds df_rms_per_step(S)   (the rms change of the val mean output per optimizer
         step in target units, net over the n = 10 probe steps over n), b its band: exp(2 sqrt(se2(ln X) + se2(ln S))),
         the two standard errors of ln rho1 from the per-seed values (revision 4: measured, no borrowed floor);
  label (revision 6's order): incomplete (a seed of the runs file without a row, or < 2 seeds), check pending / check
         failed (revision 5's check, below), unresolved (a read with b >= sqrt(R) admits A-i and A-ii), A-i rho1 >= R/b
         at all 4 reads, A-ii rho1 <= b at all 4, A-iii otherwise; f = ln rho1 / ln R per read; R = 5.474/0.1459 = 37.5.
  check (revision 6): the probe from Part C's continuations at 24388, 28660, 33000 against their measured k -> k+1 change
         (data/step22c_check.json: {"probe": {<cont run_dir>: probe json}, "measured": {<cont run_dir>: {k: d_out_rms}}});
         S, SPatS, LP, C each within [1/b_c, b_c] at all three pairs, else every label "check failed".
Skipped probe steps are kept and counted (revision 6). Described beside: df_rms_over_r0 (gm) and cos_df_neg_r0 (mean),
with their min-max over seeds.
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


def band(x, s):
    """exp(2 sqrt(se2(ln x) + se2(ln s))): the seeds' two standard errors of ln(gm x / gm s); x, s >= 2 seeds"""
    assert len(x) >= 2 and len(s) >= 2, (len(x), len(s))
    return float(np.exp(2 * np.sqrt(se2(x) + se2(s))))


def outcome(rho, b, check="ok"):
    """revision 6's label from rho1 and its band b at the 4 reads, after the check ("ok", "pending", "failed")"""
    if len(rho) != 4 or any(not np.isfinite(v) for v in list(rho) + list(b)):
        return "incomplete"
    if check != "ok":
        return f"check {check}"
    if any(bb >= np.sqrt(R) for bb in b):
        return "unresolved"
    if all(r >= R / bb for r, bb in zip(rho, b)):
        return "A-i"
    if all(r <= bb for r, bb in zip(rho, b)):
        return "A-ii"
    return "A-iii"


PAIRS = (24388, 28660, 33000)   # source: revision 5 (Part C's adjacent pairs)
CHECK_ARMS = ("S", "SPatS", "LP", "C")


def check(c, conts):
    """revision 6's check: "pending" without data, "ok" when every arm agrees at every pair, else "failed"; conts the
    latest continuation per (arm, seed) from step22c_runs.json; returns (state, rows)"""
    if c is None:
        return "pending", []
    rows, ok = [], True
    for arm in CHECK_ARMS:
        rds = [r["run_dir"] for (a, _), r in sorted(conts.items()) if a == arm]
        for k in PAIRS:
            pr = [x["df_rms_each"][0] for rd in rds for x in c["probe"].get(rd, {}).get("reads", []) if x.get("step") == k and not x.get("missing")]
            me = [c["measured"][rd][str(k)] for rd in rds if str(k) in c["measured"].get(rd, {})]
            if len(pr) != len(rds) or len(me) != len(rds) or len(rds) < 2:
                return "pending", rows
            q, bc = gm(pr) / gm(me), band(pr, me)
            rows.append({"arm": arm, "k": k, "probe_over_measured": r3(q), "band": r3(bc), "agree": 1 / bc <= q <= bc})
            ok &= rows[-1]["agree"]
    return ("ok" if ok else "failed"), rows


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


def runs_of(st, arm):
    return [r for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json")))
            if r["arm"] == arm and r["target"] == "ee_ttbar_nlo"]


def per_seed(d, st, arm):
    """{seed: {step: row}} from the probe jsons, by step<st>_runs.json; a run without a probe json gets {} (incomplete)"""
    by = {v["run_dir"].split("Foundational_Amplitudes/")[-1]: v for v in d.values()}
    return {r["seed"]: {x["step"]: x for x in by.get(r["run_dir"], {}).get("reads", []) if not x.get("missing")}
            for r in runs_of(st, arm)}


def latest_conts():
    """{(arm, seed): the last submitted continuation} (a retry's trial_<idx>_r<n> after the refused attempt)"""
    out = {}
    for r in json.load(open(os.path.join(HERE, "data", "step22c_runs.json"))):
        if r.get("rid"):
            out[(r["arm"], r["seed"])] = r
    return out


def main():
    if "--fetch" in sys.argv:
        fetch()
    d = json.load(open(os.path.join(HERE, "data", "step22_probe.json")))
    cf = os.path.join(HERE, "data", "step22c_check.json")
    state, crows = check(json.load(open(cf)) if os.path.exists(cf) else None, latest_conts())
    from s21_fig import LAB
    out, rec = {"R": r3(R), "check": state, "check_rows": crows}, []
    arms = {}
    for row, (T, ks) in enumerate(READS.items()):
        S = per_seed(d, SRC[T], "S")
        for a in ARMS:
            if a == "SPatS" and T == 8500:
                continue   # step 11's SPatS at 8500 kept no checkpoints
            X = per_seed(d, SRC[T], a)
            rho, b, f, n, skipped, desc = [], [], [], [], [], []
            for k in ks:
                got = [[v[k] for v in grp.values() if k in v] for grp in (X, S)]
                n.append([len(g) for g in got]); skipped.append([sum(x["skipped"] for x in g) for g in got])
                if any(len(g) < len(grp) or len(g) < 2 for g, grp in zip(got, (X, S))):
                    rho.append(float("nan")); b.append(float("nan")); f.append(float("nan")); desc.append(None); continue
                xs, ss = ([x["df_rms_per_step"] for x in g] for g in got)
                rr, bb = gm(xs) / gm(ss), band(xs, ss)
                rho.append(rr); b.append(bb); f.append(np.log(rr) / np.log(R))
                o = [x["df_rms_over_r0"] for x in got[0] if x["df_rms_over_r0"]]; c = [x["cos_df_neg_r0"] for x in got[0] if x["cos_df_neg_r0"] is not None]
                o, c = o or [float("nan")], c or [float("nan")]   # a zero residual or change: none to describe
                desc.append({"df_over_r0_gm": r3(gm(o)), "df_over_r0_min_max": [r3(min(o)), r3(max(o))],
                             "cos_mean": r3(float(np.mean(c))), "cos_min_max": [r3(min(c)), r3(max(c))]})
                rec += [{"panel": row, "arm": a, "x": k / T, "y": rr}, {"panel": row, "arm": a + "b", "x": k / T, "lo": rr / bb, "hi": rr * bb}]
            out[f"{a}|{T}"] = {"rho1": [r3(x) for x in rho], "band": [r3(x) for x in b], "f": [r3(x) for x in f],
                               "n_seeds_X_S": n, "skipped_X_S": skipped, "described_X": desc, "outcome": outcome(rho, b, state)}
            arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "-"}
            arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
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
