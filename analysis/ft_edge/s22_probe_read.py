"""ft_edge step 22 Part A's outcome (step22_design.txt revision 7, which replaces revision 6's labels and check; the
one-step probe of revision 4): from runs/ftedge_s22_probe/ (job_probe.sh; fetched to data/step22_probe.json), per arm X
in SPatS, SP, LP, C and per read k (34000: 5164, 7528, 15996, 23320; 8500: 1291, 1882, 3999, 5830),
  rho1 = gm_seeds s(X) / gm_seeds s(S), s the mean over the n probe steps of df_rms_each (the rms change of the val mean
         output per optimizer step, target units); b = exp(2 sqrt(se2(ln X) + se2(ln S))) from the per-seed values;
  label, in this order: incomplete (a seed without its row, < 2 seeds, a zero change); check pending / failed (the
         check below and each read's fidelity: med_r0 within 1e-3 of the run's stored val med_r at k); unresolved (A-i
         and A-ii both at all 4 reads); A-i rho1 >= R/b at all 4; A-ii rho1 <= b at all 4; A-iii otherwise;
         f = ln rho1 / ln R; R = 5.474/0.1459 = 37.5; reads with b >= sqrt(R) flagged.
  check: the probe (n = 1, with its no-step floor) from Part C's continuations at 24388, 28660, 33000 against their
         measured k -> k+1 change, q = probe / measured per seed, gm(q_X)/gm(q_S) within [1/b_c, b_c] for SPatS, LP, C;
         pairs below resolution excluded (>= 1 resolved per arm); outputs-only cpu_gpu_rel_max <= 1e-3; a failure
         refuses by code path (S: all; SPatS: SPatS, SP; LP or C: LP, C). Data: data/step22c_check.json, run dirs
         relative to the project: {"probe": {rd: probe json}, "outputs": {rd: outputs-only json}, "traj": {rd: {k: med_r}}}.
Described beside: coherence (net over n / mean step), df_rms_over_r0, cos_df_neg_r0, the probe's skipped steps and the
run's own skips within 500 steps of k.
    python3 analysis/ft_edge/s22_probe_read.py [--fetch] [--fetch-check] [--r9 (revision 9: runs/ftedge_s22_probe_r2, the resolution rule; *_r9 outputs)] [--r11 (revision 11's fidelity; *_r11)]   -> data/s22_probe_read.json, figs/ft_edge_s22_probe.{png,pdf}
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
    """revision 7's label from rho1 and its band b at the 4 reads, after the check ("ok", "pending", "failed")"""
    if len(rho) != 4 or any(not np.isfinite(v) for v in list(rho) + list(b)):
        return "incomplete"
    if check != "ok":
        return f"check {check}"
    ai = all(r >= R / bb for r, bb in zip(rho, b))
    aii = all(r <= bb for r, bb in zip(rho, b))
    return "unresolved" if ai and aii else "A-i" if ai else "A-ii" if aii else "A-iii"


PAIRS = (24388, 28660, 33000)   # source: revision 5 (Part C's adjacent pairs)
CHECK_ARMS = ("SPatS", "LP", "C")   # each against S (revision 7)
SCOPE = {"S": ARMS, "SPatS": ("SPatS", "SP"), "LP": ("LP", "C"), "C": ("LP", "C")}   # what a failure refuses (revision 7)
TOL = 1e-3   # source: revision 3's proxy tolerance


def step_size(x):
    """the probe's per-step size: mean over its n steps of df_rms_each (revision 7)"""
    return float(np.mean(x["df_rms_each"]))


R11 = "--r11" in sys.argv   # revision 11: revision 9's data and drop, fidelity from F1'/F3' (data/s22_r11_read.json) per arm
R9 = "--r9" in sys.argv or R11   # revision 9: the rerun with floors (runs/ftedge_s22_probe_r2), its resolution rule; -> *_r9 outputs
SUF = "_r11" if R11 else "_r9" if R9 else ""


def r11_failed():
    """revision 11 (revision 10's scope with F1' and F3' in F1b's and F3's place): the check arms (S, SPatS, LP, C) that
    a failing run refuses: F1' for any of the 51 runs, F3' at a continuation's read, F3 at a check probe read. Refuses
    every label unless the other noise source is found (the deterministic diagnostic on each confirmation run: its 3
    hashed repeats identical)"""
    r = json.load(open(os.path.join(HERE, "data", "s22_r11_read.json")))
    def name(rd):   # job_valcheck.sh's json name: <sweep>_<trial>.json, a continuation's <sweep>_<trial>_read.json
        p = rd.rstrip("/").split("/")
        return f"{p[-3]}_{p[-2]}_read.json" if p[-1] == "read" else f"{p[-2]}_{p[-1]}.json"
    names = {name(v["run_dir"]): v for v in map(json.loads, open(os.path.join(HERE, "data", "valcheck_det_rows.jsonl")))}
    found = r["confirmation"] and all(c["run"] in names and names[c["run"]]["deterministic"]
                                      and names[c["run"]]["hashed_spread_over_tol"] == 0 for c in r["confirmation"])
    assert found, "revision 11: the other noise source is not found on every confirmation run; no label is read"
    arm = lambda a: {"scr": "S", "S": "S", "spats": "SPatS", "SPatS": "SPatS", "sp": "SP", "LP": "LP", "C": "C"}.get(a.split("_")[1])
    bad = {x["arm"] for x in r["f1"] if not x["agree_r11"]} | {x["arm"] for x in r["f3_failed"]} | {x["arm"] for x in r["f3_probe_failed"]}
    # an arm the run name does not tell (s17/s21 "ft": LP or C) refuses as S does, all: the safe side
    return sorted({arm(a) if arm(a) in SCOPE else "S" for a in bad})


def fidelity(x, ref):
    """the probe read's med_r0 against the run's stored val med_r at its step (revision 7; revision 9: the tolerance
    max(1e-3, 2 med_r0_floor), med_r0_floor the repeated read's |median|r0'| / median|r0| - 1|, in med_r0's own unit); None without a reference"""
    tol = max(TOL, 2 * x["med_r0_floor"]) if R9 and x.get("med_r0_floor") is not None else TOL
    return None if ref is None else abs(x["med_r0"] / ref - 1) <= tol


def resolved(g_x, g_s):
    """revision 9: drop reads whose floor_rms exceeds (b_drop - 1) x their per-step size, b_drop the read's band over all
    seeds in one pass before the drop; returns the kept reads, the dropped ones and b_drop"""
    b = band([step_size(x) for x in g_x], [step_size(x) for x in g_s])
    keep = lambda x: x.get("floor_rms") is None or x["floor_rms"] <= (b - 1) * step_size(x)
    return [x for x in g_x if keep(x)], [x for x in g_s if keep(x)], [x for x in g_x + g_s if not keep(x)], b


def check(c, conts, r11=False):
    """revision 7's check, from data/step22c_check.json {"probe": {rd: probe json}, "outputs": {rd: outputs-only json},
    "traj": {rd: {k: val med_r}}}; conts the latest continuation per (arm, seed). Returns ({arm: "ok" | "failed" |
    "pending"}, rows): S's state and each X's against S."""
    arms = ("S",) + CHECK_ARMS
    if c is None:
        return {a: "pending" for a in arms}, []
    st, rows, q = {}, [], {}
    for arm in arms:
        rds = [r["run_dir"] for (a, _), r in sorted(conts.items()) if a == arm]
        q[arm], bad = {}, False
        for rd in rds:
            o = c["outputs"].get(rd)
            if o is None or rd not in c["probe"]:
                st[arm] = "pending"; break
            if not r11:   # revision 11: F3' (s22_r11_read.py) in place of the 1e-3 tests
                bad |= o.get("cpu_gpu_rel_max") is None or o["cpu_gpu_rel_max"] > TOL
            meas = {r["step"]: r.get("d_out_rms") for r in o["steps"]}
            for x in c["probe"][rd]["reads"]:
                k = x.get("step")
                if k not in PAIRS or x.get("missing"):
                    continue
                if not r11:   # revision 11: F3 for these reads (s22_r11_read.py f3_probe)
                    bad |= fidelity(x, c.get("traj", {}).get(rd, {}).get(str(k))) is not True
                p, m = step_size(x), meas.get(k + 1)
                if not p or not m:
                    rows.append({"arm": arm, "run_dir": rd, "k": k, "zero_change": True}); continue
                if x.get("floor_rms") is None:   # a probe older than a23539ac5: no floor, no resolution test
                    st[arm] = "pending"
                q[arm].setdefault(k, []).append((p / m, x.get("floor_rms") or 0.0, m))
        else:
            if st.get(arm) != "pending":
                st[arm] = "failed" if bad or len(rds) < 2 else "ok"
    for arm in CHECK_ARMS:
        if st.get(arm) == "pending" or st.get("S") == "pending":
            st[arm] = "pending"; continue
        resolved = 0
        for k in PAIRS:
            qx, qs = q[arm].get(k, []), q["S"].get(k, [])
            if len(qx) < 2 or len(qs) < 2:
                continue
            bc = band([v[0] for v in qx], [v[0] for v in qs])
            low = any(fl > (bc - 1) * m for _, fl, m in qx + qs)
            ratio = gm([v[0] for v in qx]) / gm([v[0] for v in qs])
            ok = 1 / bc <= ratio <= bc
            rows.append({"arm": arm, "k": k, "q_over_qS": r3(ratio), "band": r3(bc), "q_S": r3(gm([v[0] for v in qs])),
                         "below_resolution": low, "agree": None if low else ok})
            if not low:
                resolved += 1
                if not ok:
                    st[arm] = "failed"
        if resolved == 0:
            st[arm] = "failed"
    return st, rows


def refused(st):
    """{arm: "ok" | "pending" | "failed"} for the four labelled arms, by revision 7's scope"""
    out = {a: "ok" for a in ARMS}
    for src, s in st.items():
        for a in SCOPE[src]:
            if s == "failed" or (s == "pending" and out[a] == "ok"):
                out[a] = s
    return out


def fetch():
    r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", f"cd runs/ftedge_s22_probe{'_r2' if R9 else ''} && for f in *.json; do echo; echo \"FTPROBE $f\"; cat $f; done"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    d = {}
    for b in r.stdout.split("\nFTPROBE ")[1:]:
        n, body = b.split("\n", 1)
        d[n] = json.loads(body.strip())
    json.dump(d, open(os.path.join(HERE, "data", f"step22_probe{'_r2' if R9 else ''}.json"), "w"), indent=1)
    print(f"{len(d)} probe reads")


def fetch_check():
    """data/step22c_check.json from CC: runs/ftedge_s22_check/ (job_check.sh) and each latest continuation's
    trajectory.json (its stored val med_r per kept step); keys are run dirs relative to the project"""
    conts = [r["run_dir"] for r in latest_conts().values()]
    cmd = ("cd runs/ftedge_s22_check && for f in *.json; do echo; echo \"FTCHK $f\"; cat $f; done; cd ../..; for d in "
           + " ".join(conts) + "; do echo; echo \"FTTRJ $d\"; cat $d/trajectory.json; done")
    r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", cmd], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    c = {"probe": {}, "outputs": {}, "traj": {}}
    for blk in r.stdout.split("\nFT")[1:]:
        head, body = blk.split("\n", 1)
        kind, name = head.split(" ", 1)
        v = json.loads(body.strip())
        if kind == "TRJ":
            c["traj"][name] = {str(x["step"]): x["val"]["med_r"] for x in v["steps"] if "val" in x}
        elif kind == "CHK":
            rd = v["run_dir"].split("Foundational_Amplitudes/")[-1]
            rd = rd[:-len("/read")] if rd.endswith("/read") else rd
            c["probe" if name.endswith("_probe.json") else "outputs"][rd] = v
    json.dump(c, open(os.path.join(HERE, "data", "step22c_check.json"), "w"), indent=1)
    print(f"check: {len(c['probe'])} probe, {len(c['outputs'])} outputs, {len(c['traj'])} trajectories of {len(conts)}")


def runs_of(st, arm):
    return [r for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json")))
            if r["arm"] == arm and r["target"] == "ee_ttbar_nlo"]


def per_seed(d, st, arm):
    """{seed: {step: row}} from the probe jsons, by step<st>_runs.json; a run without a probe json gets {} (incomplete)"""
    by = {v["run_dir"].split("Foundational_Amplitudes/")[-1]: v for v in d.values()}
    return {r["seed"]: {x["step"]: dict(x, run_dir=r["run_dir"]) for x in by.get(r["run_dir"], {}).get("reads", []) if not x.get("missing")}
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
    if "--fetch-check" in sys.argv:
        fetch_check()
    d = json.load(open(os.path.join(HERE, "data", f"step22_probe{'_r2' if R9 else ''}.json")))
    cf = os.path.join(HERE, "data", "step22c_check.json")
    cst, crows = check(json.load(open(cf)) if os.path.exists(cf) else None, latest_conts(), r11=R11)
    if R11:   # revision 10's scope: an arm F1'/F3'/F3 fails for is "failed" in the check state, then refused() as revision 7
        for a in r11_failed():
            cst[a] = "failed"
    state = refused(cst)
    traj = {T: json.load(open(os.path.join(HERE, "data", f"step{SRC[T]}_traj.json"))) for T in READS}
    from s22b_traj_fig import LAB   # one name per network in every step-22 figure
    out, rec = {"R": r3(R), "check": cst, "check_rows": crows, "fidelity_failed": []}, []
    arms = {}
    for row, (T, ks) in enumerate(READS.items()):
        S = per_seed(d, SRC[T], "S")
        for a in ARMS:
            if a == "SPatS" and T == 8500:
                continue   # step 11's SPatS at 8500 kept no checkpoints
            X = per_seed(d, SRC[T], a)
            rho, b, f, n, skipped, desc, fid_bad = [], [], [], [], [], [], set()
            for k in ks:
                got = [[v[k] for v in grp.values() if k in v] for grp in (X, S)]
                n.append([len(g) for g in got]); skipped.append([sum(x["skipped"] for x in g) for g in got])
                if any(len(g) < len(grp) or len(g) < 2 for g, grp in zip(got, (X, S))):
                    rho.append(float("nan")); b.append(float("nan")); f.append(float("nan")); desc.append(None); continue
                dropped = set()
                if R9:   # revision 9: resolution first; a read below it is listed, not used, and not fidelity-tested
                    gx, gs, drop, b_drop = resolved(*got)
                    for x, grp_arm in [(x, a) for x in drop if x in got[0]] + [(x, "S") for x in drop if x in got[1]]:
                        dropped.add(id(x))
                        row_ = {"arm": grp_arm, "T": T, "k": k, "run_dir": x["run_dir"], "floor_rms": x["floor_rms"],
                                "step": step_size(x), "b_drop": r3(b_drop), "against": a}   # S's drop once per comparison: b_drop is that pair's band
                        if row_ not in out.setdefault("below_resolution", []):
                            out["below_resolution"].append(row_)
                for g, grp_arm in zip(got, (a, "S")):
                    for x in g:
                        if id(x) in dropped:
                            continue
                        ref = {r["step"]: r["val"]["med_r"] for r in traj[T].get(x["run_dir"], {}).get("steps", []) if "val" in r}.get(k)
                        if not R11 and fidelity(x, ref) is not True:   # revision 11: fidelity per arm, r11_state
                            out["fidelity_failed"].append({"arm": grp_arm, "T": T, "k": k, "run_dir": x["run_dir"], "med_r0": x["med_r0"], "stored": ref})
                            fid_bad.add(grp_arm)
                if R9:
                    if len(gx) < 2 or len(gs) < 2:   # too few resolved seeds: no read (listed above)
                        rho.append(float("nan")); b.append(float("nan")); f.append(float("nan")); desc.append(None); continue
                    got = [gx, gs]
                xs, ss = ([step_size(x) for x in g] for g in got)
                if min(xs + ss) <= 0:   # a zero per-step change: listed apart, no log (revision 7)
                    rho.append(float("nan")); b.append(float("nan")); f.append(float("nan")); desc.append(None); continue
                rr, bb = gm(xs) / gm(ss), band(xs, ss)
                rho.append(rr); b.append(bb); f.append(np.log(rr) / np.log(R))
                coh = [x["df_rms_per_step"] / step_size(x) for x in got[0]]
                o = [x["df_rms_over_r0"] for x in got[0] if x["df_rms_over_r0"]]; c = [x["cos_df_neg_r0"] for x in got[0] if x["cos_df_neg_r0"] is not None]
                o, c = o or [float("nan")], c or [float("nan")]   # a zero residual or change: none to describe
                desc.append({"df_over_r0_gm": r3(gm(o)), "df_over_r0_min_max": [r3(min(o)), r3(max(o))],
                             "cos_mean": r3(float(np.mean(c))), "cos_min_max": [r3(min(c)), r3(max(c))],
                             "coherence_gm": r3(gm(coh)), "run_skips_500": [x.get("run_skips_500") for x in got[0]]})
                rec += [{"panel": row, "arm": a, "x": k / T, "y": rr}, {"panel": row, "arm": a + "b", "x": k / T, "lo": rr / bb, "hi": rr * bb}]
            out[f"{a}|{T}"] = {"rho1": [r3(x) for x in rho], "band": [r3(x) for x in b], "f": [r3(x) for x in f],
                               "n_seeds_X_S": n, "skipped_X_S": skipped, "described_X": desc,
                               "wide_reads": [bool(x >= np.sqrt(R)) for x in b],
                               "outcome": outcome(rho, b, "failed" if fid_bad & {a, "S"} else state[a])}
            arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "-"}
            arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
    if any(x["arm"] == "S" for x in out["fidelity_failed"]):   # S is every label's reference (revision 7: S refuses all)
        for v in out.values():
            if isinstance(v, dict) and "outcome" in v and v["outcome"] != "incomplete":
                v["outcome"] = "check failed"
    json.dump(out, open(os.path.join(HERE, "data", f"s22_probe_read{SUF}.json"), "w"), indent=1)
    ylab = r"$\mathrm{rms}\,\Delta f\,/\,\mathrm{rms}\,\Delta f_{\rm scratch,\ own\ \mu,\sigma}$"
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s22_probe{SUF}", "arms": arms, "records": rec,
            "sharey": False, "ncols": 3, "legend_spare": True, "xscale": "log", "yscale": "log",
            "panels": [{"label": f"$T={T}$", "ylabel": ylab, "xlabel": r"$k/T$, $k$ the step before the update",
                        "hlines": [1, R], "ylim": [0.45, 100], "yticks": [1, 3, 10, 30],
                        "xticks": sorted({x["x"] for x in rec if x["panel"] == i}),
                        "xticklabels": [f"{x:.2f}" for x in sorted({x["x"] for x in rec if x["panel"] == i})]} for i, T in enumerate(READS)],
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", f"s22_probe_spec{SUF}.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    print(json.dumps({k: v for k, v in out.items() if "|" in k}, indent=0))
    if "--claims" in sys.argv:   # the last {...} line, read by tools/verify_claims.py
        rd = {k.replace("|", "_"): v for k, v in out.items() if "|" in k}
        coh = [d["coherence_gm"] for v in list(rd.values()) for d in v["described_X"] if d]
        rho = [r for v in rd.values() for r in v["rho1"]]
        if R11:   # the largest factor between revision 7's reads and these
            r7 = json.load(open(os.path.join(HERE, "data", "s22_probe_read.json")))
            rd["r7_over_r11_max"] = r3(max(max(x / y, y / x) for k in out if "|" in k for x, y in zip(r7[k]["rho1"], out[k]["rho1"])))
        print(json.dumps({**rd, "all": {"rho1_min": min(rho), "rho1_max": max(rho), "coherence_min": min(coh), "coherence_max": max(coh)}}))


if __name__ == "__main__":
    main()
