"""Plan ft_edge step 2, the readout (design passed @430d2a404): the five arms at D_train = 3162, three seeds each.

Arms (submit_step2.py): S from scratch at its search best; F fine-tuned at its search best; NatS the fine-tune path from
a fresh muP init at S's HPs; FatS the fine-tune path from the parent's weights at S's HPs; SatF scratch at F's HPs.
  arms     per arm, test median |ln(pred/true)| at the best checkpoint (readout.load('s2'), the sigma stage's
           preds_test.npz), all events and step 1's four regions, MSE(ln) beside it; the geometric 3-seed mean, the
           seed spread max/min; each design pair A/B against s = the larger of the two arms' spreads
  edge     G = S / F (3-seed geometric means) against readout.band(3162)
  blown    every run that did not end: where it blew up (its log's 'Training diverged ... at step N'), listed apart
  traj     per run along the 24 checkpoints (data/step2_traj.json, readout.py traj): val median |ln|, train, refit head,
           CKA, distance from the start and update size per group, optimizer norms, lr; k_x = the first checkpoint
           where an arm's val median |ln| is above S's 3-seed maximum and stays above for the next two (design)
    python3 analysis/ft_edge/step2_read.py [--figs]   -> data/step2_read.json, figs/ft_edge_s2_*
"""
import json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import readout as R  # noqa: E402

ARMS = ("S", "F", "NatS", "FatS", "SatF")
# the design's control field: each pair isolates one change (A against B)
PAIRS = (("NatS", "S", "the fine-tune path"), ("FatS", "NatS", "the parent's weights"),
         ("F", "FatS", "the fine-tune's HPs given the parent"), ("SatF", "S", "the fine-tune's HPs given scratch's init"),
         ("F", "SatF", "the init and path at F's HPs"), ("FatS", "S", "path and weights together at S's HPs"),
         # step 8: the path's target standardization alone, then the rest of the path
         ("SP", "S", "the parent's target standardization alone"), ("NatS", "SP", "the rest of the fine-tune path"),
         # step 9 (step9_design.sh control): one input part each against SP, then what is left of the path against all four
         ("SP+tok", "SP", "the parent's tokenizer"), ("SP+mom", "SP", "the parent's momentum scale"),
         ("SP+mass", "SP", "the parent's mass-column statistics"), ("SP+osh", "SP", "the fine-tune path's off-shellness statistics"),
         ("SP+all", "SP", "the four input parts together"), ("NatS", "SP+all", "the head map and the init through the loaded parent"))
import cells  # noqa: E402
# FTEDGE_STEP=6: step 6's read (steps 8 and 9 included), =10: step 10's (same design rules, their own files)
SET = {"6": "s6", "10": "s10", "11": "s11", "13r": "s13r", "14r": "s14r", "15r": "s15r", "16r": "s16r", "17r": "s17r", "18r": "s18r", "21": "s21"}.get(R.STEP, "s2")   # 11: step 6's arms at the step-7 picks;
#   13r: step 13's SP reruns at trial 1099 beside step 11's S; 14r: step 14's width picks beside 13r's S and SP
# step 14 (design 2026-12-15): each own-mean width against S, and the mean shift M = SP / the parent's width at own mean
PAIRS = PAIRS + tuple((w, "S", f"the target's width {w}") for w in ("sd0p3611", "sd0p8938", "sd2p212", "sd5p474")) + (
    ("SP", "sd5p474", "the parent's mean shift at the parent's width"),)
# step 15 (design 2026-12-21): the fine-tune at trial 655's HPs (batch and lr together) against F (trial 1877), SP and S
PAIRS = PAIRS + (("F655", "F", "trial 655's HPs against trial 1877's, given the parent"),
                 ("F655", "SP", "the fine-tune at trial 655's HPs against scratch at the parent's standardization"),
                 ("F655", "S", "the fine-tune at trial 655's HPs against scratch"))
# step 16 (design 2026-12-21, step16_design.txt): the control C against step 11's FatS, each arm against C, SP and S
PAIRS = PAIRS + (("C", "FatS", "the launch path at the step-16 commit on CC against step 11's on Jean Zay"),) + tuple(
    p for a, w in (("LP", "the mu head fitted on the frozen parent"), ("HR", "the head zeroed"),
                   ("SR", "the sigma row reset"), ("FZ", "blocks 0-7 frozen"))
    for p in ((a, "C", w), (a, "SP", w + ", against scratch at the parent's standardization"),
              (a, "S", w + ", against scratch")))
# step 18 (step18_design.txt): the mean trained on its MSE (training.heterosc_mu_only, sigma fitted after) against the NLL
PAIRS = PAIRS + (("LPmu", "LP", "the fitted-head fine-tune's mean on the MSE against the NLL"),
                 ("LPmu", "Smu", "the fitted-head fine-tune against scratch, both on the MSE"),
                 ("LPmu", "SPmu", "the fitted-head fine-tune against scratch at the parent's standardization, both on the MSE"),
                 ("Cmu", "C", "the parent's-head fine-tune's mean on the MSE against the NLL"),
                 ("Cmu", "LPmu", "the parent's head against the fitted head, both on the MSE"),
                 ("Cmu", "Smu", "the parent's-head fine-tune against scratch, both on the MSE"),
                 ("Smu", "S", "scratch at the target's standardization, the MSE against the NLL"),
                 ("SPmu", "SP", "scratch at the parent's standardization, the MSE against the NLL"))
# step 21 (step21_design.txt): at 34000 steps; the cross-horizon ratios are s21_read.py's
PAIRS = PAIRS + (("SPatS", "S", "the parent's standardization alone at S's HPs"),
                 ("C", "SP", "the parent's-head fine-tune against scratch at the parent's standardization"),
                 ("C", "S", "the parent's-head fine-tune against scratch")) + tuple(
    (a, "SPatS", "against scratch at the parent's standardization and the same HPs") for a in ("LP", "C"))
RUNS = cells.latest(f"step{R.STEP}_runs.json", dedup=SET != "s2")
# every submission: a resubmission replaces a run refused at start, but one that blew up stays listed apart beside its
# repeat, never replaced by it (step 9's SP+osh seed 44, FA-jeanzay-529b15ea at step 4340, 2026-12-15)
ALL = cells.latest(f"step{R.STEP}_runs.json", dedup=False)
# the input keys step 9's SP+all must share with N@S trial_9723 before NatS/SP+all is read (step9_design.sh check)
INPUT_KEYS = ("mom_div", "mom_mean", "mom_std", "dimless_mass_stats", "offshell_stats", "diagram_skip_loop_lines")
NATS_REF = "runs/ftedge_s6_ft_ee_ttbar_nlo/trial_9723"
g = lambda x: float(np.exp(np.mean(np.log(x))))


def warm_frac(target, arm="F"):
    """an arm's warmup fraction (F's by default): its HP set's, else its sweep config's fixed value (step 10's runs
    carry batch and lr only)"""
    import yaml
    r = next(r for r in RUNS if r["target"] == target and r["arm"] == arm)
    k = "training.cosanneal_warmup_frac"
    return r["hp"][k] if k in r["hp"] else yaml.safe_load(open(os.path.join(ROOT, "sweep", f"sweep_config_{r['sweep']}.yaml")))["fixed_params"][k]


def inputs_equal():
    """step 9's read-time check: SP+all's data_stats.json equals N@S trial_9723's on every input key and their
    particle_tokenizer.json are byte-equal (read on CC, where both run dirs are after the copy). {equal, diff, runs};
    None when no SP+all run exists"""
    sa = sorted((r for r in RUNS if r["arm"] == "SP+all"), key=lambda r: r["seed"])
    if not sa:
        return None
    from analysis.common.readers import site_python
    script = ("import hashlib, json, os, sys\nout = {}\nfor d in sys.argv[1:]:\n"
              "    f, t = os.path.join(d, 'data_stats.json'), os.path.join(d, 'particle_tokenizer.json')\n"
              "    out[d] = {'stats': json.load(open(f)) if os.path.exists(f) else None,\n"
              "              'tok_md5': hashlib.md5(open(t, 'rb').read()).hexdigest() if os.path.exists(t) else None}\n"
              "print('FTINPEQ ' + json.dumps(out))\n")
    d = site_python(script, [sa[0]["run_dir"], NATS_REF], "FTINPEQ")
    return compare_inputs(d[sa[0]["run_dir"]], d[NATS_REF]) | {"runs": [sa[0]["run_dir"], NATS_REF]}


def compare_inputs(a, b):
    """{equal, diff}: the input keys (and the tokenizer's md5) on which two runs' records differ or are missing"""
    diff = [k for k in INPUT_KEYS if a["stats"] is None or b["stats"] is None or k not in a["stats"]
            or a["stats"].get(k) != b["stats"].get(k)]
    if a["tok_md5"] is None or a["tok_md5"] != b["tok_md5"]:
        diff.append("particle_tokenizer.json")
    return {"equal": not diff, "diff": diff}
sp = lambda x: float(max(x) / min(x)) if len(x) > 1 else 1.0


def blowups():
    """{rid: step} of every step-2 run whose log says it diverged (base_experiment's divergence abort)"""
    out = {}
    for r in ALL:
        if not r.get("rid"):
            continue
        st = subprocess.run(["site", "runs", "--id", r["rid"]], capture_output=True, text=True).stdout
        if "FAILED" not in st:
            continue
        log = subprocess.run(["site", "logs", r["rid"], "-n", "100000"], capture_output=True, text=True).stdout
        m = re.search(r"Training diverged: .* at step (\d+)", log)
        if m or r in RUNS:   # a replaced run only when it blew up (the others were refused at start)
            out[r["rid"]] = int(m.group(1)) if m else None
    return out


def arms(target, inp=None):
    meta, runs = R.load(SET)
    cells = {t: R.regions(v["lnt"], v["r"], v.get("ymin")) for t, v in runs.items() if f"|{target}|" in t}
    by = {}
    for t, v in cells.items():
        by.setdefault(t.split("|")[3].split("_t")[0], []).append((t, v))
    out = {"per_run": {t: {k: x["med_r"] for k, x in v.items()} | {"mse": v["all"]["mse"]} for t, v in cells.items()},
           "missing": {t: m["missing"] for t, m in meta.items() if m["missing"] and f"|{target}|" in t}, "arm": {}}
    regs = ("all",) + tuple(R.REG)
    for a, rows in by.items():
        out["arm"][a] = {reg: {"gmean": g([v[reg]["med_r"] for _, v in rows if reg in v]),
                               "spread": sp([v[reg]["med_r"] for _, v in rows if reg in v])} for reg in regs}
        out["arm"][a]["mse_gmean"] = g([v["all"]["mse"] for _, v in rows])
        out["arm"][a]["n_seeds"] = len(rows)
    out["pairs"] = {}
    for A, B, what in PAIRS:
        if A in out["arm"] and B in out["arm"]:
            if (A, B) == ("NatS", "SP+all") and not (inp or {}).get("equal"):
                out["pairs"][f"{A}/{B}"] = {"what": what, "not_read": f"input-equality check: {inp}"}
                continue   # the design: not read until SP+all's inputs equal N@S's
            row = {"what": what}
            for reg in regs:
                q = out["arm"][A][reg]["gmean"] / out["arm"][B][reg]["gmean"]
                s = max(out["arm"][A][reg]["spread"], out["arm"][B][reg]["spread"])
                row[reg] = {"ratio": q, "s": s, "class": R.pair_class(q, s)}
            row["mse_ratio"] = out["arm"][A]["mse_gmean"] / out["arm"][B]["mse_gmean"]
            out["pairs"][f"{A}/{B}"] = row
    if "F" in out["arm"] and "S" in out["arm"]:
        G = out["arm"]["S"]["all"]["gmean"] / out["arm"]["F"]["all"]["gmean"]
        out["edge"] = {"G": G, "band": R.band(3162), "class": R.cls(G, R.band(3162))}
    return out


def traj(target):
    """per arm: {step: [val med_r per seed]} and the k_x of each arm against S (the design's rule)"""
    T = json.load(open(R.TRAJ))
    by = {}
    for r in RUNS:
        tr = T.get(r["run_dir"]) if r.get("rid") and r["target"] == target else None
        if not tr or "missing" in tr:
            continue
        by.setdefault(r["arm"], []).append((r, tr))
    curves = {a: [{s["step"]: s for s in tr["steps"] if "val" in s} for _, tr in v] for a, v in by.items()}
    steps = sorted({k for a in curves.values() for c in a for k in c if isinstance(k, int)})
    smax = {k: max(c[k]["val"]["med_r"] for c in curves.get("S", []) if k in c) for k in steps
            if any(k in c for c in curves.get("S", []))}
    out = {"steps": steps, "k_x": {}}
    for a, cs in curves.items():
        if a == "S":
            continue
        med = {k: float(np.median([c[k]["val"]["med_r"] for c in cs if k in c])) for k in steps if any(k in c for c in cs)}
        above = [k for k in steps if k in med and k in smax and med[k] > smax[k]]
        ks = [k for i, k in enumerate(steps) if all(x in above for x in steps[i:i + 3])]
        out["k_x"][a] = ks[0] if ks else None
        out.setdefault("last_read", {})[a] = max(med)    # a blown-up arm's curve ends here
    # every arm at fixed steps, no checkpoint selection: the first step (the start's error) and the last (the final
    # weights), val median |ln| per seed, its geometric mean and max/min (an arm whose runs all reached the step)
    for a, cs in curves.items():
        for lab, k in (("first", min(steps)), ("final", max(steps))):
            x = [c[k]["val"]["med_r"] for c in cs if k in c]
            if len(x) == len(cs):
                out.setdefault(lab, {})[a] = {"step": k, "per_seed": x, "gmean": g(x), "spread": sp(x)}
    return out, curves


CKA_FT_BEST = 0.86   # (a)'s range condition: the stage-2 fine-tune bests' CKA to their parents, blocks 0-3, 0.86-0.89
#                      (trial_1678, trial_0120; the smoke, step2_design.sh @430d2a404 check field): the low end


def rules(target, arms_res, tr, kx=None):
    """The design's trajectory rules (a)-(f) at F's loss point k_x (step2_design.sh outcome field, verbatim rules),
    from data/step{STEP}_traj.json; each {seen, the numbers it read}. Not read where k_x is undefined. `kx`: the same
    rules at another checkpoint (an extra read beside the design's, e.g. the first one past F's warmup)."""
    kx = tr["k_x"].get("F") if kx is None else kx
    if kx is None:
        return {"k_x": None, "note": "F never stays above S's 3-seed max: no loss point, (a)-(f) not read"}
    T = json.load(open(R.TRAJ))
    by = {}
    for r in RUNS:
        t = T.get(r["run_dir"]) if r["target"] == target else None
        if t and "missing" not in t:
            by.setdefault(r["arm"], []).append((r, {s["step"]: s for s in t["steps"] if "val" in s}, t))
    at = lambda a, f, k=kx: [f(c[k]) for _, c, _ in by.get(a, []) if k in c]
    med = lambda x: float(np.median(x)) if x else None
    rng = lambda x: [min(x), max(x)] if x else None
    cka = lambda s: float(np.mean([s["cka"][f"b{i}"] for i in range(4)]))
    out = {"k_x": kx, "n_F_at_kx": len(at("F", lambda s: 1))}
    # (a) features overwritten: F's CKA (blocks 0-3) at k_x at or below N@S's 3-seed range (inside it, or further from
    # the parent than a fresh init's features); range condition: fine-tune bests above N@S's step 0 by more than its spread
    n0 = at("NatS", cka, 0)
    cond = bool(n0) and CKA_FT_BEST - max(n0) > max(n0) - min(n0)
    f, n = med(at("F", cka)), rng(at("NatS", cka))
    out["a"] = {"seen": bool(cond and f is not None and n and f <= n[1]), "range_condition": cond,
                "NatS_step0": rng(n0), "F": f, "NatS": n,
                "rule": "F's CKA to the parent (blocks 0-3) inside N@S's 3-seed range at k_x or below it"}
    # (b) the trunk keeps it: the refit head on F's frozen trunk below S's 3-seed min while F itself is above
    s_val = at("S", lambda s: s["val"]["med_r"])
    fr, fv = med(at("F", lambda s: s["refit_val"]["med_r"])), med(at("F", lambda s: s["val"]["med_r"]))
    out["b"] = {"seen": bool(s_val and fr < min(s_val) and fv > min(s_val)), "F_refit": fr, "F_val": fv,
                "S_val": rng(s_val)}
    # (c) memorisation: sep_k = (val/train)_k / min_j (val/train)_j over the run's checkpoints, F above 3 and above S's max
    def sep(a):
        x = []
        for _, c, _ in by.get(a, []):
            q = {k: s["val"]["med_r"] / s["train"]["med_r"] for k, s in c.items() if s.get("train")}
            if kx in q:
                x.append(q[kx] / min(q.values()))
        return x
    fs, ss = med(sep("F")), sep("S")
    out["c"] = {"seen": bool(ss and fs > 3 and fs > max(ss)), "F_sep": fs, "S_sep": rng(ss)}
    # (d) left the basin: max over alpha of val median along theta(alpha) over the larger end point, against F's seed
    # max/min (its test median spread, the pairs' s)
    sF = arms_res["arm"]["F"]["all"]["spread"]
    bar = []
    for _, _, t in by.get("F", []):
        v = [x["val_med_r"] for x in t.get("interp") or []]
        if v:
            bar.append(max(v) / max(v[0], v[-1]))
    out["d"] = {"seen": bool(bar and med(bar) > sF), "F_barrier_per_seed": bar, "F_seed_spread": sF,
                "pairs": {}}
    for a in ("FatS", "NatS", "S", "SatF"):
        b = [max(x["val_med_r"] for x in t["interp"]) / max(t["interp"][0]["val_med_r"], t["interp"][-1]["val_med_r"])
             for _, _, t in by.get(a, []) if t.get("interp")]
        out["d"]["pairs"][a] = b
    # (e) the restart's lr, same-HP pairs only: update size (step_rel over groups, as dist) over the scheduled lr,
    # mean over the checkpoints before k_x; seen if the parent-started arm is above the other's 3-seed max in both
    # pairs and k_x inside the warmup
    up = lambda s: float(np.sqrt(sum(x ** 2 for x in s["step_rel"].values() if x))) / max(s["lr"])
    def pre(a):
        return [float(np.mean([up(s) for k, s in c.items() if 1 <= k < kx and s.get("step_rel") and s.get("lr")]))
                for _, c, _ in by.get(a, []) if any(1 <= k < kx for k in c)]
    wf = warm_frac(target)
    e = {}
    for A, B in (("F", "SatF"), ("FatS", "NatS")):
        xa, xb = pre(A), pre(B)
        e[f"{A}/{B}"] = {"A": med(xa), "B": rng(xb), "above": bool(xa and xb and med(xa) > max(xb))}
    out["e"] = {"seen": all(v["above"] for v in e.values()) and kx <= wf * 8500, "pairs": e,
                "warmup_steps": wf * 8500}
    # (f) the optimizer state at k_x, same HPs only: each norm of F against S@F's 3-seed range, F@S against N@S's
    f_ = {}
    keys = sorted({k for _, c, _ in by.get("F", []) if kx in c for k in (c[kx].get("optimizer_norm") or {})})
    for key in keys:
        row = {}
        for A, B in (("F", "SatF"), ("FatS", "NatS")):
            g_ = lambda a: [s["optimizer_norm"][key] for s in at(a, lambda s: s) if key in (s.get("optimizer_norm") or {})]
            xa, xb = med(g_(A)), rng(g_(B))
            row[f"{A}/{B}"] = {"A": xa, "B": xb, "beyond": bool(xa is not None and xb and not xb[0] <= xa <= xb[1])}
        f_[key] = row
    out["f"] = {"seen": any(all(v["beyond"] for v in row.values()) for row in f_.values()), "norms": f_}
    return out


NAME = {"FatS": ("fine-tuned at scratch's settings", "green", "D"), "S": ("from scratch", "blue", "s"),
        "NatS": ("random init, fine-tune path", "purple", "v"), "SatF": ("from scratch at fine-tuned settings", "sky", "^"),
        # step 2: the seed-42 rerun repeats its stage-2 search trial (same HPs, prefix rows, seed 42; held caption 2026-11-30)
        "F": ("fine-tuned", "vermillion", "o"), "Fown": ("fine-tuned, first run of seed 42", "vermillion", "*"),
        "Sown": ("from scratch, first run of seed 42", "blue", "+")}
if SET in ("s6", "s10", "s11"):   # names by what differs between the arms (cold read 2026-12-14); the step-3 trial each seed-42 run
    # starts from differs from it in its training events (prefix rows, not seed-drawn) and, for F, the standardization
    NAME |= {"NatS": ("random init, fine-tune path", "purple", "v"),
             "Fown": ("fine-tuned, own standardization,\nother training events", "vermillion", "*"),
             "Sown": ("from scratch, other training events", "blue", "+")}
NAME["SP"] = ("from scratch, parent's standardization", "orange", "P")
if SET in ("s10", "s11"):   # the seed-42 rerun repeats its step-7 search trial exactly (same HPs, rows and standardization)
    NAME |= {"Fown": ("fine-tuned, first run of seed 42", "vermillion", "*"),
             "Sown": ("from scratch, first run of seed 42", "blue", "+")}
# one (colour, marker) per arm across every figure of the set, x-like markers only for a blown seed (cold read 2026-12-15)
# step 9's own figures: SP and one input part of the fine-tune path each, then all four, then N@S (what is left)
NAME9 = dict(NAME) | {"SP+tok": ("from scratch, parent's standardization\n+ only the parent's tokenizer", "#762A83", "h"),
                      "SP+mom": ("from scratch, parent's standardization\n+ only the parent's momentum scale", "#8C510A", "p"),
                      "SP+mass": ("from scratch, parent's standardization\n+ only the parent's mass statistics", "#01665E", "<"),
                      "SP+osh": ("from scratch, parent's standardization\n+ only the parent's off-shell statistics", "grey", ">"),
                      "SP+all": ("from scratch, parent's standardization\n+ all four parent inputs", "#808000", "8"),
                      "NatS": ("random init, fine-tune path", "purple", "v")}
ORDER9 = ("S", "SP", "SP+tok", "SP+mom", "SP+mass", "SP+osh", "SP+all", "NatS")
ORDER = ("S", "SP", "FatS", "NatS", "SatF", "F")   # one fixed order in every figure and legend (cold read 2026-12-14)
# Joaquin 2026-12-14 ('the plots are unreadable'): at most 4 arms per panel, so one figure per comparison of the
# design's pairs, the search trials (seed-42 reproducibility) only beside S and F; a group whose arms are not all
# there is drawn with those present (step 10 has S and F only), a group repeating an earlier one's arms is skipped
GROUPS = (("edge", ("S", "F"), True),                      # G = S/F, seed 42 beside its search trial
          ("path", ("S", "SP", "NatS"), False),            # SP/S the standardization, NatS/SP the rest of the path
          ("weights", ("S", "NatS", "FatS"), False),       # FatS/NatS the parent's weights, FatS/S both
          ("hps", ("S", "SatF", "FatS", "F"), False))      # F/FatS, SatF/S, F/SatF: the fine-tune's chosen HPs
# one input part each against SP, plain scratch beside the first (cold read 2026-12-15: the standardization's own cost)
GROUPS9 = (("s9parts", ("S", "SP", "SP+tok"), False),
           ("s9parts2", ("SP", "SP+mom", "SP+mass"), False),
           ("s9osh", ("SP", "SP+osh", "SP+all"), False),                  # the last part, then all four
           ("s9rest", ("SP", "SP+all", "NatS"), False))                   # what is left of the path
BLOWN = ("blew up: no model", "black")
BLOWN_MK, BLOWN_MS = "X", 9   # one marker for a lost seed in every figure, unlike any arm's


def is_vb(target):
    """the one-loop target is V/B (data.target_over_born; experiment.init_data divides the pool by its Born per event),
    and the read is on it: ln of pred over true V/B, regions ranked by true V/B"""
    return target == "ee_ttbar_nlo"


def yr(target):
    return r"median $|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$" if is_vb(target) else R.YR


def with_blown(res):
    """RUNS and every replaced run that blew up (listed apart beside the repeat that replaced it)"""
    return RUNS + [r for r in ALL if r not in RUNS and r.get("rid") in (res or {}).get("blown", {})]


def blown_runs(target, res):
    """[(arm, seed, step)] of the target's runs that blew up (res['blown'] by run id)"""
    return [(r["arm"], r["seed"], res["blown"][r["rid"]]) for r in with_blown(res)
            if r["target"] == target and r.get("rid") in res.get("blown", {})]


PANELS = (("all", "all test events"), ("top10_M2", None), ("singular10_ymin", None), ("bottom50_M2", None))


def fig_arms(target, ps, res, order=ORDER, names=None, tag=None, own=True):
    """test median |ln| per run, one marker per seed, per arm (ordered by 3-seed geometric mean), four event sets"""
    a = res[target]["arms"]
    order = [k for k in order if k in a["arm"]]
    # each search's own best run (seed 42), the cell step 1 read: b b~ -> Z Z the stage-2 searches (trial_1678,
    # trial_1937), t t~ one loop their re-runs on the corrected pools (trial_1877, trial_1923)
    ro = json.load(open(os.path.join(HERE, "data", "readout.json")))
    if SET in ("s6", "s10", "s11"):   # step 6's sources: the step-3 val-MSE picks (search_read.json), step 10's the step-7 ones
        sr = (json.load(open(os.path.join(HERE, "data", "search_read.json")))[f"s3|{target}"] if SET == "s6" else
              json.load(open(os.path.join(HERE, "data", "search_read_s7.json")))[f"s7|{target}"])
        stage = {k: {reg: {"med_r": v} for reg, v in sr["trials"][sr["pick"]["val_mse"]["trial"][w]]["test"].items()}
                 for k, w in (("F", "ft"), ("S", "scr"))}
    else:
        stage = ({"F": ro["dsave"]["cells"]["dsave|bbx_zz|3162.28|ft|s42"], "S": ro["dsave"]["cells"]["dsave|bbx_zz|3162.28|scr|s42"]}
               if target == "bbx_zz" else
               {"F": ro["s2r"]["cells"]["s2r|ee_ttbar_nlo|3162|ft|s42"], "S": ro["s2r"]["cells"]["s2r|ee_ttbar_nlo|3162|scr|s42"]})
    # the 2x2, and each row as its own 1x2 figure for slides (the 2x2 is unreadable there), its legend in its first panel
    tag = tag or SET
    for name, regs in ((f"ft_edge_{tag}_arms_{target}_row1", PANELS[:2]), (f"ft_edge_{tag}_arms_{target}_row2", PANELS[2:]),
                       (f"ft_edge_{tag}_arms_{target}", PANELS)):
        fig, axs = ps.figure(2, len(regs) // 2)
        fig_arms_panels(fig, np.atleast_2d(axs), regs, order, a, stage if own else {}, ps, target, name,
                        blown_runs(target, res), names or NAME)


def blown_row_below_legend(fig, axes):
    """The blow-up row (markers at y 0.95 of the axes) goes just below an upper legend it would sit on, the points
    0.15 below it (t t~ s9osh 2026-12-15: a lost seed of a middle arm drew its X on the legend's text)"""
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    for ax in axes:
        leg = ax.get_legend()
        bls = [ln for ln in ax.lines if ln.get_transform() != ax.transData]
        if leg is None or not bls:
            continue
        inv = ax.transAxes.inverted()
        bb = leg.get_window_extent(rd).transformed(inv)
        xs = [inv.transform(ln.get_transform().transform((ln.get_xdata()[0], ln.get_ydata()[0])))[0] for ln in bls]
        # a marker's half width in axes units: only a marker that reaches the legend's box moves the row
        r = [ln.get_markersize() / 2 * fig.dpi / 72 / ax.get_window_extent(rd).width for ln in bls]
        if bb.y0 > 0.95 or not any(bb.x0 - ri <= x <= bb.x1 + ri for x, ri in zip(xs, r)):
            continue
        row = bb.y0 - 0.06
        for ln in bls:
            ln.set_ydata([row])
        ys = [y for ln in ax.lines if ln.get_transform() == ax.transData for y in ln.get_ydata()]
        lo, hi = np.log(ax.get_ylim())
        top = lo + (np.log(max(ys)) - lo) / max(row - 0.15, 0.3)
        if top > hi:
            ax.set_ylim(np.exp(lo), np.exp(top))


def fig_arms_panels(fig, axs, regs, order, a, stage, ps, target, name, blown=(), names=NAME):
    from matplotlib.transforms import blended_transform_factory
    for ax, (reg, _) in zip(axs.flat, regs):
        for i, arm in enumerate(order):
            lab, col, mk = names[arm]
            # seeds 42, 43, 44 left to right in every slot (cold read 2026-12-15: seed 42 matched to its first run)
            y = [v[reg] for t, v in sorted(a["per_run"].items(), key=lambda kv: kv[0].split("|")[4])
                 if t.split("|")[3].split("_t")[0] == arm and reg in v]
            # the seeds side by side within the arm's slot, each countable (cold read 2026-12-14: S's three merged)
            ax.plot(i + 0.12 * (np.arange(len(y)) - (len(y) - 1) / 2), y, ls="none", marker=mk, color=getattr(ps.C, col, col),
                    label=lab)
            if arm in stage:
                lab, col, mk = names[arm + "own"]
                # beside its arm's seeds, not on them (b b~ -> Z Z's scratch run sits among its reruns)
                # hollow, beside its arm's seeds: one run, not a seed
                ax.plot([i + 0.3], [stage[arm][reg]["med_r"]], ls="none", marker=mk, color=getattr(ps.C, col, col),
                        mfc="none", label=lab)
        # each blown-up seed (no model to read) at its arm, on the panel's top edge, one marker per lost seed side by
        # side (their count reads off the panel), the trajectory figure's marker (cold read 2026-12-14)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        nb = {}
        bl = [b for b in blown if b[0] in order]
        for j, (arm, seed, step) in enumerate(bl):
            nb[arm] = nb.get(arm, -1) + 1
            n = sum(x[0] == arm for x in bl)   # within the arm's own slot: 0.36 apart (0.3 overlapped), centred on the arm's x
            # five lost seeds at 0.36 ran past the right edge and two rows sat on the arm's points (b b~ -> Z Z, s2_hps
            # 2026-12-15): more than 3 in one row of smaller markers, 0.2 apart, inside the arm's slot
            dx, ms = (0.36, BLOWN_MS) if n <= 3 else (0.2, 6)
            ax.plot([order.index(arm) + dx * (nb[arm] - (n - 1) / 2)], [0.95], ls="none", marker=BLOWN_MK, ms=ms,
                    color=BLOWN[1], transform=tr, clip_on=False, label=BLOWN[0] if j == 0 else None)
        ax.set_yscale("log"); ax.set_xticks([]); ax.set_xlim(-0.5, len(order) - 0.2)
        q = r"$V/B$" if is_vb(target) else r"$|\mathcal{M}|^2$"
        ax.set_xlabel({"all": "all test events", "top10_M2": f"10% largest {q}",
                       "singular10_ymin": r"10% smallest $\min_{ij}|s_{ij}|/\hat s$",
                       "bottom50_M2": f"50% smallest {q}"}[reg])
        ax.set_ylabel(yr(target))
        # the label in the right corner away from the rightmost arm's points (the upper left holds the legend): the
        # order mostly rises left to right, but b b~ -> Z Z's fine-tuned arm sits low (cold read 2026-12-15: on the label)
        ys = np.log([y for ln in ax.lines for x, y in zip(ln.get_xdata(), ln.get_ydata())
                     if ln.get_transform() == ax.transData and x > len(order) - 1.5])
        lo, hi = np.log(ax.get_ylim())
        ps.process_label(ax, R.TARGETS[target], loc="upper right" if len(ys) and ys.mean() < (lo + hi) / 2
                         else "lower right")
    ps.layout(fig); ps.apply_headroom(fig)
    # the blow-up row sits at 0.95 of the axes: the points stay below 0.80 (b b~ -> Z Z s2_edge 2026-12-15: an X on
    # the fine-tuned seed's point)
    for ax in axs.flat:
        if any(ln.get_transform() != ax.transData for ln in ax.lines):
            ys = [y for ln in ax.lines if ln.get_transform() == ax.transData for y in ln.get_ydata()]
            lo, hi = np.log(ax.get_ylim())
            top = lo + (np.log(max(ys)) - lo) / 0.80
            if top > hi:
                ax.set_ylim(np.exp(lo), np.exp(top))
    # two columns: half the rows, so make_room stretches the range less (cold read 2026-12-14: the band ran to 1e2)
    # the legend split over the first row's two panels, so neither panel's range is stretched far above
    # its data (cold read 2026-12-14: one legend of eight entries ran the first panel to 1e2); every arm is drawn in both
    h, l = axs[0][0].get_legend_handles_labels()
    # the second starts at "fine-tuned": its short first row sits beside the blow-up markers on the top edge
    half = next((i for i, x in enumerate(l) if x == names["F"][0]), (len(h) + 1) // 2)
    for ax, sl in ((axs[0][0], slice(0, half)), (axs[0][1], slice(half, None))):
        if not h[sl]:
            continue
        leg = ps.legend(ax, "upper left", fontsize=ps.LEGEND_MIN_PT, handles=h[sl], labels=l[sl])
        # a legend in the upper left and the label in the upper right ran into each other (t t~ s2_weights
        # 2026-12-15; in the first panel too, t t~ s2_hps cold read 2026-12-15): the label goes to the lower right,
        # make_room keeping the points clear of it
        fig.canvas.draw()
        rd = fig.canvas.get_renderer()
        lb, bb = (x.get_window_extent(rd) for x in (ax._ps_label, leg))
        if ax._ps_label.get_position()[1] > 0.5 and (ax is axs[0][1] or bb.x1 + 0.02 * ax.bbox.width > lb.x0):
            ax._ps_label.remove()
            ps.process_label(ax, R.TARGETS[target], loc="lower right")
    blown_row_below_legend(fig, axs.flat)
    # a lower-right process label: every point above its band (t t~ s2_edge 2026-12-15: the hollow first run of seed 42
    # sat on the label's baseline beside it, read as part of the label)
    for ax in axs.flat:
        if ax._ps_label.get_position()[1] < 0.5:
            ys = [y for ln in ax.lines if ln.get_transform() == ax.transData for y in ln.get_ydata()]
            lo, hi = np.log(ax.get_ylim())
            bot = (np.log(min(ys)) - 0.16 * hi) / 0.84
            if bot < lo:
                ax.set_ylim(np.exp(bot), np.exp(hi))
    ps.save(fig, os.path.join(HERE, "figs", name))


TPAN = (("val", lambda s: s["val"]["med_r"], R.YR),
        ("refit", lambda s: s["refit_val"]["med_r"],
         r"median $|\ln(|\mathcal{M}|^2_{\rm ridge}/|\mathcal{M}|^2_{\rm true})|$"),
        ("cka", lambda s: float(np.mean([s["cka"][f"b{i}"] for i in range(4)])),
         r"$\frac{1}{4}\sum_{b=1}^{4}\mathrm{CKA}(h_b^{(k)},h_b^{\rm parent})$"),
        ("dist", lambda s: float(np.sqrt(sum(x ** 2 for x in s["dist_rel"].values() if x))),
         # the quadrature sum over trajectory.py's six parameter groups g (embedding and frames, blocks 0-3, head) of
         # each group's distance relative to its start, never the whole vector's (the label said so until 2026-12-15)
         r"$\left(\sum_g\|\theta_{k,g}-\theta_{0,g}\|^2/\|\theta_{0,g}\|^2\right)^{1/2}$"))


def fig_traj(target, ps, res=None, order=ORDER, names=NAME, tag=None):
    """per run along training: validation median |ln|, the refit head's, CKA of blocks 0-3 against the parent (scratch
    arms: against their own step 0), the weights' relative distance from the start; one line per seed, step >= 1"""
    T = json.load(open(R.TRAJ))
    fig, axs = ps.figure(2, 2)
    # the fine-tuned arm's warmup end (its lr peak), where step 6 reads the rules beside k_x
    # the warmup end of a drawn arm: F's where it is drawn, else S's settings' (step 2's S, N@S, F@S share them; a
    # figure without F drew F's line, 1172 against their 1420 on t t~, 2026-12-15)
    wa = "F" if "F" in order else "S" if "S" in order else None
    kw = 8500 * warm_frac(target, wa) if wa else None
    blown = {r["run_dir"] for r in with_blown(res) if r.get("rid") in (res or {}).get("blown", {})}
    kwl = {}
    parented = [a for a in order if not a.startswith("S")]   # S, SP, SP+*, SatF have no parent
    for ax, (key, f, yl) in zip(axs.flat, TPAN):
        if key == "cka" and not parented:   # a scratch-only figure: each run against its own step 0 (trajectory.py)
            yl = yl.replace(r"h_b^{\rm parent}", "h_b^{(0)}")
        if kw is not None:
            kwl[key] = ax.axvline(kw, color="0.5", ls=":", label=r"$k_{\rm warm}$")
        first_b = True
        for arm in order:
            # CKA against one reference, the parent: the arms that have one (the scratch arms have none)
            lab, col, mk = names[arm]
            if key == "cka" and parented and arm.startswith("S"):   # S, SP, SP+*, SatF   # no parent: not drawn (the caption says so)
                continue
            first = True
            for r in with_blown(res):
                tr = T.get(r["run_dir"]) if r.get("rid") and r["target"] == target and r["arm"] == arm else None
                if not tr or "missing" in tr:
                    continue
                st = [x for x in tr["steps"] if "val" in x and x["step"] >= 1]
                if key == "dist":   # k=1 ran at lr 0 (the warmup starts at 0, misc.cosine_warmup_scheduler): distance 0,
                    st = [x for x in st if f(x) > 0]   # which a log axis cannot draw (cold read 2026-12-14)
                ax.plot([x["step"] for x in st], [f(x) for x in st], color=getattr(ps.C, col, col), marker=mk,
                        label=lab if first else None)
                first = False
                if r["run_dir"] in blown:   # where the run ended: its last saved checkpoint
                    ax.plot([st[-1]["step"]], [f(st[-1])], ls="none", marker=BLOWN_MK, ms=BLOWN_MS, color=BLOWN[1],
                            label="blew up: last checkpoint" if first_b else None, zorder=5)
                    first_b = False
        ax.set_xscale("log"); ax.set_yscale("log" if key != "cka" else "linear")
        ax.set_xlabel("training step $k$"); ax.set_ylabel(yr(target) if key == "val" else yl.replace(
            r"|\mathcal{M}|^2_{\rm ridge}/|\mathcal{M}|^2_{\rm true}", r"(V/B)_{\rm ridge}/(V/B)_{\rm true}")
            if is_vb(target) else yl)
        ps.process_label(ax, R.TARGETS[target], loc={"val": "lower left", "refit": "lower left", "cka": "upper left",
                                                     "dist": "lower right"}[key])
    # one step range in all four panels (the distance panel's curves start at k=2, the others at k=1)
    lo, hi = min(ax.get_xlim()[0] for ax in axs.flat), max(ax.get_xlim()[1] for ax in axs.flat)
    for ax in axs.flat:
        ax.set_xlim(lo, hi)
    ps.layout(fig); ps.apply_headroom(fig)
    # one distance range in both targets' figures, from both targets' data (cold read 2026-12-14)
    # keep the legend and label clear of the curves
    dv = [TPAN[3][1](x) for r in RUNS if r.get("rid") and (tr := T.get(r["run_dir"])) and "missing" not in tr
          for x in tr["steps"] if "val" in x and x["step"] >= 1 and TPAN[3][1](x) > 0]
    # 1.5 decades above the data, make_room growing it only as far as the legend needs (cold read 2026-12-15: 4.5
    # decades left the data in the bottom third, the caption's distances unreadable)
    axs[1][1].set_ylim(min(dv) / 3, max(dv) * 30)
    # linear CKA is in [0, 1]; set after the headroom pass, which would widen it, with the process label's band above 1
    # and make_room kept off (it grew the range to 1.25 under the label, b b~ -> Z Z s2_hps 2026-12-15)
    axs[1][0].set_ylim(0, 1.18); axs[1][0]._ps_fit_top = True
    # the legend in the distance panel, every arm drawn there: its upper left is empty before k_warm (the curves rise
    # from 1e-3), so neither the k_warm line nor a curve crosses it and the range is not stretched (cold read 2026-12-14)
    # two legends, each naming only what its panel draws (cold read 2026-12-14): the arms with a parent in the CKA
    # panel's lower left (under CKA 0.5 before the warmup); the scratch arms, which have no parent, k_warm and the
    # blow-ups (drawn in every panel) in the distance panel's upper left (its curves rise from 1e-3)
    rank = [r"$k_{\rm warm}$"] + [names[a][0] for a in order] + ["blew up: last checkpoint"]
    cka_arms = [names[a][0] for a in parented]
    for ax, loc, keep in ((axs[1][0], "lower left", lambda lab: lab in cka_arms),
                          (axs[1][1], "upper left", lambda lab: lab not in cka_arms)):
        hl = sorted((x for x in zip(*ax.get_legend_handles_labels()) if keep(x[1])), key=lambda x: rank.index(x[1]))
        if not hl:   # a scratch-only figure: every arm is named in the distance panel
            continue
        leg = ps.legend(ax, loc, fontsize=ps.LEGEND_MIN_PT, handles=[x[0] for x in hl], labels=[x[1] for x in hl])
        # k_warm starts above a legend it would cross (axes fraction: make_room's later range change keeps it there)
        fig.canvas.draw()
        bb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
        xk = ax.transAxes.inverted().transform(ax.transData.transform((kw, 1)))[0] if kw is not None else None
        if kw is not None and bb.x0 <= xk <= bb.x1:
            ln = kwl["cka" if ax is axs[1][0] else "dist"]
            lb = ax._ps_label.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
            # between the process label (below) and the legend (above), as each case has them
            ln.set_ydata([bb.y1 + 0.02, 1] if loc.startswith("lower") else [lb.y1 + 0.02, bb.y0 - 0.02]
                         if lb.x0 <= xk <= lb.x1 and lb.y1 < bb.y0 else [0, bb.y0 - 0.02])
    # k_warm stops short of a process label it would cross (the distance panel's lower-right label, b b~ -> Z Z s2_weights
    # 2026-12-15); after the legends' trims, which it only shortens further
    if kw is not None:
        fig.canvas.draw()
        for ax, (key, _, _) in zip(axs.flat, TPAN):
            lb = ax._ps_label.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
            xk = ax.transAxes.inverted().transform(ax.transData.transform((kw, 1)))[0]
            if lb.x0 - 0.01 <= xk <= lb.x1 + 0.01:
                y0, y1 = kwl[key].get_ydata()
                kwl[key].set_ydata([max(y0, lb.y1 + 0.02), y1] if lb.y0 < 0.5 else [y0, min(y1, lb.y0 - 0.02)])
    ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_{tag or SET}_traj_{target}"))


def figs(tg, ps, res):
    have = set(res[tg]["arms"]["arm"])
    s9 = any(k.startswith("SP+") for k in have)   # step 9's arms in their own figures
    seen = []
    for (grp, arms_, own), (order, names) in [(x, (ORDER, NAME)) for x in GROUPS] + \
            [(x, (ORDER9, NAME9)) for x in (GROUPS9 if s9 else ())]:
        o = tuple(k for k in order if k in arms_ and k in have)
        if len(o) < 2 or set(o) in seen:
            continue
        seen.append(set(o))
        tag = f"{SET}_{grp}" if not grp.startswith("s9") else grp
        fig_arms(tg, ps, res, o, names, tag, own)
        fig_traj(tg, ps, res, o, names, tag)


if __name__ == "__main__":
    if "--figs-only" in sys.argv:
        import plot_style as ps
        res = json.load(open(os.path.join(HERE, "data", f"step{R.STEP}_read.json")))
        for tg in res:
            if tg != "blown" and res[tg]["arms"]["arm"]:
                figs(tg, ps, res)
        sys.exit()
    inp = inputs_equal() if SET == "s6" else None
    res = {"blown": blowups()}
    for tg in sorted({r["target"] for r in RUNS}):
        res[tg] = {"arms": arms(tg, inp)}
        if inp is not None and tg == "ee_ttbar_nlo":
            res[tg]["inputs_equal"] = inp
        if os.path.exists(R.TRAJ):
            res[tg]["traj"], _ = traj(tg)
            if res[tg]["arms"]["arm"].get("F"):
                res[tg]["rules"] = rules(tg, res[tg]["arms"], res[tg]["traj"])
                # extra read: the first checkpoint past F's warmup (its lr peak), where (e) puts the restart's lr
                wf = warm_frac(tg)
                kw = min(k for k in res[tg]["traj"]["steps"] if k >= wf * 8500)
                res[tg]["rules_past_warmup"] = rules(tg, res[tg]["arms"], res[tg]["traj"], kx=kw)
    json.dump(res, open(os.path.join(HERE, "data", f"step{R.STEP}_read.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])
    if "--figs" in sys.argv:
        import plot_style as ps
        for tg in res:
            if tg != "blown" and res[tg]["arms"]["arm"]:
                figs(tg, ps, res)
