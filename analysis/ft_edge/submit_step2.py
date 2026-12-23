"""Plan ft_edge step 2 (design 2026-11-30): five arms x two targets x seeds 42-44 at D_train = 3162, each run through
the stage-2 sweep config of its init (fine-tune or scratch) with one best trial's HPs, then analysis/ft_edge/trajectory.py
in the same job (job_traj.sh).
  S    scratch at its search best                 F    fine-tune at its search best
  N@S  fine-tune path, fresh muP init (shrink_perturb [0,1]), S's HPs
  F@S  fine-tune path, the parent's weights, S's HPs
  S@F  scratch at F's HPs (training.lr = the fine-tune config's training.lr x F's lr_scale; layer_decay not carried)
    python analysis/ft_edge/submit_step2.py --site <site> [--smoke] [--dry] [--only REGEX]
--smoke: the D395 run (N@S on e+e- -> t t~ one loop, seed 43, 60 steps, checkpoints 1, 5, 20, 60), which also reads
the step-0 and best CKA against the parent of the two stage-2 fine-tune bests (the design's CKA range check).
Every submission's HP set is printed against its source trial's and anything outside the design's key list refuses."""
import argparse, json, os, re, subprocess, sys

import numpy as np
import yaml

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BEST = {"bbx_zz": {"ft": 1678, "scr": 1937}, "ee_ttbar_nlo": {"ft": 120, "scr": 358}}   # cells.json, stage-2 bests
SEEDS = (42, 43, 44)
T = 8500
CKPT = sorted({int(x) for x in np.round(np.geomspace(1, T, 25))})   # source: the design (24 distinct log-spaced checkpoints)
# the HP keys an arm may set from the other arm's trial (the design's fixed field); anything else refuses
SHARED = ("training.muon_weight_decay", "training.regularization_lambda", "training.cosanneal_warmup_frac",
          "training.cosanneal_eta_min", "ema", "training.ema_decay")
ARMS = ("S", "F", "NatS", "FatS", "SatF", "SP")   # SP: step 8, scratch at S's HPs, the parent's target standardization
# step 9 (t t~ one loop): SP plus one input part of the fine-tune path each (tokenizer, momentum scale, mass column,
# off-shellness columns), and all four at once; through sweep/sweep_config_ftedge_s9_<part>_ee_ttbar_nlo.yaml
S9 = ("tok", "mom", "mass", "osh", "all")
ARMS = ARMS + tuple(f"SP+{x}" for x in S9)
# step 14 (width dose): one arm per standardized width, its search's val-MSE pick at seeds 42-44 (step 7's rerun rule)
S14 = ("sd0p3611", "sd0p8938", "sd2p212", "sd5p474")
F655 = 655   # step 15: the step-7 fine-tune search's second-lowest val_loss_no_reg trial
# step 16 (design 2026-12-21): FatS's settings with one head or body flag each (linear probe, zeroed head, frozen blocks)
# (C: FatS unchanged at the launch commit, the control; SR: the parent's sigma row of linear_out reset, mu row kept)
S16 = {"C": {}, "LP": {"fine_tune.linear_probe": "true"}, "HR": {"fine_tune.reset_output_head": "true"},
       "SR": {"fine_tune.reset_sigma_head": "true"}, "FZ": {"fine_tune.freeze_blocks": "[0,1,2,3,4,5,6,7]"}}
# step 17 (design analysis/ft_edge/step17_design.txt): LP again (step 16's LP theta_sel was the sigma stage's re-fit, fixed
# 3753205c0), LP with the mu row's update scaled 0 and 0.1 (fine_tune.head_lr_scale), C, and S, SP rerun at one commit
S17 = {"LP": {"fine_tune.linear_probe": "true"},
       "LPH0": {"fine_tune.linear_probe": "true", "fine_tune.head_lr_scale": 0.0},
       "LPH01": {"fine_tune.linear_probe": "true", "fine_tune.head_lr_scale": 0.1},
       "C": {}, "S": {}, "SP": {}}
# step 18 (design analysis/ft_edge/step18_design.txt rev. 2): step 17's arm (key) with the mean trained on the MSE
# (training.heterosc_mu_only; the sigma stage fits sigma after, D831), and LP as step 17 for the commit's control
S18 = {"LP": ("LP", {}), "LPmu": ("LP", {"training.heterosc_mu_only": "true"}), "Cmu": ("C", {"training.heterosc_mu_only": "true"}),
       "Smu": ("S", {"training.heterosc_mu_only": "true"}), "SPmu": ("SP", {"training.heterosc_mu_only": "true"})}
# step 21 (design analysis/ft_edge/step21_design.txt): step 17's S, SP, LP, C at 4x the horizon, everything else equal
# plus SPatS, scratch at the parent's standardization with S's HPs (step 11's SP config; design review FIX 2026-12-22)
S21 = ("S", "SPatS", "SP", "LP", "C")
T21 = 4 * T
CKPT21 = [4 * c for c in CKPT]   # k/T as in the 1x runs (design review FIX 2026-12-22)
# step 22 Part B (design analysis/ft_edge/step22_design.txt revision 4): the control, step 21's SP pick with its lr x 0.393
# (the template's lr-law factor from 8500 to 34000 steps) at seeds 42-47 at 34000 steps, through a copy of step 21's SP config
S22 = ("SPc", "SPs", "LPs")   # the control; SP* (the 34000-step search's pick) at 42-47; LP at SP*'s HPs at 42-44 (revision 4)
SP34 = "ftedge_s22_spsrch34k_ee_ttbar_nlo"   # step 22 Part B's search
LR0_FT = yaml.safe_load(open(f"{R}/sweep/sweep_config_ftedge_s21_ft_ee_ttbar_nlo.yaml"))["fixed_params"]["training.lr"]   # 0.007817 (revision 4: lr_scale = lr_SP* / it)
# step 23 (step23_design.txt): the second search's lowest val loss H, its lowest val median M (seeds 43-48), LP at H's HPs (43-45)
S23 = ("SPh", "SPm", "LPh")
SP34MID = "ftedge_s23_spsrchmid34k_ee_ttbar_nlo"
# step 27 B (step27_design.txt): step 21's LP and SPatS from step 0 with the output layer's mean row at lr x sigma_o/sigma_p
S27 = ("LP_head0", "SPatS_head0", "LP")   # LP: the unchanged control at 45-47, step 21 has 42-44
# step 26 A (step26_design.txt): step 21's SPatS, LP with the pool's extreme events (s26_edge.py's hull rows) in the training sample
S26 = ("SPatS_fill", "LP_fill")
LONG = ("s21", "s22", "s23", "s27", "s26")   # the 34000-step steps: T21, CKPT21, kept steps
SPSRCH = "ftedge_s13_spsrch_ee_ttbar_nlo"   # SP: step 13's search pick (trial 1099), as step 13r
IDX0 = 9400   # trial indices 9400+: no stage-2 trial uses them (hp idx < 2100)


# t t~ one loop: the stage-2 cells trained on the pools before the mass-scheme shift was removed; its F and S come from
# the two full-batch searches re-run on today's pools (design 2026-11-30, sweep/sweep_config_ftedge_s2r_*)
RERUN = {"ee_ttbar_nlo"}
# --picks s3 (step 6, design 2026-12-14): the same five arms at the batch-searched step-3 searches' picks (lowest val
# MSE over each search and its _002 continuation), the batch carried with the other shared HPs; runs under ftedge_s6_*
PICKS = "s2"


def sweep(t, init):
    if PICKS in ("s3", "s7", "s11", "s13", "s14", "s15", "s16", "s17", "s18", "s21", "s22", "s23"):   # s11, s13, s14: steps 11, 13 and 14 read the step-7 searches' picks
        return f"ftedge_{'s7' if PICKS in ('s11', 's13', 's14', 's15', 's16', 's17', 's18', 's21', 's22', 's23') else PICKS}_{init}_{t}"
    return f"ftedge_s2r_{init}_{t}" if t in RERUN else f"dsave_s2_{init}_{t}_d7_t{T}"


def trials_of(name):
    out = []
    for n in (name, name + "_002"):
        f = f"{R}/sweeps_local/{n}/driver_state.json"
        if os.path.exists(f):
            tr = json.load(open(f))["trials"]
            out += [dict(v, sweep=n) for v in (tr.values() if isinstance(tr, dict) else tr)]
    return out


def best_idx(t, init):
    if PICKS in ("s3", "s7", "s11", "s13", "s14", "s15", "s16", "s17", "s18", "s21", "s22", "s23"):
        tr = [v for v in trials_of(sweep(t, init)) if v.get("status") == "observed" and v.get("val_loss") is not None]
        return min(tr, key=lambda v: v["val_loss"])["hp_idx"]
    if t not in RERUN:
        return BEST[t][init]
    tr = json.load(open(f"{R}/sweeps_local/{sweep(t, init)}/driver_state.json"))["trials"]
    tr = list(tr.values() if isinstance(tr, dict) else tr)
    # a trial that blew up is one of the search's 8 (listed apart, never rerun): the search is done when all 8 ended
    assert sum(v.get("status") in ("observed", "failed") for v in tr) >= 8, f"{sweep(t, init)}: fewer than 8 trials ended"
    tr = [v for v in tr if v.get("status") == "observed" and v.get("val_loss") is not None]
    return min(tr, key=lambda v: v["val_loss"])["hp_idx"]


def trial_dir(t, init):
    i = best_idx(t, init)
    return f"runs/{next(v['sweep'] for v in trials_of(sweep(t, init)) if v.get('hp_idx') == i)}/trial_{i:04d}"


def hp_of(name, idx):
    return dict(next(v for v in trials_of(name) if v.get("hp_idx") == idx)["hp"])


def shared():
    return SHARED + (("training.batchsize",) if PICKS in ("s3", "s7", "s11", "s13", "s14", "s15", "s16", "s17", "s18", "s21", "s22", "s23", "s27", "s26") else ())


def arm_hp(t, arm):
    """(sweep config the run goes through, its HP overrides)"""
    global PICKS
    f, s = hp_of(sweep(t, "ft"), best_idx(t, "ft")), hp_of(sweep(t, "scr"), best_idx(t, "scr"))
    lr0 = yaml.safe_load(open(f"{R}/sweep/sweep_config_{sweep(t, 'ft')}.yaml"))["fixed_params"]["training.lr"]
    if PICKS == "s18" and arm in S18:   # step 17's arm through the step-18 copy of its config, plus the loss flag
        base, extra = S18[arm]
        n, hp = s17_hp(t, base, s)
        return n.replace("ftedge_s17_", "ftedge_s18_"), {**hp, **extra}
    if PICKS == "s23" and arm in S23:   # s23_gate.py's H and M, through the search's own config; LP as step 21's, at H's batch and lr
        hp = s23_gate()["M" if arm == "SPm" else "H"]["hp"]
        if arm == "LPh":
            return "ftedge_s21_ft_ee_ttbar_nlo", {**s17_hp(t, "LP", s)[1], "training.batchsize": hp["training.batchsize"],
                                                  "fine_tune.lr_scale": hp["training.lr"] / LR0_FT}
        return SP34MID, dict(hp)
    if PICKS == "s22" and arm == "SPs":
        return SP34, hp_of(SP34, sp34_pick())
    if PICKS == "s22" and arm == "LPs":   # step 21's LP config at SP*'s batch and lr (named "LP at SP*'s HPs", not searched)
        sp = hp_of(SP34, sp34_pick())
        return "ftedge_s21_ft_ee_ttbar_nlo", {**s17_hp(t, "LP", s)[1], "training.batchsize": sp["training.batchsize"],
                                              "fine_tune.lr_scale": sp["training.lr"] / LR0_FT}
    if PICKS == "s22" and arm == "SPc":
        n, hp = s17_hp(t, "SP", s)
        return f"ftedge_s22_spc_{t}", {**hp, "training.lr": hp["training.lr"] * 0.393}
    if PICKS in ("s27", "s26"):   # the step-21 arm through its own config, plus the row's scale (s27) or the added events (s26)
        step, PICKS = PICKS, "s21"
        try:
            n, hp = arm_hp(t, arm.replace("_head0", "").replace("_fill", ""))
        finally:
            PICKS = step
        if step == "s26":
            return n, {**hp, "data.train_rows_add": "analysis/ft_edge/data/s26_hull_rows.json"}
        return n, {**hp, **({"fine_tune.head_lr_scale": repr(1 / 37.5)} if arm != "LP" else {})}
    if PICKS == "s21" and arm == "SPatS":   # step 11's SP (S's HPs, the parent's standardization) through its step-21 copy
        return f"ftedge_s21_spats_{t}", s
    if PICKS == "s21" and arm in S21:   # step 17's arm through the step-21 copy of its config
        n, hp = s17_hp(t, arm, s)
        return n.replace("ftedge_s17_", "ftedge_s21_"), hp
    if PICKS == "s17" and arm in S17:   # each arm through its own step-17 copy of the config it ran under before
        return s17_hp(t, arm, s)
    if arm == "S":
        return sweep(t, "scr"), s
    if arm == "F655":   # step 15 (design 2026-12-21): the step-7 fine-tune search's runner-up, trial 655 (batch and lr together)
        return f"ftedge_s15_ft_{t}", hp_of(sweep(t, "ft"), F655)
    if arm == "SP" and PICKS == "s13" or arm in S14:   # steps 13, 14: a search's pick at seeds 42-44, through its config
        n = "ftedge_s13_spsrch_ee_ttbar_nlo" if arm == "SP" else f"ftedge_s14_w{arm}_ee_ttbar_nlo"
        return n, hp_of(n, min((v for v in trials_of(n) if v.get("status") == "observed" and v.get("val_loss") is not None), key=lambda v: v["val_loss"])["hp_idx"])
    if arm == "SP":   # step 8 (design 2026-12-14): S with data.target_stats_from = the fine-tune parent (its own config)
        return (f"ftedge_s11_sp_{t}" if PICKS == "s11" else f"ftedge_s8_scr_{t}"), s
    if arm.startswith("SP+"):
        return f"ftedge_s9_{arm[3:]}_{t}", s
    if arm == "F":
        return sweep(t, "ft"), f
    if arm in S16:   # step 16: FatS through its own copy of the config, plus the arm's flag
        return f"ftedge_s16_ft_{t}", {**arm_hp(t, "FatS")[1], **S16[arm]}
    if arm in ("NatS", "FatS"):
        hp = {k: s[k] for k in shared() if k in s}   # step 11: the step-7 searches fix the settled knobs in both configs
        hp["fine_tune.lr_scale"] = s["training.lr"] / lr0      # training.lr stays lr0: lr = lr0 x lr_scale = S's lr
        hp["fine_tune.layer_decay"] = 1.0
        if arm == "NatS":
            hp["fine_tune.shrink_perturb"] = "[0.0,1.0]"
        return sweep(t, "ft"), hp
    hp = {k: f[k] for k in shared() if k in f}
    hp["training.lr"] = lr0 * f["fine_tune.lr_scale"]
    return sweep(t, "scr"), hp


def s17_hp(t, arm, s):
    if arm == "S":
        return f"ftedge_s17_scr_{t}", s
    if arm == "SP":
        return f"ftedge_s17_sp_{t}", hp_of(SPSRCH, sp_pick())
    return f"ftedge_s17_ft_{t}", {**arm_hp(t, "FatS")[1], **S17[arm]}


def sp34_pick():
    """Part B's pick: the lowest val_loss of the 34000-step search; refused while any trial has not ended"""
    tr = trials_of(SP34)
    assert all(v.get("status") in ("observed", "failed") for v in tr), "the 34000-step search has not ended"
    return min((v for v in tr if v.get("status") == "observed" and v.get("val_loss") is not None), key=lambda v: v["val_loss"])["hp_idx"]


def s23_gate():
    return json.load(open(f"{R}/analysis/ft_edge/data/s23_gate.json"))


def s23_arms():
    """the arms the gate lets through (H gated: neither its reruns nor LP at its HPs)"""
    g = s23_gate()
    return tuple(a for a, k in (("SPh", "H"), ("SPm", "M"), ("LPh", "H")) if g[k] and not g[k]["gated"])


def sp_pick():
    return min((v for v in trials_of(SPSRCH) if v.get("status") == "observed" and v.get("val_loss") is not None),
               key=lambda v: v["val_loss"])["hp_idx"]


def source_of(t, arm):
    global PICKS
    if PICKS in ("s27", "s26"):   # the step-21 arm's own source, as arm_hp
        step, PICKS = PICKS, "s21"
        try:
            return source_of(t, arm.replace("_head0", "").replace("_fill", ""))
        finally:
            PICKS = step
    if arm == "F655":
        return f"runs/{sweep(t, 'ft')}/trial_{F655:04d}"
    if PICKS == "s23" and arm != "LPh":
        return f"runs/{SP34MID}/trial_{s23_gate()['M' if arm == 'SPm' else 'H']['trial']:04d}"
    if PICKS == "s22" and arm == "SPs":
        return f"runs/{SP34}/trial_{sp34_pick():04d}"
    if PICKS in ("s17", "s21") and arm == "SP" or PICKS == "s22" and arm == "SPc" or PICKS == "s18" and arm == "SPmu":
        return f"runs/{SPSRCH}/trial_{sp_pick():04d}"
    scr = arm in ("S", "SP", "Smu", "SPmu", "SPatS") or arm.startswith("SP+") or arm == "SatF" or arm in S14
    return trial_dir(t, "scr" if scr else "ft")


def jobs(smoke, only_t=()):
    out = []
    for ti, t in enumerate(BEST):
        if only_t and t not in only_t:
            continue
        for ai, arm in enumerate(S14 if PICKS == "s14" else ("F655",) if PICKS == "s15" else tuple(S16) if PICKS == "s16" else tuple(S17) if PICKS == "s17" else tuple(S18) if PICKS == "s18" else S21 if PICKS == "s21" else S22 if PICKS == "s22" else S23 if PICKS == "s23" else S27 if PICKS == "s27" else S26 if PICKS == "s26" else ARMS):
            if PICKS in ("s15", "s16", "s17", "s18", "s21", "s22", "s23", "s27", "s26") and t != "ee_ttbar_nlo":
                continue
            if PICKS == "s14" and t != "ee_ttbar_nlo":
                continue
            if PICKS == "s13" and (arm != "SP" or t != "ee_ttbar_nlo"):
                continue   # step 13: the SP search's pick only (S at trial 1915's HPs has its 3 seeds in step 11)
            if PICKS == "s7" and arm not in ("S", "F"):
                continue   # step 10: the step-7 picks' 3-seed reruns, the two picks only
            if PICKS == "s11" and arm.startswith("SP+"):
                continue   # step 11: step 6's six arms at the step-7 picks (step 9 reads the input parts)
            if arm.startswith("SP+") and t != "ee_ttbar_nlo":
                continue   # step 9 is the t t~ one-loop branch (step 8: b b~ ZZ N@S/SP within)
            if PICKS == "s23" and arm not in s23_arms():
                continue
            name, hp = arm_hp(t, arm)
            name = name.replace("ftedge_s3_", "ftedge_s6_").replace("ftedge_s7_", "ftedge_s11_" if PICKS == "s11" else "ftedge_s10_").replace("dsave_s2_", "ftedge_s2_").replace("ftedge_s2r_", "ftedge_s2_").replace(f"_d7_t{T}", "")   # the run copy under ft_edge's glob
            for si, seed in enumerate(SEEDS):
                if PICKS == "s22" and arm == "LPs" and seed > 44:
                    continue   # LP at SP*'s HPs at seeds 42-44 (revision 4)
                if PICKS == "s23" and arm == "LPh" and seed > 45:
                    continue
                if PICKS == "s27" and arm == "LP" and seed < 45:
                    continue
                out.append(dict(target=t, arm=arm, seed=seed, sweep=name, hp=hp, idx=IDX0 + {"s3": 200, "s7": 600, "s11": 800, "s13": 1000, "s14": 1200, "s15": 1400, "s16": 1600, "s17": 1800, "s18": 2000, "s21": 2200, "s22": 2400, "s23": 2800, "s27": 3100, "s26": 3300}.get(PICKS, 0) + 100 * ti + 10 * ai + si,
                                t_steps=T21 if PICKS in LONG else T, ckpt=CKPT21 if PICKS in LONG else CKPT, also=[],
                                limit="01:30:00" if PICKS in LONG else "00:40:00" if PICKS in ("s15", "s16", "s17", "s18") else "00:50:00",   # s21: step 21's slowest-arm job ran ~50 min (FA-ccin2p3-f09b9ff9, 47.4 min training), ~1.8x   # s15, s16: slowest step-11 job 1464 s
                                source=source_of(t, arm)))
    if smoke:
        j = next(x for x in out if x["target"] == "ee_ttbar_nlo" and x["arm"] == "NatS" and x["seed"] == 43)
        out = [dict(j, idx=9499, t_steps=60, ckpt=[1, 5, 20, 60], limit="00:20:00",
                    also=[trial_dir(t, "ft") for t in BEST])]
    return out


# step 22 Part C (design analysis/ft_edge/step22_design.txt revisions 4-5): each step-21 run of S, SPatS (seeds 42-47), LP, C
# (42-44) continued from its step-23320 checkpoint to 34000 in a new run dir (job_cont.sh, cont_run.py), trial 12100 + 10 arm + seed
S22C = ("S", "SPatS", "LP", "C")


# step 24 (step24_design.txt): the same continuations, seeds 42-44, with one thing changed; new arm -> (step-21 arm, cont_run.py options,
# GPU-h, wall); 7.65 and 4.55 the measured step ratios over the three pairs (step22c_check.json), 37.5 = sigma_p/sigma_o
S24 = {"S_up": ("S", ["--lr-mult", "7.65"], 0.3, "00:30:00"),
       "SPatS_down": ("SPatS", ["--lr-mult", repr(1 / 7.65)], 0.3, "00:30:00"),
       "LP_down": ("LP", ["--lr-mult", repr(1 / 4.55)], 0.3, "00:30:00"),
       "S_head": ("S", ["--head-scale", "37.5"], 0.3, "00:30:00"),
       "SPatS_head": ("SPatS", ["--head-scale", repr(1 / 37.5)], 0.3, "00:30:00"),
       "LP_head": ("LP", ["--head-scale", repr(1 / 37.5)], 0.3, "00:30:00"),
       "S_f64": ("S", ["--dtype", "float64"], 0.6, "01:00:00"),
       "SPatS_f64": ("SPatS", ["--dtype", "float64"], 0.6, "01:00:00"),
       "LP_f64": ("LP", ["--dtype", "float64"], 0.6, "01:00:00")}


# step 27 A (step27_design.txt): step 24's whole-lr changes from the kept step-3540 checkpoint, trial 12500 + 10 arm + seed
S27C = {f"{n}3540": (S24[n][0], [*S24[n][1], "--start", "3540"], 0.8, "01:30:00") for n in ("S_up", "SPatS_down", "LP_down")}
S27C["S_down3540"] = ("S", S27C["SPatS_down3540"][1], 0.8, "01:30:00")   # the small step's cost where the standardization is not at issue
# the design's one correction of m for pair b, "step not matched" (data/s27_read.json): 7.65 x sqrt(6.28 x 4.43), its D ratios at the pairs and in the probe
S27C |= {f"{n}_down3540_m40": (n, ["--lr-mult", str(1 / 40.3), "--start", "3540"], 0.8, "01:30:00") for n in ("SPatS", "S")}


def s24_jobs(retry=0):
    runs = {(r["arm"], r["seed"]): r for r in json.load(open(f"{R}/analysis/ft_edge/data/step21_runs.json"))}
    return [dict(arm=n, seed=sd, orig=runs[a, sd]["run_dir"], src_rid=runs[a, sd]["rid"], opts=o, gpu_h=h, wall=w,
                 run_dir=f"runs/ftedge_{'s27' if PICKS == 's27c' else 's24'}_cont_{n}_ee_ttbar_nlo/trial_{(12500 if PICKS == 's27c' else 12400) + 10 * i + sd - 42}" + (f"_r{retry}" if retry else ""))
            for i, (n, (a, o, h, w)) in enumerate((S27C if PICKS == "s27c" else S24).items()) for sd in (42, 43, 44)]


def cont_jobs(retry=0):
    """retry n > 0: a new dir trial_<idx>_r<n> (cont_run.prepare refuses an existing dir; the refused attempt's stays)"""
    runs = json.load(open(f"{R}/analysis/ft_edge/data/step21_runs.json"))
    return [dict(arm=r["arm"], seed=r["seed"], orig=r["run_dir"], src_rid=r["rid"],
                 run_dir=f"runs/ftedge_s22_cont_{r['arm']}_ee_ttbar_nlo/trial_{12100 + 10 * S22C.index(r['arm']) + r['seed'] - 42}"
                         + (f"_r{retry}" if retry else ""))
            for r in runs if r["arm"] in S22C]


def submit_cont(a):
    s24, name = PICKS in ("s24", "s27c"), {"s24": "step24", "s27c": "step27c"}.get(PICKS, "step22c")
    out, done = f"{R}/analysis/ft_edge/data/{name}_runs.json", []
    taken = {r["run_dir"] for r in json.load(open(out)) if r.get("rid")} if os.path.exists(out) else set()
    for j in (s24_jobs if s24 else cont_jobs)(a.retry):
        tag = f"ee_ttbar_nlo {j['arm']} {j['seed']}"
        if a.only and not re.search(a.only, tag):
            continue
        if j["arm"] == "S_f64" and "S_f64" not in (a.only or ""):   # the design: only if another float64 arm shows a cost
            print(f"{tag}: held back (step24_design.txt, arm 7); --only ' S_f64' submits it"); continue
        assert a.dry or j["run_dir"] not in taken, f"{j['run_dir']} already submitted ({os.path.basename(out)})"
        # 0.3 GPU-h: step 21's slowest 34000-step training 47.4 min x 10680/34000 = 15 min, plus the gate's build, the
        # sigma stage and the read of 15 checkpoints; --time 00:45:00 ~1.8x that
        cmd = ["site", "submit", a.site, "FA", "analysis/ft_edge/job_cont.sh", "--item", "ft_edge", "--est-gpu-hours", str(j.get("gpu_h", 0.3)), "--allow-dirty",   # other studies' uncommitted files: the job runs the pushed commit
               *(["--no-sync", "--allow-stale"] if a.no_sync else []), "--disk-gb", a.disk_gb,
               "--note", f"ft_edge step { {'s24': '24', 's27c': '27'}.get(PICKS, '22 Part C')} {tag}", f"--hdr=--time={j.get('wall', '00:45:00')}",
               *(["--hdr=--mem=16G"] if a.site == "ccin2p3" else []), "--hdr=--cpus-per-task=4", "--", j["orig"], j["run_dir"], *j.get("opts", [])]
        print(tag, j["orig"], "->", j["run_dir"])
        if a.dry:
            print("  " + " ".join(cmd)); continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"\brun\s+(FA-\S+)", r.stdout + r.stderr)
        done.append(dict(j, rid=m.group(1) if m else None, err=None if m else (r.stdout + r.stderr)[:2000]))
        print("  ", done[-1]["rid"] or done[-1]["err"])
    if done:
        old = json.load(open(out)) if os.path.exists(out) else []
        json.dump(old + done, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--disk-gb", default="0.25", help="peak disk per job: ~0.2 GB transient checkpoints + ~30 MB kept (design)")
    ap.add_argument("--no-sync", action="store_true", help="the site is already synced to the commit (site sync)")
    ap.add_argument("--allow-dirty", action="store_true", help="site submit --allow-dirty: other studies' uncommitted files, this study's committed")
    ap.add_argument("--interactive", action="store_true", help="site pick's interactive placement (a batch under 1 GPU-h)")
    ap.add_argument("--targets", nargs="*", default=(), help="only these targets (t t~ one loop waits on its re-run searches)")
    ap.add_argument("--retry", type=int, default=0, help="s22c: attempt n of a continuation, dir trial_<idx>_r<n>")
    ap.add_argument("--only", default=None, help="regex on '<target> <arm> <seed>'")
    ap.add_argument("--idx-add", type=int, default=0, help="a rerun under new trial indices (idx + this, 3..7: an arm's seeds sit at +0..2 and the next arm at +10)")
    ap.add_argument("--picks", choices=("s2", "s3", "s7", "s11", "s13", "s14", "s15", "s16", "s17", "s18", "s21", "s22", "s22c", "s23", "s24", "s27", "s27c", "s26"), default="s2", help="s22c: step 22 Part C's continuations; s24: step 24's; s26: step 26 A, the pool's extreme events in the sample; s27c, s27: step 27's continuations and its runs from step 0; s3: step 6, the arms at the batch-searched step-3 picks; s7: step 10, the step-7 picks (S, F) at seeds 42-44; s11: step 11, step 6's six arms at the step-7 picks")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="other seeds (step 21's 'unresolved at 3 seeds': 45 46 47 under --idx-add 3)")
    a = ap.parse_args()
    global PICKS, SEEDS
    PICKS = a.picks
    if PICKS in ("s22c", "s24", "s27c"):
        return submit_cont(a)
    if PICKS in ("s22", "s27"):   # step 22's control, step 27's B, at seeds 42-47 under its own fresh indices (2400+)
        SEEDS = (42, 43, 44, 45, 46, 47)
    if PICKS == "s23":   # seed 42 chose H and M: left out (the design)
        SEEDS = (43, 44, 45, 46, 47, 48)
    if a.seeds:
        assert a.idx_add >= 3, "new seeds take new trial indices (--idx-add 3)"
        SEEDS = tuple(a.seeds)
    assert not (a.smoke and PICKS != "s2"), "steps 6 and 10 have no smoke (the launch path is step 2's)"
    assert a.idx_add == 0 or 3 <= a.idx_add <= 10 - len(SEEDS), "--idx-add: 3..7 (an arm's trials are 10 apart)"
    runs_json = {"s3": "step6_runs.json", "s7": "step10_runs.json", "s11": "step11_runs.json", "s13": "step13_runs.json", "s14": "step14_runs.json", "s15": "step15_runs.json", "s16": "step16_runs.json", "s17": "step17_runs.json", "s18": "step18_runs.json", "s21": "step21_runs.json", "s22": "step22_runs.json", "s23": "step23b_runs.json", "s27": "step27_runs.json", "s26": "step26_runs.json"}.get(PICKS, "step2_runs.json")
    taken = {r["run_dir"] for f in (runs_json, "step2_smoke.json")
             if os.path.exists(p := f"{R}/analysis/ft_edge/data/{f}") for r in json.load(open(p))
             if r.get("rid", True)}   # a submission the site refused (rid None) took no run dir
    done = []
    for j in jobs(a.smoke, a.targets):
        j["idx"] += a.idx_add
        tag = f"{j['target']} {j['arm']} {j['seed']}"
        if a.only and not re.search(a.only, tag):
            continue
        # t t~ one loop: the corrected one-loop pools and their Born sidecars are on CC and, since 2026-12-14, on Jean Zay
        # (md5 equal); a scratch arm (S, SP, SP+) needs only the parent's data_stats.json and tokenizer, on both
        # the fine-tune parent dsave_parent_treesin_r4 is on Jean Zay too (step 7's fine-tune trial 1877 ran there,
        # FA-jeanzay-75fd2191; step 9 read its statistics there)
        assert j["target"] not in RERUN or a.site in ("ccin2p3", "jeanzay"), f"{tag}: runs on ccin2p3 or jeanzay"
        assert set(j["hp"]) <= set(shared()) | {"training.lr", "fine_tune.lr_scale", "fine_tune.layer_decay",
                                              "fine_tune.shrink_perturb", *(("data.train_rows_add",) if PICKS == "s26" else ()), *(k for v in (*S16.values(), *S17.values(), *(e for _, e in S18.values())) for k in v)}, j["hp"]
        # config/decided.yaml before submission (D746, 2026-12-14: 18 step-6 fine-tunes went out on a copied `own` and were refused at start)
        sys.path.insert(0, f"{R}/tools"); import decided
        bad = decided.sweep_departures(yaml.safe_load(open(f"{R}/sweep/sweep_config_{j['sweep']}.yaml")))
        assert not bad, f"{tag}: {bad}: set the decided value, or name the decision allowing it in the config's decided_exempt {{key: D<n>}}"
        rd = f"runs/{j['sweep']}/trial_{j['idx']:04d}"
        assert a.dry or rd not in taken, f"{rd} already submitted (step2_runs.json): a rerun takes another --idx-add"
        hp = {**j["hp"], "seed": j["seed"], "training.save_model_at_steps": "[" + ",".join(map(str, j["ckpt"])) + "]"}
        cmd = ["site", "submit", a.site, "FA", "analysis/ft_edge/job_traj.sh", "--item", "ft_edge", "--est-gpu-hours", "0.85" if PICKS in LONG else "0.4",
               *(["--interactive"] if a.interactive else []), *(["--no-sync", "--allow-stale"] if a.no_sync else []), *(["--allow-dirty"] if a.allow_dirty else []), "--disk-gb", a.disk_gb, "--note", f"ft_edge step {27 if PICKS == 's27' else 26 if PICKS == 's26' else 23 if PICKS == 's23' else 22 if PICKS == 's22' else 21 if PICKS == 's21' else 18 if PICKS == 's18' else 17 if PICKS == 's17' else 16 if PICKS == 's16' else 15 if PICKS == 's15' else 14 if PICKS == 's14' else 13 if PICKS == 's13' else 11 if PICKS == 's11' else 10 if PICKS == 's7' else (9 if j['arm'].startswith('SP+') else 8 if j['arm'] == 'SP' else 6) if PICKS == 's3' else 2} {tag}{' smoke' if a.smoke else ''}", f"--hdr=--time={j['limit']}",
               "--hdr=--cpus-per-task=4", "--", rd, *(["--keep-steps"] if PICKS in ("s17", "s18", "s21", "s22", "s23", "s27", "s26") else []), "--source", j["source"]] + sum([["--also", d] for d in j["also"]], []) + [
               "--", "--sweep-config", f"sweep/sweep_config_{j['sweep']}.yaml", "--detached",
               "--trial-idx", str(j["idx"]), "--hp-idx", str(j["idx"]), "--t-steps", str(j["t_steps"])]
        if a.site == "ccin2p3":
            cmd.insert(cmd.index("--hdr=--cpus-per-task=4"), "--hdr=--mem=16G")
        for k, v in hp.items():
            cmd += ["--hp", f"{k}={v}"]
        print(tag, rd, json.dumps(hp))
        if a.dry:
            print("  " + " ".join(cmd)); continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"\brun\s+(FA-\S+)", r.stdout + r.stderr)
        done.append(dict(j, run_dir=rd, rid=m.group(1) if m else None, err=None if m else (r.stdout + r.stderr)[:2000]))
        print("  ", done[-1]["rid"] or done[-1]["err"])
    if done:
        out = f"{R}/analysis/ft_edge/data/{'step2_smoke.json' if a.smoke else runs_json}"
        old = json.load(open(out)) if os.path.exists(out) else []
        json.dump(old + done, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
