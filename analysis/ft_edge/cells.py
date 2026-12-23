"""Plan ft_edge step 1: every fine-tune-against-scratch cell already run, as run directories on the sites, for the
re-read in relative measures (reread.py). One row per run: set, target, D (training events), arm, seed, run_dir, site, and
the numbers its study recorded for it (`recorded`: test MSE(ln), the best standardised validation MSE, median |Delta|),
which the re-read must reproduce (readout.py).

  dsave   pretrain_data_saving stage 2 (analysis/data_saving/data/stage2_readout.json): 6 targets x D = 10..1e5,
          fine-tune (ft) and scratch (scr), each cell its 8-trial search's best (best_hp)
  restart finetune_mechanism's restart test (data/restart_test.json): b b~ > Z Z tree, D = 100, 316, 3162, the six
          restart arms and WSD scratch (S), each its search's best
  zng4g   finetune_mechanism's q q~ > Z+4g at 1e4 events, batch 2048 and 128: F (fine-tune of the W parent), Fn (from
          the parent without the two input settings), Sf (scratch with both settings, searched), S (scratch, the D507
          cell / hp0078 at b128), three seeds each (42 = the search's chosen trial)
  nullp   pretrain_data_saving's null-parent 2x2 (data_saving/data/nullparent_runs.json): e+e- -> t t~ tree and one
          loop, D = 316..1e4, through the fine-tune configs at the stage-2 scratch best's HPs: null (every parameter a
          fresh init, shrink_perturb [0,1]) and pre (the parent's weights); seed 42; their scratch is dsave's scr cell
The transfer grid and the ladder are re-read by plan entry transfer_relmeasure (its outputs are taken as they are);
  s2      this entry's step 2 (data/step2_runs.json): the five arms (S, F, NatS, FatS, SatF) x seeds 42-44 at D = 3162,
          every submission (a rerun of a blown-up arm included, tagged by its trial index); seed 42 of S and F on
          b b~ -> Z Z carries the stage-2 cell's test MSE(ln) as `repro` (reported); `recorded` is the run's own best val
ft_harm's first-round small-D models were deleted (D149) and cannot be re-read.

    python3 analysis/ft_edge/cells.py   -> data/cells.json
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(HERE)
CC = "/sps/lpnhe/jiturrizaramirez01/Foundational_Amplitudes/"


def rel(d):
    for p in (CC, "/eos/user/j/joiturri/Foundational_Amplitudes/"):
        if d.startswith(p):
            return d[len(p):], ("ccin2p3" if p == CC else "lxplus")
    return d, "ccin2p3"


def dsave():
    # the run that scored the best trial (stage2_test.json's row with a test MSE): a requeued trial ran again in
    # trial_<hp>_r<n>, its first directory holding a failed attempt without a model (stage2_readout.run_of)
    scored = {(r["sweep"], r["hp_idx"]): r["run"] for r in json.load(open(os.path.join(A, "data_saving/data/stage2_test.json")))
              if r.get("mse_ln") is not None}
    for c in json.load(open(os.path.join(A, "data_saving/data/stage2_readout.json")))["cells"]:
        yield dict(set="dsave", target=c["target"], D=c["D"], arm=c["arm"], seed=42,
                   run_dir=f"runs/{c['sweep']}/{scored[(c['sweep'], c['best_hp'])]}", site="ccin2p3",
                   recorded={"test_mse_ln": c["test_ln"]})


def restart():
    site = {r["run_dir"]: r["site"] for r in json.load(open(os.path.join(A, "finetune_mechanism/data/restart_test_rows.json")))}
    for D, arms in json.load(open(os.path.join(A, "finetune_mechanism/data/restart_test.json")))["cells"].items():
        for arm, v in arms.items():
            if isinstance(v, dict) and v.get("best_run"):
                yield dict(set="restart", target="bbx_zz", D=float(D), arm=arm, seed=42, run_dir=v["best_run"],
                           site=site[v["best_run"]], recorded={"val_mse_ln": v["best_val"]})   # restart_test.json keeps MSE(ln)


def zng4g():
    fm = os.path.join(A, "finetune_mechanism/data")
    for b in ("2048", "128"):
        for arm, f, name in (("F", "zng4g_readout_raw.json", "ftmech_zng4g_ft"),
                             ("Fn", f"zng4g_ftnoset_raw_b{b}.json", "ftmech_zng4g_ftnoset"),
                             ("Sf", f"zng4g_r1_raw_b{b}.json", "ftmech_zng4g_scrflagsrch")):
            raw = json.load(open(os.path.join(fm, f)))
            key = "Sfx" if arm == "Sf" else arm
            ts = {k: v for k, v in raw.items() if k.startswith(f"{key}|{b}|t")}
            assert len(ts) >= 16, (arm, b, len(ts))
            # the chosen trial: the lowest val among the search's first 16 (the extended b128 F search kept its best)
            k = min((k for k in ts if int(k.split("|")[2][1:]) < 16), key=lambda k: ts[k]["val_loss"])
            hp = int(k.split("|")[3][2:]) if k.count("|") > 2 else raw[k]["hp"]
            d, site = rel(raw[k]["run_dir"]) if "run_dir" in raw[k] else (f"runs/{name}_b{b}/trial_{hp:04d}", raw[k]["site"])
            yield dict(set="zng4g", target="zgggg", D=1e4, arm=f"{arm}_b{b}", seed=42, run_dir=d, site=site,
                       recorded={"val_mse_std": ts[k]["val_loss"]})
            for s in (43, 44):
                yield dict(set="zng4g", target="zgggg", D=1e4, arm=f"{arm}_b{b}", seed=s,
                           run_dir=f"runs/{name}_b{b}_s{s}", site="ccin2p3",
                           recorded={"val_mse_std": raw[f"{key}|{b}|s{s}"]["val_loss"]})
        for s, v in ((int(k.split("|")[1]), v) for k, v in json.load(open(os.path.join(A, "zng_uq/data/d507_v2.json"))).items()
                     if k.startswith(f"muon_b{b}|")):
            yield dict(set="zng4g", target="zgggg", D=1e4, arm=f"S_b{b}", seed=s, run_dir=v["run"], site="ccin2p3",
                       recorded={"test_mse_ln": v["test"]["mse_log"], "test_med_delta": v["test"]["median_abs_delta"]}
                       if "test" in v else {"val_mse_std": min(v["val_mse"])})   # the best checkpoint: the curve's lowest


def nullp():
    rec = {(c["target"], c["D"]): c for c in json.load(open(os.path.join(A, "data_saving/data/nullparent_readout.json")))["cells"]}
    for r in json.load(open(os.path.join(A, "data_saving/data/nullparent_runs.json"))):
        _, arm, t, d = r["note"].split()[:4]
        k = int(d[1:])
        yield dict(set="nullp", target=t, D=10 ** (k / 2), arm=arm, seed=42, run_dir=r["run_dir"], site="ccin2p3",
                   recorded={"test_mse_ln": rec[(t, round(10 ** (k / 2)))][arm]["test_mse"]})


def own_val(rid, idx):
    """the run's own best val_loss_no_reg (standardised mu MSE) from its RESULT_JSON log line, None for a failed run;
    only the line of its own trial index (site logs brings other runs' logs whose job id contains this one's, 2026-12-15)"""
    import re, subprocess
    p = subprocess.run(["site", "logs", rid, "-n", "100000"], capture_output=True, text=True)
    log = p.stdout
    # a log that could not be read is no failed run: raise, so the cell never loses its rebuild check silently
    if p.returncode != 0 or not log.strip():
        raise RuntimeError(f"site logs {rid}: exit {p.returncode}, {len(log)} chars: {p.stderr[-300:]}")
    own =[d for d in map(json.loads, re.findall(r"^RESULT_JSON (\{.*\})$", log, re.M)) if d.get("hp_idx") == idx]
    return own[0].get("val_loss") if own else None


def latest(runs_file, dedup=True):
    """A runs file's last submission per (target, arm, seed): a resubmission replaces the run it repeats (step 6: the
    18 fine-tunes refused at start by D746, resubmitted under --idx-add 3)"""
    f = os.path.join(HERE, "data", runs_file)
    rows = [r for r in json.load(open(f)) if r.get("rid")] if os.path.exists(f) else []   # a step not yet submitted
    if not dedup:   # step 2: an F rerun sits beside the blown run it repeats (both read, the blown one listed apart)
        return rows
    last = {}
    for r in rows:
        last[(r["target"], r["arm"], r["seed"])] = r
    return list(last.values())


def s2(runs_file="step2_runs.json", name="s2"):
    rec = {(c["target"], c["arm"]): c["recorded"] for c in dsave() if round(c["D"]) == 3162}
    f = os.path.join(HERE, "data", "cells.json")   # an ended run's own best does not change: its log is read once
    prev = {c["run_dir"]: c["recorded"].get("val_mse_std") for c in json.load(open(f)) if c["set"] == name} if os.path.exists(f) else {}
    for r in latest(runs_file, dedup=name in ("s6", "s10", "s11", "s13r", "s14r", "s15r", "s16r", "s17r", "s18r", "s21")):
        v = prev.get(r["run_dir"]) or own_val(r["rid"], r["idx"])
        src = {"S": "scr", "F": "ft"}.get(r["arm"])
        # the design's reproduction check (b b~ -> Z Z seed 42 of S and F, reruns included; t t~'s are new cells):
        # compared and reported by readout.py, never a reason to drop the cell
        repro = rec[(r["target"], src)] if name == "s2" and src and r["seed"] == 42 and r["target"] == "bbx_zz" else None
        yield dict(set=name, target=r["target"], D=3162.0, arm=f"{r['arm']}_t{r['idx']}", seed=r["seed"], run_dir=r["run_dir"],
                   site="ccin2p3", recorded={"val_mse_std": v} if v is not None else {}, repro=repro)


def s6():
    """step 6 (design 2026-12-14, amended): the five arms at the batch-searched step-3 picks, data/step6_runs.json; no
    run repeats its source trial (train_draw seed, D746 parent_shared for the fine-tune arms), so no reproduction check"""
    yield from s2("step6_runs.json", "s6")


def s10():
    """step 10 (design 2026-12-14): the step-7 b b~ -> Z Z picks (S, F) at seeds 42-44, data/step10_runs.json"""
    yield from s2("step10_runs.json", "s10")


def s11():
    """step 11: step 6's six arms on e+e- -> t t~ one loop at the step-7 picks, data/step11_runs.json"""
    yield from s2("step11_runs.json", "s11")


def s13r():
    """step 13's rerun rule: SP at the SP search's pick (trial 1099) seeds 42-44 beside step 11's S at trial 1915's HPs,
    data/step13r_runs.json = step11_runs.json's S rows + step13_runs.json (one file: collect_traj reads one per step)"""
    yield from s2("step13r_runs.json", "s13r")


def s2r():
    """step 4's corrected-target cell: the bests of the two full-batch t t~ one-loop searches re-run on today's pools"""
    sys.path.insert(0, HERE)
    import submit_step2 as sub
    for init, arm in (("ft", "ft"), ("scr", "scr")):
        idx = sub.best_idx("ee_ttbar_nlo", init)
        tr = json.load(open(os.path.join(A, "..", "sweeps_local", sub.sweep("ee_ttbar_nlo", init), "driver_state.json")))["trials"]
        v = next(x for x in (tr.values() if isinstance(tr, dict) else tr) if x.get("hp_idx") == idx)
        yield dict(set="s2r", target="ee_ttbar_nlo", D=3162.0, arm=arm, seed=42, run_dir=sub.trial_dir("ee_ttbar_nlo", init),
                   site="ccin2p3", recorded={"val_mse_std": v["val_loss"]})


def s2srch():
    """every observed trial of the two stage-2 b b~ -> Z Z searches at D = 3162: is the search's pick (lowest val MSE)
    the trial with the lowest median |ln|? (step 2's read: the fine-tune best by val MSE is 10x worse in the median
    than the fine-tune at scratch's HPs)"""
    for init in ("ft", "scr"):
        name = f"dsave_s2_{init}_bbx_zz_d7_t8500"
        tr = json.load(open(os.path.join(A, "..", "sweeps_local", name, "driver_state.json")))["trials"]
        for v in (tr.values() if isinstance(tr, dict) else tr):
            if v.get("status") == "observed" and v.get("val_loss") is not None:
                yield dict(set="s2srch", target="bbx_zz", D=3162.0, arm=f"{init}_t{v['hp_idx']}", seed=42,
                           run_dir=f"runs/{name}/trial_{v['hp_idx']:04d}", site="ccin2p3",
                           recorded={"val_mse_std": v["val_loss"]})


def search_trials(set_name, target, names, own_site=False):
    """every observed trial of the named searches (a <name>_002 continuation included), arm '<ft|scr>_t<idx>' (a
    step-14 width search: '<w>_t<idx>', w its sweep's width token, e.g. sd0p3611); own_site: the site the trial ran on
    (its driver_state), else CC, where earlier steps copied every trial dir"""
    for name in names:
        w = re.search(r"_s14_(w\w+?)_", name)
        init = w.group(1)[1:] if w else "ft" if "_ft_" in name else "sp" if "_spsrch" in name else "scr"
        for nm in (name, name + "_002"):
            f = os.path.join(A, "..", "sweeps_local", nm, "driver_state.json")
            if not os.path.exists(f):
                continue
            tr = json.load(open(f))["trials"]
            for v in (tr.values() if isinstance(tr, dict) else tr):
                if v.get("status") == "observed" and v.get("val_loss") is not None:
                    yield dict(set=set_name, target=target, D=3162.0, arm=f"{init}_t{v['hp_idx']}", seed=42,
                               run_dir=f"runs/{nm}/trial_{v['hp_idx']:04d}",
                               site=v.get("site", "ccin2p3") if own_site else "ccin2p3",
                               recorded={"val_mse_std": v["val_loss"]})


def s3():
    """step 3 (D649): every observed trial of the four batch-searched searches; the best by val_loss_no_reg is the
    design's read, every trial's median |ln| beside it (is the val-MSE pick the median's pick?)"""
    for tg in ("bbx_zz", "ee_ttbar_nlo"):
        yield from search_trials("s3", tg, [f"ftedge_s3_{i}_{tg}" for i in ("ft", "scr")])


def s2rsrch():
    """every observed trial of the two full-batch t t~ one-loop searches re-run on the corrected pools (step 4): the
    same question as s2srch on the target whose trials still have their predictions"""
    yield from search_trials("s2rsrch", "ee_ttbar_nlo", [f"ftedge_s2r_{i}_ee_ttbar_nlo" for i in ("ft", "scr")])


def s7():
    """step 7: every observed trial of the four searches under the settings in force (parent_shared, D685/D711/D738
    fixed, batch and lr searched); Jean Zay's trial dirs are copied to CC (site copy) so one CC job reads them all"""
    for tg in ("bbx_zz", "ee_ttbar_nlo"):
        yield from search_trials("s7", tg, [f"ftedge_s7_{i}_{tg}" for i in ("ft", "scr")])


def s13():
    """step 13: the step-7 scratch search (own standardization) and its re-run under the parent's target
    standardization (arm 'sp'), every observed trial of both, best against best"""
    yield from search_trials("s13", "ee_ttbar_nlo", ["ftedge_s7_scr_ee_ttbar_nlo", "ftedge_s13_spsrch_ee_ttbar_nlo"])


S14_WIDTHS = ("sd0p3611", "sd0p8938", "sd2p212", "sd5p474")   # sweep/sweep_config_ftedge_s14_w<w>_ee_ttbar_nlo.yaml


def s14():
    """step 14: the target-width dose at the target's own mean, one search per width (arm '<w>'), against the step-7
    scratch search (own standardization); the width trials are read on the site they ran on (Jean Zay)"""
    yield from search_trials("s14", "ee_ttbar_nlo", ["ftedge_s7_scr_ee_ttbar_nlo"])
    yield from search_trials("s14", "ee_ttbar_nlo", [f"ftedge_s14_w{w}_ee_ttbar_nlo" for w in S14_WIDTHS], own_site=True)


def s14r():
    """step 14's rerun rule: each width search's val-MSE pick at seeds 42-44 beside step 13r's S (trial 1915's HPs) and
    SP (the parent's mean and width, trial 1099), data/step14r_runs.json = step13r_runs.json + step14_runs.json"""
    yield from s2("step14r_runs.json", "s14r")


def s15r():
    """step 15: the fine-tune at the step-7 search's runner-up trial 655 (F655) at seeds 42-44 beside step 13r's S and SP
    and step 11's F, NatS, FatS; data/step15r_runs.json = step13r_runs.json + those step-11 rows + step15_runs.json"""
    yield from s2("step15r_runs.json", "s15r")


def s16r():
    """step 16: the head and body arms C (FatS control), LP, HR, SR, FZ at seeds 42-44 beside step 11's S, FatS and
    step 13r's SP; data/step16r_runs.json = those rows of step15r_runs.json + step16_runs.json"""
    yield from s2("step16r_runs.json", "s16r")


def s17r():
    """step 17 (step17_design.txt): LP, LPH0, LPH01, C, S, SP at seeds 42-44, all at one commit on CC; data/step17r_runs.json
    = the submitted rows of step17_runs.json"""
    yield from s2("step17r_runs.json", "s17r")


def s18r():
    """step 18 (step18_design.txt): LPmu, Cmu, Smu, SPmu (training.heterosc_mu_only=true) at seeds 42-44 on CC, beside
    step 17's LP, C, S, SP (the NLL references, same launch path); data/step18r_runs.json = step18_runs.json + those rows
    of step17r_runs.json"""
    yield from s2("step18r_runs.json", "s18r")


def s21():
    """step 21 (step21_design.txt revision 2): S, SPatS, SP, LP, C at 34000 steps, seeds 42-44 on CC,
    data/step21_runs.json; the 1x points are read from step 17's and step 11's reads"""
    yield from s2("step21_runs.json", "s21")


def s22c():
    """step 22 Part C (step22_design.txt revisions 4-5): the 18 continuations of step 21's S, SPatS (seeds 42-47), LP, C
    (42-44) from step 23320 to 34000, data/step22c_runs.json, the latest attempt per (arm, seed); their test medians at
    the continuation's own selection (seeded with the step-23320 validation, resume_seed_best)"""
    last = {}
    for r in json.load(open(os.path.join(HERE, "data", "step22c_runs.json"))):
        if r.get("rid"):
            last[(r["arm"], r["seed"])] = r
    for (arm, seed), r in sorted(last.items()):
        idx = int(re.search(r"trial_(\d+)", r["run_dir"]).group(1))
        yield dict(set="s22c", target="ee_ttbar_nlo", D=3162.0, arm=f"{arm}_t{idx}", seed=seed, run_dir=r["run_dir"],
                   site="ccin2p3", recorded={}, repro=None)


def s24():
    """step 24 (step24_design.txt): the continuations with the step's size exchanged, data/step24_runs.json; their test medians at
    the selected checkpoint, shown without a label (s24_read.py --test)"""
    for r in json.load(open(os.path.join(HERE, "data", "step24_runs.json"))):
        if r.get("rid"):
            yield dict(set="s24", target="ee_ttbar_nlo", D=3162.0, arm=f"{r['arm']}_t{re.search(r'trial_([0-9]+)', r['run_dir']).group(1)}", seed=r["seed"],
                       run_dir=r["run_dir"], site="ccin2p3", recorded={}, repro=None)


def s27():
    """step 27 (step27_design.txt): A, the continuations from step 3540, and B, the runs from step 0; s27_read.py"""
    for f in ("step27c_runs.json", "step27_runs.json"):
        for r in json.load(open(os.path.join(HERE, "data", f))):
            if r.get("rid"):
                yield dict(set="s27", target="ee_ttbar_nlo", D=3162.0, arm=f"{r['arm']}_t{r['run_dir'].rsplit('_', 1)[1]}", seed=r["seed"],
                           run_dir=r["run_dir"], site="ccin2p3", recorded={}, repro=None)


def s26():
    """step 26 A (step26_design.txt): SPatS and LP with the pool's 25 hull events in the seed's draw; s26_read.py"""
    p = os.path.join(HERE, "data", "step26_runs.json")
    for r in json.load(open(p)) if os.path.exists(p) else []:
        if r.get("rid"):
            yield dict(set="s26", target="ee_ttbar_nlo", D=3162.0, arm=f"{r['arm']}_t{r['run_dir'].rsplit('_', 1)[1]}", seed=r["seed"],
                       run_dir=r["run_dir"], site="ccin2p3", recorded={}, repro=None)


def s22b():
    """step 22 Part B (step22_design.txt): SP* (the search's pick trial 1706, seeds 42-47), LP at SP*'s HPs (42-44)
    and the control SPc (step 21's SP pick, lr x 0.393, 42-47): the submitted rows (rid set) of data/step22_runs.json; their test medians at theta_sel"""
    for r in json.load(open(os.path.join(HERE, "data", "step22_runs.json"))):
        if r.get("rid") and r["arm"] in ("SPs", "LPs", "SPc"):
            idx = int(re.search(r"trial_(\d+)", r["run_dir"]).group(1))
            yield dict(set="s22b", target="ee_ttbar_nlo", D=3162.0, arm=f"{r['arm']}_t{idx}", seed=r["seed"],
                       run_dir=r["run_dir"], site="ccin2p3", recorded={}, repro=None)


def s22srch():
    """step 22 Part B: every observed trial of the 34000-step search at the parent's standardization: is its pick (lowest
    validation loss) the trial with the lowest median |ln|? (words-check 2026-12-22, item 4)"""
    yield from search_trials("s22srch", "ee_ttbar_nlo", ["ftedge_s22_spsrch34k_ee_ttbar_nlo"])


def s23srch():
    """step 23: every observed trial of the second 34000-step search, between the first one's learning rates (s23_gate.py)"""
    yield from search_trials("s23srch", "ee_ttbar_nlo", ["ftedge_s23_spsrchmid34k_ee_ttbar_nlo"])


def s23():
    """step 23 (step23_design.txt): SP at seeds 45-47 (data/step23_runs.json), H, M and LP at H's HPs (data/step23b_runs.json); s23_read.py"""
    for f in ("step23_runs.json", "step23b_runs.json"):
        for r in json.load(open(os.path.join(HERE, "data", f))):
            if r.get("rid"):
                yield dict(set="s23", target="ee_ttbar_nlo", D=3162.0, arm=f"{r['arm']}_t{r['idx']}", seed=r["seed"], run_dir=r["run_dir"],
                           site="ccin2p3", recorded={}, repro=None)


def s31():
    """step 31 (step31_design.txt): S, SP, LP on one-loop t t~ at 1000 and 10^4 events, and the five arms on one-loop b b~ -> Z Z; s31_read.py"""
    p = os.path.join(HERE, "data", "step31_runs.json")
    for r in json.load(open(p)) if os.path.exists(p) else []:
        if r.get("rid"):
            yield dict(set="s31", target="ee_ttbar_nlo" if r["part"] == "C" else "bbx_zz_nlo", D={"d3": 1000.0, "d4": 10000.0}.get(r["arm"].split()[-1], 3162.0),
                       arm=f"{r['arm'].replace(' ', '_')}_t{r['idx']}", seed=r["seed"], run_dir=r["run_dir"], site="ccin2p3", recorded={}, repro=None)


def s32():
    """step 32 (step32_design.txt): every arm on one-loop b b~ -> Z Z; s32_read.py"""
    p = os.path.join(HERE, "data", "step32_runs.json")
    for r in json.load(open(p)) if os.path.exists(p) else []:
        if r.get("rid"):
            yield dict(set="s32", target="bbx_zz_nlo", D=3162.0, arm=f"{r['arm']}_t{r['idx']}", seed=r["seed"], run_dir=r["run_dir"], site="ccin2p3", recorded={}, repro=None)


if __name__ == "__main__":
    rows = list(dsave()) + list(restart()) + list(zng4g()) + list(nullp()) + list(s2()) + list(s6()) + list(s2r()) + list(s2srch()) + list(s3()) + list(s2rsrch()) + list(s7()) + list(s10()) + list(s11()) + list(s13()) + list(s13r()) + list(s14()) + list(s14r()) + list(s15r()) + list(s16r()) + list(s17r()) + list(s18r()) + list(s21()) + list(s22c()) + list(s22b()) + list(s22srch()) + list(s23srch()) + list(s23()) + list(s24()) + list(s27()) + list(s26()) + list(s31()) + list(s32())
    json.dump(rows, open(os.path.join(HERE, "data", "cells.json"), "w"), indent=0)
    from collections import Counter
    print(len(rows), Counter((r["set"], r["site"]) for r in rows))
