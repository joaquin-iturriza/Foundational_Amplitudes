"""Run lines of loop_r's matched tests (plan loop_r steps 2, 3 and 5) for scripts/job_seed_batch.sh: each scratch V/B
cell's best HPs (analysis/loop_transfer_uudd/data/vb_widened_bests.json, arm scrvb) rerun per arm and seed, one run
per chunk file (one job per run, so a batch finishes in one wave). The arm's overrides are the only difference;
data.diagram_skip_loop_lines=false keeps the masks the baselines' searches ran with (step 11's switch).
Step 3 (soft-current arm) reads each lr_kfac search's best trial by val_loss_no_reg from its local drive state
(sweeps_local/<sweep>/driver_state.json) and keeps the config's own loop-line masks; a search still running is skipped.
    python3 analysis/loop_r/matched_runs.py --step 2|3|5 --out analysis/loop_r/chunks [--only <sweep> ...]
"""
import argparse, json, os, re
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BESTS = os.path.join(ROOT, "analysis/loop_transfer_uudd/data/vb_widened_bests.json")
SEEDS = (42, 43, 44)
KL = ["data.target_loop_factor=true", "data.target_loop_factor_forward=true", "data.target_loop_factor_soft_x0=0.7",
      "data.target_loop_line=true"]
SU = ["data.target_loop_subtract=U", "data.target_loop_factor_forward=true", "data.target_loop_factor_soft_x0=0.7"]
SL = ["data.target_loop_subtract=line", "data.target_loop_factor_forward=true", "data.target_loop_factor_soft_x0=0.7"]
STEPS = {   # step: (processes, {arm: overrides}); the V/B arm of step 2 is step 5's control too
    "2": (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"),
          {"vb": [], "vbk": ["data.target_loop_factor=true", "data.target_loop_factor_forward=true"]}),
    # step 2's V/B baseline rerun with TF32 off (D829/D830): the precision-matched control of the K-arm lr search
    # (u u~ -> d d~'s control is step 5's lr_m5_vb_*, the same lines: not trained twice, repo-reviewer 2026-12-05)
    "2t": (("uubar_ZZ_nlo", "gg_ttbar_nlo"), {"vb": []}),
    # step 5's V/B control is rerun beside its arm: step 2's V/B runs trained with TF32 on, new runs go without (D829, D830)
    "5": (("uubar_ddbar_qcdborn_nlo",), {"vb": [], "vbthr": ["data.loop_threshold_inputs=true"]}),
    # step 12 (Joaquin 2026-12-05 on KIT's gain): step 2's D_train 10^4 pairs at float64, TF32 off (D829), KIT's precision
    "2d": (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"),
           {"vb": ["training.dtype=float64", "training.allow_tf32=false"],
            "vbk": ["data.target_loop_factor=true", "data.target_loop_factor_forward=true", "training.dtype=float64",
                    "training.allow_tf32=false"]}),
    # step 13 (step 5's NO branch): the threshold arm's own lr-search bests at 3 seeds; the input, TF32 off and the
    # loop-line masks are in the search configs' fixed_params, so the arm adds no override
    "13": (("uubar_ddbar_qcdborn_nlo",), {"vbthr": []}),
    # step 3 Part C's control: Part A's V/B bests (trained TF32 on) rerun at TF32 off (D829, the config default), seed 42
    "3t": (("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), {"vb": []}),
    "3": (("uubar_Zg_nlo", "v4_epem_ccxg_nlo"),
          {"vb": [], "vbk": ["data.target_loop_factor=true"],
           "vbks": ["data.target_loop_factor=true", "data.target_loop_factor_soft_x0=0.7"]}),
    # step 15 (step 14 part B, kterms_forms.json): K_L = sqrt(1 + (c + aU)^2), c and a fitted per process on its train
    # rows, U with every term as part B read it (forward logs, soft current at x0 = 0.7), at each V/B cell's best HPs;
    # controls lr_m5_vb (d d~) and lr_m2t_vb (Z Z, g g -> t t~), TF32 off; 15s reruns its V/B control at 3 seeds
    "15": (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), {"vbkl": KL}),
    "15s": (("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), {"vb": [], "vbkl": KL}),
    # step 2's next attempt (design rev 1 of 2026-12-06 02:24): K_mix's own lr-search bests at 3 seeds, d4-d6 (D839);
    # K_mix, TF32 off and the loop-line masks are in the search configs' fixed_params, so the arm adds no override
    "2m": (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), {"vbkmix": []}),
    # the TF32-off V/B controls of Z Z and g g -> t t~ at d7, d8 (lr_m2t_vb covers d4-d6)
    "15c": (("uubar_ZZ_nlo", "gg_ttbar_nlo"), {"vb": []}),    # step 16 (step 14 part B's subtraction): T = V/B - U (vbsu) and T = V/B - (c + sum_k a_k U_k) (vbsl, fitted on the
    # run's train rows), U as step 15's (forward logs, soft current at x0 = 0.7 on the q q~ g Borns), at each V/B cell's
    # best HPs, d4-d8, both arms on every pool (Z Z's line arm too, though its truth proxy read worse); controls as step 15's
    "16": (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo"), {"vbsu": SU, "vbsl": SL}),
    "16s": (("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), {"vbsu": SU, "vbsl": SL}),
}
# step 17 (step 15's level/NO branch): K_L at its own lr-search bests, 3 seeds, d4-d6 (D839); K_L, TF32 off and the
# loop-line masks are in the search configs' fixed_params, so the arm adds no override
STEPS["17"] = (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo"), {"vbklo": []})
STEPS["17s"] = (("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), {"vbklo": []})
# step 20 (step 16's level branch): the subtraction arms at their own lr-search bests, 3 seeds, d4-d6 (D839); the target,
# TF32 off and the loop-line masks are in the search configs' fixed_params, so the arms add no override
# step 21 (D860 kept V/B - U only): V/B - U on g g -> t t~ at the V/B bests, d4-d8, as step 16
STEPS["21"] = (("gg_ttbar_nlo",), {"vbsu": SU})
STEPS["20u"] = (("uubar_ZZ_nlo",), {"vbsuo": []})
# step 23 (plan loop_r step 17, step 21's level branch): V/B - U on g g -> t t~ at its own lr-search bests, d4-d6, 3 seeds
STEPS["23"] = (("gg_ttbar_nlo",), {"vbsuo": []})
STEPS["20l"] = (("uubar_ZZ_nlo",), {"vbslo": []})
STEPS["20s"] = (("uubar_Zg_nlo",), {"vbslo": []})
# step 16's Z Z extra seeds (2 SE 0.51 at 3 seeds cannot resolve the proxy's ~0.37): both arms and their V/B control
# at seeds 45-49, so every added seed is a (D, seed) pair
STEPS["16z"] = (("uubar_ZZ_nlo",), {"vb": [], "vbsu": SU, "vbsl": SL})
# step 22 (plan loop_r step 16, Joaquin 2026-12-07: "Why would U leave the single logs out?"): V/B - U_full, U_full = step
# 16's U plus the I-operator's single logs at mu^2 = s_hat (loop_factor single_logs), at the V/B bests, d4-d8, against
# step 16's V/B - U runs (same lines but the flag)
SUF = SU + ["data.target_loop_factor_single_logs=true"]
# (u u~ -> Z Z not run: its only massless coloured pair is the beams, s_12 = s_hat, so U_sl = 0 and the target is step 16's)
STEPS["22"] = (("uubar_ddbar_qcdborn_nlo",), {"vbsuf": SUF})
STEPS["22s"] = (("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), {"vbsuf": SUF})
# step 9 (plan loop_r step 9, D828 on V/B - U per D946): the u u~ -> d d~ g transfer target from scratch, V/B - U and
# its V/B control both rerun here (the searches' own seed-42 trials drew the pool's first rows, a rerun draws by its
# seed), at the D820 scratch searches' bests (scrvbpropsrch, d4-d8); the fine-tune arms are m9_submit.sh's
STEPS["9"] = (("uubar_ddbarg_qcdborn_nlo",), {"vb": [], "vbsu": SU})
EXCL = set()   # (step, arm, process) not run


KONLY = {"23": (4, 5, 6), "17": (4, 5, 6), "17s": (4, 5, 6), "20u": (4, 5, 6), "20l": (4, 5, 6), "20s": (4, 5, 6), "2d": (8,), "3t": (4, 5, 6), "2m": (4, 5, 6), "15c": (7, 8)}   # steps run at some D_train only (3t: the short cells first, D839; 15c: d7, d8)
# runs that exist under another step's name with the same run line: 15s's V/B at seed 42 for d4-d6 is lr_m3t_vb_*_s42
SKIP = {("15s", "vb", 42, 4), ("15s", "vb", 42, 5), ("15s", "vb", 42, 6)}
SEEDS_OF = {"3t": (42,), "16z": (45, 46, 47, 48, 49)}   # steps run at some seeds only


def kfac_bests(only, glob_="sweep_config_lr_kfac_scrvb*.yaml", tag="scrvb"):
    """The lr_kfac V/B searches' bests in vb_widened_bests.json's shape; a search not yet at its n_trials is skipped."""
    import glob
    out = []
    for cfg in sorted(glob.glob(os.path.join(ROOT, "sweep", glob_))):
        sweep = os.path.basename(cfg)[len("sweep_config_"):-len(".yaml")]
        if only and sweep not in only:
            continue
        st = json.load(open(os.path.join(ROOT, "sweeps_local", sweep, "driver_state.json")))["trials"].values()
        obs = [t for t in st if t.get("status") == "observed" and t.get("val_loss") is not None]
        if len(obs) < yaml.safe_load(open(cfg))["n_trials"]:
            print("skip", sweep, len(obs), "observed")
            continue
        b = min(obs, key=lambda t: t["val_loss"])
        out.append({"arm": "scrvb", "target": re.split(re.escape(tag) + "(?:16k)?_", sweep)[1].rsplit("_d", 1)[0],
                    "k": int(sweep.rsplit("_d", 1)[1]), "sweep": sweep,
                    "lr": b["hp"]["training.lr"], "batchsize": b["hp"]["training.batchsize"]})
    return out

def k_configs(tag="scrvbk", flags=("data.target_loop_factor", "data.target_loop_factor_forward"), procs=STEPS["2"][0],
              what="target V/(BK) (loop_factor.py, forward term on)", step="2", bests=None, pins=None, name_fmt=None):
    """Step 2's K-arm lr searches (feature rule: the same sweep, best against best): each cell's V/B baseline search
    (vb_widened_bests.json's sweep: scrvb at d4-d6, the 16000-step scrvb16k at d7/d8, D760) copied whole, renamed
    ltumk_shstd_scrvbk_<proc>_d<k>, with only the K flags, the loop-line masks the baselines ran with and TF32 off
    (D829) added to fixed_params."""
    flags = flags if isinstance(flags, dict) else {f: "'true'" for f in flags}
    pins = {"data.diagram_skip_loop_lines": "'false'", "training.allow_tf32": "'false'"} if pins is None else pins
    add = ["  %s: %s" % kv for kv in {**flags, **pins}.items()]
    for b in (bests if bests is not None else json.load(open(BESTS))):
        if b["arm"] != "scrvb" or b["target"] not in procs:
            continue
        src = os.path.join(ROOT, "sweep", "sweep_config_%s.yaml" % b["sweep"])
        name = name_fmt(tag, b) if name_fmt else "ltumk_shstd_%s_%s_d%d" % (tag, b["target"], b["k"])
        lines = open(src).read().splitlines()
        assert sum(l.startswith("sweep_name:") for l in lines) == 1 and lines.count("fixed_params:") == 1, src
        lines = [("sweep_name: " + name) if l.startswith("sweep_name:") else l for l in lines]
        i = lines.index("fixed_params:") + 1
        lines[i:i] = add
        hdr = "# loop_r step %s: the arm's lr search, %s copied with %s, TF32 off (D829)" % (step, os.path.basename(src), what)
        open(os.path.join(ROOT, "sweep", "sweep_config_%s.yaml" % name), "w").write("\n".join([hdr] + lines) + "\n")
        c, d = yaml.safe_load(open(src)), yaml.safe_load(open(os.path.join(ROOT, "sweep", "sweep_config_%s.yaml" % name)))
        d.pop("sweep_name"), c.pop("sweep_name")
        for k, v in {**flags, **pins}.items():   # a source key of the same name would override the pin silently
            assert d["fixed_params"][k] == yaml.safe_load(v), f"{name}: {k} is {d['fixed_params'][k]!r}, not the pin {v}"
        for k in tuple(flags) + tuple(pins):
            if k not in c["fixed_params"]:
                d["fixed_params"].pop(k)
        assert c == d, f"{name} differs from {b['sweep']} beyond the arm's flags"
        print(name, "<-", b["sweep"])


if __name__ == "__main__" and os.environ.get("KCONFIGS"):
    k_configs()
    raise SystemExit
if __name__ == "__main__" and os.environ.get("PARTC"):   # step 3 Part C: each K arm's own copy of Part A's V/B search
    for tag, fl, what in (("vbk", {"data.target_loop_factor": "'true'"}, "target V/(BK), K from U_dl"),
                          ("vbksoft", {"data.target_loop_factor": "'true'", "data.target_loop_factor_soft_x0": "0.7"},
                           "target V/(BK_soft), U_dl plus the switched soft-current term at x0 = 0.7")):
        # Part A ran at the config's loop-line masks (null: on), so only TF32 off (D829) is pinned
        k_configs(tag, fl, STEPS["3"][0], what, "3 Part C", bests=kfac_bests(None), pins={"training.allow_tf32": "'false'"},
                  name_fmt=lambda tag, b: b["sweep"].replace("lr_kfac_", "lr_kfac_%s_" % tag))
    raise SystemExit
if __name__ == "__main__" and os.environ.get("KMIX"):   # step 2's K-arm searches with K_mix: dl, fwd switched (D838)
    k_configs(flags={"data.target_loop_factor": "'true'", "data.target_loop_factor_forward": "'true'",
                     "data.target_loop_factor_switch": "'[dl,fwd]'"},
              what="target V/(BK_mix) (Coulomb, Sudakov unswitched; double log, forward switched)")
    raise SystemExit
if __name__ == "__main__" and os.environ.get("KLCONFIGS"):   # step 17 (step 15's level/NO branch): K_L's own lr searches, d4-d6 (D839)
    KLF = {"data.target_loop_factor": "'true'", "data.target_loop_factor_forward": "'true'",
           "data.target_loop_factor_soft_x0": "0.7", "data.target_loop_line": "'true'"}
    what = "target V/(BK_L), K_L = sqrt(1+(c+aU)^2) fitted on the run's train rows"
    k_configs("scrvbkl", KLF, ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo"), what, "17",
              bests=[b for b in json.load(open(BESTS)) if b["k"] in (4, 5, 6)])
    k_configs("vbkl", KLF, STEPS["3"][0], what, "17", bests=[b for b in kfac_bests(None) if b["k"] in (4, 5, 6)],
              pins={"training.allow_tf32": "'false'"},
              name_fmt=lambda tag, b: b["sweep"].replace("lr_kfac_", "lr_kfac_%s_" % tag))
    raise SystemExit
if __name__ == "__main__" and os.environ.get("THRCONFIGS"):   # step 13: step 5's threshold-input arm, best against best
    k_configs("scrvbthr", ("data.loop_threshold_inputs",), STEPS["5"][0], "the threshold input s - 4 m_t^2 (data.loop_threshold_inputs)", "13")
    raise SystemExit

ap = argparse.ArgumentParser()
ap.add_argument("--step", choices=STEPS, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
procs, arms = STEPS[a.step]
os.makedirs(a.out, exist_ok=True)
n = 0
BEST_SRC = {"3": lambda: kfac_bests(a.only), "3t": lambda: kfac_bests(a.only), "15s": lambda: kfac_bests(a.only), "16s": lambda: kfac_bests(a.only), "22s": lambda: kfac_bests(a.only),
            "13": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbthr_*.yaml", "scrvbthr"),
            "17": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbkl_*_d[456].yaml", "scrvbkl"),
            "17s": lambda: kfac_bests(a.only, "sweep_config_lr_kfac_vbkl_scrvb_*_d[456].yaml"),
            "2m": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbk_*_d[456].yaml", "scrvbk"),
            "20u": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbsu_uubar_*_d[456].yaml", "scrvbsu"),
            "23": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbsu_gg_*_d[456].yaml", "scrvbsu"),
            "20l": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbsl_*_d[456].yaml", "scrvbsl"),
            "20s": lambda: kfac_bests(a.only, "sweep_config_lr_kfac_vbsl_scrvb_*_d[456].yaml"),
            "9": lambda: kfac_bests(a.only, "sweep_config_ltumk_shstd_scrvbpropsrch*_uubar_ddbarg_qcdborn_nlo_d*.yaml", "scrvbpropsrch")}
for b in (BEST_SRC[a.step]() if a.step in BEST_SRC else json.load(open(BESTS))):
    if b["arm"] != "scrvb" or b["target"] not in procs or (a.step in KONLY and b["k"] not in KONLY[a.step]):
        continue
    cfg = "sweep/sweep_config_%s.yaml" % b["sweep"]
    steps = yaml.safe_load(open(os.path.join(ROOT, cfg)))["fidelity_schedule"]["t_steps"][0]
    for arm, ovr in arms.items():
        if (a.step, arm, b["target"]) in EXCL:
            continue
        for s in SEEDS_OF.get(a.step, SEEDS):
            if (a.step, arm, s, b["k"]) in SKIP:
                continue
            name = "lr_m%s_%s_%s_d%d_s%d" % (a.step, arm, b["target"], b["k"], s)
            hp = ["training.lr=%r" % b["lr"], "training.batchsize=%s" % b["batchsize"], "seed=%d" % s] \
                + ([] if a.step in BEST_SRC else ["data.diagram_skip_loop_lines=false"]) + ovr
            with open(os.path.join(a.out, name + ".txt"), "w") as f:
                f.write(" ".join([cfg, name, str(steps)] + hp) + "\n")
            n += 1
print(n, "run lines in", a.out)
