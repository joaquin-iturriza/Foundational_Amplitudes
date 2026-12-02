"""preproc_settle: every new run of the passed design (2026-11-29T09:48, signed one-loop revision), one submission each.

Each run is its setting's base config.yaml plus only the design's arm keys (and the protocol keys its job script sets
for every run of that script: scripts/job_kit.sh, scripts/job_catalog_v3_short.sh PRE_ARM). Fine-tunes take the
ftfix convention of job_kit.sh A_ft: the base is the arm's own parent (its model and target keys), target stats own,
lr_scale 0.1 at the parent's lr (KIT_LR_SCALE, revision 18b); their from-scratch controls are mode A on the setting's from-scratch base at the same
lr, so fine-tune and control share one working point.

    python3 analysis/preproc_settle/launch.py recipe            # write the q qbar g held-out catalog recipe
    python3 analysis/preproc_settle/launch.py list [--wave W]   # the runs (W: smoke, parents, ft)
    python3 analysis/preproc_settle/launch.py submit --wave W [--only <name substring>] [--dry]
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 43
KIT_LR = 0.01251006        # trial 1831's, the KIT bases' (emis_matched config.yaml)
CAT_LR = 0.004997423       # FA-ccin2p3-804a65bc's config.yaml (the Muon search best)
ZNG_LR = 0.001             # Suprio's protocol, FA-ccin2p3-b988a809's config.yaml
KIT_BASE = {"uug": "runs/kit/kit_A_ee_uug_me2_n100000_t1831_hpo_emis_matched",
            "uugg": "runs/kit/kit_A_ee_uugg_me2_n100000_t1831_hpo_emis_matched"}
ZNG_BASE = "runs/kit/kit_A_uq_zg_me2_n500000_t200000_suprio_protocol"
SLIM_BASE = "analysis/preproc_settle/zng_slim_base"   # b988a809's config.yaml with the L-GATr-slim model block
ZNG_DS = ["kit_uq_zg__me2", "kit_uq_zgg__me2", "kit_uq_zggg__me2", "kit_uq_zgggg__me2"]
CAT_DIR = "runs/catalog_v4_long/v4_het_default25_w8_x1_pre_"

# default sites follow the design's layout; the site of a submission is site pick's (submit --to <site>): Jean Zay's
# checkout could not be synced on 2026-11-29 (bundle streams time out at the relay), so its runs go where pick allots
# the arm keys, against a base whose target is A1 (emission scales + coupling orders: data.target_physics_factor true)
_ASYM = ["++model.input_asym_factor=true"]
_COMB = _ASYM + ["++model.input_asym_regular_target=emission"]
_LAP = ["++training.heterosc_dist=laplace"]
# the factor off (A0, A3, L3) takes coupling orders off with it: they act through the factor (experiment.py asserts),
# and the catalog and Z+ng bases set both; the KIT bases have orders off already
_NOFAC = ["++data.target_physics_factor=false", "++data.target_physics_orders=false"]
ARM = {
    "A0": _NOFAC,
    "A1": [],
    # Suprio's T' (experiment._antenna_log): dim_ref shat, dim_only, orders and iden on, minus log R
    "A2": ["++data.target_physics_antenna=true", "++data.target_physics_dim_ref=shat", "++data.target_physics_dim_only=true",
           "++data.target_physics_orders=true", "++data.target_physics_iden=true"],
    "A3": _NOFAC + _ASYM,
    "A4": _COMB,
    "A5a": ["++data.target_physics_iden=true"],
    "A5b": ["++data.target_propagators=true"],
    "A6": _COMB + ["++data.target_physics_iden=true", "++data.target_propagators=true"],
    "L1": _LAP,
    "L3": _NOFAC + _ASYM + _LAP,
    # the compartmentalised combination (revision 11a, the SPLIT outcome of 2026-11-30): the asymptotic factor (dipoles,
    # won phase space) with its regular part in the hybrid's units: s_hat's shape within a process (the plain target's
    # on a fixed-energy or 2->2 process, A0 won the bulk) plus the emission scales' per-process mean c_p and the
    # coupling orders (A1's level, won legs); no loop factor (A5c lost). KIT and t tbar: identical to A3 (F constant)
    "A7": _COMB + ["++data.target_physics_hybrid=true", "++data.target_physics_dim_ref=shat"],
}
VOB = ["++data.target_over_born=true"]   # A5c (from the A1 parent) and A6 on loops (from the A6 parent, terms off)
INITIAL = ["++model.input_asym_initial=true"]   # Z+ng: q qbar beams, Catani-Seymour's initial-state dipoles

KIT_ARMS = ["A0", "A1", "A2", "A3", "A4", "L1", "L3"]            # A5a, A5b = A1 and A6 = A4 on one fixed process
KIT_REUSED = {"A0", "A1", "A3"}                                    # at 1e5: trials 1918/0798, emis_matched, asym_cont
TT_ARMS = ["A0", "A1", "A2", "A3", "A4", "L1", "L3"]   # A2 from revision 11c (antenna on every process)
CAT_ARMS = ["A0", "A1", "A2", "A3", "A4", "A5a", "A5b", "A6", "L1", "L3", "A7"]   # A2: revision 11c
ZNG_ARMS = ["A0", "A1", "A2", "A3", "A4", "A5a", "A6", "L1", "L3", "A7"]  # A5b = A1: no s-channel resonance


# Z+ng fine-tunes and their from-scratch controls validate every 2% of their 49 / 489 steps (the H5 fine-tunes'
# cadence): the inherited Suprio-protocol validate_every_n_steps 1000 gave them no validation at all, so no checkpoint
# selection (the design's early stopping on val_loss_no_reg) and no curve (FA-ccin2p3-0e572400, 2026-11-30)
ZNG_FT_VAL = ["training.validate_frac=0.02"]


def zng_keys(arm):
    ks = list(ARM[arm])
    if arm == "A6":
        ks = [k for k in ks if "target_propagators" not in k]
    return ks + (INITIAL if "++model.input_asym_factor=true" in ks else [])


def kit_run(name, site, ds, n, t, mode, keys, lr, hours, wave, env=None, extra_ds=(), parent=None):
    env = dict(env or {})
    keys = list(keys)
    if mode == "A_ft":   # one fine-tune lr rule for every setting: 0.1 of the parent's lr (sec:kit-heldout's clean scale,
        # the fair-NLO ladder's 0.109 / 0.126), offshell stats own as the ftfix runs
        env["KIT_LR_SCALE"] = "0.1"
        keys.append("fine_tune.offshell_stats=own")
    if extra_ds:
        env["KIT_EXTRA_DS"] = " ".join(extra_ds)
    return dict(name=name, site=site, script="scripts/job_kit.sh", env=env, hours=hours, wave=wave, parent=parent,
                args=[ds, str(n), str(t), mode, "tag=" + name, "training.lr=%g" % lr, "seed=%d" % SEED] + keys)


def cat_run(arm, wave, smoke=False, seed=SEED, tag=None):
    tag = tag or arm.lower()
    env = {"LONG_HEADS": "8", "LONG_FACTOR": "1", "PRE_ARM": tag, "PRE_KEYS": " ".join(ARM[arm]), "PRE_SEED": str(seed)}
    if smoke:
        env["PRE_SMOKE"] = "1"
    # hours 4.73 = 1.25 x 3.78 h, the longest of the ten finished cat_* walls (registry running-to-finished, 3.48-3.78 h; FA-ccin2p3-da147c8e..)
    # smoke hours 1.6 = 1.25 x 1.29 h: the A2 catalog smoke ran 2.70 h (FA-ccin2p3-0b070ec4), 1.66 h of it 2311 zero-shot
    # probes at 2.59 s; the reader now builds the model once, 0.40 s per probe (A/B FA-ccin2p3-3b2f9044): 1.03 + 0.26 h
    return dict(name=("smoke_cat_" if smoke else "cat_") + tag, site="jeanzay", script="scripts/job_catalog_v3_short.sh",
                env=env, hours=1.6 if smoke else 4.73, wave=wave, parent=None, args=["v4_het_default25"])


def h5_run(name, parent, d, mode, keys=(), seed=SEED, smoke=False):
    """A catalog H5 one-loop run (scripts/job_pre_h5.sh): fine-tuned from the catalog parent `parent` or from scratch on
    its config, D_ft events per class of the 28 one-loop held-out classes, 50 epochs at the parent's batch."""
    env = {"PRE_H5_STEPS": "50"} if smoke else {}
    return dict(name=name, site="ccin2p3", script="scripts/job_pre_h5.sh", env=env, hours=0.3 if smoke else 0.25,
                wave="smoke" if smoke else "ft", parent=parent if mode == "ft" else None,
                args=[parent, str(d), mode, name, "seed=%d" % seed] + list(keys))


# A6 on a one-loop target (the passed design's FIX): V/B fine-tuned from the A6 parent with every asymptotic term off,
# the constants (iden) and Breit-Wigner factors (propagators) off too, as V/B divides them out: it differs from A5c
# (V/B from the A1 parent) only in its parent
VOB_A6 = VOB + ["++data.target_physics_iden=false", "++data.target_propagators=false"]


def runs():
    R = []
    # --- KIT from scratch at 1e5 and the data ladder 1e4, 1e6 (CC), base the process's emis_matched config; the top
    # rung trains on all of bulk_train (1e6) and validates on the last 1e5 of bulk_test (KIT_VALTEST, revision 11a)
    for p in ("uug", "uugg"):
        for n in (10000, 100000, 1000000):
            for a in KIT_ARMS:
                if n == 100000 and a in KIT_REUSED:
                    continue
                R.append(kit_run("pre_%s_n%d" % (a, n), "ccin2p3", "kit_ee_%s__me2" % p, n, 1831, "A", ARM[a], KIT_LR,
                                 0.45, "parents", env={"KIT_PARENT": KIT_BASE[p], **({"KIT_VALTEST": "1"} if n == 1000000 else {})}))
    # --- t tbar tree parents (CC), base the u ubar g emis_matched config
    for a in TT_ARMS:
        R.append(kit_run("pre_tt_" + a, "ccin2p3", "kit_ee_tt__born", 100000, 1831, "A", ARM[a], KIT_LR, 0.45, "parents",
                         env={"KIT_PARENT": KIT_BASE["uug"]}))
    # --- t tbar one-loop fine-tunes and their from-scratch controls at D_ft 1e3, 1e4, 8500 steps (CC)
    # the parents that ran as _r2 (FA-lxplus-d894521f A1, -229435be A3, -cbca5942 A4; their first runs failed)
    tt_par = lambda a: "runs/kit/kit_A_ee_tt_born_n100000_t1831_pre_tt_%s%s_seed%d" % (
        a, "_r2" if a in ("A1", "A3", "A4") else "", SEED)
    for d in (1000, 10000):
        for a, pa, ks in [(a, a, ARM[a]) for a in TT_ARMS] + [("A5c", "A1", VOB), ("A6", "A4", ARM["A4"] + VOB)]:
            R.append(kit_run("pre_ttloop_ft_%s_d%d" % (a, d), "ccin2p3", "kit_ee_tt__virt_finite", d, 8500, "A_ft", ks,
                             KIT_LR, 0.14, "ft", env={"KIT_PARENT": tt_par(pa)}, parent=tt_par(pa)))
            R.append(kit_run("pre_ttloop_scr_%s_d%d" % (a, d), "ccin2p3", "kit_ee_tt__virt_finite", d, 8500, "A",
                             ARM[pa] + (VOB if a in ("A5c", "A6") else []), KIT_LR, 0.14, "ft",
                             env={"KIT_PARENT": KIT_BASE["uug"]}))
    # --- catalog cell with every q qbar g class held out (Jean Zay), the 9 arms and the seed-44 twin of A1
    for a in CAT_ARMS:
        R.append(cat_run(a, "parents"))
    R.append(cat_run("A1", "parents", seed=44, tag="a1_seed44"))
    # --- KIT fine-tunes from the catalog parents (Jean Zay), 1e5, 1831 steps, at the parent's lr
    for a in CAT_ARMS:
        for p in ("uug", "uugg"):
            par = CAT_DIR + a.lower()
            R.append(kit_run("pre_catft_%s" % a, "jeanzay", "kit_ee_%s__me2" % p, 100000, 1831, "A_ft", ARM[a], CAT_LR,
                             0.50, "ft", env={"KIT_PARENT": par}, parent=par))
    # --- catalog H5 one-loop fine-tunes from the catalog parents and from scratch on their configs, D_ft 1e3, 1e4 per
    # class: the 9 arms (A6 on loops = V/B from the A6 parent), A5c (V/B from the A1 parent), the seed-44 twin's two
    for d in (1000, 10000):
        for a, pa, ks in [(a, a, VOB_A6 if a == "A6" else []) for a in CAT_ARMS] + [("A5c", "A1", VOB)]:
            par = CAT_DIR + pa.lower()
            R.append(h5_run("pre_h5ft_%s_d%d" % (a.lower(), d), par, d, "ft", ks))
            R.append(h5_run("pre_h5scr_%s_d%d" % (a.lower(), d), par, d, "scratch", ks))
        R.append(h5_run("pre_h5ft_a1_seed44_d%d" % d, CAT_DIR + "a1_seed44", d, "ft", seed=44))
    # --- Z+ng joint parents n<=k (lxplus), Suprio's protocol on FA-ccin2p3-b988a809's config
    # pre_zng1_A3 ran as _r2 (FA-lxplus-ae43f718; its first run failed)
    zpar = lambda a, k: "runs/kit/kit_A_uq_zg_me2_n500000_t200000_pre_zng%d_%s%s_seed%d" % (
        k, a, "_r2" if (k, a) == (1, "A3") else "", SEED)
    for k, h in ((1, 3.61), (2, 4.08), (3, 4.90)):
        for a in ZNG_ARMS:
            if k == 1 and a == "A1":
                continue   # FA-ccin2p3-b988a809, reused
            R.append(kit_run("pre_zng%d_%s" % (k, a), "lxplus", ZNG_DS[0], 500000, 200000, "A", zng_keys(a), ZNG_LR, h,
                             "parents", env={"KIT_PARENT": ZNG_BASE}, extra_ds=ZNG_DS[1:k]))
    # --- Z+ng fine-tunes n<=k -> k+1 at D_ft 1e3, 1e4 (50 epochs at batch 1024: 49 / 489 steps) and from scratch
    for k in (1, 2, 3):
        for d, t in ((1000, 49), (10000, 489)):
            for a in ZNG_ARMS:
                par = ZNG_BASE if (k == 1 and a == "A1") else zpar(a, k)
                R.append(kit_run("pre_zngft%d_%s_d%d" % (k, a, d), "lxplus", ZNG_DS[k], d, t, "A_ft", zng_keys(a) + ZNG_FT_VAL, ZNG_LR,
                                 0.25, "ft", env={"KIT_PARENT": par}, parent=par))
                R.append(kit_run("pre_zngscr%d_%s_d%d" % (k, a, d), "lxplus", ZNG_DS[k], d, t, "A", zng_keys(a) + ZNG_FT_VAL, ZNG_LR,
                                 0.25, "ft", env={"KIT_PARENT": ZNG_BASE}))
    # --- L-GATr-slim on Z+ng (storyline 3a): n<=3 parent under Suprio's protocol at A0, its n=4 fine-tunes and slim
    # from-scratch controls at D_ft 1e3, 1e4; the winner's slim parent and fine-tunes are added once the winner is
    # known (slim takes no model.input_asym_factor or sign head: a winner A0, A1, A2 or A5a only)
    spar = "runs/kit/kit_A_uq_zg_me2_n500000_t200000_pre_slim3_A0_seed%d" % SEED
    R.append(kit_run("pre_slim3_A0", "lxplus", ZNG_DS[0], 500000, 200000, "A", zng_keys("A0"), ZNG_LR, 7.35,
                     "parents", env={"KIT_PARENT": SLIM_BASE}, extra_ds=ZNG_DS[1:3]))
    for d, t in ((1000, 49), (10000, 489)):
        R.append(kit_run("pre_slimft3_A0_d%d" % d, "lxplus", ZNG_DS[3], d, t, "A_ft", zng_keys("A0") + ZNG_FT_VAL, ZNG_LR, 0.375,
                         "ft", env={"KIT_PARENT": spar}, parent=spar))
        R.append(kit_run("pre_slimscr3_A0_d%d" % d, "lxplus", ZNG_DS[3], d, t, "A", zng_keys("A0") + ZNG_FT_VAL, ZNG_LR, 0.375,
                         "parents", env={"KIT_PARENT": SLIM_BASE}))   # reads nothing of the parent: goes with it
    # --- D395 smokes, ~50 steps through every stage, one per new launch path
    sm = lambda name, site, ds, mode, keys, lr, env, extra=(): kit_run(
        "smoke_" + name, site, ds, 100000 if "zg" not in ds else 500000, 50, mode, keys, lr, 0.3, "smoke", env=env,
        extra_ds=extra)
    uug = {"KIT_PARENT": KIT_BASE["uug"]}
    R += [sm("kit_A2", "ccin2p3", "kit_ee_uug__me2", "A", ARM["A2"], KIT_LR, uug),
          sm("kit_A4", "ccin2p3", "kit_ee_uug__me2", "A", ARM["A4"], KIT_LR, uug),
          sm("kit_L1", "ccin2p3", "kit_ee_uug__me2", "A", ARM["L1"], KIT_LR, uug),
          sm("kit_L3", "ccin2p3", "kit_ee_uug__me2", "A", ARM["L3"], KIT_LR, uug),
          sm("tt_A1", "ccin2p3", "kit_ee_tt__born", "A", ARM["A1"], KIT_LR, uug),
          # V/B from an emission-scale parent (A5c) and from an asymptotic-factor parent with every term off (A6's path)
          sm("ttloop_A5c", "ccin2p3", "kit_ee_tt__virt_finite", "A_ft", VOB, KIT_LR, {"KIT_PARENT": KIT_BASE["uug"]}),
          sm("ttloop_A6", "ccin2p3", "kit_ee_tt__virt_finite", "A_ft", ARM["A3"] + VOB, KIT_LR,
             {"KIT_PARENT": "runs/kit/kit_A_ee_uug_me2_n100000_t1831_hpo_asym_cont"}),
          sm("zng3_A3", "lxplus", ZNG_DS[0], "A", zng_keys("A3"), ZNG_LR, {"KIT_PARENT": ZNG_BASE}, ZNG_DS[1:3]),
          sm("zng3_A6", "lxplus", ZNG_DS[0], "A", zng_keys("A6"), ZNG_LR, {"KIT_PARENT": ZNG_BASE}, ZNG_DS[1:3]),
          sm("zng1_A2", "lxplus", ZNG_DS[0], "A", zng_keys("A2"), ZNG_LR, {"KIT_PARENT": ZNG_BASE}),
          sm("slim3_A0", "lxplus", ZNG_DS[0], "A", zng_keys("A0"), ZNG_LR, {"KIT_PARENT": SLIM_BASE}, ZNG_DS[1:3])]
    # the slim fine-tune path (A_ft from a slim parent: weight load, head map, sigma stage, scoring), from the slim smoke
    R.append(kit_run("smoke_slimft3_A0", "lxplus", ZNG_DS[3], 1000, 49, "A_ft", zng_keys("A0"), ZNG_LR, 0.3, "smoke",
                     env={"KIT_PARENT": "runs/kit/kit_A_uq_zg_me2_n500000_t50_smoke_slim3_A0_r3_seed43"}))
    # a Z+ng fine-tune n<=3 -> 4 from a joint parent (the n<=3 A3 smoke's model: per-n standardization), D_ft 1e3, 49 steps
    R.append(kit_run("smoke_zngft3_A3", "ccin2p3", ZNG_DS[3], 1000, 49, "A_ft", zng_keys("A3"), ZNG_LR, 0.3, "smoke",
                     env={"KIT_PARENT": "runs/kit/kit_A_uq_zg_me2_n500000_t50_smoke_zng3_A3_r2_seed43"}))
    R += [cat_run(a, "smoke", smoke=True) for a in ["A0", "A1", "A3", "A4", "A5a", "A5b", "A6", "L1", "A7"]]
    # the 1e6 rung's path (revision 11a): __valtest pools, training, sigma stage, kit_predict's rebuild, scoring
    R.append(kit_run("smoke_kit_valtest", "ccin2p3", "kit_ee_uug__me2", 1000000, 50, "A", ARM["A0"], KIT_LR, 0.3, "smoke",
                     env={"KIT_PARENT": KIT_BASE["uug"], "KIT_VALTEST": "1"}))
    # A7 (revision 11a): the joint Z+ng parent, its n=4 fine-tune from that smoke's model (hybrid c_p frozen from the
    # parent, asym_logF0 re-centred), the catalog cell above
    R.append(sm("zng3_A7", "lxplus", ZNG_DS[0], "A", zng_keys("A7"), ZNG_LR, {"KIT_PARENT": ZNG_BASE}, ZNG_DS[1:3]))
    R.append(kit_run("smoke_zngft3_A7", "lxplus", ZNG_DS[3], 1000, 49, "A_ft", zng_keys("A7") + ZNG_FT_VAL, ZNG_LR, 0.3,
                     "smoke", env={"KIT_PARENT": "runs/kit/kit_A_uq_zg_me2_n500000_t50_smoke_zng3_A7_seed43"}))
    # step 11 revision 11e: the D395 smoke of a Z+4g fine-tune from a DyHPO trial dir (the 50-step smoke trial of
    # pre_zng3hpo_A7_smoke50, FA-ccin2p3-eed824b7, hp1860: lr 3.7047e-4, the fine-tune at 0.1 of it)
    R.append(kit_run("smoke_zngft3hpo_A7", "ccin2p3", ZNG_DS[3], 1000, 49, "A_ft", zng_keys("A7") + ZNG_FT_VAL,
                     3.704730038616823e-4, 0.3, "smoke", env={"KIT_PARENT": "runs/pre_zng3hpo_A7_smoke50/trial_1860"}))
    # A2 where it was missing (revision 11c, the antenna extended to every process): the catalog cell, t tbar tree and
    # one loop from scratch (the loop fine-tune path is the other arms')
    R += [cat_run("A2", "smoke", smoke=True),
          sm("tt_A2", "ccin2p3", "kit_ee_tt__born", "A", ARM["A2"], KIT_LR, uug),
          sm("ttloop_A2", "ccin2p3", "kit_ee_tt__virt_finite", "A", ARM["A2"], KIT_LR, uug)]
    # H5: V/B (A5c) fine-tuned from the A1 catalog smoke's model (the whole cell, the sign head), ~50 steps, every stage
    R.append(h5_run("smoke_h5_a5c", CAT_DIR + "a1_r2_smoke", 1000, "ft", VOB, smoke=True))
    for r in R:
        if r["script"] == "scripts/job_kit.sh":   # tag= names the run dir; seed= appends _seed43
            r["run_dir"] = "runs/kit/kit_%s_%s_%s_n%s_t%s_%s_seed%d" % (
                r["args"][3], *r["args"][0][4:].split("__"), r["args"][1], r["args"][2], r["name"], SEED)
    return R


def catalog_recipe():
    """recipes/catalog_v4_default25_heldoutqqg_train.yaml: catalog_v4_default25_train.yaml without every q qbar g class
    (charged-lepton beams, one same-flavour q qbar pair of quarks d..b and one or two gluons, nothing else: KIT's
    ee_qqg and ee_qqgg families, recipes/transfer_finale_kit_heldout_qqg.yaml's definition), tree and one-loop alike."""
    import yaml
    sys.path.insert(0, ROOT)
    import mg5_pipeline_final as mg
    src = os.path.join(ROOT, "recipes/catalog_v4_default25_train.yaml")
    r = yaml.safe_load(open(src))

    def qqg(name):
        pc = mg.PROCESSES.get(name) or mg.PROCESSES.get(name.split("__")[0]) or mg.PROCESSES.get(re.sub(r"_nlo$", "", name))
        assert pc is not None, name
        ids = [int(x) for x in pc["pdg_ids"]]
        b, f = ids[:2], ids[2:]
        q = [x for x in f if 1 <= abs(x) <= 5]
        g = [x for x in f if x == 21]
        return (b[0] == -b[1] and abs(b[0]) in (11, 13, 15) and len(q) == 2 and q[0] == -q[1]
                and 1 <= len(g) <= 2 and len(q) + len(g) == len(f))
    out = [p["name"] for p in r["processes"] if qqg(p["name"])]
    r["processes"] = [p for p in r["processes"] if not qqg(p["name"])]
    dst = os.path.join(ROOT, "recipes/catalog_v4_default25_heldoutqqg_train.yaml")
    with open(dst, "w") as fh:
        fh.write("# generated by analysis/preproc_settle/launch.py recipe: catalog_v4_default25_train.yaml without its q qbar g\n"
                 "# classes (held out for preproc_settle's KIT fine-tunes): %s; do not edit\n" % ", ".join(out))
        yaml.safe_dump(r, fh, sort_keys=False)
    print("wrote %s: %d pools (%d held out: %s)" % (dst, len(r["processes"]), len(out), ", ".join(out)))


def submit(r, dry):
    cmd = ["site", "submit", r["site"], "FA", r["script"], "--item", "preproc_settle",
           "--allow-dirty", "--est-gpu-hours", "%.2f" % r["hours"],
           # peak disk per run (cost_model.py RUN_MB, du on CC): KIT / Z+ng <= 100 MB with predictions, catalog 128 MB
           # plus 727 MB of zero-shot predictions on $SCRATCH
           "--disk-gb", "0.9" if "catalog" in r["script"] else "0.1", "--note", "preproc_settle " + r["name"]]
    for k, v in r["env"].items():
        cmd += ["--env", "%s=%s" % (k, v)]
    if r.get("time"):
        cmd += ["--hdr=--time=" + r["time"]]
    if r.get("mem"):
        cmd += ["--hdr=--mem=" + r["mem"]]
    if r.get("interactive"):   # site pick's interactive allotment (a batch under 1 GPU-h)
        cmd += ["--interactive"]
    cmd += ["--"] + r["args"]
    print(" ".join(cmd))
    if dry:
        return None
    out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    print(out.strip().splitlines()[-1] if out.strip() else "(no output)")
    m = re.findall(r"FA-[a-z0-9]+-[0-9a-f]{8}", out)
    if m:
        subprocess.run(["python3", "tools/plan.py", "run", "preproc_settle", m[-1]], cwd=ROOT)
        return m[-1]
    print(out)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["recipe", "list", "submit"])
    ap.add_argument("--wave", choices=["smoke", "parents", "ft"])
    ap.add_argument("--only", default="")
    ap.add_argument("--site", default="", help="select runs whose default site is this")
    ap.add_argument("--time", default="", help="--hdr=--time= for every run submitted")
    ap.add_argument("--to", default="", help="the site site pick allotted: replaces each selected run's default site")
    ap.add_argument("--mem", default="", help="--hdr=--mem= (catalog runs on Slurm sites that take it: the smoke's MaxRSS with room)")
    ap.add_argument("--suffix", default="", help="appended to each selected run's name and run dir (a smoke rerun: "
                    "run.py refuses an existing run dir, and the failed one is kept)")
    ap.add_argument("--skip", default="", help="comma-separated exact run names left out (allotted elsewhere by site pick)")
    ap.add_argument("--interactive", action="store_true", help="site pick allotted the site's interactive partition")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.cmd == "recipe":
        return catalog_recipe()
    sel = [r for r in runs() if (not a.wave or r["wave"] == a.wave) and a.only in r["name"]
           and (not a.site or r["site"] == a.site) and r["name"] not in a.skip.split(",")]
    if a.cmd == "list":
        for r in sel:
            print("%-8s %-28s %-8s %5.2f h  %s" % (r["wave"], r["name"], r["site"], r["hours"],
                                                  " ".join("%s=%s" % kv for kv in r["env"].items()) + " -- " + " ".join(r["args"])))
        n = [r for r in runs() if r["wave"] != "smoke"]
        print("# %d selected; design runs %d (%.0f GPU-h)" % (len(sel), len(n), sum(r["hours"] for r in n)))
        return
    done = set() if a.dry else submitted()   # read once: a KIT run's u ubar g and u ubar g g share a name (their run dirs differ by dataset)
    for r in sel:
        r["time"], r["mem"], r["interactive"] = a.time, a.mem, a.interactive
        if a.to:
            r["site"] = a.to
        if a.suffix:
            assert re.fullmatch(r"_[a-z0-9]+", a.suffix), "--suffix: _<lower-case letters, digits>"
            r["args"] = [x + a.suffix if x in ("tag=" + r["name"], r["name"]) else x for x in r["args"]]  # job_kit tag= / job_pre_h5 TAG
            if "PRE_ARM" in r["env"]:
                r["env"]["PRE_ARM"] += a.suffix
            r["name"] += a.suffix
        assert a.dry or r["name"] not in done, ("%s was submitted before and did not fail (registry): an --only "
                                                     "substring caught it, or rerun it under --suffix" % r["name"])
        submit(r, a.dry)


def submitted():
    """names of this entry's runs already in the registry in a state other than a failure (a repeat would duplicate
    or collide with its run dir)"""
    import sqlite3
    db = os.path.expanduser("~/.local/share/ccorch/runs.db")
    if not os.path.exists(db):
        return set()
    rows = sqlite3.connect(db).execute("select note, state from runs where note like 'preproc_settle %'")
    return {n.split(" ", 1)[1] for n, st in rows if st not in ("FAILED", "CANCELLED", "REMOVED", "OUT_OF_MEMORY", "TIMEOUT")}


if __name__ == "__main__":
    main()
