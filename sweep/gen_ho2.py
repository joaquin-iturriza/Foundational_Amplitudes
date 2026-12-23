"""kit_twoloop_data's two-loop transfer study (D811, D812, D814; neutral names D816): recipes and sweep configs.

Four two-loop targets (tools/kit_hardps.py TWOLOOP: the pool holds ratio x Born with a Born sidecar, so
data.target_over_born trains on the file's ratio), four arms each, as loop_transfer_uudd's V/B arms:
  ho2_scr_<t>_n<D>    scratch on the ratio                  (template ltumk_shstd_scrvb_*)
  ho2_ftT_<t>_n<D>    from the tree parent ho2_pre_T      (template ltumk_shstd_ftTvb_*, target_switch vb)
  (the parent-seed band: ho2_ftT's best HPs rerun from ho2_pre_T_s43 at seeds 42-44; no search, so no config is
   written here: its runs are built once the ho2_ftT searches end)
  ho2_ftTL_<t>_n<D>   from ho2_pre_TL (trees on R, loops on V/B)          (template ltumk_shstd_ftTLvb_*)
  ho2_ftTLL_<t>_n<D>  from ho2_pre_TLL_<t>: TL + the other three two-loop sets, <t> held out (D811)
  ho2_scrU2_<t>_n<D>  scratch on V2/B - U2 (data.target_loop_subtract=U2, plan kit_twoloop_data step 12): the
                      scratch cell's own config (same search seed, lr window, batches, steps, time), for the three
                      targets with U2 != 0, its test read whole (data.eval_subsample null, as gen_ho2 sets since 854b89027)
Parents (64000 steps, one trial): ho2_pre_T (+ _s43) from ltu_pre_shstd_T, ho2_pre_TL and ho2_pre_TLL_<t> from
ltu_pre_vb_TL1, no search (D814): training.lr fixed at the pretraining lr law's centre, n_trials 1. Every template is
read from sweep/ and only the keys the design lists change: processes_file, train_subsample, pretrained_path,
sweep_name, n_trials 8 over the lr law's [c/10, 10c] with training.batchsize searched over every choice of
gen_transfer_pilot.batch_space at the cell's D (D814), steps (2816 / 4576 / 8000 / 16000 at D = 100 / 316 / <= 2000 /
>= 3162, D758), time (x1.5 for the 6-leg u u~ g g until its first jobs give its rate).
Parents and fine-tunes see only bulk_train rows of any two-loop file.

    python sweep/gen_ho2.py            # writes recipes/ho2_*.yaml and sweep/sweep_config_ho2_*.yaml
    python sweep/gen_ho2.py u2         # writes only the scrU2 configs, from the scratch cells' configs
    python sweep/gen_ho2.py ftu2       # writes only the g g -> t t~ fine-tune configs on V2/B - U2 (step 16)
    python sweep/gen_ho2.py ftu2p43    # those of the tree arm from the seed-43 tree parent (step 20, D896)
    python sweep/gen_ho2.py ftu2srch   # the D920 searches of the tree and tree+1L+2L arms on V2/B - U2 (step 34)
    python sweep/gen_ho2.py ftu2uugg   # those of e+e- -> u u~ g g on V2/B - U2, at every D (step 42)
    python sweep/gen_ho2.py u2b2uugg   # the same fine-tunes and from scratch, lr searched at the fixed batch (step 42)
"""
import os
import zlib

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TPL = "ltumk_shstd_{arm}vb{k16}_gg_ttbar_nlo_d{k}"
PRE = "${PROJECT_DIR}/runs/%s/%s/models/model_run0_best.pt"
# the grid-ordered two-loop files (tools/kit_hardps.GRID_ORDERED) were read in file order until ef7d72cf7: every run
# reading them is redone under a _perm name (the TLL parents and the scratch cells of these targets)
PERM = {"ggtt", "qqtt", "gghh"}
# the targets with a nonzero two-loop U (loop_factor.u2_*; g g -> H H has none): plan kit_twoloop_data step 12
U2_TARGETS = {"uugg", "ggtt", "qqtt"}


def pre(parent):
    """A parent's checkpoint: the _perm parents' first run, the others' _r1 (they reran into it after the 2026-12-05
    file-quota crash, run_trial.py's retry)."""
    return PRE % (parent, "trial_0000" if parent.endswith("_perm") else "trial_0000_r1")

# the catalog t t~ pools' lower sqrts edge (2 m_t and a hair, as in their pool names), in integers: a two-loop-scope line holds no decimal
TT_LO = 345 + 1725 / 10 ** 11
# tag: (dataset, a nominal sqrts window (its catalog Born's: names the pool only, the loader reads rows by index;
# the file's own range stays out of git, D809), D grid: the training sizes; the file sizes stay out of git, D903)
TARGETS = {
    "uugg": ("kit_ho_ee_uugg__vb2", [1000, 1000], [100, 316, 1000, 3162, 10000, 90000]),
    "ggtt": ("kit_ho_gg_tt__vb2", [TT_LO, 1000], [100, 316, 1000, 2000]),
    "qqtt": ("kit_ho_uu_tt__vb2", [TT_LO, 1000], [100, 316, 1000, 2000]),
    "gghh": ("kit_ho_gg_hh__vb2", [262, 1000], [100, 316, 1000, 3162, 5000]),
}
# the catalog trees' own pool sizes (D102), as numbers so no two-loop-scope line states them
CAT_SIZES = "n_train: %d, n_val: %d, n_test: %d" % (10 ** 5, 10 ** 4, 10 ** 4)
TREES_ADD = ["  - {name: ee_uug, sqrts: [25, 1000], " + CAT_SIZES + "}",
             "  - {name: ee_uugg, sqrts: [25, 1000], " + CAT_SIZES + "}",
             "  - {name: v4_gg_hh_loop, sqrts: [250, 6000], n_train: 50000, n_val: 5000, n_test: 5000}"]   # g g -> H H LO (catalog_v4; no v3 pool exists on any site)
LOOPS = ["  - {name: ee_uu_nlo, sqrts: [25, 1000], n_train: 50000, n_val: 5000, n_test: 5000}",
         "  - {name: uubar_ZZ_nlo, sqrts: [192, 1000], n_train: 50000, n_val: 5000, n_test: 5000}",
         "  - {name: uubar_ttbar_qcdborn_nlo, sqrts: [345.00000001725, 1000], n_train: 50000, n_val: 5000, n_test: 5000}",
         "  - {name: uubar_ddbar_qcdborn_nlo, sqrts: [25, 1000], n_train: 50000, n_val: 5000, n_test: 5000}",
         "  - {name: gg_ttbar_nlo, sqrts: [345.00000001725, 1000], n_train: 50000, n_val: 5000, n_test: 5000}",
         "  - {name: ee_uug_nlo, sqrts: [25, 1000], n_train: 50000, n_val: 5000, n_test: 5000}",
         "  - {name: kit_ho_ee_uugg__vb1, sqrts: [1000, 1000], n_train: 90000, n_val: rest, n_test: atmost:1000}"]


def kit_line(tag, n_train=None, n_test=None):
    """A recipe line of a two-loop target: train the largest D of its grid, val the rest of bulk_train, test bulk_test
    (at most 1000 events in a parent's recipe). The file sizes stay out of git (D903): the loader reads them
    (tools/kit_hardps.resolve_sizes)."""
    ds, w, Ds = TARGETS[tag]
    return (f"  - {{name: {ds}, sqrts: [{w[0]}, {w[1]}], n_train: {n_train or max(Ds)}, n_val: rest, "
            f"n_test: {n_test or 'atmost:1000'}}}")


DRY = False


def _w(path, text):
    if not DRY:
        open(path, "w").write(text)


def recipes():
    tree = open(os.path.join(ROOT, "recipes/ltu_mk_T.yaml")).read().rstrip("\n").split("\n")
    head = [l for l in tree if not l.startswith("  - ")]
    T = [l for l in tree if l.startswith("  - ")] + TREES_ADD
    out = {"ho2_T": T, "ho2_TL": T + LOOPS}
    for t in TARGETS:
        out[f"ho2_TLL_{t}"] = T + LOOPS + [kit_line(o) for o in TARGETS if o != t]
    for name, lines in out.items():
        why = f"# kit_twoloop_data (D811, D812): parent {name}; written by sweep/gen_ho2.py, do not edit\n"
        _w(os.path.join(ROOT, f"recipes/{name}.yaml"), why + "\n".join(head + lines) + "\n")
    for t, (ds, w, Ds) in TARGETS.items():
        _w(os.path.join(ROOT, f"recipes/ho2_probe_{t}.yaml"),
            f"# kit_twoloop_data: two-loop target {t}; the D grid trains on prefixes of bulk_train (data.train_subsample),"
            f" val the rest of bulk_train, test bulk_test; written by sweep/gen_ho2.py\nsampling: {{mode: mixture}}\nprocesses:\n"
            + kit_line(t, n_train=max(Ds), n_test="all") + "\n")


def load(name):
    return yaml.safe_load(open(os.path.join(HERE, f"sweep_config_{name}.yaml")))


def write(name, c, head):
    c["sweep_name"] = name
    p = os.path.join(HERE, f"sweep_config_{name}.yaml")
    _w(p, f"# {head}\n# Written by sweep/gen_ho2.py.\n" + yaml.safe_dump(c, sort_keys=False))


def parents():
    import sys
    sys.path.insert(0, HERE)
    from lr_law import lr_centre
    for name, tpl, rec, seed in [("ho2_pre_T", "ltu_pre_shstd_T", "ho2_T", 42),
                                 ("ho2_pre_T_s43", "ltu_pre_shstd_T", "ho2_T", 43),
                                 ("ho2_pre_TL", "ltu_pre_vb_TL1", "ho2_TL", 42)] + \
                                [(f"ho2_pre_TLL_{t}_perm", "ltu_pre_vb_TL1", f"ho2_TLL_{t}", 42) for t in TARGETS]:
        c = load(tpl)
        c["fixed_params"]["data.processes_file"] = f"${{PROJECT_DIR}}/recipes/{rec}.yaml"
        c["fixed_params"]["seed"] = seed
        c["fixed_params"]["data.require_audit"] = "true"   # lr_law.require_audit: tools/audit_pools.py on the recipe first
        (T,) = c["fidelity_schedule"]["t_steps"]
        c["fixed_params"]["training.lr"] = float(f"{lr_centre('pretraining', T):.3g}")   # D814: parents not searched
        c["search_space"], c["n_trials"] = [], 1
        c.pop("lr_law", None)
        write(name, c, f"kit_twoloop_data parent {name}: {rec}.yaml, 64000 steps, seed {seed}, as {tpl}")


def template(arm, D):
    if D >= 3162:
        return TPL.format(arm=arm, k16="16k", k=7)
    return TPL.format(arm=arm, k16="", k={100: 4, 316: 5}.get(D, 6))


def batches(D):
    import sys
    sys.path.insert(0, HERE)
    from gen_transfer_pilot import batch_space  # noqa: E402  (its rule, at this D: k = 2 log10 D)
    import math
    return sorted(batch_space(2 * math.log10(D))["choices"], key=int)   # every choice (D814)


def cells():
    import sys
    sys.path.insert(0, HERE)
    from lr_law import lr_centre
    for t, (ds, w, Ds) in TARGETS.items():
        for D in Ds:
            for arm, tarm, parent in [("scr", "scr", None), ("ftT", "ftT", "ho2_pre_T"),
                                      ("ftTL", "ftTL", "ho2_pre_TL"),
                                      ("ftTLL", "ftTL", f"ho2_pre_TLL_{t}_perm")]:
                c = load(template(tarm, D))
                T = c["fidelity_schedule"]["t_steps"][0]
                fp = c["fixed_params"]
                fp["data.processes_file"] = f"${{PROJECT_DIR}}/recipes/ho2_probe_{t}.yaml"
                fp["data.train_subsample"] = D
                # the one-loop template caps val/test at 10000 (data.eval_subsample, experiment.py:2149): the design reads
                # KIT's whole bulk_test (u u~ g g), so the cap is lifted to the recipe's own counts
                fp["data.eval_subsample"] = "null"   # a Hydra override string, read as None
                if parent:
                    fp["fine_tune.pretrained_path"] = pre(parent)
                bs = batches(D)
                c["n_trials"] = 8
                c["dyhpo"]["seed"] = zlib.crc32(f"ho2_{arm}_{t}_n{D}".encode()) & 0x7fffffff
                c["search_space"] = [{"name": "training.lr", "type": "float_log"},
                                     {"name": "training.batchsize", "type": "categorical", "choices": bs}]
                # D814: [c/10, 10c]; the scratch law has a B term, so c/10 at the smallest batch to 10c at the largest
                if arm == "scr":
                    lo, hi = (lr_centre("scratch", T, D, batchsize=int(b), n_processes=1) for b in (bs[0], bs[-1]))
                    c.pop("lr_law", None)
                else:   # the fine-tune law is for training.lr x fine_tune.lr_scale (lr_law.apply_lr_law)
                    lo = hi = lr_centre("fine-tune", T, D) / float(fp["fine_tune.lr_scale"])
                low, high = float(f"{lo / 10:.4g}"), float(f"{10 * hi:.4g}")
                c["search_space"][0].update(low=low, high=high)
                if arm != "scr":   # applied: apply_lr_law keeps this window
                    c["lr_law"] = {"setting": "fine-tune", "d_train": D, "applied": [low, high]}
                if t == "uugg":    # 6 legs against the templates' 4: until its first jobs give the rate
                    h, m, s = map(int, c["cluster"]["time"].split(":"))
                    mins = int((h * 60 + m) * 1.5)
                    if int(bs[-1]) >= 16384:   # estimate: the one-loop parents' 0.23 s/step at B = 16384 (V100), x1.8
                        mins = 150             # for 6 legs (attention ~ n^2): 16000 steps ~1.8 h, with room
                    c["cluster"]["time"] = "%02d:%02d:00" % divmod(mins, 60)
                note = ""
                sfx = "_perm" if arm == "scr" and t in PERM else ""
                write(f"ho2_{arm}_{t}_n{D}{sfx}", c, f"kit_twoloop_data {arm} on {ds}, D = {D}, {T} steps, "
                      f"from {parent or 'scratch'}, as {template(tarm, D)}{note}")


def u2_cells():
    for t, (ds, w, Ds) in TARGETS.items():
        for D in Ds if t in U2_TARGETS else []:
            src = f"ho2_scr_{t}_n{D}" + ("_perm" if t in PERM else "")
            c = load(src)
            c["fixed_params"]["data.target_loop_subtract"] = "U2"
            c["fixed_params"]["data.eval_subsample"] = "null"   # a Hydra override string, read as None
            write(f"ho2_scrU2_{t}_n{D}", c, f"kit_twoloop_data scrU2 on {ds} - U2, D = {D}: {src} with "
                  f"data.target_loop_subtract=U2 and its whole test")


def ft_u2_cells():
    """Step 16: g g -> t t~'s transfer arms on V2/B - U2 (step 12's yes): each fine-tune cell's own config with only the
    target (U2 subtracted, added back at evaluation), the whole test and the declared target switch changed."""
    for D in TARGETS["ggtt"][2]:
        for arm in ("ftT", "ftTL", "ftTLL"):   # every transfer arm of the V2/B design (D811)
            src = f"ho2_{arm}_ggtt_n{D}"
            c = load(src)
            fp = c["fixed_params"]
            fp["data.target_loop_subtract"] = "U2"
            fp["data.eval_subsample"] = "null"   # a Hydra override string, read as None
            fp["fine_tune.target_switch"] = "vbsu"   # parent without the subtraction (R or V/B) onto V/B - U2
            write(f"ho2_{arm}U2_ggtt_n{D}", c, f"kit_twoloop_data {arm}U2 on kit_ho_gg_tt__vb2 - U2, D = {D}: {src} with "
                  f"data.target_loop_subtract=U2, fine_tune.target_switch=vbsu and its whole test")


def ft_u2_p43_cells():
    """Step 20 (D896): the tree arm's parent-seed band on V2/B - U2: ho2_ftTU2_ggtt_n<D> with only the parent changed to
    ho2_pre_T_s43 (a --hp value is not siteconf-resolved, so the path lives in a config)."""
    for D in TARGETS["ggtt"][2]:
        c = load(f"ho2_ftTU2_ggtt_n{D}")
        c["fixed_params"]["fine_tune.pretrained_path"] = pre("ho2_pre_T_s43")
        write(f"ho2_ftTU2p43_ggtt_n{D}", c, f"kit_twoloop_data ftTU2p43 on kit_ho_gg_tt__vb2 - U2, D = {D}: "
              f"ho2_ftTU2_ggtt_n{D} from the seed-43 tree parent ho2_pre_T_s43")


def ft_u2_search_cells():
    """Step 34 (D920 'Search then'): the tree and tree + 1L + 2L arms on V2/B - U2 searched like the scratch arm
    (scrU2): the step-16 config as is (its search space, trials, DyHPO seed, steps and parent), only the name changed,
    since step 22 ran it as single runs at the V2/B best trial and holds runs/ho2_<arm>U2_ggtt_n<D>/trial_004x."""
    for D in TARGETS["ggtt"][2]:
        for arm in ("ftT", "ftTLL"):   # D920: the tree parent and the tree + 1L + 2L parent only (D922: one pretraining)
            src = f"ho2_{arm}U2_ggtt_n{D}"
            write(f"ho2_{arm}U2srch_ggtt_n{D}", load(src), f"kit_twoloop_data {arm}U2srch on kit_ho_gg_tt__vb2 - U2, "
                  f"D = {D}: the {src} search (D920)")


def ft_u2_uugg_cells():
    """Step 42 (D963, Joaquin 2026-12-23 'we already settled that we use V/B-U for two loop', 'why so few cells?'): the
    e+e- -> u u~ g g fine-tunes from the tree and the tree + 1L + 2L parent (tree + 1L is out, D862) on V2/B - U2 at
    every D, each searched over lr and batch: the V2/B cell's own config with the target keys of ft_u2_cells, the batch
    choices cut to the two smallest (D904; as ft_batch_cells, whose first search missed them) and a fresh DyHPO seed."""
    ds, _, Ds = TARGETS["uugg"]
    for D in Ds:
        for arm in ("ftT", "ftTLL"):
            src, name = f"ho2_{arm}_uugg_n{D}", f"ho2_{arm}U2srch_uugg_n{D}"
            c = load(src)
            c["fixed_params"].update({"data.target_loop_subtract": "U2", "data.eval_subsample": "null",
                                      "fine_tune.target_switch": "vbsu"})
            b = next(x for x in c["search_space"] if x["name"] == "training.batchsize")
            b["choices"] = sorted(b["choices"], key=int)[:2]
            c["dyhpo"]["seed"] = zlib.crc32(name.encode()) & 0x7fffffff
            # minutes per trial: above the V2/B searches' longest V100 trial at a batch up to twice these choices
            # (6-34 min, analysis/kit_twoloop/fttb_fig.py cost42); drive.py's wall limit is 1.5x this + 6 min
            c["cluster"]["time"] = "00:%02d:00" % {100: 10, 316: 15, 1000: 20, 3162: 35, 10000: 35, 90000: 40}[D]
            write(name, c, f"kit_twoloop_data {arm}U2srch on {ds} - U2, D = {D}: {src} with data.target_loop_subtract=U2, "
                  f"fine_tune.target_switch=vbsu, its whole test and the batch choices cut to {b['choices']}")


def u2_uugg_b2_cells():
    """Step 42 with the lr searched at the batch it is used at (design review 2026-12-23; a one-HP search, D241: needs
    Joaquin's yes): u u~ g g on V2/B - U2 at B2, the second-smallest batch offered (D904), 8 lr trials. The fine-tunes of
    ft_u2_uugg_cells at every D; from scratch (ho2_scrU2_uugg_n<D>) where its search did not keep B2 (all but D = 3162),
    on its law's window at B2, with the inputs its earlier searches had (data.drop_properties; its default changed since)."""
    import sys
    sys.path.insert(0, HERE)
    from lr_law import lr_centre
    ds, _, Ds = TARGETS["uugg"]
    for D in Ds:
        for arm, src in (("ftT", f"ho2_ftTU2srch_uugg_n{D}"), ("ftTLL", f"ho2_ftTLLU2srch_uugg_n{D}"), ("scr", f"ho2_scrU2_uugg_n{D}")):
            if arm == "scr" and D == 3162:
                continue
            c, name = load(src), f"ho2_{arm}U2b2_uugg_n{D}"
            lr, b = (next(x for x in c["search_space"] if x["name"] == n) for n in ("training.lr", "training.batchsize"))
            B2 = sorted(b["choices"], key=int)[1]
            c["fixed_params"]["training.batchsize"] = int(B2)
            c["search_space"] = [lr]
            if arm == "scr":
                m = lr_centre("scratch", c["fidelity_schedule"]["t_steps"][0], D, batchsize=int(B2), n_processes=1)
                lr.update(low=float(f"{m / 10:.4g}"), high=float(f"{10 * m:.4g}"))
                c["fixed_params"]["data.drop_properties"] = "[]"
                c["cluster"]["time"] = load(f"ho2_ftTU2srch_uugg_n{D}")["cluster"]["time"]
            c["dyhpo"]["seed"] = zlib.crc32(name.encode()) & 0x7fffffff
            write(name, c, f"kit_twoloop_data {arm}U2b2 on {ds} - U2, D = {D}: {src} at the fixed batch {B2}, lr alone searched")


def ft_batch_cells():
    """Tree-parent u u~ g g fine-tune searched again at D = 3162 and 10000 with the batch choices cut to the two
    smallest (seed_read.py @97f7c7398: its first search never tried B_min there; plan kit_twoloop_data, Joaquin
    2026-12-08 "might be bad HPs?"): the cell's own config, only the batch choices, the name and the DyHPO seed changed."""
    for D in (3162, 10000):
        src = f"ho2_ftT_uugg_n{D}"
        c = load(src)
        b = next(x for x in c["search_space"] if x["name"] == "training.batchsize")
        b["choices"] = sorted(b["choices"], key=int)[:2]
        c["dyhpo"]["seed"] = int(c["dyhpo"]["seed"]) + 1   # a fresh draw of the start-up trials
        write(f"ho2_ftTb_uugg_n{D}", c, f"kit_twoloop_data ftTb on kit_ho_ee_uugg__vb2, D = {D}: {src} with the batch "
              f"choices cut to {b['choices']}")


if __name__ == "__main__":
    import sys
    if "--dry-run" in sys.argv:   # write nothing
        DRY = True
        sys.argv.remove("--dry-run")
    if sys.argv[1:] == ["ftb"]:
        ft_batch_cells()
        sys.exit()
    if sys.argv[1:] == ["u2"]:
        u2_cells()
        sys.exit()
    if sys.argv[1:] == ["ftu2p43"]:
        ft_u2_p43_cells()
        sys.exit()
    if sys.argv[1:] == ["ftu2srch"]:
        ft_u2_search_cells()
        sys.exit()
    if sys.argv[1:] == ["ftu2uugg"]:
        ft_u2_uugg_cells()
        sys.exit()
    if sys.argv[1:] == ["u2b2uugg"]:
        u2_uugg_b2_cells()
        sys.exit()
    if sys.argv[1:] == ["ftu2"]:
        ft_u2_cells()
        sys.exit()
    recipes()
    parents()
    cells()
