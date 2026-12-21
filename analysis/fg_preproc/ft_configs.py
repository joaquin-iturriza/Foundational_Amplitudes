"""fg_preproc step 3 (Joaquin 2026-12-14, "compare how they fine tune on a few representative cases, F_g vs F_R and
daniel's catalog vs our catalog with quantum numbers"; D944: two separate comparisons): the fine-tune recipes and the
22 search configs ((i) 2 parents x 3 cases; (ii) 2 parents x 8 cases), from ft_edge's step-7 fine-tune search (sweep_config_ftedge_s7_ft_bbx_zz.yaml)
with only the parent, the case recipe, the name and the time limit changed.

    python analysis/fg_preproc/ft_configs.py      writes recipes/fgft/<case>.yaml and sweep/sweep_config_fgft_<parent>_<case>.yaml
"""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATE = os.path.join(ROOT, "sweep", "sweep_config_ftedge_s7_ft_bbx_zz.yaml")
# case: the held-out probe file it is copied from (one entry each, the file's sampling block kept)
CASES = {"v4_epem_hvmvmxz": "recipes/catalog_case_probes/H2_nob.yaml",
         "v4_uux_addxgz": "recipes/catalog_case_probes/H2p5_nob.yaml",
         "v4_gg_zh_loop": "recipes/catalog_case_probes/H5_nob.yaml",
         # comparison (ii)'s floor: trained by both catalogues, their diagram files' Born coupling orders differ
         # (one of the 37 of par:catcase_cause, analysis/catalog_case/data/dtd_cause.json)
         "v4_uux_ddxz": "recipes/catalog_v4_train.yaml",
         # comparison (ii)'s floor by the median rule: of the 125 both trained, the process whose two zero-shot m are
         # closest to the group's medians on our pools (interp_read.json per_probe DT); v4_uux_ddxz stays beside it
         "v4_udx_dxhu": "recipes/catalog_v4_train.yaml",
         # comparison (ii) on Daniel's own 13 TeV pools (the catalogue sign flips there, par:catcase_floors), each case
         # closest to its group's medians of both parents' zero-shot m (interp_read.json): a new process of his
         # held-out split (no ZZZ: D947), a relabel, and the floor among the 125 both trained (per_probe DTD)
         "dc_gg_gttx": "recipes/catalog_daniel_heldout_nob.yaml",
         "dc_sxsx_sxsxh": "recipes/catalog_daniel_heldout_nob.yaml",
         "dc_udx_wpvevex": "recipes/catalog_daniel_train_nob.yaml",
         # Joaquin 2026-12-21 ("we will need more examples"; "examples from Z+ng and other processes that we show in the
         # rest of the draft"): processes of the paper draft held out of both catalogues' training sets, in both
         # comparisons (design analysis/fg_preproc/design_more_cases_2026-12-21.txt)
         "uubar_Zggg": "recipes/transfer_probe_uubar_Zggg.yaml",      # Z+3g, the draft's Z+ng family; Z+4g has no train pool
         "v4_udx_gggwp": "recipes/catalog_case_probes/H2_nob.yaml",   # W+3g, the draft's ladder process
         "v4_gg_httx": "recipes/catalog_case_probes/H3_nob.yaml",   # (e+e- -> t t~ left out: trained at m_t 50, 300, 600)
         "v4_epem_ccxg": "recipes/catalog_case_probes/H1_nob.yaml",
         "v4_epem_bbx_nlo": "recipes/catalog_v4_heldout_H5.yaml"}     # the draft's one-loop data-saving target
NEW = ["uubar_Zggg", "v4_udx_gggwp", "v4_gg_httx", "v4_epem_ccxg", "v4_epem_bbx_nlo"]
FLOOR = {"v4_uux_ddxz", "v4_udx_dxhu"}
ONLY_II = FLOOR | {"dc_gg_gttx", "dc_sxsx_sxsxh", "dc_udx_wpvevex"}
# parent: (comparison, run dir, time limit): 8500 steps at the parents' measured full-batch step time (pair 0.136 s, FA-jeanzay-92bd0413;
# large 0.528 s, catcase_v4_qn_large_s42 out_0.log) with room
PARENTS = {"Fg": ("i", "runs/fgpre_v4_targetFg_T16770_s42/sigma_stage", "00:40:00"),
           "R": ("i", "runs/fgpre_v4_targetR_T16770_s42/sigma_stage", "00:40:00"),
           "danqn": ("ii", "runs/catcase_dan_qn_large_s42/sigma_stage", "02:00:00"),
           "v4qn": ("ii", "runs/catcase_v4_qn_large_s42/sigma_stage", "02:00:00")}
# from scratch (Joaquin 2026-12-21, "it would be nice to see the from scratch values here too, as well as for point 1"):
# each comparison's network with no pretraining, on its base config: (i)'s small network on the F_R pretraining's
# config (the adopted target), (ii)'s large network on our catalogue's (Daniel's differs only in the catalogue, which a
# scratch run never reads); the ftedge_s7 scratch recipe (sweep_config_ftedge_s7_scr_bbx_zz.yaml)
SCRATCH = {"scrsmall": ("i", "R"), "scrlarge": ("ii", "v4qn")}
SCR_TEMPLATE = os.path.join(ROOT, "sweep", "sweep_config_ftedge_s7_scr_bbx_zz.yaml")
FLOOR_ALL = FLOOR | {"dc_udx_wpvevex"}   # trained by both: no scratch reference is drawn for them


def recipe(case):
    src = yaml.safe_load(open(os.path.join(ROOT, CASES[case])))
    e = next(p for p in src["processes"] if p["name"] == case)
    out = os.path.join("recipes", "fgft", case + ".yaml")
    os.makedirs(os.path.join(ROOT, "recipes", "fgft"), exist_ok=True)
    doc = {"sampling": src["sampling"], "processes": [e]} if "sampling" in src else {"processes": [e]}
    open(os.path.join(ROOT, out), "w").write(f"# one entry of {CASES[case]}; written by analysis/fg_preproc/ft_configs.py\n"
                                             + yaml.safe_dump(doc, sort_keys=False))
    return out


def config(parent, case, rec, scratch=None):
    """scratch: a SCRATCH name; the scratch template (batch and training.lr searched, no parent weights or stats) on
    the parent's network and config"""
    c = yaml.safe_load(open(SCR_TEMPLATE if scratch else TEMPLATE))
    _, run, t = PARENTS[parent]
    tag = scratch or parent
    # fgft_full_: the first fgft_ searches inherited the sigma stage's heterosc_sigma_only and trained only sigma
    c["sweep_name"] = f"fgft_full_{tag}_{case}"
    c["base_config"] = "${PROJECT_DIR}/" + run
    c["cluster"]["time"] = t
    f = c["fixed_params"]
    f["data.processes_file"] = "${PROJECT_DIR}/" + rec
    # undo the sigma stage's own settings (run.sigma_stage_cfg) that the template's base (a main run) does not carry:
    # train mu and sigma, plot mu, validate as often as the template's fine-tunes did (validate_frac 0.02, ftedge_s7)
    f["training.heterosc_sigma_only"] = "false"
    f["plotting.sigma_only"] = "false"
    f["training.validate_frac"] = 0.02
    # the sigma stage's best checkpoint (D276: promote_final_model put it in models/; as every fine-tune config)
    if scratch:
        assert f["fine_tune.pretrained_path"] == "null"
    else:
        f["fine_tune.pretrained_path"] = "${PROJECT_DIR}/" + run + "/models/model_run0_best.pt"
    out = os.path.join(ROOT, "sweep", f"sweep_config_fgft_{tag}_{case}.yaml")
    yaml.safe_dump(c, open(out, "w"), sort_keys=False)
    return out


def main():
    for case in CASES:
        rec = recipe(case)
        for p in PARENTS:
            if case in ONLY_II and PARENTS[p][0] != "ii":
                continue
            print(config(p, case, rec))
        for name, (comp, _) in SCRATCH.items():
            if case in FLOOR_ALL or (comp == "i" and case in ONLY_II):
                continue
            print(config(SCRATCH[name][1], case, rec, scratch=name))


if __name__ == "__main__":
    main()
