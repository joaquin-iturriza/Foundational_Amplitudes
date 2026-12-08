"""catalog_case step 6 (D629): the four pretraining cells, {catalog_v4, Daniel's published catalogue without its b
processes (D646)} x {quantum numbers, pIDs} (D695), on L-GATr slim (D721), encoder off (D709), batch 8192 (the slim
frontier's top, analysis/catalog_case/batch_frontier.py), equal steps for both catalogues (D710): 10 epochs of the
larger catalogue (D694: catalog_v4's 109.9M train events; Daniel's b-free 99.0M then sees 11.1).

Each cell is the sweep template (sweep/sweep_config_jeanzay_template.yaml) plus every non-model key in which step 4's
cell (runs/catalog_v4_short/v4_het_default25 with the design's changed keys) differs from the config/ defaults, the key
list of scripts/job_step_profile.sh catalog_case_slim_* (the step-2 dead end: no inherited input key may be lost).
Muon weight decay 0.01 and eta_min 1e-8 fixed (D697); only the lr is searched (D696: centred at 3x the AdamW
pretraining law, window [c, 9c] at T, extended to [c, 27c] when the catalog_v4 cells' best sat at its top), 6 trials per cell at the production horizon T itself (Joaquin 2026-12-03:
"how would you search the learning rate at a quarter of the length??"); the best trial is the cell's seed-42 run, only
seeds 43 and 44 are added.

    python sweep/gen_catalog_case.py                 # the 4 lr-search configs sweep/sweep_config_catcase_<cell>.yaml
    python sweep/gen_catalog_case.py --production v4_qn=<best trial's lr> ...   # one-run chunk files per cell for
        seeds 43 and 44 at that lr, for scripts/job_seed_batch.sh (seed 42 is the best search trial)
    python sweep/gen_catalog_case.py --smoke         # the D395 smoke chunk: v4_qn and dan_pid, 50 steps each
    python sweep/gen_catalog_case.py --large LR      # D887 redo at the large width (config/model/lgatr_slim_large.yaml, D869)
        at one fixed lr: the 4 configs sweep/sweep_config_catcase_<cell>_large.yaml, one chunk per cell and seed 42-44,
        and the D395 smoke chunk catcase_large_smoke.txt (300 steps)
"""
import argparse, math, os, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lr_law import LAWS, lr_centre  # noqa: E402

B = 8192
EVENTS = {"v4": 109_900_000, "dan": 99_000_000}          # train events of the two recipes (asserted in main)
RECIPE = {"v4": "catalog_v4_train.yaml", "dan": "catalog_daniel_train_nob.yaml"}
T = math.ceil(10 * max(EVENTS.values()) / B)               # 134156
SEEDS = (43, 44)                                           # seed 42: the best search trial (same T, same lr)
CELLS = {f"{c}_{e}": (c, e) for c in ("v4", "dan") for e in ("qn", "pid")}
KEYS = {   # job_step_profile.sh catalog_case_slim_* (SLIM + CELL), less its profile-only train_subsample and lr
    "data.source": "recipes", "data.coupling_scalars": "true", "data.internal_mass_scalars": "true",
    "data.offshell_per_event": "true", "data.shared_standardization": "true", "++data.dimensionless_inputs": "true",
    "++data.target_physics_s0": 1.0, "data.eval_subsample": 200, "evaluation.train_subsample": 2000,
    "training.loss": "HETEROSC", "training.loss_aggregation": "mean", "seed": 42,
    "++data.target_physics_antenna": "true", "++data.target_physics_dim_ref": "shat",
    "++data.target_physics_dim_only": "true", "++data.target_physics_orders": "true",
    "++data.target_physics_iden": "true", "data.internal_mass_pdgs": "[23,6,25,24]",
    "training.muon_weight_decay": 0.01, "training.cosanneal_eta_min": 1e-8, "training.cosanneal_warmup_frac": 0.10,
    "ema": "false", "training.regularization_lambda": 1e-8, "training.batchsize": B, "data.require_audit": "true",   # slim has no diagram encoder (D709)
    # the memmap path: host RAM scales with the batch, not the catalogue (in memory: 99 GB peak, smoke3); its cache per
    # site is built by scripts/job_mmap_prebuild.sh with prebuild_args(<cell>)
    "data.memmap": "true",
}
MEM = "64G"   # 90G (24 CPUs) fit no JZ A100 slot (Slurm 80 h wait, 2026-12-03 13:47); 64G = 17 CPUs, 18 GB over the measured peak. 48G was not enough either: full-T trial FA-jeanzay-5569de9d (13 CPUs) hit sstat MaxRSS 45.9 GB of 48 with MaxDiskRead 70 GB and stalled (0.65 s/step in -69fef920); 90G = 24 CPUs on JZ, ~2x that peak. Earlier: memory profiles FA-jeanzay-d182547c (v4: main RSS 25.9 GB incl. the memmap page cache, anon 8.0) and -ca46a321 (Daniel: 17.3 GB): the trials at 32G got 22.5 GB on JZ and re-read the cache from Lustre (sstat MaxDiskRead 70 GB, 10-min stalls)


def law_c():
    """The AdamW pretraining law's lr at T. T = 134156 is 3.5% past the law's fitted steps (129590): carried there by
    the law's own step exponent, as lr_law refuses outside its range."""
    hi = 129590
    return lr_centre("pretraining", min(T, hi), batchsize=B) * (T / min(T, hi)) ** LAWS["pretraining"]["t"]


def cell_config(name):
    cat, emb = CELLS[name]
    cfg = yaml.safe_load(open(os.path.join(HERE, "sweep_config_jeanzay_template.yaml")))
    fp = {k: v for k, v in cfg["fixed_params"].items() if k not in ("data.dataset", "training.loss_aggregation")}
    fp.update(KEYS)
    fp["data.processes_file"] = "${PROJECT_DIR}/recipes/" + RECIPE[cat]
    fp["data.use_PIDs"] = "true" if emb == "pid" else "false"
    c = law_c()
    # 4 trials in [c, 9c] first; both catalog_v4 cells' best sat at the top start-up (lr 0.00838, loss monotone in lr,
    # analysis/catalog_case/lr_search_read.py), so every cell's search is extended to [c, 27c] (sampler factor 3,
    # sweep/extend_sweep.py --high) with 2 more guided trials, the same for all four cells (plan step 10)
    cfg.update(sweep_name=f"catcase_{name}_fullT", n_trials=6, fixed_params=fp,
               fidelity_schedule={"t_steps": [T]}, production_steps=T,
               search_space=[{"name": "training.lr", "type": "float_log", "low": c, "high": 27 * c}])
    cfg.pop("lr_law")   # the window is set by hand: D696 centres it at 3x the law (lr_law's own window is [c/3, 3c])
    cfg["dyhpo"]["n_startup"] = 3
    cfg["dyhpo"]["waves"] = [3, 2, 1]   # start-ups; 2 guided (in the v4 cells the 4th, out since before the extension, and one); 1 guided seeing all 5 (a blind pair both went to the new top in a dry run)
    cfg["cluster"].update(mem=MEM, time="13:00:00", cpus_per_task=5)   # 5 CPUs: the most a CC V100 takes
    return cfg


def chunk(out, run, name, steps, hp):
    with open(os.path.join(out, run + ".txt"), "w") as f:
        f.write(f"sweep/sweep_config_catcase_{name}.yaml {run} {steps} {hp}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production", nargs="*", metavar="CELL=LR",
                    help="each cell's best lr at the search horizon: write the seed-run chunk files instead")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--large", type=float, metavar="LR", help="D887: the large-width runs at this lr (LLoCa's best)")
    ap.add_argument("--prebuild-args", choices=sorted(CELLS), help="print a cell's overrides for job_mmap_prebuild.sh")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "analysis", "catalog_case", "seed_chunks"))
    a = ap.parse_args()
    root = os.path.dirname(HERE)
    for cat, n in EVENTS.items():
        got = sum(p["n_train"] for p in yaml.safe_load(open(os.path.join(root, "recipes", RECIPE[cat])))["processes"])
        assert got == n, (cat, got, n)
    os.makedirs(a.out, exist_ok=True)
    c = law_c()
    if a.large:   # D887: same cells, the large width, lr fixed (no search), seeds 42-44
        for name in CELLS:
            cfg = cell_config(name)
            cfg["fixed_params"]["model"] = "lgatr_slim_large"
            cfg["sweep_name"] = f"catcase_{name}_large"
            path = os.path.join(HERE, f"sweep_config_catcase_{name}_large.yaml")
            with open(path, "w") as f:
                f.write("# Written by sweep/gen_catalog_case.py --large; do not edit by hand.\n")
                yaml.safe_dump(cfg, f, sort_keys=False, width=200)
            print(path)
            for s in (42,) + SEEDS:
                with open(os.path.join(a.out, f"catcase_{name}_large_s{s}.txt"), "w") as f:
                    f.write(f"sweep/sweep_config_catcase_{name}_large.yaml catcase_{name}_large_s{s} {T} "
                            f"training.lr={a.large:.7g} seed={s}\n")
        with open(os.path.join(a.out, "catcase_large_smoke.txt"), "w") as f:
            for name in ("v4_qn", "dan_pid"):
                # 300 steps, 10 validations: the D395 smoke (GPU memory at batch 8192) whose Finished-training s/iter
                # sets the batch's wall target (the design reviewer, 2026-12-08: no separate profile job)
                f.write(f"sweep/sweep_config_catcase_{name}_large.yaml catcase_large_smoke_{name} 300 "
                        f"training.lr={a.large:.7g} training.validate_frac=0.1\n")
        return
    if a.smoke:   # both catalogues, both embeddings, through every stage (sigma fit, evaluation, plots)
        with open(os.path.join(a.out, "catcase_smoke.txt"), "w") as f:
            for name in ("v4_qn", "dan_pid"):
                f.write(f"sweep/sweep_config_catcase_{name}.yaml catcase_smoke_{name} 50 training.lr={3 * c:.6g}\n")
        print(os.path.join(a.out, "catcase_smoke.txt"))
        return
    if a.prebuild_args:   # the Hydra overrides of a cell for scripts/job_mmap_prebuild.sh (the job runs in the checkout)
        fp = cell_config(a.prebuild_args)["fixed_params"]
        print(" ".join(f"{k}={str(v).replace('${PROJECT_DIR}/', '')}" for k, v in fp.items()))
        return
    if a.production is None:
        for name in CELLS:
            path = os.path.join(HERE, f"sweep_config_catcase_{name}.yaml")
            with open(path, "w") as f:
                f.write("# Written by sweep/gen_catalog_case.py; do not edit by hand.\n")
                yaml.safe_dump(cell_config(name), f, sort_keys=False, width=200)
            print(path)
        print(f"T={T} steps (search and production); lr window [{c:.4g}, {27 * c:.4g}]; epochs: " +
              ", ".join(f"{k} {T * B / n:.2f}" for k, n in EVENTS.items()))
        return
    for item in a.production:
        name, lr = item.split("=")
        assert name in CELLS, name
        for s in SEEDS:
            chunk(a.out, f"catcase_{name}_s{s}", name, T, f"training.lr={float(lr):.6g} seed={s}")
            print(f"catcase_{name}_s{s}", float(lr))


if __name__ == "__main__":
    main()
