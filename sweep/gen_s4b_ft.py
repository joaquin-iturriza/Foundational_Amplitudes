"""extrap_explain step 9 (storyline 4b, fine-tuned half; Joaquin's notes 2026-11-27 l.56 "all the results and tests
that I mention have to hold for fine tuning too"): one single-fidelity 8-trial DyHPO config per (arm, target, D) on
gen_data_saving.write, then brought to fa-canonical-setup: the lr window from sweep/lr_law.py (lr_law block: fine-tune
setting with fine_tune.lr_scale 1 and layer_decay 0.9 fixed [D687, D722]; scratch setting, one process), lr the only
searched HP (HPO rule 3).
Arms: a fine-tune from each of qn_embedding's six large-width catalog_v4 pretrainings (final model after the sigma
stage, D276; parent_shared target stats D746), and from scratch on the QN and the pID control's config.
Targets: step 2's drawn probes (data/storyline4b.json 'draw'), recipes/catalog_v4_datasaving_<target>.yaml.
T(D): the catalog_v4 tree ladder (epem_ttx, D391). D = 10, 100, 1000 (k = 2, 4, 6).

    python sweep/gen_s4b_ft.py [--targets ...] [--arms ...] [--ks 2 4 6] [--rate 0.15]
"""
import argparse, os, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
import gen_data_saving as G  # noqa: E402

PARENTS = {"qn": "catcase_v4_qn_large_s42", "no_BL": "qnabl_v4_no_BL_large_s42",
           "no_BL_spin": "qnabl_v4_no_BL_spin_large_s42", "pid": "catcase_v4_pid_large_s42",
           "species": "qnabl_v4_species_large_s42", "species_mass": "qnabl_v4_species_mass_large_s42"}
SCRATCH = {"scr_qn": "qn", "scr_pid": "pid"}   # scratch arm -> the parent whose config (inputs) it takes, no weights
TARGETS = ["v4_gg_httx", "v4_ddx_httx", "dc_ssx_zhh", "v4_ddx_hhwpwm", "v4_epem_hhvevex"]
LADDER = "epem_ttx"   # the catalog_v4 tree target whose T(D) the data-saving study measured


def canonical(path, arm, D):
    """the written config brought to the canonical fine-tune and the lr law: training.lr searched, its window set by
    the generator from lr_law at the sweep's steps and D"""
    cfg = yaml.safe_load(open(path))
    fx = cfg["fixed_params"]
    space = [s for s in cfg["search_space"] if s["name"] not in ("training.lr", "fine_tune.lr_scale",
                                                                  "fine_tune.layer_decay")]
    if arm in SCRATCH:
        cfg["lr_law"] = {"setting": "scratch", "d_train": D, "n_processes": 1}
    else:
        fx.pop("training.lr", None)
        fx.update({"fine_tune.lr_scale": 1.0, "fine_tune.layer_decay": 0.9})
        cfg["lr_law"] = {"setting": "fine-tune", "d_train": D}
    cfg["search_space"] = [{"name": "training.lr", "type": "float_log"}] + space   # low/high from lr_law
    head = open(path).read().split("\n", 2)[:2]
    with open(path, "w") as f:
        f.write("\n".join(head).replace("pretrain_data_saving stage 2", "extrap_explain step 9 (s4b fine-tune)")
                .replace("gen_data_saving.py", "gen_s4b_ft.py") + "\n" + yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--arms", nargs="*", default=list(PARENTS) + list(SCRATCH))
    ap.add_argument("--ks", type=int, nargs="*", default=[2, 4, 6])
    # shortcut: the large model's step rate at batch <= D/2 is not measured; twice the trial-1262 calibration's
    # 0.073-0.082 s/step, an estimate, until the batch's first trials give it (then pass --rate)
    ap.add_argument("--rate", type=float, default=0.15, help="s/step for the time estimate")
    ap.add_argument("--runs", default="${PROJECT_DIR}/runs", help="where the parents' run dirs are")
    a = ap.parse_args()
    hz = G.horizons()[LADDER]
    total, n = 0.0, 0
    for t in a.targets:
        assert os.path.exists(os.path.join(ROOT, "recipes", f"catalog_v4_datasaving_{t}.yaml")), t
        for k in a.ks:
            T = hz[k]
            for arm in a.arms:
                par = f"{a.runs}/{PARENTS[SCRATCH.get(arm, arm)]}"
                name = f"s4bft_{arm}_{t}_d{k}_t{T}"
                p, h = G.write(name, t, k, T, "scr" if arm in SCRATCH else "ft", a.rate, par, fix=None)
                canonical(p, arm, G.d_of(k))
                total += h
                n += 1
                print(f"{os.path.relpath(p, ROOT)}  {h:.2f} GPU-h")
    print(f"{n} sweeps, {total:.1f} GPU-h estimated (8 trials each)")


if __name__ == "__main__":
    main()
