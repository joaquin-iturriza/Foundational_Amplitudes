"""extrap_explain step 9 (storyline 4b, fine-tuned half; Joaquin's notes 2026-11-27 l.56 "all the results and tests
that I mention have to hold for fine tuning too"): one single-fidelity 8-trial DyHPO config per (arm, target, D) on
gen_data_saving.write, then brought to fa-canonical-setup: the lr window from sweep/lr_law.py (lr_law block: fine-tune
setting with fine_tune.lr_scale 1 and layer_decay 0.9 fixed [D687, D722]; scratch setting, one process), lr the only
searched HP (HPO rule 3).
Arms: a fine-tune from each of qn_embedding's six large-width catalog_v4 pretrainings (final model after the sigma
stage, D276; parent_shared target stats D746), and from scratch on the QN and the pID control's config.
Targets: step 2's drawn probes (data/storyline4b.json 'draw'), recipes/catalog_v4_datasaving_<target>.yaml.
T(D): the catalog_v4 tree ladder (epem_ttx, D391). D = 10, 100, 1000 (k = 2, 4, 6).
Step 10 (the next attempt after step 9's design dead end): part (a) also on every other held-out probe of step 2's two
families (data/storyline4b.json 'families', 19 + 19), so its resolution is counted in targets: the six fine-tune arms at
D = 10, 100 with EXTRA_TRIALS start-up trials each (results.tex par. fine-tune landscape: up to D = 10^2 the median
trial is 1.2-1.3x the cell's best), their recipes written from each probe's held-out entry.

    python sweep/gen_s4b_ft.py [--targets ...] [--arms ...] [--ks 2 4 6] [--rate 0.15] [--extra] [--hold-species-tth]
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
EXTRA_TRIALS, EXTRA_KS = 3, [2, 4]   # step 10: the extra targets' part (a) cells, one start-up wave at D <= 10^2
HELDOUT = ["catalog_v4_heldout_H1.yaml", "catalog_v4_heldout_H2.yaml", "catalog_v4_heldout_H2p5.yaml",
           "catalog_v4_heldout_H3.yaml", "catalog_daniel_heldout.yaml"]   # where step 2's probes are held out
FAMILIES = os.path.join(ROOT, "analysis", "extrap_explain", "data", "storyline4b.json")


def extra_targets():
    """{target: family} of step 2's held-out probes beyond the drawn TARGETS"""
    import json
    fam = json.load(open(FAMILIES))["families"]
    return {p: f for f, g in fam.items() for p in sorted(g["qn"]) if p not in TARGETS}


def target_recipe(t):
    """recipes/catalog_v4_datasaving_<t>.yaml: t's held-out entry verbatim (its val/test the pools step 2 read; the
    train role generated for the fine-tunes) with its recipe's sampling block; written only when absent"""
    out = os.path.join(ROOT, "recipes", f"catalog_v4_datasaving_{t}.yaml")
    if os.path.exists(out):
        return out
    for h in HELDOUT:
        r = yaml.safe_load(open(os.path.join(ROOT, "recipes", h)))
        e = [x for x in r["processes"] if x["name"] == t]
        if e:
            assert len(e) == 1 and e[0].get("n_train"), (t, h, e)
            body = ({"sampling": r["sampling"]} if "sampling" in r else {}) | {"processes": e}
            with open(out, "w") as f:
                f.write(f"# extrap_explain step 10 (storyline 4b fine-tuned half, part (a)): the held-out target {t} alone, its entry of recipes/{h} verbatim\n"
                        "# (same val/test pools as step 2's zero-shot read; the train role is generated for the fine-tunes)\n"
                        + yaml.safe_dump(body, sort_keys=False))
            return out
    raise SystemExit(f"{t}: in none of {HELDOUT}")


def canonical(path, arm, D, n_trials=None):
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
    if n_trials:   # step 10's extra cells: one wave of start-up trials
        cfg["n_trials"] = n_trials
        cfg["dyhpo"].update({"n_startup": n_trials, "waves": [n_trials]})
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
    ap.add_argument("--extra", action="store_true", help="step 10: also part (a)'s cells on every other probe of the families")
    ap.add_argument("--hold-species-tth", action="store_true",
                    help="leave out the species arms' t t~ H cells (they wait on qn_embedding's retrain question)")
    a = ap.parse_args()
    hz = G.horizons()[LADDER]
    fam = dict.fromkeys(TARGETS[:2], "tth") | dict.fromkeys(TARGETS[2:], "multih") | extra_targets()
    cells = [(t, k, arm, None) for t in a.targets for k in a.ks for arm in a.arms]
    if a.extra:
        cells += [(t, k, arm, EXTRA_TRIALS) for t in extra_targets() for k in EXTRA_KS for arm in PARENTS]
    total, n, held = 0.0, 0, []
    for t, k, arm, nt in cells:
        if a.hold_species_tth and fam[t] == "tth" and arm in ("species", "species_mass"):
            held.append((t, k, arm))
            continue
        target_recipe(t) if nt else None
        assert os.path.exists(os.path.join(ROOT, "recipes", f"catalog_v4_datasaving_{t}.yaml")), t
        T = hz[k]
        par = f"{a.runs}/{PARENTS[SCRATCH.get(arm, arm)]}"
        name = f"s4bft_{arm}_{t}_d{k}_t{T}" + (f"_n{nt}" if nt else "")
        p, h = G.write(name, t, k, T, "scr" if arm in SCRATCH else "ft", a.rate, par, fix=None)
        canonical(p, arm, G.d_of(k), nt)
        h = h * (nt or G.N_TRIALS) / G.N_TRIALS
        total += h
        n += 1
        print(f"{os.path.relpath(p, ROOT)}  {h:.2f} GPU-h")
    print(f"{n} sweeps, {total:.1f} GPU-h estimated; {len(held)} cells held (species arms on t t~ H)")


if __name__ == "__main__":
    main()
