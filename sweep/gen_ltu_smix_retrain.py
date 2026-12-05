"""loop_transfer_uudd step 34 (D799 "when we find the optimal learning rate on the flat samples we retrain only once, and
that's it"; D818 "3 seeds please"): one retrain per cell of the 2 -> 2 one-loop study on its mixture-sampled pool (_smix,
recipes/ltu_smix_<target>.yaml), at the HPs its flat-pool search found, no new search.

Per cell (arm x target x D_train): the flat search's config (transfer_read.sweep_of, ltumk_shstd_ family: 16000 steps at
10^3.5 and 10^4) copied with the recipe switched to the _smix pool and the best trial's searched HPs fixed: V/B arms
(scrvb, ftTvb, ftTLvb) the best of the widened 16-trial search (data/vb_widened_bests.json, step 32); R arms (scr, ftT,
ftTL) the best of the first 8 (transfer_read.best). Written as sweep/sweep_config_ltumk_smix_<arm>_<target>_d<k>.yaml
(n_trials 1, no search space; scratch arms pinned to the pre-79c1f0257 loop-line masks), plus the
parent-seed control ltumk_smix_ftTT43_<target>_d<k> (ftT from ltu_pre_shstd_T/trial_0001_r1, D760), run by sweep/trial_job.sh --detached at seeds 42-44; the chosen HPs in
analysis/loop_transfer_uudd/data/smix_retrain_cells.json.

    python3 sweep/gen_ltu_smix_retrain.py
"""
import json, os, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_transfer_uudd"))
os.environ["LTR_FAM"] = "ltumk_shstd_"
import transfer_read as T  # noqa: E402

VB = ("scrvb", "ftTvb", "ftTLvb")


def hps():
    """{(arm, target, k): (source sweep, trial dir, {hp: value}, val_loss)}"""
    out = {}
    wide = {(b["arm"], b["target"], b["k"]): b for b in json.load(open(os.path.join(T.HERE, "data", "vb_widened_bests.json")))}
    for a in T.ARMS:
        for p in T.PROBES:
            for k in T.KS:
                sw = T.sweep_of(T.FAM, a, p, k)
                if a in VB:
                    b = wide[(a, p, k)]
                    assert b["sweep"] == sw, (b["sweep"], sw)
                    out[(a, p, k)] = (sw, f"trial_{b['hp_idx']:04d}", {"training.lr": b["lr"], "training.batchsize": int(b["batchsize"])}, b["val_loss"])
                    continue
                tr, v = T.best(sw)
                st = json.load(open(os.path.join(ROOT, "sweeps_local", sw, "driver_state.json")))["trials"]
                hp = next(t["hp"] for t in st.values() if int(t["hp_idx"]) == int(tr.split("_")[1]))   # trial_<hp>[_r1]
                out[(a, p, k)] = (sw, tr, {h: (int(x) if h == "training.batchsize" else x) for h, x in hp.items()}, v)
    return out


def main():
    cells = hps()
    rec = []
    for (a, p, k), (sw, tr, hp, v) in sorted(cells.items()):
        c = yaml.safe_load(open(os.path.join(ROOT, "sweep", f"sweep_config_{sw}.yaml")))
        fp = c["fixed_params"]
        assert fp["data.processes_file"].endswith(f"recipes/transfer_probe_{p}.yaml"), fp["data.processes_file"]
        fp["data.processes_file"] = f"${{PROJECT_DIR}}/recipes/ltu_smix_{p}.yaml"
        assert set(hp) == {s["name"] for s in c["search_space"]}, (sw, hp, c["search_space"])
        fp.update(hp)
        if a in ("scr", "scrvb"):   # the pre-79c1f0257 loop-line masks the flat cells and every fine-tune's parent ran with
            fp["data.diagram_skip_loop_lines"] = False
        name = f"ltumk_smix_{a}_{p}_d{k}"
        c.update(sweep_name=name, n_trials=1, search_space=[])
        c.pop("lr_law", None)
        f = os.path.join(ROOT, "sweep", f"sweep_config_{name}.yaml")
        with open(f, "w") as fh:
            fh.write(f"# loop_transfer_uudd step 34 (D799, D818): {sw} retrained on the _smix pool at its best trial {tr}'s HPs.\n"
                     "# Written by sweep/gen_ltu_smix_retrain.py.\n")
            yaml.safe_dump(c, fh, sort_keys=False)
        if a == "ftT":   # the parent-seed control (D760): the same cell from the tree pretraining's seed 43
            c43 = json.loads(json.dumps(c))
            pp = c43["fixed_params"]["fine_tune.pretrained_path"]
            assert "ltu_pre_shstd_T/trial_0000_r1/" in pp, pp
            c43["fixed_params"]["fine_tune.pretrained_path"] = pp.replace("trial_0000_r1", "trial_0001_r1")
            c43["sweep_name"] = n43 = f"ltumk_smix_ftTT43_{p}_d{k}"
            with open(os.path.join(ROOT, "sweep", f"sweep_config_{n43}.yaml"), "w") as fh:
                fh.write(f"# loop_transfer_uudd step 34 (D760 parent-seed control on _smix): {name} from tree seed 43.\n"
                         "# Written by sweep/gen_ltu_smix_retrain.py.\n")
                yaml.safe_dump(c43, fh, sort_keys=False)
            rec.append({"arm": "ftT_T43", "target": p, "k": k, "config": f"sweep/sweep_config_{n43}.yaml", "source_sweep": sw,
                        "source_trial": tr, "hp": hp, "source_val_loss": v, "t_steps": c["fidelity_schedule"]["t_steps"][0]})
        rec.append({"arm": a, "target": p, "k": k, "config": os.path.relpath(f, ROOT), "source_sweep": sw, "source_trial": tr,
                    "hp": hp, "source_val_loss": v, "t_steps": c["fidelity_schedule"]["t_steps"][0]})
    json.dump(rec, open(os.path.join(T.HERE, "data", "smix_retrain_cells.json"), "w"), indent=1)
    print(f"{len(rec)} configs written")


if __name__ == "__main__":
    main()
