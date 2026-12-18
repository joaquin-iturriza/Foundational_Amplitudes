"""Per-event predictions of a run's best checkpoint on its own splits, for the Delta and pull plots (decision D42):
preds_<split>.npz (evaluation.save_predictions: standardized pred/truth, raw |M|^2 pred/truth, pool_row) written to
<out-dir>/<sweep>__<trial>/, never into the run directory. Built as tools/eval_best_val.py builds a run: EMA off and
the checkpoint's weights as the run validated them (rebuild_run.load_best_weights: the EMA shadow where EMA was on;
the "model" entry alone is the live weights at the best step, and a fresh EMA would score random weights), the
fine-tune head kept, the rebuilt amplitude statistics asserted against the run's data_stats.json, and the validation
aggregate recomputed and printed next to the run's recorded one. Needs a GPU.
    python tools/eval_delta.py --out-dir $SCRATCH/zz_delta runs/tp3_scr_ee_ddbar_d8/trial_0010 [...]
Relative run directories (runs/<sweep>/trial_N) are read under the site checkout.
--kit-hard: a KIT run's test role is its file's hard_test strata that carry its target and Born (KIT protocol A's hard
part), written as one pool in the out dir (kit_hard_pool.npy, with its Born and alpha_s sidecars); preds_test.npz then
holds them in stratum order and kit_hard_blocks.json lists [stratum, n] in that order.
--zero-shot: a fine-tune run scored with its parent's weights, loaded by init_model as the fine-tune loaded them (the
parent's zero-shot on the run's recipe under its parent_shared stats); its val_loss_rebuilt is the run's logged
"validation before any update (step 0)".
"""
import argparse, json, os, shutil, sys, traceback

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import siteconf  # noqa: E402
from rebuild_run import load_best_weights  # noqa: E402


def kit_hard_pool(cfg, out_dir, log_only=False):
    """(dataset name, pool path, n) of --kit-hard: the hard_test strata of the run's KIT file holding its target and
    Born, one pool in stratum order, with the sidecars the run's pools carry (tools/kit_hardps ensure_born/ensure_alphas).
    log_only (the run's target trafo is a plain log: its training pool was all positive, e.g. q q~ -> t t~, while its
    threshold strata change sign): the pool holds |target| and kit_hard_sign.npy its sign, pool order, so the run is
    read on the magnitude it can predict and scripts put the sign back (analysis/kit_twoloop/scratch_read.collect_hard)."""
    import h5py
    import yaml
    from tools import kit_hardps as kh
    (spec,) = yaml.safe_load(open(siteconf._expand_str(str(cfg.data.processes_file))))["processes"]
    stem, target, _ = kh.parse(spec["name"])
    key, born = kh.file_keys(stem, target)
    with h5py.File(kh.h5_path(stem), "r") as f:
        sts = [st for st in sorted(f["hard_test"]) if key in f[f"hard_test/{st}"] and (born is None or born in f[f"hard_test/{st}"])]
    rows = [kh.stratum_rows(stem, target, "hard_test", st) for st in sts]
    blocks = [[st, len(r)] for st, r in zip(sts, rows)]
    rows = np.concatenate(rows)
    assert np.isfinite(rows).all(), f"{stem}: a non-finite value in the hard_test strata"
    u2 = None
    if cfg.data.get("target_loop_subtract", None) == "U2" and (stem, target) in kh.U2_KEYS:
        with h5py.File(kh.h5_path(stem), "r") as f:
            u2 = np.concatenate([kh.u2_of_group(stem, target, f[f"hard_test/{st}"]) for st in sts])
        if log_only:   # the run's log reads T = V2/B - U2: scored as is when T > 0 on every hard row, else refused
            bb = np.concatenate([np.asarray(h5py.File(kh.h5_path(stem), "r")[f"hard_test/{st}"][born][:]) for st in sts])
            T = rows[:, -1] / bb - u2
            assert (T > 0).all(), f"{stem}: a log-trafo U2 run with V2/B - U2 <= 0 on {int((T <= 0).sum())} hard rows"
            log_only = False
    if log_only:
        np.save(os.path.join(out_dir, "kit_hard_sign.npy"), np.sign(rows[:, -1]))
        rows[:, -1] = np.abs(rows[:, -1])
        assert (rows[:, -1] > 0).all(), f"{stem}: a zero target in the hard_test strata, no log of it"
    pool = os.path.join(out_dir, "kit_hard_pool.npy")
    np.save(pool, rows)
    meta = kh.metadata(stem)
    if cfg.data.get("target_over_born"):
        assert born, f"{spec['name']}: a V/B run on a file without a Born key"
        b = np.concatenate([kh.group_rows(h5py.File(kh.h5_path(stem), "r")[f"hard_test/{st}"], born, meta)[:, -1]
                            for st in sts]) * kh.strip_factor(meta, born)
        kh.write_born(b, pool)
    if "alpha_s" in meta:
        np.save(pool[:-len(".npy")] + ".alphas.npy", np.full(len(rows), float(meta["alpha_s"])))
    if u2 is not None:
        from loop_factor import u2_version
        kh.write_u2(u2, pool, u2_version(stem))
    json.dump(blocks, open(os.path.join(out_dir, "kit_hard_blocks.json"), "w"))
    return spec["name"], pool, len(rows)


def build(run_dir, out_dir, seed=None, tf32=None, kit_hard=False, whole_test=False, zero_shot=False):
    """The run rebuilt through init_model (EMA off, no weights loaded), its statistics asserted against its
    data_stats.json."""
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.train = False; cfg.evaluate = False; cfg.plot = False; cfg.save = False
        cfg.use_mlflow = False; cfg.count_flops = False; cfg.ema = False
        cfg.warm_start_idx = None
        cfg.training.validate_frac = 0; cfg.training.validate_every_n_steps = 1
        if cfg.get("fine_tune") is not None and zero_shot:
            # the fine-tune's step 0: init_model loads its parent exactly as the fine-tune did (head rows by role,
            # parent_shared stats from this run's data_stats.json), and no weights of the run itself are loaded
            assert cfg.fine_tune.get("pretrained_path"), f"{run_dir}: --zero-shot needs a fine-tune run"
            cfg.fine_tune.pretrained_path = siteconf._expand_str(str(cfg.fine_tune.pretrained_path))
        elif cfg.get("fine_tune") is not None:
            cfg.fine_tune.pretrained_path = None
            cfg.fine_tune.reset_output_head = False
        cfg.evaluation.save_predictions = True
        if not cfg.data.get("memmap", False):
            # scored on the target it trained on: a one-loop pool corrected since (tools/unshift_pools.py, D111) gets
            # its stored shift back when this run's training ended before the correction (2026-11-30 design review)
            cfg.data.reshift_mass_scheme = True
            cfg.data.reshift_span_ckpt = os.path.join(run_dir, "models", "model_run0_best.pt")
        if not torch.cuda.is_available():
            cfg.evaluation.batchsize = 256   # the CPU's dense attention mask is (tokens)^2: 16384 events would need ~GBs
        if tf32 is not None:
            cfg.training.allow_tf32 = tf32   # TF32 matmuls (H100/A100; a no-op on V100)
        if seed is not None:
            cfg.seed = seed               # the random Lorentz frames of every role (invariance check)
        cfg.run_dir = out_dir
        if whole_test:   # the val/test roles as the recipe names them, without the config's load cap (data.eval_subsample)
            cfg.data.eval_subsample = None
        if cfg.data.get("processes_file"):
            cfg.data.processes_file = siteconf._expand_str(str(cfg.data.processes_file))
    saved = json.load(open(os.path.join(run_dir, "data_stats.json")))
    if cfg.data.get("offshell_per_event", False) and saved.get("offshell_stats") is not None:
        with open_dict(cfg):
            cfg.data.offshell_stats = saved["offshell_stats"]
    os.makedirs(out_dir, exist_ok=True)
    hard = None
    if kit_hard:
        import tempfile
        import yaml
        from tools import kit_hardps as kh
        pp = saved.get("amp_trafos_pp") or [saved.get("amp_trafos")]
        hard = kit_hard_pool(cfg, out_dir, log_only=len(pp) == 1 and str(pp[0][0]) == "log")
        rec = yaml.safe_load(open(cfg.data.processes_file))
        rec["processes"][0]["n_test"] = hard[2]   # the swapped test role is read whole
        tmp = os.path.join(out_dir, "kit_hard_recipe.yaml")
        yaml.safe_dump(rec, open(tmp, "w"))
        with open_dict(cfg):
            cfg.data.processes_file = tmp
            cfg.data.eval_subsample = None
        real_cd = kh.check_disjoint
        # the hard pool is none of the file's roles: test overlaps nothing (as tools/rebuild_run._build)
        kh.check_disjoint = lambda name_, n_train, n_val, n_test=None: real_cd(name_, n_train, n_val, None)
    # the run's frozen stats are read as a resume reads its own (warm_start during init_physics/init_data only): a
    # fine-tune's momentum scale is its parent's, which a fresh build without the parent would refit (rebuilt val 3e5x
    # worse);
    # and its particle tokenizer the same way: a fine-tune's is its parent's (token index -> particle), and a fresh one
    # built from the probe alone re-indexes the particles under the trained weights (rebuilt val up to 13x off)
    for f in ("data_stats.json", "particle_tokenizer.json"):
        shutil.copy(os.path.join(run_dir, f), os.path.join(out_dir, f))
    torch.set_default_dtype(torch.float32)
    if not torch.cuda.is_available():
        # xformers has no CPU kernels: a CPU job takes the dense block mask, as the CPU tests do
        import models.attention_lloca_mup as _att
        _att._XFORMERS_AVAILABLE = False
    import datagen
    from experiment import AmplitudeExperiment
    orig, stand_in, held = datagen.ensure_split_set, [], {}

    def split_set(specs, role, *args, **kw):
        if hard and role == "test":
            return {hard[0]: hard[1]}
        try:
            return orig(specs, role, *args, **kw)
        except RuntimeError as e:
            if role != "train" or "a steered pool is not generated here" not in str(e):
                raise
            # shortcut: a steered train pool gone from every site needs a GPU to rebuild (tools/steer_pool.py select);
            # the val/test predictions never read train, so the val pool stands in and preds_train.npz is dropped
            stand_in.append(str(e).split(":")[0])
            n_val = {r["name"]: r["n_val"] for r in held["exp"]._recipe_specs}   # n_events is part of the recipe id
            return orig([dict(x, n_events=n_val[x["process"]]) for x in specs], "val", *args, **kw)
    datagen.ensure_split_set = split_set
    exp = AmplitudeExperiment(cfg)
    held["exp"] = exp
    exp._init()
    exp.warm_start = True
    exp.init_physics(); exp.init_geometric_algebra()
    exp.init_data()
    exp.warm_start = False
    datagen.ensure_split_set = orig
    exp._train_stand_in = stand_in
    if cfg.data.get("memmap", False):
        # the reshift is built on the in-memory path only: a memmap run is refused only where a pool it reads was
        # D111-corrected after its training ended (it would be scored on the corrected target, not the one it trained
        # on; repo-reviewer 2026-11-30); one trained after the correction reads the target it trained on
        from tools.unshift_pools import _shifted_entries
        entries = _shifted_entries()
        span = AmplitudeExperiment._parent_span(os.path.join(run_dir, "models", "model_run0_best.pt"))
        hit = sorted(p for role in exp._pool_paths.values() for p in role.values()
                     if AmplitudeExperiment._reshift_wanted(p, entries, span))
        assert not hit, f"{run_dir}: memmap run on pools corrected after its training {hit}: no reshift on that path"
    exp._init_dataloader(); exp.init_model()
    assert np.isclose(float(exp.mom_div), saved["mom_div"], rtol=1e-6), (float(exp.mom_div), saved["mom_div"])
    for k in ("prepd_mean", "prepd_std"):
        got = [float(x) for x in getattr(exp, k)]
        assert np.allclose(got, saved[k], rtol=1e-6), f"{run_dir}: rebuilt {k} {got} != {saved[k]}"
    return exp, cfg


def one(run_dir, out_dir, seed=None, tf32=None, kit_hard=False, whole_test=False, zero_shot=False):
    exp, cfg = build(run_dir, out_dir, seed, tf32, kit_hard, whole_test, zero_shot)
    ema_applied = None if zero_shot else load_best_weights(exp.model, run_dir)
    exp.model.to(exp.device, dtype=exp.dtype).eval()
    exp.ema, exp.train_sampler = None, None
    exp.val_loss, exp.val_loss_no_reg, exp.val_mse = [], [], []
    exp.proc_val_losses, exp.proc_val_losses_no_reg = {}, {}
    exp._init_regularization()
    with torch.no_grad():
        exp._validate(0)
        exp.evaluate()
        if cfg.training.loss == "HETEROSC":
            # the predicted sigma per event (standardized log|M|^2 units), for the pulls
            # train too: sigma fitted where it was trained tells an optimization limit from a generalization gap
            loaders = [("val", exp.val_loader), ("test", exp.test_loader)]
            # the train events of preds_train (train_eval_loader, capped by evaluation.train_subsample): the training
            # loader itself went out of memory at D_train = 10^4 (2 GB and 8 GB CPU jobs, CC 65511976, 65515751)
            if getattr(exp, "train_eval_loader", None) is not None and not exp._train_stand_in:
                loaders.append(("train", exp.train_eval_loader))
            for role, loader in loaders:
                pr, tr, sg = exp._collect_predictions(loader)[:3]
                np.savez_compressed(os.path.join(out_dir, f"sigma_{role}.npz"), pred=pr, truth=tr, sigma=sg)
    if zero_shot:   # the rebuilt start must be the fine-tune's own logged step 0 (base_experiment.py:1451), else the read is not its zero-shot
        import re
        log = open(os.path.join(run_dir, "out_0.log")).read()
        m = re.search(r"validation before any update \(step 0\) ([-+0-9.eE]+)", log)
        assert m, f"{run_dir}/out_0.log: no step-0 validation line"
        v0, vr = float(m.group(1)), float(exp.val_loss_no_reg[-1])
        # shortcut: rel 1e-3 covers float32 reduction order on another GPU (TF32 off); tighten if a same-GPU rerun shows less
        assert abs(vr - v0) <= 1e-3 * abs(v0), f"zero-shot val_loss {vr:.6e} is not the logged step 0 {v0:.6e}"
    if exp._train_stand_in and os.path.exists(os.path.join(out_dir, "preds_train.npz")):
        os.remove(os.path.join(out_dir, "preds_train.npz"))   # val events under the train name: not a train read
    rec = {"run_dir": run_dir, "out_dir": out_dir, "train_pool_missing": exp._train_stand_in, "val_loss_rebuilt": exp.val_loss_no_reg[-1], "val_total_rebuilt": (exp.val_total[-1] if getattr(exp, "val_total", None) else None), "ema_applied": ema_applied, "zero_shot": zero_shot,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
           "files": sorted(f for f in os.listdir(out_dir) if f.startswith("preds_"))}
    json.dump(rec, open(os.path.join(out_dir, "eval_delta.json"), "w"), indent=1)
    print("EVAL_DELTA " + json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=None, help="override the run's seed (its random Lorentz frames)")
    ap.add_argument("--tf32", choices=("on", "off"), default=None, help="override training.allow_tf32")
    ap.add_argument("--kit-hard", action="store_true", help="test role = the KIT file's hard_test strata (docstring)")
    ap.add_argument("--whole-test", action="store_true",
                    help="lift data.eval_subsample: score the recipe's whole test role (two-loop u u~ g g: its whole bulk_test, not 10000)")
    ap.add_argument("--zero-shot", action="store_true",
                    help="a fine-tune run scored with its parent's weights as the fine-tune loaded them (its step 0), "
                         "written to <tag>_zs")
    ap.add_argument("--list", help="a file of run directories, one per line (long lists hang the login shell)")
    ap.add_argument("run_dirs", nargs="*")
    a = ap.parse_args()
    a.out_dir = os.path.expandvars(a.out_dir)   # '$SCRATCH/...' passed through a job script's "$@" arrives unexpanded
    if a.list:
        a.run_dirs += [l.strip() for l in open(a.list) if l.strip() and not l.startswith("#")]
    if len(a.run_dirs) > 1:
        # one process per run: memory held over from earlier runs pushed a 2 GB CPU job out of memory (CC job
        # 65069859, its 13th run), while one run alone peaks at 0.8 GB
        import subprocess
        extra = (["--seed", str(a.seed)] if a.seed is not None else []) + (["--tf32", a.tf32] if a.tf32 else []) \
            + (["--kit-hard"] if a.kit_hard else []) + (["--whole-test"] if a.whole_test else []) \
            + (["--zero-shot"] if a.zero_shot else [])
        bad = [rd for rd in a.run_dirs if subprocess.call([sys.executable, os.path.abspath(__file__), "--out-dir",
                                                           a.out_dir, *extra, rd]) != 0]
        print(f"EVAL_DELTA_DONE {len(a.run_dirs) - len(bad)}/{len(a.run_dirs)}", flush=True)
        sys.exit(1 if bad else 0)
    bad = []
    for rd in a.run_dirs:
        rd = rd if os.path.isabs(rd) else os.path.join(siteconf.PROJECT_DIR, rd)
        rd = os.path.normpath(rd)
        tag = "__".join(rd.split(os.sep)[-2:])
        try:
            sfx = (f"_seed{a.seed}" if a.seed is not None else "") + (f"_tf32{a.tf32}" if a.tf32 else "") + ("_zs" if a.zero_shot else "")
            one(rd, os.path.join(a.out_dir, tag + sfx), a.seed, None if a.tf32 is None else a.tf32 == "on", a.kit_hard,
                a.whole_test, a.zero_shot)
        except Exception:
            traceback.print_exc()
            print("EVAL_DELTA_FAIL " + json.dumps({"run_dir": rd}), flush=True)
            bad.append(rd)
    print(f"EVAL_DELTA_DONE {len(a.run_dirs) - len(bad)}/{len(a.run_dirs)}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
