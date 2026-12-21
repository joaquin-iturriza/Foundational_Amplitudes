#!/usr/bin/env python3
"""
run_trial.py  —  Per-job entrypoint for DyHPO-based multi-fidelity HPO.

Each HTCondor job runs this script once. It:
  1. Locks the shared DyHPO state on AFS, calls sampler.suggest(), unlocks.
  2. Checks the checkpoint index to decide whether to warm-start from a previous
     fidelity level for this HP configuration.
  3. Runs `python run.py` with the suggested HP params and fidelity overrides.
  4. Locks the state again, calls sampler.observe() with the result, unlocks.
  5. Registers the new training checkpoint in the checkpoint index.

Fidelity dimension:
  - t_steps : training steps (training.iterations = increment from previous level)
"""

import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import time

import numpy as np
import yaml
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, so siteconf imports from anywhere
import siteconf


# Make sweep/ importable from the project root
_project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_dir not in sys.path:
    sys.path.insert(0, _project_dir)

import subprocess

# ---------------------------------------------------------------
# SIGTERM handler — called when SLURM cancels the job.
# Reports the in-flight trial as failed so DyHPO can reuse the
# slot. Uses os._exit to avoid hanging on Python cleanup.
# ---------------------------------------------------------------
_sigterm_hp_idx   = None
_sigterm_state    = None
_sigterm_eos      = None

def _sigterm_handler(signum, frame):
    if _sigterm_hp_idx is not None and _sigterm_state is not None:
        try:
            from sweep.dyhpo_sampler import DyHPOSampler
            with DyHPOSampler.locked(_sigterm_state, _sigterm_eos) as sampler:
                sampler.report_failure(_sigterm_hp_idx)
            print(f"[run_trial] SIGTERM: reported failure for hp_idx={_sigterm_hp_idx}",
                  file=sys.stderr)
        except Exception as e:
            print(f"[run_trial] SIGTERM: report_failure failed: {e}", file=sys.stderr)
    os._exit(1)

signal.signal(signal.SIGTERM, _sigterm_handler)
from sweep.dyhpo_sampler import DyHPOSampler
from sweep.checkpoint_index import CheckpointIndex


def _sweep_dirs(cfg, sweep_name):
    if "sweep_dir" in cfg.get("paths", {}):
        d = os.path.join(cfg["paths"]["sweep_dir"], sweep_name)
        return d, d
    afs = os.path.join(cfg["paths"]["afs_sweep_dir"], sweep_name)
    eos = os.path.join(cfg["paths"]["eos_sweep_dir"], sweep_name)
    return afs, eos


RETRY_ATTEMPTS = 3
RETRY_DELAY_S  = 30


def load_config(path):
    with open(path) as f:
        from sweep.lr_law import require_explicit_defaults
        return require_explicit_defaults(siteconf.resolve(yaml.safe_load(f)), path)


def compute_hpo_objective(result: dict, scaling_law_cfg: dict) -> float | None:
    """
    Compute the geometric mean of per-dataset transfer ratios as the HPO objective.

    transfer_ratio_ds = val_loss_joint_ds / (C_ds · compute_ds^{-α_ds})

    Values < 1 mean joint training beats the solo scaling law prediction (positive
    transfer).  Returns None if scaling law params are unavailable.
    """
    proc_val_losses = result.get("proc_val_losses", {})
    compute_ds      = result.get("compute_ds", {})

    if not proc_val_losses or not compute_ds:
        return None

    # Load fitted params if available
    sl_params  = {}
    params_file = scaling_law_cfg.get("params_file")
    if params_file and os.path.exists(params_file):
        with open(params_file) as f:
            sl_params = json.load(f)

    alpha_priors = scaling_law_cfg.get("alpha_prior", {})

    ratios = []
    for ds_name, val_loss in proc_val_losses.items():
        compute = compute_ds.get(ds_name, 0)
        if compute <= 0 or val_loss <= 0:
            continue

        p     = sl_params.get(ds_name, {})
        alpha = p.get("alpha", alpha_priors.get(ds_name, 0.5))
        C     = p.get("C")   # None if scaling_law.py hasn't been run yet

        if C is None:
            # Without C we can't compute the transfer ratio — skip this dataset
            continue

        expected = C * (compute ** (-alpha))
        if expected > 0:
            ratios.append(val_loss / expected)

    if not ratios:
        return None

    return float(np.exp(np.mean(np.log(np.clip(ratios, 1e-10, None)))))


def _failure_penalty(sampler, cfg):
    """Worst-case val_loss to impute for a crashed/diverged trial.

    Returns ``max(observed) * margin`` so the penalty stays on the same scale as
    real losses (a fixed huge value would distort the GP's noise/lengthscale fit).
    With nothing observed yet there is no scale, so nothing is imputed: the trial stays in the diverged set, which
    the surrogate fit counts as the worst value seen (sweep/dyhpo/hpo_method.py); a fixed constant (it was 10.0,
    against losses of 1e-6..1e-3) would be an outlier of several decades in the standardised objective.
    Set ``dyhpo.failure_penalty: null`` to disable imputation entirely.
    """
    dy = cfg.get("dyhpo", {}) or {}
    if "failure_penalty" in dy and dy["failure_penalty"] is None:
        return None
    margin   = float(dy.get("failure_penalty_margin", 1.5))
    observed = [v for d in sampler._val_loss_history.values() for v in d.values()
                if v is not None and math.isfinite(v)]
    if not observed:
        return None
    worst = max(observed)
    # A signed objective (a heteroscedastic NLL can be <= 0): max*margin would be BETTER than the worst value
    # when it is negative, so step past it by the margin times its magnitude (or the spread when it is 0).
    return worst * margin if worst > 0 else worst + (margin - 1) * (abs(worst) or (worst - min(observed)) or 1.0)


def steps_to_target(result, target):
    """The first step at which a run's validation curve (result val_curve: val_loss_no_reg, one entry every
    validate_every steps, the first at step validate_every, and one at the last step; val_steps their steps) is at or below target, linear between the two validations
    around the crossing; None when it never gets there (critical_batch step 2: McCandlish et al.'s steps to a loss)."""
    v, n = result["val_curve"], int(result["validate_every"])
    st = result.get("val_steps") or [n * (i + 1) for i in range(len(v))]   # val_steps: the last step is off-cadence
    for i, x in enumerate(v):
        if x <= target:
            # the crossing validation's own step when there is no finite validation before it
            if i == 0 or not math.isfinite(v[i - 1]):
                return float(st[i])
            return st[i - 1] + (st[i] - st[i - 1]) * (v[i - 1] - target) / (v[i - 1] - x)
    return None


def _objective_value(cfg, result):
    """What DyHPO observes from a run's result json: result[cfg["objective"]], default "val_loss" (the best
    checkpoint's val_loss_no_reg). A sign-head search sets `objective: val_total` (the magnitude loss plus the sign
    head's cross-entropy at that checkpoint, experiment._val_total). A result without the key fails the trial: a
    silent fall-back would mix two objectives in one surrogate."""
    key = cfg.get("objective", "val_loss")
    if key == "steps_to_target":   # needs objective_target; a run that never reaches it fails (the penalty)
        s = steps_to_target(result, float(cfg["objective_target"]))
        if s is None:
            raise ValueError(f"steps_to_target: validation never at or below {cfg['objective_target']}")
        return s
    if key not in result:
        raise KeyError(f"objective {key} not in the run's result ({sorted(result)[:8]}...)")
    return float(result[key])


def result_fields(res):
    """(val_loss_no_reg, objective name, objective value) from a detached trial's RESULT_JSON. Since the fix of the
    sign-head search's report, `val_loss` is always the best checkpoint's val_loss_no_reg and the objective has its own
    `objective_value`. A line written before it (no `objective_value`) carried the objective in `val_loss`: then
    val_loss_no_reg is known only when the objective was val_loss itself, else None (read it from the trial's result
    json, `result_path`)."""
    name = res.get("objective", "val_loss")
    if "objective_value" in res:
        return res.get("val_loss"), name, res["objective_value"]
    v = res.get("val_loss")
    return (v if name == "val_loss" else None), name, v


def zero_shot_score(lines, classes):
    """(score, per-probe MSE) from tools/zero_shot_parent.py's stdout: every ZERO_SHOT record must carry a finite
    mse_logm2_real with its physics check ok (or allowed), else ValueError (a partial read would be another objective).
    score: the geometric mean over classes of the class geometric mean of the probes' MSE of log|M|^2 (`classes`:
    {probe: class}; a probe not in it is its own class). warm_start step 11 (analysis/catalog_v4/ws_objective_check.py,
    score_HD4): this form of the read tracks the deciding PP4/EE4 reads across restarts, r 0.94/0.92 and 0.97/0.98."""
    mse, bad = {}, {}
    for line in lines:
        if not line.startswith("ZERO_SHOT "):
            continue
        d = json.loads(line[len("ZERO_SHOT "):])
        p, x = d.get("probe") or "?", d.get("mse_logm2_real")
        st = (d.get("physics") or {}).get("status", "unchecked")
        if "error" in d or x is None or not math.isfinite(x) or st not in ("ok", "allowed"):
            bad[p] = d.get("error") or f"mse {x}, physics {st}"
        else:
            mse[p] = float(x)
    if bad or not mse:
        raise ValueError(f"zero-shot objective: {len(bad)} probes unread ({dict(list(bad.items())[:3])}), {len(mse)} read")
    by = {}
    for p, x in mse.items():
        by.setdefault(classes.get(p, p), []).append(math.log(x))
    return math.exp(float(np.mean([np.mean(v) for v in by.values()]))), mse


def _probe_classes(project_dir):
    """{probe: class} for the catalog_v4 probe names (prefix_<process>): the class of v4_<process> in
    analysis/catalog_v4/census_classes.json (mixture_ab.class_of)"""
    c = json.load(open(os.path.join(project_dir, "analysis", "catalog_v4", "census_classes.json")))["classes"]
    m = {x: rep for rep, members in c.items() for x in members}
    return lambda probe: m.get("v4_" + probe.split("_", 1)[1], "v4_" + probe.split("_", 1)[1])


def _claim(path):
    """True when this call created `path` (mkdir is atomic, also on EOS and Lustre), False when it already existed."""
    try:
        os.mkdir(path)
        return True
    except FileExistsError:
        return False


def _zero_shot_objective(zs, run_dir, project_dir):
    """The trial's final model read zero-shot on `zs["recipe"]` (every probe, its `split`, default test) with
    tools/zero_shot_parent.py, as the job scripts read an axis: one recipe file per probe, --signed-magnitude.
    Returns {"score", "n_probes", "recipe", "split"}; the per-probe MSE goes to <run_dir>/zero_shot_objective.json."""
    import tempfile
    rec = yaml.safe_load(open(os.path.join(project_dir, zs["recipe"])))
    top = {k: v for k, v in rec.items() if k != "processes"}
    split = zs.get("split", "test")
    with tempfile.TemporaryDirectory(prefix="zz_zs_objective_", dir=os.environ.get("SCRATCH")) as tmp:
        files = []
        for pr in rec["processes"]:
            f = os.path.join(tmp, pr["name"] + ".yaml")
            yaml.safe_dump({**top, "processes": [pr]}, open(f, "w"))
            files.append(f)
        cmd = [sys.executable, os.path.join(project_dir, "tools", "zero_shot_parent.py"), "--parent", run_dir,
               "--split", split, "--eval-subsample", str(zs.get("eval_subsample", 2000)), "--signed-magnitude"] + files
        print(f"[run_trial] zero-shot objective: {len(files)} probes of {zs['recipe']} ({split})", flush=True)
        proc = subprocess.run(cmd, cwd=project_dir, capture_output=True, text=True)
    sys.stdout.write("".join(l + "\n" for l in proc.stdout.splitlines() if l.startswith("ZERO_SHOT ")))
    if proc.returncode != 0:
        raise RuntimeError(f"zero_shot_parent.py exited {proc.returncode}: {proc.stderr[-800:]}")
    cls = _probe_classes(project_dir)
    lines = proc.stdout.splitlines()
    probes = [json.loads(l[len("ZERO_SHOT "):]).get("probe") for l in lines if l.startswith("ZERO_SHOT ")]
    score, mse = zero_shot_score(lines, {p: cls(p) for p in probes if p})
    if len(mse) != len(files):
        raise ValueError(f"zero-shot objective: {len(mse)} of {len(files)} probes read")
    out = {"score": score, "n_probes": len(mse), "recipe": zs["recipe"], "split": split}
    json.dump(dict(out, mse=mse), open(os.path.join(run_dir, "zero_shot_objective.json"), "w"), indent=0)
    return out


def _check_objective(cfg):
    """val_total weighs the sign cross-entropy by training.sign_loss_weight: searched, DyHPO would drive it to 0.
    zero_shot_score is the zero-shot read's score: it needs its zero_shot_objective block, and the block its objective."""
    if (cfg.get("objective") == "zero_shot_score") != bool(cfg.get("zero_shot_objective")):
        raise ValueError("objective zero_shot_score and a zero_shot_objective block go together")
    if cfg.get("zero_shot_objective") and cfg.get("cells"):
        raise ValueError("zero_shot_objective with cells: not implemented")
    if (cfg.get("objective") == "steps_to_target") != ("objective_target" in cfg):
        raise ValueError("objective steps_to_target and objective_target go together")
    if cfg.get("objective") == "val_total":
        searched = {e["name"] for e in cfg.get("search_space", [])}
        if "training.sign_loss_weight" in searched:
            raise ValueError("objective val_total with training.sign_loss_weight searched: the objective would "
                             "follow its own weight")


def parse_hp(kvs):
    """--hp k=v ... -> {k: v}, each value YAML-read and given the expansion the sweep config's fixed_params get
    (siteconf.resolve: ${PROJECT_DIR}, foreign roots); unexpanded, Hydra reads ${PROJECT_DIR} as a missing interpolation
    (2026-12-21: the six loop_transfer_uudd Sinp runs, data.input_stats_from)"""
    hp = {}
    for kv in kvs:
        k, _, v = kv.partition("=")
        hp[k] = yaml.safe_load(v)
    return siteconf._expand(hp)


def format_value(v):
    if isinstance(v, float):
        return f"{v:.6e}"
    return str(v)


# keys run_trial sets itself for every trial (below): never re-rooted from the base run's values
_TRIAL_SET = {"base_dir", "run_dir", "exp_name", "training.result_path", "training.iterations"}


def _rerooted_base_paths(base):
    """`++key=value` overrides for the base run's paths written on another site: a run copied from CC-IN2P3 to lxplus
    keeps /sps/... paths in its config.yaml (data.processes_file), which do not exist here; each string leaf under
    another site's project_dir is re-rooted onto this site's (siteconf._expand_str), except the keys set per trial."""
    import yaml
    try:
        with open(os.path.join(base, "config.yaml")) as f:
            tree = yaml.safe_load(f) or {}
    except OSError:
        return []
    out = []

    def walk(node, pre):
        for k, v in node.items():
            key = pre + str(k)
            if isinstance(v, dict):
                walk(v, key + ".")
            elif isinstance(v, str) and key not in _TRIAL_SET:
                new = siteconf._expand_str(v)
                if new != v:
                    out.append("++%s=%s" % (key, new))
    walk(tree, "")
    return out


def build_command(cfg, hp_params, run_dir, run_idx, result_path, t_steps,
                  warm_start_idx=None, increment_steps=None):
    project_dir = cfg["paths"]["project_dir"]
    run_script  = os.path.join(project_dir, "run.py")
    sweep_name  = cfg["sweep_name"]

    cmd = [sys.executable, run_script]
    # base_config (a run directory holding its resolved config.yaml): every trial starts from that run's exact
    # configuration instead of config/amplitudes.yaml, so a search around an existing run differs from it only in the
    # fixed_params and the searched HPs (the Muon test's searches around the catalog_v3 short pretraining). Every
    # override is then `++key=value` (add or override: the run's config may predate a key, e.g. training.muon_*).
    base = cfg.get("base_config")
    pre = "++" if base else ""
    if base:
        cmd += ["--config-path", base, "--config-name", "config", "run_name=null"]
        # a base run's config.yaml has no hydra block: without these hydra writes outputs/<date>/.hydra/ and run.log under
        # the checkout (EOS on lxplus: EIO there failed trials), which config/hydra.yaml turns off for the default config
        cmd += ["hydra.output_subdir=null", "hydra.run.dir=.", "hydra/job_logging=none", "hydra/hydra_logging=none"]
        cmd += _rerooted_base_paths(base)
        # a base run from before D907 has no data.train_draw, which reads as "old run" (prefix rows): a new trial draws
        # by its own seed unless its fixed_params set the key (overrides come later, last wins)
        cmd.append("++data.train_draw=seed")
        # D829: TF32 off in every new run; a base run from before it carries training.allow_tf32: true (ft_edge step 6,
        # 2026-12-14: 30 runs inherited it from their parents) unless the fixed_params set the key
        cmd.append("++training.allow_tf32=false")
    else:
        cmd.append("local=none")

    # Fixed params (excluding training.iterations — set below)
    skip_keys = {"training.iterations"}
    for key, val in cfg.get("fixed_params", {}).items():
        if key not in skip_keys:
            # the command is an argv, never a shell line: a quoted list reaches Hydra as a string (Hydra keeps quotes
            # as its string syntax, so a quoted scalar such as layout "2.0" is meant and allowed)
            assert not (isinstance(val, str) and val[:1] in "'\"" and val[-1:] == val[:1] and val[1:2] in "[{"), \
                f"fixed_params {key}={val}: a quoted list or dict reaches Hydra as a string (write it bare)"
            cmd.append(f"{pre}{key}={val}")

    # Suggested HP params
    for key, val in hp_params.items():
        cmd.append(f"{pre}{key}={format_value(val)}")

    cmd.append(f"training.iterations={increment_steps}")
    cmd.append(f"training.is_dyhpo_run=true")

    # Run dir and index for output organisation
    cmd.append(f"base_dir={project_dir}")
    cmd.append(f"run_dir={run_dir}")
    cmd.append(f"exp_name={sweep_name}")

    # Always pass increment_steps so scheduler logic has it explicitly at every fidelity level
    cmd.append(f"training.increment_steps={increment_steps}")

    if warm_start_idx is not None:
        # Resume from previous fidelity level checkpoint
        cmd.append(f"warm_start_idx={warm_start_idx}")
    else:
        # Cold start
        cmd.append("warm_start_idx=null")

    cmd.append(f"training.result_path={result_path}")

    return cmd


def _run_cells(cfg, hp_params, run_dir, results_dir, hp_idx, t_steps, project_dir):
    """A trial that is several runs at one HP point (cfg["cells"]: [{name, steps, params: {key: value}}]): each cell
    is one run.py with the sweep's fixed_params, the trial's HPs, its own steps (training.iterations and the
    scheduler's increment) and its own params, run one after the other in <run_dir>/<name>. The objective is the
    geometric mean of the cells' best-checkpoint val_loss_no_reg, so every cell's relative gain counts equally (as
    the default loss aggregation weighs processes) and the best point is not tuned to one cell. Any failed cell fails
    the trial (no partial mean). Returns (objective, {cell: val_loss_no_reg}, summary result path)."""
    pre = "++" if cfg.get("base_config") else ""
    os.makedirs(run_dir, exist_ok=True)
    per_cell, logs = {}, []
    for c in cfg["cells"]:
        cell_dir = os.path.join(run_dir, c["name"])
        res = os.path.join(results_dir, f"hp{hp_idx:04d}_t{t_steps}_{c['name']}_{int(time.time())}.json")
        cmd = build_command(cfg, hp_params, cell_dir, 0, res, t_steps, increment_steps=int(c["steps"]))
        cmd += [f"{pre}{k}={v}" for k, v in (c.get("params") or {}).items()]
        print(f"[run_trial] cell {c['name']}: {' '.join(cmd)}", flush=True)
        if subprocess.run(cmd, cwd=project_dir).returncode != 0:
            raise RuntimeError(f"cell {c['name']}: run.py failed")
        with open(res) as f:
            per_cell[c["name"]] = float(json.load(f)["val_loss"])
        _drop_last_model(cfg, cell_dir, 0, t_steps)
        print(f"[run_trial] cell {c['name']}  val_loss_no_reg={per_cell[c['name']]:.6g}", flush=True)
    obj = math.exp(sum(math.log(v) for v in per_cell.values()) / len(per_cell))
    summary = os.path.join(results_dir, f"hp{hp_idx:04d}_t{t_steps}_{int(time.time())}.json")
    with open(summary, "w") as f:
        json.dump({"val_loss": obj, "aggregation": "geometric_mean_over_cells", "cells": per_cell,
                   "hp": hp_params}, f, indent=1)
    return obj, per_cell, summary


def _drop_last_model(cfg, run_dir, run_idx, t_steps):
    """A trial that ended at its sweep's top fidelity keeps only its best checkpoint: the last model
    (model_run<i>.pt[.gz]) is read only to warm-start a higher fidelity, and every reported value and every
    fine-tune parent is the best checkpoint (CLAUDE.md "Reported values"; the user's call of 2026-10-09: the last
    models were half of the 212 GB of runs/ on CC-IN2P3 with /sps/lpnhe at 98%)."""
    sched = (cfg.get("fidelity_schedule") or {}).get("t_steps") or [t_steps]
    if t_steps < max(sched):
        return
    models = os.path.join(run_dir, "models")
    best = [os.path.join(models, f"model_run{run_idx}_best.pt{z}") for z in (".gz", "")]
    if not any(os.path.exists(f) for f in best):
        return                                     # no best checkpoint: keep the only model there is
    for z in (".gz", ""):
        f = os.path.join(models, f"model_run{run_idx}.pt{z}")
        if os.path.exists(f):
            os.remove(f)
            print(f"[run_trial] removed the last model {f} (the best checkpoint is kept)")


def _pack_plots(run_dir):
    """Every plots_<i>/ under the trial's run dir (its sigma_stage's and its cells' too) packed into one
    <run_dir>/plots.tar (its .png and .pdf; data such as per_process_metrics.json stay), checked member by member against the disk before the originals go: a trial left ~15 of its
    ~32 inodes there, and Jean Zay's WORK file quota (500k) filled on 3.7k s4bft trials (2026-12-15). Plotting stays
    on; read a plot with `tar -xf plots.tar <member>`. out_*.log and sigma_stage's data files stay as they are:
    experiment.py (the orders source), tools/eval_delta.py and fine-tunes based on <run>/sigma_stage read them."""
    import tarfile
    dirs = sorted(os.path.join(r, d) for r, ds, _ in os.walk(run_dir) for d in ds
                  if re.fullmatch(r"plots_\d+", d) and not os.path.islink(os.path.join(r, d)))
    # only figures: per_process_metrics.json and any other data in plots_<i>/ stay (analysis/common/readers.metrics)
    # a set: a plots_<i>/ nested in another is walked twice (runs/ho2_pre_TLL_*_perm, 2026-12-16)
    files = sorted({os.path.join(r, f) for d in dirs for r, _, fs in os.walk(d) for f in fs if f.endswith((".png", ".pdf"))})
    if not files:
        return
    n = 0                                          # a later pack of the same dir gets its own tar
    while os.path.exists(os.path.join(run_dir, "plots.tar" if n == 0 else "plots.%d.tar" % n)):
        n += 1
    out = os.path.join(run_dir, "plots.tar" if n == 0 else "plots.%d.tar" % n)
    try:
        with tarfile.open(out + ".part", "w") as tf:
            for f in files:
                tf.add(f, arcname=os.path.relpath(f, run_dir))
        with tarfile.open(out + ".part") as tf:
            got = {m.name: m.size for m in tf.getmembers()}
        want = {os.path.relpath(f, run_dir): os.path.getsize(f) for f in files}
        if got != want:
            raise OSError("plots.tar lists %d members, the disk holds %d files" % (len(got), len(want)))
        os.replace(out + ".part", out)
    except OSError as e:                           # a full disk keeps the plots as they are
        print(f"[run_trial] plots not packed: {e}")
        if os.path.exists(out + ".part"):
            os.remove(out + ".part")
        return
    for f in files:
        os.remove(f)
    for d in dirs:                                 # a plots dir left with nothing in it goes
        for r, _, _ in sorted(os.walk(d), key=lambda w: -len(w[0])):
            if not os.listdir(r):
                os.rmdir(r)
    print(f"[run_trial] packed {len(files)} plot files of {len(dirs)} plots dirs into {out}")


def _write_summary(cfg, sampler, eos_dir):
    results = sampler.all_results()
    best    = sampler.best_result()
    # what the sampler holds is the observed objective (its field is named val_loss whatever the objective is)
    # (with a scaling law, the transfer-ratio hpo_obj where it could be computed, the configured objective elsewhere)
    obj = cfg.get("objective", "val_loss")
    if cfg.get("scaling_law"):
        obj = f"hpo_obj/{obj}"

    lines = [
        f"Sweep: {cfg['sweep_name']}",
        f"Evaluations completed: {len(results)}",
    ]
    if best:
        params, loss = best
        lines += [f"Best {obj}: {loss:.6g}", "Best params:"]
        for k, v in params.items():
            lines.append(f"  {k} = {v}")
    lines.append("")
    lines.append("Top-10 results (across all fidelity levels):")
    for r in results[:10]:
        ps = "  ".join(
            f"{k.split('.')[-1]}={v:.3g}" if isinstance(v, float) else f"{k.split('.')[-1]}={v}"
            for k, v in r['params'].items()
        )
        lines.append(
            f"  hp_{r['hp_idx']:04d}  {obj}={r['val_loss']:.6f}"
            f"  t_steps={r['t_steps']}  {ps}"
        )

    os.makedirs(eos_dir, exist_ok=True)
    with open(os.path.join(eos_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _gpu_name():
    """The GPU this trial ran on (a sweep's trials may run on different GPU types), None without CUDA."""
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Run one DyHPO trial on a compute node")
    parser.add_argument("--sweep-config",  required=True)
    parser.add_argument("--trial-idx",     type=int, required=True,
                        help="Submission-time index (for logging only)")
    parser.add_argument("--t-steps-cap",   type=int, default=None,
                        help="Cap the suggested t_steps to this value (for low-fidelity jobs)")
    parser.add_argument("--fixed-hp-idx",  type=int, default=None,
                        help="Skip DyHPO suggest and run this specific HP config")
    parser.add_argument("--fixed-t-steps", type=int, default=None,
                        help="Fixed t_steps for finalization jobs (requires --fixed-hp-idx)")
    # Detached mode (sweep/drive.py): the driver holds the DyHPO state and hands this job
    # its configuration; the job never touches a shared state file and reports back with
    # one RESULT_JSON line on stdout. That is what lets one sweep run on several sites.
    parser.add_argument("--detached", action="store_true",
                        help="No shared state: --hp-idx/--t-steps/--hp given, result printed as RESULT_JSON")
    parser.add_argument("--hp-idx", type=int, default=None)
    parser.add_argument("--t-steps", type=int, default=None)
    parser.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE",
                        help="one hyper-parameter (repeatable); values parsed as YAML")
    args = parser.parse_args()
    if args.detached and (args.hp_idx is None or args.t_steps is None):
        parser.error("--detached needs --hp-idx and --t-steps")

    cfg        = load_config(args.sweep_config)
    _check_objective(cfg)
    sweep_name = cfg["sweep_name"]
    project_dir= cfg["paths"]["project_dir"]

    afs_dir, eos_dir = _sweep_dirs(cfg, sweep_name)
    results_dir= os.path.join(eos_dir, "results")
    for _try in range(5):  # EOS FUSE: concurrent trials creating the same dir can see ENOENT transiently
        try:
            os.makedirs(results_dir, exist_ok=True)
            break
        except FileNotFoundError:
            if _try == 4:
                raise
            time.sleep(5 * (_try + 1))

    state_path  = os.path.join(afs_dir, "dyhpo_state.pkl")
    ckpt_index_path = os.path.join(afs_dir, "checkpoint_index.json")

    print(f"[run_trial] Sweep: {sweep_name}  |  trial_idx: {args.trial_idx}")

    # ---------------------------------------------------------------
    # 1. Ask DyHPO for the next (hp_config, fidelity) to evaluate
    #    — or use fixed values for finalization jobs
    # ---------------------------------------------------------------
    eos_output_path = os.path.join(eos_dir, "dyhpo_surrogate")
    os.makedirs(eos_output_path, exist_ok=True)

    if args.detached:
        hp_idx, t_steps = args.hp_idx, args.t_steps
        hp_params = parse_hp(args.hp)
        print(f"[run_trial] DETACHED hp_idx={hp_idx}  t_steps={t_steps}")
    elif args.fixed_hp_idx is not None:
        t_steps = args.fixed_t_steps
        with DyHPOSampler.locked(state_path, eos_output_path) as sampler:
            hp_idx    = args.fixed_hp_idx
            hp_params = sampler.candidates_raw[hp_idx]
        print(f"[run_trial] FIXED hp_idx={hp_idx}  t_steps={t_steps}")
    else:
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            try:
                with DyHPOSampler.locked(state_path, eos_output_path) as sampler:
                    hp_idx, hp_params, t_steps = sampler.suggest(max_t_steps=args.t_steps_cap)
                break
            except Exception as e:
                if attempt == RETRY_ATTEMPTS:
                    raise RuntimeError(f"Failed to get DyHPO suggestion after {RETRY_ATTEMPTS} attempts: {e}") from e
                print(f"[run_trial] suggest() failed (attempt {attempt}): {e}", file=sys.stderr)
                time.sleep(RETRY_DELAY_S)

    print(f"[run_trial] hp_idx={hp_idx}  t_steps={t_steps}")
    print(f"[run_trial] HP params: {hp_params}")

    # Arm SIGTERM handler now that we know which trial to report as failed
    global _sigterm_hp_idx, _sigterm_state, _sigterm_eos
    _sigterm_hp_idx = hp_idx
    _sigterm_state  = None if args.detached else state_path      # detached: nothing shared to report to
    _sigterm_eos    = eos_output_path

    # ---------------------------------------------------------------
    # 2. Check checkpoint index — resume or cold start?
    # ---------------------------------------------------------------
    if args.detached:
        prev = None                                   # detached trials cold-start
    else:
        with CheckpointIndex(ckpt_index_path) as idx:
            prev = idx.lookup(hp_idx)

    run_dir = os.path.join(project_dir, "runs", sweep_name, f"trial_{hp_idx:04d}")

    can_warm_start = prev is not None and prev['t_steps'] < t_steps

    if can_warm_start:
        warm_start_idx  = prev['run_idx']
        prev_t_steps    = prev['t_steps']
        increment_steps = t_steps - prev_t_steps
        run_idx         = warm_start_idx + 1
        print(f"[run_trial] Resuming hp_{hp_idx:04d} from run_idx={warm_start_idx} "
              f"(t={prev_t_steps} → {t_steps}, +{increment_steps} steps)")
    else:
        warm_start_idx  = None
        increment_steps = t_steps
        run_idx         = 0
        print(f"[run_trial] Cold start hp_{hp_idx:04d}")
        # A cold start never reuses a run dir: an earlier attempt at this point (one that failed at start-up, or a
        # trial moved here by rebalance.py) leaves its dir, and run.py refuses an existing one, so the rerun would die
        # in seconds. The old dir is kept (nothing is deleted) and this attempt takes the first free _r<k> name.
        # Two jobs of one hp_idx starting together (a same-seed retrain) both saw the dir free and the second died in
        # run.py; each name is now claimed by an atomic mkdir under runs/<sweep>/.claims before it is used.
        claims = os.path.join(project_dir, "runs", sweep_name, ".claims")
        os.makedirs(claims, exist_ok=True)
        k = 1
        base_run_dir = run_dir
        while os.path.exists(run_dir) or not _claim(os.path.join(claims, os.path.basename(run_dir))):
            run_dir = f"{base_run_dir}_r{k}"
            k += 1
        if run_dir != base_run_dir:
            print(f"[run_trial] {base_run_dir} exists: this attempt runs in {run_dir}")

    # Use t_steps for unique result filename (encodes fidelity level without listing all dataset sizes)
    result_path = os.path.join(results_dir, f"hp{hp_idx:04d}_t{t_steps}_{int(time.time())}.json")

    # ---------------------------------------------------------------
    # 3. Run training
    # ---------------------------------------------------------------
    cmd = build_command(
        cfg, hp_params, run_dir, run_idx, result_path,
        t_steps,
        warm_start_idx=warm_start_idx,
        increment_steps=increment_steps,
    )
    print(f"[run_trial] Running: {' '.join(cmd)}")

    try:
        if cfg.get("cells"):
            # several runs at this HP point, the objective their geometric mean (_run_cells)
            assert warm_start_idx is None, "a cells trial is single-fidelity: it never warm-starts"
            val_loss, proc_val_losses, result_path = _run_cells(cfg, hp_params, run_dir, results_dir, hp_idx,
                                                                t_steps, project_dir)
            result = {"val_loss": val_loss}
            obj_value = _objective_value(cfg, result)
        else:
            proc = subprocess.run(cmd, cwd=project_dir)
            if proc.returncode != 0:
                raise RuntimeError(f"run.py exited with code {proc.returncode}")

            with open(result_path) as f:
                result = json.load(f)
            # zero_shot_objective: {recipe, split, eval_subsample}: the trial's model read zero-shot on a held-out set
            # (before _drop_last_model), its score the result's zero_shot_score (objective: zero_shot_score)
            if cfg.get("zero_shot_objective"):
                zs = _zero_shot_objective(cfg["zero_shot_objective"], run_dir, project_dir)
                result["zero_shot_score"] = zs["score"]
                result["zero_shot"] = zs
                with open(result_path, "w") as f:
                    json.dump(result, f, indent=2)
            # the objective DyHPO observes (val_loss_no_reg unless the config names another key) and, separately,
            # the best checkpoint's val_loss_no_reg: each reported under its own name, never one in the other's field
            obj_value       = _objective_value(cfg, result)
            val_loss        = float(result["val_loss"]) if "val_loss" in result else None
            proc_val_losses = result.get("proc_val_losses")
            _drop_last_model(cfg, run_dir, run_idx, t_steps)
        _pack_plots(run_dir)

        # Use transfer-ratio geometric mean as HPO objective when scaling law
        # params are available; fall back to the configured objective otherwise.
        hpo_obj = compute_hpo_objective(result, cfg.get("scaling_law", {}))
        observe_loss = hpo_obj if hpo_obj is not None else obj_value
        obj_name = cfg.get("objective", "val_loss")
        print(f"[run_trial] hp_{hp_idx:04d}  t_steps={t_steps}"
              + (f"  val_loss_no_reg={val_loss:.6f}" if val_loss is not None else "")
              + (f"  {obj_name}={obj_value:.6f}" if obj_name != "val_loss" else "")
              + (f"  hpo_obj={hpo_obj:.4f}" if hpo_obj is not None else ""))

        # -----------------------------------------------------------
        # 4. Report result to DyHPO surrogate (detached: to the driver, via stdout)
        # -----------------------------------------------------------
        if args.detached:
            print("RESULT_JSON " + json.dumps({
                "hp_idx": hp_idx, "t_steps": t_steps, "trial_idx": args.trial_idx,
                "val_loss": val_loss, "objective": obj_name, "objective_value": obj_value,
                "observe_loss": float(observe_loss),
                "hpo_obj": hpo_obj, "proc_val_losses": proc_val_losses,
                "result_path": result_path, "run_dir": run_dir, "gpu": _gpu_name()}), flush=True)
            return
        with DyHPOSampler.locked(state_path, eos_output_path) as sampler:
            sampler.observe(hp_idx, t_steps, observe_loss, proc_val_losses)

            range_ext_cfg = cfg.get("range_extension", {})
            if range_ext_cfg.get("enabled", False):
                ext_kwargs = {k: v for k, v in range_ext_cfg.items() if k != "enabled"}
                extended = sampler.check_and_extend_ranges(**ext_kwargs)
                for name, info in extended.items():
                    print(
                        f"[run_trial] Range extended: {name} {info['direction']}"
                        f"  {info['old_bound']:.3g} -> {info['new_bound']:.3g}"
                        f"  (extension #{info['extension_count']})"
                    )

            _write_summary(cfg, sampler, eos_dir)

        # -----------------------------------------------------------
        # 5. Register new checkpoint in index
        # -----------------------------------------------------------
        with CheckpointIndex(ckpt_index_path) as idx:
            idx.register(hp_idx, run_dir, run_idx, t_steps, t_steps,
                         trial_idx=args.trial_idx)

    except Exception as e:
        print(f"[run_trial] Trial FAILED: {e}", file=sys.stderr)
        if args.detached:
            print("RESULT_JSON " + json.dumps({"hp_idx": hp_idx, "t_steps": t_steps,
                                              "trial_idx": args.trial_idx, "failed": True,
                                              "error": str(e)[:300]}), flush=True)
            sys.exit(1)
        if args.fixed_hp_idx is None:
            try:
                with DyHPOSampler.locked(state_path, eos_output_path) as sampler:
                    # Impute a finite worst-case loss so the surrogate LEARNS this
                    # region is bad. report_failure() alone only drops this exact
                    # hp_idx from the candidate pool; it feeds the GP nothing, so
                    # the GP keeps proposing nearby points that diverge the same
                    # way (this is exactly how a feature arm that diverges in one
                    # HP corner can lose ~all its trials — see the scalar A/B arm,
                    # which crashed 14/15 on a CUDA index-OOB after diverging).
                    penalty = _failure_penalty(sampler, cfg)
                    if penalty is not None:
                        sampler.observe(hp_idx, t_steps, penalty, None)
                        print(f"[run_trial] imputed failure penalty "
                              f"val_loss={penalty:.4f} for hp_{hp_idx:04d}",
                              file=sys.stderr)
                    sampler.report_failure(hp_idx)
            except Exception as cleanup_err:
                print(f"[run_trial] report_failure: {cleanup_err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
