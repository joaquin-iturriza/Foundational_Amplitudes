#!/usr/bin/env python3
"""
sweep_manager.py  —  Cross-sweep, priority-aware SLURM submitter for DyHPO sweeps.

PROBLEM THIS SOLVES
-------------------
Each sweep generates `jobs/trial_XXXX.sh` scripts (see generate_sweep.py). All
trials of one sweep share a DyHPO surrogate, but they only inform each other when
earlier trials `observe()` before later ones `suggest()`. If you submit a whole
sweep at once and many GPUs free up together, every trial calls `suggest()`
against an empty surrogate — so the feedback is lost.

When you run SEVERAL sweeps at once you can fix this for free: submit one trial of
each sweep first, then the second of each, and so on. Across sweeps the cluster
stays full; within a sweep, trial N+1 starts strictly after trial N has had a
chance to run — restoring the DyHPO feedback loop.

HOW IT WORKS
------------
This tool submits trials interleaved across sweeps and stamps each job with a
SLURM `nice` value encoding its *round*:

    for sweep s with weight w_s, its j-th still-pending trial (by trial index)
        round = j // w_s
        nice  = round * ROUND_GAP

Equal round  -> equal nice -> jobs run together (fill free GPUs).
Higher round -> higher nice -> strictly lower priority (runs later).
weight w_s>1 -> w_s trials per round -> that sweep advances w_s times faster.

`nice` is the right lever: non-privileged users may RAISE their own jobs' nice
(lower their own priority); we never need operator rights or negative nice.

USAGE (run this ON Jean Zay — it shells out to sbatch/squeue/scontrol)
--------------------------------------------------------------------
    # Submit one or more sweeps, interleaved (weight defaults to 1):
    python sweep/sweep_manager.py submit <sweeps_dir>/sweepA <sweeps_dir>/sweepB

    # Give a sweep more trials per round (finishes faster), then re-order queue:
    python sweep/sweep_manager.py boost sweepA --weight 3

    # Re-interleave everything still pending (e.g. after adding a new sweep):
    python sweep/sweep_manager.py rebalance

    # Show per-sweep running / pending / done:
    python sweep/sweep_manager.py status

    # Cancel all of a sweep's jobs:
    python sweep/sweep_manager.py cancel sweepA

Add `--dry-run` to any command to print the sbatch/scontrol calls without running
them. Registry defaults to ~/.sweep_manager/registry.json (override --registry).
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, so siteconf imports from anywhere
import siteconf
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # sweep/, for ordering (prune imports this module too)
import ordering  # noqa: E402


DEFAULT_REGISTRY = os.path.expanduser("~/.sweep_manager/registry.json")
DEFAULT_ROUND_GAP = 100_000   # priority penalty per round; bump if fairshare swings dominate
DURATION_NICE_PER_MIN = 1_000 # chained submissions: nice per minute a sweep's trials are shorter than the longest
DEFAULT_CAPACITY = 30         # GPUs a chained batch should keep busy (site pick's "at once"; override --capacity)
MAX_CHAIN_WIDTH = 3           # a lone sweep must not run every trial at once just because GPUs are free
ORDER_NICE_STEP = 10_000      # waves: nice per dispatch rank (ordering.dispatch_order), longest trials first


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def load_registry(path):
    if not os.path.exists(path):
        return {"round_gap": DEFAULT_ROUND_GAP, "sweeps": {}}
    with open(path) as f:
        reg = json.load(f)
    reg.setdefault("round_gap", DEFAULT_ROUND_GAP)
    reg.setdefault("sweeps", {})
    return reg


def save_registry(path, reg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(reg, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def sweep_name_from_dir(d):
    return os.path.basename(os.path.normpath(d))


# --------------------------------------------------------------------------- #
# SLURM helpers
# --------------------------------------------------------------------------- #
def _run(cmd, dry_run=False, capture=True):
    """Run a command. In dry-run, print and return ''. Returns stdout (stripped)."""
    if dry_run:
        print("  [dry-run] " + " ".join(cmd))
        return ""
    res = subprocess.run(cmd, capture_output=capture, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}"
        )
    return (res.stdout or "").strip()


def write_prebuild_script(sweep_dir, cfg):
    """Write `<sweep_dir>/prebuild.sh` for a recipe-based sweep config dict.
    Returns (script, spec, seed) or None if the sweep isn't recipe-based. This is
    the single source of truth for the prebuild job, shared by generate_sweep
    (emit at generation) and ensure_prebuild_script (emit at submission)."""
    fp = cfg.get("fixed_params", {})
    if str(fp.get("data.source", "files")) != "recipes":
        return None
    spec = fp.get("data.processes_file")
    if not spec:
        return None
    seed    = int(fp.get("data.seed", 42))
    cfg     = siteconf.resolve(cfg)
    proj    = cfg["paths"]["project_dir"]
    setup   = "\n".join(cfg["paths"].get("setup_commands", []))
    name    = cfg.get("sweep_name", os.path.basename(sweep_dir.rstrip("/")))
    script  = os.path.join(sweep_dir, "prebuild.sh")
    header  = siteconf.cpu_header(f"prebuild_{name}", f"{sweep_dir}/prebuild_%j.out",
                                  f"{sweep_dir}/prebuild_%j.err")
    with open(script, "w") as f:
        f.write(f"""{header}# SPEC: {spec}
# SEED: {seed}
# Auto-emitted CPU prebuild for this recipe sweep — materializes datasets on the
# site's CPU partition (no GPU hours). Self-skips cached.
set -euo pipefail
{setup}
cd {proj}
python prebuild_recipes.py {spec} --seed {seed} --workers "${{SLURM_CPUS_PER_TASK:-16}}"
""")
    os.chmod(script, 0o755)
    return script, spec, seed


def ensure_prebuild_script(sweep_dir):
    """Return the sweep's prebuild.sh, emitting it from sweep_config.yaml if a
    recipe-based sweep doesn't have one yet (covers every generator at submit
    time, regardless of how the cell was created). Returns path or None."""
    script = os.path.join(sweep_dir, "prebuild.sh")
    if os.path.exists(script):
        return script
    cfg_path = os.path.join(sweep_dir, "sweep_config.yaml")
    if not os.path.exists(cfg_path):
        return None
    import yaml
    with open(cfg_path) as f:
        cfg = siteconf.resolve(yaml.safe_load(f))
    res = write_prebuild_script(sweep_dir, cfg)
    return res[0] if res else None


def _prebuild_info(sweep_dir):
    """Return (script, spec, seed) for a sweep's auto-emitted prebuild, or None."""
    script = ensure_prebuild_script(sweep_dir)
    if not script or not os.path.exists(script):
        return None
    spec, seed = None, 42
    with open(script) as f:
        for line in f:
            if line.startswith("# SPEC:"):
                spec = line.split(":", 1)[1].strip()
            elif line.startswith("# SEED:"):
                seed = int(line.split(":", 1)[1].strip())
            elif not line.startswith("#") and line.strip() and "SBATCH" not in line:
                break
    return (script, spec, seed) if spec else None


def _audit_refusals(spec, require, base_config=None):
    """the (pool, why) of `spec` that tools/audit_pools.py's gate refuses, [] when the trial does not ask for the audit:
    `require` its fixed data.require_audit, else (None) its base_config's own (s4bft 2026-12-14: pools copied to Jean Zay
    were never audited there, and every trial failed at load)"""
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for d in (proj, os.path.join(proj, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)
    if require is None and base_config:
        import yaml
        cf = os.path.join(base_config, "config.yaml")
        require = os.path.exists(cf) and (yaml.safe_load(open(cf)).get("data") or {}).get("require_audit", False)
    if str(require).lower() != "true":
        return []
    from audit_pools import gate
    return gate([spec])


def _spec_fully_cached(spec, seed, exts=(), sidecars=None):
    """True if every (process, role) dataset for `spec` is already cached; a list `sidecars` collects the sidecars of
    extensions `exts` missing beside the stored pools (_missing_sidecars)."""
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if proj not in sys.path:
        sys.path.insert(0, proj)
    import yaml
    import datagen
    import mg5_pipeline_final as mg
    with open(spec) as f:
        doc = yaml.safe_load(f)
    procs = doc["processes"] if isinstance(doc, dict) else doc
    # as training does: scan variants registered, the recipe's sampling attached (both enter the recipe id)
    mg.register_recipe_processes(procs, default_sampling=doc.get("sampling") if isinstance(doc, dict) else None)
    ck = {"train": "n_train", "val": "n_val", "test": "n_test"}
    for role in ("train", "val", "test"):
        dest = datagen.dest_for_role(role)
        for p in procs:
            rec = mg.variable_energy_recipe(
                p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]),
                int(p[ck[role]]), role=role, seed=seed)
            out = mg.recipe_output_path(rec, dest)
            if not _pool_present(datagen, mg, rec, p, int(p[ck[role]]), role, seed, out):
                return False
            if sidecars is not None:
                sidecars.extend(_missing_sidecars(out, exts))
    return True


def _missing_sidecars(out, exts):
    """The sidecars <pool><ext> a run reads beside the pool that are not there (experiment._born_of_pool: .born.npy and
    its .born.npy.json; data.alphas_input: .alphas.npy). A loop-induced pool (<entry>_loop_<window>) has no Born.
    Jean Zay held the t t~ one-loop pools without their Born sidecars and 12 step-7 trials failed on it (E27667)."""
    base = out[:-len(".npy")] if out.endswith(".npy") else out
    return [base + e for e in exts
            if not (e.startswith(".born") and "_loop_" in os.path.basename(out)) and not os.path.exists(base + e)]


def _pool_present(datagen, mg, rec, p, n, role, seed, out):
    """A pool counts as present when it is stored, when an identity stub stands for it beside a memmap cache
    (keyed_aug.pool_stub), or, for a load-time default-share mixture, when the pools the loader composes it from are
    (mix_compose.ensure_composed: the control pool and the default source's lhe pools). Missing the last two, the
    driver started a v4 pool build on lxplus whose cache was ready (catalog_case, 2026-12-03, FA-lxplus-0412378d)."""
    import keyed_aug
    if datagen._is_cached(out, mg.recipe_id(rec)) or keyed_aug.pool_stub(out) is not None:
        return True
    pol = rec.get("sampling") or {}
    if float(pol.get("f_default", 0) or 0) <= 0:
        return False
    import mix_compose
    with mix_compose._Swap(p["name"], mix_compose.control_config(p["name"])):
        rc = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]),
                                       n, role=role, seed=seed)
        ctrl = mg.recipe_output_path(rc, datagen.dest_for_role(role))
        ok = datagen._is_cached(ctrl, mg.recipe_id(rc))
    # shortcut: the default source read at the run's seed; a chunk with its own default_seed is not checked here
    return ok and all(datagen._is_cached(path, mg.recipe_id(r))
                      for _, r, path in mg.default_share_pools(pol["default_source"], role, seed))


def submit_prebuilds(sweep_dirs, dry_run=False):
    """Submit the auto-emitted prebuild for each sweep whose recipe data isn't
    fully cached, deduped by spec. Returns {sweep_name: prebuild_jobid} so the
    trials can depend on their data being ready."""
    spec_job = {}          # spec -> jobid (dedup across sweeps sharing a spec)
    sweep_dep = {}         # sweep_name -> jobid or None
    for d in sweep_dirs:
        d = os.path.abspath(d)
        name = sweep_name_from_dir(d)
        info = _prebuild_info(d)
        if not info:
            sweep_dep[name] = None
            continue
        script, spec, seed = info
        if _spec_fully_cached(spec, seed):
            print(f"  {name}: datasets already cached — no prebuild needed")
            sweep_dep[name] = None
            continue
        if spec not in spec_job:
            out = _run(["sbatch", "--parsable", script], dry_run=dry_run)
            jid = out.split(";")[0].strip() if out else f"DRYPB{len(spec_job)}"
            spec_job[spec] = jid
            print(f"  prebuild submitted for {os.path.basename(spec)}  job={jid}")
        sweep_dep[name] = spec_job[spec]
    return sweep_dep


def _variant_flags(script):
    """The site's GPU-model placement of a trial script (siteconf.variant_flags), as sbatch flags beating its header."""
    try:
        with open(script) as f:
            return siteconf.variant_flags(f.read())
    except OSError:
        return []


def squeue_states():
    """Return {job_id(str): state(str)} for the current user's jobs.

    Jobs absent from squeue are finished (completed/failed/cancelled).
    """
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    out = subprocess.run(
        ["squeue", "-h", "-u", user, "-o", "%i %T"],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise RuntimeError(f"squeue failed: {out.stderr.strip()}")
    states = {}
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        jid, _, state = line.partition(" ")
        states[jid.strip()] = state.strip()
    return states


def discover_trial_scripts(sweep_dir):
    """Return [(trial_idx:int, abspath:str), ...] sorted by trial_idx."""
    jobs_dir = os.path.join(sweep_dir, "jobs")
    if not os.path.isdir(jobs_dir):
        raise FileNotFoundError(f"no jobs/ directory in {sweep_dir}")
    out = []
    for fn in os.listdir(jobs_dir):
        if fn.startswith("trial_") and fn.endswith(".sh"):
            try:
                idx = int(fn[len("trial_"):-len(".sh")])
            except ValueError:
                continue
            out.append((idx, os.path.join(jobs_dir, fn)))
    return sorted(out, key=lambda x: x[0])


# --------------------------------------------------------------------------- #
# Core ordering
# --------------------------------------------------------------------------- #
def assign_rounds(items_by_sweep, weights):
    """Round-robin tagging.

    items_by_sweep : {sweep: [item, ...]}  items pre-sorted by trial index
    weights        : {sweep: int}
    Returns list of (round:int, sweep:str, item) sorted by (round, sweep).
    """
    tagged = []
    for s, items in items_by_sweep.items():
        w = max(1, int(weights.get(s, 1)))
        for j, it in enumerate(items):
            tagged.append((j // w, s, it))
    tagged.sort(key=lambda x: (x[0], x[1]))
    return tagged


def _sweep_facts(sweep_dir):
    """(n_startup, expected trial minutes): the first two of _sweep_layout."""
    return _sweep_layout(sweep_dir)[:2]


def _sweep_layout(sweep_dir):
    """(n_startup, expected trial minutes, dyhpo.waves or None, n_trials or None) from the sweep's own config:
    DyHPO's random start-up count, the job's time limit (the trial length the generator sized it for), the wave
    sizes it names and its trial count."""
    import yaml
    cfg = {}
    path = os.path.join(sweep_dir, "sweep_config.yaml")
    if os.path.exists(path):
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
    n_startup = int((cfg.get("dyhpo") or {}).get("n_startup", 3))
    t = str((cfg.get("cluster") or {}).get("time", "01:00:00"))
    days = 0
    if "-" in t:
        d, t = t.split("-", 1); days = int(d)
    hms = [int(x) for x in t.split(":")]
    while len(hms) < 3:
        hms.insert(0, 0)
    n = cfg.get("n_trials")
    return (n_startup, days * 1440 + hms[0] * 60 + hms[1] + hms[2] / 60, (cfg.get("dyhpo") or {}).get("waves"),
            int(n) if n else None)


def duration_nice(minutes, longest):
    """Longer trials first: a sweep's nice grows with how much shorter its trials are than the
    longest in the batch, so a GPU that frees up takes an hour-long trial before a 5-minute one."""
    return int(max(0.0, longest - minutes) * DURATION_NICE_PER_MIN)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def submit_sweeps(sweep_dirs, weight=None, registry=DEFAULT_REGISTRY, dry_run=False,
                  seq_batches=None, chain=False, capacity=None):
    """Submit one or more sweeps in the order of sweep/ordering.py, drive.py's too (D396).

    Importable entry point used by the generate_*.py scripts. `sweep_dirs` are
    paths to sweep directories (each containing a `jobs/` folder). Already-submitted
    scripts (tracked in the registry) are skipped, so it is safe to call repeatedly
    (e.g. after `generate_sweep.py --extend`). Ends with a global rebalance so the
    new jobs interleave with everything already pending in the queue.

    Default, waves: each sweep's trials in waves (ordering.wave_sizes: its n_startup random trials, then two guided
    batches, or dyhpo.waves when its config names them; `seq_batches` N forces N equal waves, 1 disables), wave
    k+1 chained afterany on that sweep's wave k, so DyHPO observes before it suggests; across sweeps the queue goes
    longest trials first, round-robin across sweeps of equal length (ordering.dispatch_order), as nice by rank.

    Chained submission (`chain`, opt-in, `submit --chain`; the waves above stay the default):
    `nice` only orders the queue, so with free GPUs
    every round starts at once and DyHPO suggests blind. Instead each sweep's trials are chained:
    its `n_startup` random trials run together, the first informed trial waits for all of them,
    and every later trial waits (afterany) for the trial `W` places before it in the same sweep.
    W = min(3, ceil(capacity / n_sweeps)), so the batch still keeps `capacity` GPUs busy and finishes in
    about the same time, while every suggestion sees all but the W-1 most recent results. Queue
    order is then by trial length, longest first (duration_nice). `seq_batches` applies only without chaining.
    """
    moved = [d for d in sweep_dirs if os.path.exists(os.path.join(d, "MOVED_TO"))]
    for d in moved:      # sweep/rebalance.py placed it on another site: its trials run there, never here
        print(f"  skip {sweep_name_from_dir(d)}: moved to {open(os.path.join(d, 'MOVED_TO')).read().strip()}")
    sweep_dirs = [d for d in sweep_dirs if d not in moved]
    # only sweeps of the work items `site run --item` named, none of a held one (siteconf.work_gate)
    ok, refused = siteconf.work_gate([sweep_name_from_dir(d) for d in sweep_dirs])
    for n, why in refused:
        print(f"  refused {n}: {why}")
    sweep_dirs = [d for d in sweep_dirs if sweep_name_from_dir(d) in ok]
    if not sweep_dirs:
        return
    reg = load_registry(registry)
    gap = reg["round_gap"]
    before = {sweep_name_from_dir(d): len((reg["sweeps"].get(sweep_name_from_dir(d)) or {}).get("jobs") or {})
              for d in sweep_dirs}

    # 1. Register sweeps + discover not-yet-submitted scripts.
    new_items = {}          # sweep -> [(trial_idx, script), ...]
    for d in sweep_dirs:
        d = os.path.abspath(d)
        name = sweep_name_from_dir(d)
        entry = reg["sweeps"].setdefault(
            name, {"dir": d, "weight": 1, "jobs": {}, "submitted_scripts": []}
        )
        entry["dir"] = d
        if weight is not None:
            entry["weight"] = weight
        already = set(entry["submitted_scripts"])
        pending = [(i, p) for (i, p) in discover_trial_scripts(d) if p not in already]
        if pending:
            new_items[name] = pending
        else:
            print(f"  {name}: no new trial scripts to submit")

    if not new_items:
        print("Nothing to submit.")
        return

    # 1b. Auto-emitted prebuilds: materialize any missing recipe datasets on
    #     prepost first, and make each sweep's trials depend on it (afterok), so
    #     GPUs are never allocated to wait for data generation.
    sweep_dep = submit_prebuilds(list(sweep_dirs), dry_run=dry_run)

    if chain:
        try:
            _submit_chained(new_items, reg, registry, sweep_dep, capacity or DEFAULT_CAPACITY, dry_run)
        finally:
            if not dry_run:
                stamp_submitted(reg, before)
                save_registry(registry, reg)
        if not dry_run:
            _rebalance(reg, registry, gap, dry_run=dry_run)
        return

    # The order of sweep/ordering.py, drive.py's too (D396): each sweep in waves (its start-up trials, then two
    # guided batches; dyhpo.waves when its config names them, --seq-batches N equal waves), wave k+1 chained afterany
    # on that sweep's wave k; the queue longest trials first, round-robin across sweeps of equal length (nice by
    # rank, kept by _rebalance).
    plan = {}                       # sweep -> [(wave, (idx, script)), ...]
    minutes = {}
    for sw, items in new_items.items():
        n_startup, minutes[sw], waves, n_cfg = _sweep_layout(reg["sweeps"][sw]["dir"])
        done = len(reg["sweeps"][sw]["jobs"])                      # trials of this sweep submitted before
        n = max(n_cfg or 0, done + len(items))
        if seq_batches:
            k = max(1, min(int(seq_batches), n))
            waves = [n // k + (1 if i < n % k else 0) for i in range(k)]
        sizes = ordering.wave_sizes(n, n_startup, waves if waves and sum(waves) == n else None)
        plan[sw] = [(ordering.wave_of(done + j, sizes), it) for j, it in enumerate(items)]
    rank = {}
    for r, sw in enumerate(ordering.dispatch_order({sw: len(v) for sw, v in plan.items()}, minutes)):
        rank.setdefault(sw, []).append(r)
    print(f"Submitting {sum(map(len, plan.values()))} trials across {len(plan)} sweep(s) in waves "
          f"(afterany within each sweep), longest trials first:")
    wave_jids = {}                  # (sweep, wave) -> job ids of this call
    # a resumed submit (submit cap, --extend, an old registry): a later-wave trial waits on every earlier job of its
    # sweep still in the queue (finished ones need no dependency, and SLURM may have forgotten their ids)
    live = squeue_states() if not dry_run and any(reg["sweeps"][sw]["jobs"] for sw in plan) else {}
    earlier = {sw: [j for j in reg["sweeps"][sw]["jobs"] if j in live] for sw in plan}
    todo = sorted(((rank[sw][j], sw, w, it) for sw, v in plan.items() for j, (w, it) in enumerate(v)),
                  key=lambda x: (x[2], x[0]))                     # earlier waves first, so their ids exist
    for i, (r, sweep, b, (idx, script)) in enumerate(todo):
        nice = r * ORDER_NICE_STEP
        cmd = ["sbatch", "--parsable", f"--nice={nice}"]
        deps = []
        if sweep_dep.get(sweep):
            deps.append(f"afterok:{sweep_dep[sweep]}")
        prev = (wave_jids.get((sweep, b - 1), []) + earlier[sweep]) if b > 0 else None
        if prev:
            deps.append("afterany:" + ":".join(prev))
        if deps:
            cmd.append("--dependency=" + ",".join(deps))
        cmd += _variant_flags(script)
        cmd.append(script)
        try:
            out = _run(cmd, dry_run=dry_run)
        except RuntimeError as e:
            # The scheduler's per-user submit cap (CC-IN2P3 gpu qos: 100). Keep what went in,
            # leave the rest unsubmitted; `submit` again once the queue drains picks them up.
            if "SubmitJobPerUserLimit" not in str(e):
                if not dry_run:
                    stamp_submitted(reg, before)
                    save_registry(registry, reg)
                raise
            print(f"  submit limit reached after {i} of {len(todo)} trials; "
                  f"{len(todo) - i} left unsubmitted, `submit` again when the queue drains")
            break
        jid = out.split(";")[0].strip() if out else f"DRY{sweep}{idx}"
        wave_jids.setdefault((sweep, b), []).append(jid)
        # Only record the submission when it actually happened: a dry-run must not
        # mutate the registry, or it marks these scripts as submitted and a later
        # real submit skips them ("no new trial scripts to submit").
        if not dry_run:
            reg["sweeps"][sweep]["jobs"][jid] = {
                "trial_idx": idx, "script": script, "round": r, "nice": nice, "wave": b, "ordered": True,
            }
            reg["sweeps"][sweep]["submitted_scripts"].append(script)
            save_registry(registry, reg)   # per job: a failure later in the loop must not lose these
        print(f"  wave {b}  rank {r:>3}  {sweep}  trial_{idx:04d}  nice={nice}  deps={','.join(deps) or '-'}  job={jid}")

    # 3. Persist and globally re-interleave everything still pending (fixes nice
    #    across sweeps). Both are no-ops under dry-run.
    if not dry_run:
        stamp_submitted(reg, before)
        save_registry(registry, reg)
        _rebalance(reg, registry, gap, dry_run=dry_run)


def stamp_submitted(reg, before):
    """Every sweep this call submitted jobs for is stamped in the registry with the work items `site run --item` named
    (CCORCH_WORK) and the time, and announced in one machine-readable line (SWEEP_SUBMITTED). tools/plan.py reads the
    stamp back through `state` and records the sweep on its plan entry: a sweep submitted here never reached the plan
    before (the Muon test's two searches ran for hours unrecorded, 2026-10-26)."""
    items = (json.loads(os.environ.get("CCORCH_WORK") or "{}") or {}).get("items") or []
    site = os.environ.get("CCORCH_SITE") or ""
    for name, n0 in before.items():
        entry = reg["sweeps"].get(name)
        if not entry or len(entry.get("jobs") or {}) <= n0:
            continue
        entry["items"] = sorted(set(entry.get("items") or []) | set(items))
        entry["submitted_at"] = int(time.time())
        print("SWEEP_SUBMITTED " + json.dumps({"site": site, "sweep": name, "items": entry["items"],
                                               "jobs": len(entry["jobs"])}, sort_keys=True))
        print(f"  plan: recorded on its entry at the next `plan next` or stop; now: python3 tools/plan.py run "
              f"<entry> --sweep {site or '<site>'}:{name}")


def _sweep_state_condor(want, reg):
    """`state` on an HTCondor site (lxplus): no squeue and no registry, a sweep is a DAG under siteconf.SWEEP_DIR.
    live: its jobs in condor_q (the DAGMan job and its trials, matched by Iwd = the sweep's dir, so a sweep whose DAG
    has ended reads live 0); submitted: its trial scripts counted from the DAG files; scripts: trials in jobs/;
    results: result files under siteconf.RESULTS_DIR/<name>/results. Read only."""
    import glob as _glob
    r = subprocess.run(["condor_q", "-af", "ClusterId", "Iwd", "DAGManJobId"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"condor_q failed: {r.stderr.strip()}")
    live = {}
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) >= 2:
            n = sweep_name_from_dir(f[1])
            if os.path.isdir(os.path.join(siteconf.SWEEP_DIR, n)) and f[1].startswith(siteconf.SWEEP_DIR):
                live[n] = live.get(n, 0) + 1
    cut = time.time() - RECENT_H * 3600
    out = {}
    for name in set(want) | set(live):
        d = os.path.join(siteconf.SWEEP_DIR, name)
        if not os.path.isdir(d):
            continue
        dags = _glob.glob(os.path.join(d, "sweep_*.dag"))
        nodes = 0
        for dg in dags:
            with open(dg) as fh:
                nodes += sum(1 for l in fh if l.startswith("JOB "))
        if not (live.get(name) or name in want or (dags and max(os.path.getmtime(x) for x in dags) >= cut)):
            continue
        try:
            scripts = len(discover_trial_scripts(d))
        except OSError:
            scripts = None
        out[name] = {"dir": d, "live": live.get(name, 0), "submitted": nodes, "scripts": scripts,
                     "results": len(_glob.glob(os.path.join(getattr(siteconf, "RESULTS_DIR", siteconf.SWEEP_DIR),
                                                            name, "results", "*.json"))),
                     "items": [], "submitted_at": int(max((os.path.getmtime(x) for x in dags), default=0)) or None}
    for n in want - set(out):
        out[n] = None
    print("SWEEP_STATE " + json.dumps({"sweeps": out}, sort_keys=True))


RECENT_H = 48      # `state` reports, besides the named and live sweeps, those submitted within this many hours


def sweep_state(names=(), registry=DEFAULT_REGISTRY):
    """Read only, for tools/plan.py: one line `SWEEP_STATE {"sweeps": {name: facts | null}}` for the named sweeps
    (null: not in the registry), every sweep with a job in the queue and every one submitted within RECENT_H hours.
    facts: dir, live (its jobs still in squeue), submitted (jobs recorded), scripts (trial scripts in jobs/), results
    (result files), items and submitted_at (stamp_submitted's stamp; absent on sweeps submitted before it)."""
    import glob as _glob
    reg = load_registry(registry)
    want = {sweep_name_from_dir(n) for n in names}
    if shutil.which("squeue") is None and shutil.which("condor_q"):
        return _sweep_state_condor(want, reg)
    states = squeue_states()
    cut = time.time() - RECENT_H * 3600
    out = {}
    for name, entry in reg["sweeps"].items():
        jobs = entry.get("jobs") or {}
        live = sum(1 for j in jobs if j in states)
        if not (live or name in want or (entry.get("submitted_at") or 0) >= cut):
            continue
        d = entry.get("dir") or ""
        try:
            scripts = len(discover_trial_scripts(d))
        except OSError:
            scripts = None
        out[name] = {"dir": d, "live": live, "submitted": len(jobs), "scripts": scripts,
                     "results": len(_glob.glob(os.path.join(d, "results", "*.json"))) if d else None,
                     "items": entry.get("items") or [], "submitted_at": entry.get("submitted_at")}
    for n in want - set(out):
        out[n] = None
    print("SWEEP_STATE " + json.dumps({"sweeps": out}, sort_keys=True))


def _submit_chained(new_items, reg, registry, sweep_dep, capacity, dry_run):
    """Chained submission (see submit_sweeps). Trials are submitted longest sweep first, round by
    round across sweeps, so a submit cap cuts the tail of every sweep evenly."""
    facts = {sw: _sweep_facts(reg["sweeps"][sw]["dir"]) for sw in new_items}
    longest = max(m for _, m in facts.values())
    width = max(1, min(MAX_CHAIN_WIDTH, math.ceil(capacity / len(new_items))))
    order = sorted(new_items, key=lambda sw: -facts[sw][1])
    print(f"Submitting {sum(len(v) for v in new_items.values())} trials across {len(new_items)} "
          f"sweep(s), chained: start-up trials together, then width {width} per sweep "
          f"(capacity {capacity}), longest trials first:")
    jobs_of = {sw: [] for sw in new_items}      # submitted job ids by position in the sweep
    # trials already submitted earlier (a resumed submit): chain onto the last ones
    for sw in new_items:
        prev = sorted(reg["sweeps"][sw]["jobs"].items(), key=lambda kv: kv[1]["trial_idx"])
        jobs_of[sw] = [jid for jid, _ in prev]
    depth = max(len(v) for v in new_items.values())
    for j in range(depth):
        for sw in order:
            items = new_items[sw]
            if j >= len(items):
                continue
            idx, script = items[j]
            n_startup, minutes = facts[sw]
            pos = len(jobs_of[sw])                     # this trial's position in the sweep
            nice = duration_nice(minutes, longest)
            deps = []
            if sweep_dep.get(sw):
                deps.append(f"afterok:{sweep_dep[sw]}")
            if pos >= n_startup:
                # the first `width` informed trials wait for every start-up trial; later ones
                # for the trial `width` places back
                before = jobs_of[sw][:n_startup] if pos - width < n_startup else [jobs_of[sw][pos - width]]
                if before:
                    deps.append("afterany:" + ":".join(before))
            cmd = ["sbatch", "--parsable", f"--nice={nice}"]
            if deps:
                cmd.append("--dependency=" + ",".join(deps))
            cmd += _variant_flags(script)
            cmd.append(script)
            try:
                out = _run(cmd, dry_run=dry_run)
            except RuntimeError as e:
                if "SubmitJobPerUserLimit" not in str(e):
                    if not dry_run: save_registry(registry, reg)
                    raise
                print("  submit limit reached; the rest stays unsubmitted, `submit` again when the queue drains")
                return
            jid = out.split(";")[0].strip() if out else f"DRY{sw}{idx}"
            jobs_of[sw].append(jid)
            if not dry_run:
                reg["sweeps"][sw]["jobs"][jid] = {"trial_idx": idx, "script": script, "round": pos,
                                                  "nice": nice, "chained": True}
                reg["sweeps"][sw]["submitted_scripts"].append(script)
                save_registry(registry, reg)
            print(f"  {sw}  trial_{idx:04d}  pos {pos}  nice={nice}  deps={','.join(deps) or '-'}  job={jid}")


def adopt(sweep_dirs, registry=DEFAULT_REGISTRY):
    """Record trials that are in the queue but not in the registry (a submission that died
    before saving), matched by script path, so a later `submit` does not queue them twice."""
    reg = load_registry(registry)
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    out = subprocess.run(["squeue", "-h", "-u", user, "-o", "%i %o"], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"squeue failed: {out.stderr.strip()}")
    queued = {}
    for line in out.stdout.splitlines():
        jid, _, cmd = line.strip().partition(" ")
        if cmd: queued[cmd.split()[0]] = jid
    for d in sweep_dirs:
        d = os.path.abspath(d); name = sweep_name_from_dir(d)
        entry = reg["sweeps"].setdefault(name, {"dir": d, "weight": 1, "jobs": {}, "submitted_scripts": []})
        n = 0
        for idx, script in discover_trial_scripts(d):
            if script in queued and script not in entry["submitted_scripts"]:
                entry["jobs"][queued[script]] = {"trial_idx": idx, "script": script, "round": 0, "nice": 0, "wave": 0}
                entry["submitted_scripts"].append(script); n += 1
        print(f"  {name}: adopted {n} queued trial(s)")
    save_registry(registry, reg)


def rebalance(registry=DEFAULT_REGISTRY, dry_run=False):
    """Re-interleave all currently-pending jobs across registered sweeps."""
    reg = load_registry(registry)
    _rebalance(reg, registry, reg["round_gap"], dry_run=dry_run)


def cmd_submit(args):
    submit_sweeps(args.sweep_dirs, weight=args.weight,
                  registry=args.registry, dry_run=args.dry_run,
                  seq_batches=args.seq_batches, chain=args.chain, capacity=args.capacity)


def cmd_rebalance(args):
    rebalance(registry=args.registry, dry_run=args.dry_run)


def _rebalance(reg, registry_path, gap, dry_run=False):
    """Recompute nice for all PENDING jobs across sweeps and apply via scontrol."""
    states = squeue_states()

    pending_by_sweep = {}       # sweep -> [(trial_idx, job_id), ...]
    for sweep, entry in reg["sweeps"].items():
        pend = [
            (info["trial_idx"], jid)
            for jid, info in entry["jobs"].items()
            # chained: nice set by duration; ordered (waves): nice by dispatch rank, set at submission
            if states.get(jid) == "PENDING" and not info.get("chained") and not info.get("ordered")
        ]
        if pend:
            pending_by_sweep[sweep] = sorted(pend, key=lambda x: x[0])

    if not pending_by_sweep:
        print("Rebalance: no pending jobs to reorder.")
        return

    weights = {s: reg["sweeps"][s]["weight"] for s in pending_by_sweep}
    ordered = assign_rounds(pending_by_sweep, weights)

    print(f"Rebalancing {len(ordered)} pending job(s) across "
          f"{len(pending_by_sweep)} sweep(s):")
    changes = 0
    for rnd, sweep, (idx, jid) in ordered:
        nice = rnd * gap
        info = reg["sweeps"][sweep]["jobs"][jid]
        if info.get("nice") == nice:
            continue
        _run(["scontrol", "update", f"jobid={jid}", f"nice={nice}"], dry_run=dry_run)
        # Record the new nice only if scontrol actually ran; a dry-run must leave
        # the registry matching the real queue state.
        if not dry_run:
            info["nice"] = nice
            info["round"] = rnd
        changes += 1
        print(f"  round {rnd:>3}  {sweep}  trial_{idx:04d}  -> nice={nice}  job={jid}")
    if changes == 0:
        print("  (already balanced)")
    if not dry_run:
        save_registry(registry_path, reg)


def cmd_boost(args):
    reg = load_registry(args.registry)
    if args.sweep not in reg["sweeps"]:
        sys.exit(f"unknown sweep '{args.sweep}'. Known: {list(reg['sweeps'])}")
    reg["sweeps"][args.sweep]["weight"] = args.weight
    if not args.dry_run:
        save_registry(args.registry, reg)
    print(f"Set weight of '{args.sweep}' to {args.weight} (trials per round).")
    _rebalance(reg, args.registry, reg["round_gap"], dry_run=args.dry_run)


def cmd_cancel(args):
    reg = load_registry(args.registry)
    if args.sweep not in reg["sweeps"]:
        sys.exit(f"unknown sweep '{args.sweep}'. Known: {list(reg['sweeps'])}")
    jids = list(reg["sweeps"][args.sweep]["jobs"].keys())
    if not jids:
        print("No jobs recorded for that sweep.")
        return
    _run(["scancel"] + jids, dry_run=args.dry_run)
    print(f"Cancelled {len(jids)} job(s) for '{args.sweep}'.")


def cmd_status(args):
    reg = load_registry(args.registry)
    states = squeue_states()
    if not reg["sweeps"]:
        print("No sweeps registered.")
        return
    hdr = f"{'sweep':<32} {'w':>2} {'run':>4} {'pend':>4} {'done':>4} {'total':>5} {'next round':>10}"
    print(hdr)
    print("-" * len(hdr))
    for sweep in sorted(reg["sweeps"]):
        entry = reg["sweeps"][sweep]
        run = pend = done = 0
        pending_rounds = []
        for jid, info in entry["jobs"].items():
            st = states.get(jid)
            if st == "RUNNING":
                run += 1
            elif st == "PENDING":
                pend += 1
                pending_rounds.append(info.get("round", 0))
            elif st is None:
                done += 1
            else:
                pend += 1  # CONFIGURING/COMPLETING/etc. count as in-flight
        total = len(entry["jobs"])
        nxt = min(pending_rounds) if pending_rounds else "-"
        print(f"{sweep:<32} {entry['weight']:>2} {run:>4} {pend:>4} {done:>4} "
              f"{total:>5} {str(nxt):>10}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default=DEFAULT_REGISTRY,
                   help=f"registry JSON path (default: {DEFAULT_REGISTRY})")
    p.add_argument("--dry-run", action="store_true",
                   help="print sbatch/scontrol calls without executing")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("submit", help="submit one or more sweeps, interleaved")
    s.add_argument("sweep_dirs", nargs="+", help="paths to sweep dirs (contain jobs/)")
    s.add_argument("--seq-batches", dest="seq_batches", type=int, default=None,
                   help="N equal afterany-chained waves per sweep (default: the sweep's start-up "
                        "trials, then two guided waves, or its dyhpo.waves; 1 disables)")
    s.add_argument("--weight", type=int, default=None,
                   help="trials per round for these sweeps (default keeps existing/1); "
                        "not with --chain: chained jobs are ordered by trial length")
    s.add_argument("--chain", action="store_true",
                   help="chain each sweep's trials (start-up together, then each waits for the one W "
                        "back) and order the queue longest trials first; default: the waves")
    s.add_argument("--capacity", type=int, default=None,
                   help=f"GPUs the chained batch should keep busy (default {DEFAULT_CAPACITY}; "
                        "site pick's 'at once' for the site)")
    s.set_defaults(func=cmd_submit)

    s = sub.add_parser("adopt", help="record queued trials missing from the registry")
    s.add_argument("sweep_dirs", nargs="+")
    s.set_defaults(func=lambda a: adopt(a.sweep_dirs, registry=a.registry))

    s = sub.add_parser("rebalance", help="re-interleave all pending jobs")
    s.set_defaults(func=cmd_rebalance)

    s = sub.add_parser("boost", help="change a sweep's weight, then rebalance (no effect on chained submissions)")
    s.add_argument("sweep", help="sweep name")
    s.add_argument("--weight", type=int, required=True, help="new trials-per-round")
    s.set_defaults(func=cmd_boost)

    s = sub.add_parser("cancel", help="scancel all jobs of a sweep")
    s.add_argument("sweep", help="sweep name")
    s.set_defaults(func=cmd_cancel)

    s = sub.add_parser("status", help="show per-sweep running/pending/done")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("state", help="read only: one SWEEP_STATE JSON line for tools/plan.py (named, live and "
                                     "recently submitted sweeps)")
    s.add_argument("sweeps", nargs="*", help="sweep names or dirs to report even if ended")
    s.set_defaults(func=lambda a: sweep_state(a.sweeps, registry=a.registry))

    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
