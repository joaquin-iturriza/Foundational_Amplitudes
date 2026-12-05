# Foundational Amplitudes

A foundation model for tree- and loop-level **scattering amplitudes** in particle
physics. A single Lorentz-equivariant transformer is trained jointly on many
processes (`ee→WW`, `ee→ttbar`, `ee→uu`, …) and then fine-tuned to new processes
and perturbative orders.

The default network is **μP L-GATr slim** (`models/lgatr_slim_mup.py`, `config/model/lgatr_slim.yaml`); `model=lloca`
selects μP LLoCa and `model=lgatr_mup` μP L-GATr. Particles are encoded by a fixed physical-property table rather than
a learned vocabulary, and the coupling order enters as per-particle scalars, so mixing processes and perturbative
orders needs no model change.

**How to run anything under the same conditions as us: [Setup guide](#setup-guide).** The three rules most asked
about: [the learning-rate laws](#learning-rate-laws), [the critical batch size](#critical-batch-size) and
[the batch efficient frontier](#batch-efficient-frontier).

## Install

```bash
conda create -n foundational python=3.11
conda activate foundational
pip install -r requirements.txt
```

`IntrinsicDimDeep/` (intrinsic-dimension diagnostics used during evaluation) is
vendored in-tree; no extra setup is required.

## Quickstart

Training is driven by [Hydra](https://hydra.cc): `run.py`, config root `config/`, default config `amplitudes`. Every
field is overridden on the command line. `training.iterations` (default 10) and `training.lr` (default 3e-4) are
placeholders: set both for every run ([steps and batch](#batch-size-by-case), [lr](#learning-rate-laws)).

```bash
python run.py data.source=recipes data.processes_file=recipes/<spec>.yaml training.iterations=20000 training.lr=3e-3
```

A run executes `init_physics → init_data → init_model → train → evaluate → plot` and writes models, frozen data
stats, tokenizer, config and plots under `runs/<exp_name>/`.

## Data

Two data sources, selected by `data.source`:

- **`files`** (default) — load pre-generated `.npy` datasets from `data/`, each
  row being flat 4-momenta + PDG ids + amplitude.
- **`recipes`** — materialize per-process pools on the fly via `datagen.py`
  (which drives a MadGraph backend in `mg5_pipeline_final.py`). See
  `recipes/pretrain25.yaml` for the spec schema.

## Layout

| Path | What |
|------|------|
| `run.py` | Hydra entry point |
| `experiment.py` | amplitude experiment: physics, data, loss, eval, plots |
| `base_experiment.py` | generic train loop, optimizer/scheduler, μP, checkpointing |
| `models/` | model implementations (μP LLoCa and friends) |
| `wrappers.py` | amplitude wrapper around the backbone |
| `dataset.py` | sparse variable-length event dataset + collation |
| `preprocessing.py` | amplitude/momentum preprocessing |
| `datagen.py`, `mg5_pipeline_final.py` | on-the-fly dataset generation |
| `config/` | Hydra configs |
| `recipes/` | example per-process data recipes |

## Setup guide

What every run of ours uses, case by case. Each value names its config key and the decision (D*n*, the project's
decision log) or result (a label of `docs/results.tex`) behind it. Where this guide and an old run's saved config
disagree, this guide and `config/` hold. Use the branch `trunk`: the public `main` carries the core run path only
(no `sweep/`, `tools/`, `scripts/`, `sites/`).

### Learning-rate laws

The lr is the one hyperparameter still searched, in a window `[c/3, 3c]` around a law `c` fitted to the best lr of our
converged AdamW searches (best lr inside its window), per setting, at the protocol batch 16384:

    log10 c = const + a·log10 t + b·(log10 t − 3.5)² + g·log10 D + h·log10 B_eff

`t` = training steps, `D` = training events per process, `B_eff = min(training.batchsize, n_processes·D/2)` (the
loader never runs a batch above half the training set, `experiment.py` `_init_dataloader`).

| Setting | const | a | b | g | h | steps it holds over | searches | Muon factor |
|---|---|---|---|---|---|---|---|---|
| pretraining | −0.7873 | −0.4346 | 0 | 0 | 0 | 500–129590 | 25 | 1 (D686) |
| from scratch | −2.6704 | −0.3312 | −0.2348 | 0 | 0.3895 | 4–72480 | 363 | 6.12 |
| fine-tune (`training.lr × fine_tune.lr_scale`) | −2.0131 | −0.2298 | −0.1257 | 0.1199 | 0 | 4–72480 | 1528 | 1.65 |

Pretraining reads `c = 0.163·t^−0.435`. With MuonAdamW (the default optimizer) the centre is the AdamW law times the
Muon factor, the median of Muon's best lr over the AdamW law on the same tasks, measured over 533–8500 steps
(pretraining keeps the AdamW law: the Muon and AdamW searches share their optimum range, D686, D687).

- Code: `sweep/lr_law.py` (`LAWS`, `lr_centre`, `apply_lr_law`); a sweep config sets
  `lr_law: {setting, d_train, n_processes}` and `generate_sweep.py`, `drive.py` and `generate_scaling_sweep.py` fill
  the lr window. Outside a law's steps the generator refuses; the window is then set by hand.
- Fit and data: `analysis/hp_defaults/lr_batch.py` → `analysis/hp_defaults/data/lr_rules.json` (`rules`,
  `muon_on_adamw_law`); figures `analysis/hp_defaults/figs/lr_rule_steps.png`, `muon_on_adamw_law.png`. Background:
  `docs/results.tex` `sec:lrlaw`. The fit itself is not yet written up in `docs/results.tex`.
- A fine-tune searches one of `training.lr`, `fine_tune.lr_scale` and fixes the other (`lr_scale` 0.1 by default).
- The catalogue comparison's pretrainings centre their window at 3× the pretraining law (D696, `sweep/gen_catalog_case.py`).

### Critical batch size

The steps to reach a loss at batch `B` follow `S = S_min·(1 + B_crit/B)`. Measured on catalogue pretraining (LLoCa,
MuonAdamW, 1.4e7 training events; one 8-trial search per batch at B = 2048, 4096, 8192, 16384, 32768, `S_B` = the
first step the batch's best trial reaches the target validation loss):

| target `val_loss_no_reg` | B_crit (16–84 % bootstrap) | S_min | S_2048 / S_32768 |
|---|---|---|---|
| −1.66 | 2500 (1680–2950) | 653 | 2.10 |
| −2.08 | 4420 (3750–5030) | 1221 | 3.02 |
| −2.30 | 6690 (5060–7890) | 1664 | 3.91 |

- Written up: `docs/results.tex` `par:cbs_scan` (data `analysis/critical_batch/data/cbs_readout.json`, tool
  `analysis/critical_batch/scan_state.py`). The gradient noise scale `B_simple` does not predict it (B_crit is
  45–120× its median 55.5; `par:cbs_scan`, `par:cbs_update`, `par:cbs_precond`): use the scan's number.
- Seeds: at one fixed hyperparameter set B_crit moves by a factor ≈2 across 3 seeds (`par:cbs_protocol`).
- It holds for runs that see their data a few times. On a small training set repeated for hundreds of epochs the batch
  also sets how fast the model memorises it, and a small batch wins far beyond any critical-batch effect
  (`par:cbs_regimes`, `par:cbs_horizon`; [batch by case](#batch-size-by-case)).

### Batch efficient frontier

Batch and steps of a pretraining are chosen on the frontier of validation loss against GPU-hours at its budget, not
fixed (D698, D699): if a larger batch reaches a lower loss (more epochs) in about the same wall time, it is taken.

    S_B(L) = S_16384(L)·(1 + B_crit(L)/B) / (1 + B_crit(L)/16384),   GPU-h = S_B(L)·t(B) / 3600

`L_16384(S)` comes from our catalogue searches at batch 16384, `B_crit(L)` from the scan above, `t(B)` the measured
V100 seconds per training step of L-GATr slim: 0.103, 0.106, 0.139, 0.240, 0.393 s at B = 2048, 4096, 8192, 16384,
32768. Predicted catalog_v4 loss (1.1e8 training events):

| B | 25 GPU-h | 50 GPU-h | 100 GPU-h |
|---|---|---|---|
| 2048 | −4.583 | −4.770 | −4.956 |
| 4096 | −4.707 | −4.893 | −5.028 |
| **8192** | **−4.733** | **−4.919** | −5.028 |
| 16384 | −4.655 | −4.842 | −5.028 |
| 32768 | −4.564 | −4.751 | −4.937 |

- Tool: `analysis/catalog_case/batch_frontier.py collect|plot` → `analysis/catalog_case/data/batch_frontier.json`. It
  is an estimate: `L(S)` and `B_crit` are LLoCa's, carried to L-GATr slim; only `t(B)` is slim's. Not yet written up
  in `docs/results.tex`.
- It set the catalogue pretraining at batch 8192, 10 epochs = 134156 steps (D724, `sweep/gen_catalog_case.py`).

### Batch size by case

Epochs = `steps × B_eff / (n_processes × D)`. Choose by how often the run sees its data:

1. **Few passes over a large pool** (pretraining, catalogue scale): `B` above `B_crit` (2500–6690), on the
   [frontier](#batch-efficient-frontier): 8192 on L-GATr slim at the catalogue scale; 16384 (`training.batchsize`,
   the config default, the largest that fits a V100 32 GB) where no frontier was computed. Steps from the budget.
   Catalogue pretraining keeps the scan's batch and is not re-measured (D649).
2. **A small training set repeated many epochs** (fine-tunes and from-scratch runs on ~1e4 events per process): a small
   batch. Measured on q q̄ → Z+4g at 1e4 training events, 400 epochs: batch 128 beats 2048 in best validation
   MSE(log|M|²) by 6.53× (Muon from scratch), 1.57× (Adam), 3.75× and 1.98× (fine-tunes), and still at 50 epochs
   (`par:cbs_regimes`, `par:cbs_horizon`). In that regime take the batch of the existing runs (128) (D700).
3. **A regime with no run of ours** (other data size or epochs): search the batch in the run's own DyHPO search (D649,
   D700), or the cheap pilot: one run per batch at the batch-2048 best hyperparameters, 3 seeds (`par:cbs_protocol`).
   With the batch searched the lr law's `B_eff` term cannot be applied: `apply_lr_law` refuses and the lr window is set
   by hand.

A batch above half the training set is capped (`B_eff`), so at 16384 a run on 2·10⁴ events runs at 10⁴.

### What is fixed and what is searched

Fixed for every run, the actual defaults of `config/` (`config/default.yaml`, `config/amplitudes.yaml`,
`config/model/lgatr_slim.yaml`) and of the sweep template `sweep/sweep_config_jeanzay_template.yaml`:

| Key | Value | Source |
|---|---|---|
| `model` | `lgatr_slim`, `net.num_blocks` 8, `num_heads` 2 | D721 |
| `model.use_diagrams` (LLoCa) | `false`: no diagram encoder | D709 |
| `training.optimizer` | `MuonAdamW` (Muon on μP hidden matrices; AdamW β (0.9, 0.999), ε 1e-8, weight decay 0 on the rest) | D685 |
| `training.muon_weight_decay` | 0.01 | D697, D738 |
| `training.scheduler` | `CosineAnnealingLR` (cosine, not WSD) | D685 |
| `training.cosanneal_warmup_frac` | 0.10 of the run's steps | D685 |
| `training.cosanneal_eta_min` | 1e-8 | D697, D738 |
| `training.clip_grad_norm` | 5 | config default |
| `training.regularization` / `regularization_lambda` | `L2` / 1e-8 | D685 |
| `ema` | `false` | D685 |
| `training.loss` | `HETEROSC` (Gaussian NLL, μ and σ heads; aggregation `mean`), then a 250-step σ-only stage (`heterosc_sigma_stage_steps`) | D52, D71, D69 |
| `training.batchsize` / `evaluation.batchsize` | 16384 / 16384 (see [batch by case](#batch-size-by-case)) | D649 |
| `training.dtype` / `allow_tf32` | `float32` / `false` (D829) | config default |
| `training.validate_frac` | 0.01: 100 validations per run; the best checkpoint is the lowest `val_loss_no_reg` | config default |
| `fine_tune.layer_decay` | 0.9 | D687 |
| `fine_tune.lr_scale` | 0.1 | config default |
| target R and preprocessing | see [preprocessing](#preprocessing) | D706, D737 |
| `data.use_PIDs` | `false`: particles by their quantum numbers | config default |
| `training.use_balanced_sampler` | `false` | config default |

Searched: `training.lr` only, in the [law's window](#learning-rate-laws), 8 trials per search (3 random, then two
guided waves of 3 and 2), single fidelity (`fidelity_schedule.t_steps: [T]`). A new sweep config that searches
`muon_weight_decay` or `cosanneal_eta_min` is refused at submission (`sweep/lr_law.py` `require_audit`, D738). A sweep
config without `base_config` must set `training.optimizer` (and, with a parent, `fine_tune.layer_decay`) explicitly
(`require_explicit_defaults`).

### The three cases

- **From scratch** on one or a few processes: the defaults above, `lr_law: {setting: scratch, d_train, n_processes}`,
  the batch by its [regime](#batch-size-by-case).
- **Catalogue pretraining**: the defaults, `lr_law: {setting: pretraining}`, batch and steps on the
  [frontier](#batch-efficient-frontier); our catalogue runs read the pools through the memmap cache (`data.memmap: true`,
  host RAM scales with the batch, `sweep/gen_catalog_case.py`) and only pools that passed the audit (`data.require_audit: true`, required of a pretraining sweep config).
  The physics inputs `data.coupling_scalars`, `internal_mass_scalars`, `offshell_per_event` (with
  `internal_mass_pdgs` [23, 6, 25, 24], D506) are on for our joint pretraining, and so are the dimensionless inputs
  (`data.dimensionless_inputs: true`: momenta and masses per √ŝ, off-shellness per ŝ) with the target's reference scale
  `data.target_physics_s0: 1.0` (D90; every catalogue pretraining of ours, `sweep/gen_catalog_case.py` `KEYS`); they need the diagram sidecars
  (`tools/dump_diagrams.py --all`), and the run log line `offshell_per_event: built propagator masks for N/P processes`
  must show N = P.
- **Fine-tune**: `fine_tune.pretrained_path=<parent run>/models/model_run0_best.pt`, `lr_law: {setting: fine-tune,
  d_train}`, the batch of its [regime](#batch-size-by-case). How it starts:
  - **Weights**: the parent's scored (EMA when on) weights (`fine_tune.start_weights: scored`), all layers trained
    (`freeze_blocks: []`, no LoRA, no EWC).
  - **Optimizer**: a fresh MuonAdamW (`load_optimizer_state: false`) at `training.lr × lr_scale × layer_decay^depth`,
    depth 0 the output head, 1 the last block, … up to the input embedding (`fine_tune.py` `build_ft_param_groups`).
  - **Schedule**: the same cosine as any run, over the fine-tune's own steps: 10 % linear warm-up, floor 1e-8. No
    extra warm-up: `muon_warmup_steps`, `adamw_warmup_steps` and `moment_fill_steps` are 0, because none moved the
    results (D303, `docs/results.tex` `par:v4_warm_start_repairs`).
  - **Step 0**: the parent is validated on the new data before any update (`val_loss_step0`, the zero-shot point).
  - **Target statistics**, one rule per case (D737, D746): the fine-tune never standardizes its target with its own
    statistics.
    - The parent's own process list, in its order: `fine_tune.target_stats: parent` (the default): the parent's
      frozen transforms and mean and σ, stored by position. Any other set or order, a single process included,
      takes `parent_shared` (refused for a parent trained from 03db05f59 on, whose stats record the process list; an
      older parent's is checked only by count).
    - Any other target (a new process, a new loop order, a subset of the parent's): `fine_tune.target_stats: parent_shared`: the
      transform (log, or signedlog for a signed pool) resolved on the target's own train split, standardized with the
      parent's pooled mean and σ (its μ_N for a multiplicity-affine parent), so step 0 is the parent's zero-shot.
    - `target_stats: own` is refused at init (`experiment.py` `refuse_per_process_std`).
  - **Other stats**: the parent's frozen `data_stats.json`: the momentum scale always; mass and off-shellness columns
    with `mass_stats: parent`, `offshell_stats: parent`. A parent run without `data_stats.json` is refused.
  - **Tokenizer and model**: the parent's `particle_tokenizer.json` (refused when missing under `use_PIDs`); the
    parent's model block when it is another network than the config's; the parent's target keys (R or not). Init
    asserts that parent and child agree on the target definition.

### Preprocessing

- **Target R** (eq. 3; `config/amplitudes.yaml`): |M|² divided by its physics factor: `data.target_physics_factor`,
  `target_physics_antenna`, `target_physics_orders`, `target_physics_iden`, `target_physics_dim_only` all `true`,
  `target_physics_dim_ref: shat`. Every new run, no exception (D706). Undone exactly at evaluation: metrics are on the
  true |M|².
- **Transform**: per process (`data.preprocess_per_dataset: true`): `log`, or for a pool that changes sign
  `signedlog` = sgn(x)·log(1 + |x|/s), s the 1 % quantile of |x| on the train pool (`data.signedlog_quantile: 0.01`).
- **Standardization**: one mean and one σ pooled over all processes after the transforms
  (`data.shared_standardization: true`, D737); per-process standardization is refused in a multi-process run (the
  physics factor R replaces it). Momenta: one global scale. All stats are fitted on train only, frozen and saved in
  the run (`data_stats.json`).
- **Pitfalls met, and what holds them now**:
  - per-process target standardization: refused at init (D737, `experiment.py` `refuse_per_process_std`);
  - a fine-tune refitting the input stats on its own data: the parent's frozen stats, refused without them;
  - a fine-tune inheriting the R default while its parent trained without R: the parent's target keys are taken
    (`resolve_target_keys`), and a parent/child mismatch of the target asserts;
  - a fine-tune standardizing its target with its own statistics: refused (D746, `refuse_per_process_std`);
  - a slim parent of the other layout (`lgatr` 1.4.4 against 2.0) loading half its weights: refused
    (`_check_slim_layout`); `lgatr==2.0.0` is pinned;
  - a new run with off-shellness inputs but no W in `internal_mass_pdgs`: refused (D506);
  - the one-loop pools that carried a wrong heavy-quark mass shift: the generator adds none, stored pools were
    corrected (`tools/unshift_pools.py`; `docs/results.tex` `par:loop_target_def`);
  - pools with stale sidecars or wrong labels: `tools/audit_pools.py` (below) and `data.require_audit`.

### Generating the data

- **MadGraph**: `sites/setup.sh` installs MG5_aMC (`MG5_VER`, default 3.7.0) and the diagram sidecars;
  `sites/setup.sh --verify` checks compilers, MadGraph, the data dir and every pool.
- **Recipes**: a recipe (`recipes/*.yaml`) lists processes with √s range and train/val/test counts; the catalogue
  recipes are written by `recipes/gen_catalog_v4.py --write` (`--check` runs MadGraph on every process string), the
  generator is `mg5_pipeline_final.py` (cuts, sampling and √s windows of catalog_v4: `V4_CUTS`, `V4_SAMPLING`).
- **Pools**: built once, before training, by a CPU job: `sbatch scripts/prebuild_recipes.sh recipes/<spec>.yaml`
  (`data.require_cache: true`: a GPU run never generates). val/test go to `$DATA_DIR` (frozen), train to
  `$SCRATCH/amp_data_cache`. The MadEvent (unweighted-event) pools of catalog_v4 (`pp13v4_`, `pp13_`, `dsh_`, `ee4_`)
  are built in parts: probe (`tools/lhe_probe.py`), plan (`tools/lhe_parts.py plan <spec>`), workers
  (`scripts/job_lhe_parts.sh`).
- **Audit**: `python tools/audit_pools.py recipes/<spec>.yaml` (CPU job; relabels the head rows with the current
  generator, checks finiteness, α_s and card sidecars) stamps each passing pool; `--gate` checks the stamps in seconds.
  A run with `data.require_audit: true` reads only stamped pools at their current bytes.

### Sending runs

- **One run**: `python run.py ...` in a Slurm job, or `python sweep/run_fixed_hp.py --config <sweep cfg> --name <run>
  --steps T key=value ...` (a sweep config's fixed setup at given hyperparameters).
- **A search**: copy `sweep/sweep_config_jeanzay_template.yaml` (never values from an old run's config), set the data,
  `fidelity_schedule.t_steps`, `lr_law`, then on the cluster's login node `python sweep/generate_sweep.py --config
  sweep/<cfg>.yaml` and `python sweep/sweep_manager.py submit <sweep_dir>/<name>` (waves 3, 3, 2, chained).
  `sweep/drive.py` (state on a local machine, trials on any site) needs our `site` tool.
- **Study generators are not the defaults.** These write the settings of their own study and differ from this guide;
  never start a new run from them: `tools/catalog_ft.py` (`fine_tune.lr_scale` 1, `layer_decay` 1),
  `sweep/gen_data_saving.py` (searches `lr_scale`, `layer_decay`, `cosanneal_warmup_frac`; WSD with `--wsd`/`--tmpl2`),
  `sweep/gen_transfer_pilot.py` without `--canonical` (LLoCa, MSE, no R, searches L2, warm-up, floor, EMA, layer decay),
  `sweep/gen_finale_het_sweeps.py` (LLoCa; its fine-tunes of the hp58 parent carry that parent's diagram encoder),
  `sweep/gen_catalog_case.py` (an lr window centred at 3× the law, D696, and 4 trials per search), and
  the per-arm job scripts (`scripts/job_catalog_v3_short.sh`, `job_catalog_norm.sh`: each arm's own hyperparameters).
- **Paths and sites**: code asks `siteconf` for paths; job scripts source `sites/activate.sh`. On a new cluster add its
  entry to `sites/sites.yaml` (paths, partition, account, GPU flag) and a case to `sites/activate.sh`, or export
  `WORK`, `SCRATCH` and `DATA_DIR`. A checkout under `/sps`, `/lustre` or `/eos` is taken for one of our sites.

### Environment

Python 3.11; `pip install -r requirements.txt`. Pinned there: `torch==2.1.2` (CUDA 11.8 wheels),
`xformers==0.0.23.post1`, `numpy==1.26.4`, `hydra-core==1.3.2`, `omegaconf==2.3.0`, `torch_geometric==2.6.1`,
`lgatr==2.0.0` (L-GATr slim needs `lgatr.layers.slim_layers`), `lloca` at commit `111caa04` of
`github.com/joaquin-iturriza/lloca` (the μP build), `gpytorch==1.11`. A CPU-only environment for tests:
`bash scripts/cpu_env.sh` (no xformers).
