"""Transfer study, pilot (chapter 1): pretrain on ee->uu alone, then the data-scaling curve of
two probes, a near one (ee->dd~) and a far one (uu~->gg), from scratch and fine-tuned; the other probes
(Z family, ladder) have scratch curves and, from the factor-off pretrain, fine-tunes too.

  pretrain   tp_pre_ee_uu              ee_uu, 100k train events, T_PRE steps
  scratch    tp2_scr_<probe>_d<k>      probe alone on the first D train events
  fine-tune  tp2_ft_<probe>_d<k>       the same, from the pretrain's best checkpoint
  tp3_       the same with data.target_propagators off, no Breit-Wigner factor either (--bw-off)
  tps_scr_   scratch on a sigma-steered pool (--steered); with --bw-off tp3s_scr_/tp3s_ft*_, D >= 10^2.5 only
  *_ftp_     fine-tunes that keep the pretrain's off-shellness input scale (--parent-offshell, the pretrain's
             [mean, std] from tools/offshell_stats.py): the default since 2026-10-01; the *_ft_ ones refit it
The t-channel target factor is off (tp2_): on uu~->gg, uu~->Zg, ee->Za it set a floor near 1e-5
that switching it off removes, 10-290x lower at the same HPs (analysis/transfer/tchannel_ab.py);
the tp_ sweeps ran with it on and stay valid only for probes without a massless t/u-channel
exchange (ee->dd~, ee->tt~, the 2->3/2->4 and one-loop probes, where the factor is never applied).

D = 10^(k/2), k = 2..10 (10 ... 1e5), prefixes of one 100k pool (the pool is shuffled, so
each prefix is a random subset and the smaller sets are nested in the larger); val and test
are the fixed 10k splits at every D. What depends on the momenta alone (momentum scale, which
propagator factors the target divides out) is fitted on the whole 100k pool's phase-space
points, which carry no labels; the amplitude transform and mean/std are fitted on the D train
events (data.phase_space_on_pool). Every cell trains on one target, and its loss converts to
one unit, MSE of log|M|^2 = val_loss_no_reg * prepd_std^2 (data_stats.json). The train batch is
B = min(16384, D/2) (experiment.py caps it at half the train split): the batch moves with D.
One single-fidelity DyHPO per cell, N_TRIALS trials, one seed (the user's call for the pilot:
see how noisy a single seed is before adding more).

The horizon is deliberately generous (T_CELL): the pilot measures where each D stops
improving (the best checkpoint's step), and that sets the horizons of the full study.
Search spaces are wide, at the user's request for this study (2026-09-30: "general and wide,
like the ones we were doing before", to be narrowed once patterns show), so the lr window is
one decade either side instead of CLAUDE.md's half decade:
  pretrain            lr one decade either side of lr*(t, high D) (analysis/hpo_optima's
                      n_train = 7e4 row, batch 8192)
  scratch             lr one decade either side of the measured surface lr*(t, D) at the cell's
                      own (t, D) (CLAUDE.md HPO rule 2): the high-D row at the cell's steps
                      times the surface's fitted D factor (D_FACTOR, from the rows n_train 700,
                      2212, 7000, 22130, 7e4, each summed over 8 processes) at the cell's D
                      training events. Matching by total training
                      events keeps the batch matched too: the surface's low-D rows ran at batch
                      ~D/2 or less (256 at 700, 1024 at 2212, 3500 at 7000), as the cells do
                      (B = min(16384, D/2)), so the surface's D axis already carries the batch
                      effect. Below D = 700 (k <= 5) the 700 factor is held, off the measured
                      grid (the measured trend, lr* ~ D^0.17, would put D = 10 about 2x lower,
                      inside the window). This replaces the square-root batch rule chosen on 2026-09-30,
                      measured not to hold (the optimum moves 1.9x between D = 700 and 7e4 at
                      t = 1000, the rule 6.8x; 31 scratch cells hit the window's top). Scratch
                      cells generated before 2026-10-25 were centred with the rule. The
                      template's lambda, warm-up, eta_min, EMA
  fine-tune           training.lr = the pretrain's best, fine_tune.lr_scale [0.1, 10] (superseded by
                      --eff-lr, the rung fine-tune grid's direct search)
                      (--lr-scale; the tp3_ fine-tunes search [1, 100]),
                      fine_tune.layer_decay [0.75, 1], lambda, warm-up, eta_min, EMA;
                      the parent's pooled target mean and sigma on the probe (fine_tune.target_stats=parent_shared,
                      every probe held out of its parent; D746)
  fine-tune, --eff-lr  (*_fte_; the rung fine-tune grid, the user's call 2026-10-02) training.lr itself searched over
                      the given window, no batch scaling, fine_tune.lr_scale = layer_decay = 1: over the 84 ee_uu
                      fine-tune cells the best lr * lr_scale sat at a median 2.3e-3 (half of them in 0.8-7e-3) with no
                      trend in D, a window of 1e-3..1e-2 would have cost the median cell nothing and 9 in 10 cells at
                      most 2.5x, and layer_decay showed no effect (median correlation with the loss +0.08); 5 trials
                      per cell, each sweep its own DyHPO candidate seed (a shared seed made every sweep draw the same
                      points). To be extended in place where that proves short.
The fine-tune configs need the pretrain's best checkpoint:
    python sweep/gen_transfer_pilot.py                      pretrain + scratch configs
    python sweep/gen_transfer_pilot.py --ft CKPT --lr LR    fine-tune configs
"""
import argparse, collections, json, os, sys, zlib
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from sweep.lr_law import lr_centre  # noqa: E402
PRE, PROBES = "ee_uu", ["ee_ddbar", "uubar_gg"]
# the multiplicity chapter's fine-tune targets (the user's choice)
Z_FAMILY = ["uubar_Zg", "uubar_Zgg", "uubar_Zggg"]
# the ladder's probes, one or two per structure (EW t-channel, external photon, gluon exchange,
# masses, one loop). The one-loop pools hold 5e4 train events, so
# their grid stops at k = 9.
LADDER = ["ee_nnbar", "ee_Za", "ud_ud", "ee_ttbar", "ee_WW", "ee_dd_nlo", "ee_bb_nlo"]
K_MAX = {"uubar_ddbar_nlo": 9, "ee_dd_nlo": 9, "ee_bb_nlo": 9, "ee_ttbar_nlo_thr": 9, "ee_dd_nlo_hi": 9, "ee_dd_ew_nlo": 9,
         "uubar_ddbar_qcdborn_nlo": 9, "gg_ttbar_nlo": 9, "uubar_Zg_nlo": 9, "v4_epem_ccxg_nlo": 9}
# the star arms (the user approved them, 2026-10-02): rung 1 plus one structure each (recipes/transfer_star_<arm>.yaml),
# pretrained as the rungs; the probes they add, never in any pretraining: ee_ddbarg (soft/collinear), ee_ttbarg (the
# massive quasi-collinear limit), ee_ttbar_nlo_thr (ee_ttbar_nlo 5-30% above threshold), ee_dd_nlo_hi (ee_dd_nlo at
# sqrt(s) >= 500, Sudakov). The isr and resonance arms reuse uubar_Zg and ee_nnbar. The redesign (the user's go-ahead,
# 2026-10-04; resonance and Sudakov tested neither): wpole, rung 1 plus the W pole, probe udbar_enu; sudakovew, rung 1
# plus electroweak one-loop targets at 500-1000 GeV, probe ee_dd_ew_nlo.
STARS = ["soft", "isr", "deadcone", "resonance", "threshold", "sudakov", "wpole", "sudakovew"]
# plan loop_transfer_uudd (D628): the one-loop u u~ -> d d~ (the box), a probe of its own pretrainings only
# MK's setup (D657): u u~ -> Z Z one loop the cross-check target; u u~ -> t t~ one loop (362-1000) and the electroweak
# e+e- -> d d~ one loop over 25-1000 GeV (ee_dd_ew_nlo_full) the extensions he names
# MK's update (Zulip 2026-12-01, QCD corrections only): u u~ -> d d~ at its pure-QCD born, and g g -> t t~ one loop
LTU_PROBES = ["uubar_ddbar_nlo", "uubar_ZZ_nlo", "uubar_ttbar_nlo", "ee_dd_ew_nlo_full", "uubar_ddbar_qcdborn_nlo", "gg_ttbar_nlo",
              "uubar_ddbarg_qcdborn_nlo",   # Kraemer 2026-12-04 (5), D782: the one-loop 2 -> 3 target
              "uubar_Zg_nlo", "v4_epem_ccxg_nlo"]   # plan loop_r step 3 (D828): the soft arm's q q~ g Borns
STAR_PROBES = ["ee_ddbarg", "ee_ttbarg", "ee_ttbar_nlo_thr", "ee_dd_nlo_hi", "udbar_enu", "ee_dd_ew_nlo"]
# sigma-steered pools (tools/steer_pool.py; the user's call, 2026-09-30, after the ee->WW forward corner):
# the same probe on a pool built once from a reference model's sigma, scratch only, D <= 1e4, on the
# target of the probe's existing sweeps: ee->WW keeps the t-channel factor on, as its tp_scr sweeps, and
# its normalisation (median |t|, floor at the 1e-3 quantile) is pinned to the mixture pool's
# (analysis/transfer/ww_corner_ee_WW.json), since a pool steered into the forward corner would
# otherwise lower its own floor and change the target there. The DyHPO candidate seed is shared, so
# both arms search the same HP points. A/B order (CLAUDE.md): first the steered pool at each cell's
# baseline-best HPs (scripts/job_transfer_calib.sh fam=tps_scr), sweeps only where that loses.
_WW = json.load(open(os.path.join(ROOT, "analysis", "transfer", "ww_corner_ee_WW.json")))
STEERED = {"ee_WW": ("transfer_probe_ee_WW_steered.yaml",
                     {"data.target_propagator_tchannel": "true",
                      "data.target_propagator_tchannel_norm": f"[{_WW['median']!r},{_WW['floor']!r}]"})}
KS = range(2, 11)                                  # D = 10^(k/2)
T_PRE = 32000                                     # ee->dd~ at 1e5 events still improved at 16k
# Horizons from the calibration (analysis/transfer/calib_ee_ddbar.json, one fixed-HP run per D):
# a cell whose best checkpoint came early, while the lr was still high, gets 1.1x that step, so the
# cosine anneal lands where it had converged (the user's rule, 2026-09-30); a cell whose best
# checkpoint was at the end of its 8000 steps keeps 8000. k = 9, 10 were limited by the horizon and
# wait on the 32k/64k ladder. The horizons are measured on ee->dd~ and applied to every probe: the
# user's call (2026-09-30: "once we figure it out for one I don't expect that to change much for the
# other targets"), to be revisited where a probe's best trials all sit at the end of the horizon.
T_CELL = {2: 176, 3: 704, 4: 2816, 5: 4576, 6: 8000, 7: 8000, 8: 8000, 9: 16000, 10: 16000}
SETTLED = [2, 3, 4, 5, 6, 7, 8]
# ee->WW takes the steered pool from D = 10^2.5 on and the mixture pool below, where the steered pool lost best
# against best (the user's call, 2026-10-01; docs/results.tex sec:ladder)
STEER_KS = [5, 6, 7, 8]
N_TRIALS, N_STARTUP = 8, 3
SEC_PER_STEP, OVERHEAD_MIN = 0.45, 15              # bs 16384 on a V100 (gen_solo16k_configs)
# a single-process cell (transfer_probe_* recipe): 0.13 s/step, the slowest per-step of the ladder fine-tune cells'
# median trial walls (analysis/transfer/finetune_hp.json: 0.28 h for 8000 steps at k = 8), start-up and eval included;
# cluster.time is then the trial's need (drive.py adds its 1.5x margin and declares it as the GPU-h estimate)
CELL_SEC_PER_STEP, CELL_OVERHEAD_MIN = 0.13, 5
# both rates above are LLoCa's; another network's step costs these factors of them, measured on V100 as trainer-average
# s/step (validation excluded) against LLoCa's at the same config and batch (plan loop_transfer_uudd, 2026-12-01):
# pretraining TL3 at 16384, slim 0.2295 (FA-ccin2p3-1b6c2e84) / LLoCa 0.4139 (1487d4b6) = 0.55; a single-process cell
# at d8, the larger of batch 5000 (0.1049 777ef1a4 / 0.1442 114f3837 = 0.73) and 78 (0.0898 c0da4b50 / 0.1175 a05baf94
# = 0.76)
STEP_FACTOR = {"lloca": 1.0, "lgatr_slim": 0.55}
CELL_STEP_FACTOR = {"lloca": 1.0, "lgatr_slim": 0.76}
# The ladder's pretrainings (docs/results.tex sec:ladder, Protocol): one search per rung, run to convergence
# capped at 64k steps, factors off (tp3_), the lr window one decade either side of lr*(64k, high D).
T_LADDER = 64000

recs = json.load(open(os.path.join(ROOT, "analysis", "hpo_optima", "hpo_optima.json")))
rows = collections.defaultdict(lambda: collections.defaultdict(list))       # n_train -> t -> [log lr*]
for r in recs:
    if r["family"] == "scaling_p" and r["converged"] and r["hp_best"].get("training.lr"):
        rows[r["n_train"]][r["t_steps"]].append(np.log(r["hp_best"]["training.lr"]["val"]))
row = rows[70000]
ts = np.array(sorted(row)); lr_row = np.array([np.mean(row[t]) for t in ts])
# Past the high-D row's last horizon (~1.8e4) the centre follows CLAUDE.md rule 2's extrapolation of that
# row's decay (2e-3 at 3e4, 1.4e-3 at 5e4, 9e-4 at 1e5); np.interp alone would hold the last value
_EXTRAP = (np.log([3e4, 5e4, 1e5]), np.log([2e-3, 1.4e-3, 9e-4]))
lr_star = lambda t: float(np.exp(np.interp(np.log(t), np.r_[np.log(ts), _EXTRAP[0]], np.r_[lr_row, _EXTRAP[1]])
                                 if t > ts.max() else np.interp(np.log(t), np.log(ts), lr_row)))

FIXED = {
    "data.source": "recipes", "data.require_cache": "false", "data.eval_subsample": 10000,
    "data.phase_space_on_pool": "true",
    "data.preprocess_per_dataset": "true", "data.signedlog_quantile": 0.01, "data.seed": 42,
    "data.use_PIDs": "false", "data.spin_onehot": "true", "data.color_onehot": "true",
    "data.prop_is_massless": "true", "data.standardize_props": "true",
    "data.generation_onehot": "true", "data.generation_feature": "true",
    "data.mass_from_momenta": "false", "data.coupling_scalars": "true",
    "data.internal_mass_scalars": "true", "data.offshell_per_event": "true",
    # the study's target is the pre-R one: config/amplitudes.yaml's R default (preproc_settle) would stack on the factors
    "data.target_physics_factor": "false", "data.target_physics_orders": "false", "data.target_physics_antenna": "false",
    "data.target_physics_dim_only": "false", "data.target_physics_iden": "false",
    "data.target_propagators": "true", "data.target_propagator_tchannel": "false",
    "data.target_propagator_tchannel_max_final": 2, "data.internal_mass_pdgs": "[23,6,25,24]",
    "model": "lloca", "model.use_diagrams": "false", "model.particle_encoder_hidden": 0,
    "model.net.num_heads": 8, "model.net.num_blocks": 8, "seed": 42,
    "training.batchsize": 16384, "evaluation.batchsize": 16384, "evaluation.train_subsample": 2000,
    # the study's loss: its runs predate the HETEROSC default (2026-10-16), and a config regenerated without it would
    # silently train another loss than the cells and parents it is compared with
    "training.loss": "MSE", "training.loss_aggregation": "mean", "training.sign_head": "true",
    "training.val_aggregation": "geometric_mean", "training.regularization": "L2",
    "training.scheduler": "CosineAnnealingLR", "training.get_ID": "false",
    "training.save_intermediate": "false", "training.validate_frac": "0.01",
    "training.es_load_best_model": "true", "training.dtype": "float32",
    "plot": "true", "use_mlflow": "false",
}
COMMON_SPACE = [
    {"name": "training.regularization_lambda", "type": "float_log", "low": 1.0e-10, "high": 1.0e-6},
    {"name": "training.cosanneal_warmup_frac", "type": "float_uniform", "low": 0.05, "high": 0.2},
    {"name": "training.cosanneal_eta_min", "type": "float_log", "low": 1.0e-10, "high": 1.0e-7},
    {"name": "ema", "type": "categorical", "choices": ["false", "true"]},
    {"name": "training.ema_decay", "type": "float_uniform", "low": 0.9, "high": 0.999},
]
# --canonical (plan loop_transfer_uudd, MK's story line): the decided setup of new runs, as the sweep template carries it
# (fa-canonical-setup): MuonAdamW, cosine, warm-up 0.10, L2 1e-8, EMA off, layer decay 0.9 (D685, D687), HETEROSC (D52,
# D71), target R as in eq. 3 (D706), muon_weight_decay 0.01 and eta_min 1e-8 (D738; cells generated before 2026-12-02
# searched them); searched: lr only (window from sweep/lr_law.py)
CANON = {"training.optimizer": "MuonAdamW", "training.loss": "HETEROSC", "training.cosanneal_warmup_frac": 0.10,
         "training.muon_weight_decay": 0.01, "training.cosanneal_eta_min": 1e-8,
         "training.regularization_lambda": 1e-8, "ema": "false", "fine_tune.layer_decay": 0.9,
         "data.target_physics_factor": "true", "data.target_physics_orders": "true",
         "data.target_physics_antenna": "true", "data.target_physics_dim_ref": "shat",
         "data.target_physics_dim_only": "true", "data.target_physics_iden": "true"}
CANON_SPACE = []   # D738
# the V/B x exact Born arm is the one run without R: MK's network 2 is 'from scratch on V/B, multiplied by the exact
# Born afterwards' (backups/mk_loop_targets/mk_storyline_2026-12-01.txt; D702, D703), so its target is V/B itself
R_OFF = ["data.target_physics_factor=false", "data.target_physics_orders=false", "data.target_physics_antenna=false",
         "data.target_physics_iden=false", "data.target_physics_dim_only=false"]
# MK's four pretrainings (recipes/ltu_mk_*.yaml)
LTU_PRE = {"T": "ltu_mk_T.yaml", "TL1": "ltu_mk_TL1.yaml", "TL2": "ltu_mk_TL2.yaml", "TL3": "ltu_mk_TL3.yaml",
           "L22": "ltu_mk_L22.yaml"}   # Kraemer 2026-12-04 (5), D782: one-loop 2 -> 2 only, parent of u u~ -> d d~ g


def batch(k):
    return int(min(16384, round(10 ** (k / 2)) / 2))


def batch_space(k):
    """The batch as one more searched HP of a small-data cell (D649): the grid's B = min(16384, D/2) and three steps of
    4x below it, those under 8 dropped (a 64x span at D >= 10^3.5, as the Z+4g batch test's 128 at D = 1e4 is D/78;
    experiment.py caps any batch at half the train split)."""
    return {"name": "training.batchsize", "type": "categorical",
            "choices": [str(b) for b in sorted(batch(k) // 4 ** j for j in range(4) if batch(k) // 4 ** j >= 8)]}


LR_SHIFT = 0.0                                     # decades the scratch window moves up (--lr-shift)


# The surface's D axis as one factor per D row, fitted over every horizon at once (log lr* = A(t) + B(D), least
# squares over the converged scaling_p records, B = 0 on the 7e4 row): the single (t, D) cells hold 1 to 8 sweeps
# each and their means scatter by up to 2x, the factors come out monotone and saturating (0.58, 0.63, 0.81, 0.81, 1 at
# n_train 700, 2212, 7000, 22130, 7e4), as CLAUDE.md rule 2 records (lr* ~ D^0.17, saturating).
_pts = [(t, n, v) for n in rows for t in rows[n] for v in rows[n][t]]
_T, _N = sorted({p[0] for p in _pts}), sorted(rows)
_M = np.zeros((len(_pts), len(_T) + len(_N) - 1))
for _i, (_t, _n, _) in enumerate(_pts):
    _M[_i, _T.index(_t)] = 1
    if _n != 70000:
        _M[_i, len(_T) + [m for m in _N if m != 70000].index(_n)] = 1
_sol = np.linalg.lstsq(_M, np.array([p[2] for p in _pts]), rcond=None)[0]
D_FACTOR = {**dict(zip([m for m in _N if m != 70000], _sol[len(_T):])), 70000: 0.0}


def lr_surface(t, D):
    """lr*(t, D): the high-D row's lr_star(t) times the fitted factor of D, interpolated in log D and held to the
    measured [700, 7e4]."""
    Ns = np.array(sorted(D_FACTOR)); B = np.array([D_FACTOR[n] for n in Ns])
    return float(lr_star(t) * np.exp(np.interp(np.log(np.clip(D, Ns.min(), Ns.max())), np.log(Ns), B)))


def lr_space(T, k=None):
    c = (lr_star(T) if k is None else lr_surface(T, round(10 ** (k / 2)))) * 10 ** LR_SHIFT
    return {"name": "training.lr", "type": "float_log",
            "low": float(f"{c / 10:.3g}"), "high": float(f"{c * 10:.3g}")}


def canon_lr(setting, T, k=None, bsp=()):
    """--canonical: the searched lr entry and the config's lr_law block (None when the window is set here). A scratch
    cell that searches the batch gets its window by hand, since the scratch law has a B_eff term (lr_law refuses it):
    from c/3 at the smallest batch choice to 3c at the largest, the law's own [c/3, 3c] at either end."""
    D = round(10 ** (k / 2)) if k else None
    if setting == "scratch" and bsp:
        bs = [int(b) for b in bsp[0]["choices"]]
        lo, hi = (lr_centre("scratch", T, D, batchsize=b, n_processes=1) * 10 ** LR_SHIFT for b in (min(bs), max(bs)))
        return {"name": "training.lr", "type": "float_log", "low": float(f"{lo / 3:.4g}"), "high": float(f"{3 * hi:.4g}")}, None
    law = {"setting": setting, "d_train": D, "n_processes": 1 if setting == "scratch" else None}
    return {"name": "training.lr", "type": "float_log"}, {k_: v for k_, v in law.items() if v is not None}


def fixed_lr(setting, T, k):
    """--fixed-lr (D785, Joaquin 2026-12-04 "Yes, don't search for now"): training.lr at the lr law's centre for the
    cell's steps and D, at the batch the loader runs (B_eff = min(training.batchsize, D/2), experiment.py's cap);
    a fine-tune's law is for training.lr x lr_scale, and lr_scale is 1.0 here."""
    D = round(10 ** (k / 2))
    return float(f"{lr_centre(setting, T, D, batchsize=int(FIXED['training.batchsize']), n_processes=1 if setting == 'scratch' else None):.3g}")


def write(name, recipe, T, space, extra=None, head="", n_trials=None, seed=42, lr_law=None):
    fixed = dict(FIXED, **{"data.processes_file": f"${{PROJECT_DIR}}/recipes/{recipe}"}, **(extra or {}))
    m_ = str(fixed.get("model", "lloca"))   # a network with no known rate is refused (KeyError)
    f, fc = STEP_FACTOR[m_], CELL_STEP_FACTOR[m_]
    c = {"cluster": {"scheduler": "slurm", "auto_submit": False, "request_gpus": 1, "mem": "8G",
                     "cpus_per_task": 4, "chain_width": 2,   # HTCondor DAG chained; SLURM: submit --chain
                     "time": "%02d:%02d:00" % divmod(
                         max(15, int(T * CELL_SEC_PER_STEP * fc / 60 + CELL_OVERHEAD_MIN)) if recipe.startswith("transfer_probe_")
                         else max(30, int(T * SEC_PER_STEP * f / 60 * 1.5 + OVERHEAD_MIN)), 60)},
         "paths": None, "sweep_name": name, "n_trials": n_trials or N_TRIALS,
         "dyhpo": {"n_candidates": 2000, "seed": seed, "n_startup": N_STARTUP, "total_budget": 10000},
         "fidelity_schedule": {"t_steps": [T]}, "fixed_params": fixed,
         "range_extension": {"enabled": False}, "search_space": space}
    if lr_law:
        c["lr_law"] = lr_law
    path = os.path.join(HERE, f"sweep_config_{name}.yaml")
    open(path, "w").write(f"# {head}\n# Written by sweep/gen_transfer_pilot.py.\n" + yaml.safe_dump(c, sort_keys=False))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", help="best checkpoint of the pretrain (absolute path on the site)")
    ap.add_argument("--lr", type=float, help="the pretrain's best training.lr")
    ap.add_argument("--probes", nargs="*", help="only these probes (default: all)")
    ap.add_argument("--pretrain", action="store_true", help="also (re)write the pretrain config")
    ap.add_argument("--steered", action="store_true", help="write the steered-pool scratch configs (tps_scr_)")
    ap.add_argument("--lr-scale", default="0.1,10",
                    help="fine_tune.lr_scale window low,high (the tp2_ft searches' best sat at the top of 0.1-10 "
                         "in every cell, both probes: the tp3_ fine-tunes search 1-100)")
    ap.add_argument("--bw-off", action="store_true",
                    help="data.target_propagators off (tp3_): no Breit-Wigner factor either (the user's call, "
                         "2026-09-30, after the seeded A/B); the fixed-HP re-runs of the cells it touches")
    ap.add_argument("--parent-offshell",
                    help="the pretrain's off-shellness stats as JSON [mean, std] (tools/offshell_stats.py), or auto for a "
                         "pretrain that recorded them: fine-tunes keep that input scale (*_ftp_) instead of refitting it")
    ap.add_argument("--cells", nargs="*",
                    help="configs only for these cells, probe:k (with --lr-shift: the cells whose best lr sat at "
                         "the window's top)")
    ap.add_argument("--lr-shift", type=float, default=0.0,
                    help="move the scratch lr window up by this many decades (*_scrh_): 31 of 84 scratch cells had their "
                         "best trial in the window's top 15%%, none at the bottom (docs/results.tex sec:ladder)")
    ap.add_argument("--family", help="fine-tune sweep name prefix instead of the default (e.g. tp3_r4ftp for "
                                      "fine-tunes from ladder rung 4)")
    ap.add_argument("--eff-lr", help="low,high: fine-tunes search training.lr itself over this window (*_fte_), "
                                      "lr_scale and layer_decay fixed at 1, a per-sweep candidate seed")
    ap.add_argument("--n-trials", type=int, help="trials per sweep (default N_TRIALS)")
    ap.add_argument("--batch-search", action="store_true",
                    help="search training.batchsize too (batch_space; D649: a small-data fine-tune takes the batch as one "
                         "more HP of its own search), scratch and fine-tune cells alike")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="one more fixed Hydra override in every config written (e.g. data.target_over_born=true)")
    ap.add_argument("--ks", help="only these k (D = 10^(k/2)), comma-separated")
    ap.add_argument("--star", nargs="*", help="write the star arms' pretraining configs (tp3_star_<arm>), factors off")
    ap.add_argument("--pre64", action="store_true",
                    help="the ee_uu pretraining at the ladder's 64k steps (tp3_pre64_ee_uu; the user's call, 2026-10-02: "
                         "every pretraining on one budget), its search as the rungs'")
    ap.add_argument("--ladder", nargs="*", type=int,
                    help="write the ladder's pretraining configs (tp3_ladder_r<r>) for these rungs, factors off")
    ap.add_argument("--finale", action="store_true", help="the finale's pretraining config (tp3_finale)")
    ap.add_argument("--synthetic", action="store_true",
                    help="the synthetic-amplitude pretraining (tp3_synth): rung 9's process count and events per "
                         "process, on synthetic processes (tools/synthetic_amplitudes.py)")
    ap.add_argument("--equal-data", type=int, metavar="N",
                    help="with --ladder: the rungs at N training events in total, split evenly (tp3_eqd_r<n>)")
    ap.add_argument("--horizon", type=int,
                    help="train these cells for this many steps instead of T_CELL, names suffixed with it (e.g. "
                         "tp3_scr32k_); default cells D = 10^3.5, 10^4 (docs/results.tex sec:ladder hand-off: "
                         "longer horizons, last)")
    ap.add_argument("--canonical", action="store_true",
                    help="the decided setup (CANON: Muon, HETEROSC, R as in eq. 3, the template's space, lr from "
                         "sweep/lr_law.py); cells need --family and --bw-off")
    ap.add_argument("--fixed-lr", action="store_true",
                    help="with --canonical cells: no search (D785): training.lr fixed at the lr law's centre, n_trials 1; "
                         "each seed is one detached trial (run_trial --detached --hp seed=S)")
    ap.add_argument("--vob", action="store_true", help="with --canonical: the V/B x exact Born arm (R off)")
    ap.add_argument("--ltu-pre", action="store_true", help="with --canonical: MK's four pretraining configs (<--family or ltu_pre_slim>_<X>)")
    a = ap.parse_args()
    if a.set and not a.family:   # a --set cell must not share the default family's names and overwrite its configs
        ap.error("--set needs --family (a name prefix of its own)")
    if a.canonical:
        if a.fixed_lr and a.batch_search:
            ap.error("--fixed-lr runs no search (D785): drop --batch-search")
        if not a.ltu_pre and not (a.family and a.bw_off):
            ap.error("--canonical cells need --family (a name prefix of their own) and --bw-off (R never stacks on the "
                     "propagator factors: no decision covers it)")
        FIXED.update(CANON)
        # the default network is L-GATr slim (D721: "we just switch lloca for it for now"): its config/model block
        # (8 blocks, the 2.0 layout, its own fixed 2 heads; no diagram encoder or particle-encoder MLP keys)
        for k_ in ("model.use_diagrams", "model.particle_encoder_hidden", "model.net.num_heads"):
            FIXED.pop(k_, None)
        FIXED["model"] = "lgatr_slim"
        a.set = (["data.target_over_born=true"] + R_OFF if a.vob else []) + a.set
    FIXED.update(kv.split("=", 1) for kv in a.set)
    if a.canonical and a.ltu_pre:
        FIXED["data.target_propagators"] = "false"
        lr, law = canon_lr("pretraining", T_LADDER)
        # n_trials 1: each pretraining runs once as a detached trial at fixed HPs (the design); never a search
        out = [write(f"{a.family or 'ltu_pre_slim'}_{x}", r, T_LADDER, [lr] + CANON_SPACE, lr_law=law, n_trials=1,
                     head=f"MK's story line, pretraining {x} ({r}), {T_LADDER} steps, canonical setup, factors off.")
               for x, r in LTU_PRE.items()]
        print("\n".join(os.path.relpath(p, ROOT) for p in out))
        return
    global LR_SHIFT
    LR_SHIFT = a.lr_shift
    cells = {(c.split(":")[0], int(c.split(":")[1])) for c in a.cells} if a.cells else None
    hz = f"{a.horizon // 1000}k" if a.horizon else ""
    if a.horizon:
        T_CELL.update({k: a.horizon for k in T_CELL})
        if cells is None:
            cells = {(p, k) for p in PROBES + Z_FAMILY + LADDER for k in (7, 8)}   # the grid's twelve probes
    only = lambda ps: [p for p in ps if not a.probes or p in a.probes]
    KS_ = [int(x) for x in a.ks.split(",")] if a.ks else None
    bsp = (lambda k: [batch_space(k)]) if a.batch_search else (lambda k: [])
    out = []
    # without --bw-off the steered arm keeps its probe's earlier target (ee_WW: the t-channel factor on, tps_);
    # with it, the study's factor-off target on the steered pool (tp3s_), from D = 10^2.5 on
    pfx = "tp3" if a.bw_off else "tp2"
    steer_ks = STEER_KS if a.bw_off else SETTLED
    if a.bw_off:
        FIXED["data.target_propagators"] = "false"
    if a.star is not None:
        FIXED["data.target_propagators"] = "false"
        for arm in (a.star or STARS):
            out.append(write(f"tp3_star_{arm}", f"transfer_star_{arm}.yaml", T_LADDER, [lr_space(T_LADDER)] + COMMON_SPACE,
                             head=f"Transfer star arm {arm}: rung 1 plus one structure, {T_LADDER} steps, factors off."))
        print("\n".join(os.path.relpath(p, ROOT) for p in out))
        return
    if a.finale:
        FIXED["data.target_propagators"] = "false"
        out.append(write("tp3_finale", "transfer_finale.yaml", T_LADDER, [lr_space(T_LADDER)] + COMMON_SPACE,
                         head=f"Transfer finale: rung 9 plus every star arm's processes, {T_LADDER} steps, factors off."))
        print("\n".join(os.path.relpath(p, ROOT) for p in out))
        return
    if a.synthetic:
        FIXED["data.target_propagators"] = "false"
        out.append(write("tp3_synth", "transfer_synthetic.yaml", T_LADDER, [lr_space(T_LADDER)] + COMMON_SPACE,
                         head=f"Transfer, synthetic prior: 19 synthetic processes at 1e5 events, {T_LADDER} steps, "
                              f"factors off."))
        print("\n".join(os.path.relpath(p, ROOT) for p in out))
        return
    if a.pre64:
        FIXED["data.target_propagators"] = "false"
        out.append(write(f"tp3_pre64_{PRE}", f"ref_solo_{PRE}.yaml", T_LADDER, [lr_space(T_LADDER)] + COMMON_SPACE,
                         head=f"Transfer study: {PRE} alone, 100k events, {T_LADDER} steps (the ladder's budget), factors off."))
        print("\n".join(os.path.relpath(p, ROOT) for p in out))
        return
    if a.ladder:
        FIXED["data.target_propagators"] = "false"
        # tp3_ladder_r<n>: the tp3_pre_ladder_r<n> sweeps were centred on the ee_uu best instead and cancelled
        for r in a.ladder:
            if a.equal_data:
                # tp3_eqd_r<n>: the rung at rung 1's total training data (3 processes x 1e5), split evenly over its
                # processes through the per-process cap; same recipe, pool, seed and candidate pool as the ladder
                # (docs/results.tex sec:ladder-open, structure or data)
                n_proc = sum(1 for l in open(os.path.join(ROOT, "recipes", f"transfer_ladder_r{r}.yaml"))
                             if l.strip().startswith("- {name:"))
                out.append(write(f"tp3_eqd_r{r}", f"transfer_ladder_r{r}.yaml", T_LADDER,
                                 [lr_space(T_LADDER)] + COMMON_SPACE,
                                 {"data.train_subsample": a.equal_data // n_proc},
                                 head=f"Transfer ladder at equal total data: rung {r} (cumulative, {n_proc} processes), "
                                      f"{a.equal_data // n_proc} train events each ({a.equal_data} in total), "
                                      f"{T_LADDER} steps, factors off."))
                continue
            out.append(write(f"tp3_ladder_r{r}", f"transfer_ladder_r{r}.yaml", T_LADDER, [lr_space(T_LADDER)] + COMMON_SPACE,
                             head=f"Transfer ladder, pretraining on rung {r} (cumulative), {T_LADDER} steps, factors off."))
        print("\n".join(os.path.relpath(p, ROOT) for p in out))
        return
    if a.steered and a.ft is None:
        for p, (recipe, extra) in STEERED.items():
            for k in steer_ks:
                out.append(write(f"{'tp3s' if a.bw_off else 'tps'}_scr_{p}_d{k}", recipe, T_CELL[k],
                                 [lr_space(T_CELL[k], k)] + COMMON_SPACE,
                                 dict({"data.train_subsample": int(round(10 ** (k / 2)))}, **({} if a.bw_off else extra)),
                                 head=f"Transfer study, scratch on the sigma-steered pool: {p} on D = 10^{k / 2:g} events."))
    elif a.ft is None:
        if a.pretrain:
            out.append(write(f"{'tp' if pfx == 'tp2' else pfx}_pre_{PRE}", f"ref_solo_{PRE}.yaml", T_PRE, [lr_space(T_PRE)] + COMMON_SPACE,
                             head=f"Transfer pilot pretrain: {PRE} alone, 100k events, {T_PRE} steps."))
        for p in only(PROBES + Z_FAMILY + LADDER + STAR_PROBES + LTU_PROBES):
            for k in KS:
                if k > K_MAX.get(p, 10) or (cells is not None and (p, k) not in cells) or (KS_ and k not in KS_):
                    continue
                tag = "" if not a.lr_shift else "h" if a.lr_shift == 0.5 else f"h{round(a.lr_shift * 10)}"   # scrh: +0.5, scrh10: +1
                name = f"{a.family or pfx + '_scr' + tag}{hz}_{p}_d{k}"
                lr, law = canon_lr("scratch", T_CELL[k], k, bsp(k)) if a.canonical else (lr_space(T_CELL[k], k), None)
                fx = {"training.lr": fixed_lr("scratch", T_CELL[k], k)} if a.fixed_lr else {}
                out.append(write(name, f"transfer_probe_{p}.yaml", T_CELL[k],
                                 ([] if a.fixed_lr else [lr]) + bsp(k) + (CANON_SPACE if a.canonical else COMMON_SPACE),
                                 {"data.train_subsample": int(round(10 ** (k / 2))), **fx},
                                 n_trials=1 if a.fixed_lr else a.n_trials,
                                 seed=zlib.crc32(name.encode()) % 2 ** 31 if a.canonical else 42,
                                 lr_law=None if a.fixed_lr else law,
                                 head=f"Transfer pilot, scratch: {p} on D = 10^{k / 2:g} events."))
    else:
        assert a.lr or a.eff_lr or a.canonical, "--lr (the pretrain's best lr) is needed with --ft"
        ls_lo, ls_hi = (float(x) for x in a.lr_scale.split(","))
        if a.eff_lr:
            lo, hi = (float(x) for x in a.eff_lr.split(","))
            ft_space = [{"name": "training.lr", "type": "float_log", "low": lo, "high": hi}]
        else:
            ft_space = [{"name": "fine_tune.lr_scale", "type": "float_log", "low": ls_lo, "high": ls_hi},
                        {"name": "fine_tune.layer_decay", "type": "float_uniform", "low": 0.75, "high": 1.0}]
        # every probe is fine-tuned from the one pretrain (the plan, 2026-10-01); a probe's scratch arm must
        # share its target, so with --bw-off the probes whose target the factors change (the Z-window ones,
        # whose pools straddle the pole, and ee_WW, whose scratch arm kept the t-channel factor) need tp3_scr
        assert not a.steered or a.bw_off, "steered fine-tunes are on the study's factor-off target (--bw-off)"
        # *_ftph_: the cells whose best lr_scale sat at the top of [1, 100], re-searched over [10, 1000] (--lr-scale
        # 10,1000 --cells), as the scratch cells pinned at their window's top were (scrh)
        tag = ("fte" if a.eff_lr else "ftp" if a.parent_offshell else "ft") + \
            ("h" if not a.eff_lr and cells is not None and ls_lo >= 10 else "")
        # "auto": the parent records its own stats in data_stats.json (runs since 2026-10-01), nothing to pass
        osh = ({"fine_tune.offshell_stats": "own"} if not a.parent_offshell else
               {"fine_tune.offshell_stats": "parent"} if a.parent_offshell == "auto" else
               {"fine_tune.offshell_stats": "parent",
                "fine_tune.parent_offshell_stats": json.dumps(json.loads(a.parent_offshell), separators=(",", ":"))})
        for p in (list(STEERED) if a.steered else only(PROBES + Z_FAMILY + LADDER + STAR_PROBES + LTU_PROBES)):
            # --horizon: the longer-horizon cells, k = 9, 10 included (the grid's D = 10^4.5, 10^5 at 32k)
            for k in (steer_ks if a.steered else KS if a.eff_lr and a.horizon else SETTLED if a.eff_lr or a.canonical else KS):
                if k > K_MAX.get(p, 10) or (cells is not None and (p, k) not in cells) or (KS_ and k not in KS_):
                    continue
                recipe = STEERED[p][0] if a.steered else f"transfer_probe_{p}.yaml"
                fam = (a.family or f"{pfx}{'s' if a.steered else ''}_{tag}") + hz
                name = f"{fam}_{p}_d{k}"
                lr = ({"fine_tune.lr_scale": 1.0} if a.canonical else
                      {"fine_tune.lr_scale": 1.0, "fine_tune.layer_decay": 1.0} if a.eff_lr else
                      {"training.lr": float(f"{a.lr:.3g}")})
                # --canonical: the fine-tune law's window on training.lr (lr_scale 1), applied by drive.py
                lr_e, law = canon_lr("fine-tune", T_CELL[k], k) if a.canonical else (None, None)
                if a.fixed_lr:
                    lr, lr_e, law = dict(lr, **{"training.lr": fixed_lr("fine-tune", T_CELL[k], k)}), None, None
                out.append(write(name, recipe, T_CELL[k],
                                 ([lr_e] if a.canonical and lr_e else [] if a.canonical else ft_space) + bsp(k) +
                                 (CANON_SPACE if a.canonical else COMMON_SPACE),
                                 {"data.train_subsample": int(round(10 ** (k / 2))), **lr,
                                  "fine_tune.pretrained_path": a.ft, "fine_tune.target_stats": "parent_shared", **osh},
                                 n_trials=1 if a.fixed_lr else a.n_trials, lr_law=law,
                                 seed=zlib.crc32(name.encode()) % 2 ** 31 if a.eff_lr or a.canonical else 42,
                                 head=f"Transfer pilot, fine-tune from {os.path.relpath(os.path.dirname(os.path.dirname(a.ft)), os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(a.ft)))))}: {p} on D = 10^{k / 2:g} events."))
    print("\n".join(os.path.relpath(p, ROOT) for p in out))
    print("lr* centres:", {T: f"{lr_star(T):.2g}" for T in sorted({T_PRE, *T_CELL.values()})})


if __name__ == "__main__":
    main()
