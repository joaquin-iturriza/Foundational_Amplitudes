import numpy as np
import yaml
import random
import torch
import torch.nn as nn
import math
import datetime
import pickle
import os, time, json
import io
import zipfile
import logging
import pandas as pd
import glob
import gzip
import copy
import shutil
import matplotlib.pyplot as plt
from torch.utils.flop_counter import FlopCounterMode

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from pathlib import Path
from omegaconf import OmegaConf, open_dict, errors
from hydra.core.config_store import ConfigStore
from hydra.utils import instantiate
#import mlflow
from torch_ema import ExponentialMovingAverage

from misc import get_device, flatten_dict


def _is_readout_key(k, kind):
    """`k` is the readout's `kind` (weight/bias) tensor: LLoCa's net.net.linear_out, L-GATr-slim's
    net.linear_out.readout_s (models/lgatr_slim_mup.MuPReadout's scalar rows)."""
    return k.endswith(f"linear_out.{kind}") or k.endswith(f"linear_out.readout_s.{kind}")


def _readout(model):
    """The readout Linear whose rows are [mu(, sign)(, sigma)]: LLoCa's net.net.linear_out, L-GATr-slim's
    net.linear_out.readout_s."""
    lin = getattr(model.net, "net", model.net).linear_out
    return getattr(lin, "readout_s", lin)
import logger
from logger import LOGGER, MEMORY_HANDLER, FORMATTER
from plots import plot_gradients, plot_weights
#from mlflow_util import log_mlflow
from misc import cosine_warmup_scheduler, wsd_scheduler

from lion_pytorch import Lion
import schedulefree

from IntrinsicDimDeep.get_dim import get_intrinsic_dim

import lgatr.primitives.attention
import lgatr.layers.linear
import lgatr.layers.mlp.geometric_bilinears
import lgatr.layers.mlp.mlp
import lgatr.primitives.linear
from lgatr.layers.mlp.config import MLPConfig
from lgatr.layers.attention.config import SelfAttentionConfig

from mup import MuAdam, MuAdamW  # μP optimizers
from lloca.mup import finalize as mup_finalize  # μP base shapes are now self-contained
                                                # in the backbones; we only finalize the
                                                # parameters living outside them.

cs = ConfigStore.instance()
cs.store(name="base_attention", node=SelfAttentionConfig)
cs.store(name="base_mlp", node=MLPConfig)

def _check_slim_layout(cfg, pretrained_path):
    """Refuse an L-GATr-slim parent of the other layout (models/lgatr_slim_mup.py, "1.4.4" or "2.0"): the non-strict
    loads below would half-load it (norm gains, qkv bias) with only a log line. A config without the key is 1.4.4."""
    net = cfg.model.get("net", {}) if hasattr(cfg, "model") else {}
    if "MuPLGATrSlim" not in str(net.get("_target_", "")):
        return
    pcfg_f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(pretrained_path))), "config.yaml")
    if not os.path.exists(pcfg_f):
        return
    pnet = OmegaConf.load(pcfg_f).get("model", {}).get("net", {})
    mine, theirs = str(net.get("layout", "1.4.4")), str(pnet.get("layout", "1.4.4"))
    if "MuPLGATrSlim" in str(pnet.get("_target_", "")) and mine != theirs:
        raise ValueError(f"fine-tune: parent {pcfg_f} is L-GATr-slim layout {theirs}, this run {mine}")


def ckpt_path(path):
    """The file a checkpoint path reads: the path, its .gz, or for <run>/<stage>/models/<f> the run's own
    <run>/models/<f> (.gz): run.promote_final_model moved the stage's model there and left a link, which a copy of
    the run (site copy) does not carry. None when none exists."""
    cands = [path] if path.endswith('.gz') else [path, path + ".gz"]
    d = os.path.dirname(os.path.abspath(path))
    stage = os.path.dirname(d)
    # only when the stage dir exists and lost its models entry (the link site copy drops): an unpromoted HETEROSC
    # sigma stage must raise, never read the run's own model (D276)
    if os.path.basename(d) == "models" and not path.endswith('.gz') and os.path.isdir(stage) and not os.path.exists(d):
        run_path = os.path.join(os.path.dirname(stage), "models", os.path.basename(path))
        cands += [run_path, run_path + ".gz"]
    return next((p for p in cands if os.path.exists(p)), None)


def _torch_load(path, **kwargs):
    """Load a PyTorch checkpoint, transparently decompressing .pt.gz if needed (ckpt_path's fallbacks)."""
    p = ckpt_path(path)
    if p is None:
        raise FileNotFoundError(path)
    if p.endswith('.gz'):
        with gzip.open(p, 'rb') as f:
            buf = io.BytesIO(f.read())
        return torch.load(buf, **kwargs)
    return torch.load(p, **kwargs)


# set to 'True' to debug autograd issues (slows down code)
torch.autograd.set_detect_anomaly(False)
MIN_STEP_SKIP = 1000


from noise_scale import noise_scale_terms  # noqa: E402,F401 (re-exported: tests and readers import it here)


def clear_start_only(ft):
    """Clear, in a config that loads a finished run as its parent (the HETEROSC sigma stage, the zero-shot and k-shot
    readers), the fine_tune keys that shaped only how that run started from its own parent (plan warm_start steps 13
    and 14): fine_tune.shrink_perturb, fine_tune.start_weights=live, fine_tune.load_optimizer_state,
    fine_tune.moment_fill_steps and fine_tune.reset_sigma_head. Inherited, they were applied again to the run's own model: the sigma stage of
    v4_het_wsx_shrinkperturb (FA-ccin2p3-71852916) shrank its trained model and every probe read shrank it once more.
    The caller holds open_dict."""
    ft.shrink_perturb = None
    ft.start_weights = "scored"
    ft.load_optimizer_state = False
    ft.moment_fill_steps = 0
    ft.reset_sigma_head = False
    ft.linear_probe = False   # else the sigma stage re-fits the trained mu row by ridge (ft_edge step 16 LP, FA-ccin2p3-6ed409e2)
    if "head_lr_scale" in ft:
        ft.head_lr_scale = 1.0


def _ckpt_live_state(ck):
    """A checkpoint's live (training) weights, the ones a resume continues from: "model_live" where the checkpoint
    was written with EMA on (format marker "model_is_ema"; D63), else "model" (EMA off, or a checkpoint older than
    D63, whose "model" holds the live weights; docs/results.tex sec:ema-ckpt)."""
    return ck["model_live"] if "model_live" in ck else ck["model"]


def _ckpt_scored_state(ck, param_names):
    """A checkpoint's weights as validation scored them: with EMA on, the EMA average; else the weights themselves.
    Returns (state_dict, source) with source "ema" (the checkpoint's "model", D63 format), "shadow" (an older
    checkpoint: its EMA shadow over the parameter entries of "model"), "model" (EMA off), or "live" (an older
    checkpoint whose shadow cannot be mapped to its parameter entries; the live weights are returned, and the
    fine-tune refuses them).

    The shadow is a list in model.parameters() order of the model the EMA was built on. `param_names` are the
    named_parameters() names, in order, of a model of the checkpoint's architecture (a fine-tune's own model before
    any LoRA injection: its names are the parent's even when its head has another shape), and the shadow is mapped
    onto them after checking that every name is in "model" and that count and every shape agree with the
    checkpoint's own tensors."""
    sd = ck["model"]
    if ck.get("model_is_ema"):
        return sd, "ema"
    ema = ck.get("ema")
    if not ema:
        return sd, "model"
    shadow = ema["shadow_params"]
    keys = list(param_names)
    if (len(keys) != len(shadow) or any(k not in sd for k in keys)
            or any(tuple(sd[k].shape) != tuple(s.shape) for k, s in zip(keys, shadow))):
        return sd, "live"
    out = dict(sd)
    for k, s in zip(keys, shadow):
        out[k] = s.to(device=sd[k].device, dtype=sd[k].dtype)
    return out, "shadow"


def _merge_lora_state(state_dict, pretrained_path):
    """A parent trained with LoRA (fine_tune.lora) saves each adapted linear as P.linear.{weight,bias} plus P.lora_A,
    P.lora_B; a plain model expects P.{weight,bias}. Fold the adapters in, W = W0 + (alpha/rank) B A (LoRALinear.merge),
    alpha read from the parent run's config.yaml (the checkpoint does not hold it). A state without adapters is
    returned as is."""
    prefixes = [k[:-len(".lora_A")] for k in state_dict if k.endswith(".lora_A")]
    if not prefixes:
        return state_dict
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(pretrained_path)))
    pcfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    alpha = float(pcfg.fine_tune.lora.alpha)
    out = dict(state_dict)
    for P in prefixes:
        A, B = out.pop(P + ".lora_A"), out.pop(P + ".lora_B")
        W = out.pop(P + ".linear.weight")
        out[P + ".weight"] = W + (alpha / A.shape[0]) * (B @ A)
        if P + ".linear.bias" in out:
            out[P + ".bias"] = out.pop(P + ".linear.bias")
    LOGGER.info(f"Fine-tuning: the parent was trained with LoRA; {len(prefixes)} adapters merged "
                f"(alpha {alpha}, rank {prefixes and state_dict[prefixes[0] + '.lora_A'].shape[0]})")
    return out


class BaseExperiment:

    def _result_path(self):
        """training.result_path, unless it names a sweep's result file (<sweep>/results/hp<i>_t<T>_*.json) that already
        exists when this run first writes: a run started from a trial's config.yaml inherits that trial's result_path,
        and writing it replaces the trial's recorded val_loss. On 2026-10-22 a step-time profile run from hp58's config
        wrote its short run's loss there and sweep/prune.py, reading hp58 as no longer the best, deleted its model.
        Such a run writes <run_dir>/result.json instead."""
        if getattr(self, "_result_path_resolved", False):
            return self._result_path_value
        import re as _re
        rp = self.cfg.training.get("result_path", None)
        if rp and os.path.exists(rp) and _re.search(r"/results/hp\d+_t\d+", str(rp)):
            new = os.path.join(str(self.cfg.run_dir), "result.json")
            LOGGER.warning(f"training.result_path {rp} is an existing sweep result (inherited from a trial's config): "
                           f"this run writes {new} instead")
            rp = new
        self._result_path_resolved, self._result_path_value = True, rp
        return rp
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self):
        # pass all exceptions to the logger
        failed = False
        try:
            self.run_mlflow()
        except errors.ConfigAttributeError:
            failed = True
            LOGGER.exception(
                "Tried to access key that is not specified in the config files"
            )
        except SystemExit as e:
            # a deliberate clean exit (data.memmap_prebuild: cache built, no model) is not a failure
            if e.code in (0, None):
                raise
            failed = True
            LOGGER.exception("Exiting with error")
        except:
            failed = True
            LOGGER.exception("Exiting with error")

        # print buffered logger messages if failed
        if not logger.LOGGING_INITIALIZED:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.DEBUG)
            MEMORY_HANDLER.setTarget(stream_handler)
            MEMORY_HANDLER.close()
        # The exception is logged above; the PROCESS must still fail, or the
        # scheduler, the site registry and every waiter record a crash as COMPLETED.
        if failed:
            raise SystemExit(1)

    def is_main_process(self):
        return (not dist.is_initialized()) or dist.get_rank() == 0
    
    def run_mlflow(self):
        experiment_id, run_name = self._init()
        git_hash = os.popen("git rev-parse HEAD").read().strip()
        LOGGER.info(
            f"### Starting experiment {self.cfg.exp_name}/{run_name} (mlflowid={experiment_id}) (jobid={self.cfg.jobid}) (git_hash={git_hash} ###"
        )
        if self.cfg.use_mlflow:
            with mlflow.start_run(experiment_id=experiment_id, run_name=run_name):
                self.full_run()
        else:
            # dont use mlflow
            self.full_run()

    def full_run(self):
        # implement all ml boilerplate as private methods (_name)
        t0 = time.time()

        # a resumed segment: the previous segment's config.yaml, read before this one overwrites it (tools/cfg_check.py)
        prev_cfg, prev_err = None, None
        prev_path = os.path.join(str(self.cfg.run_dir), "config.yaml")
        if getattr(self, "warm_start", False) and os.path.exists(prev_path):
            try:   # a truncated file (a preempted segment) must not kill the resume
                prev_cfg = OmegaConf.to_container(OmegaConf.load(prev_path), resolve=False)
            except Exception as e:
                prev_err = f"previous segment's config.yaml unreadable: {e!r}"
                LOGGER.warning(f"CFG_CHECK {prev_err}")

        # save config
        LOGGER.debug(OmegaConf.to_yaml(self.cfg))
        self._save_config("config.yaml")
        if self.cfg.run_idx:        # a resumed segment; segment 0's config is config.yaml itself
            self._save_config(f"config_{self.cfg.run_idx}.yaml")

        self.init_physics()

        # Re-save now that init_physics has run. On the recipe path
        # (`data.source: recipes`), `_resolve_recipe_config` REPLACES
        # `data.dataset`/`data.amp_orders` with the processes the recipe actually
        # names — so the configs written above still carry the inherited 8-entry
        # default from config/amplitudes.yaml and misreport what this run trained
        # on. That stale key has repeatedly been read as ground truth and has
        # inverted claims about what was held out. The early save is kept so a
        # crash inside init_physics still leaves a record; this one makes the
        # persisted config true. No-op for non-recipe runs.
        #
        # MLflow logs from HERE, not from the early save: params are write-once
        # per run, so logging before the recipe resolves would pin the stale
        # 8-entry data.dataset/data.amp_orders into the tracking DB where no
        # later save can correct it, leaving MLflow disagreeing with the run dir.
        self._save_config("config.yaml", to_mlflow=True)
        if self.cfg.run_idx:        # see above: config_0.yaml duplicated config.yaml in every run (inode quota)
            self._save_config(f"config_{self.cfg.run_idx}.yaml")
        self._cfg_check(prev_cfg, prev_error=prev_err)   # before any step: the parent and control comparisons (tools/cfg_check.py)
        self.init_geometric_algebra()
        src = getattr(self, "_reuse_data_from", None)
        if src is not None:
            # a follow-up stage on the same data (the het sigma stage, run.py): take the loaded pools, statistics and
            # split bookkeeping from the experiment that just trained instead of reading every pool again; its
            # data_stats.json is the same file
            for k in src._data_keys:
                setattr(self, k, getattr(src, k))
            os.makedirs(self.cfg.run_dir, exist_ok=True)
            # the files init_data writes into a run dir, which a rebuild of this stage reads (tools/eval_delta.py: the
            # tokenizer; a run that skipped them failed there on 2026-10-22)
            for f in ("data_stats.json", "particle_tokenizer.json"):
                if os.path.exists(os.path.join(src.cfg.run_dir, f)):
                    shutil.copyfile(os.path.join(src.cfg.run_dir, f), os.path.join(self.cfg.run_dir, f))
            LOGGER.info(f"Data reused from {src.cfg.run_dir} ({len(src._data_keys)} attributes), not reloaded")
        else:
            before = dict(self.__dict__)             # references, not ids: a freed object's id can be reused
            self.init_data()
            # what init_data created or replaced, plus what init_physics created and init_data filled in place
            # (_proc_npart: zeros until the pools load; mom_mean/mom_std: appended on one path): what a follow-up stage
            # on the same data can take over
            self._data_keys = [k for k, v in self.__dict__.items() if k not in before or before[k] is not v]
            self._data_keys += [k for k in ("_proc_npart", "mom_mean", "mom_std") if hasattr(self, k) and k not in self._data_keys]
        self._init_dataloader()
        self.init_model()
        self._init_loss()
        self._init_regularization()
        if self.device == torch.device("cuda"):
            free_mem, total_mem = torch.cuda.mem_get_info()
            LOGGER.info(f"Available VRAM: {free_mem / 1024**2:.2f} MB")
            LOGGER.info(f"Total VRAM: {total_mem / 1024**2:.2f} MB")
            n_params = sum(p.numel() for p in self.model.parameters())
            param_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1024**2
            model_alloc_mb = torch.cuda.memory_allocated() / 1024**2
            LOGGER.info(
                f"Model (uncompressed): {n_params:,} parameters | "
                f"param tensor memory: {param_mb:.2f} MB | "
                f"CUDA allocated: {model_alloc_mb:.2f} MB"
            )
            torch.cuda.reset_peak_memory_stats()

        if self.cfg.count_flops:
            self.count_flops(dataloader=self.train_loader)

        if self.cfg.train:
            self._init_ewc()
            self._init_optimizer()
            self._init_scheduler()
            self.train()
            self._save_last_model()
            self._cfg_check(None, "end")   # a control that started since: recorded, never a stop

        if self.device == torch.device("cuda"):
            peak = torch.cuda.max_memory_allocated()
            LOGGER.info(f"Peak VRAM used: {peak / 1024**2:.2f} MB")

        if self.is_main_process():
            # Only run a standalone evaluate() when we didn't train (eval-only mode),
            # or when save_intermediate=False meaning _evals was never called inside
            # train() and we need a final evaluation here.
            if self.cfg.evaluate and (not self.cfg.train or not self.cfg.training.save_intermediate):
                self.evaluate()
                result_path = self._result_path()
                if result_path and os.path.exists(result_path) and hasattr(self, "results_test"):
                    try:
                        import json as _json
                        with open(result_path) as _f:
                            _result = _json.load(_f)
                        _combined_key = next(iter(self.results_test))
                        _result["test_loss"] = float(
                            self.results_test[_combined_key]["preprocessed"]["mse"]
                        )
                        with open(result_path, "w") as _f:
                            _json.dump(_result, _f)
                    except Exception:
                        pass

            if self.cfg.plot and self.cfg.save:
                self.plot()

        if self.device == torch.device("cuda"):
            max_used = torch.cuda.max_memory_allocated()
            max_total = torch.cuda.mem_get_info()[1]
            LOGGER.info(
                f"GPU RAM information: max_used = {max_used/1e9:.3} GB, max_total = {max_total/1e9:.3} GB"
            )
        if self.is_main_process():
            self.compress_models()
        dt = time.time() - t0
        LOGGER.info(
            f"Finished experiment {self.cfg.exp_name}/{self.cfg.run_name} after {dt/60:.2f}min = {dt/60**2:.2f}h"
        )
    
    def _cfg_check(self, prev=None, when="start", prev_error=None):
        """tools/cfg_check.py: compare this run's config with its parent's (property table, input keys), its CFG_CONTROL
        runs' and the previous segment's; cfg_check.json in the run dir. A difference against a CFG_CONTROL run stops a first
        segment only for an item in CALIBRATED_ITEMS (env CFG_ITEM), other items record; cfg_check.stop true (default false: not calibrated) stops on every kind. An error never stops it."""
        if not self.is_main_process():   # one writer of cfg_check.json
            return
        try:
            from tools.cfg_check import check_run, CALIBRATED_ITEMS
            rec = check_run(yaml.safe_load(OmegaConf.to_yaml(self.cfg)), prev, self.cfg.run_dir if self.cfg.save else None, when,
                            prev_error=prev_error)
        except Exception as e:
            LOGGER.warning(f"CFG_CHECK error (the run goes on): {e!r}")
            return
        if when == "start" and rec["stop"]:
            LOGGER.warning(f"CFG_CHECK STOP {rec['stop']}")
            # a named control (CFG_CONTROL of a CALIBRATED_ITEMS item, env CFG_ITEM; any other item only records) always stops a first segment, whatever
            # a saved config's cfg_check.stop says (job_rerun_trial.sh relaunches from one); a resumed segment only records
            # (its trained steps are kept); parent and previous-segment stops only under cfg_check.stop (not calibrated)
            ctl = [x for x in rec["stop"] if x[0] in rec["controls"]] if not getattr(self, "warm_start", False) and os.environ.get("CFG_ITEM") in CALIBRATED_ITEMS else []
            if self.cfg.get("cfg_check", {}).get("stop", False):
                ctl = rec["stop"]
            if ctl:
                raise RuntimeError(f"CFG_CHECK: undeclared differences {[x[:3] for x in ctl]} (cfg_check.json)")

    def init_geometric_algebra(self):
        lgatr.primitives.linear.USE_FULLY_CONNECTED_SUBGROUP = (
            self.cfg.ga_settings.use_fully_connected_subgroup
        )
        if self.cfg.ga_settings.use_fully_connected_subgroup:
            lgatr.layers.linear.MIX_MVPSEUDOSCALAR_INTO_SCALAR = (
                self.cfg.ga_settings.mix_mvpseudoscalar_into_scalar
            )
        else:
            lgatr.layers.linear.NUM_PIN_LINEAR_BASIS_ELEMENTS = 5
            if self.cfg.ga_settings.mix_mvpseudoscalar_into_scalar:
                LOGGER.warning(
                    "Mixing mvpseudoscalar into scalar is only possible if "
                    "ga_settings.use_fully_connected_subgroup=True"
                )
            lgatr.layers.linear.MIX_MVPSEUDOSCALAR_INTO_SCALAR = False
        lgatr.layers.mlp.mlp.USE_GEOMETRIC_PRODUCT = (
            self.cfg.ga_settings.use_geometric_product
        )
        lgatr.layers.mlp.geometric_bilinears.ZERO_BIVECTOR = (
            self.cfg.ga_settings.zero_bivector
        )

    def _post_instantiate_model(self, model):
        """Hook called immediately after every model instantiation (main, base, delta).
        Override in subclasses to add custom modules (e.g. particle_encoder) so they
        exist before MuP base shapes are computed and before warm-start loading."""
        pass

    def init_model(self):
        # === instantiate model ===
        # `loss` is a (largely vestigial) net field that only some backbones declare;
        # propagate the training loss into it only when the net config has the key.
        # The lloca transformer and the L-GATr-slim net (HETEROSC readout) declare it;
        # full L-GATr does not, and its constructor takes no `loss` kwarg.
        if "loss" in self.cfg.model.net:
            self.cfg.model.net.loss = self.cfg.training.loss
        self.model = instantiate(self.cfg.model)
        self._post_instantiate_model(self.model)

        # === μP setup ===
        # μP base shapes are computed inside the backbone's __init__ (self-contained,
        # see lloca.mup): the width-bearing backbone already has its infshapes set by
        # the time `instantiate` returns. We only need to mark the parameters that live
        # *outside* that backbone (e.g. particle_encoder added in _post_instantiate_model,
        # or the framesnet) as standard parametrization, which finalize() does. This
        # replaces the old base/delta-model + make_base_shapes/set_base_shapes + .bsh-file
        # dance that used to live here. Reloading a checkpoint needs no special handling:
        # reconstructing with the same config reproduces identical base shapes, and
        # load_state_dict preserves infshapes.
        if self._is_mup_model():
            mup_finalize(self.model)
            LOGGER.info("Using μP (base shapes set in-backbone; external params finalized)")

        num_parameters = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        LOGGER.info(
            f"Instantiated model {type(self.model.net).__name__} "
            f"with {num_parameters} learnable parameters"
        )
        def list_all_layer_names(model: nn.Module):
            """
            List all named modules in the model.
            Useful for finding the right layer to hook.
            """
            LOGGER.info("All named modules:")
            for name, module in model.named_modules():
                if name:  # Skip empty names
                    LOGGER.info(f"  {name}: {module.__class__.__name__}")
        # every module's name per build: off in a reader that builds once per probe (tools/zero_shot_parent.py: 0.2-0.3 s of
        # its ~1-1.7 s per probe, analysis/catalog_v4/data/job_wall_split.json)
        if self.cfg.get("log_module_names", True):
            list_all_layer_names(self.model)

        # === EMA setup ===
        if self.cfg.ema:
            LOGGER.info("Using EMA for validation and eval")
            self.ema = ExponentialMovingAverage(
                self.model.parameters(), decay=self.cfg.training.ema_decay
            )
        else:
            self.ema = None
            LOGGER.info("Not using EMA")

        # === Warm start ===
        if self.warm_start:
            model_path = os.path.join(
                self.cfg.run_dir, "models", f"model_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                state_dict = _torch_load(model_path, map_location=self.device, weights_only=False)
                LOGGER.info(f"Loading model from {model_path}")
                self.model.load_state_dict(_ckpt_live_state(state_dict))

                if self.ema is not None and "ema" in state_dict:
                    self.ema.load_state_dict(state_dict["ema"])
                    LOGGER.info(f"Loaded EMA from {model_path}")
            except FileNotFoundError:
                LOGGER.warning(
                    f"Cannot load model from {model_path}, training model from scratch"
                )

        # === Move to device ===
        if torch.cuda.device_count() > 1:
            LOGGER.info("Using", torch.cuda.device_count(), "GPUs")
            dist.init_process_group("nccl")
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            self.model = DDP(self.model.to(torch.device("cuda")), device_ids=[int(os.environ["LOCAL_RANK"])])
        self.model.to(self.device, dtype=self.dtype)
        if self.ema is not None:
            self.ema.to(self.device)

    def _init(self):
        run_name = self._init_experiment()
        if self.is_main_process():
            self._init_directory()

        if self.cfg.use_mlflow:
            experiment_id = self._init_mlflow()
        else:
            experiment_id = None

        # initialize environment
        self._init_logger()
        self._init_backend()

        return experiment_id, run_name

    def _init_experiment(self):
        self.warm_start = False if self.cfg.warm_start_idx is None else True

        if not self.warm_start:
            if self.cfg.run_dir is not None:
                # Explicit run_dir override (e.g. from run_trial.py for DyHPO sweeps).
                # Use it directly; derive run_name from the last path component for logging.
                run_dir  = self.cfg.run_dir
                run_name = os.path.basename(run_dir)
                if self.cfg.run_name is None:
                    pass  # run_name already set above
                else:
                    run_name = self.cfg.run_name
            else:
                if self.cfg.run_name is None:
                    modelname = self.cfg.model.net._target_.rsplit(".", 1)[-1]
                    now = datetime.datetime.now()
                    rnd_number = np.random.randint(low=0, high=9999)
                    run_name = f"{now.strftime('%Y%m%d_%H%M%S')}_{modelname}_{rnd_number:04}"
                    self.cfg.run_name = run_name
                else:
                    run_name = self.cfg.run_name

                run_dir = os.path.join(
                    self.cfg.base_dir, "runs", self.cfg.exp_name, run_name
                )
            run_idx = 0
            LOGGER.info(f"Creating new experiment {self.cfg.exp_name}/{run_name}")

        else:
            run_name = self.cfg.run_name
            run_idx = self.cfg.run_idx + 1
            LOGGER.info(
                f"Warm-starting from existing experiment {self.cfg.exp_name}/{run_name} for run {run_idx}"
            )

        with open_dict(self.cfg):
            self.cfg.run_idx = run_idx
            if not self.warm_start:
                self.cfg.warm_start_idx = 0
                self.cfg.run_name = run_name
                self.cfg.run_dir = run_dir

            # only use mlflow if save=True
            self.cfg.use_mlflow = (
                False if self.cfg.save == False else self.cfg.use_mlflow
            )

        # set seed
        if self.cfg.seed is not None:
            LOGGER.info(f"Using seed {self.cfg.seed}")
            torch.random.manual_seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)

        return run_name

    def _init_mlflow(self):
        # mlflow tracking location
        # mlflow.start_run(if you )
        Path(self.cfg.mlflow.db).parent.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"file:///{Path(self.cfg.mlflow.db).parent.resolve()}")
        # mlflow.set_tracking_uri(f"sqlite:///{Path(self.cfg.mlflow.db).resolve()}")

        Path(self.cfg.mlflow.artifacts).mkdir(exist_ok=True)
        try:
            # artifacts not supported
            # mlflow call triggers alembic.runtime.migration logger to shout -> shut it down
            logging.disable(logging.WARNING)
            experiment_id = mlflow.create_experiment(
                self.cfg.exp_name,
                artifact_location=f"file:{Path(self.cfg.mlflow.artifacts)}",
            )
            logging.disable(logging.DEBUG)
            LOGGER.info(
                f"Created mlflow experiment {self.cfg.exp_name} with id {experiment_id}"
            )
        except mlflow.exceptions.MlflowException:
            LOGGER.info(f"Using existing mlflow experiment {self.cfg.exp_name}")
            logging.disable(logging.DEBUG)

        experiment = mlflow.set_experiment(self.cfg.exp_name)
        experiment_id = experiment.experiment_id

        # Check if the meta.yaml file exists
        meta_yaml_path = Path(self.cfg.mlflow.db).parent / experiment_id / 'meta.yaml'
        if not meta_yaml_path.exists():
            LOGGER.error(f"meta.yaml file does not exist at {meta_yaml_path}")
            raise mlflow.exceptions.MissingConfigException(f"Yaml file '{meta_yaml_path}' does not exist.")


        LOGGER.info(f"Set experiment {self.cfg.exp_name} with id {experiment_id}")
        return experiment_id

    def _init_directory(self):
        if not self.cfg.save:
            LOGGER.info(f"Running with save=False, i.e. no outputs will be saved")
            return

        # create experiment directory
        run_dir = Path(os.path.abspath(self.cfg.run_dir))
        if run_dir.exists() and not self.warm_start:
            raise ValueError(
                f"Experiment in directory {self.cfg.run_dir} alredy exists. Aborting."
            )
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)

        # save source
        path_experiment = os.path.join(self.cfg.base_dir, "experiments")
        # the zip is written only when there is source to put in it: the experiments/ dir does not exist in
        # this tree, and an empty 22-byte zip per run filled Jean Zay's inode quota with ~13k files
        if self.cfg.save_source and any(files for _, _, files in os.walk(path_experiment)):
            zip_name = os.path.join(self.cfg.run_dir, "source.zip")
            LOGGER.debug(f"Saving source to {zip_name}")
            zipf = zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED)
            for path in [path_experiment]:
                for root, dirs, files in os.walk(path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        zipf.write(file_path, os.path.relpath(file_path, path))
            zipf.close()

    def _init_logger(self):
        # silence other loggers
        # (every app has a logger, eg hydra, torch, mlflow, matplotlib, fontTools...)
        # for name, other_logger in logging.root.manager.loggerDict.items():
        #     if not "lorentz-gatr" in name:
        #         other_logger.level = logging.WARNING

        if logger.LOGGING_INITIALIZED:
            LOGGER.info("Logger already initialized")
            return

        LOGGER.setLevel(logging.DEBUG if self.cfg.debug else logging.INFO)

        # init file_handler
        if self.cfg.save:
            file_handler = logging.FileHandler(
                Path(self.cfg.run_dir) / f"out_{self.cfg.run_idx}.log"
            )
            file_handler.setFormatter(FORMATTER)
            file_handler.setLevel(logging.DEBUG)
            LOGGER.addHandler(file_handler)

        # init stream_handler
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(LOGGER.level)
        stream_handler.setFormatter(FORMATTER)
        LOGGER.addHandler(stream_handler)

        # flush memory to stream_handler
        # this allows to catch logs that were created before the logger was initialized
        MEMORY_HANDLER.setTarget(
            stream_handler
        )  # can only flush to one handler, choose stream_handler
        MEMORY_HANDLER.close()
        LOGGER.removeHandler(MEMORY_HANDLER)

        # add new handlers to logger
        LOGGER.propagate = False  # avoid duplicate log outputs

        logger.LOGGING_INITIALIZED = True
        LOGGER.debug("Logger initialized")

    def _init_backend(self):
        self.device = get_device()
        LOGGER.info(f"Using device {self.device}")

        if (
            self.cfg.training.float16
            and self.device == "cuda"
            and torch.cuda.is_bf16_supported()
        ):
            self.dtype = torch.bfloat16
            LOGGER.debug("Using dtype bfloat16")
        elif self.cfg.training.float16:
            self.dtype = torch.float16
            LOGGER.debug(
                "Using dtype float16 (bfloat16 is not supported by environment)"
            )
        elif str(self.cfg.training.get("dtype", "float32")) == "float64":
            # the whole model in float64, frames and attention included (the KIT hard phase-space benchmark); wired
            # for LLoCa and L-GATr-slim (their padded float64 attention, build_pair_ctx; full L-GATr's would reach xformers)
            assert "lloca" in str(self.cfg.model.get("_target_", "")).lower() or \
                "LGATrSlim" in str(self.cfg.model.get("_target_", "")), (
                f"training.dtype=float64 is wired for LLoCa and L-GATr-slim only, got {self.cfg.model.get('_target_')}")
            self.dtype = torch.float64
            LOGGER.info("Using dtype float64")
        else:
            self.dtype = torch.float32
            LOGGER.debug("Using dtype float32")

        # TF32: ~2x matmul on A100 (Ampere+) at ~1e-3 relative precision; a no-op on
        # V100 (Volta has no TF32). Only the bulk fp32 matmuls are affected; the
        # frame math stays fp32 (pinned by minimum_autocast_precision). A/B the loss
        # on A100 before trusting it for precision-sensitive amplitude fits.
        # TF32 is off by default (D829, docs/results.tex sec:tf32-eval); set it explicitly either way.
        _tf32 = bool(self.cfg.training.get("allow_tf32", False))
        torch.backends.cuda.matmul.allow_tf32 = _tf32
        torch.backends.cudnn.allow_tf32 = _tf32
        LOGGER.info(f"TF32 matmul={torch.backends.cuda.matmul.allow_tf32} cudnn={torch.backends.cudnn.allow_tf32}")

        torch.backends.cuda.enable_flash_sdp(self.cfg.training.enable_flash_sdp)
        torch.backends.cuda.enable_math_sdp(self.cfg.training.enable_math_sdp)
        torch.backends.cuda.enable_mem_efficient_sdp(
            self.cfg.training.enable_mem_efficient_sdp
        )
        if self.cfg.training.force_xformers:
            LOGGER.debug("Forcing use of xformers' attention implementation")
            gatr.primitives.attention.FORCE_XFORMERS = True


    def _init_optimizer(self, param_groups=None):
        if param_groups is None:
            ft = self.cfg.get("fine_tune", None)
            if (
                ft is not None
                and ft.get("pretrained_path", None) is not None
                and (ft.get("layer_decay", 1.0) != 1.0 or ft.get("freeze_blocks", []))
            ):
                from fine_tune import build_ft_param_groups
                param_groups = build_ft_param_groups(
                    self.model,
                    base_lr=self.cfg.training.lr,
                    lr_scale=ft.get("lr_scale", 1.0),
                    layer_decay=ft.get("layer_decay", 1.0),
                )
            elif ft is not None and ft.get("pretrained_path", None) is not None:
                # Fine-tuning without LLRD: global lr_scale only
                lr = self.cfg.training.lr * ft.get("lr_scale", 1.0)
                param_groups = [{"params": list(self.model.parameters()), "lr": lr}]
            else:
                param_groups = [
                    {"params": self.model.parameters(), "lr": self.cfg.training.lr}
                ]

        # Check if we should use μP optimizers
        use_mup = self._is_mup_model()

        # fused=True fuses the Adam/AdamW step into a single multi-tensor CUDA kernel
        # (params already on CUDA here — init_model moved them). MuAdam/MuAdamW pass
        # **kwargs straight through to the underlying torch optimizer, so this reaches
        # the μP path too. CUDA-only; ignored for other optimizers.
        adam_extra = {}
        if (
            self.cfg.training.get("fused_optimizer", True)
            and torch.cuda.is_available()
            and self.cfg.training.optimizer in ("Adam", "AdamW", "MuonAdamW")
        ):
            adam_extra["fused"] = True

        if self.cfg.training.optimizer == "Adam":
            if use_mup and self.cfg.training.mup_use_optim:
                self.optimizer = MuAdam(
                    param_groups,
                    betas=self.cfg.training.betas,
                    eps=self.cfg.training.eps,
                    weight_decay=self.cfg.training.weight_decay,
                    **adam_extra,
                )
            else:
                self.optimizer = torch.optim.Adam(
                    param_groups,
                    betas=self.cfg.training.betas,
                    eps=self.cfg.training.eps,
                    weight_decay=self.cfg.training.weight_decay,
                    **adam_extra,
                )

        elif self.cfg.training.optimizer == "AdamW":
            if use_mup and self.cfg.training.mup_use_optim:
                self.optimizer = MuAdamW(
                    param_groups,
                    betas=self.cfg.training.betas,
                    eps=self.cfg.training.eps,
                    weight_decay=self.cfg.training.weight_decay,
                    **adam_extra,
                )
            else:
                self.optimizer = torch.optim.AdamW(
                    param_groups,
                    betas=self.cfg.training.betas,
                    eps=self.cfg.training.eps,
                    weight_decay=self.cfg.training.weight_decay,
                    **adam_extra,
                )

        elif self.cfg.training.optimizer == "MuonAdamW":
            # Muon (decoupled weight decay, update RMS matched to AdamW's) on muP's hidden matrices, AdamW as above
            # on everything else, one optimizer object (optim/muon.py)
            from optim.muon import MuonAdamW
            assert use_mup and self.cfg.training.mup_use_optim, "MuonAdamW acts on muP's matrix-like parameters"
            tr = self.cfg.training
            self.optimizer = MuonAdamW(
                param_groups,
                lr=tr.lr,
                betas=tr.betas,
                eps=tr.eps,
                weight_decay=tr.weight_decay,
                momentum=tr.get("muon_momentum", 0.95),
                nesterov=bool(tr.get("muon_nesterov", True)),
                ns_steps=int(tr.get("muon_ns_steps", 5)),
                muon_weight_decay=tr.get("muon_weight_decay", 0.1),
                rms=tr.get("muon_rms", 0.2),
                fused=adam_extra.get("fused", False),
            )
            n_mu = sum(p.numel() for g in self.optimizer.param_groups if g["use_muon"] for p in g["params"])
            n_mx = sum(len(g["params"]) for g in self.optimizer.param_groups if g["use_muon"])
            LOGGER.info(f"MuonAdamW: Muon on {n_mx} matrices ({n_mu} weights), AdamW on the rest")

        elif self.cfg.training.optimizer == "RAdam":
            # no MuRAdam implemented yet
            self.optimizer = torch.optim.RAdam(
                param_groups,
                betas=self.cfg.training.betas,
                eps=self.cfg.training.eps,
                weight_decay=self.cfg.training.weight_decay,
            )

        elif self.cfg.training.optimizer == "Lion":
            # Lion is not μP-aware (you'd need to implement a MuLion if required)
            self.optimizer = Lion(
                param_groups,
                betas=self.cfg.training.betas,
                weight_decay=self.cfg.training.weight_decay,
            )

        elif self.cfg.training.optimizer == "ScheduleFree":
            # also not μP-aware
            self.optimizer = schedulefree.AdamWScheduleFree(
                param_groups,
                betas=self.cfg.training.betas,
                weight_decay=self.cfg.training.weight_decay,
            )

        else:
            raise ValueError(f"Optimizer {self.cfg.training.optimizer} not implemented")

        LOGGER.debug(
            f"Using optimizer {self.cfg.training.optimizer}{' (μP)' if use_mup else ''} with lr={self.cfg.training.lr}"
        )

        # load existing optimizer if specified
        if self.warm_start:
            model_path = os.path.join(
                self.cfg.run_dir, "models", f"model_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                state_dict = _torch_load(model_path, map_location=self.device, weights_only=False)["optimizer"]
                LOGGER.info(f"Loading optimizer from {model_path}")
                self.optimizer.load_state_dict(state_dict)
            except FileNotFoundError:
                LOGGER.warning(
                    f"Cannot load optimizer from {model_path}, starting from scratch"
                )
        self._init_mu_row_scale()

    def _init_mu_row_scale(self):
        """fine_tune.head_lr_scale (ft_edge step 17): the mu row of linear_out (row 0 of its weight and bias, the row
        fine_tune.linear_probe writes) moves s times its optimizer update; _step writes it back after optimizer.step.
        Exact as an lr scale for AdamW without weight decay (the update is elementwise, the moments do not see the lr),
        so the row must sit in such a group; the sigma row and the body are untouched."""
        ft = self.cfg.get("fine_tune", None)
        s = float(ft.get("head_lr_scale", 1.0)) if ft is not None else 1.0
        self._mu_rows, self._mu_row_scale = [], None
        if s == 1.0:
            return
        lins = [m for n, m in self.model.named_modules()   # the net's readout, not a block's attention output
                if n.split(".")[-1] == "linear_out" and "blocks" not in n.split(".")]
        assert len(lins) == 1, f"head_lr_scale: expected one linear_out, found {len(lins)}"
        head = getattr(lins[0], "readout_s", None) or lins[0]   # L-GATr slim's MuPReadout holds its scalar rows there
        rows = [t for t in (head.weight, getattr(head, "bias", None)) if t is not None]
        for t in rows:
            g = next(g for g in self.optimizer.param_groups if any(p is t for p in g["params"]))
            assert not g.get("use_muon", False) and float(g.get("weight_decay", 0.0)) == 0.0, \
                "head_lr_scale is exact only for an AdamW group without weight decay"
        self._mu_rows, self._mu_row_scale = rows, s
        LOGGER.info(f"Fine-tuning: the mu row of linear_out moves {s:g} x its update (fine_tune.head_lr_scale)")

    def _optimizer_step(self):
        """optimizer.step, then fine_tune.head_lr_scale's mu row set back to s x its update (_init_mu_row_scale)"""
        rows = getattr(self, "_mu_rows", [])
        before = [t.detach()[0].clone() for t in rows]
        self.optimizer.step()
        with torch.no_grad():
            for t, b in zip(rows, before):
                t[0].copy_(b + self._mu_row_scale * (t[0] - b))

    def _init_scheduler(self):
        if self.cfg.training.scheduler is None:
            self.scheduler = None  # constant lr
            LOGGER.info("Using no scheduler")
        elif self.cfg.training.scheduler == "OneCycleLR":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.cfg.training.lr * self.cfg.training.onecycle_max_lr,
                pct_start=self.cfg.training.onecycle_pct_start,
                total_steps=int(
                    self.cfg.training.iterations * self.cfg.training.scheduler_scale
                ),
            )
            LOGGER.info('Using OneCycleLR scheduler')
        elif self.cfg.training.scheduler in ("CosineAnnealingLR", "WSD"):
            is_dyhpo_run = self.cfg.training.get("is_dyhpo_run", False)
            # increment_steps is the number of steps for this fidelity increment.
            # For DyHPO cold starts it equals training.iterations; for warm starts
            # it is passed explicitly via training.increment_steps.
            increment_steps = self.cfg.training.get("increment_steps", None) or self.cfg.training.iterations

            warmup_frac = self.cfg.training.get("cosanneal_warmup_frac", 0.0)
            if warmup_frac > 0:
                # Fraction-based: scale warmup to the current increment so it is
                # meaningful at every fidelity level (short or long run).
                warmup = int(warmup_frac * increment_steps)
            elif is_dyhpo_run:
                # Fallback for DyHPO runs that still use absolute warmup_steps:
                # cap at 5 % of the increment to prevent warmup > run length on
                # short fidelity levels or LR shock on warm-start resumes.
                cfg_warmup = self.cfg.training.cosanneal_warmup_steps
                warmup = min(cfg_warmup, int(0.05 * increment_steps))
            else:
                warmup = self.cfg.training.cosanneal_warmup_steps

            if self.cfg.training.scheduler == "WSD":
                assert self.cfg.training.get("wsd_cooldown_frac") is not None, "scheduler WSD needs training.wsd_cooldown_frac"
                # the warmup and the floor as the cosine's (cosanneal_warmup_frac, cosanneal_eta_min); the
                # cooldown is the last training.wsd_cooldown_frac of the steps
                self.scheduler = wsd_scheduler(
                    self.optimizer,
                    warmup,
                    T_max=int(increment_steps * self.cfg.training.scheduler_scale),
                    cooldown_frac=float(self.cfg.training.wsd_cooldown_frac),
                    eta_min=self.cfg.training.cosanneal_eta_min,
                )
            else:
                self.scheduler = cosine_warmup_scheduler(
                    self.optimizer,
                    warmup,
                    T_max=int(increment_steps * self.cfg.training.scheduler_scale),
                    eta_min=self.cfg.training.cosanneal_eta_min,
                )
            self._sched_summary = {"T_max": int(increment_steps * self.cfg.training.scheduler_scale),
                                   "warmup": int(warmup), "increment_steps": increment_steps,
                                   "scheduler": str(self.cfg.training.scheduler)}
            if self.cfg.training.scheduler == "WSD":
                self._sched_summary["cooldown_frac"] = float(self.cfg.training.wsd_cooldown_frac)
            if is_dyhpo_run:
                run_kind = "resume" if self.warm_start else "cold start"
                LOGGER.info(
                    f'Using {self.cfg.training.scheduler} scheduler'
                    f' (DyHPO {run_kind}, increment={increment_steps} steps, warmup={warmup})'
                )
            else:
                LOGGER.info(f'Using {self.cfg.training.scheduler} scheduler')
        elif self.cfg.training.scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                factor=self.cfg.training.reduceplateau_factor,
                patience=self.cfg.training.reduceplateau_patience,
            )
            LOGGER.info('Using ReduceLROnPlateau scheduler')
        else:
            raise ValueError(
                f"Learning rate scheduler {self.cfg.training.scheduler} not implemented"
            )

        LOGGER.debug(f"Using learning rate scheduler {self.cfg.training.scheduler}")

        # load existing scheduler if specified — skip for DyHPO resume (fresh cycle per increment)
        is_dyhpo_resume = self.cfg.training.get("is_dyhpo_run", False) and self.warm_start
        if self.warm_start and self.scheduler is not None and not is_dyhpo_resume:
            model_path = os.path.join(
                self.cfg.run_dir, "models", f"model_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                state_dict = _torch_load(model_path, map_location="cpu")["scheduler"]
                LOGGER.info(f"Loading scheduler from {model_path}")
                self.scheduler.load_state_dict(state_dict)
                # the new scheduler's construction set each group's lr to the schedule's step 0 (0 in a warmup) over the
                # loaded optimizer's; load_state_dict does not set it back, so the first resumed step ran at that lr
                # (ft_edge step 22 Part C's gate, tests/test_ft_edge_cont_gate.py)
                for g, lr in zip(self.optimizer.param_groups, state_dict.get("_last_lr") or ()):
                    g["lr"] = lr
            except FileNotFoundError:
                LOGGER.warning(
                    f"Cannot load scheduler from {model_path}, starting from scratch"
                )

    def _print_run_summary(self):
        """One `RUN_SUMMARY {json}` line at the start of training: the resolved setup, which `site supervise`
        compares against what the submission expected (a rerun from a DyHPO trial config once kept
        increment_steps=8000, so a 16k/32k run annealed over 8k steps)."""
        t, d = self.cfg.training, (self.cfg.get("data", None) or {})
        sched = dict(getattr(self, "_sched_summary", None) or {})
        if t.scheduler == "OneCycleLR":
            sched = {"T_max": int(t.iterations * t.scheduler_scale)}
        specs = getattr(self, "_recipe_specs", None) or []
        per = {s["name"]: (s["train_events"] if s.get("monitor") else s["n_train"]) for s in specs}
        if len(per) > 40:
            v = sorted(per.values())
            per = {"n": len(v), "min": v[0], "median": v[len(v) // 2], "max": v[-1]}
        gpu = None
        try:
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
        except Exception:
            pass
        net = self.cfg.model.get("net", {}) if hasattr(self.cfg, "model") else {}
        summary = {
            "iterations": int(t.iterations),
            "increment_steps": t.get("increment_steps", None),
            "is_dyhpo_run": bool(t.get("is_dyhpo_run", False)),
            "warm_start": bool(getattr(self, "warm_start", False)),
            "scheduler": t.scheduler,
            "scheduler_scale": t.get("scheduler_scale", 1),
            "T_max": sched.get("T_max"),
            "warmup": sched.get("warmup"),
            "wsd_cooldown_frac": sched.get("cooldown_frac"),
            "lr": float(t.lr),
            "batchsize": int(t.batchsize),
            "ema": bool(self.cfg.get("ema", False)),
            "ema_decay": t.get("ema_decay", None),
            "loss": t.get("loss", None),
            "heterosc_select": t.get("heterosc_select", None),
            "n_datasets": len(specs) if specs else len(d.get("dataset", []) or []),
            "train_events": int(getattr(self, "_n_train_events", 0) or 0),
            "train_events_per_process": per,
            "processes_file": d.get("processes_file", None),
            "memmap": d.get("memmap", None),
            "run_dir": self.cfg.run_dir,
            "seed": self.cfg.seed,
            "dtype": t.get("dtype", None),
            "allow_tf32": t.get("allow_tf32", None),
            "num_heads": net.get("num_heads", None) if net else None,
            "slurm_mem_per_node": os.environ.get("SLURM_MEM_PER_NODE"),
            "gpu": gpu,
            "run_id": os.environ.get("CCORCH_RUN_ID"),
        }
        print("RUN_SUMMARY " + json.dumps(summary, default=str, sort_keys=True), flush=True)

    def train(self):
        own = getattr(self, "_asym_logF0_own", None)
        if own is not None and float(own) != float(self.model.asym_logF0):
            # a fine-tune of an emission regular target trains with log F centred on its own train mean
            # (experiment.init_model's fill): the parent's centre lifts every singular term by F0_own - F0_parent (Z+4g
            # from n<=3: 12.6 nats), past the coefficients' cap _ASYM_BOUND x asym_sd (10.2), so the level could never be
            # learned (preproc_settle finding 2026-11-30T04:30). Departs from 'the fine-tune starts from the parent's
            # function' (2026-11-12) by that shift of the singular terms at step 0, on any data whose mean log F differs
            # from the parent's. Done here, not at load, so a reader that loads a parent without training (zero-shot,
            # rebuilds) keeps the parent's function.
            LOGGER.info(f"Fine-tuning: asym_logF0 re-centred {float(self.model.asym_logF0):.4g} (parent) -> "
                        f"{float(own):.4g} (this run): step-0 singular terms shifted "
                        f"{float(self.model.asym_logF0) - float(own):+.4g} against the parent's function")
            with torch.no_grad():
                self.model.asym_logF0.copy_(own.to(self.model.asym_logF0.device))
        self.train_lr, self.train_loss, self.val_loss = [], [], []
        self.train_grad_norm, self.train_loss_no_reg, self.train_mse = [], [], []
        self._step_log = []
        self.val_loss_no_reg, self.val_mse = [], []
        self.val_steps = []                        # the step of each validation entry (the last step is off-cadence)
        self.val_loss_no_reg_all = []              # monitor processes (experiment._monitor_names)
        self._smallest_all = float("inf")
        self.proc_val_losses        = {}   # populated by AmplitudeExperiment._validate
        self.proc_val_losses_no_reg = {}
        self.train_metrics = self._init_metrics()
        self.val_metrics   = self._init_metrics()

        smallest_val_loss, smallest_val_loss_step = 1e10, 0
        # index into the validation curves (val_loss_no_reg, val_mse, proc_val_losses...) of the validation the
        # selected checkpoint was chosen at, whatever the selection metric (no-reg loss, or HETEROSC's mu-MSE):
        # _result_extra reports the per-process values at this index, not at argmin(val_loss_no_reg)
        self._best_val_idx = None
        smallest_val_loss_no_reg = 1e10   # checkpoint selection uses this when available
        patience  = 0
        # Divergence abort: a sustained run of non-finite-grad skips means the run
        # has blown up for good. Abort cleanly (and let the result be written with
        # the bad val_loss) instead of limping to the end and then crashing on a
        # downstream CUDA index-OOB once a NaN feature feeds a gather/scatter.
        self._consec_skips     = 0
        self._diverged         = False
        self._diverge_patience = self.cfg.training.get("diverge_patience", 50)
        results   = []
        iterator  = iter(self._cycle(self.train_loader))
        avg_iter_time = 0

        if self.cfg.find_BS:
            # the gradient noise scale (_noise_measure); the old window-of-past-steps estimator was replaced: it mixed
            # gradients at 20 different weights, read them after clipping, and took abs() of each estimate
            if os.environ.get("LLOCA_PROFILE_STEP", "0") == "1":
                raise RuntimeError("find_BS and LLOCA_PROFILE_STEP together: the measurement would be timed as data")
            self._noise_log, self._noise_iter = [], None
            self._noise_brute_at = set(int(x) for x in (self.cfg.BS_finding.get("brute_at", None) or []))
            if self.cfg.BS_finding.get("update", False):
                assert int(self.cfg.BS_finding.update_every) % int(self.cfg.BS_finding.every) == 0, \
                    "BS_finding.update_every must be a multiple of BS_finding.every"

        # Log-spaced checkpoints at which to run _evals (save preds / intrinsic dim)
        oom          = math.floor(np.log10(self.cfg.training.iterations))
        mantissa     = self.cfg.training.iterations / (10 ** oom)
        iters_to_eval = set(math.floor(mantissa * 10 ** (i / 2)) for i in range(0, 2 * oom + 1))

        # validate_frac: if > 0, sets validate_every_n_steps = frac * effective_steps,
        # giving a fixed number of validation points regardless of total iterations.
        # Uses increment_steps in DyHPO mode so each fidelity level also gets ~1/frac validations.
        validate_frac = self.cfg.training.get("validate_frac", 0.0)
        if validate_frac > 0:
            inc = self.cfg.training.get("increment_steps", None)
            effective_steps = inc if inc is not None else self.cfg.training.iterations
            with open_dict(self.cfg):
                self.cfg.training.validate_every_n_steps = max(1, int(validate_frac * effective_steps))

        LOGGER.info(
            f"Starting to train for {self.cfg.training.iterations} iterations "
            f"= {self.cfg.training.iterations / len(self.train_loader):.1f} epochs "
            f"on a dataset with {len(self.train_loader)} batches | "
            f"early stopping patience {self.cfg.training.es_patience} | "
            f"validating every {self.cfg.training.validate_every_n_steps} steps"
            + (f" (validate_frac={validate_frac})" if validate_frac > 0 else "")
        )
        try:
            self._print_run_summary()
        except Exception as e:                       # a summary never stops a run
            LOGGER.warning(f"RUN_SUMMARY not printed: {e!r}")
        self.training_start_time = time.time()

        # --- optional per-iter profiling: split dataloading vs compute ---
        # LLOCA_PROFILE_STEP=1 attributes each iteration to next(iterator)
        # (collate + H2D — serial with the GPU when num_workers=0) vs _step
        # (forward/backward/opt). CUDA syncs bracket each segment so the split is
        # accurate; this perturbs absolute throughput, so use it only as a
        # diagnostic run, not for the headline avg-iter number.
        profile_step = os.environ.get("LLOCA_PROFILE_STEP", "0") == "1"
        prof_data_sum = prof_step_sum = 0.0
        prof_n = 0
        _on_cuda = self.device == torch.device("cuda")
        # LLOCA_TORCH_PROFILE="start,n": torch.profiler over steps [start, start+n), its op tables (by CPU and by CUDA
        # time, the record_function labels of _step and the diagram encoder among them) logged as TORCH_PROFILE; those
        # steps are left out of the LLOCA_PROFILE_STEP sums
        _tp = os.environ.get("LLOCA_TORCH_PROFILE", "")
        _tp_start, _tp_n = (int(x) for x in _tp.split(",")) if _tp else (-1, 0)
        _tp_prof = None

        # the EMA restarted on the weights training starts from (a fine-tune's are the parent's, loaded after the EMA
        # was built), then a fine-tune's step 0: its validation before any update, logged and in the result JSON
        if not self.warm_start:
            self._restart_ema()
        self.val_loss_step0 = None
        _ft = self.cfg.get("fine_tune", None)
        if (not self.warm_start and _ft is not None and _ft.get("pretrained_path", None) is not None
                and self.is_main_process()):
            self.val_loss_step0 = self._validate_start()
        # training.resume_seed_best (a run resumed past its time limit, scripts/job_kit_pretrain.sh KIT_RESUME): the
        # resume starts from the previous segment's best checkpoint, so its validation before any update is that
        # best's loss; it seeds the best-so-far and is saved as this segment's best, so model_run<idx>_best.pt is the
        # best over all segments (a later validation replaces it only by beating the earlier segments too)
        if self.warm_start and bool(self.cfg.training.get("resume_seed_best", False)) and self.is_main_process():
            v0 = self._validate_start()
            # the quantity the selection below compares: the mu MSE under HETEROSC's mu_mse selection, else no-reg
            if (self.cfg.training.loss == "HETEROSC" and str(self.cfg.training.get("heterosc_select", "mu_mse")) == "mu_mse"
                    and not self.cfg.training.get("heterosc_sigma_only", False)):
                v0 = getattr(self, "_start_val_mse", None)
            if v0 is not None:
                smallest_val_loss = smallest_val_loss_no_reg = v0
                if self.cfg.training.es_load_best_model:
                    self._save_model(-1, f"model_run{self.cfg.run_idx}_best.pt")
                LOGGER.info(f"resume_seed_best: best-so-far seeded with the resumed checkpoint's validation {v0:.6g}")

        # fine_tune.muon_warmup_steps (D303): the Muon groups' lr times min(1, step / N) on top of the schedule, AdamW
        # untouched; refused on an optimizer without Muon groups
        self._muon_warmup = int(_ft.get("muon_warmup_steps", 0) or 0) if _ft is not None else 0
        if self._muon_warmup > 0 and not hasattr(self.optimizer, "muon_lr_mult"):
            raise RuntimeError(f"fine_tune.muon_warmup_steps={self._muon_warmup} needs the MuonAdamW optimizer, "
                               f"not {type(self.optimizer).__name__}")
        # fine_tune.adamw_warmup_steps (D303 step 9): the same multiplier min(1, step / N) on the AdamW groups' lr (head,
        # vectors, embeddings), Muon untouched unless muon_warmup_steps is set too
        self._adamw_warmup = int(_ft.get("adamw_warmup_steps", 0) or 0) if _ft is not None else 0
        if self._adamw_warmup > 0 and not hasattr(self.optimizer, "adamw_lr_mult"):
            raise RuntimeError(f"fine_tune.adamw_warmup_steps={self._adamw_warmup} needs the MuonAdamW optimizer, "
                               f"not {type(self.optimizer).__name__}")
        if self._adamw_warmup > 0:
            LOGGER.info(f"ADAMW_WARMUP the AdamW groups' lr times min(1, step / {self._adamw_warmup}) on top of the "
                        f"schedule (the logged lr is the schedule's)")
        if self._muon_warmup > 0:
            LOGGER.info(f"MUON_WARMUP the Muon groups' lr times min(1, step / {self._muon_warmup}) on top of the "
                        f"schedule (the logged lr is the schedule's)")
        if (_ft is not None and _ft.get("load_optimizer_state", False)
                and int(_ft.get("moment_fill_steps", 0) or 0) > 0):
            raise RuntimeError("fine_tune.load_optimizer_state and fine_tune.moment_fill_steps together: the fill "
                               "would overwrite the loaded moments")
        if _ft is not None and _ft.get("load_optimizer_state", False) and not self.warm_start:
            self._load_parent_optimizer_state(_ft.get("pretrained_path"))
        n_fill = int(_ft.get("moment_fill_steps", 0) or 0) if _ft is not None else 0
        if n_fill > 0 and not self.warm_start:
            self._fill_optimizer_moments(iterator, n_fill)

        # --- evaluate at initialisation (step 0, before any gradient update) ---
        if self.is_main_process() and self.cfg.training.save_intermediate:
            self._evals(results, smallest_val_loss_step, step=0)
            if self.cfg.training.save_gradients:
                self._save_gradients(step=0)

        for step in range(self.cfg.training.iterations):
            iter_time_start = time.time()

            # --- training step ---
            self.model.train()
            if self.cfg.training.optimizer == "ScheduleFree":
                self.optimizer.train()
            if step == _tp_start:
                _acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if _on_cuda else [])
                _tp_prof = torch.profiler.profile(activities=_acts)
                _tp_prof.__enter__()
            if profile_step:
                if _on_cuda:
                    torch.cuda.synchronize()
                _t0 = time.time()
                data = next(iterator)
                if _on_cuda:
                    torch.cuda.synchronize()
                _t1 = time.time()
                self._step(data, step)
                if _on_cuda:
                    torch.cuda.synchronize()
                _t2 = time.time()
                # skip the first few steps (lazy init, cudnn autotune, worker warmup)
                if step >= 5 and _tp_prof is None:
                    prof_data_sum += _t1 - _t0
                    prof_step_sum += _t2 - _t1
                    prof_n += 1
            else:
                data = next(iterator)
                if self.cfg.find_BS:
                    if step in self._noise_brute_at:
                        self._noise_brute(step)
                    if step % int(self.cfg.BS_finding.every) == 0:
                        self._noise_log.append(self._noise_measure(data, step))
                self._step(data, step)
            if _tp_prof is not None and step == _tp_start + _tp_n - 1:
                _tp_prof.__exit__(None, None, None)
                for _key in ("cpu_time_total", "cuda_time_total"):
                    LOGGER.info(f"TORCH_PROFILE over {_tp_n} steps by {_key}\n"
                                + _tp_prof.key_averages().table(sort_by=_key, row_limit=40))
                _tp_prof = None

            # --- divergence abort ---
            # A clean exception (not a result file) so a sweep trial takes the same
            # path as a crash: run_trial imputes an on-scale worst-case penalty into
            # the surrogate. Writing val_loss directly here could be 1e10 (diverged
            # before the first validation), which would wreck the GP's scale.
            if self._diverged:
                raise RuntimeError(
                    f"Training diverged: {self._consec_skips} consecutive non-finite-"
                    f"gradient steps (patience {self._diverge_patience}) at step "
                    f"{step + 1}. Aborting before a NaN feature can feed a downstream "
                    f"gather/scatter and crash on a CUDA index-OOB."
                )

            avg_iter_time = (avg_iter_time * step + (time.time() - iter_time_start)) / (step + 1)

            # --- validation ---
            is_val_step = (step + 1) % self.cfg.training.validate_every_n_steps == 0
            is_last_step = (step + 1) == self.cfg.training.iterations

            if is_val_step or is_last_step:
                val_loss = self._validate(step)
                self._write_step_log()
                self._write_noise_log()
                # Select checkpoint on no-reg loss when available; fall back to
                # regularized loss only if no-reg was never computed.
                val_loss_no_reg_now = self.val_loss_no_reg[-1] if self.val_loss_no_reg else None
                selection_loss = val_loss_no_reg_now if val_loss_no_reg_now is not None else val_loss

                # HETEROSC: the β-NLL VALUE is not a valid selection metric whenever μ is
                # trainable. Profiling σ out at its own stationary point (σ=|r|) leaves
                #     L(r) = r^{2β} · (½ + ln r),
                # which for β>0 is minimised at r* = exp(-½ - 1/(2β)) — NOT at r=0. At β=1
                # that is r*=1/e≈0.37, i.e. a model with 37% RMS residual scores BETTER
                # (L=-0.068) than a perfect one (L→0). Selecting on it therefore saves the
                # WORSE checkpoint. The value also carries the β-dependent σ^{2β} prefactor,
                # so it is not comparable across the trials of a β sweep either (this is what
                # run_trial.py's DyHPO observes — see result["val_loss"] below).
                # Select on the β-invariant μ-MSE instead.
                # Exception: heterosc_sigma_only freezes μ, and at β=0 the plain Gaussian NLL
                # IS a proper scoring rule for σ — there the NLL is exactly the right metric
                # (and μ-MSE is constant, so it could not select anything).
                # training.heterosc_select: "nll" (the plain Gaussian NLL of losses.heteroscedastic_loss, a proper
                # scoring rule at heterosc_beta=0: the original selection) or "mu_mse" (the override above)
                if (self.cfg.training.loss == "HETEROSC"
                        and str(self.cfg.training.get("heterosc_select", "mu_mse")) == "mu_mse"
                        and not self.cfg.training.get("heterosc_sigma_only", False)
                        and self.val_mse):
                    selection_loss = self.val_mse[-1]

                improved = selection_loss < smallest_val_loss

                # monitor processes (experiment._monitor_names): the best checkpoint on every process too
                all_curve = getattr(self, "val_loss_no_reg_all", None)
                if all_curve and len(all_curve) == len(self.val_loss_no_reg) and \
                        all_curve[-1] < getattr(self, "_smallest_all", float("inf")):
                    self._smallest_all, self._smallest_all_step = all_curve[-1], step
                    if self.cfg.training.es_load_best_model:
                        self._save_model(step, f"model_run{self.cfg.run_idx}_best_all.pt")

                if improved:
                    smallest_val_loss        = selection_loss
                    smallest_val_loss_step   = step
                    # every curve gets one entry per validate_every step, so they share this index (the
                    # selection above read their [-1])
                    self._best_val_idx = len(self.val_loss) - 1 if self.val_loss else None
                    smallest_val_loss_no_reg = selection_loss
                    patience = 0
                    if self.cfg.training.es_load_best_model:
                        self._save_model(step, f"model_run{self.cfg.run_idx}_best.pt")
                else:
                    patience += self.cfg.training.validate_every_n_steps
                    if patience > self.cfg.training.es_patience:
                        LOGGER.info(f"Early stopping at iteration {step + 1} = epoch {(step + 1) / len(self.train_loader):.1f}")
                        break

                if self._reached_stop(val_loss_no_reg_now):
                    LOGGER.info(f"STOP_AT_VAL_LOSS: val_loss_no_reg {val_loss_no_reg_now:.4g} <= "
                                f"{self.cfg.training.stop_at_val_loss} at iteration {step + 1}")
                    break

                if self.cfg.training.scheduler == "ReduceLROnPlateau":
                    self.scheduler.step(selection_loss)

                # --- _evals immediately after validation, always on val steps ---
                # This ensures _evals always reflects the current best model
                # (smallest_val_loss_step is up-to-date), not a stale snapshot.
                if self.is_main_process() and self.cfg.training.save_intermediate:
                    self._evals(results, smallest_val_loss_step, step)
                    if self.cfg.training.save_gradients and (step + 1) in iters_to_eval:
                        self._save_gradients(step)
                    if self.cfg.training.save_weights and (step + 1) in iters_to_eval:
                        self._save_weights(step)

            # --- the model at fixed steps (training.save_model_at_steps; plan warm_start D289) ---
            self._save_at_step(step)

            # --- progress logging ---
            dt = time.time() - self.training_start_time
            log_steps = {0, 999} | set(round(x) for x in np.linspace(0, self.cfg.training.iterations - 1, num=10))
            if step in log_steps:
                dt_est = dt * self.cfg.training.iterations / (step + 1)
                vram_str = ""
                if self.device == torch.device("cuda"):
                    alloc_mb = torch.cuda.memory_allocated() / 1024**2
                    peak_mb  = torch.cuda.max_memory_allocated() / 1024**2
                    vram_str = f" | VRAM alloc: {alloc_mb:.0f} MB, peak: {peak_mb:.0f} MB"
                prof_str = ""
                if profile_step and prof_n > 0:
                    d_ms = prof_data_sum / prof_n * 1000
                    s_ms = prof_step_sum / prof_n * 1000
                    tot  = d_ms + s_ms
                    prof_str = (
                        f" | PROFILE n={prof_n}: data {d_ms:.1f}ms ({100*d_ms/tot:.0f}%), "
                        f"step {s_ms:.1f}ms ({100*s_ms/tot:.0f}%)"
                    )
                LOGGER.info(
                    f"Finished iteration {step + 1} after {dt:.2f}s | "
                    f"estimate: {dt_est/60:.2f}min = {dt_est/3600:.2f}h"
                    + vram_str + prof_str
                )

        # --- end of training ---
        dt = time.time() - self.training_start_time
        if profile_step and prof_n > 0:
            d_ms = prof_data_sum / prof_n * 1000
            s_ms = prof_step_sum / prof_n * 1000
            tot  = d_ms + s_ms
            LOGGER.info(
                f"PROFILE summary over {prof_n} iters: "
                f"dataloading {d_ms:.1f}ms/iter ({100*d_ms/tot:.0f}%), "
                f"compute(_step) {s_ms:.1f}ms/iter ({100*s_ms/tot:.0f}%), "
                f"total {tot:.1f}ms/iter"
            )
        LOGGER.info(
            f"Finished training: {step + 1} iterations = {(step + 1) / len(self.train_loader):.1f} epochs "
            f"in {dt/60:.2f}min (avg {avg_iter_time:.4f}s/iter)"
        )
        # Pre-clip grad-norm distribution + how often clip_grad_norm actually BINDS.
        # clip_grad_norm_ is a GLOBAL norm over all params, so a loss with extra heads
        # (HETEROSC's sigma) can inflate it and shrink the *whole* update, mu included.
        if self.train_grad_norm:
            g = np.asarray(self.train_grad_norm, dtype=np.float64)
            g = g[np.isfinite(g)]
            if g.size:
                clip = self.cfg.training.clip_grad_norm
                LOGGER.info(
                    f"Grad-norm (pre-clip): median={np.median(g):.3g} p90={np.percentile(g, 90):.3g} "
                    f"max={g.max():.3g} | clip={clip} bound {100.0 * (g > clip).mean():.1f}% of steps"
                )
        if self.cfg.use_mlflow:
            log_mlflow("iterations", step + 1)
            log_mlflow("epochs",     (step + 1) / len(self.train_loader))
            log_mlflow("traintime",  dt / 3600)

        # Load best model at end of training
        if self.cfg.training.es_load_best_model:
            self._load_previous_best_model()

        # Write best val loss for external HPO tools (e.g. Optuna sweep).
        # Reports the no-regularization loss so the surrogate isn't biased by the
        # regularization strength (which is itself a tuned hyperparameter).
        # Falls back to the regularized loss if no-reg tracking wasn't enabled.
        result_path = self._result_path()
        if result_path:
            import json
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
            # This is what DyHPO observes (sweep/run_trial.py: observe_loss = val_loss).
            # It is the quantity used for checkpoint selection above: for HETEROSC the
            # β-invariant μ-MSE under heterosc_select=mu_mse, the validation NLL (signed,
            # arithmetic mean over processes) under heterosc_select=nll. Never sweep
            # heterosc_beta on the NLL: it is monotone in β, a pure argmin-β.
            best_loss = smallest_val_loss_no_reg if smallest_val_loss_no_reg < 1e10 else smallest_val_loss
            result = {"val_loss": float(best_loss), "traintime_hours": dt / 3600.0,
                      "best_step": int(smallest_val_loss_step) + 1,
                      "validate_every": int(self.cfg.training.validate_every_n_steps),
                      "val_curve": [float(x) for x in self.val_loss_no_reg],
                      "val_steps": [int(x) for x in self.val_steps]}
            if getattr(self, "moment_fill", None) is not None:
                result["moment_fill"] = dict(self.moment_fill)
            if getattr(self, "val_loss_step0", None) is not None:
                # a fine-tune's validation before any update (the parent's weights): not a checkpoint candidate
                result["val_loss_step0"] = float(self.val_loss_step0)
            # the curves on equal footing (training.track_train_eval), and the val mu-MSE for HETEROSC
            for k in ("train_eval_loss_no_reg", "train_eval_mse", "val_mse"):
                if getattr(self, k, None):
                    result[k + "_curve"] = [float(x) for x in getattr(self, k)]
            result.update(self._result_extra())
            with open(result_path, "w") as _f:
                json.dump(result, _f)

    def _restart_ema(self):
        """The EMA shadow reset to the current weights, its update count to zero (torch_ema's shadow is a copy taken when
        it is built). init_model builds the EMA on the fresh initialisation and a fine-tune then loads the parent's
        weights (and LoRA, a linear-probe head) into the model; without this reset every validation, scored on the EMA
        average, blended the random initialisation in: 2/11 of it after the first update (torch_ema's warm-up decay
        (1 + n)/(10 + n)), 1/22 after the second, about 1e-4 after ten. A run that does not touch its weights after
        init_model is unchanged (the shadow is rebuilt from the same weights)."""
        if self.ema is None:
            return
        self.ema = ExponentialMovingAverage(self.model.parameters(), decay=self.cfg.training.ema_decay)
        self.ema.to(self.device)

    # the curves a validation appends to, restored by _validate_start
    _START_CURVES = ("val_loss", "val_loss_no_reg", "val_mse", "val_loss_no_reg_all", "val_steps",
                     "train_eval_loss_no_reg", "train_eval_mse", "val_total")
    _START_PER_PROCESS = ("proc_val_losses", "proc_val_losses_no_reg")

    def _validate_start(self):
        """The validation loss before any update (step 0): the same _validate as every later step, logged as
        "Val loss: ... | step 0", then taken back out of the curves, so it is never a checkpoint candidate and the
        curves' indices are unchanged. Returns val_loss_no_reg (the regularized loss when no-reg is not tracked), or
        None with a process-balanced sampler (its validation also moves the sampler's weights)."""
        if getattr(self, "train_sampler", None) is not None:
            LOGGER.info("Step-0 validation skipped: the process-balanced sampler updates its weights on a validation")
            return None
        lens = {k: len(getattr(self, k)) for k in self._START_CURVES if isinstance(getattr(self, k, None), list)}
        per = {k: {n: len(v) for n, v in getattr(self, k, {}).items()} for k in self._START_PER_PROCESS}
        n_nr, n_v = len(self.val_loss_no_reg), len(self.val_loss)
        n_mse = len(getattr(self, "val_mse", None) or [])
        self._validate(-1)
        vm = getattr(self, "val_mse", None) or []
        self._start_val_mse = vm[-1] if len(vm) > n_mse else None     # the mu MSE of the same validation
        v0 = (self.val_loss_no_reg[-1] if len(self.val_loss_no_reg) > n_nr
              else self.val_loss[-1] if len(self.val_loss) > n_v else None)
        for k in self._START_CURVES:
            cur = getattr(self, k, None)
            if not isinstance(cur, list):
                continue
            if k in lens:
                del cur[lens[k]:]
            else:
                delattr(self, k)
        for k in self._START_PER_PROCESS:
            d = getattr(self, k, None) or {}
            for n in list(d):
                if n in per[k]:
                    del d[n][per[k][n]:]
                else:
                    del d[n]
        if v0 is not None:
            LOGGER.info(f"Fine-tuning: validation before any update (step 0) {float(v0):.6e}")
        return None if v0 is None else float(v0)

    def _result_extra(self) -> dict:
        """Subclasses can override to add extra fields to the result JSON."""
        return {}

    @staticmethod
    def _cycle(iterable):
        while True:
            for x in iterable:
                yield x
        
    def _evals(self, results, smallest_val_loss_step, step):
        if not self.is_main_process():
            return
        LOGGER.info(
            f"### Evaluating model (best from iteration {smallest_val_loss_step + 1}) "
            f"at iteration {step + 1} ###"
        )
        self._save_model(step, f"model_run{self.cfg.run_idx}_current.pt")

        if self.cfg.training.load_best_previous:
            try:
                self._load_previous_best_model()
            except FileNotFoundError:
                self._load_previous_current_model()

        self.evaluate()

        if self.cfg.training.get_ID:
            id_time = time.time()
            ID_mean, ID_std = get_intrinsic_dim(
                model=self.model,
                input_dataloader=self.test_loader,
                nsamples=min(1e3, self.cfg.data.subsample * self.cfg.training.train_test_val[1]),
                bs=self.cfg.training.batchsize,
                divs=2,
                res=3,
                call_model_fn=self.call_model_fn,
            )
            LOGGER.info(f"Intrinsic Dimension estimation took {time.time() - id_time:.2f}s")
        else:
            ID_mean = ID_std = None

        for dataset, dataset_results in self.results.items():
            for split, split_results in dataset_results.items():
                for processing_type, metrics in split_results.items():
                    if self.cfg.training.save_preds_intermediate or (step + 1) == self.cfg.training.iterations:
                        self._save_preds_intermediate(step + 1, dataset, split, processing_type, metrics)
                    results.append({
                        "run_id":          self.cfg.run_idx,
                        "samplesize":      int(self.cfg.data.subsample),
                        "dataset":         dataset,
                        "split":           split,
                        "processing_type": processing_type,
                        "mse":             metrics.get("mse"),
                        "l1":              metrics.get("l1"),
                        "l1_rel":          metrics.get("l1_rel"),
                        "iter":            step + 1,
                        "iter_evaluated":  smallest_val_loss_step + 1,
                        "ID":              [ID_mean, ID_std] if self.cfg.training.get_ID else None,
                        "time":            time.time() - self.training_start_time,
                    })

        # Restore the current (non-best) weights so training can continue
        self._load_previous_current_model()

        pkl_path = os.path.join(self.cfg.run_dir, "results_intermediate.pkl")
        LOGGER.info(f"Saving results to {pkl_path}")
        with open(pkl_path, "wb") as f:
            pickle.dump(results, f)


    def _save_gradients(self, step):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Plotting gradients to {plot_path}/gradients_{step+1}.pdf")
        plot_gradients(file=plot_path,model=self.model, iteration=step+1)

    def _save_weights(self, step):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Plotting weights to {plot_path}/weights_{step+1}.pdf")
        plot_weights(file=plot_path,model=self.model, iteration=step+1)

    def _save_preds_intermediate(self, step, dataset, split, processing_type, metrics):
        os.makedirs(os.path.join(self.cfg.run_dir, "preds"), exist_ok=True)
        pred_path = os.path.join(self.cfg.run_dir, f"preds/{step}_{dataset}_{split}_{processing_type}_pred.npy")
        np.save(pred_path, metrics["prediction"])
        if self.cfg.training.loss == "HETEROSC" and processing_type == "preprocessed":
            sigma_path = os.path.join(self.cfg.run_dir, f"preds/{step}_{dataset}_{split}_{processing_type}_sigmas.npy")
            np.save(sigma_path, metrics["sigmas"])
            pull_path = os.path.join(self.cfg.run_dir, f"preds/{step}_{dataset}_{split}_{processing_type}_pull.npy")
            np.save(pull_path, metrics["pull"])

    def _is_mup_model(self):
        return self.cfg.model.net._target_ in (
            "models.mup_mlp.MuMLP",
            "models.lloca.LLOCAMuPTransformer",
            "models.lgatr_slim_mup.MuPLGATrSlim",
            "models.lgatr_mup.MuPLGATr",
        )

    def _load_pretrained_weights(self, pretrained_path: str, reset_output_head: bool = False):
        """Load model weights from an external pretrained checkpoint.

        Unlike warm-start (which resumes the same run), this loads only model
        weights — optimizer and scheduler state are always started fresh.
        """
        try:
            ck = _torch_load(pretrained_path, map_location=self.device, weights_only=False)
            LOGGER.info(f"Fine-tuning: loading pretrained weights from {pretrained_path}")
            _check_slim_layout(self.cfg, pretrained_path)
            # the parent's weights as its validation scored them (its reported loss): with EMA on, the EMA average
            # (D63; docs/results.tex sec:ema-ckpt)
            _ft0 = (self.cfg.get("fine_tune", None) if hasattr(self.cfg, "get")
                    else getattr(self.cfg, "fine_tune", None))
            if _ft0 is not None and str(_ft0.get("start_weights", "scored")) == "live":
                # fine_tune.start_weights=live (plan warm_start step 14): the checkpoint's live training weights, the
                # ones its saved optimizer state belongs to, so a branch with fine_tune.load_optimizer_state continues
                # the parent's run itself; an EMA checkpoint without them is refused (with EMA off "model" is live)
                if "model_live" not in ck and (ck.get("model_is_ema") or ck.get("ema")):
                    raise RuntimeError(f"fine_tune.start_weights=live: {pretrained_path} holds no model_live")
                state_dict, source = _ckpt_live_state(ck), "model_live"
                LOGGER.info("Fine-tuning: the parent's live weights (fine_tune.start_weights=live; "
                            f"{'model_live' if 'model_live' in ck else 'model, EMA off'})")
            else:
                state_dict, source = _ckpt_scored_state(ck, [n for n, _ in self.model.named_parameters()])
            if source == "shadow":
                LOGGER.info("Fine-tuning: the parent's EMA weights (its EMA shadow over its live weights)")
            elif source == "ema":
                LOGGER.info("Fine-tuning: the parent's EMA weights")
            elif source == "live":
                raise RuntimeError(f"Fine-tuning: the EMA shadow of {pretrained_path} does not map onto its parameter "
                                   "entries (count or shapes differ), so its EMA weights cannot be rebuilt; refusing "
                                   "to start from its live weights (D63)")
            state_dict = _merge_lora_state(state_dict, pretrained_path)
            ft = (self.cfg.get("fine_tune", None) if hasattr(self.cfg, "get")
                  else getattr(self.cfg, "fine_tune", None))   # a test's SimpleNamespace config has no .get
            grow_heads = None
            if ft is not None and bool(ft.get("grow_width", False)):
                pcfg_f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(pretrained_path))), "config.yaml")
                grow_heads = (int(OmegaConf.load(pcfg_f).model.net.num_heads), int(self.cfg.model.net.num_heads))
                if grow_heads[0] == grow_heads[1]:
                    # a grown run's own model read back at its width (its sigma stage, an eval or zero-shot read that
                    # inherits the run's config): nothing to grow, loaded as is (plan warm_start step 4,
                    # FA-ccin2p3-1b390f47 and ea48ea8c failed here, 16 -> 16 heads)
                    LOGGER.info(f"Fine-tuning: grow_width set but the checkpoint is already at {grow_heads[1]} heads: "
                                "loaded without growth")
                    grow_heads = None
            if grow_heads is not None:
                # a parent of half this run's width (num_heads): its function carried into the wider model by
                # duplicating units and halving their consumers' fan-in (models/grow_width.py, plan warm_start D285)
                from models.grow_width import grow_state
                p_heads, c_heads = grow_heads
                if c_heads != 2 * p_heads:
                    raise ValueError(f"fine_tune.grow_width: parent num_heads {p_heads}, this run {c_heads}: only a doubling")
                state_dict, grown = grow_state(state_dict, self.model, p_heads, noise=float(ft.get("grow_noise", 1e-3)),
                                               seed=int(self.cfg.get("seed", 0)))
                LOGGER.info(f"Fine-tuning: grew the parent's width {p_heads} -> {c_heads} heads ({len(grown)} tensors, "
                            f"noise {float(ft.get('grow_noise', 1e-3))})")
            if hasattr(self.model, "asym_logF0"):   # this run's own centre, applied when it trains (train())
                self._asym_logF0_own = self.model.asym_logF0.detach().clone()
            if reset_output_head:
                # Drop any parameter whose shape differs from the current model (e.g. the
                # readout when switching MSE 1-ch -> HETEROSC 2-ch): load the body strictly
                # via non-strict + an explicit shape filter, then (re)init the head below.
                own = self.model.state_dict()
                filtered = {k: v for k, v in state_dict.items()
                            if k in own and own[k].shape == v.shape}
                dropped = [k for k in state_dict if k not in filtered]
                self.model.load_state_dict(filtered, strict=False)
                if dropped:
                    LOGGER.info(f"Fine-tuning: skipped {len(dropped)} shape-mismatched "
                                f"pretrained tensors (e.g. {dropped[:2]}).")
            else:
                # a HETEROSC child: the readout rows are mapped by role (mu, sign, sigma). A parent not trained with
                # HETEROSC has rows [mu] (MSE) or [mu, sign] (sign_head); a HETEROSC parent [mu, sigma], or [mu, sign,
                # sigma] with the sign head (models/lloca.py sign_channel). The child's rows are [mu, sigma] or [mu,
                # sign, sigma]; a role the parent lacks starts at zero weights (sigma = softplus(0), a fresh model's;
                # sign logit 0), as analysis/divergences/grow_sigma_head.py does offline (the D47 het retrains of
                # fine-tune cells); a parent's sign row the child has no place for is dropped.
                if str(self.cfg.training.get("loss")) == "HETEROSC":
                    pcfg_f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(pretrained_path))), "config.yaml")
                    pcfg = OmegaConf.load(pcfg_f) if os.path.exists(pcfg_f) else None
                    ploss = str(pcfg.training.get("loss")) if pcfg is not None else None
                    p_sign = bool(pcfg.training.get("sign_head", False)) if pcfg is not None else False
                    own_roles = (["mu", "sign", "sigma"] if bool(self.cfg.model.net.get("sign_channel", False))
                                 else ["mu", "sigma"])
                    own = self.model.state_dict()
                    for k in [k for k in state_dict if _is_readout_key(k, "weight") or _is_readout_key(k, "bias")]:
                        v = state_dict[k]
                        if k not in own or v.shape[1:] != own[k].shape[1:]:
                            continue
                        if ploss == "HETEROSC":
                            p_roles = ["mu", "sign", "sigma"] if v.shape[0] == 3 else ["mu", "sigma"]
                        else:
                            p_roles = ["mu", "sign"][:v.shape[0]] if v.shape[0] in (1, 2) else None
                        if p_roles is None or len(p_roles) != v.shape[0] or own[k].shape[0] != len(own_roles):
                            continue
                        if p_roles == own_roles:
                            continue
                        rows = [v[p_roles.index(r)] if r in p_roles else torch.zeros_like(v[0]) for r in own_roles]
                        state_dict[k] = torch.stack(rows, 0)
                        LOGGER.info(f"Fine-tuning: {k} from a {ploss} parent{' with a sign head' if p_sign else ''} "
                                    f"(rows {p_roles}) into rows {own_roles}: rows by role, missing ones zeroed")
                if ft is not None and str(ft.get("target_stats", "parent")) == "own" and ft.get("map_head", True):
                    self._map_head_to_own_stats(state_dict, pretrained_path)
                if ft is not None and bool(ft.get("reset_sigma_head", False)):
                    # plan finetune_mechanism: the parent's sigma rows replaced by this model's fresh init (scratch's
                    # sigma at the same seed); trunk and mu row stay the parent's
                    if str(self.cfg.training.get("loss")) != "HETEROSC":
                        raise RuntimeError("fine_tune.reset_sigma_head needs training.loss=HETEROSC (no sigma row)")
                    n_sig, fresh = int(self.cfg.model.net.out_channels), self.model.state_dict()
                    keys = [k for k in state_dict if _is_readout_key(k, "weight") or _is_readout_key(k, "bias")]
                    if not keys:
                        raise RuntimeError("fine_tune.reset_sigma_head: the checkpoint has no linear_out")
                    for k in keys:
                        state_dict[k] = state_dict[k].clone()
                        state_dict[k][-n_sig:] = fresh[k][-n_sig:]
                    LOGGER.info(f"Fine-tuning: sigma rows of linear_out reset to the fresh init (last {n_sig} rows)")
                self.model.load_state_dict(state_dict)
        except FileNotFoundError:
            raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrained_path}")

        ft_sp = (self.cfg.get("fine_tune", None) if hasattr(self.cfg, "get") else getattr(self.cfg, "fine_tune", None))
        sp = ft_sp.get("shrink_perturb", None) if ft_sp is not None else None
        if sp is not None:
            self._shrink_perturb(float(sp[0]), float(sp[1]))

        if reset_output_head:
            head = _readout(self.model)
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
            LOGGER.info("Fine-tuning: reset output head (linear_out) to zeros.")

        # No μP bookkeeping needed: base shapes were set when the backbone was
        # constructed and load_state_dict preserves the per-parameter infshapes.

    def _map_head_to_own_stats(self, state_dict, pretrained_path):
        """Under fine_tune.target_stats=own the parent's head predicts z_p = (y - m_p)/s_p while this run reads its
        output as z_o = (y - m_o)/s_o. The readout is rewritten so the loaded model predicts the parent's y (cec3610c,
        2026-11-12: the fine-tune starts from the parent's function; except the asym_logF0 re-centring of an emission
        regular target when it trains, train()): mu row w, b -> a w, a b + c with a = s_p/s_o,
        c = (m_p - m_o)/s_o (exact: the per-particle mean pooling and the muP readout, which scales only its input,
        commute with it); a HETEROSC parent's sigma row bias += ln a, so sigma -> a sigma where softplus ~ exp."""
        pdir = os.path.dirname(os.path.dirname(os.path.abspath(pretrained_path)))
        with open(os.path.join(pdir, "data_stats.json")) as f:
            pst = json.load(f)
        data = self.cfg.get("data") or {}
        diff = [k for k in ("target_over_born", "target_loop_factor", "target_physics_factor", "target_propagators")
                if bool(pst.get(k, False)) != bool(data.get(k, False))]
        if diff:   # the parent predicts another quantity (e.g. tree ln|M|^2 for a V/B run): no function to preserve
            LOGGER.info(f"Fine-tuning: head NOT mapped (target_stats=own): the parent's target differs in {diff}; "
                        f"its readout is loaded unchanged")
            return
        pm, psd = np.unique(np.round(pst["prepd_mean"], 12)), np.unique(np.round(pst["prepd_std"], 12))
        if (pst.get("affine_multiplicity") or pst.get("level_file")) and getattr(self, "_amp_npart", None):
            # a multiplicity-affine (or level-file) parent has one mean per particle count: its function for this
            # run's process is the one at that process's own mean (mu_N = a + b N, or its level)
            from multiplicity_extrap import parent_target_standardization
            nm = list(self._amp_npart)
            m, sd, _ = parent_target_standardization(pst, [self._amp_npart[k] for k in nm], names=nm)
            pm, psd = np.unique(np.round(m, 12)), np.unique(np.round(sd, 12))
        if len(pm) > 1 or len(psd) > 1:
            # a per-dataset parent (data.preprocess_per_dataset over several processes) has one standardization per
            # process and none for a process it never saw: no single parent function to preserve (FA-ccin2p3-c28bf040)
            LOGGER.info(f"Fine-tuning: head NOT mapped (target_stats=own): the parent has {len(pm)} per-process target "
                        f"standardizations; its readout is loaded unchanged")
            return
        om, osd = (np.unique(np.round(np.ravel(np.asarray(x, dtype=float)), 12)) for x in (self.prepd_mean, self.prepd_std))
        assert len(pm) == len(psd) == len(om) == len(osd) == 1, (
            f"target_stats=own head map needs one target standardization on each side: parent {pm}, {psd}; run {om}, {osd}")
        a, c = float(psd[0]) / float(osd[0]), (float(pm[0]) - float(om[0])) / float(osd[0])
        if a == 1.0 and c == 0.0:   # the same stats (a run rebuilt on its own checkpoint): nothing to map
            return
        kw = [k for k in state_dict if _is_readout_key(k, "weight") and "sign" not in k]
        kb = [k for k in state_dict if _is_readout_key(k, "bias") and "sign" not in k]
        assert len(kw) == len(kb) == 1, f"target_stats=own head map: readout tensors {kw} {kb}"
        W, b = state_dict[kw[0]].clone(), state_dict[kb[0]].clone()
        if getattr(self.model, "input_asym_factor", False):
            # mu = (logsumexp + shift)/std (wrappers._asym_mu): the readouts keep the parent's unit (its asym_sd) and
            # only the output is mapped, exactly: shift += m_p - m_o, std = s_o (mapping row 0 instead scaled the
            # logsumexp's slope by s_o/s_p: kit_benchmark step 34)
            (ks,) = [k for k in state_dict if k.endswith("asym_sd")]
            ko = ks[:-len("asym_sd")] + "asym_out"
            sh, ps = state_dict.get(ko, torch.tensor([0.0, float("nan")], dtype=torch.float64)).tolist()
            ps = float(state_dict[ks]) if math.isnan(ps) else ps
            assert abs(ps / float(psd[0]) - 1) < 1e-6, f"parent's asym output std {ps} != its target std {psd[0]}"
            state_dict[ko] = torch.tensor([sh + float(pm[0]) - float(om[0]), float(osd[0])], dtype=torch.float64)
        else:
            W[0], b[0] = a * W[0], a * b[0] + c   # row 0 is mu in every role layout (mu[, sign][, sigma])
        pcfg_f = os.path.join(pdir, "config.yaml")
        p_het = os.path.exists(pcfg_f) and str(OmegaConf.load(pcfg_f).training.get("loss")) == "HETEROSC"
        het = str(self.cfg.training.get("loss")) == "HETEROSC" and p_het and W.shape[0] > 1
        if het:
            b[-1] = b[-1] + math.log(a)   # shortcut: sigma scales by exactly a only where softplus ~ exp (sigma << 1)
        state_dict[kw[0]], state_dict[kb[0]] = W, b
        what = (f"asym output shift {float(state_dict[ko][0]):+.4g} std {osd[0]:.4g}"
                if getattr(self.model, "input_asym_factor", False) else f"mu row x{a:.4g}, bias {c:+.4g}")
        LOGGER.info(f"Fine-tuning: head mapped to this run's target stats (target_stats=own): {what}"
                    + (f", sigma bias {math.log(a):+.4g}" if het else ""))

    def _shrink_perturb(self, lam: float, gamma: float):
        """fine_tune.shrink_perturb (plan warm_start step 14): every parameter p <- lam * p + gamma * p0, p0 the same
        parameter of a fresh model built from this run's config at seed + 1 (its muP init; not the parent's own init,
        which a run at the parent's seed would redraw). Buffers are left as loaded (Ash & Adams 2020; Zaidi et al.
        2022, whose lam 0.4, gamma 0.1 is the setting near Ash & Adams' best)."""
        seed = int(self.cfg.get("seed", 0)) + 1
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):   # CPU and every CUDA stream restored
            torch.manual_seed(seed)
            fresh = instantiate(self.cfg.model)
            self._post_instantiate_model(fresh)
            if self._is_mup_model():
                mup_finalize(fresh)
        fresh_params = dict(fresh.named_parameters())
        n = 0
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                q = fresh_params.get(name)
                if q is None or q.shape != p.shape:
                    raise RuntimeError(f"fine_tune.shrink_perturb: no fresh parameter {name} of shape {tuple(p.shape)}")
                p.mul_(lam).add_(q.to(device=p.device, dtype=p.dtype), alpha=gamma)
                n += 1
        del fresh   # the EMA is rebuilt on these weights before training (_restart_ema)
        LOGGER.info(f"SHRINK_PERTURB lambda={lam} gamma={gamma} fresh_seed={seed} params={n}")

    def _init_ewc(self):
        self.ewc = None

    def _load_model_weights(self, model_path):
        try:
            ck = _torch_load(model_path, map_location=self.device, weights_only=False)
            LOGGER.info(f"Loading model from {model_path}")
            # the live weights and, with EMA on, the checkpoint's own EMA state: a later
            # ema.average_parameters() (validation, evaluate) then scores this checkpoint's EMA weights, and
            # reloading the current checkpoint restores training exactly (D63; docs/results.tex sec:ema-ckpt)
            self.model.load_state_dict(_ckpt_live_state(ck))
            if self.ema is not None and ck.get("ema") is not None:
                self.ema.load_state_dict(ck["ema"])
        except FileNotFoundError:
            LOGGER.warning(f"Cannot load model from {model_path}")
        # base shapes are intrinsic to the constructed backbone; load_state_dict
        # preserves infshapes, so no set_base_shapes call is needed here.

    def _load_previous_model(self, step):
        self._load_model_weights(os.path.join(
            self.cfg.run_dir, "models", f"model_run{self.cfg.run_idx}_it{step}.pt"
        ))

    def _load_previous_best_model(self):
        self._load_model_weights(os.path.join(
            self.cfg.run_dir, "models", f"model_run{self.cfg.run_idx}_best.pt"
        ))

    def _load_previous_current_model(self):
        self._load_model_weights(os.path.join(
            self.cfg.run_dir, "models", f"model_run{self.cfg.run_idx}_current.pt"
        ))
            
    def _write_step_log(self):
        """<run_dir>/train_steps.npz: the per-step record (_step), columns step, grad_norm (pre-clip), loss, lr."""
        if not self._step_log or not self.cfg.get("run_dir") or not self.cfg.save:   # save=false makes no run_dir
            return
        a = np.asarray(self._step_log, dtype=np.float64)
        tmp = os.path.join(str(self.cfg.run_dir), "train_steps.tmp.npz")
        np.savez(tmp, step=a[:, 0].astype(np.int64), grad_norm=a[:, 1], loss=a[:, 2], lr=a[:, 3])
        os.replace(tmp, os.path.join(str(self.cfg.run_dir), "train_steps.npz"))

    def _noise_sets(self):
        """The parameter sets the noise scale is read on: Muon's and AdamW's under MuonAdamW (their sum is the whole
        gradient), else one set of every trainable parameter."""
        groups = self.optimizer.param_groups
        if any(g.get("use_muon", False) for g in groups):
            return {"muon": [p for g in groups if g.get("use_muon") for p in g["params"]],
                    "adamw": [p for g in groups if not g.get("use_muon") for p in g["params"]]}
        return {"all": [p for p in self.model.parameters() if p.requires_grad]}

    def _noise_grads(self, losses, sets, gram=False, per_param=None):
        """Backward each loss of `losses` (one at a time, at the current weights) and return, per parameter set, the
        mean squared norm of the gradients and the squared norm of their mean, as floats; with gram=True also their
        Gram matrix g_i.g_j (the gradients kept until the end), from which any subset's terms follow (a jackknife).
        per_param: a list that receives each loss's gradients, one tensor per parameter of `sets` (_noise_update)."""
        sums, sq, keep, k = {n: None for n in sets}, {n: 0.0 for n in sets}, {n: [] for n in sets}, 0
        for loss in losses:
            self.optimizer.zero_grad()
            loss.backward()
            k += 1
            if per_param is not None:
                per_param.append([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().clone()
                                  for ps in sets.values() for p in ps])
            for n, ps in sets.items():
                g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in ps])
                sq[n] = sq[n] + g.double().square().sum()
                sums[n] = g.double() if sums[n] is None else sums[n] + g.double()
                if gram:
                    keep[n].append(g.detach().clone())
        self.optimizer.zero_grad()
        out = {n: ((sq[n] / k).item(), (sums[n] / k).square().sum().item()) for n in sets}
        if gram:
            return k, out, {n: (lambda G: (G @ G.T).tolist())(torch.stack(keep[n]).double()) for n in sets}
        return k, out

    def _noise_measure(self, data, step):
        """One gradient-noise measurement (McCandlish et al. 2018, App. A, with micro-batches in place of GPUs): the
        step's batch cut into chunks of b events, each chunk's gradient that of the batch's own loss restricted to its
        events (the experiment's _noise_chunk_losses), so the chunks' mean is the batch gradient at the weights the
        step updates, before clipping. Raw terms only: tr Sigma and |G|^2 follow from noise_scale_terms with
        b_small = b, b_big = k b, averaged over measurements offline."""
        k = int(self.cfg.BS_finding.chunks)
        n = int(data[1].shape[0])
        bs = self.cfg.BS_finding
        upd = [] if bs.get("update", False) and step % int(bs.get("update_every", 50)) == 0 else None
        sets = self._noise_sets()
        pc = self._precond_state(sets) if bs.get("precond", False) else None
        per = upd if upd is not None else ([] if pc is not None else None)
        kk, terms = self._noise_grads(self._noise_chunk_losses(data, k), sets, per_param=per)
        rec = {"kind": "chunk", "step": int(step), "b_small": n / kk, "b_big": float(n), "k": kk,
               **{f"{s}_{t}": v for s, (g2s, g2b) in terms.items() for t, v in (("g2_small", g2s), ("g2_big", g2b))}}
        if pc is not None:
            rec.update(self._precond_terms(per, sets, pc))
        if upd is not None:
            chunk_losses = lambda: self._noise_dl_losses(data, k, seed=int(step))
            base = chunk_losses()
            rec.update(self._noise_update(upd, sets, n / kk, dl=(base, chunk_losses),
                                          scales=tuple(float(s) for s in bs.get("update_scales", [1.0]))))
            if pc is not None:   # the curvature along P g (P_) and along g at the same first-order step (E_)
                h = float(bs.get("curv_h", 0.1))
                mean = [sum(gs[i] for gs in upd) / len(upd) for i in range(len(upd[0]))]
                # the step's clip factor on the batch gradient (one constant for every b): d = P (c g_b), the size
                # of the linear momentum-0 update of the step the run takes
                mx = self.cfg.training.get("clip_grad_norm", None)
                gn = float(torch.stack([g.double().square().sum() for g in mean]).sum().sqrt())
                c = min(1.0, float(mx) / (gn + 1e-6)) if mx is not None else 1.0
                pmap = lambda g, s: self._precond_map([c * x for x in g], s, pc)
                pm = pmap(mean, sets)
                alpha = (sum(float((a.double() * b).sum()) for a, b in zip(mean, pm))
                         / sum(float(a.double().square().sum()) for a in mean))
                rec["E_alpha"], rec["clip_factor"] = alpha, c
                # the quadratic check (every 4th read, the 2nd of each 4 so a 40-step smoke holds one): the pair also
                # at h/2, Q(h/2) against Q(h)
                hs = (h, -h, h / 2, -h / 2) if (step // int(bs.get("update_every", 50))) % 4 == 2 else (h, -h)
                for pre, umap in (("P_", pmap), ("E_", lambda g, s: [alpha * x.double() for x in g])):
                    rec.update(self._noise_update(upd, sets, n / kk, dl=(base, chunk_losses), scales=hs,
                                                  umap=umap, prefix=pre))
        if step % 100 == 0:
            S = sum(noise_scale_terms(rec[f"{s}_g2_small"], rec[f"{s}_g2_big"], n / kk, n)[0] for s in terms)
            G2 = sum(noise_scale_terms(rec[f"{s}_g2_small"], rec[f"{s}_g2_big"], n / kk, n)[1] for s in terms)
            LOGGER.info(f"NOISE step {step} S {S:.4e} G2 {G2:.4e} (one measurement, unsmoothed)")
        return rec

    def _noise_dl_losses(self, data, k, seed):
        """Each chunk's loss without the regularisation term, for the dL reads: every call of one read runs under the
        same RNG state, so random parts of the forward (lloca's frame noise for degenerate frames) cancel in
        L(w) - L(w - s u) instead of adding a draw-to-draw difference that does not shrink with s."""
        devs = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.no_grad(), torch.random.fork_rng(devices=devs):
            torch.manual_seed(seed)
            reg = float(self._reg_term(self.model))
            return [float(x.detach()) - reg for x in self._noise_chunk_losses(data, k)]

    @torch.no_grad()
    def _update_map(self, grads, sets):
        """The optimizer's update for gradients `grads` (one tensor per parameter of `sets`) at momentum 0, times each
        group's lr: Muon matrices newton_schulz(g) x muon_scale (MuonAdamW.step), Adam/AdamW parameters
        g / (sqrt(v_hat) + eps) at the optimizer's current second moment. None before the optimizer has a second
        moment (its first step)."""
        from optim.muon import newton_schulz, muon_scale
        opt = self.optimizer
        tr = self.cfg.training
        if tr.get("clip_grad_value", None) is not None or any(getattr(m, "sign_branch", False)
                                                              for m in self.model.modules()):
            raise NotImplementedError("BS_finding.update: value clipping and the sign branch's split clip are not mirrored")
        # the training step's clip (_clip_grad_norm without sign branch: clip_grad_norm_ over all parameters)
        mx = tr.get("clip_grad_norm", None)
        if mx is not None:
            norm = float(torch.stack([g.double().square().sum() for g in grads]).sum().sqrt())
            c = min(1.0, float(mx) / (norm + 1e-6))
            grads = [g * c for g in grads]
        inner = getattr(opt, "_adamw", None)
        mult = {True: getattr(opt, "muon_lr_mult", 1.0), False: getattr(opt, "adamw_lr_mult", 1.0)}
        group = {id(p): g for g in opt.param_groups for p in g["params"]}
        out = []
        for p, g in zip((p for ps in sets.values() for p in ps), grads):
            pg = group[id(p)]
            lr = pg["lr"] * mult[bool(pg.get("use_muon", False))]
            if pg.get("use_muon", False):    # weight decay left out: the update of the gradient only
                o = newton_schulz(g.reshape(p.shape[0], -1), pg["ns_steps"]).reshape(p.shape)
                out.append(o.double() * (lr * muon_scale(p, pg["rms"], opt._mup)))
                continue
            st = (inner.state if inner is not None else opt.state).get(p, {})
            if "exp_avg_sq" not in st:
                return None
            t = float(st["step"])
            vhat = st["exp_avg_sq"].double() / (1.0 - pg["betas"][1] ** t)
            out.append(g.double() / (vhat.sqrt() + pg["eps"]) * lr)
        return out

    @torch.no_grad()
    def _precond_state(self, sets):
        """The optimizer's own linear metric at this step, frozen before its update (BS_finding.precond): per parameter
        of `sets`, ("adam", lr / (sqrt(v_hat) + eps)) or, for a Muon matrix with momentum M = U S V^T (reshaped to rows
        x the rest), ("muon_l" | "muon_r", U or V, lr muon_scale f(S) / S): newton_schulz acts on each singular value
        alone (x -> the quintic iterated from S / |M|_F), so P M = newton_schulz(M) x lr muon_scale, P applied on the
        shorter side; M is the momentum buffer before the step (Muon steps on the Nesterov g + mu M, whose spectrum the
        buffer carries: P M = newton_schulz(M), not of that sum). None before every parameter has its optimizer state."""
        from optim.muon import NS_COEFFS, muon_scale
        opt = self.optimizer
        inner = getattr(opt, "_adamw", None)
        mult = {True: getattr(opt, "muon_lr_mult", 1.0), False: getattr(opt, "adamw_lr_mult", 1.0)}
        group = {id(p): g for g in opt.param_groups for p in g["params"]}
        a, b, c = NS_COEFFS
        out = []
        for p in (p for ps in sets.values() for p in ps):
            pg = group[id(p)]
            lr = pg["lr"] * mult[bool(pg.get("use_muon", False))]
            if pg.get("use_muon", False):
                M = opt.state.get(p, {}).get("momentum_buffer")
                if M is None or not bool(M.any()):
                    return None
                M = M.double().reshape(p.shape[0], -1)
                U, S, Vh = torch.linalg.svd(M, full_matrices=False)
                x = S / (M.norm() + 1e-7)
                for _ in range(int(pg["ns_steps"])):
                    x = a * x + b * x ** 3 + c * x ** 5
                w = torch.where(S > 0, x / S.clamp_min(1e-300), torch.zeros_like(S)) * (lr * muon_scale(p, pg["rms"], opt._mup))
                tall = M.shape[0] > M.shape[1]
                out.append(("muon_r", Vh.mT, w) if tall else ("muon_l", U, w))
                continue
            st = (inner.state if inner is not None else opt.state).get(p, {})
            if "exp_avg_sq" not in st:
                return None
            vhat = st["exp_avg_sq"].double() / (1.0 - pg["betas"][1] ** float(st["step"]))
            out.append(("adam", lr / (vhat.sqrt() + pg["eps"])))
        return out

    @torch.no_grad()
    def _precond_map(self, grads, sets, state):
        """P g for gradients `grads` (one tensor per parameter of `sets`) in the metric of _precond_state: linear in g
        (the update the optimizer's frozen state gives g; the step's clip, a common factor, left out)."""
        out = []
        for p, g, st in zip((p for ps in sets.values() for p in ps), grads, state):
            if st[0] == "adam":
                out.append(g.double() * st[1])
                continue
            G = g.double().reshape(p.shape[0], -1)
            Q, w = st[1], st[2]
            out.append((Q @ (w[:, None] * (Q.mT @ G)) if st[0] == "muon_l" else (G @ Q) * w @ Q.mT).reshape(p.shape))
        return out

    def _precond_terms(self, per_loss, sets, state):
        """The noise terms of _noise_grads in the metric P: per set, the mean of g_i.P g_i over the K gradients and
        (mean g).P (mean g), as <set>_P_g2_small and <set>_P_g2_big (noise_scale_terms gives tr(P Sigma) and G.P G)."""
        names = [n for n, ps in sets.items() for _ in ps]
        K = len(per_loss)
        mean = [sum(gs[i] for gs in per_loss) / K for i in range(len(names))]
        quad = lambda gs: {n: sum(float((g.double() * u).sum()) for g, u, m in zip(gs, self._precond_map(gs, sets, state), names)
                                  if m == n) for n in sets}
        small = {n: 0.0 for n in sets}
        for gs in per_loss:
            for n, v in quad(gs).items():
                small[n] += v / K
        big = quad(mean)
        return {**{f"{n}_P_g2_small": small[n] for n in sets}, **{f"{n}_P_g2_big": big[n] for n in sets}}

    def _noise_update(self, per_loss, sets, b, jack=False, dl=None, scales=(1.0,), umap=None, prefix=""):
        """The update-direction terms (critical_batch D560): from K per-loss gradients of b events each, for m = 1, 2,
        4, ... < K, the first-order progress A(m b) = <G_hat, u(g_{m b})>, g_{m b} the mean of m consecutive gradients,
        u the optimizer's update (_update_map), G_hat the mean of the other K - m (disjoint events), averaged over the
        K/m groups; per parameter set as <set>_A_b<m b>. jack=True also keeps each group's value (<set>_A_b<m b>_each).
        dl = (the K losses at the current weights, a function returning them at the weights it is called at): also the
        loss decrease of the step itself on the disjoint events, dL(m b) = mean over the other K - m losses of
        L(w) - L(w - u(g_{m b})), as dL_b<m b> (all parameters moved; the weights restored exactly after each).
        scales: the step is also read at s u for each s != 1, as dL_s<s>_b<m b> (the full u overshoots: the real step
        carries the current batch at (1 - beta1) of it; dL(s) = s A - s^2 Q fits the step's curvature term Q).
        umap: the update map in place of _update_map (_precond_map, critical_batch 2026-11-28); prefix: before every key."""
        umap = umap or self._update_map
        K = len(per_loss)
        names = [n for n, ps in sets.items() for _ in ps]
        params = [p for ps in sets.values() for p in ps]
        total = [sum(gs[i] for gs in per_loss) for i in range(len(names))]
        rec, m = {}, 1
        while m < K:
            vals, dls = {n: [] for n in sets}, {s: [] for s in scales}
            for j in range(K // m):
                grp = per_loss[j * m:(j + 1) * m]
                gu = [sum(gs[i] for gs in grp) / m for i in range(len(names))]
                u = umap(gu, sets)
                if u is None:
                    return {}
                if dl is not None:
                    keep = [p.detach().clone() for p in params]
                    rest = [c for c in range(K) if not j * m <= c < (j + 1) * m]
                    for s in scales:
                        with torch.no_grad():
                            for p, x in zip(params, u):
                                p.sub_((s * x).to(p.dtype))
                        after = dl[1]()
                        with torch.no_grad():
                            for p, x in zip(params, keep):
                                p.copy_(x)
                        dls[s].append(sum(dl[0][c] - after[c] for c in rest) / len(rest))
                acc = {n: 0.0 for n in sets}
                for i, n in enumerate(names):
                    gc = (total[i] - gu[i] * m) / (K - m)
                    acc[n] += float((gc.double() * u[i]).sum())
                for n in sets:
                    vals[n].append(acc[n])
            for n in sets:
                rec[f"{prefix}{n}_A_b{int(m * b)}"] = sum(vals[n]) / len(vals[n])
                if jack:
                    rec[f"{prefix}{n}_A_b{int(m * b)}_each"] = vals[n]
            for s, v in dls.items():
                if v:
                    rec[prefix + (f"dL_b{int(m * b)}" if s == 1.0 else f"dL_s{s:g}_b{int(m * b)}")] = sum(v) / len(v)
            m *= 2
        return rec

    def _noise_brute(self, step):
        """The check of _noise_measure at one step, on our model (BS_finding.brute_at): M independent batches drawn
        from a second pass over the training loader, at the current weights; the batch gradients themselves (b_small =
        the batch, b_big = M batches: tr Sigma by its definition, the spread of real batch gradients, batch
        composition included) beside the chunk measurement of each of the same M batches."""
        M = int(self.cfg.BS_finding.brute_batches)
        if self._noise_iter is None:   # a loader of its own: a second iter() of a persistent-worker loader resets the first
            tl = self.train_loader
            self._noise_iter = iter(self._cycle(torch.utils.data.DataLoader(
                tl.dataset, batch_size=int(self.cfg.training.batchsize), shuffle=True, drop_last=True,
                collate_fn=tl.collate_fn, num_workers=0)))
        batches = [next(self._noise_iter) for _ in range(M)]
        n = int(batches[0][1].shape[0])
        sets = self._noise_sets()
        pc = self._precond_state(sets) if self.cfg.BS_finding.get("precond", False) else None
        upd = [] if self.cfg.BS_finding.get("update", False) or pc is not None else None
        kk, terms, gram = self._noise_grads((self._batch_loss(d)[0] for d in batches), sets, gram=True, per_param=upd)
        self._noise_log.append({"kind": "brute", "step": int(step), "b_small": float(n), "b_big": float(n * kk),
                                "k": kk, **{f"{s}_{t}": v for s, (g2s, g2b) in terms.items()
                                            for t, v in (("g2_small", g2s), ("g2_big", g2b))},
                                **{f"{s}_gram": g for s, g in gram.items()},
                                **(self._precond_terms(upd, sets, pc) if pc is not None else {}),
                                **(self._noise_update(upd, sets, n, jack=True)
                                   if self.cfg.BS_finding.get("update", False) else {})})
        del upd
        for d in batches:
            self._noise_log.append({**self._noise_measure(d, -1), "kind": "chunk_at_brute", "step": int(step)})
        LOGGER.info(f"NOISE brute check at step {step}: {M} batches of {n}")

    def _write_noise_log(self):
        """<run_dir>/noise_scale.json: the gradient-noise records (_noise_measure, _noise_brute)."""
        if not getattr(self, "_noise_log", None) or not self.cfg.get("run_dir"):
            return
        tmp = os.path.join(str(self.cfg.run_dir), "noise_scale.tmp.json")
        with open(tmp, "w") as f:
            json.dump(self._noise_log, f)
        os.replace(tmp, os.path.join(str(self.cfg.run_dir), "noise_scale.json"))

    def _load_parent_optimizer_state(self, path):
        """fine_tune.load_optimizer_state (plan warm_start step 13, D308): the parent checkpoint's optimizer state
        (AdamW's exp_avg / exp_avg_sq / step and Muon's momentum buffers, per parameter) put into this run's freshly
        built optimizer, so the restart continues the parent's optimizer instead of an empty one. Only the per-parameter
        state is taken: this run's param groups (lr, initial_lr, weight decay, the schedule's settings) stay its own.
        The parent's and this run's groups must hold the same number of parameters in the same order and every state
        tensor must have its parameter's shape, else it raises (a layer-decay or grown model changes the layout)."""
        if not path:
            raise RuntimeError("fine_tune.load_optimizer_state needs fine_tune.pretrained_path")
        parent = _torch_load(path, map_location=self.device, weights_only=False).get("optimizer")
        if parent is None:
            raise RuntimeError(f"fine_tune.load_optimizer_state: {path} holds no optimizer state")
        cur = self.optimizer.state_dict()

        def _check(p_sd, c_sd, params, what):
            pl = [len(g["params"]) for g in p_sd["param_groups"]]
            cl = [len(g["params"]) for g in c_sd["param_groups"]]
            if pl != cl:
                raise RuntimeError(f"fine_tune.load_optimizer_state: {what} groups differ, parent {pl} vs run {cl}")
            idx = [i for g in c_sd["param_groups"] for i in g["params"]]
            pidx = [i for g in p_sd["param_groups"] for i in g["params"]]
            by_idx = dict(zip(idx, params))
            out = {}
            for pi, ci in zip(pidx, idx):
                st = p_sd["state"].get(pi)
                if st is None:
                    continue
                for k, v in st.items():
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape != by_idx[ci].shape:
                        raise RuntimeError(f"fine_tune.load_optimizer_state: {what} state {k} of parameter {ci} has "
                                           f"shape {tuple(v.shape)}, the parameter {tuple(by_idx[ci].shape)}")
                out[ci] = st
            return out

        outer_params = [p for g in self.optimizer.param_groups for p in g["params"]]
        new = dict(cur)
        new["state"] = _check(parent, cur, outer_params, "optimizer")
        n_inner = 0
        inner_opt = getattr(self.optimizer, "_adamw", None)
        if cur.get("adamw") is not None:
            if parent.get("adamw") is None:
                raise RuntimeError("fine_tune.load_optimizer_state: the parent has no AdamW part, this run has one")
            inner_params = [p for g in inner_opt.param_groups for p in g["params"]]
            new["adamw"] = dict(cur["adamw"])
            new["adamw"]["state"] = _check(parent["adamw"], cur["adamw"], inner_params, "AdamW")
            n_inner = len(new["adamw"]["state"])
        self.optimizer.load_state_dict(new)
        LOGGER.info(f"OPT_STATE loaded the parent's optimizer state from {path}: {len(new['state'])} entries"
                    f" + {n_inner} AdamW entries; this run's param groups (lr, schedule) kept")
        self.opt_state_loaded = {"entries": len(new["state"]), "adamw_entries": n_inner}

    def _fill_optimizer_moments(self, iterator, n):
        """fine_tune.moment_fill_steps (D303): n batches through the optimizer with every param group's lr set to 0
        (AdamW: p -= 0 * ..., decoupled decay p *= 1 - 0 * wd; Muon: the same), so AdamW's exp_avg / exp_avg_sq and
        step count and Muon's momentum buffer hold this run's gradients before the first real update. The weights, the
        EMA, the scheduler and the training step count are untouched; non-finite steps are skipped. Clipping as in
        _step."""
        groups = self.optimizer.param_groups
        lrs = [g["lr"] for g in groups]
        p0 = [p.detach().clone() for p in self.model.parameters()]
        taken = 0
        try:
            for g in groups:
                g["lr"] = 0.0
            self.model.train()
            for _ in range(n):
                data = next(iterator)
                if getattr(self, "_per_process_accum", False):
                    self._per_process_step_grads(data)
                else:
                    loss, _, _ = self._batch_loss(data)
                    if self.ewc is not None:          # the gradient training will take, as _step
                        loss = loss + (self.cfg.fine_tune.ewc.get("lambda", 1000.0) / 2.0) * self.ewc.penalty(self.model)
                    self.optimizer.zero_grad()
                    loss.backward()
                if self.cfg.training.clip_grad_value is not None:
                    torch.nn.utils.clip_grad_value_(self.model.parameters(), self.cfg.training.clip_grad_value)
                gn = self._clip_grad_norm(self.cfg.training.clip_grad_norm)
                if not torch.isfinite(gn):
                    continue
                self.optimizer.step()
                taken += 1
        finally:
            for g, lr in zip(groups, lrs):
                g["lr"] = lr
            self.optimizer.zero_grad()
        moved = max(float((p.detach() - q).abs().max()) for p, q in zip(self.model.parameters(), p0)) if p0 else 0.0
        LOGGER.info(f"MOMENT_FILL {taken}/{n} optimizer steps at lr 0 before training (weights moved by at most "
                    f"{moved:.3g})")
        self.moment_fill = {"asked": n, "taken": taken, "max_weight_change": moved}
        if moved != 0.0:      # an optimizer whose lr-0 step is not a no-op (e.g. ScheduleFree's averaging)
            raise RuntimeError(f"moment fill changed the starting weights by {moved:.3g}: "
                               f"{type(self.optimizer).__name__} does not stand still at lr 0")

    def _clip_grad_norm(self, max_norm):
        """clip_grad_norm_ over the model's parameters; returns the pre-clip norm. With model.net.sign_branch the
        sign branch (MuPTransformer.sign_block and the readout's sign row) is clipped as a separate group at the same
        max norm and the rest as before, so the sign gradient neither enters nor shrinks the shared update. The sign
        row is a row of linear_out: the rows of a Linear are independent and that row's gradient comes from the sign
        path alone (MuPTransformer.forward drops the main readout's sign column), so it is moved to the sign group by
        row. The returned norm is the rest's (train_grad_norm keeps its meaning), non-finite when the sign group's is,
        so the NaN guard still skips the step."""
        cache = getattr(self, "_sign_branch_net", None)
        if cache is None or cache[0] is not self.model:      # rebuilt if the model object is replaced
            net = next((m for m in self.model.modules() if getattr(m, "sign_branch", False)
                        and hasattr(m, "sign_block")), None)
            cache = self._sign_branch_net = (self.model, net)
        net = cache[1]
        if net is None:
            return torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm, error_if_nonfinite=False)
        k = net.sign_index
        side_ids = {id(p) for p in net.sign_block.parameters()}
        main = [p.grad for p in self.model.parameters() if p.grad is not None and id(p) not in side_ids]
        side = [p.grad for p in net.sign_block.parameters() if p.grad is not None]
        rows = []
        for p in (net.linear_out.weight, net.linear_out.bias):
            if p is not None and p.grad is not None:
                rows.append((p.grad, p.grad[k].clone()))
                p.grad[k] = 0.0                              # out of the main norm, back below at the sign scale

        def _norm(gs):
            if not gs:
                return torch.zeros((), device=next(self.model.parameters()).device)
            return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in gs]))

        gn = _norm(main)
        gs = _norm(side + [r for _, r in rows])
        cm = torch.clamp(max_norm / (gn + 1e-6), max=1.0)   # torch.nn.utils.clip_grad_norm_'s coefficient
        cs = torch.clamp(max_norm / (gs + 1e-6), max=1.0)
        for g in main:
            g.mul_(cm.to(g.dtype))
        for g in side:
            g.mul_(cs.to(g.dtype))
        for g, r in rows:
            g[k] = r * cs.to(r.dtype)
        return gn + 0.0 * gs

    def _reached_stop(self, val_loss_no_reg):
        """training.stop_at_val_loss: the run ends at the first validation whose val_loss_no_reg is at or below it
        (critical_batch step 2: a trial stops once its last steps-to-target readout is crossed); null never."""
        s = self.cfg.training.get("stop_at_val_loss", None)
        return s is not None and val_loss_no_reg is not None and float(val_loss_no_reg) <= float(s)

    def _step(self, data, step):
        # actual update step
        if getattr(self, "_per_process_accum", False):
            # training.per_process_accumulation (all_processes or round_robin): single-process
            # micro-batches, gradients accumulated into .grad (zero_grad, regularization and EWC included,
            # once); clipping, the NaN guard, the optimizer/EMA/scheduler steps below are
            # shared with the mixed-batch path and run once per iteration
            loss, loss_no_reg, mse_val = self._per_process_step_grads(data)
        elif int(self.cfg.training.get("batch_accumulation", 1)) > 1:
            # training.batch_accumulation k: the batch in k micro-batches, each loss at the whole batch's per-process
            # counts (_noise_chunk_losses), backward one at a time: the gradient of the one big batch that does not fit
            # in memory (critical_batch step 2, batch 32768 on a V100)
            k = int(self.cfg.training.batch_accumulation)
            self.optimizer.zero_grad()
            loss, reg, mses = 0.0, torch.as_tensor(self._reg_term(self.model)).detach(), []
            for lc in self._noise_chunk_losses(data, k, mse_out=mses):
                (lc / k).backward()
                loss = loss + lc.detach() / k
            # the batch's mu-MSE: the chunks' event-weighted mean (None off HETEROSC, as _batch_loss)
            mse_val = (sum(m * w for m, w in mses) / sum(w for _, w in mses)
                       if mses and all(m is not None for m, _ in mses) else None)
            loss_no_reg = loss - reg
        else:
            with torch.profiler.record_function("step_forward_loss"):
                loss, loss_no_reg, mse_val = self._batch_loss(data)
            if self.ewc is not None:
                ewc_lambda = self.cfg.fine_tune.ewc.get("lambda", 1000.0)
                loss = loss + (ewc_lambda / 2.0) * self.ewc.penalty(self.model)
            self.optimizer.zero_grad()
            with torch.profiler.record_function("step_backward"):
                loss.backward()
        if self.cfg.training.clip_grad_value is not None:
            # clip gradients at a certain value (this is dangerous!)
            torch.nn.utils.clip_grad_value_(
                self.model.parameters(),
                self.cfg.training.clip_grad_value,
            )
        # rescale gradients such that their norm matches a given number
        grad_norm_t = self._clip_grad_norm(self.cfg.training.clip_grad_norm)

        # --- materialise the per-step scalars (the one unavoidable D2H sync) ---
        # train_grad_norm is always logged, so grad_norm must be read every step;
        # we fold loss (and the no-reg loss, if plotted) into the SAME .tolist() so
        # the whole step costs one sync instead of 3-4. The old per-step syncs we
        # removed: loss.item() before backward (in _batch_loss), the isfinite
        # assert, clip_grad_norm_().cpu().item(), and a duplicate loss.item().
        # LLOCA_SYNC=blocking reproduces the original separate syncs for A/B timing.
        sync_blocking = os.environ.get("LLOCA_SYNC", "deferred") == "blocking"
        want_lnr = self.cfg.plotting.get("plot_without_regularization", False)

        if sync_blocking:
            grad_norm = grad_norm_t.cpu().item()
            loss_val  = None   # original read loss.item() after optimizer.step()
            lnr_val   = loss_no_reg.item() if want_lnr else None
        else:
            # .float() so the stack is dtype-uniform (loss may be fp16/bf16 while the
            # grad norm is fp32); all are 0-dim so the cast is free.
            scalars = [loss.detach().float(), grad_norm_t.float()]
            if want_lnr:
                scalars.append(loss_no_reg.float())
            vals     = torch.stack(scalars).tolist()      # single fused GPU→CPU sync
            loss_val = vals[0]
            grad_norm = vals[1]
            lnr_val  = vals[2] if want_lnr else None

        # the per-step record, skipped steps included (train_grad_norm keeps only the taken ones): step, pre-clip
        # gradient norm, loss (nan where the blocking path has not read it yet), lr; written to
        # <run_dir>/train_steps.npz at every validation (_write_step_log), so a run that blows up keeps the norms
        # before its jump (the pair sign head's and the more-signed arm's blow-ups, par:v3_prep_signed, had none)
        self._step_log.append((step, grad_norm, float("nan") if loss_val is None else loss_val,
                               self.optimizer.param_groups[0]["lr"]))
        # NaN/inf guard (BOTH sync paths): replaces the per-step isfinite assert
        # (which synced). A non-finite loss yields a non-finite grad_norm; skip the
        # update so a transient blow-up doesn't corrupt the weights (better than
        # crashing). The blocking path used to fall through this guard — a latent
        # hole, now closed. Count consecutive skips so a *sustained* divergence
        # trips self._diverged and train() aborts the run cleanly, before a NaN
        # feature can feed a downstream gather/scatter and crash on an index-OOB.
        if not math.isfinite(grad_norm):
            LOGGER.warning(f"Skipping update, non-finite gradient norm {grad_norm}")
            self._consec_skips += 1
            if self._consec_skips >= self._diverge_patience:
                self._diverged = True
            return
        self._consec_skips = 0

        if step > MIN_STEP_SKIP and self.cfg.training.max_grad_norm is not None:
            if grad_norm > self.cfg.training.max_grad_norm:
                LOGGER.warning(
                    f"Skipping update, gradient norm {grad_norm} exceeds maximum {self.cfg.training.max_grad_norm}"
                )
                return

        if getattr(self, "_muon_warmup", 0) > 0:
            self.optimizer.muon_lr_mult = min(1.0, step / self._muon_warmup)
        if getattr(self, "_adamw_warmup", 0) > 0:
            self.optimizer.adamw_lr_mult = min(1.0, step / self._adamw_warmup)
        with torch.profiler.record_function("step_optimizer"):
            self._optimizer_step()
        if self.ema is not None:
            self.ema.update()

        if self.cfg.training.scheduler in ["OneCycleLR", "CosineAnnealingLR", "WSD"]:
            self.scheduler.step()

        # collect metrics
        if loss_val is None:
            loss_val = loss.item()   # blocking path: read post-step (matches original)
        self.train_loss.append(loss_val)
        self.train_lr.append(self.optimizer.param_groups[0]["lr"])
        self.train_grad_norm.append(grad_norm)
        if want_lnr:
            self.train_loss_no_reg.append(lnr_val)
        if mse_val is not None and self.cfg.plotting.get("plot_mse_het", False):
            self.train_mse.append(float(mse_val))   # float(): detached tensor on the LLoCa HETEROSC path

        # log to mlflow
        if (
            self.cfg.use_mlflow
            and self.cfg.training.log_every_n_steps != 0
            and step % self.cfg.training.log_every_n_steps == 0
        ):
            log_dict = {
                "loss": loss_val,
                "lr": self.train_lr[-1],
                "time_per_step": (time.time() - self.training_start_time) / (step + 1),
                "grad_norm": grad_norm,
            }
            for key, values in log_dict.items():
                log_mlflow(f"train.{key}", values, step=step)

    def _records_val(self, step):
        """A validation at `step` enters the curves on the cadence and on the last step, so the last-step selection in
        train() compares this validation, not the previous one (step -1 is _validate_start's)."""
        return (step + 1) % self.cfg.training.validate_every_n_steps == 0 or (step + 1) == self.cfg.training.iterations

    def _validate(self, step):
        start_time_validate = time.time()
        losses = []
        losses_no_reg = []
        mse_vals = []
        metrics = self._init_metrics()
        self.model.eval()
        if self.cfg.training.optimizer == "ScheduleFree":
            self.optimizer.eval()
        with torch.no_grad():
            for data in self.val_loader:
                if self.ema is not None:
                    with self.ema.average_parameters():
                        loss, loss_no_reg, mse_val = self._batch_loss(data)
                else:
                    loss, loss_no_reg, mse_val = self._batch_loss(data)
                losses.append(loss.cpu().item())
                if loss_no_reg is not None:
                    losses_no_reg.append(loss_no_reg.item())   # now a detached tensor
                if mse_val is not None:
                    mse_vals.append(float(mse_val))   # float() materialises a detached tensor (LLoCa HETEROSC path)

        val_loss = np.mean(losses)

        # Release validation tensors from the GPU memory pool to avoid fragmentation
        # that would slow down subsequent training steps.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self._records_val(step):
            self.__dict__.setdefault("val_steps", []).append(step + 1)   # eval-only readers call _validate without train()
            self.val_loss.append(val_loss)
            if losses_no_reg:
                self.val_loss_no_reg.append(np.mean(losses_no_reg))
            if mse_vals:
                self.val_mse.append(np.mean(mse_vals))
            if self.cfg.use_mlflow:
                log_mlflow("val.loss", val_loss, step=step)
            # the single-dataset validation history in the log (the multi-process override
            # logs its own line); the solo reference runs are read from these lines
            LOGGER.info(f"Val loss: {(np.mean(losses_no_reg) if losses_no_reg else val_loss):.6e} "
                        f"| step {step + 1}")

        self._track_train_eval(step)

        # σ-ranking SPEED probe. Called here for the single-dataset path; the
        # multi-process AmplitudeExperiment._validate override calls it too (it does
        # NOT delegate to super), so both paths record the curve.
        self._sigma_rank_probe(step)

        end_time_validate = time.time()
        return val_loss

    def _track_train_eval(self, step):
        """training.track_train_eval: the training split scored with the same weights as validation (the EMA average
        when on) at every validation step, so the train and val curves compare like with like; the logged train loss is
        the live weights' per-batch loss. Single-dataset path only (the multi-process _validate override does not call
        it). Scores train_eval_loader, i.e. the train subsample (evaluation.train_subsample), not the whole training split.
        Stored in self.train_eval_loss_no_reg / train_eval_mse and the result JSON."""
        if not self.cfg.training.get("track_train_eval", False) or not self._records_val(step):
            return
        loader = getattr(self, "train_eval_loader", None)
        if loader is None:
            return
        nr, ms = [], []
        self.model.eval()
        with torch.no_grad():
            for data in loader:
                if self.ema is not None:
                    with self.ema.average_parameters():
                        _, loss_no_reg, mse_val = self._batch_loss(data)
                else:
                    _, loss_no_reg, mse_val = self._batch_loss(data)
                if loss_no_reg is not None:
                    nr.append(float(loss_no_reg))
                if mse_val is not None:
                    ms.append(float(mse_val))
        self.model.train()
        if nr:
            self.__dict__.setdefault("train_eval_loss_no_reg", []).append(float(np.mean(nr)))
        if ms:
            self.__dict__.setdefault("train_eval_mse", []).append(float(np.mean(ms)))

    def _sigma_rank_probe(self, step):
        """Record the σ-RANKING convergence (SPEED study), guarded + worktree-local.

        On σ-only fits, log how the σ RANKING (not its calibration) converges along
        the trajectory, so we can read off how few iters make σ usable as a
        reweighting signal. One extra forward over a capped val subset (μ frozen →
        cheap). Appended to sigma_rank_curve.json each val step (preemption-safe).
        No-op unless heterosc_rank_curve + heterosc_sigma_only are set.
        """
        if not (self.cfg.training.get("heterosc_rank_curve", False)
                and self.cfg.training.get("heterosc_sigma_only", False)
                and self.is_main_process()):
            return
        import json
        import sys
        probe_dir = os.path.join(os.path.dirname(__file__),
                                 "analysis", "divergences")
        if probe_dir not in sys.path:
            sys.path.insert(0, probe_dir)
        from sigma_speed_probe import rank_metrics
        m = rank_metrics(
            self, self.val_loader,
            max_events=int(self.cfg.training.get("rank_curve_max_events", 50000)))
        m["step"] = int(step + 1)
        m["wall_s"] = round(time.time() - self.training_start_time, 1)
        m["lr"] = float(self.train_lr[-1]) if self.train_lr else None
        if not hasattr(self, "_rank_curve"):
            self._rank_curve = []
        self._rank_curve.append(m)
        LOGGER.info(
            f"[σ-rank] step {m['step']:>5} | ρ_glob {m['spearman_global']:.3f} "
            f"| ρ_proc {m['spearman_proc']:.3f} (n_proc={m['n_proc']}) "
            f"| slope {m['slope']:.3f} | μ-MSE {m['mu_mse']:.4e}")
        if self.cfg.save:
            with open(os.path.join(self.cfg.run_dir, "sigma_rank_curve.json"),
                      "w", encoding="utf-8") as fh:
                json.dump(self._rank_curve, fh, indent=2)

    def _save_config(self, filename, to_mlflow=False):
        # Save config
        if not self.cfg.save:
            return

        config_filename = Path(self.cfg.run_dir) / filename
        LOGGER.debug(f"Saving config at {config_filename}")
        with open(config_filename, "w", encoding="utf-8") as file:
            file.write(OmegaConf.to_yaml(self.cfg))

        if to_mlflow and self.cfg.use_mlflow:
            for key, value in flatten_dict(self.cfg).items():
                log_mlflow(key, value, kind="param")

    def _save_at_step(self, step):
        """After training step `step` (0-based): when step + 1 is in training.save_model_at_steps, the model as
        _save_model writes it (with EMA on, "model" the EMA weights validation scores, D63) to
        models/model_run<idx>_step<step + 1>.pt, a warm-start parent from before the schedule has decayed (plan entry
        warm_start, D289). Off by default (an empty list)."""
        steps = getattr(self.cfg.training, "save_model_at_steps", None) or ()
        if (step + 1) in set(int(x) for x in steps) and self.is_main_process():
            # training.save_model_at_steps_dir: another directory for them (a job's transient scratch, plan ft_edge)
            self._save_model(step + 1, f"model_run{self.cfg.run_idx}_step{step + 1}.pt",
                             getattr(self.cfg.training, "save_model_at_steps_dir", None))
            LOGGER.info(f"Saved the model at step {step + 1} (training.save_model_at_steps)")

    def _save_last_model(self):
        """models/model_run<idx>.pt after training; training.save_last false skips it only when a best checkpoint
        is kept in its place (es_load_best_model), so a run always ends with a model."""
        if self.cfg.training.get("save_last", True) or not self.cfg.training.es_load_best_model:
            self._save_model()

    def _save_model(self, step="end", filename=None, directory=None):
        if not self.cfg.save:
            return

        if filename is None:
            filename = f"model_run{self.cfg.run_idx}.pt"
        if directory:
            os.makedirs(directory, exist_ok=True)
        model_path = os.path.join(directory or os.path.join(self.cfg.run_dir, "models"), filename)
        LOGGER.debug(f"Saving model at {model_path}")
        ckpt = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict()
            if self.scheduler is not None
            else None,
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "step": step
        }
        if self.ema is not None:
            # "model" is the EMA average validation scored, cloned inside the context (a state dict shares storage
            # with the parameters, which the context restores to the live weights on exit); the live weights, which
            # a resume continues from, go in "model_live" (D63; docs/results.tex sec:ema-ckpt)
            with self.ema.average_parameters():
                ema_state = self.model.state_dict()        # a fresh OrderedDict (keeps _metadata); clone its values
                for k in ema_state:
                    ema_state[k] = ema_state[k].detach().clone()
            ckpt["model"] = ema_state
            ckpt["model_live"] = self.model.state_dict()
            ckpt["model_is_ema"] = True
        torch.save(ckpt, model_path)

    def compress_models(self):
        pt_files = glob.glob(os.path.join(self.cfg.run_dir , "models", "*.pt"))

        if not pt_files:
            LOGGER.info("No .pt files found.")
        else:
            for path in pt_files:
                gz_path = path + ".gz"

                if os.path.exists(gz_path):
                    LOGGER.info(f"Skipping {path} (already compressed)")
                    continue

                LOGGER.info(f"Compressing {path} -> {gz_path}")
                with open(path, 'rb') as f_in:
                    with gzip.open(gz_path, 'wb', compresslevel=9) as f_out:
                        shutil.copyfileobj(f_in, f_out)

                os.remove(path)  # Remove original
                LOGGER.info(f"  Done, original removed.")
                
    def count_flops(self, dataloader):
        with FlopCounterMode(self.model) as fcm:
            for data in dataloader:
                for idataset, data_onedataset in enumerate(data):
                    x, y = data_onedataset
                    if self.modelname == "LLOCAMuPTransformer":
                        outputs = self.model(
                            x.to(self.device),
                            type_token=torch.tensor(
                                [self.type_token[idataset]],
                                dtype=torch.long,
                                device=self.device,
                            ),
                            coord_scale=self.coord_scale,
                            mean=self.mom_mean,
                            std=self.mom_std,
                        )
                    else:
                        self.model(
                        x.to(self.device),
                        type_token=torch.tensor(
                            [self.type_token[idataset]],
                            dtype=torch.long,
                            device=self.device,
                        ),
                        global_token=torch.tensor(
                            [idataset], dtype=torch.long, device=self.device
                        ),
                    )
        flops = fcm.get_total_flops()
        LOGGER.info(f"FLOPs per forward pass: {flops}")

    def init_physics(self):
        raise NotImplementedError()

    def init_data(self):
        raise NotImplementedError()

    def evaluate(self):
        raise NotImplementedError()

    def plot(self):
        raise NotImplementedError()

    def _init_dataloader(self):
        raise NotImplementedError()

    def _init_loss(self):
        raise NotImplementedError()
    
    def _init_regularization(self):
        raise NotImplementedError()

    def _batch_loss(self, data):
        raise NotImplementedError()

    def _per_process_step_grads(self, data):
        raise NotImplementedError()

    def _init_metrics(self):
        raise NotImplementedError()